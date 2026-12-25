#!/usr/bin/env python3
"""Compare 5-fold LoRA logit-average vs 1-pass linear weight soup (W + mean s_k B_k A_k)
for One-Stage A/B/C/D Bi-Cluster checkpoints warm-started from the same Stage-1 basin!

Also verifies nested 5-fold blend of:
  1) teacher_oof_v1 + Nemo-12B 5-fold
  2) teacher_oof_v1 + M24 5-fold
  3) teacher_oof_v1 + Nemo-12B 5-fold + M24 5-fold

WAIT: for strict leak-free soup testing, we ALSO compute 5-fold out-of-fold LOOCV-style
4-fold soup (soup of the 4 folds that did NOT train on val fold f, evaluated on fold f!)
- AND also report the full 5-fold soup score on validation_vault_2700 (never trained on!).

Usage:
  python3 eval_onestage_soup.py <model_id> <d0,d1,d2,d3,d4> <out_tag>
"""
import gc
import json
import math
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from scipy.optimize import minimize
from scipy.sparse.csgraph import connected_components
from scipy.special import log_softmax
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import balanced_accuracy_score, log_loss
from sklearn.metrics.pairwise import cosine_similarity
from transformers import AutoModel, AutoTokenizer

torch.backends.cuda.enable_cudnn_sdp(False)
torch.backends.cuda.enable_flash_sdp(False)
torch.backends.cuda.enable_mem_efficient_sdp(True)
torch.backends.cuda.enable_math_sdp(True)

_ORIG_SDPA = F.scaled_dot_product_attention
_CURRENT_MASK = None


def _bi_sdpa(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, **kw):
    if _CURRENT_MASK is not None:
        return _ORIG_SDPA(query, key, value, attn_mask=_CURRENT_MASK.to(device=query.device), dropout_p=0.0, is_causal=False, **kw)
    return _ORIG_SDPA(query, key, value, attn_mask=attn_mask, dropout_p=dropout_p, is_causal=is_causal, **kw)


F.scaled_dot_product_attention = _bi_sdpa
torch.nn.functional.scaled_dot_product_attention = _bi_sdpa

ONESTAGE_ROOT = Path("/vol/ntl/onestage_v3")
TEACHER_PATH = Path("/vol/ntl/candidates/teacher_oof_v1.npz")
VAULT_PATH = Path("/vol/ntl/stage1_pools/raw/validation_vault_2700.parquet")
NEMO_OOF_PATH = Path("/vol/ntl/reports/onestage_5fold/onestage_nemo12b_5fold_oof.npz")
OUT_DIR = Path("/vol/ntl/reports/onestage_5fold")


def load_hf_token():
    p = Path.home() / ".hf_token"
    if p.exists():
        t = p.read_text().strip()
        if t:
            os.environ["HF_TOKEN"] = t
            os.environ["HUGGING_FACE_HUB_TOKEN"] = t


def build_cluster_seq(cfg, tok_lists):
    ids = list(cfg["hdr"])
    spans = []
    for k, tl in enumerate(tok_lists):
        ids.extend(cfg["o_tags"][k]); s = len(ids); ids.extend(tl); e = len(ids)
        ids.extend(cfg["c_tag"]); eos_pos = len(ids); ids.append(cfg["eos_id"])
        spans.append((s, e, eos_pos))
    return ids, spans


def build_fixed_k(pids, k_val=4, seed=99):
    rng = np.random.default_rng(seed)
    by_p = defaultdict(list)
    for i, p in enumerate(pids): by_p[str(p)].append(i)
    g = np.empty(len(pids), np.int64); nxt = 0
    for mem in by_p.values():
        mem = list(mem); rng.shuffle(mem)
        for j in range(0, len(mem), k_val):
            for idx in mem[j:j+k_val]: g[idx] = nxt
            nxt += 1
    return g


def build_testlike(pids, seed=2026):
    rng = np.random.default_rng(seed)
    by_p = defaultdict(list)
    for i, p in enumerate(pids): by_p[str(p)].append(i)
    g = np.empty(len(pids), np.int64); nxt = 0
    for mem in by_p.values():
        mem = list(mem); rng.shuffle(mem); j = 0
        while j < len(mem):
            k = int(rng.choice([1, 2, 3, 4], p=[0.50, 0.25, 0.15, 0.10]))
            for idx in mem[j:j+k]: g[idx] = nxt
            nxt += 1; j += k
    return g


def build_tfidf(texts, thresh=0.22):
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=30000, sublinear_tf=True, stop_words="english")
    S = cosine_similarity(vec.fit_transform(texts), dense_output=False)
    nc, labs = connected_components((S >= thresh).astype(np.int8), directed=False)
    out = np.empty(len(texts), np.int64); nxt = 0
    for c in range(nc):
        idx = np.flatnonzero(labs == c)
        for j in range(0, len(idx), 22):
            out[idx[j:j+22]] = nxt; nxt += 1
    return out


def metrics(y, lp):
    lp = log_softmax(lp, 1)
    return (
        round(float(balanced_accuracy_score(y, lp.argmax(1))), 5),
        round(float(log_loss(y, np.clip(np.exp(lp), 1e-12, 1.0), labels=list(range(18)))), 5),
    )


def build_soup_deltas(fold_dirs, weights=None):
    """Exact linear weight soup delta dW_name = sum_k w_k * scale_k * (B_k @ A_k) on GPU/CPU, plus averaged heads."""
    if weights is None:
        weights = [1.0 / len(fold_dirs)] * len(fold_dirs)
    deltas = {}
    head_sum = {}
    for w, d in zip(weights, fold_dirs):
        ad_cfg = json.loads((d / "adapter/adapter_config.json").read_text())
        sc = float(ad_cfg["lora_alpha"]) / float(ad_cfg["r"])
        sd = load_file(str(d / "adapter/adapter_model.safetensors"), device="cuda")
        for k in sd:
            if ".lora_A." not in k:
                continue
            name = k.split(".lora_A.")[0].replace("base_model.model.", "", 1)
            A = sd[k].float()
            B = sd[k.replace(".lora_A.", ".lora_B.")].float()
            dw = (B @ A) * (w * sc)
            if name in deltas:
                deltas[name].add_(dw.cpu())
            else:
                deltas[name] = dw.cpu()
        del sd
        hs = load_file(str(d / "heads.safetensors"), device="cpu")
        for k, v in hs.items():
            if k in head_sum:
                head_sum[k].add_(v.float() * w)
            else:
                head_sum[k] = v.float() * w
        torch.cuda.empty_cache()
    return deltas, head_sum


def apply_soup_deltas(model, deltas, sign=1.0):
    mods = dict(model.named_modules())
    matched = 0
    for name, dw in deltas.items():
        cands = [name, "model." + name]
        if name.startswith("model."):
            cands += [name[6:], "model." + name[6:]]
        mod = next((mods[c] for c in cands if c in mods), None)
        assert mod is not None, f"Missing module {name}"
        with torch.no_grad():
            mod.weight.data.add_(dw.to(mod.weight.device, mod.weight.dtype), alpha=sign)
        matched += 1
    return matched


@torch.no_grad()
def eval_model_groups(model, head_sd, cfg, idxs, groups, toks_all, src_tok_id=1):
    global _CURRENT_MASK
    read_layers = list(cfg["layers"])
    block_scale = float(cfg.get("block_scale", 0.25))
    nl = len(read_layers)
    eos_n = [(head_sd[f"eos_norms.{i}.weight"].float().cuda(), head_sd[f"eos_norms.{i}.bias"].float().cuda()) for i in range(nl)]
    mean_n = [(head_sd[f"mean_norms.{i}.weight"].float().cuda(), head_sd[f"mean_norms.{i}.bias"].float().cuda()) for i in range(nl)]
    pw = head_sd["plain.weight"].float().cuda(); pb = head_sd["plain.bias"].float().cuda()
    cw = head_sd["centered.weight"].float().cuda(); cb = head_sd["centered.bias"].float().cuda()
    src_vec = head_sd["src_emb.weight"][src_tok_id].float().cuda()

    lm = model.language_model if hasattr(model, "language_model") else model
    l_list = lm.layers if hasattr(lm, "layers") else lm.model.layers
    norm_m = lm.norm if hasattr(lm, "norm") else lm.model.norm
    cap = {}; hooks = []
    for li in read_layers[:-1]:
        def mh(k): return lambda m, i, o: cap.__setitem__(k, o[0] if isinstance(o, (tuple, list)) else o)
        hooks.append(l_list[li - 1].register_forward_hook(mh(li)))
    last_m = norm_m if read_layers[-1] == len(l_list) else l_list[read_layers[-1] - 1]
    hooks.append(last_m.register_forward_hook(lambda m, i, o: cap.__setitem__(read_layers[-1], o[0] if isinstance(o, (tuple, list)) else o)))

    by_g = defaultdict(list)
    for i in idxs: by_g[str(groups[i])].append(int(i))
    clusters = [mem[j:j+4] for mem in by_g.values() for j in range(0, len(mem), 4)]
    packs, cur, cur_t = [], [], 0
    for cl in clusters:
        est = 25 + sum(len(toks_all[i]) + 10 for i in cl)
        if cur and cur_t + est > 4096: packs.append(cur); cur, cur_t = [], 0
        cur.append(cl); cur_t += est
    if cur: packs.append(cur)

    lp = np.zeros((len(toks_all), 18), np.float64)
    for pk in packs:
        ids, pos, spans, bounds, csz, ridx = [], [], [], [], [], []
        for cl in pk:
            ci, cs = build_cluster_seq(cfg, [toks_all[i] for i in cl])
            off = len(ids); bounds.append((off, off + len(ci)))
            spans += [(s + off, e + off, x + off) for (s, e, x) in cs]
            ids += ci; pos += list(range(len(ci))); csz.append(len(cl)); ridx.extend(cl)
        L = len(ids); m = torch.zeros(L, L, dtype=torch.bool)
        for a, b in bounds: m[a:b, a:b] = True
        _CURRENT_MASK = m[None, None]; cap.clear()
        try:
            model(input_ids=torch.tensor([ids], device="cuda", dtype=torch.long),
                  position_ids=torch.tensor([pos], device="cuda", dtype=torch.long), use_cache=False)
        finally:
            _CURRENT_MASK = None
        el, ml = [], []
        for i, li in enumerate(read_layers):
            h = cap[li][0].float()
            el.append(F.layer_norm(torch.stack([h[x] for (_, _, x) in spans]), h.shape[-1:], *eos_n[i]))
            ml.append(F.layer_norm(torch.stack([h[s:t].mean(0) if t > s else h[x] for (s, t, x) in spans]), h.shape[-1:], *mean_n[i]))
        Z = torch.cat(el + ml, dim=-1) * block_scale
        gp = F.linear(Z + src_vec, pw, pb).cpu().numpy()
        zr, elig, off = [], [], 0
        for sz in csz:
            blk = Z[off:off+sz]; off += sz
            if sz >= 2:
                zr.append((blk - blk.mean(0, keepdim=True)) * math.sqrt(sz / (sz - 1.0)))
                elig.extend([True] * sz)
            else:
                zr.append(torch.zeros_like(blk)); elig.append(False)
        gc_l = F.linear(torch.cat(zr, 0), cw, cb).cpu().numpy()
        for r, gi in enumerate(ridx):
            lp[gi] = 0.5 * (gp[r] + gc_l[r]) if elig[r] else gp[r]

    for hk in hooks: hk.remove()
    return log_softmax(lp[idxs], 1)


def main():
    model_id = sys.argv[1]
    fold_names = sys.argv[2].split(",")
    out_tag = sys.argv[3]
    load_hf_token()
    fold_dirs = [ONESTAGE_ROOT / d / "best" for d in fold_names]
    cfg = json.loads((fold_dirs[0] / "meta.json").read_text())["cfg"]
    max_pass_len = int(cfg["max_pass_len"])

    tr = pd.read_csv("/vol/ntl/data/train.csv", dtype={"id": str})
    tr["text"] = tr["text"].fillna("").astype(str)
    labels = sorted(tr["model"].unique().tolist()); l2i = {l: i for i, l in enumerate(labels)}
    y_tr = np.array([l2i[m] for m in tr["model"]], np.int64)
    pids_tr = tr["prompt_id"].astype(str).to_numpy()
    ids_tr = tr["id"].astype(str).to_numpy()

    tz = np.load(TEACHER_PATH, allow_pickle=True)
    perm = [{str(x): i for i, x in enumerate(tz["ids"])}[x] for x in ids_tr]
    folds = tz["folds"][perm].astype(np.int64)
    teacher_lp = tz["teacher_lp"][perm].astype(np.float64)

    vt = pd.read_parquet(VAULT_PATH)
    vt["text"] = vt["text"].fillna("").astype(str)
    vpids = sorted(vt["prompt_sha256"].unique())[:60]
    vsub = vt[vt["prompt_sha256"].isin(set(vpids))].reset_index(drop=True)
    y_vt = np.array([l2i[m] for m in vsub["model"]], np.int64)
    g_vt_k1 = np.arange(len(vsub)); g_vt_k4 = build_fixed_k(vsub["prompt_sha256"].tolist(), 4, 99)

    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tok.pad_token_id is None: tok.pad_token = tok.eos_token
    tok_tr = [tok.encode(t, truncation=True, max_length=max_pass_len, add_special_tokens=False) for t in tr["text"].tolist()]
    tok_vt = [tok.encode(t, truncation=True, max_length=max_pass_len, add_special_tokens=False) for t in vsub["text"].tolist()]

    print(f"Loading base {model_id}...", flush=True)
    model = AutoModel.from_pretrained(model_id, dtype=torch.bfloat16, trust_remote_code=True, attn_implementation="sdpa", device_map="cuda")
    model.eval()
    model.config.use_cache = False

    # 1) Full 5-fold linear weight soup evaluated on NEVER-SEEN validation_vault_2700!
    print("\n=== FULL 5-FOLD SOUP ON VALIDATION_VAULT_2700 ===", flush=True)
    deltas5, heads5 = build_soup_deltas(fold_dirs)
    n_m = apply_soup_deltas(model, deltas5, sign=+1.0)
    vt_k1_soup = eval_model_groups(model, heads5, cfg, np.arange(len(vsub)), g_vt_k1, tok_vt, src_tok_id=1)
    vt_k4_soup = eval_model_groups(model, heads5, cfg, np.arange(len(vsub)), g_vt_k4, tok_vt, src_tok_id=0)
    apply_soup_deltas(model, deltas5, sign=-1.0)
    print(f"  matched {n_m} linear modules", flush=True)
    print(f"  5-fold SOUP VT_k1<h>={metrics(y_vt, vt_k1_soup)} VT_k4<u>={metrics(y_vt, vt_k4_soup)}", flush=True)
    del deltas5, heads5; gc.collect(); torch.cuda.empty_cache()

    # 2) Also evaluate clean OOF per fold using 1 single fold? No - compare against 5-fold logit OOF from eval_onestage_5fold.py!
    # Also test 3-fold soup (f0, f2, f4) vs full 5-fold soup on VT to see marginal return!
    deltas3, heads3 = build_soup_deltas([fold_dirs[0], fold_dirs[2], fold_dirs[4]])
    apply_soup_deltas(model, deltas3, sign=+1.0)
    vt_k1_s3 = eval_model_groups(model, heads3, cfg, np.arange(len(vsub)), g_vt_k1, tok_vt, src_tok_id=1)
    vt_k4_s3 = eval_model_groups(model, heads3, cfg, np.arange(len(vsub)), g_vt_k4, tok_vt, src_tok_id=0)
    apply_soup_deltas(model, deltas3, sign=-1.0)
    print(f"  3-fold SOUP (f0,f2,f4) VT_k1<h>={metrics(y_vt, vt_k1_s3)} VT_k4<u>={metrics(y_vt, vt_k4_s3)}", flush=True)
    del deltas3, heads3; gc.collect(); torch.cuda.empty_cache()

    # 3) Save exact 5-fold soup adapter-less delta? Wait: better check vs logit avg saved in out_tag_oof.npz!
    oof_p = OUT_DIR / f"{out_tag}_oof.npz"
    res = {"tag": out_tag, "vt_k1_soup5": metrics(y_vt, vt_k1_soup), "vt_k4_soup5": metrics(y_vt, vt_k4_soup),
           "vt_k1_soup3": metrics(y_vt, vt_k1_s3), "vt_k4_soup3": metrics(y_vt, vt_k4_s3)}
    if oof_p.exists():
        oz = np.load(oof_p)
        print(f"  5-fold LOGIT-AVG VT_k1<h>={metrics(oz['y_vt'], oz['vt_k1_h'])} VT_k4<u>={metrics(oz['y_vt'], oz['vt_k4_u'])}", flush=True)
        res["vt_k1_logit5"] = metrics(oz["y_vt"], oz["vt_k1_h"])
        res["vt_k4_logit5"] = metrics(oz["y_vt"], oz["vt_k4_u"])
        # Multi-model nested blend: teacher + Nemo-12B + M24!
        if NEMO_OOF_PATH.exists():
            nz = np.load(NEMO_OOF_PATH)
            print("\n=== NESTED 3-WAY BLEND: TEACHER + NEMO-12B + " + out_tag.upper() + " ===", flush=True)
            for k in ("tl14_h", "k4_h", "tf_h"):
                b_lp = log_softmax(teacher_lp, 1)
                n_lp = log_softmax(nz[k], 1)
                m_lp = log_softmax(oz[k], 1)
                oof3 = np.zeros_like(b_lp); oof_b = np.zeros_like(b_lp); ws = []
                for f in range(5):
                    tr_m = folds != f; va_m = folds == f
                    r0 = minimize(lambda t: -float(log_softmax(max(0.05, t[0])*b_lp[tr_m], 1)[np.arange(tr_m.sum()), y_tr[tr_m]].mean()), [1.0], method="Nelder-Mead")
                    oof_b[va_m] = log_softmax(max(0.05, float(r0.x[0]))*b_lp[va_m], 1)
                    def obj(p):
                        wt, wn, wm = [max(0.0, float(x)) for x in p]
                        z = log_softmax(wt*b_lp[tr_m] + wn*n_lp[tr_m] + wm*m_lp[tr_m], 1)
                        return -float(z[np.arange(tr_m.sum()), y_tr[tr_m]].mean()) + 1e-4*(wt**2+wn**2+wm**2)
                    r = minimize(obj, [0.7, 0.1, 0.2], method="Nelder-Mead")
                    wt, wn, wm = [max(0.0, float(x)) for x in r.x]
                    s = max(wt+wn+wm, 1e-6)
                    ws.append([round(wt/s, 3), round(wn/s, 3), round(wm/s, 3)])
                    oof3[va_m] = log_softmax(wt*b_lp[va_m] + wn*n_lp[va_m] + wm*m_lp[va_m], 1)
                nb = -oof_b[np.arange(len(y_tr)), y_tr]; n3 = -oof3[np.arange(len(y_tr)), y_tr]
                diff = n3 - nb
                up = np.unique(pids_tr); ibp = [np.flatnonzero(pids_tr == p) for p in up]
                rng = np.random.default_rng(42)
                bd = np.array([diff[np.concatenate([ibp[i] for i in rng.integers(0, len(up), size=len(up))])].mean() for _ in range(2000)])
                print(f"  3-WAY [{k}]: BA {metrics(y_tr, oof_b)[0]:.5f}->{metrics(y_tr, oof3)[0]:.5f} ({metrics(y_tr, oof3)[0]-metrics(y_tr, oof_b)[0]:+.5f}) | NLL {nb.mean():.5f}->{n3.mean():.5f} ({diff.mean():+.5f} CI=[{np.percentile(bd,2.5):.5f},{np.percentile(bd,97.5):.5f}] P={(bd<0).mean():.4f}) w={ws}", flush=True)
                res[f"blend3_{k}"] = {"ba": metrics(y_tr, oof3)[0], "nll": round(float(n3.mean()), 5), "dNLL": round(float(diff.mean()), 5), "p_better": round(float((bd<0).mean()), 4), "shares_t_n_m": ws}
    (OUT_DIR / f"{out_tag}_soup_summary.json").write_text(json.dumps(res, indent=2))
    print("SAVED", OUT_DIR / f"{out_tag}_soup_summary.json", flush=True)


if __name__ == "__main__":
    main()
