#!/usr/bin/env python3
"""True 5-fold OOF evaluator for One-Stage A/B/C/D Bi-Cluster checkpoints.

Loads base model ONCE in bf16, swaps fold 0..4 LoRA adapters + BiClusterSourceHeads,
computes exact held-out OOF log-probs under k=1, k=4, tl14, tf (for both <host> and <unknown>),
and tests nested 5-fold prompt-grouped blend against `teacher_oof_v1.npz` (0.80507 / 0.55363)
with 2,000x prompt bootstrap!

Usage:
  python3 eval_onestage_5fold.py <model_id> <dir0,dir1,dir2,dir3,dir4> <out_tag>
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
from peft import PeftModel
from safetensors.torch import load_file
from scipy.optimize import minimize
from scipy.sparse.csgraph import connected_components
from scipy.special import log_softmax
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import balanced_accuracy_score, log_loss
from sklearn.metrics.pairwise import cosine_similarity
from transformers import AutoModel, AutoTokenizer
try:
    from transformers import MuseGlimmerForConditionalGeneration
except Exception:
    MuseGlimmerForConditionalGeneration = None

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


class BiClusterSourceHeads(nn.Module):
    def __init__(self, n_layers, hdim, n_sources, n_cls=18, dropout=0.20):
        super().__init__()
        self.eos_norms = nn.ModuleList([nn.LayerNorm(hdim) for _ in range(n_layers)])
        self.mean_norms = nn.ModuleList([nn.LayerNorm(hdim) for _ in range(n_layers)])
        feat_dim = 2 * n_layers * hdim
        self.src_emb = nn.Embedding(n_sources, feat_dim)
        self.drop = nn.Dropout(dropout)
        self.plain = nn.Linear(feat_dim, n_cls)
        self.centered = nn.Linear(feat_dim, n_cls)

    def pool(self, cap, read_layers, spans, block_scale=0.25):
        el, ml = [], []
        for i, li in enumerate(read_layers):
            h = cap[li][0].float()
            el.append(self.eos_norms[i](torch.stack([h[x] for (_, _, x) in spans])))
            ml.append(self.mean_norms[i](torch.stack([h[s:t].mean(0) if t > s else h[x] for (s, t, x) in spans])))
        return torch.cat(el + ml, dim=-1) * block_scale

    def forward(self, Z, cluster_sizes_list, src_ids_t, bessel=True):
        Z_src = Z + self.src_emb(src_ids_t)
        gp = self.plain(self.drop(Z_src))
        zr, elig, off = [], [], 0
        for sz in cluster_sizes_list:
            blk = Z[off:off+sz]; off += sz
            if sz >= 2:
                rel = (blk - blk.mean(0, keepdim=True)) * (math.sqrt(sz / (sz - 1.0)) if bessel else 1.0)
                zr.append(rel); elig.extend([True] * sz)
            else:
                zr.append(torch.zeros_like(blk)); elig.append(False)
        gc_l = self.centered(self.drop(torch.cat(zr, dim=0)))
        return gp, gc_l, torch.tensor(elig, device=Z.device, dtype=torch.bool)


def _layers_of(m):
    if hasattr(m, "layers"): return m.layers
    if hasattr(m, "model") and hasattr(m.model, "layers"): return m.model.layers
    if hasattr(m, "base_model"): return _layers_of(m.base_model.model if hasattr(m.base_model, "model") else m.base_model)
    raise AttributeError(type(m))


def _norm_of(m):
    if hasattr(m, "norm"): return m.norm
    if hasattr(m, "model") and hasattr(m.model, "norm"): return m.model.norm
    if hasattr(m, "base_model"): return _norm_of(m.base_model.model if hasattr(m.base_model, "model") else m.base_model)
    raise AttributeError(type(m))


def metrics_dict(y, lp, labels, l2i):
    lp = log_softmax(lp, 1)
    ba = round(float(balanced_accuracy_score(y, lp.argmax(1))), 5)
    nll = round(float(log_loss(y, np.clip(np.exp(lp), 1e-12, 1.0), labels=list(range(18)))), 5)
    sibs = {}
    for fn, fms in [("gem", ["gemini-3.1-pro-preview","gemini-3.6-flash","gemini-3.7-flash","gemini-3.8-flash"]),
                    ("gpt", ["gpt-5.5","gpt-5.6-luna","gpt-5.6-sol","gpt-5.6-terra","gpt-6-astra"]),
                    ("cla", ["claude-fable-5","claude-opus-4-6","claude-opus-4-8","claude-opus-5","claude-sonnet-5"]),
                    ("glm", ["glm-5.3","glm-5.3-flash"])]:
        fi = [l2i[m] for m in fms]; mk = np.isin(y, fi)
        yf = np.array([fi.index(yy) for yy in y[mk]])
        sibs[fn] = round(float(balanced_accuracy_score(yf, lp[mk][:, fi].argmax(1))), 4)
    return {"ba": ba, "nll": nll, "sib": sibs}


def nested_blend_test(base_lp, cand_lp, y, folds, pids, name):
    base_lp = log_softmax(base_lp, 1); cand_lp = log_softmax(cand_lp, 1)
    oof = np.zeros_like(base_lp); ws = []
    for f in range(5):
        tr = folds != f; va = folds == f
        def obj(p):
            wt, wc = p
            z = log_softmax(wt * base_lp[tr] + wc * cand_lp[tr], 1)
            return -float(z[np.arange(tr.sum()), y[tr]].mean()) + 1e-4 * (wt**2 + wc**2)
        res = minimize(obj, [1.0, 0.05], method="Nelder-Mead")
        wt, wc = float(max(0.0, res.x[0])), float(max(0.0, res.x[1]))
        ws.append(round(wc / max(wt + wc, 1e-6), 4))
        oof[va] = log_softmax(wt * base_lp[va] + wc * cand_lp[va], 1)
    # Also temp-scaled base only for fair NLL comparison
    oof_b = np.zeros_like(base_lp)
    for f in range(5):
        tr = folds != f; va = folds == f
        res = minimize(lambda t: -float(log_softmax(max(0.05, t[0]) * base_lp[tr], 1)[np.arange(tr.sum()), y[tr]].mean()), [1.0], method="Nelder-Mead")
        oof_b[va] = log_softmax(max(0.05, float(res.x[0])) * base_lp[va], 1)
    nb = -oof_b[np.arange(len(y)), y]; nc = -oof[np.arange(len(y)), y]
    diff = nc - nb
    up = np.unique(pids); idx_by_p = [np.flatnonzero(pids == p) for p in up]
    rng = np.random.default_rng(42)
    bd = np.empty(2000)
    for b in range(2000):
        ch = rng.integers(0, len(up), size=len(up))
        sel = np.concatenate([idx_by_p[i] for i in ch])
        bd[b] = diff[sel].mean()
    bb = float(balanced_accuracy_score(y, oof_b.argmax(1)))
    bc = float(balanced_accuracy_score(y, oof.argmax(1)))
    res = {
        "name": name,
        "base_ba": round(bb, 5), "base_nll": round(float(nb.mean()), 5),
        "blend_ba": round(bc, 5), "blend_nll": round(float(nc.mean()), 5),
        "dBA": round(bc - bb, 5), "dNLL": round(float(diff.mean()), 5),
        "ci95": [round(float(np.percentile(bd, 2.5)), 5), round(float(np.percentile(bd, 97.5)), 5)],
        "p_better": round(float((bd < 0).mean()), 4),
        "fold_shares": ws,
    }
    print(f"  BLEND [{name}]: BA {bb:.5f}->{bc:.5f} ({bc-bb:+.5f}) | NLL {nb.mean():.5f}->{nc.mean():.5f} ({diff.mean():+.5f} CI={res['ci95']} P={res['p_better']}) shares={ws}", flush=True)
    return res


def main():
    model_id = sys.argv[1]
    fold_dirs = sys.argv[2].split(",")
    out_tag = sys.argv[3]
    assert len(fold_dirs) == 5, f"Expected 5 comma-sep fold dirs, got {len(fold_dirs)}"
    load_hf_token()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    tr = pd.read_csv("/vol/ntl/data/train.csv", dtype={"id": str})
    tr["text"] = tr["text"].fillna("").astype(str)
    labels = sorted(tr["model"].unique().tolist()); l2i = {l: i for i, l in enumerate(labels)}
    y_tr = np.array([l2i[m] for m in tr["model"]], np.int64)
    pids_tr = tr["prompt_id"].astype(str).to_numpy()
    ids_tr = tr["id"].astype(str).to_numpy()

    tz = np.load(TEACHER_PATH, allow_pickle=True)
    t_id2r = {str(x): i for i, x in enumerate(tz["ids"])}
    perm = [t_id2r[x] for x in ids_tr]
    folds = tz["folds"][perm].astype(np.int64)
    teacher_lp = tz["teacher_lp"][perm].astype(np.float64)
    base_lp = tz["base_lp"][perm].astype(np.float64)

    vt = pd.read_parquet(VAULT_PATH)
    vt["text"] = vt["text"].fillna("").astype(str)
    vpids = sorted(vt["prompt_sha256"].unique())[:60]
    vsub = vt[vt["prompt_sha256"].isin(set(vpids))].reset_index(drop=True)
    y_vt = np.array([l2i[m] for m in vsub["model"]], np.int64)
    g_vt_k1 = np.arange(len(vsub)); g_vt_k4 = build_fixed_k(vsub["prompt_sha256"].tolist(), 4, 99)

    print(f"=== 5-FOLD OOF EVAL [{out_tag}] ({model_id}) ===", flush=True)
    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tok.pad_token_id is None: tok.pad_token = tok.eos_token

    oofs = {k: np.zeros((len(tr), 18), np.float64) for k in ("k1_h", "k1_u", "k4_h", "k4_u", "tl14_h", "tl14_u", "tf_h", "tf_u")}
    vt_oofs = {k: np.zeros((len(vsub), 18), np.float64) for k in ("k1_h", "k4_u")}
    fold_metas = []

    for fi, dname in enumerate(fold_dirs):
        best_dir = ONESTAGE_ROOT / dname / "best"
        meta = json.loads((best_dir / "meta.json").read_text())
        cfg = meta["cfg"]; read_layers = cfg["layers"]; max_pass_len = int(cfg["max_pass_len"])
        print(f"\n--- Fold {fi}: {dname} (saved step={meta.get('step')} key_nll={meta.get('key_nll')}) ---", flush=True)
        fold_metas.append({"fold": fi, "dir": dname, "step": meta.get("step"), "key_nll": meta.get("key_nll")})

        # Fresh backbone load per fold only? Better: reload or merge_and_unload? PeftModel.unload() restores clean base!
        if fi == 0:
            if MuseGlimmerForConditionalGeneration is not None and "Muse-Glimmer" in model_id:
                base = MuseGlimmerForConditionalGeneration.from_pretrained(model_id, dtype=torch.bfloat16, attn_implementation="sdpa", device_map="cuda")
                backbone = base.model.language_model
                if hasattr(base, "lm_head"): base.lm_head = None
            else:
                base = AutoModel.from_pretrained(model_id, dtype=torch.bfloat16, trust_remote_code=True, attn_implementation="sdpa", device_map="cuda")
                backbone = getattr(base, "language_model", base)
            backbone.config.use_cache = False
            hdim = getattr(backbone.config, "hidden_size", None) or getattr(backbone.config.text_config, "hidden_size")
            tok_tr = [tok.encode(t, truncation=True, max_length=max_pass_len, add_special_tokens=False) for t in tr["text"].tolist()]
            tok_vt = [tok.encode(t, truncation=True, max_length=max_pass_len, add_special_tokens=False) for t in vsub["text"].tolist()]

        model = PeftModel.from_pretrained(backbone, str(best_dir / "adapter"), is_trainable=False)
        model.eval()
        sd = load_file(str(best_dir / "heads.safetensors"), device="cuda")
        n_sources = int(sd["src_emb.weight"].shape[0])
        heads = BiClusterSourceHeads(len(read_layers), hdim, n_sources, 18, dropout=0.0).cuda()
        heads.load_state_dict(sd, strict=True)
        heads.eval()

        cap = {}; hooks = []
        l_list = _layers_of(model); norm_m = _norm_of(model)
        for li in read_layers[:-1]:
            def mh(k): return lambda m, i, o: cap.__setitem__(k, o[0] if isinstance(o, (tuple, list)) else o)
            hooks.append(l_list[li - 1].register_forward_hook(mh(li)))
        last_m = norm_m if read_layers[-1] == len(l_list) else l_list[read_layers[-1] - 1]
        hooks.append(last_m.register_forward_hook(lambda m, i, o: cap.__setitem__(read_layers[-1], o[0] if isinstance(o, (tuple, list)) else o)))

        @torch.no_grad()
        def eval_group(idxs, groups, toks_all, src_tok_id=1):
            global _CURRENT_MASK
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
                model(input_ids=torch.tensor([ids], device="cuda", dtype=torch.long),
                      position_ids=torch.tensor([pos], device="cuda", dtype=torch.long), use_cache=False)
                Z = heads.pool(cap, read_layers, spans, block_scale=cfg["block_scale"])
                gp, gc_l, elig = heads(Z, csz, torch.full((len(ridx),), src_tok_id, device="cuda", dtype=torch.long))
                gpn, gcn, en = gp.float().cpu().numpy(), gc_l.float().cpu().numpy(), elig.cpu().numpy()
                for r, gi in enumerate(ridx): lp[gi] = 0.5 * (gpn[r] + gcn[r]) if en[r] else gpn[r]
            return log_softmax(lp[idxs], 1)

        tei = np.flatnonzero(folds == fi)
        g_k1 = np.arange(len(tr))
        g_k4 = np.zeros(len(tr), np.int64)
        for li, gi in zip(build_fixed_k([pids_tr[i] for i in tei], 4, 99), tei): g_k4[gi] = li
        g_tl = np.zeros(len(tr), np.int64)
        for li, gi in zip(build_testlike([pids_tr[i] for i in tei], 2026), tei): g_tl[gi] = li
        g_tf = np.zeros(len(tr), np.int64)
        for li, gi in zip(build_tfidf([tr["text"].iloc[i] for i in tei], 0.22), tei): g_tf[gi] = li

        for nm, gg in [("k1", g_k1), ("k4", g_k4), ("tl14", g_tl), ("tf", g_tf)]:
            oofs[f"{nm}_h"][tei] = eval_group(tei, gg, tok_tr, src_tok_id=1)
            oofs[f"{nm}_u"][tei] = eval_group(tei, gg, tok_tr, src_tok_id=0)
        vt_oofs["k1_h"] += eval_group(np.arange(len(vsub)), g_vt_k1, tok_vt, src_tok_id=1) / 5.0
        vt_oofs["k4_u"] += eval_group(np.arange(len(vsub)), g_vt_k4, tok_vt, src_tok_id=0) / 5.0
        print(f"  f{fi} tl14<h>={metrics_dict(y_tr[tei], oofs['tl14_h'][tei], labels, l2i)['ba']} tf<h>={metrics_dict(y_tr[tei], oofs['tf_h'][tei], labels, l2i)['ba']}", flush=True)

        for hk in hooks: hk.remove()
        backbone = model.unload()
        del model, heads, sd
        gc.collect(); torch.cuda.empty_cache()

    print("\n=== FULL 5-FOLD OOF SUMMARY ===", flush=True)
    summary = {"tag": out_tag, "model_id": model_id, "folds": fold_metas, "elapsed_s": round(time.time() - t0, 1), "metrics": {}, "blends": {}}
    for k, arr in oofs.items():
        m = metrics_dict(y_tr, arr, labels, l2i)
        summary["metrics"][k] = m
        print(f"  TR {k:6s}: BA={m['ba']:.5f} NLL={m['nll']:.5f} sib={m['sib']}", flush=True)
    for k, arr in vt_oofs.items():
        m = metrics_dict(y_vt, arr, labels, l2i)
        summary["metrics"][f"vt_{k}"] = m
        print(f"  VT {k:6s}: BA={m['ba']:.5f} NLL={m['nll']:.5f} sib={m['sib']}", flush=True)

    print("\n=== NESTED BLEND vs TEACHER_OOF_V1 (0.80507 / 0.55363) ===", flush=True)
    for k in ("k1_h", "k4_h", "tl14_h", "tl14_u", "tf_h"):
        summary["blends"][k] = nested_blend_test(teacher_lp, oofs[k], y_tr, folds, pids_tr, f"teacher+{k}")

    np.savez(f"/tmp/{out_tag}_oof.npz", y=y_tr, ids=ids_tr, folds=folds, pids=pids_tr, labels=np.array(labels),
             **oofs, vt_k1_h=vt_oofs["k1_h"], vt_k4_u=vt_oofs["k4_u"], y_vt=y_vt)
    (OUT_DIR / f"{out_tag}_oof.npz").write_bytes(Path(f"/tmp/{out_tag}_oof.npz").read_bytes())
    (OUT_DIR / f"{out_tag}_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\nSAVED {OUT_DIR / f'{out_tag}_summary.json'}", flush=True)


if __name__ == "__main__":
    main()
