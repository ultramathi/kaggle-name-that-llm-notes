#!/usr/bin/env python3
"""True 5-fold OOF evaluator for One-Stage within-family specialists (bicl_family format).

Loads base model ONCE in bf16, swaps fold 0..4 LoRA adapters + K-class BiClusterSourceHeads,
computes exact held-out OOF log-probs (plain AND cent + multi mask) under k=1, k=4, tl14, tf
for BOTH <host> (src=1) and <unknown> (src=0), saves /vol/ntl/reports/onestage_5fold/{tag}_oof.npz,
and runs nested 5-fold CV testing bicl_family merge on top of teacher + muse_8L + m24 + nemo.

Usage:
  python3 eval_specialist_5fold.py <model_id> <family> <d0,d1,d2,d3,d4> <out_tag>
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
OUT_DIR = Path("/vol/ntl/reports/onestage_5fold")
TEACHER_PATH = Path("/vol/ntl/candidates/teacher_oof_v1.npz")
COMP_TRAIN = Path("/vol/ntl/data/train.csv")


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
    def __init__(self, n_layers, hdim, n_sources, n_cls, dropout=0.0):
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
                zr.append(torch.zeros_like(blk)); elig.extend([False] * sz)
        gc_l = self.centered(self.drop(torch.cat(zr, dim=0)))
        return gp, gc_l, torch.tensor(elig, device=Z.device, dtype=torch.bool)


def merge_fam_logp(base_lp, fam_idx, sp_plain, sp_cent, sp_multi, fam_mask, lam, twin):
    z = sp_plain + twin * np.where(sp_multi[:, None], sp_cent, 0.0)
    z = log_softmax(z, 1)
    logP = log_softmax(base_lp, 1)
    fam = logP[:, fam_idx]
    mass = np.log(np.maximum(np.exp(fam).sum(1, keepdims=True), 1e-15))
    new = (1.0 - lam) * (fam - mass) + lam * z
    new = mass + log_softmax(new, 1)
    out = logP.copy()
    rows = np.flatnonzero(fam_mask)
    out[np.ix_(rows, fam_idx)] = new[rows]
    return log_softmax(out, 1)


def main():
    model_id, fam, dirs_s, out_tag = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
    fold_names = dirs_s.split(",")
    assert len(fold_names) == 5, fold_names
    t0 = time.time()
    load_hf_token()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    tr = pd.read_csv(COMP_TRAIN, dtype={"id": str})
    tr["text"] = tr["text"].fillna("").astype(str)
    # Load folds aligned to teacher_oof_v1.npz
    tz = np.load(TEACHER_PATH, allow_pickle=True)
    all_labels = [str(x) for x in tz["labels"]]
    all_l2i = {l: i for i, l in enumerate(all_labels)}
    t_ids = tz["ids"].astype(str)
    tr_map = {str(x): i for i, x in enumerate(tr["id"].astype(str))}
    order = [tr_map[x] for x in t_ids]
    tr = tr.iloc[order].reset_index(drop=True)
    folds = tz["folds"]
    teacher_lp = tz["teacher_lp"].astype(np.float64)
    y_all = np.array([all_l2i[m] for m in tr["model"]], np.int64)
    assert np.array_equal(y_all, tz["y"]), "y mismatch vs teacher_oof_v1!"
    pids_all = tr["prompt_id"].to_numpy()
    ids_all = tr["id"].astype(str).to_numpy()

    m0 = json.loads((ONESTAGE_ROOT / fold_names[0] / "best/meta.json").read_text())
    fam_labels = list(m0["labels"])
    fam_idx = [all_l2i[l] for l in fam_labels]
    fam_l2i = {l: i for i, l in enumerate(fam_labels)}
    K = len(fam_labels)
    cfg = m0["cfg"]
    print(f"=== EVAL SPECIALIST {out_tag} ({fam}, K={K}: {fam_labels}) ===", flush=True)

    tok = AutoTokenizer.from_pretrained(model_id)
    tok_tr = [tok.encode(t, truncation=True, max_length=cfg["max_pass_len"], add_special_tokens=False) for t in tr["text"]]

    # Load base model ONCE
    if "Muse" in model_id and MuseGlimmerForConditionalGeneration is not None:
        fm = MuseGlimmerForConditionalGeneration.from_pretrained(model_id, torch_dtype=torch.bfloat16, device_map={"": 0})
        backbone = fm.model.language_model
        del fm
        torch.cuda.empty_cache()
    else:
        backbone = AutoModel.from_pretrained(model_id, torch_dtype=torch.bfloat16, device_map={"": 0})
    backbone.eval()

    modes = ["k1_h", "k1_u", "k4_h", "k4_u", "tl14_h", "tl14_u", "tf_h", "tf_u"]
    N = len(tr)
    sp_plain = {m: np.zeros((N, K), np.float64) for m in modes}
    sp_cent = {m: np.zeros((N, K), np.float64) for m in modes}
    sp_multi = {m: np.zeros(N, bool) for m in modes}
    read_layers = cfg["layers"]

    for fi, fn in enumerate(fold_names):
        best_dir = ONESTAGE_ROOT / fn / "best"
        meta = json.loads((best_dir / "meta.json").read_text())
        assert meta["labels"] == fam_labels, (fn, meta["labels"])
        # Copy adapter + heads to /tmp for fast I/O
        tmp_ad = Path(f"/tmp/evsp_{fi}_ad")
        os.system(f"rm -rf {tmp_ad} && cp -r {best_dir / 'adapter'} {tmp_ad}")
        tmp_h = Path(f"/tmp/evsp_{fi}_heads.safetensors")
        tmp_h.write_bytes((best_dir / "heads.safetensors").read_bytes())

        model = PeftModel.from_pretrained(backbone, str(tmp_ad), is_trainable=False)
        model.eval()
        sd = load_file(str(tmp_h), device="cuda")
        hdim = sd["eos_norms.0.weight"].shape[0]
        n_src = sd["src_emb.weight"].shape[0]
        heads = BiClusterSourceHeads(len(read_layers), hdim, n_src, K, dropout=0.0).cuda()
        heads.load_state_dict(sd); heads.eval()

        # locate layers
        lm = model.base_model.model
        while not hasattr(lm, "layers"):
            lm = lm.model if hasattr(lm, "model") else lm.language_model
        layers = lm.layers
        cap = {}
        hooks = [layers[li - 1].register_forward_hook(lambda m, i, o, li=li: cap.__setitem__(li, (o[0] if isinstance(o, tuple) else o).detach())) for li in read_layers]

        @torch.no_grad()
        def eval_group(idxs, groups, src_tok_id):
            global _CURRENT_MASK
            pl = np.zeros((len(idxs), K), np.float64)
            ct = np.zeros((len(idxs), K), np.float64)
            mu = np.zeros(len(idxs), bool)
            loc_map = {gi: li for li, gi in enumerate(idxs)}
            by_g = defaultdict(list)
            for gi in idxs: by_g[int(groups[gi])].append(int(gi))
            clusters = []
            for mem in by_g.values():
                for j in range(0, len(mem), 4):
                    clusters.append(mem[j:j+4])
            # pack up to 3400 tok
            packs, cur, cur_t = [], [], 0
            for cl in clusters:
                est = 25 + sum(len(tok_tr[gi]) + 10 for gi in cl)
                if cur and cur_t + est > 3400:
                    packs.append(cur); cur, cur_t = [], 0
                cur.append(cl); cur_t += est
            if cur: packs.append(cur)
            for pack in packs:
                ids, pos, spans, bounds, csz, ridx = [], [], [], [], [], []
                for cl in pack:
                    ci, cs = build_cluster_seq(cfg, [tok_tr[gi] for gi in cl])
                    off = len(ids); bounds.append((off, off + len(ci)))
                    spans += [(s + off, e + off, x + off) for (s, e, x) in cs]
                    ids += ci; pos += list(range(len(ci))); csz.append(len(cl)); ridx.extend(cl)
                L = len(ids); m = torch.zeros(L, L, dtype=torch.bool)
                for a, b in bounds: m[a:b, a:b] = True
                _CURRENT_MASK = m[None, None]; cap.clear()
                model(input_ids=torch.tensor([ids], device="cuda", dtype=torch.long),
                      position_ids=torch.tensor([pos], device="cuda", dtype=torch.long), use_cache=False)
                _CURRENT_MASK = None
                Z = heads.pool(cap, read_layers, spans, block_scale=cfg["block_scale"])
                gp, gc_l, elig = heads(Z, csz, torch.full((len(ridx),), src_tok_id, device="cuda", dtype=torch.long))
                gpn = log_softmax(gp.float().cpu().numpy(), 1)
                gcn = log_softmax(gc_l.float().cpu().numpy(), 1)
                en = elig.cpu().numpy()
                for r, gi in enumerate(ridx):
                    li = loc_map[gi]
                    pl[li] = gpn[r]; ct[li] = gcn[r]; mu[li] = bool(en[r])
            return pl, ct, mu

        tei = np.flatnonzero(folds == fi)
        g_k1 = np.arange(N)
        g_k4 = np.zeros(N, np.int64)
        for li, gi in zip(build_fixed_k([pids_all[i] for i in tei], 4, 99), tei): g_k4[gi] = li
        g_tl = np.zeros(N, np.int64)
        for li, gi in zip(build_testlike([pids_all[i] for i in tei], 2026), tei): g_tl[gi] = li
        g_tf = np.zeros(N, np.int64)
        for li, gi in zip(build_tfidf([tr["text"].iloc[i] for i in tei], 0.22), tei): g_tf[gi] = li

        for nm, gg in [("k1", g_k1), ("k4", g_k4), ("tl14", g_tl), ("tf", g_tf)]:
            for sk, sid in [("h", 1), ("u", 0)]:
                pl, ct, mu = eval_group(tei, gg, sid)
                mk = f"{nm}_{sk}"
                sp_plain[mk][tei] = pl; sp_cent[mk][tei] = ct; sp_multi[mk][tei] = mu

        # standalone within-family check
        fmask = np.isin(y_all[tei], fam_idx)
        fy = np.array([fam_l2i[all_labels[y_all[i]]] for i in tei[fmask]], np.int64)
        fk4 = log_softmax(sp_plain["k4_h"][tei[fmask]] + sp_cent["k4_h"][tei[fmask]], 1)
        fk1 = sp_plain["k1_h"][tei[fmask]]
        print(f"  f{fi}: K={K} within-fam k1=({balanced_accuracy_score(fy, fk1.argmax(1)):.4f},{log_loss(fy, np.exp(fk1), labels=list(range(K))):.4f}) "
              f"k4=({balanced_accuracy_score(fy, fk4.argmax(1)):.4f},{log_loss(fy, np.exp(fk4), labels=list(range(K))):.4f})", flush=True)

        for hk in hooks: hk.remove()
        backbone = model.unload()
        del model, heads, sd
        os.system(f"rm -rf {tmp_ad} {tmp_h}")
        gc.collect(); torch.cuda.empty_cache()

    # Save raw specialist OOFs (plain, cent, multi for all modes)
    out_npz = Path(f"/tmp/{out_tag}_oof.npz")
    save_kw = dict(y=y_all, ids=ids_all, folds=folds, pids=pids_all, fam_labels=np.array(fam_labels), fam_idx=np.array(fam_idx))
    for m in modes:
        save_kw[f"{m}_plain"] = sp_plain[m].astype(np.float32)
        save_kw[f"{m}_cent"] = sp_cent[m].astype(np.float32)
        save_kw[f"{m}_multi"] = sp_multi[m]
    np.savez(out_npz, **save_kw)
    (OUT_DIR / f"{out_tag}_oof.npz").write_bytes(out_npz.read_bytes())

    # Evaluate true within-family standalone AND bicl_family merge on teacher+muse8L+m24+nemo
    fmask_all = np.isin(y_all, fam_idx)
    fy_all = np.array([fam_l2i[all_labels[y_all[i]]] for i in np.flatnonzero(fmask_all)], np.int64)
    summary = {"tag": out_tag, "family": fam, "fam_labels": fam_labels, "elapsed_s": round(time.time() - t0, 1), "within_fam": {}, "merge_eval": {}}
    print(f"\n=== WITHIN-FAMILY 5-FOLD OOF ({out_tag}, {fmask_all.sum()} rows) ===", flush=True)
    for m in modes:
        for tw in ([0.0] if m.startswith("k1") else [0.15, 1.0]):
            z = log_softmax(sp_plain[m] + tw * np.where(sp_multi[m][:, None], sp_cent[m], 0.0), 1)[fmask_all]
            ba = balanced_accuracy_score(fy_all, z.argmax(1))
            nll = log_loss(fy_all, np.exp(z), labels=list(range(K)))
            summary["within_fam"][f"{m}_tw{tw}"] = {"ba": round(float(ba), 5), "nll": round(float(nll), 5)}
            print(f"  {m:6s} tw={tw:.2f}: BA={ba:.5f} NLL={nll:.5f}", flush=True)

    # Check merge on top of existing 4-way stack (T + muse_8L + m24 + nemo8L)
    def load_o(nm, key):
        p = OUT_DIR / f"{nm}_oof.npz"
        return np.load(p)[key].astype(np.float64) if p.exists() else None
    m8_k4 = load_o("onestage_muse30b_8L_5fold", "k4_h")
    m24_k4 = load_o("onestage_m24_5fold", "k4_h")
    nem_k4 = load_o("onestage_nemo12b_8L_5fold", "k4_h")
    if m8_k4 is not None and m24_k4 is not None and nem_k4 is not None:
        base_k4 = log_softmax(0.45 * teacher_lp + 0.35 * m8_k4 + 0.11 * m24_k4 + 0.09 * nem_k4, 1)
        b_ba = balanced_accuracy_score(y_all, base_k4.argmax(1))
        b_nll = log_loss(y_all, np.exp(base_k4), labels=list(range(18)))
        print(f"\n=== BICL_FAMILY MERGE ON 4-WAY k4_h (BASE: BA={b_ba:.5f} NLL={b_nll:.5f}) ===", flush=True)
        for tw in [0.15, 1.0]:
            for lam in [0.0, 0.10, 0.20, 0.30, 0.40, 0.50, 0.65, 0.80, 1.0]:
                # Exact min_fam_mass=0.06 gate using teacher_lp
                tp = np.exp(log_softmax(teacher_lp, 1))
                gate = tp[:, fam_idx].sum(1) >= 0.06
                out = merge_fam_logp(base_k4, fam_idx, sp_plain["k4_h"], sp_cent["k4_h"], sp_multi["k4_h"], gate, lam, tw)
                ba = balanced_accuracy_score(y_all, out.argmax(1))
                nll = log_loss(y_all, np.exp(out), labels=list(range(18)))
                summary["merge_eval"][f"tw{tw}_lam{lam}"] = {"ba": round(float(ba), 5), "nll": round(float(nll), 5), "gate_n": int(gate.sum())}
                if lam in (0.0, 0.20, 0.30, 0.40, 0.50, 0.65, 1.0):
                    print(f"  tw={tw:.2f} lam={lam:.2f} (gate={int(gate.sum())}/{N}): BA={ba:.5f} ({(ba-b_ba)*100:+.3f}pp) NLL={nll:.5f} ({nll-b_nll:+.5f})", flush=True)

    (OUT_DIR / f"{out_tag}_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\nSAVED {OUT_DIR / f'{out_tag}_summary.json'}", flush=True)


if __name__ == "__main__":
    main()
