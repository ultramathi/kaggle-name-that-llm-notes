#!/usr/bin/env python3
"""GPT-6.3-max Component-Wise WiSE-FT (H0..H5) + Layer-Wise Alpha + Vault [:30] vs [30:60] Check.

Caches backbone activations once per backbone alpha -> evaluates H0..H5 in <5s!
Also evaluates layer-wise alpha (Conservative 0/0.15/0.35, Moderate 0.10/0.25/0.45, Aggressive 0.15/0.35/0.60)
and explicitly reconciles the vpids[:30] (540 rows) vs vpids[30:60] (540 rows) vault split!

Usage: python3 ntl_wiseft_head_and_layer_sweep.py <s1_tag> <s1_sub> <s2_tag> [fold=0]
"""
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
from safetensors.torch import load_file
from scipy.special import log_softmax
from sklearn.metrics import balanced_accuracy_score, log_loss
from transformers import AutoModel, AutoTokenizer

torch.backends.cuda.enable_cudnn_sdp(False)
torch.backends.cuda.enable_flash_sdp(False)
torch.backends.cuda.enable_mem_efficient_sdp(False)
torch.backends.cuda.enable_math_sdp(True)

_ORIG_SDPA = F.scaled_dot_product_attention
_CURRENT_MASK = None


def _bi_sdpa(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False, **kw):
    if _CURRENT_MASK is not None:
        return _ORIG_SDPA(q, k, v, attn_mask=_CURRENT_MASK, dropout_p=0.0, is_causal=False, **kw)
    return _ORIG_SDPA(q, k, v, attn_mask=attn_mask, dropout_p=dropout_p, is_causal=is_causal, **kw)


F.scaled_dot_product_attention = _bi_sdpa
torch.nn.functional.scaled_dot_product_attention = _bi_sdpa

OUT = Path("/vol/ntl/reports/wiseft_diag")
VAULT_PATH = Path("/vol/ntl/stage1_pools/raw/validation_vault_2700.parquet")
TEACHER_PATH = Path("/vol/ntl/candidates/teacher_oof_v1.npz")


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


def pack_groups(idxs, groups, toks, max_k=4, pack_tokens=4096):
    by_g = defaultdict(list)
    for i in idxs: by_g[str(groups[i])].append(int(i))
    clusters = [mem[j:j+max_k] for mem in by_g.values() for j in range(0, len(mem), max_k)]
    packs, cur, cur_t = [], [], 0
    for cl in clusters:
        est = 25 + sum(len(toks[i]) + 10 for i in cl)
        if cur and cur_t + est > pack_tokens: packs.append(cur); cur, cur_t = [], 0
        cur.append(cl); cur_t += est
    if cur: packs.append(cur)
    return packs


def _layers_of(m):
    return m.layers if hasattr(m, "layers") else m.model.layers


def _norm_of(m):
    return m.norm if hasattr(m, "norm") else m.model.norm


def find_module(backbone, name):
    for cand in [name, name.replace("language_model.", ""), f"model.{name}"]:
        try:
            cur = backbone
            for part in cand.split("."):
                cur = cur[int(part)] if part.isdigit() else getattr(cur, part)
            return cur
        except Exception:
            continue
    raise KeyError(name)


def load_deltas(ad_dir, tag):
    tmp_p = Path(f"/tmp/wfc_{tag}_{os.getpid()}.safetensors")
    tmp_p.write_bytes((ad_dir / "adapter_model.safetensors").read_bytes())
    cfg = json.loads((ad_dir / "adapter_config.json").read_text())
    sc = float(cfg["lora_alpha"]) / float(cfg["r"])
    sd = load_file(str(tmp_p), device="cpu")
    A, B = {}, {}
    for k, v in sd.items():
        kk = k
        for pref in ("base_model.model.", "base_model."):
            if kk.startswith(pref): kk = kk[len(pref):]
        if ".lora_A." in kk: A[kk.split(".lora_A.")[0]] = v
        elif ".lora_B." in kk: B[kk.split(".lora_B.")[0]] = v
    return {m: (sc, A[m].float(), B[m].float()) for m in A if m in B}


def layer_idx_of(mod_name):
    parts = mod_name.split(".")
    for i, p in enumerate(parts):
        if p == "layers" and i + 1 < len(parts) and parts[i + 1].isdigit():
            return int(parts[i + 1])
    return 0


def met(logits, y):
    lp = log_softmax(logits, 1)
    return (round(float(balanced_accuracy_score(y, lp.argmax(1))), 5),
            round(float(log_loss(y, np.clip(np.exp(lp), 1e-12, 1.0), labels=list(range(18)))), 5))


def main():
    s1_tag, s1_sub, s2_tag = sys.argv[1], sys.argv[2], sys.argv[3]
    fold = int(sys.argv[4]) if len(sys.argv) > 4 else 0
    s1_dir = Path("/vol/ntl/stage1_ckpts") / s1_tag / s1_sub
    s2_dir = Path("/vol/ntl/spot_ckpts_v2") / s2_tag / f"fold_{fold}"
    meta = json.loads((s1_dir / "meta.json").read_text())
    model_id, cfg, labels = meta["model_id"], meta["cfg"], meta["labels"]
    l2i = {l: i for i, l in enumerate(labels)}
    read_layers, max_pass_len = cfg["layers"], int(cfg["max_pass_len"])

    tr = pd.read_csv("/vol/ntl/data/train.csv", dtype={"id": str})
    tr["text"] = tr["text"].fillna("").astype(str)
    y_tr = np.array([l2i[m] for m in tr["model"]], np.int64)
    tz = np.load(TEACHER_PATH, allow_pickle=True)
    tid = {str(x): i for i, x in enumerate(tz["ids"])}
    folds = tz["folds"][[tid[x] for x in tr["id"].to_numpy()]].astype(np.int64)
    tei = np.flatnonzero(folds == fold)

    vt = pd.read_parquet(VAULT_PATH)
    vt["text"] = vt["text"].fillna("").astype(str)
    vpids = sorted(vt["prompt_sha256"].unique())
    v0 = vt[vt["prompt_sha256"].isin(set(vpids[:30]))].reset_index(drop=True)
    v1 = vt[vt["prompt_sha256"].isin(set(vpids[30:60]))].reset_index(drop=True)
    vsub = pd.concat([v0, v1], ignore_index=True)
    y_vt = np.array([l2i[m] for m in vsub["model"]], np.int64)
    n_v0 = len(v0)

    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tok.pad_token_id is None: tok.pad_token = tok.eos_token
    tok_tr = [tok.encode(t, truncation=True, max_length=max_pass_len, add_special_tokens=False) for t in tr["text"].tolist()]
    tok_vt = [tok.encode(t, truncation=True, max_length=max_pass_len, add_special_tokens=False) for t in vsub["text"].tolist()]

    g_tr_tl = np.zeros(len(tr), np.int64)
    for li, gi in zip(build_testlike([tr["prompt_id"].iloc[i] for i in tei], 2026 + fold), tei): g_tr_tl[gi] = li
    g_vt_k1 = np.arange(len(vsub))
    g_vt_k4 = build_fixed_k(vsub["prompt_sha256"].tolist(), 4, 99)

    base = AutoModel.from_pretrained(model_id, dtype=torch.bfloat16, trust_remote_code=True, attn_implementation="sdpa", device_map="cuda").eval()
    backbone = getattr(base, "language_model", base)
    backbone.config.use_cache = False
    n_tot_layers = len(_layers_of(backbone))

    d1 = load_deltas(s1_dir / "adapter", "s1")
    d2 = load_deltas(s2_dir / "adapter", "s2")
    all_mods = sorted(set(d1) | set(d2))
    W0, mods, d1g, d2g, lidx = {}, {}, {}, {}, {}
    for mn in all_mods:
        md = find_module(backbone, mn); mods[mn] = md; W0[mn] = md.weight.data.clone(); lidx[mn] = layer_idx_of(mn)
        if mn in d1: d1g[mn] = (d1[mn][0] * (d1[mn][2].cuda() @ d1[mn][1].cuda())).to(W0[mn].dtype)
        if mn in d2: d2g[mn] = (d2[mn][0] * (d2[mn][2].cuda() @ d2[mn][1].cuda())).to(W0[mn].dtype)

    Path("/tmp/wfc_h1.st").write_bytes((s1_dir / "heads.safetensors").read_bytes())
    Path("/tmp/wfc_h2.st").write_bytes((s2_dir / "heads.safetensors").read_bytes())
    h1 = load_file("/tmp/wfc_h1.st", device="cuda")
    h2 = load_file("/tmp/wfc_h2.st", device="cuda")

    cap = {}
    ll = _layers_of(backbone); nm = _norm_of(backbone)
    for li in read_layers[:-1]:
        ll[li - 1].register_forward_hook(lambda m, i, o, k=li: cap.__setitem__(k, o[0] if isinstance(o, (tuple, list)) else o))
    last_m = nm if read_layers[-1] == len(ll) else ll[read_layers[-1] - 1]
    last_m.register_forward_hook(lambda m, i, o: cap.__setitem__(read_layers[-1], o[0] if isinstance(o, (tuple, list)) else o))

    def set_backbone(alpha_fn):
        with torch.no_grad():
            for mn in all_mods:
                a = alpha_fn(lidx[mn])
                w = W0[mn].float()
                if mn in d1g and (1.0 - a) > 0: w.add_(d1g[mn].float(), alpha=(1.0 - a))
                if mn in d2g and a > 0: w.add_(d2g[mn].float(), alpha=a)
                mods[mn].weight.data.copy_(w.to(W0[mn].dtype))

    @torch.no_grad()
    def extract_raw(idxs, groups, toks):
        global _CURRENT_MASK
        packs = pack_groups(idxs, groups, toks, max_k=4, pack_tokens=4096)
        raw = {}  # gi -> (eos_list[L,H], mean_list[L,H], cl_members)
        for pk in packs:
            ids, pos, spans, bounds, ridx, csz = [], [], [], [], [], []
            for cl in pk:
                ci, cs = build_cluster_seq(cfg, [toks[i] for i in cl])
                off = len(ids); bounds.append((off, off + len(ci)))
                spans += [(s + off, e + off, x + off) for (s, e, x) in cs]
                ids += ci; pos += list(range(len(ci))); ridx.extend(cl); csz.append(len(cl))
            L = len(ids); m = torch.zeros(L, L, dtype=torch.bool)
            for a, b in bounds: m[a:b, a:b] = True
            _CURRENT_MASK = torch.zeros((1, 1, L, L), dtype=torch.bfloat16, device="cuda").masked_fill_(~m[None, None].cuda(), float("-inf"))
            cap.clear()
            backbone(input_ids=torch.tensor([ids], device="cuda", dtype=torch.long),
                     position_ids=torch.tensor([pos], device="cuda", dtype=torch.long), use_cache=False)
            E_all = [cap[li][0].float() for li in read_layers]
            off = 0
            for cl in pk:
                sz = len(cl)
                for r in range(sz):
                    s, e, x = spans[off + r]
                    eu = torch.stack([h[x] for h in E_all]).cpu()
                    mu = torch.stack([h[s:e].mean(0) if e > s else h[x] for h in E_all]).cpu()
                    raw[cl[r]] = (eu, mu, cl)
                off += sz
        return raw

    def eval_head_cfg(raw, idxs, y_all, a_norm, a_plain, a_cent, slice_mask=None):
        # Mix norms with a_norm, plain linear with a_plain, centered linear with a_cent!
        nL = len(read_layers)
        ew = [(1 - a_norm) * h1[f"eos_norms.{i}.weight"] + a_norm * h2[f"eos_norms.{i}.weight"] for i in range(nL)]
        eb = [(1 - a_norm) * h1[f"eos_norms.{i}.bias"] + a_norm * h2[f"eos_norms.{i}.bias"] for i in range(nL)]
        mw = [(1 - a_norm) * h1[f"mean_norms.{i}.weight"] + a_norm * h2[f"mean_norms.{i}.weight"] for i in range(nL)]
        mb = [(1 - a_norm) * h1[f"mean_norms.{i}.bias"] + a_norm * h2[f"mean_norms.{i}.bias"] for i in range(nL)]
        pw = (1 - a_plain) * h1["plain.weight"] + a_plain * h2["plain.weight"]
        pb = (1 - a_plain) * h1["plain.bias"] + a_plain * h2["plain.bias"]
        cw = (1 - a_cent) * h1["centered.weight"] + a_cent * h2["centered.weight"]
        cb = (1 - a_cent) * h1["centered.bias"] + a_cent * h2["centered.bias"]
        def pool_one(eu, mu):
            eu, mu = eu.cuda(), mu.cuda()
            el = [F.layer_norm(eu[i], (eu.shape[-1],), ew[i], eb[i]) for i in range(nL)]
            ml = [F.layer_norm(mu[i], (mu.shape[-1],), mw[i], mb[i]) for i in range(nL)]
            return torch.cat(el + ml, dim=-1) * cfg["block_scale"]
        Z_map = {gi: pool_one(raw[gi][0], raw[gi][1]) for gi in idxs}
        out = np.zeros((len(idxs), 18), np.float64)
        for pos, gi in enumerate(idxs):
            cl = raw[gi][2]
            z = Z_map[gi]
            gp = F.linear(z, pw, pb)
            if len(cl) >= 2:
                zm = torch.stack([Z_map[c] for c in cl]).mean(0)
                rel = (z - zm) * math.sqrt(len(cl) / (len(cl) - 1.0))
                gc = F.linear(rel, cw, cb)
                out[pos] = (0.5 * (gp + gc)).cpu().numpy()
            else:
                out[pos] = gp.cpu().numpy()
        if slice_mask is not None:
            return met(out[slice_mask], y_all[idxs][slice_mask])
        return met(out, y_all[idxs])

    # [0] Reconcile [:30] vs [30:60] at alpha=0.0 (S1) and alpha=0.25!
    configs = [
        ("UNIF_0.00_S1", lambda l: 0.00, [(0.00, 0.00, 0.00)]),
        ("UNIF_0.25_H0_ctrl", lambda l: 0.25, [
            (0.25, 0.25, 0.25),  # H0 control
            (0.25, 0.50, 0.25),  # H1
            (0.25, 0.25, 0.00),  # H2
            (0.25, 0.50, 0.00),  # H3 (GPT-max favorite!)
            (0.25, 0.50, 0.50),  # H4
            (0.25, 0.00, 0.25),  # H5
        ]),
        ("UNIF_0.50", lambda l: 0.50, [(0.50, 0.50, 0.50), (0.50, 0.50, 0.25), (0.50, 0.75, 0.25)]),
        ("LAYER_CONS_0_15_35", lambda l: 0.00 if l < n_tot_layers/3 else (0.15 if l < 2*n_tot_layers/3 else 0.35), [(0.25, 0.25, 0.25), (0.25, 0.50, 0.25)]),
        ("LAYER_MOD_10_25_45", lambda l: 0.10 if l < n_tot_layers/3 else (0.25 if l < 2*n_tot_layers/3 else 0.45), [(0.25, 0.25, 0.25), (0.25, 0.50, 0.25)]),
        ("LAYER_AGG_15_35_60", lambda l: 0.15 if l < n_tot_layers/3 else (0.35 if l < 2*n_tot_layers/3 else 0.60), [(0.35, 0.50, 0.25), (0.50, 0.50, 0.50)]),
    ]
    res = {}
    m0 = np.arange(len(vsub)) < n_v0
    m1 = ~m0
    for name, afn, hcfgs in configs:
        t0 = time.time()
        set_backbone(afn)
        r_tl = extract_raw(tei, g_tr_tl, tok_tr)
        r_k1 = extract_raw(np.arange(len(vsub)), g_vt_k1, tok_vt)
        r_k4 = extract_raw(np.arange(len(vsub)), g_vt_k4, tok_vt)
        print(f"\n[{name}] extracted in {time.time()-t0:.1f}s", flush=True)
        res[name] = []
        for (an, ap, ac) in hcfgs:
            m_tl = eval_head_cfg(r_tl, tei, y_tr, an, ap, ac)
            m_k1 = eval_head_cfg(r_k1, np.arange(len(vsub)), y_vt, an, ap, ac)
            m_k4 = eval_head_cfg(r_k4, np.arange(len(vsub)), y_vt, an, ap, ac)
            m_v0 = eval_head_cfg(r_k4, np.arange(len(vsub)), y_vt, an, ap, ac, slice_mask=m0)
            m_v1 = eval_head_cfg(r_k4, np.arange(len(vsub)), y_vt, an, ap, ac, slice_mask=m1)
            row = {"norm": an, "plain": ap, "cent": ac, "tr_tl14": m_tl, "vt_k1": m_k1, "vt_k4": m_k4, "vt_p0_30": m_v0, "vt_p30_60": m_v1}
            res[name].append(row)
            print(f"  n={an:.2f} p={ap:.2f} c={ac:.2f} | TR_tl14={m_tl} | VT_k1={m_k1} VT_k4={m_k4} ([:30]={m_v0} [30:60]={m_v1})", flush=True)

    out_p = OUT / f"component_layer_{s1_tag}__vs__{s2_tag}_f{fold}.json"
    out_p.write_bytes(json.dumps(res, indent=2).encode())
    print("SAVED", out_p, flush=True)


if __name__ == "__main__":
    main()
