#!/usr/bin/env python3
"""Opus-5.6 Q2 breakthrough A/B: Muse-Glimmer-1.5-30B f1 continuation from s8000 (1.01672)!

Two matched arms from the exact same `onestage_muse30b_v31_f1/best` (s8000) checkpoint:
  --mode twin : 18-way CE + fam_w (0.4) * within-family CE (keeps probs calibrated for stacking!),
                >=50% steps at k=1, matched sibling panels from Weatherhead hard_twin_panels_500x6
                (0 overlap with vault; CC BY-NC-SA 4.0 flag noted!) + ghazaros GPT-5.6 trios + v3.1!
  --mode ctrl : exact same s8000 init, LR, steps, seed, plain One-Stage v3.1 continuation (fam_w=0.0).

Evaluates at s0 (baseline), s500, s1000, s1500, s2000 on:
  - VT_k1<h> (1,080 never-seen vault rows! Go/no-go: NLL down >= 0.03 AND within-family BA up!)
  - VT_k4<h>, VT_k4<u>
  - TR_k1<h>, TR_k4<h>, tl14<h>, tf<h> (fold 1 held-out host prompts!)
  - Exact per-family within-family BA (gem, gpt, cla, glm) and gem 3.7 vs 3.8 binary BA!

Usage:
  python3 ntl_muse_twin_cont.py <tag> <mode=twin|ctrl> [steps=2000] [lr=5e-6] [fam_w=0.4] [include_wh=1]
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
from safetensors.torch import load_file, save_file
from scipy.sparse.csgraph import connected_components
from scipy.special import log_softmax
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import balanced_accuracy_score, log_loss
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import StratifiedGroupKFold
from transformers import AutoTokenizer, MuseGlimmerForConditionalGeneration, get_cosine_schedule_with_warmup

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

OUT_ROOT = Path("/vol/ntl/onestage_v3")
INIT_DIR = OUT_ROOT / "onestage_muse30b_v31_f1" / "best"
POOL_V31 = Path("/vol/ntl/stage1_pools/stage1_clean_v3_1.parquet")
WH_TWINS = Path("/vol/ntl/stage1_pools/raw/hard_twin_panels_500x6.parquet")
VAULT_PATH = Path("/vol/ntl/stage1_pools/raw/validation_vault_2700.parquet")

FAMILIES = {
    "gem": ["gemini-3.1-pro-preview", "gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash"],
    "gpt": ["gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-6-astra"],
    "cla": ["claude-fable-5", "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5", "claude-sonnet-5"],
    "glm": ["glm-5.3", "glm-5.3-flash"],
}


def build_cluster_seq(cfg, tok_lists):
    ids = list(cfg["hdr"]); spans = []
    for k, tl in enumerate(tok_lists):
        ids.extend(cfg["o_tags"][k]); s = len(ids); ids.extend(tl); e = len(ids)
        ids.extend(cfg["c_tag"]); xp = len(ids); ids.append(cfg["eos_id"])
        spans.append((s, e, xp))
    return ids, spans


def build_fixed_k(pids, k_val=4, seed=99):
    rng = np.random.default_rng(seed); by_p = defaultdict(list)
    for i, p in enumerate(pids): by_p[str(p)].append(i)
    g = np.empty(len(pids), np.int64); nxt = 0
    for mem in by_p.values():
        mem = list(mem); rng.shuffle(mem)
        for j in range(0, len(mem), k_val):
            for idx in mem[j:j+k_val]: g[idx] = nxt
            nxt += 1
    return g


def build_testlike(pids, seed=2026):
    rng = np.random.default_rng(seed); by_p = defaultdict(list)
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

    def forward(self, Z, csz, src_ids_t):
        gp = self.plain(self.drop(Z + self.src_emb(src_ids_t)))
        zr, elig, off = [], [], 0
        for sz in csz:
            blk = Z[off:off+sz]; off += sz
            if sz >= 2:
                zr.append((blk - blk.mean(0, keepdim=True)) * math.sqrt(sz / (sz - 1.0)))
                elig.extend([True] * sz)
            else:
                zr.append(torch.zeros_like(blk)); elig.append(False)
        gc_l = self.centered(self.drop(torch.cat(zr, 0)))
        return gp, gc_l, torch.tensor(elig, device=Z.device, dtype=torch.bool)


def family_ce_loss(logits, targets, fam_idx_lists):
    """Exact cross-entropy restricted to each sample's true family (calibrates sibling probs!)."""
    losses = []
    for fi in fam_idx_lists:
        ft = torch.tensor(fi, device=logits.device, dtype=torch.long)
        mask = torch.isin(targets, ft)
        if not mask.any():
            continue
        sub_l = logits[mask][:, ft]
        # Map global class id -> local index in ft
        sub_t = torch.zeros_like(targets[mask])
        for li, gi in enumerate(fi):
            sub_t = torch.where(targets[mask] == gi, torch.full_like(sub_t, li), sub_t)
        losses.append(F.cross_entropy(sub_l, sub_t, reduction="none"))
    if not losses:
        return logits.sum() * 0.0
    return torch.cat(losses).mean()


def safe_write(p: Path, b: bytes):
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_bytes(b)
    os.replace(tmp, p)


def main():
    tag = sys.argv[1]
    mode = sys.argv[2]  # twin | ctrl
    max_steps = int(sys.argv[3]) if len(sys.argv) > 3 else 2000
    lr = float(sys.argv[4]) if len(sys.argv) > 4 else 5e-6
    fam_w = float(sys.argv[5]) if len(sys.argv) > 5 else (0.40 if mode == "twin" else 0.0)
    include_wh = int(sys.argv[6]) if len(sys.argv) > 6 else 1
    assert mode in ("twin", "ctrl")
    out_dir = OUT_ROOT / tag
    out_dir.mkdir(parents=True, exist_ok=True)

    # Copy init checkpoint locally to dodge S3 mmap stalls!
    local_init = Path(f"/tmp/init_{tag}")
    if not (local_init / "meta.json").exists():
        (local_init / "adapter").mkdir(parents=True, exist_ok=True)
        for fn in ("meta.json", "heads.safetensors"):
            (local_init / fn).write_bytes((INIT_DIR / fn).read_bytes())
        for f in (INIT_DIR / "adapter").iterdir():
            (local_init / "adapter" / f.name).write_bytes(f.read_bytes())

    meta = json.loads((local_init / "meta.json").read_text())
    cfg = meta["cfg"]; read_layers = list(cfg["layers"]); max_pass_len = int(cfg["max_pass_len"])
    labels = meta["labels"]; l2i = {l: i for i, l in enumerate(labels)}
    src2i = meta["src2i"]; n_sources = max(src2i.values()) + 1
    fam_idx_lists = [[l2i[m] for m in ms] for ms in FAMILIES.values()]
    gem37, gem38 = l2i["gemini-3.7-flash"], l2i["gemini-3.8-flash"]
    print(f"=== MUSE TWIN CONT [{tag}] mode={mode} steps={max_steps} lr={lr} fam_w={fam_w} include_wh={include_wh} ===", flush=True)

    # Load host train.csv fold 1 split (EXACT match with ntl_onestage_mix_abcd.py!)
    tr = pd.read_csv("/vol/ntl/data/train.csv", dtype={"id": str})
    tr["text"] = tr["text"].fillna("").astype(str)
    y_tr = np.array([l2i[m] for m in tr["model"]], np.int64)
    sgkf = StratifiedGroupKFold(n_splits=5)
    tr_idx, te_idx = list(sgkf.split(tr, y_tr, tr["prompt_id"].astype(str)))[1]
    pids_tr = tr["prompt_id"].astype(str).to_numpy()

    # Load vault (60 prompts x 18 = 1080 rows, 0 overlap with hard_twin!)
    vt = pd.read_parquet(VAULT_PATH)
    vt["text"] = vt["text"].fillna("").astype(str)
    vpids = sorted(vt["prompt_sha256"].unique())[:60]
    vsub = vt[vt["prompt_sha256"].isin(set(vpids))].reset_index(drop=True)
    y_vt = np.array([l2i[m] for m in vsub["model"]], np.int64)
    g_vt_k1 = np.arange(len(vsub)); g_vt_k4 = build_fixed_k(vsub["prompt_sha256"].tolist(), 4, 99)

    # Load pool v3.1 (copy to /tmp once if huge? pandas read_parquet sequential is fine!)
    pool = pd.read_parquet(POOL_V31)
    pool["text"] = pool["text"].fillna("").astype(str)
    pool = pool[pool["model"].isin(l2i)].reset_index(drop=True)
    y_ext = np.array([l2i[m] for m in pool["model"]], np.int64)
    src_ext = np.array([src2i.get(str(s), 0) for s in pool["source_dataset"]], np.int64)
    ext_by_p = defaultdict(list)
    for i, p in enumerate(pool["prompt_id"].astype(str)):
        ext_by_p[p].append(i)
    ext_multi = [v for v in ext_by_p.values() if len(v) >= 2]
    gh_mask = pool["source_dataset"].astype(str).str.contains("ghazaros", case=False, na=False).to_numpy()
    gh_by_p = defaultdict(list)
    for i in np.flatnonzero(gh_mask):
        gh_by_p[str(pool["prompt_id"].iloc[i])].append(int(i))
    gh_panels = [v for v in gh_by_p.values() if len(v) >= 2]
    print(f"Pool v3.1: {len(pool)} rows, {len(ext_multi)} multi panels, {len(gh_panels)} ghazaros GPT-5.6 panels", flush=True)

    # Weatherhead hard twins (0 overlap with vault; only used in twin mode if include_wh=1)
    wh_panels = []; wh_toks = []; wh_y = []; wh_src = []
    if mode == "twin" and include_wh:
        wh = pd.read_parquet(WH_TWINS)
        wh["text"] = wh["text"].fillna("").astype(str)
        wh = wh[wh["model"].isin(l2i)].reset_index(drop=True)
        # Double-check 0 overlap with vault
        vt_pref = set(vt["text"].str.strip().str[:120])
        assert int(wh["text"].str.strip().str[:120].isin(vt_pref).sum()) == 0, "VAULT LEAK!"
        wh_y = np.array([l2i[m] for m in wh["model"]], np.int64)
        wh_src = np.full(len(wh), 0, np.int64)  # <unknown> source tag so model learns style, not source shortcut!
        wp = defaultdict(list)
        for i, p in enumerate(wh["panel_id"].astype(str)): wp[p].append(i)
        wh_panels = [v for v in wp.values() if len(v) >= 2]
        print(f"Weatherhead hard twins: {len(wh)} rows, {len(wh_panels)} matched panels (0 vault overlap!)", flush=True)

    tok = AutoTokenizer.from_pretrained("meta-models/Muse-Glimmer-1.5-30B", trust_remote_code=True)
    if tok.pad_token_id is None: tok.pad_token = tok.eos_token
    tok_tr = [tok.encode(t, truncation=True, max_length=max_pass_len, add_special_tokens=False) for t in tr["text"]]
    tok_vt = [tok.encode(t, truncation=True, max_length=max_pass_len, add_special_tokens=False) for t in vsub["text"]]
    tok_ext = [tok.encode(t, truncation=True, max_length=max_pass_len, add_special_tokens=False) for t in pool["text"]]
    if wh_panels:
        wh_toks = [tok.encode(t, truncation=True, max_length=max_pass_len, add_special_tokens=False) for t in wh["text"]]

    # Build sibling-grouped host clusters (train split only!)
    host_by_p = defaultdict(list)
    for gi in tr_idx: host_by_p[pids_tr[gi]].append(int(gi))
    host_panels = list(host_by_p.values())

    base = MuseGlimmerForConditionalGeneration.from_pretrained(
        "meta-models/Muse-Glimmer-1.5-30B", dtype=torch.bfloat16, attn_implementation="sdpa", device_map="cuda"
    )
    backbone = base.model.language_model
    if hasattr(base, "lm_head"): base.lm_head = None
    backbone.config.use_cache = False
    backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    hdim = int(backbone.config.hidden_size)

    model = PeftModel.from_pretrained(backbone, str(local_init / "adapter"), is_trainable=True)
    heads = BiClusterSourceHeads(len(read_layers), hdim, n_sources, 18, dropout=0.20).cuda()
    heads.load_state_dict(load_file(str(local_init / "heads.safetensors"), device="cuda"), strict=True)

    # Register read-layer hooks
    cap = {}
    l_list = model.base_model.model.layers if hasattr(model.base_model.model, "layers") else model.layers
    norm_m = model.base_model.model.norm if hasattr(model.base_model.model, "norm") else model.norm
    for li in read_layers[:-1]:
        def mh(k): return lambda m, i, o: cap.__setitem__(k, o[0] if isinstance(o, (tuple, list)) else o)
        l_list[li - 1].register_forward_hook(mh(li))
    last_m = norm_m if read_layers[-1] == len(l_list) else l_list[read_layers[-1] - 1]
    last_m.register_forward_hook(lambda m, i, o: cap.__setitem__(read_layers[-1], o[0] if isinstance(o, (tuple, list)) else o))

    g_tr_k1 = np.arange(len(tr)); g_tr_k4 = build_fixed_k(pids_tr, 4, 99)
    g_tr_tl = build_testlike(pids_tr, 2026)
    g_tr_tf = np.zeros(len(tr), np.int64)
    for li, gi in zip(build_tfidf([tr["text"].iloc[i] for i in te_idx], 0.22), te_idx): g_tr_tf[gi] = li

    @torch.no_grad()
    def eval_group(idxs, groups, toks_all, y_all, src_tok_id=1, detail=False):
        global _CURRENT_MASK
        model.eval(); heads.eval()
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
            model(input_ids=torch.tensor([ids], device="cuda"), position_ids=torch.tensor([pos], device="cuda"), use_cache=False)
            Z = heads.pool(cap, read_layers, spans, block_scale=cfg["block_scale"])
            gp, gc_l, elig = heads(Z, csz, torch.full((len(ridx),), src_tok_id, device="cuda", dtype=torch.long))
            gpn, gcn, en = gp.float().cpu().numpy(), gc_l.float().cpu().numpy(), elig.cpu().numpy()
            for r, gi in enumerate(ridx): lp[gi] = 0.5 * (gpn[r] + gcn[r]) if en[r] else gpn[r]
        _CURRENT_MASK = None
        sub = log_softmax(lp[idxs], 1); ys = y_all[idxs]
        ba = round(float(balanced_accuracy_score(ys, sub.argmax(1))), 5)
        nll = round(float(log_loss(ys, np.clip(np.exp(sub), 1e-12, 1.0), labels=list(range(18)))), 5)
        if not detail: return ba, nll
        sib = {}
        for fn, fms in FAMILIES.items():
            fi = [l2i[x] for x in fms]; mk = np.isin(ys, fi)
            yf = np.array([fi.index(yy) for yy in ys[mk]])
            sib[fn] = round(float(balanced_accuracy_score(yf, sub[mk][:, fi].argmax(1))), 4)
        mk378 = np.isin(ys, [gem37, gem38])
        y378 = (ys[mk378] == gem38).astype(int)
        g378 = round(float(balanced_accuracy_score(y378, (sub[mk378][:, gem38] > sub[mk378][:, gem37]).astype(int))), 4)
        return ba, nll, sib, g378

    def run_eval(step):
        vk1_ba, vk1_nll, vsib, vg378 = eval_group(np.arange(len(vsub)), g_vt_k1, tok_vt, y_vt, 1, detail=True)
        vk4_ba, vk4_nll = eval_group(np.arange(len(vsub)), g_vt_k4, tok_vt, y_vt, 1)
        tk1_ba, tk1_nll = eval_group(te_idx, g_tr_k1, tok_tr, y_tr, 1)
        tk4_ba, tk4_nll = eval_group(te_idx, g_tr_k4, tok_tr, y_tr, 1)
        ttl_ba, ttl_nll = eval_group(te_idx, g_tr_tl, tok_tr, y_tr, 1)
        ttf_ba, ttf_nll = eval_group(te_idx, g_tr_tf, tok_tr, y_tr, 1)
        print(f"  [{tag} EVAL s{step}] VT_k1=({vk1_ba},{vk1_nll}) sib={vsib} g37v38={vg378} VT_k4=({vk4_ba},{vk4_nll}) | TR_k1=({tk1_ba},{tk1_nll}) TR_k4=({tk4_ba},{tk4_nll}) tl14=({ttl_ba},{ttl_nll}) tf=({ttf_ba},{ttf_nll})", flush=True)
        return vk1_nll, vk1_ba, vk4_nll, ttl_nll, ttf_nll, vsib, vg378

    # Baseline s0
    s0 = run_eval(0)
    best_vk1 = s0[0]

    opt = torch.optim.AdamW([
        {"params": [p for p in model.parameters() if p.requires_grad], "lr": lr, "weight_decay": 0.01},
        {"params": list(heads.parameters()), "lr": lr * 3.0, "weight_decay": 0.01},
    ])
    sched = get_cosine_schedule_with_warmup(opt, num_warmup_steps=100, num_training_steps=max_steps)
    rng = np.random.default_rng(20261224)
    t0 = time.time(); model.train(); heads.train()
    # Family buckets inside host panels for same-family sibling packing
    def pick_siblings(mem, y_arr, max_k=4):
        by_f = defaultdict(list)
        for i in mem:
            for fn, fms in FAMILIES.items():
                if labels[y_arr[i]] in fms: by_f[fn].append(i); break
        fams = [v for v in by_f.values() if len(v) >= 2]
        if fams:
            chosen = fams[int(rng.integers(len(fams)))]
            rng.shuffle(chosen)
            return chosen[:max_k]
        cp = list(mem); rng.shuffle(cp); return cp[:max_k]

    log_loss_sum = 0.0; log_fam_sum = 0.0
    for step in range(1, max_steps + 1):
        # Pack ~2000-2400 tokens per optimizer step!
        ids, pos, spans, bounds, csz, ys, srcs = [], [], [], [], [], [], []
        # Opus recipe: >=50% k=1 steps (here 55% k=1 in twin mode, vs mixed A/B/C/D in ctrl!)
        k1_prob = 0.55 if mode == "twin" else 0.50
        while len(ids) < 2200:
            is_k1 = (rng.random() < k1_prob)
            if mode == "twin":
                r = rng.random()
                if r < 0.35 and wh_panels:
                    mem = wh_panels[int(rng.integers(len(wh_panels)))]
                    cl = [int(rng.choice(mem))] if is_k1 else list(rng.choice(mem, size=min(4, len(mem)), replace=False))
                    ctoks = [wh_toks[i] for i in cl]; cy = [int(wh_y[i]) for i in cl]; cs = [int(wh_src[i]) for i in cl]
                elif r < 0.50 and gh_panels:
                    mem = gh_panels[int(rng.integers(len(gh_panels)))]
                    cl = [int(rng.choice(mem))] if is_k1 else list(rng.choice(mem, size=min(3, len(mem)), replace=False))
                    ctoks = [tok_ext[i] for i in cl]; cy = [int(y_ext[i]) for i in cl]; cs = [0 if rng.random() < 0.2 else int(src_ext[i]) for i in cl]
                elif r < 0.62:
                    mem = host_panels[int(rng.integers(len(host_panels)))]
                    cl = [int(rng.choice(mem))] if is_k1 else pick_siblings(mem, y_tr, max_k=4)
                    ctoks = [tok_tr[i] for i in cl]; cy = [int(y_tr[i]) for i in cl]; cs = [0 if rng.random() < 0.2 else 1 for _ in cl]
                else:
                    mem = ext_multi[int(rng.integers(len(ext_multi)))]
                    cl = [int(rng.choice(mem))] if is_k1 else pick_siblings(mem, y_ext, max_k=4)
                    ctoks = [tok_ext[i] for i in cl]; cy = [int(y_ext[i]) for i in cl]; cs = [0 if rng.random() < 0.2 else int(src_ext[i]) for i in cl]
            else:
                # Matched plain control on v3.1 + host (same k1_prob=0.50!)
                if rng.random() < 0.06:
                    mem = host_panels[int(rng.integers(len(host_panels)))]
                    cl = [int(rng.choice(mem))] if is_k1 else list(rng.choice(mem, size=min(int(rng.choice([2,3,4])), len(mem)), replace=False))
                    ctoks = [tok_tr[i] for i in cl]; cy = [int(y_tr[i]) for i in cl]; cs = [0 if rng.random() < 0.2 else 1 for _ in cl]
                else:
                    mem = ext_multi[int(rng.integers(len(ext_multi)))]
                    cl = [int(rng.choice(mem))] if is_k1 else list(rng.choice(mem, size=min(int(rng.choice([2,3,4])), len(mem)), replace=False))
                    ctoks = [tok_ext[i] for i in cl]; cy = [int(y_ext[i]) for i in cl]; cs = [0 if rng.random() < 0.2 else int(src_ext[i]) for i in cl]
            ci, csp = build_cluster_seq(cfg, ctoks)
            if ids and len(ids) + len(ci) > 3600: break
            off = len(ids); bounds.append((off, off + len(ci)))
            spans += [(s + off, e + off, x + off) for (s, e, x) in csp]
            ids += ci; pos += list(range(len(ci))); csz.append(len(cl)); ys.extend(cy); srcs.extend(cs)

        global _CURRENT_MASK
        L = len(ids); m = torch.zeros(L, L, dtype=torch.bool)
        for a, b in bounds: m[a:b, a:b] = True
        _CURRENT_MASK = m[None, None]; cap.clear()
        opt.zero_grad(set_to_none=True)
        model(input_ids=torch.tensor([ids], device="cuda"), position_ids=torch.tensor([pos], device="cuda"), use_cache=False)
        Z = heads.pool(cap, read_layers, spans, block_scale=cfg["block_scale"])
        yt = torch.tensor(ys, device="cuda", dtype=torch.long)
        st = torch.tensor(srcs, device="cuda", dtype=torch.long)
        gp, gc_l, elig = heads(Z, csz, st)
        loss_ce = F.cross_entropy(gp, yt)
        if elig.any():
            loss_ce = 0.5 * loss_ce + 0.5 * F.cross_entropy(gc_l[elig], yt[elig])
        loss_fam = family_ce_loss(gp, yt, fam_idx_lists) if fam_w > 0 else loss_ce * 0.0
        if fam_w > 0 and elig.any():
            loss_fam = 0.5 * loss_fam + 0.5 * family_ce_loss(gc_l[elig], yt[elig], fam_idx_lists)
        loss = loss_ce + fam_w * loss_fam
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(model.parameters()) + list(heads.parameters()), 1.0)
        opt.step(); sched.step()
        _CURRENT_MASK = None
        log_loss_sum += float(loss_ce.detach()); log_fam_sum += float(loss_fam.detach())

        if step % 200 == 0:
            print(f"  [{tag} s{step}/{max_steps}] ce={log_loss_sum/200:.4f} fam={log_fam_sum/200:.4f} ({time.time()-t0:.0f}s)", flush=True)
            log_loss_sum = 0.0; log_fam_sum = 0.0
        if step % 500 == 0 or step == max_steps:
            ev = run_eval(step)
            model.train(); heads.train()
            if ev[0] < best_vk1:
                best_vk1 = ev[0]
                tmp_ad = Path(f"/tmp/{tag}_best_ad")
                model.save_pretrained(str(tmp_ad))
                for fn in os.listdir(tmp_ad):
                    safe_write(out_dir / "best/adapter" / fn, (tmp_ad / fn).read_bytes())
                save_file({k: v.detach().cpu().contiguous() for k, v in heads.state_dict().items()}, f"/tmp/{tag}_heads.safetensors")
                safe_write(out_dir / "best/heads.safetensors", Path(f"/tmp/{tag}_heads.safetensors").read_bytes())
                safe_write(out_dir / "best/meta.json", json.dumps({
                    "tag": tag, "mode": mode, "step": step, "fam_w": fam_w, "include_wh": include_wh,
                    "cfg": cfg, "labels": labels, "src2i": src2i,
                    "vt_k1_nll": ev[0], "vt_k1_ba": ev[1], "vt_k4_nll": ev[2], "tr_tl14_nll": ev[3], "tr_tf_nll": ev[4],
                    "vt_sib": ev[5], "vt_g37v38": ev[6], "baseline_s0_vt_k1_nll": s0[0],
                }, indent=2).encode())
                print(f"  [{tag}] NEW BEST SAVED (VT_k1 NLL={best_vk1:.5f}, delta vs s0={best_vk1-s0[0]:+.5f})", flush=True)
    print(f"[{tag}] DONE!", flush=True)


if __name__ == "__main__":
    main()
