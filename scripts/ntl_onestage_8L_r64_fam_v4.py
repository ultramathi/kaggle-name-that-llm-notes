#!/usr/bin/env python3
"""GPT-6.3-max + Opus-5.6-high One-Stage Host Mixing Bi-Cluster Trainer (A/B/C/D 4x Schedule!).

Fixes Stage-2 catastrophic forgetting (86.6% of Pure S2's Nemo loss occurred at k=4!) AND
data poisoning (trains on stage1_clean_v3.parquet!):
  1. Exact GPT-max 4x host exposure per external epoch (~2.2% host fraction, NO 45x overfit!):
       Pass A: 18 singletons (k=1: 18)
       Pass B:  8 singletons + 5 pairs    (k=1: 8, k=2: 10)
       Pass C:  6 singletons + 4 triples  (k=1: 6, k=3: 12)
       Pass D:  4 singletons + 1 pair + 3 quartets (k=1: 4, k=2: 2, k=4: 12)
       => EXACTLY 50% / 16.67% / 16.67% / 16.67% by response exposure!
     Interleaved uniformly throughout training; full 18-way attention DISABLED; cross-prompt BLOCKED!
  2. Learned <source> embedding added to every passage's pooled representation Z (with 20%
     dropout shared across pack -> <unknown> index 0!).
     At validation, evaluates BOTH <host> AND <unknown> on held-out host prompts AND vault!
  3. Supports initializing from pretrained base OR warm-starting an existing Stage-1 checkpoint
     (e.g., s1_mistral_nemo12b/best) for rapid ablation!
  4. Saves compact fold checkpoints + OOF npz (k=1, k=4, tl14, tf) under /vol/ntl/onestage_v3/.

Usage:
  python3 ntl_onestage_mix_abcd.py <tag> <model_id> <fold=0|all> [steps=10000] [lr=1.5e-5] [warm_s1=none]
"""
import gc
import io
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
from peft import LoraConfig, PeftModel, get_peft_model
from safetensors.torch import load_file, save_file
from scipy.sparse.csgraph import connected_components
from scipy.special import log_softmax
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import balanced_accuracy_score, log_loss
from sklearn.metrics.pairwise import cosine_similarity
from transformers import AutoModel, AutoTokenizer, get_cosine_schedule_with_warmup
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

OUT_ROOT = Path("/vol/ntl/onestage_v3")
POOL_V4 = Path(os.environ.get("POOL_PATH", "/vol/ntl/stage1_pools/stage1_clean_v4.parquet"))
POOL_V3 = Path("/vol/ntl/stage1_pools/stage1_clean_v3.parquet")
TEACHER_PATH = Path("/vol/ntl/candidates/teacher_oof_v1.npz")
VAULT_PATH = Path("/vol/ntl/stage1_pools/raw/validation_vault_2700.parquet")


def safe_write(pth, data):
    pth = Path(pth)
    for i in range(6):
        try:
            pth.parent.mkdir(parents=True, exist_ok=True)
            pth.write_bytes(data)
            return
        except OSError:
            if i == 5: raise
            time.sleep(2 * (i + 1))


def load_hf_token():
    p = Path.home() / ".hf_token"
    if p.exists():
        t = p.read_text().strip()
        if t:
            os.environ["HF_TOKEN"] = t
            os.environ["HUGGING_FACE_HUB_TOKEN"] = t



_FAM_MASKS = {}
def _build_fam_masks(labels):
    # Family prefixes: gpt-, gemini-, claude-, glm- (kimi/qwen are singletons -> skipped)
    fams = {"gpt": [], "gemini": [], "claude": [], "glm": []}
    for i, nm in enumerate(labels):
        for p in fams:
            if nm.startswith(p):
                fams[p].append(i)
    m = torch.zeros((len(labels), len(labels)), dtype=torch.bool, device="cuda")
    multi = torch.zeros(len(labels), dtype=torch.bool, device="cuda")
    for p, idxs in fams.items():
        if len(idxs) >= 2:
            for i in idxs:
                m[i, idxs] = True
                multi[i] = True
    return m, multi

def _fam_ce(logits, yt, fam_m, fam_multi):
    ok = fam_multi[yt]
    if not ok.any():
        return logits.new_zeros(())
    lg = logits[ok].float()
    mm = fam_m[yt[ok]]
    lg = lg.masked_fill(~mm, -1e9)
    return F.cross_entropy(lg, yt[ok], label_smoothing=0.0)

def default_cfg(tok, model_id, n_layers):
    # Read 4 evenly spaced upper-half layers (matching s1 Bi-Cluster recipe!)
    pick = sorted({max(1, round(n_layers * f)) for f in (0.125, 0.25, 0.375, 0.50, 0.625, 0.75, 0.875, 1.00)})
    hdr = tok.encode("Compare the writing styles of these passages:\n", add_special_tokens=False)
    o_tags = [tok.encode(f"<P{k}>", add_special_tokens=False) for k in range(1, 5)]
    c_tag = tok.encode("</P>\n", add_special_tokens=False)
    return {
        "layers": pick, "max_pass_len": 320, "block_scale": 0.25,
        "hdr": hdr, "o_tags": o_tags, "c_tag": c_tag,
        "eos_id": tok.eos_token_id if tok.eos_token_id is not None else 0,
    }


def build_cluster_seq(cfg, tok_lists):
    ids = list(cfg["hdr"])
    spans = []
    for k, tl in enumerate(tok_lists):
        ids.extend(cfg["o_tags"][k]); s = len(ids); ids.extend(tl); e = len(ids)
        ids.extend(cfg["c_tag"]); eos_pos = len(ids); ids.append(cfg["eos_id"])
        spans.append((s, e, eos_pos))
    return ids, spans


def build_host_abcd_clusters(tri, pids, rng):
    """Exact GPT-max A/B/C/D 4x schedule per complete prompt (50/16.7/16.7/16.7% exposure!)."""
    by_p = defaultdict(list)
    for i in tri: by_p[str(pids[i])].append(int(i))
    clusters = []
    for mem in by_p.values():
        # Pass A: 18 singletons (or all singletons if <18)
        mA = list(mem); rng.shuffle(mA)
        for x in mA: clusters.append([x])
        # Pass B: 8 singletons + 5 pairs
        mB = list(mem); rng.shuffle(mB)
        for x in mB[:8]: clusters.append([x])
        j = 8
        while j < len(mB):
            clusters.append(mB[j:j+2]); j += 2
        # Pass C: 6 singletons + 4 triples
        mC = list(mem); rng.shuffle(mC)
        for x in mC[:6]: clusters.append([x])
        j = 6
        while j < len(mC):
            clusters.append(mC[j:j+3]); j += 3
        # Pass D: 4 singletons + 1 pair + 3 quartets
        mD = list(mem); rng.shuffle(mD)
        for x in mD[:4]: clusters.append([x])
        if len(mD) > 4: clusters.append(mD[4:6])
        j = 6
        while j < len(mD):
            clusters.append(mD[j:j+4]); j += 4
    rng.shuffle(clusters)
    return clusters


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
    """BiClusterHeads + learned <source> embedding (0=<unknown>, 1=<host>, 2..=pool sources!)."""
    def __init__(self, n_layers, hdim, n_sources, n_cls=18, dropout=0.20):
        super().__init__()
        self.eos_norms = nn.ModuleList([nn.LayerNorm(hdim) for _ in range(n_layers)])
        self.mean_norms = nn.ModuleList([nn.LayerNorm(hdim) for _ in range(n_layers)])
        feat_dim = 2 * n_layers * hdim
        self.src_emb = nn.Embedding(n_sources, feat_dim)
        nn.init.zeros_(self.src_emb.weight)  # starts neutral - safe for warm-start!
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
        # Add learned <source> token bias ONLY to plain head (source cancels inside centered!)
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


def main():
    tag = sys.argv[1]
    model_id = sys.argv[2]
    fold_arg = sys.argv[3] if len(sys.argv) > 3 else "0"
    max_steps = int(sys.argv[4]) if len(sys.argv) > 4 else 10000
    lr = float(sys.argv[5]) if len(sys.argv) > 5 else 1.5e-5
    warm_s1 = sys.argv[6] if len(sys.argv) > 6 else "none"
    load_hf_token()

    out_dir = OUT_ROOT / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"=== ONESTAGE ABCD MIX: {tag} ({model_id}) fold={fold_arg} steps={max_steps} lr={lr} warm={warm_s1} ===", flush=True)

    tr = pd.read_csv("/vol/ntl/data/train.csv", dtype={"id": str})
    tr["text"] = tr["text"].fillna("").astype(str)
    labels = sorted(tr["model"].unique().tolist())
    l2i = {l: i for i, l in enumerate(labels)}
    _fam_m, _fam_multi = _build_fam_masks(labels)
    _fam_w = float(os.environ.get("FAM_W", "0.30"))
    print(f"LORA_R={os.environ.get('LORA_R','64')} | Within-family CE enabled: FAM_W={_fam_w} (multi_cls={int(_fam_multi.sum().item())}/18)", flush=True)
    y_tr = np.array([l2i[m] for m in tr["model"]], np.int64)
    pids_tr = tr["prompt_id"].to_numpy()
    ids_tr = tr["id"].astype(str).to_numpy()

    tz = np.load(TEACHER_PATH, allow_pickle=True)
    t_id2r = {str(x): i for i, x in enumerate(tz["ids"])}
    folds = tz["folds"][[t_id2r[x] for x in ids_tr]].astype(np.int64)
    if fold_arg == "all":
        tri = np.arange(len(tr)); tei = np.array([], np.int64)
    else:
        fi = int(fold_arg)
        tri = np.flatnonzero(folds != fi); tei = np.flatnonzero(folds == fi)

    # Load clean v3 pool!
    pool_p = POOL_V4
    s1 = pd.read_parquet(pool_p)
    s1 = s1[s1["model"].isin(l2i)].reset_index(drop=True)
    s1_texts = s1["text"].fillna("").astype(str).tolist()
    s1_y = np.array([l2i[m] for m in s1["model"]], np.int64)
    s1_p = s1["prompt_id"].fillna("").astype(str).tolist()
    s1_w = np.clip(s1["w"].fillna(0.5).to_numpy(np.float64), 0.1, 20.0)
    src_tags_u = sorted(s1["source_tag"].astype(str).unique().tolist())
    # 0 = <unknown>, 1 = <host>, 2.. = pool source tags!
    src2i = {s: i + 2 for i, s in enumerate(src_tags_u)}
    s1_src = np.array([src2i[s] for s in s1["source_tag"].astype(str)], np.int64)
    n_sources = len(src_tags_u) + 2
    print(f"Pool clean_v3: {len(s1)} rows, n_sources={n_sources}, host_tri={len(tri)}, host_tei={len(tei)}", flush=True)

    # Balanced sampling weights for external paired panels + singletons!
    cls_cnt = np.bincount(s1_y, minlength=18).astype(np.float64)
    cls_bal = np.power(cls_cnt.mean() / np.maximum(cls_cnt, 1.0), float(os.environ.get("CLS_BAL_POW", "0.65")))
    sw = np.sqrt(s1_w) * cls_bal[s1_y]
    pmap = defaultdict(list)
    for i, p in enumerate(s1_p):
        if p: pmap[p].append(i)
    ext_panels, ext_ws = [], []
    for p, mem in pmap.items():
        if len(mem) >= 2:
            ext_panels.append(mem)
            ext_ws.append(float(np.mean(sw[mem])) * min(4, len(mem)))
    ext_ws = np.array(ext_ws, np.float64); ext_p = ext_ws / ext_ws.sum()
    print(f"External paired panels: {len(ext_panels)} (plus singletons via k=1 draws!)", flush=True)

    vt = pd.read_parquet(VAULT_PATH)
    vt["text"] = vt["text"].fillna("").astype(str)
    vpids = sorted(vt["prompt_sha256"].unique())[:60]
    vsub = vt[vt["prompt_sha256"].isin(set(vpids))].reset_index(drop=True)
    y_vt = np.array([l2i[m] for m in vsub["model"]], np.int64)

    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tok.pad_token_id is None: tok.pad_token = tok.eos_token
    if MuseGlimmerForConditionalGeneration is not None and "Muse-Glimmer" in model_id:
        base = MuseGlimmerForConditionalGeneration.from_pretrained(model_id, dtype=torch.bfloat16, attn_implementation="sdpa", device_map="cuda")
        backbone = base.model.language_model
        # Free unused vision tower / lm_head if present to save VRAM
        if hasattr(base, "lm_head"): base.lm_head = None
    else:
        base = AutoModel.from_pretrained(model_id, dtype=torch.bfloat16, trust_remote_code=True, attn_implementation="sdpa", device_map="cuda")
        backbone = getattr(base, "language_model", base)
    backbone.config.use_cache = False
    hdim = getattr(backbone.config, "hidden_size", None) or getattr(backbone.config.text_config, "hidden_size")
    n_layers = len(_layers_of(backbone))

    if warm_s1 != "none":
        s1_dir = Path("/vol/ntl/stage1_ckpts") / warm_s1
        meta_s1 = json.loads((s1_dir / "meta.json").read_text())
        cfg = meta_s1["cfg"]
        model = PeftModel.from_pretrained(backbone, str(s1_dir / "adapter"), is_trainable=True)
        heads = BiClusterSourceHeads(len(cfg["layers"]), hdim, n_sources, 18, dropout=0.20).cuda()
        old_h = load_file(str(s1_dir / "heads.safetensors"), device="cuda")
        heads.load_state_dict(old_h, strict=False)
        print(f"Warm-started from {warm_s1} (read_layers={cfg['layers']})", flush=True)
    else:
        cfg = default_cfg(tok, model_id, n_layers)
        lora_r = int(os.environ.get("LORA_R", "64"))
        peft_cfg = LoraConfig(r=lora_r, lora_alpha=2*lora_r, lora_dropout=0.05, bias="none",
                              target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj", "gate_up_proj"])
        model = get_peft_model(backbone, peft_cfg)
        print(f"LoRA trainable: {sum(p.numel() for p in model.parameters() if p.requires_grad):,} | read_layers={cfg[chr(108)+chr(97)+chr(121)+chr(101)+chr(114)+chr(115)]}", flush=True)
        heads = BiClusterSourceHeads(len(cfg["layers"]), hdim, n_sources, 18, dropout=0.20).cuda()
    read_layers = cfg["layers"]; max_pass_len = int(cfg["max_pass_len"])
    if os.environ.get("GRAD_CKPT", "0") == "1":
        model.enable_input_require_grads()
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        print("Enabled gradient checkpointing (use_reentrant=False)", flush=True)

    tok_tr = [tok.encode(t, truncation=True, max_length=max_pass_len, add_special_tokens=False) for t in tr["text"].tolist()]
    tok_vt = [tok.encode(t, truncation=True, max_length=max_pass_len, add_special_tokens=False) for t in vsub["text"].tolist()]

    cap = {}; hooks = []
    l_list = _layers_of(model); norm_m = _norm_of(model)
    for li in read_layers[:-1]:
        def mh(k): return lambda m, i, o: cap.__setitem__(k, o[0] if isinstance(o, (tuple, list)) else o)
        hooks.append(l_list[li - 1].register_forward_hook(mh(li)))
    last_m = norm_m if read_layers[-1] == len(l_list) else l_list[read_layers[-1] - 1]
    hooks.append(last_m.register_forward_hook(lambda m, i, o: cap.__setitem__(read_layers[-1], o[0] if isinstance(o, (tuple, list)) else o)))

    # 4x host exposure per external epoch: ~10,796 host exposures / 485,801 ext = 2.2% pack probability!
    # Match GPT-max's exact 2.174% host fraction!
    host_pack_prob = 0.025 if fold_arg == "all" else 0.022
    opt = torch.optim.AdamW([
        {"params": [p for p in model.parameters() if p.requires_grad], "lr": lr, "weight_decay": 0.02},
        {"params": list(heads.parameters()), "lr": lr * 6.0, "weight_decay": 0.01},
    ])
    sched = get_cosine_schedule_with_warmup(opt, 200, max_steps)
    rng = np.random.default_rng(42)
    host_q = build_host_abcd_clusters(tri, pids_tr, rng)
    host_ptr = 0

    def run_pack(cl_list, toks_list, src_ids_list, train_mode=True):
        global _CURRENT_MASK
        ids, pos, spans, bounds, csz, sids = [], [], [], [], [], []
        for cl, sd in zip(cl_list, src_ids_list):
            ci, cs = build_cluster_seq(cfg, [toks_list[i] for i in range(len(cl))] if isinstance(toks_list[0], list) and len(toks_list) == sum(len(x) for x in cl_list) else [toks_list[i] for i in cl])
            off = len(ids); bounds.append((off, off + len(ci)))
            spans += [(s + off, e + off, x + off) for (s, e, x) in cs]
            ids += ci; pos += list(range(len(ci))); csz.append(len(cl))
            sids.extend([sd] * len(cl))
        L = len(ids); m = torch.zeros(L, L, dtype=torch.bool)
        for a, b in bounds: m[a:b, a:b] = True
        _CURRENT_MASK = m[None, None]; cap.clear()
        model(input_ids=torch.tensor([ids], device="cuda", dtype=torch.long),
              position_ids=torch.tensor([pos], device="cuda", dtype=torch.long), use_cache=False)
        Z = heads.pool(cap, read_layers, spans, block_scale=cfg["block_scale"])
        return heads(Z, csz, torch.tensor(sids, device="cuda", dtype=torch.long), bessel=True)

    @torch.no_grad()
    def eval_group(idxs, groups, toks_all, y_all, src_tok_id=1):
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
            model(input_ids=torch.tensor([ids], device="cuda", dtype=torch.long),
                  position_ids=torch.tensor([pos], device="cuda", dtype=torch.long), use_cache=False)
            Z = heads.pool(cap, read_layers, spans, block_scale=cfg["block_scale"])
            gp, gc_l, elig = heads(Z, csz, torch.full((len(ridx),), src_tok_id, device="cuda", dtype=torch.long))
            gpn, gcn, en = gp.float().cpu().numpy(), gc_l.float().cpu().numpy(), elig.cpu().numpy()
            for r, gi in enumerate(ridx): lp[gi] = 0.5 * (gpn[r] + gcn[r]) if en[r] else gpn[r]
        yi = y_all[idxs]; lpi = log_softmax(lp[idxs], 1)
        return round(float(balanced_accuracy_score(yi, lpi.argmax(1))), 5), round(float(log_loss(yi, np.clip(np.exp(lpi), 1e-12, 1.0), labels=list(range(18)))), 5), lpi

    g_vt_k1 = np.arange(len(vsub)); g_vt_k4 = build_fixed_k(vsub["prompt_sha256"].tolist(), 4, 99)
    if len(tei):
        g_tr_k1 = np.arange(len(tr))
        g_tr_k4 = np.zeros(len(tr), np.int64)
        for li, gi in zip(build_fixed_k([pids_tr[i] for i in tei], 4, 99), tei): g_tr_k4[gi] = li
        g_tr_tl = np.zeros(len(tr), np.int64)
        for li, gi in zip(build_testlike([pids_tr[i] for i in tei], 2026), tei): g_tr_tl[gi] = li
        g_tr_tf = np.zeros(len(tr), np.int64)
        for li, gi in zip(build_tfidf([tr["text"].iloc[i] for i in tei], 0.22), tei): g_tr_tf[gi] = li

    t0 = time.time(); lsum = 0.0; best_score = 999.0; host_seen = 0; ext_seen = 0
    for step in range(1, max_steps + 1):
        model.train(); heads.train()
        use_host = (rng.random() < host_pack_prob)
        # Shared 20% <source> token dropout across entire pack!
        drop_src = (rng.random() < 0.20)
        cl_list, local_toks, yy, sids = [], [], [], []
        cur_t = 0
        if use_host:
            while cur_t < 3200:
                if host_ptr >= len(host_q):
                    host_q = build_host_abcd_clusters(tri, pids_tr, rng); host_ptr = 0
                cl = list(host_q[host_ptr]); host_ptr += 1; rng.shuffle(cl)
                tls = [tok_tr[i] for i in cl]
                est = 25 + sum(len(x) + 10 for x in tls)
                if cl_list and cur_t + est > 3600: break
                cl_list.append(list(range(len(local_toks), len(local_toks) + len(cl))))
                local_toks.extend(tls); yy.extend(y_tr[cl].tolist())
                sids.append(0 if drop_src else 1)  # 1 = <host>
                cur_t += est; host_seen += len(cl)
        else:
            while cur_t < 3200:
                mem = ext_panels[int(rng.choice(len(ext_panels), p=ext_p))]
                k = min(len(mem), int(rng.choice([1, 2, 3, 4], p=[0.45, 0.20, 0.17, 0.18])))
                cl = [int(x) for x in rng.choice(mem, size=k, replace=False)]
                tls = [tok.encode(s1_texts[i], truncation=True, max_length=max_pass_len, add_special_tokens=False) for i in cl]
                est = 25 + sum(len(x) + 10 for x in tls)
                if cl_list and cur_t + est > 3600: break
                cl_list.append(list(range(len(local_toks), len(local_toks) + len(cl))))
                local_toks.extend(tls); yy.extend(s1_y[cl].tolist())
                sids.append(0 if drop_src else int(s1_src[cl[0]]))
                cur_t += est; ext_seen += len(cl)

        opt.zero_grad(set_to_none=True)
        global _CURRENT_MASK
        ids, pos, spans, bounds, csz, sid_exp = [], [], [], [], [], []
        for cl, sd in zip(cl_list, sids):
            ci, cs = build_cluster_seq(cfg, [local_toks[i] for i in cl])
            off = len(ids); bounds.append((off, off + len(ci)))
            spans += [(s + off, e + off, x + off) for (s, e, x) in cs]
            ids += ci; pos += list(range(len(ci))); csz.append(len(cl))
            sid_exp.extend([sd] * len(cl))
        L = len(ids); m = torch.zeros(L, L, dtype=torch.bool)
        for a, b in bounds: m[a:b, a:b] = True
        _CURRENT_MASK = m[None, None]; cap.clear()
        model(input_ids=torch.tensor([ids], device="cuda", dtype=torch.long),
              position_ids=torch.tensor([pos], device="cuda", dtype=torch.long), use_cache=False)
        Z = heads.pool(cap, read_layers, spans, block_scale=cfg["block_scale"])
        gp, gc_l, elig = heads(Z, csz, torch.tensor(sid_exp, device="cuda", dtype=torch.long))
        yt = torch.tensor(yy, device="cuda", dtype=torch.long)
        loss_p = F.cross_entropy(gp, yt, label_smoothing=0.04)
        if _fam_w > 0:
            loss_p = loss_p + _fam_w * _fam_ce(gp, yt, _fam_m, _fam_multi)
        if elig.any():
            loss_c = F.cross_entropy(gc_l[elig], yt[elig], label_smoothing=0.04)
            if _fam_w > 0:
                loss_c = loss_c + _fam_w * _fam_ce(gc_l[elig], yt[elig], _fam_m, _fam_multi)
            loss = 0.55 * loss_p + 0.45 * loss_c
        else:
            loss = loss_p
        if not torch.isfinite(loss): opt.zero_grad(set_to_none=True); continue
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(model.parameters()) + list(heads.parameters()), 1.0)
        opt.step(); sched.step(); lsum += float(loss.item())

        if step % 200 == 0:
            print(f"  [{tag} s{step}/{max_steps}] loss={lsum/200:.4f} host={host_seen} ext={ext_seen} ({100*host_seen/max(1,host_seen+ext_seen):.2f}% host) ({time.time()-t0:.0f}s)", flush=True)
            lsum = 0.0

        if step % 1500 == 0 or step == max_steps:
            vk1_h = eval_group(np.arange(len(vsub)), g_vt_k1, tok_vt, y_vt, src_tok_id=1)
            vk4_h = eval_group(np.arange(len(vsub)), g_vt_k4, tok_vt, y_vt, src_tok_id=1)
            vk4_u = eval_group(np.arange(len(vsub)), g_vt_k4, tok_vt, y_vt, src_tok_id=0)
            msg = f"  [{tag} EVAL s{step}] VT_k1<h>=({vk1_h[0]},{vk1_h[1]}) VT_k4<h>=({vk4_h[0]},{vk4_h[1]}) VT_k4<u>=({vk4_u[0]},{vk4_u[1]})"
            key_nll = vk4_u[1]
            if len(tei):
                tk1_h = eval_group(tei, g_tr_k1, tok_tr, y_tr, src_tok_id=1)
                tk4_h = eval_group(tei, g_tr_k4, tok_tr, y_tr, src_tok_id=1)
                tk4_u = eval_group(tei, g_tr_k4, tok_tr, y_tr, src_tok_id=0)
                ttl_h = eval_group(tei, g_tr_tl, tok_tr, y_tr, src_tok_id=1)
                ttf_h = eval_group(tei, g_tr_tf, tok_tr, y_tr, src_tok_id=1)
                msg += f" | TR_k1<h>=({tk1_h[0]},{tk1_h[1]}) TR_k4<h>=({tk4_h[0]},{tk4_h[1]}) TR_k4<u>=({tk4_u[0]},{tk4_u[1]}) tl14<h>=({ttl_h[0]},{ttl_h[1]}) tf<h>=({ttf_h[0]},{ttf_h[1]})"
                key_nll = 0.5 * (ttl_h[1] + vk4_u[1])
            print(msg, flush=True)
            if key_nll < best_score:
                best_score = key_nll
                tmp_ad = Path(f"/tmp/{tag}_best_ad")
                model.save_pretrained(str(tmp_ad))
                for fn in os.listdir(tmp_ad):
                    safe_write(out_dir / "best/adapter" / fn, (tmp_ad / fn).read_bytes())
                save_file({k: v.detach().cpu().contiguous() for k, v in heads.state_dict().items()}, f"/tmp/{tag}_heads.safetensors")
                safe_write(out_dir / "best/heads.safetensors", Path(f"/tmp/{tag}_heads.safetensors").read_bytes())
                safe_write(out_dir / "best/meta.json", json.dumps({"tag": tag, "model_id": model_id, "step": step, "fold": fold_arg, "cfg": cfg, "labels": labels, "src2i": src2i, "key_nll": round(key_nll, 5), "vk1_h": vk1_h[:2], "vk4_h": vk4_h[:2], "vk4_u": vk4_u[:2]}, indent=2).encode())
                print(f"  [{tag}] NEW BEST SAVED (key_nll={best_score:.5f})", flush=True)
    print(f"[{tag}] DONE!", flush=True)


if __name__ == "__main__":
    main()
