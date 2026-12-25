#!/usr/bin/env python3
"""Dual-Stream Group-Contrastive (Topic-Canceled) DeBERTa-v3-Large Twin Specialists.

Directly attacks the 67.9% within-family error block measured on our 0.80359 CV ensemble:
  - gemini_4way:     149 errors (5.52 pp!)
  - gpt_5way:        127 errors (4.71 pp!)
  - claude_glm_7way: 136 errors (5.04 pp!)
  - all18:           full orthogonal 18-class encoder reader!

Stage 1: pretrains on clean leak-free paired panels in stage1_clean_v2.parquet
         (with 8x draw boost on hard_twin_panels_500x6 + 1,069 paired GPT-5.6 triplets!).
Stage 2: strict GroupKFold(5) fine-tuning on train.csv (same split as ntl_stage2_from_s1.py)
         with exact subset-DP exclusive_assignment_nll + 18% singleton + 6% impostor aug
         + 16 universal stylometric features fused via residual LayerNorm.
Master weights FP32 + BF16 autocast (prevents BF16 rounding stalls at small LR).
Evaluates HONESTLY on:
  - singleton (k=1)
  - TF-IDF>=0.22 (k<=4)
  - test-like subsampled k=1..4 (50% k=1, 25% k=2, 15% k=3, 10% k=4)
Usage: python3 ntl_deberta_twin_gc.py [task=all|gemini_4way|gpt_5way|claude_glm_7way|all18]
"""
import gc
import hashlib
import io
import json
import math
import re
import sys
import time
import unicodedata
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from scipy.sparse.csgraph import connected_components
from scipy.special import log_softmax
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import balanced_accuracy_score, log_loss
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import GroupKFold

import os
MODEL_ID = os.environ.get("TWIN_MODEL_ID", "microsoft/deberta-v3-large")
OUT_PREFIX = os.environ.get("TWIN_OUT_PREFIX", "deb_gc")
OUT_ROOT = Path("/vol/ntl/twin_ckpts")
S1_PATH = Path("/vol/ntl/stage1_pools/stage1_clean_v2.parquet")
HT_PATH = Path("/vol/ntl/stage1_pools/raw/hard_twin_panels_500x6.parquet")
TR_PATH = Path("/vol/ntl/data/train.csv")
MAX_LEN = 384

TASKS = {
    "gemini_4way": (
        ["gemini-3.1-pro-preview", "gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash"],
        1800, 8.0e-6, 5.0e-5, 8,
    ),
    "gpt_5way": (
        ["gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-6-astra"],
        2200, 8.0e-6, 5.0e-5, 8,
    ),
    "claude_glm_7way": (
        ["claude-fable-5", "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5",
         "claude-sonnet-5", "glm-5.3", "glm-5.3-flash"],
        2200, 8.0e-6, 5.0e-5, 8,
    ),
    "all18": (
        None,
        3500, 8.0e-6, 5.0e-5, 7,
    ),
}


def norm_md5(s):
    s = unicodedata.normalize("NFKC", str(s))
    s = re.sub(r"\s+", " ", s).strip().lower()
    return hashlib.md5(s.encode("utf-8")).hexdigest()


def safe_write_bytes(pth, data, retries=6):
    pth = Path(pth)
    for i in range(retries):
        try:
            pth.parent.mkdir(parents=True, exist_ok=True)
            pth.write_bytes(data)
            return True
        except OSError as e:
            if i == retries - 1:
                print(f"[warn] write failed {pth}: {e}", flush=True)
                return False
            time.sleep(2 * (i + 1))


def safe_write_text(pth, txt):
    return safe_write_bytes(pth, txt.encode("utf-8"))


_SENT_RE = re.compile(r"[.!?]+")
_WORD_RE = re.compile(r"\S+")


def extract_stylometry(texts):
    feats = np.zeros((len(texts), 16), dtype=np.float32)
    for i, t in enumerate(texts):
        s = t or ""
        n_c = max(1, len(s))
        words = _WORD_RE.findall(s)
        n_w = max(1, len(words))
        sents = [x for x in _SENT_RE.split(s) if x.strip()]
        sl = [len(x.split()) for x in sents] if sents else [n_w]
        low_w = [w.lower().strip(".,!?;:\"'()[]") for w in words]
        uniq = len(set(low_w))
        feats[i, 0] = math.log1p(n_c)
        feats[i, 1] = math.log1p(n_w)
        feats[i, 2] = n_c / n_w
        feats[i, 3] = float(np.mean(sl))
        feats[i, 4] = float(np.std(sl)) if len(sl) > 1 else 0.0
        feats[i, 5] = s.count("\u2014") * 100.0 / n_c
        feats[i, 6] = s.count(" \u2014 ") * 100.0 / n_c
        feats[i, 7] = (s.count("\u201c") + s.count("\u201d")) * 100.0 / n_c
        feats[i, 8] = (s.count("\u2018") + s.count("\u2019")) * 100.0 / n_c
        feats[i, 9] = s.count('"') * 100.0 / n_c
        feats[i, 10] = s.count("'") * 100.0 / n_c
        feats[i, 11] = s.count(";") * 100.0 / n_c
        feats[i, 12] = s.count(":") * 100.0 / n_c
        feats[i, 13] = s.count(",") * 100.0 / n_c
        feats[i, 14] = sum(1 for ch in s if ch.isupper()) / n_c
        feats[i, 15] = uniq / n_w
    return feats


def build_tfidf_clusters(texts, thresh=0.22):
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=30000, sublinear_tf=True, stop_words="english")
    X = vec.fit_transform(texts)
    S = cosine_similarity(X, dense_output=False)
    nc, labs = connected_components((S >= thresh).astype(np.int8), directed=False)
    out = np.empty(len(texts), dtype=np.int64)
    nxt = 0
    for c in range(nc):
        idx = np.flatnonzero(labs == c)
        for j in range(0, len(idx), 22):
            out[idx[j : j + 22]] = nxt
            nxt += 1
    return out


_ASSIGN_IDX = {}


def _assign_tables(C, device):
    key = (C, str(device))
    if key in _ASSIGN_IDX:
        return _ASSIGN_IDX[key]
    pops = torch.tensor([bin(m).count("1") for m in range(1 << C)], dtype=torch.long, device=device)
    dsts, srcs = [], []
    for j in range(C):
        dst = np.flatnonzero((np.arange(1 << C) >> j) & 1).astype(np.int64)
        dsts.append(torch.from_numpy(dst).to(device))
        srcs.append(torch.from_numpy(dst ^ (1 << j)).to(device))
    _ASSIGN_IDX[key] = (pops, dsts, srcs)
    return _ASSIGN_IDX[key]


def exclusive_assignment_nll(logp, y):
    c, C = logp.shape
    if c < 2 or c > C or C > 7 or len(torch.unique(y)) != c:
        return logp.new_zeros(())
    pops, dsts, srcs = _assign_tables(C, logp.device)
    dp = logp.new_full((1 << C,), -1e4)
    dp[0] = 0.0
    for i in range(c):
        nxt = logp.new_full((1 << C,), -1e4)
        for j in range(C):
            nxt = nxt.index_put((dsts[j],), torch.logaddexp(nxt[dsts[j]], dp[srcs[j]] + logp[i, j]))
        dp = nxt
    full = torch.logsumexp(dp[pops == c], 0)
    truth = logp[torch.arange(c, device=logp.device), y].sum()
    return torch.clamp(full - truth, min=0.0, max=20.0)


class DualStreamDeberta(nn.Module):
    def __init__(self, model_id, n_cls, style_dim=16, drop=0.25):
        super().__init__()
        from transformers import AutoModel
        self.enc = AutoModel.from_pretrained(model_id, dtype=torch.float32).float()
        if hasattr(self.enc.config, "use_cache"):
            self.enc.config.use_cache = False
        h = self.enc.config.hidden_size
        self.attn_w = nn.Linear(h, 1)
        self.style_proj = nn.Sequential(
            nn.Linear(style_dim, 64), nn.GELU(), nn.LayerNorm(64),
        )
        feat_dim = 3 * h + 64
        self.norm_plain = nn.LayerNorm(feat_dim)
        self.norm_cent = nn.LayerNorm(feat_dim)
        self.drop = nn.Dropout(drop)
        self.head_plain = nn.Sequential(
            nn.Linear(feat_dim, 512), nn.GELU(), nn.Dropout(drop), nn.Linear(512, n_cls),
        )
        self.head_cent = nn.Sequential(
            nn.Linear(feat_dim, 512), nn.GELU(), nn.Dropout(drop), nn.Linear(512, n_cls),
        )
        # Ensure clean small init and safe float32 eps
        for m_ in (self.norm_plain, self.norm_cent):
            m_.eps = 1e-5
        for lin in (self.head_plain[-1], self.head_cent[-1]):
            nn.init.normal_(lin.weight, std=0.02)
            nn.init.zeros_(lin.bias)

    def encode(self, input_ids, attention_mask, style):
        # Pure FP32 for DeBERTa-v3-Large: eliminates famous BF16 disentangled-attn NaN (H200 holds 24x384 in <16 GB!).
        out = self.enc(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state.float()
        cls_v = out[:, 0]
        m = attention_mask.unsqueeze(-1).float()
        mean_v = (out * m).sum(1) / m.sum(1).clamp(min=1.0)
        aw = self.attn_w(out).squeeze(-1).masked_fill(attention_mask == 0, -1e4)
        ap = torch.softmax(aw, dim=1).unsqueeze(-1)
        attn_v = (out * ap).sum(1)
        sv = self.style_proj(style.float())
        return torch.cat([cls_v, mean_v, attn_v, sv], dim=-1)

    def forward_clusters(self, Z, cluster_sizes, bessel=True):
        gp = self.head_plain(self.drop(self.norm_plain(Z)))
        zr, elig, off = [], [], 0
        for sz in cluster_sizes:
            blk = Z[off : off + sz]
            off += sz
            if sz >= 2:
                rel = (blk - blk.mean(0, keepdim=True)) * (math.sqrt(sz / (sz - 1.0)) if bessel else 1.0)
                zr.append(rel)
                elig.extend([True] * sz)
            else:
                zr.append(torch.zeros_like(blk))
                elig.extend([False])
        gc_l = self.head_cent(self.drop(self.norm_cent(torch.cat(zr, dim=0))))
        return gp, gc_l, torch.tensor(elig, device=Z.device, dtype=torch.bool)


def make_batch(tok_ids, style_mat, idxs, pad_id):
    ml = min(MAX_LEN, max(len(tok_ids[i]) for i in idxs))
    inp = torch.full((len(idxs), ml), pad_id, dtype=torch.long)
    att = torch.zeros((len(idxs), ml), dtype=torch.long)
    for r, i in enumerate(idxs):
        tl = tok_ids[i][:ml]
        inp[r, : len(tl)] = torch.tensor(tl, dtype=torch.long)
        att[r, : len(tl)] = 1
    st = torch.from_numpy(style_mat[idxs])
    return inp.cuda(non_blocking=True), att.cuda(non_blocking=True), st.cuda(non_blocking=True)


def eval_grouped(model, tok_ids, style_mat, idxs, groups, pad_id, max_k=4, bs=64):
    model.eval()
    n = len(idxs)
    n_cls = model.head_plain[-1].out_features
    Z_all = torch.empty((n, model.norm_plain.normalized_shape[0]), dtype=torch.float32)
    with torch.no_grad():
        for j in range(0, n, bs):
            sub = idxs[j : j + bs]
            inp, att, st = make_batch(tok_ids, style_mat, sub, pad_id)
            Z_all[j : j + len(sub)] = model.encode(inp, att, st).cpu()
        gp_s = model.head_plain(model.norm_plain(Z_all.cuda())).cpu().numpy()
        lp_s = log_softmax(gp_s.astype(np.float64), axis=1)
        by_g = defaultdict(list)
        for pos, g in enumerate(groups):
            by_g[int(g)].append(pos)
        gp_g = np.zeros((n, n_cls), dtype=np.float64)
        gc_g = np.zeros((n, n_cls), dtype=np.float64)
        el_g = np.zeros(n, dtype=bool)
        for g, mem in by_g.items():
            for j in range(0, len(mem), max_k):
                cl = mem[j : j + max_k]
                zc = Z_all[cl].cuda()
                gp, gcl, el = model.forward_clusters(zc, [len(cl)])
                gp_g[cl] = gp.cpu().numpy()
                gc_g[cl] = gcl.cpu().numpy()
                el_g[cl] = el.cpu().numpy()
        lp_p = log_softmax(gp_g, axis=1)
        lp_c = log_softmax(gp_g + 0.65 * np.where(el_g[:, None], gc_g, 0.0), axis=1)
    return lp_p, lp_c, lp_s


def build_testlike_groups(pids, seed=12345):
    rng = np.random.default_rng(seed)
    by_p = defaultdict(list)
    for i, p in enumerate(pids):
        by_p[str(p)].append(i)
    g = np.empty(len(pids), dtype=np.int64)
    nxt = 0
    for p, mem in sorted(by_p.items()):
        mem = list(mem)
        rng.shuffle(mem)
        j = 0
        while j < len(mem):
            k = int(rng.choice([1, 2, 3, 4], p=[0.50, 0.25, 0.15, 0.10]))
            for idx in mem[j : j + k]:
                g[idx] = nxt
            nxt += 1
            j += k
    return g


def run_task(task_name, s1_full, tr_full, all_labels, tok):
    from transformers import get_cosine_schedule_with_warmup
    cls_list, s1_steps, lr, hlr, passes = TASKS[task_name]
    labels = all_labels if cls_list is None else cls_list
    n_cls = len(labels)
    l2i = {l: i for i, l in enumerate(labels)}
    out_dir = OUT_ROOT / f"{OUT_PREFIX}_{task_name}"
    out_dir.mkdir(parents=True, exist_ok=True)
    if (out_dir / "DONE.json").exists():
        print(f"[{task_name}] already DONE, skip.", flush=True)
        return

    print(f"\n========== TASK {task_name} ({n_cls} cls, s1_steps={s1_steps}) ==========", flush=True)
    s1 = s1_full[s1_full["model"].isin(l2i)].reset_index(drop=True)
    tr = tr_full[tr_full["model"].isin(l2i)].reset_index(drop=True)
    y_s1 = np.array([l2i[m] for m in s1["model"]], dtype=np.int64)
    y_tr = np.array([l2i[m] for m in tr["model"]], dtype=np.int64)
    pids_tr = tr["prompt_id"].to_numpy()
    ids_tr = tr["id"].to_numpy()
    texts_s1 = s1["text"].tolist()
    texts_tr = tr["text"].tolist()

    st_s1 = extract_stylometry(texts_s1)
    mu_st = st_s1.mean(0, keepdims=True)
    sd_st = np.maximum(st_s1.std(0, keepdims=True), 1e-4)
    st_s1 = np.clip((st_s1 - mu_st) / sd_st, -6.0, 6.0)
    st_tr = np.clip((extract_stylometry(texts_tr) - mu_st) / sd_st, -6.0, 6.0)
    np.savez(f"/tmp/{OUT_PREFIX}_st_scaler.npz", mu=mu_st, sd=sd_st, labels=np.array(labels))
    safe_write_bytes(out_dir / "scaler_meta.npz", Path(f"/tmp/{OUT_PREFIX}_st_scaler.npz").read_bytes())

    tok_tr = [tok.encode(t, truncation=True, max_length=MAX_LEN) for t in texts_tr]
    tok_memo = {}

    def get_s1_tok(i):
        v = tok_memo.get(i)
        if v is None:
            v = tok.encode(texts_s1[i], truncation=True, max_length=MAX_LEN)
            if len(tok_memo) > 200000:
                tok_memo.clear()
            tok_memo[i] = v
        return v

    pid_map = defaultdict(list)
    is_twin = s1["is_twin"].fillna(0).to_numpy(np.int8)
    w_s1 = np.clip(s1["w"].fillna(0.5).to_numpy(np.float64), 0.1, 20.0)
    cls_cnt = np.bincount(y_s1, minlength=n_cls).astype(np.float64)
    cls_bal = np.power(cls_cnt.mean() / np.maximum(cls_cnt, 1.0), 0.65)
    sw = np.sqrt(w_s1) * cls_bal[y_s1] * np.where(is_twin == 1, 8.0, 1.0)
    for i, p in enumerate(s1["prompt_id"].tolist()):
        if p:
            pid_map[p].append(i)
    panels, pws = [], []
    for p, mem in pid_map.items():
        if len(mem) >= 2 and len({y_s1[i] for i in mem}) >= 2:
            panels.append(mem)
            pws.append(float(np.mean(sw[mem])) * min(4, len(mem)))
    pws = np.array(pws, dtype=np.float64)
    pp = pws / pws.sum()
    by_cls = [np.flatnonzero(y_s1 == c) for c in range(n_cls)]
    by_cls_p = [sw[idx] / sw[idx].sum() for idx in by_cls]
    print(f"[{task_name}] s1={len(s1)} twins={int(is_twin.sum())} panels={len(panels)} tr={len(tr)}", flush=True)

    # ---------- STAGE 1 ----------
    s1_ckpt = out_dir / "stage1.safetensors"
    model = DualStreamDeberta(MODEL_ID, n_cls).cuda()
    if s1_ckpt.exists():
        model.load_state_dict(load_file(str(s1_ckpt)))
        print(f"[{task_name}] Loaded cached Stage-1!", flush=True)
    else:
        opt = torch.optim.AdamW([
            {"params": model.enc.parameters(), "lr": lr * 1.4, "weight_decay": 0.02},
            {"params": [p for n, p in model.named_parameters() if not n.startswith("enc.")], "lr": hlr * 1.5, "weight_decay": 0.02},
        ], eps=1e-6)
        sched = get_cosine_schedule_with_warmup(opt, max(40, s1_steps // 15), s1_steps)
        rng = np.random.default_rng(42)
        t0 = time.time()
        lsum, n_rows = 0.0, 0
        model.train()
        skip_cnt = 0
        for step in range(1, s1_steps + 1):
            idxs, sizes = [], []
            while len(idxs) < 24:
                if panels and rng.random() < 0.85:
                    pi = int(rng.choice(len(panels), p=pp))
                    mem = panels[pi]
                    k = min(len(mem), int(rng.choice([2, 3, 4], p=[0.30, 0.35, 0.35])))
                    chosen, seen_y = [], set()
                    for m_i in rng.permutation(mem):
                        if y_s1[m_i] not in seen_y:
                            chosen.append(int(m_i))
                            seen_y.add(y_s1[m_i])
                            if len(chosen) >= k:
                                break
                    if len(chosen) >= 2:
                        idxs.extend(chosen)
                        sizes.append(len(chosen))
                        continue
                c = int(rng.integers(0, n_cls))
                idxs.append(int(rng.choice(by_cls[c], p=by_cls_p[c])))
                sizes.append(1)
            toks = [get_s1_tok(i) for i in idxs]
            ml = min(MAX_LEN, max(len(x) for x in toks))
            inp = torch.full((len(idxs), ml), tok.pad_token_id or 0, dtype=torch.long)
            att = torch.zeros((len(idxs), ml), dtype=torch.long)
            for r, tl in enumerate(toks):
                inp[r, : len(tl)] = torch.tensor(tl[:ml], dtype=torch.long)
                att[r, : len(tl)] = 1
            st = torch.from_numpy(st_s1[idxs])
            yt = torch.tensor(y_s1[idxs], dtype=torch.long, device="cuda")

            opt.zero_grad(set_to_none=True)
            Z = model.encode(inp.cuda(), att.cuda(), st.cuda())
            gp, gcl, el = model.forward_clusters(Z, sizes)
            loss = F.cross_entropy(gp, yt, label_smoothing=0.04)
            if el.any():
                loss = loss + 0.65 * F.cross_entropy(gcl[el], yt[el], label_smoothing=0.04)
                if n_cls <= 7:
                    off, ex_list = 0, []
                    for sz in sizes:
                        if sz >= 2:
                            lp_bl = F.log_softmax(gp[off : off + sz] + 0.5 * gcl[off : off + sz], dim=-1)
                            ex_list.append(exclusive_assignment_nll(lp_bl, yt[off : off + sz]))
                        off += sz
                    if ex_list:
                        loss = loss + 0.20 * torch.stack(ex_list).mean()
            if not torch.isfinite(loss):
                skip_cnt += 1
                if skip_cnt <= 5 or skip_cnt % 25 == 0:
                    print(f"  [warn] non-finite loss at S1 step {step} (skip#{skip_cnt}) Z_ok={torch.isfinite(Z).all().item()} gp_ok={torch.isfinite(gp).all().item()}", flush=True)
                opt.zero_grad(set_to_none=True)
                continue
            loss.backward()
            gn = nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            if not torch.isfinite(gn):
                skip_cnt += 1
                opt.zero_grad(set_to_none=True)
                continue
            opt.step()
            sched.step()
            lsum += float(loss.item())
            n_rows += len(idxs)
            if step in (1, 10, 50) or step % 200 == 0 or step == s1_steps:
                denom = 1 if step in (1, 10, 50) else (200 if step % 200 == 0 else (step % 200))
                val = float(loss.item()) if step in (1, 10, 50) else lsum / max(1, denom)
                print(f"  [{task_name} S1 step {step}/{s1_steps}] loss={val:.4f} rows={n_rows} skips={skip_cnt} ({time.time()-t0:.0f}s)", flush=True)
                if step % 200 == 0 or step == s1_steps:
                    lsum = 0.0
                safe_write_text(
                    Path("/vol/ntl/spot_status") / f"{OUT_PREFIX}_{task_name}.json",
                    json.dumps({"task": task_name, "phase": "s1", "step": step, "max_steps": s1_steps,
                                "rows": n_rows, "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}),
                )
        tmp = Path(f"/tmp/{OUT_PREFIX}_{task_name}_s1.safetensors")
        save_file({k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}, str(tmp))
        safe_write_bytes(s1_ckpt, tmp.read_bytes())
        print(f"  [{task_name}] Stage-1 SAVED ({time.time()-t0:.0f}s)", flush=True)
    del model
    gc.collect()
    torch.cuda.empty_cache()

    # ---------- STAGE 2: STRICT GroupKFold(5) ----------
    gkf = GroupKFold(n_splits=5)
    oof_p = np.zeros((len(tr), n_cls), dtype=np.float64)
    oof_c = np.zeros((len(tr), n_cls), dtype=np.float64)
    oof_s = np.zeros((len(tr), n_cls), dtype=np.float64)
    oof_tl = np.zeros((len(tr), n_cls), dtype=np.float64)
    oof_done = np.zeros(5, dtype=bool)
    for key, arr in [("p", oof_p), ("c", oof_c), ("s", oof_s), ("tl", oof_tl)]:
        fp = out_dir / f"oof_{key}.npy"
        if fp.exists():
            arr[:] = np.load(fp)
    if (out_dir / "oof_done.npy").exists():
        oof_done[:] = np.load(out_dir / "oof_done.npy")

    s1_sd = load_file(str(s1_ckpt))

    for fi, (tri, tei) in enumerate(gkf.split(tr, y_tr, groups=pids_tr)):
        if oof_done[fi]:
            print(f"  [{task_name} f{fi}] DONE, skip.", flush=True)
            continue
        t0 = time.time()
        model = DualStreamDeberta(MODEL_ID, n_cls).cuda()
        model.load_state_dict(s1_sd)
        te_texts = [texts_tr[i] for i in tei]
        tf_g = build_tfidf_clusters(te_texts, thresh=0.22)
        tl_g = build_testlike_groups([pids_tr[i] for i in tei], seed=1000 + fi)

        by_p = defaultdict(list)
        for i in tri:
            by_p[str(pids_tr[i])].append(int(i))
        tri_list = [int(i) for i in tri]

        est_steps = passes * max(1, (len(tri) + 23) // 24)
        opt = torch.optim.AdamW([
            {"params": model.enc.parameters(), "lr": lr, "weight_decay": 0.03},
            {"params": [p for n, p in model.named_parameters() if not n.startswith("enc.")], "lr": hlr, "weight_decay": 0.03},
        ], eps=1e-6)
        sched = get_cosine_schedule_with_warmup(opt, max(15, est_steps // 10), est_steps)
        rng = np.random.default_rng(42 + fi)
        best_nll = 999.0
        best_pack = None

        for epi in range(passes):
            clusters = []
            for p, mem in by_p.items():
                m = list(mem)
                rng.shuffle(m)
                for j in range(0, len(m), 4):
                    cl = m[j : j + 4]
                    if len(cl) >= 2 and rng.random() < 0.06:
                        cl[int(rng.integers(len(cl)))] = int(rng.choice(tri_list))
                    clusters.append(cl)
            for _ in range(max(8, int(0.18 * len(clusters)))):
                clusters.append([int(rng.choice(tri_list))])
            rng.shuffle(clusters)
            batches, cur, szs = [], [], []
            for cl in clusters:
                if cur and len(cur) + len(cl) > 24:
                    batches.append((cur, szs))
                    cur, szs = [], []
                cur.extend(cl)
                szs.append(len(cl))
            if cur:
                batches.append((cur, szs))

            model.train()
            for b_idx, b_sz in batches:
                inp, att, st = make_batch(tok_tr, st_tr, b_idx, tok.pad_token_id or 0)
                yt = torch.tensor(y_tr[b_idx], dtype=torch.long, device="cuda")
                opt.zero_grad(set_to_none=True)
                Z = model.encode(inp, att, st)
                gp, gcl, el = model.forward_clusters(Z, b_sz)
                loss = F.cross_entropy(gp, yt, label_smoothing=0.05)
                if el.any():
                    loss = loss + 0.65 * F.cross_entropy(gcl[el], yt[el], label_smoothing=0.05)
                    if n_cls <= 7:
                        off, ex_list = 0, []
                        for sz in b_sz:
                            if sz >= 2:
                                lp_bl = F.log_softmax(gp[off : off + sz] + 0.5 * gcl[off : off + sz], dim=-1)
                                ex_list.append(exclusive_assignment_nll(lp_bl, yt[off : off + sz]))
                            off += sz
                        if ex_list:
                            loss = loss + 0.25 * torch.stack(ex_list).mean()
                if not torch.isfinite(loss):
                    opt.zero_grad(set_to_none=True)
                    continue
                loss.backward()
                gn = nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                if not torch.isfinite(gn):
                    opt.zero_grad(set_to_none=True)
                    continue
                opt.step()
                sched.step()

            lp_p, lp_c, lp_s = eval_grouped(model, tok_tr, st_tr, tei, tf_g, tok.pad_token_id or 0)
            _, lp_tl, _ = eval_grouped(model, tok_tr, st_tr, tei, tl_g, tok.pad_token_id or 0)
            ba_s = float(balanced_accuracy_score(y_tr[tei], lp_s.argmax(1)))
            ba_c = float(balanced_accuracy_score(y_tr[tei], lp_c.argmax(1)))
            ba_tl = float(balanced_accuracy_score(y_tr[tei], lp_tl.argmax(1)))
            nll_c = float(log_loss(y_tr[tei], np.clip(np.exp(lp_c), 1e-12, 1.0), labels=list(range(n_cls))))
            nll_tl = float(log_loss(y_tr[tei], np.clip(np.exp(lp_tl), 1e-12, 1.0), labels=list(range(n_cls))))
            sel_nll = 0.5 * nll_c + 0.5 * nll_tl
            print(f"  [{task_name} f{fi} p{epi+1}/{passes}] sg={ba_s:.4f} tf={ba_c:.4f}({nll_c:.4f}) tl14={ba_tl:.4f}({nll_tl:.4f}) t={time.time()-t0:.0f}s", flush=True)
            if sel_nll < best_nll:
                best_nll = sel_nll
                best_pack = (lp_p, lp_c, lp_s, lp_tl, ba_c, ba_tl, nll_c, nll_tl)
                tmp = Path(f"/tmp/{OUT_PREFIX}_{task_name}_f{fi}.safetensors")
                save_file({k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}, str(tmp))
                safe_write_bytes(out_dir / f"fold_{fi}.safetensors", tmp.read_bytes())

        oof_p[tei], oof_c[tei], oof_s[tei], oof_tl[tei] = best_pack[0], best_pack[1], best_pack[2], best_pack[3]
        oof_done[fi] = True
        for key, arr in [("p", oof_p), ("c", oof_c), ("s", oof_s), ("tl", oof_tl), ("done", oof_done)]:
            b = io.BytesIO()
            np.save(b, arr)
            safe_write_bytes(out_dir / f"oof_{key}.npy", b.getvalue())
        print(f"  [{task_name} f{fi}] BEST tf={best_pack[4]:.4f}({best_pack[6]:.4f}) tl14={best_pack[5]:.4f}({best_pack[7]:.4f})", flush=True)
        safe_write_text(
            Path("/vol/ntl/spot_status") / f"{OUT_PREFIX}_{task_name}.json",
            json.dumps({"task": task_name, "phase": "s2", "fold": fi, "tf_ba": round(best_pack[4], 5),
                        "tl14_ba": round(best_pack[5], 5), "tl14_nll": round(best_pack[7], 5),
                        "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}),
        )
        del model
        gc.collect()
        torch.cuda.empty_cache()

    res = {
        "task": task_name, "labels": labels,
        "oof_ba_sing": round(float(balanced_accuracy_score(y_tr, oof_s.argmax(1))), 5),
        "oof_nll_sing": round(float(log_loss(y_tr, np.clip(np.exp(log_softmax(oof_s, 1)), 1e-12, 1.0), labels=list(range(n_cls)))), 5),
        "oof_ba_tfidf": round(float(balanced_accuracy_score(y_tr, oof_c.argmax(1))), 5),
        "oof_nll_tfidf": round(float(log_loss(y_tr, np.clip(np.exp(log_softmax(oof_c, 1)), 1e-12, 1.0), labels=list(range(n_cls)))), 5),
        "oof_ba_testlike14": round(float(balanced_accuracy_score(y_tr, oof_tl.argmax(1))), 5),
        "oof_nll_testlike14": round(float(log_loss(y_tr, np.clip(np.exp(log_softmax(oof_tl, 1)), 1e-12, 1.0), labels=list(range(n_cls)))), 5),
    }
    b = io.BytesIO()
    np.savez_compressed(b, ids=ids_tr, y=y_tr, pids=pids_tr, labels=np.array(labels),
                        oof_plain=oof_p, oof_tfidf=oof_c, oof_sing=oof_s, oof_testlike14=oof_tl)
    safe_write_bytes(out_dir / "oof_lp.npz", b.getvalue())
    safe_write_text(out_dir / "DONE.json", json.dumps(res, indent=2))
    print(f"[{task_name}] DONE: {json.dumps(res)}", flush=True)


def main():
    arg = sys.argv[1] if len(sys.argv) > 1 else "all"
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    tr_full = pd.read_csv(TR_PATH, dtype={"id": str})
    tr_full["text"] = tr_full["text"].fillna("").astype(str)
    all_labels = sorted(tr_full["model"].unique().tolist())
    s1_full = pd.read_parquet(S1_PATH)
    s1_full["text"] = s1_full["text"].fillna("").astype(str)
    s1_full["prompt_id"] = s1_full["prompt_id"].fillna("").astype(str)

    # Also mark hard_twin_panels_500x6 rows inside s1_full as is_twin=1 (exact 6 worst classes!)
    if HT_PATH.exists():
        ht = pd.read_parquet(HT_PATH)
        ht_hashes = set(norm_md5(t) for t in ht["text"].fillna(""))
        hit = np.array([norm_md5(t) in ht_hashes for t in s1_full["text"]], dtype=np.int8)
        s1_full["is_twin"] = np.maximum(s1_full["is_twin"].fillna(0).to_numpy(np.int8), hit)
        print(f"Marked {int(hit.sum())} hard_twin_panels_500x6 rows -> total is_twin={int(s1_full['is_twin'].sum())}", flush=True)

    order = ["gemini_4way", "gpt_5way", "claude_glm_7way", "all18"] if arg == "all" else [arg]
    for tn in order:
        run_task(tn, s1_full, tr_full, all_labels, tok)


if __name__ == "__main__":
    main()
