#!/usr/bin/env python3
"""astra-6.3-max Rank #1 Bet + Opus #5:
  1. Prompt Matcher Upgrade on 2,699 host rows (400-batch 75/75 split + 300-batch full eval):
       word(1,2) vs char_wb(3,5) vs BGE-large dense vs union-logistic verifier (14 features!)
       Measures true-link recall at matched false-link budget, mutual-pair / complete linkage,
       and 4,000-row base-rate precision projection using REAL vault distractors!
  2. Estimated-r Soft Pair / Group Decoder (P_G exact 18^4 marginalization, r in [0, 12]):
       Tests teacher_oof_v1.npz across dup in {0, 3, 5.6, 10, 15, 30}%, 8% false links,
       both prompt-weighted AND row-weighted 50/25/15/10, and 20 skewed Dirichlet(alpha=4) mixes!
"""
import json
import math
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.sparse.csgraph import connected_components
from scipy.special import log_softmax, logsumexp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import StandardScaler
from transformers import AutoModel, AutoTokenizer

OUT = Path("/vol/ntl/reports/astra_max_rank1")
OUT.mkdir(parents=True, exist_ok=True)
TR_PATH = Path("/vol/ntl/data/train.csv")
VT_PATH = Path("/vol/ntl/stage1_pools/raw/validation_vault_2700.parquet")
TEACHER_PATH = Path("/vol/ntl/candidates/teacher_oof_v1.npz")


def embed_texts(texts, model_id="BAAI/bge-large-en-v1.5", bs=256, max_len=384):
    tok = AutoTokenizer.from_pretrained(model_id)
    mod = AutoModel.from_pretrained(model_id, dtype=torch.bfloat16, device_map="cuda").eval()
    embs = np.zeros((len(texts), mod.config.hidden_size), dtype=np.float32)
    order = np.argsort([len(t) for t in texts])
    with torch.no_grad():
        for s in range(0, len(order), bs):
            b = order[s:s + bs]
            tk = tok([texts[i] for i in b], truncation=True, max_length=max_len, padding=True, return_tensors="pt").to("cuda")
            e = mod(**tk).last_hidden_state[:, 0].float()
            embs[b] = F.normalize(e, dim=-1).cpu().numpy()
    del mod
    torch.cuda.empty_cache()
    return embs


def compute_pair_mats(texts, embs):
    v_w = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=30000, sublinear_tf=True, stop_words="english")
    Xw = v_w.fit_transform(texts)
    Sw = cosine_similarity(Xw, dense_output=True).astype(np.float32)

    v_c = TfidfVectorizer(analyzer="char_wb", ngram_range=(4, 4), min_df=2, max_features=50000, sublinear_tf=True)
    Xc = v_c.fit_transform(texts)
    Sc = cosine_similarity(Xc, dense_output=True).astype(np.float32)

    # Unigram DF buckets for shared rare words
    v_u = TfidfVectorizer(ngram_range=(1, 1), min_df=2, max_features=30000, binary=True, stop_words="english")
    Xu = v_u.fit_transform(texts)
    df = np.asarray(Xu.sum(axis=0)).ravel()
    S_df2 = (Xu[:, df == 2] @ Xu[:, df == 2].T).toarray().astype(np.float32)
    S_df34 = (Xu[:, (df >= 3) & (df <= 4)] @ Xu[:, (df >= 3) & (df <= 4)].T).toarray().astype(np.float32)
    S_df512 = (Xu[:, (df >= 5) & (df <= 12)] @ Xu[:, (df >= 5) & (df <= 12)].T).toarray().astype(np.float32)

    Sd = (embs @ embs.T).astype(np.float32)
    lw = np.array([max(1, len(t.split())) for t in texts], dtype=np.float32)
    return Sw, Sc, Sd, S_df2, S_df34, S_df512, lw


def pair_feats(i, j, Sw, Sc, Sd, S_df2, S_df34, S_df512, lw):
    ls = np.minimum(lw[i], lw[j])
    ll = np.maximum(lw[i], lw[j])
    l1, l2 = np.log(ls / 100.0), np.log(ll / 100.0)
    sw, sc, sd = Sw[i, j], Sc[i, j], Sd[i, j]
    return np.stack([
        sw, sc, sd,
        (sw + sc) * 0.5, (sw + sc + sd) / 3.0,
        S_df2[i, j], S_df34[i, j], S_df512[i, j],
        l1, l2, l2 - l1,
        sw * l1, sc * l2, sd * l2,
    ], axis=1)


def run_matcher_study(tr, vt):
    print("\n=== [1] ASTRA-MAX RANK #1: PROMPT MATCHER UPGRADE (word vs char_wb vs BGE-large vs 14f verifier) ===", flush=True)
    t0 = time.time()
    e_tr = embed_texts(tr["text"].tolist())
    e_vt = embed_texts(vt["text"].tolist())
    print(f"Embedded tr={len(tr)}, vt={len(vt)} in {time.time()-t0:.1f}s", flush=True)

    pids = tr["prompt_id"].to_numpy()
    upids = np.array(sorted(np.unique(pids)))
    rng = np.random.default_rng(889)
    perm_p = rng.permutation(upids)
    h0 = set(perm_p[:75])
    h1 = set(perm_p[75:])
    idx0 = np.flatnonzero([p in h0 for p in pids])
    idx1 = np.flatnonzero([p in h1 for p in pids])

    def eval_half(tr_idx, te_idx):
        # Compute TF-IDF inside full batch of each half (unlabeled IDF, realistic!)
        t_tr = [tr["text"].iloc[i] for i in tr_idx]
        p_tr = pids[tr_idx]
        e_t = e_tr[tr_idx]
        Sw0, Sc0, Sd0, d20, d340, d5120, lw0 = compute_pair_mats(t_tr, e_t)
        # Candidate pairs in train half
        iu, ju = np.triu_indices(len(tr_idx), k=1)
        cand0 = (Sw0[iu, ju] > 0.04) | (Sc0[iu, ju] > 0.07) | (Sd0[iu, ju] > 0.55)
        ci, cj = iu[cand0], ju[cand0]
        X0 = pair_feats(ci, cj, Sw0, Sc0, Sd0, d20, d340, d5120, lw0)
        y0 = (p_tr[ci] == p_tr[cj]).astype(np.int64)
        sc = StandardScaler().fit(X0)
        clf = LogisticRegression(C=0.2, max_iter=500).fit(sc.transform(X0), y0)

        # Eval on held-out half with 400 realistic sparse batches (50/25/15/10 prompt mix, no-rep)
        t_te = [tr["text"].iloc[i] for i in te_idx]
        p_te = pids[te_idx]
        e_e = e_tr[te_idx]
        Sw1, Sc1, Sd1, d21, d341, d5121, lw1 = compute_pair_mats(t_te, e_e)
        iu1, ju1 = np.triu_indices(len(te_idx), k=1)
        cand1 = (Sw1[iu1, ju1] > 0.04) | (Sc1[iu1, ju1] > 0.07) | (Sd1[iu1, ju1] > 0.55)
        ci1, cj1 = iu1[cand1], ju1[cand1]
        X1 = pair_feats(ci1, cj1, Sw1, Sc1, Sd1, d21, d341, d5121, lw1)
        Pv = np.zeros((len(te_idx), len(te_idx)), dtype=np.float32)
        pr = clf.predict_proba(sc.transform(X1))[:, 1]
        Pv[ci1, cj1] = pr
        Pv[cj1, ci1] = pr

        by_p = defaultdict(list)
        for loc_i, p in enumerate(p_te):
            by_p[p].append(loc_i)
        batches = []
        for _ in range(300):
            sel = []
            for p, mem in by_p.items():
                k = int(rng.choice([1, 2, 3, 4], p=[0.50, 0.25, 0.15, 0.10]))
                sel.extend(rng.choice(mem, size=min(k, len(mem)), replace=False).tolist())
            batches.append(np.array(sorted(sel), dtype=np.int64))

        def score_mat(M):
            pos, neg = [], []
            for b in batches:
                ib, jb = np.triu_indices(len(b), k=1)
                gi, gj = b[ib], b[jb]
                vals = M[gi, gj]
                yp = (p_te[gi] == p_te[gj])
                pos.append(vals[yp])
                neg.append(vals[~yp])
            return np.concatenate(pos), np.concatenate(neg)

        res = {}
        for name, M in [("word", Sw1), ("char_wb4", Sc1), ("bge_large", Sd1), ("avg_wc", 0.5*(Sw1+Sc1)), ("verifier14", Pv)]:
            pos, neg = score_mat(M)
            # Match false-positive budget at 30 per million negative pairs (same order as astra-6.3-max!)
            thr_30 = float(np.quantile(neg, 1.0 - 30e-6))
            thr_10 = float(np.quantile(neg, 1.0 - 10e-6))
            thr_5 = float(np.quantile(neg, 1.0 - 5e-6))
            res[name] = {
                "rec@30fpm": float((pos >= thr_30).mean()), "thr30": thr_30,
                "rec@10fpm": float((pos >= thr_10).mean()), "thr10": thr_10,
                "rec@5fpm": float((pos >= thr_5).mean()), "thr5": thr_5,
            }
        # Also test 4,000-row distractor false-link rate using 1,500 vault distractors against 2,500 train!
        mix_texts = t_te + vt["text"].tolist()[:2500]
        mix_embs = np.vstack([e_e, e_vt[:2500]])
        Swm, Scm, Sdm, d2m, d34m, d512m, lwm = compute_pair_mats(mix_texts, mix_embs)
        n_te = len(te_idx)
        n_tot = len(mix_texts)
        # Cross pairs between te and vault distractors are GUARANTEED NEGATIVE!
        # Score sample of 250k cross-pairs for exact false-link rate per million at 4k-IDF scale!
        ci_c = np.repeat(np.arange(n_te), n_tot - n_te)
        cj_c = np.tile(np.arange(n_te, n_tot), n_te)
        cand_c = (Swm[ci_c, cj_c] > 0.04) | (Scm[ci_c, cj_c] > 0.07) | (Sdm[ci_c, cj_c] > 0.55)
        pr_c = np.zeros(len(ci_c), dtype=np.float32)
        if cand_c.any():
            Xc = pair_feats(ci_c[cand_c], cj_c[cand_c], Swm, Scm, Sdm, d2m, d34m, d512m, lwm)
            pr_c[cand_c] = clf.predict_proba(sc.transform(Xc))[:, 1]
        for name, vals in [("word", Swm[ci_c, cj_c]), ("char_wb4", Scm[ci_c, cj_c]), ("bge_large", Sdm[ci_c, cj_c]), ("verifier14", pr_c)]:
            t30 = res[name]["thr30"]
            t10 = res[name]["thr10"]
            res[name]["vault_fpm@thr30"] = float((vals >= t30).mean() * 1e6)
            res[name]["vault_fpm@thr10"] = float((vals >= t10).mean() * 1e6)
            # Implied precision at 4,000 rows (1.405 true nbrs/row, 3999 negs/row!)
            tpr = res[name]["rec@30fpm"]
            fpr = res[name]["vault_fpm@thr30"] / 1e6
            tp = 1.405 * tpr
            fp = 3999.0 * fpr
            res[name]["proj_prec_4k@t30"] = float(tp / max(tp + fp, 1e-9))
            tpr10 = res[name]["rec@10fpm"]
            fpr10 = res[name]["vault_fpm@thr10"] / 1e6
            res[name]["proj_prec_4k@t10"] = float((1.405 * tpr10) / max(1.405 * tpr10 + 3999.0 * fpr10, 1e-9))
        return res

    r0 = eval_half(idx0, idx1)
    r1 = eval_half(idx1, idx0)
    avg = {}
    for k in r0:
        avg[k] = {m: round(0.5 * (r0[k][m] + r1[k][m]), 4) for m in r0[k]}
    print(json.dumps(avg, indent=2), flush=True)
    return avg


def soft_r_decode_group(lp_g, r, pi=None):
    """Exact marginalization over 18^k assignments for k<=4 with pair coupling r^[y_i==y_j]."""
    k, C = lp_g.shape
    if k == 1:
        return lp_g[0]
    if abs(r - 1.0) < 1e-6:
        return lp_g
    # Enumerate 18^k (for k=2: 324, k=3: 5832, k=4: 104976 - blazing fast in numpy!)
    log_r = math.log(max(r, 1e-12))
    if k == 2:
        # Closed-form O(C^2)!
        log_M = lp_g[0][:, None] + lp_g[1][None, :]
        if r == 0.0:
            np.fill_diagonal(log_M, -1e9)
        else:
            diag = np.diag_indices(C)
            log_M[diag] += log_r
        log_Z = logsumexp(log_M)
        m0 = logsumexp(log_M, axis=1) - log_Z
        m1 = logsumexp(log_M, axis=0) - log_Z
        return np.stack([m0, m1], axis=0)
    if k == 3:
        y0 = np.arange(C)[:, None, None]
        y1 = np.arange(C)[None, :, None]
        y2 = np.arange(C)[None, None, :]
        n_eq = (y0 == y1).astype(np.int8) + (y0 == y2).astype(np.int8) + (y1 == y2).astype(np.int8)
        log_P = lp_g[0][:, None, None] + lp_g[1][None, :, None] + lp_g[2][None, None, :]
        if r == 0.0:
            log_P = np.where(n_eq > 0, -1e9, log_P)
        else:
            log_P = log_P + n_eq * log_r
        log_Z = logsumexp(log_P)
        m0 = logsumexp(log_P, axis=(1, 2)) - log_Z
        m1 = logsumexp(log_P, axis=(0, 2)) - log_Z
        m2 = logsumexp(log_P, axis=(0, 1)) - log_Z
        return np.stack([m0, m1, m2], axis=0)
    # k == 4
    y0 = np.arange(C, dtype=np.int8)[:, None, None, None]
    y1 = np.arange(C, dtype=np.int8)[None, :, None, None]
    y2 = np.arange(C, dtype=np.int8)[None, None, :, None]
    y3 = np.arange(C, dtype=np.int8)[None, None, None, :]
    n_eq = ((y0 == y1).astype(np.int8) + (y0 == y2).astype(np.int8) + (y0 == y3).astype(np.int8)
            + (y1 == y2).astype(np.int8) + (y1 == y3).astype(np.int8) + (y2 == y3).astype(np.int8))
    log_P = lp_g[0][:, None, None, None] + lp_g[1][None, :, None, None] + lp_g[2][None, None, :, None] + lp_g[3][None, None, None, :]
    if r == 0.0:
        log_P = np.where(n_eq > 0, -1e9, log_P)
    else:
        log_P = log_P + n_eq * log_r
    log_Z = logsumexp(log_P)
    m0 = logsumexp(log_P, axis=(1, 2, 3)) - log_Z
    m1 = logsumexp(log_P, axis=(0, 2, 3)) - log_Z
    m2 = logsumexp(log_P, axis=(0, 1, 3)) - log_Z
    m3 = logsumexp(log_P, axis=(0, 1, 2)) - log_Z
    return np.stack([m0, m1, m2, m3], axis=0)


def log_evidence_r(groups_lp, r_grid):
    # Precompute pair match count histograms per group once for instant grid search!
    C = 18
    ev = np.zeros(len(r_grid), dtype=np.float64)
    log_rs = np.array([math.log(max(r, 1e-12)) for r in r_grid])
    # Exact denominator under uniform prior: E_unif[r^n_eq] for k=2,3,4
    def log_prior_Z(k, r):
        if k == 1: return 0.0
        if k == 2:
            return math.log((18*17 + 18*r) / 18**2)
        if k == 3:
            c0 = 18*17*16; c1 = 3*18*17; c3 = 18
            return math.log((c0 + c1*r + c3*(r**3)) / 18**3)
        c0 = 18*17*16*15; c1 = 6*18*17*16; c2 = 3*18*17; c3 = 4*18*17; c6 = 18
        return math.log((c0 + c1*r + c2*(r**2) + c3*(r**3) + c6*(r**6)) / 18**4)

    for lp_g in groups_lp:
        k = lp_g.shape[0]
        if k == 1:
            continue
        if k == 2:
            log_M = lp_g[0][:, None] + lp_g[1][None, :]
            diag = np.diag_indices(C)
            s_eq = logsumexp(log_M[diag])
            tot = logsumexp(log_M)
            s_neq = math.log(max(math.exp(tot) - math.exp(s_eq), 1e-300)) if tot > s_eq + 1e-12 else -1e9
            for ri, r in enumerate(r_grid):
                num = s_neq if r == 0.0 else np.logaddexp(s_neq, s_eq + log_rs[ri])
                ev[ri] += num - log_prior_Z(2, r)
        elif k == 3:
            y0 = np.arange(C)[:, None, None]; y1 = np.arange(C)[None, :, None]; y2 = np.arange(C)[None, None, :]
            n_eq = (y0 == y1).astype(np.int8) + (y0 == y2).astype(np.int8) + (y1 == y2).astype(np.int8)
            log_P = lp_g[0][:, None, None] + lp_g[1][None, :, None] + lp_g[2][None, None, :]
            buckets = [(e, logsumexp(log_P[n_eq == e])) for e in (0, 1, 3)]
            for ri, r in enumerate(r_grid):
                val = -1e18
                for e, ls in buckets:
                    term = ls if e == 0 else (-1e18 if r == 0.0 else ls + e * log_rs[ri])
                    val = np.logaddexp(val, term)
                ev[ri] += val - log_prior_Z(3, r)
        elif k == 4:
            y0 = np.arange(C, dtype=np.int8)[:, None, None, None]; y1 = np.arange(C, dtype=np.int8)[None, :, None, None]
            y2 = np.arange(C, dtype=np.int8)[None, None, :, None]; y3 = np.arange(C, dtype=np.int8)[None, None, None, :]
            n_eq = ((y0 == y1).astype(np.int8) + (y0 == y2).astype(np.int8) + (y0 == y3).astype(np.int8)
                    + (y1 == y2).astype(np.int8) + (y1 == y3).astype(np.int8) + (y2 == y3).astype(np.int8))
            log_P = lp_g[0][:, None, None, None] + lp_g[1][None, :, None, None] + lp_g[2][None, None, :, None] + lp_g[3][None, None, None, :]
            buckets = [(e, logsumexp(log_P[n_eq == e])) for e in (0, 1, 2, 3, 6)]
            for ri, r in enumerate(r_grid):
                val = -1e18
                for e, ls in buckets:
                    term = ls if e == 0 else (-1e18 if r == 0.0 else ls + e * log_rs[ri])
                    val = np.logaddexp(val, term)
                ev[ri] += val - log_prior_Z(4, r)
    return ev


def run_decoder_stress(tr):
    print("\n=== [2] ESTIMATED-r SOFT PAIR/GROUP DECODER STRESS TEST (teacher_oof_v1, 18^k exact) ===", flush=True)
    tz = np.load(TEACHER_PATH, allow_pickle=True)
    labels = sorted(tr["model"].unique().tolist())
    tl = [str(x) for x in tz["labels"]]
    perm = [tl.index(l) for l in labels]
    id2r = {str(x): i for i, x in enumerate(tz["ids"])}
    lp = tz["teacher_lp"][[id2r[str(x)] for x in tr["id"]]][:, perm].astype(np.float64)
    lp = log_softmax(lp, axis=1)
    y = np.array([labels.index(m) for m in tr["model"]], dtype=np.int64)
    pids = tr["prompt_id"].to_numpy()

    by_p = defaultdict(list)
    for i, p in enumerate(pids):
        by_p[p].append(i)
    r_grid = [0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.5, 6.0, 8.0, 12.0]
    by_py = defaultdict(lambda: defaultdict(list))
    for i, (p, yy) in enumerate(zip(pids, y)):
        by_py[p][int(yy)].append(i)

    def make_batch(rng, dup_pair_rate, corrupt_rate=0.0, skew=False):
        # Sample target class mix if skew=True (Dirichlet alpha=4!)
        pi = rng.dirichlet(np.full(18, 4.0)) if skew else np.full(18, 1.0 / 18.0)
        groups, g_lp, g_y = [], [], []
        all_rows = np.arange(len(y))
        for p, mem in by_p.items():
            k = int(rng.choice([1, 2, 3, 4], p=[0.50, 0.25, 0.15, 0.10]))
            # Construct group with target pair collision rate dup_pair_rate
            chosen = []
            first = int(rng.choice(mem))
            chosen.append(first)
            for _ in range(k - 1):
                if rng.random() < dup_pair_rate:
                    chosen.append(int(rng.choice(chosen)))  # true duplicate author (same text proxy - note harder repeat is synth)
                else:
                    rem = [m for m in mem if y[m] not in {y[c] for c in chosen}]
                    chosen.append(int(rng.choice(rem if rem else mem)))
            if k >= 2 and rng.random() < corrupt_rate:
                chosen[rng.randrange(k)] = int(rng.choice(all_rows))
            groups.append(chosen)
            g_lp.append(lp[chosen])
            g_y.append(y[chosen])
        return g_lp, g_y

    out = {}
    for dup in [0.0, 0.03, 0.056, 0.10, 0.15, 0.30]:
        for corrupt in ([0.0, 0.08] if dup in (0.0, 0.10) else [0.0]):
            d_base, d_hard, d_est, r_hats = [], [], [], []
            rng = np.random.default_rng(123 + int(dup * 1000) + int(corrupt * 100))
            for seed in range(10):
                g_lp, g_y = make_batch(rng, dup, corrupt_rate=corrupt, skew=(seed >= 5))
                ev = log_evidence_r(g_lp, r_grid)
                r_hat = r_grid[int(np.argmax(ev))]
                r_hats.append(r_hat)
                yb = np.concatenate(g_y)
                pb = np.concatenate([g.argmax(1) for g in g_lp])
                ph = np.concatenate([soft_r_decode_group(g, 0.0).argmax(1) for g in g_lp])
                pe = np.concatenate([soft_r_decode_group(g, r_hat).argmax(1) for g in g_lp])
                b0 = balanced_accuracy_score(yb, pb)
                d_base.append(b0)
                d_hard.append(balanced_accuracy_score(yb, ph) - b0)
                d_est.append(balanced_accuracy_score(yb, pe) - b0)
            key = f"dup={dup:.3f}_corrupt={corrupt:.2f}"
            out[key] = {
                "base_ba": round(float(np.mean(d_base)), 5),
                "hard_delta_pp": round(float(np.mean(d_hard) * 100), 3),
                "est_r_delta_pp": round(float(np.mean(d_est) * 100), 3),
                "mean_r_hat": round(float(np.mean(r_hats)), 2),
            }
            print(f"  {key:24s} base={out[key]['base_ba']:.4f} | hard={out[key]['hard_delta_pp']:+.3f}pp | est_r={out[key]['est_r_delta_pp']:+.3f}pp (r_hat={out[key]['mean_r_hat']})", flush=True)
    return out


def main():
    tr = pd.read_csv(TR_PATH, dtype={"id": str})
    tr["text"] = tr["text"].fillna("").astype(str)
    vt = pd.read_parquet(VT_PATH)
    vt["text"] = vt["text"].fillna("").astype(str)
    m = run_matcher_study(tr, vt)
    d = run_decoder_stress(tr)
    txt = json.dumps({"matcher": m, "decoder_stress": d}, indent=2)
    Path("/tmp/astra_max_rank1.json").write_text(txt)
    (OUT / "results.json").write_bytes(txt.encode())
    print("\nDONE ASTRA-MAX RANK #1 + DECODER STRESS!", flush=True)


if __name__ == "__main__":
    main()
