#!/usr/bin/env python3
"""Opus #1 Neural Provenance + Dense-Embedding Prompt-Leak Audit on B300.

Strictly zero-pool host-only scorers (5-fold prompt-grouped CV on train.csv):
  1. Host-only Qwen3-8B-Base LoRA r=8 pairwise scorers:
       (a) gemini-3.7-flash vs gemini-3.8-flash (reroute poisoning audit!)
       (b) claude-fable-5 vs claude-opus-4-8 (safety-fallback poisoning audit!)
     For each pool source_dataset, outputs:
       n_pos, mean_pos, lambda_hat, SE, n_neg, mean_neg, delta_within_source.
  2. Dense-embedding 150-prompt leak audit (BAAI/bge-large-en-v1.5, fallback bge-base):
       Embeds train.csv (2699), validation_vault_2700 (2700), stage1_clean_v2 (485801),
       plus colton_gem37, colton_nonclaude, oporstone/clean_pool_v1 (if present),
       and gpt56_host (if present).
       Computes max cosine similarity to 150 train prompt centroids AND 2699 train rows.
  3. Saves full reports + per-row numpy arrays to /vol/ntl/reports/audit_v3/.

Usage: python3 ntl_provenance_audit.py [mode=all|reroute|dense]
"""
import gc
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from transformers import AutoModel, AutoTokenizer

torch.backends.cuda.enable_cudnn_sdp(False)
torch.backends.cuda.enable_flash_sdp(False)
torch.backends.cuda.enable_mem_efficient_sdp(True)
torch.backends.cuda.enable_math_sdp(True)

OUT = Path("/vol/ntl/reports/audit_v3")
OUT.mkdir(parents=True, exist_ok=True)
TR_PATH = Path("/vol/ntl/data/train.csv")
VT_PATH = Path("/vol/ntl/stage1_pools/raw/validation_vault_2700.parquet")
S1_PATH = Path("/vol/ntl/stage1_pools/stage1_clean_v2.parquet")


def load_hf_token():
    p = Path.home() / ".hf_token"
    if p.exists():
        t = p.read_text().strip()
        if t:
            os.environ["HF_TOKEN"] = t
            os.environ["HUGGING_FACE_HUB_TOKEN"] = t


def load_extra_corpora():
    rows = []
    # colton_gem37
    p1 = Path("/vol/ntl/new_ds2_clean/colton_gem37/ntl_panel_completion.csv")
    if p1.exists():
        d = pd.read_csv(p1)
        tc = "text" if "text" in d.columns else ("response" if "response" in d.columns else "passage")
        mc = "model" if "model" in d.columns else "label"
        rows.append(pd.DataFrame({
            "text": d[tc].fillna("").astype(str),
            "model": d[mc].astype(str),
            "source_dataset": "EXTRA::colton_gem37",
        }))
    # colton_nonclaude
    p2 = Path("/vol/ntl/new_ds2_clean/colton_nonclaude/passages.csv")
    if p2.exists():
        d = pd.read_csv(p2)
        tc = "text" if "text" in d.columns else ("response" if "response" in d.columns else "passage")
        mc = "model" if "model" in d.columns else "label"
        rows.append(pd.DataFrame({
            "text": d[tc].fillna("").astype(str),
            "model": d[mc].astype(str),
            "source_dataset": "EXTRA::colton_nonclaude",
        }))
    # gpt56_host
    p3 = Path("/vol/ntl/new_ds3/gpt56_host/passages.csv")
    if p3.exists():
        d = pd.read_csv(p3)
        tc = "text" if "text" in d.columns else ("response" if "response" in d.columns else "passage")
        mc = "model" if "model" in d.columns else "label"
        rows.append(pd.DataFrame({
            "text": d[tc].fillna("").astype(str),
            "model": d[mc].astype(str),
            "source_dataset": "EXTRA::gpt56_host",
        }))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=["text", "model", "source_dataset"])


class BinarySeqHead(nn.Module):
    def __init__(self, hdim):
        super().__init__()
        self.norm = nn.LayerNorm(hdim)
        self.fc = nn.Linear(hdim, 1)

    def forward(self, h, mask):
        m = mask.unsqueeze(-1).float()
        mean_p = (h * m).sum(1) / m.sum(1).clamp(min=1.0)
        return self.fc(self.norm(mean_p)).squeeze(-1)


def run_host_pairwise_audit(tr, pool_all, pos_model, neg_model, tag, base_id="Qwen/Qwen3-8B-Base",
                            max_len=384, epochs=5, bs=16, lr=8e-5):
    print(f"\n=== PAIRWISE HOST-ONLY AUDIT [{tag}]: {pos_model} (+) vs {neg_model} (-) ===", flush=True)
    sub_tr = tr[tr["model"].isin([pos_model, neg_model])].reset_index(drop=True)
    y = (sub_tr["model"] == pos_model).astype(np.int64).values
    groups = sub_tr["prompt_id"].values
    texts_tr = sub_tr["text"].tolist()
    print(f"Host rows: {len(sub_tr)} (pos={y.sum()}, neg={(1-y).sum()}, prompts={len(np.unique(groups))})", flush=True)

    sub_pool = pool_all[pool_all["model"].isin([pos_model, neg_model])].reset_index(drop=True)
    print(f"Pool rows to score: {len(sub_pool)} (pos={(sub_pool['model']==pos_model).sum()}, neg={(sub_pool['model']==neg_model).sum()})", flush=True)
    texts_p = sub_pool["text"].tolist()

    tok = AutoTokenizer.from_pretrained(base_id)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"

    # Pre-tokenize pool & train once
    enc_tr = tok(texts_tr, truncation=True, max_length=max_len, padding=False)
    enc_p = tok(texts_p, truncation=True, max_length=max_len, padding=False)

    # Sort pool by length for blazing fast bf16 scoring
    order_p = np.argsort([len(x) for x in enc_p["input_ids"]])

    def collate(enc, idxs):
        ids = [enc["input_ids"][i] for i in idxs]
        ml = max(len(x) for x in ids)
        ml = min(max_len, ((ml + 7) // 8) * 8)
        inp = np.full((len(ids), ml), tok.pad_token_id, dtype=np.int64)
        msk = np.zeros((len(ids), ml), dtype=np.int64)
        for r, x in enumerate(ids):
            inp[r, :len(x)] = x[:ml]
            msk[r, :len(x)] = 1
        return torch.from_numpy(inp).cuda(), torch.from_numpy(msk).cuda()

    gkf = GroupKFold(n_splits=5)
    oof = np.zeros(len(sub_tr), dtype=np.float32)
    pool_scores = np.zeros(len(sub_pool), dtype=np.float32)

    for fold, (ti, vi) in enumerate(gkf.split(sub_tr, y, groups)):
        t0 = time.time()
        base = AutoModel.from_pretrained(base_id, dtype=torch.bfloat16, device_map="cuda")
        cfg = LoraConfig(
            r=8, lora_alpha=16, lora_dropout=0.1,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
            bias="none",
        )
        model = get_peft_model(base, cfg)
        head = BinarySeqHead(base.config.hidden_size).cuda().float()
        opt = torch.optim.AdamW(
            list(p for p in model.parameters() if p.requires_grad) + list(head.parameters()),
            lr=lr, weight_decay=0.05,
        )
        rng = np.random.default_rng(42 + fold)
        best_auc = -1.0
        best_vi = None
        best_state = None
        best_head = None

        for ep in range(epochs):
            model.train()
            head.train()
            perm = rng.permutation(ti)
            ep_loss = 0.0
            nb = 0
            for s in range(0, len(perm), bs):
                b = perm[s:s+bs]
                inp, msk = collate(enc_tr, b)
                yb = torch.from_numpy(y[b].astype(np.float32)).cuda()
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    h = model(input_ids=inp, attention_mask=msk).last_hidden_state
                logits = head(h.float(), msk)
                loss = F.binary_cross_entropy_with_logits(logits, yb)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(list(p for p in model.parameters() if p.requires_grad) + list(head.parameters()), 1.0)
                opt.step()
                ep_loss += loss.item()
                nb += 1

            model.eval()
            head.eval()
            vp = np.zeros(len(vi), dtype=np.float32)
            with torch.no_grad():
                for s in range(0, len(vi), bs):
                    b = vi[s:s+bs]
                    inp, msk = collate(enc_tr, b)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        h = model(input_ids=inp, attention_mask=msk).last_hidden_state
                    vp[s:s+len(b)] = head(h.float(), msk).cpu().numpy()
            auc = roc_auc_score(y[vi], vp)
            if auc > best_auc:
                best_auc = auc
                best_vi = vp.copy()
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if "lora_" in k}
                best_head = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}

        oof[vi] = best_vi
        # Restore best and score pool
        sd = model.state_dict()
        for k, v in best_state.items():
            sd[k].copy_(v.cuda())
        head.load_state_dict({k: v.cuda() for k, v in best_head.items()})
        model.eval()
        head.eval()
        ps_f = np.zeros(len(sub_pool), dtype=np.float32)
        pbs = 64
        with torch.no_grad():
            for s in range(0, len(order_p), pbs):
                b = order_p[s:s+pbs]
                inp, msk = collate(enc_p, b)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    h = model(input_ids=inp, attention_mask=msk).last_hidden_state
                ps_f[b] = head(h.float(), msk).cpu().numpy()
        pool_scores += ps_f / 5.0
        print(f"  [{tag} f{fold}] best_auc={best_auc:.4f} ({time.time()-t0:.1f}s)", flush=True)
        del model, base, head, opt, best_state, best_head
        gc.collect()
        torch.cuda.empty_cache()

    oof_auc = float(roc_auc_score(y, oof))
    mu_pos = float(oof[y == 1].mean())
    mu_neg = float(oof[y == 0].mean())
    sd_pos = float(oof[y == 1].std() + 1e-6)
    sd_neg = float(oof[y == 0].std() + 1e-6)
    sp = math.sqrt(0.5 * (sd_pos**2 + sd_neg**2))
    d_prime = (mu_pos - mu_neg) / max(sp, 1e-6)
    print(f"\n[{tag}] OOF HOST AUC={oof_auc:.4f} | d'={d_prime:.3f} | mu_pos={mu_pos:+.3f} (sd={sd_pos:.3f}) | mu_neg={mu_neg:+.3f} (sd={sd_neg:.3f})", flush=True)

    # Source-level table
    sub_pool["score"] = pool_scores
    sub_pool.to_parquet(OUT / f"{tag}_pool_scores.parquet", index=False)
    np.savez(OUT / f"{tag}_oof.npz", id=sub_tr["id"].values, y=y, oof=oof, auc=oof_auc, d_prime=d_prime, mu_pos=mu_pos, mu_neg=mu_neg)

    rows = []
    denom = mu_pos - mu_neg
    for src, grp in sub_pool.groupby("source_dataset"):
        g_pos = grp[grp["model"] == pos_model]["score"].values
        g_neg = grp[grp["model"] == neg_model]["score"].values
        n_pos, n_neg = len(g_pos), len(g_neg)
        if n_pos == 0:
            continue
        m_pos = float(g_pos.mean())
        m_neg = float(g_neg.mean()) if n_neg > 0 else np.nan
        lam = float((mu_pos - m_pos) / denom) if abs(denom) > 1e-6 else np.nan
        se_lam = float(1.0 / (max(d_prime, 1e-3) * math.sqrt(n_pos)))
        delta = float(m_pos - m_neg) if n_neg > 0 else np.nan
        # Pair AUC within source if both classes present
        p_auc = float(roc_auc_score(
            np.r_[np.ones(n_pos), np.zeros(n_neg)],
            np.r_[g_pos, g_neg],
        )) if (n_pos >= 10 and n_neg >= 10) else np.nan
        rows.append({
            "source_dataset": src,
            "n_pos": n_pos, "m_pos": round(m_pos, 4),
            "lam_hat": round(lam, 3), "se_lam": round(se_lam, 3),
            "n_neg": n_neg, "m_neg": round(m_neg, 4) if n_neg > 0 else None,
            "delta": round(delta, 4) if n_neg > 0 else None,
            "within_src_auc": round(p_auc, 4) if not math.isnan(p_auc) else None,
        })
    res = pd.DataFrame(rows).sort_values("n_pos", ascending=False)
    res.to_csv(OUT / f"{tag}_sources.csv", index=False)
    print(f"\n[{tag}] SOURCE REPORT (host mu_pos={mu_pos:+.3f}, mu_neg={mu_neg:+.3f}, host AUC={oof_auc:.4f}):", flush=True)
    print(res.to_string(index=False), flush=True)
    return oof_auc, res


def run_dense_leak_audit(tr, vt, s1, extras, emb_id="BAAI/bge-large-en-v1.5", bs=512, max_len=384):
    print(f"\n=== DENSE EMBEDDING 150-PROMPT LEAK AUDIT ({emb_id}) ===", flush=True)
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(emb_id)
    model = AutoModel.from_pretrained(emb_id, dtype=torch.bfloat16, device_map="cuda")
    model.eval()

    def encode_all(texts, label):
        t1 = time.time()
        enc_lens = [min(len(x), max_len * 5) for x in texts]
        order = np.argsort(enc_lens)
        embs = None
        with torch.no_grad():
            for s in range(0, len(order), bs):
                b = order[s:s+bs]
                batch_t = [texts[i] for i in b]
                toks = tok(batch_t, truncation=True, max_length=max_len, padding=True, return_tensors="pt").to("cuda")
                out = model(**toks).last_hidden_state[:, 0]
                out = F.normalize(out.float(), dim=-1).half().cpu().numpy()
                if embs is None:
                    embs = np.zeros((len(texts), out.shape[1]), dtype=np.float16)
                embs[b] = out
                if (s // bs) % 100 == 0 and s > 0:
                    print(f"  [emb {label}] {s}/{len(texts)} ({time.time()-t1:.1f}s)", flush=True)
        print(f"  [emb {label}] DONE {len(texts)} rows in {time.time()-t1:.1f}s", flush=True)
        return embs

    e_tr = encode_all(tr["text"].tolist(), "train")
    e_vt = encode_all(vt["text"].tolist(), "vault")
    e_s1 = encode_all(s1["text"].tolist(), "s1_v2")
    e_ex = encode_all(extras["text"].tolist(), "extras") if len(extras) else None

    # Compute 150 train prompt centroids (normalized mean of ~18 answers per prompt)
    e_tr_t = torch.from_numpy(e_tr.astype(np.float32)).cuda()
    pids = tr["prompt_id"].unique()
    centroids = []
    for p in pids:
        m = (tr["prompt_id"].values == p)
        c = e_tr_t[m].mean(dim=0, keepdim=True)
        c = F.normalize(c, dim=-1)
        centroids.append(c)
    C_tr = torch.cat(centroids, dim=0)  # (150, D)

    def max_sims(e_arr, exclude_self=False):
        out_c = np.zeros(len(e_arr), dtype=np.float32)
        out_p = np.zeros(len(e_arr), dtype=np.float32)
        chunk = 16384
        for s in range(0, len(e_arr), chunk):
            x = torch.from_numpy(e_arr[s:s+chunk].astype(np.float32)).cuda()
            sim_c = x @ C_tr.T
            sim_p = x @ e_tr_t.T
            out_c[s:s+chunk] = sim_c.max(dim=1).values.cpu().numpy()
            if exclude_self:
                idx = torch.arange(s, s + len(x), device="cuda")
                sim_p.scatter_(1, idx.unsqueeze(1), -1.0)
            out_p[s:s+chunk] = sim_p.max(dim=1).values.cpu().numpy()
        return out_c, out_p

    vc, vp = max_sims(e_vt)
    sc, sp = max_sims(e_s1)
    ec, ep = max_sims(e_ex) if e_ex is not None else (np.array([]), np.array([]))
    tc, tp = max_sims(e_tr, exclude_self=True)

    np.savez(OUT / "dense_leak_audit.npz",
             tr_c=tc, tr_p=tp, vt_c=vc, vt_p=vp, s1_c=sc, s1_p=sp, ex_c=ec, ex_p=ep)

    print("\n--- DENSE COSINE CALIBRATION (max sim to 150 train centroids / 2699 passages) ---")
    for name, c, p in [("TRAIN(leave-1-out)", tc, tp), ("VAULT(disjoint)", vc, vp), ("S1_V2(485k)", sc, sp), ("EXTRAS", ec, ep)]:
        if len(c) == 0:
            continue
        qs = np.quantile(c, [0.5, 0.9, 0.95, 0.99, 0.995, 0.999])
        qp = np.quantile(p, [0.5, 0.9, 0.95, 0.99, 0.995, 0.999])
        print(f"  {name:20s} n={len(c):6d} | centroid q50/90/95/99/995/999={np.round(qs,3)} | passage q50/90/95/99/995/999={np.round(qp,3)}", flush=True)

    # Report counts above vault q99/q995/q999 AND fixed thresholds
    summary = {}
    for thr in [0.75, 0.80, 0.82, 0.85, 0.88, 0.90]:
        nv = int((vc >= thr).sum())
        ns = int((sc >= thr).sum())
        ne = int((ec >= thr).sum()) if len(ec) else 0
        summary[f"c>={thr}"] = {"vault": nv, "vault_pct": round(100*nv/len(vc), 3), "s1": ns, "s1_pct": round(100*ns/len(sc), 3), "extras": ne}
    for thr in [0.80, 0.85, 0.88, 0.90, 0.92, 0.95]:
        nv = int((vp >= thr).sum())
        ns = int((sp >= thr).sum())
        ne = int((ep >= thr).sum()) if len(ep) else 0
        summary[f"p>={thr}"] = {"vault": nv, "vault_pct": round(100*nv/len(vp), 3), "s1": ns, "s1_pct": round(100*ns/len(sp), 3), "extras": ne}
    print(json.dumps(summary, indent=2), flush=True)

    # Flag top leaking source datasets in S1_V2 using centroid >= 0.82 OR passage >= 0.88
    thr_c = float(np.quantile(vc, 0.995))
    thr_p = float(np.quantile(vp, 0.995))
    leak_mask = (sc >= thr_c) | (sp >= thr_p)
    print(f"\nUsing VAULT q99.5 thresholds: centroid>={thr_c:.3f}, passage>={thr_p:.3f} -> S1 flagged={leak_mask.sum()} ({100*leak_mask.mean():.2f}%)", flush=True)
    src_stats = s1.assign(leak=leak_mask).groupby("source_dataset")["leak"].agg(["count", "sum", "mean"]).sort_values("sum", ascending=False)
    src_stats.to_csv(OUT / "dense_leak_by_source.csv")
    print(src_stats.head(25).to_string(), flush=True)
    (OUT / "dense_leak_summary.json").write_text(json.dumps({"emb": emb_id, "thr_c_q995": thr_c, "thr_p_q995": thr_p, "s1_flagged": int(leak_mask.sum()), "table": summary}, indent=2))
    print(f"Dense audit finished in {time.time()-t0:.1f}s", flush=True)
    del model
    gc.collect()
    torch.cuda.empty_cache()


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    load_hf_token()
    tr = pd.read_csv(TR_PATH, dtype={"id": str})
    tr["text"] = tr["text"].fillna("").astype(str)
    vt = pd.read_parquet(VT_PATH)
    vt["text"] = vt["text"].fillna("").astype(str)
    s1 = pd.read_parquet(S1_PATH)
    s1["text"] = s1["text"].fillna("").astype(str)
    extras = load_extra_corpora()
    print(f"Loaded: tr={len(tr)}, vt={len(vt)}, s1={len(s1)}, extras={len(extras)}", flush=True)

    pool_all = pd.concat([
        s1[["text", "model", "source_dataset"]],
        extras[["text", "model", "source_dataset"]],
    ], ignore_index=True)

    if mode in ("all", "dense"):
        run_dense_leak_audit(tr, vt, s1, extras)

    if mode in ("all", "reroute"):
        run_host_pairwise_audit(tr, pool_all, "gemini-3.7-flash", "gemini-3.8-flash", "gem37_vs_38",
                                base_id="Qwen/Qwen3-8B-Base", max_len=384, epochs=5, bs=16, lr=8e-5)
        run_host_pairwise_audit(tr, pool_all, "claude-fable-5", "claude-opus-4-8", "fable_vs_opus48",
                                base_id="Qwen/Qwen3-8B-Base", max_len=384, epochs=5, bs=16, lr=8e-5)
    print("\nALL AUDITS COMPLETE.", flush=True)


if __name__ == "__main__":
    main()
