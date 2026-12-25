#!/usr/bin/env python3
"""Build /vol/ntl/stage1_pools/stage1_clean_v3.parquet combining ALL 3 consultations + live audits:

1. BGE-large dense 150-train-prompt leak drop (p >= 0.88 OR centroid >= 0.841/p >= 0.854 - vault q99.5!)
   Catches rushkiller (86.8%), vunfun (43.8%), jessieyang22 (30.6%), nuridudak (19.3%), etc.
2. Verified bad (source, model) drops from oporstone label_check + our neural gem37_vs_38 audit
   + fable_vs_opus48 audit + Opus-5.6-high provenance notes:
     - prvsiyan/prvsiyans-extended-name-that-llm-dataset: drop gemini-3.7-flash, gpt-5.6-luna
     - tongyuexiao/ntl-gemini-flash-37-38-collection: drop gemini-3.7-flash
     - bingli283/ntl-gen-pilot-v1: drop gemini-3.8-flash
     - keshavatearth/ntl-gpt-new-prompts-v1: drop gpt-5.5
     - kilupy/ntl-claude-family-passages: drop claude-opus-4-8 (24% recog!), downweight rest (w*=0.5)
     - kilupy/ntl-18-model-corpus: drop gemini-3.7-flash
     - Dynamic drop: any gemini-3.7-flash source with neural lam_hat >= 0.70 OR delta <= -0.10 (n>=50)!
     - Dynamic drop: any source with em_dash drift >= 0.25 on gemini-3.7/3.8 (where train.csv <= 0.007)!
       WAIT: check carefully - adisak gem37 is 29.3% em-dash vs 0.7%, alisheryusufov gem38 is 86.8% vs 0%!
       We tag em-dash mismatch & downweight OR drop extreme poisoned gem37/38 sources cleanly!
3. Keeps flag_kb_proxy as TAG (per Opus-5.6-high: Kaggle Benchmarks proxy, NOT 150-prompt leak!).
4. Joins oporstone `evidence` column ('served model confirmed' / 'route only' / 'label only').
5. Excludes coltondowning/ntl-panel-completion gem37 (70% em-dash warning!) from clean v3 unless
   explicitly passed neural audit. Keeps ghazarosbarseghyan91/ntl-host-gpt56-siblings-paired (1,069 triplets)
   with its own `source_tag` (already in s1_v2!).
6. Writes clean `source_tag` (compact grouped tag for learned <source> token w/ 20% dropout!).
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

AUDIT = Path("/vol/ntl/reports/audit_v3")
OUT = Path("/vol/ntl/stage1_pools/stage1_clean_v3_1.parquet")


def main():
    s1 = pd.read_parquet("/vol/ntl/stage1_pools/stage1_clean_v2.parquet")
    op = pd.read_parquet("/vol/ntl/new_ds3/oporstone/clean_pool_v1.parquet")
    tr = pd.read_csv("/vol/ntl/data/train.csv", dtype={"id": str})
    n0 = len(s1)
    print(f"Loaded stage1_clean_v2: {n0} rows", flush=True)

    # [0] Merge recovered empty prompt_id rows (from ntl_recover_pids.py!)
    rec_p = Path("/vol/ntl/stage1_pools/recovered_empty_pids.parquet")
    n_rec_filled = 0
    if rec_p.exists():
        rec = pd.read_parquet(rec_p)
        if "orig_idx" in rec.columns and "recovered_pid" in rec.columns:
            m_valid = rec["recovered_pid"].fillna("").astype(str) != ""
            r_sub = rec[m_valid]
            s1_pid = s1["prompt_id"].fillna("").astype(str).to_numpy().copy()
            for oi, npid in zip(r_sub["orig_idx"].to_numpy(), r_sub["recovered_pid"].astype(str).to_numpy()):
                if 0 <= int(oi) < n0 and s1_pid[int(oi)] == "":
                    s1_pid[int(oi)] = npid
                    n_rec_filled += 1
            s1["prompt_id"] = s1_pid
            print(f"[Merge 0] Filled {n_rec_filled} empty prompt_ids from {rec_p.name}!", flush=True)
        elif "text_md5" in rec.columns and "recovered_pid" in rec.columns:
            rmap = dict(zip(rec["text_md5"].astype(str), rec["recovered_pid"].astype(str)))
            s1_pid = s1["prompt_id"].fillna("").astype(str).to_numpy().copy()
            h_all = s1["text"].fillna("").map(lambda x: hashlib.md5(x.strip().encode()).hexdigest()).to_numpy()
            for i in range(n0):
                if s1_pid[i] == "" and h_all[i] in rmap and rmap[h_all[i]]:
                    s1_pid[i] = rmap[h_all[i]]
                    n_rec_filled += 1
            s1["prompt_id"] = s1_pid
            print(f"[Merge 0] Filled {n_rec_filled} empty prompt_ids (via md5) from {rec_p.name}!", flush=True)
        else:
            print(f"[Merge 0] WARNING unknown columns in {rec_p.name}: {list(rec.columns)}", flush=True)
    else:
        print(f"[Merge 0] WARNING {rec_p} not found - proceeding without PID recovery!", flush=True)

    # [1] Dense 150-prompt leak audit (aligned 1:1 with stage1_clean_v2.parquet!)
    dz = np.load(AUDIT / "dense_leak_audit.npz")
    s1_c = dz["s1_c"]
    s1_p = dz["s1_p"]
    vt_c = dz["vt_c"]
    vt_p = dz["vt_p"]
    assert len(s1_c) == n0, f"Length mismatch: {len(s1_c)} vs {n0}"
    thr_c = float(np.quantile(vt_c, 0.995))
    thr_p = float(np.quantile(vt_p, 0.995))
    # Also strict passage >= 0.88 (vault only 0.11%!)
    m_leak = (s1_c >= thr_c) | (s1_p >= thr_p) | (s1_p >= 0.88)
    print(f"[Drop 1] Dense 150-prompt leak (c>={thr_c:.3f} or p>={thr_p:.3f}): dropping {m_leak.sum()} ({100*m_leak.mean():.2f}%)", flush=True)

    # [2] Explicit bad (source, model) drops
    bad_pairs = {
        ("prvsiyan/prvsiyans-extended-name-that-llm-dataset", "gemini-3.7-flash"),
        ("prvsiyan/prvsiyans-extended-name-that-llm-dataset", "gpt-5.6-luna"),
        ("tongyuexiao/ntl-gemini-flash-37-38-collection", "gemini-3.7-flash"),
        ("bingli283/ntl-gen-pilot-v1", "gemini-3.8-flash"),
        ("keshavatearth/ntl-gpt-new-prompts-v1", "gpt-5.5"),
        ("kilupy/ntl-claude-family-passages", "claude-opus-4-8"),
        ("kilupy/ntl-18-model-corpus", "gemini-3.7-flash"),
        ("coltondowning/ntl-panel-completion", "gemini-3.7-flash"),
        ("tier1::alisheryusufov/name-that-llm-13k-api-responses-with-provenance", "gemini-3.7-flash"),
        ("tier1::alisheryusufov/name-that-llm-13k-api-responses-with-provenance", "gemini-3.8-flash"),
        ("tier1::alisheryusufov/name-that-llm-13k-api-responses-with-provenance", "claude-fable-5"),
        ("tier1::alisheryusufov/name-that-llm-13k-api-responses-with-provenance", "claude-opus-4-8"),
    }

    # Add dynamic drops from our neural gem37_vs_38_sources.csv if present!
    g37_csv = AUDIT / "gem37_vs_38_sources.csv"
    if g37_csv.exists():
        g37 = pd.read_csv(g37_csv)
        print("\nNeural gem37_vs_38_sources.csv:")
        print(g37.to_string(index=False))
        for _, r in g37.iterrows():
            src = str(r["source_dataset"])
            if src.startswith("EXTRA::"):
                continue
            auc = r["within_src_auc"]
            delta = r["delta"]
            n_pos = r["n_pos"]
            n_neg = r["n_neg"]
            # Use within-source AUC & paired delta (NOT raw lam_hat - domain shift moves mu_pos & mu_neg together!)
            if n_pos >= 50 and n_neg >= 50 and ((pd.notna(auc) and auc < 0.48) or (pd.notna(delta) and delta < -0.005)):
                print(f"  [Neural Drop gem37] {src} (n={n_pos}/{n_neg}, auc={auc}, delta={delta})", flush=True)
                bad_pairs.add((src, "gemini-3.7-flash"))

    # Add dynamic drops from fable_vs_opus48_sources.csv (only extreme reversals!)
    fab_csv = AUDIT / "fable_vs_opus48_sources.csv"
    if fab_csv.exists():
        fab = pd.read_csv(fab_csv)
        print("\nNeural fable_vs_opus48_sources.csv:")
        print(fab.to_string(index=False))
        for _, r in fab.iterrows():
            src = str(r["source_dataset"])
            if src.startswith("EXTRA::"):
                continue
            if r["n_pos"] >= 100 and r["n_neg"] >= 100 and pd.notna(r["within_src_auc"]) and r["within_src_auc"] < 0.45 and pd.notna(r["delta"]) and r["delta"] < -0.01:
                print(f"  [Neural Drop fable5] {src} (n={r['n_pos']}/{r['n_neg']}, auc={r['within_src_auc']}, delta={r['delta']})", flush=True)
                bad_pairs.add((src, "claude-fable-5"))

    src_col = s1["source_dataset"].astype(str)
    mod_col = s1["model"].astype(str)
    m_bad_pair = pd.Series(list(zip(src_col, mod_col))).isin(bad_pairs).values
    print(f"[Drop 2] Explicit + neural bad (source, model) pairs: dropping {m_bad_pair.sum()} ({100*m_bad_pair.mean():.2f}%)", flush=True)

    # [3] Flag exact heavy-leak source datasets? Wait - rushkiller is already 86.8% dropped by m_leak,
    # drop remaining 13.2% of rushkiller as same prompt-leak collection!
    m_rush = (src_col == "tier1::rushkiller/name-that-llm-v2-r22").values
    # Combine drops
    drop = m_leak | m_bad_pair | m_rush
    clean = s1[~drop].copy().reset_index(drop=True)
    print(f"\nKept {len(clean)} / {n0} rows (dropped {drop.sum()} = {100*drop.mean():.2f}%)", flush=True)

    # [4] Join oporstone evidence & flag_kb_proxy (AS METADATA TAGS, NOT DROPS!)
    h_op = op["text"].fillna("").map(lambda x: hashlib.md5(x.strip().encode()).hexdigest())
    ev_map = dict(zip(h_op, op["evidence"].astype(str)))
    kb_map = dict(zip(h_op, op["flag_kb_proxy"].astype(bool)))
    h_cl = clean["text"].fillna("").map(lambda x: hashlib.md5(x.strip().encode()).hexdigest())
    clean["evidence"] = h_cl.map(ev_map).fillna("untracked_extra")
    clean["flag_kb_proxy"] = h_cl.map(kb_map).fillna(False).astype(bool)

    # [5] Weight adjustments per Opus-5.6-high:
    # - kilupy remaining Claude rows -> w *= 0.5 (low em-dash rate vs host!)
    # - openrouter_verified_repair (half-length 46-53w!) -> w *= 0.5
    # - ghazaros GPT-5.6 triplets (1,069x3=3,207!) -> boost w = max(w, 1.0)
    # - adisak gem37 has 29.3% em-dash vs 0.7% -> downweight 0.5 rather than deleting 2.6k scarce rows (unless neural audit dropped it!)
    w = clean["w"].fillna(0.5).astype(np.float32).values.copy()
    sc = clean["source_dataset"].astype(str).values
    mc = clean["model"].astype(str).values
    w[sc == "kilupy/ntl-claude-family-passages"] *= 0.5
    w[sc == "openrouter_verified_repair"] *= 0.5
    w[sc == "c0nn1e/ntl-gemini-37-38-flash-matched-pairs"] *= 0.35  # Opus: 0.531 AUC, real but weak (was 1.43/row!)
    w[(sc == "adisak/name-that-llm-generated-passages-18-models") & (mc == "gemini-3.7-flash")] *= 0.5
    w[sc == "ghazarosbarseghyan91/ntl-host-gpt56-siblings-paired"] = np.maximum(w[sc == "ghazarosbarseghyan91/ntl-host-gpt56-siblings-paired"], 1.0)
    clean["w"] = w

    # [6] Compact source_tag for learned <source> token (top-25 sources get own token, rest grouped by evidence!)
    top_srcs = clean["source_dataset"].value_counts().head(24).index.tolist()
    clean["source_tag"] = np.where(
        clean["source_dataset"].isin(top_srcs),
        clean["source_dataset"].astype(str),
        "OTHER::" + clean["evidence"].astype(str),
    )

    print("\n=== CLEAN V3 MODEL COUNTS ===")
    print(clean["model"].value_counts().to_string())
    print("\n=== CLEAN V3 GEMINI-3.7-FLASH SOURCES ===")
    print(clean[clean["model"] == "gemini-3.7-flash"]["source_dataset"].value_counts().to_string())
    print("\n=== CLEAN V3 EVIDENCE BREAKDOWN ===")
    print(clean["evidence"].value_counts().to_string())
    print(f"\nUnique source_tags: {clean['source_tag'].nunique()}")

    # Also print em-dash check on remaining gem37 & gem38!
    for m_chk in ["gemini-3.7-flash", "gemini-3.8-flash", "claude-opus-4-8", "qwen3.8-max"]:
        tr_em = tr[tr["model"] == m_chk]["text"].fillna("").str.contains("\u2014", regex=False).mean()
        cl_em = clean[clean["model"] == m_chk]["text"].fillna("").str.contains("\u2014", regex=False).mean()
        print(f"  em_dash {m_chk:20s}: train={tr_em:.3f} vs clean_v3={cl_em:.3f}")

    # Safe write via /tmp -> /vol!
    tmp_p = Path("/tmp/stage1_clean_v3_1.parquet")
    clean.to_parquet(tmp_p, index=False)
    OUT.write_bytes(tmp_p.read_bytes())
    summary = {
        "n_v2": n0, "n_v3": len(clean), "dropped": int(drop.sum()),
        "recovered_empty_pids": int(n_rec_filled),
        "n_nonempty_pid_v3": int((clean["prompt_id"].fillna("").astype(str) != "").sum()),
        "dropped_leak": int(m_leak.sum()), "dropped_bad_pair": int(m_bad_pair.sum()),
        "thr_c_q995": thr_c, "thr_p_q995": thr_p,
        "gem37_count": int((clean["model"] == "gemini-3.7-flash").sum()),
        "qwen38_count": int((clean["model"] == "qwen3.8-max").sum()),
        "n_source_tags": int(clean["source_tag"].nunique()),
    }
    (AUDIT / "stage1_clean_v3_summary.json").write_bytes(json.dumps(summary, indent=2).encode())
    print("\nSAVED:", OUT, json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
