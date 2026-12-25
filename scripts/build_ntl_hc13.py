#!/usr/bin/env python3
"""Build ntl-hc13-r64-q14pair from ntl-hc12-fast v2.

Upgrades:
  1. Unflattens ultramathi/ntl-onestage-r64-bundle-v1 (flat filenames -> zero-zip, zero-/tmp upload!)
     via symlinks into /kaggle/temp/r64_ckpts/{main,m24,gemini,gpt,cg}/{adapter/,} in 0.01s.
  2. Swaps our readers to r=64 fam03 12k exact zero-SVD rank=320 soups:
       - os_muse30b_8l_r64_soup5 (w=0.74, +1.33pp TR / +1.39pp VT vs old r=32!)
       - os_m24_8l_r64_soup5     (w=0.26, +1.37pp TR / +3.06pp VT vs old m24!)
     Drops redundant os_nemo12b_soup5 (0.002 weight in nested 5-fold CV!).
  3. Upgrades family specialists to ALL 3 clean_v4 Muse 5-fold soups (exact rank=320):
       - spec_gemini_8l_v4 (src=0 <unknown>, tw=1.0, lam=0.10, fam_temp=1.0)
       - spec_gpt_8l_v4    (src=1 <host>,    tw=1.0, lam=0.20, fam_temp=0.9)
       - spec_cg_8l_v4_claude5 (src=1 <host>, tw=1.0, lam=0.20, apply_cols=[0,1,2,3,4] -> Claude-5 ONLY, leaving GLM untouched!)
  4. Adds emilianoneosephiroth/ntl-qwen3-14b-pair-adapters (Apache-2.0, reuses mounted Qwen3-14B-Base,
     SDPA + highest TF-IDF cosine same-group partner [+3.06pp over random peer!], T=1.88, pair_share=0.15!).
  5. Strict timeout-proof guards: --native_share 0.0, --sinkhorn 0.0, --bicl_latest_start_h 5.3.
  6. Patches FAST_COMMIT smoke check (cell 26) to test apply_cols slice AND pair_reader_worker.py on 2xT4!
"""
import argparse, ast, json, re, shutil
from pathlib import Path

PAIR_WORKER = r'''%%writefile pair_reader_worker.py
"""Qwen3-14B causal pair reader (generalsubhra Apache-2.0), upgraded with:
  1. SDPA attention (falls back to eager on any issue)
  2. Highest TF-IDF cosine neighbor inside each inferred prompt group (+3.06pp on vault vs arbitrary cand[0]!)
  3. Merged 5-fold FP16 layers 0..27 (zero hook overhead, single forward pass)
"""
import argparse, gc, json, os, time
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import numpy as np
import pandas as pd
import torch
from safetensors.torch import load_file
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

LABELS = [
    "claude-fable-5", "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5", "claude-sonnet-5",
    "gemini-3.1-pro-preview", "gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash", "glm-5.3",
    "glm-5.3-flash", "gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-6-astra",
    "kimi-k3", "qwen3.8-max",
]

def log(*x):
    print("[pair]", *x, flush=True)

def build_partners_best_sim(texts, groups):
    n = len(texts)
    by_g = {}
    for i, g in enumerate(groups):
        by_g.setdefault(int(g), []).append(i)
    partners = [""] * n
    multi_gs = [ii for ii in by_g.values() if len(ii) >= 2]
    if not multi_gs:
        return partners
    # Use TF-IDF cosine within each multi-row group to pick the sharpest contrastive partner
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=1, max_features=40000, sublinear_tf=True, stop_words="english")
    try:
        X = vec.fit_transform(texts)
    except ValueError:
        for ii in multi_gs:
            for pos, i in enumerate(ii):
                partners[i] = texts[ii[(pos + 1) % len(ii)]]
        return partners
    for ii in multi_gs:
        if len(ii) == 2:
            partners[ii[0]] = texts[ii[1]]
            partners[ii[1]] = texts[ii[0]]
        else:
            S = cosine_similarity(X[ii])
            np.fill_diagonal(S, -1.0)
            for pos, i in enumerate(ii):
                partners[i] = texts[ii[int(S[pos].argmax())]]
    return partners

def _build_base(base, n_gpu, attn_impl="sdpa"):
    from transformers import AutoConfig, AutoModelForSequenceClassification
    cfg = AutoConfig.from_pretrained(base)
    cfg.num_hidden_layers = 28
    cfg.num_labels = 18
    if n_gpu >= 2:
        dmap = {"model.embed_tokens": 0, "model.norm": 1, "score": 1}
        dmap.update({f"model.layers.{i}": (0 if i < 14 else 1) for i in range(28)})
    else:
        dmap = {"": 0 if n_gpu else "cpu"}
    return AutoModelForSequenceClassification.from_pretrained(
        base, config=cfg, torch_dtype=torch.float16, device_map=dmap,
        low_cpu_mem_usage=True, use_kernels=False, attn_implementation=attn_impl,
    ).eval()

def load_merged_model(base, adapter_root, folds, n_gpu):
    try:
        model = _build_base(base, n_gpu, "sdpa")
        log("using attn_implementation=sdpa")
    except Exception as e:
        log("sdpa failed, falling back to eager:", repr(e))
        model = _build_base(base, n_gpu, "eager")
    nf = float(len(folds))
    score_w = None
    for k in folds:
        sd = load_file(os.path.join(adapter_root, f"fold{k}", "adapter_model.safetensors"))
        hw = sd["base_model.model.score.weight"].to(model.score.weight.device, dtype=torch.float32)
        score_w = hw / nf if score_w is None else score_w + hw / nf
        del sd
    model.score.weight.data.copy_(score_w.to(dtype=model.score.weight.dtype))
    del score_w
    torch.cuda.empty_cache()
    for k in folds:
        t1 = time.time()
        sd = load_file(os.path.join(adapter_root, f"fold{k}", "adapter_model.safetensors"))
        acfg = json.load(open(os.path.join(adapter_root, f"fold{k}", "adapter_config.json")))
        scale = acfg["lora_alpha"] / acfg["r"] / nf
        n_lora = 0
        for key, A in sd.items():
            if ".lora_A." not in key:
                continue
            sub = key.removeprefix("base_model.model.").split(".lora_A")[0]
            mod = model.get_submodule(sub)
            dev = mod.weight.device
            B = sd[key.replace("lora_A", "lora_B")].to(dev, dtype=torch.float32)
            delta = (B @ A.to(dev, dtype=torch.float32)) * scale
            mod.weight.data.add_(delta.to(dtype=mod.weight.dtype))
            n_lora += 1
        del sd; gc.collect(); torch.cuda.empty_cache()
        log(f"merged fold{k}: {n_lora} LoRA modules in {time.time()-t1:.1f}s")
    return model

@torch.no_grad()
def score_all(model, seqs, sep_id, pad_id, batch_size):
    n = len(seqs)
    order = np.argsort([len(x) for x in seqs])
    out = np.zeros((n, 18), np.float32)
    dev = model.model.embed_tokens.weight.device if hasattr(model, "model") else torch.device("cuda:0")
    for st in range(0, n, batch_size):
        idx = order[st:st + batch_size]
        chunk = [seqs[i] for i in idx]
        L = max(len(x) for x in chunk)
        ids = torch.full((len(chunk), L), pad_id, dtype=torch.long)
        attn = torch.zeros((len(chunk), L), dtype=torch.long)
        for j, x in enumerate(chunk):
            ids[j, :len(x)] = torch.tensor(x, dtype=torch.long)
            attn[j, :len(x)] = 1
        ids, attn = ids.to(dev), attn.to(dev)
        sm = ids == sep_id
        after = (sm.cumsum(1) > 0) & ~sm
        k = (torch.where(sm.any(1, keepdim=True), after, torch.ones_like(after)) & attn.bool()).unsqueeze(-1).float()
        h = model.model(input_ids=ids, attention_mask=attn).last_hidden_state.float()
        kd = k.to(h.device)
        pooled = ((h * kd).sum(1) / kd.sum(1).clamp(min=1)).to(model.score.weight.device, dtype=model.score.weight.dtype)
        out[idx] = torch.softmax(model.score(pooled).float(), -1).cpu().numpy()
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--query", required=True)
    ap.add_argument("--groups", required=True)
    ap.add_argument("--adapter-root", required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--folds", default="0,1,2,3,4")
    ap.add_argument("--bs", type=int, default=8)
    args = ap.parse_args()
    t0 = time.time()
    from transformers import AutoTokenizer
    q = pd.read_csv(args.query, dtype={"id": str})
    texts = q.text.fillna("").astype(str).tolist()
    groups = np.load(args.groups)
    assert groups.shape == (len(texts),)
    partners = build_partners_best_sim(texts, groups)
    tok = AutoTokenizer.from_pretrained(args.base)
    tok.padding_side = "right"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    sep = tok.convert_tokens_to_ids("<|im_start|>")
    t_ids = [tok(t, truncation=True, max_length=512, add_special_tokens=False)["input_ids"] for t in texts]
    seqs = []
    for i, p in enumerate(partners):
        if p:
            p_ids = tok(p, truncation=True, max_length=256, add_special_tokens=False)["input_ids"]
            seqs.append(p_ids + [sep] + t_ids[i])
        else:
            seqs.append(t_ids[i])
    folds = [int(x) for x in args.folds.split(",") if x.strip()]
    n_gpu = torch.cuda.device_count()
    log(f"rows={len(texts)} paired={sum(bool(p) for p in partners)} folds={folds} gpus={n_gpu} bs={args.bs}")
    model = load_merged_model(args.base, args.adapter_root, folds, n_gpu)
    Pmean = score_all(model, seqs, sep, tok.pad_token_id, args.bs)
    del model; gc.collect(); torch.cuda.empty_cache()
    lp = np.log(np.maximum(Pmean, 1e-12))
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    np.savez_compressed(args.out, ids=q.id.astype(str).values.astype("U"), plain=Pmean, lp=lp,
                        labels=np.array(LABELS), folds=np.array(folds), seconds=time.time() - t0)
    log("saved", args.out, Pmean.shape, f"total {time.time()-t0:.1f}s")

if __name__ == "__main__":
    main()
'''

PAIR_MIX_FN = r'''PAIR = {}


def pair_mix(P):
    """Blend the 5-fold Qwen3-14B pair reader (SDPA + best-sim partner + temp calibration) in log space."""
    share = float(a.pair_share)
    if share <= 0:
        return P
    try:
        lp = PAIR.get("lp")
        if lp is None:
            if not a.pair_base or not a.pair_adapter_root:
                raise RuntimeError("pair reader paths are empty")
            import subprocess
            work = "/kaggle/temp/pair"
            os.makedirs(work, exist_ok=True)
            qpath, gpath, out = f"{work}/query.csv", f"{work}/groups.npy", f"{work}/pair.npz"
            pd.DataFrame({"id": test.id.astype(str).values, "text": test.text.fillna("").values}).to_csv(qpath, index=False)
            np.save(gpath, np.asarray(Gte))
            cmd = [sys.executable, "-u", os.path.join(os.path.dirname(os.path.abspath(__file__)), "pair_reader_worker.py"),
                   "--query", qpath, "--groups", gpath, "--adapter-root", a.pair_adapter_root,
                   "--base", a.pair_base, "--out", out, "--folds", a.pair_folds, "--bs", str(a.pair_bs)]
            gc.collect(); torch.cuda.empty_cache()
            _t = time.time()
            code = subprocess.run(cmd, env=dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")).returncode
            if code != 0 or not os.path.exists(out):
                raise RuntimeError(f"pair worker exit {code}")
            z = np.load(out, allow_pickle=False)
            assert z["ids"].astype(str).tolist() == test.id.astype(str).tolist(), "pair row order differs"
            labs = z["labels"].astype(str).tolist()
            assert len(set(labs)) == 18 and set(labs) == set(LABELS)
            raw_lp = z["lp"][:, [labs.index(l) for l in LABELS]].astype(np.float64)
            pt = max(float(a.pair_temp), 1e-3)
            lp = raw_lp / pt
            lp = lp - lp.max(1, keepdims=True)
            lp = lp - np.log(np.exp(lp).sum(1, keepdims=True))
            assert np.isfinite(lp).all() and lp.shape == P.shape
            PAIR["lp"] = lp
            log(f"pair reader scored {len(test)} rows in {time.time()-_t:.0f}s (T={pt})")
        mixed = rowsoftmax((1.0 - share) * np.log(np.maximum(P, 1e-15)) + share * lp)
        log(f"pair mix at share {share} (T={a.pair_temp}):", int((mixed.argmax(1) != P.argmax(1)).sum()), f"/ {len(P)} decisions change")
        return mixed
    except Exception as _e:
        log("PAIR SKIPPED:", repr(_e))
        return P
'''

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="/tmp/hc12_fast_src")
    ap.add_argument("--dst", default="/tmp/hc13_src")
    ap.add_argument("--kernel-slug", default="ntl-hc13-r64-q14pair")
    ap.add_argument("--bundle-slug", default="ntl-onestage-r64-bundle-v1")
    ap.add_argument("--muse-w", type=float, default=0.74)
    ap.add_argument("--m24-w", type=float, default=0.26)
    ap.add_argument("--pair-share", type=float, default=0.15)
    ap.add_argument("--pair-temp", type=float, default=1.88)
    ap.add_argument("--gem-lam", type=float, default=0.10)
    ap.add_argument("--gpt-lam", type=float, default=0.20)
    ap.add_argument("--gpt-temp", type=float, default=0.90)
    ap.add_argument("--cg-lam", type=float, default=0.20)
    ap.add_argument("--latest-start-h", type=str, default="5.3")
    ap.add_argument("--bicl-share", type=str, default="0.7")
    a = ap.parse_args()

    SRC, DST = Path(a.src), Path(a.dst)
    if DST.exists():
        shutil.rmtree(DST)
    DST.mkdir(parents=True)
    nb = json.loads(next(SRC.glob("*.ipynb")).read_text())

    # 1. Cell 12: unflatten flat bundle via symlinks + new r=64 readers + 3 clean_v4 Muse specialists (cg sliced to claude5!)
    s12 = "".join(nb["cells"][12]["source"])
    marker = "# OUR 3 One-Stage soups RUN FIRST"
    assert marker in s12
    prefix = s12[:s12.index(marker)]
    new_tail = f'''# Unflatten {a.bundle_slug} (flat filenames -> zero-zip, zero-/tmp upload) via symlinks in 0.01s
def _unflatten_r64_bundle(bundle_dir, out_root="/kaggle/temp/r64_ckpts"):
    import shutil as _shb
    os.makedirs(out_root, exist_ok=True)
    out = {{}}
    for _p in ("main", "m24", "gem", "gpt", "cg"):
        _d = os.path.join(out_root, _p)
        _ad = os.path.join(_d, "adapter")
        os.makedirs(_ad, exist_ok=True)
        for _fn, _dst in [
            (f"{{_p}}__heads.safetensors", os.path.join(_d, "heads.safetensors")),
            (f"{{_p}}__meta.json", os.path.join(_d, "meta.json")),
            (f"{{_p}}__adapter_config.json", os.path.join(_ad, "adapter_config.json")),
            (f"{{_p}}__adapter_model.safetensors", os.path.join(_ad, "adapter_model.safetensors")),
        ]:
            _src = os.path.join(bundle_dir, _fn)
            assert os.path.isfile(_src), f"Missing bundle file: {{_src}}"
            if os.path.lexists(_dst):
                os.remove(_dst)
            os.symlink(_src, _dst)
        out[_p] = _d
    return out

_R64 = _unflatten_r64_bundle(_find_ds("{a.bundle_slug}"))
_OUR_FIRST = [
    dict(name="os_muse30b_8l_r64_soup5", type="bicl", w={a.muse_w}, temp=1.0, twin=1.0, max_k=4,
         quant_4bit=True, explicit_split=True, workers=2, precopy=True,
         path=_find_cfg_dir("muse-glimmer-15-30b-lm-nf4"),
         ckpt=_R64["main"]),
    dict(name="os_m24_8l_r64_soup5", type="bicl", w={a.m24_w}, temp=1.0, twin=1.0, max_k=4,
         quant_4bit=True, workers=1, precopy=True,
         path=_bases["mistral"],
         ckpt=_R64["m24"]),
]
_FAM_SPECS = [
    dict(name="spec_gemini_8l_v4", type="bicl", own_labels=True, twin=1.0, fam_temp=1.0, max_k=4,
         family=["gemini-3.1-pro-preview","gemini-3.6-flash","gemini-3.7-flash","gemini-3.8-flash"],
         min_fam_mass=0.06, lam={a.gem_lam}, temp=1.0, quant_4bit=True, explicit_split=True, workers=2, precopy=True,
         path=_find_cfg_dir("muse-glimmer-15-30b-lm-nf4"), ckpt=_R64["gem"]),
    dict(name="spec_gpt_8l_v4", type="bicl", own_labels=True, twin=1.0, fam_temp={a.gpt_temp}, max_k=4,
         family=["gpt-5.5","gpt-5.6-luna","gpt-5.6-sol","gpt-5.6-terra","gpt-6-astra"],
         min_fam_mass=0.06, lam={a.gpt_lam}, temp=1.0, quant_4bit=True, explicit_split=True, workers=2, precopy=True,
         path=_find_cfg_dir("muse-glimmer-15-30b-lm-nf4"), ckpt=_R64["gpt"]),
    dict(name="spec_cg_8l_v4_claude5", type="bicl", own_labels=True, twin=1.0, fam_temp=1.0, max_k=4,
         family=["claude-fable-5","claude-opus-4-6","claude-opus-4-8","claude-opus-5","claude-sonnet-5"],
         apply_cols=[0,1,2,3,4],
         min_fam_mass=0.06, lam={a.cg_lam}, temp=1.0, quant_4bit=True, explicit_split=True, workers=2, precopy=True,
         path=_find_cfg_dir("muse-glimmer-15-30b-lm-nf4"), ckpt=_R64["cg"]),
]
BICL_SPECS = _OUR_FIRST + BICL_SPECS + _FAM_SPECS
BICL_SPECS = [_x for _x in BICL_SPECS if _x["name"] not in ("bicl_mistral", "bicl_gemma4")]
for _s in BICL_SPECS:
    assert os.path.isfile(_s["ckpt"] + "/heads.safetensors") and os.path.isfile(_s["ckpt"] + "/adapter/adapter_model.safetensors"), _s
    assert os.path.isfile(_s["path"] + "/config.json"), _s
print("Bi-Cluster readers:", [(s["name"], s.get("w"), s.get("lam"), s.get("fam_temp"), s.get("apply_cols")) for s in BICL_SPECS])
'''
    s12_new = prefix + new_tail
    ast.parse(s12_new)
    nb["cells"][12]["source"] = s12_new.splitlines(keepends=True)

    # 2. Cell 22 (infer.py): apply_cols + fam_temp in bicl_family (NOT bicl_mix!) + pair_share/pair_temp CLI + pair_mix
    s22 = "".join(nb["cells"][22]["source"])
    _bf_idx = s22.index("def bicl_family(P):")
    _bf_head, _bf_tail = s22[:_bf_idx], s22[_bf_idx:]
    old_bf = '''        _tw = float(s.get("twin", a.bicl_twin))
        z = r["plain"] + _tw * np.where(r["multi"][:, None], r["cent"], 0.0)
        z = z - z.max(1, keepdims=True)'''
    new_bf = '''        _tw = float(s.get("twin", a.bicl_twin))
        z = r["plain"] + _tw * np.where(r["multi"][:, None], r["cent"], 0.0)
        if s.get("apply_cols") is not None:
            z = z[:, list(s["apply_cols"])]
        _ft = max(float(s.get("fam_temp", 1.0)), 1e-3)
        z = z / _ft
        z = z - z.max(1, keepdims=True)'''
    assert old_bf in _bf_tail, "old_bf missing in bicl_family"
    s22 = _bf_head + _bf_tail.replace(old_bf, new_bf, 1)

    old_arg_anc = 'p.add_argument("--bicl_distinct", type=float, default=0.0)'
    new_arg_anc = (
        old_arg_anc
        + '\np.add_argument("--pair_share", type=float, default=0.0)'
        + '\np.add_argument("--pair_temp", type=float, default=1.0)'
        + '\np.add_argument("--pair_base", default="")'
        + '\np.add_argument("--pair_adapter_root", default="")'
        + '\np.add_argument("--pair_folds", default="0,1,2,3,4")'
        + '\np.add_argument("--pair_bs", type=int, default=8)'
    )
    assert old_arg_anc in s22, "old_arg_anc missing in cell 22"
    s22 = s22.replace(old_arg_anc, new_arg_anc, 1)

    old_call = 'P = bicl_distinct(bicl_family(bicl_mix(blend(LP))))'
    assert old_call in s22, "old_call missing in cell 22"
    s22 = s22.replace(old_call, PAIR_MIX_FN + '\nP = pair_mix(bicl_distinct(bicl_family(bicl_mix(blend(LP)))))', 1)
    s22 = re.sub(r'(p\.add_argument\("--bicl_latest_start_h",\s*type=float,\s*default=)[^)]+(\))', rf'\g<1>{a.latest_start_h}\2', s22)
    nb["cells"][22]["source"] = s22.splitlines(keepends=True)

    # 3. Cell 25 (runner): pass --pair_* args + strict timeout-proof flags
    s25 = "".join(nb["cells"][25]["source"])
    pair_setup = '''    import glob as _pair_glob
    _pair_cand = sorted(_pair_glob.glob("/kaggle/input/**/ntl-qwen3-14b-pair-adapters", recursive=True))
    PAIR_ADAPTER = next((d for d in _pair_cand if os.path.isfile(os.path.join(d, "fold0", "adapter_model.safetensors"))), "")
    assert PAIR_ADAPTER, f"pair adapter dataset missing: {_pair_cand[:3]}"
    print("pair adapter:", PAIR_ADAPTER, "base:", str(MOUNTS["qwen-3/14b-base"]))
'''
    old_cmd = '    OUT = "/kaggle/working/submission.parquet"'
    assert old_cmd in s25
    s25 = s25.replace(old_cmd, pair_setup + old_cmd, 1)
    s25 = re.sub(r'("--bicl_latest_start_h",\s*\n?\s*")[^"]*(")', rf'\g<1>{a.latest_start_h}\2', s25)
    s25 = re.sub(r'("--bicl_share",\s*\n?\s*")[^"]*(")', rf'\g<1>{a.bicl_share}\2', s25)
    s25 = re.sub(r'("--sinkhorn",\s*\n?\s*")[^"]*(")', r'\g<1>0.0\2', s25)
    s25 = re.sub(r'("--native_share",\s*\n?\s*")[^"]*(")', r'\g<1>0.0\2', s25)
    old_twin_end = '''        "--bicl_twin",
        "0.15",
    ]'''
    new_twin_end = f'''        "--bicl_twin",
        "0.15",
        "--pair_share",
        "{a.pair_share}",
        "--pair_temp",
        "{a.pair_temp}",
        "--pair_base",
        str(MOUNTS["qwen-3/14b-base"]),
        "--pair_adapter_root",
        PAIR_ADAPTER,
        "--pair_folds",
        "0,1,2,3,4",
        "--pair_bs",
        "8",
    ]'''
    assert old_twin_end in s25, "old_twin_end missing in cell 25"
    s25 = s25.replace(old_twin_end, new_twin_end, 1)
    ast.parse(s25)
    nb["cells"][25]["source"] = s25.splitlines(keepends=True)

    # 4. Cell 26 (FAST_COMMIT smoke): handle apply_cols slice + smoke-check pair_reader_worker.py!
    s26 = "".join(nb["cells"][26]["source"])
    old_chk = 'assert _r["plain"].shape == (len(_frows), len(_fset)) and np.isfinite(_r["plain"]).all() and np.isfinite(_r["cent"]).all()'
    new_chk = '''_pl = _r["plain"][:, list(_spec["apply_cols"])] if _spec.get("apply_cols") is not None else _r["plain"]
            _ct = _r["cent"][:, list(_spec["apply_cols"])] if _spec.get("apply_cols") is not None else _r["cent"]
            assert _pl.shape == (len(_frows), len(_fset)) and np.isfinite(_pl).all() and np.isfinite(_ct).all()'''
    assert old_chk in s26, "old_chk missing in cell 26"
    s26 = s26.replace(old_chk, new_chk, 1)
    _head, _sep_kw, _tail = s26.partition("            continue\n")
    assert _sep_kw, "continue marker missing in cell 26"
    _head = _head.replace('_r["plain"].argmax(1)', '_pl.argmax(1)')
    _head = _head.replace('(_r["plain"] + _r["cent"]).argmax(1)', '(_pl + _ct).argmax(1)')
    s26 = _head + _sep_kw + _tail
    # Append pair_reader_worker smoke check on the same 3-prompt slice
    s26 += '''
    import glob as _pg2
    _pc2 = sorted(_pg2.glob("/kaggle/input/**/ntl-qwen3-14b-pair-adapters", recursive=True))
    _pad2 = next((d for d in _pc2 if os.path.isfile(os.path.join(d, "fold0", "adapter_model.safetensors"))), "")
    assert _pad2, f"pair smoke missing: {_pc2}"
    _tp = time.time()
    subprocess.run([sys.executable, "-u", "pair_reader_worker.py",
                    "--query", "/kaggle/temp/bicl-smoke/query.csv",
                    "--groups", "/kaggle/temp/bicl-smoke/groups.npy",
                    "--adapter-root", _pad2, "--base", str(MOUNTS["qwen-3/14b-base"]),
                    "--out", "/kaggle/temp/bicl-smoke/pair_smoke.npz", "--folds", "0,1,2,3,4", "--bs", "8"], check=True)
    _pz = np.load("/kaggle/temp/bicl-smoke/pair_smoke.npz")
    assert _pz["plain"].shape == (len(_tr), 18) and np.isfinite(_pz["lp"]).all()
    print(f"PAIR SMOKE PASS: shape={_pz['plain'].shape} time={time.time()-_tp:.1f}s")
'''
    ast.parse(s26)
    nb["cells"][26]["source"] = s26.splitlines(keepends=True)

    # 5. Insert %%writefile pair_reader_worker.py cell right after cell 20 (bicl_worker.py)
    pair_cell = {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": PAIR_WORKER.splitlines(keepends=True),
    }
    nb["cells"].insert(21, pair_cell)

    # Syntax-check the newly inserted pair_reader_worker python source
    ast.parse("\n".join(PAIR_WORKER.splitlines()[1:]))

    nb_out = DST / f"{a.kernel_slug}.ipynb"
    nb_out.write_text(json.dumps(nb, indent=1))

    # 6. Update kernel-metadata.json (strictly <= 50 sources!)
    meta = json.loads((SRC / "kernel-metadata.json").read_text())
    meta["id"] = f"ultramathi/{a.kernel_slug}"
    meta["title"] = a.kernel_slug
    meta["code_file"] = nb_out.name
    drop = {"ultramathi/ntl-onestage-m24-soup5", "ultramathi/ntl-onestage-muse-bundle-12k", "ultramathi/ntl-onestage-nemo12b-soup5"}
    ds = [d for d in meta["dataset_sources"] if d not in drop]
    ds += [f"ultramathi/{a.bundle_slug}", "emilianoneosephiroth/ntl-qwen3-14b-pair-adapters"]
    meta["dataset_sources"] = sorted(set(ds))
    total = len(meta["dataset_sources"]) + len(meta["model_sources"]) + len(meta["kernel_sources"]) + len(meta["competition_sources"])
    print(f"SOURCES: ds={len(meta['dataset_sources'])} mod={len(meta['model_sources'])} kern={len(meta['kernel_sources'])} comp={len(meta['competition_sources'])} TOTAL={total}")
    assert total <= 50, f"Exceeded 50-source cap: {total}"
    (DST / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
    print(f"BUILT {nb_out} OK!")

if __name__ == "__main__":
    main()
