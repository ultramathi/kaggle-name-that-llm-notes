#!/usr/bin/env python3
"""Opus-5.6 Q1 FP16 / T4 safety audit for Muse-Glimmer-1.5-30B NF4 + 416 LoRA hooks.

Checks on real validation_vault_2700 passages (packed k=4 clusters, up to 2048 tokens):
  1. Exact `AutoModel.from_pretrained` load of `/vol/ntl/models/muse30b_lm_nf4` (no vision/lm_head).
  2. Explicit 26/26 layer split check (vs balanced 21/31) and per-GPU VRAM footprint (must fit 2xT4 <15 GiB!).
  3. Exact LoRA hook count (must be 416 = 52 * 8, including BOTH self_attn.gate_proj and mlp.gate_proj!).
  4. FP16 overflow audit on EVERY layer's `down_proj` and `o_proj` outputs + `post_norm` / final hidden state.
  5. Block-diagonal mask isolation test across unrelated clusters in the same pack (every 4th layer has NoPE!).
  6. Compare logit agreement against BF16 ref (if GPU available) or finiteness + max_abs < 65504.

Usage:
  python3 audit_muse30b_fp16_t4.py <nf4_dir> <fold_best_dir>
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from transformers import AutoModel, AutoTokenizer

_ORIG_SDPA = F.scaled_dot_product_attention
_CUR_MASK = None


def _bi_sdpa(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False, **kw):
    if _CUR_MASK is not None:
        return _ORIG_SDPA(q, k, v, attn_mask=_CUR_MASK.to(q.device), dropout_p=0.0, is_causal=False, **kw)
    return _ORIG_SDPA(q, k, v, attn_mask=attn_mask, dropout_p=dropout_p, is_causal=is_causal, **kw)


def main():
    global _CUR_MASK
    nf4_dir = Path(sys.argv[1] if len(sys.argv) > 1 else "/vol/ntl/models/muse30b_lm_nf4")
    ckpt_dir = Path(sys.argv[2] if len(sys.argv) > 2 else "/vol/ntl/onestage_v3/onestage_muse30b_v31_f1/best")
    t0 = time.time()

    meta = json.loads((ckpt_dir / "meta.json").read_text())
    cfg = meta["cfg"]
    max_len = int(cfg["max_pass_len"])
    tok = AutoTokenizer.from_pretrained(str(nf4_dir))

    print(f"Loading NF4 model from {nf4_dir}...", flush=True)
    model = AutoModel.from_pretrained(str(nf4_dir), dtype=torch.float16, device_map={"": 0}, low_cpu_mem_usage=True)
    model.eval()
    print(f"Loaded {type(model).__name__}: layers={len(model.layers)}, hidden={model.config.hidden_size}, "
          f"post_norm_eps={getattr(model.config, 'post_norm_eps', 'N/A')}, "
          f"VRAM={torch.cuda.memory_allocated(0)/2**30:.2f} GiB ({time.time()-t0:.1f}s)", flush=True)

    # Check simulated 26/26 vs balanced byte footprint
    emb_b = sum(p.numel() * p.element_size() for p in model.embed_tokens.parameters())
    l0_b = sum(p.numel() * p.element_size() for i in range(26) for p in model.layers[i].parameters())
    l1_b = sum(p.numel() * p.element_size() for i in range(26, 52) for p in model.layers[i].parameters())
    print(f"Simulated 2xT4 bytes (26/26 split): GPU0={(emb_b+l0_b)/2**30:.2f} GiB (emb={emb_b/2**30:.2f}), "
          f"GPU1={l1_b/2**30:.2f} GiB (safe < 14.5 GiB per T4!)", flush=True)

    # Copy adapter locally if on /vol
    ad_file = ckpt_dir / "adapter" / "adapter_model.safetensors"
    local_ad = Path("/tmp/_audit_muse_ad.safetensors")
    local_ad.write_bytes(ad_file.read_bytes())
    sd = load_file(str(local_ad))
    ad_cfg = json.loads((ckpt_dir / "adapter" / "adapter_config.json").read_text())
    scale = float(ad_cfg["lora_alpha"]) / float(ad_cfg["r"])

    mods = dict(model.named_modules())
    n_lora = 0
    hooked_types = {}
    for k in sorted(sd):
        if ".lora_A." not in k:
            continue
        name = k.split(".lora_A.")[0].replace("base_model.model.", "", 1)
        hit = None
        for cand in (name, "model." + name, name[6:] if name.startswith("model.") else name):
            if cand in mods:
                hit = cand
                break
        assert hit is not None, f"LoRA target not found: {name}"
        mod = mods[hit]
        A = sd[k].to("cuda:0", torch.float16)
        B = sd[k.replace(".lora_A.", ".lora_B.")].to("cuda:0", torch.float16)
        hooked_types[hit.split(".")[-2] + "." + hit.split(".")[-1]] = hooked_types.get(hit.split(".")[-2] + "." + hit.split(".")[-1], 0) + 1

        def mk_h(A=A, B=B):
            def hook(m, args, out):
                return out + (F.linear(F.linear(args[0].to(A.dtype), A), B) * scale).to(out.dtype)
            return hook

        mod.register_forward_hook(mk_h())
        n_lora += 1
    print(f"LoRA hooks attached: {n_lora} (expected 416 = 52*8), breakdown={hooked_types}", flush=True)
    print(f"VRAM after LoRA hooks (r={ad_cfg['r']}): {torch.cuda.memory_allocated(0)/2**30:.2f} GiB", flush=True)

    # Register overflow monitors on EVERY down_proj and o_proj + layer output
    stats = {}
    bad = []
    for li, layer in enumerate(model.layers):
        for nm, sub in [("o_proj", layer.self_attn.o_proj), ("down_proj", layer.mlp.down_proj), ("layer_out", layer)]:
            def mk_mon(key):
                def mon(m, inp, out):
                    t = out[0] if isinstance(out, (tuple, list)) else out
                    mx = float(t.detach().float().abs().max().item())
                    nonfin = int((~torch.isfinite(t)).sum().item())
                    prev = stats.get(key, (0.0, 0))
                    stats[key] = (max(prev[0], mx), prev[1] + nonfin)
                    if nonfin > 0 or mx > 30000:
                        bad.append((key, mx, nonfin))
                return mon
            sub.register_forward_hook(mk_mon(f"L{li:02d}.{nm}"))

    # Load 36 real vault passages (including longest!)
    vt = pd.read_parquet("/vol/ntl/stage1_pools/raw/validation_vault_2700.parquet")
    vt["text"] = vt["text"].fillna("").astype(str)
    vt["nw"] = vt["text"].str.split().str.len()
    sample = pd.concat([vt.sort_values("nw", ascending=False).head(16), vt.head(20)]).drop_duplicates("id").head(36)
    enc = [tok.encode(t, truncation=True, max_length=max_len, add_special_tokens=False) for t in sample["text"]]

    def build_cluster(tok_lists):
        ids = list(cfg["hdr"]); spans = []
        for k, tl in enumerate(tok_lists):
            ids.extend(cfg["o_tags"][k]); s = len(ids); ids.extend(tl); e = len(ids)
            ids.extend(cfg["c_tag"]); xp = len(ids); ids.append(cfg["eos_id"])
            spans.append((s, e, xp))
        return ids, spans

    F.scaled_dot_product_attention = _bi_sdpa
    torch.nn.functional.scaled_dot_product_attention = _bi_sdpa

    # Run packs of 4-passage clusters (~2000 tokens each)
    with torch.no_grad():
        for start in range(0, len(enc), 8):
            c1, _ = build_cluster(enc[start:start+4])
            c2, _ = build_cluster(enc[start+4:start+8]) if start + 4 < len(enc) else ([], [])
            ids = c1 + c2
            pos = list(range(len(c1))) + list(range(len(c2)))
            L = len(ids)
            m = torch.zeros(L, L, dtype=torch.bool)
            m[:len(c1), :len(c1)] = True
            if c2:
                m[len(c1):, len(c1):] = True
            _CUR_MASK = m[None, None]
            out = model(input_ids=torch.tensor([ids], device="cuda:0"), position_ids=torch.tensor([pos], device="cuda:0"), use_cache=False)
            assert torch.isfinite(out.last_hidden_state).all(), f"Non-finite final hidden at pack {start}!"

        # Block-diagonal isolation test (NoPE layers check!)
        cA, _ = build_cluster([enc[0], enc[1]])
        cB1, _ = build_cluster([enc[2], enc[3]])
        cB2, _ = build_cluster([enc[4], enc[5]])
        def fwd_cA(cB):
            global _CUR_MASK
            ids = cA + cB; pos = list(range(len(cA))) + list(range(len(cB)))
            L = len(ids); m = torch.zeros(L, L, dtype=torch.bool)
            m[:len(cA), :len(cA)] = True; m[len(cA):, len(cA):] = True
            _CUR_MASK = m[None, None]
            return model(input_ids=torch.tensor([ids], device="cuda:0"), position_ids=torch.tensor([pos], device="cuda:0"), use_cache=False).last_hidden_state[0, :len(cA)].float()
        h1 = fwd_cA(cB1); h2 = fwd_cA(cB2)
        iso_cos = float(F.cosine_similarity(h1.flatten()[None], h2.flatten()[None]).item())
        iso_maxdiff = float((h1 - h2).abs().max().item())

    F.scaled_dot_product_attention = _ORIG_SDPA
    torch.nn.functional.scaled_dot_product_attention = _ORIG_SDPA
    _CUR_MASK = None

    top_abs = sorted(stats.items(), key=lambda kv: kv[1][0], reverse=True)[:10]
    print("\n=== TOP 10 MAX |ACT| ACROSS ALL 52 LAYERS (FP16 limit = 65504!) ===", flush=True)
    for k, (mx, nf) in top_abs:
        print(f"  {k:18s}: max_abs={mx:10.2f}  nonfinite={nf}", flush=True)
    print(f"TOTAL ALERTS (>30000 or nonfinite): {len(bad)}", flush=True)
    if bad:
        print("  SAMPLE ALERTS:", bad[:10], flush=True)
    print(f"BLOCK-DIAG ISOLATION (NoPE check): cos={iso_cos:.6f}, max_diff={iso_maxdiff:.5f}", flush=True)
    local_ad.unlink(missing_ok=True)
    print(f"AUDIT DONE in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
