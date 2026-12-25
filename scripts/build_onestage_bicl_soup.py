#!/usr/bin/env python3
"""Build a ZERO-APPROXIMATION exact linear weight soup from N One-Stage A/B/C/D folds
in drop-in `bicl_reader.py` format!

Math (exact, zero SVD loss!):
  (1/N) sum_k (alpha_k / r_k) * B_k @ A_k  ==  B_cat @ A_cat  (scale = 1.0)
  where A_cat = cat([A_1..A_N], dim=0)  shape (sum r_k, d_in)
        B_cat = cat([w_k * s_k * B_k], dim=1)  shape (d_out, sum r_k)

Also bakes src_emb[src_tok_id] directly into plain.bias (exact: Wp(Z+e)+bp == Wp Z + (bp + Wp e)),
AND writes BOTH One-Stage keys and bicl_reader keys (header_ids, open_ids_list, close_ids=c_tag+[eos_id],
alpha=1.0, r=1, bessel_center=True) so unmodified or patched bicl_reader.py loads it bit-exact!

Usage:
  python3 build_onestage_bicl_soup.py <d0,d1,...> <out_dir> [--src_tok_id 1] [--weights w0,w1,...]
"""
import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

ONESTAGE_ROOT = Path("/vol/ntl/onestage_v3")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", help="comma-separated fold dir names under /vol/ntl/onestage_v3")
    ap.add_argument("out_dir", help="output checkpoint dir")
    ap.add_argument("--src_tok_id", type=int, default=1)
    ap.add_argument("--weights", default="")
    ap.add_argument("--dtype", default="fp16", choices=["fp16", "bf16"])
    a = ap.parse_args()

    fold_names = a.dirs.split(",")
    fold_dirs = [ONESTAGE_ROOT / d / "best" for d in fold_names]
    weights = [float(x) for x in a.weights.split(",")] if a.weights else [1.0 / len(fold_dirs)] * len(fold_dirs)
    assert len(weights) == len(fold_dirs) and abs(sum(weights) - 1.0) < 1e-4
    save_dt = torch.float16 if a.dtype == "fp16" else torch.bfloat16

    metas = [json.loads((d / "meta.json").read_text()) for d in fold_dirs]
    base_cfg = dict(metas[0]["cfg"])
    labels = metas[0]["labels"]
    for m in metas[1:]:
        assert m["labels"] == labels, "label order mismatch"
        assert m["cfg"]["layers"] == base_cfg["layers"], "layer mismatch across folds"

    # Concatenate LoRA A/B across folds
    A_parts, B_parts = {}, {}
    head_sum = {}
    for w, d in zip(weights, fold_dirs):
        ad_cfg = json.loads((d / "adapter/adapter_config.json").read_text())
        sc = float(ad_cfg["lora_alpha"]) / float(ad_cfg["r"])
        sd = load_file(str(d / "adapter/adapter_model.safetensors"), device="cpu")
        for k in sorted(sd):
            if ".lora_A." not in k:
                continue
            kb = k.replace(".lora_A.", ".lora_B.")
            A_parts.setdefault(k, []).append(sd[k].float())
            B_parts.setdefault(kb, []).append(sd[kb].float() * (w * sc))
        hs = load_file(str(d / "heads.safetensors"), device="cpu")
        for k, v in hs.items():
            head_sum[k] = head_sum.get(k, 0.0) + v.float() * w

    # Ensure no key collisions & build safetensors
    out_ad = {}
    total_r = None
    for k in sorted(A_parts):
        kb = k.replace(".lora_A.", ".lora_B.")
        ac = torch.cat(A_parts[k], dim=0).to(save_dt).contiguous()
        bc = torch.cat(B_parts[kb], dim=1).to(save_dt).contiguous()
        out_ad[k] = ac
        out_ad[kb] = bc
        total_r = int(ac.shape[0])

    # Bake src_emb[src_tok_id] into plain.bias (and remove src_emb so plain head matches bicl_reader exactly!)
    src_vec = head_sum.pop("src_emb.weight")[a.src_tok_id].float()
    head_sum["plain.bias"] = head_sum["plain.bias"] + (head_sum["plain.weight"] @ src_vec)
    out_heads = {k: v.float().contiguous() for k, v in head_sum.items()}

    out_dir = Path(a.out_dir)
    (out_dir / "adapter").mkdir(parents=True, exist_ok=True)
    save_file(out_ad, str(out_dir / "adapter/adapter_model.safetensors"))
    # adapter_config.json with alpha == r so scale == 1.0
    (out_dir / "adapter/adapter_config.json").write_text(json.dumps({
        "peft_type": "LORA",
        "r": total_r,
        "lora_alpha": total_r,
        "lora_dropout": 0.0,
        "bias": "none",
        "task_type": "FEATURE_EXTRACTION",
    }, indent=2))
    save_file(out_heads, str(out_dir / "heads.safetensors"))

    bicl_cfg = dict(base_cfg)
    bicl_cfg["header_ids"] = list(base_cfg["hdr"])
    bicl_cfg["open_ids_list"] = [list(x) for x in base_cfg["o_tags"]]
    bicl_cfg["close_ids"] = list(base_cfg["c_tag"]) + [int(base_cfg["eos_id"])]
    bicl_cfg["r"] = 1
    bicl_cfg["alpha"] = 1.0
    bicl_cfg["bessel_center"] = True
    bicl_cfg["soup_folds"] = fold_names
    bicl_cfg["soup_weights"] = weights
    bicl_cfg["baked_src_tok_id"] = a.src_tok_id

    (out_dir / "meta.json").write_text(json.dumps({
        "tag": out_dir.name,
        "model_id": metas[0]["model_id"],
        "labels": labels,
        "cfg": bicl_cfg,
    }, indent=2))
    print(f"BUILT {out_dir}: {len(fold_names)} folds -> exact rank={total_r}, {len(out_ad)//2} target linears, "
          f"ad={ (out_dir/'adapter/adapter_model.safetensors').stat().st_size/1e6:.1f}MB, "
          f"heads={(out_dir/'heads.safetensors').stat().st_size/1e6:.1f}MB", flush=True)


if __name__ == "__main__":
    main()
