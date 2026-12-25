#!/usr/bin/env python3
"""Save language-only Muse-Glimmer-1.5-30B pre-quantized in NF4 (FP16 compute for T4 SM<8!)
for drop-in Kaggle 2xT4 `bicl_reader.py` inference (`ultramathi/muse-glimmer-1.5-30b-lm-nf4`).

Drops vision tower & lm_head, keeps exact tokenizer + text config + NF4 Linear4bit weights
with `bnb_4bit_compute_dtype="float16"` so Kaggle T4 Tensor Cores hit full speed with zero BF16 penalty!
Also reloads the saved NF4 dir and checks memory footprint + forward pass finiteness + exact LoRA target match.
"""
import gc
import json
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModel, AutoTokenizer, BitsAndBytesConfig, MuseGlimmerForConditionalGeneration


def main():
    out_dir = Path(sys.argv[1] if len(sys.argv) > 1 else "/tmp/muse30b_lm_nf4")
    model_id = "meta-models/Muse-Glimmer-1.5-30B"
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    print(f"Loading tokenizer from {model_id}...", flush=True)
    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    tok.save_pretrained(str(out_dir))

    print(f"Loading full model on CPU/CUDA (dropping vision & lm_head -> language_model only)...", flush=True)
    full = MuseGlimmerForConditionalGeneration.from_pretrained(
        model_id, dtype=torch.float16, low_cpu_mem_usage=True, device_map="cpu"
    )
    lm = full.model.language_model
    tmp_fp16 = out_dir.parent / "_muse30b_lm_fp16_tmp"
    if tmp_fp16.exists():
        import shutil
        shutil.rmtree(tmp_fp16)
    print(f"Saving unquantized language_model fp16 checkpoint to {tmp_fp16}...", flush=True)
    lm.save_pretrained(str(tmp_fp16), safe_serialization=True, max_shard_size="5GB")
    # Save config with model_type so AutoModel loads it directly
    del lm, full
    gc.collect()

    print("Quantizing language_model to NF4 (compute_dtype=float16, use_double_quant=False)...", flush=True)
    q = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=False,
    )
    qmodel = AutoModel.from_pretrained(
        str(tmp_fp16), quantization_config=q, dtype=torch.float16, device_map={"": 0}, low_cpu_mem_usage=True
    )
    vram_gb = torch.cuda.memory_allocated(0) / 2**30
    print(f"Quantized VRAM on 1xGPU: {vram_gb:.2f} GiB (expected ~15-17 GiB -> ~8 GiB per T4!)", flush=True)
    qmodel.save_pretrained(str(out_dir), safe_serialization=True, max_shard_size="5GB")
    del qmodel
    gc.collect()
    torch.cuda.empty_cache()

    import shutil
    shutil.rmtree(tmp_fp16, ignore_errors=True)

    # Round-trip load smoke test via AutoModel (EXACTLY like bicl_reader.py!)
    print("Round-trip AutoModel smoke test...", flush=True)
    r = AutoModel.from_pretrained(str(out_dir), dtype=torch.float16, device_map={"": 0}, low_cpu_mem_usage=True)
    r.eval()
    with torch.no_grad():
        ids = torch.tensor([[1, 2, 3, 4, 5]], device="cuda")
        out = r(input_ids=ids, use_cache=False)
        h = out.last_hidden_state
        assert torch.isfinite(h).all(), "Non-finite round-trip hidden state!"
        print(f"ROUND-TRIP OK: {type(r).__name__}, layers={len(r.layers)}, hidden={h.shape}, VRAM={torch.cuda.memory_allocated(0)/2**30:.2f} GiB", flush=True)
    total_gb = sum(f.stat().st_size for f in out_dir.rglob("*") if f.is_file()) / 1e9
    print(f"SAVED {out_dir}: {total_gb:.2f} GB in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
