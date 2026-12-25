#!/usr/bin/env python3
"""Save allenai/Olmo-3.1-32B-Instruct pre-quantized in NF4 (FP16 compute for T4 SM<8!)
for drop-in Kaggle 2xT4 `bicl_reader.py` inference (`ultramathi/olmo-31-32b-instruct-nf4`).

Saves ~45 min per Kaggle rerun (replacing BF16 on-the-fly quant load of 3,090s -> ~180s!).
"""
import gc
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModel, AutoTokenizer, BitsAndBytesConfig


def main():
    out_dir = Path(sys.argv[1] if len(sys.argv) > 1 else "/tmp/olmo32_nf4")
    model_id = "allenai/Olmo-3.1-32B-Instruct"
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    print(f"Loading tokenizer from {model_id}...", flush=True)
    tok = AutoTokenizer.from_pretrained(model_id)
    tok.save_pretrained(str(out_dir))

    print(f"Loading {model_id} quantized to NF4 (compute_dtype=float16, double_quant=False)...", flush=True)
    q = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=False,
    )
    qmodel = AutoModel.from_pretrained(
        model_id, quantization_config=q, dtype=torch.float16, device_map={"": 0}, low_cpu_mem_usage=True
    )
    vram_gb = torch.cuda.memory_allocated(0) / 2**30
    print(f"Quantized VRAM on 1xGPU: {vram_gb:.2f} GiB", flush=True)
    qmodel.save_pretrained(str(out_dir), safe_serialization=True, max_shard_size="5GB")
    del qmodel
    gc.collect()
    torch.cuda.empty_cache()

    print("Round-trip AutoModel smoke test...", flush=True)
    r = AutoModel.from_pretrained(str(out_dir), dtype=torch.float16, device_map={"": 0}, low_cpu_mem_usage=True)
    r.eval()
    with torch.no_grad():
        ids = torch.tensor([[1, 2, 3, 4, 5]], device="cuda")
        h = r(input_ids=ids, use_cache=False).last_hidden_state
        assert torch.isfinite(h).all(), "Non-finite round-trip hidden state!"
        print(f"ROUND-TRIP OK: {type(r).__name__}, layers={len(r.layers)}, hidden={h.shape}, "
              f"VRAM={torch.cuda.memory_allocated(0)/2**30:.2f} GiB", flush=True)
    total_gb = sum(f.stat().st_size for f in out_dir.rglob("*") if f.is_file()) / 1e9
    print(f"SAVED {out_dir}: {total_gb:.2f} GB in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
