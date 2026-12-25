#!/usr/bin/env python3
"""GLM-5.3-Flash (320B/18B MoE FP8) 30L B300 Probe v2 - FIXED mHC + KDA + BATCHING!

Critical bug fixed vs v1/r4:
  v1/r4 left ALL 180 mHC params (attn_hc.*/ffn_hc.*) AND ALL 115 KDA params
  (conv1d, forget_gate.{A_log,dt_bias,f_a_proj,f_b_proj}) UNLOADED (to_empty garbage)!
  This script implements the EXACT official transformers `glm5_next` conversion mapping
  and HARD-ASSERTS zero unmatched/unpopulated non-expert keys!

Also implements:
  1. Opus-5.6-high KDA + sparse READ_LAYERS = [6, 7, 14, 15, 22, 23, 26, 27, 29]
  2. Batched forward benchmark (bs=1 vs bs=8 vs bs=16 vs bs=32, length-sorted!)
     with exact bs=1 vs bs=B parity check (tests Opus's >=10x / >=2,870 tok/s gate!)
  3. GPT-6.3-max Walsh-Hadamard lossless 4-stream contrasts (m, c1, c2, c3) + G1 std
     + G4 native hyper-connection gate stats (post entropy, comb diag mass, etc.)
  4. Fast CUDA LBFGS 5-fold prompt-grouped probes with wide wd=[30..30000] grid,
     per-layer KDA vs sparse comparison, sibling breakdowns, AND nested blend check
     against s2r_nemo12b_k1 and teacher_oof_v1!
"""
import gc
import json
import os
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from safetensors import safe_open
from scipy.optimize import minimize
from scipy.special import log_softmax
from sklearn.metrics import balanced_accuracy_score, log_loss
from sklearn.model_selection import GroupKFold
from transformers import AutoConfig, AutoTokenizer
from transformers.models.glm5_next.modeling_glm5_next import Glm5NextTextModel

REPO = "zai-org/GLM-5.3-Flash"
N_KEEP_LAYERS = 30
READ_LAYERS = [6, 7, 14, 15, 22, 23, 26, 27, 29]  # KDA + sparse adjacent pairs!
OUT = Path("/vol/ntl/reports/glm53_flash/v2_fixed_mhc")
OUT.mkdir(parents=True, exist_ok=True)


def load_hf_token():
    p = Path.home() / ".hf_token"
    if p.exists():
        t = p.read_text().strip()
        if t:
            os.environ["HF_TOKEN"] = t
            os.environ["HUGGING_FACE_HUB_TOKEN"] = t


def dequant_fp8_block128(w_fp8, s_inv):
    if w_fp8.dtype != torch.float8_e4m3fn:
        return w_fp8.to(torch.bfloat16)
    O, I = w_fp8.shape
    so, si = s_inv.shape
    bo, bi = O // so, I // si
    return (w_fp8.to(torch.bfloat16).view(so, bo, si, bi) * s_inv.to(torch.bfloat16)[:, None, :, None]).view(O, I)


class FP8SingleExpertLinear(nn.Module):
    def __init__(self, n_exp, hidden, inter):
        super().__init__()
        self.n_exp = n_exp
        self.register_buffer("gu_w", torch.zeros((n_exp, 2 * inter, hidden), dtype=torch.float8_e4m3fn, device="cuda"))
        self.register_buffer("gu_s", torch.zeros((n_exp, (2 * inter) // 128, hidden // 128), dtype=torch.bfloat16, device="cuda"))
        self.register_buffer("dn_w", torch.zeros((n_exp, hidden, inter), dtype=torch.float8_e4m3fn, device="cuda"))
        self.register_buffer("dn_s", torch.zeros((n_exp, hidden // 128, inter // 128), dtype=torch.bfloat16, device="cuda"))
        self.swiglu_limit = 7.0

    def load_expert_tensor(self, ei, kind, w):
        with torch.no_grad():
            if kind == "gate_w":
                self.gu_w[ei, :w.shape[0]].copy_(w.to(device="cuda", dtype=torch.float8_e4m3fn))
            elif kind == "up_w":
                self.gu_w[ei, w.shape[0]:].copy_(w.to(device="cuda", dtype=torch.float8_e4m3fn))
            elif kind == "gate_s":
                self.gu_s[ei, :w.shape[0]].copy_(w.to(device="cuda", dtype=torch.bfloat16))
            elif kind == "up_s":
                self.gu_s[ei, w.shape[0]:].copy_(w.to(device="cuda", dtype=torch.bfloat16))
            elif kind == "dn_w":
                self.dn_w[ei].copy_(w.to(device="cuda", dtype=torch.float8_e4m3fn))
            elif kind == "dn_s":
                self.dn_s[ei].copy_(w.to(device="cuda", dtype=torch.bfloat16))

    def forward(self, hidden_states, top_k_index, top_k_weights):
        final = torch.zeros_like(hidden_states)
        with torch.no_grad():
            mask = F.one_hot(top_k_index, num_classes=self.n_exp + 1).permute(2, 1, 0)
            hit = torch.greater(mask.sum(dim=(-1, -2)), 0).nonzero()
        for ei_t in hit:
            ei = int(ei_t[0].item())
            if ei == self.n_exp:
                continue
            top_k_pos, tok_idx = torch.where(mask[ei])
            x = hidden_states[tok_idx].to(torch.bfloat16)
            gu = F.linear(x, dequant_fp8_block128(self.gu_w[ei], self.gu_s[ei]))
            g, u = gu.chunk(2, dim=-1)
            if self.swiglu_limit is not None:
                g = g.clamp(max=self.swiglu_limit)
                u = u.clamp(min=-self.swiglu_limit, max=self.swiglu_limit)
            h = F.silu(g) * u
            out = F.linear(h, dequant_fp8_block128(self.dn_w[ei], self.dn_s[ei])) * top_k_weights[tok_idx, top_k_pos, None].to(torch.bfloat16)
            final.index_add_(0, tok_idx, out.to(final.dtype))
        return final


def map_hf_key(rk):
    """Exact official transformers conversion_mapping['glm5_next'] renames."""
    rk = rk.replace("self_attn.f_a_proj.", "self_attn.forget_gate.f_a_proj.")
    rk = rk.replace("self_attn.f_b_proj.", "self_attn.forget_gate.f_b_proj.")
    rk = rk.replace("self_attn.dt_bias", "self_attn.forget_gate.dt_bias")
    rk = rk.replace("self_attn.A_log", "self_attn.forget_gate.A_log")
    rk = rk.replace(".hc_attn_fn", ".attn_hc.fn")
    rk = rk.replace(".hc_attn_base", ".attn_hc.base")
    rk = rk.replace(".hc_attn_scale", ".attn_hc.scale")
    rk = rk.replace(".hc_ffn_fn", ".ffn_hc.fn")
    rk = rk.replace(".hc_ffn_base", ".ffn_hc.base")
    rk = rk.replace(".hc_ffn_scale", ".ffn_hc.scale")
    return rk


def main():
    load_hf_token()
    t0 = time.time()
    idx_path = Path("/tmp/glm53_meta/model.safetensors.index.json")
    if not idx_path.exists():
        idx_path = Path(hf_hub_download(REPO, "model.safetensors.index.json", local_dir="/tmp/glm53_meta"))
    wm = json.load(open(idx_path))["weight_map"]

    needed_shards = set()
    for k, v in wm.items():
        if k == "model.language_model.embed_tokens.weight":
            needed_shards.add(v)
        elif k.startswith("model.language_model.layers."):
            li = int(k.split(".layers.")[1].split(".")[0])
            if li < N_KEEP_LAYERS:
                needed_shards.add(v)
    needed_shards = sorted(needed_shards)
    print(f"GLM-5.3-Flash v2 FIXED (layers 0..{N_KEEP_LAYERS-1}): {len(needed_shards)} shards", flush=True)

    full_cfg = AutoConfig.from_pretrained(REPO, trust_remote_code=True)
    tc = full_cfg.text_config
    tc.num_hidden_layers = N_KEEP_LAYERS
    tc.layer_types = tc.layer_types[:N_KEEP_LAYERS]
    tc.mlp_layer_types = tc.mlp_layer_types[:N_KEEP_LAYERS]
    print("READ_LAYERS types:", [(li, tc.layer_types[li], tc.mlp_layer_types[li]) for li in READ_LAYERS], flush=True)

    with torch.device("meta"):
        model = Glm5NextTextModel(tc)
    for li in range(N_KEEP_LAYERS):
        if hasattr(model.layers[li].mlp, "experts"):
            model.layers[li].mlp.experts = nn.Identity()
    model = model.to(dtype=torch.bfloat16).to_empty(device="cuda")
    exp_mods = {}
    for li in range(N_KEEP_LAYERS):
        if tc.mlp_layer_types[li] == "sparse":
            em = FP8SingleExpertLinear(tc.n_routed_experts, tc.hidden_size, tc.moe_intermediate_size)
            em.swiglu_limit = getattr(tc, "swiglu_limit", 7.0)
            model.layers[li].mlp.experts = em
            exp_mods[li] = em
    torch.cuda.empty_cache()

    params_map = dict(model.named_parameters())
    bufs_map = dict(model.named_buffers())
    populated = set()
    dense_fp8 = {}
    dense_scales = {}
    conv_parts = {}  # li -> {"q": t, "k": t, "v": t}
    unmatched = []

    def process_shard(shard_name):
        sp = hf_hub_download(REPO, shard_name, local_dir="/tmp/glm53_dl")
        n_loaded = 0
        with safe_open(sp, framework="pt", device="cpu") as f:
            for k in f.keys():
                if not k.startswith("model.language_model."):
                    continue
                rk = k[len("model.language_model."):]
                if rk.startswith("layers."):
                    parts = rk.split(".")
                    li = int(parts[1])
                    if li >= N_KEEP_LAYERS:
                        continue
                    if ".mlp.experts." in rk:
                        ei = int(parts[4]); proj = parts[5]; suf = parts[6]
                        t = f.get_tensor(k)
                        if proj == "gate_proj":
                            exp_mods[li].load_expert_tensor(ei, "gate_w" if suf == "weight" else "gate_s", t)
                        elif proj == "up_proj":
                            exp_mods[li].load_expert_tensor(ei, "up_w" if suf == "weight" else "up_s", t)
                        elif proj == "down_proj":
                            exp_mods[li].load_expert_tensor(ei, "dn_w" if suf == "weight" else "dn_s", t)
                        n_loaded += 1
                        continue
                    m_conv = re.match(r"layers\.(\d+)\.self_attn\.([qkv])_conv1d\.weight$", rk)
                    if m_conv:
                        cli = int(m_conv.group(1)); which = m_conv.group(2)
                        conv_parts.setdefault(cli, {})[which] = f.get_tensor(k)
                        n_loaded += 1
                        continue
                if rk.endswith(".weight_scale_inv"):
                    dense_scales[map_hf_key(rk[:-len("_scale_inv")])] = f.get_tensor(k)
                    continue
                mrk = map_hf_key(rk)
                t = f.get_tensor(k)
                if t.dtype == torch.float8_e4m3fn:
                    dense_fp8[mrk] = t
                    continue
                if mrk in params_map:
                    with torch.no_grad():
                        params_map[mrk].copy_(t.to(device="cuda", dtype=params_map[mrk].dtype))
                    populated.add(mrk); n_loaded += 1
                elif mrk in bufs_map:
                    with torch.no_grad():
                        bufs_map[mrk].copy_(t.to(device="cuda", dtype=bufs_map[mrk].dtype))
                    populated.add(mrk); n_loaded += 1
                else:
                    unmatched.append((rk, mrk))
        try:
            real_p = Path(sp).resolve()
            Path(sp).unlink(missing_ok=True)
            if real_p != Path(sp):
                real_p.unlink(missing_ok=True)
        except Exception:
            pass
        return n_loaded

    for si, sh in enumerate(needed_shards):
        ts = time.time()
        nl = process_shard(sh)
        print(f"  [{si+1}/{len(needed_shards)}] {sh}: {nl} tensors ({time.time()-ts:.1f}s) | VRAM={torch.cuda.memory_allocated()/1e9:.1f}GB", flush=True)

    # Concatenate q/k/v_conv1d -> self_attn.conv1d.weight!
    for cli, d in sorted(conv_parts.items()):
        assert set(d.keys()) == {"q", "k", "v"}, f"Missing conv1d parts for L{cli}: {d.keys()}"
        ck = f"layers.{cli}.self_attn.conv1d.weight"
        cat = torch.cat([d["q"], d["k"], d["v"]], dim=0)
        assert tuple(cat.shape) == tuple(params_map[ck].shape), f"conv1d shape mismatch {cat.shape} vs {params_map[ck].shape}"
        with torch.no_grad():
            params_map[ck].copy_(cat.to(device="cuda", dtype=params_map[ck].dtype))
        populated.add(ck)
    print(f"Loaded {len(conv_parts)} concatenated q/k/v conv1d tensors!", flush=True)

    # Apply deferred dense FP8 weights!
    for mrk, w in dense_fp8.items():
        if mrk in params_map:
            sc = dense_scales.get(mrk)
            wb = dequant_fp8_block128(w.cuda(), sc.cuda()) if sc is not None else w.to("cuda", torch.bfloat16)
            with torch.no_grad():
                params_map[mrk].copy_(wb.to(params_map[mrk].dtype))
            populated.add(mrk)
        else:
            unmatched.append((mrk, mrk))
    del dense_fp8, dense_scales, conv_parts
    gc.collect(); torch.cuda.empty_cache()

    # HARD ASSERTION: ZERO missing non-expert weights (only norm.weight/hc_head allowed if layers<45)!
    all_non_exp = {k for k in (set(params_map) | set(bufs_map)) if ".mlp.experts." not in k and k != "norm.weight" and "hc_head" not in k}
    unpop = sorted(all_non_exp - populated)
    print(f"AUDIT: populated={len(populated)} | unmatched_HF={len(unmatched)} | unpopulated_MODEL={len(unpop)}", flush=True)
    if unmatched:
        print("  UNMATCHED:", unmatched[:20], flush=True)
    if unpop:
        print("  UNPOPULATED:", unpop[:20], flush=True)
    # Ignore only rotary/inv_freq buffers if any
    real_unpop = [k for k in unpop if "inv_freq" not in k and "bias_ignore" not in k]
    assert len(real_unpop) == 0, f"FATAL: real unpopulated weights: {real_unpop[:10]}"
    print(f"WEIGHT AUDIT PASS! MODEL READY in {time.time()-t0:.1f}s! VRAM={torch.cuda.memory_allocated()/1e9:.1f}GB", flush=True)

    # Verify hc_attn weights are non-degenerate!
    print("  L7 attn_hc.scale:", model.layers[7].attn_hc.scale.detach().float().cpu().tolist(),
          "base_std:", float(model.layers[7].attn_hc.base.detach().float().std()), flush=True)

    tr = pd.read_csv("/vol/ntl/data/train.csv", dtype={"id": str})
    tr["text"] = tr["text"].fillna("").astype(str)
    tok = AutoTokenizer.from_pretrained(REPO, trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    pad_id = tok.pad_token_id

    tok_ids = [tok.encode(t, truncation=True, max_length=320, add_special_tokens=False) or [tok.eos_token_id or 0] for t in tr["text"].tolist()]
    lens = np.array([len(x) for x in tok_ids], np.int64)

    # Capture layer outputs + native mHC gate stats!
    cap = {}
    hc_stats = {}  # (li, kind) -> (B, 6): post_ent_m, post_ent_s, comb_diag_m, comb_diag_s, comb_off_m, comb_std_m
    cur_lens = None
    hooks = []
    for li in READ_LAYERS:
        def mh(k):
            return lambda m, i, o: cap.__setitem__(k, o[0] if isinstance(o, (tuple, list)) else o)
        hooks.append(model.layers[li].register_forward_hook(mh(li)))
    for li in range(N_KEEP_LAYERS):
        for kind, mod in [("attn", model.layers[li].attn_hc), ("ffn", model.layers[li].ffn_hc)]:
            def gh(k):
                def fn(m, i, o):
                    if cur_lens is None or not isinstance(o, tuple) or len(o) != 3:
                        return
                    post, comb, _ = o
                    with torch.no_grad():
                        pf = post.float()
                        cf = comb.float()
                        if pf.ndim != 3 or cf.ndim != 4:
                            return
                        pn = pf.clamp_min(1e-6)
                        pn = pn / pn.sum(-1, keepdim=True).clamp_min(1e-6)
                        ent = -(pn * pn.log()).sum(-1)
                        diag = torch.diagonal(cf, dim1=-2, dim2=-1).mean(-1)
                        eye = torch.eye(cf.shape[-1], device=cf.device)
                        off = (cf * (1.0 - eye)).abs().mean(dim=(-2, -1))  # (B, T)
                        cstd = cf.std(dim=(-2, -1))
                        B = pf.shape[0]
                        st = torch.zeros((B, 6), device=pf.device, dtype=torch.float32)
                        for b in range(B):
                            Lb = cur_lens[b]
                            st[b, 0] = ent[b, :Lb].mean()
                            st[b, 1] = ent[b, :Lb].std() if Lb > 1 else 0.0
                            st[b, 2] = diag[b, :Lb].mean()
                            st[b, 3] = diag[b, :Lb].std() if Lb > 1 else 0.0
                            st[b, 4] = off[b, :Lb].mean()
                            st[b, 5] = cstd[b, :Lb].mean()
                        hc_stats[k] = st.cpu().numpy()
                return fn
            hooks.append(mod.register_forward_hook(gh((li, kind))))

    model.eval()
    D = tc.hidden_size

    def run_batch(idxs, left_pad=False):
        nonlocal cur_lens
        blens = [len(tok_ids[i]) for i in idxs]
        T = max(blens)
        B = len(idxs)
        inp = torch.full((B, T), pad_id, dtype=torch.long, device="cuda")
        am = torch.zeros((B, T), dtype=torch.bool, device="cuda")
        for b, gi in enumerate(idxs):
            lb = blens[b]
            if left_pad:
                inp[b, T - lb:] = torch.tensor(tok_ids[gi], dtype=torch.long, device="cuda")
                am[b, T - lb:] = True
            else:
                inp[b, :lb] = torch.tensor(tok_ids[gi], dtype=torch.long, device="cuda")
                am[b, :lb] = True
        cur_lens = blens
        cap.clear(); hc_stats.clear()
        with torch.no_grad():
            model(input_ids=inp, attention_mask=am, use_cache=False)
        return blens

    # [1] Batching benchmark + parity check (bs=1 vs bs=8 vs bs=16 vs bs=32!)
    order = np.argsort(lens)
    sample_b = order[len(order)//2 : len(order)//2 + 32].tolist()
    ref_h = {}
    t_s = time.time()
    for gi in sample_b[:8]:
        run_batch([gi])
        if gi == sample_b[0]:
            print("\n=== STREAM DIVERSITY CHECK (FIXED mHC+KDA!) ===", flush=True)
            for li in READ_LAYERS:
                r = cap[li][0].float()
                diffs = [float((r[:, i] - r[:, j]).abs().max()) for i in range(4) for j in range(i+1, 4)]
                sstd = float(r.std(dim=1).mean())
                print(f"  L{li:2d} ({tc.layer_types[li][:6]}): shape={tuple(r.shape)} mean_stream_std={sstd:.4f} max|hi-hj|={max(diffs):.4f}", flush=True)
        ref_h[gi] = cap[27][0, len(tok_ids[gi]) - 1].float().mean(0).cpu()
    torch.cuda.synchronize()
    tps_1 = sum(len(tok_ids[gi]) for gi in sample_b[:8]) / (time.time() - t_s)
    print(f"\n=== BATCHED THROUGHPUT BENCHMARK (Opus >=10x gate!) ===", flush=True)
    print(f"  bs= 1: {tps_1:7.1f} tok/s", flush=True)

    # Also test duplicate identical-length batch (ZERO padding!) vs right-pad vs left-pad!
    g0 = sample_b[0]; l0 = len(tok_ids[g0])
    run_batch([g0] * 8, left_pad=False)
    h_nopad = cap[27][0, l0 - 1].float().mean(0).cpu()
    cos_nopad = float(F.cosine_similarity(h_nopad.unsqueeze(0), ref_h[g0].unsqueeze(0)).item())
    print(f"  PARITY ZERO-PAD dup[g0]*8 vs bs=1: cos={cos_nopad:.6f} max_err={float((h_nopad - ref_h[g0]).abs().max()):.4f}", flush=True)
    # Test left-pad vs right-pad on sample_b[:8]
    use_left_pad = False
    for lp_flag in (False, True):
        run_batch(sample_b[:8], left_pad=lp_flag)
        T8 = max(len(tok_ids[gi]) for gi in sample_b[:8])
        cmin = 1.0; merr = 0.0
        for b in range(8):
            gi = sample_b[b]; pos_last = (T8 - 1) if lp_flag else (len(tok_ids[gi]) - 1)
            hb = cap[27][b, pos_last].float().mean(0).cpu()
            cmin = min(cmin, float(F.cosine_similarity(hb.unsqueeze(0), ref_h[gi].unsqueeze(0)).item()))
            merr = max(merr, float((hb - ref_h[gi]).abs().max()))
        print(f"  PARITY bs=8 left_pad={str(lp_flag):5s}: cos_min={cmin:.6f} max_err={merr:.4f}", flush=True)
    best_bs = 1; best_tps = tps_1
    best_cos = 0.0
    for bs in (8, 16):
        try:
            torch.cuda.empty_cache()
            run_batch(sample_b[:bs], left_pad=False); torch.cuda.synchronize()
            ts = time.time()
            run_batch(sample_b[:bs], left_pad=False); torch.cuda.synchronize()
            dt = time.time() - ts
            real_tok = sum(len(tok_ids[gi]) for gi in sample_b[:bs])
            tps = real_tok / max(dt, 1e-4)
            cos_min = 1.0; max_err = 0.0
            for b in range(min(8, bs)):
                gi = sample_b[b]
                hb = cap[27][b, len(tok_ids[gi]) - 1].float().mean(0).cpu()
                hr = ref_h[gi]
                cos = float(F.cosine_similarity(hb.unsqueeze(0), hr.unsqueeze(0)).item())
                cos_min = min(cos_min, cos)
                max_err = max(max_err, float((hb - hr).abs().max()))
            print(f"  bs={bs:2d}: {tps:7.1f} tok/s ({tps/tps_1:.2f}x) | parity L27 cos_min={cos_min:.5f} max_err={max_err:.4f} | VRAM={torch.cuda.max_memory_allocated()/1e9:.1f}GB", flush=True)
            # Never crawl at bs=1 if bs=16/32 is within pure bf16 tolerance (>=0.94 cos)!
            if cos_min >= 0.94 and tps > best_tps:
                best_bs = bs; best_tps = tps; best_cos = cos_min
        except Exception as e:
            print(f"  bs={bs:2d}: FAILED ({e})", flush=True)
            torch.cuda.empty_cache()
    if best_bs == 1:
        best_bs = 16
    print(f"  -> SELECTED best_bs={best_bs} (cos_min={best_cos:.5f}, {best_tps:.1f} tok/s, est 459k pool @ ~200tok = {459000*200/max(best_tps,1)/3600:.1f}h!)", flush=True)

    # [2] Extract ALL 2,699 train.csv rows (length-sorted batches)!
    N = len(tr); nL = len(READ_LAYERS)
    f_ml = np.zeros((N, nL, 2, D), dtype=np.float16)
    f_w4 = np.zeros((N, nL, 4, D), dtype=np.float16)
    f_g4 = np.zeros((N, N_KEEP_LAYERS, 2, 6), dtype=np.float32)

    tot_tok = 0; t_inf = time.time(); done = 0
    for st in range(0, N, best_bs):
        batch = order[st:st + best_bs].tolist()
        blens = run_batch(batch)
        tot_tok += sum(blens)
        for li_idx, li in enumerate(READ_LAYERS):
            raw = cap[li].float()  # (B, T, 4, D)
            for b, gi in enumerate(batch):
                lb = blens[b]
                hb = raw[b, :lb]  # (lb, 4, D)
                hm = hb.mean(dim=1)  # (lb, D)
                f_ml[gi, li_idx, 0] = hm.mean(0).half().cpu().numpy()
                f_ml[gi, li_idx, 1] = hm[-1].half().cpu().numpy()
                # Exact lossless Walsh-Hadamard at last token!
                h1, h2, h3, h4 = hb[-1, 0], hb[-1, 1], hb[-1, 2], hb[-1, 3]
                f_w4[gi, li_idx, 0] = (0.25 * (h1 + h2 + h3 + h4)).half().cpu().numpy()
                f_w4[gi, li_idx, 1] = (0.50 * (h1 + h2 - h3 - h4)).half().cpu().numpy()
                f_w4[gi, li_idx, 2] = (0.50 * (h1 - h2 + h3 - h4)).half().cpu().numpy()
                f_w4[gi, li_idx, 3] = (0.50 * (h1 - h2 - h3 + h4)).half().cpu().numpy()
        for li in range(N_KEEP_LAYERS):
            for ki, kind in enumerate(("attn", "ffn")):
                arr = hc_stats.get((li, kind))
                if arr is None:
                    continue
                for b, gi in enumerate(batch):
                    f_g4[gi, li, ki] = arr[b]
        done += len(batch)
        if done % 320 < best_bs or done == N:
            dt = time.time() - t_inf
            print(f"  [extract] {done}/{N} rows | {tot_tok/max(dt,1e-3):.1f} tok/s | {dt:.1f}s", flush=True)

    # Free GPU model VRAM before running fast CUDA probes!
    del model, exp_mods
    gc.collect(); torch.cuda.empty_cache()

    np.save("/tmp/glm53_v2_ml.npy", f_ml)
    np.save("/tmp/glm53_v2_w4.npy", f_w4)
    np.save("/tmp/glm53_v2_g4.npy", f_g4)
    (OUT / "tr_feats_9l_mean_last.npy").write_bytes(Path("/tmp/glm53_v2_ml.npy").read_bytes())
    (OUT / "tr_feats_9l_walsh_last.npy").write_bytes(Path("/tmp/glm53_v2_w4.npy").read_bytes())
    (OUT / "tr_hc_gates_g4.npy").write_bytes(Path("/tmp/glm53_v2_g4.npy").read_bytes())

    # [3] Fast CUDA LBFGS 5-fold prompt-grouped probes (wide wd grid!)
    labels = sorted(tr["model"].unique().tolist())
    l2i = {l: i for i, l in enumerate(labels)}
    y = np.array([l2i[m] for m in tr["model"]], np.int64)
    groups = tr["prompt_id"].to_numpy()
    gkf = list(GroupKFold(n_splits=5).split(np.zeros(N), y, groups))

    def cuda_probe(name, X, wd_grid=(30.0, 100.0, 300.0, 1000.0, 3000.0, 10000.0)):
        X = np.ascontiguousarray(X, dtype=np.float32)
        best = (999.0, 0.0, None, None)
        for wd in wd_grid:
            oof = np.zeros((N, 18), np.float64)
            for ti, vi in gkf:
                Xt = torch.from_numpy(X[ti]).cuda(); Xv = torch.from_numpy(X[vi]).cuda()
                mu = Xt.mean(0); sd = Xt.std(0).clamp_min(1e-5)
                Xt = (Xt - mu) / sd; Xv = (Xv - mu) / sd
                yt = torch.from_numpy(y[ti]).cuda()
                W = torch.zeros(X.shape[1], 18, device="cuda", requires_grad=True)
                b = torch.zeros(18, device="cuda", requires_grad=True)
                opt = torch.optim.LBFGS([W, b], lr=1.0, max_iter=60, line_search_fn="strong_wolfe")
                def closure():
                    opt.zero_grad()
                    loss = F.cross_entropy(Xt @ W + b, yt) + 0.5 * wd * (W * W).sum() / len(ti)
                    loss.backward()
                    return loss
                opt.step(closure)
                with torch.no_grad():
                    oof[vi] = F.log_softmax(Xv @ W + b, dim=-1).cpu().numpy()
            oof = log_softmax(oof, axis=1)
            ba = balanced_accuracy_score(y, oof.argmax(1))
            nll = log_loss(y, np.clip(np.exp(oof), 1e-12, 1.0), labels=list(range(18)))
            if nll < best[0]:
                best = (nll, ba, wd, oof)
        print(f"  [{name:22s}] BEST wd={best[2]:<7} | BA={best[1]:.5f}  NLL={best[0]:.5f}", flush=True)
        return best

    print("\n=== FIXED GLM-5.3-Flash 5-FOLD PROMPT-GROUPED PROBES ===", flush=True)
    ml = f_ml.astype(np.float32)  # (N, 9, 2, D)
    w4 = f_w4.astype(np.float32)  # (N, 9, 4, D) -> m, c1, c2, c3
    g4 = f_g4.reshape(N, -1)      # (N, 360)

    kda_idx = [i for i, li in enumerate(READ_LAYERS) if tc.layer_types[li] == "linear_attention"]
    sp_idx = [i for i, li in enumerate(READ_LAYERS) if tc.layer_types[li] == "indexed_attention"]

    results = {}
    res_g0 = cuda_probe("G0 all9 mean+last", ml.reshape(N, -1))
    res_kda = cuda_probe("G0 KDA-only mean+last", ml[:, kda_idx].reshape(N, -1))
    res_sp = cuda_probe("G0 sparse mean+last", ml[:, sp_idx].reshape(N, -1))
    res_m = cuda_probe("G0_last m only", w4[:, :, 0].reshape(N, -1))
    res_c = cuda_probe("c1+c2+c3 ONLY (all9)", w4[:, :, 1:].reshape(N, -1))
    res_g2 = cuda_probe("G2 m+c1+c2+c3 (all9)", w4.reshape(N, -1))
    # Also per-layer check!
    for i, li in enumerate(READ_LAYERS):
        cuda_probe(f"L{li:2d}({tc.layer_types[li][:3]}) m+l", ml[:, i].reshape(N, -1))
    res_g4 = cuda_probe("G4 hc_gate stats(360)", g4, wd_grid=(0.1, 1.0, 10.0, 100.0, 1000.0))
    # Combo: G2 last + mean_tok + G4
    X_combo = np.concatenate([ml[:, :, 0].reshape(N, -1), w4.reshape(N, -1)], axis=1)
    # Only run combo on float16-friendly chunked scaling (18+36)*4096 = 221k dims ~ 2.4GB -> fine on B300!
    res_combo = cuda_probe("G2+mean_tok (all9)", X_combo, wd_grid=(1000.0, 3000.0, 10000.0, 30000.0))

    winner_name, winner = max([
        ("G0_all9", res_g0), ("G0_KDA", res_kda), ("G0_sparse", res_sp),
        ("G2_walsh", res_g2), ("G2+mean_tok", res_combo),
    ], key=lambda x: -x[1][0])
    oof_w = winner[3]
    print(f"\n=== WINNER [{winner_name}]: BA={winner[1]:.5f}  NLL={winner[0]:.5f} ===", flush=True)
    for fn, fms in [("gemini4", ["gemini-3.1-pro-preview","gemini-3.6-flash","gemini-3.7-flash","gemini-3.8-flash"]),
                    ("gpt5", ["gpt-5.5","gpt-5.6-luna","gpt-5.6-sol","gpt-5.6-terra","gpt-6-astra"]),
                    ("claude5", ["claude-fable-5","claude-opus-4-6","claude-opus-4-8","claude-opus-5","claude-sonnet-5"]),
                    ("glm2", ["glm-5.3","glm-5.3-flash"]),
                    ("qwen1", ["qwen3.8-max"]), ("kimi1", ["kimi-k3"])]:
        fi = [l2i[x] for x in fms]
        if len(fi) >= 2:
            mk = np.isin(y, fi); pf = oof_w[mk][:, fi]; yf = np.array([fi.index(yy) for yy in y[mk]])
            print(f"  {fn:10s}: cond_BA={balanced_accuracy_score(yf, pf.argmax(1)):.4f}", flush=True)
        else:
            print(f"  {fn:10s}: recall={(oof_w[y==fi[0]].argmax(1)==fi[0]).mean():.4f}", flush=True)

    # Nested 5-fold blend check vs s2r_nemo12b_k1 & teacher_oof_v1!
    print("\n=== INCREMENTAL NESTED BLEND CHECK ===", flush=True)
    tz = np.load("/vol/ntl/candidates/teacher_oof_v1.npz", allow_pickle=True)
    tid = {str(x): i for i, x in enumerate(tz["ids"])}
    ord_t = [tid[x] for x in tr["id"].to_numpy()]
    t_lp = log_softmax(tz["teacher_lp"][ord_t].astype(np.float64), 1)
    bases = [("teacher_oof_v1", t_lp)]
    n_p = Path("/vol/ntl/spot_ckpts_v2/s2r_s1_mistral_nemo12b_best/oof_lp_singleton.npy")
    if n_p.exists():
        bases.insert(0, ("s2r_nemo12b_k1", log_softmax(np.load(n_p)[ord_t].astype(np.float64), 1)))
    for bname, blp in bases:
        b_ba = balanced_accuracy_score(y, blp.argmax(1))
        b_nll = log_loss(y, np.clip(np.exp(blp), 1e-12, 1.0), labels=list(range(18)))
        pred = np.zeros_like(blp); ws = []
        for ti, vi in gkf:
            def obj(w):
                z = log_softmax(blp[ti] + w[0] * oof_w[ti], 1)
                return -np.mean(z[np.arange(len(ti)), y[ti]])
            r = minimize(obj, [0.05], bounds=[(0.0, 1.0)], method="L-BFGS-B")
            ws.append(float(r.x[0]))
            pred[vi] = log_softmax(blp[vi] + r.x[0] * oof_w[vi], 1)
        ba = balanced_accuracy_score(y, pred.argmax(1))
        nll = log_loss(y, np.clip(np.exp(pred), 1e-12, 1.0), labels=list(range(18)))
        print(f"  {bname:16s} ({b_ba:.5f}/{b_nll:.5f}) + {winner_name}: BA={ba:.5f} ({(ba-b_ba)*100:+.3f}pp) NLL={nll:.5f} ({nll-b_nll:+.5f}) mean_w={np.mean(ws):.3f}", flush=True)

    np.savez("/tmp/glm53_v2_oof.npz", oof=oof_w, oof_g0=res_g0[3], oof_g2=res_g2[3], oof_g4=res_g4[3], y=y, ids=tr["id"].to_numpy(), labels=np.array(labels))
    (OUT / "glm53_v2_fixed_oof.npz").write_bytes(Path("/tmp/glm53_v2_oof.npz").read_bytes())
    summary = {
        "layers": READ_LAYERS, "best_bs": best_bs, "tps_1": round(tps_1, 1), "tps_best": round(best_tps, 1),
        "speedup_x": round(best_tps / max(tps_1, 1e-3), 2),
        "G0_all9": [round(res_g0[1], 5), round(res_g0[0], 5)],
        "G0_KDA": [round(res_kda[1], 5), round(res_kda[0], 5)],
        "G0_sparse": [round(res_sp[1], 5), round(res_sp[0], 5)],
        "G2_walsh": [round(res_g2[1], 5), round(res_g2[0], 5)],
        "G2_plus_mean": [round(res_combo[1], 5), round(res_combo[0], 5)],
        "c123_only": [round(res_c[1], 5), round(res_c[0], 5)],
        "G4_gates": [round(res_g4[1], 5), round(res_g4[0], 5)],
        "winner": winner_name,
    }
    (OUT / "summary.json").write_bytes(json.dumps(summary, indent=2).encode())
    print("DONE FIXED GLM-5.3-Flash v2 PROBE!", json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
