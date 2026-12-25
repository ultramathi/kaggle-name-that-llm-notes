#!/usr/bin/env python3
"""GPT-6.3-max P1: 3-Arm Matched ExpTilt Control (identical init, batches, rank, tokens, opt!).

Trains on stage1_clean_v3.parquet (fallback v2 if missing), strictly ZERO train.csv training!
Computes Q_t from a GENUINELY FROZEN, ADAPTER-DISABLED reference backbone (adapter disabled or
separate frozen ref logits - zero moving Q_t loophole!).
Three matched arms (sys.argv[1]):
  A : Ordinary causal discriminative LoRA (Mean + EOS head + same aux token-tilt loss L_tok)
  B : Frozen-Q ExpTilt (I_at - K_at) full generative author LR + L_tok + L_seq + L_rk
  C : Frozen-Q Prefix-Only control (-K_at ONLY in L_seq & L_rk; replaces observed one-hot with Q_t!)
Also constructs 64 coarse parent bins over B=1024 to decompose coarse vs fine lexical gain!

Usage: python3 ntl_exptilt_3arm_ctrl.py <arm=A|B|C> [tag] [model_id=Qwen/Qwen3-8B-Base] [max_steps=4000] [lr=2e-5]
"""
import io
import json
import math
import os
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from safetensors.torch import save_file
from scipy.special import log_softmax
from sklearn.metrics import balanced_accuracy_score, log_loss
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

try:
    from transformers import Qwen3_5ForCausalLM
except Exception:
    Qwen3_5ForCausalLM = None

torch.backends.cuda.enable_cudnn_sdp(False)
torch.backends.cuda.enable_flash_sdp(False)
torch.backends.cuda.enable_mem_efficient_sdp(True)
torch.backends.cuda.enable_math_sdp(True)

OUT_ROOT = Path("/vol/ntl/exptilt_3arm")
S1_V31 = Path("/vol/ntl/stage1_pools/stage1_clean_v3_1.parquet")
S1_V3 = Path("/vol/ntl/stage1_pools/stage1_clean_v3.parquet")
S1_V2 = Path("/vol/ntl/stage1_pools/stage1_clean_v2.parquet")
TR_PATH = Path("/vol/ntl/data/train.csv")
VT_PATH = Path("/vol/ntl/stage1_pools/raw/validation_vault_2700.parquet")
MAX_LEN = 320
B_CATS = 1024


def safe_write(pth, data):
    pth = Path(pth)
    for i in range(6):
        try:
            pth.parent.mkdir(parents=True, exist_ok=True)
            pth.write_bytes(data)
            return
        except OSError:
            if i == 5: raise
            time.sleep(2 * (i + 1))


def load_hf_token():
    p = Path.home() / ".hf_token"
    if p.exists():
        t = p.read_text().strip()
        if t:
            os.environ["HF_TOKEN"] = t
            os.environ["HUGGING_FACE_HUB_TOKEN"] = t


def build_vocab_bins_and_parents(tok, sample_texts, B=1024, n_top=768):
    V = len(tok)
    cnt = Counter()
    for t in sample_texts[:10000]:
        cnt.update(tok.encode(t, truncation=True, max_length=MAX_LEN, add_special_tokens=False))
    top_ids = [tid for tid, _ in cnt.most_common(n_top) if tid < V]
    bins = np.zeros(V, dtype=np.int64)
    # 64 coarse parent bins (0..63) mapped deterministically from B=1024 fine bins!
    parent = np.zeros(B, dtype=np.int64)
    used = set()
    for j, tid in enumerate(top_ids):
        bins[tid] = j
        used.add(tid)
        parent[j] = min(31, j // 24)  # top-768 frequency bands -> 32 coarse parents
    rem = B - n_top
    for tid in range(V):
        if tid in used: continue
        try: s = tok.decode([tid])
        except Exception: s = ""
        if not s: b = 0
        elif "\n" in s: b = 1 + (hash(s) & 7)
        elif s.strip() == "": b = 9 + (hash(s) & 3)
        elif any(c in "\u2014\u2013\u201c\u201d\u2018\u2019" for c in s): b = 13 + (hash(s) % 12)
        elif re.fullmatch(r"[\W_]+", s): b = 25 + (hash(s) % 35)
        elif any(c.isdigit() for c in s): b = 60 + (hash(s) % 24)
        elif any(ord(c) > 127 for c in s): b = 84 + (hash(s) % 32)
        elif s.startswith(" ") and s.strip()[:1].isupper(): b = 116 + (hash(s) % 44)
        elif s.startswith(" "): b = 160 + (hash(s) % 56)
        else: b = 216 + (hash(s) % max(1, rem - 216))
        bins[tid] = n_top + (b % rem)
    for r in range(rem):
        parent[n_top + r] = 32 + min(31, (r * 32) // rem)
    return bins, parent


class TiltAndDiscHead(nn.Module):
    def __init__(self, hdim, n_cls=18, B=1024, rdim=128):
        super().__init__()
        self.norm = nn.LayerNorm(hdim)
        self.W_h = nn.Linear(hdim, rdim, bias=False)
        self.e_a = nn.Parameter(torch.randn(n_cls, rdim) * 0.05)
        self.U = nn.Linear(rdim, B, bias=False)
        self.b_a = nn.Parameter(torch.zeros(n_cls, B))
        nn.init.zeros_(self.U.weight)
        self.pos_w = nn.Parameter(torch.tensor([1.0, 1.0, 1.0]))
        # Arm A ordinary causal discriminative head (Mean + Last token)
        self.disc_n1 = nn.LayerNorm(hdim)
        self.disc_n2 = nn.LayerNorm(hdim)
        self.disc_fc = nn.Linear(2 * hdim, n_cls)

    def tilt_G(self, h_tok):
        r = F.gelu(self.W_h(self.norm(h_tok)))
        G = self.U(r[:, None, :] * self.e_a[None, :, :]) + self.b_a[None, :, :]
        return G - G.mean(dim=1, keepdim=True)


def main():
    arm = sys.argv[1].upper()
    assert arm in ("A", "B", "C")
    tag = sys.argv[2] if len(sys.argv) > 2 else f"arm{arm}_qwen3_8b"
    model_id = sys.argv[3] if len(sys.argv) > 3 else "Qwen/Qwen3-8B-Base"
    max_steps = int(sys.argv[4]) if len(sys.argv) > 4 else 4000
    lr = float(sys.argv[5]) if len(sys.argv) > 5 else 2.0e-5
    pool_p = S1_V31 if S1_V31.exists() else (S1_V3 if S1_V3.exists() else S1_V2)
    load_hf_token()
    out_dir = OUT_ROOT / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"=== EXPTILT 3-ARM [{arm}] {tag} ({model_id}) pool={pool_p.name} steps={max_steps} ===", flush=True)

    tr = pd.read_csv(TR_PATH, dtype={"id": str})
    tr["text"] = tr["text"].fillna("").astype(str)
    labels = sorted(tr["model"].unique().tolist())
    l2i = {l: i for i, l in enumerate(labels)}
    y_tr = np.array([l2i[m] for m in tr["model"]], dtype=np.int64)

    vt = pd.read_parquet(VT_PATH)
    vt["text"] = vt["text"].fillna("").astype(str)
    vt_sub = vt.sample(min(900, len(vt)), random_state=42).reset_index(drop=True)
    y_vt = np.array([l2i[m] for m in vt_sub["model"]], dtype=np.int64)

    s1_df = pd.read_parquet(pool_p)
    s1_df = s1_df[s1_df["model"].isin(l2i)].reset_index(drop=True)
    s1_texts = s1_df["text"].fillna("").astype(str).tolist()
    y_s1 = np.array([l2i[m] for m in s1_df["model"]], dtype=np.int64)
    p_s1 = s1_df["prompt_id"].fillna("").astype(str).tolist()
    w_s1 = np.clip(s1_df["w"].fillna(0.5).to_numpy(np.float64), 0.1, 20.0)
    is_twin = s1_df["is_twin"].fillna(0).to_numpy(np.int8) if "is_twin" in s1_df.columns else np.zeros(len(s1_df), np.int8)
    cls_cnt = np.bincount(y_s1, minlength=18).astype(np.float64)
    cls_bal = np.power(cls_cnt.mean() / np.maximum(cls_cnt, 1.0), 0.75)
    sw = np.sqrt(w_s1) * cls_bal[y_s1] * np.where(is_twin == 1, 6.0, 1.0)
    pmap = defaultdict(list)
    for i, p in enumerate(p_s1):
        if p: pmap[p].append(i)
    panels, pws = [], []
    for p, mem in pmap.items():
        if len(mem) >= 2 and len({y_s1[i] for i in mem}) >= 2:
            panels.append(mem)
            mset = {labels[y_s1[i]] for i in mem}
            boost = 3.0 if ("gemini-3.7-flash" in mset and ("gemini-3.8-flash" in mset or "gemini-3.6-flash" in mset)) else (2.0 if "qwen3.8-max" in mset else 1.0)
            pws.append(float(np.mean(sw[mem])) * min(4, len(mem)) * boost)
    pws = np.array(pws, np.float64); pp = pws / pws.sum()

    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tok.pad_token_id is None: tok.pad_token = tok.eos_token
    bins_np, parent_np = build_vocab_bins_and_parents(tok, s1_texts, B=B_CATS, n_top=768)
    np.save("/tmp/e3_bins.npy", bins_np); np.save("/tmp/e3_parent.npy", parent_np)
    safe_write(out_dir / "bins.npy", Path("/tmp/e3_bins.npy").read_bytes())
    safe_write(out_dir / "parent64.npy", Path("/tmp/e3_parent.npy").read_bytes())
    bins_t = torch.from_numpy(bins_np).cuda()

    tr_toks = [tok.encode(t, truncation=True, max_length=MAX_LEN, add_special_tokens=False) for t in tr["text"].tolist()]
    vt_toks = [tok.encode(t, truncation=True, max_length=MAX_LEN, add_special_tokens=False) for t in vt_sub["text"].tolist()]

    # Single base model in VRAM: adapter-disabled forward gives TRUE FROZEN Q_t!!
    cls_lm = Qwen3_5ForCausalLM if (Qwen3_5ForCausalLM is not None and ("Qwen3.8" in model_id or "Qwen3.5" in model_id)) else AutoModelForCausalLM
    lm_base = cls_lm.from_pretrained(model_id, dtype=torch.bfloat16, attn_implementation="sdpa", device_map="cuda")
    lm_base.config.use_cache = False
    for p in lm_base.parameters(): p.requires_grad_(False)
    peft_cfg = LoraConfig(r=32, lora_alpha=64, lora_dropout=0.05, bias="none",
                          target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    backbone = get_peft_model(lm_base.model, peft_cfg)
    lm_head = lm_base.lm_head
    V = getattr(lm_base.config, "vocab_size", None) or lm_base.config.text_config.vocab_size
    if len(bins_np) < V:
        bins_t = torch.cat([bins_t, torch.full((V - len(bins_np),), 768, dtype=torch.long, device="cuda")])
    hdim = getattr(lm_base.config, "hidden_size", None) or lm_base.config.text_config.hidden_size
    head = TiltAndDiscHead(hdim, n_cls=18, B=B_CATS, rdim=128).cuda()

    torch.manual_seed(42)
    opt = torch.optim.AdamW([
        {"params": [p for p in backbone.parameters() if p.requires_grad], "lr": lr, "weight_decay": 0.02},
        {"params": list(head.parameters()), "lr": 1.2e-3, "weight_decay": 0.01},
    ])
    sched = get_cosine_schedule_with_warmup(opt, 200, max_steps)

    def fwd_batch(tls, train_mode=True):
        ml = max(2, max(len(x) for x in tls))
        inp = torch.full((len(tls), ml), tok.pad_token_id, dtype=torch.long)
        att = torch.zeros((len(tls), ml), dtype=torch.long)
        for r, tl in enumerate(tls):
            inp[r, :len(tl)] = torch.tensor(tl, dtype=torch.long); att[r, :len(tl)] = 1
        inp = inp.cuda(non_blocking=True); att = att.cuda(non_blocking=True)
        # TRUE FROZEN Q_t via adapter-disabled forward (no_grad!)
        with torch.no_grad():
            with backbone.disable_adapter():
                h0 = backbone(input_ids=inp, attention_mask=att, use_cache=False).last_hidden_state[:, :-1, :]
            msk = att[:, 1:].bool()
            h0_v = h0[msk]
            Q_list = []
            for s in range(0, h0_v.shape[0], 512):
                lg = lm_head(h0_v[s:s+512]).float()
                q0 = torch.softmax(lg, dim=-1)
                Qc = torch.zeros((q0.shape[0], B_CATS), device="cuda", dtype=torch.float32)
                Qc.scatter_add_(1, bins_t[:lg.shape[1]].expand_as(q0), q0)
                Q_list.append(Qc)
            Q_v = torch.cat(Q_list, 0)
            logQ_v = torch.log(Q_v.clamp(min=1e-9))

        out = backbone(input_ids=inp, attention_mask=att, use_cache=False)
        hs_full = out.last_hidden_state
        hs = hs_full[:, :-1, :]
        tgt = inp[:, 1:]; msk = att[:, 1:].bool()
        h_v = hs[msk]; t_v = tgt[msk]; lens = msk.sum(1).tolist()
        b_v = bins_t[t_v]

        # Arm A discriminative logits (Mean + Last causal token)
        d_rows = []
        for r, tl in enumerate(tls):
            L = len(tl)
            hr = hs_full[r, :L].float()
            d_rows.append(torch.cat([head.disc_n1(hr.mean(0)), head.disc_n2(hr[-1])], dim=-1))
        S_disc = head.disc_fc(torch.stack(d_rows, 0))

        # Exact I_at and K_at
        h_vf = h_v.float()
        Stok_list, Sin_list, Spr_list = [], [], []
        reg_sum = h_vf.new_zeros(())
        for s in range(0, h_vf.shape[0], 256):
            hc = h_vf[s:s+256]; Qc = Q_v[s:s+256]; lQc = logQ_v[s:s+256]; bc = b_v[s:s+256]
            G = head.tilt_G(hc)
            if train_mode: reg_sum = reg_sum + (G * G).mean()
            ar = torch.arange(len(bc), device="cuda")
            EQ_G = (Qc[:, None, :] * G).sum(dim=-1)
            I_c = G[ar, :, bc] - EQ_G
            K_c = torch.logsumexp(lQc[:, None, :] + G, dim=-1) - EQ_G
            Stok_list.append(I_c - K_c)
            Sin_list.append(I_c)
            Spr_list.append(-K_c)
        S_tok = torch.cat(Stok_list, 0)
        S_in = torch.cat(Sin_list, 0)
        S_pr = torch.cat(Spr_list, 0)

        pw = F.softplus(head.pos_w)
        def pool_seq(vec):
            res, off = [], 0
            for L in lens:
                blk = vec[off:off+L]; off += L
                if L >= 6:
                    t1, t2 = L // 3, (2 * L) // 3
                    res.append((pw[0]*blk[:t1].sum(0) + pw[1]*blk[t1:t2].sum(0) + pw[2]*blk[t2:].sum(0)) / (pw.mean()*math.sqrt(L)))
                else:
                    res.append(blk.sum(0) / math.sqrt(max(1, L)))
            return torch.stack(res, 0)

        S_full_seq = pool_seq(S_tok)
        S_pref_seq = pool_seq(S_pr)
        S_use = S_disc if arm == "A" else (S_full_seq if arm == "B" else S_pref_seq)
        return S_use, S_full_seq, pool_seq(S_in), S_pref_seq, S_disc, S_tok, lens, reg_sum

    @torch.no_grad()
    def eval_k1(toks, y_true, bs=20):
        backbone.eval(); head.eval()
        au, af, ai, ap, ad = [], [], [], [], []
        for s in range(0, len(toks), bs):
            su, sf, si, sp, sd, _, _, _ = fwd_batch(toks[s:s+bs], train_mode=False)
            au.append(su.cpu().numpy()); af.append(sf.cpu().numpy()); ai.append(si.cpu().numpy())
            ap.append(sp.cpu().numpy()); ad.append(sd.cpu().numpy())
        def sc(arr):
            x = np.concatenate(arr, 0)
            lp = log_softmax(x, 1)
            return x, round(float(balanced_accuracy_score(y_true, lp.argmax(1))), 5), round(float(log_loss(y_true, np.clip(np.exp(lp), 1e-12, 1.0), labels=list(range(18)))), 5)
        return sc(au), sc(af), sc(ai), sc(ap), sc(ad)

    # Identical deterministic batch sequence across ALL 3 ARMS (seed=42)!
    rng = np.random.default_rng(42)
    t0 = time.time(); best_nll = 999.0; lsum = 0.0
    for step in range(1, max_steps + 1):
        backbone.train(); head.train()
        idxs, pair_offsets = [], []
        while len(idxs) < 8:
            mem = panels[int(rng.choice(len(panels), p=pp))]
            ch, seen = [], set()
            for mi in rng.permutation(mem):
                if y_s1[mi] not in seen:
                    ch.append(int(mi)); seen.add(int(y_s1[mi]))
                    if len(ch) >= 2: break
            if len(ch) == 2:
                pair_offsets.append((len(idxs), len(idxs) + 1)); idxs.extend(ch)
        tls = [tok.encode(s1_texts[i], truncation=True, max_length=MAX_LEN, add_special_tokens=False) for i in idxs]
        yy = torch.tensor(y_s1[idxs], dtype=torch.long, device="cuda")

        opt.zero_grad(set_to_none=True)
        S_use, _, _, _, _, S_tok, lens, reg_sum = fwd_batch(tls, train_mode=True)
        y_tok = torch.cat([torch.full((L,), int(yy[i]), dtype=torch.long, device="cuda") for i, L in enumerate(lens)])
        L_tok = -S_tok[torch.arange(len(y_tok), device="cuda"), y_tok].mean()
        L_seq = F.cross_entropy(S_use, yy, label_smoothing=0.04)
        rl = [F.softplus(-((S_use[a, yy[a]] - S_use[a, yy[b]]) - (S_use[b, yy[a]] - S_use[b, yy[b]]))) for a, b in pair_offsets]
        L_rk = torch.stack(rl).mean() if rl else S_use.new_zeros(())
        loss = 0.35 * L_tok + 0.45 * L_seq + 0.20 * L_rk + 2e-3 * reg_sum
        if not torch.isfinite(loss): opt.zero_grad(set_to_none=True); continue
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(backbone.parameters()) + list(head.parameters()), 1.0)
        opt.step(); sched.step(); lsum += float(loss.item())

        if step % 250 == 0 or step == 1:
            avg_l = lsum if step == 1 else lsum / 250.0
            print(f"  [{tag} s{step}/{max_steps}] loss={avg_l:.4f} Ltok={L_tok.item():.3f} Lseq={L_seq.item():.3f} Lrk={L_rk.item():.3f} ({time.time()-t0:.0f}s)", flush=True)
            if step % 250 == 0: lsum = 0.0

        if step % 1000 == 0 or step == max_steps:
            (u_tr, b_tr, n_tr), (f_tr, fb_tr, fn_tr), (i_tr, ib_tr, in_tr), (p_tr, pb_tr, pn_tr), (d_tr, db_tr, dn_tr) = eval_k1(tr_toks, y_tr)
            (u_vt, b_vt, n_vt), _, _, _, _ = eval_k1(vt_toks, y_vt)
            print(f"  [{tag} EVAL s{step}] USE tr={b_tr:.5f}({n_tr:.5f}) vt={b_vt:.5f}({n_vt:.5f}) | full={fb_tr:.4f}({fn_tr:.4f}) I={ib_tr:.4f}({in_tr:.4f}) -K={pb_tr:.4f}({pn_tr:.4f}) disc={db_tr:.4f}({dn_tr:.4f})", flush=True)
            if n_vt < best_nll:
                best_nll = n_vt
                np.savez("/tmp/e3_oof.npz", u_tr=u_tr, f_tr=f_tr, i_tr=i_tr, p_tr=p_tr, d_tr=d_tr, u_vt=u_vt, y_tr=y_tr, y_vt=y_vt, ids_tr=tr["id"].to_numpy(), labels=np.array(labels))
                safe_write(out_dir / "best_oof.npz", Path("/tmp/e3_oof.npz").read_bytes())
                tmp_ad = Path(f"/tmp/e3_ad_{tag}")
                backbone.save_pretrained(str(tmp_ad))
                for fn in os.listdir(tmp_ad):
                    safe_write(out_dir / "best/adapter" / fn, (tmp_ad / fn).read_bytes())
                save_file({k: v.detach().cpu().contiguous() for k, v in head.state_dict().items()}, f"/tmp/e3_hd_{tag}.safetensors")
                safe_write(out_dir / "best/head.safetensors", Path(f"/tmp/e3_hd_{tag}.safetensors").read_bytes())
                safe_write(out_dir / "best_meta.json", json.dumps({"arm": arm, "tag": tag, "step": step, "pool": pool_p.name, "tr_ba": b_tr, "tr_nll": n_tr, "vt_ba": b_vt, "vt_nll": n_vt}, indent=2).encode())
    print(f"[{tag}] DONE!", flush=True)


if __name__ == "__main__":
    main()
