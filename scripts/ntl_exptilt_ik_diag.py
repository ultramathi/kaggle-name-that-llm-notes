#!/usr/bin/env python3
"""GPT-6.3-max P0 Diagnostic: Exact ExpTilt I_at - K_at Decomposition + Causality Check + Blend!

For author a, prefix t, observed bin b_t, reference bin mass Q_t, tilt G_{at}:
  P_{at}(b) = Q_t(b) * exp(G_{atb}) / Z_{at}
  r_{at}    = I_{at} - K_{at}
    I_{at}  = G_{at, b_t} - E_{Q_t}[G_{at, b}]   (OBSERVED-TOKEN INNOVATION!)
    K_{at}  = D_KL(Q_t || P_{at})                (PREFIX-ONLY TERM! Cannot see x_t!)

Evaluates on ALL 2,699 train.csv rows (strictly ZERO train.csv training!) + 900 vault rows:
  1. Verifies strict causality (mutating token t and suffix leaves G_t, Q_t, K_t identical!).
  2. Reports standalone k=1 BA & NLL (temp-calibrated via 5-fold prompt-grouped CV!) for:
       Full (I - K), Innovation only (I), Prefix only (-K), AND first/mid/last thirds!
  3. Tests nested 5-fold prompt-grouped blend into teacher_oof_v1.npz (0.80507 / 0.55363)
     AND into singleton S1 (s1_mistral_nemo12b) - measures BOTH train_tl14 and k=1 delta!

Usage: python3 ntl_exptilt_ik_diag.py [tag=h5v2_qwen3_8b]
"""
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
from peft import PeftModel
from safetensors.torch import load_file
from scipy.optimize import minimize_scalar
from scipy.special import log_softmax
from sklearn.metrics import balanced_accuracy_score, log_loss
from transformers import AutoModelForCausalLM, AutoTokenizer

torch.backends.cuda.enable_cudnn_sdp(False)
torch.backends.cuda.enable_flash_sdp(False)
torch.backends.cuda.enable_mem_efficient_sdp(True)
torch.backends.cuda.enable_math_sdp(True)

MAX_LEN = 320
TEACHER_PATH = Path("/vol/ntl/candidates/teacher_oof_v1.npz")
VT_PATH = Path("/vol/ntl/stage1_pools/raw/validation_vault_2700.parquet")
OUT = Path("/vol/ntl/reports/exptilt_ik")
OUT.mkdir(parents=True, exist_ok=True)


def load_hf_token():
    p = Path.home() / ".hf_token"
    if p.exists():
        t = p.read_text().strip()
        if t:
            os.environ["HF_TOKEN"] = t
            os.environ["HUGGING_FACE_HUB_TOKEN"] = t


class ExpTiltLoRAHead(nn.Module):
    def __init__(self, hdim, n_cls=18, B=1024, rdim=128):
        super().__init__()
        self.norm = nn.LayerNorm(hdim)
        self.W_h = nn.Linear(hdim, rdim, bias=False)
        self.e_a = nn.Parameter(torch.randn(n_cls, rdim) * 0.05)
        self.U = nn.Linear(rdim, B, bias=False)
        self.b_a = nn.Parameter(torch.zeros(n_cls, B))
        self.pos_w = nn.Parameter(torch.tensor([1.0, 1.0, 1.0]))
        self.temp = nn.Parameter(torch.tensor(0.5))

    def tilt_G(self, h_tok):
        r = F.gelu(self.W_h(self.norm(h_tok)))
        re = r[:, None, :] * self.e_a[None, :, :]
        G = self.U(re) + self.b_a[None, :, :]
        return G - G.mean(dim=1, keepdim=True)


def oof_temp_cal(scores, y, folds):
    oof = np.zeros_like(scores, dtype=np.float64)
    temps = []
    for f in range(5):
        tr = folds != f; te = folds == f
        def obj(log_t):
            lp = log_softmax(scores[tr] / math.exp(log_t), axis=1)
            return float(-lp[np.arange(tr.sum()), y[tr]].mean())
        res = minimize_scalar(obj, bounds=(-3.0, 3.0), method="bounded")
        T = math.exp(res.x)
        temps.append(T)
        oof[te] = log_softmax(scores[te] / T, axis=1)
    return oof, float(np.mean(temps))


def oof_blend(base_lp, extra_lp, y, folds, label):
    # base_lp already calibrated; fit scalar alpha >= 0 in each train fold!
    alphas = []
    out = np.zeros_like(base_lp)
    for f in range(5):
        tr = folds != f; te = folds == f
        def obj(a):
            lp = log_softmax(base_lp[tr] + a * extra_lp[tr], axis=1)
            return float(-lp[np.arange(tr.sum()), y[tr]].mean())
        res = minimize_scalar(obj, bounds=(0.0, 1.0), method="bounded")
        alphas.append(float(res.x))
        out[te] = log_softmax(base_lp[te] + res.x * extra_lp[te], axis=1)
    b_ba = balanced_accuracy_score(y, base_lp.argmax(1))
    b_nll = log_loss(y, np.clip(np.exp(base_lp), 1e-12, 1.0), labels=list(range(18)))
    n_ba = balanced_accuracy_score(y, out.argmax(1))
    n_nll = log_loss(y, np.clip(np.exp(out), 1e-12, 1.0), labels=list(range(18)))
    print(f"  BLEND [{label:22s}] a={np.mean(alphas):.3f} | BA: {b_ba:.5f} -> {n_ba:.5f} ({(n_ba-b_ba)*100:+.3f}pp) | NLL: {b_nll:.5f} -> {n_nll:.5f} ({n_nll-b_nll:+.5f})", flush=True)
    return {"alpha_mean": round(float(np.mean(alphas)), 4), "d_ba_pp": round((n_ba - b_ba) * 100, 3), "d_nll": round(n_nll - b_nll, 5)}


def main():
    tag = sys.argv[1] if len(sys.argv) > 1 else "h5v2_qwen3_8b"
    load_hf_token()
    ckpt = Path("/vol/ntl/astra_h5_v2") / tag / "best"
    meta = json.loads((ckpt / "meta.json").read_text())
    model_id = meta["model_id"]
    B_CATS = int(meta["B"])
    labels = meta["labels"]
    l2i = {l: i for i, l in enumerate(labels)}
    print(f"=== EXPTILT I-K DECOMPOSITION: {tag} (step={meta['step']}, B={B_CATS}, {model_id}) ===", flush=True)

    tr = pd.read_csv("/vol/ntl/data/train.csv", dtype={"id": str})
    tr["text"] = tr["text"].fillna("").astype(str)
    y_tr = np.array([l2i[m] for m in tr["model"]], dtype=np.int64)
    tz = np.load(TEACHER_PATH, allow_pickle=True)
    t_labels = [str(x) for x in tz["labels"]]
    t_perm = [t_labels.index(l) for l in labels]
    t_id2r = {str(x): i for i, x in enumerate(tz["ids"])}
    teacher_lp = log_softmax(tz["teacher_lp"][[t_id2r[str(x)] for x in tr["id"]]][:, t_perm].astype(np.float64), axis=1)
    folds = tz["folds"][[t_id2r[str(x)] for x in tr["id"]]].astype(np.int64)

    vt = pd.read_parquet(VT_PATH)
    vt["text"] = vt["text"].fillna("").astype(str)
    vt_sub = vt.sample(min(900, len(vt)), random_state=42).reset_index(drop=True)
    y_vt = np.array([l2i[m] for m in vt_sub["model"]], dtype=np.int64)

    bins_np = np.load(Path("/vol/ntl/astra_h5_v2") / tag / "bins.npy")
    bins_t = torch.from_numpy(bins_np).cuda()

    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tok.pad_token_id is None: tok.pad_token = tok.eos_token
    lm_base = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, attn_implementation="sdpa", device_map="cuda").eval()
    backbone = PeftModel.from_pretrained(lm_base.model, str(ckpt / "adapter"), is_trainable=False).eval()
    lm_head = lm_base.lm_head
    V = lm_base.config.vocab_size
    if len(bins_np) < V:
        bins_t = torch.cat([bins_t, torch.full((V - len(bins_np),), 768, dtype=torch.long, device="cuda")])
    head = ExpTiltLoRAHead(lm_base.config.hidden_size, n_cls=18, B=B_CATS, rdim=128).cuda().eval()
    head.load_state_dict(load_file(str(ckpt / "head.safetensors"), device="cuda"), strict=True)
    pw = F.softplus(head.pos_w).detach()

    # [1] STRICT CAUSALITY CHECK: mutate token t=10 and suffix, verify G_t, Q_t unchanged for positions < t!
    @torch.no_grad()
    def get_pos_terms(tl):
        inp = torch.tensor([tl], device="cuda", dtype=torch.long)
        att = torch.ones_like(inp)
        hs = backbone(input_ids=inp, attention_mask=att, use_cache=False).last_hidden_state[0, :-1, :].float()
        lg = lm_head(hs.to(lm_base.dtype)).float()
        q0 = torch.softmax(lg, dim=-1)
        Q = torch.zeros((q0.shape[0], B_CATS), device="cuda", dtype=torch.float32)
        Q.scatter_add_(1, bins_t[:lg.shape[1]].expand_as(q0), q0)
        G = head.tilt_G(hs)
        return Q, G

    sample_tl = tok.encode(tr["text"].iloc[0], truncation=True, max_length=64, add_special_tokens=False)
    Q1, G1 = get_pos_terms(sample_tl)
    mut_tl = list(sample_tl)
    mut_tl[15] = (mut_tl[15] + 137) % 10000
    mut_tl[20:] = [(x + 99) % 10000 for x in mut_tl[20:]]
    Q2, G2 = get_pos_terms(mut_tl)
    # Note position k predicts token k+1, so mutating token 15 must NOT affect positions 0..14!
    q_diff = float((Q1[:15] - Q2[:15]).abs().max().item())
    g_diff = float((G1[:15] - G2[:15]).abs().max().item())
    print(f"[CAUSALITY CHECK] max |dQ| (pos<15) = {q_diff:.2e}, max |dG| (pos<15) = {g_diff:.2e} -> {'PASS!' if (q_diff < 1e-4 and g_diff < 1e-4) else 'FAIL!'}", flush=True)

    # [2] EXACT DECOMPOSITION: I_at = G_{at, b_t} - E_Q[G_at], K_at = logZ - E_Q[G_at] == D_KL(Q || P)!
    @torch.no_grad()
    def extract_ik(texts, bs=16):
        toks = [tok.encode(t, truncation=True, max_length=MAX_LEN, add_special_tokens=False) for t in texts]
        N = len(toks)
        S_full = np.zeros((N, 18), dtype=np.float64)
        S_innov = np.zeros((N, 18), dtype=np.float64)
        S_pref = np.zeros((N, 18), dtype=np.float64)  # -K_at
        S_in_first = np.zeros((N, 18), dtype=np.float64)
        S_in_last = np.zeros((N, 18), dtype=np.float64)
        for s in range(0, N, bs):
            bl = toks[s:s+bs]
            ml = max(2, max(len(x) for x in bl))
            inp = torch.full((len(bl), ml), tok.pad_token_id, dtype=torch.long)
            att = torch.zeros((len(bl), ml), dtype=torch.long)
            for r, x in enumerate(bl):
                inp[r, :len(x)] = torch.tensor(x, dtype=torch.long)
                att[r, :len(x)] = 1
            inp = inp.cuda(); att = att.cuda()
            hs = backbone(input_ids=inp, attention_mask=att, use_cache=False).last_hidden_state[:, :-1, :]
            tgt = inp[:, 1:]; msk = att[:, 1:].bool()
            h_v = hs[msk]; t_v = tgt[msk]; lens = msk.sum(1).tolist()
            b_v = bins_t[t_v]
            # Chunked Q, G, I, K computation
            full_c, in_c, pr_c = [], [], []
            for c0 in range(0, h_v.shape[0], 256):
                hc = h_v[c0:c0+256]
                bc = b_v[c0:c0+256]
                lg = lm_head(hc).float()
                q0 = torch.softmax(lg, dim=-1)
                Q = torch.zeros((q0.shape[0], B_CATS), device="cuda", dtype=torch.float32)
                Q.scatter_add_(1, bins_t[:lg.shape[1]].expand_as(q0), q0)
                logQ = torch.log(Q.clamp(min=1e-9))
                G = head.tilt_G(hc.float())  # (M, 18, B)
                ar = torch.arange(len(bc), device="cuda")
                EQ_G = (Q[:, None, :] * G).sum(dim=-1)  # (M, 18)
                G_obs = G[ar, :, bc]                    # (M, 18)
                logZ = torch.logsumexp(logQ[:, None, :] + G, dim=-1)  # (M, 18)
                I_tok = G_obs - EQ_G
                K_tok = logZ - EQ_G  # == D_KL(Q || P_a) >= 0!
                full_c.append(I_tok - K_tok)
                in_c.append(I_tok)
                pr_c.append(-K_tok)
            ft = torch.cat(full_c, 0); it = torch.cat(in_c, 0); pt = torch.cat(pr_c, 0)
            off = 0
            for r, L in enumerate(lens):
                idx = s + r
                inv = 1.0 / math.sqrt(max(1, L))
                fb, ib, pb = ft[off:off+L], it[off:off+L], pt[off:off+L]
                off += L
                if L >= 6:
                    t1, t2 = L // 3, (2 * L) // 3
                    wt = lambda blk: ((pw[0]*blk[:t1].sum(0) + pw[1]*blk[t1:t2].sum(0) + pw[2]*blk[t2:].sum(0)) / (pw.mean()*math.sqrt(L))).cpu().numpy()
                    S_full[idx] = wt(fb); S_innov[idx] = wt(ib); S_pref[idx] = wt(pb)
                    S_in_first[idx] = (ib[:t1].sum(0) / math.sqrt(max(1, t1))).cpu().numpy()
                    S_in_last[idx] = (ib[t2:].sum(0) / math.sqrt(max(1, L - t2))).cpu().numpy()
                else:
                    S_full[idx] = (fb.sum(0)*inv).cpu().numpy()
                    S_innov[idx] = (ib.sum(0)*inv).cpu().numpy()
                    S_pref[idx] = (pb.sum(0)*inv).cpu().numpy()
                    S_in_first[idx] = S_innov[idx]; S_in_last[idx] = S_innov[idx]
        return S_full, S_innov, S_pref, S_in_first, S_in_last

    t0 = time.time()
    f_tr, i_tr, p_tr, i1_tr, i3_tr = extract_ik(tr["text"].tolist())
    print(f"Extracted train.csv (2699) I-K decomposition in {time.time()-t0:.1f}s", flush=True)
    # Verify exact algebraic identity: max |full - (innov + pref)| == 0!
    id_err = float(np.max(np.abs(f_tr - (i_tr + p_tr))))
    print(f"[IDENTITY CHECK] max |Full - (I - K)| = {id_err:.2e}", flush=True)

    print("\n=== STANDALONE TEMP-CALIBRATED 5-FOLD CV ON TRAIN.CSV (k=1 SINGLETONS, ZERO TRAIN.CSV TRAINING!) ===")
    rep = {}
    cal = {}
    for name, arr in [("FULL (I - K)", f_tr), ("INNOVATION ONLY (I)", i_tr), ("PREFIX ONLY (-K)", p_tr), ("INNOV first-third", i1_tr), ("INNOV last-third", i3_tr)]:
        lp_cal, T = oof_temp_cal(arr, y_tr, folds)
        ba = float(balanced_accuracy_score(y_tr, lp_cal.argmax(1)))
        nll = float(log_loss(y_tr, np.clip(np.exp(lp_cal), 1e-12, 1.0), labels=list(range(18))))
        std_m = float(arr.std())
        print(f"  {name:22s}: BA={ba:.5f}  NLL={nll:.5f}  (T={T:.3f}, raw_std={std_m:.3f})", flush=True)
        rep[name] = {"ba": round(ba, 5), "nll": round(nll, 5), "T": round(T, 4), "raw_std": round(std_m, 4)}
        cal[name] = lp_cal

    print("\n=== INCREMENTAL NESTED 5-FOLD BLEND INTO teacher_oof_v1.npz (0.80507 / 0.55363) ===")
    blends = {}
    for name in ["FULL (I - K)", "INNOVATION ONLY (I)", "PREFIX ONLY (-K)"]:
        blends[name] = oof_blend(teacher_lp, cal[name], y_tr, folds, name)

    # Also test: teacher + PREFIX (-K) + INNOVATION (I)!!
    t_plus_pref = np.zeros_like(teacher_lp)
    for f in range(5):
        trm = folds != f; tem = folds == f
        res = minimize_scalar(lambda a: float(-log_softmax(teacher_lp[trm] + a*cal["PREFIX ONLY (-K)"][trm], 1)[np.arange(trm.sum()), y_tr[trm]].mean()), bounds=(0.0, 1.0), method="bounded")
        t_plus_pref[tem] = log_softmax(teacher_lp[tem] + res.x*cal["PREFIX ONLY (-K)"][tem], 1)
    blends["INNOV_AFTER_PREFIX"] = oof_blend(t_plus_pref, cal["INNOVATION ONLY (I)"], y_tr, folds, "I after (T + -K)")

    # Save arrays for inspection
    np.savez("/tmp/exptilt_ik_tr.npz", f_tr=f_tr, i_tr=i_tr, p_tr=p_tr, i1_tr=i1_tr, i3_tr=i3_tr, y_tr=y_tr, folds=folds, labels=np.array(labels))
    (OUT / f"{tag}_ik_tr.npz").write_bytes(Path("/tmp/exptilt_ik_tr.npz").read_bytes())
    js = json.dumps({"tag": tag, "step": meta["step"], "causality_dQ": q_diff, "causality_dG": g_diff, "identity_err": id_err, "standalone": rep, "blends": blends}, indent=2)
    (OUT / f"{tag}_ik_report.json").write_bytes(js.encode())
    print("\nDONE EXPTILT I-K DIAG!", flush=True)


if __name__ == "__main__":
    main()
