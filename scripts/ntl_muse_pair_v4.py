#!/usr/bin/env python3
"""Causal Pair-Reader on Muse-Glimmer-1.5-30B + clean_v4 (441k) + train.csv (fold 0).

Exact architectural orthogonal complement to our Bi-Cluster readers (inspired by generalsubhra/q14_pair,
which cut leak-free vault_1080 NLL by -0.0182 on top of our 3-soup r=64 stack!):
  - Native causal SDPA (ZERO custom mask hack!)
  - Input: [BOS] + partner(<=256) + [EOS] + passage(<=384) + [EOS]  (or [BOS] + passage + [EOS])
  - Pool: LayerNorm(mean_passage) || LayerNorm(final_EOS) -> Dropout -> Linear(2*H, 18)
  - Loss: CE_18 + 0.30 * CE_within_family, CLS_BAL_POW=0.65, stage1_clean_v4.parquet
  - Evaluates BOTH singleton (k=1) and paired (true + TF-IDF sim) on TR held-out & vault_1080!
"""
import gc, json, os, sys, time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from safetensors.torch import save_file
from scipy.special import log_softmax
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import balanced_accuracy_score, log_loss
from sklearn.metrics.pairwise import cosine_similarity
from transformers import AutoTokenizer, get_cosine_schedule_with_warmup
from transformers import MuseGlimmerForConditionalGeneration

LABELS = [
    "claude-fable-5", "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5", "claude-sonnet-5",
    "gemini-3.1-pro-preview", "gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash", "glm-5.3",
    "glm-5.3-flash", "gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-6-astra",
    "kimi-k3", "qwen3.8-max",
]
L2I = {l: i for i, l in enumerate(LABELS)}
FAM_GROUPS = [
    [0, 1, 2, 3, 4],       # claude
    [5, 6, 7, 8],          # gemini
    [9, 10],               # glm
    [11, 12, 13, 14, 15],  # gpt
]
CLS2FAM = {}
for fi, g in enumerate(FAM_GROUPS):
    for c in g: CLS2FAM[c] = g

POOL_V4 = Path("/vol/ntl/stage1_pools/stage1_clean_v4.parquet")
COMP_TRAIN = Path("/vol/ntl/data/train.csv")
VAULT_PATH = Path("/vol/ntl/stage1_pools/raw/validation_vault_2700.parquet")
OUT_ROOT = Path("/vol/ntl/onestage_v3")


class PairHead(nn.Module):
    def __init__(self, hdim, n_cls=18, dropout=0.20):
        super().__init__()
        self.mean_norm = nn.LayerNorm(hdim)
        self.eos_norm = nn.LayerNorm(hdim)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(2 * hdim, n_cls)

    def forward(self, h, m_mask, eos_pos):
        # h: (B, L, H), m_mask: (B, L) float, eos_pos: (B,) long
        hf = h.float()
        denom = m_mask.sum(1, keepdim=True).clamp(min=1.0)
        mp = (hf * m_mask.unsqueeze(-1)).sum(1) / denom
        ep = hf[torch.arange(hf.size(0), device=hf.device), eos_pos]
        z = torch.cat([self.mean_norm(mp), self.eos_norm(ep)], dim=-1) * 0.5
        return self.fc(self.drop(z))


def build_sim_partners(texts, pids=None, thr=0.22):
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=30000, sublinear_tf=True, stop_words="english")
    S = cosine_similarity(vec.fit_transform(texts))
    np.fill_diagonal(S, -1.0)
    out = [-1] * len(texts)
    for i in range(len(texts)):
        j = int(S[i].argmax())
        if S[i, j] >= thr:
            out[i] = j
    return out


def make_seq(bos, eos, p_ids, x_ids):
    if p_ids is not None and len(p_ids) > 0:
        seq = [bos] + p_ids + [eos] + x_ids + [eos]
        s_start = 2 + len(p_ids)
    else:
        seq = [bos] + x_ids + [eos]
        s_start = 1
    s_end = s_start + len(x_ids)
    eos_pos = len(seq) - 1
    return seq, s_start, s_end, eos_pos


def collate(batch, pad_id):
    L = max(len(b[0]) for b in batch)
    B = len(batch)
    ids = torch.full((B, L), pad_id, dtype=torch.long)
    attn = torch.zeros((B, L), dtype=torch.long)
    mm = torch.zeros((B, L), dtype=torch.float32)
    ep = torch.zeros(B, dtype=torch.long)
    for j, (seq, s, e, x) in enumerate(batch):
        ids[j, :len(seq)] = torch.tensor(seq, dtype=torch.long)
        attn[j, :len(seq)] = 1
        if e > s:
            mm[j, s:e] = 1.0
        else:
            mm[j, x] = 1.0
        ep[j] = x
    return ids.cuda(), attn.cuda(), mm.cuda(), ep.cuda()


def fam_ce_loss(logits, y, fam_w=0.30):
    ce = F.cross_entropy(logits, y, reduction="none")
    if fam_w <= 0:
        return ce.mean()
    fc = torch.zeros_like(ce)
    cnt = torch.zeros_like(ce)
    for g in FAM_GROUPS:
        idx = torch.tensor(g, device=logits.device, dtype=torch.long)
        sub_y = y.unsqueeze(1) == idx.unsqueeze(0)
        m = sub_y.any(1)
        if m.any():
            tgt = sub_y[m].float().argmax(1)
            fc[m] = F.cross_entropy(logits[m][:, idx], tgt, reduction="none")
            cnt[m] = 1.0
    return (ce + fam_w * fc).mean()


def main():
    tag = sys.argv[1]
    fold = int(sys.argv[2])
    max_steps = int(sys.argv[3]) if len(sys.argv) > 3 else 10000
    lr = float(sys.argv[4]) if len(sys.argv) > 4 else 1.5e-5
    model_id = "meta-models/Muse-Glimmer-1.5-30B"
    out_dir = OUT_ROOT / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"=== CAUSAL PAIR TRAINER {tag} fold={fold} steps={max_steps} lr={lr} ===", flush=True)

    # Load host train + 5-fold split (identical prompt-grouped split)
    tr = pd.read_csv(COMP_TRAIN)
    tr["text"] = tr["text"].fillna("").astype(str)
    pids_tr = tr["prompt_id"].astype(str).values
    uniq_p = sorted(set(pids_tr))
    rng_sp = np.random.default_rng(42)
    perm_p = np.array(uniq_p); rng_sp.shuffle(perm_p)
    p2f = {p: i % 5 for i, p in enumerate(perm_p)}
    folds = np.array([p2f[p] for p in pids_tr], np.int64)
    y_tr = np.array([L2I[m] for m in tr["model"]], np.int64)
    tri = np.flatnonzero(folds != fold)
    tei = np.flatnonzero(folds == fold)

    # Load clean_v4 pool
    pool = pd.read_parquet(POOL_V4, columns=["text", "model", "prompt_id"])
    pool = pool[pool["model"].isin(L2I)].reset_index(drop=True)
    pool["text"] = pool["text"].fillna("").astype(str)
    y_ext = np.array([L2I[m] for m in pool["model"]], np.int64)
    p_ext = pool["prompt_id"].fillna("").astype(str).values
    cls_cnt = np.bincount(y_ext, minlength=18).astype(np.float64)
    cls_bal = np.power(cls_cnt.mean() / np.maximum(cls_cnt, 1.0), 0.65)
    cls_prob = cls_bal[y_ext]; cls_prob /= cls_prob.sum()

    ext_by_p = defaultdict(list)
    for i, p in enumerate(p_ext):
        if p and p != "nan" and p != "None":
            ext_by_p[p].append(i)
    ext_by_p = {k: v for k, v in ext_by_p.items() if len(v) >= 2}
    tr_by_p = defaultdict(list)
    for i in tri: tr_by_p[pids_tr[i]].append(int(i))
    te_by_p = defaultdict(list)
    for i in tei: te_by_p[pids_tr[i]].append(int(i))
    print(f"Pool clean_v4={len(pool)}, paired_prompts={len(ext_by_p)}, host_tri={len(tri)} tei={len(tei)}", flush=True)

    vt = pd.read_parquet(VAULT_PATH)
    vt["text"] = vt["text"].fillna("").astype(str)
    vpids = sorted(vt["prompt_sha256"].astype(str).unique())[:60]
    vsub = vt[vt["prompt_sha256"].astype(str).isin(set(vpids))].reset_index(drop=True)
    y_vt = np.array([L2I[m] for m in vsub["model"]], np.int64)
    vt_by_p = defaultdict(list)
    for i, p in enumerate(vsub["prompt_sha256"].astype(str).values): vt_by_p[p].append(i)

    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    bos, eos, pad_id = int(tok.bos_token_id), int(tok.eos_token_id), int(tok.pad_token_id)
    max_x, max_p = 384, 256

    tok_tr = [tok.encode(t, truncation=True, max_length=max_x, add_special_tokens=False) for t in tr["text"].tolist()]
    tok_vt = [tok.encode(t, truncation=True, max_length=max_x, add_special_tokens=False) for t in vsub["text"].tolist()]
    sim_te = build_sim_partners([tr["text"].iloc[i] for i in tei], None, 0.22)
    sim_vt = build_sim_partners(vsub["text"].tolist(), None, 0.22)

    base = MuseGlimmerForConditionalGeneration.from_pretrained(model_id, dtype=torch.bfloat16, attn_implementation="sdpa", device_map="cuda")
    backbone = base.model.language_model
    if hasattr(base, "lm_head"): base.lm_head = None
    backbone.config.use_cache = False
    hdim = int(backbone.config.hidden_size)
    peft_cfg = LoraConfig(
        r=64, lora_alpha=128, lora_dropout=0.05, bias="none",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj", "gate_up_proj"],
    )
    model = get_peft_model(backbone, peft_cfg)
    model.enable_input_require_grads()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    heads = PairHead(hdim, 18, dropout=0.20).cuda()
    print(f"LoRA trainable: {sum(p.numel() for p in model.parameters() if p.requires_grad):,} hdim={hdim}", flush=True)

    opt = torch.optim.AdamW([
        {"params": [p for p in model.parameters() if p.requires_grad], "lr": lr, "weight_decay": 0.02},
        {"params": list(heads.parameters()), "lr": lr * 6.0, "weight_decay": 0.01},
    ])
    sched = get_cosine_schedule_with_warmup(opt, 200, max_steps)
    rng = np.random.default_rng(123 + fold)

    @torch.no_grad()
    def eval_set(tok_list, y_arr, p_map, idxs, mode="none", bs=16):
        model.eval(); heads.eval()
        items = []
        for li, gi in enumerate(idxs):
            pi = None
            if mode == "true":
                cands = [j for j in p_map[gi] if j != gi] if isinstance(p_map, dict) else []
                if cands: pi = tok_list[cands[li % len(cands)]][:max_p]
            elif mode == "sim":
                pj = p_map[li]
                if pj >= 0: pi = tok_list[idxs[pj]][:max_p]
            items.append(make_seq(bos, eos, pi, tok_list[gi]))
        order = np.argsort([len(it[0]) for it in items])
        logits_all = np.zeros((len(idxs), 18), np.float32)
        for st in range(0, len(order), bs):
            sub = order[st:st+bs]
            ids, attn, mm, ep = collate([items[i] for i in sub], pad_id)
            h = model(input_ids=ids, attention_mask=attn, use_cache=False).last_hidden_state
            logits_all[sub] = heads(h, mm, ep).float().cpu().numpy()
        lp = log_softmax(logits_all, 1)
        ba = balanced_accuracy_score(y_arr, lp.argmax(1))
        nll = log_loss(y_arr, np.exp(lp), labels=list(range(18)))
        return round(float(ba), 5), round(float(nll), 5)

    te_pmap = {int(i): [j for j in te_by_p[pids_tr[i]]] for i in tei}
    vt_pmap = {i: vt_by_p[vsub["prompt_sha256"].astype(str).iloc[i]] for i in range(len(vsub))}

    best_key = 999.0
    t0 = time.time(); running = []; n_host = 0; n_ext = 0
    bs_micro = 8; accum = 2  # 16 rows/step!

    for step in range(1, max_steps + 1):
        model.train(); heads.train(); opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(accum):
            batch_items = []; batch_y = []
            for _j in range(bs_micro):
                if rng.random() < 0.035:
                    i = int(tri[rng.integers(len(tri))])
                    cands = [j for j in tr_by_p[pids_tr[i]] if j != i]
                    pi = tok_tr[cands[int(rng.integers(len(cands)))]][:max_p] if (cands and rng.random() < 0.65) else None
                    batch_items.append(make_seq(bos, eos, pi, tok_tr[i]))
                    batch_y.append(y_tr[i]); n_host += 1
                else:
                    i = int(rng.choice(len(pool), p=cls_prob))
                    p = p_ext[i]
                    pi = None
                    if p in ext_by_p and rng.random() < 0.65:
                        cands = [j for j in ext_by_p[p] if j != i]
                        if cands:
                            ptxt = pool["text"].iloc[cands[int(rng.integers(len(cands)))]]
                            pi = tok.encode(ptxt, truncation=True, max_length=max_p, add_special_tokens=False)
                    xi = tok.encode(pool["text"].iloc[i], truncation=True, max_length=max_x, add_special_tokens=False)
                    batch_items.append(make_seq(bos, eos, pi, xi))
                    batch_y.append(y_ext[i]); n_ext += 1
            ids, attn, mm, ep = collate(batch_items, pad_id)
            yt = torch.tensor(batch_y, device="cuda", dtype=torch.long)
            h = model(input_ids=ids, attention_mask=attn, use_cache=False).last_hidden_state
            logits = heads(h, mm, ep)
            loss = fam_ce_loss(logits, yt, fam_w=0.30) / accum
            loss.backward()
            step_loss += float(loss.detach())
        torch.nn.utils.clip_grad_norm_(list(model.parameters()) + list(heads.parameters()), 1.0)
        opt.step(); sched.step(); running.append(step_loss)

        if step % 200 == 0:
            print(f"  [{tag} s{step}/{max_steps}] loss={np.mean(running[-100:]):.4f} host={n_host} ext={n_ext} ({100*n_host/max(1,n_host+n_ext):.2f}%) ({time.time()-t0:.0f}s)", flush=True)
        if step % 1000 == 0 or step == max_steps:
            tk1 = eval_set(tok_tr, y_tr[tei], te_pmap, tei, "none")
            tpt = eval_set(tok_tr, y_tr[tei], te_pmap, tei, "true")
            tps = eval_set(tok_tr, y_tr[tei], sim_te, tei, "sim")
            vk1 = eval_set(tok_vt, y_vt, vt_pmap, np.arange(len(vsub)), "none")
            vpt = eval_set(tok_vt, y_vt, vt_pmap, np.arange(len(vsub)), "true")
            vps = eval_set(tok_vt, y_vt, sim_vt, np.arange(len(vsub)), "sim")
            kn = round(0.5 * vpt[1] + 0.5 * tpt[1], 5)
            print(f"  [{tag} EVAL s{step}] TR_k1={tk1} TR_pt={tpt} TR_ps={tps} | VT_k1={vk1} VT_pt={vpt} VT_ps={vps} key_nll={kn}", flush=True)
            if kn < best_key:
                best_key = kn
                bd = out_dir / "best"; (bd / "adapter").mkdir(parents=True, exist_ok=True)
                model.save_pretrained(str(bd / "adapter"))
                save_file({k: v.cpu() for k, v in heads.state_dict().items()}, str(bd / "heads.safetensors"))
                (bd / "meta.json").write_text(json.dumps({
                    "tag": tag, "model_id": model_id, "step": step, "fold": fold,
                    "bos": bos, "eos": eos, "pad_id": pad_id, "max_x": max_x, "max_p": max_p,
                    "labels": LABELS, "key_nll": kn, "tk1": tk1, "tpt": tpt, "tps": tps, "vk1": vk1, "vpt": vpt, "vps": vps,
                }, indent=2))
                print(f"  [{tag}] NEW BEST SAVED (key_nll={kn:.5f})", flush=True)
    print(f"[{tag}] DONE!", flush=True)


if __name__ == "__main__":
    main()
