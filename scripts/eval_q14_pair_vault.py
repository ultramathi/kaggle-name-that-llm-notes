#!/usr/bin/env python3
import gc, json, os, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from safetensors.torch import load_file
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import balanced_accuracy_score, log_loss
from sklearn.metrics.pairwise import cosine_similarity
from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer

LABELS = [
    "claude-fable-5", "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5", "claude-sonnet-5",
    "gemini-3.1-pro-preview", "gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash", "glm-5.3",
    "glm-5.3-flash", "gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-6-astra",
    "kimi-k3", "qwen3.8-max",
]
L2I = {l: i for i, l in enumerate(LABELS)}
BASE = "Qwen/Qwen3-14B-Base"
AD_ROOT = Path("/vol/ntl/external_models/q14_pair")
VAULT = Path("/vol/ntl/stage1_pools/raw/validation_vault_2700.parquet")
OUT = Path("/vol/ntl/reports/onestage_5fold/q14_pair_vault2700.npz")


def load_merged(attn_impl="sdpa"):
    cfg = AutoConfig.from_pretrained(BASE)
    cfg.num_hidden_layers = 28
    cfg.num_labels = 18
    model = AutoModelForSequenceClassification.from_pretrained(
        BASE, config=cfg, torch_dtype=torch.bfloat16,
        device_map={"": 0}, low_cpu_mem_usage=True, attn_implementation=attn_impl,
    ).eval()
    folds = [0, 1, 2, 3, 4]
    nf = float(len(folds))
    score_w = None
    for k in folds:
        sd = load_file(str(AD_ROOT / f"fold{k}/adapter_model.safetensors"), device="cuda:0")
        hw = sd["base_model.model.score.weight"].float()
        score_w = hw / nf if score_w is None else score_w + hw / nf
        del sd
    model.score.weight.data.copy_(score_w.to(model.score.weight.dtype))
    for k in folds:
        sd = load_file(str(AD_ROOT / f"fold{k}/adapter_model.safetensors"), device="cuda:0")
        acfg = json.loads((AD_ROOT / f"fold{k}/adapter_config.json").read_text())
        sc = float(acfg["lora_alpha"]) / float(acfg["r"]) / nf
        for key, A in sd.items():
            if ".lora_A." not in key:
                continue
            sub = key.removeprefix("base_model.model.").split(".lora_A")[0]
            mod = model.get_submodule(sub)
            B = sd[key.replace("lora_A", "lora_B")].float()
            delta = (B @ A.float()) * sc
            mod.weight.data.add_(delta.to(mod.weight.dtype))
        del sd
    torch.cuda.empty_cache()
    return model


@torch.no_grad()
def score_texts(model, tok, texts, partners, bs=16):
    sep = tok.convert_tokens_to_ids("<|im_start|>")
    pad_id = tok.pad_token_id
    t_ids = [tok(t, truncation=True, max_length=512, add_special_tokens=False)["input_ids"] for t in texts]
    seqs = []
    for i, p in enumerate(partners):
        if p:
            p_ids = tok(p, truncation=True, max_length=256, add_special_tokens=False)["input_ids"]
            seqs.append(p_ids + [sep] + t_ids[i])
        else:
            seqs.append(t_ids[i])
    order = np.argsort([len(s) for s in seqs])
    probs = np.zeros((len(seqs), 18), np.float32)
    for st in range(0, len(order), bs):
        idx = order[st:st+bs]
        L = max(len(seqs[i]) for i in idx)
        ids = torch.full((len(idx), L), pad_id, dtype=torch.long)
        attn = torch.zeros((len(idx), L), dtype=torch.long)
        for j, i in enumerate(idx):
            s = seqs[i]
            ids[j, :len(s)] = torch.tensor(s, dtype=torch.long)
            attn[j, :len(s)] = 1
        ids, attn = ids.cuda(), attn.cuda()
        sm = (ids == sep)
        after = (sm.cumsum(1) > 0) & (~sm)
        k = (torch.where(sm.any(1, keepdim=True), after, torch.ones_like(after)) & attn.bool()).unsqueeze(-1).float()
        h = model.model(input_ids=ids, attention_mask=attn).last_hidden_state.float()
        pooled = ((h * k).sum(1) / k.sum(1).clamp(min=1)).to(model.score.weight.dtype)
        logits = model.score(pooled).float()
        probs[idx] = torch.softmax(logits, -1).cpu().numpy()
    return probs


def build_true_partners(df):
    rng = np.random.default_rng(42)
    by_p = {}
    pids = df["prompt_sha256"].astype(str).values
    for i, p in enumerate(pids):
        by_p.setdefault(p, []).append(i)
    texts = df["text"].fillna("").astype(str).tolist()
    out = [""] * len(df)
    for i, p in enumerate(pids):
        cand = [j for j in by_p[p] if j != i]
        if cand:
            out[i] = texts[cand[int(rng.integers(len(cand)))]]
    return out


def build_sim_partners(df, thr=0.22):
    texts = df["text"].fillna("").astype(str).tolist()
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=60000, sublinear_tf=True)
    X = vec.fit_transform(texts)
    S = cosine_similarity(X)
    np.fill_diagonal(S, -1.0)
    out = [""] * len(df)
    matched = 0
    for i in range(len(df)):
        j = int(S[i].argmax())
        if S[i, j] >= thr:
            out[i] = texts[j]
            matched += 1
    print(f"sim_partners matched={matched}/{len(df)} (thr={thr})", flush=True)
    return out


def main():
    t0 = time.time()
    df = pd.read_parquet(VAULT)
    if "model" in df.columns and "label" not in df.columns:
        df["label"] = df["model"]
    print("vault cols:", list(df.columns), "rows:", len(df), flush=True)
    y = np.array([L2I[l] for l in df["label"].values], dtype=np.int64)
    texts = df["text"].fillna("").astype(str).tolist()
    pids = df["prompt_sha256"].astype(str).values
    vpids = set(sorted(np.unique(pids))[:60])
    sub_mask = np.array([p in vpids for p in pids], dtype=bool)
    tok = AutoTokenizer.from_pretrained(BASE)
    tok.padding_side = "right"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = load_merged("sdpa")
    print(f"Loaded merged 5-fold q14_pair in {time.time()-t0:.1f}s", flush=True)

    p_none = score_texts(model, tok, texts, [""] * len(texts), bs=24)
    p_true = score_texts(model, tok, texts, build_true_partners(df), bs=16)
    p_sim = score_texts(model, tok, texts, build_sim_partners(df, 0.22), bs=16)

    for nm, P in (("no_partner", p_none), ("true_partner", p_true), ("sim_partner_022", p_sim)):
        ba = balanced_accuracy_score(y, P.argmax(1))
        nll = log_loss(y, np.clip(P, 1e-12, 1.0), labels=list(range(18)))
        ba_s = balanced_accuracy_score(y[sub_mask], P[sub_mask].argmax(1))
        nll_s = log_loss(y[sub_mask], np.clip(P[sub_mask], 1e-12, 1.0), labels=list(range(18)))
        print(f"VAULT_2700 [{nm:16s}]: BA={ba:.5f} NLL={nll:.5f} | SUB1080: BA={ba_s:.5f} NLL={nll_s:.5f}", flush=True)

    tmp_out = Path("/tmp/q14_pair_vault2700.npz")
    np.savez_compressed(
        tmp_out, y=y, labels=np.array(LABELS),
        p_none=p_none, p_true=p_true, p_sim=p_sim,
        prompt_sha256=pids, sub_mask=sub_mask,
    )
    import shutil
    shutil.copyfile(tmp_out, OUT)
    print(f"SAVED {OUT} in {time.time()-t0:.1f}s total", flush=True)


if __name__ == "__main__":
    main()
