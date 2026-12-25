#!/usr/bin/env python3
"""Warm-started Family Specialist Bi-Cluster Trainer (Gemini 4-cls / GPT 5-cls / Claude 5-cls).

Warm-starts directly from a full 18-class One-Stage checkpoint (e.g. onestage_muse30b_8L_v31_f0/best/),
slices plain/centered heads to the K classes of the target family, preserves eos/mean norms + src_emb
+ LoRA adapter verbatim, and fine-tunes strictly on same-family rows from stage1_clean_v4.parquet
with 6% host exposure (A/B/C/D family clusters, k=1..4) so 100% of gradient goes into within-family
sibling discrimination (Gemini 3.7 vs 3.8 vs 3.6 vs 3.1-pro; GPT-5.6 luna/sol/terra/5.5/6-astra)!

Usage:
  python3 ntl_specialist_8L.py <tag> <family:gemini|gpt|claude> <warm_dir_name> <fold> [steps=3000] [lr=8e-6]
"""
import json, math, os, sys, time
from collections import defaultdict
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
from peft import PeftModel
from safetensors.torch import load_file, save_file
from sklearn.metrics import balanced_accuracy_score, log_loss
from transformers import AutoModel, AutoTokenizer, get_cosine_schedule_with_warmup
try:
    from transformers import MuseGlimmerForConditionalGeneration
except Exception:
    MuseGlimmerForConditionalGeneration = None

torch.backends.cuda.enable_cudnn_sdp(False)
torch.backends.cuda.enable_flash_sdp(False)
torch.backends.cuda.enable_mem_efficient_sdp(True)
torch.backends.cuda.enable_math_sdp(True)

_ORIG_SDPA = F.scaled_dot_product_attention
_CURRENT_MASK = None
def _bi_sdpa(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False, **kw):
    if _CURRENT_MASK is not None:
        return _ORIG_SDPA(q, k, v, attn_mask=_CURRENT_MASK.to(device=q.device), dropout_p=0.0, is_causal=False, **kw)
    return _ORIG_SDPA(q, k, v, attn_mask=attn_mask, dropout_p=dropout_p, is_causal=is_causal, **kw)
F.scaled_dot_product_attention = _bi_sdpa
torch.nn.functional.scaled_dot_product_attention = _bi_sdpa

OUT_ROOT = Path("/vol/ntl/onestage_v3")
POOL_V32 = Path("/vol/ntl/stage1_pools/stage1_clean_v4.parquet")
TEACHER_PATH = Path("/vol/ntl/candidates/teacher_oof_v1.npz")
VAULT_PATH = Path("/vol/ntl/stage1_pools/raw/validation_vault_2700.parquet")

FAM_LABELS = {
    "gemini": ["gemini-3.1-pro-preview", "gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash"],
    "gpt": ["gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-6-astra"],
    "claude": ["claude-fable-5", "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5", "claude-sonnet-5"],
    "cg": ["claude-fable-5", "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5", "claude-sonnet-5", "glm-5.3", "glm-5.3-flash"],
}

def safe_write(pth, data):
    pth = Path(pth)
    for i in range(6):
        try:
            pth.parent.mkdir(parents=True, exist_ok=True); pth.write_bytes(data); return
        except OSError:
            if i == 5: raise
            time.sleep(2 * (i + 1))

def build_cluster_seq(cfg, tok_lists):
    ids = list(cfg["hdr"]); spans = []
    for k, tl in enumerate(tok_lists):
        ids.extend(cfg["o_tags"][k % len(cfg["o_tags"])])
        s = len(ids); ids.extend(tl); e = len(ids)
        ids.extend(cfg["c_tag"]); eos_pos = len(ids); ids.append(cfg["eos_id"])
        spans.append((s, e, eos_pos))
    return ids, spans

class BiClusterSourceHeads(nn.Module):
    def __init__(self, n_layers, hdim, n_sources, n_cls, dropout=0.20):
        super().__init__()
        self.eos_norms = nn.ModuleList([nn.LayerNorm(hdim) for _ in range(n_layers)])
        self.mean_norms = nn.ModuleList([nn.LayerNorm(hdim) for _ in range(n_layers)])
        feat_dim = 2 * n_layers * hdim
        self.src_emb = nn.Embedding(n_sources, feat_dim)
        nn.init.zeros_(self.src_emb.weight)
        self.drop = nn.Dropout(dropout)
        self.plain = nn.Linear(feat_dim, n_cls)
        self.centered = nn.Linear(feat_dim, n_cls)
    def pool(self, cap, read_layers, spans, block_scale=0.25):
        el, ml = [], []
        for i, li in enumerate(read_layers):
            h = cap[li][0].float()
            el.append(self.eos_norms[i](torch.stack([h[x] for (_, _, x) in spans])))
            ml.append(self.mean_norms[i](torch.stack([h[s:t].mean(0) if t > s else h[x] for (s, t, x) in spans])))
        return torch.cat(el + ml, dim=-1) * block_scale
    def forward(self, Z, csz, src_ids_t, bessel=True):
        gp = self.plain(self.drop(Z + self.src_emb(src_ids_t)))
        zr, elig, off = [], [], 0
        for sz in csz:
            blk = Z[off:off+sz]; off += sz
            if sz >= 2:
                rel = (blk - blk.mean(0, keepdim=True)) * (math.sqrt(sz / (sz - 1.0)) if bessel else 1.0)
                zr.append(rel); elig.extend([True] * sz)
            else:
                zr.append(torch.zeros_like(blk)); elig.append(False)
        return gp, self.centered(self.drop(torch.cat(zr, dim=0))), torch.tensor(elig, device=Z.device, dtype=torch.bool)

def _layers_of(m):
    if hasattr(m, "layers"): return m.layers
    if hasattr(m, "model") and hasattr(m.model, "layers"): return m.model.layers
    if hasattr(m, "base_model"): return _layers_of(m.base_model.model if hasattr(m.base_model, "model") else m.base_model)
    raise AttributeError(type(m))
def _norm_of(m):
    if hasattr(m, "norm"): return m.norm
    if hasattr(m, "model") and hasattr(m.model, "norm"): return m.model.norm
    if hasattr(m, "base_model"): return _norm_of(m.base_model.model if hasattr(m.base_model, "model") else m.base_model)
    raise AttributeError(type(m))

def main():
    tag, fam, warm_name, fold_arg = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
    max_steps = int(sys.argv[5]) if len(sys.argv) > 5 else 3000
    lr = float(sys.argv[6]) if len(sys.argv) > 6 else 8e-6
    fam_labels = FAM_LABELS[fam]; K = len(fam_labels); fl2i = {l: i for i, l in enumerate(fam_labels)}
    warm_dir = OUT_ROOT / warm_name / "best"
    meta_w = json.loads((warm_dir / "meta.json").read_text())
    model_id = meta_w["model_id"]; cfg = meta_w["cfg"]; full_labels = meta_w["labels"]; src2i_w = meta_w["src2i"]
    fam_idx = [full_labels.index(l) for l in fam_labels]
    n_sources = len(src2i_w) + 2
    out_dir = OUT_ROOT / tag; out_dir.mkdir(parents=True, exist_ok=True)
    print(f"=== SPECIALIST {tag} fam={fam} (K={K}) warm={warm_name} fold={fold_arg} steps={max_steps} lr={lr} ===", flush=True)

    tr = pd.read_csv("/vol/ntl/data/train.csv", dtype={"id": str})
    tr["text"] = tr["text"].fillna("").astype(str)
    tz = np.load(TEACHER_PATH, allow_pickle=True)
    t_id2r = {str(x): i for i, x in enumerate(tz["ids"])}
    tr["fold"] = tz["folds"][[t_id2r[x] for x in tr["id"].astype(str)]].astype(np.int64)
    tr = tr[tr["model"].isin(fl2i)].reset_index(drop=True)
    y_tr = np.array([fl2i[m] for m in tr["model"]], np.int64)
    pids_tr = tr["prompt_id"].to_numpy()
    folds = tr["fold"].to_numpy()
    fi = int(fold_arg)
    tri = np.flatnonzero(folds != fi); tei = np.flatnonzero(folds == fi)

    vt = pd.read_parquet(VAULT_PATH)
    vt = vt[vt["model"].isin(fl2i)].reset_index(drop=True)
    vt["text"] = vt["text"].fillna("").astype(str)
    y_vt = np.array([fl2i[m] for m in vt["model"]], np.int64)
    pids_vt = vt["prompt_sha256"].astype(str).to_numpy() if "prompt_sha256" in vt.columns else vt["cluster"].astype(str).to_numpy()

    s1 = pd.read_parquet(POOL_V32)
    s1 = s1[s1["model"].isin(fl2i)].reset_index(drop=True)
    s1_texts = s1["text"].fillna("").astype(str).tolist()
    s1_y = np.array([fl2i[m] for m in s1["model"]], np.int64)
    s1_p = s1["prompt_id"].fillna("").astype(str).tolist()
    s1_w = np.clip(s1["w"].fillna(0.5).to_numpy(np.float64), 0.1, 20.0)
    s1_src = np.array([src2i_w.get(str(s), 0) for s in s1["source_tag"]], np.int64); print(f"  src mapped to <unknown>: {int((s1_src==0).sum())}/{len(s1_src)}", flush=True)

    cls_cnt = np.bincount(s1_y, minlength=K).astype(np.float64)
    cls_bal = np.power(cls_cnt.mean() / np.maximum(cls_cnt, 1.0), 0.85)
    sw = np.sqrt(s1_w) * cls_bal[s1_y]
    pmap = defaultdict(list)
    for i, p in enumerate(s1_p): pmap[p].append(i)
    ext_panels = list(pmap.values())
    ext_pw = np.array([float(sw[m].mean()) * (1.5 if len(m) >= 2 else 1.0) for m in ext_panels], np.float64)
    ext_p = ext_pw / ext_pw.sum()
    print(f"Family pool: {len(s1)} rows, {len(ext_panels)} panels (paired={sum(len(m)>=2 for m in ext_panels)}), cls_cnt={cls_cnt.astype(int).tolist()}, host tri={len(tri)} tei={len(tei)} vt={len(vt)}", flush=True)

    # Host prompt clusters
    hmap = defaultdict(list)
    for i in tri: hmap[str(pids_tr[i])].append(int(i))
    host_panels = list(hmap.values())

    tok = AutoTokenizer.from_pretrained(model_id)
    if "Muse" in model_id and MuseGlimmerForConditionalGeneration is not None:
        fm = MuseGlimmerForConditionalGeneration.from_pretrained(model_id, torch_dtype=torch.bfloat16, device_map={"": 0})
        backbone = fm.model.language_model; del fm; torch.cuda.empty_cache()
    else:
        backbone = AutoModel.from_pretrained(model_id, torch_dtype=torch.bfloat16, device_map={"": 0})
    backbone.config.use_cache = False
    hdim = getattr(backbone.config, "hidden_size", None) or getattr(backbone.config.text_config, "hidden_size")

    model = PeftModel.from_pretrained(backbone, str(warm_dir / "adapter"), is_trainable=True)
    heads = BiClusterSourceHeads(len(cfg["layers"]), hdim, n_sources, K, dropout=0.20).cuda()
    old_h = load_file(str(warm_dir / "heads.safetensors"), device="cuda")
    # Copy norms + src_emb verbatim, slice plain/centered to K family classes!
    new_sd = heads.state_dict()
    for k, v in old_h.items():
        if k in ("plain.weight", "centered.weight"):
            new_sd[k] = v[fam_idx]
        elif k in ("plain.bias", "centered.bias"):
            new_sd[k] = v[fam_idx]
        elif k in new_sd and new_sd[k].shape == v.shape:
            new_sd[k] = v
    heads.load_state_dict(new_sd, strict=True)
    read_layers = cfg["layers"]; max_pass_len = int(cfg["max_pass_len"])
    if os.environ.get("GRAD_CKPT", "0") == "1":
        model.enable_input_require_grads()
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    tok_tr = [tok.encode(t, truncation=True, max_length=max_pass_len, add_special_tokens=False) for t in tr["text"].tolist()]
    tok_vt = [tok.encode(t, truncation=True, max_length=max_pass_len, add_special_tokens=False) for t in vt["text"].tolist()]

    cap = {}; l_list = _layers_of(model); norm_m = _norm_of(model)
    for li in read_layers[:-1]:
        def mh(k): return lambda m, i, o: cap.__setitem__(k, o[0] if isinstance(o, (tuple, list)) else o)
        l_list[li - 1].register_forward_hook(mh(li))
    (norm_m if read_layers[-1] == len(l_list) else l_list[read_layers[-1] - 1]).register_forward_hook(lambda m, i, o: cap.__setitem__(read_layers[-1], o[0] if isinstance(o, (tuple, list)) else o))

    @torch.no_grad()
    def eval_grp(idxs, groups, toks_all, y_all, src_tok_id=1):
        global _CURRENT_MASK
        model.eval(); heads.eval()
        by_g = defaultdict(list)
        for i in idxs: by_g[str(groups[i])].append(int(i))
        clusters = [mem[j:j+4] for mem in by_g.values() for j in range(0, len(mem), 4)]
        packs, cur, cur_t = [], [], 0
        for cl in clusters:
            est = 25 + sum(len(toks_all[i]) + 10 for i in cl)
            if cur and cur_t + est > 4096: packs.append(cur); cur, cur_t = [], 0
            cur.append(cl); cur_t += est
        if cur: packs.append(cur)
        logits = np.zeros((len(y_all), K), np.float32); filled = np.zeros(len(y_all), bool)
        for pk in packs:
            ids, pos, spans, bounds, csz, sid_e, flat = [], [], [], [], [], [], []
            for cl in pk:
                ci, cs = build_cluster_seq(cfg, [toks_all[i] for i in cl])
                off = len(ids); bounds.append((off, off + len(ci)))
                spans += [(s + off, e + off, x + off) for (s, e, x) in cs]
                ids += ci; pos += list(range(len(ci))); csz.append(len(cl))
                sid_e.extend([src_tok_id] * len(cl)); flat.extend(cl)
            L = len(ids); m = torch.zeros(L, L, dtype=torch.bool)
            for a, b in bounds: m[a:b, a:b] = True
            _CURRENT_MASK = m[None, None]; cap.clear()
            model(input_ids=torch.tensor([ids], device="cuda", dtype=torch.long),
                  position_ids=torch.tensor([pos], device="cuda", dtype=torch.long), use_cache=False)
            Z = heads.pool(cap, read_layers, spans, block_scale=cfg["block_scale"])
            gp, gc_l, elig = heads(Z, csz, torch.tensor(sid_e, device="cuda", dtype=torch.long), bessel=True)
            z = (gp + torch.where(elig[:, None], gc_l, torch.zeros_like(gc_l))).float().cpu().numpy()
            for r_i, gi in enumerate(flat): logits[gi] = z[r_i]; filled[gi] = True
        sub_l = logits[idxs]; sub_y = y_all[idxs]
        lp = sub_l - sub_l.max(1, keepdims=True); lp = lp - np.log(np.exp(lp).sum(1, keepdims=True))
        ba = balanced_accuracy_score(sub_y, lp.argmax(1))
        nll = log_loss(sub_y, np.exp(lp), labels=list(range(K)))
        return round(float(ba), 5), round(float(nll), 5)

    g_tr_k1 = np.arange(len(tr)); g_tr_k4 = pids_tr
    g_vt_k1 = np.arange(len(vt)); g_vt_k4 = pids_vt

    def run_eval(step):
        tk1 = eval_grp(tei, g_tr_k1, tok_tr, y_tr, 1)
        tk4 = eval_grp(tei, g_tr_k4, tok_tr, y_tr, 1)
        vk1 = eval_grp(np.arange(len(vt)), g_vt_k1, tok_vt, y_vt, 1)
        vk4 = eval_grp(np.arange(len(vt)), g_vt_k4, tok_vt, y_vt, 0)
        print(f"  [{tag} EVAL s{step}] TR_k1=({tk1[0]},{tk1[1]}) TR_k4=({tk4[0]},{tk4[1]}) | VT_k1=({vk1[0]},{vk1[1]}) VT_k4<u>=({vk4[0]},{vk4[1]})", flush=True)
        return 0.5 * (tk4[1] + vk4[1]), tk1, tk4, vk1, vk4

    best_score, *_ = run_eval(0)
    opt = torch.optim.AdamW([
        {"params": [p for p in model.parameters() if p.requires_grad], "lr": lr, "weight_decay": 0.02},
        {"params": list(heads.parameters()), "lr": lr * 4.0, "weight_decay": 0.01},
    ])
    sched = get_cosine_schedule_with_warmup(opt, 100, max_steps)
    rng = np.random.default_rng(42 + fi)
    lsum = 0.0; host_seen = ext_seen = 0; t0 = time.time()

    for step in range(1, max_steps + 1):
        model.train(); heads.train()
        use_host = (rng.random() < 0.06)
        drop_src = (rng.random() < 0.20)
        cl_list, local_toks, yy, sids, cur_t = [], [], [], [], 0
        if use_host:
            while cur_t < 3000:
                mem = host_panels[int(rng.integers(len(host_panels)))]
                k = min(len(mem), int(rng.choice([1, 2, 3, 4], p=[0.40, 0.20, 0.20, 0.20])))
                cl = [int(x) for x in rng.choice(mem, size=k, replace=False)]
                tls = [tok_tr[i] for i in cl]
                est = 25 + sum(len(x) + 10 for x in tls)
                if cl_list and cur_t + est > 3400: break
                cl_list.append(list(range(len(local_toks), len(local_toks) + len(cl))))
                local_toks.extend(tls); yy.extend(y_tr[cl].tolist())
                sids.append(0 if drop_src else 1); cur_t += est; host_seen += len(cl)
        else:
            while cur_t < 3000:
                mem = ext_panels[int(rng.choice(len(ext_panels), p=ext_p))]
                k = min(len(mem), int(rng.choice([1, 2, 3, 4], p=[0.40, 0.20, 0.20, 0.20])))
                cl = [int(x) for x in rng.choice(mem, size=k, replace=False)]
                tls = [tok.encode(s1_texts[i], truncation=True, max_length=max_pass_len, add_special_tokens=False) for i in cl]
                est = 25 + sum(len(x) + 10 for x in tls)
                if cl_list and cur_t + est > 3400: break
                cl_list.append(list(range(len(local_toks), len(local_toks) + len(cl))))
                local_toks.extend(tls); yy.extend(s1_y[cl].tolist())
                sids.append(0 if drop_src else int(s1_src[cl[0]])); cur_t += est; ext_seen += len(cl)

        opt.zero_grad(set_to_none=True)
        global _CURRENT_MASK
        ids, pos, spans, bounds, csz, sid_e = [], [], [], [], [], []
        for cl, sd in zip(cl_list, sids):
            ci, cs = build_cluster_seq(cfg, [local_toks[i] for i in cl])
            off = len(ids); bounds.append((off, off + len(ci)))
            spans += [(s + off, e + off, x + off) for (s, e, x) in cs]
            ids += ci; pos += list(range(len(ci))); csz.append(len(cl)); sid_e.extend([sd] * len(cl))
        L = len(ids); m = torch.zeros(L, L, dtype=torch.bool)
        for a, b in bounds: m[a:b, a:b] = True
        _CURRENT_MASK = m[None, None]; cap.clear()
        model(input_ids=torch.tensor([ids], device="cuda", dtype=torch.long),
              position_ids=torch.tensor([pos], device="cuda", dtype=torch.long), use_cache=False)
        Z = heads.pool(cap, read_layers, spans, block_scale=cfg["block_scale"])
        gp, gc_l, elig = heads(Z, csz, torch.tensor(sid_e, device="cuda", dtype=torch.long))
        yt = torch.tensor(yy, device="cuda", dtype=torch.long)
        loss = F.cross_entropy(gp, yt, label_smoothing=0.03)
        if elig.any():
            loss = 0.50 * loss + 0.50 * F.cross_entropy(gc_l[elig], yt[elig], label_smoothing=0.03)
        if not torch.isfinite(loss): opt.zero_grad(set_to_none=True); continue
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(model.parameters()) + list(heads.parameters()), 1.0)
        opt.step(); sched.step(); lsum += float(loss.item())

        if step % 200 == 0:
            print(f"  [{tag} s{step}/{max_steps}] loss={lsum/200:.4f} host={host_seen} ext={ext_seen} ({100*host_seen/max(1,host_seen+ext_seen):.2f}%) ({time.time()-t0:.0f}s)", flush=True)
            lsum = 0.0
        if step % 750 == 0 or step == max_steps:
            key_nll, tk1, tk4, vk1, vk4 = run_eval(step)
            if key_nll < best_score:
                best_score = key_nll
                tmp_ad = Path(f"/tmp/{tag}_best_ad")
                model.save_pretrained(str(tmp_ad))
                for fn in os.listdir(tmp_ad):
                    safe_write(out_dir / "best/adapter" / fn, (tmp_ad / fn).read_bytes())
                save_file({k: v.detach().cpu().contiguous() for k, v in heads.state_dict().items()}, f"/tmp/{tag}_heads.safetensors")
                safe_write(out_dir / "best/heads.safetensors", Path(f"/tmp/{tag}_heads.safetensors").read_bytes())
                safe_write(out_dir / "best/meta.json", json.dumps({"tag": tag, "family": fam, "model_id": model_id, "step": step, "fold": fold_arg, "cfg": cfg, "labels": fam_labels, "src2i": src2i_w, "key_nll": round(key_nll, 5), "tk1": tk1, "tk4": tk4, "vk1": vk1, "vk4": vk4}, indent=2).encode())
                print(f"  [{tag}] NEW BEST SAVED (key_nll={best_score:.5f})", flush=True)
    print(f"[{tag}] DONE!", flush=True)

if __name__ == "__main__":
    main()
