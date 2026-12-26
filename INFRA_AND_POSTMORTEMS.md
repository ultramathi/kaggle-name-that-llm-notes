# Infrastructure, Optimizations, and Postmortems

Practical engineering lessons from training on spot B300/H200 GPUs and deploying inside Kaggle's offline 2xT4 (32 GB VRAM, Turing SM 7.5, 9-hour limit) rerun environment.

## 1. Exact Zero-SVD LoRA Concatenation Soups

When serving 5-fold LoRA checkpoints on 2xT4, running 5 separate forwards wastes 5x compute, and naive merge-and-requantize onto NF4 adds error roughly twice the size of the adapter itself.

Instead, `scripts/build_onestage_bicl_soup.py` builds an exact linear soup with zero SVD loss:

```text
(1/N) * sum_k (alpha_k / r_k) * (B_k @ A_k)  ==  B_cat @ A_cat   (with scale = 1.0)
A_cat = concat([A_1, ..., A_N], dim=0)             shape: (sum r_k, d_in)
B_cat = concat([w_k * s_k * B_k], dim=1)           shape: (d_out, sum r_k)
```

We also fold the learned `<source>` embedding vector directly into `plain.bias`:

```text
Wp @ (Z + e_src) + bp  ==  Wp @ Z + (bp + Wp @ e_src)
```

So `bicl_reader.py` loads our 5-fold One-Stage soup bit-exact with no architecture changes.
- Rank-160 (5 x r32) Muse-30B soup: `~1.9 GB` FP16 adapter, ran at `347 tok/s` on 2xT4.
- Rank-320 (5 x r64) Muse-30B soup: `4.192 GB` FP16 adapter (`416` linears, `16.2 MB` heads), ran at **`355 tok/s`** on 2xT4 (`packs halved 0`, 2 threads, 26/26 layer split).
- Rank-320 (5 x r64) M24 soup: `3.696 GB` FP16 adapter (`280` linears, `12.5 MB` heads).

## 2. Kaggle 2xT4 Speedups

- **FP16 SM<8 patch for Mistral-24B**: Turing T4 has no native BF16 tensor cores, and PyTorch can report emulated BF16 as supported. Explicitly forcing FP16 compute dtype sped up `v24` Mistral-24B **7.4x** (`41 -> 302 tok/s`) on T4.
- **8-thread recursive `_precopy_tree`**: Kaggle's mounted dataset storage can bottleneck on small random reads (`20` to `264 MB/s` depending on session). Pre-copying model trees into `/kaggle/temp` with 8 threads cut load time from `3,440s` to `417s`.
- **Flat zero-zip Kaggle dataset uploads**: uploading a nested checkpoint bundle forced slow zipping and `/tmp` staging on our cloud box. Flattening filenames into one folder (`ultramathi/ntl-onestage-r64-bundle-v1`, `20.5 GB`) streamed straight from volume storage at `85` to `140 MB/s` and unflattened via symlinks inside the Kaggle notebook in `0.01s`.
- **Equal-layer split (26/26) for Muse-30B on 2xT4**: splitting by byte count gives roughly `21/31` because of the `~2.5 GiB` FP16 embedding, starving GPU 0 and slowing pipelined execution.
- **Check `down_proj` and `o_proj` and `post_norm_eps`**: Muse's `post_norm_eps` is `1e-8`, which underflows to zero in FP16. Keep norms in FP32 and watch for `inf` in `down_proj` / `o_proj`. Also remember every 4th layer has no RoPE, so packed multi-passage batches require a block-diagonal attention mask.

## 3. 9-Hour Notebook Timeout Postmortem

Four consecutive submissions (`hc10`, `hc10b`, `hc11`, `hc12`) finished with status `COMPLETE` and a **blank score** because Kaggle's hidden 9-hour wall-clock limit killed them before writing `submission.parquet`.

Root cause:
- `--bicl_latest_start_h 7.2` let new Bi-Cluster readers start far too late.
- `--native_share 0.40` kept slow native passes active.
- Adding extra large readers (`bicl_gemma4`, `bicl_mistral`, and `os_nemo12b_soup5`) pushed worst-case runtime past 9 hours once slow disk mounting or long test batches hit.

Fix applied in `hc12-fast v2` (`60441323`) and `hc13 v3` (`60454884`):
- Set `--native_share 0.0` and `--sinkhorn 0.0`.
- Drop redundant readers (`bicl_mistral`, `bicl_gemma4`, and later `os_nemo12b_soup5`).
- Lower `--bicl_latest_start_h` to `5.6` (`hc12-fast`) and `5.3` (`hc13`).

**Final outcome (December 26, 2026):**
- `hc12-fast v2` (`60441323`) **completed inside the 9-hour limit** (around 8h wall time including queue) and scored **`0.750`**, down `-0.019` from `hc9` (`0.769`). Dropping `bicl_mistral`/`bicl_gemma4` and `native_share=0.0` while placing `w=0.80` of the Bi-Cluster blend on one 12k One-Stage soup (`os_muse30b_8l_soup5_12k`) plus `twin=1.0` on two specialists concentrated too much domain-shift risk onto our own Muse-30B checkpoint, echoing the earlier `hc4` (`0.758`) regression when two pure-S2 Q14 folds overrode the base stack. Keeping strong public anchors blended conservatively (`hc9` only added `os_m24_soup5` at `w=0.28`) consistently beat aggressive replacement on the public leaderboard, even when internal CV moved strongly up.
- `hc13 v3` (`60454884`) **still timed out at 9 hours** (status `COMPLETE`, blank score) despite passing every 2xT4 smoke check and lowering `--bicl_latest_start_h` to `5.3`. On the hidden rerun, checking elapsed time only before launching each reader is not enough when multiple 30B+ adapter loads plus `pair_reader_worker.py` (5 sequential LoRA merges) run back to back under variable Kaggle disk I/O (`20` to `264 MB/s`). A real wall-clock budget needs a strict per-reader timeout (`subprocess.run(..., timeout=...)`) and graceful skip back to the already-finished base predictions.

## 4. Two Bugs Caught During `hc13` Build and Smoke Test

Both happened in `scripts/build_ntl_hc13.py` and are worth recording:
1. **`NameError: name '_pl' is not defined` (v1 smoke)**: a naive string `.replace('_r["plain"].argmax(1)', '_pl.argmax(1)')` replaced the assertion inside the full-18 loop instead of only the family-specialist branch where `_pl` was sliced for `apply_cols`. Caught immediately by the 2xT4 smoke test in ~5 minutes. Fixed in `v2`.
2. **`apply_cols` patched into `bicl_mix` instead of `bicl_family` (v2 audit)**: `old_bf` appeared in both `bicl_mix` and `bicl_family`. Patching `s22.replace(old_bf, new_bf, 1)` silently hit `bicl_mix` instead of `bicl_family`, which would have caused a `(N, 5)` vs `(N, 7)` broadcast crash on `spec_cg_8l_v4_claude5` during the real 4,000-row run. Caught by manually auditing the generated cell and fixed in `v3` by partitioning on `"def bicl_family(P):"` first, with explicit assertions checking `"apply_cols" not in bicl_mix` and `"apply_cols" in bicl_family`.

## 5. Spot GPU Operations and NFS Quirks

- We ran up to 13 concurrent Daytona spot GPU VMs (B300/H200 across NTL, GVQCC, and Squares) backed by a persistent shared volume and an auto-respawn watchdog. Frequent checkpointing (every ~200 steps for 12k runs) meant spot preemptions lost minutes rather than hours.
- **Volume/NFS quirks encountered**:
  - `pyarrow` direct write and `kaggle --unzip` can throw `PermissionError: [Errno 1]` on certain NFS mounts. Workaround: write to `/tmp` first, then `shutil.copyfile`.
  - `py_compile` can fail with `Errno 38` on atomic `.pyc` rename. Workaround: syntax-check with `ast.parse`.
- **Clean wind-down**: when stopping the sprint on December 25, 2026, all 13 `kc-spot-*` VMs and background watchdogs/crons were terminated first, all aggregate metrics and scripts were archived here and on the shared volume, and only then were the `~505 GB` of NTL weight directories removed.
