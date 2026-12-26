# Kaggle Name That LLM: Field Notes, Experiments, and Postmortem

This repo holds the scripts, aggregate metrics, data audits, and engineering notes from my run on Kaggle's [Name That LLM](https://www.kaggle.com/competitions/name-that-llm) competition (plus short notes on two side competitions I ran during the same sprint: GVQCC and Squares in Squares).

I decided to stop competing on December 25, 2026 and dismantle the GPU fleet and large model weights. The compute and time cost stopped making sense relative to the gap left to first place. Rather than letting the benchmarks, bugs, and failed ideas sit privately on a cloud volume, I am publishing everything here so anyone else working on LLM authorship attribution can skip the traps I fell into.

## Final Status (December 26, 2026)

- Competition leaderboard #1 when wrapping up (`Xiaoh`): `0.862` (`#2 Cong Lu: 0.853`).
- Best confirmed public score from my account: **`0.769`** (`ntl-hc9-os-m24-soup5 v1`, submission `60406677`).
- Best internal 5-fold prompt-grouped CV (`train.csv`, 2,699 rows, 150 prompts): `0.81656` balanced accuracy / `0.50280` NLL (`teacher_oof_v1` + `muse_r64` + `m24_r64` + three clean_v4 specialists).
- Final two submissions checked after wind-down:
  - `60441323` (`ntl-hc12-fast v2`, submitted `2026-12-25 10:30 UTC`): **`0.750`** (`-0.019` vs `0.769`).
  - `60454884` (`ntl-hc13-r64-q14pair v3`, submitted `2026-12-25 17:05 UTC` after passing all 2xT4 smoke checks): `COMPLETE` with blank score (9-hour notebook timeout on the hidden rerun).

Neither final submission beat `0.769`. See `EXPERIMENTS.md` and `INFRA_AND_POSTMORTEMS.md` for the honest breakdown of why `hc12-fast` regressed and why `hc13` still timed out despite `--bicl_latest_start_h 5.3`.

## What is NOT in this repo

- No raw competition text (`train.csv`, `test.csv`, or scraped/external passage pools).
- No model weights, LoRA safetensors, or `.npz` prediction dumps.
- No API keys, tokens, credentials, or private cloud URLs.

Everything in `metrics/` is aggregate numeric JSON or CSV stats computed per source, fold, or experiment. Everything in `scripts/` is the training, auditing, blending, and packaging code used during the sprint.

## Short version of what actually mattered

1. **Data provenance beats model size on sibling pairs.** The hardest part of the task is separating close sibling releases (Gemini 3.7 vs 3.8 Flash, GPT-5.6 Luna/Sol/Terra, Claude Opus 4.8 vs Fable 5). Public external corpora had serious hidden leaks and typography traps. A BGE-large embedding audit dropped `21,190` near-duplicate prompt leaks from our pool, and typography checks caught poisoned routes like `openrouter_verified_repair` `qwen3.8-max` (`0.352` em dash rate and `0.000` curly quotes vs `0.033` and `0.293` in `train.csv`).
2. **One-stage training with explicit group-size mixing fixed catastrophic forgetting.** Two-stage training (pretrain on 485k external rows, then finetune on 2,699 host rows) lost `11.8` pp on untouched vault prompts in our Mistral-Nemo-12B test. Switching to one-stage mixing (4x host exposure per external epoch, 50% singletons / 16.7% pairs / 16.7% triples / 16.7% quartets, learned `<source>` token) gave a clean lift on both `train.csv` and untouched vault data.
3. **Exact zero-SVD LoRA concatenation soups work great.** Averaging N LoRA folds via concatenation `(1/N) * sum(s_k * B_k @ A_k) = B_cat @ A_cat` with `scale=1.0` and baking `src_emb[id]` into `plain.bias` removes all SVD approximation error and runs as one forward pass. On Kaggle 2xT4, a rank-320 Muse-30B soup actually ran at `355 tok/s` (faster than rank-160's `347 tok/s` because the forward is mostly memory/quantization bound).
4. **Rank-64, 8-layer readout, and a small family-loss term helped both major backbones.** Going from r=32/4L/8k to r=64/8L/fam03/12k lifted our standalone 3-backbone soup from `0.71800 / 0.76443` to `0.73320 / 0.74264` (+1.52 pp) on train k4 and from `0.64167 / 0.95825` to `0.66111 / 0.94648` (+1.94 pp) on untouched vault k4.
5. **Do not let Claude+GLM specialists overwrite GLM likelihoods.** Slicing our `claude+glm` 7-way specialist down to Claude-5 only (`apply_cols=[0,1,2,3,4]`) improved nested stack NLL from `0.50609` to `0.50280`, whereas applying all 7 columns made NLL worse (`0.50617`).
6. **Do not use Sinkhorn / Saerens EM balancing.** The competition hosts note that test class proportions are skewed and differ between public and private splits. In our skew simulations, Sinkhorn hurt balanced accuracy under every tested Dirichlet skew (`-0.096` to `-0.385` pp).
7. **The 9-hour Kaggle notebook timeout cost us four submissions in a row.** Four runs (`hc10`, `hc10b`, `hc11`, `hc12`) finished as `COMPLETE` with blank scores because the downstream Bi-Cluster budget guard (`7.2h`) plus extra slow readers pushed wall time past 9 hours. Always keep a hard start cutoff around `5.3h` to `5.6h` and smoke-test every single code path (we also caught a subtle bug in `hc13` where `apply_cols` was patched into `bicl_mix` instead of `bicl_family`).

## Repo layout

- `EXPERIMENTS.md`: full NTL submission history, One-Stage 5-fold benchmarks, specialists, `q14_pair` vault checks, GLM-5.3-Flash probe, ExpTilt diagnostic, WiSE-FT sweeps, stopped runs, and dead ends.
- `DATA_AND_AUDITS.md`: `clean_v2 -> v3 -> v4` filtering, dense leak audit, typography poisoning, matcher false-link calibration at 4,000 rows, and public reader cross-checks.
- `INFRA_AND_POSTMORTEMS.md`: zero-SVD soup math, 2xT4 optimization, flat zero-zip Kaggle dataset uploads, 9-hour timeout postmortem, spot GPU recovery notes, and NFS gotchas.
- `OTHER_COMPETITIONS.md`: concise results and submission history for `google-verifiable-quantum-circuit-compilation` and `squares-in-squares`.
- `metrics/`: aggregate JSON summaries and CSV audits copied directly from our evaluation runs.
- `scripts/`: training, evaluation, auditing, quantization, soup-building, and notebook-generation Python scripts.

## License

MIT for my original notes and scripts (see `LICENSE`). Individual pretrained models and external public Kaggle datasets retain their own licenses.
