# Experiments and Results (Name That LLM)

All internal CV numbers below use strict 5-fold prompt-grouped splits on `train.csv` (2,699 rows, 150 prompts, 18 frontier models). Balanced accuracy (BA) and negative log-likelihood (NLL) are reported together. Where noted, `VT` refers to an untouched 1,080-row slice of our 2,700-row validation vault (150 disjoint prompts, zero overlap with `train.csv` or the training pool).

Note on terminology:
- `k1_h` / `k1_u`: singleton inference with `<host>` or `<unknown>` source token.
- `k4_h` / `k4_u`: true prompt groups of size up to 4.
- `tf_h` / `tf_u`: TF-IDF predicted prompt groups.
- `tl14`: realistic mixed group sizes (50% k=1, 25% k=2, 15% k=3, 10% k=4).
- `teacher_oof_v1`: our baseline internal teacher OOF stack (`BA=0.80507`, `NLL=0.55363` / `0.55387` depending on float rounding across scripts).

## 1. Kaggle Submission Timeline

Note that Kaggle marks timed-out notebooks as `COMPLETE` with a blank `publicScore`.

| Ref | Date (UTC) | Notebook / Tag | Public LB | Notes |
|---|---|---|---:|---|
| `57894225` | 2026-11-02 | baseline tfidf+lr (CV 0.330) | `0.344` | Early baseline |
| `57895468` | 2026-11-02 | swarm best (CV 0.4049) | `0.099` | Early swarm run, label/format bug |
| `57898529` | 2026-11-02 | swarm best (CV 0.3680) | `0.341` | Early swarm run |
| `57912290` | 2026-11-02 | public seed (`areebbb/ntl-we-back-0-666`) | `0.666` | Baseline public notebook fork |
| `57936859` | 2026-11-03 | `ntl-gpu-a-v2` | `0.668` | V31 n-gram weight swap |
| `58039283` | 2026-11-06 | public seed (`adobi1231/ntl-0672-pinned-repro`) | `0.667` | Pinned pool repro |
| `58049229` | 2026-11-06 | `ntl-gpu-b-v10` | `0.662` | Within-family 4-view style-SVC re-rank |
| `60274829` | 2026-12-22 | `ntl-hc-base-0758` | blank (timeout) | Verbatim `lightningv08` 0.758 clone |
| `60276570` | 2026-12-22 | `ntl-hc-v1` | `0.709` | Fused Kimi unpacking + PB115 LR+SVC+LGB |
| `60277851` | 2026-12-22 | `ntl-hc-v2` | `0.749` | Dual Qwen3.8-27B (e162 + run6a_f0) |
| `60309448` | 2026-12-23 | `ntl-hc2-master v1` | `0.763` | omer 0.764 base + m24_nf4 + v24/v23 soup + sinkhorn=0 |
| `60310843` | 2026-12-23 | `ntl-hc2-master v2` | blank (timeout) | Added g31_nf4 |
| `60313242` | 2026-12-23 | `ntl-hc2-master v3` | blank (timeout) | Full e11b + 3 specialists |
| `60315895` | 2026-12-23 | `ntl-hc3-glmf v1` | blank (timeout) | Added zero-shot 184 GB GLM-5.3-Flash |
| `60351719` | 2026-12-23 | `ntl-hc4-spot-q14 v1` | `0.758` | Added 2 single-fold pure-S2 Q14 adapters (`-0.010` regression) |
| `60360152` | 2026-12-24 | `ntl-hc5-0769-spot v3` | blank (timeout) | 0.769 base + Stage-1+2 m24/q14 |
| `60378835` | 2026-12-24 | `ntl-hc8-all5-v24 v4` | `0.768` | All 5 v24 readers + SM<8 FP16 fix (7.4x faster Mistral) |
| `60406677` | 2026-12-24 | `ntl-hc9-os-m24-soup5 v1` | **`0.769`** | Added exact rank-160 One-Stage M24 soup5 (live best) |
| `60412650` | 2026-12-24 | `ntl-hc10-muse30b-naotaka-maxk6` | blank (timeout) | 9h timeout (`bicl_latest_start_h 7.2`) |
| `60417408` | 2026-12-25 | `ntl-hc10b-musev2-nemo-first` | blank (timeout) | 9h timeout |
| `60423803` | 2026-12-25 | `ntl-hc11-muse30b-8l-first` | blank (timeout) | 9h timeout |
| `60433211` | 2026-12-25 | `ntl-hc12-12k-specialists` | blank (timeout) | 9h timeout |
| `60441323` | 2026-12-25 | `ntl-hc12-fast v2` | **`0.750`** | `-0.019` vs `0.769`; dropped `bicl_mistral`/`bicl_gemma4`, `native_share=0`, `os_muse30b_8l_soup5_12k` at `w=0.80` + 2 specs `twin=1.0` |
| `60454884` | 2026-12-25 | `ntl-hc13-r64-q14pair v3` | blank (timeout) | Passed all 2xT4 smoke checks (`muse_r64` 0.774 @ 328 tok/s, `m24_r64` 0.792, `phi4` 0.830, `q14` 0.943, `gem` 0.917, `gpt` 0.867, `cg[claude5]` 1.000, `pair` SDPA PASS), then timed out at 9h on hidden rerun |

For context, the best public notebooks on December 25, 2026 sat around `0.773` to `0.775` (with forks adding `emilianoneosephiroth/ntl-qwen3-14b-pair-adapters` targeting `0.78+`). Top of leaderboard was `0.857`.

## 2. One-Stage 5-Fold Reader Benchmarks

All JSON summaries are in `metrics/onestage_5fold/`. Note that `TR` columns come straight from each JSON's `metrics` object; `VT` columns come from our separate vault evaluation runs logged during the sprint.

| Model | `TR k1_h` (BA / NLL) | `TR k4_h` (BA / NLL) | `TR tf_h` (BA / NLL) | `T+k4_h` (BA / NLL, dNLL) |
|---|---:|---:|---:|---:|
| `onestage_olmo32` | `0.59499 / 1.10375` | `0.64759 / 1.00707` | `0.64575 / 1.00914` | `0.80729 / 0.54779 (-0.00608)` |
| `onestage_gemma4` (4L) | `0.60350 / 1.10184` | `0.64650 / 0.98593` | `0.64355 / 0.99059` | `0.80729 / 0.54536 (-0.00851)` |
| `onestage_q14` | `0.62238 / 1.04446` | `0.67242 / 0.92215` | `0.66722 / 0.94300` | `0.81137 / 0.54129 (-0.01258)` |
| `onestage_nemo12b` (4L) | `0.61646 / 1.04376` | `0.66351 / 0.92862` | `0.66389 / 0.93393` | `0.81026 / 0.53851 (-0.01536)` |
| `onestage_nemo12b_8L` | `0.62165 / 1.03137` | `0.67277 / 0.91716` | `0.66722 / 0.91718` | `0.80692 / 0.53706 (-0.01681)` |
| `onestage_m24` (old) | `0.62426 / 1.00995` | `0.67982 / 0.88150` | `0.68761 / 0.89590` | `0.81137 / 0.53506 (-0.01881)` |
| **`onestage_m24_8L_r64_fam03_12k`** | **`0.65019 / 0.96112`** | **`0.69355 / 0.84524`** | **`0.69801 / 0.84509`** | `0.81249 / 0.52667 (-0.02720)` |
| `onestage_muse30b` (4L) | `0.64835 / 0.97036` | `0.69839 / 0.85241` | `0.68208 / 0.88087` | `0.81434 / 0.51971 (-0.03416)` |
| `onestage_muse30b_v2` | `0.64983 / 0.95973` | `0.69617 / 0.84494` | `0.68800 / 0.87212` | `0.81359 / 0.51956 (-0.03431)` |
| `onestage_muse30b_8L` | `0.64759 / 0.95193` | `0.69505 / 0.82644` | `0.68950 / 0.85544` | `0.81396 / 0.51999 (-0.03388)` |
| `onestage_muse30b_8L_12k` | `0.65613 / 0.90483` | `0.70653 / 0.79381` | `0.71098 / 0.81583` | `0.81694 / 0.51213 (-0.04174)` |
| **`onestage_muse30b_8L_r64_fam03_12k`** | **`0.67282 / 0.90039`** | **`0.71987 / 0.78208`** | **`0.71394 / 0.80548`** | `0.81322 / 0.50960 (-0.04427)` |

Vault (1,080 untouched rows) highlights from our soup evaluator:
- `onestage_m24_8L_r64_fam03_12k`: `VT k1_h = 0.55648 / 1.23664`, `VT k4_u = 0.62685 / 1.08207` (up from old `m24`: `0.53519 / 1.29638` and `0.59630 / 1.15218`).
- `onestage_muse30b_8L_r64_fam03_12k`: `VT k1_h = 0.60185 / 1.06384`, `VT k4_u = 0.64630 / 0.95180` (up from old `muse30b_8L_12k`: `0.59722 / 1.07126` and `0.63241 / 0.96689`).
- Notice how strongly Muse-Glimmer-30B dominated everything else we trained, including Qwen3-14B, Gemma-4-31B (4L), OLMo-3.1-32B, and Mistral-Nemo-12B.

### 3-Soup Comparison (no teacher, no specialists)

- Old 3-soup (`0.80 * muse12k + 0.08 * m24 + 0.12 * nemo`): `TR_k4 = 0.71800 / 0.76443`, `VT_k4 = 0.64167 / 0.95825`.
- New r64 3-soup (`0.72 * muse_r64 + 0.18 * m24_r64 + 0.10 * nemo`): `TR_k4 = 0.73320 / 0.74264` (+1.52 pp), `VT_k4 = 0.66111 / 0.94648` (+1.94 pp).
- Nested 5-fold CV stack (`T + muse_r64 + m24_r64 + nemo`): Nemo dropped to `0.012` (`k4_h`) and `0.002` (`tf_h`), so we dropped `os_nemo12b_soup5` from `hc13`.

## 3. Clean_v4 Family Specialists (Within-Family 5-Fold OOF)

All JSON summaries are in `metrics/onestage_5fold/spec_*.json`.

| Specialist | Best Setting | `k4` (BA / NLL) | `tf` (BA / NLL) | Notes |
|---|---|---:|---:|---|
| `spec_gemini_8L_5fold` (v3) | `k4_u tw=1.0` | `0.66500 / 0.80062` | `0.67833 / 0.77386` | `<unknown>` beat `<host>` |
| `spec_gemini_8L_v4_muse` | `k4_u tw=1.0` | `0.66833 / 0.77456` | `0.68833 / 0.73822` | `<unknown>` crushed `<host>` (`0.85941` / `0.81509`) |
| `spec_gemini_8L_v4_m24` | `k4_h tw=0.15` | `0.69333 / 0.79122` | `0.70333 / 0.76214` | M24 strongly preferred `tw=0.15` (`tw=1.0` blew up NLL to `1.09194`) |
| `spec_gpt_8L_5fold` (v3) | `k4_h tw=1.0` | `0.78933 / 0.56067` | `0.80000 / 0.57391` | Very strong GPT separation |
| `spec_gpt_8L_v4_muse` | `k4_h tw=1.0` | `0.77600 / 0.53974` | `0.79200 / 0.56446` | Best GPT NLL; `tw=1.0` beat `tw=0.15` by `-0.063` NLL |
| `spec_gpt_8L_v4_m24` | `k4_h tw=0.15` | `0.78267 / 0.67966` | `0.80000 / 0.60977` | Again M24 preferred `tw=0.15` (`tw=1.0` NLL `0.98002`) |
| `spec_cg_8L_v4_muse` | `k4_h tw=1.0` | `0.67190 / 0.86080` | `0.66908 / 0.89866` | 7-way `claude+glm` |
| `spec_cg_8L_v4_m24` | `k4_h tw=0.15` | `0.70055 / 0.84526` | `0.69198 / 0.83722` | 7-way `claude+glm`, `tw=0.15` |

### Key stacking finding: slice `cg` to Claude-5 only

Starting from `[T + muse_r64 + m24_r64]` (`k4_h: 0.81397 / 0.50846`, `tf_h: 0.81286 / 0.51025`):
- `+ spec_gemini_8L_v4_muse` (`<unknown>`, `lam=0.10`): `k4_h 0.81619 / 0.50824` (`tf_h -0.00066 NLL`).
- `+ spec_gpt_8L_v4_muse` (`<host>`, `tw=1.0`, `T=0.9`, `lam=0.20`): `k4_h 0.81545 / 0.50609` (`-0.00237 NLL`).
- `+ spec_cg_8L_v4_muse` applied to ALL 7 classes (Claude + GLM): **hurt NLL** (`0.50609 -> 0.50617`).
- `+ spec_cg_8L_v4_muse` sliced to Claude-5 only (`apply_cols=[0,1,2,3,4]`, `lam=0.20`, leaving GLM to the giant GLM likelihoods): **`k4_h 0.81656 / 0.50280`** (`-0.00566 NLL` vs base, `-0.05083 NLL` vs teacher), `tf_h 0.81360 / 0.50625` (`-0.00400 NLL`).

Why Muse preferred `tw=1.0` while M24 preferred `tw=0.15`: in our M24 v4 specialist runs, unscaled cluster-centered logits (`tw=1.0`) over-sharpened and pushed NLL past `1.0`, while Muse's centered head stayed well-calibrated at `1.0`. Always sweep `tw` per backbone.

## 4. Leak-Free Vault Check of `q14_pair`

We evaluated the public Apache-2.0 causal pair reader (`generalsubhra/name-that-llm-qwen3-14b-pair`, 5 merged folds FP16 layers 0..27) on `vault_2700` (completely disjoint from its training):

- `no_partner`: `BA=0.51259 / NLL=1.62972` (`SUB1080`: `0.49537 / 1.72510`).
- `true_partner`: `BA=0.57519 / NLL=1.48596` (`SUB1080`: `0.54815 / 1.55847`).
- `sim_partner_022` (highest TF-IDF cosine neighbor in group): **`BA=0.58259 / NLL=1.43172`** (`SUB1080`: `0.57870 / 1.46775`). Audited `2,302/2,302` pairs same-prompt, `0/2,302` same-model.

Temperature-calibrated (`T=1.88`) on top of our new `3soup_r64` (`SUB1080`):
- Base `3soup_r64`: `0.66111 / 0.94648`.
- `+ 0.15 q14_pair`: `0.65556 / 0.92943` (`-0.01705 NLL`).
- `+ 0.20 q14_pair`: `0.65648 / 0.92833` (`-0.01815 NLL`).
- On the older 3-soup: `0.64167 / 0.95825` -> `0.66019 / 0.94017` (`+1.3 pp` GPT and `+1.3 pp` Claude).

Note why BA dipped slightly on `SUB1080` while NLL plunged `-0.018`: the vault's `qwen3.8-max` rows came from the poisoned OpenRouter typography pool (`em=0.352`), where `q14_pair` scored `0.017` recall vs `~0.81` on real host `qwen3.8-max`.

## 5. WiSE-FT, Forgetting, and One-Stage Mixing

On Mistral-Nemo-12B, untouched 1,080-row vault evaluation exposed massive forgetting under two-stage training:

| Checkpoint | `VT k4` (BA / NLL) | `VT k1` (BA / NLL) | `TR tf` (BA / NLL) |
|---|---:|---:|---:|
| `s1_nemo12b_snap7200` (zero-shot S1) | `0.66481 / 1.01964` | `0.47870 / 1.44195` | ~0.58 zero-shot |
| `s2_nemo12b_best_f0` (pure S2) | `0.54722 / 1.29784` (-11.8 pp) | `0.46296 / 1.51982` | `0.64426 / 0.98957` |
| `s2kd_nemo12b_f0` (S2 + OOF KD 0.30) | `0.60463 / 1.18211` | `0.49444 / 1.46968` | `0.69945 / 0.81702` |
| `s2r_nemo12b_best_f0` (45% replay + 25% KD) | `0.64074 / 1.07841` | not run | `0.70185 / 0.83883` |

Later component/layer WiSE-FT sweeps (`metrics/wiseft_diag/`) showed `alpha=0.25` recovered transfer robustness over pure S2 (`tr_tl14 = 0.66111 / 0.92753`, `vt_k1 = 0.50741 / 1.38440`). Switching completely to one-stage A/B/C/D mixing (4 host exposures per external epoch: 50% singletons, 16.7% pairs, 16.7% triples, 16.7% quartets, 20% `<source>` dropout) eliminated the forgetting cliff altogether.

## 6. GLM-5.3-Flash 4-Stream Probe (`v2_fixed_mhc`)

Our first GLM-5.3-Flash probe accidentally left 180 mHC parameters and 115 KDA parameters unpopulated (`to_empty` garbage). We threw out all v1/r4 conclusions and rebuilt `scripts/ntl_glm53_flash_v2_fixed.py` with exact `glm5_next` key mapping and strict assertions. Full summary is in `metrics/glm53_flash/v2_fixed_mhc/summary.json`.

- Sampled adjacent KDA + sparse layers: `[6, 7, 14, 15, 22, 23, 26, 27, 29]`.
- Batched forward speedup (`bs=1 -> bs=16`, length-sorted): `77.0 -> 671.1 tok/s` (`8.72x`).
- Linear probe 5-fold BA / NLL:
  - `G0_KDA` (winner, lowest NLL): `0.51085 / 1.41347`
  - `G0_all9`: `0.51048 / 1.41959`
  - `G0_sparse`: `0.51527 / 1.42537`
  - `G2_plus_mean`: `0.49454 / 1.45443`
  - `G2_walsh` (orthogonal contrasts): `0.48120 / 1.48485`
  - `c123_only`: `0.47675 / 1.48903`
  - `G4_gates` (native hyper-connection gate stats): `0.32004 / 2.06813`

Simple stream-mean pooling on KDA layers beat Walsh contrasts and native gate stats cleanly. Because our existing ensemble already carried GLM-5.3 and Flash likelihoods, frozen GLM-5.3-Flash probes stayed weak compared to exact likelihoods.

## 7. ExpTilt (`I - K` Decomposition) and Dead Ends

Every dead end we actually measured:

- **ExpTilt (`h5v2_qwen3_8b_ik`)**: decomposing token log-likelihood ratio into observed-token innovation `I` minus prefix KL `K` (`metrics/exptilt_ik/h5v2_qwen3_8b_ik_report.json`) showed innovation last-third `0.27490 / 2.03264` vs prefix `-K` `2.8209` NLL (earlier eval: `0.330` innovation vs `0.162` prefix). In nested blending against the strong ensemble, every arm (`FULL`, `INNOV`, `PREFIX`, `INNOV_AFTER_PREFIX`) got **`alpha_mean = 0.0`**. Dropped.
- **ATLAS-LoRA (arXiv:2610.19583, r=16)**: reached `pair_acc=0.743` on S1 but collapsed to `0.2317 / 1.387` on `train.csv`. Dropped.
- **SPADE+ATLAS soft-prompt (16 frozen tokens)**: plateaued at `0.315` to `0.335` on `gemini_4way`. Dropped.
- **SurfacePrint (243 features, arXiv:2611.35225)**: centered LR hit `0.386` (+6.1 pp vs raw), got `0.0` nested weight against our stack. Dropped.
- **DeBERTa `claude_glm_7way` and `all18` group-contrastive specialists**: both hurt CV by `-0.37 pp` (`+0.0042` and `+0.0064` NLL).
- **Exact-distinct author DP (`prompt_dp`)**: helped `+0.01000` at `dup_author_rate=0.00`, crashed `-0.03211` at `0.15` and `-0.09533` at `0.30`. Killed.
- **Two-fold pure-S2 `hc4` submission (`60351719`)**: mixing 2 single folds of pure-S2 Q14 (`w=0.08` each) without S1 replay/interpolation dropped public LB from `0.768` to `0.758` (`-0.010`).
- **Sinkhorn / Saerens EM balancing**: hurt balanced accuracy under every Dirichlet skew simulation (`-0.096` to `-0.385` pp). Always set `--sinkhorn 0.0`.
- **Mistral-Nemo-12B soup in r64 stack**: dropped to `0.002` weight alongside `muse_r64 + m24_r64`.
- **`blood.cpp`**: checked on Dec 25; Apple Metal shared-prefix decode engine for Apple Silicon. Not usable on Kaggle 2xT4 CUDA or Linux CUDA, and attribution is prefill-only.

## 8. Runs Stopped Mid-Way When Winding Down

To keep the record honest, these runs were stopped on December 25 before finishing when I shut down the spot fleet:
- `muse30b_8L_r64_fam03_v4_12k`: folds 0 to 4 around step `3,400` to `4,200` / `12,000`.
- `gemma4_8L_r64_fam03_12k`: fold 0 at `11,000`, fold 1 at `8,600`, fold 2 at `8,400`, folds 3 and 4 (`v4`) at `1,600` to `2,000`.
- `m24_8L_r64_fam03_v4_12k`: fold 0 at `4,400`, fold 1 at `2,200`.
- `muse30b_pair_v4_f0`: step `400` / `10,000` (loss dropped `2.849 -> 2.012`).

If I ever resumed this competition, those three (`clean_v4` Muse/M24/Gemma-4 r64 plus a Muse-30B pairwise contrastive reader and a dedicated `glm-5.3` vs `glm-5.3-flash` specialist) would be the first things I would finish.

## 9. Why `0.769` vs `0.857`?

Even with a clean `~0.817` 5-fold CV on `train.csv` (and better soups queued in `hc12-fast` and `hc13`), public LB sat around `0.769`. Two honest reasons explain most of the gap:
1. `train.csv` CV overestimates hidden-test accuracy because `train.csv` has 18 responses per prompt (dense clusters), whereas the hidden test uses `k in {1,2,3,4}` with possible duplicate authors and an unknown class skew.
2. Within-family errors still accounted for over 60% of our misses. More general readers on the same external pools have diminishing returns; closing `0.78 -> 0.85+` likely needs either much cleaner matched-setting sibling data across all closed models, giant-model likelihoods that stay accurate on every open family, or a sibling-pair architecture we only started probing (`muse30b_pair_v4`) right before shutting down.
