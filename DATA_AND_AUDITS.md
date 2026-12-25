# Data Cleaning, Audits, and Calibration

The aggregate tables behind every claim here live in `metrics/audit_v3/` and `metrics/astra_max_rank1/`. No raw passages are included.

## 1. Training Pool Evolution (`v2 -> v3 -> v4`)

- `stage1_clean_v2.parquet`: `485,801` rows after exact NFKC-MD5 deduplication against `train.csv` and `validation_vault_2700.parquet`.
- `stage1_clean_v3.parquet` (`metrics/audit_v3/stage1_clean_v3_summary.json`): **`458,692` rows** (`27,109` dropped):
  - `21,190` dropped by dense-embedding leak audit against the 150 `train.csv` prompts.
  - `5,949` dropped by explicit bad `(source, model)` pairs.
  - `132,118` previously empty `prompt_id` values recovered so responses could be grouped properly during training (`445,836` rows with non-empty `prompt_id`).
  - `28` grouped `source_tag` labels created for our learned `<source>` embedding (with 20% dropout during training).
- `stage1_clean_v4.parquet`: **`441,241` rows**:
  - Dropped `22,617` typography-poisoned Gemini and Qwen rows across `adisak`, `kirderf/ntl-proxy-gens`, `markbarney` Gemini 3.7, and `openrouter_verified_repair` `qwen3.8-max`.
  - Added `5,166` cleaner rows from `colajia/ntllm-vertex-gemini-aug`, `r0cking/ntl-targeted-sibling-harvest-v1`, `ghazarosbarseghyan91/ntl-host-gpt56-siblings`, and cleaned `alisheryusufov` first-party routes.

## 2. Dense 150-Prompt Leak Audit

Exact MD5 matching misses paraphrased or re-wrapped copies of the 150 host prompts. We embedded `train.csv`, `validation_vault_2700.parquet`, and all `485,801` pool rows with `BAAI/bge-large-en-v1.5` (`metrics/audit_v3/dense_leak_summary.json`):

- Vault q99.5 thresholds: prompt-centroid cosine `thr_c = 0.8413`, max-passage cosine `thr_p = 0.8537`.
- Any pool row with `c >= 0.8413`, `p >= 0.8537`, or `p >= 0.88` was dropped (`21,190` rows, `4.36%` of `v2`).
- Per-source breakdown (`metrics/audit_v3/dense_leak_by_source.csv`) caught heavy prompt overlap in several popular community pools (`rushkiller`, `vunfun`, `jessieyang22`, `nuridudak`).

## 3. Typography Poisoning and the `qwen3.8-max` Trap

In `train.csv` (`metrics/audit_v3/train_typography.csv`), surface typography carries real signal, which makes external routing artifacts dangerous:

| Model | Dataset | `em_dash` rate | `curly_quote` rate | Mean words |
|---|---|---:|---:|---:|
| `claude-fable-5` | `train.csv` | `0.832` | `0.000` | `112.5` |
| `gemini-3.7-flash` | `train.csv` | `0.007` | `0.307` | `117.1` |
| `gemini-3.8-flash` | `train.csv` | `0.000` | `0.260` | `100.7` |
| `qwen3.8-max` | `train.csv` | `0.033` | `0.293` | `108.3` |
| `gemini-3.7-flash` | `coltondowning/ntl-panel-completion` | `0.322` | `0.433` | `136.1` |
| `qwen3.8-max` | `openrouter_verified_repair` (`n=1,455`) | **`0.352`** | **`0.000`** | **`46.2`** |

That `openrouter_verified_repair` `qwen3.8-max` slice was a silent trap: 10x more em dashes, zero curly quotes, and less than half the word length of host rows. When we evaluated `q14_pair` on our vault (which had inherited those poisoned Qwen rows), recall on `qwen3.8-max` looked like `0.017`, even though real host recall was around `0.81`. Check typography histograms per `(source_dataset, model)` before trusting any external corpus.

## 4. Neural Within-Source Sibling Audit

Rather than trusting dataset descriptions, we scored every external source with a neural sibling probe and logged within-source AUC (`metrics/audit_v3/gem37_vs_38_sources.csv` and `fable_vs_opus48_sources.csv`):
- Any `gemini-3.7-flash` source with `n >= 50` and within-source AUC `< 0.48` or negative paired delta was dropped automatically in `scripts/ntl_build_clean_v3.py`.
- We kept `flag_kb_proxy` as metadata rather than blindly dropping it, because it flags Kaggle Benchmarks proxy origin, not 150-prompt leakage.
- Beware sources whose AUC is *much higher* than host (`adisak` around `0.70` vs host `0.59` on Fable vs Opus 4.8): that usually indicates a collection-route artifact rather than extra quality.
- `c0nn1e/ntl-gemini-37-38-flash-matched-pairs` (`n=3,418` per class) measured `within_src_auc = 0.5309`: real but weak.

## 5. Prompt-Matcher False-Link Calibration at 4,000 Rows

At `N = 4,000` test rows there are `7,998,000` pairs. A fixed cosine threshold that looks clean on 200 rows explodes in false positives at 4,000 rows (`metrics/astra_max_rank1/null_4k_calibration.json`, all-distinct null simulation):

| Matcher | Cutoff | False links in 4k null | Pair FPR (ppm) |
|---|---|---:|---:|
| Word TF-IDF cosine | `0.20` | `1,983` | `247.94` |
| Word TF-IDF cosine | `0.22` | `1,724` | `215.55` |
| Word TF-IDF cosine | `0.25` | `1,368` | `171.04` |
| Word TF-IDF cosine | `0.30` | `907` | `113.40` |
| `BGE-large` cosine | `0.82` | `2,039` | `254.94` |
| `BGE-large` cosine | `0.88` | `792` | `99.03` |
| `BGE-large` cosine | `0.90` | `498` | `62.27` |
| `BGE-large` cosine | `0.92` | `247` | `30.88` |
| `BGE-large` cosine | `0.94` | `94` | `11.75` |

Even `BGE-large >= 0.94` still produced `94` false links on a 4,000-row null batch. In practice, Bi-Cluster attention packing should use much tighter precision targets than residual downstream averaging (`pair_reader_worker.py` picks the highest TF-IDF cosine neighbor inside already-grouped rows).

## 6. Sinkhorn / Saerens EM Skew Simulation

Simulating Dirichlet class skew on 4,000-row batches showed Sinkhorn balancing only hurt:
- Dirichlet `alpha = 5.0` (mild skew): `-0.096 pp` BA.
- Dirichlet `alpha = 1.5` (moderate skew): `-0.357 pp` BA.
- Dirichlet `alpha = 0.5` (strong skew): `-0.385 pp` BA.

Because the competition states that class proportions are unequal and shift between public and private splits, we pinned `--sinkhorn 0.0` in all later submissions.

## 7. Cross-Checking Public Readers

Two quick audits saved real Kaggle GPU time:
- **`aryanawasthiteykik` unseen-text check**: confirmed `bicl_phi4` and `bicl_q14` carried the real incremental value of the `v24` public bundle, while `bicl_mistral` (`< 0.001`) and `bicl_gemma4` (`-0.005` on vault) were safe to cut when racing the 9-hour notebook clock.
- **Public `v24` leakage warning**: released `_final` weights from public notebooks have no clean per-fold OOF on `train.csv`. Never fit blend weights for `_final` public checkpoints on `train.csv`; validate them only on an untouched vault or proxy set.
