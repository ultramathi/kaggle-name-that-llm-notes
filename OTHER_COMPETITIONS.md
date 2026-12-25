# Other Competitions in the Same Sprint

Brief verified records for the other two Kaggle competitions run alongside Name That LLM. All scores below come directly from `kaggle competitions submissions`.

## 1. Google Verifiable Quantum Circuit Compilation (`google-verifiable-quantum-circuit-compilation`)

- **Best confirmed public score**: **`33.94360`** (`60363788`, `2026-12-24 00:56 UTC`, `best_v9`).
  - Components: lower-variance `dqi 9bef3a3f` (3/8 errs, `mean_GM=33.924163`, `gm_0err=33.943634`) + `invsqrt` + `chem oz_8d34`.
- Selected progression:
  - `57901316` (Nov 2): `23.91006` (early swarm)
  - `58041852` (Nov 6): `24.92870` (swarm best)
  - `60276177` (Dec 22): `33.80529` (`sub1`: Atakan V7 q33-borrow `invsqrt` 59285.18 + M15 DQI 304.63B + ozertuu refit chem 244.11M)
  - `60287134` (Dec 22): `33.82498` (`inv_v11` 3366a5da + M15 DQI + J5 V4 dfthcsos)
  - `60309490` (Dec 23): `33.82755` (`inv_b682_24177` binary kmb)
  - `60312106` (Dec 23): `33.87811` (V17 `invsqrt.kmb` + lower-lambda dfthcsos)
  - `60319728` (Dec 23): `33.88501` (V47 `invsqrt` 469dd662)
  - `60328828` (Dec 23): `33.89028` (+ moranzavdi 3 shorter loaders)
  - `60337429` (Dec 23): `33.92316` (`f242c802` `invsqrt`, 3/3 salt PASS 601.6M shots, mean 58696.67)
  - `60360143` (Dec 24): `33.85737` (`best_v10`, V23 dqi e00da566 `-266T` regressed slightly vs lower-variance `best_v9`)
  - **`60363788` (Dec 24): `33.94360`** (final best)

Notice `60360143` vs `60363788`: a circuit that looks shorter on T-count (`-266T`) can still lose on geometric mean if its error variance rises. Checking all 8 verification salts mattered more than raw gate count.

## 2. Squares in Squares (`squares-in-squares`)

- **Best confirmed public score**: **`22.0544310112`** (`60363549`, `2026-12-24 00:50 UTC`, `wave3 ckpt15`).
  - Certified optimization passes across `n=1..1000` using Contact-LP, GPU parallel tempering (`n=530, 577, 794`), MU=0 FreeCompactor, HybridHopper multi-tolerance compaction, and dual-route certification.
- Selected progression (lower is better):
  - `57893513` (Nov 2): `28.7166784741` (early swarm)
  - `57912289` (Nov 2): `22.2569678943` (public merge seed)
  - `58047282` (Nov 6): `22.2385670330` (swarm best)
  - `60274499` (Dec 22): `22.0552958206` (float64-roundtrip-certified 1000/1000)
  - `60281281` (Dec 22): `22.0552671863` (MU=0 FreeCompactor + HybridHopper)
  - `60309130` (Dec 23): `22.0551384019` (evolve + k2p1 + tilted wins)
  - `60311588` (Dec 23): `22.0550698407` (63/63 dual-route OM-certified wins)
  - `60326612` (Dec 23): `22.0549953167` (41/41 OM-certified wins)
  - `60330240` (Dec 23): `22.0549890056` (`pen27` 4/4 wins)
  - `60356281` (Dec 23): `22.0544319672` (48-core Contact-LP + GPU PT `n=794`)
  - `60361613` (Dec 24): `22.0544318005` (GPU PT `n=530` + Contact-LP)
  - **`60363549` (Dec 24): `22.0544310112`** (final best)

Lesson from `60273892` (`22.2184213243`) vs `60274499` (`22.0552958206`): a single float64-roundtrip overlap bug invalidates one square packing and costs `+0.163` instantly. Dual-route exact certification before every merge eliminated that failure mode permanently.
