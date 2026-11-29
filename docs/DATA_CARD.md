# Data Card: Kaggle Cardiovascular Disease (`cardio_train.csv`)

> Generated automatically by Phase P0 (`python -m src.cli p0`).
> Every metric below is computed directly from the dataset.

## 1. Dataset Overview & Balance
- **Original Shape:** `70,000` rows $\times$ `13` columns (`;`-delimited, `0` nulls).
- **Target (`cardio`) Balance (Original):** `50.03%` negative (`35,021`) vs. `49.97%` positive (`34,979`).
- **Exact Duplicates (with `id`):** `0`
- **Exact Duplicates (dropping `id`):** `24` (removed in `RAW` $\rightarrow$ `69,976` rows).
- **Feature-Vector Duplicates (11 input features):** `41` duplicate rows, including **`17` conflicting-label pairs (`34` rows)** with identical features and opposite `cardio` labels.

## 2. Physiological Anomaly Audit
- `ap_hi <= 0`: `7` rows
- `ap_lo <= 0`: `22` rows
- `ap_hi == ap_lo`: `2` rows
- `ap_hi < ap_lo` (mutually exclusive decomposition): `1234` rows:
  - Negative or zero BP: `7`
  - `ap_lo >= 1000` (extra-zero typo): `921`
  - `ap_hi in [1, 25]` (missing-zero typo): `174`
  - Plausible systolic/diastolic swaps: `100`
  - Other `ap_hi < ap_lo` anomalies: `32`
- `ap_hi` outside `[70, 240]` mmHg: `229`
- `ap_lo` outside `[40, 150]` mmHg: `1034`
- Height outside `[120, 220]` cm: `53`
- Weight outside `[30.0, 200.0]` kg: `7`
- Derived BMI outside `[12, 60]`: `74`

## 3. Variant & Threshold Sensitivity Analysis
| variant | description | rows_kept | rows_removed_vs_raw | pct_removed_vs_raw | cardio_rate_kept | cardio_rate_removed | hypotension_rate_kept | target_balance_delta_pp |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| RAW | age->years, drop id, exact non-id deduplication only | 69976 | 0 | 0.0 | 0.4998 | - | 0.0068 | 0.0 |
| CLEAN | Strict physiological plausibility filter (pure exclusion, no heuristic repair) | 68584 | 1392 | 1.99 | 0.4948 | 0.7457 | 0.0025 | -0.5 |
| CLEAN_WIDE | Wider clinical bounds without pulse-pressure floor | 68620 | 1356 | 1.94 | 0.4948 | 0.7522 | 0.0026 | -0.5 |
| CLEAN_REPAIR | Conservative typo repair (extra/missing zero, plausible BP swap) then primary bounds | 69810 | 166 | 0.24 | 0.4998 | 0.4759 | 0.0025 | 0.01 |
| CLEAN_STRICT_AHA | AHA stage-1-ish strict SBP 90-180 / DBP 60-120 robustness check | 68119 | 1857 | 2.65 | 0.4938 | 0.72 | 0.0 | -0.6 |
| CLEAN_QUANTILE_P4 | Quantile bounds (2.5/97.5 BP, 1/99 anthropometrics) computed once on RAW | 63962 | 6014 | 8.59 | 0.4923 | 0.5796 | 0.0 | -0.75 |

> **Caveat:** Rows removed by `CLEAN` exhibit `74.57%` `cardio=1` prevalence vs. `49.48%` in retained rows, proving physiological entry errors are non-random with respect to CVD. All downstream phases therefore report `RAW` and `CLEAN` side-by-side.

## 4. Numeric Feature Distributions (`RAW` vs. `CLEAN`)
| variant | feature | count | mean | std | min | p01 | median | p99 | max |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| RAW | age_years | 69976 | 53.303 | 6.755 | 29.563 | 39.606 | 53.944 | 64.309 | 64.923 |
| RAW | height | 69976 | 164.359 | 8.211 | 55.0 | 147.0 | 165.0 | 184.0 | 250.0 |
| RAW | weight | 69976 | 74.209 | 14.397 | 10.0 | 48.0 | 72.0 | 117.0 | 200.0 |
| RAW | ap_hi | 69976 | 128.82 | 154.038 | -150.0 | 90.0 | 120.0 | 180.0 | 16020.0 |
| RAW | ap_lo | 69976 | 96.636 | 188.505 | -70.0 | 60.0 | 80.0 | 1000.0 | 11000.0 |
| CLEAN | age_years | 68584 | 53.292 | 6.757 | 29.563 | 39.606 | 53.941 | 64.307 | 64.923 |
| CLEAN | height | 68584 | 164.413 | 7.914 | 120.0 | 147.0 | 165.0 | 184.0 | 207.0 |
| CLEAN | weight | 68584 | 74.118 | 14.298 | 30.0 | 48.0 | 72.0 | 117.0 | 200.0 |
| CLEAN | ap_hi | 68584 | 126.674 | 16.68 | 70.0 | 90.0 | 120.0 | 180.0 | 240.0 |
| CLEAN | ap_lo | 68584 | 81.302 | 9.422 | 40.0 | 60.0 | 80.0 | 100.0 | 150.0 |

## 5. Univariate Pearson Correlations with `cardio` (`CLEAN` Cohort)
| Feature | Pearson $r$ |
|---|---:|
| `ap_hi` | +0.4282 |
| `ap_lo` | +0.3409 |
| `age_years` | +0.2394 |
| `cholesterol` | +0.2214 |
| `weight` | +0.1801 |
| `gluc` | +0.0897 |
| `active` | -0.0377 |
| `smoke` | -0.0164 |
| `height` | -0.0119 |
| `alco` | -0.0086 |
| `gender` | +0.0071 |

## 6. Locked 85/15 Holdout Split Manifest (Zero-Leakage Guarantee)
- **Grouping Key:** 11-feature 64-bit hash (`StratifiedShuffleSplit`, seed `42`).
- **RAW Dev / Test Counts:** `59,478` dev / `10,498` test (`15.00%`).
- **CLEAN Dev / Test Counts:** `58,302` dev / `10,282` test (`14.99%`).
- **Target Rate Preservation (`RAW`):** Dev `0.4998` vs. Test `0.4998`.
- **Target Rate Preservation (`CLEAN`):** Dev `0.4948` vs. Test `0.4947`.

## 7. Known Limitations
- Lifestyle indicators (`smoke`, `alco`, `active`) are self-reported and show weak/paradoxical unadjusted correlations.
- Cholesterol and glucose are coarsely discretized (`1`, `2`, `3`); medications, HDL/LDL, HbA1c, and ECG features are absent.
- **Intended Use:** Methodological ML benchmarking only — **NOT for clinical decision-making**.
