# Protocol changelog

Every change that alters the evaluation protocol is recorded here with date, scope,
and commit hash. Results produced before a protocol change must not be compared
directly with results produced after it.

## 2026-11-30 — phase integrity and fail-fast holdout gate

**Scope:** correctness fixes found in the pre-run audit; no model training performed.

- P2 now summarizes repeated CV by seed clusters and compares seed-level means rather
  than incorrectly pairing fold numbers from different split protocols. If
  `imbalanced-learn` is absent, its audit row is named and described as random
  oversampling, not SMOTE.
- P3 subgroup reliability figures retain both RAW and CLEAN curves instead of
  overwriting one variant.
- P4 selective curves are labelled as LAC, and label-conditional LAC uses a
  candidate-class-specific quantile rather than using the known evaluation label to
  choose one threshold for the entire prediction set.
- P5 only uses tuned parameters belonging to the requested feature set.
- P8 now fails before test-set access unless P0-P7 artifacts, provenance, and the
  complete tuned P1 plan are present. A persistent start marker prevents a second
  P8 attempt or P0 holdout regeneration. `all` consistently stops at P7; P8 remains
  an explicitly confirmed separate command.

## 2026-11-29 — validity refactor (pre-P1 re-run)

**Scope:** repository-wide refactor implementing the blocker items V1–V4 plus the
validity-safe parts of Đợt 1–4 from `docs/archive/UPGRADE_IMPLEMENTATION_PLAN.md`.

### V1 — calibration vs. conformal quantile data
- Added `src.data.partitions.split_fit_cal_conf_grouped()`.
- Each training fold is now split 55% fit / 20% calibrator / 25% conformal quantile
  by feature hash.
- P4, P6, and P8 use disjoint `fit_df`, `cal_df`, `conf_df`; `q_hat` is computed on
  `conf_df` only.
- Config: `splits.cal_fraction_within_train` changed from `0.25` to `0.20` and new
  `splits.conf_fraction_within_train: 0.25`.

### V2 — tuning vs. evaluation data
- Added `src.data.partitions.split_tuning_eval_grouped()`.
- P1 reserves 20% of dev as a group-hash-disjoint tuning cohort; outer repeated CV
  runs on the remaining 80% only.
- This means P1 metrics and P8 holdout metrics are measured on different cohorts
  (80% dev vs. locked 15% test); small differences are expected.

### V3 — repeated seeds
- P3, P4, and P6 now iterate over `splits.seeds` (default 5 seeds × 5 folds).
- Summary tables include `seed`, `fold`, `n_seeds`, `n_folds`, and cluster-bootstrap
  95% CIs.

### V4 — one-shot holdout
- P8 requires `--confirm-holdout` and raises otherwise.
- P8 verifies the RAW dev/test feature-hash fingerprint against the manifest before
  predicting the holdout.
- Candidate models are selected on dev-only P1 evidence, not on the holdout.
- P8 reports 3 subgroup axes, DeLong + McNemar pairwise tests, DCA, calibration and
  conformal holdout tables.

### Features / metrics / models
- Added `is_hypotensive`, `risk_factor_count`, `age_bmi` and the
  `engineered_extended` feature set. `engineered` output is unchanged.
- Added configurable `preprocessing.scaler` (`standard` / `robust` / `none`).
- Added `CLEAN_STRICT_AHA` and `CLEAN_QUANTILE_P4` variants; quantile bounds are
  resolved once on deduplicated RAW and reused for dev/test.
- Added MCE, calibration slope/intercept, DCA, DeLong, McNemar, TOST, and
  seed-cluster bootstrap.
- Added soft-voting ensembles (`soft_vote_3` enabled) and widened Optuna search
  spaces while keeping the same trial/fold budget per model.
- Mondrian conformal now has `min_group_size=50` with explicit
  `group` / `fallback_marginal` status.
- Selective prediction reports risk at fixed coverage for
  `max_prob`, `margin`, `entropy`, `neg_set_size`, and `random`.

### Consequences requiring action
- Config hash changed; the existing `results/p0_audit/audit_summary.json` must be
  regenerated with `python -m src.cli p0` on a clean commit before use in the paper.
- Any pre-refactor P1–P8 numbers must be discarded.
- `imbalanced-learn` is optional: if absent, `smote_before_split` is reported as
  random oversampling and must not be labelled SMOTE in the paper.

### P0 re-run counts (2026-11-29, dirty working tree)

Executed on `data/cardio_train.csv` with the new config:

| Variant | Rows kept | Removed vs RAW | Target delta |
|---|---:|---:|---:|
| RAW | 69,976 | 0 | 0.00 pp |
| CLEAN | 68,584 | 1.99% | −0.50 pp |
| CLEAN_WIDE | 68,620 | 1.94% | −0.50 pp |
| CLEAN_REPAIR | 69,810 | 0.24% | +0.01 pp |
| CLEAN_STRICT_AHA | 68,119 | 2.65% | −0.60 pp |
| CLEAN_QUANTILE_P4 | 63,962 | 8.59% | −0.75 pp |

The plan document's provisional values (`68,565` for AHA-strict and `12.7%` removed
for the quantile variant) are **not reproduced** by the current code. Use the
executed `results/p0_audit/variant_summary.csv`, not the plan text.

## 2026-11-29 — handover hardening (reporting + reproducibility)

**Scope:** no change to the leakage contract; additions only.

- P0 adds a RAW BP outlier-distribution figure (symlog boxplot + ECDF) explaining
  why RobustScaler is required on RAW.
- P3 adds decision-curve analysis (`p3_dca.csv`, `p3_dca_summary.csv`) and
  subgroup reliability curves (`p3_subgroup_reliability.csv`).
- P4 adds label-conditional coverage (`group_axis="label"`) as a diagnostic; it is
  not used to construct prediction sets.
- P7 adds SHAP beeswarm, dependence (age/ap_hi/cholesterol/BMI), and three
  waterfall cases (low/median/high predicted risk), plus permutation importance.
- P8 adds stratified bootstrap CIs (10,000 resamples by default), `paper/tables`
  and `paper/figures` export, and `results/manifest.json` with SHA-256 hashes,
  dataset hash, package versions, git state, and protocol metadata.
- New CLI commands: `manifest`, `verify-results`.
- P1 adds `--scaler-sensitivity`; P1 summary now includes a `scaler` column and
  tuned-parameter keys for non-primary scalers are suffixed with `::<scaler>`.
- `strict_validity_checks` now re-asserts calibration/conformal cohort disjointness
  in P4/P6/P8.
- Tests: 59 total; data-dependent tests skip automatically when the Kaggle CSV is
  absent, so CI is meaningful on a fresh clone.
- CI: `.github/workflows/ci.yml` runs lint, typecheck, and tests with `uv sync`.
- Maintainability: extracted pure helpers into `p2_helpers.py`, `p4_helpers.py`,
  `p5_helpers.py`, and `p8_helpers.py`; phase modules now orchestrate only. No
  numerical behaviour changed by the extraction.


