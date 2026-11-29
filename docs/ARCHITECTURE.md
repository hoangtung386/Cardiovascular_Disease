# Architecture: `cvd-risk-prediction-benchmark`

> **Research Integrity & Scope:** Reproducible, leakage-free benchmarking, post-hoc calibration, conformal prediction, and explainability on the Kaggle Cardiovascular Disease dataset (`cardio_train.csv`). **NOT for clinical use.**

---

## 1. Layered Package Architecture

```text
src/
├── cli.py                    # Thin CLI dispatcher (`p0` .. `p8`, `all`)
├── core/                     # Config schema/loader, constants, types, I/O, logging, seeding
├── data/
│   ├── loader.py             # CSV discovery + schema validation
│   ├── variants.py           # RAW / CLEAN / AHA / quantile variant builders
│   ├── audit.py              # Anomaly breakdown, variant summary, sensitivity table
│   ├── grouping.py           # 11-feature hashing + group strata
│   ├── holdout.py            # Locked 85/15 manifest, apply + verify
│   ├── cv.py                 # Grouped K-fold and repeated CV
│   ├── partitions.py         # fit/cal/conf and tuning/eval partitions
│   └── splitter.py           # Public façade (backward-compatible imports)
├── features/
│   ├── clinical.py           # BP stage, hypotension flag, raw/engineered/extended features
│   ├── preprocessing.py      # Linear/tree ColumnTransformer, Standard/Robust scaler
│   └── engineering.py        # Public façade
├── models/
│   ├── builders.py           # Un-wrapped estimator factories
│   ├── pipeline.py           # Fold-safe Pipeline binding + timed evaluation
│   ├── monotonic.py          # C3-A monotone LightGBM
│   ├── ensemble.py           # Soft-voting ensemble
│   ├── search_spaces.py      # Optuna spaces with shared budget
│   ├── tuning.py             # Grouped inner-CV tuning + budget provenance
│   └── registry.py           # Public façade
├── uncertainty/
│   ├── calibration.py        # Platt / isotonic / temperature / beta calibrators
│   ├── conformal.py          # LAC/APS scores, finite-sample quantile, prediction sets
│   ├── mapie_parity.py       # Independent MAPIE cross-check
│   ├── mondrian.py           # Group-conditional quantiles + small-group fallback
│   ├── selective.py          # Risk-coverage, fixed-coverage risk, singleton abstention
│   └── split_conformal.py    # Public façade
├── noise/                    # Fold-safe OOF confident learning sample weighting (C3-B)
├── evaluation/
│   ├── classification.py     # AUC/ACC/F1/sensitivity/specificity/Brier/log-loss
│   ├── calibration_metrics.py# ECE, MCE, reliability data, slope/intercept
│   ├── clinical_utility.py   # Decision curve analysis (net benefit)
│   ├── significance.py       # Nadeau-Bengio, Wilcoxon, DeLong, McNemar, TOST
│   ├── bootstrap.py          # Stratified holdout bootstrap CIs
│   ├── summary.py            # Repeated-CV aggregation with seed-cluster bootstrap
│   ├── subgroups.py          # Subgroup labels, equalized-odds gaps
│   └── metrics.py            # Public façade
├── explainability/           # SHAP artifacts, grouped importance, stability, direction check
├── reporting/
│   ├── tables.py             # booktabs LaTeX + CSV
│   ├── data_card.py          # Data Card
│   ├── model_card.py         # Model Card
│   ├── manifest.py           # SHA-256 manifest + verify-results
│   ├── figures/              # Phase-specific 300-dpi plotters
│   └── plots.py              # Public façade
└── pipelines/                # Phase orchestrators (`p0_audit` .. `p8_paper_assets`)
```

### Output layout
```text
results/            phase artifacts + manifest.json
figures/            phase figures (300 dpi)
paper/tables/       final CSV/LaTeX tables copied by P8
paper/figures/      final figure tree copied by P8
docs/               data card, model card, architecture, metrics, handover
```

### Design invariants
1. **Single source of truth configs (`configs/`):**
   - `base.yaml`: project metadata, split fractions/seeds, subgroups, output paths.
   - `clean_thresholds.yaml`: primary CLEAN plus `CLEAN_WIDE`, `CLEAN_REPAIR`,
     `CLEAN_STRICT_AHA`, `CLEAN_QUANTILE_P4`.
   - `models.yaml`: 7 classifiers, feature sets, preprocessing scaler, ensembles,
     shared Optuna budget, tuning split fraction.
   - `calibration.yaml`, `conformal.yaml`, `c3_experiments.yaml`, `pitfalls.yaml`:
     phase parameters validated by `src.core.config.load_benchmark_config`.
2. **Preprocessing family separation:**
   - `model_family="linear"`: scaling on continuous features + `OneHotEncoder` with
     explicit clinical category levels.
   - `model_family="tree"`: passthrough on continuous and ordinal columns
     (`cholesterol`, `gluc`, `bp_stage`), preserving 1-to-1 alignment for monotonic
     constraints and SHAP attribution.
3. **Feature sets:** `raw_only` (11 raw), `engineered` (adds BMI/MAP/PP/ratio/stage/
   metabolic load), `engineered_extended` (adds hypotension flag, risk-factor count,
   age×BMI). `engineered` output is frozen for backward comparability.

---

## 2. Four-Boundary Zero-Leakage Contract

| Boundary | Enforcement mechanism | Module |
|---|---|---|
| **1. `dev` (85%) vs. `final_test` (15%)** | 11-feature 64-bit hash `StratifiedShuffleSplit` persisted in `split_manifest.json`; P1–P7 use `load_dev_cohort()` and cannot access `test_df`. | `data/holdout.py`, `pipelines/common.py` |
| **2. Outer CV `train` vs. `val`** | Feature-hash-grouped `StratifiedKFold`, 5 folds × 5 seeds. | `data/cv.py` |
| **3. Tuning vs. evaluation** | `split_tuning_eval_grouped()` carves a 20% group-hash-disjoint tuning cohort that never enters outer CV. | `data/partitions.py`, `models/tuning.py` |
| **4. Model fit vs. calibration vs. conformal** | `split_fit_cal_conf_grouped()`: 55% fit / 20% calibrator / 25% conformal quantile. Calibrators and `q_hat` never share rows. | `data/partitions.py`, `pipelines/common.py` |

`assert_disjoint_partitions()` raises on any row or feature-hash overlap, and
`verify_manifest_hashes()` re-computes the RAW dev/test fingerprint before P8
touches the locked holdout. `src/reporting/manifest.py` hashes every result and
paper artifact so `python -m src.cli verify-results` can detect drift.

---

## 3. Phase Flow (`P0` $\rightarrow$ `P8`)

```mermaid
flowchart LR
    P0["P0: Audit, Variants & Locked Split Manifest"] --> P1["P1: Baselines + Ensembles (5x5 CV)"]
    P0 --> P2["P2: Factorial Pitfall Audit"]
    P1 --> P3["P3: Post-hoc Calibration (5 seeds)"]
    P3 --> P4["P4: Split/Mondrian Conformal & Selective (5 seeds)"]
    P1 --> P5["P5: C3 Ablations + Control + Noise + TOST"]
    P4 --> P6["P6: Subgroup Fairness & Trade-offs (5 seeds)"]
    P5 --> P7["P7: SHAP Explainability & Stability"]
    P4 --> P8["P8: Once-Only Locked Holdout, LaTeX & Model Card"]
    P6 --> P8
    P7 --> P8
```

P8 requires `--confirm-holdout`; without it the function raises before loading data.
After P8, `manifest` and `verify-results` subcommands produce and check
`results/manifest.json`.

## 4. CLI surface

| Command | Purpose |
|---|---|
| `p0` … `p8` | Phase runners |
| `p1 --tune --scaler-sensitivity` | Shared-budget tuning + scaler sensitivity |
| `p4/p6 --seeds ... --max-folds ...` | Bounded debug runs |
| `p8 --confirm-holdout --bootstrap 10000` | One-shot holdout + paper assets |
| `manifest` | Write hashes/versions/git state to `results/manifest.json` |
| `verify-results` | Exit non-zero if any hashed artifact changed |
| `all` | P0–P7 only; P8 is deliberately excluded |
