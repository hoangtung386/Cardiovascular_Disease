# Architecture: `cvd-risk-prediction-benchmark`

> **Research Integrity & Scope:** Reproducible, leakage-free benchmarking, post-hoc calibration, conformal prediction, and explainability on the Kaggle Cardiovascular Disease dataset (`cardio_train.csv`). **NOT for clinical use.**

---

## 1. Layered Package Architecture

```text
src/
├── cli.py              # Thin CLI dispatcher (`p0` .. `p8`, `all`)
├── core/               # Shared infrastructure (config, constants, types, io, seeding, logging)
├── data/               # Pure CSV loading, RAW/CLEAN variants, feature-hash-grouped splitting
├── features/           # Stateless row-wise clinical features & linear/tree sklearn Pipelines
├── models/             # 7-model registry, monotonic GBDT (C3-A), Optuna grouped inner-CV tuning
├── uncertainty/        # Calibration (P3), Split/Mondrian conformal + MAPIE parity, selective (P4)
├── noise/              # Fold-safe OOF confident learning sample weighting (C3-B)
├── evaluation/         # Metrics, adaptive ECE, paired significance tests, subgroup fairness
├── explainability/     # SHAP global importance, cross-seed stability & clinical direction check
├── reporting/          # Data Card, Model Card, booktabs LaTeX tables, 300-dpi figures
└── pipelines/          # Phase orchestrators (`p0_audit` .. `p8_paper_assets`)
```

### Design Invariants
1. **Single Source of Truth Configs (`configs/`):**
   - `base.yaml`: project metadata, data discovery, split seeds/folds/fractions, subgroups, output directories.
   - `clean_thresholds.yaml`: `CLEAN`, `CLEAN_WIDE`, `CLEAN_REPAIR` physiological bounds.
   - `models.yaml`: 7 baseline classifiers (`family: linear | tree`) and shared Optuna inner-CV budget.
   - `calibration.yaml`, `conformal.yaml`, `c3_experiments.yaml`, `pitfalls.yaml`: domain-specific phase parameters validated via `src.core.config.load_benchmark_config`.
2. **Preprocessing Family Separation:**
   - `model_family="linear"` (`logistic_regression`, `mlp`): `StandardScaler` on continuous features + `OneHotEncoder` with explicit clinical category levels (zero unknown-category warnings).
   - `model_family="tree"` (`random_forest`, `extra_trees`, `xgboost`, `lightgbm`, `catboost`, `monotonic_lightgbm`): `"passthrough"` on continuous and ordinal columns (`cholesterol`, `gluc`, `bp_stage`), preserving 1-to-1 column alignment for monotonic constraints and SHAP interpretation.

---

## 2. Three-Boundary Zero-Leakage Contract

| Boundary | Enforcement Mechanism | Module |
|---|---|---|
| **1. `dev` (85%) vs. `final_test` (15%)** | 11-feature 64-bit hash `StratifiedShuffleSplit` persisted in `split_manifest.json`; P1–P7 use `load_dev_cohort()` and cannot access `test_df`. | `src/data/splitter.py`, `src/pipelines/common.py` |
| **2. Repeated CV `train` vs. `val`** | Feature-hash-grouped `StratifiedKFold` across 5 folds $\times$ 5 seeds; identical/conflicting-label feature vectors never straddle fold boundaries. | `src/data/splitter.py` |
| **3. `train_fit` vs. `cal` & Inner CV** | `split_train_calibration_grouped()` and `generate_grouped_cv_folds()` group Optuna inner CV, OOF confident learning, calibrators, and conformal quantiles by feature hash. | `src/data/splitter.py`, `src/models/tuning.py`, `src/noise/confident_learning.py` |

---

## 3. Phase Flow (`P0` $\rightarrow$ `P8`)

```mermaid
flowchart LR
    P0["P0: Audit, Variants & Locked Split Manifest"] --> P1["P1: 7 Baselines (5x5 CV)"]
    P0 --> P2["P2: 5 Leaky Pitfalls Audit"]
    P1 --> P3["P3: Post-hoc Calibration"]
    P3 --> P4["P4: Split/Mondrian Conformal & Selective"]
    P1 --> P5["P5: C3 Ablations + Paired Tests"]
    P4 --> P6["P6: Subgroup Fairness & Trade-offs"]
    P5 --> P7["P7: SHAP Explainability & Stability"]
    P4 --> P8["P8: Once-Only 15% Holdout, LaTeX & Model Card"]
    P6 --> P8
    P7 --> P8
```
