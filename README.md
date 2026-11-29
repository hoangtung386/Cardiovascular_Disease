# `cvd-risk-prediction-benchmark`

Leakage-free benchmarking, uncertainty quantification (probability calibration, split/Mondrian conformal prediction, selective prediction), and principled clinical modeling on the Kaggle Cardiovascular Disease dataset (`cardio_train.csv`).

> **Disclaimer:** Research & methodological benchmark only. **NOT for clinical use.**

---

## Repository Layout

```text
├── AGENTS.md                   # Research protocol, integrity rules, and phase gates
├── Makefile                    # `setup`, `lint`, `typecheck`, `test`, `p0`..`p8`, `all`, `clean`
├── pyproject.toml              # PEP 8 + strict Ruff, mypy, pytest, and CLI entrypoint
├── requirements.txt            # Pinned runtime dependencies (Kaggle/Colab compatible)
├── configs/                    # Single-source-of-truth YAML configs (base, thresholds, models, etc.)
├── data/                       # Download script (`download.sh`); local CSVs gitignored
├── docs/                       # `ARCHITECTURE.md`, `DATA_CARD.md`, `MODEL_CARD.md`, `REFACTOR_GUIDE.md`
├── figures/                    # 300-dpi figures organized by phase (`p0/`..`p7/`)
├── notebooks/                  # Thin Kaggle/Colab notebook wrapper calling the CLI
├── results/                    # Provenance-tracked JSON/CSV outputs (`p0_audit/`..`p8_paper_tables/`)
├── src/                        # Modular PEP 8 Python package
│   ├── core/                   # Typed YAML config loader, constants, shape helpers, provenance I/O
│   ├── data/                   # Schema-validated loader, RAW/CLEAN variants, grouped splitting
│   ├── features/               # Stateless clinical features & linear/tree sklearn Pipelines
│   ├── models/                 # 7-model registry, monotonic GBDT (C3-A), grouped Optuna tuning
│   ├── uncertainty/            # Platt/Isotonic/Temp/Beta calibration, LAC/APS/Mondrian, selective
│   ├── noise/                  # Fold-safe OOF confident learning (C3-B)
│   ├── evaluation/             # Classification/calibration metrics, paired tests, subgroup fairness
│   ├── explainability/         # SHAP global importance, cross-seed stability & clinical check
│   ├── pipelines/              # Phase orchestrators (`p0_audit` .. `p8_paper_assets`)
│   ├── reporting/              # Data Card, Model Card, booktabs LaTeX tables, 300-dpi plots
│   └── cli.py                  # Phase CLI entrypoint (`python -m src.cli p0..p8|all`)
└── tests/                      # Automated zero-leakage, calibration, conformal, model & CLI tests
```

---

## Developer Quickstart & Quality Gates

```bash
# 1. Create virtual environment & install locked dependencies
make setup

# 2. Run strict PEP 8 lint, formatting check, static types, and unit tests
make lint
make typecheck
make test

# 3. Execute individual phases or the full reproducible pipeline
make p0
make p1
make all
```

## Phase Implementation Status
- [x] **P0:** EDA, Data Audit, Sensitivity Analysis, Locked 85/15 Holdout Manifest, Data Card
- [x] **P1:** 7-Model Baseline Registry, Linear/Tree Preprocessing, Timed Repeated 5x5 CV
- [x] **P2:** 5 Leaky-Pipeline Pitfall Audits (`split_after_scaling`, `smote_before_split`, etc.)
- [x] **P3:** Platt, Isotonic, Temperature & Beta Calibration + Reliability Diagrams
- [x] **P4:** From-Scratch LAC & Romano APS, Mondrian Conformal, MAPIE Parity, Selective Risk-Coverage
- [x] **P5:** C3-A (Monotonic GBDT) & C3-B (OOF Confident Learning) Ablations + Paired Tests
- [x] **P6:** Subgroup Fairness (Equalized-Odds Gap, Group ECE, Coverage-Set-Size Trade-off)
- [x] **P7:** SHAP Global Importance, Cross-Seed Spearman Stability & Clinical Direction Check
- [x] **P8:** Once-Only Locked 15% Holdout Evaluation, Booktabs LaTeX Tables & Model Card
