# `cvd-risk-prediction-benchmark`

Leakage-free benchmarking, uncertainty quantification (probability calibration, split/Mondrian conformal prediction, selective prediction), and principled clinical modeling on the Kaggle Cardiovascular Disease dataset (`cardio_train.csv`).

> **Disclaimer:** Research & methodological benchmark only. **NOT for clinical use.**

---

## Repository Layout

```text
├── AGENTS.md                   # Research protocol, integrity rules, and phase gates
├── Makefile                    # `setup`, `lint`, `typecheck`, `test`, `p0`..`p8`, `paper`, `verify`
├── pyproject.toml              # PEP 8 + strict Ruff, mypy, pytest, and CLI entrypoint
├── requirements.txt            # Pinned runtime dependencies (Kaggle/Colab compatible)
├── configs/                    # Single-source-of-truth YAML configs (base, thresholds, models, etc.)
├── data/                       # Download script (`download.sh`); local CSVs gitignored
├── docs/                       # Architecture, data/model cards, metrics, reproducibility, handover
├── figures/                    # 300-dpi figures organized by phase (`p0/`..`p7/`)
├── notebooks/                  # Thin Kaggle/Colab notebook wrapper calling the CLI
├── paper/                      # Final tables/ and figures/ copied by Phase P8
├── results/                    # Provenance-tracked JSON/CSV outputs + manifest.json
├── src/                        # Modular PEP 8 Python package
│   ├── core/                   # Typed YAML config loader, constants, shape helpers, provenance I/O
│   ├── data/                   # Schema-validated loader, RAW/CLEAN variants, grouped splitting
│   ├── features/               # Stateless clinical features & linear/tree sklearn Pipelines
│   ├── models/                 # 7-model registry, ensembles, monotonic GBDT, Optuna tuning
│   ├── uncertainty/            # Platt/Isotonic/Temp/Beta calibration, LAC/APS/Mondrian, selective
│   ├── noise/                  # Fold-safe OOF confident learning (C3-B)
│   ├── evaluation/             # Classification/calibration/DCA/bootstrap, paired tests, subgroups
│   ├── explainability/         # SHAP artifacts, grouped importance, stability & clinical check
│   ├── pipelines/              # Phase orchestrators (`p0_audit` .. `p8_paper_assets`)
│   ├── reporting/              # Cards, LaTeX tables, manifest, phase-specific figures/
│   └── cli.py                  # CLI entrypoint (`p0..p8`, `manifest`, `verify-results`, `all`)
└── tests/                      # Zero-leakage, numerical, manifest, and end-to-end CLI tests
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
make p4
# P8 touches the one-shot locked test set; confirm explicitly:
.venv/bin/python -m src.cli p8 --confirm-holdout --bootstrap 10000
# Hash and verify every result/paper artifact:
make manifest
make verify
```

`p1 --tune` uses a group-hash-disjoint 20% tuning cohort and never tunes on the
outer-CV evaluation rows. `p1 --scaler-sensitivity` compares the scalers declared in
`models.yaml`. P3/P4/P6 iterate over all configured seeds (default 5). See
`docs/ARCHITECTURE.md`, `docs/METRICS.md`, `docs/REPRODUCIBILITY.md`,
`docs/HANDOVER.md`, and `docs/PROTOCOL_CHANGELOG.md` for the exact split contract,
metric definitions, run order, handover map, and protocol changes.

## Phase Implementation Status

The checkboxes below describe implemented code paths, not completed benchmark runs.
P8 now refuses to access the holdout unless P0-P7 artifacts are present, provenance-
consistent, and include the full tuned P1 plan. Inspect `results/` and run
`python -m src.cli verify-results` before treating any outputs as paper results.

- [x] **P0:** EDA, Data Audit, Variant Summary, Locked 85/15 Holdout Manifest, Data Card
- [x] **P1:** 7-Model Baseline Registry + Soft-Voting Ensemble, Shared-Budget Tuning, 5x5 CV
- [x] **P2:** Factorial Pitfall Audit with seed-level CIs, overlap counts, and CI-derived verdicts
- [x] **P3:** Platt, Isotonic, Temperature & Beta Calibration + MCE/Slope/Intercept, 5 seeds
- [x] **P4:** LAC & APS, Mondrian with small-group fallback, MAPIE parity, selective rankings
- [x] **P5:** C3-A/B Ablations + random-weight control + noise injection + TOST
- [x] **P6:** Subgroup Fairness (Equalized-Odds Gap, Group ECE, Coverage Trade-off), 5 seeds
- [x] **P7:** SHAP Global/Grouped/Beeswarm/Dependence/Waterfall, Permutation Importance, Stability
- [x] **P8:** One-Shot Holdout (confirmed), Bootstrap CIs, DeLong/McNemar, DCA, LaTeX Tables, Model Card, Manifest/Verify
