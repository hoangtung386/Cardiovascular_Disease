# `cvd-risk-prediction-benchmark`

Leakage-free benchmarking, uncertainty quantification (probability calibration, split/Mondrian conformal prediction, selective prediction), and principled clinical modeling on the Kaggle Cardiovascular Disease dataset (`cardio_train.csv`).

> **Disclaimer:** Research & methodological benchmark only. **NOT for clinical use.**

---

## Repository Layout

```
├── AGENTS.md                   # Research protocol, integrity rules, and phase gates
├── Makefile                    # `make setup`, `make lint`, `make typecheck`, `make test`, `make p0`, `make all`
├── pyproject.toml              # PEP 8 + strict Ruff, mypy, and pytest configuration
├── requirements.txt              # Pinned Python dependencies (Kaggle/Colab compatible)
├── configs/                    # Declarative YAML configs (`base.yaml`, `clean_thresholds.yaml`)
├── data/                       # Download script (`download.sh`); raw CSVs gitignored
├── dataset/                    # Local dataset directory (gitignored)
├── docs/                       # `ARCHITECTURE.md` and auto-generated `DATA_CARD.md`
├── figures/p0/                 # 300-dpi EDA & anomaly audit figures
├── notebooks/                  # Guidelines for thin Colab/Kaggle wrapper notebooks
├── results/                    # Provenance-tracked P0 outputs & `related_work_TEMPLATE.csv`
├── src/                        # Modular PEP 8 Python package
│   ├── data/                   # Loader, RAW/CLEAN variants, grouped splitting, Data Card, P0 audit
│   ├── features/               # Stateless clinical feature engineering & fold-safe sklearn Pipelines
│   ├── reporting/              # 300-dpi matplotlib plotting routines
│   ├── utils/                  # Seeding, logging, and git/config-stamped I/O
│   └── cli.py                  # Phase CLI entrypoint (`python -m src.cli p0`)
└── tests/                      # Automated zero-leakage, variant, and feature unit tests
```

---

## Developer Quickstart & Quality Gates

```bash
# 1. Create virtual environment & install dependencies
make setup

# 2. Run strict PEP 8 lint, formatting, static types, and unit tests
make lint
make typecheck
make test

# 3. Execute Phase P0 end-to-end (EDA, audit, split manifest, Data Card, figures)
make p0
```

## Phase Status
- [x] **P0:** Clean PEP 8 scaffold, EDA, Data Audit, Locked 85/15 Holdout Manifest, Data Card, Unit Tests
- [ ] **P1–P8:** Ready for engineering handoff at Gate 0 (see [ARCHITECTURE.md](docs/ARCHITECTURE.md))
