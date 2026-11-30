# Reproducibility guide

## 1. Environment

```bash
uv sync --frozen --all-groups   # or: make setup
```

The lockfile (`uv.lock`) pins every dependency. CI uses the same command.
Python 3.12 is required.

## 2. Data

```bash
bash data/download.sh
```

Raw CSVs are gitignored. Tests that need the real 70k cohort skip automatically when
`data/cardio_train.csv` is absent; synthetic CLI tests still run.

## 3. Canonical run order

```bash
python -m src.cli p0
python -m src.cli p1 --tune --scaler-sensitivity
python -m src.cli p2
python -m src.cli p3
python -m src.cli p4
python -m src.cli p5
python -m src.cli p6
python -m src.cli p7
python -m src.cli p8 --confirm-holdout --bootstrap 10000
python -m src.cli manifest
python -m src.cli verify-results
```

`make p0` … `make p7` are thin wrappers. `make all` deliberately stops at P7; the
locked holdout is a one-shot resource and must be consumed explicitly with
`make paper` (P8 → manifest → verify).

P8 is a strict gate: it requires non-empty P0-P7 artifacts produced with the same
configuration and Git state, and a tuned P1 run covering the configured variants,
features, models, seeds, folds, and scaler sensitivity. It fails before reading the
dataset's locked test rows if any prerequisite is missing or stale. Once a P8 run
starts, a lock prevents rerunning P8 or regenerating the holdout with P0.

## 4. Holdout policy

- 15% test rows are locked before any preprocessing, by an 11-feature hash manifest.
- P0–P7 read only the 85% dev cohort.
- P8 requires `--confirm-holdout`, re-verifies the RAW manifest fingerprint, and is
  the only phase that reads the test cohort.
- Never tune, calibrate, select features, or choose a conformal quantile on test.
- `python -m src.cli all` runs P0-P7 only. Run P8 separately with explicit
  confirmation after reviewing the completed upstream artifacts.
- `all` and `make all` run tuned P1 with scaler sensitivity by default. Use
  `--no-tune` or `--no-scaler-sensitivity` only for exploratory runs, which P8 will
  reject.

## 5. Split contract inside each dev fold

```
dev fold train
├── fit_df   55%  model fit
├── cal_df   20%  calibrator fit
└── conf_df  25%  conformal quantile q_hat
```

All three partitions are group-hash-disjoint. The same contract is used by P4, P6,
and P8. P1 additionally reserves 20% of dev for tuning, disjoint from the 80% used
for outer repeated CV.

## 6. Outputs

```text
results/
├── p0_audit/            audit_summary.json, variant_summary.csv, split_manifest.json
├── p1_baselines/        per-fold metrics, summary, tuned params
├── p2_pitfalls/         per-fold + summary + verdicts
├── p3_calibration/      calibration, DCA, subgroup reliability
├── p4_conformal/        split/Mondrian/label-conditional/selective
├── p5_c3_ablations/     ablations, control, noise injection, TOST
├── p6_subgroups/        subgroup metrics, fairness gaps, coverage trade-off
├── p7_explainability/   SHAP, grouped importance, permutation, stability
├── p8_paper_tables/     main/calibration/conformal/subgroup tables
├── manifest.json        hashes, versions, git state, protocol
paper/
├── tables/              final .tex/.csv copies
└── figures/             300-dpi figures
```

Every JSON artifact carries `provenance` (UTC timestamp, git hash, dirty flag,
seed, config hash). The manifest additionally records dataset SHA-256, package
versions, and SHA-256 for every result/paper artifact.

## 7. Verification

```bash
python -m src.cli verify-results
```

Exit code 0 means every hashed artifact is present and unchanged. A dirty git tree
is allowed for exploratory runs but must be recorded; paper numbers require a clean
commit.

## 8. Known non-determinism

- LightGBM/XGBoost/CatBoost may vary slightly across CPU thread counts; timing
  columns are informative only.
- SHAP `summary_plot` uses NumPy's global RNG for beeswarm jitter; importance
  rankings are stable, point positions in the plot are not.
- Bootstrap CIs are seeded; changing `--bootstrap` changes Monte Carlo noise only.
