# Handover notes

## 0. Handover readiness checklist

| Area | Status | Evidence / caveat |
|---|---|---|
| Style & formatting | ✅ | `ruff check` + `ruff format --check` clean |
| Static types | ✅ | `mypy src` clean (79 modules) |
| Tests | ✅ | 55 pass, 10 data-dependent tests skip without the Kaggle CSV; synthetic P0-P8 smoke passes |
| Dead code | ✅ | AST scan finds no unreferenced top-level functions/classes |
| Module size | ✅ | All non-config modules ≤ 385 lines; P2/P4/P5/P8 helpers extracted |
| CI | ⚠️ | CI workflow is not present on the current branch |
| Reproducibility | ✅ | `manifest` + `verify-results`, dataset SHA-256, package versions |
| P0 artifacts | ⚠️ | Existing outputs are from an older commit/protocol and must be regenerated |
| Full paper runs | ⚠️ | P1–P7 not yet run at full 5×5 budget; P8 holdout **not consumed** |
| Optional SMOTE | ⚠️ | `imbalanced-learn` not installed; arm is honestly labelled random oversampling |
| Planning docs | ✅ | Superseded plans archived under `docs/archive/`; marked **not citable** |

**Verdict:** ready for a team to take ownership and run the full benchmark. It is
**not** ready to submit paper numbers until P1–P8 are executed on a clean commit
and the manifest verifies.

## 1. Current status (2026-11-30)

- **Code quality:** `make lint`, `make typecheck`, `make test` are green (55 passed,
  10 skipped because the Kaggle CSV is absent).
- **Synthetic integration:** all phase entry points P0-P8 execute in the isolated
  smoke test; this is not a real-data benchmark run.
- **P0:** checked-in outputs have old provenance and require regeneration on the
  intended dataset/config.
- **P1–P7:** code paths implemented and smoke-tested; not yet run at full 5×5 budget
  for paper reporting.
- **P8:** implemented, but the real holdout has **not** been consumed. Run it once,
  deliberately, after P0-P7 artifacts and tuned P1 plan pass the new preflight.
- **Manifest/verify:** implemented and exercised on the synthetic end-to-end test.

## 2. What is safe to change

| Area | Rule |
|---|---|
| Split contract | Never change without updating `docs/PROTOCOL_CHANGELOG.md`, config hash, and leakage tests. |
| Holdout manifest | Never regenerate after P8 has run; archive the old results instead. |
| Feature sets | Add new sets; do not mutate `engineered` in place. |
| Metrics | Add columns; do not silently redefine existing ones. |
| Tables | P8 table names/labels are referenced by paper drafts; announce renames. |

## 3. Ownership map

| Path | Responsibility |
|---|---|
| `src/core/` | Typed config, constants, I/O, provenance, logging |
| `src/data/` | Loading, variants, audit, hash grouping, holdout, CV/partitions |
| `src/features/` | Clinical features and fold-safe preprocessing |
| `src/models/` | Estimators, monotonic GBDT, ensembles, Optuna tuning |
| `src/evaluation/` | Classification, calibration, DCA, significance, bootstrap, subgroups |
| `src/uncertainty/` | Calibrators, LAC/APS, Mondrian, selective prediction |
| `src/noise/` | Confident-learning weights |
| `src/explainability/` | SHAP artifacts, grouped importance, stability |
| `src/reporting/` | Tables, cards, figures, manifest |
| `src/pipelines/` | Phase orchestrators only |
| `configs/` | Single source of truth; validated at load time |
| `tests/` | Leakage, numerical correctness, CLI smoke, manifest |

## 4. Definition of done for a change

1. `make lint` and `make typecheck` pass.
2. `make test` passes; new behaviour has a test.
3. Protocol changes are recorded in `docs/PROTOCOL_CHANGELOG.md`.
4. New result columns are reflected in `src/reporting/` and in `docs/METRICS.md`.
5. `results/manifest.json` is regenerated after the final run and `make verify` passes.

## 5. Known limitations / next work

- Run P1 with the full 5 seeds and `--tune` to produce the paper baseline table.
- Decide whether to pin SMOTE by adding `imbalanced-learn`; until then the
  `smote_before_split` arm is honestly labelled random oversampling.
- P4 uses non-randomized APS (conservative). If randomized APS is added, report
  multiple randomization runs and set-size variance.
- A persistent P8 start lock prevents repeated holdout evaluation and P0 split
  regeneration once P8 begins. A failed P8 after lock creation must be treated as
  holdout consumed.
- SHAP beeswarm jitter is not seed-stable; do not compare point positions across
  runs, only rankings/grouped shares.
- The model card is generated only by P8; do not hand-edit it.
- `docs/archive/RESEARCH_UPGRADE_GUIDE.md` and
  `docs/archive/UPGRADE_IMPLEMENTATION_PLAN.md` are archived planning documents,
  not results. Numbers in them are **not** citable; use
  `docs/PROTOCOL_CHANGELOG.md` for the implemented protocol.

## 6. Do not

- Do not touch `data/final_test` before an approved P8 run.
- Do not tune or calibrate on validation/test rows.
- Do not report a metric produced by a dirty tree as a paper number.
- Do not fill `results/related_work_TEMPLATE.csv` from memory.
- Do not claim “no difference” from a non-significant test without TOST.
