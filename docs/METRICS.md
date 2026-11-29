# Metrics reference

All metrics below are computed by `src/evaluation/` and are the only definitions
allowed in paper tables. Values must come from executed code, not hand entry.

## 1. Discrimination and classification

| Metric | Definition | Module |
|---|---|---|
| ROC-AUC | Mann–Whitney U statistic; undefined (NaN) if one class is absent. | `classification.py` |
| Accuracy | Fraction correct at threshold 0.5 unless stated otherwise. | `classification.py` |
| F1 | Harmonic mean of precision and recall for the positive class. | `classification.py` |
| Sensitivity (TPR) | `TP / (TP + FN)`. | `classification.py` |
| Specificity (TNR) | `TN / (TN + FP)`. | `classification.py` |
| Brier score | Mean squared error of predicted probabilities. | `classification.py` |
| Log loss | Binary cross-entropy with labels `[0, 1]`. | `classification.py` |

## 2. Calibration

| Metric | Definition | Notes |
|---|---|---|
| ECE | Weighted mean `|accuracy − confidence|` over bins. | Default: 15 adaptive (equal-mass) bins. |
| MCE | Maximum `|accuracy − confidence|` over bins with ≥ 30 rows. | Adaptive bins; returns NaN if no bin qualifies. |
| Calibration slope | Coefficient `b` in `logit(y) ~ a + b·logit(p̂)`. | Ideal `b = 1`; `<1` over-confident. |
| Calibration intercept | Coefficient `a` in the same logistic regression. | Ideal `a = 0`. |
| Reliability curve | `(mean confidence, empirical rate, n)` per equal-mass bin. | Plotted as reliability diagram. |

## 3. Clinical utility

Decision curve analysis at threshold probability `p_t`:

```
NB_model(p_t) = TP/N − (FP/N) · p_t/(1 − p_t)
NB_all(p_t)   = prevalence − (1 − prevalence) · p_t/(1 − p_t)
NB_none       = 0
```

The dataset is balanced ~50/50, so `treat-all` is unusually strong at low
thresholds. This must be stated when interpreting DCA.

## 4. Conformal prediction

For a target coverage `1 − α` and `n` calibration points:

```
q_level = min(1, ceil((n + 1)(1 − α)) / n)
q_hat   = quantile(scores, q_level, method="lower")
```

- **LAC score:** `1 − p̂(y | x)`.
- **APS score (Romano et al., 2020):** cumulative probability of classes ranked
  above the true class; randomized variant adds `U · p_y`.
- **Coverage:** fraction of test rows whose prediction set contains the true label.
- **Mean set size:** average `|C(x)|`.
- **Singleton rate:** fraction of sets with exactly one class.
- **Mondrian:** separate `q_hat` per group; groups with fewer than
  `min_group_size=50` calibration rows fall back to the marginal `q_hat` and are
  flagged `fallback_marginal`. P4 also reports **label-conditional** coverage
  (`group_axis="label"`), which is diagnostic only and is not used to build sets.
- **APS randomization:** the default is non-randomized APS (`u = 0`), which is
  conservative and never produces empty sets. Do not describe it as the randomized
  Romano APS unless `aps.randomized: true` and multiple randomization runs are
  reported.

## 5. Selective prediction

Confidence rankings: `max_prob`, `margin`, `entropy`, `neg_set_size`, and a
`random` baseline. Reported quantities:

- **Risk@coverage:** error rate among the accepted fraction.
- **Coverage@risk:** largest coverage whose selective risk ≤ target.
- **AURC:** area under the risk–coverage curve (lower is better).
- **Singleton selective risk:** error rate restricted to singleton conformal sets.

## 6. Significance testing

| Test | Use | Module |
|---|---|---|
| Nadeau–Bengio corrected t-test | Paired repeated-CV score differences; SE inflated by `1/n + n_test/n_train`. | `significance.py` |
| Wilcoxon signed-rank | Non-parametric paired differences. | `significance.py` |
| DeLong | Paired ROC-AUC comparison on the same holdout rows. | `significance.py` |
| McNemar | Paired accuracy comparison at a pre-specified threshold. | `significance.py` |
| TOST | Practical equivalence within a pre-specified margin (default 0.005 AUC). | `significance.py` |
| Cluster bootstrap | 95% CI resampling whole seeds, not individual folds. | `significance.py` |
| Stratified holdout bootstrap | 95% CI resampling within each target class; used for P8 headline metrics (10,000 resamples default). | `bootstrap.py` |
| TOST | Practical equivalence within a pre-specified margin (default 0.005 AUC). | `significance.py` |

Do not claim “no difference” from a non-significant Nadeau–Bengio test alone; report
TOST and use “equivalent” only when TOST passes, otherwise “inconclusive”.

## 7. Explainability

- **SHAP** global importance is mean(|SHAP|) across seeds with bootstrap CI.
- **Grouped importance** aggregates collinear features (e.g. `ap_hi`, `ap_lo`, `MAP`,
  `pulse_pressure`) into clinical families; report both raw and grouped views.
- **Permutation importance** is computed on raw clinical columns with ROC-AUC drop
  (10 repeats, 5,000-row cap) as a model-agnostic cross-check.
- **Stability** is Spearman rank correlation plus Jaccard overlap of the top-10
  features across seeds. Do not claim stability from a single seed.
- **Direction check** compares the sign of the feature-value/SHAP Spearman
  correlation with the declared monotonic direction. A mismatch is a finding, not
  something to hide.
