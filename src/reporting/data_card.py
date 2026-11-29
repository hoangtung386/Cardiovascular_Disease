"""Markdown Data Card renderer driven strictly by P0 audit outputs."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pandas as pd

if TYPE_CHECKING:
    from pathlib import Path


def format_dataframe_markdown(df: pd.DataFrame) -> str:
    """Format a DataFrame as a GitHub-flavored markdown table."""
    cols = list(df.columns)
    header = "| " + " | ".join(str(c) for c in cols) + " |"
    sep = "| " + " | ".join("---" for _ in cols) + " |"
    lines = [header, sep]
    for row in df.itertuples(index=False, name=None):
        cells = ["-" if pd.isna(v) else str(v) for v in row]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def render_data_card(
    *,
    anomaly_summary: dict[str, Any],
    sensitivity_df: pd.DataFrame,
    numeric_summary_df: pd.DataFrame,
    manifest_info: dict[str, Any],
    correlations: dict[str, float],
    output_path: Path,
) -> None:
    """Render ``docs/DATA_CARD.md`` from verified P0 computation outputs."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sens_md = format_dataframe_markdown(sensitivity_df)
    num_md = format_dataframe_markdown(numeric_summary_df)
    corr_lines = "\n".join(f"| `{k}` | {v:+.4f} |" for k, v in correlations.items())

    bal = anomaly_summary["target_balance"]
    bp_b = anomaly_summary["ap_hi_lt_ap_lo_breakdown"]
    bounds = anomaly_summary["thresholds_used"]

    clean_row = sensitivity_df.loc[sensitivity_df["variant"] == "CLEAN"].iloc[0]
    kept_rate_pct = float(clean_row["cardio_rate_kept"]) * 100.0
    removed_rate_pct = float(clean_row["cardio_rate_removed"]) * 100.0
    raw_rows = int(
        sensitivity_df.loc[sensitivity_df["variant"] == "RAW", "rows_kept"].iloc[0]
    )

    lines = [
        "# Data Card: Kaggle Cardiovascular Disease (`cardio_train.csv`)",
        "",
        "> Generated automatically by Phase P0 (`python -m src.cli p0`).",
        "> Every metric below is computed directly from the dataset.",
        "",
        "## 1. Dataset Overview & Balance",
        (
            f"- **Original Shape:** `{anomaly_summary['n_rows_original']:,}` rows "
            f"$\\times$ `{anomaly_summary['n_cols_original']}` columns "
            f"(`;`-delimited, `{anomaly_summary['n_nulls_original']}` nulls)."
        ),
        (
            "- **Target (`cardio`) Balance (Original):** "
            f"`{bal['negative_pct']:.2f}%` negative (`{bal['n_negative']:,}`) vs. "
            f"`{bal['positive_pct']:.2f}%` positive (`{bal['n_positive']:,}`)."
        ),
        (
            "- **Exact Duplicates (with `id`):** "
            f"`{anomaly_summary['exact_duplicates_with_id']}`"
        ),
        (
            "- **Exact Duplicates (dropping `id`):** "
            f"`{anomaly_summary['exact_duplicates_without_id']}` "
            f"(removed in `RAW` $\\rightarrow$ `{raw_rows:,}` rows)."
        ),
        (
            "- **Feature-Vector Duplicates (11 input features):** "
            f"`{anomaly_summary['feature_duplicates_without_id_or_target']}` "
            "duplicate rows, including "
            f"**`{anomaly_summary['conflicting_label_feature_groups']}` "
            "conflicting-label pairs "
            f"(`{anomaly_summary['conflicting_label_rows_involved']}` rows)** "
            "with identical features and opposite `cardio` labels."
        ),
        "",
        "## 2. Physiological Anomaly Audit",
        f"- `ap_hi <= 0`: `{anomaly_summary['ap_hi_le_zero']}` rows",
        f"- `ap_lo <= 0`: `{anomaly_summary['ap_lo_le_zero']}` rows",
        f"- `ap_hi == ap_lo`: `{anomaly_summary['ap_hi_eq_ap_lo']}` rows",
        (
            "- `ap_hi < ap_lo` (mutually exclusive decomposition): "
            f"`{anomaly_summary['ap_hi_lt_ap_lo_total']}` rows:"
        ),
        f"  - Negative or zero BP: `{bp_b['negative_or_zero_bp']}`",
        (
            "  - `ap_lo >= 1000` (extra-zero typo): "
            f"`{bp_b['ap_lo_ge_1000_extra_zero_typo']}`"
        ),
        (
            "  - `ap_hi in [1, 25]` (missing-zero typo): "
            f"`{bp_b['ap_hi_1_to_25_missing_zero_typo']}`"
        ),
        f"  - Plausible systolic/diastolic swaps: `{bp_b['plausible_swapped_bp']}`",
        f"  - Other `ap_hi < ap_lo` anomalies: `{bp_b['other_ap_hi_lt_ap_lo']}`",
        (
            f"- `ap_hi` outside `{bounds['ap_hi']}` mmHg: "
            f"`{anomaly_summary['ap_hi_outside_bounds']}`"
        ),
        (
            f"- `ap_lo` outside `{bounds['ap_lo']}` mmHg: "
            f"`{anomaly_summary['ap_lo_outside_bounds']}`"
        ),
        (
            f"- Height outside `{bounds['height']}` cm: "
            f"`{anomaly_summary['height_outside_bounds']}`"
        ),
        (
            f"- Weight outside `{bounds['weight']}` kg: "
            f"`{anomaly_summary['weight_outside_bounds']}`"
        ),
        (f"- Derived BMI outside `[12, 60]`: `{anomaly_summary['bmi_outside_12_60']}`"),
        "",
        "## 3. Variant & Threshold Sensitivity Analysis",
        sens_md,
        "",
        (
            f"> **Caveat:** Rows removed by `CLEAN` exhibit `{removed_rate_pct:.2f}%` "
            f"`cardio=1` prevalence vs. `{kept_rate_pct:.2f}%` in retained rows, "
            "proving physiological entry errors are non-random with respect to CVD. "
            "All downstream phases therefore report `RAW` and `CLEAN` side-by-side."
        ),
        "",
        "## 4. Numeric Feature Distributions (`RAW` vs. `CLEAN`)",
        num_md,
        "",
        "## 5. Univariate Pearson Correlations with `cardio` (`CLEAN` Cohort)",
        "| Feature | Pearson $r$ |",
        "|---|---:|",
        corr_lines,
        "",
        "## 6. Locked 85/15 Holdout Split Manifest (Zero-Leakage Guarantee)",
        (
            "- **Grouping Key:** 11-feature 64-bit hash "
            f"(`StratifiedShuffleSplit`, seed `{manifest_info['seed']}`)."
        ),
        (
            f"- **RAW Dev / Test Counts:** `{manifest_info['raw_n_dev']:,}` dev / "
            f"`{manifest_info['raw_n_test']:,}` test "
            f"(`{manifest_info['raw_test_pct']:.2f}%`)."
        ),
        (
            f"- **CLEAN Dev / Test Counts:** `{manifest_info['clean_n_dev']:,}` dev / "
            f"`{manifest_info['clean_n_test']:,}` test "
            f"(`{manifest_info['clean_test_pct']:.2f}%`)."
        ),
        (
            "- **Target Rate Preservation (`RAW`):** "
            f"Dev `{manifest_info['raw_dev_rate']:.4f}` vs. "
            f"Test `{manifest_info['raw_test_rate']:.4f}`."
        ),
        (
            "- **Target Rate Preservation (`CLEAN`):** "
            f"Dev `{manifest_info['clean_dev_rate']:.4f}` vs. "
            f"Test `{manifest_info['clean_test_rate']:.4f}`."
        ),
        "",
        "## 7. Known Limitations",
        (
            "- Lifestyle indicators (`smoke`, `alco`, `active`) are self-reported "
            "and show weak/paradoxical unadjusted correlations."
        ),
        (
            "- Cholesterol and glucose are coarsely discretized (`1`, `2`, `3`); "
            "medications, HDL/LDL, HbA1c, and ECG features are absent."
        ),
        (
            "- **Intended Use:** Methodological ML benchmarking only — "
            "**NOT for clinical decision-making**."
        ),
        "",
    ]
    output_path.write_text("\n".join(lines), encoding="utf-8")
