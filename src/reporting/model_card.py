"""Markdown Model Card renderer driven strictly by P1-P8 results."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from pathlib import Path

    import pandas as pd

from src.reporting.data_card import format_dataframe_markdown

__all__ = ["render_model_card"]

_LIMITATIONS = (
    "Self-reported lifestyle covariates (`smoke`, `alco`, `active`) are noisy and "
    "subject to social-desirability bias.",
    "Cholesterol and glucose are coarse 1/2/3 tiers; medications, HDL/LDL, HbA1c, "
    "ECG, and prior events are absent.",
    "Blood pressure is rounded at measurement time and contains entry errors; "
    "CLEAN removes disproportionately high-risk rows, so RAW/CLEAN must be shown "
    "side by side.",
    "The target `cardio` is a binary screening label, not adjudicated incident "
    "disease; label noise caps the honest AUC around 0.80.",
    "Conformal coverage is valid only under exchangeability; temporal or "
    "site-shift deployment invalidates the guarantee.",
    "Group-conditional (Mondrian) coverage may require larger prediction sets for "
    "small strata; this is a fairness/size trade-off, not a defect.",
    "This model is a methodological benchmark and must **not** be used for "
    "clinical diagnosis, triage, or treatment.",
)


def render_model_card(
    *,
    holdout_df: pd.DataFrame,
    hypotheses: dict[str, Any],
    shap_summary_df: pd.DataFrame | None,
    conformal_df: pd.DataFrame | None = None,
    subgroup_df: pd.DataFrame | None = None,
    dca_df: pd.DataFrame | None = None,
    calibration_df: pd.DataFrame | None = None,
    output_path: Path,
) -> None:
    """Render ``docs/MODEL_CARD.md`` from verified Phase P8/P7 outputs."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    lines = [
        "# Model Card: Trustworthy CVD Risk Prediction Benchmark",
        "",
        "> Generated automatically by Phase P8 "
        "(`python -m src.cli p8 --confirm-holdout`).",
        "> Evaluated once on the locked 15% holdout test cohort.",
        "",
        "## 1. Benchmark Summary & Final Holdout Evaluation",
        format_dataframe_markdown(holdout_df),
        "",
        "## 2. Stretch Hypothesis Verification",
        (
            "- **C2-a Calibration Target (`ECE < 0.02`):** "
            f"`{hypotheses.get('calibrated_ece', float('nan')):.4f}` "
            f"(Pass: `{hypotheses.get('ece_lt_0_02', False)}`)"
        ),
        (
            "- **C2-b Mondrian Group Coverage Gap (`< 2.0 pp` at 90% coverage):** "
            f"`{hypotheses.get('mondrian_coverage_gap_pp', float('nan')):.2f} pp` "
            f"(Pass: `{hypotheses.get('coverage_gap_lt_2pp', False)}`)"
        ),
        (
            "- **C1 Best Locked-Holdout AUC:** "
            f"`{hypotheses.get('best_candidate_auc', float('nan')):.4f}` "
            "(compare against the honest ~0.80 ceiling, not leaky literature)."
        ),
        "",
    ]

    if calibration_df is not None and not calibration_df.empty:
        lines.extend(
            [
                "## 3. Holdout Calibration",
                format_dataframe_markdown(calibration_df),
                "",
            ]
        )

    if conformal_df is not None and not conformal_df.empty:
        columns = [
            column
            for column in (
                "variant",
                "model",
                "group_axis",
                "group_value",
                "target_coverage",
                "coverage",
                "mean_set_size",
                "status",
            )
            if column in conformal_df.columns
        ]
        lines.extend(
            [
                "## 4. Holdout Conformal Coverage",
                (
                    "Marginal and Mondrian prediction sets at the smallest configured "
                    "coverage target. `fallback_marginal` marks groups below the "
                    "minimum calibration size."
                ),
                format_dataframe_markdown(conformal_df[columns].head(30)),
                "",
            ]
        )

    if subgroup_df is not None and not subgroup_df.empty:
        columns = [
            column
            for column in (
                "group_axis",
                "group_value",
                "n_rows",
                "auc",
                "ece",
                "tpr",
                "fpr",
            )
            if column in subgroup_df.columns
        ]
        lines.extend(
            [
                "## 5. Holdout Subgroup Audit",
                format_dataframe_markdown(subgroup_df[columns].head(30)),
                "",
            ]
        )

    if dca_df is not None and not dca_df.empty:
        operating = dca_df[dca_df["threshold"].between(0.19, 0.21)]
        if not operating.empty:
            lines.extend(
                [
                    "## 6. Clinical Utility (Net Benefit at threshold 0.20)",
                    format_dataframe_markdown(
                        operating[
                            [
                                "model",
                                "net_benefit_model",
                                "net_benefit_all",
                                "net_benefit_none",
                            ]
                        ]
                    ),
                    "",
                ]
            )

    if shap_summary_df is not None and not shap_summary_df.empty:
        top_shap = shap_summary_df.head(10)[
            ["rank", "feature", "mean_abs_shap", "direction_spearman_r"]
        ]
        lines.extend(
            [
                "## 7. Global SHAP Feature Attribution (Top 10)",
                format_dataframe_markdown(top_shap),
                "",
            ]
        )

    lines.extend(
        [
            "## 8. Intended Use, Ethics & Limitations",
            (
                "- **Intended Use:** Methodological benchmarking of leakage-free "
                "tabular pipelines, post-hoc calibration, and conformal prediction. "
                "**NOT for clinical diagnosis, triage, or treatment.**"
            ),
            *[f"- {item}" for item in _LIMITATIONS],
            "",
        ]
    )
    output_path.write_text("\n".join(lines), encoding="utf-8")
