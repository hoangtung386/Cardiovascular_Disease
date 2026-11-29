"""Markdown Model Card renderer driven strictly by P1-P8 results."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from pathlib import Path

    import pandas as pd

from src.reporting.data_card import format_dataframe_markdown


def render_model_card(
    *,
    holdout_df: pd.DataFrame,
    hypotheses: dict[str, Any],
    shap_summary_df: pd.DataFrame | None,
    output_path: Path,
) -> None:
    """Render ``docs/MODEL_CARD.md`` from verified Phase P8 & P7 outputs."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    holdout_md = format_dataframe_markdown(holdout_df)

    lines = [
        "# Model Card: Trustworthy CVD Risk Prediction Benchmark",
        "",
        "> Generated automatically by Phase P8 (`python -m src.cli p8`).",
        "> Evaluated once on the locked 15% holdout test cohort.",
        "",
        "## 1. Benchmark Summary & Final Holdout Evaluation",
        holdout_md,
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
            "- **C3 Interpretability vs. Ceiling (`AUC gap <= 0.005`):** "
            f"`{hypotheses.get('c3_auc_gap_vs_best', float('nan')):.4f}` "
            f"(Pass: `{hypotheses.get('auc_within_0_005', False)}`)"
        ),
        "",
    ]

    if shap_summary_df is not None and not shap_summary_df.empty:
        top_shap = shap_summary_df.head(10)[
            ["rank", "feature", "mean_abs_shap", "direction_spearman_r"]
        ]
        lines.extend(
            [
                "## 3. Global SHAP Feature Attribution (Top 10)",
                format_dataframe_markdown(top_shap),
                "",
            ]
        )

    lines.extend(
        [
            "## 4. Intended Use, Ethics & Limitations",
            (
                "- **Intended Use:** Methodological benchmarking of leakage-free "
                "tabular pipelines, post-hoc calibration, and conformal prediction. "
                "**NOT for clinical diagnosis, triage, or treatment.**"
            ),
            (
                "- **Dataset Limits:** Self-reported lifestyle covariates (`smoke`, "
                "`alco`, `active`), discretized biomarkers (`cholesterol`, `gluc`), "
                "missing medication/ECG/HDL-LDL history, and 17 conflicting-label "
                "feature pairs cap the honest AUC ceiling."
            ),
            (
                "- **Subgroup Caveat:** Blood-pressure and age subgroups show "
                "distinct prevalence and error profiles; Mondrian conformal sets "
                "mitigate coverage disparity at the cost of larger sets for "
                "borderline strata."
            ),
            "",
        ]
    )
    output_path.write_text("\n".join(lines), encoding="utf-8")
