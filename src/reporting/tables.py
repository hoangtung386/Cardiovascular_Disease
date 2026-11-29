"""Publication-grade CSV and LaTeX (booktabs) table exporters (Phase P8)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pandas as pd

from src.core.io import save_dataframe_csv

if TYPE_CHECKING:
    from pathlib import Path


def _escape_latex(text: str) -> str:
    return (
        text.replace("\\", "\\textbackslash{}")
        .replace("_", "\\_")
        .replace("%", "\\%")
        .replace("&", "\\&")
    )


def dataframe_to_latex(
    df: pd.DataFrame,
    *,
    caption: str,
    label: str,
    float_precision: int = 4,
) -> str:
    """Format a DataFrame as a standalone ``booktabs`` LaTeX table."""
    col_specs: list[str] = []
    for col in df.columns:
        is_num = pd.api.types.is_numeric_dtype(df[col])
        col_specs.append("r" if is_num else "l")

    headers = " & ".join(_escape_latex(str(col)) for col in df.columns)
    rows_tex: list[str] = []
    for row in df.itertuples(index=False, name=None):
        cells: list[str] = []
        for val in row:
            if pd.isna(val):
                cells.append("--")
            elif isinstance(val, (float,)):
                cells.append(f"{val:.{float_precision}f}")
            else:
                cells.append(_escape_latex(str(val)))
        rows_tex.append(" & ".join(cells) + " \\\\")

    lines = [
        "\\begin{table}[htbp]",
        "\\centering",
        f"\\caption{{{_escape_latex(caption)}}}",
        f"\\label{{{label}}}",
        f"\\begin{{tabular}}{{{''.join(col_specs)}}}",
        "\\toprule",
        f"{headers} \\\\",
        "\\midrule",
        *rows_tex,
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table}",
        "",
    ]
    return "\n".join(lines)


def save_paper_table(
    df: pd.DataFrame,
    *,
    csv_path: Path,
    tex_path: Path,
    caption: str,
    label: str,
    float_precision: int = 4,
) -> tuple[Path, Path]:
    """Persist both CSV and booktabs LaTeX versions of a paper table."""
    save_dataframe_csv(df, csv_path)
    tex_path.parent.mkdir(parents=True, exist_ok=True)
    tex_content = dataframe_to_latex(
        df, caption=caption, label=label, float_precision=float_precision
    )
    tex_path.write_text(tex_content, encoding="utf-8")
    return csv_path, tex_path
