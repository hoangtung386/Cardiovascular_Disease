"""Figure infrastructure shared by all phase plotters."""

from __future__ import annotations

from typing import TYPE_CHECKING

import matplotlib as mpl
import matplotlib.pyplot as plt

if TYPE_CHECKING:
    from pathlib import Path

mpl.use("Agg")

__all__ = ["save_figure"]

DPI = 300


def save_figure(fig: mpl.figure.Figure, out_path: Path, *, dpi: int = DPI) -> str:
    """Apply tight layout, save at ``dpi``, close the figure, and return its path."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)
    return str(out_path)
