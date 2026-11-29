"""Guard tests for the one-shot locked holdout."""

from __future__ import annotations

import pytest

from src.pipelines.p8_paper_assets import run_p8_paper_assets


def test_p8_requires_explicit_holdout_confirmation() -> None:
    """P8 must refuse to touch the locked test set without explicit confirmation."""
    with pytest.raises(RuntimeError, match="confirm-holdout"):
        run_p8_paper_assets(confirm_holdout=False)
