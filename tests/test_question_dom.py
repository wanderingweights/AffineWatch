"""Every question id the page links to opens a card (runs tools/check_question.py in a headless browser).

Skips cleanly when the headless shell, dist/ or dist/data/q/ is absent.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))

import check_full  # noqa: E402
import check_question  # noqa: E402


def test_every_question_link_opens_a_card() -> None:
    root = ROOT / "dist"
    if not check_full.CHROME.exists():
        pytest.skip("headless shell not installed")
    if not (root / "data" / "core.json").exists():
        pytest.skip("dist/ is not built")
    if not (root / "data" / "q").exists():
        pytest.skip("dist/data/q/ has no question cards yet")
    try:
        errs = check_question.run(root, check_full.CHROME)
    except check_full.CannotRun as e:
        pytest.skip(str(e))
    assert not errs, "\n".join(errs)
