"""The pages show the whole stored text of an answer: the question page's full-text panel and the round page's lanes (runs
tools/check_full.py in a headless browser).

Skips cleanly when the headless shell, node, dist/ or the full-text files are absent.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))

import check_full  # noqa: E402


def test_the_pages_show_the_whole_stored_text() -> None:
    root = ROOT / "dist"
    if not check_full.CHROME.exists():
        pytest.skip("headless shell not installed")
    if not (root / "data" / "core.json").exists():
        pytest.skip("dist/ is not built")
    if not (root / "data" / "full" / "index.json").exists():
        pytest.skip("dist/data/full/ has no index.json yet")
    try:
        errs = check_full.run(root, check_full.CHROME)
    except check_full.CannotRun as e:
        pytest.skip(str(e))
    assert not errs, "\n".join(errs)
