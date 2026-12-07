"""End-to-end: a new round published on a (simulated) remote reaches the built site with no manual step.

Takes minutes; runs only with AFFINEWATCH_E2E=1. See tools/simulate_new_round.py for what is asserted.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys

import pytest

from affinewatch import config

pytestmark = [
    pytest.mark.e2e,
    pytest.mark.skipif(os.environ.get("AFFINEWATCH_E2E") != "1", reason="set AFFINEWATCH_E2E=1 to run (minutes)"),
    pytest.mark.skipif(not (config.ROOT / "cache/public/pull_index.json").exists(), reason="real cache not populated"),
]


def test_new_round_flows_through() -> None:
    out = subprocess.run([sys.executable, str(config.ROOT / "tools/simulate_new_round.py")], cwd=str(config.ROOT),
                         capture_output=True, text=True, timeout=3600)
    lines = out.stdout.strip().splitlines()
    assert lines, out.stderr
    res = json.loads(lines[-1])
    failed = [c for c in res["checks"] if not c["ok"]]
    assert not failed, "\n".join(f"{c['name']}: {c['detail']}" for c in failed)
    assert out.returncode == 0
    assert res["stage1"]["latest_round"] == res["round"] - 1
    assert res["stage2"]["latest_round"] == res["round"]
    assert res["stage2"]["new_rounds"] == [res["round"]]
    assert not res["stage1"]["seed_opens"] and not res["stage2"]["seed_opens"]
