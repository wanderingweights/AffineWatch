"""site/js/topics.js under node: the short topic list of the charts that draw topics over time."""

from __future__ import annotations

import json
import math
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
TOPICS_JS = ROOT / "site" / "js" / "topics.js"
ORDER = ["algebra", "number_theory", "geometry", "combinatorics", "probability_statistics", "calculus_analysis",
         "linear_algebra", "logic_other"]
LABELS = {"algebra": "Algebra", "number_theory": "Number theory", "geometry": "Geometry", "combinatorics": "Combinatorics",
          "probability_statistics": "Probability and statistics", "calculus_analysis": "Calculus and analysis",
          "linear_algebra": "Linear algebra", "logic_other": "Logic and other"}

pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")


def run(expr: str) -> object:
    script = f"import * as T from {json.dumps(TOPICS_JS.as_uri())};\nconsole.log(JSON.stringify({expr}));\n"
    out = subprocess.run(["node", "--input-type=module", "-e", script], capture_output=True, text=True, check=True, cwd=ROOT)
    return json.loads(out.stdout)


def test_short_list_keeps_the_data_order_and_adds_other() -> None:
    order = json.dumps(ORDER)
    assert run(f"T.topicIds({order}, false)") == ["algebra", "number_theory", "geometry", "combinatorics", "other"]
    assert run(f"T.topicIds({order}, true)") == ORDER
    assert run('T.topicIds(["geometry", "algebra"], false)') == ["geometry", "algebra"]  # nothing else: no "other"
    assert run(f"T.otherTopics({order})") == ORDER[4:]
    assert run(f"[T.topicName('other', {json.dumps(LABELS)}), T.topicName('algebra', {json.dumps(LABELS)}), T.topicName('x', null)]") == [
        "Other topics", "Algebra", "x"]
    assert run(f"T.otherNote({order}, {json.dumps(LABELS)})") == (
        "Other topics: probability and statistics, calculus and analysis, linear algebra, logic and other.")


def test_counts_fold_into_other_and_add_up() -> None:
    counts = {"algebra": 357, "number_theory": 297, "geometry": 379, "combinatorics": 462, "probability_statistics": 131,
              "calculus_analysis": 238, "linear_algebra": 76}  # logic_other missing: counts as 0
    short = run(f"T.foldCounts({json.dumps(counts)}, {json.dumps(ORDER)}, false)")
    assert short == {"algebra": 357, "number_theory": 297, "geometry": 379, "combinatorics": 462, "other": 131 + 238 + 76}
    assert sum(short.values()) == sum(counts.values())
    full = run(f"T.foldCounts({json.dumps(counts)}, {json.dumps(ORDER)}, true)")
    assert full == {**counts, "logic_other": 0}


def test_nets_fold_with_root_sum_square() -> None:
    groups = {"algebra": {"n": 10, "net": 0.01, "se": 0.002}, "probability_statistics": {"n": 4, "net": 0.003, "se": 0.003},
              "calculus_analysis": {"n": 6, "net": -0.001, "se": 0.004}}
    short = run(f"T.foldNets({json.dumps(groups)}, {json.dumps(ORDER)}, false)")
    assert set(short) == {"algebra", "other"} and short["algebra"] == groups["algebra"]
    assert short["other"]["n"] == 10 and short["other"]["net"] == pytest.approx(0.002)
    assert short["other"]["se"] == pytest.approx(math.hypot(0.003, 0.004))
    groups["calculus_analysis"]["se"] = None  # a part without a standard error: the sum has none
    assert run(f"T.foldNets({json.dumps(groups)}, {json.dumps(ORDER)}, false)")["other"]["se"] is None
    assert run(f"T.foldNets({json.dumps(groups)}, {json.dumps(ORDER)}, true)") == groups


def test_the_choice_defaults_to_the_short_list_without_storage() -> None:
    assert run("[T.topicsAll(), (T.rememberTopics(true), T.topicsAll()), T.TOPIC_SWITCH.map((o) => o.id)]") == [
        False, False, ["short", "all"]]  # node has no localStorage: the default holds and nothing throws
