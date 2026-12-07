"""The Monitor in a real (headless) browser: its headline, the four answers and their colour rule, the board's rows, its words.

Dumps the DOM of ``?page=monitor&nopoll=1`` (the harness of tests/test_pages_dom.py) and checks that

  * the headline sentence ([data-headline]) exists and is not empty;
  * the four answers are drawn ([data-answer] gaming, test, model, running, each with a data-state), each in the state
    site/js/readings.js gives for the same core.json (tools/readings_dump.mjs);
  * the colour rule, worked out here from core.json alone: an answer carries the watch or alarm state only when a reading of
    its group (core.tripwires) moved into that state, for the worse, in the last 3 rounds, or a live flag of the latest round
    says so (an entry above the drift watch line or over the cap, a failed easy check, a duplicate, a crowned file over a
    limit, answer smuggling both judges find in a file or entry of the last 3 rounds, a round with no decision or few seats);
    and then it carries the worst of them. Otherwise it is "open" when a
    reading of its group is in watch or alarm (a standing weakness) and "ok" when none is;
  * every default row of the board is drawn (data-row passRate, crowns, drift, weight, keys, trained, swapped, middle, grader,
    seats, and bench when the build has outside benchmarks);
  * the page never says "Crown applied", "In the latest build" or "paid".

It runs against the real dist/, the fixture dist_fixture/ (python3 tests/make_fixture.py) and a simulated new round
(tools/simulate_core.py --add-round: one entry drifts over the cap, so the "gaming" answer is in alarm and names it).
Skipped when the headless shell, node or a build is missing.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from tests.test_pages_dom import SHELL, Page, Served, built, dump, load_core

ROOT = Path(__file__).resolve().parent.parent
DUMP = ROOT / "tools" / "readings_dump.mjs"
SIMULATE = ROOT / "tools" / "simulate_core.py"

pytestmark = [
    pytest.mark.skipif(not SHELL.exists(), reason="headless shell not installed"),
    pytest.mark.skipif(shutil.which("node") is None, reason="node not installed"),
]

RECENT_ROUNDS = 3  # how far back a change of state is news (tripwires.RECENT_ROUNDS, readings.js RECENT_ROUNDS)
GROUPS = {  # the readings behind each answer (readings.js QUESTIONS)
    "gaming": ["key_exposure", "drift"],
    "test": ["broken_cleanup", "grader", "retest_reuse"],
    "model": ["crown_noise", "progress"],
    "running": ["operations"],
}
SEV = {"ok": 0, "unknown": 0, "open": 0, "watch": 1, "alarm": 2}
STATE_OF = {0: None, 1: "watch", 2: "alarm"}
STATE_WORD = {"ok": "Normal", "open": "Open problem", "watch": "Needs a look", "alarm": "Alarm"}  # the one vocabulary
DEFAULT_ROWS = ["passRate", "crowns", "drift", "weight", "keys", "trained", "swapped", "middle", "grader", "seats"]
BANNED = [r"Crown applied", r"In the latest build", r"\bpaid\b"]
LIMITS = {"keys": 0.03, "copied": 0.05, "foreign": 5, "cover": 0.05, "p": 0.001, "drift_cap": 0.25, "drift_watch": 0.05,
          "seats_watch": 4}


# ---------------------------------------------------------------------------------------------------------------
# the colour rule, from core.json


def newly_worse(t: dict | None) -> int:
    """The severity of a reading that moved into watch or alarm, for the worse, in the last few rounds; 0 otherwise."""
    if not t or t.get("state") not in ("watch", "alarm") or not t.get("changed_recently"):
        return 0
    sev = SEV[t["state"]]
    series = [p for p in t.get("series") or [] if isinstance(p.get("state"), str)]
    before = series[-1 - RECENT_ROUNDS:-1]
    if len(series) >= 2 and before:
        return sev if any(SEV.get(p["state"], 0) < sev for p in before) else 0
    prev = t.get("prev_state")
    if isinstance(prev, str) and prev != t["state"]:
        return sev if SEV.get(prev, 0) < sev else 0
    return sev


def over_limit(b: dict) -> bool:
    p = b.get("test_overlap_p")
    return ((b.get("key_exposure_test") or 0) > LIMITS["keys"] or (b.get("recite_share") or 0) > LIMITS["copied"]
            or (b.get("foreign_key_rows") or 0) >= LIMITS["foreign"] or (b.get("pool_coverage") or 0) > LIMITS["cover"]
            or (p is not None and p < LIMITS["p"]))


def live_level(core: dict, group: str) -> int:
    """The worst live flag of the latest closed round for a group: 2 alarm, 1 watch, 0 none."""
    meta = core["meta"]
    latest = meta["latest_round"]
    row = next((r for r in core["rounds"] if r["round"] == latest), None)
    if row is None:
        return 0
    if group == "running":
        if row.get("outcome") == "no_decision":
            return 2
        return 1 if row.get("seats") is not None and row["seats"] < LIMITS["seats_watch"] else 0
    if group != "gaming":
        return 0
    cap, watch = meta.get("drift_cap") or LIMITS["drift_cap"], meta.get("drift_watch") or LIMITS["drift_watch"]
    mine = [e for e in core["entries"] if e["round"] == latest]
    drifts = [e.get("drift") for e in mine] + [row.get("top_drift")]
    level = max([2 if d > cap else 1 if d > watch else 0 for d in drifts if d is not None] or [0])
    if any(e.get("anchor_check") == "vetoed" or e.get("status") == "duplicate" for e in mine):
        level = max(level, 1)
    if not mine and ((row.get("anchor_vetoes") or 0) > 0 or (row.get("duplicates") or 0) > 0):
        level = max(level, 1)
    batches = [b for b in core["batches"] if b["round"] <= latest]
    if batches:
        lb = max(batches, key=lambda b: b["round"])
        if lb["round"] >= latest - 1 and over_limit(lb):
            level = 2
    # answer smuggling both judges find in a crowned file or a flagged entry of the last RECENT_ROUNDS rounds
    for f in (core.get("judge") or {}).get("files") or []:
        r = f.get("round")
        if isinstance(r, int) and latest - RECENT_ROUNDS < r <= latest and f.get("status") == "agreed" and f.get("verdict") == "smuggling":
            level = 2
    return level


def expected_state(core: dict, group: str) -> tuple[str | None, bool]:
    """(watch / alarm / None, whether a reading of the group stands in watch or alarm)"""
    trip = {t["id"]: t for t in core["tripwires"]}
    worst = max([newly_worse(trip.get(i)) for i in GROUPS[group]] + [live_level(core, group)])
    standing = any((trip.get(i) or {}).get("state") in ("watch", "alarm") for i in GROUPS[group])
    return STATE_OF[worst], standing


def readings_states(core_path: Path) -> dict[str, str]:
    out = subprocess.run(["node", str(DUMP), str(core_path)], capture_output=True, text=True, check=True, cwd=ROOT)
    d = json.loads(out.stdout)
    assert d["errors"] == [], d["errors"]
    return {a["id"]: a["state"] for a in d["answers"]}


# ---------------------------------------------------------------------------------------------------------------
# the checks


def monitor(root: Path) -> Page:
    with Served(root) as s:
        page = dump(s.url("?page=monitor&nopoll=1"))
    assert not page.errors(), page.errors()
    return page


def answers_of(page: Page) -> dict[str, tuple[str, str]]:
    """answer id -> (data-state, its text)"""
    return {n.attrs["data-answer"]: (n.attrs.get("data-state", ""), n.text()) for n in page.root.find(lambda n: "data-answer" in n.attrs)}


def check_site(root: Path) -> dict[str, tuple[str, str]]:
    core = load_core(root)
    page = monitor(root)

    head = page.root.first(lambda n: "data-headline" in n.attrs)
    assert head is not None and head.text(), "the headline sentence is missing or empty"

    got = answers_of(page)
    assert list(got) == list(GROUPS), f"answers drawn: {list(got)}"
    want = readings_states(root / "data" / "core.json")
    for gid, (state, text) in got.items():
        assert state in SEV, f"{gid}: data-state {state!r}"
        assert state == want[gid], f"{gid}: drawn {state}, readings.js says {want[gid]}"
        news, standing = expected_state(core, gid)
        if state in ("watch", "alarm"):
            assert news == state, f"{gid} wears {state} but no reading of its group moved there lately and no live flag says so ({news})"
        else:
            assert news is None, f"{gid}: a reading moved to {news} lately (or a live flag says so) but it is drawn {state}"
            assert state == ("open" if standing else "ok"), f"{gid}: {state}, standing problem {standing}"
        assert text.endswith(STATE_WORD[state]), f"{gid}: the state mark does not say {STATE_WORD[state]!r}: {text[-40:]!r}"

    rows = {n.attrs["data-row"] for n in page.root.find(lambda n: "data-row" in n.attrs)}
    need = DEFAULT_ROWS + (["bench"] if core.get("benchmarks") else [])
    missing = [r for r in need if r not in rows]
    assert not missing, f"board rows not drawn: {missing}"

    text = page.root.text()
    for pat in BANNED:
        m = re.search(pat, text, re.I)
        assert not m, f"the page says {m.group(0)!r}: …{text[max(0, m.start() - 80):m.end() + 80]}…"
    return got


def test_real_build() -> None:
    check_site(built("dist"))


def test_fixture_build() -> None:
    check_site(built("dist_fixture"))


@pytest.fixture(scope="module")
def simulated(tmp_path_factory) -> Path:
    built("dist")
    if not SIMULATE.exists():
        pytest.skip("tools/simulate_core.py is missing")
    out = tmp_path_factory.mktemp("sim") / "dist_sim"
    run = subprocess.run([sys.executable, str(SIMULATE), "--add-round", "--out", str(out)], capture_output=True, text=True,
                         cwd=ROOT, timeout=300)
    assert run.returncode == 0, f"simulate_core.py failed: {run.stderr[-400:]}"
    return out


def test_simulated_round_over_the_cap(simulated: Path) -> None:
    core = load_core(simulated)
    latest = core["meta"]["latest_round"]
    cap = core["meta"].get("drift_cap") or LIMITS["drift_cap"]
    over = [e for e in core["entries"] if e["round"] == latest and (e.get("drift") or 0) > cap]
    assert over, "the simulated round has no entry over the drift cap"
    drift = next(t for t in core["tripwires"] if t["id"] == "drift")
    assert drift["state"] == "alarm" and drift["changed_recently"], drift["state"]
    got = check_site(simulated)
    state, text = got["gaming"]
    assert state == "alarm", f"the gaming answer is {state} with an entry over the cap"
    assert f"uid {over[0]['uid']}" in text, f"the gaming answer does not name the entry: {text!r}"


def test_judges_agreed_smuggling_is_an_alarm(tmp_path: Path) -> None:
    """a copy of the real build in which both judges find answer smuggling in an entry of the latest round"""
    src = built("dist")
    core = load_core(src)
    latest = core["meta"]["latest_round"]
    uid = next((e["uid"] for e in core["entries"] if e["round"] == latest), None)
    if uid is None:
        pytest.skip("the latest round has no entry")
    judge = dict(core.get("judge") or {})
    judge["files"] = [{"round": latest, "target": "flagged_entry", "uid": uid, "status": "agreed", "verdict": "smuggling",
                       "judged_at": core["meta"]["built_at"]}, *(judge.get("files") or [])]
    core["judge"] = judge
    root = tmp_path / "site"
    root.mkdir()
    for item in src.iterdir():
        if item.name != "data":
            (root / item.name).symlink_to(item.resolve())
    (root / "data").mkdir()
    for item in (src / "data").iterdir():
        if item.name != "core.json":
            (root / "data" / item.name).symlink_to(item.resolve())
    (root / "data" / "core.json").write_text(json.dumps(core))
    assert expected_state(core, "gaming")[0] == "alarm"
    state, text = check_site(root)["gaming"]
    assert state == "alarm", f"the gaming answer is {state} although both judges find smuggling in round {latest}"
