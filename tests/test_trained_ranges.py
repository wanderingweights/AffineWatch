"""The pooled training tables by range of rounds (roundview.trained_ranges, GainRounds.trained_by_range).

Synthetic digests always run. The real-data tests read the built gain_rounds.json and the round indexes under the
configured home and skip when they are absent; the fixture test builds tests/make_fixture.py into a temporary folder.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import orjson
import pytest

from affinewatch import config, headtohead
from affinewatch import roundview as RV
from affinewatch.models import GainRounds

ROOT = Path(__file__).resolve().parent.parent
AXIS = list(range(132, 187))


def digest(n: int, rows: list[tuple[str, int, int | None, str, str, list[int]]]) -> RV.RoundDigest:
    """A made-up round's digest: one row per scored question (qid, times trained, last trained, the defending
    model's letters, the challenger's letter, its control [passes, answers])."""
    return RV.RoundDigest(
        round=n, uid=1, qid=[r[0] for r in rows], w=[1.0] * len(rows),
        term=[(r[4] == "P") - r[3].count("P") / len(r[3]) for r in rows], cls=["both_fail"] * len(rows),
        marks=[0] * len(rows), d=[r[3] for r in rows], c=[r[4] for r in rows], times=[r[1] for r in rows],
        last=[r[2] for r in rows], ctrl=[r[5] for r in rows])


def rounds_of(spec_rows: dict[int, list]) -> dict[int, RV.RoundDigest]:
    return {n: digest(n, rows) for n, rows in spec_rows.items()}


def made_up() -> dict[int, RV.RoundDigest]:
    """Six rounds; q:old was trained in round 150 and returns in 176, 178 and 180; q:new is never trained on."""
    out: dict[int, list] = {}
    for n in (140, 150, 160, 176, 178, 180):
        rows = [("q:new", 0, None, "PF", "P", [1, 2])]
        if n >= 176:
            rows.append(("q:old", 1, 150, "PP", "F", [1, 4]))
        out[n] = rows
    return rounds_of(out)


# ---------------------------------------------------------------------------------------------------------------
# Spans


def test_range_spans() -> None:
    assert {s: RV.range_span(s, AXIS) for s in RV.RANGES} == {
        "last10": (177, 186), "last30": (157, 186), "163-": (163, 186), "175-": (175, 186), "all": (132, 186)}
    assert RV.range_span("163-", list(range(170, 187))) is None  # its start is before the build's first round
    assert RV.range_span("last30", list(range(170, 187))) is None  # 17 rounds: no last 30
    assert RV.range_span("175-", [170, 174, 176, 180]) == (176, 180)  # from the first round at or after 175
    assert RV.range_span("200-", AXIS) is None
    assert RV.range_span("all", []) is None
    with pytest.raises(ValueError):
        RV.range_span("since163", AXIS)


# ---------------------------------------------------------------------------------------------------------------
# The same function, over only the rounds of the range


def test_all_equals_the_whole_window() -> None:
    dgs = made_up()
    rounds = sorted(dgs)
    whole = RV.pooled_cells(dgs[n] for n in rounds)
    ranges = RV.trained_ranges(dgs, rounds, AXIS)
    a = ranges["all"]
    assert (a.trained_pooled, a.trained_recency, a.trained_times) == whole
    assert (a.first, a.last, a.rounds) == (132, 186, 6)
    reused = RV.trained_ranges(dgs, rounds, AXIS, whole=whole)
    assert reused == ranges


def test_history_is_not_cut_by_the_range() -> None:
    dgs = made_up()
    rng = RV.trained_ranges(dgs, sorted(dgs), AXIS, specs=("175-",))["175-"]
    assert (rng.first, rng.last, rng.rounds) == (175, 186, 3)
    once = next(b for b in rng.trained_times if b.times == 1)
    assert once.n == 3  # q:old trained in round 150, before the range: still trained once in rounds 176, 178, 180
    assert once.paired is not None and once.paired.before == pytest.approx(0.25)  # its record before training
    old = next(c for c in rng.trained_recency if c.recency == "old")  # 176 - 150 = 26 rounds since its training
    assert old.n == 3
    never = next(b for b in rng.trained_times if b.times == 0)
    assert never.n == 3  # q:new in the three rounds of the range only


def test_thin_cells_have_no_range() -> None:
    dgs = made_up()
    two = RV.trained_ranges(dgs, sorted(dgs), [176, 177, 178], specs=("all",))["all"]  # rounds 176 and 178 only
    once = next(b for b in two.trained_times if b.times == 1)
    assert once.n == 2 and once.lift is not None and once.lift_se is None and once.gain_se is None
    assert once.defender_rate.lo is None and once.defender_rate.hi is None and once.defender_rate.value == 1.0
    three = RV.trained_ranges(dgs, sorted(dgs), AXIS, specs=("175-",))["175-"]
    once = next(b for b in three.trained_times if b.times == 1)
    assert once.lift_se is not None and once.defender_rate.lo is not None  # three rounds: a range


# ---------------------------------------------------------------------------------------------------------------
# Real data


@pytest.fixture(scope="module")
def built() -> GainRounds:
    path = config.DIST / "data" / "gain_rounds.json"
    if not path.exists():
        pytest.skip("data/gain_rounds.json is not built")
    g = GainRounds.model_validate_json(path.read_bytes())
    if not g.trained_by_range:
        pytest.skip("the built gain_rounds.json predates trained_by_range")
    return g


def test_real_all_equals_the_top_level_tables(built: GainRounds) -> None:
    a = built.trained_by_range["all"]
    assert a.trained_times == built.trained_times
    assert a.trained_recency == built.trained_recency
    assert a.trained_pooled == built.trained_pooled
    assert set(built.trained_by_range) <= set(RV.RANGES)


def slow_buckets(first: int, last: int, rounds: set[int]) -> dict[int, list[int]]:
    """times -> [question-rounds, the defending model's passes, its answers] of the default challengers' scored
    questions in rounds first..last, read straight from the round indexes (the own file left out, times capped at 3,
    -3 every times trained on at least once)."""
    out: dict[int, list[int]] = {}
    for n in range(first, last + 1):
        path = RV.index_path(n)
        if n not in rounds or not path.exists():
            continue
        d = orjson.loads(path.read_bytes())
        c = next((x for x in d.get("challengers") or [] if x["uid"] == d.get("default_uid")), None)
        if c is None:
            continue
        letters, won = c.get("letters", ""), c.get("role", "entry") == "winner"
        for q in d["questions"]:
            mark = letters[q["pos"]] if q["pos"] < len(letters) else RV.NO_ANSWER
            if q.get("easy") or RV.NO_ANSWER in q["d"] or mark == RV.NO_ANSWER or headtohead.kind(mark, q["d"]) is None:
                continue
            if won and (q.get("file") or {}).get("rows"):
                continue  # the challenger's own file
            t = min(q.get("trained_before", 0), RV.TRAINED_TOP)
            p, a = q["d"].count("P"), sum(x in "PFC" for x in q["d"])
            for key in (t, -3) if t else (0,):
                b = out.setdefault(key, [0, 0, 0])
                b[0] += 1
                b[1] += p
                b[2] += a
    return out


def test_real_preset_recounted_slowly_from_the_round_indexes(built: GainRounds) -> None:
    rng = built.trained_by_range.get("175-")
    if rng is None:
        pytest.skip("the build starts after round 175")
    want = slow_buckets(rng.first, rng.last, {r.round for r in built.rounds})
    got = {b.times: [b.n, *b.defender] for b in rng.trained_times}
    assert got == want
    early = 0  # questions trained before the range starts, counted as trained in it
    for n in range(rng.first, rng.last + 1):
        path = RV.index_path(n)
        if path.exists():
            qs = orjson.loads(path.read_bytes())["questions"]
            early += sum(1 for q in qs if q.get("trained_before") and (q.get("trained_last") or rng.first) < rng.first)
    assert early > 0
    assert any(c.recency == "old" and c.n > 0 for c in rng.trained_recency)  # last trained 21+ rounds before


def test_fixture_carries_the_ranges(tmp_path: Path) -> None:
    if not (ROOT / "seed" / "new").is_dir() and not (ROOT / "seed" / "plan_dl").is_dir():
        pytest.skip("fixture needs seed/ round files (not shipped)")
    out = tmp_path / "fx"
    subprocess.run([sys.executable, str(ROOT / "tests" / "make_fixture.py"), "--out", str(out)], check=True,
                   capture_output=True, cwd=ROOT)
    g = GainRounds.model_validate_json((out / "data" / "gain_rounds.json").read_bytes())
    assert "all" in g.trained_by_range and set(g.trained_by_range) <= set(RV.RANGES)
    a = g.trained_by_range["all"]
    assert (a.trained_times, a.trained_recency, a.trained_pooled) == (g.trained_times, g.trained_recency,
                                                                       g.trained_pooled)
