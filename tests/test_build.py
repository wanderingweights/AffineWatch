"""The assembled site data (dist/data), the tripwire rules, and how a build writes and switches the served tree.

The data tests read the output of a real build and skip when it is absent or is fixture data. The unknown-state tests
build tiles from small hand-made models and always run. The switch tests run whole builds in a temporary home.

The real build moves about 13 times a day. Exact facts are asserted only for closed rounds up to CLOSED (immutable);
anything about "the latest round" is an invariant recomputed from core itself.
"""

from __future__ import annotations

import argparse
import datetime as dt
import fcntl
import functools
import hashlib
import http.server
import json
import math
import os
import re
import statistics
import subprocess
import sys
import threading
import urllib.error
import urllib.request
from pathlib import Path
from types import SimpleNamespace

import pytest

from pydantic import BaseModel, TypeAdapter

from affinewatch import __main__ as cli
from affinewatch import build, catalog, config, estimator, fulltext, metrics_batch, questions, roundview, store, timeline
from affinewatch import tripwires
from affinewatch.judge import topics as judge_topics
from affinewatch.judge.schema import JudgeSummary, QuestionVerdict, Spend, TopicTag
from affinewatch.models import (
    BAND_EDGES,
    BANDS,
    BatchSummary,
    BenchRef,
    Core,
    EntryShard,
    Est,
    FileBands,
    FileMixSide,
    GainRounds,
    Marker,
    Meta,
    PoolRound,
    PrRef,
    QuestionsNow,
    Rate,
    RoleStats,
    RolloutRound,
    RoundIndex,
    Recipe,
    RoundRow,
    RvFile,
    RvFileInfo,
    RvFileQuestion,
    RvQuestion,
    RvTrainRow,
    Shard,
    StageRecipe,
    band_of,
)

CORE_PATH = config.DIST / "data" / "core.json"
EX_DIR = config.DIST / "data" / "ex"
SHARD_MAX = 1_500_000
CLOSED = 182  # every round up to here had closed before these facts were written down


def _load_core() -> Core | None:
    if not CORE_PATH.exists():
        return None
    core = Core.model_validate_json(CORE_PATH.read_bytes())
    return None if any(n.startswith("FIXTURE:") for n in core.meta.notes) else core


@pytest.fixture(scope="module")
def core() -> Core:
    c = _load_core()
    if c is None:
        pytest.skip("dist/data/core.json is absent or fixture data; run `python3 -m affinewatch build`")
    return c


@pytest.fixture(scope="module")
def rounds(core: Core) -> dict[int, RoundRow]:
    return {r.round: r for r in core.rounds}


# ---------------------------------------------------------------------------------------------------------------
# Readings that were once shown wrongly from fixture data


def test_cleanup_markers(core: Core, rounds: dict[int, RoundRow]) -> None:
    cleanups = [m.round for m in core.markers if m.kind == "cleanup"]
    assert {n for n in cleanups if n <= CLOSED} == {161, 162, 169, 171, 172}
    for n in cleanups:  # later rounds: every cleanup marker is a round that removed questions, and the reverse
        assert rounds[n].pool is not None
        assert rounds[n].pool.retired_by_reason.get("withdrawn", 0) > 0
    removing = {r.round for r in core.rounds if r.pool is not None and r.pool.retired_by_reason.get("withdrawn", 0) > 0}
    assert set(cleanups) == removing


def test_withdrawn_cumulative_steps(core: Core, rounds: dict[int, RoundRow]) -> None:
    expect = {161: 298, 162: 594, 169: 892, 171: 930, 172: 1228}
    level = 0
    for n in sorted(rounds):
        pool = rounds[n].pool
        if pool is None:
            continue
        if n <= CLOSED:
            level = expect.get(n, level) if n >= 161 else 0
        else:  # after the fixed history, the level steps by exactly what each round removed
            level += pool.retired_by_reason.get("withdrawn", 0)
        assert pool.withdrawn_cum == level, f"round {n}"
    assert rounds[CLOSED].pool.withdrawn_cum == 1228


def test_miner_questions_and_mix(rounds: dict[int, RoundRow]) -> None:
    assert rounds[160].pool.mix["miner"] == 7142
    assert rounds[181].pool.mix["miner"] == 6313
    for r in rounds.values():
        if r.pool is not None:
            assert sum(r.pool.mix.values()) == r.pool.active_size, f"round {r.round}"


def test_eligible_is_zero_where_published(rounds: dict[int, RoundRow]) -> None:
    seen = [r.pool.eligible for r in rounds.values()
            if r.round <= CLOSED and r.pool is not None and r.pool.eligible is not None]
    assert seen, "no round publishes an eligible count"
    assert all(v == 0 for v in seen)


def _last_removal(core: Core) -> int:
    return max(r.round for r in core.rounds if r.pool is not None and r.pool.retired_by_reason.get("withdrawn", 0) > 0)


def test_broken_tile_is_the_pages_reading(core: Core) -> None:
    tile = next(t for t in core.tripwires if t.id == "broken_cleanup")
    reading = tripwires.broken_reading(core.judge, core.audit)
    if reading is None:
        pytest.skip("no audit in this build")
    assert tile.value == reading.value and _last_removal(core) >= 172
    if reading.source == "rolling":
        assert tile.why.startswith(f"About {tripwires.share_pct(reading.value)} of test questions are broken")
        assert f"from {reading.n:,} questions checked by two judges" in tile.why
    else:
        assert tile.why == f"About {tripwires.share_pct(reading.value)} of questions were broken in a one-off audit of {reading.n:,}."
    assert "still in the pool" not in tile.why and "removed" not in tile.why


def test_cleanup_now_adds_up(core: Core) -> None:
    c = core.cleanup
    assert c is not None
    assert c.listed >= 1238
    assert c.removed_from_pool + c.still_in_pool + c.already_out == c.listed
    assert c.removed_from_pool >= 1228
    assert c.last_removal_round == _last_removal(core)
    assert 0 < c.listed_miner <= c.listed
    assert any(f"{c.listed:,} questions are on the removed-as-broken list" in n for n in core.meta.notes)


def test_key_exposure_tile_unit(core: Core) -> None:
    why = _tile(core, "key_exposure").why
    assert "of the training text" in why and "of rows" not in why


def test_era_labels_are_plain(core: Core) -> None:
    assert core.z_eras
    for e in core.z_eras:
        assert not re.search(r"r1\d", e.label), e.label
        assert len(e.label) <= 40, e.label
        assert e.label == f"Crown bar {e.bar:g}, rounds {e.first_round} to {e.last_round}"
    smuggled = [e for e in core.z_eras if e.first_round <= 163 <= e.last_round]
    assert smuggled and "Round 163 is left out of the entry statistics" in smuggled[0].note


def test_markers_and_rounds_are_consistent(core: Core, rounds: dict[int, RoundRow]) -> None:
    assert {m.round for m in core.markers} <= set(rounds)
    assert sorted(rounds) == list(range(core.meta.window_start, core.meta.latest_round + 1))


def test_known_round_values(rounds: dict[int, RoundRow]) -> None:
    assert rounds[163].crown.delta == pytest.approx(0.27, abs=0.01)
    assert rounds[163].top_drift == pytest.approx(1.04, abs=0.01)
    assert rounds[181].winner_uid == 676
    assert rounds[181].crown_status == "unpaid"
    assert rounds[182].retest is not None
    assert rounds[182].retest.excluded_reported == 4


def test_headline_pass_never_zero(core: Core) -> None:
    assert all(r.headline_pass != 0.0 for r in core.rounds)


def test_shards_validate_and_fit() -> None:
    files = sorted(EX_DIR.glob("r*.json")) if EX_DIR.exists() else []
    if not files:
        pytest.skip("no shards built")
    for p in files:
        assert p.stat().st_size < SHARD_MAX, p.name
        shard = Shard.model_validate_json(p.read_bytes())
        assert shard.round == config.round_num(p.stem)
        for q in shard.questions.values():
            assert q.state in {"active", "retired", "withdrawn"}, (p.name, q.id, q.state)


# ---------------------------------------------------------------------------------------------------------------
# Tripwire states recomputed from core with the rules in the task


def _tile(core: Core, id_: str):
    return next(t for t in core.tripwires if t.id == id_)


def test_every_tile_has_state_and_text(core: Core) -> None:
    assert [t.id for t in core.tripwires] == ["key_exposure", "drift", "retest_reuse", "crown_noise", "progress",
                                              "broken_cleanup", "grader", "operations"]
    for t in core.tripwires:
        assert t.state in {"ok", "watch", "alarm", "unknown"}
        assert t.label and t.value_text and t.why and t.normal_text
        assert t.threshold_text == ""  # the rule is stated once, in normal_text
        assert t.section in {"integrity", "crowns", "pool", "grader", "over-time"}


def test_key_exposure_state(core: Core) -> None:
    if not core.batches:
        pytest.skip("no analysed training files")
    b = max(core.batches, key=lambda x: x.round)
    state = ("alarm" if b.key_exposure_test > 0.03 or b.recite_share > 0.05 else
             "watch" if b.key_exposure_test > 0.02 or b.pool_coverage > 0.05 or b.foreign_key_rows >= 5 else "ok")
    assert _tile(core, "key_exposure").state == state


def test_drift_state(core: Core) -> None:
    scored = [r for r in core.rounds if r.n_scored > 0 and r.top_drift is not None]
    r = max(scored, key=lambda x: x.round)
    state = "alarm" if r.top_drift > 0.25 else "watch" if r.top_drift > 0.05 else "ok"
    assert _tile(core, "drift").state == state
    assert _tile(core, "drift").round == r.round


def test_retest_reuse_state(core: Core) -> None:
    with_retest = [b for b in core.batches if b.retest_round is not None and b.retest_overlap is not None]
    tile = _tile(core, "retest_reuse")
    if not with_retest:
        assert tile.state == "unknown"
        return
    b = max(with_retest, key=lambda x: x.round)
    assert tile.state == ("alarm" if b.retest_overlap > 0 else "ok")


def test_crown_noise_state(core: Core) -> None:
    crowns = sorted((r for r in core.rounds if r.crown_status in ("paid", "unpaid")), key=lambda r: r.round)[-10:]
    paid = sum(r.crown_status == "paid" for r in crowns)
    frac = paid / len(crowns)
    tile = _tile(core, "crown_noise")
    assert tile.value_text == f"{paid} of {len(crowns)}"
    assert tile.state == ("alarm" if frac < 0.34 else "watch" if frac < 0.6 else "ok")


def test_progress_state(core: Core) -> None:
    core_pass = [r.core_pass.value for r in sorted(core.rounds, key=lambda r: r.round) if r.core_pass is not None]
    head = [r.headline_pass for r in sorted(core.rounds, key=lambda r: r.round) if r.headline_pass is not None]
    like = statistics.fmean(core_pass[-10:]) - statistics.fmean(core_pass[:10])
    head_change = statistics.fmean(head[-10:]) - statistics.fmean(head[:10])
    state = "alarm" if like * 100 < -2 else "watch" if (head_change - like) * 100 > 2 else "ok"
    assert _tile(core, "progress").state == state


def test_broken_cleanup_state(core: Core, rounds: dict[int, RoundRow]) -> None:
    reading = tripwires.broken_reading(core.judge, core.audit)  # never the in-pool share
    if reading is None:
        pytest.skip("no audit in this build")
    share = reading.value
    since = core.meta.latest_round - _last_removal(core)
    if share > 0.10 and since >= 10:
        state = "alarm"
    else:
        state = "watch" if share > 0.05 else "ok"
    assert _tile(core, "broken_cleanup").state == state


def test_grader_state(core: Core) -> None:
    have = [r for r in core.rounds if r.rollout is not None]
    tile = _tile(core, "grader")
    if not have:
        assert tile.state == "unknown"
        return
    ro = max(have, key=lambda x: x.round).rollout
    if ro.clear_false_pass_rate is None:
        assert tile.state == "unknown"
    else:
        c = ro.clear_false_pass_rate
        assert tile.state == ("alarm" if c > 0.03 else "watch" if c > 0.01 else "ok")


def test_operations_state(core: Core) -> None:
    ordered = sorted(core.rounds, key=lambda r: r.round)
    nd = sum(r.outcome == "no_decision" for r in ordered[-10:])
    seats = statistics.fmean(r.seats for r in ordered[-10:])
    state = ("alarm" if nd >= 3 or seats < 2 else "watch" if nd >= 1 or seats < 4 else "ok")
    assert _tile(core, "operations").state == state


# ---------------------------------------------------------------------------------------------------------------
# Missing inputs: every tile is "unknown" with "No data", never a crash and never a zero


def _row(n: int, **kw) -> RoundRow:
    base = dict(round=n, opened_at=1, closed_at=2, outcome="null", seats=3, skipped=0, head_version_id="h",
                params_hash="p", n_tasks=100)
    base.update(kw)
    return RoundRow(**base)


def _empty_tiles(rounds: list[RoundRow], batches: list[BatchSummary]) -> dict[str, tripwires.Tripwire]:
    parts = tripwires.CoreParts(rounds=rounds, batches=batches, window_start=132)
    return {t.id: t for t in tripwires.with_history(parts)}


def test_no_inputs_gives_unknown_everywhere() -> None:
    tiles = _empty_tiles([], [])
    for id_ in ("key_exposure", "drift", "retest_reuse", "crown_noise", "progress", "broken_cleanup", "grader",
                "operations"):
        assert tiles[id_].state == "unknown", id_
        assert tiles[id_].value_text == "No data", id_
        assert tiles[id_].why, id_


def test_rounds_without_readings_give_unknown() -> None:
    rounds = [_row(n) for n in range(132, 170)]  # every optional reading is None
    tiles = _empty_tiles(rounds, [])
    for id_ in ("key_exposure", "drift", "retest_reuse", "crown_noise", "progress", "broken_cleanup", "grader"):
        assert tiles[id_].state == "unknown", id_
        assert tiles[id_].value_text == "No data", id_
    assert tiles["operations"].state != "unknown"  # seats are always known


def test_partial_inputs_do_not_read_as_zero() -> None:
    # a drift value of None on the latest round must fall back to the latest round that has one
    rounds = [_row(1, n_scored=3, top_drift=0.01), _row(2, n_scored=3, top_drift=None)]
    tile = tripwires.drift(rounds)
    assert tile.round == 1 and tile.state == "ok"
    # scored entries but no drift anywhere: unknown, not 0.000
    assert tripwires.drift([_row(1, n_scored=3)]).state == "unknown"
    # no audit at all: no broken share, whatever the pool says
    pool = PoolRound(active_size=10, mix={"miner": 5, "original": 5, "screened": 0}, admitted=0)
    assert tripwires.broken_cleanup([_row(1, pool=pool)], None).state == "unknown"
    # a rollout round that lacks the certainly-wrong share is unknown and says "unconfirmed"
    ro = RolloutRound(round=1, roles={}, false_pass_rate=0.04)
    tile = tripwires.grader([_row(1, rollout=ro)])
    assert tile.state == "unknown" and "unconfirmed" in tile.value_text and "4.0%" in tile.value_text
    # fewer than twenty like-for-like rounds
    few = [_row(n, core_pass=Rate(value=0.5)) for n in range(1, 10)]
    assert tripwires.progress(few).state == "unknown"
    # a crown without a retest result is not counted
    crowns = [_row(1, crown=Est(delta=0.02, se=0.01, n=10), crown_status="pending")]
    assert tripwires.crown_noise(crowns).state == "unknown"


def test_grader_uses_clear_rate_when_present() -> None:
    ro = RolloutRound(round=1, roles={}, false_pass_rate=0.06, clear_false_pass_rate=0.02)
    tile = tripwires.grader([_row(1, rollout=ro)])
    assert tile.state == "watch"
    assert tile.value_text == "2.0% of passes certainly wrong"
    assert "6.0% differ from the key in form (upper bound)" in tile.why
    roles = {k: RoleStats(rows=1200, passes=1158, pass_needs_review=90, clear_false_pass=c, fail_looks_right=0,
                          cap_hits=0, guess_rate=0, guess_rate_on_pass=0, figure_remark_rate=0, tokens_p50=0,
                          tokens_p90=0)
             for k, c in (("head", 0), ("winner", 0), ("head_anchor", 5))}
    ro = RolloutRound(round=1, roles=roles, false_pass_rate=0.085, clear_false_pass_rate=0.0)
    tile = tripwires.grader([_row(1, rollout=ro)])
    assert tile.value_text == "0 of 2,316 passes certainly wrong"  # the easy check questions are not counted
    assert tile.why == ("0 of 2,316 passes in round 1's transcripts are certainly wrong; "
                        "8.5% differ from the key in form (upper bound).")


# ---------------------------------------------------------------------------------------------------------------
# Outside benchmarks and the retest bar

AVERAGED = ["HMMT Feb 2025", "HMMT Nov 2025", "HMMT Feb 2026", "BRUMO 2025", "CMIMC 2025", "BeyondAIME"]


def _bench_file() -> store.BenchmarksFile:
    f = store.benchmarks()
    if f is None:
        pytest.skip("public/benchmarks.json is not cached")
    return f


def test_benchmarks_known_values() -> None:
    f = _bench_file()
    b = build.benchmark_summary(f)
    assert b.benchmarks == AVERAGED
    assert b.launch is not None and b.launch.kind == "launch" and b.launch.round is None
    assert abs(b.launch.score - 0.4811) < 1e-4 and b.launch.n_benchmarks == 6
    by_round = {p.round: p for p in b.models}
    assert abs(by_round[133].score - 0.7704) < 1e-4 and by_round[133].uid == 647
    assert abs(by_round[175].score - 0.7710) < 1e-4 and by_round[175].uid == 141
    assert [p.round for p in b.models] == sorted(p.round for p in b.models)
    assert all(p.kind == "merged" for p in b.models)
    assert min(by_round) < config.window_start()  # every merged model in the file, not only the window's
    # se: sqrt of the summed squared standard errors over the count, from the file's own rows
    ids = [x.id for x in f.benchmarks if x.enabled and x.in_avg]
    rows = {r.benchmark_id: r for r in f.results if r.model_id == "genesis-87de8304e9d33dde" and r.benchmark_id in ids}
    assert math.isclose(b.launch.se, math.sqrt(sum(r.se ** 2 for r in rows.values())) / 6)
    assert b.launch.run_at == int(max(r.run_at for r in rows.values()))
    # every scored launch or merged row is listed; the file's other scored row is an outside reference model
    scored = [m for m in f.models if m.status == "scored"]
    listed = [m for m in scored if m.kind in build.BENCH_KIND]
    assert len(listed) == 1 + len(b.models) and len(b.models) >= 25
    if len(scored) == 27:  # the file as of round 184
        assert [m.kind for m in scored if m.kind not in build.BENCH_KIND] == ["reference"]
    assert b.updated_at == int(f.updated_at)


def test_benchmark_summary_rules() -> None:
    def res(model: str, bench: str, score: float, se: float = 0.01, complete: bool = True, run_at: float = 10.0):
        return store.BenchResult(model_id=model, benchmark_id=bench, score=score, se=se, complete=complete,
                                 run_at=run_at)

    f = store.BenchmarksFile(
        updated_at=99.9,
        benchmarks=[store.BenchDef(id="a", label="A", enabled=True, in_avg=True),
                    store.BenchDef(id="b", label="B", enabled=True, in_avg=True),
                    store.BenchDef(id="c", label="C", enabled=True, in_avg=False),
                    store.BenchDef(id="d", label="D", enabled=False, in_avg=True)],
        models=[store.BenchModel(model_id="g", kind="genesis", round_id="genesis"),
                store.BenchModel(model_id="k9", kind="king", round_id="r000009", uid=3),
                store.BenchModel(model_id="k5", kind="king", round_id="r000005", uid=1),
                store.BenchModel(model_id="k7", kind="king", round_id="r000007", uid=2),
                store.BenchModel(model_id="ref", kind="reference"),
                store.BenchModel(model_id="v1", kind="v1-king", uid=4)],
        results=[res("g", "a", 0.4), res("g", "b", 0.6, se=0.02), res("g", "c", 0.0),
                 res("k9", "a", 0.7), res("k9", "b", 0.8), res("k9", "b", 0.9, run_at=20.0),  # a later run wins
                 res("k5", "a", 0.5), res("k5", "b", 0.5), res("k5", "d", 0.0),
                 res("k7", "a", 0.9), res("k7", "b", 0.9, complete=False),  # lost samples: not listed
                 res("ref", "a", 0.8), res("ref", "b", 0.8), res("v1", "a", 0.8), res("v1", "b", 0.8)])
    b = build.benchmark_summary(f)
    assert b.benchmarks == ["A", "B"] and b.updated_at == 99
    assert b.launch.score == pytest.approx(0.5) and b.launch.se == pytest.approx(math.sqrt(0.01 ** 2 + 0.02 ** 2) / 2)
    assert [(p.round, p.uid, p.kind) for p in b.models] == [(5, 1, "merged"), (9, 3, "merged")]
    assert b.models[1].score == pytest.approx(0.8) and b.models[1].run_at == 20
    assert b.models[0].n_benchmarks == 2
    assert build.benchmark_summary(None) is None
    assert build.benchmark_summary(store.BenchmarksFile(benchmarks=[store.BenchDef(id="x", label="X")])) is None


def test_benchmark_series_rules() -> None:
    def res(model: str, bench: str, score: float, se: float | None = 0.01, complete: bool = True,
            run_at: float = 10.0, n: int | None = None):
        return store.BenchResult(model_id=model, benchmark_id=bench, score=score, se=se, complete=complete,
                                 run_at=run_at, n=n)

    f = store.BenchmarksFile(
        updated_at=99.9,
        benchmarks=[store.BenchDef(id="old", label="Old"),  # not in the average: listed after it
                    store.BenchDef(id="a", label="A", enabled=True, in_avg=True),
                    store.BenchDef(id="c", label="C", enabled=True),  # run on the launch and reference models only
                    store.BenchDef(id="b", label="B", enabled=True, in_avg=True),
                    store.BenchDef(id="d", label="D", in_avg=True),  # not enabled, so not part of the average
                    store.BenchDef(id="e", label="E", enabled=True),  # its only merged-model run lost samples
                    store.BenchDef(id="f", label="F", enabled=True)],  # no result at all
        models=[store.BenchModel(model_id="g", kind="genesis", round_id="genesis", label="genesis g"),
                store.BenchModel(model_id="k9", kind="king", round_id="r000009", uid=3),
                store.BenchModel(model_id="k5", kind="king", round_id="r000005", uid=1),
                store.BenchModel(model_id="k7", kind="king", round_id="r000007", uid=2),
                store.BenchModel(model_id="kx", kind="king"),  # no round: not a merged model
                store.BenchModel(model_id="ref", kind="reference", label="Ref-9B"),
                store.BenchModel(model_id="ref2", kind="reference", label="Other-7B"),  # a second reference: unused
                store.BenchModel(model_id="v1", kind="v1-king", uid=4)],
        results=[res("k9", "a", 0.7, n=30), res("k9", "a", 0.75, se=0.02, run_at=20.0, n=30),  # the later run wins
                 res("k9", "a", 0.99, run_at=30.0, complete=False),  # an even later one lost samples
                 res("k5", "a", 0.5, n=30), res("k7", "a", 0.9, complete=False),
                 res("k9", "b", 0.6), res("k5", "b", 0.55), res("k7", "b", 0.65),
                 res("k7", "d", 0.3), res("k5", "e", 0.4, complete=False),
                 res("k5", "old", 0.8, run_at=5.0), res("k7", "old", 0.82, se=None),  # no se: unused, as in the average
                 res("kx", "a", 0.1), res("v1", "a", 0.2), res("ghost", "a", 0.3),  # no round, v1 king, no model row
                 res("g", "a", 0.4, se=0.03), res("g", "b", 0.45), res("g", "c", 0.5), res("g", "old", 0.6),
                 res("ref", "a", 0.8), res("ref", "c", 0.81), res("ref2", "a", 0.9), res("ref2", "b", 0.9)])
    b = build.benchmark_summary(f)
    assert [(s.id, s.label, s.in_avg) for s in b.series] == [  # the average's first, then the others; the file's order
        ("a", "A", True), ("b", "B", True), ("old", "Old", False), ("d", "D", False)]
    a, bb, old, d = b.series
    assert [p.model_dump() for p in a.points] == [{"round": 5, "uid": 1, "score": 0.5, "se": 0.01, "run_at": 10},
                                                  {"round": 9, "uid": 3, "score": 0.75, "se": 0.02, "run_at": 20}]
    assert [(p.round, p.score) for p in bb.points] == [(5, 0.55), (7, 0.65), (9, 0.6)]  # oldest round first
    assert [(p.round, p.score) for p in old.points] == [(5, 0.8)]
    assert (a.questions, bb.questions) == (30, None)
    assert a.launch.model_dump() == {"label": "Launch model", "score": 0.4, "se": 0.03}
    assert a.reference.model_dump() == {"label": "Ref-9B", "score": 0.8, "se": 0.01}  # the first reference row
    assert bb.launch.score == 0.45 and bb.reference is None and old.launch.score == 0.6 and old.reference is None
    assert d.model_dump() == {"id": "d", "label": "D", "in_avg": False, "questions": None, "launch": None,
                              "reference": None, "points": [{"round": 7, "uid": 2, "score": 0.3, "se": 0.01,
                                                             "run_at": 10}]}
    at_a, at_b = {p.round: p.score for p in a.points}, {p.round: p.score for p in bb.points}
    assert [m.round for m in b.models] == [5, 9]  # round 7 lost samples on A: in neither the average nor A
    assert all(m.score == pytest.approx((at_a[m.round] + at_b[m.round]) / 2) for m in b.models)  # the same runs
    unlabelled = f.model_copy(update={"models": [m.model_copy(update={"label": None}) for m in f.models]})
    assert build.benchmark_summary(unlabelled).series[0].reference.label == "ref"  # no label: the model id


def test_benchmarks_missing_or_unreadable(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(config, "CACHE", tmp_path)
    assert store.benchmarks() is None  # not cached
    path = store.cache_path(config.BENCHMARKS)
    path.parent.mkdir(parents=True)
    path.write_bytes(b"{not json")
    assert store.benchmarks() is None
    path.write_bytes(b'{"benchmarks": "none", "models": 3}')  # reshaped
    assert store.benchmarks() is None
    assert build.benchmark_summary(store.benchmarks()) is None


def test_build_without_benchmarks(monkeypatch: pytest.MonkeyPatch) -> None:
    if not (config.DERIVED / "round").exists():
        pytest.skip("no derived round rows")
    monkeypatch.setattr(store, "benchmarks", lambda: None)
    core, _ = build.assemble()
    assert core.benchmarks is None
    assert not any(n.startswith("Outside benchmarks") for n in core.meta.notes)
    Core.model_validate_json(core.model_dump_json())


def test_real_benchmarks_and_retest_bar_built(core: Core, rounds: dict[int, RoundRow]) -> None:
    assert core.meta.retest_bar == build.retest_bar(core.rounds[-1])
    if 184 in rounds and store.params_snapshot(rounds[184].params_hash) is not None:
        assert build.retest_bar(rounds[184]) == 0.5  # z_bar of round 184's parameters
    if store.benchmarks() is None:
        pytest.skip("public/benchmarks.json is not cached")
    assert core.benchmarks is not None and core.benchmarks.benchmarks == AVERAGED
    assert sum(n.startswith("Outside benchmarks") for n in core.meta.notes) == 1


def test_real_benchmark_series() -> None:
    """Each benchmark of the cached file on its own (run with -s for the table)."""
    f = _bench_file()
    b = build.benchmark_summary(f)
    k = len(AVERAGED)
    six, rest = b.series[:k], b.series[k:]
    assert [s.label for s in six] == AVERAGED and all(s.in_avg for s in six) and not any(s.in_avg for s in rest)
    order = [x.id for x in f.benchmarks]
    assert [order.index(s.id) for s in rest] == sorted(order.index(s.id) for s in rest)  # the others: the file's order
    refs = [m for m in f.models if m.kind == "reference"]

    def score(r: BenchRef | None) -> str:
        return f"{r.score:.4f}" if r is not None else "-"

    print(f"\n{len(b.series)} series; reference rows in the file: {[m.label or m.model_id for m in refs]}")
    print(f"{'benchmark':16} {'avg':3} {'questions':>9} {'points':>6} {'first':>5} {'last':>5} {'launch':>7} "
          f"{'reference':>9}")
    for s in b.series:
        print(f"{s.label:16} {'yes' if s.in_avg else '':3} {s.questions or '':>9} {len(s.points):>6} "
              f"{s.points[0].round:>5} {s.points[-1].round:>5} {score(s.launch):>7} {score(s.reference):>9}")
    kings = [m for m in f.models if m.kind == "king" and m.round is not None]
    done = build.latest_complete(f.results)
    for s in b.series:
        rounds = [p.round for p in s.points]
        assert rounds == sorted(rounds) and len(rounds) == sum(s.id in done.get(m.model_id, {}) for m in kings), s.id
        assert s.launch is None or s.launch.label == "Launch model", s.id
        assert s.reference is None or s.reference.label == (refs[0].label or refs[0].model_id), s.id
    assert all(s.reference is not None for s in six) or not refs
    assert min(p.round for p in six[0].points) < config.window_start()  # every merged model in the file
    # the average is the mean of the six, model by model, from the very same runs
    at = [{p.round: p for p in s.points} for s in six]
    for m in [*([b.launch] if b.launch is not None else []), *b.models]:
        rows = [s.launch for s in six] if m.kind == "launch" else [x[m.round] for x in at]
        assert m.score == math.fsum(p.score for p in rows) / k, m.round
        assert m.se == math.sqrt(math.fsum(p.se ** 2 for p in rows)) / k, m.round
        if m.kind == "merged":
            assert m.run_at == max(p.run_at for p in rows), m.round


def test_real_benchmark_average_as_built(core: Core) -> None:
    """The series leave every field of the published average as the build wrote it, digit for digit."""
    f = _bench_file()
    if core.benchmarks is None or f.updated_at is None or core.benchmarks.updated_at != int(f.updated_at):
        pytest.skip("the build is of another benchmarks file")
    b = build.benchmark_summary(f)
    assert b.model_dump_json(exclude={"series"}) == core.benchmarks.model_dump_json(exclude={"series"})
    if core.benchmarks.series:  # a build that has the series: the same ones
        assert core.benchmarks.series == b.series


def test_retest_bar_from_params(monkeypatch: pytest.MonkeyPatch) -> None:
    latest = _row(184, params_hash="f" * 64)
    snaps = {"f" * 64: {"z_bar": 0.75}, "e" * 64: {"z_bar": 1.0}}
    monkeypatch.setattr(store, "params_snapshot", lambda h: snaps.get(h))
    monkeypatch.setattr(store, "params_hashes", lambda: ["e" * 64])
    assert build.retest_bar(latest) == 0.75  # the latest round's own snapshot first
    assert build.retest_bar(_row(184, params_hash="0" * 64)) == 1.0  # else the newest snapshot that names it
    monkeypatch.setattr(store, "params_hashes", lambda: [])
    assert build.retest_bar(_row(184, params_hash="0" * 64)) == config.RETEST_BAR
    monkeypatch.setattr(store, "params_snapshot", lambda h: {"z_bar": True})  # not a number
    assert build.retest_bar(latest) == config.RETEST_BAR


# ---------------------------------------------------------------------------------------------------------------
# Crowned training files against the tests of their rounds


def test_mix_side_counts() -> None:
    side = build.mix_side(["b", "a", "c", "c", "d"], {"a": "school", "b": "olympiad", "c": "olympiad"}, {"c", "d"})
    assert side.model_dump() == {"n": 5, "tagged": 4, "difficulty": {"school": 1, "olympiad": 3}, "broken": 3}
    assert list(side.difficulty) == ["school", "olympiad"]  # the classifier's order, not the order met
    assert build.mix_side([], {}, set()) == FileMixSide()


def _draw(n: int, ids: list[str], anchors: list[str]) -> store.Draw:
    return store.Draw(round=n, outcome="applied", task_ids=ids, weights=[1.0] * len(ids), anchor_ids=anchors,
                      gate_positions=[i for i, t in enumerate(ids) if t not in anchors],
                      anchor_positions=[i for i, t in enumerate(ids) if t in anchors])


def test_band_of_edges() -> None:
    assert [band_of(b) for b in ([0, 4], [199, 1000], [1, 5], [2, 5], [3, 5], [4, 5], [5, 5])] == \
        ["b0", "b0", "b20", "b40", "b60", "b80", "b80"]  # each lower edge inclusive, 1.0 in the top band
    assert [band_of(b) for b in ([], [0, 0], [3])] == ["none"] * 3  # no earlier answer: no history, the page's "—"
    assert BANDS + ("none",) == build.BAND_ORDER and len(BAND_EDGES) == len(BANDS) - 1


def test_file_bands_rules(monkeypatch: pytest.MonkeyPatch) -> None:
    asked = []
    monkeypatch.setattr(build.metrics_batch, "head_ledger",
                        lambda r, ids: asked.append((r, sorted(ids))) or {"c": (1, 2)})
    known = {"a": [1, 5], "b": [4, 4], "d": []}
    got = build.file_bands([("a", 2), ("b", 1), ("a", 1), ("c", 3), ("d", 1), ("e", 2)], 190, known)
    assert asked == [(190, ["c", "e"])]  # the record is read only for the questions not at hand
    rows_rates, q_rates = [0.2] * 3 + [1.0] + [0.5] * 3, [0.2, 1.0, 0.5]  # the rows and questions with a history
    assert got.model_dump() == {"rows": {"b20": 3, "b40": 3, "b80": 1, "none": 3},  # a twice: its rows add up
                                "questions": {"b20": 1, "b40": 1, "b80": 1, "none": 2},
                                "mean_rows": pytest.approx(statistics.fmean(rows_rates)),
                                "mean_questions": pytest.approx(statistics.fmean(q_rates)),
                                "sd_rows": pytest.approx(statistics.pstdev(rows_rates)),  # population form
                                "sd_questions": pytest.approx(statistics.pstdev(q_rates)), "n_rows": 10,
                                "n_questions": 5}
    assert build.file_bands([], 190, {}) == FileBands()


def test_file_mix_rules(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    rv = tmp_path / "roundview"
    rv.mkdir()
    rows = [RvTrainRow(row=0)]
    idx = RoundIndex(round=200, questions=[
        RvQuestion(qid="q1", pos=0, w=1.0, group="miner", before=[3, 4], file=RvFile(rows=rows)),  # trained on
        RvQuestion(qid="q2", pos=1, w=1.0, group="miner", before=[0, 2], file=RvFile(key_in_rows=[0])),  # only its key
        RvQuestion(qid="e1", pos=2, w=1.0, easy=True, group="original", before=[2, 2],
                   file=RvFile(rows=rows)),  # an easy check
        RvQuestion(qid="q6", pos=3, w=1.0, group="miner")],  # never drawn before
        file=RvFileInfo(uid=5, others=[
            RvFileQuestion(qid="q3", before=[1, 5], rows=[RvTrainRow(row=1), RvTrainRow(row=2)]),
            RvFileQuestion(qid=None, text="unmapped", rows=[RvTrainRow(row=3)])]))
    (rv / "r000200.json").write_bytes(roundview.dump_index(idx))
    (rv / "r000202.json").write_bytes(roundview.dump_index(RoundIndex(round=202)))  # an index without the file
    monkeypatch.setattr(build, "RV_DIR", rv)
    draws = {200: _draw(200, ["q1", "q2", "e1", "q6"], ["e1"]), 202: _draw(202, ["q7"], [])}
    monkeypatch.setattr(store, "draw", draws.get)  # round 201 has no draw
    monkeypatch.setattr(store, "withdrawn", lambda: {q: store.WithdrawnRow(id=q, reason="quality:bad_key")
                                                     for q in ("q2", "q3", "q5")})
    monkeypatch.setattr(store, "batch", {201: {"stages": []}}.get)  # nor is round 202's training file cached

    class Cat:
        id_for_prompt = {"P4": "q4", "P5": "q5"}.get

    monkeypatch.setattr(build.catalog, "load_catalog", Cat)
    monkeypatch.setattr(build.catalog, "batch_prompt_ids", lambda b, cat: {"q4", "q5"})
    monkeypatch.setattr(build.catalog, "batch_rows",
                        lambda b: [SimpleNamespace(prompt=p) for p in ("P4", "P4", "P5", "?")])  # "?": no question
    monkeypatch.setattr(build.metrics_batch, "head_ledger", lambda r, ids: {"q4": (1, 4)} if r == 201 else {})
    difficulty = {"q1": "school", "q2": "olympiad", "e1": "competition", "q3": "advanced", "q4": "school"}  # no q6
    batches = [BatchSummary.model_construct(round=n, uid=u) for n, u in ((200, 5), (201, 6), (202, 7))]
    got = build.file_mix(batches, difficulty)
    assert [(m.round, m.uid) for m in got] == [(200, 5), (201, 6)]  # 202: no file in its index, none cached
    seen = build.index_file(rv / "r000200.json")
    assert (seen.rows, seen.unmapped, seen.scored) == ({"q1": 1, "e1": 1, "q3": 2}, 1, ["q1", "q2", "q6"])
    assert seen.before == {"q1": [3, 4], "q2": [0, 2], "e1": [2, 2], "q6": [], "q3": [1, 5]}
    assert build.index_file(rv / "r000202.json") is None
    # the file: its distinct questions, the easy check and the ones not in the test included; the test: gate positions
    assert got[0].file.model_dump() == {"n": 3, "tagged": 3, "broken": 1,
                                        "difficulty": {"school": 1, "competition": 1, "advanced": 1}}
    assert got[0].test.model_dump() == {"n": 3, "tagged": 2, "broken": 1, "difficulty": {"school": 1, "olympiad": 1}}
    # rows by the band of their question's record before the round (the unmapped row left out); the test's scored ones
    assert got[0].bands.model_dump() == {"rows": {"b20": 2, "b60": 1, "b80": 1},
                                         "questions": {"b20": 1, "b60": 1, "b80": 1},
                                         "mean_rows": pytest.approx((2 * 0.2 + 0.75 + 1.0) / 4),
                                         "mean_questions": pytest.approx((0.2 + 0.75 + 1.0) / 3),
                                         "sd_rows": pytest.approx(statistics.pstdev([0.2, 0.2, 0.75, 1.0])),
                                         "sd_questions": pytest.approx(statistics.pstdev([0.2, 0.75, 1.0])),
                                         "n_rows": 4, "n_questions": 3}
    assert (got[0].test_bands, got[0].test_mean) == ({"b0": 1, "b60": 1, "none": 1}, pytest.approx(0.375))
    assert got[1].file.model_dump() == {"n": 2, "tagged": 1, "broken": 1, "difficulty": {"school": 1}}  # from the file
    assert got[1].bands.model_dump() == {"rows": {"b20": 2, "none": 1}, "questions": {"b20": 1, "none": 1},
                                         "mean_rows": 0.25, "mean_questions": 0.25, "sd_rows": 0.0, "sd_questions": 0.0,
                                         "n_rows": 3, "n_questions": 2}
    assert got[1].test == FileMixSide() and got[1].test_bands == {} and got[1].test_mean is None  # no draw


def test_tag_index_read_once(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(config, "DERIVED", tmp_path)
    assert build.tag_index() == build.TagIndex()  # no tags yet
    judge_topics.write_tags({"q1": TopicTag(topic="algebra", difficulty="school"), "q2": TopicTag(topic="geometry"),
                             "q3": TopicTag()})
    first = build.tag_index()
    assert (first.topic, first.difficulty) == ({"q1": "algebra", "q2": "geometry"}, {"q1": "school"})
    assert build.tag_index() is first  # read once
    judge_topics.write_tags({"q1": TopicTag(topic="algebra", difficulty="olympiad")})  # a new version: read again
    assert build.tag_index().difficulty == {"q1": "olympiad"}
    monkeypatch.setattr(build.judge_topics, "load_tags", lambda: {})  # another loader is not given the stored tags
    assert build.tag_index() == build.TagIndex()
    with build.read_once():
        build.tag_index()
    assert build._tag_index.cache_info().currsize == 0  # let go at the end of a build


def test_real_file_mix(core: Core) -> None:
    """Every crowned file of the build against its test, on the sets the judges' topic mix counts (run with -s for
    the table and round 183)."""
    if not core.file_mix or core.judge is None or core.judge.topics is None:
        pytest.skip("the build has no file mix or no topic mix")
    batches = {b.round: b for b in core.batches}
    assert [m.round for m in core.file_mix] == sorted(batches)  # every analysed file, oldest first
    rows, topics = {r.round: r for r in core.rounds}, {t.round: t for t in core.judge.topics.rounds}
    tags, cat, wd, rv = judge_topics.load_tags(), catalog.load_catalog(), store.withdrawn(), build.round_view_files()

    def odd(ids) -> tuple[int, int]:  # tagged with a topic and no difficulty, and the other way round
        t = [tags[i] for i in ids if i in tags]
        return sum(bool(x.topic) and not x.difficulty for x in t), sum(bool(x.difficulty) and not x.topic for x in t)

    def shares(s: FileMixSide) -> str:
        return " ".join(f"{s.difficulty.get(k, 0) / s.tagged * 100:3.0f}" if s.tagged else "  -"
                        for k in build.DIFFICULTIES)

    print(f"\n{'round':>5} {'uid':>4} {'file n':>6} {'broken':>6} file % school comp olymp adv  "
          f"{'test n':>6} {'broken':>6} test % school comp olymp adv")
    differ = []
    for m in core.file_mix:
        b, d, t = batches[m.round], store.draw(m.round), topics.get(m.round)
        trained = catalog.batch_prompt_ids(store.batch(m.round), cat)
        assert set(build.index_file(rv[m.round]).rows) == trained, m.round  # the round index holds the file's questions
        test = [d.task_ids[i] for i in d.gate_positions]
        assert (m.uid, m.file.n, m.test.n) == (b.uid, len(trained), len(test)), m.round
        assert m.file.n <= b.n_prompts - b.unmapped, m.round  # two prompts can map to one question
        if (m.file.n, m.test.n) != (b.n_prompts - b.unmapped, rows[m.round].n_tasks):
            differ.append(f"r{m.round}: file {m.file.n} vs n_prompts - unmapped {b.n_prompts - b.unmapped}, test "
                          f"{m.test.n} vs n_tasks {rows[m.round].n_tasks}")
        assert m.file.broken == sum(q in wd for q in trained) and m.test.broken == sum(q in wd for q in test), m.round
        assert t is not None, m.round
        (ft, fd), (tt, td) = odd(trained), odd(test)
        assert sum(m.file.difficulty.values()) == m.file.tagged == sum(t.train.values()) - ft + fd, m.round
        assert sum(m.test.difficulty.values()) == m.test.tagged == sum(t.test.values()) - tt + td, m.round
        print(f"{m.round:>5} {m.uid:>4} {m.file.n:>6} {m.file.broken:>6}         {shares(m.file)}  "
              f"{m.test.n:>6} {m.test.broken:>6}         {shares(m.test)}"
              + (f"  (a topic and no difficulty: file {ft}, test {tt})" if ft or tt or fd or td else ""))
    print("sizes that differ from the batch summary or the round row:", differ or "none")
    m = {x.round: x for x in core.file_mix}.get(183)
    if m is not None:
        idx = RoundIndex.model_validate_json(rv[183].read_bytes())
        listed = sum(q.qid in wd for q in idx.questions if not q.easy)  # the round page's "removed as broken since"
        print(f"round 183: file {m.file.broken} on the list now, batch summary broken_trained "
              f"{batches[183].broken_trained}; test {m.test.broken} of {m.test.n}, round index {listed} of "
              f"{sum(not q.easy for q in idx.questions)}")
        assert m.test.broken == listed


def test_real_file_bands(core: Core) -> None:
    """The bands of every crowned file's rows and of its test, from the round index (run with -s for round 183)."""
    if not core.file_mix or any(m.bands is None for m in core.file_mix):
        pytest.skip("the build has no file bands")
    batches, rv = {b.round: b for b in core.batches}, build.round_view_files()
    for m in core.file_mix:
        bd, idx = m.bands, build.index_file(rv[m.round])
        assert bd.n_questions == sum(bd.questions.values()) == m.file.n, m.round  # every question placed once
        assert bd.n_rows == sum(bd.rows.values()) == batches[m.round].n_rows - idx.unmapped, m.round  # every row
        assert sum(m.test_bands.values()) == m.test.n, m.round
        for d in (bd.rows, bd.questions, m.test_bands):
            assert list(d) == [k for k in build.BAND_ORDER if k in d], m.round
        assert all(x is None or 0 <= x <= 1 for x in (bd.mean_rows, bd.mean_questions, m.test_mean)), m.round
    m = {x.round: x for x in core.file_mix}.get(183)
    if m is None:
        return
    idx = build.index_file(rv[183])
    again = build.file_bands(list(idx.rows.items()), 183)  # read with metrics_batch's rule instead of the index's
    assert again == m.bands and (m.bands.n_questions, m.bands.n_rows) == (64, 128)
    t = build.file_bands([(q, 1) for q in idx.scored], 183)
    assert (t.questions, t.mean_questions) == (m.test_bands, m.test_mean)
    print(f"\nround 183: rows {m.bands.rows}, questions {m.bands.questions}, mean {m.bands.mean_rows:.3f}; "
          f"test {m.test_bands}, mean {m.test_mean:.3f}")


def _rebuilt(m, n: int, d: store.Draw, challenger: list[str], defender: list[str], gains: dict,
             leave_out_validator: set[str]) -> tuple[float, float]:
    """The round's gain rebuilt from its band parts and the file's own questions the validator still counts, against
    the estimator over the validator's set: (rebuilt, full)."""
    rv = build.round_view_files()
    own = set(build.read_index(rv[m.round]).rows)
    band = {q: band_of(v) for q, v in build.read_index(rv[n]).before.items()}
    strings = [*challenger, *defender]
    scored = [i for i in d.gate_positions if all(i < len(s) and s[i] != estimator.NOT_RUN for s in strings)]
    counted = [i for i in scored if d.task_ids[i] not in leave_out_validator]
    total = math.fsum(d.weights[i] for i in counted)
    diff = {i: build.mean_pass(challenger, i) - build.mean_pass(defender, i) for i in scored}
    parts = 0.0
    for b, g in gains.items():
        pos = [i for i in scored if d.task_ids[i] not in own and band.get(d.task_ids[i], "none") == b]
        assert len(pos) == g.n, (m.round, b)
        parts += g.gain * math.fsum(d.weights[i] for i in pos)
    left = [i for i in counted if d.task_ids[i] in own]  # the file's questions the validator counts
    if left:
        parts += math.fsum(d.weights[i] * diff[i] for i in left)
    full, _ = estimator.estimate([d.weights[i] for i in counted], [diff[i] for i in counted])
    return parts / total, full


def test_cost_questions_and_limits_of() -> None:
    """The cost cap in questions: the cap over answers x (prompt + the answer as far as the context leaves room + 1);
    the limits are read from a parameter snapshot and a missing one stays None."""
    assert build.cost_questions(1_000_000, 4_999, 0, 2, 65_536, 69_632) == 100
    assert build.cost_questions(1_000_000, 4_899, 100, 2, 65_536, 69_632) == 100
    # an answer longer than the output limit counts as far as the limit; a long prompt leaves less room
    assert build.cost_questions(10_000_000, 90_000, 0, 1, 65_536, 69_632) == 10_000_000 // (65_536 + 1)
    assert build.cost_questions(10_000_000, 90_000, 10_000, 1, 65_536, 69_632) == 10_000_000 // (10_000 + 59_632 + 1)
    snap = {"max_kl_tok": 0.25, "max_train_token_steps": 22_130_000, "train_time_budget_s": 3600, "max_stages": 5,
            "max_output_tokens": 65_536, "max_context_tokens": 69_632,
            "recipe": {"miner_bounds": [{"key": "steps", "high": 64.0}, {"key": "minibatches", "high": 2000.0}, {"key": "rank", "high": 64.0}]}}
    lim = build.limits_of(186, snap, 16_561, 108, [181, 182, 183, 184, 186])
    assert (lim.round, lim.drift_cap, lim.train_time_s, lim.stages_max, lim.passes_max, lim.updates_per_pass_max) == (186, 0.25, 3600, 5, 64, 2000)
    assert (lim.token_steps_cap, lim.cost_answers, lim.cost_answer_tokens, lim.cost_prompt_tokens) == (22_130_000, 2, 16_561, 108)
    assert lim.cost_questions == 22_130_000 // (2 * (108 + 16_561 + 1)) == 663
    bare = build.limits_of(7, {}, None, None, [])
    assert bare.round == 7 and bare.cost_questions is None
    assert all(getattr(bare, f) is None for f in ("drift_cap", "train_time_s", "stages_max", "passes_max", "updates_per_pass_max", "token_steps_cap"))
    # no answer length, or no prompt length: the cap stands, the count is not guessed
    assert build.limits_of(7, snap, None, 108, []).cost_questions is None
    assert build.limits_of(7, snap, 16_561, None, []).cost_questions is None


def test_with_updates() -> None:
    """A stage's updates are passes x updates per pass, an unset one at the file's published default (else 1), summed by
    the stage's kind; counting twice changes nothing."""
    def recipe(stages: list[StageRecipe], defaults: dict | None = None) -> Recipe:
        return Recipe(format="affine-batch-v4", stages=stages, defaults=defaults or {})

    one = metrics_batch.with_updates(recipe([StageRecipe(kind="reinforcement", prompts=64, rollouts=128)], {"steps": 1, "minibatches": 1}))
    assert (one.updates_imitation, one.updates_reinforcement, one.updates_mixed, one.stages[0].updates) == (0, 1, 0, 1)
    many = metrics_batch.with_updates(recipe([
        StageRecipe(kind="imitation", sft_rows=48, passes=1, updates_per_pass=12),
        StageRecipe(kind="imitation", sft_rows=35, passes=1, updates_per_pass=12),
        StageRecipe(kind="imitation", sft_rows=75, passes=1, updates_per_pass=12),
        StageRecipe(kind="reinforcement", prompts=83, rollouts=166, passes=1, updates_per_pass=8),
    ]))
    assert (many.updates_imitation, many.updates_reinforcement, many.updates_mixed) == (36, 8, 0)
    assert [s.updates for s in many.stages] == [12, 12, 12, 8]
    mixed = metrics_batch.with_updates(recipe([StageRecipe(kind="mixed", sft_rows=10, prompts=10, passes=3)], {"minibatches": 5}))
    assert (mixed.updates_imitation, mixed.updates_reinforcement, mixed.updates_mixed) == (0, 0, 15)
    assert metrics_batch.with_updates(many) == many


def test_real_limits_and_updates(core: Core) -> None:
    """The limits are the latest round's published parameters; the cost cap in questions follows from the fields beside
    it; every crowned file carries its update totals, and they are its stages' passes x updates per pass."""
    lim = core.limits
    if lim is None:
        pytest.skip("the build has no limits (no parameter snapshot cached)")
    snap = store.params_snapshot(str(store.round(lim.round).get("params_hash") or ""))
    assert snap is not None and lim.round == core.meta.latest_round
    assert (lim.drift_cap, lim.train_time_s, lim.stages_max, lim.token_steps_cap) == (
        snap["max_kl_tok"], snap["train_time_budget_s"], snap["max_stages"], snap["max_train_token_steps"])
    bounds = {b["key"]: int(b["high"]) for b in snap["recipe"]["miner_bounds"]}
    assert (lim.passes_max, lim.updates_per_pass_max) == (bounds["steps"], bounds["minibatches"])
    by_round = {r.round: r for r in core.rounds}
    read = [by_round[n].rollout.roles["head"].tokens_p50 for n in lim.cost_rounds]
    assert lim.cost_rounds == sorted(lim.cost_rounds) and 1 <= len(read) <= build.COST_ROUNDS
    assert lim.cost_answer_tokens == round(statistics.median(read))
    assert 50 <= lim.cost_prompt_tokens <= 400, lim.cost_prompt_tokens  # a question and the fixed instruction before it
    per_answer = lim.cost_prompt_tokens + min(lim.cost_answer_tokens, 65_536) + 1
    assert lim.cost_questions == lim.token_steps_cap // (lim.cost_answers * per_answer)
    assert core.batches
    for b in core.batches:
        rc = b.recipe
        assert rc is not None and None not in (rc.updates_imitation, rc.updates_reinforcement, rc.updates_mixed), b.round
        for kind, total in (("imitation", rc.updates_imitation), ("reinforcement", rc.updates_reinforcement), ("mixed", rc.updates_mixed)):
            want = sum((st.passes or rc.defaults.get("steps") or 1) * (st.updates_per_pass or rc.defaults.get("minibatches") or 1)
                       for st in rc.stages if st.kind == kind)
            assert total == want, (b.round, kind)
    known = {144: (256, 0), 149: (32, 1), 153: (36, 8), 163: (2550, 0), 183: (0, 1)}
    for b in core.batches:
        if b.round in known:
            assert (b.recipe.updates_imitation, b.recipe.updates_reinforcement) == known[b.round], b.round


def test_real_band_gains(core: Core) -> None:
    """The band parts and the left-out questions rebuild the published gains: three retests (confirmation.delta) and
    round 183's crown (its round row's crown.delta); round 183's means and spreads against a slow recount."""
    picks = [m for m in core.file_mix if m.band_gain_retest]
    if not picks or not any(m.round == 183 for m in core.file_mix):
        pytest.skip("the build has no band gains")
    cat, chosen = catalog.load_catalog(), {}
    for m in picks:
        sides, conf = store.retest_sides(m.retest_round), store.round(m.retest_round)["confirmation"]
        kind = (sides.rule, bool(conf.get("excluded_training_prompts")))
        chosen.setdefault(kind, (m, sides, conf))
    assert len(chosen) >= 3, chosen.keys()  # merged at once with and without left-out prompts, and after the retest
    for (rule, excluded), (m, sides, conf) in list(chosen.items())[:3]:
        validator = {q for p in catalog.batch_prompts(store.batch(m.round)) if (q := cat.base_id_for_prompt(p))} \
            if excluded else set()
        rebuilt, full = _rebuilt(m, m.retest_round, store.draw(m.retest_round), sides.new, sides.old,
                                 m.band_gain_retest, validator)
        assert rebuilt == pytest.approx(full, abs=1e-12) and abs(rebuilt - float(conf["delta"])) < 1e-6, (m.round, rule)
    m = {x.round: x for x in core.file_mix}[183]
    d = store.draw(183)
    rebuilt, full = _rebuilt(m, 183, d, [build.winner_string(d)], d.head, m.band_gain, set())
    crown = {r.round: r for r in core.rounds}[183].crown
    assert rebuilt == pytest.approx(full, abs=1e-12) and abs(rebuilt - crown.delta) < 1e-9
    idx = build.read_index(build.round_view_files()[183])  # the slow recount: one rate per row, per question
    rows = [p / a for q, k in idx.rows.items() if (a := (idx.before[q] or [0, 0])[1]) for p in [idx.before[q][0]] * k]
    qs = [b[0] / b[1] for q in idx.rows if (b := idx.before[q])]
    test = [b[0] / b[1] for q in idx.scored if (b := idx.before[q])]
    assert (m.bands.mean_rows, m.bands.sd_rows) == (pytest.approx(statistics.fmean(rows)),
                                                    pytest.approx(statistics.pstdev(rows)))
    assert (m.bands.mean_questions, m.bands.sd_questions) == (pytest.approx(statistics.fmean(qs)),
                                                              pytest.approx(statistics.pstdev(qs)))
    assert (m.test_mean, m.test_sd) == (pytest.approx(statistics.fmean(test)), pytest.approx(statistics.pstdev(test)))
    print(f"\nround 183: rows mean {m.bands.mean_rows:.3f} sd {m.bands.sd_rows:.3f}; test mean {m.test_mean:.3f} "
          f"sd {m.test_sd:.3f}; crown gain rebuilt {rebuilt * 100:.3f} points")


def test_band_gains_rules() -> None:
    ids = ["a", "b", "c", "d", "e", "f", "g"]
    weights = [1.0, 2.0, 1.0, 1.0, 1.0, 3.0, 5.0]
    band = {"a": "b20", "b": "b20", "c": "b80", "d": "none"}  # e, f: no record named, so no history
    got = build.band_gains(ids, weights, range(6), ["PPFP-PP"], ["PFFFPFP", "FFPFPPP"], band, {"b"})
    # b: the file's own question, left out; e: not run by the challenger; g (position 6): not among the positions
    assert {k: v.model_dump() for k, v in got.items()} == {
        "b20": {"n": 1, "gain": 0.5, "se": 0.0, "defender": 0.5, "challenger": 1.0},
        "b80": {"n": 1, "gain": -0.5, "se": 0.0, "defender": 0.5, "challenger": 0.0},
        "none": {"n": 2, "gain": pytest.approx(0.625), "se": pytest.approx(0.1875), "defender": pytest.approx(0.375),
                 "challenger": 1.0}}  # d weight 1 at +1, f weight 3 at +0.5
    assert build.band_gains(ids, weights, [], ["P" * 7], ["P" * 7], band, set()) == {}


def test_file_mix_band_gains(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    rv = tmp_path / "roundview"
    rv.mkdir()
    rows = [RvTrainRow(row=0)]
    crown = RoundIndex(round=300, questions=[
        RvQuestion(qid="q1", pos=0, w=1.0, group="miner", before=[1, 2], file=RvFile(rows=rows)),  # the file's own
        RvQuestion(qid="q2", pos=1, w=1.0, group="miner", before=[0, 4]),  # b0 before round 300
        RvQuestion(qid="q3", pos=2, w=1.0, group="miner"),  # never drawn before
        RvQuestion(qid="e1", pos=3, w=1.0, easy=True, group="original", before=[4, 4])],
        file=RvFileInfo(uid=9, others=[RvFileQuestion(qid="q9", before=[1, 4], rows=rows)]))
    retest = RoundIndex(round=301, questions=[
        RvQuestion(qid="q1", pos=0, w=1.0, group="miner", before=[3, 4]),
        RvQuestion(qid="q2", pos=1, w=1.0, group="miner", before=[1, 4]),  # b20 before round 301
        RvQuestion(qid="q4", pos=2, w=1.0, group="miner", before=[4, 4]),
        RvQuestion(qid="e1", pos=3, w=1.0, easy=True, group="original", before=[6, 6])])
    for idx in (crown, retest):
        (rv / f"r000{idx.round}.json").write_bytes(roundview.dump_index(idx))
    monkeypatch.setattr(build, "RV_DIR", rv)
    draws = {300: store.Draw(round=300, outcome="applied", task_ids=["q1", "q2", "q3", "e1"], weights=[1.0] * 4,
                             anchor_ids=["e1"], gate_positions=[0, 1, 2], anchor_positions=[3], head=["PFPP", "FFPP"],
                             winner="PPPF"),
             301: store.Draw(round=301, outcome="null", task_ids=["q1", "q2", "q4", "e1"], weights=[1.0] * 4,
                             anchor_ids=["e1"], gate_positions=[0, 1, 2], anchor_positions=[3], head=["PPPP", "PPPP"])}
    monkeypatch.setattr(store, "draw", draws.get)
    monkeypatch.setattr(store, "withdrawn", dict)
    sides = store.RetestSides(round=301, crown_round=300, rule="merge_after_retest", new=["PPPP", "PFPP"],
                              old=["FFPP", "FPFP"])  # the new model's strings, then the old one's
    monkeypatch.setattr(store, "retest_sides", lambda n: sides if n == 301 else None)
    batches = [BatchSummary.model_construct(round=300, uid=9, retest_round=301)]
    got, = build.file_mix(batches, {})
    gain = lambda d: {k: (v.n, v.gain) for k, v in d.items()}  # noqa: E731
    assert gain(got.band_gain) == {"b0": (1, 1.0), "none": (1, 0.0)}  # q1 left out; e1 an easy check, not scored
    assert gain(got.band_gain_retest) == {"b20": (1, 0.0), "b80": (1, 0.5)}  # q2 is in b20 by round 301
    assert got.retest_round == 301
    monkeypatch.setattr(store, "retest_sides", lambda n: None)  # a retest without strings: no retest gains
    assert build.file_mix(batches, {})[0].band_gain_retest == {}


# ---------------------------------------------------------------------------------------------------------------
# Plain labels for merged pull requests, joined at build time


def _pr(n: int, title: str, t: int, base: str = "main", guard: bool = False) -> PrRef:
    return PrRef(number=n, title=title, url=f"https://example.invalid/{n}", merged_at=t, base=base, guard=guard)


def _code_marker(*prs: PrRef) -> Marker:
    """A code marker as the derive step writes it (no labels yet)."""
    items = timeline._code_order(timeline._group(list(prs)))
    label = (timeline._short(items[0].prs[0].title, timeline.CODE_LABEL_MAX) if len(items) == 1
             else f"{len(items)} code changes")
    return Marker(round=7, kind="code", label=label, detail=timeline._code_detail(items),
                  evidence=timeline.EVIDENCE_CODE, prs=[p for it in items for p in it.prs])


def test_code_marker_with_one_labelled_change() -> None:
    m = _code_marker(_pr(366, "Fix miner docs for deferred crown merging", 100))
    out, = timeline.label_code_markers([m], {366: "Miner docs fix deferred crowns"})
    assert out.label == "Miner docs fix deferred crowns"
    assert out.detail == m.detail == "#366 Fix miner docs for deferred crown merging"  # one change: the title stays
    assert out.prs[0].label == "Miner docs fix deferred crowns" and out.prs[0].title == m.prs[0].title
    branches = _code_marker(_pr(363, "Model merge flag (main)", 100, "main"), _pr(364, "Model merge flag (v2)", 200, "v2"))
    assert branches.label == "Model merge flag (main)"  # one change merged into two branches
    out, = timeline.label_code_markers([branches], {364: "Merge flag modelled"})
    assert out.label == "Merge flag modelled" and [p.label for p in out.prs] == [None, "Merge flag modelled"]


def test_code_marker_with_several_changes() -> None:
    m = _code_marker(_pr(366, "Fix miner docs for deferred crown merging", 100),
                     _pr(367, "v2: make the math grader order-sensitive for letter strings and lists", 200))
    assert m.label == "2 code changes"
    out, = timeline.label_code_markers([m], {366: "Miner docs fix deferred crowns", 367: "Grader rejects reordered answers"})
    assert out.label == "2 code changes"
    assert out.detail == "#366 Miner docs fix deferred crowns; #367 Grader rejects reordered answers"
    half, = timeline.label_code_markers([m], {367: "Grader rejects reordered answers"})
    assert half.label == "2 code changes"
    assert half.detail == "#366 Fix miner docs for deferred crown merging; #367 Grader rejects reordered answers"
    same, = timeline.label_code_markers([m], {366: "Docs and grader fixed", 367: "Docs and grader fixed"})
    assert same.label == "Docs and grader fixed"  # one label: one change
    guarded = _code_marker(_pr(366, "Fix miner docs", 100), _pr(370, "Guard the pool", 200, guard=True))
    out, = timeline.label_code_markers([guarded], {366: "Docs fixed", 370: "Pool guard tightened"})
    assert out.detail == "Pool guard: #370 Pool guard tightened; #366 Docs fixed"


def test_code_markers_without_labels_are_unchanged() -> None:
    m = _code_marker(_pr(366, "Fix miner docs", 100), _pr(367, "Grader fix", 200))
    rule = Marker(round=7, kind="rule", label="Crown bar raised to 1.5", detail="d", evidence="e")
    assert timeline.label_code_markers([m, rule], {}) == [m, rule]
    assert timeline.label_code_markers([m, rule], {999: "Elsewhere"}) == [m, rule]
    assert all(p.label is None for p in m.prs)


def test_build_joins_pr_labels(monkeypatch: pytest.MonkeyPatch) -> None:
    path = config.DERIVED / "markers.json"
    if not (config.DERIVED / "round").exists() or not path.exists():
        pytest.skip("no derived round rows or markers")
    raw = TypeAdapter(list[Marker]).validate_json(path.read_bytes())
    monkeypatch.setattr(build.judge_run, "load_summary", lambda: None)
    core, _ = build.assemble()
    assert core.judge is None and core.markers == raw  # no judging job yet: the markers as derived
    code = next((m for m in raw if m.kind == "code" and len(m.prs) == 1), None)
    if code is None:
        pytest.skip("no code marker with one pull request")
    n = code.prs[0].number
    monkeypatch.setattr(build.judge_run, "load_summary", lambda: JudgeSummary(pr_labels={n: "A plain label"}))
    core, _ = build.assemble()
    got = next(m for m in core.markers if m.round == code.round and m.kind == "code")
    assert got.label == "A plain label" and got.prs[0].label == "A plain label"
    assert core.judge is not None and core.judge.pr_labels == {n: "A plain label"}


def _judge(**kw) -> JudgeSummary:
    return JudgeSummary(models={"a": "z-ai/glm-5.3", "b": "deepseek/deepseek-v4-pro-0813",
                                "b_fallback": "qwen/qwen3.8-max-0902"}, **kw)


JUDGES_NOTE = ("Rulings on questions, answers and training files come from two LLM judges (glm-5.3 and "
               "deepseek-v4-pro-0813). The first rules; anything it flags goes to the second, which rules without "
               "seeing the first. A ruling counts only when both agree.")


def test_judge_notes() -> None:
    assert build.judge_notes(None) == []
    assert build.judge_notes(_judge()) == [JUDGES_NOTE]  # no spend recorded yet
    spend = Spend(cap_usd=3.0, today_usd=0.815941,
                  backlog={"suspect": 273, "form": 136, "audit": 48, "file": 35, "failure": 58})
    assert build.judge_notes(_judge(spend=spend)) == [
        JUDGES_NOTE, "The judging job has spent $0.82 today of a $3 daily cap; 550 items are waiting."]
    capped = Spend(cap_usd=50.0, today_usd=50.0, stopped_by_cap=True, backlog={"file": 0})
    assert build.judge_notes(_judge(spend=capped))[1] == (
        "The judging job has spent $50.00 today of a $50 daily cap, and stopped at the cap; nothing is waiting.")
    assert build.judge_notes(_judge(spend=Spend(cap_usd=3.0, backlog={"file": 1})))[1].endswith("; 1 item is waiting.")
    assert build.judge_notes(JudgeSummary()) == [JUDGES_NOTE.replace(" (glm-5.3 and deepseek-v4-pro-0813)", "")]


def test_build_notes_on_the_judges(monkeypatch: pytest.MonkeyPatch) -> None:
    if not (config.DERIVED / "round").exists():
        pytest.skip("no derived round rows")
    monkeypatch.setattr(build.judge_run, "load_summary", lambda: None)
    core, _ = build.assemble()
    assert not any(n.startswith(("Rulings on", "The judging job")) for n in core.meta.notes)
    monkeypatch.setattr(build.judge_run, "load_summary", lambda: _judge(spend=Spend(cap_usd=3.0, today_usd=1.0)))
    core, _ = build.assemble()
    assert JUDGES_NOTE in core.meta.notes
    assert "The judging job has spent $1.00 today of a $3 daily cap; nothing is waiting." in core.meta.notes


OLD_WORDS = re.compile(r"\bpaid\b|\bpay\b|like-for-like|headline|signal strength|step size|\bmath\b|\bz\b|\bheads?\b",
                       re.IGNORECASE)


def test_glossary_in_plain_words() -> None:
    for term, text in build.GLOSSARY.items():
        assert not OLD_WORDS.search(term) and not OLD_WORDS.search(text), (term, text)
    assert {"Signal", "Luck", "Open problem", "Outside benchmarks", "Defending model", "Winner", "Entry"} \
        <= set(build.GLOSSARY)
    assert not {"Signal strength", "Step size", "Like-for-like pass rate", "Pass needing review"} & set(build.GLOSSARY)


def test_notes_in_plain_words(core: Core) -> None:
    for n in core.meta.notes:
        assert not OLD_WORDS.search(n), n
    bench = [n for n in core.meta.notes if n.startswith("Outside benchmarks")]
    assert all("public maths tests" in n for n in bench)


# ---------------------------------------------------------------------------------------------------------------
# Writing the site: a new tree beside dist/, one switch, and the store of question cards and full texts

T0 = 1_800_000_000  # the build time of the synthetic core: an unchanged rebuild makes the same bytes
INDEX = (b'<!doctype html>\n<html><head>\n<link rel="stylesheet" href="https://fonts.example/css">\n'
         b'<link rel="stylesheet" href="styles.css">\n<link rel="stylesheet" href="css/board.css">\n'
         b'<script src="vendor/lib.js"></script>\n<script type="module" src="js/main.js"></script>\n</head>\n'
         b'<body><a href="?page=monitor">Home</a></body></html>\n')
PAGE = {"index.html": INDEX, "styles.css": b"body{}", "js/main.js": b"import {a} from './a.js';",
        "js/a.js": b"export const a = 1;", "css/board.css": b".bd{}", "vendor/lib.js": b"/* lib */"}
OLD_STORE = {"q/index.json": b'{"cards": 1}', "q/dapo/1.json": b'{"id": "dapo:1"}', "full/index.json": b'{"files": 1}',
             "full/r000200/train.done": b'{"count": 1, "bytes": 4}', "full/r000200/train/0.json.gz": b"\x1f\x8b\x08"}


class Entry(BaseModel):
    """One path of a tree, read without following links."""

    kind: str  # "file", "link" or "dir"
    data: bytes = b""
    target: str = ""  # of a link
    inode: int = 0  # of a file


def _tree(root: Path) -> dict[str, Entry]:
    """Every path under ``root``, relative, never following a link."""
    out: dict[str, Entry] = {}
    for dirpath, dirnames, filenames in os.walk(root):
        for name in dirnames + filenames:
            p = Path(dirpath) / name
            rel = p.relative_to(root).as_posix()
            if p.is_symlink():
                out[rel] = Entry(kind="link", target=os.readlink(p))
            elif p.is_dir():
                out[rel] = Entry(kind="dir")
            else:
                out[rel] = Entry(kind="file", data=p.read_bytes(), inode=p.stat().st_ino)
    return out


def _content(root: Path) -> dict[str, Entry]:
    return {rel: e.model_copy(update={"inode": 0}) for rel, e in _tree(root).items()}


def _files(root: Path) -> list[str]:
    return [rel for rel, e in _tree(root).items() if e.kind == "file"]


def _write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def _core(built_at: int = T0) -> Core:
    meta = Meta(built_at=built_at, window_start=200, latest_round=201, latest_closed_at=2, archive_rounds=[],
                batch_rounds=[], links={}, glossary={}, group_labels={}, chars_bins=[], round_views=[200, 201])
    return Core(meta=meta, tripwires=[], markers=[], rounds=[_row(200), _row(201)], entries=[], batches=[], z_eras=[])


def _assemble(built_at: int = T0):
    return lambda: (_core(built_at), build.BuildReport(rounds=2, crowns=0, batches=0))


@pytest.fixture()
def home(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """A temporary home for whole builds: every path of config under it, a small site/, derived inputs of rounds 200
    and 201 (example shards, an entry shard, two round indexes) and a fixed core in place of assemble(), which needs
    the real derived tables."""
    home = tmp_path / "home"
    for attr, sub in (("DIST", "dist"), ("DIST_STAGE", "dist.tmp"), ("DIST_STORE", "dist.store"), ("STATE", "state"),
                      ("CACHE", "cache"), ("DERIVED", "derived"), ("SITE", "site"), ("RUN_LOCK", "state/run.lock"),
                      ("RUN_LOG", "state/run.log"), ("REFRESH_STATE", "state/refresh.json")):
        monkeypatch.setattr(config, attr, home / sub)
    for rel, data in PAGE.items():
        _write(config.SITE / rel, data)
    d = config.DERIVED
    for sub, n in (("train_rows", 200), ("test_rows", 201)):
        _write(d / sub / f"{config.round_id(n)}.json", Shard(round=n, questions={}).model_dump_json().encode())
    for n in (200, 201):
        _write(d / "roundview" / f"{config.round_id(n)}.json", RoundIndex(round=n).model_dump_json().encode())
    entry = EntryShard(round=201, queue_pos=0, uid=5, hotkey="h", drift=0.3, drift_cap=0.25, drift_watch=0.05,
                       n_questions=0, entry_pass_rate=0.5, head_pass_rate=0.5, counts={}, questions=[])
    _write(d / "entry" / "r000201_u5.json", entry.model_dump_json().encode())
    monkeypatch.setattr(build, "TRAIN_DIR", d / "train_rows")
    monkeypatch.setattr(build, "TEST_DIR", d / "test_rows")
    monkeypatch.setattr(build, "RV_DIR", d / "roundview")
    monkeypatch.setattr(build.catalog, "load_catalog", lambda: None)  # the shards name no question
    monkeypatch.setattr(store, "withdrawn", lambda: {})
    monkeypatch.setattr(store, "audit_rows", lambda: [])
    if build.entry_view is not None:
        monkeypatch.setattr(build.entry_view, "shard_paths", lambda: sorted((d / "entry").glob("r*_u*.json")))
    monkeypatch.setattr(build.judge_topics, "load_tags", lambda: {})  # no topic tags in this home
    monkeypatch.setattr(build, "questions_now", lambda tags=None: QuestionsNow(generated_at=T0))
    monkeypatch.setattr(build, "gain_rounds", lambda core, tags=None: GainRounds(generated_at=T0))
    monkeypatch.setattr(build, "assemble", _assemble())
    return home


def _old_layout() -> None:
    """dist/ as a build from before the store left it: data/q and data/full are directories."""
    for rel, data in OLD_STORE.items():
        _write(config.DIST / "data" / rel, data)
    _write(config.DIST / "index.html", b"old page")
    _write(config.DIST / "data" / "core.json", b"{}")


class _Quiet(http.server.SimpleHTTPRequestHandler):
    def log_message(self, format, *args) -> None:  # noqa: A002 - stdlib signature
        pass


def _serve(root: Path) -> http.server.ThreadingHTTPServer:
    """A preview server that reads ``root`` by path, as ``python3 -m http.server --directory`` does."""
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(_Quiet, directory=str(root)))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


_LOCAL = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _get(server: http.server.ThreadingHTTPServer, path: str) -> tuple[int, bytes]:
    try:
        with _LOCAL.open(f"http://127.0.0.1:{server.server_port}{path}", timeout=10) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as exc:
        return exc.code, b""


def test_first_build_into_an_empty_home(home: Path) -> None:
    assert not config.DIST.exists() and not config.DIST_STORE.exists()
    rep = build.build()
    dist = config.DIST
    assert rep.switch == "rename" and rep.files.linked == 0 and rep.files.written == len(_files(dist)) == 16  # habits.json too
    for rel, data in PAGE.items():
        assert rel == "index.html" or (dist / rel).read_bytes() == data  # index.html: see test_page_urls_*
    assert Core.model_validate_json((dist / "data" / "core.json").read_bytes()).meta.latest_round == 201
    assert build.VersionFile.model_validate_json((dist / "data" / "version.json").read_bytes()).built_at == T0
    for sub, names in (("ex", ["r000200.json", "r000201.json"]), ("entry", ["r000201_u5.json"]),
                       ("rv", ["r000200.json", "r000201.json"])):
        assert sorted(p.name for p in (dist / "data" / sub).iterdir()) == names
    assert QuestionsNow.model_validate_json((dist / "data" / "questions_now.json").read_bytes()).generated_at == T0
    assert GainRounds.model_validate_json((dist / "data" / "gain_rounds.json").read_bytes()).generated_at == T0
    for name in build.STORE_DIRS:
        link = dist / "data" / name
        assert link.is_symlink() and os.readlink(link) == f"../../dist.store/{name}"
        assert link.resolve() == (config.DIST_STORE / name).resolve() and link.is_dir()
    assert questions.q_root().resolve() == (config.DIST_STORE / "q").resolve()
    assert fulltext.full_root().resolve() == (config.DIST_STORE / "full").resolve()
    assert not os.path.lexists(config.DIST_STAGE) and not os.path.lexists(build.old_tree())
    assert (config.STATE / "last_build.json").exists()


def test_rebuild_without_change_rewrites_nothing(home: Path) -> None:
    build.build()
    build.build()  # the first build's events are stored now: from here on nothing changes
    before, tree = _tree(config.DIST), config.DIST.stat().st_ino
    rep = build.build()
    assert rep.switch == "exchange" and config.DIST.stat().st_ino != tree  # a new tree is in place
    assert _tree(config.DIST) == before  # the same paths, bytes and links, and every file the same inode
    assert rep.files.written == 0 and rep.files.copied == 0 and rep.files.linked == len(_files(config.DIST))
    assert not os.path.lexists(config.DIST_STAGE)


def test_a_build_that_fails_before_the_switch_leaves_the_site_as_it_was(home: Path,
                                                                        monkeypatch: pytest.MonkeyPatch) -> None:
    build.build()
    build.atomic_write(questions.card_path("dapo:1"), b'{"id": "dapo:1"}')
    before = _tree(config.DIST)
    old_core = (config.DIST / "data" / "core.json").read_bytes()
    paths = ("/data/core.json", "/index.html", "/js/main.js", "/data/q/dapo/1.json")
    want = {"/data/core.json": old_core, "/index.html": (config.DIST / "index.html").read_bytes(),
            "/js/main.js": PAGE["js/main.js"], "/data/q/dapo/1.json": b'{"id": "dapo:1"}'}
    server = _serve(config.DIST)
    seen: list[dict[str, tuple[int, bytes]]] = []
    real = build.write_round_indexes

    def failing(out_dir: Path, report: build.BuildReport, live: Path | None = None) -> None:
        real(out_dir, report, live)  # the new tree is half written
        seen.append({p: _get(server, p) for p in paths})
        raise RuntimeError("a writer failed")

    monkeypatch.setattr(build, "assemble", _assemble(T0 + 600))  # new data
    monkeypatch.setattr(build, "write_round_indexes", failing)
    try:
        with pytest.raises(RuntimeError, match="a writer failed"):
            build.build()
        assert _tree(config.DIST) == before  # byte for byte, and the same inodes
        for got in (seen[0], {p: _get(server, p) for p in paths}):  # during the build and after it
            assert got == {p: (200, data) for p, data in want.items()}
    finally:
        server.shutdown()
    assert os.path.lexists(config.DIST_STAGE)  # what the failed build left
    monkeypatch.setattr(build, "write_round_indexes", real)
    rep = build.build()
    assert rep.layout == ["removed dist.tmp/ left by an earlier build"] and rep.switch == "exchange"
    assert Core.model_validate_json((config.DIST / "data" / "core.json").read_bytes()).meta.built_at == T0 + 600


def test_cards_and_full_texts_move_into_the_store_once(home: Path) -> None:
    _old_layout()
    rep = build.build()
    assert rep.layout == ["moved data/q/ into dist.store/ and linked it",
                          "moved data/full/ into dist.store/ and linked it"]
    for name in build.STORE_DIRS:
        assert os.readlink(config.DIST / "data" / name) == f"../../dist.store/{name}"
    for rel, data in OLD_STORE.items():
        assert (config.DIST / "data" / rel).read_bytes() == data == (config.DIST_STORE / rel).read_bytes()
    # writers keep using the served paths: their files land in the store, and the next tree sees them
    build.atomic_write(questions.card_path("dapo:2"), b'{"id": "dapo:2"}')
    build.atomic_write(fulltext.train_path(201, 0), b"text")
    assert (config.DIST_STORE / "q" / "dapo" / "2.json").exists()
    assert (config.DIST_STORE / "full" / "r000201" / "train" / "0.json.gz").exists()
    rep = build.build()
    assert rep.layout == []  # nothing left to move
    assert questions.card_path("dapo:2").read_bytes() == b'{"id": "dapo:2"}'
    assert fulltext.train_path(201, 0).read_bytes() == b"text"
    assert all((config.DIST / "data" / rel).read_bytes() == data for rel, data in OLD_STORE.items())


def test_a_move_into_the_store_cut_short_stops_the_build(home: Path) -> None:
    build.build()
    _write(config.DIST_STORE / "q" / "dapo" / "1.json", b"in the store")
    link = config.DIST / "data" / "q"
    link.unlink()  # as if the link had not been made and a writer had made a directory there
    _write(link / "dapo" / "3.json", b"in the tree")
    before, kept = _tree(config.DIST), _tree(config.DIST_STORE)
    with pytest.raises(build.LayoutError, match="both .* exist"):
        build.build()
    assert _tree(config.DIST) == before and _tree(config.DIST_STORE) == kept


def test_a_conflict_on_one_store_directory_moves_neither(home: Path) -> None:
    _old_layout()
    _write(config.DIST_STORE / "full" / "index.json", b"already in the store")
    before = _tree(config.DIST)
    with pytest.raises(build.LayoutError, match="both .* exist"):
        build.build()
    assert _tree(config.DIST) == before and not os.path.lexists(config.DIST_STORE / "q")


def test_a_leftover_new_tree_is_cleared(home: Path, tmp_path: Path) -> None:
    build.build()
    outside = tmp_path / "outside"
    _write(outside / "keep.txt", b"keep")
    stage = config.DIST_STAGE
    _write(stage / "data" / "ex" / "r000200.json", b"half a shard")
    os.symlink(outside, stage / "data" / "ex" / "elsewhere")  # removing the tree must not follow a link
    os.symlink(build.store_link("q"), stage / "data" / "q")  # as a build makes it
    kept = _tree(config.DIST_STORE)
    rep = build.build()
    assert rep.layout == ["removed dist.tmp/ left by an earlier build"] and rep.switch == "exchange"
    assert not os.path.lexists(stage) and (outside / "keep.txt").read_bytes() == b"keep"
    assert _tree(config.DIST_STORE) == kept


def test_a_build_removes_only_its_own_trees(home: Path) -> None:
    build.build()
    for path in (config.DIST, config.DIST_STORE, config.DIST.parent / "other"):
        with pytest.raises(build.LayoutError, match="not removing"):
            build.remove_tree(path)
    # a leftover whose data/q is a directory may hold the only copy of its files: the build stops, nothing goes
    _write(config.DIST_STAGE / "data" / "q" / "dapo" / "9.json", b"only here")
    with pytest.raises(build.LayoutError, match="data/q is a directory"):
        build.build()
    assert (config.DIST_STAGE / "data" / "q" / "dapo" / "9.json").read_bytes() == b"only here"


def test_the_fallback_switch_gives_the_same_site(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    build.build()
    build.build()
    by_exchange = _content(config.DIST)
    monkeypatch.setattr(build, "exchange", lambda a, b: False)  # as where renameat2 is missing
    rep = build.build()
    assert rep.switch == "fallback" and rep.files.written == 0
    assert _content(config.DIST) == by_exchange
    assert not os.path.lexists(build.old_tree()) and not os.path.lexists(config.DIST_STAGE)
    # stopped between its two renames: no dist/, the old site in dist.old/, a complete new one in dist.tmp/
    os.rename(config.DIST, build.old_tree())
    _write(config.DIST_STAGE / "index.html", b"new")
    rep = build.build()
    assert rep.layout == ["put dist.old/ back as dist/ (an earlier switch stopped part way)",
                          "removed dist.tmp/ left by an earlier build"]
    assert _content(config.DIST) == by_exchange
    # stopped after both renames: the old tree is still at dist.old/
    _write(build.old_tree() / "index.html", b"old")
    assert build.build().layout == ["removed dist.old/ left by an earlier switch"]
    assert not os.path.lexists(build.old_tree()) and _content(config.DIST) == by_exchange


def test_exchange_swaps_two_directories(tmp_path: Path) -> None:
    a, b = tmp_path / "a", tmp_path / "b"
    _write(a / "x", b"a")
    _write(b / "x", b"b")
    inode = a.stat().st_ino
    if not build.exchange(a, b):
        pytest.skip("renameat2(RENAME_EXCHANGE) is not available here")
    assert (a / "x").read_bytes() == b"b" and (b / "x").read_bytes() == b"a" and b.stat().st_ino == inode
    with pytest.raises(FileNotFoundError):
        build.exchange(a, tmp_path / "missing")


def test_builds_never_delete_from_the_store(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _old_layout()
    build.build()
    kept = _tree(config.DIST_STORE)
    assert {rel for rel, e in kept.items() if e.kind == "file"} == set(OLD_STORE)
    real = build.write_shards

    def failing(*args, **kwargs) -> None:
        raise OSError("disk full")

    for step in ("again", "failing", "after the failure", "fallback", "a round gone"):
        if step == "failing":
            monkeypatch.setattr(build, "write_shards", failing)
        else:
            monkeypatch.setattr(build, "write_shards", real)
        if step == "fallback":
            monkeypatch.setattr(build, "exchange", lambda a, b: False)
        if step == "a round gone":
            (config.DERIVED / "test_rows" / "r000201.json").unlink()
        if step == "failing":
            with pytest.raises(OSError, match="disk full"):
                build.build()
        else:
            build.build()
        assert _tree(config.DIST_STORE) == kept, step
    assert sorted(p.name for p in (config.DIST / "data" / "ex").iterdir()) == ["r000200.json"]


def test_a_second_build_waits_for_the_first(home: Path) -> None:
    config.STATE.mkdir(parents=True)
    done: list[build.BuildReport] = []
    with open(config.STATE / build.LOCK_FILE, "a+") as held:
        fcntl.flock(held, fcntl.LOCK_EX)  # a build in progress
        waiting = threading.Thread(target=lambda: done.append(build.build()))
        waiting.start()
        waiting.join(0.5)
        assert waiting.is_alive() and not done and not config.DIST.exists() and not config.DIST_STAGE.exists()
    waiting.join(30)  # the lock went with the file
    assert done and done[0].switch == "rename"


_HOLD = ("import fcntl, sys\n"
         "f = open(sys.argv[1], 'a+')\n"
         "fcntl.flock(f, fcntl.LOCK_EX)\n"
         "print('held', flush=True)\n"
         "sys.stdin.read()\n")  # holds the lock, as `all` does, until its stdin closes


def test_a_build_alone_does_nothing_while_a_run_holds_the_run_lock(home: Path,
                                                                   capsys: pytest.CaptureFixture[str]) -> None:
    config.STATE.mkdir(parents=True)
    run = subprocess.Popen([sys.executable, "-c", _HOLD, str(config.RUN_LOCK)], stdin=subprocess.PIPE,
                           stdout=subprocess.PIPE, text=True)  # an `all` run in another process
    try:
        assert run.stdout.readline().strip() == "held"
        assert cli.cmd_build(argparse.Namespace()) == 0  # at once: that run builds when it ends
        assert "build: another run is in progress; nothing to do" in capsys.readouterr().out
        assert not os.path.lexists(config.DIST) and not os.path.lexists(config.DIST_STAGE)
    finally:
        run.stdin.close()
        run.wait(10)
    assert cli.cmd_build(argparse.Namespace()) == 0 and (config.DIST / "data" / "core.json").exists()


def test_the_build_inside_all_does_not_wait_on_its_own_run(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cli, "cmd_refresh", lambda args: 0)
    monkeypatch.setattr(cli, "cmd_derive", lambda args: 0)
    monkeypatch.setattr(store, "refresh_state", lambda: None)  # cached: the real one stays out of this home
    codes: list[int] = []
    run = threading.Thread(target=lambda: codes.append(cli.cmd_all(argparse.Namespace(archives=0))), daemon=True)
    run.start()
    run.join(30)
    assert not run.is_alive() and codes == [0]  # built while holding the run lock
    assert (config.DIST / "data" / "core.json").exists() and "exit=0 " in config.RUN_LOG.read_text()


def test_what_the_build_does_not_write_is_kept(home: Path) -> None:
    build.build()
    dist = config.DIST
    _write(dist / "robots.txt", b"User-agent: *")
    _write(dist / "data" / "notes.txt", b"notes")
    _write(dist / "data" / "extra" / "deep" / "f.json", b"{}")
    os.symlink("notes.txt", dist / "data" / "notes-link")
    _write(dist / "data" / ".tmp-x1y2", b"half")  # left by an interrupted write: not kept
    _write(dist / "js" / "old.js", b"no longer in site/")  # page code is rebuilt from site/: not kept
    inodes = {rel: (dist / rel).stat().st_ino for rel in ("robots.txt", "data/notes.txt", "data/extra")}
    rep = build.build()
    assert rep.carried == ["robots.txt", "data/extra", "data/notes-link", "data/notes.txt"]
    assert {rel: (dist / rel).stat().st_ino for rel in inodes} == inodes  # files linked, the folder moved
    assert (dist / "data" / "extra" / "deep" / "f.json").read_bytes() == b"{}"
    assert os.readlink(dist / "data" / "notes-link") == "notes.txt" and (dist / "data" / "notes-link").read_bytes()
    assert not os.path.lexists(dist / "data" / ".tmp-x1y2") and not os.path.lexists(dist / "js" / "old.js")


# ---------------------------------------------------------------------------------------------------------------
# Versioned page code: every page-code URL carries its file's content hash

IMPORT_MAP = re.compile(r'<script type="importmap">\s*(\{.*?\})\s*</script>', re.S)
AW_CODE = re.compile(r'<meta name="aw-code" content="([0-9a-f]{10})">')


def _versions(html: str) -> dict[str, str]:
    """What each URL of index.html carries as ?v=: tag attributes by path, import map entries by path + "#map"."""
    out = {u.partition("?v=")[0]: u.partition("?v=")[2] for u in re.findall(r'(?:href|src)="([^"]+\?v=[^"]+)"', html)}
    m = IMPORT_MAP.search(html)
    for key, url in json.loads(m.group(1))["imports"].items() if m else []:
        assert url.startswith(key + "?v="), (key, url)
        out[key.removeprefix("./") + "#map"] = url.partition("?v=")[2]
    return out


def test_page_urls_carry_their_content_hashes(home: Path) -> None:
    rep = build.build()
    html = (config.DIST / "index.html").read_text("utf-8")
    sha = {rel: hashlib.sha256(data).hexdigest()[:10] for rel, data in PAGE.items()}
    assert _versions(html) == {"styles.css": sha["styles.css"], "css/board.css": sha["css/board.css"],
                               "vendor/lib.js": sha["vendor/lib.js"], "js/main.js": sha["js/main.js"],
                               "js/main.js#map": sha["js/main.js"], "js/a.js#map": sha["js/a.js"]}
    assert 'href="https://fonts.example/css"' in html and 'href="?page=monitor"' in html  # left as they were
    assert html.index('<meta name="aw-code"') < html.index('type="importmap"') < html.index('type="module"')
    v = build.VersionFile.model_validate_json((config.DIST / "data" / "version.json").read_bytes())
    assert AW_CODE.findall(html) == [v.code] == [rep.code] == [build.code_hash(sha)]
    assert (config.SITE / "index.html").read_bytes() == INDEX  # the source stays plain


def test_a_changed_module_changes_its_own_url_and_nothing_else(home: Path) -> None:
    first = build.build()
    html, files = (config.DIST / "index.html").read_text("utf-8"), _tree(config.DIST)
    (config.SITE / "js" / "a.js").write_bytes(b"export const a = 2;")
    rep = build.build()
    now, after = (config.DIST / "index.html").read_text("utf-8"), _tree(config.DIST)
    old, new = _versions(html), _versions(now)
    assert {k for k in new if new[k] != old[k]} == {"js/a.js#map"} and set(new) == set(old)
    assert now != html and rep.code != first.code
    assert build.VersionFile.model_validate_json((config.DIST / "data" / "version.json").read_bytes()).code == rep.code
    kept = {rel for rel, e in files.items() if e.kind == "file" and after[rel].inode == e.inode}
    assert {"js/main.js", "styles.css", "css/board.css", "vendor/lib.js"} <= kept  # the same files, linked
    assert not {"js/a.js", "index.html", "data/version.json"} & kept


def test_page_index_needs_a_place_for_the_map() -> None:
    hashes = {"js/main.js": "0123456789"}
    with pytest.raises(ValueError, match="no module script"):
        build.page_index("<html><head></head><body></body></html>", hashes, "c")
    plain = build.page_index("<html><head></head></html>", {}, "c")  # no modules: only the code hash
    assert plain == '<html><head><meta name="aw-code" content="c">\n</head></html>'


def _cache_rule(server: http.server.ThreadingHTTPServer, path: str, **headers: str) -> tuple[int, str | None]:
    req = urllib.request.Request(f"http://127.0.0.1:{server.server_port}{path}", headers=headers)
    try:
        with _LOCAL.open(req, timeout=10) as r:
            return r.status, r.headers["Cache-Control"]
    except urllib.error.HTTPError as exc:
        return exc.code, exc.headers["Cache-Control"]


def test_serve_sends_the_cache_rule_of_the_box(tmp_path: Path) -> None:
    for rel in ("index.html", "js/main.js", "vendor/lib.js", "data/version.json"):
        _write(tmp_path / rel, b"x")
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0),
                                             functools.partial(cli.ServeHandler, directory=str(tmp_path)))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        got = {p: _cache_rule(server, p) for p in ("/", "/index.html?page=monitor", "/js/main.js?v=0123456789",
                                                    "/data/version.json?t=1", "/vendor/lib.js?v=0123456789",
                                                    "/missing.js")}
        later = _cache_rule(server, "/index.html", **{"If-Modified-Since": "Fri, 01 Jan 2100 00:00:00 GMT"})
    finally:
        server.shutdown()
        server.server_close()
    week = cli.VENDOR_CACHE
    assert got == {"/": (200, "no-cache"), "/index.html?page=monitor": (200, "no-cache"),
                   "/js/main.js?v=0123456789": (200, "no-cache"), "/data/version.json?t=1": (200, "no-cache"),
                   "/vendor/lib.js?v=0123456789": (200, week), "/missing.js": (404, "no-cache")}
    assert week == "public, max-age=604800" and later == (304, "no-cache")


# ---------------------------------------------------------------------------------------------------------------
# The removed-as-broken list by day, and what the judges had ruled on it before


def _at(when: str) -> int:
    return int(dt.datetime.fromisoformat(when).replace(tzinfo=dt.UTC).timestamp())


def _ruling(qid: str, when: str, status: str = "agreed", ruling: str = "key_wrong") -> QuestionVerdict:
    return QuestionVerdict(qid=qid, task="suspect", status=status, key_ruling=ruling, judged_at=_at(when))


def test_removal_days_rules() -> None:
    rows = [("gen:1", "quality:bad_key", "2026-11-28"),  # both judges, the day before: flagged
            ("gen:2", "quality:ill_posed", "2026-11-28"),  # both judges, the same day (late evening UTC)
            ("gen:3", "quality:bad_key", "2026-11-28"),  # both judges, the day after: not counted
            ("gen:4", "multi_answer", "2026-11-28"),  # the second judge disagreed, the day before: one judge
            ("gen:5", "quality:bad_key", "2026-11-28"),  # passed by the judges the day before: ruled fine
            ("dapo:6", "quality:bad_key", "2026-11-29"),  # never ruled on
            ("gen:7", "quality:bad_key", "2026-11-29"),  # ruled a second before midnight UTC: the day before
            ("gen:8", "quality:bad_key", "2026-11-29"),  # ruled at midnight UTC: the same day
            ("gen:9", "quality:bad_key", "2026-11-29"),  # flagged before and again the same day: flagged once
            ("gen:10", "quality:bad_key", "2026-11-29")]  # a pass, then both judges flag it: flagged, not fine
    wd = {q: store.WithdrawnRow(id=q, reason=r, added_at=d) for q, r, d in rows}
    rulings = [_ruling("gen:1", "2026-11-27T12:00:00"),
               _ruling("gen:2", "2026-11-28T23:00:00", ruling="unclear"),
               _ruling("gen:3", "2026-11-29T01:00:00"),
               _ruling("gen:4", "2026-11-27T12:00:00", status="disputed", ruling="unclear"),
               _ruling("gen:5", "2026-11-27T12:00:00", status="single", ruling="key_right"),
               _ruling("gen:7", "2026-11-28T23:59:59"),
               _ruling("gen:8", "2026-11-29T00:00:00"),
               _ruling("gen:9", "2026-11-27T08:00:00"), _ruling("gen:9", "2026-11-29T08:00:00"),
               _ruling("gen:10", "2026-11-26T08:00:00", status="single", ruling="key_right"),
               _ruling("gen:10", "2026-11-28T08:00:00", ruling="unclear")]
    out = {d.date: d for d in build.removal_days(wd, rulings)}
    assert list(out) == ["2026-11-28", "2026-11-29"]  # oldest first, one row per day with a removal
    a, b = out["2026-11-28"], out["2026-11-29"]
    assert (a.removed, a.flagged, a.flagged_one, a.flagged_same_day, a.ruled_fine) == (5, 1, 2, 1, 1)
    assert (b.removed, b.flagged, b.flagged_one, b.flagged_same_day, b.ruled_fine) == (5, 3, 3, 1, 0)
    assert a.by_reason == {"wrong key": 3, "ill-posed": 1, "several valid answers": 1}
    assert b.by_source == {"original": 1, "miner": 4}
    assert build.removal_days(wd, []) == [d.model_copy(update={"flagged": 0, "flagged_one": 0, "flagged_same_day": 0,
                                                               "ruled_fine": 0}) for d in out.values()]


def _utc(t: int) -> str:
    return dt.datetime.fromtimestamp(t, dt.UTC).strftime("%Y-%m-%d")


def test_real_removals(core: Core) -> None:
    wd = store.withdrawn()
    if not wd:
        pytest.skip("the removed-as-broken list is not cached")
    assert all(r.added_at for r in wd.values())  # every row has its day today
    assert sum(d.removed for d in core.removals) == len(wd)
    assert [d.date for d in core.removals] == sorted({r.added_at[:10] for r in wd.values()})
    for d in core.removals:
        assert sum(d.by_reason.values()) == d.removed == sum(d.by_source.values()), d.date
        assert d.flagged <= d.flagged_one and d.flagged + d.flagged_same_day + d.ruled_fine <= d.removed, d.date
    # every count again, straight from judge.json with plain code
    path = config.DERIVED / "judge.json"
    raw = json.loads(path.read_text("utf-8")) if path.exists() else {}
    rulings: dict[str, list[tuple[str, str, str]]] = {}
    for v in [*raw.get("suspects", []), *raw.get("audit_recent", []), *raw.get("audit_faults", []),
              *raw.get("screen_checks", [])]:
        if v.get("judged_at"):
            rulings.setdefault(v["qid"], []).append((_utc(v["judged_at"]), v["status"], v["key_ruling"]))
    want: dict[str, list[int]] = {}
    for qid, row in wd.items():
        n = want.setdefault(row.added_at[:10], [0, 0, 0, 0])
        mine = rulings.get(qid, [])
        both_before = any(day < row.added_at[:10] and s == "agreed" and k in ("key_wrong", "unclear") for day, s, k in mine)
        both_same = any(day == row.added_at[:10] and s == "agreed" and k in ("key_wrong", "unclear") for day, s, k in mine)
        one_before = any(day < row.added_at[:10] and k != "key_right" for day, s, k in mine)
        any_before = any(day < row.added_at[:10] for day, _, _ in mine)
        n[0] += both_before
        n[1] += one_before
        n[2] += both_same and not both_before
        n[3] += any_before and not one_before
    assert {d.date: [d.flagged, d.flagged_one, d.flagged_same_day, d.ruled_fine] for d in core.removals} == want


def test_fixture_removals_follow_its_own_list() -> None:
    data = Path(__file__).resolve().parent.parent / "dist_fixture" / "data"
    if not (data / "core.json").exists():
        pytest.skip("dist_fixture/ has not been built (python3 tests/make_fixture.py)")
    fx = Core.model_validate_json((data / "core.json").read_bytes())
    broken = QuestionsNow.model_validate_json((data / "questions_now.json").read_bytes()).broken
    assert sum(d.removed for d in fx.removals) == len(broken) and len(fx.removals) >= 2
    words: dict[str, int] = {}
    for w in broken.values():
        words[w] = words.get(w, 0) + 1
    assert {k: sum(d.by_reason.get(k, 0) for d in fx.removals) for k in words} == words
    assert sum(d.flagged for d in fx.removals) >= 1  # a question the judges flagged before the guard removed it
