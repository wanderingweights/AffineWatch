"""The live-monitor layer: tiles as of any round, the round in progress, events between builds, the build id and the
simulated variants. Fast and offline: synthetic inputs for every rule, and read-only checks of the real build that
skip when it is absent. Exact facts about real data only for closed rounds up to 182.
"""

from __future__ import annotations

import importlib.util
import re
import subprocess
import sys
from pathlib import Path

import orjson
import pytest

from affinewatch import build, config, events, tripwires
from affinewatch.judge.schema import FileReview, Interval, JudgeSummary, RollingAudit
from affinewatch.models import (
    AuditGroup,
    AuditSummary,
    BatchSummary,
    CleanupNow,
    Core,
    EntryRow,
    EntryShard,
    Est,
    Event,
    FlaggedEntry,
    LiveRound,
    Marker,
    Meta,
    PoolRound,
    PrRef,
    Rate,
    Recipe,
    Retest,
    RoundRow,
)

REPO = Path(__file__).resolve().parent.parent
CORE_PATH = config.DIST / "data" / "core.json"
VERSION_PATH = config.DIST / "data" / "version.json"
SIM_PATH = REPO / "tools" / "simulate_core.py"
HISTORY_FIELDS = {"series", "prev_state", "delta_text", "normal_text", "state_since", "changed_recently"}


def _sim():
    spec = importlib.util.spec_from_file_location("simulate_core", SIM_PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


simulate_core = _sim()


@pytest.fixture(scope="module")
def core() -> Core:
    if not CORE_PATH.exists():
        pytest.skip("dist/data/core.json is absent; run `python3 -m affinewatch build`")
    c = Core.model_validate_json(CORE_PATH.read_bytes())
    if any(n.startswith("FIXTURE:") for n in c.meta.notes):
        pytest.skip("dist/ holds fixture data")
    return c


@pytest.fixture(scope="module")
def parts(core: Core) -> tripwires.CoreParts:
    return tripwires.CoreParts.of(core)


def _row(n: int, **kw) -> RoundRow:
    base = dict(round=n, opened_at=1000 * n, closed_at=1000 * n + 900, outcome="null", seats=4, skipped=0,
                head_version_id="h", params_hash="p", n_tasks=100, n_scored=4, top_drift=0.01, top_drift_uid=7,
                wall_total_s=900)
    base.update(kw)
    return RoundRow(**base)


def _core(rows: list[RoundRow], flagged: list[FlaggedEntry] | None = None, built_at: int = 5000,
          judge: JudgeSummary | None = None, audit: AuditSummary | None = None) -> Core:
    flagged = flagged or []
    meta = Meta(built_at=built_at, window_start=rows[0].round, latest_round=rows[-1].round,
                latest_closed_at=rows[-1].closed_at, archive_rounds=[], batch_rounds=[], links={}, glossary={},
                group_labels={}, chars_bins=[])
    parts = tripwires.CoreParts(rounds=rows, window_start=rows[0].round, flagged=flagged, judge=judge, audit=audit)
    return Core(meta=meta, tripwires=tripwires.with_history(parts), markers=[], rounds=rows, entries=[], batches=[],
                z_eras=[], flagged_entries=flagged, judge=judge, audit=audit)


# the one-off audit: 26 of 200 broken (13%)
ONE_OFF = AuditSummary(n=200, rounds=[1, 2, 3], by_verdict={"ok": 174, "wrong_key": 26},
                       by_group={"miner": AuditGroup(n=120, broken=20, rate=Rate(value=20 / 120)),
                                 "original": AuditGroup(n=80, broken=6, rate=Rate(value=6 / 80))},
                       overall=Rate(value=0.13, lo=0.09, hi=0.18, n=200))


def _rolling(n: int, broken: int) -> JudgeSummary:
    """A judge summary whose rolling audit has ruled ``n`` questions, ``broken`` of them broken."""
    v = broken / n
    return JudgeSummary(audit=RollingAudit(n=n, broken=broken, rate=Interval(value=v, lo=v / 2, hi=min(1.0, 2 * v), n=n)))


def _caps(_: str) -> int:
    return 6


# ---------------------------------------------------------------------------------------------------------------
# Tiles as of a round


def test_as_of_latest_equals_the_build(core: Core, parts: tripwires.CoreParts) -> None:
    now = tripwires.compute(parts, as_of=core.meta.latest_round)
    assert [t.model_dump(exclude=HISTORY_FIELDS) for t in now] == \
           [t.model_dump(exclude=HISTORY_FIELDS) for t in core.tripwires]


def test_series_ends_with_the_tile(core: Core) -> None:
    closed = [r.round for r in core.rounds]
    for t in core.tripwires:
        rounds = [p.round for p in t.series]
        assert 1 <= len(rounds) <= tripwires.HISTORY_N, t.id
        assert rounds == closed[-len(rounds):], t.id  # consecutive closed rounds, ending at the latest
        assert t.series[-1].value == t.value and t.series[-1].state == t.state, t.id
        assert t.normal_text, t.id
        if t.id in tripwires.NOW_ONLY:  # measured now: one point, no earlier state to change from
            assert len(rounds) == 1 and t.prev_state is None and t.delta_text == "", t.id
            continue
        assert t.prev_state == t.series[-2].state, t.id
        assert t.delta_text, t.id


def test_history_is_as_of_each_round(parts: tripwires.CoreParts, core: Core) -> None:
    for t in core.tripwires:
        for p in t.series[-3:]:
            then = {x.id: x for x in tripwires.compute(parts, as_of=p.round)}[t.id]
            assert (then.value, then.state) == (p.value, p.state), (t.id, p.round)


def test_retest_reuse_as_of_182(parts: tripwires.CoreParts) -> None:
    tile = {t.id: t for t in tripwires.compute(parts, as_of=182)}["retest_reuse"]
    assert tile.value_text == "14 of 80" and tile.state == "alarm"
    assert tile.round == 181
    assert tile.why.startswith("14 of 80 trained questions were in the retest")


def test_broken_share_has_no_past(parts: tripwires.CoreParts) -> None:
    """The broken share is measured now: as of an earlier round there is no reading of it."""
    for n in (172, 183):
        tile = {t.id: t for t in tripwires.compute(parts, as_of=n)}["broken_cleanup"]
        assert tile.state == "unknown" and tile.value is None, n
    assert tripwires.last_removal_round(tripwires.cut(parts, 172).rounds) == 172


def test_crown_reads_pending_before_its_retest(parts: tripwires.CoreParts) -> None:
    cut = {r.round: r for r in tripwires.cut(parts, 181).rounds}
    assert cut[181].crown_status == "pending" and cut[181].crown_retest is None
    assert cut[179].crown_status == "unpaid"  # retested in 180
    assert max(cut) == 181
    assert all(b.retest_round is None or b.retest_round <= 181 for b in tripwires.cut(parts, 181).batches)


def test_texts_lead_with_the_reading_and_skip_old_incidents(core: Core) -> None:
    latest = core.meta.latest_round
    for t in core.tripwires:
        for m in re.finditer(r"\bRound (\d+)", t.why):
            assert int(m.group(1)) >= latest - 5, (t.id, t.why)
        if t.state != "unknown":
            assert t.round is not None, t.id
            first = t.why.split(". ")[0]
            assert re.search(r"\d", first[:12]), (t.id, first)  # opens with a number


BANNED = ("paid", "hand check", "hand-checked", "0 rounds ago")


def _tile_texts(t: tripwires.Tripwire) -> list[str]:
    return [t.label, t.value_text, t.why, t.threshold_text, t.delta_text, t.normal_text]


def test_one_rule_line_and_no_banned_words(core: Core) -> None:
    for t in core.tripwires:
        assert t.threshold_text == "", t.id
        assert " · " in t.normal_text and t.normal_text.split(" · ")[0].startswith(("Typical", "No readings")), t.id
        for text in _tile_texts(t):
            for word in BANNED:
                assert word not in text.lower(), (t.id, word, text)


def test_core_json_never_says_hand_check() -> None:
    if not CORE_PATH.exists():
        pytest.skip("no build")
    raw = CORE_PATH.read_text(encoding="utf-8").lower()
    assert "hand check" not in raw and "hand-checked" not in raw


def test_operations_last_and_tile_order(core: Core) -> None:
    assert [t.id for t in core.tripwires] == ["key_exposure", "drift", "retest_reuse", "crown_noise", "progress",
                                              "broken_cleanup", "grader", "operations"]


def test_state_run_rule() -> None:
    def run(states: str) -> tuple[int | None, bool]:
        code = {"o": "ok", "w": "watch", "a": "alarm", "u": "unknown"}
        return tripwires.state_run([(100 + i, code[c]) for i, c in enumerate(states)])

    assert run("aaaaaa") == (100, False)
    assert run("ooaaaa") == (102, False)  # changed 4 rounds back: not recent
    assert run("oooaaa") == (103, True)  # changed 3 rounds back
    assert run("aaaaaw") == (105, True)
    assert run("aaawaa") == (104, True)  # a one-round blip inside the last 3 rounds counts
    assert run("w") == (100, False)
    assert run("") == (None, False)


def test_state_since_matches_full_window(parts: tripwires.CoreParts, core: Core) -> None:
    closed = [r.round for r in core.rounds]
    states = {r: {t.id: t.state for t in tripwires.compute(parts, as_of=r)} for r in closed}
    for t in core.tripwires:
        assert t.state_since is not None and t.state_since <= core.meta.latest_round, t.id
        if t.id in tripwires.NOW_ONLY:  # no per-round past: its run starts now and it has not changed recently
            assert t.state_since == core.meta.latest_round and not t.changed_recently, t.id
            continue
        run = [r for r in closed if r >= t.state_since]
        assert all(states[r][t.id] == t.state for r in run), t.id
        before = [r for r in closed if r < t.state_since]
        if before:
            assert states[before[-1]][t.id] != t.state, t.id
        recent = any(states[r][t.id] != t.state for r in closed[-4:-1])
        assert t.changed_recently == recent, t.id
        if t.prev_state == t.state:
            n = len(run)
            assert t.delta_text.startswith(
                f"{tripwires.STATE_LABEL[t.state]} since round {t.state_since} ({n} {'round' if n == 1 else 'rounds'})"
            ), (t.id, t.delta_text)


def test_broken_reading_is_the_pages_rule() -> None:
    """The rolling audit from ROLLING_MIN rulings on, else the one-off audit over all its questions; never the pool."""
    oneoff = tripwires.broken_reading(None, ONE_OFF)
    assert (oneoff.source, oneoff.value, oneoff.n, oneoff.broken) == ("audit", 0.13, 200, 26)
    at_min = tripwires.broken_reading(_rolling(tripwires.ROLLING_MIN, 3), ONE_OFF)
    assert (at_min.source, at_min.value, at_min.n) == ("rolling", 3 / tripwires.ROLLING_MIN, tripwires.ROLLING_MIN)
    below = tripwires.broken_reading(_rolling(tripwires.ROLLING_MIN - 1, 3), ONE_OFF)
    assert (below.source, below.value) == ("audit", 0.13)
    assert tripwires.broken_reading(JudgeSummary(), ONE_OFF).source == "audit"  # the judges have no rolling audit yet
    assert tripwires.broken_reading(None, None) is None


def test_broken_tile_rule() -> None:
    def pool(removed: int = 0, **kw) -> PoolRound:  # the in-pool share is set and must be ignored
        return PoolRound(active_size=10_000, mix={"miner": 10_000}, admitted=removed, recycled=removed,
                         retired_by_reason={"withdrawn": removed} if removed else {}, eligible=0,
                         broken_share_test=Rate(value=0.02), audit_in_pool=170, audit_broken_in_pool=4, **kw)

    stale = [_row(n, pool=pool()) for n in range(1, 20)]
    tile = tripwires.broken_cleanup(stale, tripwires.broken_reading(_rolling(50, 5), ONE_OFF))
    assert (tile.value, tile.state, tile.round) == (0.1, "watch", 19)  # 10%: above the watch line, not above alarm
    assert tile.why == ("About 10% of test questions are broken (5% to 20%), from 50 questions checked by two judges in "
                        "the last 30 days.")
    assert tripwires.broken_cleanup(stale, tripwires.broken_reading(_rolling(50, 6), ONE_OFF)).state == "alarm"
    fresh = [*stale[:-1], _row(19, pool=pool(removed=997))]  # a removal in the last 10 rounds: never alarm
    assert tripwires.broken_cleanup(fresh, tripwires.broken_reading(_rolling(50, 6), ONE_OFF)).state == "watch"
    fallback = tripwires.broken_cleanup(stale, tripwires.broken_reading(_rolling(29, 6), ONE_OFF))
    assert (fallback.value, fallback.state) == (0.13, "alarm")
    assert fallback.why == "About 13% of questions were broken in a one-off audit of 200."
    assert tripwires.broken_cleanup(stale, tripwires.broken_reading(_rolling(50, 2), None)).state == "ok"  # 4%
    assert tripwires.broken_cleanup(stale, None).state == "unknown"


def test_tile_wording_from_the_review(parts: tripwires.CoreParts) -> None:
    tiles = {t.id: t for t in tripwires.compute(parts, as_of=182)}
    assert tiles["retest_reuse"].why == ("14 of 80 trained questions were in the retest: 13 miner-submitted, "
                                         "1 imported, 0 original pool. The validator excludes original-pool "
                                         "questions only (4 here).")
    crown = tiles["crown_noise"]
    assert re.fullmatch(r"\d+ of \d+ passed the retest\. Typical crown: [+-]\d+\.\d points when crowned, "
                        r"[+-]\d+\.\d on retest; two runs of the same model differ by \d+\.\d\.", crown.why), crown.why
    assert re.fullmatch(r"Headline [+-]\d+\.\d, like-for-like [+-]\d+\.\d", tiles["progress"].value_text)
    assert "means of" not in tiles["progress"].why
    assert re.fullmatch(r"[\d,]+ of [\d,]+ passes certainly wrong", tiles["grader"].value_text)
    assert "differ from the key in form (upper bound)" in tiles["grader"].why


def test_delta_and_normal_wording() -> None:
    rows = [_row(n, top_drift=0.01) for n in range(1, 6)] + [_row(6, top_drift=0.012), _row(7, top_drift=0.3)]
    tiles = {t.id: t for t in _core(rows).tripwires}
    d = tiles["drift"]
    assert d.state == "alarm" and d.prev_state == "ok"
    assert d.delta_text == "+0.288 on round 6; state changed from Normal in round 6"
    assert d.normal_text == "Typical 0.010 · watch above 0.05 · alarm above 0.25 (the cap)"
    assert d.state_since == 7 and d.changed_recently
    flat = {t.id: t for t in _core([_row(n) for n in range(1, 8)]).tripwires}["drift"]
    assert flat.delta_text == "Normal since round 1 (7 rounds); unchanged over the last 7 rounds"
    assert not flat.changed_recently
    step = {t.id: t for t in _core([_row(1), _row(2), _row(3, top_drift=0.02), _row(4, top_drift=0.02)]).tripwires}
    assert step["drift"].delta_text == "Normal since round 1 (4 rounds); unchanged since round 3"


def test_unknown_tiles_have_history_without_values() -> None:
    tiles = {t.id: t for t in _core([_row(n) for n in range(1, 4)]).tripwires}
    assert tiles["grader"].state == "unknown" and all(p.value is None for p in tiles["grader"].series)
    assert tiles["grader"].normal_text == "No readings yet · watch above 1.0% · alarm above 3.0%"


# ---------------------------------------------------------------------------------------------------------------
# The round in progress


def _mining(n: int, **kw) -> dict:
    m = {"phase": "RUNNING", "service": {"state": "running"}, "params": {"batch_cap": 6},
         "queue": {"files": {"seats": 70, "valid": 2}},
         "round": {"round_id": config.round_id(n), "opened_at": 123, "seats": 2, "skipped": 9,
                   "entries": [{"uid": 9, "queue_pos": 1}, {"uid": 4, "queue_pos": 0}]}}
    m.update(kw)
    return m


def test_live_round_from_fresh_mining() -> None:
    rows = [_row(n) for n in range(1, 12)]
    rows[-1] = rows[-1].model_copy(update={"winner_uid": 55, "crown": Est(delta=0.02, se=0.01, n=10),
                                           "crown_status": "pending", "wall_total_s": 2000})
    live = build.live_round(_mining(12), rows, fetched_at=777)
    assert isinstance(live, LiveRound)
    LiveRound.model_validate(live.model_dump())
    assert (live.round, live.phase, live.service_state, live.seats, live.seat_cap) == (12, "RUNNING", "running", 2, 6)
    assert live.uids == [4, 9]
    assert (live.pending_crown_round, live.pending_crown_uid) == (11, 55)
    assert (live.queue_seats, live.queue_valid_files, live.fetched_at) == (70, 2, 777)
    assert live.typical_round_s == 900  # median of the last 10 closed rounds


def test_live_round_none_when_stale() -> None:
    rows = [_row(n) for n in range(1, 12)]
    assert build.live_round(_mining(11), rows, fetched_at=1) is None
    assert build.live_round(_mining(10), rows, fetched_at=1) is None
    assert build.live_round(None, rows, fetched_at=1) is None


def test_real_live_round(core: Core) -> None:
    if core.live is None:
        pytest.skip("mining.json's round is not newer than the latest closed round right now")
    assert core.live.round > core.meta.latest_round
    assert core.live.fetched_at > 0 and core.live.seats >= 0


# ---------------------------------------------------------------------------------------------------------------
# Events and the build id


def test_events_previous_round_snapshot(tmp_path: Path, core: Core) -> None:
    prev = simulate_core.drop_latest(core, now=core.meta.built_at - 60)
    snap = events.snapshot(prev, events.content_hash(prev))
    build.atomic_write(tmp_path / events.SNAPSHOT_FILE, snap.model_dump_json().encode())
    bare = core.model_copy(update={"events": []})
    first = events.prepare(bare, core.meta.built_at, tmp_path, seat_cap=_caps)
    rounds = [e.id for e in first.new if e.kind == "round" and e.id.startswith("round:")]
    assert rounds == [f"round:{core.meta.latest_round}"]
    assert all(e.seen_at == core.meta.built_at for e in first.new)
    latest = next(r for r in core.rounds if r.round == core.meta.latest_round)
    assert next(e for e in first.new if e.id == f"round:{latest.round}").at == latest.closed_at
    events.commit(first, build.atomic_write, tmp_path)
    second = events.prepare(bare, core.meta.built_at + 1800, tmp_path, seat_cap=_caps)
    assert second.new == []
    assert second.core.meta.build_id == first.core.meta.build_id
    assert second.core.meta.prev_built_at == core.meta.built_at
    events.commit(second, build.atomic_write, tmp_path)
    stored = events.load_events(tmp_path)
    assert len({e.id for e in stored}) == len(stored) == len(first.new)


def test_events_first_build_only_latest() -> None:
    rows = [_row(n) for n in range(1, 6)]
    rows[2] = rows[2].model_copy(update={"pool": PoolRound(active_size=10, mix={"miner": 10}, admitted=0,
                                                           retired_by_reason={"withdrawn": 3})})
    out = events.diff(None, _core(rows), at=9, seat_cap=_caps)
    assert [e.id for e in out] == ["round:5"]
    assert out[0].text == "Round 5 closed with no crown; 4 of 6 seats used"


def test_events_round_crown_retest_pool_tripwire() -> None:
    rows = [_row(n) for n in range(1, 5)]
    rows[-1] = rows[-1].model_copy(update={"outcome": "applied", "winner_uid": 31,
                                           "crown": Est(delta=0.021, se=0.01, n=10), "crown_status": "pending"})
    before = _core(rows)
    snap = events.snapshot(before, events.content_hash(before))
    after_rows = [*rows[:-1], rows[-1].model_copy(update={"crown_status": "unpaid",
                                                          "crown_retest": Est(delta=0.004, se=0.01, n=10)}),
                  _row(5, top_drift=0.3, top_drift_uid=412,
                       retest={"crown_round": 4, "crown_uid": 31, "status": "unpaid"},
                       pool=PoolRound(active_size=10, mix={"miner": 10}, admitted=0,
                                      retired_by_reason={"withdrawn": 997}))]
    flag = FlaggedEntry(round=5, queue_pos=0, uid=412, drift=0.3, level="over_cap")
    after = _core(after_rows, [flag])
    out = {e.id: e for e in events.diff(snap, after, at=99, seat_cap=_caps)}
    assert out["pool:5"].tone == "watch"  # 997 of an active pool of 10 is a swap
    # the failed retest is the first decided crown: 0 of 1 paid puts the crown tile in alarm too
    assert set(out) == {"round:5", "retest:4", "pool:5", "flag:5:412", "tripwire:drift:alarm:5",
                        "tripwire:crown_noise:alarm:5"}
    assert out["retest:4"].text == "Round 4’s crown failed its retest with a gain of only 0.4 points"
    assert out["retest:4"].tone == "watch"
    assert out["pool:5"].text == "Round 5: 997 broken questions removed"
    assert out["flag:5:412"].kind == "round" and out["flag:5:412"].tone == "alarm"
    assert out["flag:5:412"].text == "Round 5: uid 412 drifted 0.30, over the cap"
    assert out["tripwire:drift:alarm:5"].text == "Behaviour drift: from normal up to alarm"
    assert out["tripwire:drift:alarm:5"].tone == "alarm"
    # the crown event comes with the round that crowned
    crowned = events.diff(events.snapshot(_core(rows[:-1]), "x"), before, at=1, seat_cap=_caps)
    assert "Round 4 crowned uid 31 with a gain of 2.1 points" in [e.text for e in crowned]
    assert "Round 4 closed with a crown for uid 31; 4 of 6 seats used" in [e.text for e in crowned]


def test_events_merge_is_idempotent_and_capped() -> None:
    rows = [_row(n) for n in range(1, 4)]
    new = events.diff(None, _core(rows), at=1, seat_cap=_caps)
    stored, added = events.merge([], new)
    again, added2 = events.merge(stored, new)
    assert added and added2 == [] and again == stored
    many = [e.model_copy(update={"id": f"x:{i}"}) for i in range(400) for e in new[:1]]
    capped, _ = events.merge([], many)
    assert len(capped) == events.EVENTS_CAP and capped[-1].id == "x:399"
    assert events.newest(capped)[0].id == "x:399" and len(events.newest(capped)) == events.SITE_EVENTS


def test_build_id_ignores_clock_fields() -> None:
    c = _core([_row(n) for n in range(1, 4)])
    digest = events.content_hash(c)
    moved = c.model_copy(update={"meta": c.meta.model_copy(update={"built_at": 9999, "last_refresh_at": 42,
                                                                     "build_id": "zzz", "prev_built_at": 1})})
    assert events.content_hash(moved) == digest
    first = events.build_id(digest, 5000, None)
    snap = events.snapshot(c.model_copy(update={"meta": c.meta.model_copy(update={"build_id": first})}), digest)
    assert events.build_id(digest, 7000, snap) == first
    changed = _core([_row(n) for n in range(1, 5)])
    assert events.build_id(events.content_hash(changed), 7000, snap) != first


def _times_core(n: int = 5) -> tuple[list[RoundRow], list[Marker]]:
    """Rounds 1..n; round n-1 crowned uid 31 and round n retested it; round n has a rule marker and a merged PR."""
    rows = [_row(k) for k in range(1, n + 1)]
    rows[-2] = rows[-2].model_copy(update={"outcome": "applied", "winner_uid": 31, "crown_status": "unpaid",
                                           "crown": Est(delta=0.021, se=0.01, n=10),
                                           "crown_retest": Est(delta=0.004, se=0.01, n=10)})
    rows[-1] = rows[-1].model_copy(update={"retest": Retest(crown_round=n - 1, crown_uid=31, status="unpaid")})
    pr = PrRef(number=412, title="Tighten the pool guard", url="u", merged_at=n * 1000 + 300, base="main")
    markers = [Marker(round=n, kind="rule", label="Crown bar raised to 1.5", detail="d", evidence="e"),
               Marker(round=n, kind="code", label="Tighten the pool guard", detail="d", evidence="e", prs=[pr])]
    return rows, markers


def _cleanup(listed: int) -> CleanupNow:
    return CleanupNow(listed=listed, listed_miner=0, removed_from_pool=listed, still_in_pool=0, already_out=0)


def test_event_times_are_when_it_happened() -> None:
    rows, markers = _times_core()
    before = _core(rows[:3]).model_copy(update={"cleanup": _cleanup(10)})
    snap = events.snapshot(before, events.content_hash(before))
    after = _core(rows).model_copy(update={"markers": markers, "cleanup": _cleanup(12)})
    built = 99_999
    out = {e.id: e for e in events.diff(snap, after, at=built, seat_cap=_caps)}
    assert {"round:4", "crown:4", "round:5", "retest:4", "marker:5:rule", "pr:412", "pool:listed:12"} <= set(out)
    assert all(e.seen_at == built for e in out.values())  # the build that first saw it
    closed = {r.round: r.closed_at for r in rows}
    assert out["round:4"].at == out["crown:4"].at == closed[4]
    assert out["round:5"].at == out["marker:5:rule"].at == closed[5]
    assert out["retest:4"].round == 5 and out["retest:4"].at == closed[5]  # decided when the retesting round closed
    assert out["pr:412"].at == 5300  # the merge time
    assert out["pool:listed:12"].at == built  # the removed-as-broken list is not tied to a round's close
    for e in out.values():
        if e.kind == "tripwire":
            assert e.at == closed[5], e.id


def test_old_event_list_is_migrated(tmp_path: Path) -> None:
    rows, markers = _times_core()
    core = _core(rows).model_copy(update={"markers": markers})
    stored_build = 7_777
    old = [  # the shape before seen_at: ``at`` is the build that first saw the event
        {"id": "round:4", "at": stored_build, "kind": "round", "round": 4, "text": "Round 4 closed", "tone": "ok"},
        {"id": "retest:3", "at": stored_build, "kind": "retest", "round": 3, "text": "no retest round known",
         "tone": "watch"},
        {"id": "retest:4", "at": stored_build, "kind": "retest", "round": 5, "text": "Round 4's crown failed",
         "tone": "watch"},
        {"id": "pr:412", "at": stored_build, "kind": "code", "round": 5, "text": "PR #412 merged", "tone": "ok"},
        {"id": "pool:listed:50", "at": stored_build, "kind": "pool", "round": 5, "text": "list grew", "tone": "watch"},
        {"id": "round:120", "at": 7_000, "kind": "round", "round": 120, "text": "Round 120 closed", "tone": "ok"},
    ]
    (tmp_path / events.EVENTS_FILE).write_bytes(orjson.dumps(old))
    prev = _core(rows[:3])  # the snapshot is older than the stored round:4, so the diff emits round:4 again
    build.atomic_write(tmp_path / events.SNAPSHOT_FILE,
                       events.snapshot(prev, events.content_hash(prev)).model_dump_json().encode())
    first = events.prepare(core, 9_999, tmp_path, seat_cap=_caps)
    by_id = {e.id: e for e in first.events}
    assert [e.id for e in first.events][:len(old)] == [o["id"] for o in old]  # ids and order stay
    assert all(e.seen_at == o["at"] for e, o in zip(first.events, old))
    assert by_id["round:4"].at == rows[3].closed_at
    assert by_id["retest:4"].at == rows[4].closed_at
    assert by_id["retest:3"].at == stored_build  # its retest round is not in the build: the old time stays
    assert by_id["pr:412"].at == 5300
    assert by_id["pool:listed:50"].at == stored_build
    assert by_id["round:120"].at == 7_000  # a round outside the build keeps its time
    assert "round:4" not in {e.id for e in first.new} and "retest:4" not in {e.id for e in first.new}
    assert "round:5" in {e.id for e in first.new}
    assert len({e.id for e in first.events}) == len(first.events)
    assert [e.at for e in first.core.events] == sorted((e.at for e in first.core.events), reverse=True)
    events.commit(first, build.atomic_write, tmp_path)
    reloaded = events.load_events(tmp_path)
    assert reloaded == first.events and all(e.seen_at is not None for e in reloaded)
    again = events.prepare(core, 10_999, tmp_path, seat_cap=_caps)
    assert again.new == [] and again.events == first.events  # migrated once, never emitted twice


def test_real_old_list_migrates(tmp_path: Path, core: Core) -> None:
    """A stored list in the old shape, as a box running the old code would have written it build after build."""
    cores = [core]
    while len(cores) < 5 and cores[-1].meta.latest_round > core.meta.window_start + 1:
        cores.append(simulate_core.drop_latest(cores[-1], now=cores[-1].meta.built_at))
    stored: list[Event] = []
    prev = None
    for c in reversed(cores[1:]):  # one old build per round, 40 minutes after it closed
        built = c.rounds[-1].closed_at + 2400
        stored, _ = events.merge(stored, [e.model_copy(update={"at": built, "seen_at": None})
                                          for e in events.diff(prev, c, built, seat_cap=_caps)])
        prev = events.snapshot(c, events.content_hash(c))
    old = [e.model_dump(mode="json", exclude={"seen_at"}) for e in stored]
    (tmp_path / events.EVENTS_FILE).write_bytes(orjson.dumps(old))
    build.atomic_write(tmp_path / events.SNAPSHOT_FILE, prev.model_dump_json().encode())
    st = events.prepare(core, core.meta.built_at + 60, tmp_path, seat_cap=_caps)
    times = events.EventTimes.of(core)
    assert [e.id for e in st.events][:len(old)] == [o["id"] for o in old]
    assert all(e.seen_at == o["at"] for e, o in zip(st.events, old))
    for e in st.events:
        when = events.happened_at(e, times)
        assert e.at == (when if when is not None else e.seen_at), e.id
    assert not {e.id for e in st.new} & {o["id"] for o in old}
    events.commit(st, build.atomic_write, tmp_path)
    again = events.prepare(core, core.meta.built_at + 120, tmp_path, seat_cap=_caps)
    assert again.new == [] and again.events == st.events


def test_newest_orders_by_time_then_kind() -> None:
    def ev(id_: str, kind: str, at: int) -> Event:
        return Event(id=id_, at=at, seen_at=9, kind=kind, round=int(id_.split(":")[1]), text=id_)

    stored = [ev("round:4", "round", 40), ev("crown:4", "crown", 40), ev("pool:4", "pool", 40),
              ev("round:5", "round", 50), ev("retest:4", "retest", 50), ev("move:5", "move", 50),
              ev("pr:7", "code", 45), ev("flag:5:1", "round", 50)]
    assert [e.id for e in events.newest(stored)] == ["move:5", "retest:4", "flag:5:1", "round:5", "pr:7", "pool:4",
                                                     "crown:4", "round:4"]
    assert [e.id for e in events.newest(stored, 3)] == ["move:5", "retest:4", "flag:5:1"]


def test_real_events_and_version(core: Core) -> None:
    ids = [e.id for e in core.events]
    assert len(ids) == len(set(ids)) and len(ids) <= events.SITE_EVENTS
    assert [e.at for e in core.events] == sorted((e.at for e in core.events), reverse=True)
    closed = {r.round: r.closed_at for r in core.rounds}
    for e in core.events:
        assert e.seen_at is not None and e.at <= e.seen_at, e.id  # it happened before a build saw it
        if e.id == f"round:{e.round}" and e.round in closed:
            assert e.at == closed[e.round], e.id
    stored = events.load_events()
    assert len({e.id for e in stored}) == len(stored) <= events.EVENTS_CAP
    assert all(e.seen_at is not None for e in stored)  # the build migrates and writes back the old records
    if not VERSION_PATH.exists():
        pytest.skip("no version.json built")
    v = build.VersionFile.model_validate_json(VERSION_PATH.read_bytes())
    if v.build_id != core.meta.build_id:
        pytest.skip("a build replaced the files between the two reads")
    assert (v.built_at, v.latest_round, v.last_refresh_at) == (core.meta.built_at, core.meta.latest_round,
                                                                core.meta.last_refresh_at)
    assert core.meta.build_id


# ---------------------------------------------------------------------------------------------------------------
# Simulated variants


def test_add_round_variant(core: Core) -> None:
    n = core.meta.latest_round + 1
    sim = simulate_core.add_round(core, now=core.meta.built_at + 600)
    assert sim.meta.latest_round == n and sim.rounds[-1].round == n
    drift = next(t for t in sim.tripwires if t.id == "drift")
    assert drift.state == "alarm"
    text = drift.value_text + " " + drift.why
    assert f"round {n}" in text and "uid 412" in text
    ids = [e.id for e in sim.events]
    assert f"tripwire:drift:alarm:{n}" in ids and f"round:{n}" in ids and f"flag:{n}:412" in ids
    assert len(ids) == len(set(ids))
    new = next(e for e in sim.events if e.id == f"round:{n}")
    assert new.at == sim.rounds[-1].closed_at and new.seen_at == core.meta.built_at + 600
    assert sim.events[0].at == max(e.at for e in sim.events)
    assert sim.flagged_entries[0].uid == 412 and sim.flagged_entries[0].note == "simulated"
    assert sim.flagged_entries[0].shard is None
    assert sim.meta.build_id != core.meta.build_id
    Core.model_validate_json(sim.model_dump_json())


def test_drop_latest_variant(core: Core) -> None:
    sim = simulate_core.drop_latest(core, now=core.meta.built_at + 600)
    n = core.meta.latest_round
    assert sim.meta.latest_round == n - 1 and max(r.round for r in sim.rounds) == n - 1
    assert all(e.round <= n - 1 for e in sim.entries)
    assert all(m.round <= n - 1 for m in sim.markers)
    assert all(t.series[-1].round == n - 1 for t in sim.tripwires)
    assert sim.live is not None and sim.live.round == n
    Core.model_validate_json(sim.model_dump_json())


def test_simulate_cli_writes_variant(tmp_path: Path, core: Core) -> None:
    out = tmp_path / "sim"
    subprocess.run([sys.executable, str(SIM_PATH), "--add-round", "--no-assets", "--core", str(CORE_PATH),
                    "--out", str(out)], check=True, capture_output=True, timeout=60)
    sim = Core.model_validate_json((out / "data" / "core.json").read_bytes())
    v = build.VersionFile.model_validate_json((out / "data" / "version.json").read_bytes())
    assert v.build_id == sim.meta.build_id and v.latest_round == core.meta.latest_round + 1


# ---------------------------------------------------------------------------------------------------------------
# Flagged entries and their shards


def test_drift_tile_names_flagged_uid() -> None:
    rows = [_row(1, n_scored=2, top_drift=0.3, top_drift_uid=5)]
    flag = FlaggedEntry(round=1, queue_pos=0, uid=5, drift=0.3, level="over_cap")
    tile = tripwires.drift(rows, [flag])
    assert tile.value_text == "0.300, uid 5"
    assert "Uid 5 is flagged over the cap" in tile.why
    assert tripwires.drift(rows, []).value_text == "0.300"
    old = FlaggedEntry(round=0, queue_pos=0, uid=8, drift=0.1, level="watch")
    assert "flagged" not in tripwires.drift(rows, [old]).why  # only the shown round's flags


def test_entry_shards_copied(tmp_path: Path) -> None:
    if build.entry_view is None:
        pytest.skip("affinewatch.entry_view is not importable")
    paths = build.entry_view.shard_paths()
    if not paths:
        pytest.skip("no derived entry shards")
    out = tmp_path / "entry"
    out.mkdir()
    (out / "r000001_u1.json").write_text("{}")
    rep = build.BuildReport(rounds=0, crowns=0, batches=0)
    build.write_entry_shards(out, rep)
    assert sorted(p.name for p in out.glob("*.json")) == sorted(p.name for p in paths)
    for p in out.glob("*.json"):
        EntryShard.model_validate_json(p.read_bytes())
    assert set(rep.entry_shards) == {p.name for p in paths}


def test_flagged_shards_in_dist(core: Core) -> None:
    if not core.flagged_entries:
        pytest.skip("no flagged entries in this build")
    assert all(a.round >= b.round for a, b in zip(core.flagged_entries, core.flagged_entries[1:]))
    for f in core.flagged_entries:
        assert f.drift > core.meta.drift_watch
        if f.shard is not None:
            assert (config.DIST / "data" / f.shard).exists(), f.shard


# ---------------------------------------------------------------------------------------------------------------
# Pool swaps and pass-rate moves


def test_pool_swap_and_move_events_synthetic() -> None:
    swap_pool = PoolRound(active_size=10_000, mix={"miner": 10_000}, admitted=300, recycled=300,
                          retired_by_reason={"withdrawn": 300}, readmitted_by_reason={"high": 250, "low": 50})
    small_pool = PoolRound(active_size=10_000, mix={"miner": 10_000}, admitted=50, recycled=0,
                           retired_by_reason={"withdrawn": 38})
    rows = [_row(n, headline_pass=0.60, core_pass=Rate(value=0.55)) for n in range(1, 5)]
    rows.append(_row(5, headline_pass=None, core_pass=None))  # no reading: compare with the latest that has one
    rows.append(_row(6, headline_pass=0.627, core_pass=Rate(value=0.532), pool=swap_pool))
    rows.append(_row(7, headline_pass=0.62, core_pass=Rate(value=0.53), pool=small_pool))
    before = _core(rows[:5])
    snap = events.snapshot(before, events.content_hash(before))
    out = {e.id: e for e in events.diff(snap, _core(rows), at=1, seat_cap=_caps)}
    assert out["pool:6"].text == ("Round 6: 300 broken questions removed; 300 retired questions returned, "
                                  "250 retired earlier as too easy and 50 as too hard")
    assert out["pool:6"].tone == "watch" and out["pool:6"].kind == "pool"
    assert out["move:6"].text == "Round 6: pass rate up 2.7 points after the swap; down 1.8 on the same questions"
    assert out["move:6"].tone == "watch" and out["move:6"].kind == "move"
    assert out["pool:7"].text == "Round 7: 38 broken questions removed" and out["pool:7"].tone == "ok"
    assert "move:7" not in out  # -0.7 and -0.2 points: below the move line
    rotated = rows[5].model_copy(update={"pool": swap_pool.model_copy(update={
        "readmitted_by_reason": {"high": 852, "displaced": 145}, "admitted": 997, "recycled": 997,
        "retired_by_reason": {"withdrawn": 997}})})
    text = {e.id: e.text for e in events.diff(snap, _core([*rows[:5], rotated]), at=1, seat_cap=_caps)}["pool:6"]
    assert text == ("Round 6: 997 broken questions removed; 997 retired questions returned, "
                    "852 retired earlier as too easy and 145 rotated out earlier")
    one_reason = rows[5].model_copy(update={"pool": swap_pool.model_copy(update={"readmitted_by_reason": {"high": 300}})})
    text = {e.id: e.text for e in events.diff(snap, _core([*rows[:5], one_reason]), at=1, seat_cap=_caps)}["pool:6"]
    assert text == "Round 6: 300 broken questions removed; 300 retired questions returned, all retired earlier as too easy"
    first = {e.id for e in events.diff(None, _core(rows[:6]), at=1, seat_cap=_caps)}
    assert {"round:6", "pool:6", "move:6"} <= first  # producible for the latest round on a first build


def _as_of(core: Core, n: int) -> Core:
    while core.meta.latest_round > n:
        core = simulate_core.drop_latest(core, now=core.meta.built_at)
    return core


def test_round_183_swap_and_move(core: Core) -> None:
    if core.meta.latest_round < 183:
        pytest.skip("round 183 is not in this build")
    at183 = _as_of(core, 183)
    at182 = simulate_core.drop_latest(at183, now=at183.meta.built_at)
    snap = events.snapshot(at182, events.content_hash(at182))
    for prev in (snap, None):  # a later build, and a first build
        out = {e.id: e for e in events.diff(prev, at183, at=1)}
        assert out["pool:183"].tone == "watch"
        assert out["pool:183"].text.startswith("Round 183: 997 broken questions removed; 997 retired questions returned")
        # the same-questions move follows the window's set of questions, so only its direction is pinned
        assert out["move:183"].text.startswith("Round 183: pass rate up 2.7 points after the swap; down ")


def test_pool_swap_variant(core: Core) -> None:
    sim = simulate_core.pool_swap(core, now=core.meta.built_at + 600)
    n = core.meta.latest_round + 1
    ids = {e.id: e for e in sim.events}
    assert ids[f"pool:{n}"].text == (f"Round {n}: 300 broken questions removed; 300 retired questions returned, "
                                     f"250 retired earlier as too easy and 50 as too hard")
    assert ids[f"move:{n}"].text.startswith(f"Round {n}: pass rate up 2.0 points after the swap")
    assert sim.rounds[-1].pool.withdrawn_cum == core.rounds[-1].pool.withdrawn_cum + 300
    Core.model_validate_json(sim.model_dump_json())


# ---------------------------------------------------------------------------------------------------------------
# Operator asks and watch-only flags


def test_operator_asks_in_notes(monkeypatch: pytest.MonkeyPatch, core: Core) -> None:
    assert len(core.meta.notes) == len(set(core.meta.notes))
    monkeypatch.setattr(build.metrics_round, "OPERATOR_ASKS",
                        ["Publish per-stage training time.", "Ask the operator: publish X.", ""], raising=False)
    assert build.operator_asks() == ["Ask the operator: Publish per-stage training time.",
                                     "Ask the operator: publish X."]
    monkeypatch.delattr(build.metrics_round, "OPERATOR_ASKS", raising=False)
    assert build.operator_asks() == []  # the build works before the constant exists


def test_real_operator_asks_built(core: Core) -> None:
    asks = build.operator_asks()
    if not asks:
        pytest.skip("no operator asks yet")
    assert [n for n in core.meta.notes if n.startswith(build.ASK_PREFIX)] == list(dict.fromkeys(asks))


def test_watch_flag_events() -> None:
    rows = [_row(n) for n in range(1, 5)]
    rows[-1] = rows[-1].model_copy(update={"step_size_median": 0.5, "train_time_median": 400.0})
    entries = [EntryRow(round=4, queue_pos=0, uid=412, hotkey="h", step_size=10.5, train_wall_s=500.0,
                        flags=["step_size_3x"]),
               EntryRow(round=4, queue_pos=1, uid=9, hotkey="h", train_wall_s=1300.0, flags=["train_time_3x"]),
               EntryRow(round=3, queue_pos=0, uid=7, hotkey="h", step_size=9.0, flags=["step_size_3x"])]
    recipe = Recipe(format="affine-batch-v4", sft_rows=2630, sft_share=1.0, learning_rates=[0.01],
                    bounds={"lora_lr": [1e-06, 0.01]}, flags=["sft_only_over_500", "lr_at_bound"])
    batch = BatchSummary(round=4, uid=412, hotkey="h", version="v4", recipe=recipe, n_prompts=1, n_rows=2630,
                         n_sft=2630, unmapped=0, pool_coverage=0.0, mix={}, miner_share=0.0, solve_rate_hist=[],
                         chars_median=0, chars_p90=0, test_overlap=0, key_exposure_test=0.0, recite_share=0.0,
                         recite_share_incl_own=0.0, recite_rows_foreign=0, recite_max_row_share=0.0,
                         foreign_key_rows=0, broken_trained=0, broken_trained_share=0.0)
    core = _core(rows).model_copy(update={"entries": entries, "batches": [batch]})
    out = {e.id: e for e in events.diff(None, core, at=1, seat_cap=_caps)}
    assert out["recipe:4:412:step_size_3x"].text == "Round 4: uid 412’s weight change was 21 times the round’s typical"
    assert out["recipe:4:9:train_time_3x"].text == "Round 4: uid 9 trained 3.2 times longer than typical"
    assert out["recipe:4:412:sft_only_over_500"].text == "Round 4: the crowned file is imitation only, 2,630 rows"
    assert out["recipe:4:412:lr_at_bound"].text == "Round 4: the crowned file’s learning rate is at the allowed maximum"
    for key in ("recipe:4:412:step_size_3x", "recipe:4:9:train_time_3x", "recipe:4:412:lr_at_bound"):
        assert out[key].kind == "round" and out[key].tone == "watch"
    assert "recipe:3:7:step_size_3x" not in out  # only the latest round's entries


# ---------------------------------------------------------------------------------------------------------------
# The words of the events


def test_retest_and_round_words() -> None:
    rows, _ = _times_core()
    k = rows[-2]  # round 4 crowned uid 31; round 5 retested it
    by = {r.round: r for r in rows}
    assert events._retest_text(k, 5, by) == ("Round 4’s crown failed its retest with a gain of only 0.4 points",
                                             "watch")
    worse = k.model_copy(update={"crown_retest": Est(delta=-0.012, se=0.01, n=10)})
    assert events._retest_text(worse, 5, by)[0] == "Round 4’s crown failed its retest: 1.2 points worse"
    passed = k.model_copy(update={"crown_status": "paid", "crown_retest": Est(delta=0.009, se=0.01, n=10)})
    assert events._retest_text(passed, 5, by)[0] == "Round 4’s crown passed its retest with a gain of 0.9 points"
    by[5] = by[5].model_copy(update={"retest": Retest(crown_round=4, crown_uid=31, status="paid", merged=True)})
    assert events._retest_text(passed, 5, by)[0] == ("Round 4’s crown passed its retest with a gain of 0.9 points "
                                                     "and was merged")
    undecided = k.model_copy(update={"crown_status": "no_decision", "crown_retest": None})
    assert events._retest_text(undecided, None, by)[0] == "Round 4’s crown got no decision from its retest"
    assert events._round_text(_row(9, outcome="no_decision", seats=1), None) == (
        "Round 9 closed with no decision; 1 seat used", "watch")


def test_removed_list_event_says_when_they_leave() -> None:
    rows = [_row(n) for n in range(1, 4)]
    before = _core(rows).model_copy(update={"cleanup": _cleanup(2238)})
    snap = events.snapshot(before, events.content_hash(before))

    def listed(still: int, total: int = 3238) -> str:
        c = CleanupNow(listed=total, listed_miner=0, removed_from_pool=total - still, still_in_pool=still,
                       already_out=0)
        out = {e.id: e for e in events.diff(snap, _core(rows).model_copy(update={"cleanup": c}), at=9,
                                            seat_cap=_caps)}
        return out[f"pool:listed:{total}"].text

    assert listed(1000) == "1,000 questions added to the removed-as-broken list; they leave the pool in a coming round"
    assert listed(0) == "1,000 questions added to the removed-as-broken list; they have already left the pool"
    assert listed(400) == ("1,000 questions added to the removed-as-broken list; 400 listed questions are still in "
                           "the pool and leave it in a coming round")
    assert listed(0, 2233) == "5 questions taken off the removed-as-broken list"


def test_reading_change_words() -> None:
    assert events._tripwire_text("Broken questions", "alarm", "watch") == "Broken questions: from alarm down to watch"
    assert events._tripwire_text("Behaviour drift", "ok", "alarm") == "Behaviour drift: from normal up to alarm"
    assert events._tripwire_text("Wrong answers that passed", "unknown", "ok") == (
        "Wrong answers that passed: from no data to normal")


def test_pr_event_reads_its_label() -> None:
    rows, markers = _times_core()
    before = _core(rows[:3])
    snap = events.snapshot(before, events.content_hash(before))
    plain = {e.id: e for e in events.diff(snap, _core(rows).model_copy(update={"markers": markers}), at=1,
                                          seat_cap=_caps)}
    assert plain["pr:412"].text == "Merged: Tighten the pool guard (PR #412)"
    assert plain["pr:412"].detail == "Tighten the pool guard"
    named = [m.model_copy(update={"prs": [p.model_copy(update={"label": "Pool guard tightened"}) for p in m.prs]})
             for m in markers]
    out = {e.id: e for e in events.diff(snap, _core(rows).model_copy(update={"markers": named}), at=1,
                                        seat_cap=_caps)}
    assert out["pr:412"].text == "Merged: Pool guard tightened (PR #412)"
    assert out["pr:412"].detail == "Tighten the pool guard"  # the full title, for hover


def test_stored_events_reworded(tmp_path: Path) -> None:
    """Events stored in the old words: what the core still holds is written again in today's words; moves and reading
    changes keep their numbers and states; the rest keeps its text. Ids, order, tone and times stay."""
    rows, markers = _times_core()
    swap = PoolRound(active_size=10_000, mix={"miner": 10_000}, admitted=300, recycled=300,
                     retired_by_reason={"withdrawn": 300}, readmitted_by_reason={"high": 300})
    rows[-1] = rows[-1].model_copy(update={"pool": swap})
    flag = FlaggedEntry(round=5, queue_pos=0, uid=412, drift=0.3, level="over_cap")
    core = _core(rows, [flag]).model_copy(update={"markers": markers})
    old = [
        ("round:4", "round", 4, "Round 4 closed: new crown for uid 31, 4 of 6 seats", "ok"),
        ("crown:4", "crown", 4, "Round 4 crowned uid 31 with +2.1 points", "ok"),
        ("retest:4", "retest", 5, "Round 4's crown failed its retest in round 5 (+0.4 points)", "watch"),
        ("pool:5", "pool", 5, "Round 5: 300 broken questions out, 300 retired questions back in "
                              "(300 had been retired as too easy)", "watch"),
        ("move:5", "move", 5, "Round 5: headline pass rate +2.7 points, like-for-like −1.8", "watch"),
        ("move:3", "move", 3, "Round 3: like-for-like pass rate +1.6 points", "watch"),
        ("flag:5:412", "round", 5, "Round 5: uid 412 drifted 0.30, over the cap", "alarm"),
        ("tripwire:broken_cleanup:watch:5", "tripwire", 5,
         "Broken questions and cleanup went from Alarm to Watch in round 5", "watch"),
        ("marker:5:rule", "marker", 5, "Round 5: Crown bar raised to 1.5", "watch"),
        ("pr:412", "code", 5, "PR #412 merged: Tighten the pool guard", "ok"),
        ("pool:listed:50", "pool", 5, "40 questions added to the removed-as-broken list", "watch"),
        ("round:120", "round", 120, "Round 120 closed: current model held, 5 of 6 seats", "ok"),
    ]
    stored = [{"id": i, "at": 4_000 + n, "seen_at": 9_000 + n, "kind": k, "round": r, "text": t, "tone": tone}
              for n, (i, k, r, t, tone) in enumerate(old)]
    (tmp_path / events.EVENTS_FILE).write_bytes(orjson.dumps(stored))
    build.atomic_write(tmp_path / events.SNAPSHOT_FILE,
                       events.snapshot(core, events.content_hash(core)).model_dump_json().encode())
    st = events.prepare(core, 99_999, tmp_path, seat_cap=_caps)
    assert st.new == []
    assert [(e.id, e.at, e.seen_at, e.tone, e.kind, e.round) for e in st.events] == [
        (s["id"], s["at"], s["seen_at"], s["tone"], s["kind"], s["round"]) for s in stored]
    by = {e.id: e for e in st.events}
    assert by["round:4"].text == "Round 4 closed with a crown for uid 31; 4 of 6 seats used"
    assert by["crown:4"].text == "Round 4 crowned uid 31 with a gain of 2.1 points"
    assert by["retest:4"].text == "Round 4’s crown failed its retest with a gain of only 0.4 points"
    assert by["pool:5"].text == ("Round 5: 300 broken questions removed; 300 retired questions returned, all retired "
                                 "earlier as too easy")
    assert by["move:5"].text == "Round 5: pass rate up 2.7 points after the swap; down 1.8 on the same questions"
    assert by["move:3"].text == "Round 3: pass rate up 1.6 points on the same questions"
    assert by["flag:5:412"].text == "Round 5: uid 412 drifted 0.30, over the cap"
    assert by["tripwire:broken_cleanup:watch:5"].text == "Broken questions: from alarm down to watch"
    assert by["marker:5:rule"].text == "Round 5: Crown bar raised to 1.5"
    assert by["pr:412"].text == "Merged: Tighten the pool guard (PR #412)"
    assert by["pr:412"].detail == "Tighten the pool guard"
    assert by["pool:listed:50"].text == "40 questions added to the removed-as-broken list"  # cannot be rebuilt: kept
    assert by["round:120"].text == "Round 120 closed: current model held, 5 of 6 seats"  # not in the build: kept
    events.commit(st, build.atomic_write, tmp_path)
    again = events.prepare(core, 100_999, tmp_path, seat_cap=_caps)
    assert again.new == [] and again.events == st.events  # reworded once; the new words stay as they are
    # a label the judges give later reaches the stored pull-request event
    named = [m.model_copy(update={"prs": [p.model_copy(update={"label": "Pool guard tightened"}) for p in m.prs]})
             for m in markers]
    later = events.prepare(core.model_copy(update={"markers": named}), 101_999, tmp_path, seat_cap=_caps)
    assert {e.id: e for e in later.events}["pr:412"].text == "Merged: Pool guard tightened (PR #412)"


def _review(round_: int, uid: int, verdict: str = "smuggling", status: str = "agreed", target: str = "crowned_file",
            judged_at: int = 7_777) -> FileReview:
    return FileReview(target=target, round=round_, uid=uid, verdict=verdict, status=status,
                      agreed=status == "agreed", judged_at=judged_at)


def _judged(rows: list[RoundRow], *reviews: FileReview) -> Core:
    return _core(rows).model_copy(update={"judge": JudgeSummary(files=list(reviews))})


def test_agreed_smuggling_makes_one_event_once() -> None:
    rows = [_row(n) for n in range(1, 6)]
    before = _core(rows)
    snap = events.snapshot(before, events.content_hash(before))
    after = _judged(rows, _review(5, 412), _review(3, 9, target="flagged_entry", judged_at=0))
    out = {e.id: e for e in events.diff(snap, after, at=99_999, seat_cap=_caps)}
    assert set(out) == {"judge:file:5:412", "judge:file:3:9"}
    e = out["judge:file:5:412"]
    assert (e.kind, e.tone, e.round, e.at, e.seen_at) == ("round", "alarm", 5, 7_777, 99_999)  # at: when both ruled
    assert e.text == "Round 5: both judges find answers smuggled in uid 412’s training file"
    assert out["judge:file:3:9"].text == "Round 3: both judges find answers smuggled in uid 9’s test answers"
    assert out["judge:file:3:9"].at == 99_999  # no ruling time recorded: the build that saw it
    again = events.diff(events.snapshot(after, events.content_hash(after)), after, at=100_999, seat_cap=_caps)
    assert not [x for x in again if x.id.startswith(events.JUDGE_FILE_PREFIX)]  # issued once
    both = _judged(rows, _review(5, 412), _review(5, 412, target="flagged_entry", judged_at=6_000))
    one = {x.id: x for x in events.diff(snap, both, at=1, seat_cap=_caps)}["judge:file:5:412"]
    assert one.text == "Round 5: both judges find answers smuggled in uid 412’s training file and test answers"
    assert one.at == 6_000  # the first of the two rulings


def test_judge_verdicts_that_make_no_event() -> None:
    rows = [_row(n) for n in range(1, 6)]
    before = _core(rows)
    snap = events.snapshot(before, events.content_hash(before))
    quiet = _judged(rows, _review(5, 1, status="single"), _review(5, 2, verdict="disputed", status="disputed"),
                    _review(5, 3, verdict="suspicious"), _review(5, 4, verdict="clean"))
    assert not [e for e in events.diff(snap, quiet, at=1, seat_cap=_caps) if e.id.startswith(events.JUDGE_FILE_PREFIX)]
    first = {e.id for e in events.diff(None, _judged(rows, _review(5, 412), _review(4, 7)), at=1, seat_cap=_caps)}
    assert "judge:file:5:412" in first and "judge:file:4:7" not in first  # a first build: the latest round only


def test_stored_judge_events_reworded(tmp_path: Path) -> None:
    rows = [_row(n) for n in range(1, 6)]
    core = _judged(rows, _review(5, 412), _review(5, 412, target="flagged_entry"))
    stored = [{"id": "judge:file:5:412", "at": 7_000, "seen_at": 7_100, "kind": "round", "round": 5,
               "text": "Round 5: both judges find answers smuggled in uid 412’s training file", "tone": "alarm"},
              {"id": "judge:file:2:8", "at": 5_000, "seen_at": 5_100, "kind": "round", "round": 2,
               "text": "Round 2: both judges find answers smuggled in uid 8’s training file", "tone": "alarm"}]
    (tmp_path / events.EVENTS_FILE).write_bytes(orjson.dumps(stored))
    build.atomic_write(tmp_path / events.SNAPSHOT_FILE,
                       events.snapshot(core, events.content_hash(core)).model_dump_json().encode())
    st = events.prepare(core, 9_999, tmp_path, seat_cap=_caps)
    by = {e.id: e for e in st.events}
    assert st.new == []
    assert by["judge:file:5:412"].text == ("Round 5: both judges find answers smuggled in uid 412’s training file "
                                           "and test answers")
    assert (by["judge:file:5:412"].at, by["judge:file:5:412"].seen_at, by["judge:file:5:412"].tone) == (
        7_000, 7_100, "alarm")
    assert by["judge:file:2:8"].text == stored[1]["text"]  # no agreed verdict in the data now: kept as it was
    old = events.migrate([Event(id="judge:file:5:412", at=8_000, kind="round", round=5, text="x", tone="alarm")], core)
    assert (old[0].seen_at, old[0].at) == (8_000, 7_777)  # a record from before seen_at: at becomes the ruling time


def test_broken_rule_change_is_not_news(tmp_path: Path) -> None:
    rows = [_row(n) for n in range(1, 20)]
    core = _core(rows, judge=_rolling(50, 5), audit=ONE_OFF)  # 10%: watch under the new rule
    t = next(x for x in core.tripwires if x.id == "broken_cleanup")
    assert (t.state, t.prev_state, [p.round for p in t.series]) == ("watch", None, [19])
    snap = events.snapshot(core, events.content_hash(core))
    old = snap.model_copy(update={"tripwires": {**snap.tripwires, "broken_cleanup": "ok"}, "rules": {}})  # old rule
    assert not [e for e in events.diff(old, core, at=1, seat_cap=_caps) if e.kind == "tripwire"]
    assert not [e for e in events.diff(None, core, at=1, seat_cap=_caps) if e.kind == "tripwire"]  # a first build
    # the first build under the new rule: the old rule's change events leave the stored list, the snapshot moves on
    stored = [{"id": "tripwire:broken_cleanup:ok:19", "at": 5, "seen_at": 6, "kind": "tripwire", "round": 19,
               "text": "Broken questions: from watch down to normal", "tone": "ok"},
              {"id": "tripwire:drift:alarm:18", "at": 4, "seen_at": 5, "kind": "tripwire", "round": 18,
               "text": "Behaviour drift: from normal up to alarm", "tone": "alarm"}]
    (tmp_path / events.EVENTS_FILE).write_bytes(orjson.dumps(stored))
    build.atomic_write(tmp_path / events.SNAPSHOT_FILE, old.model_dump_json().encode())
    st = events.prepare(core, 9_999, tmp_path, seat_cap=_caps)
    assert [e.id for e in st.events] == ["tripwire:drift:alarm:18"] and st.new == []
    assert st.snapshot.rules == tripwires.RULE_VERSION and st.snapshot.tripwires["broken_cleanup"] == "watch"
    events.commit(st, build.atomic_write, tmp_path)
    # a real change under the new rule is news, once: 12% with no cleanup in the last 10 rounds is an alarm
    worse = _core(rows, judge=_rolling(50, 6), audit=ONE_OFF)
    later = events.prepare(worse, 10_999, tmp_path, seat_cap=_caps)
    hits = [e for e in later.new if e.kind == "tripwire"]
    assert [(e.id, e.text) for e in hits] == [("tripwire:broken_cleanup:alarm:19", "Broken questions: from watch up to alarm")]
    events.commit(later, build.atomic_write, tmp_path)
    again = events.prepare(worse, 11_999, tmp_path, seat_cap=_caps)
    assert again.new == [] and "tripwire:broken_cleanup:alarm:19" in {e.id for e in again.events}  # kept from now on


def test_real_event_words(core: Core) -> None:
    old = re.compile(r"\bpaid\b|like-for-like|headline|back in|closed: |current model held|\bwent from\b")
    for e in core.events:
        assert not old.search(e.text), e.text
