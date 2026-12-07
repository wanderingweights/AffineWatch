"""metrics_round against real data: RoundRow, EntryRow, eras, pool, anchors, audit, like-for-like."""

from __future__ import annotations

import math
import re
import statistics

import pytest

from affinewatch import config, fetch, metrics_round, store, timeline
from affinewatch.models import RoundRow

pytestmark = pytest.mark.skipif(not fetch.cache_path(config.round_rel(182)).exists(),
                                reason="cache not populated; run `python3 -m affinewatch refresh`")


@pytest.fixture(scope="module")
def window() -> metrics_round.Window:
    return metrics_round.Window()


@pytest.fixture(scope="module")
def rows(window) -> dict[int, RoundRow]:
    return {r.round: r for r in metrics_round.build_round_rows(window)}


@pytest.fixture(scope="module")
def eras(window, rows):
    return window.z_eras(rows)


def _raw_z(lo: int, hi: int) -> list[float]:
    skip = metrics_round.smuggled_rounds()
    return [float(e["z"]) for n in store.rounds() if lo <= n <= hi and n not in skip
            for e in metrics_round.scored_entries(n)]


# --- estimator-level facts ----------------------------------------------------------------------------------------


def test_same_model_gap(rows) -> None:
    gaps = [r.same_model_gap for n, r in rows.items() if n <= 182 and r.same_model_gap is not None]
    flips = [r.flip_rate for n, r in rows.items() if n <= 182 and r.flip_rate is not None]
    assert len(gaps) == 47 and len(flips) == 47
    assert abs(statistics.stdev(g.delta for g in gaps) - 0.0127) < 0.0008
    assert abs(statistics.mean(flips) - 0.388) < 0.01


def test_entry_z_by_period_matches_spec() -> None:
    early = _raw_z(132, 162)
    assert abs(statistics.mean(early) + 0.19) < 0.02
    assert abs(statistics.stdev(early) - 1.03) < 0.02
    assert abs(sum(z > 1.5 for z in early) / len(early) - 0.054) < 0.002
    late = _raw_z(168, 182)
    assert abs(statistics.mean(late) + 0.07) < 0.02
    assert abs(statistics.stdev(late) - 1.42) < 0.02
    assert abs(sum(z > 1.5 for z in late) / len(late) - 0.104) < 0.002


def test_eras_consistent(eras, rows) -> None:
    assert [e.bar for e in eras][:2] == [0.5, 1.5]  # later rounds may add eras
    assert eras[0].first_round == 132 and eras[0].last_round == 162 and eras[1].first_round == 163
    covered = [n for e in eras for n in range(e.first_round, e.last_round + 1) if n in rows]
    assert covered == sorted(rows)
    smuggled = metrics_round.smuggled_rounds()
    assert smuggled == {163}
    for e in eras:
        rs = [rows[n] for n in rows if e.first_round <= n <= e.last_round]
        z = [x for r in rs if r.round not in smuggled for x in r.z_values]
        assert e.entries == len(z)
        assert math.isclose(e.mean, statistics.fmean(z)) and math.isclose(e.sd, statistics.stdev(z))
        assert math.isclose(e.share_above_bar, sum(x > e.bar for x in z) / len(z))
        assert e.crowns == sum(r.crown is not None for r in rs)
        assert e.paid == sum(r.crown_status == "paid" for r in rs)
        assert e.rounds == sum(r.n_scored > 0 for r in rs)
        assert math.isclose(e.crowns_expected_from_noise, math.fsum(r.noise_crown_prob or 0 for r in rs))
        assert math.isclose(e.luck_share, 0.5 * math.erfc(e.bar / math.sqrt(2)))
        for r in rs:
            if r.n_scored:
                assert math.isclose(r.noise_crown_prob, 1 - (1 - e.luck_share) ** r.n_scored)
    assert eras[1].label == "Crown bar 1.5, rounds 163 to " + str(eras[1].last_round)
    assert eras[1].note.startswith("Round 163 is left out of the entry statistics")
    assert eras[0].note == ""
    assert eras[1].entries == len(_raw_z(163, eras[1].last_round))


def test_luck_from_chance(eras, rows) -> None:
    """The chance of a crown by luck comes from the normal tail at the bar, not from the share that did clear it."""
    assert abs(metrics_round.luck_share(1.5) - 0.0668072) < 1e-6
    assert abs(metrics_round.luck_share(0.5) - 0.3085375) < 1e-6
    if 184 not in rows:
        pytest.skip("round 184 is not cached")
    # crown bar 1.5 from round 163, round 163 left out of the entry statistics
    z = [x for n in range(164, 185) for x in rows[n].z_values]
    above = sum(x > 1.5 for x in z)
    assert (len(z), above) == (87, 9)
    bar15 = next(e for e in eras if e.first_round == 163)
    assert bar15.bar == 1.5 and abs(bar15.luck_share - 0.0668) < 1e-4
    scored = [n for n in range(164, 185) if rows[n].n_scored]
    assert len(scored) == 17
    luck = math.fsum(rows[n].noise_crown_prob for n in scored)
    assert abs(luck - 5.02) < 0.01
    old = math.fsum(1 - (1 - above / len(z)) ** rows[n].n_scored for n in scored)  # the share-based figure it replaces
    assert abs(old - 7.19) < 0.01
    assert abs(rows[163].noise_crown_prob - metrics_round.luck_share(1.5)) < 1e-12  # one scored entry
    last10 = list(range(175, 185))
    assert [rows[n].n_scored for n in last10] == [4, 6, 6, 6, 5, 3, 5, 2, 5, 5]
    assert abs(math.fsum(rows[n].noise_crown_prob for n in last10) - 2.746) < 0.001
    # crown bar 0.5, rounds 132 to 162 (a closed era)
    bar05 = eras[0]
    assert (bar05.first_round, bar05.last_round, bar05.bar) == (132, 162, 0.5)
    assert abs(bar05.luck_share - 0.3085) < 1e-4
    assert abs(bar05.crowns_expected_from_noise - 22.21) < 0.01
    assert abs(bar05.share_above_bar - 33 / 130) < 1e-12  # the observed share stays as it was
    # independence makes it an upper bound, never above 1 and rising with the number of entries
    assert metrics_round.luck_crown_prob(1.5, 1) < metrics_round.luck_crown_prob(1.5, 6) < 1


# --- crowns and retests -------------------------------------------------------------------------------------------


def test_r181_crown(rows) -> None:
    r = rows[181]
    assert r.winner_uid == 676
    assert abs(r.crown.delta - 0.0201962) < 1e-6 and abs(r.crown.z - 1.8107) < 1e-4 and r.crown.n == 2000
    assert r.crown_status == "unpaid"
    assert abs(r.crown_retest.delta - 0.0044) < 0.0001 and r.crown_retest.n == 2000
    assert abs(r.headline_pass - 0.577) < 0.001


def test_r182_retest(rows) -> None:
    t = rows[182].retest
    assert t.crown_round == 181 and t.crown_uid == 676 and t.status == "unpaid"
    assert t.excluded_reported == 4
    assert rows[182].crown is None and rows[182].crown_status is None


def test_r175_paid_and_merged(rows) -> None:
    assert rows[175].crown_status == "paid"
    assert abs(rows[175].crown_retest.delta - 0.0080) < 0.0001
    assert rows[176].retest.merged is True and rows[176].retest.status == "paid"


def test_r163_smuggler(rows) -> None:
    r = rows[163]
    assert r.crown_status == "no_decision" and r.crown_retest is None
    assert abs(r.top_drift - 1.0388) < 1e-4 and r.top_drift_uid == 829 and r.winner_drift == r.top_drift
    assert rows[164].retest.status == "no_decision" and rows[164].retest.excluded_reported == 1001


def test_rounds_without_draw(rows) -> None:
    for n in (164, 166, 167):
        r = rows[n]
        assert r.outcome == "no_decision"
        assert r.headline_pass is None and r.same_model_gap is None and r.core_pass is None
        assert r.flip_rate is None and r.crown is None and r.n_scored == 0 and r.noise_crown_prob is None
    assert rows[165].headline_pass is None  # a draw but no head samples


# --- pool -------------------------------------------------------------------------------------------------------


def test_pool_facts(rows) -> None:
    assert rows[169].pool.retired_by_reason["withdrawn"] == 298
    p = rows[182].pool
    assert p.eligible == 0 and p.guard_pass == 9454
    assert rows[181].pool.mix == {"miner": 6313, "original": 2291, "screened": 1396}
    assert rows[181].pool.active_size == 10_000


def test_withdrawn_cum(rows) -> None:
    cum = [rows[n].pool.withdrawn_cum for n in sorted(rows)]
    assert cum == sorted(cum)
    assert rows[160].pool.withdrawn_cum == 0 and rows[161].pool.withdrawn_cum == 298
    assert rows[182].pool.withdrawn_cum == 1228


def test_withdrawn_check(window, rows) -> None:
    # the withdrawn list grows on refresh: exact numbers only for rows dated up to the last closed round (r182)
    chk = window.withdrawn_check()
    wd = store.withdrawn()
    assert chk.listed == len(wd) >= 1238
    removed = {x["id"] for n in rows for x in (store.round(n).get("pool") or {}).get("retired") or []
               if x["reason"] == "withdrawn"}
    assert removed <= set(wd)
    assert chk.removed_in_window + chk.removed_before_window + chk.in_pool_now + chk.left_pool_before == chk.listed
    assert chk.in_pool_now == len((set(wd) - removed) & store.active(store.rounds()[-1]))
    old = {q for q, w in wd.items() if (w.added_at or "") <= "2026-11-28"}
    assert len(old) == 1238
    old_missing = old - {x["id"] for n in rows if n <= 182
                         for x in (store.round(n).get("pool") or {}).get("retired") or [] if x["reason"] == "withdrawn"}
    assert len(old_missing) == 10  # they had already left the active pool when they were withdrawn
    assert not old_missing & store.active(182)


def test_pool_shares_in_range(rows) -> None:
    for r in rows.values():
        if r.pool is None:
            continue
        assert 0 <= r.pool.middle_share_pool <= 1
        assert r.pool.recycled <= r.pool.admitted
        assert sum(r.pool.admitted_mix.values()) == r.pool.admitted
        b = r.pool.broken_share_test
        if b is not None:
            assert b.lo <= b.value <= b.hi
    b = rows[181].pool.broken_share_test
    assert 0.10 < b.value < 0.20


# --- anchors ----------------------------------------------------------------------------------------------------


def test_anchors(rows) -> None:
    assert rows[168].anchor_vetoes == 1 and rows[179].anchor_vetoes == 2
    assert abs(rows[181].anchor_head_pass - 0.882) < 0.001
    assert rows[181].n_anchors == 300 and rows[160].n_anchors == 0 and rows[160].anchor_head_pass is None


# --- like-for-like ----------------------------------------------------------------------------------------------


def test_core_set(window, rows) -> None:
    core = window.core[1]
    # the set shrinks as rounds are added: exact size only in the report, here invariants
    assert core.size > 0 and core.from_round in (132, metrics_round.CORE_FALLBACK_FROM)
    assert core.fallback == (core.from_round != 132)
    assert core.size >= metrics_round.CORE_MIN_SIZE or core.fallback
    if not core.fallback:
        assert core.rounds_with_pool == len(rows)
    ids = window.core[0]
    for n in rows:
        a = store.active(n)
        assert a is None or ids <= a


def test_like_for_like(window, rows) -> None:
    assert rows[132].trained_share_of_test == 0.0  # no crown of the window merged yet
    assert rows[132].core_untrained_pass.value == rows[132].core_pass.value
    assert rows[133].trained_share_of_test > 0
    assert window.merged_crowns_before(165) == window.merged_crowns_before(163)  # r163 was reverted
    assert 163 in window.merged_crowns_before(164)
    assert 175 not in window.merged_crowns_before(176) and 175 in window.merged_crowns_before(177)
    for r in rows.values():
        if r.core_pass is None:
            continue
        assert 0.4 < r.core_pass.value < 0.7 and r.core_pass.lo < r.core_pass.value < r.core_pass.hi
        assert r.core_untrained_pass.n <= r.core_pass.n <= r.n_tasks
        assert 0 <= r.trained_share_of_test < 1


# --- entries ----------------------------------------------------------------------------------------------------


def test_entries_r181(window) -> None:
    ents = window.entry_rows(181)
    win = next(e for e in ents if e.status == "winner")
    assert win.uid == 676 and abs(win.est.z - 1.8106920812856624) < 1e-9
    assert sum(e.n for e in win.gain_by_group.values()) == 2000
    assert sum(e.n for e in win.gain_by_band.values()) == 2000
    assert set(win.gain_by_status) == {"sound", "known_broken"}
    assert sum(e.n for e in win.gain_by_status.values()) == 2000
    c = next(c for c in window.step_clusters if c.low <= win.step_size <= c.high)
    assert win.recipe_cluster == c.label and abs(c.centre - 0.69) < 0.02 and win.family is None


def test_entries_all_rounds(window) -> None:
    for n in store.rounds():
        ents = window.entry_rows(n)
        assert len(ents) == sum(1 for e in store.round(n).get("entries") or [] if e.get("uid") is not None)
        for e in ents:
            if e.gain_by_group:
                assert e.status in ("lost", "winner")
    r163 = window.entry_rows(163)[0]
    assert r163.recipe_cluster == "other" and abs(r163.step_size - 330.29) < 0.01


def test_step_clusters(window) -> None:
    centres = [c.centre for c in window.step_clusters]  # new entries can move a centre slightly
    for want in (0.456, 0.69, 0.75, 1.15, 1.36):
        assert any(abs(c - want) < 0.02 for c in centres), want
    synth = metrics_round.find_step_clusters([1.0, 1.01, 1.02, 2.0, 2.01, 2.02, 50.0])
    assert [c.label for c in synth] == ["≈1.01", "≈2.01"]
    assert metrics_round.cluster_label(50.0, synth) == "other"


# --- difficulty, audit ------------------------------------------------------------------------------------------


def test_difficulty_now() -> None:
    d = metrics_round.build_difficulty_now()
    assert len(d.bins) == 10
    latest = store.active(store.rounds()[-1])
    assert sum(sum(v) for v in d.by_group.values()) == len(latest)
    assert sum(d.by_group["miner"]) == len([q for q in latest if q.startswith("gen:")])


def test_audit() -> None:
    a = metrics_round.build_audit()
    assert a.n == 200 and a.overall.value == pytest.approx(26 / 200)
    assert a.by_group["miner"].n == 116 and a.by_group["miner"].broken == 24
    assert a.by_group["original"].broken == 2 and a.by_group["screened"].broken == 0
    assert a.overall.lo < 0.13 < a.overall.hi
    assert a.rounds == [176, 177, 178, 179, 180, 181]


# --- round 183 cleanup, crown fates, audit wording ----------------------------------------------------------------


def test_crown_fates(rows) -> None:
    want = {163: "reverted", 175: "passed_merged", 181: "failed_retest", 133: "merged_failed_retest",
            139: "merged_failed_retest", 147: "merged_failed_retest", 176: "failed_retest", 168: "passed_merged"}
    for n, fate in want.items():
        assert rows[n].crown_fate == fate, n
    retested = any((store.round(m).get("confirmation") or {}).get("pending_round_id") == config.round_id(183)
                   for m in store.rounds() if m > 183)
    assert (rows[183].crown_fate == "retest_pending") == (not retested)
    for r in rows.values():
        assert (r.crown_fate is None) == (r.crown is None)


def test_r183_readmitted(rows) -> None:
    p = rows[183].pool
    assert p.retired_by_reason == {"withdrawn": 997} and p.admitted == 997
    assert sum(p.readmitted_by_reason.values()) == p.recycled == 997
    assert p.readmitted_by_reason["high"] == 852
    for r in rows.values():
        if r.pool is not None:
            assert sum(r.pool.readmitted_by_reason.values()) == r.pool.recycled


def test_broken_share_follows_the_pool(rows, window) -> None:
    a, b = rows[182].pool, rows[183].pool
    assert b.broken_share_test.value < 0.10 < a.broken_share_test.value
    audit_ids = {x.id for x in store.audit_rows()}
    assert b.audit_in_pool == len(audit_ids & store.active(183)) == 170
    assert b.audit_broken_in_pool == 16
    # The removed-as-broken list grows between rounds (about 1,000 questions a day), so a past round's count rises as
    # questions of its test are listed later. What stays true: the count follows the list as it stands, and what
    # round 183's swap took out is not in round 183's test.
    listed = set(store.withdrawn())
    test_183 = set(store.draw(183).gate_ids)
    assert b.listed_broken_in_test == len(test_183 & listed)
    removed_at_183 = {x["id"] for x in store.round(183)["pool"]["retired"] if x.get("reason") == "withdrawn"}
    assert len(removed_at_183) == 997 and not removed_at_183 & test_183
    assert a.listed_broken_in_test >= 203  # 203 when written; the list only grows


def test_no_hand_check_wording(rows, window) -> None:
    a = metrics_round.build_audit()
    assert a.method == metrics_round.AUDIT_METHOD
    texts = [a.model_dump_json(), *(r.model_dump_json() for r in rows.values()),
             *(m.model_dump_json() for m in timeline.build_markers())]
    path = config.DERIVED / "audit.json"
    if path.exists():
        texts.append(path.read_text("utf-8"))
    for t in texts:
        assert not re.search(r"hand[- ]?check|person checked", t, re.IGNORECASE)


# --- training time and size of weight change ----------------------------------------------------------------------


def test_effort_r163(window) -> None:
    e = next(x for x in window.entry_rows(163) if x.uid == 829)
    assert abs(e.train_wall_s - 2031) < 2
    assert abs(e.step_size - 330.29) < 0.01 and e.step_before_cap == e.step_size and e.capped is False


def test_step_flag_r176(window, rows) -> None:
    e = next(x for x in window.entry_rows(176) if x.uid == 243)
    assert abs(e.step_size - 14.5) < 0.1 and abs(rows[176].step_size_median - 0.69) < 0.02
    assert "step_size_3x" in e.flags


def test_r181_medians_and_no_flags(window, rows) -> None:
    assert 300 < rows[181].train_time_median < 900
    assert not any(e.flags for e in window.entry_rows(181))


def test_flags_need_enough_scored_entries(window) -> None:
    few = [n for n in store.rounds() if n <= 183 and 0 < len(metrics_round.scored_entries(n))
           < metrics_round.FLAG_MIN_SCORED]
    assert few
    for n in few:
        assert not any(e.flags for e in window.entry_rows(n))


@pytest.mark.parametrize("n", [145, 172, 181])
def test_medians_direct(rows, n) -> None:
    scored = [e for e in store.round(n)["entries"] if e.get("status") in ("lost", "winner")]
    assert rows[n].train_time_median == statistics.median(e["train_wall_s"] for e in scored)
    assert rows[n].step_size_median == statistics.median(e["step_norm"] for e in scored)
    assert rows[164].train_time_median is None and rows[164].step_size_median is None


def test_flags_match_definition(window, rows) -> None:
    for n in (n for n in store.rounds() if n <= 183):
        r = rows[n]
        for e in window.entry_rows(n):
            if not e.flags:
                continue
            assert r.n_scored >= metrics_round.FLAG_MIN_SCORED and e.status in ("lost", "winner")
            if "train_time_3x" in e.flags:
                assert e.train_wall_s > metrics_round.FLAG_FACTOR * r.train_time_median
            if "step_size_3x" in e.flags:
                assert e.step_size > metrics_round.FLAG_FACTOR * r.step_size_median


def test_operator_asks() -> None:
    assert metrics_round.OPERATOR_ASKS[0].startswith("Per-stage training time is not public")
