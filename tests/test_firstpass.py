"""Tests for affinewatch.firstpass: first-time solves of never-solved questions, their "out of", whether they held,
and the luck lines.

The synthetic tests feed made-up rounds to the pure functions and always run. The real-data tests read the cached
round files (skipped when they are absent or end before round 186); the built-output test reads the cards and the
latest round index under config.DIST and skips when they do not carry the fields yet.
"""

from __future__ import annotations

import math
import random

import numpy as np
import orjson
import pytest

from affinewatch import config, keyreach, questions, store
from affinewatch import firstpass as F
from affinewatch.models import (
    FirstPassBy,
    GainRound,
    GainRounds,
    RoundIndex,
    RvChallenger,
    RvQuestion,
    source_group,
)

PRIOR = F.LuckPrior(alpha=0.0, beta=1.0, c=10.0)  # m = p: a = 10 p, b = 10 (1 - p)


def view(n: int, ids: list[str], head: list[str], entries: dict[int, str] | None = None,
         winner: int | None = None, retest: list[str] | None = None, anchors: list[str] | None = None
         ) -> keyreach.RoundView:
    """A made-up round: ``entries`` maps uid -> its outcome string, in queue order."""
    entries = entries or {}
    aset = set(anchors or [])
    uids = list(entries)
    d = store.Draw(round=n, outcome="applied" if winner is not None else "null", task_ids=ids,
                   weights=[1.0] * len(ids), anchor_ids=sorted(aset),
                   gate_positions=[i for i, t in enumerate(ids) if t not in aset],
                   anchor_positions=[i for i, t in enumerate(ids) if t in aset], head=head, winner_uid=winner,
                   entries={q: entries[u] for q, u in enumerate(uids)},
                   entry_samples={q: [entries[u]] for q, u in enumerate(uids)}, entry_uid=dict(enumerate(uids)),
                   entry_status={q: "winner" if u == winner else "lost" for q, u in enumerate(uids)})
    return keyreach.RoundView(draw=d, retest=retest or [])


def two_rounds() -> list[keyreach.RoundView]:
    """x:1 fails four times in round 1, x:2 twice (its E and - are not attempts); in round 2 the defending model and
    the crowned entry 6 pass x:1, nobody passes x:2, and x:3 is passed at its first attempt."""
    return [view(1, ["x:1", "x:2"], ["FF", "FE"], {5: "F-", 6: "FF"}),
            view(2, ["x:1", "x:2", "x:3"], ["PFP", "FFP"], {5: "FFF", 6: "PFP"}, winner=6)]


def sides(views: list[keyreach.RoundView], uids: dict[int, int | None], untrusted=frozenset(), **kw):
    w = F.history(views, untrusted, **kw)
    return w, F.first_passes(w, uids, {}, {})


def failing(n: int, ids: list[str]) -> keyreach.RoundView:
    """A round in which the defending model and four entries fail every question: 6 failed attempts each."""
    k = len(ids)
    return view(n, ids, ["F" * k, "F" * k], {u: "F" * k for u in (1, 2, 3, 4)})


# ---------------------------------------------------------------------------------------------------------------
# The definition


def test_definition_and_the_two_loose_readings() -> None:
    w, got = sides(two_rounds(), {2: 6})
    assert w.rounds[1].before == {"x:1": (4, 0), "x:2": (2, 0)}
    strict, loose = got[2].min4, got[2].any
    assert (strict.min_attempts, loose.min_attempts, got[2].min16.min_attempts) == (4, 1, 16)
    assert (strict.never, strict.defender, strict.defender_answers, strict.defender_attempts) == (1, 1, 1, 2)
    assert (strict.challenger, strict.challenger_attempts, strict.any_model) == (1, 1, 1)
    assert strict.entries == {"5": [0, 1], "6": [1, 1]}
    assert (strict.cum_first, strict.cum_never) == (1, 1)
    assert (loose.never, loose.defender, loose.defender_answers, loose.defender_attempts) == (2, 1, 1, 4)
    assert (loose.challenger, loose.challenger_attempts, loose.any_model) == (1, 2, 1)
    assert loose.entries == {"5": [0, 2], "6": [1, 2]}
    assert (loose.cum_first, loose.cum_never) == (1, 2)
    assert got[2].min16.never == 0  # four attempts are far from sixteen
    assert strict.expected_defender is None and strict.cum_expected is None  # no prior, no luck line
    assert got[1].any.never == 0  # nothing had an earlier attempt in the first round


def test_sixteen_attempts_make_a_question_never_solved() -> None:
    ids = ["y:1", "y:2"]
    views = [failing(1, ids), failing(2, ids), failing(3, ids[:1]),  # y:1 has 18 failures before round 4, y:2 12
             view(4, ids, ["PF", "FF"], {1: "FP", 2: "FF"})]
    w, got = sides(views, {4: 1})
    assert w.rounds[3].before == {"y:1": (18, 0), "y:2": (12, 0)}
    assert (got[3].min16.never, got[4].min16.never, got[4].min4.never) == (0, 1, 2)  # 12 attempts by round 3
    s = got[4].min16
    assert (s.defender, s.challenger, s.challenger_attempts, s.any_model) == (1, 0, 1, 1)
    assert (s.cum_first, s.cum_never) == (1, 1)
    assert (got[4].min4.any_model, got[4].min4.cum_first) == (2, 2)
    assert F.SIDES == {"min16": F.STRICT_MIN, "min4": F.MIDDLE_MIN, "any": F.LOOSE_MIN} and F.STRICT_MIN == 16


def test_records_and_first_pass() -> None:
    w, _ = sides(two_rounds(), {})
    r = w.records
    assert (r["x:1"].tried, r["x:1"].passed) == (8, 2)
    assert r["x:1"].first == FirstPassBy(round=2, by="crowned_entry", uid=6, tried=4)  # crowned entry before the model
    assert (r["x:2"].tried, r["x:2"].passed, r["x:2"].first) == (6, 0, None)
    assert (r["x:3"].tried, r["x:3"].passed, r["x:3"].first) == (4, 3, None)  # passed at its first attempt


def test_attempt_rule() -> None:
    assert F.answers("PFCE-") == (3, 1)  # C is an attempt that failed; E and - are not attempts
    w, got = sides([view(1, ["x:1", "x:2"], ["FF", "F"], {5: "C"}),  # a string too short: no attempt at x:2
                    view(2, ["x:1", "x:2"], ["PE", "--"], {5: "FP"})], {2: 5})
    assert w.rounds[1].before == {"x:1": (3, 0), "x:2": (1, 0)}  # x:1: F, F and the entry's C
    s = got[2].any
    assert (s.never, s.defender, s.defender_attempts, s.challenger, s.challenger_attempts) == (2, 1, 1, 1, 2)


def test_retest_model_counts_and_ends_the_set() -> None:
    views = [view(1, ["x:1"], ["F", "F"], retest=["F", "F"]), view(2, ["x:1"], ["F", "F"], retest=["P", "F"]),
             view(3, ["x:1"], ["P", "P"])]
    w, got = sides(views, {})
    assert w.rounds[1].before == {"x:1": (4, 0)}
    assert (got[2].min4.never, got[2].min4.defender, got[2].min4.any_model) == (1, 0, 1)
    assert got[3].min4.never == 0  # the retest model's pass ended it
    assert w.records["x:1"].first == FirstPassBy(round=2, by="retest_model", tried=4, held=True, next_round=3)


def test_untrusted_entry_rule() -> None:
    views = [view(1, ["x:1"], ["F", "F"], {5: "F", 9: "P"}), view(2, ["x:1"], ["F", "F"], {5: "P", 9: "P"}, winner=9)]
    bad = {(1, 9), (2, 9)}
    w, got = sides(views, {2: 9}, bad)  # left out: neither attempts nor passes
    assert w.rounds[1].before == {"x:1": (3, 0)} and w.rounds[1].left_out == [9]
    s = got[2].any
    assert (s.never, s.any_model, s.challenger, s.challenger_attempts, s.left_out) == (1, 1, None, None, [9])
    assert s.entries == {"5": [1, 1]}  # its own pass is never a first-time solve
    assert w.records["x:1"].first == FirstPassBy(round=2, by="entry", uid=5, tried=3)
    wb, gb = sides(views, {2: 9}, bad, untrusted_attempts=True)  # its attempts count, its passes do not
    assert wb.rounds[1].before == {"x:1": (4, 0)} and gb[2].min4.never == 1
    wn, gn = sides(views, {2: 9})  # trusting it: its pass in round 1 ended the never-solved state at once
    assert wn.rounds[1].before == {"x:1": (4, 1)} and gn[2].any.never == 0 and wn.records["x:1"].first is None


def test_cumulative_counts_enter_once() -> None:
    views = [view(1, ["x:1", "x:2"], ["FF", "FF"], {5: "FF", 6: "FF"}),
             view(2, ["x:1", "x:2"], ["FF", "FF"], {5: "FF", 6: "PF"}),
             view(3, ["x:1", "x:2"], ["FF", "FF"], {5: "FP", 6: "FF"}),
             view(4, ["x:1", "x:2"], ["PP", "PP"], {5: "PP"})]
    _, got = sides(views, {})
    assert [(got[n].min4.never, got[n].min4.any_model, got[n].min4.cum_first, got[n].min4.cum_never)
            for n in (2, 3, 4)] == [(2, 1, 1, 2), (1, 1, 2, 2), (0, 0, 2, 2)]


# ---------------------------------------------------------------------------------------------------------------
# Held: the defending model's next answer to a first-time solve


def held_rounds() -> list[keyreach.RoundView]:
    """h:1, h:2 and h:3 fail six times in round 1 and are first solved by entry 2 in round 2. Then h:1: the defending
    model does not answer it in round 3 (E, an entry does), fails it in round 4: not held. h:2: the defending model
    passes it once in round 3: held. h:3: never drawn again: undecided."""
    ids = ["h:1", "h:2", "h:3"]
    return [failing(1, ids), view(2, ids, ["FFF", "FFF"], {1: "FFF", 2: "PPP"}),
            view(3, ids[:2], ["EP", "EF"], {1: "PF"}), view(4, ids[:1], ["F", "F"], {1: "F"})]


def test_held_is_the_defending_models_next_answer() -> None:
    w, got = sides(held_rounds(), {2: 2})
    first = {q: w.records[q].first for q in ("h:1", "h:2", "h:3")}
    assert first["h:1"] == FirstPassBy(round=2, by="entry", uid=2, tried=6, held=False, next_round=4)
    assert first["h:2"] == FirstPassBy(round=2, by="entry", uid=2, tried=6, held=True, next_round=3)
    assert first["h:3"] == FirstPassBy(round=2, by="entry", uid=2, tried=6, held=None, next_round=None)
    s = got[2].min4
    assert (s.any_model, s.first_held, s.first_once, s.first_unseen) == (3, 1, 2, 1)
    assert [got[n].min4.cum_held for n in (2, 3, 4)] == [0, 1, 1]  # counted when decided


# ---------------------------------------------------------------------------------------------------------------
# The luck model


def test_luck_arithmetic() -> None:
    a, b = F.posterior(PRIOR, 0.2, 5)  # m = 0.2: a = 2, b = 8 + 5
    assert (a, b) == pytest.approx((2.0, 13.0))
    assert F.chance_any(a, b, 1) == pytest.approx(2 / 15)
    assert F.chance_any(a, b, 2) == pytest.approx(1 - 13 * 14 / (15 * 16))
    s1, s2, s3 = 13 / 15, 13 * 14 / (15 * 16), 13 * 14 * 15 / (15 * 16 * 17)
    assert F.chance_held(a, b, 1, 2) == pytest.approx(1 - s1 - s2 + s3)
    rng = np.random.default_rng(3)  # the same by simulation: the same chance per answer throughout
    th = rng.beta(a, b, 400_000)
    sim = np.mean((1 - (1 - th) ** 1) * (1 - (1 - th) ** 2))
    assert F.chance_held(a, b, 1, 2) == pytest.approx(float(sim), abs=2e-3)


def test_round_expectations_and_p_first() -> None:
    w = F.history(two_rounds(), set())
    rf = w.rounds[1]
    p = {"x:1": 0.2, "x:2": 0.1}
    s = F.side(rf, rf.never, 6, PRIOR, p)
    e = [F.chance_any(*F.posterior(PRIOR, p[q.qid], q.tried), 2) for q in rf.never]
    c = [(lambda ab: ab[0] / (ab[0] + ab[1]))(F.posterior(PRIOR, p[q.qid], q.tried)) for q in rf.never]
    assert s.expected_defender == pytest.approx(sum(e))
    assert s.expected_se_defender == pytest.approx(math.sqrt(sum(x * (1 - x) for x in e)))
    assert s.expected_challenger == pytest.approx(sum(c))
    assert s.expected_se_challenger == pytest.approx(math.sqrt(sum(x * (1 - x) for x in c)))
    assert F.side(rf, rf.never, 6, PRIOR, {"x:1": 0.2}).expected_defender is None  # a question lacks its p
    assert F.chances(w, {2: p}, {2: PRIOR}) == {2: dict(zip(["x:1", "x:2"], c))}


def test_cumulative_luck_lines() -> None:
    views = held_rounds()
    w = F.history(views, set())
    p = {n: {q: 0.1 for q in ("h:1", "h:2", "h:3")} for n in (1, 2, 3, 4)}
    pri = {n: PRIOR for n in (1, 2, 3, 4)}
    got = F.first_passes(w, {}, pri, p)
    # Round 2: each question is in the set with 6 failures and 4 trusted answers (the defending model's two, entry
    # 1's and entry 2's); luck's hazard of leaving is chance_any(a, b + 6, 4)
    a, b = F.posterior(PRIOR, 0.1, 6)
    h = F.chance_any(a, b, 4)
    s = got[2].min4
    assert s.cum_expected == pytest.approx(3 * h) and s.cum_expected_se == pytest.approx(math.sqrt(3 * h * (1 - h)))
    assert s.cum_expected_held == pytest.approx(0.0)  # nothing decided yet
    # held luck: h:2 is decided in round 3, h:1 in round 4 (its E answers in round 3 do not count), two answers each
    e = F.chance_held(a, b, 4, 2)
    assert got[3].min4.cum_expected_held == pytest.approx(e)
    assert got[4].min4.cum_expected_held == pytest.approx(2 * e)
    assert got[4].min4.cum_expected_held_se == pytest.approx(math.sqrt(2 * e * (1 - e)))
    assert got[4].min4.cum_expected == pytest.approx(3 * h)  # after round 2 nothing is left in the set


def test_early_rounds_take_the_first_prior(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []

    def fit(rows, start=None):
        calls.append(len(rows))
        return F.LuckPrior(alpha=0.1 * len(calls), beta=1.0, c=5.0, rows=len(rows))

    monkeypatch.setattr(F, "fit_prior", fit)
    monkeypatch.setattr(F, "MIN_ROWS", 3)
    ids = ["z:1", "z:2", "z:3", "z:4"]
    w = F.history([failing(1, ids), failing(2, ids), failing(3, ids), failing(4, ids)], set())
    p = {n: {q: 0.1 for q in ids} for n in (1, 2, 3, 4)}
    pri = F.priors(w, p)
    assert sorted(pri) == [1, 2, 3, 4]
    assert pri[1] == pri[2] == pri[3] and pri[3].rows == 4 and pri[4].rows == 8  # rounds 1-2: the first fit (round 3)


def test_fit_prior_predicts_like_the_truth() -> None:
    rng = np.random.default_rng(7)
    truth = F.LuckPrior(alpha=0.5, beta=1.0, c=8.0)
    rows = []
    for _ in range(1500):
        p_irt = float(1 / (1 + math.exp(-rng.normal(-1.5, 1.0))))
        t = int(rng.integers(4, 30))
        a, b = F.posterior(truth, p_irt, t)
        x = int(rng.binomial(2, rng.beta(a, b)))
        rows.append((F.logit(p_irt), t, 2, x))
    fit = F.fit_prior(rows)
    assert fit is not None and fit.rows == 1500
    probe = [(lp, t) for lp, t, _, _ in rows[:300]]
    want = sum(F.chance_any(*F.posterior(truth, 1 / (1 + math.exp(-lp)), t), 2) for lp, t in probe)
    got = sum(F.chance_any(*F.posterior(fit, 1 / (1 + math.exp(-lp)), t), 2) for lp, t in probe)
    assert got == pytest.approx(want, rel=0.1)
    assert F.fit_prior(rows[: F.MIN_ROWS - 1]) is None


def test_with_first_never_fails(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    def broken() -> F.Window:
        raise RuntimeError("disk gone")

    monkeypatch.setattr(F, "window", broken)
    gains = GainRounds(rounds=[GainRound(round=2, uid=6)])
    assert F.with_first(gains) == gains
    err = capsys.readouterr().err.splitlines()
    assert len(err) == 1 and err[0].startswith("firstpass:") and "disk gone" in err[0]
    got = F.with_first(gains, F.history(two_rounds(), set()), p={}, pri={})
    assert got.rounds[0].first is not None and got.rounds[0].first.min4.challenger == 1
    assert got.rounds[0].first.min16 is not None and got.rounds[0].first.min16.min_attempts == 16


def test_from_index_gives_the_same_record() -> None:
    views = two_rounds()
    idx = []
    for v in views:
        d = v.draw
        idx.append(RoundIndex(
            round=d.round, samples=2,
            questions=[RvQuestion(qid=t, pos=i, w=1.0, group=source_group(t),
                                  d="".join(s[i] if i < len(s) else "-" for s in d.head))
                       for i, t in enumerate(d.task_ids)],
            challengers=[RvChallenger(uid=d.entry_uid[q], queue_pos=q, letters=d.entries[q],
                                      role="winner" if d.entry_uid[q] == d.winner_uid else "entry")
                         for q in sorted(d.entries)]))
    assert F.history([F.from_index(i) for i in idx], set()).records == F.history(views, set()).records


# ---------------------------------------------------------------------------------------------------------------
# Real data


@pytest.fixture(scope="module")
def real() -> F.Window:
    latest = store.latest_round()
    if latest is None or latest < 186:
        pytest.skip("cached round files absent or ending before round 186")
    return F.window()


def slow_letters(k: int) -> tuple[list[str], list[str], list[str]]:
    """(task ids, the defending model's strings, every trusted string) of round ``k``, read from its raw dict."""
    bad = keyreach.untrusted_entries()
    r = store.round(k)
    ids = (r.get("draw") or {}).get("task_ids") or r.get("task_ids") or []
    head: list[str] = []
    no = r.get("null_outcomes")
    if isinstance(no, dict):
        for box in sorted(no):
            head += [s for s in no[box] or [] if isinstance(s, str)]
    trusted = head + [s for s in r.get("parent_outcomes") or [] if isinstance(s, str)]
    for e in r.get("entry_outcomes") or []:
        if e.get("uid") is not None and (k, int(e["uid"])) not in bad:
            trusted += [s for s in e.get("outcomes") or [] if isinstance(s, str)]
    return ids, head, trusted


def slow_record(upto: int) -> dict[str, list[int]]:
    """Every model's (attempts, passes) before round ``upto``, read slowly from the raw round dicts."""
    rec: dict[str, list[int]] = {}
    for k in store.rounds():
        if k >= upto:
            break
        ids, _, strings = slow_letters(k)
        for s in strings:
            for i, c in enumerate(s[: len(ids)]):
                if c in "PFC":
                    x = rec.setdefault(ids[i], [0, 0])
                    x[0] += 1
                    x[1] += c == "P"
    return rec


@pytest.mark.parametrize("n", [183, 186])
def test_real_sets_recomputed_slowly(real: F.Window, n: int) -> None:
    rec = slow_record(n)
    r = store.round(n)
    ids = r["draw"]["task_ids"]
    assert F.before(n) == {t: tuple(rec[t]) for t in set(ids) if t in rec}
    anchors = set(r["draw"].get("anchor_ids") or [])
    _, head, _ = slow_letters(n)
    rf = next(x for x in real.rounds if x.round == n)
    for thr in (F.STRICT_MIN, F.MIDDLE_MIN):
        want = [i for i, t in enumerate(ids) if t not in anchors and rec.get(t, [0, 0])[0] >= thr and rec[t][1] == 0]
        got = [q for q in rf.never if q.tried >= thr]
        assert [q.qid for q in got] == [ids[i] for i in want]
        assert sum(q.defender.count("P") > 0 for q in got) == sum(any(s[i] == "P" for s in head) for i in want)


def test_real_held_decisions_recomputed_slowly(real: F.Window) -> None:
    letters = {k: slow_letters(k) for k in store.rounds() if (store.round(k).get("draw") or {}).get("task_ids")}
    firsts = [(q, r.first) for q, r in real.records.items() if r.first is not None]
    assert len(firsts) > 100
    for qid, fp in random.Random(16).sample(firsts, 60):
        nxt = None
        for k in sorted(x for x in letters if x > fp.round):
            ids, head, _ = letters[k]
            mine = [s[i] for i, t in enumerate(ids) if t == qid for s in head if i < len(s) and s[i] in "PFC"]
            if mine:
                nxt = (k, "P" in mine)
                break
        assert (fp.next_round, fp.held) == (nxt if nxt else (None, None)), qid


def test_real_luck_is_fair_for_the_defending_model(real: F.Window) -> None:
    p = F.irt_chances(real)
    got = F.first_passes(real, {}, F.priors(real, p), p)
    for name in ("min16", "min4"):
        sides = [getattr(f, name) for f in got.values()]
        o = sum(s.defender for s in sides)
        e = sum(s.expected_defender for s in sides)
        v = sum(s.expected_se_defender ** 2 for s in sides)
        assert o >= 20, name  # the bound below means something
        assert abs(o - e) <= 2 * math.sqrt(v) and 0.8 <= o / e <= 1.2, (name, o, e, math.sqrt(v))
    last = got[max(got)].min16
    assert last.cum_first <= last.cum_never and last.cum_held <= last.cum_first
    assert last.cum_expected is not None and last.cum_expected_held is not None


def test_real_round_163_crowned_entry_is_left_out(real: F.Window) -> None:
    rf = next(x for x in real.rounds if x.round == 163)
    assert 829 in rf.left_out
    s = F.side(rf, rf.never, 829, None, {})
    assert s.challenger is None and "829" not in s.entries


def test_real_cards_match_the_latest_index(real: F.Window) -> None:
    n = max(rf.round for rf in real.rounds)
    path = config.DIST / "data" / "rv" / f"{config.round_id(n)}.json"
    if not path.exists():
        pytest.skip("the latest round index is not built")
    idx = RoundIndex.model_validate_json(path.read_bytes())
    if idx.version < RoundIndex.model_fields["version"].default:
        pytest.skip("the latest round index predates p_first")
    assert {q.qid: q.p_first for q in idx.questions if q.p_first is not None} == pytest.approx(F.p_first(n))
    r = store.round(n)
    bad = keyreach.untrusted_entries()
    strings = [s for box in sorted(r["null_outcomes"]) for s in r["null_outcomes"][box]]
    strings += [s for s in r.get("parent_outcomes") or [] if isinstance(s, str)]
    strings += [s for e in r.get("entry_outcomes") or [] if (n, int(e["uid"])) not in bad for s in e["outcomes"]]
    picks = random.Random(186).sample(idx.questions, 50)
    checked = 0
    for q in picks:
        card = questions.card_path(q.qid)
        if not card.exists():
            continue
        c = orjson.loads(card.read_bytes())
        if "tried_all" not in c and q.tried_before:
            pytest.skip("the cards predate tried_all")
        own = [s[q.pos] for s in strings if q.pos < len(s) and s[q.pos] in "PFC"]
        assert (c.get("tried_all", 0), c.get("passed_all", 0)) == (q.tried_before + len(own),
                                                                    q.passed_before + own.count("P")), q.qid
        fp = c.get("first_pass")
        if fp is not None:
            assert set(fp) >= {"held", "next_round"}
        checked += 1
    if not checked:
        pytest.skip("the question cards are not built")
    assert checked >= 45
