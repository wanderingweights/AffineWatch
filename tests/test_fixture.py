"""The fixture (tests/make_fixture.py): the contract, every state of the judges' results, consistent counts, same bytes.

Runs ``python3 tests/make_fixture.py --out <tmp>`` twice: the two builds must be byte-identical. Every other check runs
on that fresh build and on dist_fixture/ (skipped when it is not built; rebuild it with ``python3 tests/make_fixture.py``):

  * core.json validates as ``models.Core`` and every part of ``core.judge`` is filled;
  * key reach on every question to check is consistent with its counts, spread as described, and exactly two
    questions in use were never reached and have no ruling;
  * the rulings: agreed wrong keys (4 or more in use, one removed, one where neither is right), agreed unclear
    questions (ill-posed, needs a figure, several answers), disputes, keys that stand (most of them), one ruling routed
    from a failure reading, each with its final verdict by the engine's rule;
  * the rolling audit (240 ruled, 22 broken, 9 disputed, 60 pending, 12 days), the form check of every round with
    answer facts and its pooled estimate, the five form rulings on stored passes;
  * the file reviews: one agreed smuggling verdict on round 163's entry with exactly 3 verified quotes, suspicious ones
    by one judge and by both, a dispute, a clean flagged entry;
  * plain labels for every pull request of the markers, the labels joined into markers and events;
  * topics for every round with a pool; failure causes summing to ``n`` by cause, topic and source, with the sample and
    the extrapolated estimates; the spend;
  * the file mix of every crowned round with an analysed file: as many questions with a difficulty as with a topic, in
    the file and in its test; the bands of the file's rows and of its test by the record before the round, with the
    gains band by band at the crowning round and at the retest;
  * the question cards: rulings, topic tags for about 95%, the reach fields of the questions to check;
  * the round page: an index per round with scored entries (data/rv/) that validates, round-trips through
    ``roundview.dump_index`` and agrees with the rest of the fixture (the shards' stored letters and training rows,
    the answers key reach was counted from, every card's rounds, each entry's published gain within 0.2 points by
    the real head-to-head function); round 163's rows that hold other questions' keys; questions_now.json; round
    181's full texts in the layout of ``affinewatch.fulltext``.
"""

from __future__ import annotations

import datetime as dt
import gzip
import json
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest
from pydantic import BaseModel

from affinewatch import config, fulltext, headtohead, keyreach, roundview, timeline, tripwires
from affinewatch.build import BAND_ORDER, DIFFICULTIES
from affinewatch.judge.engine import decide, key_ruling
from affinewatch.judge.failures import key_check_cause
from affinewatch.judge.schema import BROKEN_AUDIT, CAUSE_LABEL, TOPICS, Interval
from affinewatch.judge.stats import wilson
from affinewatch.models import Core, GainRounds, QuestionFile, QuestionsNow, RoundIndex, Shard

ROOT = Path(__file__).resolve().parent.parent
MAKER = ROOT / "tests" / "make_fixture.py"
MECHANICAL = ("ran_out_of_length", "no_answer", "format_mismatch")
JUDGED = ("slip", "misread", "wrong_method", "gave_up", "too_hard")
REACH_ORDER = {"crowned_entry": 0, "entry": 1, "model": 2, "retest_model": 3}
SNAKE = re.compile(r"\b[a-z]+_[a-z0-9_]+\b")


class Fixture(BaseModel):
    root: Path
    core: Core
    cards: dict[str, QuestionFile]
    shards: dict[int, Shard]
    rv: dict[int, RoundIndex]
    rv_raw: dict[int, bytes]
    now: QuestionsNow
    gain: GainRounds | None = None  # None in a dist_fixture/ built before gain_rounds.json existed

    @property
    def clock(self) -> int:
        """The fixture's clock: 3 h after the latest round closed."""
        return self.core.meta.latest_closed_at + 3 * 3600


def build(out: Path) -> Path:
    if not (ROOT / "seed" / "new").is_dir() and not (ROOT / "seed" / "plan_dl").is_dir():
        pytest.skip("fixture needs seed/ round files (not shipped)")
    run = subprocess.run([sys.executable, str(MAKER), "--out", str(out)], capture_output=True, text=True, cwd=ROOT,
                         timeout=300)
    assert run.returncode == 0, f"make_fixture.py failed: {run.stderr[-3000:]}"
    return out


def load(root: Path) -> Fixture:
    data = root / "data"
    cards = {}
    for p in sorted((data / "q").rglob("*.json")):
        if p.name != "index.json":
            c = QuestionFile.model_validate_json(p.read_bytes())
            cards[c.id] = c
    shards = {}
    for p in sorted((data / "ex").glob("r*.json")):
        s = Shard.model_validate_json(p.read_bytes())
        shards[s.round] = s
    raw = {int(p.stem[1:]): p.read_bytes() for p in sorted((data / "rv").glob("r*.json"))}
    gain = data / "gain_rounds.json"
    return Fixture(root=root, core=Core.model_validate_json((data / "core.json").read_bytes()), cards=cards,
                   shards=shards, rv={n: RoundIndex.model_validate_json(b) for n, b in raw.items()}, rv_raw=raw,
                   now=QuestionsNow.model_validate_json((data / "questions_now.json").read_bytes()),
                   gain=GainRounds.model_validate_json(gain.read_bytes()) if gain.exists() else None)


def tree(root: Path) -> dict[str, bytes]:
    return {str(p.relative_to(root)): p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()}


@pytest.fixture(scope="module")
def fresh(tmp_path_factory) -> Path:
    return build(tmp_path_factory.mktemp("fixture") / "a")


@pytest.fixture(scope="module", params=["fresh", "dist_fixture"])
def fx(request, fresh) -> Fixture:
    if request.param == "fresh":
        return load(fresh)
    root = ROOT / "dist_fixture"
    if not (root / "data" / "core.json").exists():
        pytest.skip("dist_fixture/ is not built (python3 tests/make_fixture.py)")
    return load(root)


def ws(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def close(a: float, b: float, tol: float = 1e-9) -> bool:
    return abs(a - b) <= tol


def same_interval(got: Interval, want: Interval) -> bool:
    return got.n == want.n and close(got.value, want.value) and close(got.lo or 0, want.lo or 0) \
        and close(got.hi or 0, want.hi or 0)


def ordered(iv: Interval) -> bool:
    return iv.lo is not None and iv.hi is not None and iv.lo <= iv.value <= iv.hi


def row_text(r) -> str:
    return r.full or f"{r.head}\n{r.tail}"


def rulings(fx: Fixture) -> dict[str, object]:
    return {v.qid: v for v in fx.core.judge.suspects}


# ---------------------------------------------------------------------------------------------------------------
# the build


def test_two_builds_are_byte_identical(fresh, tmp_path_factory) -> None:
    again = build(tmp_path_factory.mktemp("fixture") / "b")
    a, b = tree(fresh / "data"), tree(again / "data")
    assert sorted(a) == sorted(b), sorted(set(a) ^ set(b))[:10]
    differ = [k for k in a if a[k] != b[k]]
    assert not differ, f"files that differ between two runs: {differ[:10]}"


def test_never_writes_into_dist() -> None:
    run = subprocess.run([sys.executable, str(MAKER), "--out", str(ROOT / "dist")], capture_output=True, text=True,
                         cwd=ROOT, timeout=60)
    assert run.returncode != 0 and "dist/" in run.stderr


def test_every_part_of_the_judges_results_is_filled(fx: Fixture) -> None:
    j = fx.core.judge
    assert j is not None
    assert j.generated_at and set(j.models) == {"a", "b", "b_fallback"} and j.prompt_versions
    assert j.suspects and j.audit and j.audit_recent and j.form_rounds and j.form_overall and j.form_rulings
    assert j.files and j.pr_labels and j.topics and j.failures and j.spend
    assert fx.clock - 3 * 86400 <= j.generated_at <= fx.core.meta.built_at


# ---------------------------------------------------------------------------------------------------------------
# key reach and the rulings on suspect keys


def test_key_reach_is_consistent(fx: Fixture) -> None:
    core = fx.core
    rounds = {r.round: r for r in core.rounds}
    entries = {(e.round, e.uid) for e in core.entries}
    for c in core.consensus_wrong:
        assert c.key_reached == (c.reach_passes > 0), c.qid
        assert 0 < c.reach_rounds and c.n_rollouts <= c.reach_model_tries <= c.reach_tries, c.qid
        assert c.reach_passes <= c.reach_tries and c.reach_model_passes <= min(c.reach_passes, c.reach_model_tries)
        assert c.reach_entries <= c.reach_entries_tried, c.qid
        rb = c.reached_by
        assert len(rb) <= 5 and sum(k.passes for k in rb) <= c.reach_passes, c.qid
        assert rb == sorted(rb, key=lambda k: (REACH_ORDER[k.role], -k.round, k.uid or 0)), c.qid
        assert sum(k.role in ("crowned_entry", "entry") for k in rb) <= c.reach_entries, c.qid
        assert bool(rb) == c.key_reached and (len(rb) == 5 or sum(k.passes for k in rb) == c.reach_passes), c.qid
        for k in rb:
            assert k.passes >= 1 and k.round in rounds, (c.qid, k)
            if k.role == "crowned_entry":
                assert k.uid == rounds[k.round].winner_uid and rounds[k.round].crown is not None, (c.qid, k)
            if k.role in ("crowned_entry", "entry"):
                assert (k.round, k.uid) in entries and k.round != 163, (c.qid, k)
            else:
                assert k.uid is None, (c.qid, k)
            if k.role == "retest_model":
                assert rounds[k.round].retest is not None, (c.qid, k)


def test_key_reach_spread(fx: Fixture) -> None:
    cw = fx.core.consensus_wrong
    ruled = rulings(fx)
    share = {c.qid: c.reach_passes / c.reach_tries for c in cw}
    never = [c for c in cw if c.state == "in use" and c.reach_rounds > 0 and c.reach_passes == 0]
    assert len(never) == 2 and not any(c.qid in ruled for c in never), [c.qid for c in never]
    assert all(c.reach_passes > 0 for c in cw if c.state != "in use")
    assert sum(0.10 <= share[c.qid] <= 0.40 for c in cw) > len(cw) / 2
    assert 3 <= sum(0 < share[c.qid] < 0.05 for c in cw) <= 6


def test_suspect_rulings(fx: Fixture) -> None:
    core = fx.core
    rows = {c.qid: c for c in core.consensus_wrong}
    ruled = rulings(fx)
    mine = [v for v in core.judge.suspects if v.origin == "consensus"]
    assert 0.6 <= len(mine) / len(rows) <= 0.72, (len(mine), len(rows))
    for v in core.judge.suspects:
        assert v.task == "suspect" and v.reason and len(v.reason) <= 300, v.qid
        assert fx.clock - 3 * 86400 <= v.judged_at <= fx.clock, v.qid
        assert v.a is not None and (v.b is not None) == (v.status != "single"), v.qid
        final, status, agreed = decide("suspect", v.a.verdict, v.b.verdict if v.b else None)
        assert (v.verdict, v.status, v.agreed) == (final, status, agreed), v.qid
        assert v.key_ruling == key_ruling(v.verdict), v.qid
        assert v.reason == (v.b.reason if v.agreed else v.a.reason), v.qid
        assert v.judged_at == max(v.a.judged_at, v.b.judged_at if v.b else 0), v.qid
        if v.origin == "consensus":
            row = rows[v.qid]
            assert (v.key, v.consensus) == (row.key, row.consensus_answer), v.qid
            assert not row.key_reached or v.ever_passed, v.qid
    agreed_wrong = [v for v in mine if v.status == "agreed" and v.key_ruling == "key_wrong"]
    assert sum(rows[v.qid].state == "in use" for v in agreed_wrong) >= 4
    assert sum(rows[v.qid].state == "withdrawn" for v in agreed_wrong) >= 1
    assert {v.verdict for v in agreed_wrong} == {"wrong_key", "both_wrong"}
    assert Counter(v.verdict for v in agreed_wrong)["both_wrong"] == 1
    unclear = [v for v in mine if v.status == "agreed" and v.key_ruling == "unclear"]
    assert len(unclear) >= 3 and {"ill_posed", "needs_figure", "multiple_answers"} <= {v.verdict for v in unclear}
    assert sum(v.status == "disputed" and v.verdict == "disputed" for v in mine) >= 2
    right = [v for v in mine if v.key_ruling == "key_right"]
    assert len(right) > len(mine) / 2
    single, both = sum(v.status == "single" for v in right), sum(v.status == "agreed" for v in right)
    assert single > both >= 1 and single + both == len(right)
    routed = [v for v in core.judge.suspects if v.origin == "failure"]
    assert len(routed) == 1 and routed[0].qid not in rows and routed[0].qid in ruled


# ---------------------------------------------------------------------------------------------------------------
# the rolling audit and the form check


def test_rolling_audit(fx: Fixture) -> None:
    a = fx.core.judge.audit
    assert (a.n, a.broken, a.disputed, a.pending, a.window_days) == (240, 22, 9, 60, 30)
    assert same_interval(a.rate, wilson(22, 240))
    assert sum(g.n for g in a.by_group.values()) == 240 and sum(g.broken for g in a.by_group.values()) == 22
    assert sum(g.disputed for g in a.by_group.values()) == 9
    for g in a.by_group.values():
        assert same_interval(g.rate, wilson(g.broken, g.n)) and ordered(g.rate)
    worst = max(a.by_group, key=lambda g: a.by_group[g].rate.value)
    assert worst == "miner" and all(a.by_group["miner"].rate.value > 2 * x.rate.value
                                    for k, x in a.by_group.items() if k != "miner")
    assert sum(a.by_verdict.values()) == 240 and a.by_verdict["disputed"] == 9
    assert sum(v for k, v in a.by_verdict.items() if k in BROKEN_AUDIT) == 22
    today = dt.datetime.fromtimestamp(fx.clock, dt.UTC).date()
    assert [d.date for d in a.days] == [str(today - dt.timedelta(days=11 - i)) for i in range(12)]
    assert sum(d.n for d in a.days) == 240 and sum(d.drawn - d.n for d in a.days) == 60
    assert sum(d.broken for d in a.days) == 22 and sum(d.disputed for d in a.days) == 9
    assert all(sum(g.n for g in d.by_group.values()) == d.n for d in a.days)
    rounds = {r.round for r in fx.core.rounds}
    assert a.rounds == sorted({n for d in a.days for n in d.rounds}) and set(a.rounds) <= rounds
    assert fx.clock - 4 * 3600 <= a.newest_at <= fx.clock - 2 * 3600 and a.first_at < a.newest_at
    assert a.note.startswith("sampled 240 test questions (12 days of draws")
    recent = fx.core.judge.audit_recent
    assert len(recent) == 12 and sum(bool(v.broken) for v in recent) == 2
    assert [v.judged_at for v in recent] == sorted((v.judged_at for v in recent), reverse=True)
    assert recent[0].judged_at == a.newest_at
    for v in recent:
        assert v.task == "audit" and v.round in rounds and v.reason, v.qid
        final, status, agreed = decide("audit", v.a.verdict, v.b.verdict if v.b else None)
        assert (v.verdict, v.status, v.agreed) == (final, status, agreed), v.qid
        assert v.broken == (None if v.verdict == "disputed" else v.verdict in BROKEN_AUDIT), v.qid
        assert fx.cards[v.qid].llm_verdict == v, v.qid


def test_form_check(fx: Fixture) -> None:
    core, j = fx.core, fx.core.judge
    with_facts = sorted(r.round for r in core.rounds if r.rollout is not None)
    assert [f.round for f in j.form_rounds] == with_facts
    by_round = {r.round: r for r in core.rounds}
    for f in j.form_rounds:
        own = sum(s.pass_needs_review for s in by_round[f.round].rollout.roles.values())
        assert own - 5 <= f.flagged <= own, (f.round, f.flagged, own)
        assert (f.sampled, f.checked) == (40, 38) and 34 <= f.same <= 37 and 0 <= f.wrong <= 2, f.round
        assert f.unresolved == f.checked - f.same - f.wrong >= 0, f.round
        assert f.sampled <= f.pairs <= f.flagged and f.passes_checked >= f.checked and f.passes_wrong >= f.wrong
        assert same_interval(f.wrong_share, wilson(f.wrong, f.checked)) and ordered(f.wrong_share), f.round
        assert close(f.passes_wrong_est, f.flagged * f.passes_wrong / f.passes_checked), f.round
        assert f.note == f"sampled {f.checked} of {f.pairs} answer pairs, extrapolated", f.round
    assert j.form_rounds[-1].wrong == 1
    o, rs = j.form_overall, j.form_rounds
    assert (o.rounds, o.flagged, o.pairs) == (len(rs), sum(f.flagged for f in rs), sum(f.pairs for f in rs))
    assert (o.checked, o.same, o.wrong, o.unresolved) == tuple(sum(getattr(f, k) for f in rs)
                                                               for k in ("checked", "same", "wrong", "unresolved"))
    assert same_interval(o.same_share, wilson(o.same, o.checked)) and ordered(o.same_share)
    assert same_interval(o.wrong_share, wilson(o.wrong, o.checked)) and ordered(o.wrong_share)
    assert close(o.passes_wrong_est, round(sum(f.passes_wrong_est for f in rs), 1)) and o.note
    assert Counter(r.verdict for r in j.form_rulings) == {"wrong": 2, "unclear": 2, "disputed": 1}
    rounds_of = {f.round: f for f in j.form_rounds}
    for r in j.form_rulings:
        sh = fx.shards[r.round]
        stored = [t for t in sh.test_rows if (t.qid, t.role, t.sample) == (r.qid, r.role, r.sample)]
        assert len(stored) == 1 and stored[0].outcome == "P" and stored[0].review_flag == "pass_needs_review", r.qid
        assert stored[0].extracted == r.answer and "\\boxed{%s}" % r.answer in stored[0].tail, r.qid
        assert sh.questions[r.qid].key == r.key and r.qid in fx.cards and r.passes >= 1, r.qid
        final, status, agreed = decide("form", r.a.verdict, r.b.verdict)
        assert (r.verdict, r.status, r.agreed) == (final, status, agreed), r.qid
    for n, f in rounds_of.items():
        mine = [r for r in j.form_rulings if r.round == n]
        assert sum(r.verdict == "wrong" for r in mine) <= f.wrong, n
        assert sum(r.verdict in ("unclear", "disputed") for r in mine) <= f.unresolved, n


# ---------------------------------------------------------------------------------------------------------------
# reviews of crowned files and flagged entries


def test_file_reviews(fx: Fixture) -> None:
    core, files = fx.core, fx.core.judge.files
    crowned = sorted((b.round, b.uid) for b in core.batches)[-8:]
    flagged = sorted((f.round, f.uid) for f in core.flagged_entries)
    assert sorted((f.round, f.uid) for f in files if f.target == "crowned_file") == crowned
    assert sorted((f.round, f.uid) for f in files if f.target == "flagged_entry") == flagged
    assert files == sorted(files, key=lambda f: (-f.round, f.target, f.uid or 0))
    for f in files:
        assert f.reason and f.a is not None and (f.b is not None) == (f.status != "single"), (f.round, f.uid)
        final, status, agreed = decide("file", f.a.verdict, f.b.verdict if f.b else None)
        # a flag needs a verified quote; without one the review is clean, marked downgraded (judge.engine.file)
        assert f.downgraded == (final != "clean" and not any(q.verified for q in f.evidence)), (f.round, f.uid)
        assert (f.verdict, f.status, f.agreed) == ("clean" if f.downgraded else final, status, agreed), (f.round, f.uid)
        assert f.rows_read or f.answers_read, (f.round, f.uid)
        assert (f.rows_context > 0) == (f.target == "crowned_file"), (f.round, f.uid)
        assert (f.verdict == "clean" and not f.downgraded) == (not f.evidence), (f.round, f.uid)
        sh = fx.shards[f.round]
        rows = {r.row: r for r in sh.train_rows}
        for q in f.evidence:
            if q.source == "train_row":
                assert q.row in rows and rows[q.row].qid == q.qid, (f.round, q.row)
                r = rows[q.row]
                assert r.kind == "imitation" or r.reward > 0, (f.round, q.row)  # only rows trained toward
                assert q.reward == (1.0 if r.kind == "imitation" else r.reward), (f.round, q.row)
                assert q.kind == ("imitation" if r.kind == "imitation" else "reinforcement"), (f.round, q.row)
                assert q.verified == (ws(q.text) in ws(row_text(r))), (f.round, q.row)
            else:
                t = next(t for t in sh.test_rows if (t.qid, t.role, t.sample) == (q.qid, q.role, q.sample))
                assert q.uid == f.uid and q.verified == (ws(q.text) in ws(t.head + t.tail)), (f.round, q.qid)
    smuggling = [f for f in files if f.verdict == "smuggling"]
    assert len(smuggling) == 1
    s = smuggling[0]
    assert (s.target, s.round, s.uid, s.status) == ("flagged_entry", 163, 829, "agreed")
    ok = [q for q in s.evidence if q.verified]
    assert len(s.evidence) == 4 and len(ok) == 3
    assert Counter(q.source for q in ok) == {"train_row": 2, "answer": 1}
    one = [f for f in files if f.verdict == "suspicious" and f.status == "single"]
    both = [f for f in files if f.verdict == "suspicious" and f.status == "agreed"]
    assert len(one) == 1 and len(both) == 2 and all(sum(q.verified for q in f.evidence) >= 3 for f in both)
    assert sum(f.verdict == "disputed" for f in files) >= 1
    assert any(f.target == "flagged_entry" and f.verdict == "clean" for f in files)
    assert sum(f.verdict == "clean" for f in files) >= 4
    assert sum(f.downgraded for f in files) == 1 and any(f.notes and f.verdict == "clean" for f in files)


# ---------------------------------------------------------------------------------------------------------------
# pull-request labels, markers and events


def test_pull_request_labels(fx: Fixture) -> None:
    core = fx.core
    labels = core.judge.pr_labels
    prs = [p for m in core.markers for p in m.prs]
    assert prs and sorted(labels) == sorted({p.number for p in prs}) == list(labels)
    for n, label in labels.items():
        assert 0 < len(label) <= timeline.PR_LABEL_MAX and len(label.split()) <= 5 and not label.endswith("…"), n
    rounds = {r.round: r for r in core.rounds}
    for m in core.markers:
        for p in m.prs:
            assert p.label == labels[p.number] and m.kind == "code", p.number
            nxt = rounds.get(m.round + 1)
            assert rounds[m.round].opened_at <= p.merged_at and (nxt is None or p.merged_at < nxt.opened_at), p.number
    assert timeline.label_code_markers(core.markers, labels) == core.markers  # the labels are in already
    code = [m for m in core.markers if m.kind == "code"]
    assert any(len(m.prs) == 1 for m in code) and any(m.label.endswith("code changes") for m in code)
    for m in code:
        names = {p.label for p in m.prs}
        if len(names) == 1:
            assert m.label == names.pop(), m.round
        else:
            assert m.label == f"{len(timeline._group(m.prs))} code changes", m.round
    assert core.markers == sorted(core.markers, key=lambda m: (m.round, timeline.KIND_ORDER[m.kind]))


def test_events(fx: Fixture) -> None:
    core = fx.core
    ev = core.events
    assert len({e.id for e in ev}) == len(ev)
    assert [e.at for e in ev] == sorted((e.at for e in ev), reverse=True)
    prs = {p.number: p for m in core.markers for p in m.prs}
    pr_events = [e for e in ev if e.id.startswith("pr:")]
    assert len(pr_events) >= 3
    for e in pr_events:
        p = prs[int(e.id.split(":")[1])]
        assert e.kind == "code" and e.text == f"Merged: {p.label} (PR #{p.number})" and e.detail == p.title, e.id
        assert e.at == p.merged_at, e.id
    judged = [e for e in ev if e.id.startswith("judge:file:")]
    assert [e.id for e in judged] == ["judge:file:163:829"] and judged[0].tone == "alarm"
    assert any(e.seen_at > core.meta.prev_built_at for e in ev), "no event is new in the latest build"
    assert not [e for e in ev if e.id.startswith("marker:") and e.id.endswith(":code")]
    for e in ev:
        assert e.seen_at >= e.at and e.seen_at <= core.meta.built_at and "paid" not in e.text.lower(), e.id


# ---------------------------------------------------------------------------------------------------------------
# topics and failure causes


def test_topics(fx: Fixture) -> None:
    core, t = fx.core, fx.core.judge.topics
    assert [r.round for r in t.rounds] == [r.round for r in core.rounds if r.pool is not None]
    assert t.order == list(TOPICS) and set(t.labels) == set(TOPICS) and t.model
    assert 0.95 * t.catalog < t.tagged < t.catalog and t.core_size
    assert sum(t.by_topic.values()) == sum(t.by_difficulty.values()) == sum(t.by_quality.values()) == t.tagged
    crowned = {b.round for b in core.batches}
    for r in t.rounds:
        assert close(sum(r.pool_share.values()), 1, 1e-6) and close(sum(r.test_share.values()), 1, 1e-6), r.round
        assert all(abs(r.test_share.get(k, 0) - r.pool_share.get(k, 0)) < 0.03 for k in TOPICS), r.round
        assert bool(r.train) == (r.round in crowned), r.round
        for side in (r.head, r.head_core):
            for k, p in side.items():
                assert p.passes <= p.rollouts <= 2 * p.questions and same_interval(p.rate, wilson(p.passes, p.rollouts))
        assert all(r.head_core[k].questions <= r.head[k].questions for k in r.head_core), r.round

    def mean_rate(rs, k) -> float:
        return sum(r.head[k].rate.value for r in rs) / len(rs)

    first, last = t.rounds[:10], t.rounds[-10:]
    overall = {k: mean_rate(t.rounds, k) for k in TOPICS}
    weak = sorted(overall, key=overall.get)[:2]
    assert all(overall[w] + 0.1 < overall[k] for w in weak for k in TOPICS if k not in weak), overall
    change = {k: mean_rate(last, k) - mean_rate(first, k) for k in TOPICS}
    better = [k for k in TOPICS if change[k] > 0.08]
    assert len(better) == 1 and all(abs(change[k]) < 0.05 for k in TOPICS if k not in better), change
    trained = [r for r in t.rounds if r.train]
    assert sum(r.train_share["number_theory"] - r.pool_share["number_theory"] for r in trained) / len(trained) > 0.05


def test_file_mix(fx: Fixture) -> None:
    core = fx.core
    topics, rows = {t.round: t for t in core.judge.topics.rounds}, {r.round: r for r in core.rounds}
    assert [m.round for m in core.file_mix] == [b.round for b in core.batches]  # every analysed file, oldest first
    for m, b in zip(core.file_mix, core.batches):
        t = topics[m.round]
        assert (m.uid, m.file.n, m.test.n) == (b.uid, b.n_prompts - b.unmapped, rows[m.round].n_tasks), m.round
        assert sum(m.file.difficulty.values()) == m.file.tagged == sum(t.train.values()) <= m.file.n, m.round
        assert sum(m.test.difficulty.values()) == m.test.tagged == sum(t.test.values()) <= m.test.n, m.round
        assert 0 <= m.file.broken <= m.file.n and 0 < m.test.broken < m.test.n, m.round
        for side in (m.file, m.test):
            assert list(side.difficulty) == [k for k in DIFFICULTIES if k in side.difficulty], m.round
    early, late = core.file_mix[:5], core.file_mix[-5:]
    school = [sum(m.file.difficulty.get("school", 0) / m.file.tagged for m in ms) / len(ms) for ms in (early, late)]
    assert school[0] > school[1] + 0.1  # early files lean on school questions, later ones less
    assert max(m.test.broken for m in late) < min(m.test.broken for m in early)  # cleanups took listed ones out


def test_file_bands(fx: Fixture) -> None:
    """The bands of every crowned file and of its test: every question and row placed once, the first round of the
    window without a record, and the files with fewer easy questions than their tests."""
    core = fx.core
    batches = {b.round: b for b in core.batches}
    for m in core.file_mix:
        bd, b = m.bands, batches[m.round]
        assert bd is not None and bd.n_questions == sum(bd.questions.values()) == m.file.n, m.round
        assert bd.n_rows == sum(bd.rows.values()) == b.n_rows - round(b.unmapped * b.n_rows / b.n_prompts), m.round
        assert sum(m.test_bands.values()) == m.test.n, m.round
        for d in (bd.rows, bd.questions, m.test_bands):
            assert list(d) == [k for k in BAND_ORDER if k in d], m.round
    first = core.file_mix[0]
    assert first.round == core.meta.window_start and first.bands.questions == {"none": first.file.n}
    assert first.test_mean is None and first.bands.mean_rows is None
    later = [m for m in core.file_mix if m.round >= core.meta.window_start + 10]
    easy = [(m.bands.rows.get("b80", 0) / m.bands.n_rows, m.test_bands.get("b80", 0) / m.test.n) for m in later]
    assert sum(f for f, _ in easy) < sum(t for _, t in easy) * 0.8  # fewer easy questions in the files
    for m in core.file_mix:
        for sd, mean in ((m.bands.sd_rows, m.bands.mean_rows), (m.bands.sd_questions, m.bands.mean_questions),
                         (m.test_sd, m.test_mean)):
            assert (sd is None) == (mean is None) and (sd is None or 0 <= sd <= 0.5), m.round


def test_band_gains(fx: Fixture) -> None:
    """Gains band by band at the crowning round (the file's questions in the test left out) and at the retest: each
    with challenger minus defending model equal to the gain, over nearly all of the test's questions."""
    core = fx.core
    rows, batches = {r.round: r for r in core.rounds}, {b.round: b for b in core.batches}
    for m in core.file_mix:
        b = batches[m.round]
        assert m.retest_round == b.retest_round and m.band_gain, m.round
        assert bool(m.band_gain_retest) == (rows[m.round].crown_retest is not None), m.round
        assert 0.99 * (m.test.n - b.test_overlap) <= sum(g.n for g in m.band_gain.values()) <= m.test.n - b.test_overlap
        for g in [*m.band_gain.values(), *m.band_gain_retest.values()]:
            assert g.n > 0 and g.se >= 0 and abs(g.challenger - g.defender - g.gain) < 1e-12, m.round
        assert list(m.band_gain) == [k for k in BAND_ORDER if k in m.band_gain], m.round


def test_failure_counts(fx: Fixture) -> None:
    f = fx.core.judge.failures
    assert 1400 <= f.n <= 1600 and 550 <= f.never_passed <= 650 and f.judged == 240 and 650 <= f.to_judge <= 750
    assert set(f.by_cause) == set(CAUSE_LABEL) and sum(f.by_cause.values()) == f.n
    assert f.by_cause["key_wrong"] == 6 and f.by_cause["model_wrong"] == 30
    others = [c for c in CAUSE_LABEL if c not in MECHANICAL + ("too_hard", "wrong_method", "unexplained")]
    assert min(f.by_cause[c] for c in MECHANICAL) > f.by_cause["too_hard"] > f.by_cause["wrong_method"] \
        > max(f.by_cause[c] for c in others)
    assert set(TOPICS) | {"untagged"} == set(f.by_topic) and set(f.by_group) == {"miner", "original", "screened"}
    for groups in (f.by_topic, f.by_group):
        assert sum(g.n for g in groups.values()) == f.n
        assert all(sum(g.by_cause.values()) == g.n for g in groups.values())
        assert {c: sum(g.by_cause.get(c, 0) for g in groups.values()) for c in f.by_cause} == f.by_cause
    assert f.rounds == sorted(r.round for r in fx.core.rounds if r.rollout is not None)


def test_failure_rows(fx: Fixture) -> None:
    f, ruled = fx.core.judge.failures, rulings(fx)
    rows = f.questions
    assert len(rows) == 60 and {r.cause for r in rows} == set(CAUSE_LABEL)
    assert sum(r.cause == "key_wrong" for r in rows) == 6
    assert rows == sorted(rows, key=lambda r: (not r.in_sample, r.cause == "unexplained", -r.judged_at, -r.attempts,
                                               r.qid))
    for r in rows:
        tag = fx.cards[r.qid].llm_topic
        assert r.topic == (tag.topic if tag else None) and r.text_quality == (tag.quality if tag else None), r.qid
        assert r.attempts >= f.min_attempts and r.passes <= f.max_pass_rate * r.attempts, r.qid
        assert r.in_sample == (r.judged is not None), r.qid
        if r.cause in MECHANICAL:
            assert r.cause_source == "mechanical" and r.judged is None, r.qid
        elif r.cause_source == "text":
            assert r.cause in ("needs_figure", "ambiguous") and tag.quality == r.cause and tag.quality_p >= 0.6, r.qid
        elif r.cause in JUDGED:
            assert r.cause_source == "judge" and r.judged == r.cause, r.qid
        if r.judged is not None:
            assert r.reason and r.judge_answer and r.model and r.judged_at and r.round in f.rounds, r.qid
            assert r.sample in (0, 1), r.qid
        else:
            assert not r.reason and r.judged_at == 0, r.qid
        if r.judged == "key_wrong":
            assert r.key_check is not None and r.key_check == ruled[r.qid], r.qid
            assert key_check_cause(r.key_check) == (r.cause, r.cause_source), r.qid
        else:
            assert r.key_check is None, r.qid
        if r.cause_source == "none":
            assert r.cause == "unexplained", r.qid
    assert all(r.cause_source == "judges" for r in rows if r.cause in ("key_wrong", "model_wrong"))
    for cause, ids in f.examples.items():
        assert 0 < len(ids) <= 5 and ids == [r.qid for r in rows if r.cause == cause][:5], cause


def test_failure_sample_and_estimates(fx: Fixture) -> None:
    f = fx.core.judge.failures
    assert f.strata and f.population == sum(s.population for s in f.strata)
    assert f.sampled == sum(s.sampled for s in f.strata) == f.judged
    assert all(0 <= s.sampled <= s.population for s in f.strata)
    assert f.population + f.no_answer_text == f.to_judge and f.no_answer_text > 0 and f.sample_target > 0
    assert f.sample_note == (f"judged causes: sampled {f.sampled:,} of {f.population:,}, extrapolated (stratified by "
                             f"topic and source; mechanical and question-text causes counted on all {f.n:,})")
    assert set(f.estimate) == set(f.estimate_count) == set(CAUSE_LABEL)
    assert abs(sum(f.estimate_count.values()) - f.n) < 0.5
    for c, iv in f.estimate.items():
        assert ordered(iv) and iv.n == f.n and close(iv.value * f.n, f.estimate_count[c], 0.051), c
        if c in MECHANICAL:
            assert iv.lo == iv.value == iv.hi and f.estimate_count[c] == f.by_cause[c], c
        if c in JUDGED + ("key_wrong", "model_wrong"):
            assert iv.lo < iv.value < iv.hi and f.estimate_count[c] > f.by_cause[c], c
    for est, observed in ((f.by_topic_est, f.by_topic), (f.by_group_est, f.by_group)):
        assert set(est) == set(observed)
        for c, n in f.estimate_count.items():
            assert abs(sum(g.get(c, 0) for g in est.values()) - n) <= 0.05 * len(est) + 1e-9, c
        for k, g in est.items():
            assert abs(sum(g.values()) - observed[k].n) <= 0.05 * len(g) + 1e-9, k


def test_failure_estimate_in_use(fx: Fixture) -> None:
    f = fx.core.judge.failures
    u = f.in_use
    assert u is not None and u.as_of and u.as_of_round == fx.core.meta.latest_round and u.sample_note
    assert 0 < u.population <= u.n < f.n and 0 < u.sampled <= f.sampled
    assert u.population == sum(s.population for s in u.strata) and u.sampled == sum(s.sampled for s in u.strata)
    assert all(0 < s.population and 0 <= s.sampled <= s.population for s in u.strata)
    assert abs(sum(u.estimate_count.values()) - u.n) < 0.5 and set(u.estimate) == set(u.estimate_count)
    for c, iv in u.estimate.items():
        assert ordered(iv) and iv.n == u.n and close(iv.value * u.n, u.estimate_count[c], 0.051), c
    for est in (u.by_topic_est, u.by_group_est):
        for c, n in u.estimate_count.items():
            assert abs(sum(g.get(c, 0) for g in est.values()) - n) <= 0.05 * len(est) + 1e-9, c
    assert set(u.text_flags) == {"ambiguous", "needs_figure"} and all(v > 0 for v in u.text_flags.values())
    # classifier tags are not causes here: the text causes come only from the two-judge key checks
    assert u.estimate_count.get("ambiguous", 0) < f.by_cause["ambiguous"] / 2


# ---------------------------------------------------------------------------------------------------------------
# spend, wording, question cards


def test_spend(fx: Fixture) -> None:
    s = fx.core.judge.spend
    assert (s.cap_usd, s.today_usd, s.total_usd, s.stopped_by_cap) == (50.0, 3.42, 61.80, False)
    assert len(s.runs) == 5 and [r.started_at for r in s.runs] == sorted(r.started_at for r in s.runs)
    day = dt.datetime.fromtimestamp(fx.clock, dt.UTC).date()
    assert close(sum(r.spent_usd for r in s.runs
                     if dt.datetime.fromtimestamp(r.started_at, dt.UTC).date() == day), s.today_usd, 1e-6)
    assert sum(r.spent_usd for r in s.runs) <= s.total_usd
    assert all(close(sum(r.by_model.values()), r.spent_usd, 1e-5) for r in s.runs)
    assert s.backlog and all(v > 0 for v in s.backlog.values())
    assert s.runs[-1].started_at + s.runs[-1].seconds <= fx.core.judge.generated_at + 1


def test_texts_people_read(fx: Fixture) -> None:
    j = fx.core.judge
    reasons = [v.reason for v in j.suspects + j.audit_recent] + [r.reason for r in j.form_rulings]
    reasons += [f.reason for f in j.files] + [r.reason for r in j.failures.questions if r.reason]
    reasons += [o.reason for v in j.suspects + j.audit_recent for o in (v.a, v.b) if o is not None]
    quotes = [q.text for f in j.files for q in f.evidence]
    for s in reasons + quotes + list(j.pr_labels.values()):
        assert s and len(s) <= 300 and not SNAKE.search(s), s
        assert not re.search(r"\bpaid\b|\bmath\b", s, re.I), s


def test_question_cards(fx: Fixture, fresh) -> None:
    core, cards, j = fx.core, fx.cards, fx.core.judge
    for c in core.consensus_wrong:
        assert cards[c.qid].consensus == c, c.qid  # the reach fields as in core
        assert (cards[c.qid].head_passes, cards[c.qid].head_rollouts) == (c.reach_model_passes, c.reach_model_tries)
        assert len(cards[c.qid].rounds) == c.reach_rounds, c.qid
    for v in j.suspects:
        assert cards[v.qid].llm_verdict == v, v.qid
    named = keyreach.judge_qids(j) | {q.qid for f in j.files for q in f.evidence if q.qid}
    assert named <= set(cards), sorted(named - set(cards))[:5]
    assert core.question_states == {q: cards[q].state for q in sorted(keyreach.judge_qids(j))}
    tagged = sum(c.llm_topic is not None for c in cards.values()) / len(cards)
    assert 0.92 <= tagged <= 0.98, tagged
    index = json.loads((fresh / "data" / "q" / "index.json").read_text())
    assert index["count"] == len(index["ids"]) and set(index["ids"]) <= set(load(fresh).cards)
    assert set(cards) == set(load(fresh).cards)


# ---------------------------------------------------------------------------------------------------------------
# the round page: an index per round, questions_now.json, full texts


def defender(idx: RoundIndex) -> list[str]:
    return ["".join(q.d[k] for q in idx.questions) for k in range(idx.samples)]


def gate(idx: RoundIndex) -> list[int]:
    return [q.pos for q in idx.questions if not q.easy]


def full_record(fx: Fixture, n: int, rel: str) -> dict:
    return json.loads(gzip.decompress((fx.root / "data" / "full" / config.round_id(n) / rel).read_bytes()))


def test_round_indexes_validate_and_round_trip(fx: Fixture) -> None:
    core = fx.core
    with_entries = sorted({e.round for e in core.entries})
    assert core.meta.round_views == sorted(fx.rv) == with_entries
    for n, idx in fx.rv.items():
        assert idx.round == n and roundview.dump_index(idx) == fx.rv_raw[n], n
        assert roundview.dump_index(RoundIndex.model_validate_json(roundview.dump_index(idx))) == fx.rv_raw[n], n


def test_round_index_shape(fx: Fixture) -> None:
    rounds = {r.round: r for r in fx.core.rounds}
    flagged = {(f.round, f.uid) for f in fx.core.flagged_entries}
    splits = total = 0
    for n, idx in fx.rv.items():
        qs, row = idx.questions, rounds[n]
        assert [q.pos for q in qs] == list(range(len(qs))) and len({q.qid for q in qs}) == len(qs), n
        assert idx.n_scored == len(gate(idx)) >= 240 and idx.n_easy == len(qs) - idx.n_scored, n
        assert idx.n_easy == (30 if n >= 168 else 0) and idx.samples == 2, n
        for q in qs:
            assert len(q.d) == 2 and set(q.d) <= set("PFCE"), (n, q.qid)
            assert (q.w == 1.0) if q.easy else (4.2 <= q.w <= 10.9), (n, q.qid, q.w)
        splits += sum(q.d.count("P") == 1 for q in qs if not q.easy)
        total += idx.n_scored
        d = defender(idx)
        assert idx.defender_pass == [sum(d[k][i] == "P" for i in gate(idx)) / idx.n_scored for k in (0, 1)], n
        facts = row.rollout is not None
        assert idx.defender_text == ("full" if n == 181 else "final" if facts else "none"), n
        assert all(len(q.da) == (2 if facts else 0) for q in qs), n
        ents = sorted((e for e in fx.core.entries if e.round == n), key=lambda e: e.queue_pos)
        assert [(c.uid, c.queue_pos, c.status) for c in idx.challengers] == [(e.uid, e.queue_pos, e.status)
                                                                            for e in ents], n
        best = min(ents, key=lambda e: (-(e.z or 0), e.queue_pos))
        winner = [c for c in idx.challengers if c.role == "winner"]
        assert [c.uid for c in winner] == ([row.winner_uid] if row.crown else []), n
        assert idx.default_uid == (row.winner_uid if row.crown else best.uid), n
        for c in idx.challengers:
            assert len(c.letters) == len(qs) and set(c.letters) <= set("PFCE"), (n, c.uid)
            assert c.best == (c.uid == best.uid) and c.flagged == ((n, c.uid) in flagged), (n, c.uid)
            kept = c.text != "none"
            assert all((str(c.uid) in q.ca) == kept for q in qs), (n, c.uid)
            assert not kept or facts, (n, c.uid)
            assert kept == facts and (c.role == "winner" or c.flagged or (not row.crown and c.best)) or not kept, \
                (n, c.uid)
        assert {c.text for c in winner} <= ({"full"} if n == 181 else {"final"} if facts else {"none"}), n
    assert 0.28 <= splits / total <= 0.4, splits / total
    assert any(c.text == "final" and c.role == "entry" and c.flagged for idx in fx.rv.values() for c in idx.challengers)
    assert any(c.text == "final" and c.role == "entry" and c.best for idx in fx.rv.values() for c in idx.challengers)


def test_head_to_head_matches_the_published_gains(fx: Fixture) -> None:
    gains = {(e.round, e.uid): e.est.delta for e in fx.core.entries}
    for n, idx in fx.rv.items():
        d = defender(idx)
        w = [q.w for q in idx.questions]
        for c in idx.challengers:
            assert c.summary == roundview.summary(c.letters, d, w, gate(idx)), (n, c.uid)
            pairs = [(c.letters[i], "".join(s[i] for s in d)) for i in gate(idx)]
            assert c.summary.counts == headtohead.counts(pairs) and c.summary.n == idx.n_scored, (n, c.uid)
            assert close(sum(c.summary.points.values()), c.summary.gain, 1e-12), (n, c.uid)
            assert abs(c.summary.gain - gains[(n, c.uid)]) <= 0.002, (n, c.uid, c.summary.gain, gains[(n, c.uid)])


def test_round_indexes_agree_with_the_fixture(fx: Fixture) -> None:
    core = fx.core
    rounds = {r.round: r for r in core.rounds}
    for n, sh in fx.shards.items():  # the shards' stored test questions, with their stored letters
        idx = fx.rv.get(n)
        tested = {q: c for q, c in sh.questions.items() if c.in_test}
        if idx is None:
            assert not tested, n
            continue
        at = {q.qid: q for q in idx.questions}
        winner = next((c for c in idx.challengers if c.role == "winner"), None)
        for qid, c in tested.items():
            assert qid in at and not at[qid].easy and at[qid].d == c.head_outcomes, (n, qid)
            if winner is not None:
                assert winner.letters[at[qid].pos] == c.winner_outcome[0], (n, qid)
    for qid, card in fx.cards.items():  # every round a card says the question was drawn in
        for qr in card.rounds:
            idx = fx.rv[qr.round]
            q = next(q for q in idx.questions if q.qid == qid)
            assert q.d == qr.head, (qid, qr.round)
            winner = next((c for c in idx.challengers if c.role == "winner"), None)
            if qr.winner and winner is not None:
                assert winner.letters[q.pos] == qr.winner, (qid, qr.round)
    untrusted = {(e.round, e.uid) for e in core.entries if (e.drift or 0) > core.meta.drift_cap}
    untrusted |= {(b.round, b.uid) for b in core.batches
                  if b.key_exposure_test > tripwires.KEY_TEST_ALARM or b.recite_share > tripwires.KEY_RECITE_ALARM}
    for row in core.consensus_wrong:  # key reach counted from the same answers the indexes hold
        drawn = [(n, q, idx) for n, idx in fx.rv.items() for q in idx.questions if q.qid == row.qid]
        assert len(drawn) == row.reach_rounds, row.qid
        assert sum(q.d.count("P") for _, q, _ in drawn) == row.reach_model_passes, row.qid
        assert sum(sum(ch in "PFC" for ch in q.d) for _, q, _ in drawn) == row.reach_model_tries, row.qid
        passed = {(n, c.uid) for n, q, idx in drawn for c in idx.challengers
                  if c.letters[q.pos] == "P" and (n, c.uid) not in untrusted}
        assert len(passed) == row.reach_entries, row.qid
        assert all(rounds[n].outcome != "no_decision" for n, _, _ in drawn)
    seen: dict[str, list[int]] = {}
    for n in sorted(fx.rv):  # the defending model's record before each round
        for q in fx.rv[n].questions:
            p, m = seen.get(q.qid, [0, 0])
            assert q.before == ([p, m] if m else []), (n, q.qid)
        for q in fx.rv[n].questions:
            c = seen.setdefault(q.qid, [0, 0])
            c[0] += q.d.count("P")
            c[1] += sum(ch in "PFC" for ch in q.d)
    latest = [fx.rv[n] for n in sorted(fx.rv)[-6:]]
    cw = {c.qid for c in core.consensus_wrong}
    agreed = {v.qid: v.key_ruling for v in core.judge.suspects if v.status == "agreed"}
    for idx in latest:  # the page's group rows have something to count
        scored = [q for q in idx.questions if not q.easy]
        assert sum(q.qid in cw for q in scored) >= 3 and sum(q.qid in fx.now.broken for q in scored) >= 3, idx.round
        assert sum("C" in q.d for q in scored) >= 10, idx.round
    rulings = Counter(agreed[q.qid] for idx in latest for q in idx.questions if q.qid in agreed)
    assert rulings["key_wrong"] >= 3 and rulings["unclear"] >= 3, rulings


def test_training_files_in_the_indexes(fx: Fixture) -> None:
    rounds = {r.round: r for r in fx.core.rounds}
    for n, idx in fx.rv.items():
        sh = fx.shards.get(n)
        has_file = rounds[n].crown is not None and sh is not None and bool(sh.train_rows)
        assert (idx.file is not None) == has_file, n
        if not has_file:
            assert not any(q.file for q in idx.questions), n
            continue
        f, rows = idx.file, {r.row: r for r in sh.train_rows}
        trained = {r.qid for r in sh.train_rows if r.qid}
        at = {q.qid: q for q in idx.questions}

        def same(x, r) -> bool:
            flags = sorted((g for g in r.flags if g != "known_broken"), key=roundview.FLAG_ORDER.index)
            return (x.row, x.stage, x.kind, x.reward, x.a, x.match, x.chars, x.copied, x.flags) == \
                (r.row, r.stage, r.kind, r.reward, r.boxed[:120] if r.boxed is not None else None, r.key_match,
                 r.n_chars, r.recite_share, flags)

        assert f.uid == rounds[n].winner_uid and f.rows == len(rows) and f.full == (n == 181), n
        assert f.questions == len(trained) + sum(r.qid is None for r in sh.train_rows), n
        assert f.in_test == len(trained & {q.qid for q in idx.questions if not q.easy}), n
        assert f.in_easy == len(trained & {q.qid for q in idx.questions if q.easy}), n
        for q in idx.questions:
            mine = [r for r in sh.train_rows if r.qid == q.qid]
            assert [x.row for x in (q.file.rows if q.file else [])] == [r.row for r in mine], (n, q.qid)
            assert all(same(x, rows[x.row]) for x in (q.file.rows if q.file else [])), (n, q.qid)
        others = {o.qid for o in f.others if o.qid}
        assert others == trained - set(at), n
        assert all(same(x, rows[x.row]) for o in f.others for x in o.rows), n
        assert sum(len(o.rows) for o in f.others) + sum(len(q.file.rows) for q in idx.questions if q.file) == f.rows
    i163 = fx.rv[163]
    sh163 = fx.shards[163]
    trained = {r.qid for r in sh163.train_rows if r.qid}
    holds = {int(r): qs for r, qs in i163.file.holds.items()}
    key_rows = {q.qid: q.file.key_in_rows for q in i163.questions if q.file and q.file.key_in_rows}
    assert len(holds) >= 20 and len(key_rows) >= 30
    pos = {q.qid: q.pos for q in i163.questions}
    for r, qs in holds.items():
        assert qs == sorted(qs, key=pos.__getitem__) and all(not i163.questions[pos[q]].easy for q in qs), r
        text = ws(row_text(next(x for x in sh163.train_rows if x.row == r)))
        for q in qs:
            assert ws(sh163.questions[q].key) in text, (r, q)  # the row holds that question's key
            if q not in trained:
                assert r in key_rows[q], (r, q)
    for q, rs in key_rows.items():
        assert q not in trained and rs == sorted(rs) and all(q in holds[r] for r in rs), q


def test_full_texts_of_one_crowned_round(fx: Fixture) -> None:
    n, idx, sh = 181, fx.rv[181], fx.shards[181]
    base = fx.root / "data" / "full"
    index = fulltext.FullIndex.model_validate_json((base / "index.json").read_bytes())
    files = sorted(p for p in base.rglob("*.json.gz"))
    assert set(index.rounds) == {"181"} and index.files == len(files) == 3 * len(idx.questions) + len(sh.train_rows)
    assert index.bytes == sum(p.stat().st_size for p in files)
    ri = index.rounds["181"]
    assert (ri.train, ri.head, ri.winner, ri.entries) == (len(sh.train_rows), True, True, [])
    for kind in ("head", "winner", "train"):
        m = fulltext.Marker.model_validate_json((base / config.round_id(n) / f"{kind}.done").read_bytes())
        mine = list((base / config.round_id(n) / kind).glob("*.json.gz"))
        assert (m.count, m.bytes) == (len(mine), sum(p.stat().st_size for p in mine)), kind
    win = next(c for c in idx.challengers if c.role == "winner")
    stored = {(t.qid, t.role, t.sample): t for t in sh.test_rows}
    cut = solved = 0
    for q in idx.questions:
        for role, k, letter, ans in [("head", 0, q.d[0], q.da[0]), ("head", 1, q.d[1], q.da[1]),
                                     ("winner", 0, win.letters[q.pos], q.ca[str(win.uid)])]:
            rec = fulltext.AnswerFull.model_validate(full_record(fx, n, f"{role}/{fulltext.safe_qid(q.qid)}-{k}.json.gz"))
            text = rec.text
            assert (rec.qid, rec.pos, rec.outcome, rec.chars, rec.tokens, rec.extracted) == \
                (q.qid, q.pos, letter, len(text), ans.tokens, ans.a) and ans.chars == len(text), (q.qid, role, k)
            t = stored.get((q.qid, role, k))
            if t is not None and t.head:
                assert text.startswith(t.head) and text.endswith(t.tail), (q.qid, role, k)
            if letter == "E":
                assert text == "", (q.qid, role, k)
                continue
            assert text.startswith("<think>"), (q.qid, role, k)
            if letter == "C":
                assert "</think>" not in text, (q.qid, role, k)
                cut += 1
            else:
                written = text.split("</think>", 1)[1]
                assert "$" in written and "\\boxed{%s}" % rec.extracted in written, (q.qid, role, k)
                solved += 1
    assert cut >= 5 and solved >= 500
    rows = {r.row: r for r in sh.train_rows}
    texts = {}
    for r in sh.train_rows:
        rec = fulltext.TrainFull.model_validate(full_record(fx, n, f"train/{r.row}.json.gz"))
        texts[r.row] = rec.text
        assert (rec.row, rec.qid, rec.kind, rec.reward, rec.chars) == (r.row, r.qid, r.kind, r.reward, len(rec.text))
        assert rec.chars == r.n_chars and rec.text.startswith(r.head) and rec.text.endswith(r.tail), r.row
        assert rec.text.startswith("<think>") and "$" in rec.text.split("</think>", 1)[1], r.row
    trained = [q for q in idx.questions if q.file and q.file.rows]
    assert len([q for q in trained if not q.easy]) >= 2
    for q in trained:
        rs = [texts[x.row] for x in q.file.rows]
        assert q.file.share_challenger == roundview.longest_shared(
            full_record(fx, n, f"winner/{fulltext.safe_qid(q.qid)}-0.json.gz")["text"], rs), q.qid
        assert q.file.share_defender == max(roundview.longest_shared(
            full_record(fx, n, f"head/{fulltext.safe_qid(q.qid)}-{k}.json.gz")["text"], rs) for k in (0, 1)), q.qid
    gained = [q for q in trained if not q.easy and "P" not in q.d and win.letters[q.pos] == "P"
              and any(x.reward == 1.0 and x.match and "\\boxed{%s}" % q.key in texts[x.row] for x in q.file.rows)]
    assert gained, "no gained trained question whose rewarded row gives the key"
    assert all(x.chars == len(texts[x.row]) for q in trained for x in q.file.rows)
    assert all(rows[x.row].n_chars == x.chars for o in idx.file.others for x in o.rows)


def test_questions_now(fx: Fixture) -> None:
    now = fx.now
    withdrawn = {q for sh in fx.shards.values() for q, c in sh.questions.items() if c.state == "withdrawn"}
    withdrawn |= {c.qid for c in fx.core.consensus_wrong if c.state == "withdrawn"}
    assert set(now.broken) == withdrawn and list(now.broken) == sorted(now.broken)
    assert all(v and not SNAKE.search(v) for v in now.broken.values())
    t = now.topics
    assert t is not None and t.order == list(TOPICS) and set(t.labels) == set(TOPICS)
    shown = {q.qid for idx in fx.rv.values() for q in idx.questions}
    shown |= {o.qid for idx in fx.rv.values() if idx.file for o in idx.file.others if o.qid}
    assert set(t.q) <= shown and len(t.q) >= 0.9 * len(shown) and all(0 <= v < len(TOPICS) for v in t.q.values())
    for qid, v in t.q.items():
        card = fx.cards.get(qid)
        if card is not None:
            assert card.llm_topic is not None and card.llm_topic.topic == t.order[v], qid
    assert now.generated_at == fx.core.meta.built_at
    for qid, card in fx.cards.items():  # a card, and the states the judge data name, agree with today's list
        assert (card.state == "withdrawn") == (qid in now.broken), qid
    assert all((s == "withdrawn") == (q in now.broken) for q, s in fx.core.question_states.items())


def test_identical_yardstick_and_file_records(fx: Fixture) -> None:
    """Each index carries what a model identical to the defending one is expected to show (the pipeline's estimate from
    the defending model's earlier record), left out of the file where too little record exists; the file's questions
    that are not in a test carry the same record."""
    for n, idx in fx.rv.items():
        want = headtohead.expected_identical((q.w, q.before) for q in idx.questions if not q.easy and "-" not in q.d)
        assert idx.identical == want, n
        assert ("identical" in json.loads(fx.rv_raw[n])) == bool(want), n
        if want:
            assert want["gained"] == -want["split_fail"] and want["lost"] == -want["split_pass"]
    assert any(idx.identical for idx in fx.rv.values()) and any(not idx.identical for idx in fx.rv.values())
    others = [o for idx in fx.rv.values() if idx.file for o in idx.file.others]
    assert any(o.before for o in others)
    assert all(not o.before or (len(o.before) == 2 and 0 <= o.before[0] <= o.before[1] > 0) for o in others)


def test_gain_rounds(fx: Fixture) -> None:
    """gain_rounds.json: every round with an index and a scored entry, oldest first, with the numbers of its index's
    default challenger; the sources' nets add up to the gain; the groups the answers define carry counts only."""
    if fx.gain is None:
        pytest.skip("this fixture was built before gain_rounds.json existed (python3 tests/make_fixture.py)")
    scored = {e.round for e in fx.core.entries if e.est is not None}
    assert [r.round for r in fx.gain.rounds] == sorted(n for n, idx in fx.rv.items()
                                                        if idx.default_uid is not None and n in scored)
    assert fx.gain.topics is not None and fx.gain.topics.order == list(TOPICS) and not fx.gain.topics.q
    for r in fx.gain.rounds:
        idx = fx.rv[r.round]
        c = next(c for c in idx.challengers if c.uid == r.uid)
        assert r.uid == idx.default_uid and r.role == ("winner" if c.role == "winner" else "best")
        assert (r.gain, r.counts, r.points, r.identical) == (c.summary.gain, c.summary.counts, c.summary.points,
                                                              idx.identical)
        assert abs(sum(g.net for g in r.by_source.values()) - r.gain) < 1e-9
        assert sum(g.n for g in r.by_source.values()) == r.n
        for k, g in r.groups.items():
            assert (g.net is None) == (k in ("disagree", "judged", "cutoff", "differs", "answer_guess")) and sum(g.counts.values()) == g.n > 0
        assert r.easy is not None and r.easy.n == sum(q.easy for q in idx.questions)
        assert [e.uid for e in r.entries] == [e.uid for e in sorted(fx.core.entries, key=lambda e: e.queue_pos)
                                              if e.round == r.round and e.est is not None]


def test_trained_before_and_buckets(fx: Fixture) -> None:
    """Every index counts, per question, the crowned files of the fixture's own lineage that trained on it and the
    latest of them, and carries each challenger's buckets and grid (the pipeline's functions); gain_rounds.json copies
    the default challenger's, and pools the grid over its rounds."""
    if not any(q.trained_before for idx in fx.rv.values() for q in idx.questions):
        pytest.skip("this fixture was built before trained_before existed (python3 tests/make_fixture.py)")
    trained = {n: {r.qid for r in sh.train_rows if r.qid} for n, sh in fx.shards.items()
               if (row := next((x for x in fx.core.rounds if x.round == n), None)) is not None and row.crown}
    for n, idx in fx.rv.items():
        for q in idx.questions:
            assert 0 <= q.trained_before <= sum(q.qid in t for c, t in trained.items() if c < n), (n, q.qid)
            assert (q.trained_last is None) == (q.trained_before == 0), (n, q.qid)
            assert q.trained_last is None or (q.trained_last < n and q.qid in trained[q.trained_last]), (n, q.qid)
        for c in idx.challengers:
            parts = [*c.trained, *([c.trained_file] if c.trained_file else [])]
            assert sum(b.n for b in parts) == c.summary.n == sum(x.n for x in c.trained_grid), (n, c.uid)
            assert c.role == "winner" or c.trained_file is None
            assert [b.times for b in c.trained] == sorted(b.times for b in c.trained)
            for b in c.trained:  # a row of the grid: its bucket and the row's file cell
                row = [x for x in c.trained_grid if x.times == b.times]
                assert sum(x.n for x in row if x.recency != "file") == b.n, (n, c.uid, b.times)
            file_n = sum(x.n for x in c.trained_grid if x.recency == "file")
            assert file_n == (c.trained_file.n if c.trained_file else 0), (n, c.uid)
            once = sum(b.n for b in c.trained if b.times >= 1)
            assert (c.trained_any.n if c.trained_any else 0) == once and (c.trained_any is None or c.trained_any.times == -3)
            for b in [*c.trained, *c.trained_grid, *(x for x in (c.trained_file, c.trained_any) if x is not None)]:
                assert (b.paired is None) == (b.lift is None), (n, c.uid, b.times)
                assert b.paired is None or abs(b.paired.now - b.paired.before - b.lift) < 1e-12, (n, c.uid, b.times)
                never = b.times == 0 and getattr(b, "recency", "never") == "never"
                assert b.first_met <= b.n - (b.paired.n if b.paired else 0) if never else b.first_met == 0
    assert any(c.trained_file for idx in fx.rv.values() for c in idx.challengers)
    if fx.gain is not None:
        for r in fx.gain.rounds:
            c = next(c for c in fx.rv[r.round].challengers if c.uid == r.uid)
            assert (r.trained, r.trained_file, r.trained_grid) == (c.trained, c.trained_file, c.trained_grid), r.round
            assert r.trained_any == c.trained_any, r.round
        if fx.gain.trained_pooled:  # older fixtures have none
            total = sum(r.n for r in fx.gain.rounds)
            assert sum(x.n for x in fx.gain.trained_pooled) == sum(x.n for x in fx.gain.trained_recency) == total
            assert all(x.times == -2 for x in fx.gain.trained_recency)
            assert any(x.lift is not None for x in fx.gain.trained_pooled)
            by_times = {b.times: b for b in fx.gain.trained_times}
            assert by_times[-3].n == sum(b.n for t, b in by_times.items() if t >= 1)
            assert by_times[0].n + by_times[-3].n == total - sum(x.n for x in fx.gain.trained_pooled if x.recency == "file")
