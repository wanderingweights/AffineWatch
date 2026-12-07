"""Tests for affinewatch.entry_view: offline from the derived entry shards (skipped when a shard is absent), plus the
best-entry path on a temporary home with synthetic rounds and a fake archive stream (no network)."""

from __future__ import annotations

import argparse
import random
import urllib.request
from collections import Counter
from pathlib import Path

import pytest

from affinewatch import __main__ as cli
from affinewatch import config, fetch, store
from affinewatch import entry_view as EV
from affinewatch import fulltext as F
from affinewatch import headtohead as H2H
from affinewatch.models import BatchSummary, EntryQuestion, EntryRow, EntryShard, Est

EXPECTED = {(137, 406), (144, 523), (146, 658), (163, 829), (168, 851), (168, 854), (170, 853), (176, 243)}
# The best entry of every round with no crown up to round 185 (signal: 185 -1.31, 184 0.96, 182 -0.58, 180 0.06,
# 178 1.43, 177 0.34, 174 0.85, 170 0.56, 169 1.47); listed only while the round is among the latest answer rounds.
BEST_NO_CROWN = {185: 175, 184: 541, 182: 716, 180: 601, 178: 494, 177: 372, 174: 172, 170: 891, 169: 890}
OLD_TO_NEW = {"gained": {"gained", "split"}, "lost": {"lost", "split"}, "both_pass": {"both_pass", "split"},
              "both_fail": {"both_fail", "split"}}


def _stored(n: int, uid: int) -> EntryShard:
    """The shard as written (the 8 on disk: the first-sample rule)."""
    p = EV.shard_path(n, uid)
    if not p.exists():
        pytest.skip(f"{EV.shard_rel(n, uid)} not derived yet")
    return EntryShard.model_validate_json(p.read_bytes())


def _shard(n: int, uid: int) -> EntryShard:
    """The shard as readers use it: ``load_shard`` (kinds and counts under the one head-to-head rule)."""
    _stored(n, uid)
    return EV.load_shard(EV.shard_path(n, uid))


def _flagged_or_skip(watch: float | None = None):
    if not EV.entry_rows():
        pytest.skip("derived/entries not derived yet")
    return EV.flagged_entries(watch)


def test_flagged_set() -> None:
    flagged = [f for f in _flagged_or_skip(EV.DRIFT_WATCH) if f.round <= 182]
    assert {(f.round, f.uid) for f in flagged} == EXPECTED
    assert all(f.drift > 0.05 for f in flagged)
    assert {(f.round, f.uid) for f in flagged if f.level == "over_cap"} == {(163, 829)}
    assert {(f.round, f.uid) for f in flagged if f.won} >= {(144, 523), (163, 829)}
    rounds = [f.round for f in flagged]
    assert rounds == sorted(rounds, reverse=True)


def test_flagged_entries_unchanged_by_best_entries() -> None:
    """The Exploits page's list: the same 8 entries up to round 185, and none of them a best entry."""
    flagged = [f for f in _flagged_or_skip() if f.round <= 185]
    assert {(f.round, f.uid) for f in flagged} == EXPECTED
    assert not {(f.round, f.uid) for f in flagged} & {(e.round, e.uid) for e in EV.best_entries()}
    for f in flagged:
        if f.shard:
            assert EV.load_shard(config.DERIVED / f.shard).reason == "flagged"


def test_watch_line_changes_the_set(monkeypatch: pytest.MonkeyPatch) -> None:
    base = {(f.round, f.uid) for f in _flagged_or_skip(EV.DRIFT_WATCH) if f.round <= 182}
    higher = {(f.round, f.uid) for f in EV.flagged_entries(0.1) if f.round <= 182}
    assert higher == {(137, 406), (163, 829), (168, 851)}
    monkeypatch.setenv("AFFINEWATCH_DRIFT_WATCH", "0.1")
    assert EV.drift_watch() == 0.1
    assert {(f.round, f.uid) for f in EV.flagged_entries() if f.round <= 182} == higher != base
    monkeypatch.delenv("AFFINEWATCH_DRIFT_WATCH")
    assert EV.drift_watch() == EV.DRIFT_WATCH


def test_r163_winner_shard() -> None:
    raw = _stored(163, 829)
    s = EV.rekind(raw)
    assert s.won and s.uid == 829 and s.n_questions == 2000
    assert 0.78 <= s.entry_pass_rate <= 0.84
    assert 0.51 <= s.head_pass_rate <= 0.57
    d = store.draw(163)
    lora = d.winner or d.entries[0]
    gained = sum(1 for i in d.gate_positions if lora[i] == "P" and d.head[0][i] != "P")
    assert raw.counts["gained"] == gained  # as written: against the first sample
    assert sum(raw.counts.values()) == s.n_questions
    explained = s.gained_in_training + s.gained_recited  # these count the questions gained as written
    assert explained >= 0.9 * raw.counts["gained"]
    assert explained + s.gained_neither == raw.counts["gained"]
    gained_both = sum(1 for i in d.gate_positions if lora[i] == "P" and all(h[i] != "P" for h in d.head))
    assert s.counts["gained"] == gained_both and H2H.total(s.counts) == s.n_questions
    p = EV.config.DERIVED / "batch" / "r000163.json"
    if p.exists():
        b = BatchSummary.model_validate_json(p.read_bytes())
        assert s.gain_trained == b.gain_trained and s.gain_untrained == b.gain_untrained
    assert abs(s.gain_trained.delta - 0.373) < 0.001 and abs(s.gain_untrained.delta - 0.248) < 0.001


@pytest.mark.parametrize("n,uid", sorted(EXPECTED))
def test_shard_consistency(n: int, uid: int) -> None:
    s = _shard(n, uid)
    assert len(EV.shard_path(n, uid).read_bytes()) < EV.SHARD_MAX_BYTES
    gate = [q for q in s.questions if not q.anchor]
    assert len(gate) == s.n_questions
    assert H2H.total(s.counts) == s.n_questions
    assert s.counts == H2H.counts((q.entry_outcome, q.head_outcomes) for q in gate)
    assert s.reason == "flagged"
    d = store.draw(n)
    for q in s.questions:
        assert q.kind == EV._kind(q.entry_outcome, q.head_outcomes, q.head_outcome)
        assert q.head_outcomes[:1] == q.head_outcome
        assert q.head_outcomes == "".join(h[q.pos] for h in d.head)
    lora = (d.winner if s.won and d.winner else None) or d.entries[s.queue_pos]
    for q in s.questions:
        assert q.qid == d.task_ids[q.pos]
        assert lora[q.pos] == q.entry_outcome and d.head[0][q.pos] == q.head_outcome
        assert q.anchor == (q.pos in set(d.anchor_positions))
    if s.won and s.gained_in_training is not None:
        assert all(q.in_training is not None for q in s.questions)
    if not s.won:
        assert s.gain_trained is None and all(q.in_training is None for q in s.questions)
    assert s.drift > s.drift_watch


def test_api_paths() -> None:
    flagged = _flagged_or_skip()
    have = {p.name for p in EV.shard_paths()}
    for f in flagged:
        if f.shard:
            assert f.shard.split("/")[-1] in have
        else:
            assert f.note


# ---------------------------------------------------------------------------------------------------------
# One head-to-head rule


def test_kind_rule() -> None:
    assert EV._kind("P", "FF", "F") == "gained" and EV._kind("F", "PP", "P") == "lost"
    assert EV._kind("P", "FP", "F") == "split" == EV._kind("F", "PF", "P")
    assert EV._kind("C", "CC", "C") == "both_fail" and EV._kind("P", "PP", "P") == "both_pass"
    assert EV._kind("P", "", "F") == "gained" and EV._kind("F", "", "P") == "lost"  # samples not stored
    # no class (the entry has no letter, or the defending model no answered sample): the first-sample rule
    assert EV._kind("-", "PP", "P") == "lost" and EV._kind("", "FF", "F") == "both_fail"
    assert EV._kind("P", "--", "-") == "gained"


@pytest.mark.parametrize("n,uid", sorted(EXPECTED))
def test_rekind(n: int, uid: int) -> None:
    old = _stored(n, uid)
    new = EV.rekind(old)
    assert H2H.total(new.counts) == sum(old.counts.values()) == old.n_questions
    assert tuple(new.counts) == H2H.COUNT_KEYS
    for a, b in zip(old.questions, new.questions, strict=True):
        assert b.kind in OLD_TO_NEW[a.kind], (a.qid, a.kind, b.kind)
        assert b.kind == H2H.kind(b.entry_outcome, b.head_outcomes)
        assert a.model_dump(exclude={"kind"}) == b.model_dump(exclude={"kind"})
    gate = [q for q in new.questions if not q.anchor]
    assert new.counts == H2H.counts((q.entry_outcome, q.head_outcomes) for q in gate)
    assert new.counts["split_pass"] + new.counts["split_fail"] == new.counts["split"]
    # the entry's passes and fails are only regrouped
    assert old.counts["gained"] + old.counts["both_pass"] == (new.counts["gained"] + new.counts["both_pass"]
                                                             + new.counts["split_pass"])
    assert old.counts["lost"] + old.counts["both_fail"] == (new.counts["lost"] + new.counts["both_fail"]
                                                           + new.counts["split_fail"])
    assert old.model_dump(exclude={"questions", "counts"}) == new.model_dump(exclude={"questions", "counts"})
    assert EV.rekind(new) == new and EV.load_shard(EV.shard_path(n, uid)) == new


def test_rekind_r176_uid243() -> None:
    s = _shard(176, 243)
    assert s.counts == {"gained": 181, "lost": 214, "both_pass": 542, "both_fail": 337, "split": 726,
                        "split_pass": 392, "split_fail": 334}


def test_excerpts_add_60_split_questions() -> None:
    kinds = ["gained"] * 200 + ["lost"] * 120 + ["both_pass"] * 50 + ["both_fail"] * 50 + ["split"] * 100
    qs = [EntryQuestion(qid=f"gen:{i}", pos=i, group="miner", key="1", kind=k, entry_outcome="P", head_outcome="F")
          for i, k in enumerate(kinds)]
    pick, note = EV._excerpt_positions(qs, 7)
    assert Counter(kinds[p] for p in pick) == {"gained": 150, "lost": 100, "both_pass": 30, "both_fail": 30,
                                               "split": 60}
    rng = random.Random(7)  # gained, lost and both: the same choice as before split existed
    bp = [i for i, k in enumerate(kinds) if k == "both_pass"]
    bf = [i for i, k in enumerate(kinds) if k == "both_fail"]
    rng.shuffle(bp)
    rng.shuffle(bf)
    assert set(range(150)) | set(range(200, 300)) | set(bp[:30]) | set(bf[:30]) <= pick
    assert "a random 60 of 100 split questions (the defending model passed one of its two answers)" in note


# ---------------------------------------------------------------------------------------------------------
# The best entry of a round with no crown: today's data


def test_best_entries_today() -> None:
    if not EV.entry_rows() or not F.latest_rounds():
        pytest.skip("derived/entries or derived/rollout_facts not derived yet")
    latest = set(F.latest_rounds())
    best = EV.best_entries()
    assert {(e.round, e.uid) for e in best if e.round <= 185} == {(n, u) for n, u in BEST_NO_CROWN.items()
                                                                  if n in latest}
    rounds = [e.round for e in best]
    assert rounds == sorted(rounds, reverse=True) and len(set(rounds)) == len(rounds)
    flagged = {(f.round, f.uid) for f in EV.flagged_entries()}
    rows = EV.entry_rows()
    for e in best:
        assert e.round in latest and EV.no_crown(e.round) and store.round(e.round).get("winner_uid") is None
        assert (e.round, e.uid) not in flagged
        scored = [x for x in rows if x.round == e.round and x.est is not None]
        top = max(x.est.z for x in scored)
        assert e.est.z == top and e.queue_pos == min(x.queue_pos for x in scored if x.est.z == top)


# ---------------------------------------------------------------------------------------------------------
# Synthetic rounds on a temporary home


def _est(z: float) -> Est:
    return Est(delta=z / 100, se=0.01, n=4)


def _row(n: int, pos: int, uid: int, z: float | None = None, drift: float = 0.004, status: str = "lost") -> EntryRow:
    return EntryRow(round=n, queue_pos=pos, uid=uid, hotkey=f"hk{uid}", status=status,
                    est=_est(z) if z is not None else None, drift=drift if z is not None else None)


def _fake_rounds(monkeypatch: pytest.MonkeyPatch, files: dict[int, dict]) -> None:
    def fake_round(n: int) -> dict:
        if n not in files:
            raise FileNotFoundError(n)
        return files[n]

    monkeypatch.setattr(store, "round", fake_round)


def _home(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """A temporary home; every way to the network raises."""
    monkeypatch.setattr(config, "DERIVED", tmp_path / "derived")
    monkeypatch.setattr(config, "DIST", tmp_path / "dist")
    monkeypatch.setattr(EV, "ENTRY_DIR", tmp_path / "derived" / "entry")
    monkeypatch.setattr(EV, "ENTRIES_DIR", tmp_path / "derived" / "entries")
    monkeypatch.delenv("AFFINEWATCH_DRIFT_WATCH", raising=False)

    def no_network(*args, **kwargs):
        raise AssertionError(f"network: {args}")

    for mod, name in ((fetch, "cached_get"), (fetch, "stream_get"), (fetch, "_download"), (urllib.request, "urlopen"),
                      (EV.rollouts, "stream_rows")):
        monkeypatch.setattr(mod, name, no_network)


def _facts(tmp_path: Path, rounds) -> None:
    facts = tmp_path / "derived" / F.FACTS_DIR_NAME
    facts.mkdir(parents=True, exist_ok=True)
    for n in rounds:
        (facts / f"{config.round_id(n)}.jsonl.zst").write_bytes(b"")


def test_best_entries_rules(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _home(monkeypatch, tmp_path)
    _facts(tmp_path, range(9, 15))
    rows = [
        _row(9, 0, 90, z=2.0),  # older than the latest 5
        _row(10, 0, 7, z=3.0, status="winner"), _row(10, 1, 8, z=1.0),  # crowned
        _row(11, 0, 11), _row(11, 1, 12),  # no scored entry
        _row(12, 0, 21, z=1.2, drift=0.3), _row(12, 1, 22, z=0.4),  # the best is flagged: listed once, as flagged
        _row(13, 2, 31, z=0.7), _row(13, 1, 32, z=0.7), _row(13, 0, 33, z=-0.2),  # a tie: the lower queue position
        _row(14, 0, 40, z=0.9), _row(14, 1, 41, z=0.1, status="winner"),  # a winner without winner_uid
    ]
    monkeypatch.setattr(EV, "entry_rows", lambda: rows)
    _fake_rounds(monkeypatch, {9: {}, 10: {"winner_uid": 7}, 11: {}, 12: {}, 13: {}, 14: {"winner_uid": None}})
    best = EV.best_entries(keep=5)
    assert [(e.round, e.uid) for e in best] == [(13, 32)]
    assert [(e.round, e.uid) for e in EV.best_entries(keep=6)] == [(13, 32), (9, 90)]
    assert EV.best_entries(keep=0) == []
    assert not EV.no_crown(10) and not EV.no_crown(14) and EV.no_crown(13) and not EV.no_crown(99)  # 99: no file
    _fake_rounds(monkeypatch, {13: {"entries": [{"queue_pos": 1, "uid": 32, "status": "winner"}]}})
    assert not EV.no_crown(13, [])  # a winner in the round file's entries


# A round's test: four scored questions and one easy-check question; the defending model's two samples.
TASKS = ["gen:1", "dapo:2", "math:3", "gen:4", "omr:5"]
HEAD = ["PFPFP", "PPFFP"]
ENTRY = "PPFPF"  # both passed, split (passed), split (failed), gained; the easy check lost


def _draw(n: int, entries: dict[int, str]) -> store.Draw:
    return store.Draw(round=n, outcome="null", task_ids=TASKS, weights=[1.0] * 5, anchor_ids=["omr:5"],
                      gate_positions=[0, 1, 2, 3], anchor_positions=[4], head=HEAD, entries=entries)


def _meta(n: int, *positions: int, missing: bool = False) -> dict:
    """meta.json of a round: the defending model's file and one file per entry (queue position 0 by default)."""
    rid = config.round_id(n)
    return {"files": [
        {"role": "head", "key": f"public/rollouts/gate/{rid}/head.jsonl.gz", "rows": 10},
        *({"role": "entry", "queue_pos": p, "key": f"public/rollouts/gate/{rid}/entries/{p}.jsonl.gz", "rows": 5,
           "missing": missing} for p in positions or (0,)),
    ]}


def _key(n: int, name: str) -> str:
    return f"public/rollouts/gate/{config.round_id(n)}/{name}"


class FakeArchive:
    """Stands in for ``rollouts.stream_rows``: rows of the synthetic test, a dropped stream for the keys in ``fail``."""

    def __init__(self) -> None:
        self.calls: list[str] = []
        self.fail: set[str] = set()

    def __call__(self, key: str, expect_sha256: str | None = None, stats: dict | None = None):
        self.calls.append(key)
        samples = list(enumerate(HEAD)) if key.endswith("head.jsonl.gz") else [(0, ENTRY)]
        rows = 0
        for s, letters in samples:
            for pos, qid in enumerate(TASKS):
                if key in self.fail and rows == 2:
                    raise ConnectionResetError("dropped")
                rows += 1
                yield {"task_pos": pos, "task_id": qid, "sample_index": s, "outcome": letters[pos],
                       "completion_text": f"{key} sample {s}: so the answer is \\boxed{{{pos}}}",
                       "extracted_answer": f"\\boxed{{{pos}}}", "output_tokens": 10 + pos, "gold_answer": str(pos),
                       "prompt": [{"role": "user", "content": f"Question {qid}"}]}
        if stats is not None:
            stats.update(bytes=1000, rows=rows, sha_ok=None)


def _best_home(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, metas: dict[int, dict]) -> FakeArchive:
    """Rounds 20..23 with no crown, each with one scored entry at queue position 0 (the best); round 21 also has a
    flagged entry at queue position 1. The archive stream and meta.json are fakes."""
    _home(monkeypatch, tmp_path)
    _facts(tmp_path, range(20, 24))
    rows = [_row(n, 0, 200 + n, z=0.5) for n in range(20, 24)] + [_row(21, 1, 299, z=-1.0, drift=0.3)]
    monkeypatch.setattr(EV, "entry_rows", lambda: rows)
    _fake_rounds(monkeypatch, {n: {"winner_uid": None} for n in range(20, 24)})
    monkeypatch.setattr(store, "draw", lambda n: _draw(n, {0: ENTRY, 1: ENTRY}))
    monkeypatch.setattr(EV, "_meta", lambda n, cached_only=True: metas.get(n))
    monkeypatch.setattr(EV, "drift_cap", lambda: 0.25)
    archive = FakeArchive()
    monkeypatch.setattr(EV.rollouts, "stream_rows", archive)
    return archive


KINDS = ["both_pass", "split", "split", "gained", "lost"]  # ENTRY against HEAD, position by position
COUNTS = {"gained": 1, "lost": 0, "both_pass": 1, "both_fail": 0, "split": 2, "split_pass": 1, "split_fail": 1}


def test_derive_best_writes_once(monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
                                 capsys: pytest.CaptureFixture[str]) -> None:
    metas = {21: _meta(21), 20: _meta(20), 22: _meta(22, missing=True)}  # 23: no meta.json published
    archive = _best_home(monkeypatch, tmp_path, metas)
    rep = EV.DeriveReport()
    best = EV.derive_best(report=rep)
    out = capsys.readouterr().out
    assert [(e.round, e.uid) for e in best] == [(23, 223), (22, 222), (21, 221), (20, 220)]
    assert "reading the best entry's answers for 4 rounds with no crown" in out
    assert f"r22 uid 222: {EV.NOTE_NOT_PUBLISHED}" in out and f"r23 uid 223: {EV.NOTE_NOT_PUBLISHED}" in out
    assert rep.written == ["entry/r000021_u221.json", "entry/r000020_u220.json"] and not rep.failed
    assert rep.skipped == ["entry/r000023_u223.json", "entry/r000022_u222.json"]
    # one stream per entry, its own file; the defending model's file is never requested
    assert archive.calls == [_key(21, "entries/0.jsonl.gz"), _key(20, "entries/0.jsonl.gz")]
    assert [r.key for r in rep.streams] == archive.calls
    for n in (20, 21):
        raw = EV.shard_path(n, 200 + n).read_bytes()
        s = EV.load_shard(EV.shard_path(n, 200 + n))
        assert s.reason == "best" and s.uid == 200 + n and not s.won and s.n_questions == 4
        assert [q.kind for q in s.questions] == KINDS and s.counts == COUNTS
        assert [q.head_outcomes for q in s.questions] == ["PP", "FP", "PF", "FF", "PP"]  # from the round file
        assert "".join(q.head_outcome for q in s.questions) == HEAD[0]
        assert [q.entry_answer for q in s.questions] == ["0", "1", "2", "3", "4"]
        assert [q.entry_tokens for q in s.questions] == [10, 11, 12, 13, 14]
        assert [(q.text, q.key) for q in s.questions] == [(f"Question {t}", str(i)) for i, t in enumerate(TASKS)]
        assert all(q.entry_head.endswith(f"\\boxed{{{q.pos}}}") and q.entry_chars for q in s.questions)
        assert all(q.head_answer is None and q.head_tokens == 0 and not q.head_head and not q.head_tail
                   and q.head_chars == 0 for q in s.questions)
        assert s.entry_pass_rate == 0.75 and s.head_pass_rate == 0.5
        assert s.tokens_median_entry == 11 and s.tokens_median_head is None
        assert "a random 2 of 2 split questions" in s.excerpt_note and s.excerpt_note.endswith(EV.NOTE_ENTRY_ONLY)
        assert b'"reason":"best"' in raw and b'"head_answer"' not in raw and b'"tokens_median_head"' not in raw
        assert F.read_marker(n, F.entry_kind(200 + n)).count == 5  # every answer's full text
        assert F.read_item(F.entry_path(n, 200 + n, "gen:4"))["outcome"] == "P"
        assert not F.has_marker(n, "head")  # nothing of the defending model's is written
    assert {(f.round, f.uid) for f in EV.flagged_entries()} == {(21, 299)}  # best entries are not flagged
    assert not EV.shard_path(22, 222).exists() and not EV.shard_path(23, 223).exists()

    rep2 = EV.DeriveReport()
    EV.derive_best(report=rep2)
    assert len(archive.calls) == 2 and not rep2.written and not rep2.failed  # nothing new: nothing streamed


def test_derive_best_failure_does_not_stop_the_next(monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
                                                    capsys: pytest.CaptureFixture[str]) -> None:
    metas = {n: _meta(n) for n in range(20, 24)}
    archive = _best_home(monkeypatch, tmp_path, metas)
    archive.fail = {_key(23, "entries/0.jsonl.gz"), _key(21, "entries/0.jsonl.gz")}  # dropped after two rows
    rep = EV.DeriveReport()
    EV.derive_best(report=rep)
    err = capsys.readouterr().err
    assert rep.failed == ["entry/r000023_u223.json", "entry/r000021_u221.json"]
    assert rep.written == ["entry/r000022_u222.json", "entry/r000020_u220.json"]
    assert "r23 uid 223: reading the best entry's answers failed (ConnectionResetError: dropped)" in err
    assert not EV.shard_path(23, 223).exists() and not EV.shard_path(21, 221).exists()
    assert not F.has_marker(23, F.entry_kind(223))  # a broken stream never marks its texts complete

    archive.fail = set()
    archive.calls.clear()
    rep2 = EV.DeriveReport()
    EV.derive_best(report=rep2)
    assert rep2.written == ["entry/r000023_u223.json", "entry/r000021_u221.json"] and not rep2.failed
    assert archive.calls == [_key(23, "entries/0.jsonl.gz"), _key(21, "entries/0.jsonl.gz")]
    assert all(EV.load_shard(EV.shard_path(n, 200 + n)).reason == "best" for n in range(20, 24))
    assert F.read_marker(23, F.entry_kind(223)).count == 5


def test_derive_flagged_still_reads_both_files(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    archive = _best_home(monkeypatch, tmp_path, {21: _meta(21, 0, 1)})
    flagged = EV.derive_flagged()
    assert archive.calls == [_key(21, "entries/1.jsonl.gz"), _key(21, "head.jsonl.gz")]
    assert [(f.round, f.uid, f.shard) for f in flagged] == [(21, 299, "entry/r000021_u299.json")]
    raw = EV.shard_path(21, 299).read_bytes()
    s = EV.load_shard(EV.shard_path(21, 299))
    assert s.reason == "flagged" and b'"reason"' not in raw  # the default: written as before
    assert [q.kind for q in s.questions] == KINDS and s.counts == COUNTS
    assert [q.head_answer for q in s.questions] == ["0", "1", "2", "3", "4"]
    assert all(q.head_tokens and q.head_head and q.head_chars for q in s.questions)
    assert s.tokens_median_head == 11 and EV.NOTE_ENTRY_ONLY not in s.excerpt_note
    assert F.read_marker(21, "head").count == 10  # and the defending model's texts, as before


def _tiny_shard(n: int, uid: int, reason: EV.Reason = "flagged") -> EntryShard:
    q = EntryQuestion(qid="gen:1", pos=0, group="miner", key="1", kind="gained", entry_outcome="P",
                      head_outcome="F", head_outcomes="FF")
    return EntryShard(round=n, queue_pos=0, uid=uid, hotkey="hk", reason=reason, drift=0.004, drift_cap=0.25,
                      drift_watch=0.05, n_questions=1, entry_pass_rate=1.0, head_pass_rate=0.0, counts={"gained": 1},
                      questions=[q])


def test_prune_best(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _home(monkeypatch, tmp_path)
    rec = F.AnswerFull(round=0, role="entry", qid="gen:1", pos=0, sample=0, outcome="P", tokens=1, chars=1,
                       extracted=None, text="x")
    shards = {(100, 1): "best", (100, 2): "flagged", (100, 3): "best", (99, 4): "best", (110, 5): "best",
              (98, 6): "best"}
    for (n, uid), reason in shards.items():
        EV._write_atomic(EV.shard_path(n, uid), EV.dump_shard(_tiny_shard(n, uid, reason)))
        w = F.KindWriter(n, F.entry_kind(uid))
        w.write(F.entry_path(n, uid, "gen:1"), rec)
        w.finish()
    for kind in ("head", "winner"):  # the round's own texts are the full-text step's to prune, not this one's
        w = F.KindWriter(100, kind)
        w.write(F.answer_path(100, kind, "gen:1", 0), rec)
        w.finish()
    F.write_index()
    rows = [_row(100, 0, 1, z=0.5), _row(100, 1, 2, z=0.1), _row(100, 2, 3, z=0.2, drift=0.3)]  # uid 3: flagged now
    monkeypatch.setattr(EV, "entry_rows", lambda: rows)
    _fake_rounds(monkeypatch, {100: {"winner_uid": None}, 99: {"winner_uid": 4}, 110: {"winner_uid": None}})
    # round 98's file is not cached: unknown counts as crowned

    assert EV.prune_best() == []  # no round's answers read: nothing goes
    assert EV.shard_path(100, 1).exists()

    _facts(tmp_path, range(101, 121))  # the latest 15 are 106..120
    assert EV.prune_best() == ["entry/r000100_u1.json"]
    assert not EV.shard_path(100, 1).exists()
    assert not (F.round_dir(100) / "entry-u1").exists() and not F.has_marker(100, "entry-u1")
    for n, uid in ((100, 2), (100, 3), (99, 4), (110, 5), (98, 6)):
        assert EV.shard_path(n, uid).exists() and F.has_marker(n, F.entry_kind(uid))
        assert F.entry_path(n, uid, "gen:1").exists()
    assert F.has_marker(100, "head") and F.has_marker(100, "winner")
    idx = F.FullIndex.model_validate_json((F.full_root() / "index.json").read_bytes())
    assert idx.model_dump(exclude={"generated_at"}) == F.build_index().model_dump(exclude={"generated_at"})
    assert idx.rounds["100"].entries == [2, 3] and idx.rounds["99"].entries == [4] and idx.rounds["110"].entries == [5]
    assert idx.files == 5 + 2
    assert EV.prune_best() == []  # nothing more to do


# ---------------------------------------------------------------------------------------------------------
# The derive step


class _Boom(Exception):
    pass


def _derive(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str],
            best) -> tuple[list[str], int, str, str]:
    """cmd_derive with only the two entry steps run (their calls recorded); every other step is only named."""
    order: list[str] = []
    real_step = cli._step

    def step(name: str, failures: list[str], fn) -> None:
        order.append(name)
        if name in ("flagged entries", "best entries"):
            real_step(name, failures, fn)

    def rec(name: str, value=None):
        def f(*args, **kwargs):
            order.append(name)
            return value() if callable(value) else value
        return f

    monkeypatch.setattr(cli, "_step", step)
    monkeypatch.setattr(cli.entry_view, "derive_flagged", rec("derive_flagged", []))
    monkeypatch.setattr(cli.fulltext, "backfill_entries", rec("backfill_entries"))
    monkeypatch.setattr(cli.entry_view, "derive_best", rec("derive_best", best))
    monkeypatch.setattr(cli.entry_view, "prune_best", rec("prune_best", ["entry/r000001_u1.json"]))
    monkeypatch.setattr(cli.entry_view, "shard_path", lambda n, uid: tmp_path / f"{n}_{uid}.json")
    code = cli.cmd_derive(argparse.Namespace(force=False, archives=0))
    cap = capsys.readouterr()
    return order, code, cap.out, cap.err


def test_cmd_derive_best_step(monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
                              capsys: pytest.CaptureFixture[str]) -> None:
    (tmp_path / "20_220.json").write_text("{}")
    order, code, out, err = _derive(monkeypatch, tmp_path, capsys, [_row(20, 0, 220, z=0.5), _row(21, 0, 221, z=0.5)])
    i = order.index("flagged entries")
    assert order[i:i + 6] == ["flagged entries", "derive_flagged", "backfill_entries", "best entries", "derive_best",
                              "prune_best"]
    assert order.index("full texts") > i + 5
    assert code == 0 and "derive: 2 best entries of rounds with no crown, 1 with answers, 1 pruned" in out

    def broken():
        raise _Boom("best")

    order, code, out, err = _derive(monkeypatch, tmp_path, capsys, broken)
    assert "prune_best" not in order and order.index("full texts") > order.index("best entries")  # the rest runs
    assert code == 1 and "derive: step 'best entries' failed: _Boom: best" in err
    assert err.rstrip().endswith("derive: FAILED steps: best entries")
