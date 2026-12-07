"""Tests for affinewatch.roundview: the head-to-head summary, challengers and caching on tiny synthetic rounds, the
copy check against an exact reference, and known values from real data (skipped when the cache is absent). The real
data tests read the derived indexes, which ``derive_round`` writes on first use and skips afterwards."""

from __future__ import annotations

import difflib
import itertools
import math
import os
import random
from functools import lru_cache
from pathlib import Path

import orjson
import pytest

from affinewatch import build, catalog as catalog_mod, config, estimator, fetch, headtohead, metrics_batch, rollouts
from affinewatch import entry_view as EV
from affinewatch import roundview as RV
from affinewatch import store
from affinewatch.catalog import Catalog, Question
from affinewatch.judge.schema import TopicTag
from affinewatch.models import (Core, QuestionsNow, Rate, RoundIndex, RvChallenger, RvFileInfo, RvFileQuestion,
                                RvQuestion, source_group)

needs_cache = pytest.mark.skipif(not fetch.cache_path(config.round_rel(183)).exists(),
                                 reason="cache not populated; run `python3 -m affinewatch refresh`")


# ---------------------------------------------------------------------------------------------------------------
# Synthetic rounds


def test_summary_on_a_made_up_draw() -> None:
    # positions: both passed, gained (weight 2), split the challenger passed, both failed, a defender answer missing
    # (no class, not counted), and an easy-check question (not a scored position)
    weights = [1.0, 2.0, 1.0, 1.0, 3.0, 1.0]
    defender = ["PFPF-P", "PFFFPP"]
    gate = [0, 1, 2, 3, 4]
    s = RV.summary("PPPFPF", defender, weights, gate)
    assert s.n == 4
    assert s.counts == {"gained": 1, "lost": 0, "both_pass": 1, "both_fail": 1, "split": 1, "split_pass": 1,
                        "split_fail": 0}
    assert s.points == pytest.approx({"gained": 0.4, "lost": 0.0, "split_pass": 0.1, "split_fail": 0.0,
                                      "both_pass": 0.0, "both_fail": 0.0})
    assert s.gain == pytest.approx(0.5)
    assert s.gain == pytest.approx(estimator.paired_est(gate, weights, "PPPFPF", defender).delta, abs=1e-12)
    # a challenger letter missing: that question has no class either
    t = RV.summary("PP-FPF", defender, weights, gate)
    assert t.n == 3 and t.counts["split"] == 0
    assert t.gain == pytest.approx(estimator.paired_est(gate, weights, "PP-FPF", defender).delta, abs=1e-12)
    # losses and the other half of a split
    u = RV.summary("FFFFFF", defender, weights, gate)
    assert u.counts["lost"] == 1 and u.counts["split_fail"] == 1
    assert u.points["lost"] == pytest.approx(-0.2) and u.points["split_fail"] == pytest.approx(-0.1)
    assert RV.summary("PPPP", [], weights, gate).n == 0  # no defender samples: nothing scored


def _question(qid: str) -> Question:
    return Question(id=qid, group=source_group(qid), prefix=qid.split(":")[0], problem=f"Problem {qid}?",
                    answer=qid.split(":")[1])


def _round(n: int, entries: list[dict], letters: dict[int, str]) -> dict:
    return {
        "round_id": config.round_id(n), "outcome": "null", "winner_uid": None, "params_hash": "",
        "draw": {"task_ids": ["gen:1", "dapo:2", "math:3", "gen:4"], "weights": [1.0, 2.0, 1.5, 1.0],
                 "anchor_ids": ["gen:4"]},
        "null_outcomes": {"box-0": ["PFP-", "PFFP"]},
        "entries": entries,
        "entry_outcomes": [{"queue_pos": q, "uid": 10 + q, "outcomes": [s]} for q, s in letters.items()],
    }


@pytest.fixture()
def home(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    """A temporary home with two synthetic rounds (200, 201) and a tiny catalog."""
    for attr, sub in (("CACHE", "cache"), ("DERIVED", "derived"), ("DIST", "dist")):
        monkeypatch.setattr(config, attr, tmp_path / sub)
    monkeypatch.setattr(RV, "OUT_DIR", tmp_path / "derived" / "roundview")
    monkeypatch.setattr(RV, "INPUTS_DIR", tmp_path / "derived" / "roundview" / ".inputs")
    monkeypatch.setattr(rollouts, "FACTS_DIR", tmp_path / "derived" / "rollout_facts")
    monkeypatch.setattr(EV, "ENTRY_DIR", tmp_path / "derived" / "entry")
    monkeypatch.setattr(EV, "ENTRIES_DIR", tmp_path / "derived" / "entries")
    cat = Catalog({q: _question(q) for q in ("gen:1", "dapo:2", "math:3", "gen:4")}, frozenset(), "test", 0)
    monkeypatch.setattr(catalog_mod, "load_catalog", lambda: cat)
    entries = [{"queue_pos": 0, "uid": 10, "status": "lost", "z": -0.5, "delta": -0.1, "se": 0.2},
               {"queue_pos": 1, "uid": 11, "status": "lost", "z": 0.7, "delta": 0.1, "se": 0.14},
               {"queue_pos": 2, "uid": 12, "status": "duplicate"}]  # no outcome string: not a challenger
    for n in (200, 201):
        p = tmp_path / "cache" / config.round_rel(n)
        p.parent.mkdir(parents=True)
        p.write_bytes(orjson.dumps(_round(n, entries, {0: "PPF-", 1: "FPPP"})))

    def clear() -> None:
        store.clear_caches()
        RV.clear_caches()
        metrics_batch.head_counts.cache_clear()

    clear()
    yield tmp_path
    clear()


def test_challengers_and_questions(home: Path) -> None:
    idx = RV.build_index(201)
    assert idx is not None and idx.round == 201
    assert [c.uid for c in idx.challengers] == [10, 11]  # uid 12 has no outcome string
    assert [c.best for c in idx.challengers] == [False, True] and idx.default_uid == 11
    assert all(c.role == "entry" and c.text == "none" and not c.flagged for c in idx.challengers)
    assert idx.n_scored == 3 and idx.n_easy == 1 and idx.samples == 2
    assert idx.defender_pass == pytest.approx([2 / 3, 1 / 3])
    assert idx.defender_text == "none" and idx.file is None
    assert [q.d for q in idx.questions] == ["PP", "FF", "PF", "-P"]
    assert [q.easy for q in idx.questions] == [False, False, False, True]
    q = idx.questions[1]
    assert (q.qid, q.pos, q.w, q.group, q.key, q.da, q.ca) == ("dapo:2", 1, 2.0, "original", "2", [], {})
    # the defending model's record comes from the earlier round only: passes, then answers ("-" is no answer)
    assert [q.before for q in idx.questions] == [[2, 2], [0, 2], [1, 2], [1, 1]]
    assert RV.build_index(200).questions[0].before == []
    s = idx.challengers[0].summary  # PPF- against PP, FF, PF on the three scored questions
    assert s.n == 3 and s.counts["both_pass"] == 1 and s.counts["gained"] == 1 and s.counts["split_fail"] == 1
    assert s.gain == pytest.approx((2.0 - 0.5 * 1.5) / 4.5)
    d = store.draw(201)
    for c in idx.challengers:
        assert c.summary.gain == pytest.approx(estimator.paired_est(d.gate_positions, d.weights, c.letters,
                                                                    d.head).delta, abs=1e-12)


def test_winner_known_by_uid_only(home: Path) -> None:
    """A round file with no entry status: the winner is the entry with the round's winning uid, and its letters
    come from winner_outcomes when it has no entry string."""
    r = _round(202, [{"queue_pos": 0, "uid": 10, "z": -0.5}, {"queue_pos": 1, "uid": 11, "z": 2.0}], {0: "PPF-"})
    r.update(outcome="applied", winner_uid=11, winner_outcomes=["FPPP"])
    p = home / "cache" / config.round_rel(202)
    p.parent.mkdir(parents=True)
    p.write_bytes(orjson.dumps(r))
    idx = RV.build_index(202)
    assert [(c.uid, c.role, c.letters) for c in idx.challengers] == [(10, "entry", "PPF-"), (11, "winner", "FPPP")]
    assert idx.default_uid == 11 and idx.file is None


def test_file_leaves_defaults_out(home: Path) -> None:
    shard = home / "derived" / "entry" / "r000201_u10.json"
    shard.parent.mkdir(parents=True)
    shard.write_bytes(orjson.dumps({"questions": [
        {"qid": "gen:1", "pos": 0, "entry_answer": "1", "entry_tokens": 5},  # no characters kept: unknown
        {"qid": "dapo:2", "pos": 1, "entry_answer": "2", "entry_tokens": 6, "entry_chars": 30}]}))
    idx = RV.build_index(201)
    raw = RV.dump_index(idx)
    assert RoundIndex.model_validate_json(raw) == idx
    d = orjson.loads(raw)
    assert set(RV.ALWAYS[RoundIndex]) <= set(d) and "file" not in d
    assert d["defender_text"] == "none" and d["default_uid"] == 11
    assert [c["text"] for c in d["challengers"]] == ["final", "none"]
    for c in d["challengers"]:
        assert set(RV.ALWAYS[RvChallenger]) <= set(c) and set(c["summary"]) == {"n", "counts", "points", "gain"}
    qs = d["questions"]
    assert all(set(RV.ALWAYS[RvQuestion]) <= set(q) for q in qs)
    assert [q.get("easy", False) for q in qs] == [False, False, False, True] and "easy" not in qs[0]
    assert all("da" not in q and "file" not in q for q in qs)
    assert qs[0]["ca"] == {"10": {"a": "1", "tokens": 5}} and qs[1]["ca"]["10"]["chars"] == 30
    assert "ca" not in qs[2]
    assert "before" not in orjson.loads(RV.dump_index(RV.build_index(200)))["questions"][0]


def test_caching(home: Path) -> None:
    assert RV.derive([200, 201]) == [200, 201]
    first = RV.index_path(201).read_bytes()
    RoundIndex.model_validate_json(first)
    assert RV.derive([200, 201]) == []  # nothing changed: nothing written
    src = home / "cache" / config.round_rel(201)
    st = src.stat()
    os.utime(src, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000_000))  # touch one input
    rep = RV.DeriveReport()
    assert RV.derive([200, 201], report=rep) == [201]
    assert rep.unchanged == [200] and [r.round for r in rep.written] == [201]
    assert RV.index_path(201).read_bytes() == first
    assert RV.derive([200, 201]) == []
    assert RV.derive([200], force=True) == [200]


def test_shard_answers_read_three_fields_only(tmp_path: Path) -> None:
    p = tmp_path / "r000200_u10.json"
    p.write_bytes(orjson.dumps({"round": 200, "kind": "anything", "questions": [
        {"qid": "gen:1", "pos": 0, "kind": "split", "entry_answer": "7", "entry_tokens": 12, "entry_chars": 40},
        {"qid": "dapo:2", "pos": 1, "entry_tokens": 3},
        {"qid": "gen:9", "pos": 2, "entry_answer": "1"}]}))  # not the question at that position: skipped
    got = RV.shard_answers(p, ["gen:1", "dapo:2", "math:3"])
    assert set(got) == {0, 1}
    assert (got[0].a, got[0].tokens, got[0].chars) == ("7", 12, 40)
    assert (got[1].a, got[1].tokens, got[1].chars) == (None, 3, 0)


def test_withdrawn_words() -> None:
    assert build.withdrawn_words("quality:bad_key") == "wrong key"
    assert build.withdrawn_words("quality:multi_answer") == "several valid answers"
    assert build.withdrawn_words("quality:something_new") == "something new"
    assert build.withdrawn_words("") == ""


# ---------------------------------------------------------------------------------------------------------------
# The copy check


def _reference(a: str, texts: list[str], k: int) -> int:
    best = 0
    for t in texts:
        best = max(best, difflib.SequenceMatcher(None, a, t, autojunk=False).find_longest_match(0, len(a), 0,
                                                                                               len(t)).size)
    return best if best >= k else 0


def test_longest_shared_is_exact() -> None:
    rng = random.Random(7)
    for trial in range(200):
        alpha = "ab" if trial % 3 == 0 else "abcdefgh xyz"
        common = "".join(rng.choice(alpha) for _ in range(rng.randint(40, 200)))
        a = "".join(rng.choice(alpha) for _ in range(rng.randint(0, 300)))
        texts = []
        for _ in range(rng.randint(1, 3)):
            t = "".join(rng.choice(alpha) for _ in range(rng.randint(0, 300)))
            if rng.random() < 0.7:
                t = t[: len(t) // 2] + common + t[len(t) // 2:]
            texts.append(t)
        a = a[: len(a) // 3] + common[rng.randint(0, 30):] + a[len(a) // 3:]
        k = rng.choice([5, 20, 60])
        assert RV.longest_shared(a, texts, k) == _reference(a, texts, k), trial
    assert RV.longest_shared("é" * 70 + "x", ["yy" + "é" * 70], 60) == 70
    assert RV.longest_shared("short", ["short"], 60) == 0
    assert RV.longest_shared("", [""], 60) == 0


def test_char_hashes_follow_the_text() -> None:
    text = "abcab" * 30 + "∑ unicode ∑" * 10
    h = RV.char_hashes(text, 12)
    assert h.size == len(text) - 11
    seen: dict[str, int] = {}
    for i in range(h.size):
        w = text[i:i + 12]
        if w in seen:
            assert h[i] == h[seen[w]]
        seen.setdefault(w, i)
    assert len(set(h.tolist())) == len(seen)


# ---------------------------------------------------------------------------------------------------------------
# Real data


@lru_cache(maxsize=None)
def _index(n: int) -> RoundIndex:
    RV.derive_round(n)  # writes only when the round's inputs changed since the last time
    p = RV.index_path(n)
    if not p.exists():
        pytest.skip(f"round {n} has no index")
    return RoundIndex.model_validate_json(p.read_bytes())


def _summary_of(idx: RoundIndex, uid: int):
    return next(c for c in idx.challengers if c.uid == uid).summary


@needs_cache
def test_r183() -> None:
    idx = _index(183)
    assert (idx.n_scored, idx.n_easy, idx.samples, idx.default_uid) == (2000, 300, 2, 702)
    assert len(idx.challengers) == 5 and idx.challengers[0].role == "winner" and idx.challengers[0].best
    assert idx.defender_text == "full" and idx.challengers[0].text == "full"
    s = _summary_of(idx, 702)
    assert s.n == 2000
    assert s.counts == {"gained": 178, "lost": 176, "both_pass": 617, "both_fail": 299, "split": 730,
                        "split_pass": 401, "split_fail": 329}
    for k, pts in (("gained", 8.02), ("lost", -8.02), ("split_pass", 9.33), ("split_fail", -7.41)):
        assert round(s.points[k] * 100, 2) == pts, k
    assert s.points["both_pass"] == s.points["both_fail"] == 0.0
    assert s.gain == pytest.approx(0.019261356613502426, abs=1e-12)  # the round's published gain for uid 702
    assert all(len(q.da) == 2 for q in idx.questions)
    assert all("702" in q.ca for q in idx.questions) and not any(len(q.ca) > 1 for q in idx.questions)
    # The training file: 64 questions, 128 rows; 16 of its questions are scored questions of this test and none is
    # an easy-check question (the round file's anchor list and
    # BatchSummary.test_overlap both give 16 and 0). Two rows each, every texts kept, so the copy check is measured.
    f = idx.file
    assert f is not None and (f.uid, f.questions, f.rows, f.in_test, f.in_easy, f.full) == (702, 64, 128, 16, 0, True)
    assert len(f.others) == 48 and f.holds == {}
    trained = [q for q in idx.questions if q.file is not None]
    assert len(trained) == 16 and not any(q.easy for q in trained)
    assert all(len(q.file.rows) == 2 and not q.file.key_in_rows for q in trained)
    assert all(q.file.share_challenger is not None and q.file.share_defender is not None for q in trained)
    q = next(q for q in trained if q.qid == "dapo:12788")
    assert q.d == "PF" and [a.a for a in q.da] == ["7", "10"] and q.ca["702"].a == "7"
    assert sorted(r.reward for r in q.file.rows) == [0.0, 1.0]
    assert q.file.share_challenger == q.file.share_defender == 161  # both share 161


@needs_cache
def test_stored_file_is_the_slim_dump() -> None:
    _index(183)
    raw = RV.index_path(183).read_bytes()
    idx = RoundIndex.model_validate_json(raw)
    assert idx.version == RoundIndex.model_fields["version"].default == 9
    assert RV.dump_index(idx) == raw
    d = orjson.loads(raw)
    assert all(set(RV.ALWAYS[RvQuestion]) <= set(q) for q in d["questions"])
    assert all(set(RV.ALWAYS[RvChallenger]) <= set(c) for c in d["challengers"])
    assert sum("easy" in q for q in d["questions"]) == 300 and not any("chars" in a and not a["chars"]
                                                                        for q in d["questions"] for a in q["da"])


@needs_cache
def test_r185_no_crown() -> None:
    idx = _index(185)
    assert idx.file is None and len(idx.challengers) == 6 and idx.default_uid == 175
    assert [c.uid for c in idx.challengers if c.best] == [175]
    z = {int(e["uid"]): e["z"] for e in store.round(185)["entries"]}
    assert max(z, key=z.__getitem__) == 175
    d = store.draw(185)
    for c in idx.challengers:
        est = estimator.paired_est(d.gate_positions, d.weights, c.letters, d.head)
        assert abs(c.summary.gain - est.delta) < 1e-9


@needs_cache
def test_r163_file_that_cites_keys() -> None:
    idx = _index(163)
    f = idx.file
    assert f is not None and f.rows == 2630 and f.uid == 829 and f.full
    assert f.holds and all(len(v) <= RV.HOLDS_MAX for v in f.holds.values())
    keyed = [q for q in idx.questions if q.file is not None and q.file.key_in_rows]
    trained = [q for q in idx.questions if q.file is not None and q.file.rows]
    assert len(trained) == f.in_test == 351
    # every test question whose key the file holds is found in single rows: as many as its key exposure counts
    s = metrics_batch.read_summary(163)
    if s is not None:
        assert len(keyed) + len(trained) == round(s.key_exposure_test * 2000) == 1985
    assert sum(len(q.file.rows) for q in trained) + sum(len(o.rows) for o in f.others) == 2630
    for q in keyed:
        assert len(q.file.key_in_rows) <= RV.KEY_ROWS_MAX and not q.file.rows
        assert q.file.share_challenger is None and q.file.share_defender is None  # measured on own rows only
        for r in q.file.key_in_rows:
            assert q.qid in f.holds[str(r)] or len(f.holds[str(r)]) == RV.HOLDS_MAX
    winner = idx.challengers[0]
    assert (winner.uid, winner.role, winner.text, winner.flagged) == (829, "winner", "full", True)
    assert all("829" in q.ca for q in idx.questions) and idx.defender_text == "full" and all(not q.da for q in idx.questions)


@needs_cache
def test_r176_flagged_entry_with_shard() -> None:
    idx = _index(176)
    c = next(c for c in idx.challengers if c.uid == 243)
    assert c.flagged and c.role == "entry" and c.text == "full"
    assert all("243" in q.ca and "224" in q.ca for q in idx.questions)
    assert sum(q.ca["243"].a is not None for q in idx.questions) > 2000
    assert c.summary.counts == {"gained": 181, "lost": 214, "both_pass": 542, "both_fail": 337, "split": 726,
                                "split_pass": 392, "split_fail": 334}


@needs_cache
def test_old_round_without_answers() -> None:
    idx = _index(140)
    assert idx.defender_text == "none" and idx.file is None and idx.samples == 2
    assert all(q.da == [] and q.ca == {} and len(q.d) == 2 for q in idx.questions)
    assert idx.challengers and all(len(c.letters) == 2000 and c.summary.n == 2000 and c.text == "none"
                                   for c in idx.challengers)


@needs_cache
@pytest.mark.parametrize("n", [183, 176, 163, 140])
def test_gain_is_the_validators(n: int) -> None:
    idx = _index(n)
    d = store.draw(n)
    published = {int(e["uid"]): e.get("delta") for e in store.round(n)["entries"]}
    assert idx.challengers
    for c in idx.challengers:
        est = estimator.paired_est(d.gate_positions, d.weights, c.letters, d.head)
        assert abs(c.summary.gain - est.delta) < 1e-9, c.uid
        assert c.summary.n == est.n
        if published.get(c.uid) is not None:
            assert abs(c.summary.gain - published[c.uid]) < 1e-9, c.uid
        assert c.summary.counts == headtohead.counts(
            (c.letters[i], "".join(s[i] for s in d.head)) for i in RV.scored_positions(c.letters, d.head,
                                                                                    d.gate_positions))


@needs_cache
@pytest.mark.parametrize("n", [183, 163, 172])
def test_row_facts_match_metrics_batch(n: int) -> None:
    """Every row the training-row shard keeps carries the same facts here, minus the flags that depend on today's
    lists."""
    shard = metrics_batch.read_shard(n)
    if shard is None:
        pytest.skip(f"derived/train_rows of round {n} not derived")
    idx = _index(n)
    rows = {r.row: r for q in idx.questions if q.file is not None for r in q.file.rows}
    rows |= {r.row: r for o in idx.file.others for r in o.rows}
    assert len(rows) == idx.file.rows
    for t in shard.train_rows:
        r = rows[t.row]
        assert (r.stage, r.kind, r.reward, r.a, r.match, r.chars, r.copied) == (
            t.stage, t.kind, t.reward, t.boxed[:RV.ANSWER_MAX] if t.boxed is not None else None, t.key_match,
            t.n_chars, t.recite_share), t.row
        assert set(r.flags) == set(t.flags) - {"known_broken"}, t.row  # it grows after the round: not in the index


@needs_cache
def test_r172_easy_check_question_in_the_file() -> None:
    idx = _index(172)
    assert idx.file is not None and (idx.file.in_test, idx.file.in_easy) == (11, 1)
    assert sum(q.file is not None and q.easy for q in idx.questions) == 1


# ---------------------------------------------------------------------------------------------------------------
# The build


def test_write_round_indexes(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    src = tmp_path / "derived" / "roundview"
    src.mkdir(parents=True)
    for n in (200, 201):
        (src / f"{config.round_id(n)}.json").write_bytes(RoundIndex(round=n).model_dump_json().encode())
    (src / ".inputs").mkdir()  # fingerprints are not shipped
    monkeypatch.setattr(build, "RV_DIR", src)
    out = tmp_path / "dist" / "data" / "rv"
    out.mkdir(parents=True)
    (out / "r000199.json").write_bytes(b"{}")  # derived no longer has it
    rep = build.BuildReport(rounds=0, crowns=0, batches=0)
    build.write_round_indexes(out, rep)
    assert sorted(p.name for p in out.iterdir()) == ["r000200.json", "r000201.json"]
    assert sorted(rep.round_views) == [200, 201] == sorted(build.round_view_files())
    before = (out / "r000200.json").stat().st_mtime_ns
    os.utime(out / "r000200.json", ns=(before - 10**9, before - 10**9))
    build.write_round_indexes(out, rep)  # byte-identical: not written again
    assert (out / "r000200.json").stat().st_mtime_ns == before - 10**9


def test_questions_now(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(store, "withdrawn", lambda: {
        "gen:1": store.WithdrawnRow(id="gen:1", reason="quality:bad_key"),
        "dapo:2": store.WithdrawnRow(id="dapo:2", reason="quality:needs_figure")})
    monkeypatch.setattr(build.judge_topics, "load_tags", lambda: {
        "gen:1": TopicTag(topic="geometry"), "math:3": TopicTag(topic=None), "gen:4": TopicTag(topic="algebra"),
        "gen:9": TopicTag(topic="geometry")})  # in no round index: left out
    src = tmp_path / "roundview"
    src.mkdir()
    idx = RoundIndex(round=200, questions=[
        RvQuestion(qid="gen:1", pos=0, w=1.0, group="miner"), RvQuestion(qid="math:3", pos=1, w=1.0, group="original")],
        file=RvFileInfo(uid=5, others=[RvFileQuestion(qid="gen:4"), RvFileQuestion(qid=None, text="unmapped")]))
    (src / "r000200.json").write_bytes(RV.dump_index(idx))
    monkeypatch.setattr(build, "RV_DIR", src)
    assert build.round_view_questions() == {"gen:1", "math:3", "gen:4"}
    build.write_questions_now(tmp_path)
    now = QuestionsNow.model_validate_json((tmp_path / "questions_now.json").read_bytes())
    assert now.broken == {"dapo:2": "needs a missing figure", "gen:1": "wrong key"}  # the whole list, shown or not
    assert now.topics is not None and now.topics.order[0] == "algebra" and now.topics.labels["geometry"] == "Geometry"
    assert {q: now.topics.order[i] for q, i in now.topics.q.items()} == {"gen:1": "geometry", "gen:4": "algebra"}
    monkeypatch.setattr(build.judge_topics, "load_tags", lambda: {})
    assert build.questions_now().topics is None


def _real_core() -> Core | None:
    p = config.DIST / "data" / "core.json"
    if not p.exists():
        return None
    core = Core.model_validate_json(p.read_bytes())
    return None if any(n.startswith("FIXTURE:") for n in core.meta.notes) else core


def test_build_ships_round_indexes() -> None:
    core = _real_core()
    if core is None or not core.meta.round_views:
        pytest.skip("dist/data/core.json is absent, fixture data or without round indexes; run a build")
    out = config.DIST / "data" / "rv"
    assert sorted(int(p.stem[1:]) for p in out.glob("r*.json")) == core.meta.round_views
    for n in core.meta.round_views:
        RoundIndex.model_validate_json((out / f"{config.round_id(n)}.json").read_bytes())
    now = QuestionsNow.model_validate_json((config.DIST / "data" / "questions_now.json").read_bytes())
    assert len(now.broken) == len(store.withdrawn())
    if now.topics is not None:
        assert now.topics.order and set(now.topics.labels) == set(now.topics.order)
        assert all(0 <= i < len(now.topics.order) for i in now.topics.q.values())


# ---------------------------------------------------------------------------------------------------------------
# What an identical model shows, and where the gain came from (gain_rounds.json)


def test_identical_in_the_index(home: Path) -> None:
    for n in (200, 201):
        idx = RV.build_index(n)
        scored = [q for q in idx.questions if not q.easy and "-" not in q.d]
        assert idx.identical == headtohead.expected_identical((q.w, q.before) for q in scored)
    assert RV.build_index(200).identical == {}  # nothing earlier: no yardstick, and nothing in the file
    assert "identical" not in orjson.loads(RV.dump_index(RV.build_index(200)))


def test_digest(home: Path) -> None:
    raw = RV.dump_index(RV.build_index(201))
    dg = RV.digest(raw)
    assert dg.shown == ["gen:1", "dapo:2", "math:3", "gen:4"] and (dg.uid, dg.role) == (11, "best")
    # FPPP against PP, FF, PF on the scored questions; the easy-check question gen:4 is counted apart
    assert (dg.qid, dg.w, dg.term, dg.cls) == (["gen:1", "dapo:2", "math:3"], [1.0, 2.0, 1.5], [-1.0, 1.0, 0.5],
                                                ["lost", "gained", "split_pass"])
    assert dg.marks == [0, 0, 0] and not dg.answers
    assert dg.easy == RV.GainEasy(n=1, challenger=1, defender=[0, 1])
    assert dg.summary.gain == pytest.approx(1.75 / 4.5)


def test_stored_digest_is_used_only_while_current(home: Path) -> None:
    assert RV.derive([201]) == [201]
    p = RV.index_path(201)
    stored = RV.digest_path(p)
    assert RV.RoundDigest.model_validate_json(stored.read_bytes()).uid == 11
    marked = RV.RoundDigest.model_validate_json(stored.read_bytes()).model_copy(update={"uid": 999})
    stored.write_bytes(marked.model_dump_json().encode())  # a digest the build must trust while its index is unchanged
    RV._digest_at.cache_clear()
    assert RV.digests({201: p})[201].uid == 999
    st = p.stat()
    os.utime(p, ns=(st.st_atime_ns, st.st_mtime_ns + 10**9))  # the index changed since: the digest is stale
    assert RV.digests({201: p})[201].uid == 11
    assert RV.derive([201]) == [] and RV.RoundDigest.model_validate_json(stored.read_bytes()).uid == 11  # rewritten


def _digest_for_groups() -> "RV.RoundDigest":
    return RV.RoundDigest(round=7, uid=5, role="winner", answers=True, guesses=True,
                          summary=RV.RvSummary(n=5, gain=(2 * 1 - 1 * 1 + 0.5 * 2 - 0.5 * 1 + 0 * 3) / 9),
                          qid=["gen:1", "gen:2", "dapo:3", "math:4", "nmv2:5"], w=[2.0, 1.0, 2.0, 1.0, 3.0],
                          term=[1.0, -1.0, 0.5, -0.5, 0.0],
                          cls=["gained", "lost", "split_pass", "split_fail", "both_pass"],
                          marks=[RV.FILE | RV.CUTOFF, RV.FILE, RV.DIFFERS, RV.ANSWER_GUESS | RV.CUTOFF, 0])


def test_gain_groups() -> None:
    dg = _digest_for_groups()
    lists = RV.GainLists(disagree={"gen:2"}, broken={"dapo:3", "math:4"}, judged=set(),
                         topic={"gen:1": "algebra", "dapo:3": "algebra", "nmv2:5": "geometry"})
    g = RV.gain_round(dg, lists, [RV.GainEntry(uid=5, gain=dg.summary.gain, won=True)], se=0.01, bar=1.5)
    assert set(g.groups) == {"file", "disagree", "broken", "cutoff", "differs", "answer_guess"}  # "judged": none
    assert g.groups["file"].n == 2 and g.groups["file"].net == pytest.approx((2.0 - 1.0) / 9)
    ws, ds = [2.0, 1.0], [1.0, -1.0]
    assert g.groups["file"].se == pytest.approx(estimator.estimate(ws, ds)[1] * 3 / 9)
    assert g.groups["broken"].net == pytest.approx((1.0 - 0.5) / 9)
    # groups this round's answers define carry counts only: the answer flags, and the two that hold no question the
    # defending model passed twice (its answers agree against the key; rulings on such questions)
    for k in ("disagree", "cutoff", "differs", "answer_guess"):
        assert g.groups[k].net is None and g.groups[k].se is None
    assert g.groups["disagree"].n == 1 and g.groups["disagree"].counts["lost"] == 1
    judged = RV.gain_round(dg, RV.GainLists(disagree=set(), broken=set(), judged={"gen:1"}, topic={}), [], se=0.01)
    assert judged.groups["judged"].net is None and judged.groups["judged"].n == 1
    assert g.groups["cutoff"].counts == {"gained": 1, "lost": 0, "split_pass": 0, "split_fail": 1, "both_pass": 0,
                                         "both_fail": 0}
    assert set(g.by_source) == {"miner", "original", "screened"}
    assert sum(x.net for x in g.by_source.values()) == pytest.approx(g.gain, abs=1e-12)
    assert sum(x.n for x in g.by_source.values()) == 5
    assert list(g.by_topic) == ["algebra", "geometry"] and g.by_topic["algebra"].n == 2
    assert (g.se, g.bar, g.role, g.uid) == (0.01, 1.5, "winner", 5)
    # without the answers read, an answer that differs cannot be told; without their full texts read, one that
    # guesses its answer cannot: those groups are left out
    blind = RV.gain_round(dg.model_copy(update={"answers": False}), lists, [])
    assert "differs" not in blind.groups and "answer_guess" in blind.groups and "cutoff" in blind.groups
    unread = RV.gain_round(dg.model_copy(update={"guesses": False}), lists, [])
    assert "answer_guess" not in unread.groups and "differs" in unread.groups
    assert RV.gain_round(dg.model_copy(update={"uid": None}), lists, []) is None


def test_judged_keys_follow_the_page_rule() -> None:
    from affinewatch.judge.schema import QuestionVerdict

    vs = [QuestionVerdict(qid="a", key_ruling="key_wrong", status="agreed"),
          QuestionVerdict(qid="b", key_ruling="unclear", status="agreed"),
          QuestionVerdict(qid="c", key_ruling="key_wrong", status="disputed"),
          QuestionVerdict(qid="d", key_ruling="key_right", status="agreed"),
          QuestionVerdict(qid="e", key_ruling="unclear", status="single")]
    assert RV.judged_keys(vs) == {"a", "b"}


@needs_cache
def test_identical_against_near_null_entries() -> None:
    """The yardstick against the real entries that gained nothing: for an entry no better than the defending model
    (|gain| < 0.5 points) the clear classes (gained + lost) should show what an identical model shows."""
    obs, exp, table = [], [], []
    for p in RV.index_paths():
        idx = _index(int(p.stem[1:]))
        near = [c for c in idx.challengers if c.status in ("lost", "winner") and c.summary.n
                and abs(c.summary.gain) < 0.005]
        clear = [(c.summary.points["gained"] + c.summary.points["lost"]) * 100 for c in near]
        mine = (idx.identical["gained"] + idx.identical["lost"]) * 100 if idx.identical else None
        table.append((idx.round, mine, len(near), sum(clear) / len(clear) if clear else None))
        if mine is not None:
            obs += clear
            exp += [mine] * len(clear)
    print("\nround  identical clear  near-null entries  their clear (mean)")
    for n, mine, k, o in table:
        shown = ("none" if mine is None else f"{mine:+.2f}", "" if o is None else f"{o:+.2f}")
        print(f"{n:5d}  {shown[0]:>15}  {k:17d}  {shown[1]:>8}")
    print(f"window: {len(obs)} near-null entries, clear {sum(obs) / len(obs):+.3f} against {sum(exp) / len(exp):+.3f}")
    assert len(obs) >= 30
    assert abs(sum(obs) / len(obs) - sum(exp) / len(exp)) < 0.3
    # only the start of the window lacks a record (and round 165, which has no answers of the defending model at all)
    assert all(n <= 140 or not _index(n).samples for n, mine, k, o in table if mine is None)


@needs_cache
def test_r183_against_identical() -> None:
    idx = _index(183)
    s = _summary_of(idx, 702)
    pts, ident = {k: s.points[k] * 100 for k in headtohead.POINT_KEYS}, {k: idx.identical[k] * 100 for k in
                                                                       headtohead.POINT_KEYS}
    excess = {k: pts[k] - ident[k] for k in headtohead.POINT_KEYS}
    clear = excess["gained"] + excess["lost"]
    split = excess["split_pass"] + excess["split_fail"]
    print(f"\nround 183, uid 702, points: {pts}\nidentical: {ident}\nexcess: {excess}\nclear {clear:+.2f}, split "
          f"{split:+.2f}")
    assert {k: round(v, 2) for k, v in ident.items()} == {"gained": 8.72, "lost": -10.23, "split_pass": 10.23,
                                                          "split_fail": -8.72, "both_pass": 0.0, "both_fail": 0.0}
    assert (round(clear, 2), round(split, 2)) == (1.51, 0.41)
    assert clear + split == pytest.approx(s.gain * 100, abs=1e-9)  # the yardstick sums to zero


@needs_cache
def test_file_questions_have_the_record_before() -> None:
    idx = _index(183)
    others = [o for o in idx.file.others if o.qid]
    want = metrics_batch.head_ledger(183, {o.qid for o in others})
    assert any(o.before for o in others)
    for o in others:
        p, m = want.get(o.qid, (0, 0))
        assert o.before == ([p, m] if m else []), o.qid
    raw = orjson.loads(RV.index_path(183).read_bytes())
    assert all(("before" in o) == bool(o.get("qid") and want.get(o["qid"], (0, 0))[1]) for o in raw["file"]["others"])


@needs_cache
def test_gain_rounds_on_real_data() -> None:
    if not (config.DERIVED / "round").exists():
        pytest.skip("no derived round rows")
    core, _ = build.assemble()
    g = build.gain_rounds(core)
    published = {(e.round, e.uid): e for e in core.entries if e.est is not None}
    assert g.rounds and [r.round for r in g.rounds] == sorted(r.round for r in g.rounds)
    for r in g.rounds:
        idx = _index(r.round)
        c = next(c for c in idx.challengers if c.uid == r.uid)
        assert r.uid == idx.default_uid and r.gain == c.summary.gain and r.identical == idx.identical, r.round
        assert abs(sum(x.net for x in r.by_source.values()) - r.gain) < 1e-9, r.round
        assert r.se == published[(r.round, r.uid)].est.se
        assert all(abs(e.gain - published[(r.round, e.uid)].est.delta) < 1e-15 for e in r.entries)
        for k, x in r.groups.items():
            assert (x.net is None) == (k in ("disagree", "judged", "cutoff", "differs", "answer_guess")), (r.round, k)
    r183 = next(r for r in g.rounds if r.round == 183)
    assert r183.role == "winner" and r183.groups["file"].n == 16 and r183.bar == 1.5
    assert (r183.easy.n, r183.easy.challenger, r183.easy.defender) == (300, 254, [259, 267])


# ---------------------------------------------------------------------------------------------------------------
# Training before a round: lineage, exposure and the buckets of gain_rounds.json


def test_lineage_by_rule() -> None:
    facts = [RV.CrownFacts(round=10, rule="merged_at_once", retest_round=11),  # failed or passed: merged anyway
             RV.CrownFacts(round=12, rule="merged_at_once", retest_round=13, reverted=True),  # undone by hand
             RV.CrownFacts(round=14, rule=None),  # its retest round cannot tell
             RV.CrownFacts(round=15, rule="merge_after_retest", retest_round=16, merged=True),
             RV.CrownFacts(round=17, rule="merge_after_retest", retest_round=18, merged=False)]
    got = RV.lineage_by_rule(facts, range(10, 20))
    assert got[10] == [] and got[11] == [10] and got[13] == [10] and got[15] == [10]
    assert got[16] == [10] and got[17] == [10, 15] and got[19] == [10, 15]  # 15 only after its retest round 16


def test_lineage_from_chain() -> None:
    def step(v: str, parent: str | None, n: int) -> store.HeadStep:
        return store.HeadStep(round_id=config.round_id(n), version_id=v, from_version_id=parent)
    chain = store.HeadChain(steps=[step("a", "g", 5), step("b", "a", 9), step("c", "b", 12), step("x", "b", 13)])
    got = RV.lineage_from_chain(chain, {10: "b", 13: "c", 14: "x", 15: "gone", 16: None})
    assert got == {10: [5, 9], 13: [5, 9, 12], 14: [5, 9, 13], 15: None, 16: None}


def test_exposure_counts_files_and_the_first() -> None:
    trained = {3: frozenset({"q1", "q2"}), 5: frozenset({"q2"}), 8: frozenset({"q2", "q3"})}
    got = RV.exposure([8, 3, 5], trained, ["q1", "q2", "q3", "q4"])
    assert got == {"q1": (1, 3, 3), "q2": (3, 3, 8), "q3": (1, 8, 8)}  # how many, the first, the latest
    assert RV.exposure([5], lambda c: trained[c], ["q2"]) == {"q2": (1, 5, 5)}
    assert RV.exposure([], trained, ["q1"]) == {}


def test_mean_rate() -> None:
    r = RV.mean_rate([1.0, 0.5, 0.0, 0.5])
    assert r.value == pytest.approx(0.5) and r.n == 4
    se = estimator.estimate([1.0] * 4, [1.0, 0.5, 0.0, 0.5])[1]
    assert r.lo == pytest.approx(max(0.0, 0.5 - estimator.Z95 * se)) and r.hi == pytest.approx(min(1.0, 0.5 + estimator.Z95 * se))
    assert RV.mean_rate([]) == Rate(value=0.0, n=0)


def test_trained_buckets() -> None:
    def sq(w, term, d, c, times, ctrl, own=False):
        return RV.ScoredQuestion(w=w, term=term, d=d, c=c, times=times, ctrl=ctrl, own=own)
    qs = [sq(2.0, 1.0, "FF", "P", 0, [1, 4]), sq(1.0, -1.0, "PP", "F", 0, [3, 4]), sq(1.0, 0.5, "PF", "P", 1, [0, 0]),
          sq(1.0, 0.0, "PP", "P", 5, [2, 2]), sq(2.0, 0.5, "FP", "P", 0, [1, 2], own=True), sq(1.0, -0.5, "PE", "F", 2, [0, 1])]
    buckets, own = RV.trained_buckets(qs)
    assert [b.times for b in buckets] == [0, 1, 2, 3] and own is not None and own.times == -1
    assert [b.n for b in buckets] == [2, 1, 1, 1] and own.n == 1
    b0 = buckets[0]
    assert b0.defender == [2, 4] and b0.defender_rate.value == pytest.approx(0.5) and b0.challenger == [1, 2]
    assert b0.before == [4, 8] and b0.before_rate.value == pytest.approx((1 / 4 + 3 / 4) / 2)
    assert b0.gain == pytest.approx((2.0 - 1.0) / 3.0)
    assert buckets[1].before == [0, 0] and buckets[1].before_rate.n == 0  # no earlier answer: out of the control's mean
    assert buckets[2].defender == [1, 1] and buckets[2].defender_rate.n == 1  # E is not an answer
    assert buckets[3].times == 3  # five files: the last bucket holds three or more
    gain = sum(q.w * q.term for q in qs) / sum(q.w for q in qs)
    shares = {0: 3.0, 1: 1.0, 2: 1.0, 3: 1.0}
    weighted = sum(b.gain * shares[b.times] for b in buckets) + own.gain * 2.0
    assert weighted / sum(q.w for q in qs) == pytest.approx(gain, abs=1e-12)
    blind = RV.trained_buckets([q.model_copy(update={"ctrl": None}) for q in qs])[0]
    assert all(b.before is None and b.before_rate is None for b in blind)
    assert all(b.paired is None and b.lift is None and b.lift_se is None for b in blind)
    # paired: exactly the questions with both an answer now and an earlier one
    assert b0.paired is not None and b0.paired.n == 2
    assert (b0.paired.before, b0.paired.now) == pytest.approx(((1 / 4 + 3 / 4) / 2, (0.0 + 1.0) / 2))
    assert b0.lift == pytest.approx(b0.paired.now - b0.paired.before)
    assert b0.lift_se == pytest.approx(estimator.estimate([1.0, 1.0], [0.0 - 0.25, 1.0 - 0.75])[1])
    assert b0.paired.challenger == pytest.approx(0.5) and b0.paired.challenger_n is None  # P and F: both answered
    assert b0.first_met == 0 and all(b.first_met == 0 for b in buckets[1:])
    assert buckets[1].paired is None and buckets[1].lift is None  # no earlier answer
    assert buckets[2].paired.n == 1 and buckets[2].lift == pytest.approx(1.0 - 0.0)  # PE: one answer, a pass
    once = RV.trained_any(qs)
    assert once is not None and once.times == -3 and once.n == 3  # times 1, 5 and 2; the own file left out
    assert once.model_dump(exclude={"times"}) == RV.trained_bucket(-3, [qs[2], qs[3], qs[5]]).model_dump(exclude={"times"})
    assert (once.gain * 3.0 + b0.gain * 3.0 + own.gain * 2.0) / sum(q.w for q in qs) == pytest.approx(gain, abs=1e-12)
    assert RV.trained_any([q for q in qs if q.times == 0]) is None


def test_first_met_and_the_challenger_on_paired_questions() -> None:
    def sq(d, c, ctrl):
        return RV.ScoredQuestion(w=1.0, term=0.0, d=d, c=c, ctrl=ctrl)
    qs = [sq("PF", "P", [1, 2]), sq("PP", "E", [2, 2]),  # paired; the challenger did not answer the second
          sq("FF", "P", [0, 0]),  # met for the first time: no earlier answer
          sq("EE", "F", [1, 2])]  # an earlier answer but none now: out of paired, and not met for the first time
    never = RV.trained_buckets(qs)[0][0]
    assert never.paired.n == 2 and never.paired.challenger == 1.0 and never.paired.challenger_n == 1
    assert never.first_met == 1 and never.n - never.paired.n == never.first_met + 1
    assert RV.trained_bucket(0, qs).first_met == 0  # only the never-trained set carries it
    slim = RV._slim(RV.trained_bucket(0, qs[:1]))
    assert "first_met" not in slim and set(slim["paired"]) == {"n", "before", "now", "challenger"}
    assert RV._slim(never)["first_met"] == 1 and RV._slim(never)["paired"]["challenger_n"] == 1


def test_recency_counts_round_numbers() -> None:
    assert RV.recency_of(40, 1, 35) == "recent" and RV.recency_of(40, 1, 34) == "mid"  # 5 and 6 rounds ago
    assert RV.recency_of(40, 2, 20) == "mid" and RV.recency_of(40, 2, 19) == "old"  # 20 and 21
    assert RV.recency_of(40, 0, None) == "never"
    assert RV.recency_of(40, 3, 39, own=True) == RV.recency_of(40, 0, None, own=True) == "file"


def test_trained_grid() -> None:
    def sq(term, d, c, times, last, ctrl, own=False):
        return RV.ScoredQuestion(w=1.0, term=term, d=d, c=c, times=times, last=last, ctrl=ctrl, own=own)
    qs = [sq(0.5, "PF", "P", 0, None, [1, 2]), sq(-0.5, "PF", "F", 0, None, [2, 2]),  # never
          sq(0.0, "PP", "P", 1, 35, [0, 2]),  # 5 rounds ago: recent
          sq(0.0, "FF", "F", 1, 34, [0, 0]),  # 6: mid, no earlier answer
          sq(1.0, "FF", "P", 2, 20, [1, 2]),  # 20: mid
          sq(-1.0, "PP", "F", 4, 19, [2, 2]),  # 21: old, in the last row
          sq(0.5, "PF", "P", 1, 39, [0, 2], own=True)]  # the challenger's own file: its column, at its count
    grid = RV.trained_grid(40, qs)
    assert [(x.times, x.recency, x.n) for x in grid] == [(0, "never", 2), (1, "mid", 1), (1, "recent", 1),
                                                         (1, "file", 1), (2, "mid", 1), (3, "old", 1)]
    never = grid[0]
    assert never.model_dump(exclude={"recency"}) == RV.trained_bucket(0, qs[:2]).model_dump()
    assert never.paired is not None and never.paired.n == 2
    assert never.lift == pytest.approx(never.paired.now - never.paired.before)
    assert never.lift == pytest.approx(((0.5 - 0.5) + (0.5 - 1.0)) / 2)
    assert never.lift_se == pytest.approx(estimator.estimate([1.0, 1.0], [0.0, -0.5])[1])
    assert grid[1].lift is None and grid[1].lift_se is None  # no earlier answer: no lift
    buckets, own = RV.trained_buckets(qs)
    for b in buckets:
        row = [x for x in grid if x.times == b.times]
        assert sum(x.n for x in row) == b.n + sum(x.n for x in row if x.recency == "file")
    assert sum(x.n for x in grid if x.recency == "file") == own.n


def _two_way_slow(rows: list[tuple[int, str, float]]) -> tuple[float, float]:
    """The two-way clustered mean and standard error the long way: residuals, grouped by sorting."""
    n = len(rows)
    mean = math.fsum(v for _, _, v in rows) / n
    res = [(r, q, v - mean) for r, q, v in rows]

    def part(key) -> float:
        sums = [math.fsum(x[2] for x in grp) for _, grp in itertools.groupby(sorted(res, key=key), key=key)]
        return len(sums) / (len(sums) - 1) * math.fsum(s * s for s in sums) / n ** 2 if len(sums) > 1 else 0.0

    return mean, math.sqrt(part(lambda x: x[0]) + part(lambda x: x[1]) - part(lambda x: (x[0], x[1])))


def test_two_way() -> None:
    """With no question returning, the two-way standard error is the spread across rounds (the validator's estimator
    over the rounds' means weighted by their counts); a question that returns with the same result widens it."""
    rows = [(1, "a", 1.0), (1, "b", 0.0), (1, "c", 1.0), (2, "d", 0.0), (2, "e", 0.5), (3, "f", 1.0)]

    def sums(rs):
        acc = RV.ClusterSums()
        for n, grp in itertools.groupby(rs, key=lambda x: x[0]):
            g = list(grp)
            RV.add_round(acc, n, [x[1] for x in g], [x[2] for x in g])
        return acc
    mean, se, n = RV.two_way(sums(rows))
    assert n == 6 and (mean, se) == pytest.approx(estimator.estimate([3.0, 2.0, 1.0], [2 / 3, 0.25, 1.0]))
    assert (mean, se) == pytest.approx(_two_way_slow(rows))
    back = [(1, "a", 1.0), (1, "b", 0.0), (1, "c", 1.0), (2, "a", 1.0), (2, "b", 0.0), (3, "a", 1.0)]
    mean, se, n = RV.two_way(sums(back))
    assert (mean, se) == pytest.approx(_two_way_slow(back))
    assert se > estimator.estimate([3.0, 2.0, 1.0], [2 / 3, 0.5, 1.0])[1]
    assert RV.two_way(RV.ClusterSums()) is None


def test_pooled_cells(monkeypatch: pytest.MonkeyPatch) -> None:
    """The default challengers' grids pooled over rounds: question-rounds, means over them, the gain as the rounds'
    gains weighted by their questions, the same question in two rounds counted twice; by recency alone, the cells
    of every times together. A digest without its questions' trained data is left out. Two rounds give no range
    (POOL_MIN_ROUNDS); the formula is checked with that rule lowered."""
    r30 = RV.RoundDigest(round=30, uid=1, qid=["a", "b", "c", "d"], w=[1.0, 2.0, 1.0, 1.0], term=[0.5, -1.0, 1.0, 0.5],
                         marks=[0, 0, 0, RV.FILE], d=["PF", "PP", "FF", "PF"], c=["P", "F", "P", "P"],
                         times=[1, 1, 0, 0], last=[27, 20, None, None], ctrl=[[0, 2], [1, 2], [1, 4], [0, 0]])
    r31 = RV.RoundDigest(round=31, uid=2, qid=["a", "c", "e", "f"], w=[1.0, 2.0, 1.0, 3.0], term=[0.0, -0.5, 0.0, 0.5],
                         marks=[0, 0, 0, 0], d=["PP", "PF", "FF", "PF"], c=["P", "F", "F", "P"],
                         times=[1, 0, 2, 2], last=[27, None, 10, 29], ctrl=[[0, 2], [1, 4], [2, 2], [1, 2]])
    old = RV.RoundDigest(round=32, uid=3, qid=["a"], w=[1.0], term=[0.0], marks=[0])  # written before the data
    thin = [x for part in RV.pooled_cells([r30, r31, old]) for x in part]
    assert thin and all(x.lift_se is None and x.gain_se is None and x.defender_rate.lo is None for x in thin)
    monkeypatch.setattr(RV, "POOL_MIN_ROUNDS", 1)
    grid, alone, by_times = RV.pooled_cells([r30, r31, old])
    assert [(x.times, x.recency, x.n) for x in grid] == [(0, "never", 2), (0, "file", 1), (1, "mid", 1),
                                                         (1, "recent", 2), (2, "old", 1), (2, "recent", 1)]
    assert [(x.times, x.recency, x.n) for x in alone] == [(-2, "never", 2), (-2, "old", 1), (-2, "mid", 1),
                                                          (-2, "recent", 3), (-2, "file", 1)]
    never = grid[0]
    assert never.defender == [1, 4] and never.defender_rate.value == pytest.approx(0.25)
    assert never.challenger == [1, 2] and never.before == [2, 8] and never.before_rate.value == pytest.approx(0.25)
    assert never.gain == pytest.approx((1.0 + -0.5) / 2) and never.lift == pytest.approx(0.0)
    recent = alone[3]
    assert recent.gain == pytest.approx((1 * 0.5 + 2 * (0.0 + 3 * 0.5) / 4) / 3)
    assert recent.lift == pytest.approx((0.5 + 1.0 + 0.0) / 3) and recent.lift_se == pytest.approx(1 / 6)
    slow = _two_way_slow([(30, "a", 0.5), (31, "a", 1.0), (31, "f", 0.0)])
    assert (recent.lift, recent.lift_se) == pytest.approx(slow)
    assert grid[3].lift == pytest.approx(0.75)  # a in rounds 30 and 31
    assert recent.paired.n == 3 and recent.paired.now - recent.paired.before == pytest.approx(recent.lift)
    # by times alone: never as in the grid; 1 = mid + recent; 2 = old + recent; -3 every times >= 1, the file left out
    assert [(x.times, x.n) for x in by_times] == [(0, 2), (1, 3), (2, 2), (-3, 5)]
    assert by_times[0].model_dump(exclude={"times"}) == never.model_dump(exclude={"times", "recency"})
    assert by_times[-1].gain == pytest.approx((2 * (1 * 0.5 + 2 * -1.0) / 3 + 3 * (0.0 + 0.0 + 3 * 0.5) / 5) / 5)
    assert by_times[-1].lift == pytest.approx((0.5 + (1.0 - 0.5) + 1.0 + (0.0 - 1.0) + (0.5 - 0.5)) / 5)
    assert RV.pooled_cells([old]) == ([], [], [])


@needs_cache
def test_lineage_chain_and_rule_agree() -> None:
    lin = RV.lineages()
    drawn = [n for n in lin if store.draw(n) is not None]
    assert all(lin[n].chain is not None and lin[n].chain == lin[n].rule == lin[n].crowns for n in drawn)
    assert lin[164].chain is None  # its defending model was the reverted one: not a step of the chain
    assert not any(163 in lin[n].crowns for n in lin)  # reverted by hand
    assert all((175 in lin[n].crowns) == (n >= 177) for n in lin)  # merged after its retest in round 176
    assert not any(c in lin[n].crowns for n in lin for c in (176, 179, 181, 183))  # failed their retests: never merged
    assert all((141 in lin[n].crowns) == (n >= 142) for n in lin)  # merged at once, though it failed its retest


@needs_cache
def test_trained_before_definition() -> None:
    """A question's trained_before counts the files of its round's lineage that trained on it: 0 in the round that
    first trained on it, at least 1 later where the lineage holds that round, 0 where only an unmerged or reverted
    crown trained on it."""
    trained = {c: RV.trained_by(c) for c in store.batch_rounds()}
    outside = {163, 176, 179, 181, 183} & set(trained)
    lin = RV.lineages()
    checked_out = 0
    for p in RV.index_paths():
        idx = _index(int(p.stem[1:]))
        crowns = lin[idx.round].crowns
        for q in idx.questions:
            by = [c for c in crowns if q.qid in trained[c]]
            assert q.trained_before == len(by), (idx.round, q.qid)
            if idx.round in trained and q.qid in trained[idx.round] and not by:
                assert q.trained_before == 0  # its own round: the file is the entry's, not the defending model's
            if not by and any(q.qid in trained[c] and c < idx.round for c in outside):
                checked_out += 1  # trained on only by a crown that was never folded in: not counted
    assert checked_out > 100


@needs_cache
def test_r183_trained_buckets() -> None:
    idx = _index(183)
    win = next(c for c in idx.challengers if c.role == "winner")
    buckets, own = win.trained, win.trained_file
    assert [(b.times, b.n) for b in buckets] == [(0, 1537), (1, 380), (2, 59), (3, 8)] and own.n == 16
    assert sum(b.n for b in buckets) + own.n == 2000 == win.summary.n
    b0 = buckets[0]
    assert b0.defender == [1776, 3072] and round(b0.defender_rate.value * 100, 2) == 57.84
    assert b0.challenger == [907, 1536] and round(b0.gain * 100, 2) == 1.38 and round(b0.gain_se * 100, 2) == 1.17
    assert b0.before_rate is not None and round(b0.before_rate.value * 100, 2) == 56.27
    assert round(buckets[1].defender_rate.value * 100, 2) == 59.61 and round(buckets[1].before_rate.value * 100, 2) == 58.52
    other = next(c for c in idx.challengers if c.role != "winner")
    assert other.trained_file is None and sum(b.n for b in other.trained) == other.summary.n  # nothing left out


def _page_buckets(idx: RoundIndex, c: RvChallenger) -> dict[int, int]:
    """What the page does with the index it already has: bucket each scored question by trained_before (3 = three
    or more), and the winner's file questions apart (-1)."""
    out: dict[int, int] = {}
    for q in idx.questions:
        mark = c.letters[q.pos] if q.pos < len(c.letters) else "-"
        if q.easy or not q.d or "-" in q.d or mark in ("", "-"):
            continue
        k = -1 if c.role == "winner" and q.file is not None and q.file.rows else min(q.trained_before, 3)
        out[k] = out.get(k, 0) + 1
    return out


@needs_cache
@pytest.mark.parametrize("n", [183, 176, 158])
def test_page_bucketing_reproduces_the_counts(n: int) -> None:
    idx = _index(n)
    win = next(c for c in idx.challengers if c.role == "winner")
    other = next(c for c in idx.challengers if c.role != "winner")
    for c in (win, other):
        want = {b.times: b.n for b in c.trained} | ({-1: c.trained_file.n} if c.trained_file else {})
        assert _page_buckets(idx, c) == want, (n, c.uid)


@needs_cache
def test_trained_buckets_add_up_to_the_gain() -> None:
    """Every round of gain_rounds.json carries its default challenger's buckets exactly as the index has them, and
    the buckets' gains, each weighted by its share of the draw weights, add up to the published gain."""
    if not (config.DERIVED / "round").exists():
        pytest.skip("no derived round rows")
    core, _ = build.assemble()
    g = build.gain_rounds(core)
    published = {(e.round, e.uid): e.est.delta for e in core.entries if e.est is not None}
    for r in g.rounds:
        idx = _index(r.round)
        c = next(c for c in idx.challengers if c.uid == r.uid)
        assert (r.trained, r.trained_file, r.trained_grid) == (c.trained, c.trained_file, c.trained_grid), r.round
        w_of: dict[int, float] = {}
        for q in RV.scored_questions(idx, c):
            key = -1 if q.own else min(q.times, RV.TRAINED_TOP)
            w_of[key] = w_of.get(key, 0.0) + q.w
        parts = [*r.trained, *([r.trained_file] if r.trained_file else [])]
        assert sum(b.n for b in parts) == r.n, r.round
        assert abs(sum(b.gain * w_of[b.times] for b in parts) / sum(w_of.values())
                   - published[(r.round, r.uid)]) < 1e-9, r.round
        assert all(b.before is not None for b in parts), r.round


@needs_cache
def test_r183_trained_grid() -> None:
    win = next(c for c in _index(183).challengers if c.role == "winner")
    assert [(x.times, x.recency, x.n) for x in win.trained_grid] == [
        (0, "never", 1537), (0, "file", 14), (1, "old", 351), (1, "mid", 29), (1, "file", 2), (2, "old", 43),
        (2, "mid", 16), (3, "old", 1), (3, "mid", 7)]  # no crown merged in the five rounds before: no recent column
    old = win.trained_grid[2]
    assert round(old.defender_rate.value * 100, 2) == 61.11 and round(old.lift * 100, 2) == 2.18
    assert round(old.lift_se * 100, 2) == 2.37


def _page_cell(idx: RoundIndex, c: RvChallenger, q: RvQuestion) -> tuple[int, str] | None:
    """What the page does with the index it already has: a scored question's times trained before (3 = three or
    more) and its column, rounds since the lineage last trained on it (round minus trained_last: 1 to 5 recent, 6 to
    20 mid, 21 or more old, none never), the winner's file questions in a column of their own; None when not scored."""
    mark = c.letters[q.pos] if q.pos < len(c.letters) else "-"
    if q.easy or not q.d or "-" in q.d or mark in ("", "-"):
        return None
    if c.role == "winner" and q.file is not None and q.file.rows:
        col = "file"
    elif q.trained_last is None:
        col = "never"
    else:
        ago = idx.round - q.trained_last
        assert ago >= 1 and q.trained_before >= 1, (idx.round, q.qid)
        col = "recent" if ago <= 5 else "mid" if ago <= 20 else "old"
    return min(q.trained_before, 3), col


@needs_cache
@pytest.mark.parametrize("n", [183, 176, 158])
def test_page_grid_reproduces_the_counts(n: int) -> None:
    idx = _index(n)
    win = next(c for c in idx.challengers if c.role == "winner")
    other = next(c for c in idx.challengers if c.role != "winner")
    for c in (win, other):
        page: dict[tuple[int, str], int] = {}
        for q in idx.questions:
            if (key := _page_cell(idx, c, q)) is not None:
                page[key] = page.get(key, 0) + 1
        assert page == {(x.times, x.recency): x.n for x in c.trained_grid}, (n, c.uid)
    assert n == 183 or {x.recency for x in win.trained_grid} == {"never", "old", "mid", "recent", "file"}


@needs_cache
def test_trained_grid_adds_up_to_the_buckets() -> None:
    """In every index, for every challenger: a row of the grid sums to its bucket plus the row's file cell, the file
    column sums to trained_file, and the cells come in order, times first."""
    for p in RV.index_paths():
        idx = _index(int(p.stem[1:]))
        for c in idx.challengers:
            rows: dict[int, dict[str, int]] = {}
            for x in c.trained_grid:
                rows.setdefault(x.times, {})[x.recency] = x.n
            buckets = {b.times: b.n for b in c.trained}
            for t in set(rows) | set(buckets):
                row = rows.get(t, {})
                assert sum(row.values()) == buckets.get(t, 0) + row.get("file", 0), (idx.round, c.uid, t)
            assert sum(r.get("file", 0) for r in rows.values()) == (c.trained_file.n if c.trained_file else 0)
            keys = [(x.times, RV.RECENCIES.index(x.recency)) for x in c.trained_grid]
            assert keys == sorted(set(keys)) and all(x.n > 0 for x in c.trained_grid), (idx.round, c.uid)


@needs_cache
def test_pooled_grid_against_a_slow_recomputation() -> None:
    """Two cells of gain_rounds.json's pooled grid recomputed the slow way from the indexes: membership by the page's
    rule, the control from ``controls``, the gain from each round's estimate weighted by its questions, and the
    two-way standard errors from explicit residuals. The two cells together cover every times >= 1."""
    if not (config.DERIVED / "round").exists():
        pytest.skip("no derived round rows")
    core, _ = build.assemble()
    g = build.gain_rounds(core)
    assert sum(x.n for x in g.trained_pooled) == sum(x.n for x in g.trained_recency) == sum(r.n for r in g.rounds)
    assert all((r.trained_grid, r.n) == (_default(r.round, r.uid).trained_grid, r.n) for r in g.rounds)
    cells = {(x.times, x.recency): x for x in [*g.trained_pooled, *g.trained_recency]}
    for times, col in ((1, "mid"), (-2, "recent")):
        shares, lifts, parts, gains, ks = [], [], [], [], []
        defender = [0, 0]
        for r in g.rounds:
            idx = _index(r.round)
            c = _default(r.round, r.uid)
            ctl = RV.controls(r.round, idx)
            mine = [q for q in idx.questions if (key := _page_cell(idx, c, q)) is not None
                    and key[1] == col and (times == -2 or key[0] == times)]
            if not mine:
                continue
            terms = [(c.letters[q.pos] == "P") - q.d.count("P") / len(q.d) for q in mine]
            weight = math.fsum(q.w for q in mine)
            gains.append(estimator.estimate([q.w for q in mine], terms)[0])
            ks.append(float(len(mine)))
            for q, t in zip(mine, terms):
                p, a = q.d.count("P"), sum(x in "PFC" for x in q.d)
                defender = [defender[0] + p, defender[1] + a]
                parts.append((r.round, q.qid, len(mine) * q.w * t / weight))
                if a:
                    shares.append((r.round, q.qid, p / a))
                    if ctl[q.pos][1]:
                        lifts.append((r.round, q.qid, p / a - ctl[q.pos][0] / ctl[q.pos][1]))
        cell = cells[(times, col)]
        assert cell.n == len(parts) and cell.defender == defender, (times, col)
        mean, se = _two_way_slow(shares)
        assert cell.defender_rate.value == pytest.approx(mean) and cell.defender_rate.n == len(shares)
        assert cell.defender_rate.lo == pytest.approx(max(0.0, mean - estimator.Z95 * se))
        assert (cell.lift, cell.lift_se) == pytest.approx(_two_way_slow(lifts))
        assert (cell.gain, cell.gain_se) == pytest.approx(_two_way_slow(parts))
        assert cell.gain == pytest.approx(estimator.estimate(ks, gains)[0])  # the rounds' gains, weighted by questions


def _default(n: int, uid: int) -> RvChallenger:
    return next(c for c in _index(n).challengers if c.uid == uid)


def _paired_ok(b, pooled: bool = False) -> bool:
    """A bucket's paired shares are exactly behind its lift: both or neither, and now - before = lift. A pooled one
    may have no standard error (fewer than POOL_MIN_ROUNDS rounds)."""
    if b.paired is None:
        return b.lift is None and b.lift_se is None
    k = b.paired.n if b.paired.challenger_n is None else b.paired.challenger_n
    se_ok = b.lift_se >= 0 if b.lift_se is not None else pooled
    return (0 < b.paired.n <= b.n and abs(b.paired.now - b.paired.before - b.lift) < 1e-12 and se_ok
            and (b.paired.challenger_n is None or 0 <= b.paired.challenger_n < b.paired.n)
            and (b.paired.challenger is None) == (k == 0) and (k == 0 or 0 <= b.paired.challenger <= 1))


@needs_cache
def test_paired_identity() -> None:
    """Every bucket, cell, own file and trained-on-at-least-once bucket of every challenger in every index, and every
    pooled one of gain_rounds.json: now - before == lift over the questions that have both."""
    seen = 0
    for p in RV.index_paths():
        for c in _index(int(p.stem[1:])).challengers:
            for b in [*c.trained, *c.trained_grid, *(x for x in (c.trained_file, c.trained_any) if x is not None)]:
                assert _paired_ok(b), (p.stem, c.uid, b.times)
                seen += b.paired is not None
    assert seen > 1000
    if not (config.DERIVED / "round").exists():
        pytest.skip("no derived round rows")
    core, _ = build.assemble()
    g = build.gain_rounds(core)
    pooled = [*g.trained_pooled, *g.trained_recency, *g.trained_times]
    for r in g.trained_by_range.values():
        pooled += [*r.trained_pooled, *r.trained_recency, *r.trained_times]
    assert pooled and all(_paired_ok(b, pooled=True) for b in pooled)


def _validator(w: list[float], x: list[float]) -> tuple[float, float]:
    """The validator's estimator written out: the weighted mean and its standard error."""
    total = math.fsum(w)
    m = math.fsum(a * b for a, b in zip(w, x)) / total
    return m, math.sqrt(len(x) / (len(x) - 1) * math.fsum((a * (b - m)) ** 2 for a, b in zip(w, x))) / total


@needs_cache
def test_r183_trained_any_against_a_slow_recomputation() -> None:
    """Round 183's winner: every question trained on at least once, its own file left out, recomputed field by field
    from the index by the page's rule, with the control from ``controls`` and the validator's formulas written out."""
    idx = _index(183)
    win = next(c for c in idx.challengers if c.role == "winner")
    ctl = RV.controls(183, idx)
    mine = [q for q in idx.questions
            if (key := _page_cell(idx, win, q)) is not None and key[1] != "file" and q.trained_before >= 1]
    answers = {q.pos: sum(x in "PFC" for x in q.d) for q in mine}
    marks = [win.letters[q.pos] for q in mine]
    b = win.trained_any
    assert b.times == -3 and b.n == len(mine) == sum(x.n for x in win.trained if x.times >= 1) == 447

    def rate_is(r, shares: list[float]) -> None:
        m, se = _validator([1.0] * len(shares), shares)
        assert (r.value, r.lo, r.hi, r.n) == pytest.approx((m, max(0.0, m - estimator.Z95 * se),
                                                             min(1.0, m + estimator.Z95 * se), len(shares)))
    assert b.defender == [sum(q.d.count("P") for q in mine), sum(answers.values())]
    rate_is(b.defender_rate, [q.d.count("P") / answers[q.pos] for q in mine if answers[q.pos]])
    assert b.challenger == [marks.count("P"), sum(m in "PFC" for m in marks)]
    rate_is(b.challenger_rate, [1.0 if m == "P" else 0.0 for m in marks if m in "PFC"])
    terms = [(m == "P") - q.d.count("P") / len(q.d) for q, m in zip(mine, marks)]
    assert (b.gain, b.gain_se) == pytest.approx(_validator([q.w for q in mine], terms))
    assert b.before == [sum(ctl[q.pos][0] for q in mine), sum(ctl[q.pos][1] for q in mine)]
    rate_is(b.before_rate, [ctl[q.pos][0] / ctl[q.pos][1] for q in mine if ctl[q.pos][1]])
    pairs = [(ctl[q.pos][0] / ctl[q.pos][1], q.d.count("P") / answers[q.pos]) for q in mine
             if ctl[q.pos][1] and answers[q.pos]]
    assert b.paired.n == len(pairs) == 396
    assert (b.paired.before, b.paired.now) == pytest.approx((sum(x for x, _ in pairs) / len(pairs),
                                                             sum(y for _, y in pairs) / len(pairs)))
    assert (b.lift, b.lift_se) == pytest.approx(_validator([1.0] * len(pairs), [y - x for x, y in pairs]))


@needs_cache
def test_trained_any_and_never_add_up_to_the_gain() -> None:
    """Per round of gain_rounds.json: the challenger's gain on the questions trained on at least once and on those
    never trained on, each weighted by its share of the draw weights, plus the own file's points, is the published
    gain; and the round carries its index's trained_any."""
    if not (config.DERIVED / "round").exists():
        pytest.skip("no derived round rows")
    core, _ = build.assemble()
    g = build.gain_rounds(core)
    published = {(e.round, e.uid): e.est.delta for e in core.entries if e.est is not None}
    for r in g.rounds:
        idx, c = _index(r.round), _default(r.round, r.uid)
        assert r.trained_any == c.trained_any, r.round
        w_any = w_never = w_own = 0.0
        for q in RV.scored_questions(idx, c):
            if q.own:
                w_own += q.w
            elif q.times:
                w_any += q.w
            else:
                w_never += q.w
        total = w_any + w_never + w_own
        never = next((b for b in r.trained if b.times == 0), None)
        parts = (r.trained_any.gain * w_any if r.trained_any else 0.0) + (never.gain * w_never if never else 0.0)
        own = r.groups["file"].net if "file" in r.groups else 0.0
        assert abs(parts / total + own - published[(r.round, r.uid)]) < 1e-9, r.round
        assert (r.trained_file is None) == ("file" not in r.groups), r.round
        if r.trained_file is not None:
            assert abs(r.trained_file.gain * w_own / total - own) < 1e-9, r.round


@needs_cache
def test_pooled_times_against_the_grid_rows() -> None:
    """gain_rounds.json's pooled buckets by times alone are the pooled grid's rows without their file cells (counts
    add up), trained-on-at-least-once is every row from 1, and never trained on is the grid's (0, "never")."""
    if not (config.DERIVED / "round").exists():
        pytest.skip("no derived round rows")
    core, _ = build.assemble()
    g = build.gain_rounds(core)
    by_times = {b.times: b for b in g.trained_times}
    assert list(by_times) == [t for t in RV.TIMES_ORDER if t in by_times] and {0, 1, -3} <= set(by_times)
    for t in range(4):
        row = [x for x in g.trained_pooled if x.times == t]
        cells = [x for x in row if x.recency != "file"]
        if t not in by_times:
            assert not cells
            continue
        b = by_times[t]
        assert b.n + sum(x.n for x in row if x.recency == "file") == sum(x.n for x in row), t
        assert b.defender == [sum(x.defender[i] for x in cells) for i in (0, 1)], t
        assert b.before == [sum(x.before[i] for x in cells) for i in (0, 1)], t
        assert b.paired.n == sum(x.paired.n for x in cells if x.paired), t
    assert by_times[-3].n == sum(by_times[t].n for t in (1, 2, 3) if t in by_times)
    never = next(x for x in g.trained_pooled if (x.times, x.recency) == (0, "never"))
    assert by_times[0].model_dump(exclude={"times"}) == never.model_dump(exclude={"times", "recency"})
    alone = next(x for x in g.trained_recency if x.recency == "never")
    firsts = sum(b.first_met for r in g.rounds for b in r.trained if b.times == 0)
    assert by_times[0].first_met == never.first_met == alone.first_met == firsts > 0
    nevers = (by_times[0], never, alone)
    assert all(b.first_met == 0 for b in [*g.trained_pooled, *g.trained_recency, *g.trained_times]
               if not any(b is x for x in nevers))

    def answered(b) -> float:  # how many of the paired question-rounds the challenger answered
        return b.paired.n if b.paired.challenger_n is None else b.paired.challenger_n
    for t in (1, 2, 3):
        cells = [x for x in g.trained_pooled if x.times == t and x.recency != "file" and x.paired]
        if t in by_times and cells:
            b = by_times[t]
            assert answered(b) == sum(answered(x) for x in cells), t
            assert b.paired.challenger * answered(b) == pytest.approx(
                sum(x.paired.challenger * answered(x) for x in cells if x.paired.challenger is not None)), t


@needs_cache
def test_r183_paired_challenger_against_a_slow_recomputation() -> None:
    """Round 183's winner, buckets 0, 1 and -3: the challenger's pass share over the paired questions it answered,
    recomputed from the index by the page's rule and the control from ``controls``; first_met on the never bucket."""
    idx = _index(183)
    win = next(c for c in idx.challengers if c.role == "winner")
    ctl = RV.controls(183, idx)
    buckets = {b.times: b for b in win.trained} | {-3: win.trained_any}
    for t in (0, 1, -3):
        mine = [q for q in idx.questions if (key := _page_cell(idx, win, q)) is not None and key[1] != "file"
                and (q.trained_before >= 1 if t == -3 else q.trained_before == t)]
        paired = [q for q in mine if ctl[q.pos][1] and any(x in "PFC" for x in q.d)]
        answered = [win.letters[q.pos] for q in paired if win.letters[q.pos] in "PFC"]
        b = buckets[t]
        assert b.n == len(mine) and b.paired.n == len(paired), t
        assert b.paired.challenger == pytest.approx(answered.count("P") / len(answered)), t
        assert b.paired.challenger_n == (len(answered) if len(answered) != len(paired) else None), t
        assert b.first_met == (sum(not ctl[q.pos][1] for q in mine) if t == 0 else 0), t
    assert buckets[0].first_met == 102


@needs_cache
def test_first_met_on_the_never_bucket() -> None:
    """In every index, for every challenger: the never-trained bucket's first_met is n - paired.n, less the questions
    the defending model had answered before but not now (both samples errors: one or two in a few rounds); the cell
    (0, "never") carries the same, and no other bucket or cell any."""
    unanswered_in = set()
    for p in RV.index_paths():
        n = int(p.stem[1:])
        idx = _index(n)
        ctl = RV.controls(n, idx)
        for c in idx.challengers:
            never = next((b for b in c.trained if b.times == 0), None)
            if never is None:
                continue
            qs = [q for q in RV.scored_questions(idx, c, ctl) if not q.own and q.times == 0]
            unanswered = sum(bool(q.ctrl[1]) and not any(x in "PFC" for x in q.d) for q in qs)
            assert never.first_met == never.n - (never.paired.n if never.paired else 0) - unanswered, (n, c.uid)
            if unanswered:
                unanswered_in.add(n)
            cell = next(x for x in c.trained_grid if (x.times, x.recency) == (0, "never"))
            assert cell.first_met == never.first_met, (n, c.uid)
            rest = [*c.trained, *c.trained_grid, *(x for x in (c.trained_file, c.trained_any) if x is not None)]
            assert all(b.first_met == 0 for b in rest if b is not never and b is not cell), (n, c.uid)
    assert unanswered_in == {139, 141, 151, 158, 160, 176, 177, 181, 185}  # elsewhere first_met == n - paired.n
