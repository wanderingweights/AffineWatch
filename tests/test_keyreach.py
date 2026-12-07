"""Tests for affinewatch.keyreach: has any model reached the answer key of a consensus-wrong question?

The synthetic tests feed made-up rounds to the pure counting functions and always run. The real-data tests read the
cached round files of rounds 132 to 185 (closed when the numbers were written down) and skip when they are absent;
the built-output tests read dist/data and skip when it is absent or fixture data.
"""

from __future__ import annotations

import ast
from collections import Counter
from pathlib import Path

import orjson
import pytest

from affinewatch import build, config, questions, store
from affinewatch import keyreach as K
from affinewatch.judge import run as judge_run
from affinewatch.judge.schema import FailureRow, FailureSummary, FormRuling, JudgeSummary, QuestionVerdict
from affinewatch.models import BatchSummary, ConsensusWrong, Core, KeyReach, QuestionFile, source_group

REACH_FIELDS = {"key_reached", "reach_passes", "reach_tries", "reach_entries", "reach_entries_tried",
                "reach_model_passes", "reach_model_tries", "reach_rounds", "reached_by"}
STATES = {"in use", "withdrawn", "retired"}
REAL_FIRST, REAL_LAST = 132, 185


def draw(n: int, task_ids: list[str], head: list[str] | None = None, entries: dict[int, str] | None = None,
         winner_uid: int | None = None, anchors: list[str] | None = None) -> store.Draw:
    """A made-up round. ``entries`` maps uid -> its one outcome string, in queue order."""
    entries = entries or {}
    aset = set(anchors or [])
    uids = list(entries)
    return store.Draw(
        round=n, outcome="applied" if winner_uid is not None else "null", task_ids=task_ids,
        weights=[1.0] * len(task_ids), anchor_ids=sorted(aset),
        gate_positions=[i for i, t in enumerate(task_ids) if t not in aset],
        anchor_positions=[i for i, t in enumerate(task_ids) if t in aset],
        head=head or [], winner_uid=winner_uid, winner=entries.get(winner_uid) if winner_uid is not None else None,
        entries={q: entries[u] for q, u in enumerate(uids)},
        entry_samples={q: [entries[u]] for q, u in enumerate(uids)}, entry_uid=dict(enumerate(uids)),
        entry_status={q: "winner" if u == winner_uid else "lost" for q, u in enumerate(uids)},
    )


def view(n: int, task_ids: list[str], retest: list[str] | None = None, drift: dict[int, float] | None = None,
         **kw) -> K.RoundView:
    return K.RoundView(draw=draw(n, task_ids, **kw), retest=retest or [], drift=drift or {})


def row(qid: str = "dapo:1") -> ConsensusWrong:
    return ConsensusWrong(qid=qid, group=source_group(qid), key="48", consensus_answer="8", share=0.9, n_rollouts=16,
                          state="in use")


def one(views: list[K.RoundView], untrusted: set[tuple[int, int]] | None = None, qid: str = "dapo:1") -> ConsensusWrong:
    return K.enrich_from([row(qid)], views, untrusted or set())[0]


def summary(n: int, uid: int, keys: float = 0.006, recite: float = 0.0001) -> BatchSummary:
    """A crowned training file summary with only the key and copied-text readings set."""
    return BatchSummary(round=n, uid=uid, hotkey="h", version="affine-batch-v4", n_prompts=1, n_rows=1, n_sft=0,
                        unmapped=0, pool_coverage=0.0, mix={}, miner_share=0.0, solve_rate_hist=[0] * 10,
                        chars_median=1.0, chars_p90=1.0, test_overlap=0, key_exposure_test=keys, recite_share=recite,
                        recite_share_incl_own=recite, recite_rows_foreign=0, recite_max_row_share=0.0,
                        foreign_key_rows=0, broken_trained=0, broken_trained_share=0.0)


# ---------------------------------------------------------------------------------------------------------------
# Synthetic rounds


def test_passed_only_by_an_entry() -> None:
    r = one([view(10, ["dapo:2", "dapo:1"], head=["PF", "PF"], entries={7: "FP", 8: "PF"})])
    assert r.key_reached
    assert (r.reach_passes, r.reach_tries) == (1, 4)
    assert (r.reach_entries, r.reach_entries_tried) == (1, 2)
    assert (r.reach_model_passes, r.reach_model_tries) == (0, 2)
    assert r.reach_rounds == 1
    assert r.reached_by == [KeyReach(round=10, role="entry", uid=7, passes=1)]


def test_crowned_entry_is_counted_once() -> None:
    d = view(10, ["dapo:1"], head=["F", "F"], entries={7: "F", 9: "P"}, winner_uid=9)
    assert d.draw.winner == "P"  # the crowned entry's string is also the round's winner string
    r = one([d])
    assert (r.reach_passes, r.reach_tries) == (1, 4)
    assert (r.reach_entries, r.reach_entries_tried) == (1, 2)
    assert r.reached_by == [KeyReach(round=10, role="crowned_entry", uid=9, passes=1)]


def test_passed_only_by_the_model() -> None:
    views = [view(10, ["dapo:2", "dapo:1"], head=["FP", "FP"], entries={7: "FF"}),
             view(11, ["dapo:1"], head=["F", "P"])]
    r = one(views)
    assert r.key_reached
    assert (r.reach_passes, r.reach_tries) == (3, 5)
    assert (r.reach_model_passes, r.reach_model_tries) == (3, 4)
    assert (r.reach_entries, r.reach_entries_tried) == (0, 1)
    assert r.reach_rounds == 2
    assert r.reached_by == [KeyReach(round=11, role="model", passes=1), KeyReach(round=10, role="model", passes=2)]


def test_passed_only_by_the_retest_model() -> None:
    views = [view(10, ["dapo:1"], head=["F", "F"], retest=["P", "C"], entries={7: "F"})]
    r = one(views)
    assert r.key_reached
    assert (r.reach_passes, r.reach_tries) == (1, 5)  # the retest model's answers count in the totals
    assert (r.reach_model_passes, r.reach_model_tries) == (0, 2)  # the model's own samples only
    assert r.reach_entries == 0
    assert r.reached_by == [KeyReach(round=10, role="retest_model", passes=1)]
    t = K.tally(views, {"dapo:1"}, set())["dapo:1"]
    assert (t.passes["retest_model"], t.tries["retest_model"]) == (1, 2)


def test_never_reached() -> None:
    views = [view(10, ["dapo:1"], head=["F", "C"], entries={7: "F"}), view(11, ["dapo:3"], head=["P", "P"])]
    r = one(views)
    assert not r.key_reached
    assert (r.reach_passes, r.reach_tries, r.reach_rounds) == (0, 3, 1)
    assert r.reached_by == []
    never_drawn = one(views, qid="dapo:9")
    assert (never_drawn.key_reached, never_drawn.reach_tries, never_drawn.reach_rounds) == (False, 0, 0)


def test_anchor_position_counts_like_any_other() -> None:
    v = view(10, ["dapo:2", "dapo:1"], head=["PP", "FF"], entries={7: "FP"}, anchors=["dapo:1"])
    assert v.draw.anchor_positions == [1]
    r = one([v])
    assert (r.reach_passes, r.reach_tries) == (2, 3)
    assert [(x.role, x.passes) for x in r.reached_by] == [("entry", 1), ("model", 1)]


def test_errors_and_not_run_are_not_tries() -> None:
    assert K.letters(["PFCE-x"], range(6)) == "PFC"
    # E and - are not answers, and neither is a string too short for the position
    views = [view(10, ["dapo:2", "dapo:1"], head=["PE", "P-"], retest=["F"], entries={7: "FE", 8: "P"})]
    r = one(views)
    assert (r.key_reached, r.reach_passes, r.reach_tries, r.reach_entries_tried) == (False, 0, 0, 0)
    assert r.reach_rounds == 1


def test_untrusted_entry_is_ignored() -> None:
    views = [view(10, ["dapo:1"], head=["F", "F"], entries={7: "P", 8: "F"}, winner_uid=7)]
    assert one(views).key_reached
    r = one(views, untrusted={(10, 7)})
    assert not r.key_reached
    assert (r.reach_passes, r.reach_tries) == (0, 3)  # its try is gone too
    assert (r.reach_entries, r.reach_entries_tried) == (0, 1)
    assert r.reached_by == []
    later = one(views + [view(11, ["dapo:1"], head=["F", "F"], entries={7: "P"})], untrusted={(10, 7)})
    assert later.reached_by == [KeyReach(round=11, role="entry", uid=7, passes=1)]  # (round, uid): other rounds count


def test_examples_are_capped_and_ordered() -> None:
    views = [view(10, ["dapo:1"], head=["P", "F"], retest=["P", "F"], entries={1: "P", 2: "P"}, winner_uid=1),
             view(11, ["dapo:1"], head=["P", "P"], retest=["P", "P"], entries={3: "P", 4: "P"}, winner_uid=4),
             view(12, ["dapo:1"], head=["P", "F"], entries={5: "P", 6: "F"})]
    r = one(views)
    assert len(r.reached_by) == K.MAX_EXAMPLES == 5
    assert [(x.round, x.role, x.uid) for x in r.reached_by] == [
        (11, "crowned_entry", 4), (10, "crowned_entry", 1), (12, "entry", 5), (11, "entry", 3), (10, "entry", 2)]
    assert (r.reach_passes, r.reach_tries) == (12, 16)  # the cap trims the examples, never the counts
    assert (r.reach_entries, r.reach_entries_tried) == (5, 6)
    assert (r.reach_model_passes, r.reach_model_tries) == (4, 6)
    every = K.examples(K.tally(views, {"dapo:1"}, set())["dapo:1"].reaches, limit=99)
    assert [(x.round, x.role, x.passes) for x in every[5:]] == [
        (12, "model", 1), (11, "model", 2), (10, "model", 1), (11, "retest_model", 2), (10, "retest_model", 1)]


def test_window_skips_rounds_without_a_draw_or_a_readable_file(monkeypatch: pytest.MonkeyPatch,
                                                               tmp_path: Path) -> None:
    draws = {20: draw(20, ["dapo:1"], head=["F", "F"], entries={7: "P", 8: "F"}),
             22: draw(22, ["dapo:1"], head=["F", "F"], entries={8: "P"})}
    files = {20: {"parent_outcomes": ["F", "F"], "entries": [{"uid": 7, "kl_tok": 0.3}, {"uid": 8, "kl_tok": 0.01}]},
             21: {}, 22: {"parent_outcomes": None, "entries": [{"uid": 8, "kl_tok": 0.02}]}}

    def fake_round(n: int) -> dict:
        if n == 23:
            raise FileNotFoundError("not cached")
        if n == 24:
            raise ValueError("unreadable")
        return files[n]

    def fake_draw(n: int) -> store.Draw | None:
        fake_round(n)
        return draws.get(n)  # 21: a round without a draw

    monkeypatch.setattr(config, "window_start", lambda: 19)  # 19: before the first cached round
    monkeypatch.setattr(store, "latest_round", lambda: 24)
    monkeypatch.setattr(store, "round", lambda n: files[n] if n in files else fake_round(n))
    monkeypatch.setattr(store, "draw", lambda n: None if n == 19 else fake_draw(n))
    monkeypatch.setattr(K, "drift_cap", lambda: 0.25)
    monkeypatch.setattr(K, "BATCH_DIR", tmp_path)
    monkeypatch.setattr(K, "latest_pool", lambda: None)  # no pool known: the stored state stays
    views = K.window_rounds()
    assert [v.draw.round for v in views] == [20, 22]
    assert views[0].retest == ["F", "F"] and views[0].drift == {7: 0.3, 8: 0.01}
    assert views[1].retest == []
    assert K.untrusted_entries() == {(20, 7)}  # drift above the cap
    r = K.enrich([row()])[0]
    assert r.reached_by == [KeyReach(round=22, role="entry", uid=8, passes=1)]
    assert (r.reach_rounds, r.reach_passes, r.reach_tries, r.reach_entries_tried) == (2, 1, 8, 2)
    assert r.state == "in use"


def test_untrusted_entries_from_drift_and_crowned_files(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    for b in (summary(10, 7, keys=0.5), summary(11, 3, recite=0.06), summary(12, 4)):
        (tmp_path / f"{config.round_id(b.round)}.json").write_bytes(b.model_dump_json().encode())
    monkeypatch.setattr(K, "BATCH_DIR", tmp_path)
    monkeypatch.setattr(K, "drift_cap", lambda: 0.25)
    assert K.exposed_crowns() == {(10, 7), (11, 3)}
    views = [view(12, ["dapo:1"], drift={4: 0.25, 5: 0.26, 6: 0.01})]
    assert K.untrusted_entries(views) == {(10, 7), (11, 3), (12, 5)}  # above the cap only, not at it


def test_drift_cap_is_the_builds() -> None:
    assert K.drift_cap() == build.drift_lines()[1]


def test_enrich_never_fails(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    def broken() -> list[K.RoundView]:
        raise RuntimeError("disk gone")

    monkeypatch.setattr(K, "latest_pool", broken)
    monkeypatch.setattr(K, "window_rounds", broken)
    rows = [row()]
    assert K.enrich(rows) == rows  # both parts failed: the stored state and no counts
    err = capsys.readouterr().err.splitlines()
    assert len(err) == 2 and all(e.startswith("keyreach:") and "disk gone" in e for e in err)
    assert K.question_states(JudgeSummary(suspects=[QuestionVerdict(qid="dapo:1", task="suspect")])) == {}
    assert len(capsys.readouterr().err.splitlines()) == 1


# ---------------------------------------------------------------------------------------------------------------
# Pool state


def test_fresh_states_in_pool_removed_or_neither() -> None:
    wd = {"dapo:2": store.WithdrawnRow(id="dapo:2", reason="quality:ill_posed"),
          "dapo:4": store.WithdrawnRow(id="dapo:4", reason="quality:ambiguous")}
    stored = [row("dapo:1"), row("dapo:2"), row("dapo:3"), row("dapo:4"),
              row("dapo:5").model_copy(update={"state": "withdrawn", "withdrawn_reason": "quality:old"})]
    out = K.fresh_states(stored, frozenset({"dapo:1", "dapo:4", "dapo:5"}), wd)
    assert [(r.qid, r.state, r.withdrawn_reason) for r in out] == [
        ("dapo:1", "in use", None), ("dapo:2", "withdrawn", "quality:ill_posed"), ("dapo:3", "retired", None),
        ("dapo:4", "in use", "quality:ambiguous"),  # in the pool comes first; the list's reason is kept
        ("dapo:5", "in use", None)]  # back in the pool and off the list
    keep = {"state", "withdrawn_reason"}
    assert [r.model_dump(exclude=keep) for r in out] == [r.model_dump(exclude=keep) for r in stored]


def test_no_pool_leaves_the_states_unchanged(monkeypatch: pytest.MonkeyPatch) -> None:
    stored = [row("dapo:2")]
    assert K.fresh_states(stored, None, {"dapo:2": store.WithdrawnRow(id="dapo:2", reason="x")}) == stored
    monkeypatch.setattr(store, "rounds", lambda start=None: [1, 2])
    monkeypatch.setattr(store, "active", lambda n: None)
    assert K.latest_pool() is None
    assert K.question_states(JudgeSummary(suspects=[QuestionVerdict(qid="dapo:2", task="suspect")])) == {}


def test_latest_pool_is_the_newest_round_that_has_one(monkeypatch: pytest.MonkeyPatch) -> None:
    pools = {1: frozenset({"a"}), 2: frozenset({"b"}), 3: frozenset(), 4: None}

    def active(n: int) -> frozenset[str] | None:
        if n == 5:
            raise ValueError("unreadable")
        return pools[n]

    monkeypatch.setattr(store, "rounds", lambda start=None: [1, 2, 3, 4, 5])
    monkeypatch.setattr(store, "active", active)
    assert K.latest_pool() == frozenset({"b"})  # 5 unreadable, 4 without a pool, 3 empty


def test_question_states_cover_every_id_the_judge_data_names(monkeypatch: pytest.MonkeyPatch) -> None:
    judge = JudgeSummary(
        suspects=[QuestionVerdict(qid="dapo:1", task="suspect", origin="consensus"),
                  QuestionVerdict(qid="gen:2", task="suspect", origin="failure")],
        audit_recent=[QuestionVerdict(qid="math:3")], form_rulings=[FormRuling(qid="dapo:4")],
        failures=FailureSummary(questions=[FailureRow(qid="gen:5")], examples={"slip": ["gen:6", "gen:5"]}))
    assert K.judge_qids(judge) == {"dapo:1", "gen:2", "math:3", "dapo:4", "gen:5", "gen:6"}
    assert K.judge_qids(judge.model_copy(update={"failures": None})) == {"dapo:1", "gen:2", "math:3", "dapo:4"}
    monkeypatch.setattr(K, "latest_pool", lambda: frozenset({"dapo:1", "gen:5"}))
    monkeypatch.setattr(store, "withdrawn", lambda: {"gen:2": store.WithdrawnRow(id="gen:2", reason="x")})
    states = K.question_states(judge)
    assert states == {"dapo:1": "in use", "dapo:4": "retired", "gen:2": "withdrawn", "gen:5": "in use",
                      "gen:6": "retired", "math:3": "retired"}
    assert list(states) == sorted(states)
    assert K.question_states(None) == {}


def test_no_import_of_build_or_questions() -> None:
    tree = ast.parse(Path(K.__file__).read_text())
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            names |= {node.module or ""} | {a.name for a in node.names}
        elif isinstance(node, ast.Import):
            names |= {a.name for a in node.names}
    assert not names & {"build", "questions", "affinewatch.build", "affinewatch.questions"}


# ---------------------------------------------------------------------------------------------------------------
# Real data


@pytest.fixture(scope="module")
def real_views() -> list[K.RoundView]:
    latest = store.latest_round()
    if latest is None or latest < REAL_LAST or not any(K.BATCH_DIR.glob("r*.json")):
        pytest.skip("cached round files or crowned training file summaries are absent")
    return [v for n in range(REAL_FIRST, REAL_LAST + 1) if (v := K.read_round(n)) is not None]


def test_real_untrusted_entries(real_views: list[K.RoundView]) -> None:
    got = {x for x in K.untrusted_entries(real_views) if x[0] <= REAL_LAST}
    assert got == {(144, 523), (149, 678), (163, 829)}  # crowned files over the alarm line; 829 is also over the cap


def test_real_dapo_12144(real_views: list[K.RoundView]) -> None:
    untrusted = K.untrusted_entries(real_views)
    t = K.tally(real_views, {"dapo:12144"}, untrusted)["dapo:12144"]
    assert (t.passes["retest_model"], t.tries["retest_model"]) == (5, 16)
    r = K.enrich_from([row("dapo:12144")], real_views, untrusted)[0]
    assert r.key_reached
    assert (r.reach_passes, r.reach_tries) == (30, 122)
    assert (r.reach_entries, r.reach_entries_tried) == (20, 74)
    assert (r.reach_model_passes, r.reach_model_tries) == (5, 32)  # the model's own samples only
    assert r.reach_rounds == 17
    crowned = {(x.round, x.uid) for x in r.reached_by if x.role == "crowned_entry"}
    assert {(171, 903), (173, 122)} <= crowned
    trusting = K.enrich_from([row("dapo:12144")], real_views, set())[0]  # round 163's crowned entry passed it too
    assert (trusting.reach_passes, trusting.reach_entries, trusting.reach_entries_tried) == (31, 21, 75)


def test_real_gen_4035_reached_only_by_the_retest_model(real_views: list[K.RoundView]) -> None:
    r = K.enrich_from([row("gen:4035")], real_views, K.untrusted_entries(real_views))[0]
    assert r.key_reached
    assert (r.reach_passes, r.reach_tries, r.reach_rounds) == (2, 67, 8)
    assert (r.reach_model_passes, r.reach_model_tries) == (0, 16)
    assert (r.reach_entries, r.reach_entries_tried) == (0, 39)
    assert r.reached_by == [KeyReach(round=177, role="retest_model", passes=1),
                            KeyReach(round=145, role="retest_model", passes=1)]


def test_real_states_match_a_direct_count() -> None:
    path = config.DERIVED / "consensus_wrong.json"
    pool = next((p for n in reversed(store.rounds()) if (p := store.active(n))), None)
    if not path.exists() or pool is None:
        pytest.skip("no consensus-wrong rows or no cached active pool")
    rows = [ConsensusWrong.model_validate(x) for x in orjson.loads(path.read_bytes())]
    wd = store.withdrawn()
    out = K.enrich(rows)
    got = Counter(r.state for r in out)
    assert got["in use"] == sum(r.qid in pool for r in rows)  # counted directly, so a refresh cannot break it
    assert got["withdrawn"] == sum(r.qid not in pool and r.qid in wd for r in rows)
    assert got["in use"] + got["withdrawn"] + got["retired"] == len(rows)
    assert all(r.withdrawn_reason == (wd[r.qid].reason if r.qid in wd else None) for r in out)


def test_real_question_states_cover_the_judge_data() -> None:
    judge = judge_run.load_summary()
    if judge is None:
        pytest.skip("no judge summary (derived/judge.json)")
    states = K.question_states(judge)
    ids = {v.qid for v in [*judge.suspects, *judge.audit_recent]} | {f.qid for f in judge.form_rulings}
    if judge.failures is not None:
        ids |= {f.qid for f in judge.failures.questions} | {q for qs in judge.failures.examples.values() for q in qs}
    assert set(states) == ids - {""} and {v.qid for v in judge.suspects} <= set(states)
    assert set(states.values()) <= STATES
    agreed = [v for v in judge.suspects if v.key_ruling == "key_wrong" and v.status == "agreed"]
    in_use = Counter(v.origin for v in agreed if states[v.qid] == "in use")
    print(f"\nagreed wrong keys still in use: {in_use['consensus']} from the list, {in_use['failure']} from failures "
          f"(of {len(agreed)} agreed); map {len(states)}: {dict(Counter(states.values()))}")


# ---------------------------------------------------------------------------------------------------------------
# Built output (after `python3 -m affinewatch build`; the cards after `python3 -m affinewatch.questions`)


def _check_row(x: dict) -> None:
    assert REACH_FIELDS <= set(x), x.get("qid")
    assert x["state"] in STATES
    assert x["key_reached"] == (x["reach_passes"] > 0)
    assert 0 <= x["reach_passes"] <= x["reach_tries"]
    assert 0 <= x["reach_entries"] <= x["reach_entries_tried"]
    assert x["reach_model_passes"] <= min(x["reach_model_tries"], x["reach_passes"])
    reached = [KeyReach.model_validate(k) for k in x["reached_by"]]
    assert len(reached) <= K.MAX_EXAMPLES and bool(reached) == x["key_reached"]
    assert reached == K.examples(reached) and all(k.passes >= 1 for k in reached)  # listed only where it passed


def _check_12144(x: dict) -> None:
    assert x["key_reached"] and x["reach_passes"] >= 30 and x["reach_tries"] >= 122
    assert x["reach_entries"] >= 20 and x["reach_entries_tried"] >= 74 and x["reach_rounds"] >= 17
    assert x["reach_model_passes"] >= 5 and x["reach_model_tries"] >= 32
    assert {(171, 903), (173, 122)} <= {(k["round"], k["uid"]) for k in x["reached_by"] if k["role"] == "crowned_entry"}


def test_built_core_rows_carry_the_fields() -> None:
    path = config.DIST / "data" / "core.json"
    if not path.exists():
        pytest.skip("dist/data/core.json is absent; run `python3 -m affinewatch build`")
    raw = orjson.loads(path.read_bytes())
    core = Core.model_validate(raw)
    if any(n.startswith("FIXTURE:") for n in core.meta.notes) or not raw["consensus_wrong"]:
        pytest.skip("fixture data, or no consensus-wrong rows")
    for x in raw["consensus_wrong"]:
        _check_row(x)
    assert any(x["reach_rounds"] > 0 for x in raw["consensus_wrong"])
    by_id = {x["qid"]: x for x in raw["consensus_wrong"]}
    if "dapo:12144" in by_id:
        _check_12144(by_id["dapo:12144"])
    assert "question_states" in raw
    if core.judge is not None:
        assert set(core.question_states) == K.judge_qids(core.judge)
        assert set(core.question_states.values()) <= STATES


def test_card_carries_the_fields() -> None:
    path = questions.card_path("dapo:12144")
    if not path.exists():
        pytest.skip("the card of dapo:12144 is not written")
    raw = orjson.loads(path.read_bytes())
    QuestionFile.model_validate(raw)
    assert raw["consensus"] is not None
    _check_row(raw["consensus"])
    _check_12144(raw["consensus"])
