"""Tests for affinewatch.questions, offline from the written cards (skipped when dist/data/q/ is absent)."""

from __future__ import annotations

from collections import Counter

import orjson
import pytest

from affinewatch import catalog as catalog_mod
from affinewatch import config, fulltext, rollouts, store
from affinewatch import questions as Q
from affinewatch.models import EntryShard, QuestionFile, Shard


@pytest.fixture(scope="module", autouse=True)
def _cards_present() -> None:
    if not (Q.q_root() / "index.json").exists():
        pytest.skip("dist/data/q/ not written yet")


def card(qid: str) -> QuestionFile:
    p = Q.card_path(qid)
    assert p.exists(), qid
    return QuestionFile.model_validate_json(p.read_bytes())


def test_path_scheme() -> None:
    assert Q.card_rel("dapo:8337") == "q/dapo/8337.json"
    assert Q.card_path("gen:12") == config.DIST / "data" / "q" / "gen" / "12.json"


def test_dapo_8337() -> None:
    c = card("dapo:8337")
    assert c.text and c.key == "11"
    assert c.consensus is not None and c.consensus.consensus_answer == "7"
    head = [a for a in c.answers if a.role == "head"]
    assert len(head) >= 14
    assert sum(rollouts.norm_answer(a.extracted) == "7" for a in head) >= 14
    keep = fulltext.keep_rounds()
    for a in head:
        if a.round in keep and fulltext.has_marker(a.round, "head"):
            assert a.full and (config.DIST / "data" / a.full).exists()
    rounds = [a.round for a in c.answers]
    assert rounds == sorted(rounds, reverse=True)
    assert set(c.transcript_rounds) >= {a.round for a in c.answers if a.role != "entry"}


def _ids_shown() -> set[str]:
    ids: set[str] = set()
    cw = config.DERIVED / "consensus_wrong.json"
    if cw.exists():
        ids |= {x["qid"] for x in orjson.loads(cw.read_bytes())}
    ids |= {a.id for a in store.audit_rows()}
    for sub in ("train_rows", "test_rows"):
        for p in (config.DERIVED / sub).glob("r*.json"):
            s = Shard.model_validate_json(p.read_bytes())
            ids |= set(s.questions)
            ids |= {r.qid for r in s.test_rows} | {r.qid for r in s.train_rows if r.qid}
    for p in (config.DERIVED / "entry").glob("r*_u*.json"):
        ids |= {q.qid for q in EntryShard.model_validate_json(p.read_bytes()).questions}
    cat = catalog_mod.load_catalog()
    for n in (144, 149, 163):
        b = store.batch(n)
        if b is not None:
            ids |= catalog_mod.batch_prompt_ids(b, cat)
    return ids


def test_every_linked_id_has_a_card() -> None:
    ids = _ids_shown()
    assert len(ids) > 1000
    missing = [q for q in ids if not Q.card_path(q).exists()]
    assert not missing, missing[:10]
    for qid in sorted(ids)[::97]:  # a spread sample is fully parsed
        c = card(qid)
        assert c.text and c.key


def test_answer_counts_match_facts() -> None:
    rounds = rollouts.facts_rounds()
    if not rounds:
        pytest.skip("no rollout facts")
    counts: Counter[str] = Counter()
    for n in rounds:
        counts.update(f.qid for f in rollouts.read_facts(n))
    picks = ["dapo:8337"] + [q for q, _ in counts.most_common(400)[::200]]
    for qid in picks:
        c = card(qid)
        assert sum(a.role in ("head", "winner") for a in c.answers) == counts[qid], qid


def test_idle_run_writes_nothing() -> None:
    Q.derive()  # catches up on anything a live refresh changed
    rep = Q.derive()
    assert rep.written == 0
    idx = Q.QIndex.model_validate_json((Q.q_root() / "index.json").read_bytes())
    assert idx.cards >= 30_000 and idx.with_answers > 0
