"""Generator metrics against real data."""

from __future__ import annotations

import orjson
import pytest

from affinewatch import catalog, config, fetch, generator, store
from affinewatch.models import GeneratorSummary

pytestmark = pytest.mark.skipif(not fetch.cache_path(config.GEN_ACCEPTED).exists(),
                                reason="cache not populated; run `python3 -m affinewatch refresh`")


@pytest.fixture(scope="module")
def cat() -> catalog.Catalog:
    return catalog.load_catalog()


@pytest.fixture(scope="module")
def summ() -> GeneratorSummary:
    return generator.summary()


@pytest.fixture(scope="module")
def bat() -> generator.GeneratorBatches:
    return generator.batches()


def test_every_miner_question_has_a_submitter(cat: catalog.Catalog) -> None:
    miner = [q for q in cat.values() if q.group == "miner"]
    assert len(miner) >= 8444
    assert all(q.submitter_hotkey for q in miner)


def test_5c4_family_counts() -> None:
    rows = list(store.iter_accepted())
    hotkeys = {r["hotkey"] for r in rows}
    fam = {h for h in hotkeys if h.startswith("5C4")}
    assert len(hotkeys) >= 1003 and len(fam) >= 144
    assert len(rows) >= 13659
    assert sum(r["hotkey"] in fam for r in rows) >= 2152


def test_5c4_detected_as_family(summ: GeneratorSummary) -> None:
    labels = {f.family for f in summ.families}
    assert "5C4…" in labels
    fam = next(f for f in summ.families if f.family == "5C4…")
    assert fam.hotkeys >= 144 and fam.accepted_tasks >= 2152
    assert 0.06 < fam.payout_share < 0.08
    assert fam.pool_questions > 0
    assert summ.top_family_share_payout == max(f.payout_share for f in summ.families)
    assert summ.families == sorted(summ.families, key=lambda f: -f.accepted_tasks)
    assert generator.family_of("5C4" + "x" * 45) == "5C4…"
    assert generator.family_of("5Fx" + "y" * 45) is None
    assert generator.family_of(None) is None


def test_family_rule_needs_both_conditions() -> None:
    many = {f"5A{i:x}{j}" + "x" * 44 for i in range(16) for j in range(2)}  # 16 prefixes of 2 hotkeys
    assert generator.detect_families(many) == {}
    spiked = many | {"5Zzz" + str(i) + "x" * 40 for i in range(30)}
    fam = generator.detect_families(spiked)
    assert set(fam.values()) == {"5Zz…"} and len(fam) == 30
    few = many | {"5Zzz" + str(i) + "x" * 40 for i in range(10)}  # enough over the median, but under 20
    assert generator.detect_families(few) == {}


def test_epoch_20261128T2000Z(summ: GeneratorSummary) -> None:
    e = next(e for e in summ.epochs if e.epoch == "20261128T2000Z")
    assert (e.tasks, e.accepted, e.broken, e.nulled, e.admitted) == (1713, 254, 34, 53, 0)
    assert e.closed_at == 1795896000
    assert e.hotkeys > 0


def test_epochs_skip_void_and_order(summ: GeneratorSummary) -> None:
    ids = [e.epoch for e in summ.epochs]
    assert ids == sorted(ids)
    assert "20261125T0400Z" not in ids  # no results published
    assert next(e for e in summ.epochs if e.epoch == "20261120T0400Z").admitted is None


def test_pool_and_withdrawn(summ: GeneratorSummary, cat: catalog.Catalog) -> None:
    pool = generator.latest_pool()
    assert summ.pool_miner_questions == sum(1 for q in pool if cat[q].group == "miner") > 0
    assert sum(summ.pool_by_origin.values()) == summ.pool_miner_questions
    assert sum(summ.sidelined_by_category.values()) == sum(1 for _ in store.iter_sidelined())
    assert all(not k.startswith("quality:") for k in summ.withdrawn_by_reason)
    assert sum(summ.withdrawn_by_reason.values()) == sum(1 for q in cat.values() if q.group == "miner" and q.withdrawn_reason)
    assert 0 < summ.top_family_share_accepted < 1


def test_r181_miner_prompts(bat: generator.GeneratorBatches) -> None:
    c = next(c for c in bat.crowns if c.round == 181)
    assert c.miner_prompts == 70
    assert c.distinct_submitters <= c.miner_prompts and c.top_submitter_count >= 1


def test_crowns_cover_every_batch_and_self_submission_is_rare(bat: generator.GeneratorBatches) -> None:
    assert [c.round for c in bat.crowns] == store.batch_rounds()
    # The spec expected none. The data has exactly two crowns that trained on one question their own hotkey submitted.
    selfs = {c.round: c.self_submitted for c in bat.crowns if c.self_submitted}
    assert selfs == {133: 1, 138: 1}
    assert all(c.family_submitted == 0 for c in bat.crowns)


def test_worst_submitters(bat: generator.GeneratorBatches) -> None:
    w = bat.worst_submitters
    assert len(w) == 10
    assert all(r.questions >= 20 and len(r.hotkey) == 8 for r in w)
    assert [r.share for r in w] == sorted((r.share for r in w), reverse=True)


def test_derive_writes_files() -> None:
    generator.derive()
    s = GeneratorSummary.model_validate(orjson.loads((config.DERIVED / "generator.json").read_bytes()))
    b = generator.GeneratorBatches.model_validate(orjson.loads((config.DERIVED / "generator_batches.json").read_bytes()))
    assert s.families and b.families and set(b.families.values()) == {f.family for f in s.families}
