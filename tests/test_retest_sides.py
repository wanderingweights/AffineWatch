"""Tests for store.retest_sides: which of a retest's two sets of sample strings is the model with the crown folded in.

A round that retests the previous crown holds the defending model's samples in ``null_outcomes`` and the other
model's in ``parent_outcomes``. Up to the retest in round 174 a crown was merged at once, so the defending model was
the new one; from the retest in round 176 (of round 175's crown, the first merged only after a passed retest) the
defending model is the old one and ``parent_outcomes`` is the new one. With the roles right, the retest's gain
recomputed from the strings (new minus old, the round estimator over the gate draw with the draw's weights) is the
published ``confirmation.delta``.

The synthetic tests always run. The real-data tests read every cached round that retests a crown and skip when the
cache stops before round 184 (the newest retest when these numbers were written down).
"""

from __future__ import annotations

from collections.abc import Collection

import pytest
from pydantic import BaseModel

from affinewatch import catalog, estimator, store

TOLERANCE = 0.004  # 0.4 points
LAST_CROWN_MERGED_AT_ONCE, FIRST_CROWN_MERGED_AFTER_RETEST = 173, 175
REAL_LAST = 184

NULL = {"box-0": ["PFP", "PPF"]}
PARENT = ["FFP", "PFF"]


def made_up(**keys) -> dict:
    """A made-up round 11 that retests round 10's crown, which was merged at once; ``keys`` replace top-level keys."""
    return {"head_version_id": "v-crowned", "null_outcomes": NULL, "parent_outcomes": PARENT,
            "confirmation": {"pending_round_id": "r000010", "parent_version_id": "v-before"}, **keys}


def without(key: str) -> dict:
    return {k: v for k, v in made_up().items() if k != key}


def sides_of(monkeypatch: pytest.MonkeyPatch, r: dict) -> store.RetestSides | None:
    monkeypatch.setattr(store, "round", lambda n: r)
    return store.retest_sides(11)


# ---------------------------------------------------------------------------------------------------------------
# Synthetic rounds


def test_merged_at_once_the_defending_model_is_the_new_one(monkeypatch: pytest.MonkeyPatch) -> None:
    assert sides_of(monkeypatch, made_up()) == store.RetestSides(
        round=11, crown_round=10, rule="merged_at_once", new=["PFP", "PPF"], old=["FFP", "PFF"])


def test_merge_after_retest_parent_outcomes_are_the_new_model(monkeypatch: pytest.MonkeyPatch) -> None:
    assert sides_of(monkeypatch, made_up(head_version_id="v-before")) == store.RetestSides(
        round=11, crown_round=10, rule="merge_after_retest", new=["FFP", "PFF"], old=["PFP", "PPF"])


def test_null_outcomes_as_a_bare_list(monkeypatch: pytest.MonkeyPatch) -> None:
    s = sides_of(monkeypatch, made_up(null_outcomes=["PFP", "PPF"]))
    assert s is not None and s.new == ["PFP", "PPF"]


@pytest.mark.parametrize("r", [
    {},
    made_up(confirmation=None),
    made_up(confirmation={}),
    made_up(confirmation={"pending_round_id": None, "parent_version_id": "v-before"}),
], ids=["no_block", "null_block", "empty_block", "no_pending_crown"])
def test_none_when_the_round_retests_no_crown(monkeypatch: pytest.MonkeyPatch, r: dict) -> None:
    assert sides_of(monkeypatch, r) is None


@pytest.mark.parametrize("r", [
    without("parent_outcomes"),
    made_up(parent_outcomes=None),
    made_up(parent_outcomes=[]),
    without("null_outcomes"),
    made_up(null_outcomes={}),  # round 164: no result arrived
    made_up(null_outcomes={"box-0": []}),
], ids=["no_parent", "null_parent", "empty_parent", "no_null", "empty_null", "empty_box"])
def test_none_when_either_set_of_strings_is_missing(monkeypatch: pytest.MonkeyPatch, r: dict) -> None:
    assert sides_of(monkeypatch, r) is None


@pytest.mark.parametrize("r", [
    without("head_version_id"),
    made_up(confirmation={"pending_round_id": "r000010"}),
], ids=["no_head_version", "no_parent_version"])
def test_none_when_the_rule_cannot_be_read(monkeypatch: pytest.MonkeyPatch, r: dict) -> None:
    assert sides_of(monkeypatch, r) is None


# ---------------------------------------------------------------------------------------------------------------
# Real data


class Recomputed(BaseModel):
    """One retest, recomputed from its strings."""

    round: int
    crown_round: int
    rule: store.RetestRule
    gain: float  # new minus old
    swapped: float  # the same with the two sides swapped
    published: float  # confirmation.delta
    left_out: int | None  # the crown's training questions left out; None when its training file is not cached
    reported: int | None  # confirmation.excluded_training_prompts


def mean_pass(strings: list[str], i: int) -> float:
    return sum(s[i] == estimator.PASS for s in strings) / len(strings)


def gain(d: store.Draw, new: list[str], old: list[str], leave_out: Collection[str]) -> float:
    """The validator's retest delta: over the gate positions where no sample is missing, the new model's mean pass
    minus the old model's, weighted by ``draw.weights`` (``estimator.estimate``)."""
    pos = [i for i in d.gate_positions_not_in(leave_out)
           if all(i < len(s) and s[i] != estimator.NOT_RUN for s in (*new, *old))]
    return estimator.estimate([d.weights[i] for i in pos], [mean_pass(new, i) - mean_pass(old, i) for i in pos])[0]


def training_ids(crown: int, cat: catalog.Catalog) -> set[str] | None:
    """The crown's training questions as the validator's retest leaves them out: the prompts that map through the base
    catalog (``Catalog.base_id_for_prompt``, the mapping ``excluded_replayed`` replays). ``catalog.batch_prompt_ids``
    maps through the whole catalog and would also drop reserve questions the validator scored. None when the crowned
    file is not cached."""
    b = store.batch(crown)
    return None if b is None else {q for p in catalog.batch_prompts(b) if (q := cat.base_id_for_prompt(p)) is not None}


def recompute(cat: catalog.Catalog) -> list[Recomputed]:
    """Every cached retest with both sets of strings, oldest first."""
    out = []
    for n in store.all_rounds():
        s = store.retest_sides(n)
        d = store.draw(n)
        if s is None or d is None:
            continue
        c = store.round(n)["confirmation"]
        reported = c.get("excluded_training_prompts")
        ids = training_ids(s.crown_round, cat) if reported else set()
        out.append(Recomputed(round=n, crown_round=s.crown_round, rule=s.rule,
                              gain=gain(d, s.new, s.old, ids or ()), swapped=gain(d, s.old, s.new, ids or ()),
                              published=float(c["delta"]), left_out=None if ids is None else len(ids),
                              reported=reported))
    return out


@pytest.fixture(scope="module")
def real() -> list[Recomputed]:
    latest = store.latest_round()
    if latest is None or latest < REAL_LAST:
        pytest.skip("cached round files are absent")
    return recompute(catalog.load_catalog())


def test_real_recomputed_gain_is_the_published_one(real: list[Recomputed]) -> None:
    assert len(real) >= 26  # every retest from round 133 to 184 but round 164's, which has no strings
    assert {r.round: r.gain - r.published for r in real if abs(r.gain - r.published) > TOLERANCE} == {}


def test_real_swapped_roles_miss_every_retest_under_merge_after_retest(real: list[Recomputed]) -> None:
    later = [r for r in real if r.rule == "merge_after_retest"]
    assert len(later) >= 5
    assert [r.round for r in later if abs(r.swapped - r.published) <= TOLERANCE] == []  # each one would be caught


def test_real_rule_turns_with_round_175s_crown(real: list[Recomputed]) -> None:
    rule = {r.crown_round: r.rule for r in real}
    assert LAST_CROWN_MERGED_AT_ONCE in rule and FIRST_CROWN_MERGED_AFTER_RETEST in rule
    want = {c: "merged_at_once" if c <= LAST_CROWN_MERGED_AT_ONCE else "merge_after_retest" for c in rule}
    assert rule == want


def test_real_left_out_questions_are_the_reported_count(real: list[Recomputed]) -> None:
    known = [r for r in real if r.left_out is not None and r.reported is not None]
    assert known and all(r.left_out == r.reported for r in known)
