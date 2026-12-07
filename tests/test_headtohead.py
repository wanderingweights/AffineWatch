"""Tests for affinewatch.headtohead: the truth table shared with the page's copy (tests/data/headtohead_cases.json),
each kind against the validator's estimator, and the gain identity on real rounds (skipped when the cache is absent)."""

from __future__ import annotations

import math
import random
from pathlib import Path

import pytest
from pydantic import BaseModel, TypeAdapter

from affinewatch import estimator, store
from affinewatch import headtohead as H2H

CASES_PATH = Path(__file__).parent / "data" / "headtohead_cases.json"
LETTERS = ("P", "F", "C", "E", "-")


class Case(BaseModel):
    challenger: str
    defender: str
    kind: H2H.Kind | None


CASES = TypeAdapter(list[Case]).validate_json(CASES_PATH.read_bytes())


def _id(c: Case) -> str:
    return f"{c.challenger or 'empty'}_vs_{c.defender or 'empty'}"


def test_truth_table_covers_every_letter_pair() -> None:
    have = [(c.challenger, c.defender) for c in CASES]
    assert len(have) == len(set(have))
    defenders = list(LETTERS) + [a + b for a in LETTERS for b in LETTERS]
    assert {(c, d) for c in LETTERS for d in defenders} <= set(have)
    assert {("", d) for d in defenders} | {(c, "") for c in (*LETTERS, "")} <= set(have)


@pytest.mark.parametrize("case", CASES, ids=_id)
def test_truth_table(case: Case) -> None:
    assert H2H.kind(case.challenger, case.defender) == case.kind


def test_one_sample_is_the_old_rule() -> None:
    for c in CASES:
        if len(c.defender) == 1 and c.challenger not in ("", "-") and c.defender != "-":
            e, h = c.challenger == "P", c.defender == "P"
            assert c.kind == ("both_pass" if e and h else "gained" if e else "lost" if h else "both_fail")


def test_each_kind_is_the_validators_term() -> None:
    """On a one-question draw the validator's estimator gives exactly the kind's term. It scores no question with a
    letter missing; the kinds leave those out too, except a defender sample with no answer, which they skip."""
    for c in CASES:
        est = estimator.paired_est([0], [1.0], c.challenger, list(c.defender))
        if est is None:
            assert c.kind is None or ("-" in c.defender and c.challenger not in ("", "-")), _id(c)
            continue
        assert c.kind is not None, _id(c)
        half = "split_pass" if c.challenger == "P" else "split_fail"
        assert H2H.TERM[half if c.kind == "split" else c.kind] == est.delta, _id(c)


def test_counts_and_gain() -> None:
    c = H2H.counts([("P", "FF"), ("F", "PP"), ("P", "PF"), ("P", "FP"), ("E", "PC"), ("C", "PP"), ("F", "FF"),
                    ("P", "PP"), ("-", "PF"), ("P", "")])
    assert c == {"gained": 1, "lost": 2, "both_pass": 1, "both_fail": 1, "split": 3, "split_pass": 2, "split_fail": 1}
    assert tuple(c) == H2H.COUNT_KEYS and H2H.total(c) == 8
    assert H2H.gain(c) == pytest.approx((1 - 2 + 0.5 * (2 - 1)) / 8)
    empty = H2H.counts([])
    assert empty == dict.fromkeys(H2H.COUNT_KEYS, 0) and H2H.gain(empty) is None
    every = H2H.counts((x.challenger, x.defender) for x in CASES)
    assert H2H.total(every) == sum(x.kind is not None for x in CASES)
    assert every["split_pass"] + every["split_fail"] == every["split"]


# ---------------------------------------------------------------------------------------------------------
# Real rounds


def _draws() -> list[store.Draw]:
    out = [d for n in store.rounds() if (d := store.draw(n)) is not None and d.head]
    if not out:
        pytest.skip("no cached rounds with samples of the defending model")
    return out


def _scored(d: store.Draw, s: str) -> list[int]:
    """Gate positions the validator scores for outcome string ``s``: no letter missing."""
    return [i for i in d.gate_positions
            if all(i < len(x) and x[i] != estimator.NOT_RUN for x in (s, *d.head))]


def _counts(d: store.Draw, s: str, pos: list[int]) -> dict[str, int]:
    return H2H.counts((s[i], "".join(h[i] for h in d.head)) for i in pos)


def test_gain_identity_on_real_rounds() -> None:
    """For every entry and winner of the window, the gain from the counts is the validator's estimator with equal
    weights, and a direct unweighted mean of its terms; with the round's own weights when they are all equal."""
    checked = 0
    for d in _draws():
        assert len(d.head) == 2  # the split halves are worth +-0.5 only with two samples
        strings = list(d.entries.values()) + ([d.winner] if d.winner else [])
        for s in strings:
            pos = _scored(d, s)
            if not pos:
                continue
            c = _counts(d, s, pos)
            assert H2H.total(c) == len(pos)
            g = H2H.gain(c)
            unit = estimator.paired_est(pos, [1.0] * len(d.weights), s, d.head)
            direct = sum((s[i] == "P") - sum(h[i] == "P" for h in d.head) / 2 for i in pos) / len(pos)
            assert g == pytest.approx(unit.delta, abs=1e-12) and g == pytest.approx(direct, abs=1e-12)
            if len({d.weights[i] for i in pos}) == 1:
                assert g == pytest.approx(estimator.paired_est(pos, d.weights, s, d.head).delta, abs=1e-12)
            if len(pos) == d.n_gate:  # split: the defending model's two samples disagree, the round's flip rate
                assert c["split"] / len(pos) == pytest.approx(estimator.flip_rate(d), abs=1e-12)
            checked += 1
    assert checked >= 27


def test_round_183_winner() -> None:
    d = next((x for x in _draws() if x.round == 183), None)
    if d is None or not d.winner:
        pytest.skip("round 183 not cached")
    pos = _scored(d, d.winner)
    c = _counts(d, d.winner, pos)
    assert len(pos) == len(d.gate_positions) == 2000 and H2H.total(c) == 2000
    assert c["split_pass"] + c["split_fail"] == c["split"]
    one = H2H.counts((d.winner[i], d.head[0][i]) for i in pos)  # the old rule: the first sample only
    assert one["split"] == 0
    passes = sum(d.winner[i] == "P" for i in pos)  # the winner's passes and fails are only regrouped
    assert one["gained"] + one["both_pass"] == c["gained"] + c["both_pass"] + c["split_pass"] == passes
    assert one["lost"] + one["both_fail"] == c["lost"] + c["both_fail"] + c["split_fail"] == len(pos) - passes
    assert H2H.gain(c) == pytest.approx(estimator.paired_est(pos, [1.0] * len(d.weights), d.winner, d.head).delta)


# ---------------------------------------------------------------------------------------------------------------
# The yardstick: what a model identical to the defending one is expected to show


def _formula(p: float) -> dict[str, float]:
    """The class points of one question with pass probability p, from the classes' probabilities."""
    g, h = p - 2 * p * p + p ** 3, p * p - p ** 3
    return {"gained": g, "lost": -h, "split_pass": h, "split_fail": -g, "both_pass": 0.0, "both_fail": 0.0}


def test_identical_from_the_class_probabilities() -> None:
    for p in (0.0, 0.1, 0.35, 0.5, 0.8, 1.0):
        q, f = 1 - p, _formula(p)
        assert f["gained"] == pytest.approx(1 * (q * q * p)) and f["lost"] == pytest.approx(-1 * (p * p * q))
        assert f["split_pass"] == pytest.approx(0.5 * (2 * p * q * p))
        assert f["split_fail"] == pytest.approx(-0.5 * (2 * p * q * q))
        assert sum(f.values()) == pytest.approx(0.0, abs=1e-15)


def test_identical_three_answers_simulated() -> None:
    """Draw the defending model's two answers and one more from the same model, from known p: the third's class
    points against the first two average to the formula."""
    rng = random.Random(5)
    ps = [rng.random() for _ in range(40)]
    ws = [rng.uniform(1.0, 5.0) for _ in ps]
    acc = dict.fromkeys(H2H.POINT_KEYS, 0.0)
    trials = 4000
    for _ in range(trials):
        for p, w in zip(ps, ws):
            a, b, c = ("P" if rng.random() < p else "F" for _ in range(3))
            k = H2H.kind(c, a + b)
            half = k if k != "split" else ("split_pass" if c == "P" else "split_fail")
            acc[half] += w * H2H.TERM[half]
    total_w = math.fsum(ws)
    sim = {k: v / trials / total_w for k, v in acc.items()}
    want = {k: math.fsum(w * _formula(p)[k] for p, w in zip(ps, ws)) / total_w for k in H2H.POINT_KEYS}
    for k in ("gained", "lost", "split_pass", "split_fail"):
        assert sim[k] == pytest.approx(want[k], abs=0.004), k


def test_identical_estimate_is_unbiased() -> None:
    """Averaged over every earlier record a question can have (k passes in n answers, binomial in p), the estimate is
    the formula itself: the powers of p are estimated without bias."""
    for p in (0.15, 0.5, 0.9):
        for n in (3, 4, 7):
            acc = dict.fromkeys(H2H.POINT_KEYS, 0.0)
            for k in range(n + 1):
                prob = math.comb(n, k) * p ** k * (1 - p) ** (n - k)
                for key, v in H2H.expected_identical([(1.0, [k, n])]).items():
                    acc[key] += prob * v
            for key in H2H.POINT_KEYS:
                assert acc[key] == pytest.approx(_formula(p)[key], abs=1e-12), (p, n, key)


def test_identical_identities_and_weights() -> None:
    qs = [(2.0, [3, 5]), (1.0, [7, 10]), (4.5, [0, 4]), (1.5, [6, 6])]
    e = H2H.expected_identical(qs)
    assert list(e) == list(H2H.POINT_KEYS)
    assert e["gained"] == -e["split_fail"] and e["lost"] == -e["split_pass"]
    assert e["both_pass"] == e["both_fail"] == 0.0 and sum(e.values()) == pytest.approx(0.0, abs=1e-15)
    each = [H2H.expected_identical([q]) for q in qs]
    for key in H2H.POINT_KEYS:  # the weighted mean of the questions' own terms
        assert e[key] == pytest.approx(sum(q[0] * x[key] for q, x in zip(qs, each)) / sum(q[0] for q in qs))
    assert H2H.expected_identical([(1.0, [0, 9]), (1.0, [5, 5])])["gained"] == 0.0  # never or always passed


def test_identical_fewer_than_three_answers() -> None:
    qs = [(2.0, [3, 5]), (1.0, [7, 10]), (4.5, [0, 4])]
    base = H2H.expected_identical(qs)
    # a question with fewer than 3 earlier answers counts as the weighted mean of the others: no change
    assert H2H.expected_identical([*qs, (9.0, [1, 2]), (3.0, []), (1.0, [0, 0])]) == base
    # fewer than half of the questions with 3 earlier answers: no yardstick; exactly half still has one
    assert H2H.expected_identical([*qs, (1.0, [1, 2]), (1.0, [2, 2]), (1.0, []), (1.0, [0, 1])]) == {}
    assert H2H.expected_identical([*qs, (1.0, [1, 2]), (1.0, [2, 2]), (1.0, [])]) == base
    assert H2H.expected_identical([]) == {} and H2H.expected_identical([(1.0, [1, 2])]) == {}
