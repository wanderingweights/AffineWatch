"""Head to head: one challenger (a round's winner, or a flagged entry) against the defending model, question by
question.

The validator scores a question as d = challenger pass - mean pass over the defending model's samples
(``estimator.paired_est``; docs/METRICS.md). The five kinds are the values d takes with the two
defender samples every round has: gained +1, lost -1, both_pass 0, both_fail 0, and split +0.5 when the challenger
passed it, -0.5 when it did not. So, unweighted, over questions the validator scores (no letter missing):

    gain = (gained - lost + 0.5 * (split_pass - split_fail)) / n,   n = the five kinds together

A JavaScript copy lives in site/js/roles.js; both are tested against tests/data/headtohead_cases.json.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from typing import Literal

Kind = Literal["gained", "lost", "both_pass", "both_fail", "split"]
KINDS: tuple[str, ...] = ("gained", "lost", "both_pass", "both_fail", "split")
SPLIT_HALVES: tuple[str, ...] = ("split_pass", "split_fail")  # a split question the challenger passed / did not
COUNT_KEYS: tuple[str, ...] = KINDS + SPLIT_HALVES

PASS = "P"
NO_ANSWER = "-"

# Each question's term in the validator's estimator; a split question's term is that of its half.
TERM: dict[str, float] = {"gained": 1.0, "lost": -1.0, "both_pass": 0.0, "both_fail": 0.0,
                          "split_pass": 0.5, "split_fail": -0.5}


def kind(challenger: str, defender: str) -> Kind | None:
    """challenger: one outcome letter; defender: one letter per sample of the defending model.
    A pass is the letter P; F, C and E are not a pass; "-" and "" mean no answer.
    None when the challenger has no letter or the defender has no sample.
    split      the defender passed some of its samples and failed others (whatever the challenger did)
    gained     the challenger passed and the defender failed every sample
    lost       the challenger failed and the defender passed every sample
    both_pass  both passed (every sample)
    both_fail  both failed (every sample)

    A defender sample with no answer is left out and the answered ones decide. The validator does not score a
    question with any letter missing, so counts meant to reproduce its gain take only questions with every letter.
    """
    if challenger in ("", NO_ANSWER):
        return None
    answered = defender.replace(NO_ANSWER, "")
    if not answered:
        return None
    passed = answered.count(PASS)
    if 0 < passed < len(answered):
        return "split"
    if challenger == PASS:
        return "both_pass" if passed else "gained"
    return "lost" if passed else "both_fail"


def counts(pairs: Iterable[tuple[str, str]]) -> dict[str, int]:
    """How many (challenger letter, defender letters) pairs fall in each kind, and the two halves of split:
    split_pass (the challenger passed) and split_fail (it did not). Every key is always present; a pair without a
    kind is not counted."""
    out = dict.fromkeys(COUNT_KEYS, 0)
    for challenger, defender in pairs:
        k = kind(challenger, defender)
        if k is None:
            continue
        out[k] += 1
        if k == "split":
            out["split_pass" if challenger == PASS else "split_fail"] += 1
    return out


def total(c: dict[str, int]) -> int:
    """Questions counted: the five kinds together (the split halves are part of split)."""
    return sum(c.get(k, 0) for k in KINDS)


def gain(c: dict[str, int]) -> float | None:
    """The unweighted gain from counts, (gained - lost + 0.5 * (split_pass - split_fail)) / n; None when n is 0."""
    n = total(c)
    return sum(t * c.get(k, 0) for k, t in TERM.items()) / n if n else None


POINT_KEYS: tuple[str, ...] = ("gained", "lost", "split_pass", "split_fail", "both_pass", "both_fail")
IDENTICAL_MIN_ANSWERS = 3  # earlier answers a question needs for the yardstick's estimate of p cubed


def expected_identical(questions: Iterable[tuple[float, Sequence[int]]]) -> dict[str, float]:
    """What a model identical to the defending one is expected to show in each class, in points of gain like a
    head-to-head summary: sum(w * expected term) / sum(w) over the scored questions given as (draw weight, the
    defending model's record on the question in earlier rounds, [passes k, answers n]).

    Sorting questions by the defending model's own two answers builds in a regression to the mean: one it passed
    twice can only be lost, one it failed twice only gained. A model that answers like it (pass probability p) falls
    in gained with p(1-p)^2, lost p^2(1-p), split passed 2p(1-p) p, split failed 2p(1-p)(1-p), so in points gained
    +(p - 2p^2 + p^3), lost -(p^2 - p^3), split passed +(p^2 - p^3), split failed -(p - 2p^2 + p^3): they sum to zero.
    The powers of p come from the earlier record without bias: k/n, k(k-1)/(n(n-1)), k(k-1)(k-2)/(n(n-1)(n-2)).
    A question with fewer than 3 earlier answers counts as the weighted mean of the others, which is the same as
    leaving it out; with fewer than half of the questions on 3 or more answers there is no yardstick: {}."""
    rows: list[tuple[float, float, float, float]] = []
    seen = 0
    for w, rec in questions:
        seen += 1
        k, n = (int(rec[0]), int(rec[1])) if len(rec) >= 2 else (0, 0)
        if n < IDENTICAL_MIN_ANSWERS:
            continue
        rows.append((w, k / n, k * (k - 1) / (n * (n - 1)), k * (k - 1) * (k - 2) / (n * (n - 1) * (n - 2))))
    if not rows or 2 * len(rows) < seen:
        return {}
    total_w = math.fsum(r[0] for r in rows)
    clear = math.fsum(w * (p1 - 2 * p2 + p3) for w, p1, p2, p3 in rows) / total_w  # gained, and minus split failed
    held = math.fsum(w * (p2 - p3) for w, p1, p2, p3 in rows) / total_w  # split passed, and minus lost
    return {"gained": clear, "lost": -held, "split_pass": held, "split_fail": -clear, "both_pass": 0.0,
            "both_fail": 0.0}
