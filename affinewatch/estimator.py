"""The round's paired estimator (exactly as the validator computes it), restricted to any set of draw positions.

Validator (``v2/sn120_v2/judging.py``): for each scored task t, d_t = LoRA pass rate - mean pass rate over the
head's samples; with sampling weights w_t,

    delta = sum(w d) / sum(w)
    se    = sqrt(n / (n - 1) * sum((w (d - delta))^2)) / sum(w)      (0.0 when n < 2)

Outcome strings carry one letter per draw position: P pass, F fail, C token cap, E infra error, ``-`` not run.
Only P counts as a pass; a position is scored when neither the LoRA nor any head sample has ``-`` there.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Iterable, Sequence

import numpy as np
from pydantic import BaseModel

from .models import Est, Rate

if TYPE_CHECKING:
    from .store import Draw

PASS = "P"
NOT_RUN = "-"
Z95 = 1.959963984540054


def estimate(weights: Sequence[float], diffs: Sequence[float]) -> tuple[float, float]:
    """(delta, se) of the weighted mean of paired differences; the validator's ``judging.estimate``."""
    n = len(diffs)
    total = math.fsum(weights)
    delta = math.fsum(w * d for w, d in zip(weights, diffs)) / total
    if n < 2:
        return delta, 0.0
    spread = math.fsum((w * (d - delta)) ** 2 for w, d in zip(weights, diffs))
    return delta, math.sqrt(n / (n - 1) * spread) / total


def _scored(positions: Iterable[int], strings: Sequence[str]) -> list[int]:
    out = []
    for i in positions:
        if all(i < len(s) and s[i] != NOT_RUN for s in strings):
            out.append(i)
    return out


def paired_est(
    positions: Iterable[int],
    weights: Sequence[float],
    lora_outcomes: str,
    head_outcome_strings: Sequence[str],
) -> Est | None:
    """The validator's estimator for one LoRA sample string against the mean of the head's sample strings.

    ``positions`` index the full draw (anchors included) and ``weights`` is the full ``draw.weights``; pass the
    gate positions to reproduce the published delta/se/z, or any subset of them. None when nothing is scored.
    """
    if not head_outcome_strings:
        return None
    pos = _scored(positions, [lora_outcomes, *head_outcome_strings])
    if not pos:
        return None
    k = len(head_outcome_strings)
    w = [weights[i] for i in pos]
    d = [(lora_outcomes[i] == PASS) - sum(s[i] == PASS for s in head_outcome_strings) / k for i in pos]
    delta, se = estimate(w, d)
    return Est(delta=delta, se=se, n=len(pos))


def same_model_gap(draw: "Draw") -> Est | None:
    """The estimator with head sample 0 as the "LoRA" and head sample 1 as the single reference."""
    if len(draw.head) < 2:
        return None
    return paired_est(draw.gate_positions, draw.weights, draw.head[0], [draw.head[1]])


def flip_rate(draw: "Draw") -> float | None:
    """Share of scored gate positions where the two head samples disagree (one passes, the other does not)."""
    if len(draw.head) < 2:
        return None
    a, b = draw.head[0], draw.head[1]
    pos = _scored(draw.gate_positions, [a, b])
    if not pos:
        return None
    return sum((a[i] == PASS) != (b[i] == PASS) for i in pos) / len(pos)


class PassRate(BaseModel):
    """A weighted pass rate with the same design-based standard error as the round estimator."""

    value: float
    se: float
    n: int

    def rate(self) -> Rate:
        return Rate(value=self.value, lo=max(0.0, self.value - Z95 * self.se),
                    hi=min(1.0, self.value + Z95 * self.se), n=self.n)


def head_pass_rate(positions: Iterable[int], weights: Sequence[float], head_strings: Sequence[str]) -> PassRate | None:
    """Weighted head pass rate over ``positions`` (per-question rate = mean over the head samples)."""
    if not head_strings:
        return None
    pos = _scored(positions, head_strings)
    if not pos:
        return None
    k = len(head_strings)
    w = [weights[i] for i in pos]
    y = [sum(s[i] == PASS for s in head_strings) / k for i in pos]
    value, se = estimate(w, y)
    return PassRate(value=value, se=se, n=len(pos))


def wilson(k: int, n: int, z: float = Z95) -> Rate:
    """Wilson score interval for k successes out of n."""
    if n <= 0:
        return Rate(value=0.0, lo=None, hi=None, n=0)
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return Rate(value=p, lo=max(0.0, centre - half), hi=min(1.0, centre + half), n=n)


def poisson_binomial_pmf(probs: Sequence[float]) -> np.ndarray:
    """Exact distribution of the number of successes of independent Bernoulli(p_i) trials (O(n^2) DP)."""
    p = np.clip(np.asarray(list(probs), dtype=np.float64), 0.0, 1.0)
    pmf = np.zeros(len(p) + 1, dtype=np.float64)
    pmf[0] = 1.0
    for j, pj in enumerate(p, start=1):
        pmf[1 : j + 1] = pmf[1 : j + 1] * (1.0 - pj) + pmf[0:j] * pj
        pmf[0] *= 1.0 - pj
    return pmf


def poisson_binomial_upper_tail(probs: Sequence[float], k: int) -> float:
    """P(X >= k) for X the number of successes of independent Bernoulli(p_i) trials. Exact."""
    probs = list(probs)
    if k <= 0:
        return 1.0
    if k > len(probs):
        return 0.0
    pmf = poisson_binomial_pmf(probs)
    return float(min(1.0, max(0.0, math.fsum(pmf[k:]))))
