"""Small shared formulas."""

from __future__ import annotations

import math

from .schema import Interval

Z95 = 1.959963984540054


def wilson(k: int, n: int, z: float = Z95) -> Interval:
    """k of n with its Wilson score interval; no bounds when n is 0."""
    if n == 0:
        return Interval(value=0.0, lo=None, hi=None, n=0)
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return Interval(value=p, lo=max(0.0, c - h), hi=min(1.0, c + h), n=n)
