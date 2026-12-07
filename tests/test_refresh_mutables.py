"""Every changing public file the pipeline reads is re-fetched by the regular refresh.

benchmarks.json was mutable but missing from the refresh list, so the box kept a 19-hour-old copy and new kings'
benchmarks never showed. This guards the list against that kind of omission.
"""

import inspect

from affinewatch import config, fetch

# Mutable files the pipeline reads (store / derive / build), each of which the refresh must re-fetch.
READ_MUTABLES = {
    "BENCHMARKS": config.BENCHMARKS,
    "WITHDRAWN": config.WITHDRAWN,
    "CONFIRMATION_STATS": config.CONFIRMATION_STATS,
    "HEAD_CHAIN": config.HEAD_CHAIN,
    "MINING": config.MINING,
}


def test_read_mutables_are_mutable():
    for name, rel in READ_MUTABLES.items():
        assert fetch.is_mutable(rel), name


def test_refresh_refetches_every_read_mutable():
    body = inspect.getsource(fetch._refresh_body)
    for name in READ_MUTABLES:
        assert f"config.{name}" in body, f"{name} is not re-fetched by the refresh"
