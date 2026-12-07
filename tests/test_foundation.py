"""Foundation layer against real data: estimator, same-model gap, catalog mapping, Poisson-binomial tail."""

from __future__ import annotations

import functools
import http.server
import itertools
import json
import math
import os
import statistics
import subprocess
import sys
import threading
from pathlib import Path

import orjson
import pytest

from affinewatch import catalog, config, estimator, fetch, store
from affinewatch.models import source_group

SEED_BATCH_ROUNDS = [160, 163, 168, 171, 172, 173, 175, 176, 179, 181]

pytestmark = pytest.mark.skipif(not fetch.cache_path(config.round_rel(181)).exists(),
                                reason="cache not populated; run `python3 -m affinewatch refresh`")


@pytest.fixture(scope="module")
def cat() -> catalog.Catalog:
    return catalog.load_catalog()


@pytest.mark.parametrize("n", [181, 175])
def test_estimator_reproduces_published_entries(n: int) -> None:
    d = store.draw(n)
    scored = [e for e in store.round(n)["entries"] if e.get("delta") is not None and e["queue_pos"] in d.entries]
    assert scored
    for e in scored:
        est = estimator.paired_est(d.gate_positions, d.weights, d.entries[e["queue_pos"]], d.head)
        assert est is not None and est.n == e["n_tasks"]
        assert abs(est.delta - e["delta"]) < 1e-9
        assert abs(est.se - e["se"]) < 1e-9
        assert abs(est.z - e["z"]) < 1e-9


def test_estimator_r181_uid676() -> None:
    d = store.draw(181)
    q = next(q for q, u in d.entry_uid.items() if u == 676)
    est = estimator.paired_est(d.gate_positions, d.weights, d.entries[q], d.head)
    assert abs(est.delta - 0.02019616215471268) < 1e-12
    assert abs(est.z - 1.8106920812856624) < 1e-9


def test_estimator_subset_and_empty() -> None:
    d = store.draw(181)
    q = d.winner_queue_pos
    half = d.gate_positions[: len(d.gate_positions) // 2]
    sub = estimator.paired_est(half, d.weights, d.entries[q], d.head)
    assert sub.n == len(half)
    assert estimator.paired_est([], d.weights, d.entries[q], d.head) is None
    # anchors never count: the gate positions exclude every anchor
    assert not set(d.gate_positions) & set(d.anchor_positions)
    assert len(d.anchor_positions) == 300


def test_same_model_gap_window() -> None:
    gaps, flips = [], []
    for n in store.rounds(132):
        if n > 182:
            continue
        d = store.draw(n)
        if d is None:
            continue
        g = estimator.same_model_gap(d)
        if g is not None:
            gaps.append(g)
            flips.append(estimator.flip_rate(d))
    assert len(gaps) == 47
    sd = statistics.stdev(g.delta for g in gaps)
    assert 0.0115 <= sd <= 0.0140
    assert 0.37 <= statistics.mean(flips) <= 0.41
    assert 0.80 <= statistics.stdev(g.z for g in gaps) <= 1.05


def test_draw_handles_old_round_shapes() -> None:
    assert store.draw(164) is None  # no_decision without a draw
    d165 = store.draw(165)
    assert d165 is not None and d165.head == []
    d132 = store.draw(132)
    assert d132.anchor_ids == [] and len(d132.gate_positions) == 2000 and len(d132.head) == 2


def test_head_pass_rate_matches_published() -> None:
    d = store.draw(181)
    hp = estimator.head_pass_rate(d.gate_positions, d.weights, d.head)
    assert abs(hp.value - float(store.round(181)["null_pass_rate"])) < 1e-12
    assert 0 < hp.se < 0.02


def test_every_seed_batch_maps(cat: catalog.Catalog) -> None:
    for n in SEED_BATCH_ROUNDS:
        b = store.batch(n)
        assert b is not None, n
        assert catalog.batch_unmapped_prompts(b, cat) == [], n


def test_batch_counts(cat: catalog.Catalog) -> None:
    b163 = store.batch(163)
    assert len(catalog.batch_prompt_ids(b163, cat)) == 1848
    assert sum(r.kind == "imitation" for r in catalog.iter_batch_rows(b163)) == 2630
    b181 = store.batch(181)
    ids = catalog.batch_prompt_ids(b181, cat)
    assert len(ids) == 80
    assert sum(source_group(i) == "miner" for i in ids) == 70
    prefixes = sorted(i.split(":")[0] for i in ids if not i.startswith("gen:"))
    assert prefixes == ["dapo"] * 3 + ["dmath"] + ["math"] + ["nmv2"] * 4 + ["polaris"]


def test_base_mapping_replays_validator(cat: catalog.Catalog) -> None:
    prompts = catalog.batch_prompts(store.batch(181))
    assert sum(cat.base_id_for_prompt(p) is not None for p in prompts) == 4
    # r163's retest reported 1001 excluded prompts: the base catalog maps exactly that many
    prompts = catalog.batch_prompts(store.batch(163))
    assert sum(cat.base_id_for_prompt(p) is not None for p in prompts) == 1001
    assert store.round(164)["confirmation"]["excluded_training_prompts"] == 1001


def test_base_catalog_fallback() -> None:
    assert config.BASE_CATALOG_STATIC.exists()
    assert fetch.sha256_file(config.BASE_CATALOG_STATIC) == config.BASE_CATALOG_SHA256
    assert store.base_catalog_path() in (fetch.cache_path(config.BASE_CATALOG_REL), config.BASE_CATALOG_STATIC)


def test_catalog_contents(cat: catalog.Catalog) -> None:
    assert len(cat) >= 30_000
    gen = [q for q in cat.values() if q.prefix == "gen"]
    assert len(gen) >= 8444  # 8,444 in the 144 shards of 2026-11-29; the manifest can add shards
    assert all(q.submitter_hotkey and q.submitter_uid is not None for q in gen)
    assert all(q.origin_dataset for q in gen)
    assert cat["dapo:0"].origin_dataset == "DAPO" and cat["math:0"].origin_dataset == "MATH"
    assert cat["nmv2:0"].origin_dataset == "nvidia/Nemotron-Math-v2"
    # 1,238 when SPEC was written; the live list grows (2,238 on 2026-11-29). It must match the manifest's count.
    manifest_tail = list(fetch.iter_jsonl(fetch.cache_path(config.RESERVE_MANIFEST)))[-1]
    n_wd = len(store.withdrawn())
    assert n_wd >= 1238 and n_wd == manifest_tail["withdrawn"]["count"]
    lines = list(fetch.iter_jsonl(fetch.cache_path(config.WITHDRAWN)))
    assert all(r.get("id") and r.get("reason") for r in lines)
    assert len({r["id"] for r in lines}) == len(lines)  # ids unique
    assert sum(q.withdrawn_reason is not None for q in cat.values()) == n_wd
    q = cat["gen:0"]
    assert cat.id_for_prompt(catalog.MANDATE + "\n\n" + q.problem) == "gen:0"
    assert cat.id_for_prompt(q.problem) == "gen:0"
    assert cat.base_id_for_prompt(q.problem) is None


def test_poisson_binomial() -> None:
    # equal probabilities: the binomial tail
    n, p = 40, 0.3
    for k in (0, 5, 12, 20, 41):
        want = sum(math.comb(n, j) * p**j * (1 - p) ** (n - j) for j in range(k, n + 1))
        assert abs(estimator.poisson_binomial_upper_tail([p] * n, k) - want) < 1e-12
    # brute force on unequal probabilities
    probs = [0.1, 0.5, 0.9, 0.33, 0.07, 0.61]
    for k in range(len(probs) + 2):
        want = 0.0
        for bits in itertools.product((0, 1), repeat=len(probs)):
            if sum(bits) >= k:
                want += math.prod(q if b else 1 - q for q, b in zip(probs, bits))
        assert abs(estimator.poisson_binomial_upper_tail(probs, k) - want) < 1e-12
    # 2,000 small terms: mass sums to one and the tail is monotone
    many = [0.005 + 0.001 * (i % 7) for i in range(2000)]
    pmf = estimator.poisson_binomial_pmf(many)
    assert abs(pmf.sum() - 1.0) < 1e-9
    tails = [estimator.poisson_binomial_upper_tail(many, k) for k in (0, 10, 16, 30, 60)]
    assert tails == sorted(tails, reverse=True) and tails[0] == 1.0


def test_wilson() -> None:
    r = estimator.wilson(26, 200)
    assert r.value == 0.13 and 0.08 < r.lo < 0.13 < r.hi < 0.19
    assert estimator.wilson(0, 10).lo == 0.0


def test_fetch_rules() -> None:
    assert fetch.is_error_body(b'{"detail":"Not Found"}')
    assert not fetch.is_error_body(b'{"detail":"x","rows":[]}')
    assert not fetch.is_error_body(b"[1, 2]")
    assert fetch.is_mutable("public/pull_index.json")
    assert fetch.is_mutable("generator/state.json") and fetch.is_mutable("generator/accepted-all.jsonl")
    assert not fetch.is_mutable("generator/epochs/20261128T2000Z/results.json")
    assert not fetch.is_mutable(config.round_rel(181))
    assert config.round_id(132) == "r000132" and config.round_num("r000132") == 132


def test_no_error_bodies_in_cache() -> None:
    for path in config.CACHE.rglob("*.json*"):
        if path.stat().st_size <= fetch.ERROR_BODY_MAX:
            assert not fetch.is_error_body(path.read_bytes()), path


def test_store_views() -> None:
    a = store.active(181)
    assert a is not None and len(a) == 10_000
    assert set(store.draw(181).gate_ids) <= a
    irt = store.irt_for_round(181)
    assert irt["snapshot_id"] == store.round(181)["irt_snapshot_id"]
    rows = store.confirmation_rows()
    # confirmation-stats is a moving window: assert invariants, and r175's (historical) result only if listed
    assert rows and all(r.round >= 1 for r in rows)
    assert len({(r.round_id, r.uid) for r in rows}) == len(rows)
    assert all(r.paid for r in rows if r.round == 175)
    assert store.head_chain().steps
    audit = store.audit_rows()
    assert len(audit) == 200 and sum(not r.ok for r in audit) == 26
    # SPEC says 22 of the 26 are miner-submitted; verdicts_merged.json has 24 (the other 2 are dapo:).
    assert sum(not r.ok and r.source == "gen" for r in audit) == 24
    assert sum(r.source == "gen" for r in audit) == 116


def test_pull_requests_loader() -> None:
    prs = store.pull_requests()
    if not prs:
        pytest.skip("cache/github/pulls.json not fetched")
    window_open = int(store.round(132)["opened_at"]) - config.PR_WINDOW_SLACK_S
    assert len(prs) >= 20
    assert all(pr.merged_at >= window_open for pr in prs)
    assert [pr.merged_at for pr in prs] == sorted(pr.merged_at for pr in prs)
    by = {pr.number: pr for pr in prs}
    assert by[367].title == "v2: make the math grader order-sensitive for letter strings and lists"
    for n in (367, 368):
        assert by[n].base == "affine/merge-after-confirm" and by[n].touches_v2
        assert by[n].url.endswith(f"/pull/{n}") and 0 < len(by[n].v2_files) <= 40
    # "info-guard" (the miner fetch guard) is not the pool-quality guard
    for n in (348, 349, 351):
        if n in by:
            assert "info-guard" in by[n].title and not by[n].guard
    assert all(pr.guard == fetch.is_guard_pr(pr.title, pr.v2_files) for pr in prs if pr.n_files <= 40)


def test_guard_rule() -> None:
    assert fetch.is_guard_pr("Add the Pool-Quality Guard ledger", [])
    assert fetch.is_guard_pr("tune pool guard thresholds", [])
    assert fetch.is_guard_pr("x", ["v2/sn120_v2/guard/judge.py"])
    assert not fetch.is_guard_pr("Accept info-guard in miner fetches", ["v2/sn120_v2/miner.py"])


def test_params_snapshot_for_current_hash() -> None:
    mining = orjson.loads(fetch.cache_path(config.MINING).read_bytes())
    snap = store.params_snapshot(mining["params_hash"])
    assert snap is not None and "z_crown" in snap
    assert snap == mining["params"]
    assert mining["params_hash"] in store.params_hashes()
    assert store.params_snapshot("not-a-hash") is None


def test_refresh_state_validates() -> None:
    if not config.REFRESH_STATE.exists():
        pytest.skip("no refresh has run")
    st = store.refresh_state()
    assert st is not None and st.finished_at >= st.started_at
    if st.ok:
        assert st.latest_round is not None and st.latest_round >= 182
    lines = config.REFRESH_LOG.read_text().splitlines()
    assert lines and "ok=" in lines[-1]


_RELOCATE = """
import json, sys
from affinewatch import catalog, config, fetch, store
print(json.dumps({
    "cache": str(config.CACHE), "derived": str(config.DERIVED), "dist": str(config.DIST),
    "state": str(config.STATE), "site": str(config.SITE), "base_url": config.BASE_URL,
    "fetch_cache_path": str(fetch.cache_path("public/mining.json")),
    "store_cache_path": str(store.cache_path("public/mining.json")),
    "refresh_state": str(config.REFRESH_STATE),
}))
"""

_FETCH_TWICE = """
import json
from affinewatch import config, fetch, store
p = fetch.cached_get("public/mining.json", refresh=True)
first = fetch.STATS.model_copy()
fetch.cached_get("public/mining.json", refresh=True)
print(json.dumps({"path": str(p), "fetched": first.fetched, "not_modified": fetch.STATS.not_modified,
                  "requests": fetch.STATS.requests, "body": p.read_text()}))
"""


def _run(code: str, env: dict[str, str]) -> dict:
    out = subprocess.run([sys.executable, "-c", code], env={**os.environ, **env}, cwd=str(config.ROOT),
                         capture_output=True, text=True, timeout=60)
    assert out.returncode == 0, out.stderr
    return json.loads(out.stdout.strip().splitlines()[-1])


def test_home_relocation(tmp_path: Path) -> None:
    got = _run(_RELOCATE, {"AFFINEWATCH_HOME": str(tmp_path), "AFFINEWATCH_BASE_URL": "http://127.0.0.1:9"})
    home = tmp_path.resolve()
    for key in ("cache", "derived", "dist", "state", "fetch_cache_path", "store_cache_path", "refresh_state"):
        assert Path(got[key]).is_relative_to(home), key
    assert Path(got["site"]) == config.ROOT / "site"
    assert got["base_url"] == "http://127.0.0.1:9/"


def test_local_remote_conditional_get(tmp_path: Path) -> None:
    remote = tmp_path / "remote"
    (remote / "public").mkdir(parents=True)
    (remote / "public" / "mining.json").write_text('{"params_hash": "x"}')
    handler = functools.partial(_QuietHandler, directory=str(remote))
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        got = _run(_FETCH_TWICE, {"AFFINEWATCH_HOME": str(tmp_path / "home"),
                                  "AFFINEWATCH_BASE_URL": f"http://127.0.0.1:{server.server_port}/"})
    finally:
        server.shutdown()
    assert Path(got["path"]).is_relative_to((tmp_path / "home").resolve())
    assert got["body"] == '{"params_hash": "x"}'
    assert got["fetched"] == 1 and got["requests"] == 2 and got["not_modified"] == 1


class _QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, format, *args) -> None:  # noqa: A002 - stdlib signature
        pass
