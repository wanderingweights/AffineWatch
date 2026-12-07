"""Paths, the analysis window, HTTP identity and shared thresholds."""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# Env AFFINEWATCH_HOME relocates the data directories (cache, derived, dist, state); site/, seed/ and
# data_static/ always stay in the repo. Read once at import: set the env before importing affinewatch.
HOME = Path(os.environ["AFFINEWATCH_HOME"]).expanduser().resolve() if os.environ.get("AFFINEWATCH_HOME") else ROOT
CACHE = HOME / "cache"  # raw public objects, same relative path as on affine.io
DERIVED = HOME / "derived"  # per-module derived tables
DIST = HOME / "dist"  # the built site; each build replaces it in one step (build.py)
DIST_STAGE = HOME / "dist.tmp"  # where a build writes the next site, beside dist/ (the old one, just after the switch)
DIST_STORE = HOME / "dist.store"  # data/q and data/full: written in place, reached from dist/data by relative links
STATE = HOME / "state"  # refresh.json, refresh.log, stored HTTP validators
SEED = ROOT / "seed"  # read-only input from an earlier analysis
SITE = ROOT / "site"  # static site sources
DATA_STATIC = ROOT / "data_static"  # tracked inputs that are not public objects (the hand audit)
AUDIT_DIR = DATA_STATIC / "audit"
REFRESH_STATE = STATE / "refresh.json"
REFRESH_LOG = STATE / "refresh.log"
HTTP_META = STATE / "http"  # per-object ETag / Last-Modified, mirroring cache/ paths
RUN_LOCK = STATE / "run.lock"  # held by `all` so two scheduled runs never overlap
RUN_LOG = STATE / "run.log"  # one line per `all` run

# Env AFFINEWATCH_BASE_URL replaces the remote (e.g. a local http.server serving a copy of cache/).
BASE_URL = os.environ.get("AFFINEWATCH_BASE_URL", "").strip() or "https://affine.io/"
if not BASE_URL.endswith("/"):
    BASE_URL += "/"

GITHUB_REPO = "AffineFoundation/affine"
GITHUB_DIR_REL = "github"  # under CACHE
GH_TIMEOUT_S = 60
GH_REST_RESERVE = 5  # without the gh CLI: stop calling the REST API when fewer requests than this remain this hour
PR_WINDOW_SLACK_S = 2 * 86400  # keep PRs merged up to two days before the window's first round opened
PARAMS_DIR_REL = "params"  # under CACHE: params/<params_hash>.json
# Env AFFINEWATCH_NO_GITHUB=1 skips the GitHub step of refresh (same as --no-github).
NO_GITHUB = os.environ.get("AFFINEWATCH_NO_GITHUB", "").strip() not in ("", "0")
USER_AGENT = "affine-watch/0.1"
HTTP_HEADERS = {"User-Agent": USER_AGENT, "Cache-Control": "no-cache"}
HTTP_TIMEOUT_S = 60
CHUNK = 1 << 20  # 1 MiB

# The base question catalog is not a public object on affine.io. It is read from cache/<BASE_CATALOG_REL> when
# present and otherwise from the tracked copy in data_static/, both verified against the sha256 named in llms.txt.
BASE_CATALOG_REL = "base/math_pool_v2_1.jsonl"
BASE_CATALOG_STATIC = DATA_STATIC / "base" / "math_pool_v2_1.jsonl"
BASE_CATALOG_SHA256 = "9c3010317c403da0f013e15d9420cab2c241d388f3325f3de8f0ad2cb5282a0a"

DEFAULT_WINDOW_START = 132


def _window_start_from_env() -> int:
    raw = os.environ.get("AFFINEWATCH_FROM", "").strip()
    return int(raw) if raw else DEFAULT_WINDOW_START


# First round of the analysis window. Override with env AFFINEWATCH_FROM or the CLI flag --from (which calls
# set_window_start before anything reads it).
WINDOW_START = _window_start_from_env()

PORT = 8799


def set_window_start(n: int) -> None:
    global WINDOW_START
    WINDOW_START = int(n)


def window_start() -> int:
    """The current window start (use this rather than importing WINDOW_START by value)."""
    return WINDOW_START


def round_id(n: int) -> str:
    """132 -> 'r000132'."""
    return f"r{int(n):06d}"


def round_num(rid: str) -> int:
    """'r000132' -> 132."""
    return int(rid.lstrip("r"))


def round_rel(n: int) -> str:
    return f"public/rounds/{round_id(n)}/round.json"


def batch_rel(n: int) -> str:
    return f"public/rounds/{round_id(n)}/batch.json"


def irt_rel(snapshot_id: str) -> str:
    return f"public/irt/{snapshot_id}.json"


def active_rel(sha: str) -> str:
    return f"public/pool/active/{sha}.json"


def rotation_rel(n: int) -> str:
    return f"public/pool/rotation/{round_id(n)}.json"


def shard_rel(shard: str, sha: str) -> str:
    """Reserve shard path as listed by pull_index: the manifest's shard name (which ends in .jsonl), the sha, .jsonl."""
    return f"public/pool/reserve/shards/{shard}.{sha}.jsonl"


def rollout_meta_rel(n: int) -> str:
    return f"public/rollouts/gate/{round_id(n)}/meta.json"


PULL_INDEX = "public/pull_index.json"
RESERVE_MANIFEST = "public/pool/reserve/MANIFEST.jsonl"
WITHDRAWN = "public/pool/reserve/withdrawn.jsonl"
RETIRED_TASKS = "public/pool/retired_tasks.json"
CONFIRMATION_STATS = "public/confirmation-stats.json"
HEAD_CHAIN = "public/head_chain.json"
MINING = "public/mining.json"
BENCHMARKS = "public/benchmarks.json"  # outside benchmarks of the launch model and every merged model
LLMS_TXT = "public/llms.txt"  # the official description, including the rule changelog
GEN_STATE = "generator/state.json"
GEN_ACCEPTED = "generator/accepted-all.jsonl"
GEN_SIDELINED = "generator/sidelined.jsonl"
GEN_PAYOUT = "generator/payout.json"


def gen_results_rel(epoch: str) -> str:
    return f"generator/epochs/{epoch}/results.json"


# Shared thresholds.
BAND_HARD = 0.2  # predicted pass below this is "hard"
BAND_EASY = 0.8  # above this is "easy"
RETEST_BAR = 0.5  # z a retest must clear (the validator's z_bar) when no parameter snapshot names it
