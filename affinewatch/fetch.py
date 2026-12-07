"""Cached GETs that mirror affine.io paths under cache/, a streaming GET, the seed import and the refresh.

Immutable objects (round files, batches, IRT snapshots, active lists, content-addressed shards, epoch results)
are downloaded once and never again. A small set of mutable objects is re-fetched when ``refresh=True``.
Requests are sequential and send the affine-watch user agent with ``Cache-Control: no-cache``.
"""

from __future__ import annotations

import fnmatch
import hashlib
import os
import re
import shutil
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

import orjson
from pydantic import BaseModel, Field

from . import config, store
from .store import (
    PullRequest,
    RefreshState,
    cache_path,  # noqa: F401  (re-exported: other modules import it from here)
    iter_jsonl,
)

# Re-fetched on refresh=True. Patterns use fnmatch on the relative path; "*" stays inside one path segment.
MUTABLE_EXACT: frozenset[str] = frozenset({
    config.PULL_INDEX,
    config.MINING,
    config.CONFIRMATION_STATS,
    config.HEAD_CHAIN,
    config.WITHDRAWN,
    config.RESERVE_MANIFEST,
    config.RETIRED_TASKS,
    "public/pool/summary.json",
    # Not named in the build brief but listed in pull_index without a content hash, so they change too.
    "public/pool/retired.json",
    "public/head.json",
    "public/head_now.json",
    "public/benchmarks.json",
    "public/winner-stats.json",
    "public/rollouts/index.json",
    "public/read_links.json",
    "public/llms.txt",
})
MUTABLE_PATTERNS: tuple[str, ...] = ("generator/*.json", "generator/*.jsonl")

ERROR_BODY_MAX = 512  # an error body from the site is tiny JSON with a "detail" key


class FetchError(RuntimeError):
    """A download failed for a reason other than a missing object."""

    def __init__(self, rel_path: str, message: str) -> None:
        super().__init__(f"{rel_path}: {message}")
        self.rel_path = rel_path


class NotFound(FetchError):
    """The object does not exist on affine.io (HTTP 404 or a {"detail": "Not Found"} body)."""


class FetchStats(BaseModel):
    fetched: int = 0
    bytes: int = 0
    requests: int = 0
    not_modified: int = 0  # conditional requests answered 304
    paths: list[str] = Field(default_factory=list)
    missing: list[str] = Field(default_factory=list)


STATS = FetchStats()


def is_mutable(rel_path: str) -> bool:
    if rel_path in MUTABLE_EXACT:
        return True
    return any(fnmatch.fnmatchcase(rel_path, pat) and "/" not in rel_path[len("generator/"):]
               for pat in MUTABLE_PATTERNS)


def is_error_body(head: bytes) -> bool:
    """True for the site's JSON error bodies, e.g. {"detail":"Not Found"}."""
    text = head.strip()
    if not text.startswith(b"{") or len(text) > ERROR_BODY_MAX:
        return False
    try:
        obj = orjson.loads(text)
    except orjson.JSONDecodeError:
        return False
    return isinstance(obj, dict) and set(obj) == {"detail"}


class NotModified(Exception):
    """The server answered 304 to a conditional request: the cached copy is current."""


def _meta_path(rel_path: str) -> Path:
    return config.HTTP_META / (rel_path.lstrip("/") + ".json")


def _load_validators(rel_path: str) -> dict[str, str]:
    path = _meta_path(rel_path)
    if not path.exists():
        return {}
    try:
        data = orjson.loads(path.read_bytes())
    except orjson.JSONDecodeError:
        return {}
    return {k: v for k, v in data.items() if k in ("etag", "last_modified") and isinstance(v, str)}


def _save_validators(rel_path: str, headers) -> None:
    data = {"etag": headers.get("ETag"), "last_modified": headers.get("Last-Modified")}
    path = _meta_path(rel_path)
    if not any(data.values()):
        if path.exists():
            path.unlink()
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(".tmp-" + path.name)
    tmp.write_bytes(orjson.dumps({k: v for k, v in data.items() if v}))
    os.replace(tmp, path)


def _request(rel_path: str, conditional: dict[str, str] | None = None):
    url = config.BASE_URL + rel_path.lstrip("/")
    headers = dict(config.HTTP_HEADERS)
    if conditional:
        # affine.io answers If-Modified-Since with 304 but never matches If-None-Match on an identity-encoded
        # response (its ETag is the gzip variant's), and If-None-Match takes precedence when both are sent. So
        # send the date when there is one and the ETag only as a fallback.
        if conditional.get("last_modified"):
            headers["If-Modified-Since"] = conditional["last_modified"]
        elif conditional.get("etag"):
            headers["If-None-Match"] = conditional["etag"]
    req = urllib.request.Request(url, headers=headers)
    STATS.requests += 1
    try:
        return urllib.request.urlopen(req, timeout=config.HTTP_TIMEOUT_S)
    except urllib.error.HTTPError as exc:
        if exc.code == 304 and conditional:
            raise NotModified(rel_path) from None
        if exc.code == 404:
            raise NotFound(rel_path, "404 Not Found") from None
        raise FetchError(rel_path, f"HTTP {exc.code}") from None
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise FetchError(rel_path, f"network error: {exc}") from None


def _download(rel_path: str, dest: Path, *, conditional: bool = False) -> int:
    """Stream the object into a temp file next to ``dest`` and rename it into place. Returns bytes written.

    With ``conditional`` and a cached copy, sends the stored ETag / Last-Modified; a 304 keeps the copy (0 bytes).
    """
    validators = _load_validators(rel_path) if conditional and dest.exists() else {}
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".part-", dir=dest.parent)
    tmp = Path(tmp_name)
    size = 0
    try:
        with os.fdopen(fd, "wb") as out:
            try:
                reply = _request(rel_path, validators or None)
            except NotModified:
                STATS.not_modified += 1
                return 0
            with reply:
                first = True
                while chunk := reply.read(config.CHUNK):
                    if first:
                        first = False
                        if is_error_body(chunk):
                            raise NotFound(rel_path, "error body " + chunk[:80].decode("utf-8", "replace"))
                    out.write(chunk)
                    size += len(chunk)
                headers = reply.headers
        os.chmod(tmp, 0o644)
        os.replace(tmp, dest)
        _save_validators(rel_path, headers)
    finally:
        if tmp.exists():
            tmp.unlink()
    STATS.fetched += 1
    STATS.bytes += size
    STATS.paths.append(rel_path)
    return size


def cached_get(rel_path: str, *, refresh: bool = False) -> Path:
    """Local path of ``BASE_URL + rel_path``, downloading it once. Mutable objects re-fetch when ``refresh``.

    Raises ``NotFound`` for a missing object (nothing is left in the cache) and ``FetchError`` otherwise.
    """
    dest = cache_path(rel_path)
    if dest.exists() and not (refresh and is_mutable(rel_path)):
        return dest
    _download(rel_path, dest, conditional=True)
    return dest


def stream_get(rel_path: str) -> Iterator[bytes]:
    """The object's bytes in 1 MiB chunks, from the cache when present, otherwise straight from the network.

    Network streams are not cached (use ``cached_get`` for that).
    """
    local = cache_path(rel_path)
    if local.exists():
        with open(local, "rb") as fh:
            while chunk := fh.read(config.CHUNK):
                yield chunk
        return
    with _request(rel_path) as reply:
        first = True
        while chunk := reply.read(config.CHUNK):
            if first:
                first = False
                if is_error_body(chunk):
                    raise NotFound(rel_path, "error body")
            yield chunk


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while chunk := fh.read(config.CHUNK):
            h.update(chunk)
    return h.hexdigest()


def load_json(path: Path):
    return orjson.loads(path.read_bytes())


# ---------------------------------------------------------------------------------------------------------------
# Seed import


class SeedReport(BaseModel):
    copied: int = 0
    present: int = 0
    skipped: list[str] = Field(default_factory=list)  # "src: why"


def _validate_seed(src: Path) -> str | None:
    """None when the file is usable, else the reason it is not."""
    raw_head = src.open("rb").read(ERROR_BODY_MAX + 1)
    if is_error_body(raw_head):
        return "error body"
    if src.suffix == ".json":
        try:
            orjson.loads(src.read_bytes())
        except orjson.JSONDecodeError as exc:
            return f"bad JSON: {exc}"
    elif src.suffix == ".jsonl":
        try:
            for _ in iter_jsonl(src):
                pass
        except orjson.JSONDecodeError as exc:
            return f"bad JSONL: {exc}"
    return None


def _seed_copy(src: Path, dest: Path, report: SeedReport, *, expect_sha: str | None = None) -> None:
    if not src.exists():
        report.skipped.append(f"{src.relative_to(config.SEED)}: missing")
        return
    if dest.exists():
        report.present += 1
        return
    why = _validate_seed(src)
    if why is None and expect_sha is not None and sha256_file(src) != expect_sha:
        why = "sha256 differs from its name"
    if why is not None:
        report.skipped.append(f"{src.relative_to(config.SEED)}: {why}")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(".seed-" + dest.name)
    shutil.copyfile(src, tmp)
    os.replace(tmp, dest)
    report.copied += 1


def import_seed() -> SeedReport:
    """Copy the files already downloaded in seed/ into their cache/ paths so nothing is fetched twice.

    Never overwrites a cached file (a cached mutable object is newer than the seed).
    """
    rep = SeedReport()
    c = cache_path

    for n in range(132, 182):
        _seed_copy(config.SEED / f"new/r{n}.json", c(config.round_rel(n)), rep)
    _seed_copy(config.SEED / "plan_dl/r182.json", c(config.round_rel(182)), rep)

    for src in sorted((config.SEED / "new/batches").glob("r*.batch.json")):
        n = int(src.name[1:].split(".")[0])
        _seed_copy(src, c(config.batch_rel(n)), rep)

    hex64 = re.compile(r"[0-9a-f]{64}")
    for src in sorted((config.SEED / "new/pool").glob("*.json")):
        if hex64.fullmatch(src.stem):
            _seed_copy(src, c(config.active_rel(src.stem)), rep, expect_sha=src.stem)
    for src in sorted((config.SEED / "dl2").glob("public_pool_active_*.json")):
        sha = src.stem.removeprefix("public_pool_active_")
        if hex64.fullmatch(sha):
            _seed_copy(src, c(config.active_rel(sha)), rep, expect_sha=sha)

    for src in sorted((config.SEED / "rot").glob("rot*.json")):
        n = int(src.stem[3:])
        _seed_copy(src, c(config.rotation_rel(n)), rep)
    _seed_copy(config.SEED / "dl2/public_pool_rotation_r000181.json", c(config.rotation_rel(181)), rep)

    irt_src = config.SEED / "plan_dl/irt181.json"
    if irt_src.exists():
        snap = load_json(irt_src).get("snapshot_id")
        if snap:
            _seed_copy(irt_src, c(config.irt_rel(snap)), rep)

    manifest_src = config.SEED / "new/pool/MANIFEST.jsonl"
    shard_sha: dict[str, str] = {}
    for row in iter_jsonl(manifest_src):
        if "shard" in row:
            shard_sha[row["shard"]] = row["sha256"]
    for line in (config.SEED / "dl/shardlist.txt").read_text().splitlines():
        parts = line.split()
        if len(parts) == 2:
            shard_sha.setdefault(parts[1], parts[0])
    for src in sorted((config.SEED / "dl/sh2").glob("*.jsonl")):
        sha = shard_sha.get(src.name)
        if sha is None:
            rep.skipped.append(f"{src.relative_to(config.SEED)}: not in the manifest")
            continue
        _seed_copy(src, c(config.shard_rel(src.name, sha)), rep, expect_sha=sha)

    pairs: list[tuple[str, str]] = [
        ("new/pool/MANIFEST.jsonl", config.RESERVE_MANIFEST),
        ("new/pool/withdrawn.jsonl", config.WITHDRAWN),
        ("plan_dl/public_pool_retired_tasks.json", config.RETIRED_TASKS),
        ("new/pool/math_pool_v2_1.jsonl", config.BASE_CATALOG_REL),
        ("dl2/generator_accepted-all.jsonl", config.GEN_ACCEPTED),
        ("dl2/generator_sidelined.jsonl", config.GEN_SIDELINED),
        ("dl2/generator_state.json", config.GEN_STATE),
        ("plan_dl/generator_payout.json", config.GEN_PAYOUT),
        ("plan_dl/generator_epochs_20261128T2000Z_manifest.json", "generator/epochs/20261128T2000Z/manifest.json"),
        ("pub/confirmation-stats.json", config.CONFIRMATION_STATS),
        ("pub/head_chain.json", config.HEAD_CHAIN),
        ("pub/mining.json", config.MINING),
        ("dl2/public_pool_retired.json", "public/pool/retired.json"),
        ("dl2/public_pool_summary.json", "public/pool/summary.json"),
        ("plan_dl/public_pull_index.json", config.PULL_INDEX),
        ("plan_dl/public_benchmarks.json", "public/benchmarks.json"),
        ("plan_dl/public_rollouts_index.json", "public/rollouts/index.json"),
        ("plan_dl/head.json", "public/head.json"),
        ("plan_dl/winner-stats.json", "public/winner-stats.json"),
        ("plan_dl/meta181.json", config.rollout_meta_rel(181)),
    ]
    for src_rel, dest_rel in pairs:
        _seed_copy(config.SEED / src_rel, c(dest_rel), rep)

    # Epoch results: the file names its own epoch.
    res_src = config.SEED / "plan_dl/gen_results.json"
    if res_src.exists():
        epoch = load_json(res_src).get("epoch")
        if epoch:
            _seed_copy(res_src, c(config.gen_results_rel(epoch)), rep)
    # Epoch intake: match its sha against the state's published epochs.
    intake_src = config.SEED / "plan_dl/gen_intake.jsonl"
    state_src = config.SEED / "dl2/generator_state.json"
    if intake_src.exists() and state_src.exists():
        sha = sha256_file(intake_src)
        for ep in load_json(state_src).get("published_epochs", []):
            if ep.get("intake_sha256") == sha:
                _seed_copy(intake_src, c(f"generator/epochs/{ep['epoch']}/intake.jsonl"), rep)
                break

    # The hand audit is not a public object: it is tracked in the repo.
    for name in ("verdicts_merged.json", "sample.json"):
        _seed_copy(config.SEED / "new/check" / name, config.AUDIT_DIR / name, rep)

    # Parameter snapshots from the seeded mining.json copies (one per distinct params_hash).
    for src_rel in ("pub/mining.json", "dl2/mining.json"):
        src = config.SEED / src_rel
        if src.exists() and _validate_seed(src) is None:
            if snapshot_params(load_json(src)):
                rep.copied += 1
    return rep




# ---------------------------------------------------------------------------------------------------------------
# Parameter snapshots


def snapshot_params(mining: dict) -> bool:
    """Write ``mining["params"]`` to cache/params/<params_hash>.json unless that hash has one. True when written."""
    phash, params = mining.get("params_hash"), mining.get("params")
    if not isinstance(phash, str) or not re.fullmatch(r"[0-9a-f]{16,128}", phash) or not isinstance(params, dict):
        return False
    dest = cache_path(f"{config.PARAMS_DIR_REL}/{phash}.json")
    if dest.exists():
        return False
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(".tmp-" + dest.name)
    tmp.write_bytes(orjson.dumps(params, option=orjson.OPT_INDENT_2 | orjson.OPT_SORT_KEYS))
    os.replace(tmp, dest)
    return True


# ---------------------------------------------------------------------------------------------------------------
# Merged pull requests (GitHub CLI when installed, else the public REST API)


class GhError(RuntimeError):
    pass


class GithubReport(BaseModel):
    ok: bool = True
    calls: int = 0
    merged_in_window: int = 0
    new_prs: int = 0
    error: str | None = None


def _gh_rest(path: str):
    """GET api.github.com/<path>. Unauthenticated (60 requests an hour) unless env GITHUB_TOKEN is set. A refresh
    makes one to three list calls plus one per newly merged PR, so a 30-minute schedule stays far below the limit.
    Stops early when the remaining budget is nearly spent, so the cached pulls.json is kept rather than half-updated."""
    headers = {"Accept": "application/vnd.github+json", "User-Agent": config.USER_AGENT,
               "X-GitHub-Api-Version": "2022-11-28"}
    if token := os.environ.get("GITHUB_TOKEN", "").strip():
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(f"https://api.github.com/{path}", headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=config.GH_TIMEOUT_S) as resp:
            body = resp.read()
            remaining = resp.headers.get("X-RateLimit-Remaining")
    except urllib.error.HTTPError as exc:
        reset = exc.headers.get("X-RateLimit-Reset") if exc.headers else None
        hint = f", rate limit resets in {max(0, int(reset) - int(time.time())) // 60} min" if reset else ""
        raise GhError(f"GitHub {path}: HTTP {exc.code}{hint}") from None
    except (OSError, TimeoutError) as exc:
        raise GhError(f"GitHub {path}: {exc}") from None
    try:
        data = orjson.loads(body)
    except orjson.JSONDecodeError as exc:
        raise GhError(f"GitHub {path}: bad JSON: {exc}") from None
    if remaining is not None and remaining.isdigit() and int(remaining) < config.GH_REST_RESERVE:
        raise GhError(f"GitHub rate limit nearly spent ({remaining} left); keeping the cached list")
    return data


def _gh(path: str, rep: GithubReport):
    rep.calls += 1
    if shutil.which("gh") is None:
        return _gh_rest(path)
    try:
        out = subprocess.run(["gh", "api", "-H", "Accept: application/vnd.github+json", path],
                             capture_output=True, timeout=config.GH_TIMEOUT_S, check=False)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise GhError(f"gh api {path}: {exc}") from None
    if out.returncode != 0:
        raise GhError(f"gh api {path}: exit {out.returncode}: {out.stderr.decode('utf-8', 'replace').strip()[:200]}")
    try:
        return orjson.loads(out.stdout)
    except orjson.JSONDecodeError as exc:
        raise GhError(f"gh api {path}: bad JSON: {exc}") from None


def _iso_to_unix(text: str | None) -> int | None:
    if not text:
        return None
    return int(datetime.fromisoformat(text.replace("Z", "+00:00")).timestamp())


def _pr_files(number: int, rep: GithubReport) -> list[str]:
    """File paths of a merged PR, fetched once and cached forever."""
    dest = cache_path(f"{config.GITHUB_DIR_REL}/pr_files/{number}.json")
    if dest.exists():
        return orjson.loads(dest.read_bytes())
    paths: list[str] = []
    page = 1
    while True:
        batch = _gh(f"repos/{config.GITHUB_REPO}/pulls/{number}/files?per_page=100&page={page}", rep)
        paths += [f["filename"] for f in batch if isinstance(f, dict) and f.get("filename")]
        if len(batch) < 100 or page >= 30:  # the API lists at most 3,000 files
            break
        page += 1
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(orjson.dumps(paths))
    rep.new_prs += 1
    return paths


def _pull_request(raw: dict, paths: list[str]) -> PullRequest:
    v2 = [p for p in paths if p.startswith("v2/")]
    return PullRequest(
        number=int(raw["number"]), title=str(raw.get("title") or ""), url=str(raw.get("html_url") or ""),
        merged_at=_iso_to_unix(raw.get("merged_at")) or 0, base=str((raw.get("base") or {}).get("ref") or ""),
        head=str((raw.get("head") or {}).get("ref") or ""), touches_v2=bool(v2), n_files=len(paths),
        v2_files=v2[:40],
        guard=is_guard_pr(str(raw.get("title") or ""), paths),
    )


GUARD_DIR = "v2/sn120_v2/guard/"
GUARD_TITLE = re.compile(r"pool[- ]quality guard|quality guard|pool guard", re.IGNORECASE)


def is_guard_pr(title: str, paths: list[str]) -> bool:
    """The PR changes the pool-quality guard: a file under v2/sn120_v2/guard/, or the title names that guard.
    Other guards ("info-guard" in miner fetches) do not count."""
    return any(p.startswith(GUARD_DIR) for p in paths) or bool(GUARD_TITLE.search(title))


def rederive_pulls() -> int:
    """Recompute the derived fields of cache/github/pulls.json from the cached per-PR file lists (no gh calls).
    Returns how many rows changed."""
    out = cache_path(f"{config.GITHUB_DIR_REL}/pulls.json")
    prs = store.pull_requests()
    changed, rows = 0, []
    for pr in prs:
        files = cache_path(f"{config.GITHUB_DIR_REL}/pr_files/{pr.number}.json")
        paths = orjson.loads(files.read_bytes()) if files.exists() else None
        upd = dict(guard=is_guard_pr(pr.title, paths if paths is not None else pr.v2_files))
        if paths is not None:
            v2 = [p for p in paths if p.startswith("v2/")]
            upd.update(touches_v2=bool(v2), n_files=len(paths), v2_files=v2[:40])
        new = pr.model_copy(update=upd)
        changed += new != pr
        rows.append(new)
    if prs:
        tmp = out.with_name(".tmp-" + out.name)
        tmp.write_bytes(orjson.dumps([pr.model_dump() for pr in rows], option=orjson.OPT_INDENT_2))
        os.replace(tmp, out)
        store.pull_requests.cache_clear()
    return changed


def refresh_pulls(since: int) -> GithubReport:
    """Update cache/github/pulls.json with PRs merged at or after ``since`` (Unix seconds). Never raises."""
    rep = GithubReport()
    out = cache_path(f"{config.GITHUB_DIR_REL}/pulls.json")
    try:
        kept: dict[int, PullRequest] = {pr.number: pr for pr in store.pull_requests()}
        page = 1
        while True:
            rows = _gh(f"repos/{config.GITHUB_REPO}/pulls?state=closed&sort=updated&direction=desc"
                       f"&per_page=100&page={page}", rep)
            if not rows:
                break
            for raw in rows:
                merged = _iso_to_unix(raw.get("merged_at"))
                if merged is None or merged < since:
                    continue
                n = int(raw["number"])
                kept[n] = _pull_request(raw, _pr_files(n, rep))
            if all((_iso_to_unix(r.get("updated_at")) or 0) < since for r in rows) or len(rows) < 100 or page >= 20:
                break
            page += 1
        prs = sorted((pr for pr in kept.values() if pr.merged_at >= since), key=lambda pr: (pr.merged_at, pr.number))
        rep.merged_in_window = len(prs)
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_name(".tmp-" + out.name)
        tmp.write_bytes(orjson.dumps([pr.model_dump() for pr in prs], option=orjson.OPT_INDENT_2))
        os.replace(tmp, out)
        store.pull_requests.cache_clear()
    except GhError as exc:
        rep.ok, rep.error = False, str(exc)
    return rep


# ---------------------------------------------------------------------------------------------------------------
# Refresh


class RefreshError(RuntimeError):
    """A refresh failed; the state file records it."""


class RefreshReport(BaseModel):
    window_start: int
    latest_round: int | None = None
    rounds: list[int] = Field(default_factory=list)
    new_rounds: list[int] = Field(default_factory=list)
    batch_rounds: list[int] = Field(default_factory=list)
    applied_without_batch: list[int] = Field(default_factory=list)
    fetched: int = 0
    mb: float = 0.0
    bytes: int = 0
    requests: int = 0
    not_modified: int = 0
    heavy_refreshed: list[str] = Field(default_factory=list)
    missing: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)
    github: GithubReport | None = None


_ROUND_RE = re.compile(r"public/rounds/r(\d+)/round\.json$")
HEAVY = (config.RETIRED_TASKS, config.GEN_ACCEPTED)  # large mutable objects, refreshed only when needed


def _try(rel: str, rep: RefreshReport, *, refresh: bool = False) -> Path | None:
    try:
        return cached_get(rel, refresh=refresh)
    except NotFound:
        rep.missing.append(rel)
    except FetchError as exc:
        rep.errors.append(str(exc))
    return None


def _missing_question_ids(n: int) -> bool:
    """True when round n's draw names an id that neither the base catalog, the shards nor retired_tasks hold."""
    rnd = store.round(n)
    ids = set((rnd.get("draw") or {}).get("task_ids") or [])
    if not ids:
        return False
    try:
        ids -= {r["id"] for r in iter_jsonl(store.base_catalog_path())}
    except store.BaseCatalogMissing:
        pass
    for m in store.reserve_manifest():
        if ids and cache_path(m.rel).exists():
            ids -= {r["id"] for r in iter_jsonl(cache_path(m.rel))}
    if ids:
        ids -= {r["id"] for r in store.retired_tasks()}
    return bool(ids)


def _missing_submitters() -> bool:
    """True when a gen: shard row has no matching (epoch, task_id) row in accepted-all.jsonl."""
    acc = {(str(r.get("epoch")), str(r.get("task_id") or r.get("id"))) for r in store.iter_accepted()}
    for m in store.reserve_manifest():
        if not m.shard.split("-", 1)[-1].startswith("sn120-generator") or not cache_path(m.rel).exists():
            continue
        for r in iter_jsonl(cache_path(m.rel)):
            parts = str(r.get("source") or "").split(";", 1)[0].split(":")
            if len(parts) >= 3 and (parts[1], parts[2]) not in acc:
                return True
    return False


def _refresh_body(start: int, baseline: int | None, rep: RefreshReport, *, github: bool) -> None:
    before = set(store.all_rounds())
    index_path = cached_get(config.PULL_INDEX, refresh=True)
    files = set(load_json(index_path).get("files", []))
    rounds = sorted(n for p in files if (m := _ROUND_RE.match(p)) and (n := int(m.group(1))) >= start)
    rep.rounds = rounds
    rep.latest_round = rounds[-1] if rounds else None

    for n in rounds:
        rpath = _try(config.round_rel(n), rep)
        if rpath is None:
            continue
        if n not in before:
            rep.new_rounds.append(n)
        rnd = load_json(rpath)
        if rnd.get("outcome") == "applied":
            if config.batch_rel(n) in files and _try(config.batch_rel(n), rep) is not None:
                rep.batch_rounds.append(n)
            else:
                rep.applied_without_batch.append(n)
        snaps = {rnd.get("irt_snapshot_id"), (rnd.get("draw") or {}).get("snapshot_id")}
        for snap in sorted(s for s in snaps if s):
            _try(config.irt_rel(snap), rep)
        sha = (rnd.get("pool") or {}).get("active_sha")
        if sha:
            _try(config.active_rel(sha), rep)
    store.clear_caches()

    if rounds:
        _try(config.rotation_rel(rounds[-1]), rep)  # immutable: downloads only when the latest round is new

    mpath = _try(config.RESERVE_MANIFEST, rep, refresh=True)
    if mpath is not None:
        store.reserve_manifest.cache_clear()
        for row in store.reserve_manifest():
            had = cache_path(row.rel).exists()
            got = _try(row.rel, rep)
            if got is not None and not had and sha256_file(got) != row.sha256:
                got.unlink()
                rep.errors.append(f"{row.rel}: sha256 mismatch, removed")

    for rel in (config.WITHDRAWN, config.CONFIRMATION_STATS, config.HEAD_CHAIN, config.MINING, config.BENCHMARKS,
                "public/pool/summary.json", "public/pool/retired.json", config.LLMS_TXT):
        _try(rel, rep, refresh=True)
    mining_path = cache_path(config.MINING)
    if mining_path.exists():
        snapshot_params(load_json(mining_path))

    spath = _try(config.GEN_STATE, rep, refresh=True)
    for rel in (config.GEN_SIDELINED, config.GEN_PAYOUT):
        _try(rel, rep, refresh=True)

    latest_changed = baseline is None or rep.latest_round != baseline
    for rel in HEAVY:
        need = latest_changed or not cache_path(rel).exists()
        if not need and rep.latest_round is not None:
            need = _missing_question_ids(rep.latest_round) if rel == config.RETIRED_TASKS else _missing_submitters()
        if need:
            _try(rel, rep, refresh=True)
            rep.heavy_refreshed.append(rel)

    if spath is not None:
        for ep in load_json(spath).get("published_epochs", []):
            epoch = ep.get("epoch")
            # A void epoch publishes no results (its entry has no "results" link).
            if epoch and (ep.get("results") or ep.get("status") not in (None, "void")):
                _try(config.gen_results_rel(epoch), rep)
    store.clear_caches()

    if github and rounds:
        first = store.round(rounds[0])
        since = int(first.get("opened_at") or 0) - config.PR_WINDOW_SLACK_S
        rep.github = refresh_pulls(since)
        if not rep.github.ok:
            rep.errors.append(f"github: {rep.github.error}")


def _write_state(state: RefreshState, rep: RefreshReport) -> None:
    config.STATE.mkdir(parents=True, exist_ok=True)
    tmp = config.REFRESH_STATE.with_name(".tmp-" + config.REFRESH_STATE.name)
    tmp.write_bytes(orjson.dumps(state.model_dump(), option=orjson.OPT_INDENT_2))
    os.replace(tmp, config.REFRESH_STATE)
    stamp = datetime.fromtimestamp(state.finished_at, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    line = (f"{stamp} ok={state.ok} latest=r{state.latest_round} new={state.new_rounds} "
            f"objects={state.fetched_objects} bytes={state.fetched_bytes} requests={rep.requests} "
            f"not_modified={rep.not_modified} github_ok={state.github_ok} "
            f"error={state.error!r}\n")
    with open(config.REFRESH_LOG, "a", encoding="utf-8") as fh:
        fh.write(line)
    store.refresh_state.cache_clear()


def refresh(window_start: int | None = None, *, verbose: bool = True, github: bool = True) -> RefreshReport:
    """Bring cache/ up to date for the window: every closed round >= window_start and what it names.

    Incremental: immutable objects are fetched once; mutable ones are re-fetched with conditional requests; the
    large mutable ones (retired_tasks, accepted-all) only when the latest round changed or a needed id is
    missing. Always writes state/refresh.json and appends a line to state/refresh.log, success or failure.
    """
    start = config.window_start() if window_start is None else int(window_start)
    rep = RefreshReport(window_start=start)
    prev = store.refresh_state()
    baseline = prev.baseline_round if prev else None
    started = int(time.time())
    s0 = STATS.model_copy()
    error: str | None = None
    crashed = False
    try:
        _refresh_body(start, baseline, rep, github=github)
    except Exception as exc:  # recorded in the state file, then re-raised as one clean error
        crashed = True
        error = f"{type(exc).__name__}: {exc}"[:300]
    finally:
        rep.fetched = STATS.fetched - s0.fetched
        rep.bytes = STATS.bytes - s0.bytes
        rep.mb = round(rep.bytes / 1e6, 2)
        rep.requests = STATS.requests - s0.requests
        rep.not_modified = STATS.not_modified - s0.not_modified
        ok = error is None and not any(not e.startswith("github:") for e in rep.errors)
        if error is None and not ok:
            error = "; ".join(e for e in rep.errors if not e.startswith("github:"))[:300]
        state = RefreshState(
            started_at=started, finished_at=int(time.time()), ok=ok, error=error,
            fetched_objects=rep.fetched, fetched_bytes=rep.bytes, latest_round=rep.latest_round,
            new_rounds=rep.new_rounds, github_ok=bool(rep.github and rep.github.ok),
            window_start=start, requests=rep.requests, not_modified=rep.not_modified,
            gh_calls=rep.github.calls if rep.github else 0,
            baseline_round=rep.latest_round if ok else baseline,
        )
        _write_state(state, rep)
    if verbose:
        print(f"refresh from r{start}: {len(rep.rounds)} closed rounds (latest r{rep.latest_round}, "
              f"new {rep.new_rounds or 'none'}); {rep.requests} requests ({rep.not_modified} not modified), "
              f"fetched {rep.fetched} objects, {rep.bytes / 1e6:.2f} MB")
        if rep.heavy_refreshed:
            print(f"  large objects checked: {', '.join(rep.heavy_refreshed)}")
        if rep.github:
            g = rep.github
            print(f"  github: ok={g.ok} calls={g.calls} merged PRs in window={g.merged_in_window} new={g.new_prs}")
        if rep.applied_without_batch:
            print(f"  crowned rounds without a batch: {rep.applied_without_batch}")
        for rel in rep.missing:
            print(f"  missing (404): {rel}")
        for err in rep.errors:
            print(f"  error: {err}")
    if crashed:
        raise RefreshError(state.error or "refresh failed")
    return rep
