"""Typed, cached loaders over cache/.

Big parsed objects sit in small LRUs (two rotation files, two batches, eight IRT snapshots), so a pass over the
window never holds many large files at once. ``Draw`` is a compact view of a round's test that hides the key
differences between older and newer round files. ``retest_sides`` says which of a retest's two sets of sample strings
is the model with the crown folded in, which older and newer rounds store the other way round.
"""

from __future__ import annotations

import hashlib
import re
from functools import cached_property, lru_cache
from pathlib import Path
from typing import Iterator, Literal

import orjson
from pydantic import BaseModel, ConfigDict, Field

from . import config

_ROUND_DIR = re.compile(r"r(\d+)$")
_ROUND_ID = re.compile(r"r\d+")  # a round id as the public files write it, e.g. "r000175"


def cache_path(rel_path: str) -> Path:
    """Local path of a public object under cache/ (same relative path as on affine.io)."""
    rel = rel_path.lstrip("/")
    if ".." in Path(rel).parts:
        raise ValueError(f"bad relative path {rel_path!r}")
    return config.CACHE / rel


class BaseCatalogMissing(FileNotFoundError):
    pass


@lru_cache(maxsize=1)
def base_catalog_path() -> Path:
    """The base question catalog: cache/ first, then the tracked copy in data_static/, whichever matches the sha256."""
    for path in (cache_path(config.BASE_CATALOG_REL), config.BASE_CATALOG_STATIC):
        if path.exists():
            h = hashlib.sha256()
            with open(path, "rb") as fh:
                while chunk := fh.read(config.CHUNK):
                    h.update(chunk)
            if h.hexdigest() == config.BASE_CATALOG_SHA256:
                return path
    raise BaseCatalogMissing(f"no copy of the base catalog with sha256 {config.BASE_CATALOG_SHA256[:12]}")


def iter_jsonl(path: Path) -> Iterator[dict]:
    with open(path, "rb") as fh:
        for line in fh:
            line = line.strip()
            if line:
                yield orjson.loads(line)


def _load(rel: str):
    path = cache_path(rel)
    if not path.exists():
        raise FileNotFoundError(f"not cached: {rel} (run `python3 -m affinewatch refresh`)")
    return orjson.loads(path.read_bytes())


def _load_opt(rel: str):
    path = cache_path(rel)
    return orjson.loads(path.read_bytes()) if path.exists() else None


# ---------------------------------------------------------------------------------------------------------------
# Rounds


def all_rounds() -> list[int]:
    """Every cached round number that has a round.json, regardless of the window."""
    root = cache_path("public/rounds")
    if not root.exists():
        return []
    out = []
    for d in root.iterdir():
        m = _ROUND_DIR.match(d.name)
        if m and (d / "round.json").exists():
            out.append(int(m.group(1)))
    return sorted(out)


def rounds(start: int | None = None) -> list[int]:
    """Sorted round numbers in the window (>= start, default the configured window start) with a round.json."""
    lo = config.window_start() if start is None else start
    return [n for n in all_rounds() if n >= lo]


def latest_round() -> int | None:
    rs = all_rounds()
    return rs[-1] if rs else None


@lru_cache(maxsize=16)
def round(n: int) -> dict:  # noqa: A001 - the public name the other modules code against
    """The parsed round.json of round n. Raises FileNotFoundError when not cached."""
    return _load(config.round_rel(n))


@lru_cache(maxsize=2)
def batch(n: int) -> dict | None:
    """The crowned training file of round n, or None when the round has none cached."""
    return _load_opt(config.batch_rel(n))


def has_batch(n: int) -> bool:
    return cache_path(config.batch_rel(n)).exists()


def batch_rounds(start: int | None = None) -> list[int]:
    return [n for n in rounds(start) if has_batch(n)]


@lru_cache(maxsize=8)
def irt(snapshot_id: str) -> dict:
    """An IRT snapshot: head_ability, tasks{id: [difficulty, information, rounds_seen, sampling_mass]}, ..."""
    return _load(config.irt_rel(snapshot_id))


def irt_snapshot_id(n: int) -> str | None:
    r = round(n)
    return r.get("irt_snapshot_id") or (r.get("draw") or {}).get("snapshot_id")


def irt_for_round(n: int) -> dict | None:
    """The IRT snapshot round n names (its draw was made from it), or None when unnamed or not cached."""
    snap = irt_snapshot_id(n)
    if not snap or not cache_path(config.irt_rel(snap)).exists():
        return None
    return irt(snap)


def active_sha(n: int) -> str | None:
    return (round(n).get("pool") or {}).get("active_sha")


@lru_cache(maxsize=64)
def active_by_sha(sha: str) -> frozenset[str] | None:
    data = _load_opt(config.active_rel(sha))
    if data is None:
        return None
    ids = data.get("ids", data.get("active_ids", [])) if isinstance(data, dict) else data
    return frozenset(ids)


def active(n: int) -> frozenset[str] | None:
    """The active pool (10,000 ids) of round n, or None when the round has no pool block or it is not cached."""
    sha = active_sha(n)
    return active_by_sha(sha) if sha else None


@lru_cache(maxsize=2)
def rotation(n: int) -> dict | None:
    """The 18 MB rotation file of round n (candidate_ranking, ledger, ...) or None when not cached."""
    return _load_opt(config.rotation_rel(n))


def rotation_rounds() -> list[int]:
    root = cache_path("public/pool/rotation")
    if not root.exists():
        return []
    return sorted(int(p.stem[1:]) for p in root.glob("r*.json"))


# ---------------------------------------------------------------------------------------------------------------
# Draw view


class Draw(BaseModel):
    """A round's test as one letter per draw position, with the key differences of older rounds smoothed over.

    Positions index ``task_ids`` (anchors included); ``gate_positions`` are the ones that count toward delta.
    ``head`` holds the head (null M) sample strings, zero to two of them. ``entries`` maps queue_pos to the
    entry's first outcome string (every LoRA in the window has exactly one sample).
    """

    model_config = ConfigDict(frozen=True)

    round: int
    outcome: str
    snapshot_id: str | None = None
    round_seed: str | None = None
    task_ids: list[str]
    weights: list[float]
    anchor_ids: list[str] = Field(default_factory=list)
    anchor_p: list[float] = Field(default_factory=list)
    gate_positions: list[int]
    anchor_positions: list[int] = Field(default_factory=list)
    head: list[str] = Field(default_factory=list)
    winner_uid: int | None = None
    winner: str | None = None
    entries: dict[int, str] = Field(default_factory=dict)
    entry_samples: dict[int, list[str]] = Field(default_factory=dict)
    entry_uid: dict[int, int] = Field(default_factory=dict)
    entry_status: dict[int, str | None] = Field(default_factory=dict)

    @property
    def n_gate(self) -> int:
        return len(self.gate_positions)

    @cached_property
    def anchor_set(self) -> frozenset[str]:
        return frozenset(self.anchor_ids)

    @cached_property
    def position(self) -> dict[str, int]:
        """task id -> its first position in the draw."""
        out: dict[str, int] = {}
        for i, t in enumerate(self.task_ids):
            out.setdefault(t, i)
        return out

    @cached_property
    def gate_ids(self) -> list[str]:
        return [self.task_ids[i] for i in self.gate_positions]

    def gate_positions_of(self, ids) -> list[int]:
        """Gate positions whose task id is in ``ids`` (any container supporting ``in``)."""
        return [i for i in self.gate_positions if self.task_ids[i] in ids]

    def gate_positions_not_in(self, ids) -> list[int]:
        return [i for i in self.gate_positions if self.task_ids[i] not in ids]

    @property
    def winner_queue_pos(self) -> int | None:
        for q, s in self.entry_status.items():
            if s == "winner":
                return q
        return None


def _head_strings(null_outcomes) -> list[str]:
    if isinstance(null_outcomes, dict):
        out: list[str] = []
        for box in sorted(null_outcomes):
            out.extend(null_outcomes[box] or [])
        return out
    if isinstance(null_outcomes, list):
        return [s for s in null_outcomes if isinstance(s, str)]
    return []


def _int_or_none(v) -> int | None:
    try:
        return None if v is None else int(v)
    except (TypeError, ValueError):
        return None


@lru_cache(maxsize=None)
def draw(n: int) -> Draw | None:
    """The Draw view of round n, or None when the round has no draw (some no_decision rounds)."""
    r = round(n)
    d = r.get("draw")
    if not d and r.get("task_ids"):
        d = {k: r.get(k) for k in ("task_ids", "weights", "anchor_ids", "anchor_p", "round_seed", "snapshot_id")}
    if not d or not d.get("task_ids"):
        return None
    task_ids = list(d["task_ids"])
    weights = [float(w) for w in d.get("weights") or [1.0] * len(task_ids)]
    anchor_ids = list(d.get("anchor_ids") or (r.get("anchors") or {}).get("ids") or [])
    aset = set(anchor_ids)
    gate = [i for i, t in enumerate(task_ids) if t not in aset]
    anc = [i for i, t in enumerate(task_ids) if t in aset]
    entries: dict[int, str] = {}
    samples: dict[int, list[str]] = {}
    uid: dict[int, int] = {}
    status: dict[int, str | None] = {}
    for e in r.get("entries") or []:
        q = int(e["queue_pos"])
        status[q] = e.get("status")
        if e.get("uid") is not None:
            uid[q] = int(e["uid"])
    for e in r.get("entry_outcomes") or []:
        q = int(e["queue_pos"])
        outs = [s for s in e.get("outcomes") or [] if isinstance(s, str)]
        if outs:
            entries[q] = outs[0]
            samples[q] = outs
        status.setdefault(q, e.get("status"))
        if e.get("uid") is not None:
            uid.setdefault(q, int(e["uid"]))
    winner = r.get("winner_outcomes") or []
    return Draw(
        round=n,
        outcome=str(r.get("outcome")),
        snapshot_id=d.get("snapshot_id") or r.get("irt_snapshot_id"),
        round_seed=d.get("round_seed") or r.get("round_seed"),
        task_ids=task_ids,
        weights=weights,
        anchor_ids=anchor_ids,
        anchor_p=[float(p) for p in d.get("anchor_p") or []],
        gate_positions=gate,
        anchor_positions=anc,
        head=_head_strings(r.get("null_outcomes")),
        winner_uid=_int_or_none(r.get("winner_uid")),
        winner=winner[0] if winner else None,
        entries=entries,
        entry_samples=samples,
        entry_uid=uid,
        entry_status=status,
    )


RetestRule = Literal["merged_at_once", "merge_after_retest"]


class RetestSides(BaseModel):
    """The two models a round that retests the previous crown runs on its draw, by role.

    Such a round (its ``confirmation.pending_round_id`` names the crown) holds the defending model's samples in
    ``null_outcomes`` and the other model's in ``parent_outcomes``. Which one has the crown folded in depends on the
    rule the round ran under:

    - ``merged_at_once`` (retests run up to round 174): the crown was merged when it won, so the defending model is
      the new model and ``parent_outcomes`` is the model before the crown;
    - ``merge_after_retest`` (retests run from round 176, which retested round 175's crown): a crown is merged only
      after it passes its retest, so the defending model is still the old model and ``parent_outcomes`` is the new one.

    The rule is read from the round's own file: the defending model's version (``head_version_id``) is the
    confirmation's ``parent_version_id`` exactly when the crown is not folded in yet. ``confirmation.merged`` cannot
    tell the rules apart: it is there only when a crown passed its retest under the newer rule.
    """

    model_config = ConfigDict(frozen=True)

    round: int  # the round that ran the retest
    crown_round: int
    rule: RetestRule
    new: list[str]  # sample strings of the model with the crown folded in
    old: list[str]  # sample strings of the model before the crown


def retest_sides(n: int) -> RetestSides | None:
    """The new and the old model's sample strings in the retest round n runs. None when round n retests no crown,
    lacks either set of strings, or does not name both versions the rule is read from."""
    r = round(n)
    c = r.get("confirmation")
    if not isinstance(c, dict) or not c.get("pending_round_id"):
        return None
    defending = _head_strings(r.get("null_outcomes"))
    po = r.get("parent_outcomes")
    other = [s for s in po if isinstance(s, str)] if isinstance(po, list) else []
    head, parent = r.get("head_version_id"), c.get("parent_version_id")
    if not defending or not other or not head or not parent:
        return None
    pending = head == parent  # the round still defends with the model before the crown
    return RetestSides(round=n, crown_round=config.round_num(c["pending_round_id"]),
                       rule="merge_after_retest" if pending else "merged_at_once",
                       new=other if pending else defending, old=defending if pending else other)


# ---------------------------------------------------------------------------------------------------------------
# Pool, confirmations, chain, audit


class WithdrawnRow(BaseModel):
    id: str
    reason: str
    added_at: str | None = None


@lru_cache(maxsize=1)
def withdrawn() -> dict[str, WithdrawnRow]:
    """Questions removed as broken, by id (the last row wins if an id repeats)."""
    path = cache_path(config.WITHDRAWN)
    out: dict[str, WithdrawnRow] = {}
    if path.exists():
        for row in iter_jsonl(path):
            if "id" in row:
                out[row["id"]] = WithdrawnRow(id=row["id"], reason=str(row.get("reason", "")),
                                              added_at=row.get("added_at"))
    return out


class ManifestRow(BaseModel):
    shard: str
    sha256: str
    count: int
    added_at: str | None = None

    @property
    def rel(self) -> str:
        return config.shard_rel(self.shard, self.sha256)


@lru_cache(maxsize=1)
def reserve_manifest() -> list[ManifestRow]:
    path = cache_path(config.RESERVE_MANIFEST)
    if not path.exists():
        return []
    return [ManifestRow(**row) for row in iter_jsonl(path) if "shard" in row]


def retired_tasks() -> list[dict]:
    """``public/pool/retired_tasks.json``: id, problem, answer of every retired question."""
    return _load_opt(config.RETIRED_TASKS) or []


class ConfirmationRow(BaseModel):
    model_config = ConfigDict(extra="allow")

    round_id: str
    uid: int
    hotkey: str | None = None
    z: float | None = None
    delta: float | None = None
    confirmation_round_id: str | None = None
    confirmation_z: float | None = None
    confirmation_delta: float | None = None
    confirmed: bool | None = None
    paid: bool | None = None
    status: str | None = None
    merged: bool | None = None

    @property
    def round(self) -> int:
        return config.round_num(self.round_id)

    @property
    def confirmation_round(self) -> int | None:
        return config.round_num(self.confirmation_round_id) if self.confirmation_round_id else None


@lru_cache(maxsize=1)
def confirmation_rows() -> list[ConfirmationRow]:
    data = _load_opt(config.CONFIRMATION_STATS) or {}
    return [ConfirmationRow(**row) for row in data.get("rows", [])]


class HeadStep(BaseModel):
    model_config = ConfigDict(extra="allow")

    round_id: str | None = None
    version_id: str
    from_version_id: str | None = None
    loras: list[dict] = Field(default_factory=list)

    @property
    def round(self) -> int | None:
        return config.round_num(self.round_id) if self.round_id else None

    @property
    def miner_uids(self) -> list[int]:
        return [int(x["miner_uid"]) for x in self.loras if x.get("miner_uid") is not None]


class HeadRevert(BaseModel):
    model_config = ConfigDict(extra="allow")

    at: int | None = None
    from_version_id: str | None = None
    to_version_id: str | None = None
    reason: str = ""
    reverted_version_ids: list[str] = Field(default_factory=list)


class HeadChain(BaseModel):
    model_config = ConfigDict(extra="allow")

    head_version_id: str | None = None
    steps: list[HeadStep] = Field(default_factory=list)
    reverts: list[HeadRevert] = Field(default_factory=list)


@lru_cache(maxsize=1)
def head_chain() -> HeadChain:
    data = _load_opt(config.HEAD_CHAIN) or {}
    return HeadChain(head_version_id=data.get("head_version_id"), steps=data.get("steps") or [],
                     reverts=data.get("reverts") or [])


class AuditRow(BaseModel):
    """One hand-checked test question."""

    id: str
    source: str  # id prefix, e.g. "gen"
    problem: str
    key: str
    final_verdict: str  # OK, ill_posed, multiple_answers, partial_key, wrong_key, needs_figure
    reason: str = ""
    origin: str | None = None  # the shard file the question came from

    @property
    def ok(self) -> bool:
        return self.final_verdict == "OK"


class AuditSample(BaseModel):
    model_config = ConfigDict(extra="allow")

    seed: str | int | None = None
    rounds: list[int]


@lru_cache(maxsize=1)
def audit_rows() -> list[AuditRow]:
    path = config.AUDIT_DIR / "verdicts_merged.json"
    if not path.exists():
        return []
    sample_path = config.AUDIT_DIR / "sample.json"
    origin: dict[str, str] = {}
    if sample_path.exists():
        for it in orjson.loads(sample_path.read_bytes()).get("items", []):
            if it.get("origin"):
                origin[it["id"]] = it["origin"]
    out = []
    for v in orjson.loads(path.read_bytes()):
        judged = v.get("second") if v.get("confirmed") and v.get("second") else v.get("first") or {}
        out.append(AuditRow(id=v["id"], source=v.get("source") or v["id"].split(":", 1)[0],
                            problem=v.get("problem", ""), key=v.get("key", ""),
                            final_verdict=v["final_verdict"], reason=str(judged.get("reason", "")),
                            origin=origin.get(v["id"])))
    return out


@lru_cache(maxsize=1)
def audit_sample() -> AuditSample | None:
    path = config.AUDIT_DIR / "sample.json"
    if not path.exists():
        return None
    data = orjson.loads(path.read_bytes())
    return AuditSample(seed=data.get("seed"), rounds=data.get("rounds") or [])


# ---------------------------------------------------------------------------------------------------------------
# Generator


def generator_state() -> dict | None:
    return _load_opt(config.GEN_STATE)


def generator_payout() -> dict | None:
    return _load_opt(config.GEN_PAYOUT)


def generator_results(epoch: str) -> dict | None:
    return _load_opt(config.gen_results_rel(epoch))


def iter_accepted() -> Iterator[dict]:
    path = cache_path(config.GEN_ACCEPTED)
    if path.exists():
        yield from iter_jsonl(path)


def iter_sidelined() -> Iterator[dict]:
    path = cache_path(config.GEN_SIDELINED)
    if path.exists():
        yield from iter_jsonl(path)


def mining() -> dict | None:
    return _load_opt(config.MINING)


# ---------------------------------------------------------------------------------------------------------------
# Outside benchmarks


class BenchDef(BaseModel):
    """One benchmark of ``public/benchmarks.json``."""

    model_config = ConfigDict(extra="ignore")

    id: str
    label: str
    enabled: bool = False
    in_avg: bool = False  # part of the published average


class BenchModel(BaseModel):
    """One model row: the launch model (kind genesis), a merged model (king), the last v1 king, or a reference."""

    model_config = ConfigDict(extra="ignore")

    model_id: str
    kind: str
    label: str | None = None  # the file's own name for the model, e.g. "Qwen3.5-9B"
    round_id: str | None = None  # "r000175" for a king, "genesis" for the launch model
    uid: int | None = None
    status: str | None = None

    @property
    def round(self) -> int | None:
        return config.round_num(self.round_id) if self.round_id and _ROUND_ID.fullmatch(self.round_id) else None


class BenchResult(BaseModel):
    """One model's result on one benchmark."""

    model_config = ConfigDict(extra="ignore")

    model_id: str
    benchmark_id: str
    score: float | None = None
    se: float | None = None
    n: int | None = None  # questions in the benchmark
    complete: bool = False  # False when the run lost samples
    run_at: float | None = None


class BenchmarksFile(BaseModel):
    """``public/benchmarks.json`` (version affine-bench-v2), the parts the dashboard reads."""

    model_config = ConfigDict(extra="ignore")

    version: str = ""
    updated_at: float | None = None
    benchmarks: list[BenchDef] = Field(default_factory=list)
    models: list[BenchModel] = Field(default_factory=list)
    results: list[BenchResult] = Field(default_factory=list)


def benchmarks() -> BenchmarksFile | None:
    """The outside-benchmark file, or None when it is not cached or cannot be read."""
    path = cache_path(config.BENCHMARKS)
    try:
        return BenchmarksFile.model_validate_json(path.read_bytes()) if path.exists() else None
    except (OSError, ValueError):  # a damaged or reshaped file leaves the benchmarks out, never the build
        return None


# ---------------------------------------------------------------------------------------------------------------
# Merged pull requests, parameter snapshots, refresh state


class PullRequest(BaseModel):
    """A merged pull request of AffineFoundation/affine (cache/github/pulls.json)."""

    number: int
    title: str
    url: str
    merged_at: int  # Unix seconds
    base: str
    head: str
    touches_v2: bool
    n_files: int
    v2_files: list[str]  # up to 40 paths under v2/
    guard: bool  # touches v2/sn120_v2/guard/ or the title mentions the guard


@lru_cache(maxsize=1)
def pull_requests() -> list[PullRequest]:
    """Merged PRs in the window, sorted by merged_at; empty when not fetched yet."""
    data = _load_opt(f"{config.GITHUB_DIR_REL}/pulls.json")
    return [PullRequest(**row) for row in data or []]


def params_snapshot(params_hash: str) -> dict | None:
    """The validator ``params`` dict published under ``params_hash`` (from mining.json), or None."""
    if not re.fullmatch(r"[0-9a-f]{16,128}", params_hash or ""):
        return None
    return _load_opt(f"{config.PARAMS_DIR_REL}/{params_hash}.json")


def params_hashes() -> list[str]:
    """Every params_hash with a snapshot, oldest snapshot first."""
    root = cache_path(config.PARAMS_DIR_REL)
    if not root.exists():
        return []
    files = sorted(root.glob("*.json"), key=lambda p: (p.stat().st_mtime, p.stem))
    return [p.stem for p in files if not p.name.startswith(".")]


class RefreshState(BaseModel):
    """The outcome of the last refresh (state/refresh.json). Times are Unix seconds."""

    started_at: int
    finished_at: int
    ok: bool
    error: str | None = None
    fetched_objects: int = 0
    fetched_bytes: int = 0
    latest_round: int | None = None
    new_rounds: list[int] = Field(default_factory=list)
    github_ok: bool = False
    window_start: int | None = None
    requests: int = 0
    not_modified: int = 0
    gh_calls: int = 0
    baseline_round: int | None = None  # latest round as of the last successful refresh


@lru_cache(maxsize=1)
def refresh_state() -> RefreshState | None:
    path = config.REFRESH_STATE
    if not path.exists():
        return None
    try:
        return RefreshState(**orjson.loads(path.read_bytes()))
    except (orjson.JSONDecodeError, ValueError):
        return None


def clear_caches() -> None:
    """Drop every LRU (after a refresh in the same process)."""
    for fn in (round, batch, irt, active_by_sha, rotation, draw, withdrawn, reserve_manifest, confirmation_rows,
               head_chain, audit_rows, audit_sample, pull_requests, refresh_state, base_catalog_path):
        fn.cache_clear()
