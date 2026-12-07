"""The poll: is there anything new on affine.io? Run every 2 minutes as ``python3 -m affinewatch poll``.

Two conditional GETs through the fetch layer (its stored ETag / Last-Modified and the cached copies the refresh
uses): the pull index and mining.json. What changed is decided from their content, against what the last poll saw
(``state/poll.json``), never from the HTTP status alone:

- the pull index's path list (its ``updated_at`` is left out): a closed round is a listed
  ``public/rounds/rNNN/round.json``; a round's archive is its listed ``public/rollouts/gate/rNNN/head.jsonl.gz``
  and ``winner.jsonl.gz``; every other path is compared as one hash per group: the pool and guard files
  (``public/pool/``), the generator files (``generator/``) and the rest (IRT snapshots, benchmark archives, ...);
- in mining.json, only the fields that change when something happens (``MINING_FIELDS`` and the defending model's
  version), not its queue and progress fields, which change every few minutes.

A closed round of the kept window whose archive is not listed yet is "waiting": while any round waits, the poll
also checks ``public/rollouts/index.json`` (a third conditional GET), so an archive listed there before the pull
index lists it is read at once. A published round of the window that is still unread and that no full run has
tried yet (a backlog over ``--new``) also calls for a run; a round a run tried and could not read is left to the
30-minute refresh, so a broken archive is not streamed every 2 minutes.

When anything changed, the caller (``__main__.cmd_poll``) runs the full run, refresh, derive and build, at once
and under the run lock it already holds. One line per poll goes to ``state/poll.log``.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import os
import re
import time
from pathlib import Path

import orjson
from pydantic import BaseModel, Field

from . import build, config, fetch, rollouts, store

MINING_FIELDS: dict[str, str] = {  # mining.json field -> what its change is called in the log
    "last_round": "a round closed",
    "params_hash": "the validator's parameters changed",
    "irt_snapshot_id": "the IRT snapshot changed",
    "recipe_id": "the recipe changed",
    "head": "the defending model changed",  # head_chain.head_version_id
}
GROUPS: dict[str, str] = {"public/pool/": "pool", "generator/": "generator"}  # path prefix -> group; else "files"
ARCHIVE_ROLES = ("head", "winner")

_ROUND = re.compile(r"public/rounds/r(\d+)/round\.json$")
_ARCHIVE = re.compile(r"public/rollouts/gate/r(\d+)/(head|winner)\.jsonl\.gz$")


def state_path() -> Path:
    return config.STATE / "poll.json"


def log_path() -> Path:
    return config.STATE / "poll.log"


class PollState(BaseModel):
    """``state/poll.json``: what the last poll saw on affine.io, and what it left to later polls."""

    checked_at: int = 0  # Unix seconds of the poll that wrote this state
    rounds: list[int] = Field(default_factory=list)  # closed rounds the pull index lists
    archives: dict[int, list[str]] = Field(default_factory=dict)  # round -> archive files listed ("head", "winner")
    groups: dict[str, str] = Field(default_factory=dict)  # "pool" / "generator" / "files" -> sha256 of its paths
    mining: dict[str, str] = Field(default_factory=dict)  # MINING_FIELDS -> the field's value as JSON
    waiting: list[int] = Field(default_factory=list)  # closed rounds of the window with no archive listed
    tried: list[int] = Field(default_factory=list)  # published rounds a full run tried and left unread
    last_run_at: int = 0  # Unix seconds of the last full run a poll started
    code_tried: str = ""  # a code revision a poll's run could not build: not tried again until something else changes


class Seen(BaseModel):
    """What the two files say now."""

    rounds: list[int] = Field(default_factory=list)
    archives: dict[int, list[str]] = Field(default_factory=dict)
    groups: dict[str, str] = Field(default_factory=dict)
    mining: dict[str, str] = Field(default_factory=dict)


class Found(BaseModel):
    """One poll's finding: what changed (plain words, for the log), and what a full run would read."""

    seen: Seen
    changes: list[str] = Field(default_factory=list)  # e.g. "round 187 closed"; empty: nothing happened
    archives: dict[int, list[str]] = Field(default_factory=dict)  # the pull index's archives, and index.json's
    published: list[int] = Field(default_factory=list)  # rounds whose archive is complete
    read: list[int] = Field(default_factory=list)  # rounds read before the run (their facts exist)
    max_rounds: int = 0  # --new: rounds a full run reads at most
    requests: int = 0  # HTTP requests made by the check (conditional ones included)
    code: str = ""  # a deployed code revision the served build was not made from: derive and build it
    data: bool = False  # something changed on affine.io (or this is the first poll): the full run, refresh included


def _sha(obj: object) -> str:
    return hashlib.sha256(orjson.dumps(obj, option=orjson.OPT_SORT_KEYS)).hexdigest()


def _group(path: str) -> str:
    return next((g for prefix, g in GROUPS.items() if path.startswith(prefix)), "files")


def seen_now() -> Seen:
    """Fetch the pull index and mining.json when they changed (conditional GETs) and read what they say."""
    index = fetch.load_json(fetch.cached_get(config.PULL_INDEX, refresh=True))
    mining = fetch.load_json(fetch.cached_get(config.MINING, refresh=True))
    out = Seen()
    by_group: dict[str, list[str]] = {}
    archives: dict[int, set[str]] = {}
    for p in sorted(set(index.get("files") or [])):
        if m := _ROUND.match(p):
            out.rounds.append(int(m.group(1)))
        elif m := _ARCHIVE.match(p):
            archives.setdefault(int(m.group(1)), set()).add(m.group(2))
        elif not p.startswith(("public/rounds/", "public/rollouts/gate/")):
            by_group.setdefault(_group(p), []).append(p)
    out.archives = {n: sorted(roles) for n, roles in sorted(archives.items())}
    out.groups = {g: _sha(paths) for g, paths in sorted(by_group.items())}
    values = {k: mining.get(k) for k in MINING_FIELDS if k != "head"}
    values["head"] = (mining.get("head_chain") or {}).get("head_version_id")
    out.mining = {k: orjson.dumps(v, option=orjson.OPT_SORT_KEYS).decode() for k, v in values.items()}
    return out


def _last_round(seen: Seen) -> int | None:
    rid = (orjson.loads(seen.mining.get("last_round") or "null") or {}).get("round_id")
    return config.round_num(rid) if isinstance(rid, str) and re.fullmatch(r"r\d+", rid) else None


def _published(n: int, roles: set[str]) -> bool:
    """A round's archive is complete when its head file is listed, and its winner file when it crowned one (known
    from its cached round file; a round not cached yet needs the head file only)."""
    if "head" not in roles:
        return False
    try:
        crowned = bool(store.round(n).get("winner_outcomes"))
    except FileNotFoundError:
        crowned = False
    return "winner" in roles or not crowned


def check(prev: PollState | None, max_rounds: int) -> Found:
    """What happened since ``prev`` (None: the first poll, which always runs)."""
    r0 = fetch.STATS.requests
    seen = seen_now()
    found = Found(seen=seen)
    changes = found.changes
    roles = {n: set(r) for n, r in seen.archives.items()}
    if prev is None:
        changes.append("first poll")
    else:
        new_rounds = sorted(set(seen.rounds) - set(prev.rounds))
        changes += [f"round {n} closed" for n in new_rounds]
        for n, have in sorted(roles.items()):
            if have - set(prev.archives.get(n, [])) and _published(n, have):
                changes.append(f"archive of round {n} published")
        changes += [f"{g} changed" for g, h in seen.groups.items() if prev.groups.get(g) != h]
        changes += [f"{g} gone" for g in prev.groups if g not in seen.groups]
        for k, what in MINING_FIELDS.items():
            if seen.mining.get(k) != prev.mining.get(k):
                last = _last_round(seen)
                if k == "last_round" and last is not None:
                    if last in prev.rounds:  # a later change to a round already seen
                        changes.append(f"round {last} changed (mining.json)")
                    elif last not in new_rounds:  # mining.json can tell before the pull index does
                        changes.append(f"round {last} closed (mining.json)")
                else:
                    changes.append(what)
        # A round still waiting for its archive: look in index.json too, which can list it before the pull index.
        waiting = [n for n in prev.waiting if not _published(n, roles.get(n, set()))]
        if waiting:
            listed = rollouts.gate_entries(fetch.load_json(fetch.cached_get(rollouts.ROLLOUT_INDEX, refresh=True)))
            for n in waiting:
                files = {f.get("role") for f in (listed.get(n) or {}).get("files", [])}
                if (listed.get(n) or {}).get("closed_at") and _published(n, files & set(ARCHIVE_ROLES)):
                    roles[n] = roles.get(n, set()) | (files & set(ARCHIVE_ROLES))
                    changes.append(f"archive of round {n} published")
    found.archives = {n: sorted(have) for n, have in sorted(roles.items())}
    found.published = sorted(n for n, have in roles.items() if _published(n, have))
    read = set(rollouts.facts_rounds())
    found.read, found.max_rounds = sorted(read), max(max_rounds, 0)
    unread = sorted(set(found.published) & set(rollouts.kept_window()) - read)
    left = [n for n in unread if n not in set(prev.tried if prev else [])]
    if left and not changes and read:  # a backlog over --new, or a round published while no poll ran
        changes.append(f"round{'s' if len(left) > 1 else ''} {', '.join(map(str, left))} not read yet")
    found.data = bool(changes)
    # New code: the deployed revision (REVISION) is not the one the served build was made from. A revision whose
    # build failed is not tried again until something else changes (the 30-minute refresh builds too).
    rev = build.code_revision()
    if rev and rev != built_revision() and (found.data or prev is None or prev.code_tried != rev):
        found.code = rev
        changes.append(f"new code deployed ({rev})")
    found.requests = fetch.STATS.requests - r0
    return found


def built_revision() -> str | None:
    """The code revision the served build was made from (data/version.json); None when there is no build."""
    p = config.DIST / "data" / "version.json"
    try:
        return build.VersionFile.model_validate_json(p.read_bytes()).rev if p.exists() else None
    except (OSError, ValueError):
        return None


def after_run(prev: PollState | None, found: Found) -> PollState:
    """The state after a full run started by ``found``: what was seen, the rounds still waiting for their archive,
    and the published rounds the run tried but could not read (left to the 30-minute refresh)."""
    read = set(rollouts.facts_rounds())
    window = rollouts.kept_window()  # after the run, with the round files its refresh fetched
    published = set(found.published)
    attempted = sorted(published & set(window) - set(found.read))[: found.max_rounds]  # what --new tried first
    tried = (set(prev.tried) if prev else set()) | set(attempted)
    now = int(time.time())
    return PollState(
        checked_at=now, rounds=found.seen.rounds, archives=found.archives,
        groups=found.seen.groups, mining=found.seen.mining,
        waiting=[n for n in window if n not in read and n not in published],
        tried=sorted(n for n in tried if n in window and n not in read),
        last_run_at=now,
        code_tried=found.code if found.code and built_revision() != found.code else "",  # its build did not land
    )


def load_state() -> PollState | None:
    p = state_path()
    try:
        return PollState.model_validate_json(p.read_bytes()) if p.exists() else None
    except (OSError, ValueError):
        return None


def save_state(state: PollState) -> None:
    p = state_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(".tmp-" + p.name)
    tmp.write_bytes(state.model_dump_json(indent=1).encode())
    os.replace(tmp, p)


def write_log(what: str, ran: str, code: int, seconds: float) -> None:
    """One line per poll in state/poll.log: when, what changed, what ran, its exit code and how long it took."""
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    line = f"{stamp} {' '.join(what.split())[:300]} ran={ran} exit={code} duration_s={seconds:.1f}\n"
    log_path().parent.mkdir(parents=True, exist_ok=True)
    with open(log_path(), "a", encoding="utf-8") as fh:
        fh.write(line)
