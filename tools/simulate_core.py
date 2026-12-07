"""Write a variant of a built ``core.json`` that the site can be served and screenshotted against.

    python3 tools/simulate_core.py --drop-latest [--core dist/data/core.json] [--out dist_sim] [--no-assets]
    python3 tools/simulate_core.py --add-round   [--core dist/data/core.json] [--out dist_sim] [--no-assets]
    python3 tools/simulate_core.py --pool-swap   [--core dist/data/core.json] [--out dist_sim] [--no-assets]

--drop-latest  the same core as of the previous closed round N-1: readings recomputed as of N-1 (crowns retested in N
               read as pending again), rounds, entries, training files, markers, flagged entries and events after
               N-1 cut, and round N shown as the round in progress.
--add-round    a synthetic round N+1 appended: a copy of round N with new times, no crown, 3 seats and one entry
               (uid 412) whose behaviour drift is 0.31, over the cap; readings recomputed (the drift reading goes to alarm)
               and the events that change emits.
--pool-swap    a synthetic round N+1 that removes 300 questions as broken and re-admits 300 retired ones (250 had
               been retired as too easy, 50 as too hard) and lifts the pass rate on all questions by 2.0 points: a pool event
               and a move event.

The target directory gets data/core.json, data/version.json, the round and entry shards of the source build (hard
links where possible) and a copy of site/, unless --no-assets. Serve it with
`python3 -m http.server -d dist_sim 8800`. The real dist/ and state/ are only read.
"""

from __future__ import annotations

import argparse
import os
import shutil
import statistics
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))  # a script in tools/: make the package importable before importing it

from affinewatch import build, config, events, tripwires  # noqa: E402
from affinewatch.models import Core, EntryRow, FlaggedEntry, LiveRound, RoundRow  # noqa: E402

SIM_UID = 412
SIM_DRIFT = 0.31
SIM_SEATS = 3
SIM_NOTE = "simulated"
SWAP_N = 300
SWAP_READMITTED = {"high": 250, "low": 50}
SWAP_HEADLINE = 0.02


def load_core(path: Path) -> Core:
    return Core.model_validate_json(path.read_bytes())


def _parts(core: Core, rounds: list[RoundRow], flagged: list[FlaggedEntry], cleanup=None, batches=None):
    return tripwires.CoreParts(rounds=rounds, batches=core.batches if batches is None else batches,
                               window_start=core.meta.window_start, cleanup=cleanup, flagged=flagged,
                               audit_n=core.audit.n if core.audit is not None else None, judge=core.judge,
                               audit=core.audit)


def _stamp(core: Core, now: int) -> Core:
    digest = events.content_hash(core)
    return core.model_copy(update={"meta": core.meta.model_copy(update={"build_id": f"{now}-{digest[:10]}"})})


def drop_latest(core: Core, now: int | None = None) -> Core:
    """``core`` as of its previous closed round."""
    now = int(time.time()) if now is None else now
    latest = core.meta.latest_round
    prev = latest - 1
    dropped = next(r for r in core.rounds if r.round == latest)
    parts = tripwires.cut(_parts(core, core.rounds, core.flagged_entries, core.cleanup), prev)
    rounds = parts.rounds
    if not rounds:
        raise SystemExit("simulate: the core has only one round; nothing to drop to")
    tiles = tripwires.with_history(parts)
    walls = [r.wall_total_s for r in rounds[-build.TYPICAL_ROUNDS:] if r.wall_total_s is not None]
    last = rounds[-1]
    live = LiveRound(
        round=latest, phase="RUNNING", service_state=core.live.service_state if core.live else None,
        opened_at=dropped.opened_at, seats=dropped.seats,
        seat_cap=core.live.seat_cap if core.live else None, skipped=dropped.skipped,
        uids=[e.uid for e in sorted((e for e in core.entries if e.round == latest), key=lambda e: e.queue_pos)],
        pending_crown_round=last.round if last.crown_status == "pending" else None,
        pending_crown_uid=last.winner_uid if last.crown_status == "pending" else None,
        queue_seats=core.live.queue_seats if core.live else None,
        queue_valid_files=core.live.queue_valid_files if core.live else None,
        typical_round_s=int(statistics.median(walls)) if walls else None, fetched_at=now)
    # the cleanup block is a "now" reading; only its last-removal round can be restated as of an earlier round
    cleanup = (core.cleanup.model_copy(update={"last_removal_round": tripwires.last_removal_round(rounds)})
               if core.cleanup else None)
    meta = core.meta.model_copy(update={
        "built_at": now, "prev_built_at": core.meta.built_at, "latest_round": prev, "latest_closed_at": last.closed_at,
        "archive_rounds": [n for n in core.meta.archive_rounds if n <= prev],
        "batch_rounds": [n for n in core.meta.batch_rounds if n <= prev]})
    out = core.model_copy(update={
        "meta": meta, "tripwires": tiles, "rounds": rounds, "batches": parts.batches,
        "entries": [e for e in core.entries if e.round <= prev],
        "markers": [m for m in core.markers if m.round <= prev],
        "flagged_entries": [f for f in core.flagged_entries if f.round <= prev],
        "events": [e for e in core.events if e.round is not None and e.round <= prev],
        "cleanup": cleanup, "live": live})
    return _stamp(out, now)


def _next_round(core: Core, now: int, row_update: dict, entries: list[EntryRow],
                flagged: list[FlaggedEntry]) -> Core:
    """``core`` with a synthetic closed round N+1: a copy of round N with new times, no crown and no transcripts,
    then ``row_update``; readings recomputed and the events the change emits appended."""
    last = core.rounds[-1]
    n = last.round + 1
    wall = last.wall_total_s or (last.closed_at - last.opened_at)
    gap = last.opened_at - core.rounds[-2].closed_at if len(core.rounds) > 1 else 0
    opened = max(last.closed_at + gap, now - wall - 60)
    pool = last.pool.model_copy(update={"admitted": 0, "admitted_mix": {}, "recycled": 0, "retired_by_reason": {},
                                        "readmitted_by_reason": {}}) if last.pool else None
    row = last.model_copy(update={
        "round": n, "opened_at": opened, "closed_at": opened + wall, "outcome": "null",
        "reason": "king had the highest mean pass rate", "note": SIM_NOTE, "z_values": [], "noise_crown_prob": None,
        "winner_uid": None, "crown": None, "crown_status": None, "crown_fate": None, "crown_retest": None,
        "retest": None, "winner_drift": None, "rollout": None, "has_batch": False, "pool": pool, **row_update})
    rounds = [*core.rounds, row]
    tiles = tripwires.with_history(_parts(core, rounds, flagged, core.cleanup))
    meta = core.meta.model_copy(update={"built_at": now, "prev_built_at": core.meta.built_at, "latest_round": n,
                                        "latest_closed_at": row.closed_at})
    out = core.model_copy(update={"meta": meta, "tripwires": tiles, "rounds": rounds,
                                  "entries": [*core.entries, *entries], "flagged_entries": flagged, "live": None})
    prev = events.snapshot(core, events.content_hash(core))
    stored, _ = events.merge(list(reversed(core.events)), events.diff(prev, out, now))
    return _stamp(out.model_copy(update={"events": events.newest(stored)}), now)


def add_round(core: Core, now: int | None = None) -> Core:
    """``core`` with a synthetic closed round N+1 whose one entry drifts over the cap."""
    now = int(time.time()) if now is None else now
    n = core.rounds[-1].round + 1
    entry = EntryRow(round=n, queue_pos=0, uid=SIM_UID, hotkey=SIM_NOTE, status="lost", reason=SIM_NOTE,
                     drift=SIM_DRIFT)
    watch, cap = core.meta.drift_watch, core.meta.drift_cap
    flag = FlaggedEntry(round=n, queue_pos=0, uid=SIM_UID, drift=SIM_DRIFT,
                        level="over_cap" if SIM_DRIFT > cap else "watch", shard=None, note=SIM_NOTE)
    flagged = [flag, *core.flagged_entries] if SIM_DRIFT > watch else list(core.flagged_entries)
    return _next_round(core, now, {"seats": SIM_SEATS, "n_scored": 1, "top_drift": SIM_DRIFT,
                                   "top_drift_uid": SIM_UID}, [entry], flagged)


def pool_swap(core: Core, now: int | None = None) -> Core:
    """``core`` with a synthetic closed round N+1 that swaps SWAP_N broken questions for retired ones and moves the
    pass rate on all questions by SWAP_HEADLINE."""
    now = int(time.time()) if now is None else now
    last = core.rounds[-1]
    if last.pool is None:
        raise SystemExit("simulate: the latest round has no pool reading to swap")
    pool = last.pool.model_copy(update={
        "admitted": SWAP_N, "admitted_mix": {}, "recycled": SWAP_N, "retired_by_reason": {"withdrawn": SWAP_N},
        "readmitted_by_reason": dict(SWAP_READMITTED), "withdrawn_cum": last.pool.withdrawn_cum + SWAP_N})
    head = last.headline_pass + SWAP_HEADLINE if last.headline_pass is not None else None
    return _next_round(core, now, {"pool": pool, "headline_pass": head, "n_scored": 0, "top_drift": None,
                                   "top_drift_uid": None}, [], list(core.flagged_entries))


def _link_or_copy(src: Path, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(src, dest)
    except OSError:
        shutil.copyfile(src, dest)


def write_variant(core: Core, out_dir: Path, src_data: Path, assets: bool = True) -> None:
    """Write ``core`` (and its version file) under ``out_dir``/data; with ``assets``, also the source build's shards
    and a copy of site/. A previous variant in ``out_dir`` is replaced."""
    if out_dir.exists():
        if any(out_dir.iterdir()) and not (out_dir / "data" / "core.json").exists():
            raise SystemExit(f"simulate: {out_dir} exists and does not hold a variant; not replacing it")
        shutil.rmtree(out_dir)
    data = out_dir / "data"
    data.mkdir(parents=True)
    if assets:
        shutil.copytree(config.SITE, out_dir, dirs_exist_ok=True)
        for sub in ("ex", "entry"):
            for src in sorted((src_data / sub).glob("*.json")) if (src_data / sub).exists() else []:
                _link_or_copy(src, data / sub / src.name)
    build.atomic_write(data / "core.json", core.model_dump_json().encode())
    build.atomic_write(data / "version.json", build.version_of(core).model_dump_json().encode())


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python3 tools/simulate_core.py", description=__doc__.split("\n\n")[0])
    which = ap.add_mutually_exclusive_group(required=True)
    which.add_argument("--drop-latest", action="store_true", help="the core as of the previous closed round")
    which.add_argument("--add-round", action="store_true", help="append a synthetic round with an over-cap entry")
    which.add_argument("--pool-swap", action="store_true", help="append a synthetic round that swaps 300 questions")
    ap.add_argument("--core", type=Path, default=config.DIST / "data" / "core.json", help="source core.json")
    ap.add_argument("--out", type=Path, default=REPO / "dist_sim", help="target directory (replaced)")
    ap.add_argument("--no-assets", action="store_true", help="write only data/core.json and data/version.json")
    args = ap.parse_args(argv)
    core = load_core(args.core)
    variant = drop_latest(core) if args.drop_latest else add_round(core) if args.add_round else pool_swap(core)
    write_variant(variant, args.out, args.core.parent, assets=not args.no_assets)
    drift = next(t for t in variant.tripwires if t.id == "drift")
    print(f"simulate: wrote {args.out} (latest round {variant.meta.latest_round}, build {variant.meta.build_id}; "
          f"drift reading {drift.state})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
