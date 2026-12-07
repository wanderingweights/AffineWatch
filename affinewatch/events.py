"""What changed between builds, as ``models.Event`` records.

Each event carries two times: ``at``, when it happened (``happened_at``: the close of the round it belongs to, for a
retest result the close of the round that ran the retest, for a pull request its merge time, for a verdict of the
judges when both had ruled), and ``seen_at``, the build that first saw it. When the data do not say when an event
happened (a change of the removed-as-broken list, a round that is not in the build), ``at`` is the build that first saw
it.

Two files under ``config.STATE``:

* ``last_build.json`` is a compact ``BuildSnapshot`` of the previous build (latest round, per-round outcome and crown
  status, tile states, marker ids, PR numbers, flagged entries, the judges' agreed smuggling verdicts, cleanup numbers,
  a content hash);
* ``events.json`` is the append-only event list (in the order first seen, capped at ``EVENTS_CAP``).

Each build diffs its core against the snapshot (``diff``), appends the new events under ids that are stable, so the same
change is never emitted twice (``merge``), and stamps ``meta.build_id``: the previous id when the data are unchanged,
else the build time plus a short hash of the core without its timestamps. The first build with no snapshot seeds it and
emits events for the latest closed round only. Records stored before ``seen_at`` existed hold the build time in ``at``;
``migrate`` moves it to ``seen_at`` and re-stamps ``at`` when they are loaded. ``reword`` then gives stored events the
words a build writes today (ids, order, tone and times stay).

``prepare`` does all of that in memory; ``commit`` writes the two files once ``core.json`` is in place.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Callable
from pathlib import Path

import orjson
from pydantic import BaseModel, Field, TypeAdapter

from . import config, store, tripwires
from .judge.schema import FileReview
from .models import BatchSummary, Core, EntryRow, Event, FlaggedEntry, Marker, PoolRound, PrRef, RoundRow, State

POOL_SWAP_SHARE = 0.02  # a round that removes or admits at least this share of the active pool is a swap
PASS_MOVE_POINTS = 1.5  # a move of the pass rate (all questions, or the same questions) larger than this is news
EVENTS_CAP = 300  # kept in events.json
SITE_EVENTS = 80  # newest, in core.json
SNAPSHOT_FILE = "last_build.json"
EVENTS_FILE = "events.json"
HASH_CHARS = 10

AP = "’"  # the apostrophe and minus sign the pages print
MINUS = "−"
STATE_WORD: dict[str, str] = {"ok": "normal", "watch": "watch", "alarm": "alarm", "unknown": "no data"}
_SEVERITY: dict[str, int] = {"ok": 0, "watch": 1, "alarm": 2}  # "unknown" has no place in the order
MARKER_TONE: dict[str, State] = {"incident": "alarm", "rule": "watch", "cleanup": "ok", "code": "ok"}
_KIND_ORDER = {"round": 0, "crown": 1, "retest": 2, "pool": 3, "move": 4, "marker": 5, "code": 6, "tripwire": 7}
# why a re-admitted question had been retired (the rotation file's reason), as the end of "retired earlier as ..."
RETIRED_AS = {"high": "too easy", "low": "too hard", "withdrawn": "broken"}
ROTATED_OUT = "displaced"  # rotated out by the earlier rotation rule rather than retired for its pass rate
LISTED_PREFIX = "pool:listed:"  # the removed-as-broken list changed: it grows between rounds, not when one closes
JUDGE_FILE_PREFIX = "judge:file:"  # both judges find answers smuggled in: ``judge:file:<round>:<uid>``
# what the judges read, as the end of "answers smuggled in uid 829's ..."
JUDGED_WHAT = (("crowned_file", "training file"), ("flagged_entry", "test answers"))

_EVENTS = TypeAdapter(list[Event])
_PR_ID = re.compile(r"pr:(\d+)")
_RETEST_ID = re.compile(r"retest:(\d+)")
# The texts of moves and reading changes as builds before ``reword`` wrote them: their numbers and states are kept.
_OLD_STATE: dict[str, State] = {"Normal": "ok", "Watch": "watch", "Alarm": "alarm", "No data": "unknown"}
_OLD_TRIPWIRE = re.compile(r"(?P<label>.+) went from (?P<a>Normal|Watch|Alarm|No data) "
                           r"to (?P<b>Normal|Watch|Alarm|No data) in round \d+")
_OLD_POINTS = r"[+−]?\d+\.\d"
_OLD_MOVE = re.compile(rf"Round \d+: (?:headline pass rate (?P<h>{_OLD_POINTS}) points"
                       rf"(?:, like-for-like (?P<c>{_OLD_POINTS}))?|like-for-like pass rate (?P<c2>{_OLD_POINTS}) points)")


class RoundSnap(BaseModel):
    outcome: str
    crown_status: str | None = None
    winner_uid: int | None = None


class BuildSnapshot(BaseModel):
    """The previous build, as much as the next one needs to tell what changed."""

    built_at: int
    build_id: str
    content_hash: str
    latest_round: int
    rounds: dict[int, RoundSnap] = Field(default_factory=dict)
    tripwires: dict[str, State] = Field(default_factory=dict)
    markers: list[str] = Field(default_factory=list)
    prs: list[int] = Field(default_factory=list)
    flagged: list[str] = Field(default_factory=list)  # "round:uid"
    judged: list[str] = Field(default_factory=list)  # ids of the smuggling verdicts both judges agree on
    rules: dict[str, int] = Field(default_factory=dict)  # tile id -> version of its rule (tripwires.RULE_VERSION)
    cleanup_listed: int | None = None
    cleanup_removed: int | None = None
    cleanup_still_in_pool: int | None = None


class Stamped(BaseModel):
    """A core with its build id and events, plus what ``commit`` will write."""

    core: Core
    snapshot: BuildSnapshot
    events: list[Event]  # the whole stored list, in the order first seen
    new: list[Event]  # emitted by this build


def agreed_smuggling(core: Core) -> dict[str, list[FileReview]]:
    """``judge:file:<round>:<uid>`` -> that entry's reviews whose smuggling verdict both judges agree on: its crowned
    training file, its test answers as a flagged entry, or both. A verdict from one judge, a disputed one and
    "suspicious" are not news; a review that names no uid cannot be told apart and is left out."""
    out: dict[str, list[FileReview]] = {}
    for f in core.judge.files if core.judge is not None else []:
        if f.verdict == "smuggling" and f.status == "agreed" and f.uid is not None:
            out.setdefault(f"{JUDGE_FILE_PREFIX}{f.round}:{f.uid}", []).append(f)
    return out


class EventTimes(BaseModel):
    """What the data say about when things happened."""

    closed: dict[int, int] = Field(default_factory=dict)  # round -> closed_at
    retest_in: dict[int, int] = Field(default_factory=dict)  # crown round -> the round that ran its retest
    merged: dict[int, int] = Field(default_factory=dict)  # pull request number -> merged_at
    judged: dict[str, int] = Field(default_factory=dict)  # judge event id -> when both judges had ruled

    @classmethod
    def of(cls, core: Core) -> "EventTimes":
        judged: dict[str, int] = {}
        for key, reviews in agreed_smuggling(core).items():
            ruled = [f.judged_at for f in reviews if f.judged_at > 0]
            if ruled:
                judged[key] = min(ruled)
        return cls(closed={r.round: r.closed_at for r in core.rounds},
                   retest_in={r.retest.crown_round: r.round for r in core.rounds if r.retest is not None},
                   merged={p.number: p.merged_at for m in core.markers for p in m.prs},
                   judged=judged)


def happened_at(e: Event, times: EventTimes) -> int | None:
    """When ``e`` happened, or None when the data do not say.

    A pull request: its merge time. A retest result: the close of the round that ran the retest. A verdict of the
    judges: when both had ruled. A change of the removed-as-broken list: not tied to a round. Every other event (a
    round, crown, pool swap, pass-rate move, flagged entry, crowned file, reading, marker) belongs to its round and
    happened when that round closed."""
    if e.kind == "code":
        m = _PR_ID.fullmatch(e.id)
        return times.merged.get(int(m.group(1))) if m else None
    if e.kind == "retest":
        m = _RETEST_ID.fullmatch(e.id)
        j = times.retest_in.get(int(m.group(1))) if m else None
        return times.closed.get(j) if j is not None else None
    if e.id.startswith(JUDGE_FILE_PREFIX):
        return times.judged.get(e.id)
    if e.id.startswith(LISTED_PREFIX) or e.round is None:
        return None
    return times.closed.get(e.round)


# ---------------------------------------------------------------------------------------------------------------
# Content hash and build id

# Fields that move with the clock, not with the data.
_VOLATILE = {"meta": {"built_at", "build_id", "prev_built_at", "last_refresh_at"}, "live": {"fetched_at"},
             "events": True}


def content_hash(core: Core) -> str:
    data = core.model_dump(mode="json", exclude=_VOLATILE)
    return hashlib.sha256(orjson.dumps(data, option=orjson.OPT_SORT_KEYS)).hexdigest()


def build_id(digest: str, built_at: int, prev: BuildSnapshot | None) -> str:
    """Unchanged data keep the previous id, so the page does not announce an update that has nothing new."""
    if prev is not None and prev.content_hash == digest and prev.build_id:
        return prev.build_id
    return f"{built_at}-{digest[:HASH_CHARS]}"


# ---------------------------------------------------------------------------------------------------------------
# Snapshot


def marker_ids(markers: list[Marker]) -> dict[str, Marker]:
    """``marker:<round>:<kind>``; a second marker of the same round and kind gets ``:2`` and so on."""
    out: dict[str, Marker] = {}
    for m in sorted(markers, key=lambda m: (m.round, m.kind, m.label)):
        base = f"marker:{m.round}:{m.kind}"
        key, i = base, 1
        while key in out:
            i += 1
            key = f"{base}:{i}"
        out[key] = m
    return out


def snapshot(core: Core, digest: str) -> BuildSnapshot:
    c = core.cleanup
    return BuildSnapshot(
        built_at=core.meta.built_at,
        build_id=core.meta.build_id,
        content_hash=digest,
        latest_round=core.meta.latest_round,
        rounds={r.round: RoundSnap(outcome=r.outcome, crown_status=r.crown_status, winner_uid=r.winner_uid)
                for r in core.rounds},
        tripwires={t.id: t.state for t in core.tripwires},
        markers=sorted(marker_ids(core.markers)),
        prs=sorted({p.number for m in core.markers for p in m.prs}),
        flagged=sorted(f"{f.round}:{f.uid}" for f in core.flagged_entries),
        judged=sorted(agreed_smuggling(core)),
        rules=dict(tripwires.RULE_VERSION),
        cleanup_listed=c.listed if c else None,
        cleanup_removed=c.removed_from_pool if c else None,
        cleanup_still_in_pool=c.still_in_pool if c else None,
    )


def old_rules(prev: BuildSnapshot | None) -> set[str]:
    """Readings whose rule changed after ``prev`` was written: it holds an older version of their rule (a snapshot from
    before versions were kept holds none, which is version 1). With no snapshot: every reading whose rule changed."""
    return {tid for tid, v in tripwires.RULE_VERSION.items() if prev is None or prev.rules.get(tid, 1) < v}


def drop_old_rules(stored: list[Event], prev: BuildSnapshot | None) -> list[Event]:
    """Stored state changes of a reading whose rule changed after ``prev`` leave the list: they were issued under the
    old rule. This happens once, on the first build under the new rule; later changes of the reading stay."""
    old = old_rules(prev)

    def stale(e: Event) -> bool:
        parts = e.id.split(":")
        return e.kind == "tripwire" and len(parts) > 1 and parts[1] in old

    return [e for e in stored if not stale(e)]


# ---------------------------------------------------------------------------------------------------------------
# Diff


def seat_cap_of(params_hash: str) -> int | None:
    """The seat cap (``batch_cap``) of the parameter snapshot a round ran under, when it was fetched."""
    params = store.params_snapshot(params_hash)
    cap = (params or {}).get("batch_cap")
    return int(cap) if isinstance(cap, int) else None


def _q(n: int, what: str = "question") -> str:
    """A count and its noun: "1 broken question", "1,007 broken questions"."""
    return f"{n:,} {what}" if n == 1 else f"{n:,} {what}s"


def _and(parts: list[str]) -> str:
    return parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " and " + parts[-1]


def _updown(points: float, unit: str = "") -> str:
    """A change in points: "up 2.2", "down 1.8" (each followed by ``unit``), or "unchanged"."""
    if abs(points) < 0.05:
        return "unchanged"
    return f"{'up' if points > 0 else 'down'} {abs(points):.1f}{unit}"


def _ratio(x: float) -> str:
    """A ratio as the pages print one: 3.27 -> "3.3", 21.4 -> "21"."""
    return f"{x:,.0f}" if x >= 10 else f"{x:.1f}"


def _round_text(r: RoundRow, cap: int | None) -> tuple[str, State]:
    seats = (f"{r.seats} of {cap} seats used" if cap is not None
             else f"{r.seats} {'seat' if r.seats == 1 else 'seats'} used")
    if r.outcome == "applied" and r.winner_uid is not None:
        return f"Round {r.round} closed with a crown for uid {r.winner_uid}; {seats}", "ok"
    if r.outcome == "no_decision":
        return f"Round {r.round} closed with no decision; {seats}", "watch"
    return f"Round {r.round} closed with no crown; {seats}", "ok"


def _crown_text(r: RoundRow) -> str:
    gain = r.crown.delta * 100
    size = f"a gain of {gain:.1f}" if gain >= 0 else f"a loss of {-gain:.1f}"
    return f"Round {r.round} crowned uid {r.winner_uid} with {size} points"


def is_swap(pool: PoolRound | None) -> bool:
    """Whether a round removed or admitted at least POOL_SWAP_SHARE of its active pool."""
    if pool is None or pool.active_size <= 0:
        return False
    return max(pool.retired_by_reason.get("withdrawn", 0), pool.admitted) >= POOL_SWAP_SHARE * pool.active_size


def _why_back(readmitted: dict[str, int], returned: int, said_retired: bool) -> str:
    """Why the questions that returned had been retired: ", all retired earlier as too easy", or the counts by
    reason (", 852 retired earlier as too easy and 145 rotated out earlier"). ``said_retired``: the text before it
    already says they were retired earlier."""
    def why(reason: str, lead: bool) -> str:
        if reason == ROTATED_OUT:
            return "rotated out earlier"
        return f"{'retired earlier as' if lead else 'as'} {RETIRED_AS.get(reason, reason.replace('_', ' '))}"

    ranked = sorted(readmitted.items(), key=lambda kv: -kv[1])
    if len(ranked) == 1 and ranked[0][1] == returned:
        return f", all {why(ranked[0][0], not said_retired)}"
    parts: list[str] = []
    lead = not said_retired
    for reason, n in ranked:
        parts.append(f"{n:,} {why(reason, lead)}")
        lead = lead and reason == ROTATED_OUT
    return ", " + _and(parts)


def _pool_text(r: RoundRow) -> tuple[str, State] | None:
    """A round that swapped a large share of the pool, or removed broken questions; None otherwise."""
    pool = r.pool
    if pool is None:
        return None
    removed = pool.retired_by_reason.get("withdrawn", 0)
    if not is_swap(pool):
        return (f"Round {r.round}: {_q(removed, 'broken question')} removed", "ok") if removed > 0 else None
    readmitted = {k: v for k, v in (pool.readmitted_by_reason or {}).items() if v}
    back = pool.recycled or sum(readmitted.values())
    parts = [f"{_q(removed, 'broken question')} removed"] if removed else []
    returned, said_retired = 0, False
    if pool.admitted and back >= pool.admitted:
        parts.append(f"{_q(pool.admitted, 'retired question')} returned")
        returned = pool.admitted
    elif pool.admitted and back:
        parts.append(f"{_q(pool.admitted)} added, {back:,} of them retired earlier")
        returned, said_retired = back, True
    elif pool.admitted:
        parts.append(f"{_q(pool.admitted, 'new question')} added")
    text = f"Round {r.round}: " + "; ".join(parts)
    if readmitted and returned:
        text += _why_back(readmitted, returned, said_retired)
    return text, "watch"


def _move_words(n: int, all_q: float | None, same_q: float | None, swap: bool) -> str:
    """A move of the pass rate, in points on all questions and on the same questions (one may be missing):
    "Round 185: pass rate up 4.6 points after the swap; up 1.7 on the same questions"."""
    after = " after the swap" if swap else ""
    if all_q is None:
        return f"Round {n}: pass rate {_updown(same_q, ' points')} on the same questions"
    if same_q is None:
        return f"Round {n}: pass rate {_updown(all_q, ' points')}{after}"
    if abs(all_q) < 0.05:
        return f"Round {n}: pass rate unchanged{after}; {_updown(same_q, ' points')} on the same questions"
    return f"Round {n}: pass rate {_updown(all_q, ' points')}{after}; {_updown(same_q)} on the same questions"


def _move_text(r: RoundRow, earlier: list[RoundRow]) -> str | None:
    """The change of the pass rate on all questions and on the same questions against the latest earlier round that
    has each; None when neither moved more than PASS_MOVE_POINTS."""
    prev_head = next((x.headline_pass for x in reversed(earlier) if x.headline_pass is not None), None)
    prev_core = next((x.core_pass.value for x in reversed(earlier) if x.core_pass is not None), None)
    dh = (r.headline_pass - prev_head) * 100 if r.headline_pass is not None and prev_head is not None else None
    dc = (r.core_pass.value - prev_core) * 100 if r.core_pass is not None and prev_core is not None else None
    if not any(d is not None and abs(d) > PASS_MOVE_POINTS for d in (dh, dc)):
        return None
    return _move_words(r.round, dh, dc, is_swap(r.pool))


def _entry_flag_text(e: EntryRow, flag: str, r: RoundRow) -> str:
    """A watch flag on an entry, in words, with the ratio to the round's median when both are known."""
    if flag == "step_size_3x":
        mine, median = e.step_size, r.step_size_median
        times = f"{_ratio(mine / median)} times" if mine is not None and median else "over 3 times"
        return f"Round {r.round}: uid {e.uid}{AP}s weight change was {times} the round{AP}s typical"
    if flag == "train_time_3x":
        mine, median = e.train_wall_s, r.train_time_median
        times = f"{_ratio(mine / median)} times" if mine is not None and median else "over 3 times"
        return f"Round {r.round}: uid {e.uid} trained {times} longer than typical"
    return f"Round {r.round}: uid {e.uid} was flagged ({flag.replace('_', ' ')})"


def _recipe_flag_text(b: BatchSummary, flag: str) -> str:
    rec = b.recipe
    if flag == "sft_only_over_500" and rec is not None:
        return f"Round {b.round}: the crowned file is imitation only, {rec.sft_rows:,} rows"
    if flag == "lr_at_bound" and rec is not None:
        lo, hi = (list(rec.bounds.get("lora_lr") or []) + [None, None])[:2]
        rates = rec.learning_rates
        where = ("maximum" if hi is not None and rates and max(rates) >= hi else
                 "minimum" if lo is not None and rates and min(rates) <= lo else "limit")
        return f"Round {b.round}: the crowned file{AP}s learning rate is at the allowed {where}"
    return f"Round {b.round}: the crowned file is flagged ({flag.replace('_', ' ')})"


def _retest_gain(points: float | None, passed: bool) -> str:
    """What follows "passed its retest" or "failed its retest": " with a gain of 0.9 points", ": 1.2 points worse",
    " with no gain", or "" when the retest's gain is not known."""
    if points is None:
        return ""
    if points <= -0.05:
        return f": {-points:.1f} points worse"
    if points < 0.05:
        return " with no gain"
    return f" with a gain of {'' if passed else 'only '}{points:.1f} points"


def _retest_text(k: RoundRow, j: int | None, rows: dict[int, RoundRow]) -> tuple[str, State]:
    rt = rows[j].retest if j in rows else None
    est = k.crown_retest or (rt.est if rt is not None else None)
    gain_points = est.delta * 100 if est is not None else None
    crown = f"Round {k.round}{AP}s crown"
    if k.crown_status == "paid":
        gain = _retest_gain(gain_points, True)
        if rt is None or rt.merged is not True:  # merged when crowned, under the rule before merge-after-retest
            return f"{crown} passed its retest{gain}", "ok"
        merged = "; it was merged" if gain.startswith(":") else " and was merged"
        return f"{crown} passed its retest{gain}{merged}", "ok"
    if k.crown_status == "unpaid":
        return f"{crown} failed its retest{_retest_gain(gain_points, False)}", "watch"
    return f"{crown} got no decision from its retest", "watch"


def _flag_text(f: FlaggedEntry) -> str:
    where = "over the cap" if f.level == "over_cap" else "above the watch line"
    return f"Round {f.round}: uid {f.uid} drifted {f.drift:.2f}, {where}"


def _marker_text(m: Marker) -> str:
    return f"Round {m.round}: {m.label}"


def _pr_text(p: PrRef) -> str:
    """"Merged: Score old parent with null samples (PR #319)": the judges' plain label when there is one, else the
    title (the event's ``detail`` holds the full title)."""
    return f"Merged: {p.label or p.title} (PR #{p.number})"


def _listed_text(added: int, still_in_pool: int) -> str:
    """A change of the removed-as-broken list. Listed questions leave the pool in a coming round; ``still_in_pool``
    (listed questions still in the pool, as this build sees them) says whether the added ones are still waiting."""
    if added < 0:
        return f"{_q(-added)} taken off the removed-as-broken list"
    text = f"{_q(added)} added to the removed-as-broken list"
    one = added == 1
    if still_in_pool <= 0:
        return text + ("; it has already left the pool" if one else "; they have already left the pool")
    if still_in_pool >= added:
        return text + ("; it leaves the pool in a coming round" if one else "; they leave the pool in a coming round")
    waiting = ("1 listed question is still in the pool and leaves" if still_in_pool == 1
               else f"{still_in_pool:,} listed questions are still in the pool and leave")
    return f"{text}; {waiting} it in a coming round"


def _tripwire_text(label: str, before: State, now: State) -> str:
    """A reading's change of state: "Broken questions: from alarm down to watch"."""
    a, b = _SEVERITY.get(before), _SEVERITY.get(now)
    way = "" if a is None or b is None else " up" if b > a else " down"
    return f"{label}: from {STATE_WORD[before]}{way} to {STATE_WORD[now]}"


def _judged_text(reviews: list[FileReview]) -> str:
    """"Round 163: both judges find answers smuggled in uid 829’s training file" (its test answers, for a flagged
    entry; both, when both were judged so)."""
    f = reviews[0]
    what = [words for target, words in JUDGED_WHAT if any(r.target == target for r in reviews)]
    return f"Round {f.round}: both judges find answers smuggled in uid {f.uid}{AP}s {_and(what)}"


def diff(prev: BuildSnapshot | None, core: Core, at: int,
         seat_cap: Callable[[str], int | None] = seat_cap_of) -> list[Event]:
    """Events for what ``core`` has that ``prev`` did not. With no ``prev``, only the latest closed round's.

    ``at`` is this build's time: every event's ``seen_at``, and its ``at`` where the data do not say when it happened.
    """
    latest = core.meta.latest_round
    rows = {r.round: r for r in core.rounds}
    times = EventTimes.of(core)
    retest_in = times.retest_in
    first = prev is None
    out: list[Event] = []

    def add(id_: str, kind: str, round_: int | None, text: str, tone: State = "ok", detail: str | None = None) -> None:
        e = Event(id=id_, at=at, seen_at=at, kind=kind, round=round_, text=text, tone=tone, detail=detail)
        when = happened_at(e, times)
        out.append(e if when is None else e.model_copy(update={"at": when}))

    def is_new_round(n: int) -> bool:
        return n == latest if first else (n not in prev.rounds and n > prev.latest_round)

    ordered = sorted(core.rounds, key=lambda x: x.round)
    for i, r in enumerate(ordered):
        if is_new_round(r.round):
            text, tone = _round_text(r, seat_cap(r.params_hash))
            add(f"round:{r.round}", "round", r.round, text, tone)
            if r.winner_uid is not None and r.crown is not None:
                add(f"crown:{r.round}", "crown", r.round, _crown_text(r))
            pool = _pool_text(r)
            if pool is not None:
                add(f"pool:{r.round}", "pool", r.round, pool[0], pool[1])
            move = _move_text(r, ordered[:i])
            if move is not None:
                add(f"move:{r.round}", "move", r.round, move, "watch")
        # a crown whose status moved off pending (or was decided between two builds)
        if r.crown is not None and r.crown_status in ("paid", "unpaid", "no_decision"):
            j = retest_in.get(r.round)
            if first:
                fresh = (j if j is not None else r.round + 1) == latest
            else:
                before = prev.rounds.get(r.round)
                fresh = (before.crown_status in (None, "pending")) if before is not None else is_new_round(r.round)
            if fresh:
                text, tone = _retest_text(r, j, rows)
                add(f"retest:{r.round}", "retest", j if j is not None else r.round, text, tone)

    pool_rounds = {e.round for e in out if e.kind == "pool"}
    for key, m in marker_ids(core.markers).items():
        if (m.round == latest) if first else (key not in prev.markers):
            # a cleanup marker repeats its round's pool event and a code marker its pull requests: the id is still
            # recorded in the snapshot, so it never surfaces later
            if (m.kind == "cleanup" and m.round in pool_rounds) or (m.kind == "code" and m.prs):
                continue
            add(key, "marker", m.round, _marker_text(m), MARKER_TONE.get(m.kind, "ok"))
    seen_prs = set() if first else set(prev.prs)
    for m in core.markers:
        for p in m.prs:
            if p.number not in seen_prs and (not first or m.round == latest):
                seen_prs.add(p.number)
                add(f"pr:{p.number}", "code", m.round, _pr_text(p), detail=p.title)

    # watch-only flags: entries of the latest round, and the latest crowned file's recipe
    latest_row = rows.get(latest)
    if latest_row is not None:
        for e in sorted((e for e in core.entries if e.round == latest), key=lambda e: e.queue_pos):
            for flag in e.flags:
                add(f"recipe:{latest}:{e.uid}:{flag}", "round", latest, _entry_flag_text(e, flag, latest_row), "watch")
    crowned = max(core.batches, key=lambda b: b.round, default=None)
    if crowned is not None and crowned.recipe is not None:
        for flag in crowned.recipe.flags:
            add(f"recipe:{crowned.round}:{crowned.uid}:{flag}", "round", crowned.round,
                _recipe_flag_text(crowned, flag), "watch")

    known_flags = set() if first else set(prev.flagged)
    for f in core.flagged_entries:
        if f"{f.round}:{f.uid}" not in known_flags and (not first or f.round == latest):
            add(f"flag:{f.round}:{f.uid}", "round", f.round, _flag_text(f),
                "alarm" if f.level == "over_cap" else "watch")

    # the judges' smuggling verdicts that both agree on, each once (``at``: when both had ruled)
    known_judged = set() if first else set(prev.judged)
    for key, reviews in agreed_smuggling(core).items():
        n = reviews[0].round
        if key not in known_judged and (not first or n == latest):
            add(key, "round", n, _judged_text(reviews), "alarm")

    c = core.cleanup
    if not first and c is not None and prev.cleanup_listed is not None and c.listed != prev.cleanup_listed:
        d = c.listed - prev.cleanup_listed
        add(f"{LISTED_PREFIX}{c.listed}", "pool", latest, _listed_text(d, c.still_in_pool),
            "watch" if d > 0 else "ok")

    changed_rule = old_rules(prev)
    for t in core.tripwires:
        # a reading whose rule changed since the previous build is not compared across the change: its state there was
        # of the old rule (the snapshot this build writes holds the new state and version)
        before = t.prev_state if first else None if t.id in changed_rule else prev.tripwires.get(t.id)
        if before is not None and before != t.state:
            add(f"tripwire:{t.id}:{t.state}:{latest}", "tripwire", latest, _tripwire_text(t.label, before, t.state),
                t.state)

    out.sort(key=lambda e: (e.round if e.round is not None else latest, _KIND_ORDER.get(e.kind, 9)))
    return out


def merge(existing: list[Event], new: list[Event], cap: int = EVENTS_CAP) -> tuple[list[Event], list[Event]]:
    """Append the events whose id is not stored yet; returns (stored list in the order first seen, capped; the ones
    added)."""
    ids = {e.id for e in existing}
    added: list[Event] = []
    for e in new:
        if e.id not in ids:
            ids.add(e.id)
            added.append(e)
    return (existing + added)[-cap:], added


def newest(events: list[Event], n: int = SITE_EVENTS) -> list[Event]:
    """The ``n`` latest of the stored ``events``, newest first: by when they happened, then by kind as a build lists
    them (what followed from a round above the round's own event), then the one stored last first."""
    ranked = sorted(enumerate(events), key=lambda ie: (ie[1].at, _KIND_ORDER.get(ie[1].kind, 9), ie[0]),
                    reverse=True)
    return [e for _, e in ranked[:n]]


def migrate(stored: list[Event], core: Core) -> list[Event]:
    """Records written before ``seen_at`` existed hold the build that first saw them in ``at``: that time becomes
    ``seen_at``, and ``at`` is re-stamped with when the event happened where ``core`` says (``happened_at``; a round
    that is not in the build keeps the old time). Ids and order stay, so nothing is emitted again."""
    times = EventTimes.of(core)
    out: list[Event] = []
    for e in stored:
        if e.seen_at is None:
            when = happened_at(e, times)
            e = e.model_copy(update={"seen_at": e.at, "at": e.at if when is None else when})
        out.append(e)
    return out


def _old_points(s: str | None) -> float | None:
    return None if s is None else float(s.replace(MINUS, "-"))


def reword(stored: list[Event], core: Core, seat_cap: Callable[[str], int | None] = seat_cap_of) -> list[Event]:
    """Stored events in the words a build writes today; ids, order, tone and times stay.

    An event whose facts ``core`` holds gets the text this build would give it: a round, its crown, a pool change, a
    retest, a flagged entry, an entry's or crowned file's flag, a marker, a pull request (with the judges' plain label
    once there is one), a smuggling verdict both judges agree on. A pass-rate move and a reading's change keep the numbers and states they were first written
    with, in today's words: the same-questions set moves with the window, and the earlier state is not in the id. A
    change of the removed-as-broken list, and an event of a round outside the build, keeps its text."""
    rows = {r.round: r for r in core.rounds}
    retest_in = EventTimes.of(core).retest_in
    markers = marker_ids(core.markers)
    prs = {p.number: p for m in core.markers for p in m.prs}
    tiles = {t.id: t for t in core.tripwires}
    flagged = {(f.round, f.uid): f for f in core.flagged_entries}
    flags_of: dict[tuple[int, int, str], EntryRow] = {}
    for x in sorted(core.entries, key=lambda x: (x.round, x.queue_pos)):
        for flag in x.flags:
            flags_of.setdefault((x.round, x.uid, flag), x)
    batches = {(b.round, b.uid): b for b in core.batches}
    judged = agreed_smuggling(core)
    caps: dict[str, int | None] = {}

    def cap(h: str) -> int | None:
        if h not in caps:
            caps[h] = seat_cap(h)
        return caps[h]

    def rebuilt(e: Event) -> dict[str, str] | None:
        """The new text (and detail) of ``e``; None keeps it as stored."""
        head, _, rest = e.id.partition(":")
        parts = rest.split(":")
        n = int(parts[0]) if parts[0].isdigit() else None
        r = rows.get(n) if n is not None else None
        if head == "round" and r is not None and len(parts) == 1:
            return {"text": _round_text(r, cap(r.params_hash))[0]}
        if head == "crown" and r is not None and r.winner_uid is not None and r.crown is not None:
            return {"text": _crown_text(r)}
        if head == "pool" and r is not None and len(parts) == 1:
            pool = _pool_text(r)
            return {"text": pool[0]} if pool is not None else None
        if head == "move" and r is not None:
            m = _OLD_MOVE.fullmatch(e.text)
            if m is None:
                return None
            return {"text": _move_words(r.round, _old_points(m["h"]), _old_points(m["c"] or m["c2"]),
                                        is_swap(r.pool))}
        if head == "retest" and r is not None and r.crown is not None \
                and r.crown_status in ("paid", "unpaid", "no_decision"):
            return {"text": _retest_text(r, retest_in.get(r.round), rows)[0]}
        if head == "recipe" and n is not None and len(parts) == 3 and parts[1].isdigit():
            uid, flag = int(parts[1]), parts[2]
            entry = flags_of.get((n, uid, flag))
            if entry is not None and r is not None:
                return {"text": _entry_flag_text(entry, flag, r)}
            b = batches.get((n, uid))
            if b is not None and b.recipe is not None and flag in b.recipe.flags:
                return {"text": _recipe_flag_text(b, flag)}
            return None
        if head == "flag" and n is not None and len(parts) == 2 and parts[1].isdigit():
            f = flagged.get((n, int(parts[1])))
            return {"text": _flag_text(f)} if f is not None else None
        if head == "marker" and e.id in markers:
            return {"text": _marker_text(markers[e.id])}
        if head == "pr" and n is not None and n in prs:
            return {"text": _pr_text(prs[n]), "detail": prs[n].title}
        if head == "tripwire" and len(parts) == 3 and parts[0] in tiles:
            m = _OLD_TRIPWIRE.fullmatch(e.text)
            if m is None or _OLD_STATE[m["b"]] != parts[1]:
                return None
            return {"text": _tripwire_text(tiles[parts[0]].label, _OLD_STATE[m["a"]], _OLD_STATE[m["b"]])}
        if head == "judge" and e.id in judged:
            return {"text": _judged_text(judged[e.id])}
        return None

    out: list[Event] = []
    for e in stored:
        upd = rebuilt(e)
        if upd is not None and any(getattr(e, k) != v for k, v in upd.items()):
            e = e.model_copy(update=upd)
        out.append(e)
    return out


# ---------------------------------------------------------------------------------------------------------------
# State files


def load_snapshot(state_dir: Path | None = None) -> BuildSnapshot | None:
    path = (state_dir or config.STATE) / SNAPSHOT_FILE
    if not path.exists():
        return None
    try:
        return BuildSnapshot.model_validate_json(path.read_bytes())
    except ValueError:
        return None  # a damaged snapshot is treated as a first build


def load_events(state_dir: Path | None = None) -> list[Event]:
    path = (state_dir or config.STATE) / EVENTS_FILE
    if not path.exists():
        return []
    try:
        return _EVENTS.validate_json(path.read_bytes())
    except ValueError:
        return []


def prepare(core: Core, at: int, state_dir: Path | None = None,
            seat_cap: Callable[[str], int | None] = seat_cap_of) -> Stamped:
    """Stamp ``core`` (build id, previous build time, events) from the state files; writes nothing. Stored records of
    the old shape are migrated and reworded here, and ``commit`` writes them back that way."""
    prev = load_snapshot(state_dir)
    digest = content_hash(core)
    meta = core.meta.model_copy(update={"build_id": build_id(digest, at, prev),
                                        "prev_built_at": prev.built_at if prev else None})
    stamped = core.model_copy(update={"meta": meta})
    stored = reword(migrate(drop_old_rules(load_events(state_dir), prev), stamped), stamped, seat_cap)
    stored, added = merge(stored, diff(prev, stamped, at, seat_cap))
    stamped = stamped.model_copy(update={"events": newest(stored)})
    return Stamped(core=stamped, snapshot=snapshot(stamped, digest), events=stored, new=added)


def commit(stamped: Stamped, write: Callable[[Path, bytes], None], state_dir: Path | None = None) -> None:
    """Write events.json, then last_build.json (``write`` is an atomic writer)."""
    root = state_dir or config.STATE
    write(root / EVENTS_FILE, _EVENTS.dump_json(stamped.events))
    write(root / SNAPSHOT_FILE, stamped.snapshot.model_dump_json().encode())
