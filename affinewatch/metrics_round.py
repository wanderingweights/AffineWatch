"""Per-round facts: RoundRow, EntryRow, crown bar eras, like-for-like pass rate, pool health, difficulty, audit.

Writes ``derived/round/r000NNN.json`` (``RoundRow`` without ``rollout``), ``derived/entries/r000NNN.json``
(list of ``EntryRow``), ``derived/z_eras.json``, ``derived/difficulty_now.json`` and ``derived/audit.json``.

Per-round files are computed once and kept; on every run the fields that depend on other rounds or on rules (crown
status and retest of a pending crown, the chance of a crown by luck, the like-for-like core set, the trained share,
cumulative withdrawals, the step-size clusters) are recomputed for every round and the file is rewritten when they
change.

Run: ``python3 -m affinewatch.metrics_round [--force]``.
"""

from __future__ import annotations

import argparse
import math
import os
import re
import statistics
import sys
from collections import Counter
from functools import cached_property
from pathlib import Path
from typing import Iterable

import orjson
from pydantic import BaseModel, Field, TypeAdapter

from . import catalog, config, estimator, store
from .fetch import cache_path
from .models import (
    AuditGroup,
    AuditSummary,
    DifficultyNow,
    EntryRow,
    Est,
    PoolRound,
    Rate,
    Retest,
    RoundRow,
    SourceGroup,
    ZEra,
    source_group,
)

GROUPS: tuple[SourceGroup, ...] = ("miner", "original", "screened")
SCORED_STATUSES = ("lost", "winner")
FLAG_FACTOR = 3.0  # an entry is flagged when its training time / weight change exceeds this many round medians
FLAG_MIN_SCORED = 3  # fewer scored entries in a round and a median means nothing: no flags
CAP_TOLERANCE = 1e-9  # relative: norm_before_cap above step_norm by more than this means the step was capped

# Gaps only the operator can close; the build lists them in its method notes.
OPERATOR_ASKS: list[str] = [
    "Per-stage training time is not public: please publish each crowned entry's training report "
    "(time per stage, tokens trained).",
]
CORE_MIN_SIZE = 3_000  # below this the window-wide core set is too small; fall back to CORE_FALLBACK_FROM
CORE_FALLBACK_FROM = 160
STEP_GAP_LOG = 0.03  # a gap of more than 3% between sorted step sizes starts a new cluster
STEP_MIN_CLUSTER = 3  # smaller groups are labelled "other"
DIFFICULTY_BINS = [i / 10 for i in range(10)]

# "z -1.397 is not above 1.5" (entries) and "... with z above 1.5" (round reason).
_BAR_RE = re.compile(r"\bz (?:\S+ )?(?:is not )?above (\d+(?:\.\d+)?)")

AUDIT_METHOD = "audited by two independent model passes"  # judged by models, not by a person
RETIRED_ARCHIVE = "public/pool/retired.json"  # every retirement event: id, reason, round_id, event_seq

ROUND_DIR = config.DERIVED / "round"
ENTRIES_DIR = config.DERIVED / "entries"
Z_ERAS_PATH = config.DERIVED / "z_eras.json"
DIFFICULTY_PATH = config.DERIVED / "difficulty_now.json"
AUDIT_PATH = config.DERIVED / "audit.json"

_ENTRIES_ADAPTER = TypeAdapter(list[EntryRow])
_ERAS_ADAPTER = TypeAdapter(list[ZEra])


# ---------------------------------------------------------------------------------------------------------------
# Small records used across the module


class CoreSet(BaseModel):
    """The like-for-like question set: ids present in the active pool of every round from ``from_round`` on."""

    size: int
    from_round: int
    to_round: int
    rounds_with_pool: int
    fallback: bool  # True when the window-wide set was below CORE_MIN_SIZE and the r160+ set is used
    rule: str


class StepCluster(BaseModel):
    label: str
    centre: float
    low: float
    high: float
    n: int


class Era(BaseModel):
    """A run of rounds with the same crown bar (internal; ``ZEra`` is the published form)."""

    bar: float
    rounds: list[int]
    z: list[float] = Field(default_factory=list)  # scored entries, smuggled crowns left out

    @property
    def share_above(self) -> float | None:
        """The observed share of the era's scored entries above the bar (reported, never used as the luck rate)."""
        return sum(z > self.bar for z in self.z) / len(self.z) if self.z else None


class WithdrawnCheck(BaseModel):
    """The withdrawn list against what the pool actually removed."""

    listed: int  # rows of withdrawn.jsonl
    removed_in_window: int  # pool.retired[] with reason withdrawn, rounds of the window
    removed_before_window: int  # retired.json rows with reason withdrawn before the window
    in_pool_now: int  # withdrawn but not yet removed: still in the latest round's active pool
    left_pool_before: int  # never removed as withdrawn because they had already left the pool another way

    @property
    def text(self) -> str:
        return (f"{self.listed:,} withdrawn; {self.removed_in_window + self.removed_before_window:,} removed from the "
                f"pool as withdrawn; withdrawn but not yet removed from the pool: {self.in_pool_now:,}; already out "
                f"of the pool when withdrawn: {self.left_pool_before:,}")


class DeriveReport(BaseModel):
    rounds: int
    written_rounds: list[int] = Field(default_factory=list)
    written_entries: list[int] = Field(default_factory=list)
    core: CoreSet | None = None
    withdrawn: WithdrawnCheck | None = None


# ---------------------------------------------------------------------------------------------------------------
# Pure helpers


def luck_share(bar: float) -> float:
    """Chance that one entry clears a z bar by luck alone, when it is no better than the current model: the upper tail
    of the standard normal at the bar (0.0668 at 1.5, 0.3085 at 0.5)."""
    return 0.5 * math.erfc(bar / math.sqrt(2.0))


def luck_crown_prob(bar: float, k: int) -> float:
    """Chance that at least one of k scored entries clears the bar by luck alone, treating the entries as independent.
    They are all compared with the same samples of the current model, so their z values move together and the true
    chance is lower: this is an upper bound."""
    return 1.0 - (1.0 - luck_share(bar)) ** k


def is_scored(entry: dict) -> bool:
    """Scored = status lost or winner; rounds without ``status`` count an entry with a published z."""
    if "status" in entry and entry.get("status") is not None:
        return entry["status"] in SCORED_STATUSES
    return entry.get("z") is not None


def scored_entries(n: int) -> list[dict]:
    return [e for e in store.round(n).get("entries") or [] if is_scored(e) and e.get("z") is not None]


def round_bar(n: int) -> float | None:
    """The crown bar a round states in its reasons (entries' "z X is not above Y", round's "with z above Y")."""
    r = store.round(n)
    texts = [e.get("reason") or "" for e in r.get("entries") or []] + [r.get("reason") or ""]
    found = Counter(float(m) for t in texts for m in _BAR_RE.findall(t))
    return found.most_common(1)[0][0] if found else None


def crown_bars(rounds: Iterable[int] | None = None) -> dict[int, float]:
    """The crown bar of every round: stated, else carried forward from the previous round (or back from the next)."""
    rs = list(store.rounds() if rounds is None else rounds)
    stated = {n: round_bar(n) for n in rs}
    out: dict[int, float] = {}
    last: float | None = None
    for n in rs:
        if stated[n] is not None:
            last = stated[n]
        if last is not None:
            out[n] = last
    first = next((stated[n] for n in rs if stated[n] is not None), None)
    for n in rs:
        if n in out:
            break
        if first is not None:
            out[n] = first
    return out


def _median(values: Iterable[float | None]) -> float | None:
    v = [float(x) for x in values if x is not None]
    return statistics.median(v) if v else None


def round_medians(n: int) -> tuple[float | None, float | None]:
    """(median training time in seconds, median size of weight change) over the round's scored entries."""
    scored = scored_entries(n)
    return _median(e.get("train_wall_s") for e in scored), _median(e.get("step_norm") for e in scored)


def entry_effort(n: int) -> dict[tuple[int, int], dict]:
    """(queue_pos, uid) -> training time, weight change, cap and watch-only flags for every entry of round n."""
    t_med, s_med = round_medians(n)
    enough = len(scored_entries(n)) >= FLAG_MIN_SCORED
    out: dict[tuple[int, int], dict] = {}
    for e in store.round(n).get("entries") or []:
        if e.get("uid") is None:
            continue
        step, before = e.get("step_norm"), e.get("norm_before_cap")
        capped = None if step is None or before is None else before > step * (1 + CAP_TOLERANCE) + CAP_TOLERANCE
        flags = []
        if enough and is_scored(e):
            t = e.get("train_wall_s")
            if t is not None and t_med and t > FLAG_FACTOR * t_med:
                flags.append("train_time_3x")
            if step is not None and s_med and step > FLAG_FACTOR * s_med:
                flags.append("step_size_3x")
        out[(int(e["queue_pos"]), int(e["uid"]))] = {
            "train_wall_s": e.get("train_wall_s"), "step_size": step, "step_before_cap": before, "capped": capped,
            "flags": flags,
        }
    return out


def winner_entry(n: int) -> dict | None:
    r = store.round(n)
    if r.get("outcome") != "applied" or r.get("winner_uid") is None:
        return None
    ents = r.get("entries") or []
    return next((e for e in ents if e.get("status") == "winner"), None) or next(
        (e for e in ents if e.get("uid") == r["winner_uid"]), None)


def published_est(e: dict) -> Est | None:
    if e.get("delta") is None or e.get("se") is None:
        return None
    return Est(delta=float(e["delta"]), se=float(e["se"]), n=int(e.get("n_tasks") or 0))


def smuggled_rounds() -> set[int]:
    """Crown rounds whose head was reverted by hand (``head_chain.reverts[].reverted_version_ids``)."""
    reverted = {v for rv in store.head_chain().reverts for v in rv.reverted_version_ids}
    return {n for n in store.all_rounds() if store.round(n).get("new_head_version_id") in reverted}


def predicted_pass(snapshot: dict, qid: str) -> float | None:
    t = snapshot["tasks"].get(qid)
    if t is None:
        return None
    return 1.0 / (1.0 + math.exp(float(t[0]) - float(snapshot["head_ability"])))


def band_of(p: float) -> str:
    if p < config.BAND_HARD:
        return "hard"
    if p > config.BAND_EASY:
        return "easy"
    return "middle"


def group_mix(ids: Iterable[str]) -> dict[SourceGroup, int]:
    c = Counter(source_group(i) for i in ids)
    return {g: c.get(g, 0) for g in GROUPS}


def find_step_clusters(values: Iterable[float]) -> list[StepCluster]:
    """1-D gap rule on log step size: sort, cut where consecutive values differ by more than STEP_GAP_LOG."""
    v = sorted(x for x in values if x is not None and x > 0)
    if not v:
        return []
    groups: list[list[float]] = [[v[0]]]
    for a, b in zip(v, v[1:]):
        if math.log(b) - math.log(a) > STEP_GAP_LOG:
            groups.append([])
        groups[-1].append(b)
    out = []
    for g in groups:
        if len(g) < STEP_MIN_CLUSTER:
            continue
        c = statistics.median(g)
        label = f"≈{c:.2f}" if c < 10 else f"≈{c:.3g}"
        out.append(StepCluster(label=label, centre=c, low=g[0], high=g[-1], n=len(g)))
    return out


def cluster_label(step: float | None, clusters: list[StepCluster]) -> str | None:
    if step is None:
        return None
    for c in clusters:
        if c.low <= step <= c.high:
            return c.label
    return "other"


def _dump(obj) -> bytes:
    return orjson.dumps(obj, option=orjson.OPT_INDENT_2)


def _write_if_changed(path: Path, data: bytes) -> bool:
    if path.exists() and path.read_bytes() == data:
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(".tmp-" + path.name)
    tmp.write_bytes(data)
    os.replace(tmp, path)
    return True


# ---------------------------------------------------------------------------------------------------------------
# Audit


def build_audit() -> AuditSummary | None:
    rows = store.audit_rows()
    if not rows:
        return None
    by: dict[SourceGroup, list[int]] = {g: [0, 0] for g in GROUPS}
    for a in rows:
        g = source_group(a.id)
        by[g][0] += 1
        by[g][1] += 0 if a.ok else 1
    broken = sum(b for _, b in by.values())
    sample = store.audit_sample()
    return AuditSummary(
        n=len(rows),
        rounds=sample.rounds if sample else [],
        by_group={g: AuditGroup(n=n, broken=b, rate=estimator.wilson(b, n)) for g, (n, b) in by.items() if n},
        by_verdict=dict(Counter(a.final_verdict for a in rows).most_common()),
        overall=estimator.wilson(broken, len(rows)),
        method=AUDIT_METHOD,
    )


# ---------------------------------------------------------------------------------------------------------------
# The window context: everything that needs more than one round


class Window:
    """Facts over the whole window, computed lazily once per run."""

    def __init__(self) -> None:
        self.rounds = store.rounds()
        self.start = config.window_start()
        self._trained_ids: dict[int, frozenset[str]] = {}

    # --- crown bar eras and noise ------------------------------------------------------------------------------

    @cached_property
    def bars(self) -> dict[int, float]:
        return crown_bars(self.rounds)

    @cached_property
    def smuggled(self) -> set[int]:
        return smuggled_rounds()

    @cached_property
    def eras(self) -> list[Era]:
        eras: list[Era] = []
        for n in self.rounds:
            bar = self.bars.get(n)
            if bar is None:
                continue
            if not eras or eras[-1].bar != bar:
                eras.append(Era(bar=bar, rounds=[]))
            eras[-1].rounds.append(n)
            if n not in self.smuggled:
                eras[-1].z.extend(float(e["z"]) for e in scored_entries(n))
        return eras

    def noise_crown_prob(self, n: int) -> float | None:
        """Chance of a crown in round n by luck alone (``luck_crown_prob`` at the round's bar): from chance, not from
        how many entries did clear the bar, so it never follows the count it is compared with."""
        k = len(scored_entries(n))
        bar = self.bars.get(n)
        if not k or bar is None:
            return None
        return luck_crown_prob(bar, k)

    # --- confirmations -----------------------------------------------------------------------------------------

    @cached_property
    def confirmation_by_crown(self) -> dict[int, store.ConfirmationRow]:
        return {c.round: c for c in store.confirmation_rows()}

    @cached_property
    def retest_block_by_crown(self) -> dict[int, tuple[int, dict]]:
        """crown round -> (retest round, that round's ``confirmation`` block)."""
        out: dict[int, tuple[int, dict]] = {}
        for n in self.rounds:
            c = store.round(n).get("confirmation")
            if c and c.get("pending_round_id"):
                out.setdefault(config.round_num(c["pending_round_id"]), (n, c))
        return out

    @staticmethod
    def _block_status(c: dict) -> str:
        if c.get("paid") or c.get("payout_status") == "paid":
            return "paid"
        if str(c.get("reason") or "").startswith("no_decision"):
            return "no_decision"
        return "unpaid"

    @staticmethod
    def _block_est(c: dict) -> Est | None:
        if c.get("delta") is None or c.get("se") is None or not c.get("n_tasks"):
            return None
        return Est(delta=float(c["delta"]), se=float(c["se"]), n=int(c["n_tasks"]))

    def crown_status(self, n: int) -> tuple[str | None, Est | None]:
        if winner_entry(n) is None:
            return None, None
        row = self.confirmation_by_crown.get(n)
        block = self.retest_block_by_crown.get(n)
        if row is not None and row.status in ("paid", "unpaid", "no_decision"):
            status = row.status
        elif block is not None:
            status = self._block_status(block[1])
        else:
            return "pending", None
        est = None
        if block is not None:
            c = block[1]
            delta = row.confirmation_delta if row is not None and row.confirmation_delta is not None else c.get("delta")
            if delta is not None and c.get("se") is not None and c.get("n_tasks"):
                est = Est(delta=float(delta), se=float(c["se"]), n=int(c["n_tasks"]))
        return status, est

    def retest(self, n: int) -> Retest | None:
        c = store.round(n).get("confirmation")
        if not c or not c.get("pending_round_id"):
            return None
        crown_round = config.round_num(c["pending_round_id"])
        row = self.confirmation_by_crown.get(crown_round)
        status = row.status if row is not None and row.status in ("paid", "unpaid", "no_decision") \
            else self._block_status(c)
        return Retest(crown_round=crown_round, crown_uid=int(c.get("pending_uid")), status=status,
                      est=self._block_est(c), excluded_reported=c.get("excluded_training_prompts"),
                      merged=c.get("merged"), reason=str(c.get("reason") or ""))

    # --- like-for-like -----------------------------------------------------------------------------------------

    def _core_from(self, first: int) -> tuple[frozenset[str], int]:
        core: set[str] | None = None
        k = 0
        for n in self.rounds:
            if n < first:
                continue
            a = store.active(n)
            if a is None:
                continue
            k += 1
            core = set(a) if core is None else core & a
        return frozenset(core or ()), k

    @cached_property
    def core(self) -> tuple[frozenset[str], CoreSet]:
        ids, k = self._core_from(self.start)
        fallback = False
        first = self.start
        if len(ids) < CORE_MIN_SIZE and self.start < CORE_FALLBACK_FROM:
            ids, k = self._core_from(CORE_FALLBACK_FROM)
            fallback, first = True, CORE_FALLBACK_FROM
        last = self.rounds[-1] if self.rounds else first
        rule = (f"questions in the active pool of every round from r{first} to r{last} that has a pool"
                + (f" (the set over the whole window was below {CORE_MIN_SIZE:,})" if fallback else ""))
        return ids, CoreSet(size=len(ids), from_round=first, to_round=last, rounds_with_pool=k, fallback=fallback,
                            rule=rule)

    @cached_property
    def version_crown(self) -> dict[str, tuple[int, str | None]]:
        """head version -> (crown round that produced it, parent version). Head chain first, then round files
        (which also name heads that were later reverted)."""
        out: dict[str, tuple[int, str | None]] = {}
        for s in store.head_chain().steps:
            if s.round is not None:
                out[s.version_id] = (s.round, s.from_version_id)
        for n in self.rounds:
            r = store.round(n)
            v = r.get("new_head_version_id")
            if v and v not in out and r.get("outcome") == "applied":
                out[v] = (n, r.get("head_version_id"))
        return out

    def merged_crowns_before(self, n: int) -> list[int]:
        """Crowns inside the window folded into the head that round n tested against (walk of the head chain)."""
        out: list[int] = []
        v = store.round(n).get("head_version_id")
        seen: set[str] = set()
        while v and v in self.version_crown and v not in seen:
            seen.add(v)
            crown, parent = self.version_crown[v]
            if crown < self.start:
                break
            if crown < n:
                out.append(crown)
            v = parent
        return sorted(out)

    def trained_ids(self, crown: int) -> frozenset[str]:
        cache = self._trained_ids
        if crown not in cache:
            b = store.batch(crown)
            cache[crown] = frozenset(catalog.batch_prompt_ids(b, self.catalog)) if b else frozenset()
        return cache[crown]

    @cached_property
    def catalog(self) -> catalog.Catalog:
        return catalog.load_catalog()

    def trained_before(self, n: int) -> frozenset[str]:
        out: set[str] = set()
        for c in self.merged_crowns_before(n):
            out |= self.trained_ids(c)
        return frozenset(out)

    # --- pool history ------------------------------------------------------------------------------------------

    @cached_property
    def retired_archive(self) -> list[dict]:
        path = cache_path(RETIRED_ARCHIVE)
        data = orjson.loads(path.read_bytes()) if path.exists() else []
        return data if isinstance(data, list) else data.get("rows", [])

    @cached_property
    def retired_rounds(self) -> dict[str, list[int]]:
        """id -> rounds at which it was retired (archive plus every round file of the window)."""
        out: dict[str, set[int]] = {}
        for row in self.retired_archive:
            if row.get("id") and row.get("round_id"):
                out.setdefault(row["id"], set()).add(config.round_num(row["round_id"]))
        for n in self.rounds:
            for row in (store.round(n).get("pool") or {}).get("retired") or []:
                out.setdefault(row["id"], set()).add(n)
        return {k: sorted(v) for k, v in out.items()}

    @cached_property
    def retirements(self) -> dict[str, list[tuple[int, int, str]]]:
        """id -> (round, order, reason) of every retirement, archive and round files of the window, in order."""
        out: dict[str, set[tuple[int, int, str]]] = {}
        for row in self.retired_archive:
            if row.get("id") and row.get("round_id"):
                out.setdefault(row["id"], set()).add(
                    (config.round_num(row["round_id"]), int(row.get("event_seq") or 0), str(row.get("reason") or "")))
        for n in self.rounds:
            for i, row in enumerate((store.round(n).get("pool") or {}).get("retired") or []):
                ev = out.setdefault(row["id"], set())
                if not any(r == n and why == row.get("reason") for r, _, why in ev):
                    ev.add((n, i, str(row.get("reason") or "")))
        return {k: sorted(v) for k, v in out.items()}

    def readmitted_by_reason(self, n: int, admitted: list[str]) -> dict[str, int]:
        """Why each re-admitted question had last been retired before round n."""
        c: Counter = Counter()
        for a in admitted:
            earlier = [ev for ev in self.retirements.get(a, ()) if ev[0] < n]
            if earlier:
                c[earlier[-1][2]] += 1
        return dict(c.most_common())

    @cached_property
    def audit_ok(self) -> dict[str, bool]:
        return {a.id: a.ok for a in store.audit_rows()}

    def audit_in_pool(self, n: int) -> dict[SourceGroup, tuple[int, int]]:
        """Per group: (audited questions in round n's active pool, of those judged broken)."""
        a = store.active(n) or frozenset()
        out = {g: [0, 0] for g in GROUPS}
        for qid, ok in self.audit_ok.items():
            if qid in a:
                out[source_group(qid)][0] += 1
                out[source_group(qid)][1] += 0 if ok else 1
        return {g: (k, b) for g, (k, b) in out.items()}

    def recycled(self, n: int, admitted: list[str]) -> int:
        rr = self.retired_rounds
        return sum(1 for a in admitted if any(x < n for x in rr.get(a, ())))

    @cached_property
    def withdrawn_before_window(self) -> int:
        return sum(1 for row in self.retired_archive
                   if row.get("reason") == "withdrawn" and config.round_num(row["round_id"]) < self.start)

    @cached_property
    def withdrawn_cum(self) -> dict[int, int]:
        total = self.withdrawn_before_window
        out = {}
        for n in self.rounds:
            total += int(((store.round(n).get("pool") or {}).get("retire_reason_counts") or {}).get("withdrawn", 0))
            out[n] = total
        return out

    def withdrawn_check(self) -> WithdrawnCheck:
        wd = set(store.withdrawn())
        removed = {x["id"] for n in self.rounds for x in (store.round(n).get("pool") or {}).get("retired") or []
                   if x.get("reason") == "withdrawn"}
        removed |= {row["id"] for row in self.retired_archive if row.get("reason") == "withdrawn"
                    and config.round_num(row["round_id"]) < self.start}
        latest = next((store.active(n) for n in reversed(self.rounds) if store.active(n) is not None), frozenset())
        rest = wd - removed
        return WithdrawnCheck(listed=len(wd), removed_in_window=self.withdrawn_cum.get(self.rounds[-1], 0)
                              - self.withdrawn_before_window if self.rounds else 0,
                              removed_before_window=self.withdrawn_before_window,
                              in_pool_now=len(rest & latest), left_pool_before=len(rest - latest))

    @cached_property
    def known_broken(self) -> frozenset[str]:
        ids = set(store.withdrawn())
        ids |= {a.id for a in store.audit_rows() if not a.ok}
        return frozenset(ids)

    @cached_property
    def audit(self) -> AuditSummary | None:
        return build_audit()

    # --- step clusters -----------------------------------------------------------------------------------------

    @cached_property
    def step_clusters(self) -> list[StepCluster]:
        return find_step_clusters(e.get("step_norm") for n in self.rounds
                                  for e in store.round(n).get("entries") or [])

    # -----------------------------------------------------------------------------------------------------------
    # Rows

    def static_row(self, n: int) -> RoundRow:
        """Everything about round n that depends on round n alone (and on earlier rounds)."""
        r = store.round(n)
        d = store.draw(n)
        has_scoring = d is not None and bool(d.head)
        wall = r.get("wall_s") or {}
        scored = scored_entries(n)
        top = max(scored, key=lambda e: e.get("kl_tok") if e.get("kl_tok") is not None else -1.0, default=None)
        w = winner_entry(n)
        king_pass = next((e["anchor_king_pass"] for e in r.get("entries") or []
                          if e.get("anchor_king_pass") is not None), None)
        dups = r.get("duplicates")
        n_anchors = len(d.anchor_positions) if d is not None else len((r.get("anchors") or {}).get("ids") or [])
        row = RoundRow(
            round=n,
            opened_at=int(r["opened_at"]),
            closed_at=int(r["closed_at"]),
            outcome=r["outcome"],
            reason=str(r.get("reason") or ""),
            note=str(r.get("note") or ""),
            seats=int(r.get("seats") or 0),
            skipped=int(r.get("skipped") or 0),
            wall_total_s=wall.get("total"),
            wall_training_s=wall.get("training"),
            wall_evaluation_s=wall.get("evaluation"),
            head_version_id=str(r.get("head_version_id") or ""),
            params_hash=str(r.get("params_hash") or ""),
            n_tasks=int(r.get("n_tasks") or 0),
            n_anchors=n_anchors,
            headline_pass=r.get("null_pass_rate") if has_scoring else None,
            head_cap_rate=r.get("null_cap_rate") if has_scoring else None,
            same_model_gap=estimator.same_model_gap(d) if d is not None else None,
            flip_rate=estimator.flip_rate(d) if d is not None else None,
            n_scored=len(scored),
            z_values=[float(e["z"]) for e in scored],
            winner_uid=w.get("uid") if w else None,
            crown=published_est(w) if w else None,
            retest=self.retest(n),
            top_drift=top.get("kl_tok") if top else None,
            top_drift_uid=top.get("uid") if top and top.get("kl_tok") is not None else None,
            winner_drift=w.get("kl_tok") if w else None,
            anchor_head_pass=king_pass,
            anchor_vetoes=sum(1 for e in r.get("entries") or [] if e.get("anchor_check") == "vetoed"),
            duplicates=len(dups) if isinstance(dups, list) else int(dups or 0),
            pool=self.pool_round(n),
            has_batch=store.has_batch(n),
        )
        return row

    def pool_round(self, n: int) -> PoolRound | None:
        r = store.round(n)
        p = r.get("pool")
        a = store.active(n)
        if not p or a is None:
            return None
        admitted = list(p.get("admitted") or [])
        snap = store.irt_for_round(n)
        d = store.draw(n)
        mid_pool = mid_test = None
        if snap is not None:
            ps = [x for x in (predicted_pass(snap, q) for q in a) if x is not None]
            mid_pool = sum(config.BAND_HARD < x < config.BAND_EASY for x in ps) / len(ps) if ps else None
            if d is not None and d.n_gate:
                pt = [x for x in (predicted_pass(snap, q) for q in d.gate_ids) if x is not None]
                mid_test = sum(config.BAND_HARD < x < config.BAND_EASY for x in pt) / len(pt) if pt else None
        return PoolRound(
            active_size=len(a),
            mix=group_mix(a),
            admitted=len(admitted),
            admitted_mix=group_mix(admitted),
            retired_by_reason={k: int(v) for k, v in (p.get("retire_reason_counts") or {}).items()},
            withdrawn_cum=0,
            eligible=p.get("next_up_eligible"),
            guard_pass=p.get("guard_pass"),
            guard_reject=p.get("guard_reject"),
            middle_share_pool=mid_pool,
            middle_share_test=mid_test,
        )

    def broken_share_test(self, n: int) -> Rate | None:
        """Per group, the broken rate of the audited questions still in round n's pool, weighted by the test mix.
        Removing broken questions from the pool therefore lowers it."""
        d = store.draw(n)
        audit = self.audit
        if d is None or not d.n_gate or audit is None:
            return None
        in_pool = self.audit_in_pool(n)
        mix = group_mix(d.gate_ids)
        value = lo = hi = 0.0
        for g, k in mix.items():
            if not k:
                continue
            m, b = in_pool.get(g, (0, 0))
            if m:
                rate = estimator.wilson(b, m)
            else:
                # no audited question of this group is left in the pool: fall back to the full-audit rate
                ag = audit.by_group.get(g)
                if ag is None:
                    return None  # a group of the test was never audited: no estimate
                rate = ag.rate
            s = k / d.n_gate
            value += s * rate.value
            lo += s * (rate.lo or 0.0)
            hi += s * (rate.hi if rate.hi is not None else 1.0)
        return Rate(value=value, lo=lo, hi=hi, n=d.n_gate)

    def pool_dynamic(self, n: int) -> dict:
        """Pool fields that depend on other rounds or on lists that grow (withdrawn list): recomputed every run."""
        p = store.round(n).get("pool") or {}
        admitted = list(p.get("admitted") or [])
        in_pool = self.audit_in_pool(n)
        d = store.draw(n)
        wd = store.withdrawn()
        return {
            "withdrawn_cum": self.withdrawn_cum.get(n, 0),
            "recycled": self.recycled(n, admitted),
            "readmitted_by_reason": self.readmitted_by_reason(n, admitted),
            "broken_share_test": self.broken_share_test(n),
            "audit_in_pool": sum(k for k, _ in in_pool.values()),
            "audit_broken_in_pool": sum(b for _, b in in_pool.values()),
            "listed_broken_in_test": sum(1 for q in d.gate_ids if q in wd) if d is not None and d.n_gate else None,
        }

    @cached_property
    def crown_versions(self) -> dict[int, set[str]]:
        """crown round -> head versions it produced (folded at once, merged after its retest, or later reverted)."""
        out: dict[int, set[str]] = {}
        for v, (c, _) in self.version_crown.items():
            out.setdefault(c, set()).add(v)
        return out

    def crown_fate(self, n: int, status: str | None) -> str | None:
        """What happened to round n's crown, from head versions and the retest (not from the crown flag)."""
        if status is None:
            return None
        versions = self.crown_versions.get(n, set())
        reverted = {v for rv in store.head_chain().reverts for v in rv.reverted_version_ids}
        if versions & reverted:
            return "reverted"
        # merged = some head version came from this crown (head chain, or a round's new head that was later
        # reverted); a round's new_head_version_id alone is not enough: after merge-after-retest it is the fold of
        # the crown it retested
        merged = bool(versions)
        if status == "pending":
            return "retest_pending"
        if status == "paid":
            # a passed retest is merged by rule; ``merged`` is False only until the head chain shows the fold
            return "passed_merged"
        if status == "unpaid":
            return "merged_failed_retest" if merged else "failed_retest"
        return "no_decision"

    def patch(self, row: RoundRow) -> RoundRow:
        """Recompute the fields that depend on other rounds (later ones included)."""
        n = row.round
        status, retest_est = self.crown_status(n)
        upd: dict = {"crown_status": status, "crown_retest": retest_est, "noise_crown_prob": self.noise_crown_prob(n),
                     "retest": self.retest(n)}
        d = store.draw(n)
        core_ids, _ = self.core
        core_pass = core_untrained = None
        trained_share = None
        if d is not None and d.head:
            pos = d.gate_positions_of(core_ids)
            pr = estimator.head_pass_rate(pos, d.weights, d.head)
            core_pass = pr.rate() if pr else None
            trained = self.trained_before(n)
            pos_u = [i for i in pos if d.task_ids[i] not in trained]
            pu = estimator.head_pass_rate(pos_u, d.weights, d.head)
            core_untrained = pu.rate() if pu else None
        if d is not None and d.n_gate:
            trained = self.trained_before(n)
            trained_share = sum(1 for q in d.gate_ids if q in trained) / d.n_gate
        upd.update(core_pass=core_pass, core_untrained_pass=core_untrained, trained_share_of_test=trained_share)
        upd["crown_fate"] = self.crown_fate(n, status)
        upd["train_time_median"], upd["step_size_median"] = round_medians(n)
        if row.pool is not None:
            upd["pool"] = row.pool.model_copy(update=self.pool_dynamic(n))
        return row.model_copy(update=upd)

    def entry_rows(self, n: int) -> list[EntryRow]:
        r = store.round(n)
        d = store.draw(n)
        snap = store.irt_for_round(n) if d is not None else None
        out: list[EntryRow] = []
        split = self._splits(d, snap) if d is not None and d.head else None
        effort = entry_effort(n)
        for e in r.get("entries") or []:
            if e.get("uid") is None:
                continue
            q = int(e["queue_pos"])
            row = EntryRow(
                **effort[(q, int(e["uid"]))],
                round=n, queue_pos=q, uid=int(e["uid"]), hotkey=str(e.get("hotkey") or ""),
                registration_block=e.get("registration_block"), status=e.get("status"),
                reason=str(e.get("reason") or ""), est=published_est(e), z=e.get("z"), drift=e.get("kl_tok"),
                cap_rate=e.get("cap_rate"),
                anchor_z=e.get("anchor_z"), anchor_check=e.get("anchor_check"),
                recipe_cluster=cluster_label(e.get("step_norm"), self.step_clusters),
            )
            outcome = None
            if d is not None and is_scored(e):
                outcome = d.entries.get(q) or (d.winner if e.get("status") == "winner" or
                                              (e.get("uid") == d.winner_uid and r.get("outcome") == "applied")
                                              else None)
            if split is not None and outcome:
                row.gain_by_group = self._gains(split["group"], d, outcome)
                row.gain_by_band = self._gains(split["band"], d, outcome)
                row.gain_by_status = self._gains(split["status"], d, outcome)
            out.append(row)
        return out

    def status_gains(self, n: int) -> dict[tuple[int, int], dict[str, Est]]:
        """(queue_pos, uid) -> gain by sound / known broken. Depends on the withdrawn list, which grows over time,
        so it is recomputed on every run even for rounds whose entry file exists."""
        d = store.draw(n)
        if d is None or not d.head:
            return {}
        split = self._splits(d, None)["status"]
        return {(q, uid): self._gains(split, d, outcome) for q, uid, outcome in self._outcomes(n, d)}

    def _outcomes(self, n: int, d: store.Draw):
        r = store.round(n)
        for e in r.get("entries") or []:
            if e.get("uid") is None or not is_scored(e):
                continue
            q = int(e["queue_pos"])
            outcome = d.entries.get(q) or (d.winner if e.get("status") == "winner" or
                                          (e.get("uid") == d.winner_uid and r.get("outcome") == "applied")
                                          else None)
            if outcome:
                yield q, int(e["uid"]), outcome

    def _splits(self, d: store.Draw, snap: dict | None) -> dict[str, dict[str, list[int]]]:
        by_group: dict[str, list[int]] = {}
        by_band: dict[str, list[int]] = {}
        by_status: dict[str, list[int]] = {}
        for i in d.gate_positions:
            t = d.task_ids[i]
            by_group.setdefault(source_group(t), []).append(i)
            p = predicted_pass(snap, t) if snap is not None else None
            if p is not None:
                by_band.setdefault(band_of(p), []).append(i)
            by_status.setdefault("known_broken" if t in self.known_broken else "sound", []).append(i)
        return {"group": by_group, "band": by_band, "status": by_status}

    @staticmethod
    def _gains(split: dict[str, list[int]], d: store.Draw, outcome: str) -> dict:
        out = {}
        for k, pos in split.items():
            est = estimator.paired_est(pos, d.weights, outcome, d.head)
            if est is not None:
                out[k] = est
        return out

    # --- window tables -----------------------------------------------------------------------------------------

    def z_eras(self, rows: dict[int, RoundRow]) -> list[ZEra]:
        out = []
        for era in self.eras:
            rs = era.rounds
            crowns = [n for n in rs if rows.get(n) is not None and rows[n].crown is not None]
            left_out = sorted(set(rs) & self.smuggled)
            label = f"Crown bar {era.bar:g}, rounds {rs[0]} to {rs[-1]}"
            note = ""
            if left_out:
                names = f"{left_out[0]}" if len(left_out) == 1 else \
                    ", ".join(str(x) for x in left_out[:-1]) + f" and {left_out[-1]}"
                note = (f"{'Round' if len(left_out) == 1 else 'Rounds'} {names} "
                        f"{'is' if len(left_out) == 1 else 'are'} left out of the entry statistics: "
                        f"{'its training file' if len(left_out) == 1 else 'their training files'} smuggled in answer keys.")
            z = era.z
            out.append(ZEra(
                label=label, note=note, first_round=rs[0], last_round=rs[-1], bar=era.bar, entries=len(z),
                mean=statistics.fmean(z) if z else 0.0, sd=statistics.stdev(z) if len(z) > 1 else 0.0,
                share_above_bar=era.share_above or 0.0,
                rounds=sum(1 for n in rs if rows.get(n) is not None and rows[n].n_scored > 0),
                crowns=len(crowns),
                crowns_expected_from_noise=math.fsum(rows[n].noise_crown_prob or 0.0 for n in rs if n in rows),
                paid=sum(1 for n in crowns if rows[n].crown_status == "paid"),
                luck_share=luck_share(era.bar),
            ))
        return out


# ---------------------------------------------------------------------------------------------------------------
# Difficulty now


def build_difficulty_now(n: int | None = None) -> DifficultyNow | None:
    """Predicted-pass histogram (10 bins) of the latest round's active pool, by source group."""
    rs = store.rounds()
    cands = [n] if n is not None else list(reversed(rs))
    for m in cands:
        a = store.active(m)
        snap = store.irt_for_round(m)
        if a is None or snap is None:
            continue
        by = {g: [0] * len(DIFFICULTY_BINS) for g in GROUPS}
        for q in a:
            p = predicted_pass(snap, q)
            if p is None:
                continue
            by[source_group(q)][min(len(DIFFICULTY_BINS) - 1, int(p * 10))] += 1
        return DifficultyNow(bins=DIFFICULTY_BINS, by_group=by)
    return None


# ---------------------------------------------------------------------------------------------------------------
# Public entry points


def build_round_rows(window: Window | None = None) -> list[RoundRow]:
    """Fresh RoundRows for every round in the window (nothing read from or written to derived/)."""
    w = window or Window()
    return [w.patch(w.static_row(n)) for n in w.rounds]


def build_entry_rows(n: int, window: Window | None = None) -> list[EntryRow]:
    return (window or Window()).entry_rows(n)


def build_z_eras(rows: list[RoundRow], window: Window | None = None) -> list[ZEra]:
    return (window or Window()).z_eras({r.round: r for r in rows})


def core_set(window: Window | None = None) -> CoreSet:
    return (window or Window()).core[1]


def step_clusters(window: Window | None = None) -> list[StepCluster]:
    return (window or Window()).step_clusters


def round_path(n: int) -> Path:
    return ROUND_DIR / f"{config.round_id(n)}.json"


def entries_path(n: int) -> Path:
    return ENTRIES_DIR / f"{config.round_id(n)}.json"


def derive_all(force: bool = False) -> DeriveReport:
    """Write every Part-A derived file. Existing per-round files are reused for their round-local fields."""
    w = Window()
    rep = DeriveReport(rounds=len(w.rounds), core=w.core[1], withdrawn=w.withdrawn_check())
    rows: dict[int, RoundRow] = {}
    for n in w.rounds:
        path = round_path(n)
        if path.exists() and not force:
            base = RoundRow.model_validate_json(path.read_bytes())
        else:
            base = w.static_row(n)
        row = w.patch(base)
        rows[n] = row
        if _write_if_changed(path, _dump(row.model_dump(mode="json", exclude={"rollout"}))):
            rep.written_rounds.append(n)

        epath = entries_path(n)
        if epath.exists() and not force:
            ents = _ENTRIES_ADAPTER.validate_json(epath.read_bytes())
            gains = w.status_gains(n)
            effort = entry_effort(n)
            ents = [e.model_copy(update={"recipe_cluster": cluster_label(e.step_size, w.step_clusters),
                                         "gain_by_status": gains.get((e.queue_pos, e.uid), e.gain_by_status),
                                         **effort.get((e.queue_pos, e.uid), {})})
                    for e in ents]
        else:
            ents = w.entry_rows(n)
            if epath.exists():  # keep what other workers filled in (family)
                old = {(e.queue_pos, e.uid): e for e in _ENTRIES_ADAPTER.validate_json(epath.read_bytes())}
                ents = [e.model_copy(update={"family": old[(e.queue_pos, e.uid)].family})
                        if (e.queue_pos, e.uid) in old else e for e in ents]
        if _write_if_changed(epath, _dump([e.model_dump(mode="json") for e in ents])):
            rep.written_entries.append(n)

    _write_if_changed(Z_ERAS_PATH, _dump([z.model_dump(mode="json") for z in w.z_eras(rows)]))
    diff = build_difficulty_now()
    if diff is not None:
        _write_if_changed(DIFFICULTY_PATH, _dump(diff.model_dump(mode="json")))
    if w.audit is not None:
        _write_if_changed(AUDIT_PATH, _dump(w.audit.model_dump(mode="json")))
    return rep


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="affinewatch.metrics_round", description=__doc__.splitlines()[0])
    parser.add_argument("--force", action="store_true", help="recompute per-round files that already exist")
    parser.add_argument("--from", dest="window_from", type=int, default=None, help="first round of the window")
    args = parser.parse_args(argv)
    if args.window_from is not None:
        config.set_window_start(args.window_from)
    rep = derive_all(force=args.force)
    core = rep.core
    print(f"metrics_round: {rep.rounds} rounds; wrote {len(rep.written_rounds)} round files, "
          f"{len(rep.written_entries)} entry files; core set {core.size:,} questions ({core.rule})")
    if rep.withdrawn is not None:
        print(f"metrics_round: {rep.withdrawn.text}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
