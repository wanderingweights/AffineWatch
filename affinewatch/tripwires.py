"""The eight status tiles. Each is a ``models.Tripwire`` computed from the round rows and the crowned-batch summaries.

Rules and thresholds live in the constants below. A tile never invents a value: when an input is missing its state is
"unknown" and ``why`` says what is missing. Each tile states its rule once, in ``normal_text``
("Typical 30% · watch below 60% · alarm below 34%"); ``threshold_text`` is left empty.

Every tile can be computed "as of" a closed round r, using only what was known when r closed (``compute``): rounds up
to r, crowns whose retest had run by r, training files crowned by r with retest readings only when the retest round
is <= r, and transcript readings of rounds up to r. ``with_history`` computes the tiles as of every closed round of the
window once, then fills ``series`` (the last ``HISTORY_N`` rounds), ``state_since`` and ``changed_recently`` (over the
whole window), ``prev_state``, ``delta_text`` and ``normal_text``.

The broken share (``broken_cleanup``) is the exception: it is measured now, by the judges' rolling audit or else the
one-off audit (``broken_reading``, the pages' one rule), and has no per-round past. As of an earlier round it has no
reading, and its history is the latest point alone (``NOW_ONLY``).
"""

from __future__ import annotations

import re
import statistics
from typing import Literal

from pydantic import BaseModel, Field

from .judge.schema import JudgeSummary
from .models import (
    AuditSummary,
    BatchSummary,
    CleanupNow,
    FlaggedEntry,
    RolloutRound,
    RoundRow,
    State,
    TripPoint,
    Tripwire,
)

# 1. Answer keys in the latest crowned training file
KEY_TEST_ALARM = 0.03
KEY_TEST_WATCH = 0.02
KEY_RECITE_ALARM = 0.05
KEY_COVERAGE_WATCH = 0.05
KEY_FOREIGN_WATCH = 5

# 2. Behaviour drift
DRIFT_CAP = 0.25
DRIFT_WATCH = 0.05

# 4. Crowns that pass the retest
CROWN_LAST_N = 10
CROWN_ALARM_BELOW = 0.34
CROWN_WATCH_BELOW = 0.6

# 5. Like-for-like progress
PROGRESS_N = 10
PROGRESS_ALARM_POINTS = -2.0
PROGRESS_WATCH_GAP_POINTS = 2.0

# 6. Broken questions and cleanup
BROKEN_ALARM = 0.10
BROKEN_WATCH = 0.05  # also the pages' BROKEN_LINE: above it the broken share is an open problem
CLEANUP_STALE_ROUNDS = 10
AUDIT_METHOD = "two independent model passes"  # how the broken-question audit was judged: no person judged it
ROLLING_MIN = 30  # the judges' rolling audit gives the broken share once it has ruled this many (readings.js ROLLING_MIN)

# Readings whose rule changed: the version of each one's rule (1 when not listed). A build whose snapshot holds an older
# version neither compares states across the change nor keeps the reading's earlier change events (events.py).
RULE_VERSION: dict[str, int] = {"broken_cleanup": 2}  # 2: the rolling audit, else the one-off audit over all of it
NOW_ONLY = frozenset({"broken_cleanup"})  # measured now, with no per-round past: the history is the latest point

# 7. Grader
FALSE_PASS_ALARM = 0.03  # on the certainly-wrong share (clear_false_pass_rate)
FALSE_PASS_WATCH = 0.01
GRADER_ROLES = ("head", "winner")  # the roles the pass rates are computed over (not the easy check questions)

# 8. Rounds and seats
OPS_ROUNDS = 10
OPS_SEATS_ROUNDS = 10
OPS_SEATS_MAX = 6
OPS_NO_DECISION_ALARM = 3
OPS_NO_DECISION_WATCH = 1
OPS_SEATS_ALARM = 2
OPS_SEATS_WATCH = 4

# History on every tile
HISTORY_N = 20
RECENT_ROUNDS = 3  # changed_recently: the state differs as of any of this many previous rounds
STATE_LABEL: dict[str, str] = {"ok": "Normal", "watch": "Watch", "alarm": "Alarm", "unknown": "No data"}
GROUP_WORD = {"miner": "miner-submitted", "screened": "imported", "original": "original pool"}


def pct(x: float) -> str:
    """A fraction as a percentage; two decimals below 1 percent so small readings do not collapse to 0."""
    v = x * 100
    return f"{v:.2f}%" if abs(v) < 1 else f"{v:.1f}%"


def pts(x: float, signed: bool = False) -> str:
    """A fraction difference as points."""
    return f"{x * 100:+.1f}" if signed else f"{x * 100:.1f}"


def _plural(n: int, one: str, many: str) -> str:
    return one if n == 1 else many


def _unknown(id_: str, label: str, section: str, why: str, value_text: str = "No data") -> Tripwire:
    return Tripwire(id=id_, label=label, value_text=value_text, state="unknown", why=why, threshold_text="",
                    section=section)


# ---------------------------------------------------------------------------------------------------------------
# The eight tiles. Each reads already-cut inputs: everything it is given is known as of the round being shown.


def key_exposure(batches: list[BatchSummary]) -> Tripwire:
    label = "Answer keys in the crowned file"
    if not batches:
        return _unknown("key_exposure", label, "integrity", "No crowned training file has been analysed yet.")
    b = max(batches, key=lambda x: x.round)
    if b.key_exposure_test > KEY_TEST_ALARM or b.recite_share > KEY_RECITE_ALARM:
        state: State = "alarm"
    elif (b.key_exposure_test > KEY_TEST_WATCH or b.pool_coverage > KEY_COVERAGE_WATCH
          or b.foreign_key_rows >= KEY_FOREIGN_WATCH):
        state = "watch"
    else:
        state = "ok"
    why = (f"{pct(b.key_exposure_test)} of round {b.round}'s test had its answer key in that round's crowned training "
           f"file, the latest one ({b.n_prompts} questions). "
           f"Copied pool text is {pct(b.recite_share)} of the training text, the file covers {pct(b.pool_coverage)} of the pool, "
           f"and {b.foreign_key_rows} {_plural(b.foreign_key_rows, 'row cites', 'rows cite')} another question's key.")
    return Tripwire(id="key_exposure", label=label, value_text=f"{pct(b.key_exposure_test)} of its test", state=state,
                    why=why, threshold_text="", section="integrity", round=b.round, value=b.key_exposure_test)


def drift(rounds: list[RoundRow], flagged: list[FlaggedEntry] | None = None) -> Tripwire:
    label = "Behaviour drift"
    scored = [(r, r.top_drift) for r in rounds if r.top_drift is not None and r.n_scored > 0]
    if not scored:
        return _unknown("drift", label, "integrity", "No round with scored entries and a drift reading is available.")
    r, v = max(scored, key=lambda x: x[0].round)
    state: State = "alarm" if v > DRIFT_CAP else "watch" if v > DRIFT_WATCH else "ok"
    why = (f"{v:.3f} in round {r.round}: the model that moved furthest from the defending model"
           + (f" (uid {r.top_drift_uid})" if r.top_drift_uid is not None else "")
           + f", across {r.n_scored} scored {_plural(r.n_scored, 'entry', 'entries')}.")
    value_text = f"{v:.3f}"
    here = sorted((f for f in flagged or [] if f.round == r.round), key=lambda f: -f.drift)
    if here:
        f = here[0]
        value_text = f"{v:.3f}, uid {f.uid}"
        line = "over the cap" if f.level == "over_cap" else "above the watch line"
        why += (f" Uid {f.uid} is flagged {line} ({f.drift:.3f})"
                + (f", and {len(here) - 1} more {_plural(len(here) - 1, 'entry is', 'entries are')} flagged"
                   if len(here) > 1 else "") + "; its test answers can be opened.")
    return Tripwire(id="drift", label=label, value_text=value_text, state=state, why=why, threshold_text="",
                    section="integrity", round=r.round, value=v)


def retest_reuse(batches: list[BatchSummary]) -> Tripwire:
    label = "Training questions reused in the retest"
    cands: list[tuple[BatchSummary, int, int]] = [
        (b, b.retest_round, b.retest_overlap) for b in batches
        if b.retest_round is not None and b.retest_overlap is not None]
    if not cands:
        return _unknown("retest_reuse", label, "integrity",
                        "No crowned training file has a retest round with an overlap reading yet.")
    b, retest_round, overlap = max(cands, key=lambda x: x[0].round)
    state: State = "alarm" if overlap > 0 else "ok"
    mix = ", ".join(f"{b.retest_overlap_mix.get(g, 0)} {w}" for g, w in GROUP_WORD.items()) \
        if b.retest_overlap_mix else ""
    head = (f"{overlap} of {b.n_prompts} trained questions were in the retest"
            + (f": {mix}." if overlap and mix else "."))
    if b.excluded_reported is None:
        tail = " The validator did not report how many questions it excluded."
    elif b.excluded_replayed is not None and b.excluded_replayed == b.excluded_reported:
        # the base-catalog (original pool) mapping reproduces the validator's count exactly
        tail = f" The validator excludes original-pool questions only ({b.excluded_reported} here)."
    else:
        tail = f" The validator reported excluding {b.excluded_reported} questions."
    why = head + tail
    return Tripwire(id="retest_reuse", label=label, value_text=f"{overlap} of {b.n_prompts}", state=state,
                    why=why, threshold_text="", section="integrity", round=b.round, value=float(overlap))


def crown_noise(rounds: list[RoundRow]) -> Tripwire:
    label = "Crowns that pass the retest"
    crowns: list[RoundRow] = sorted((r for r in rounds if r.crown is not None and r.crown_status in ("paid", "unpaid")),
                                    key=lambda r: r.round)
    if not crowns:
        return _unknown("crown_noise", label, "crowns", "No crown with a retest result is available.")
    last = crowns[-CROWN_LAST_N:]
    passed = sum(r.crown_status == "paid" for r in last)
    frac = passed / len(last)
    state: State = "alarm" if frac < CROWN_ALARM_BELOW else "watch" if frac < CROWN_WATCH_BELOW else "ok"
    crowned = statistics.median(r.crown.delta for r in last)
    retested = [r.crown_retest.delta for r in last if r.crown_retest is not None]
    typical = f"Typical crown: {pts(crowned, True)} points when crowned"
    typical += f", {pts(statistics.median(retested), True)} on retest" if retested else ""
    gaps: list[float] = [r.same_model_gap.delta for r in rounds if r.same_model_gap is not None]
    noise = (f"; two runs of the same model differ by {pts(statistics.stdev(gaps))}" if len(gaps) >= 2 else "")
    why = f"{passed} of {len(last)} passed the retest. {typical}{noise}."
    return Tripwire(id="crown_noise", label=label, value_text=f"{passed} of {len(last)}", state=state, why=why,
                    threshold_text="", section="crowns", round=last[-1].round, value=frac)


def progress(rounds: list[RoundRow]) -> Tripwire:
    # The like-for-like question set is fixed by the derive step over the whole window as it stands now, so a past
    # reading uses today's set restricted to the rounds up to then.
    label = "Progress on the same questions"
    core: list[tuple[int, float]] = sorted((r.round, r.core_pass.value) for r in rounds if r.core_pass is not None)
    if len(core) < 2 * PROGRESS_N:
        return _unknown("progress", label, "over-time",
                        f"Needs like-for-like pass rates for at least {2 * PROGRESS_N} rounds; {len(core)} available.")
    like = (statistics.fmean(v for _, v in core[-PROGRESS_N:]) - statistics.fmean(v for _, v in core[:PROGRESS_N]))
    head: list[tuple[int, float]] = sorted((r.round, r.headline_pass) for r in rounds if r.headline_pass is not None)
    head_change = (statistics.fmean(v for _, v in head[-PROGRESS_N:])
                   - statistics.fmean(v for _, v in head[:PROGRESS_N])) if len(head) >= 2 * PROGRESS_N else None
    if like * 100 < PROGRESS_ALARM_POINTS:
        state: State = "alarm"
    elif head_change is not None and (head_change - like) * 100 > PROGRESS_WATCH_GAP_POINTS:
        state = "watch"
    else:
        state = "ok"
    head_text = (f"The headline pass rate changed by {pts(head_change, True)} points over the same span."
                 if head_change is not None else "The headline pass rate is not available for comparison.")
    why = (f"{pts(like, True)} points as of round {core[-1][0]}: on the questions present in every round, the pass "
           f"rate in rounds {core[-PROGRESS_N][0]} to {core[-1][0]} against rounds {core[0][0]} to "
           f"{core[PROGRESS_N - 1][0]}. {head_text}")
    value_text = (f"Headline {pts(head_change, True)}, like-for-like {pts(like, True)}" if head_change is not None
                  else f"Like-for-like {pts(like, True)}")
    return Tripwire(id="progress", label=label, value_text=value_text, state=state, why=why, threshold_text="",
                    section="over-time", round=core[-1][0], value=like)


def last_removal_round(rounds: list[RoundRow]) -> int | None:
    """The latest round that retired questions from the pool as broken."""
    removals = [x.round for x in rounds if x.pool is not None and x.pool.retired_by_reason.get("withdrawn", 0) > 0]
    return max(removals) if removals else None


class BrokenReading(BaseModel):
    """The one reading of the broken share of the test, as the pages give it (readings.js ``brokenReading``)."""

    value: float
    lo: float | None = None
    hi: float | None = None
    n: int | None = None  # questions ruled (rolling) or audited (one-off)
    broken: int | None = None
    source: Literal["rolling", "audit"]
    window_days: int | None = None  # rolling only


def broken_reading(judge: JudgeSummary | None, audit: AuditSummary | None) -> BrokenReading | None:
    """The judges' rolling audit once it has ruled ROLLING_MIN questions, else the one-off audit over all its questions;
    None when neither exists. Never the share among the audited questions still in the pool: those are the ones the
    cleanups left, a biased sample that misses the retired questions that came back."""
    ra = judge.audit if judge is not None else None
    if ra is not None and ra.n >= ROLLING_MIN:
        return BrokenReading(value=ra.rate.value, lo=ra.rate.lo, hi=ra.rate.hi, n=ra.n, broken=ra.broken,
                             source="rolling", window_days=ra.window_days)
    if audit is None:
        return None
    groups = list(audit.by_group.values())
    n = audit.n if audit.n is not None else audit.overall.n
    broken = sum(g.broken for g in groups) if groups else (round(audit.overall.value * n) if n is not None else None)
    return BrokenReading(value=audit.overall.value, lo=audit.overall.lo, hi=audit.overall.hi, n=n, broken=broken,
                         source="audit")


def share_pct(v: float) -> str:
    """A share as the pages print it (readings.js sharePct): one decimal from 0.05% to below 0.95%, else whole."""
    return f"{v * 100:.1f}%" if 0.0005 <= v < 0.0095 else f"{v * 100:.0f}%"


def broken_cleanup(rounds: list[RoundRow], reading: BrokenReading | None) -> Tripwire:
    """The broken share from ``broken_reading``: watch above BROKEN_WATCH, alarm above BROKEN_ALARM when no cleanup
    removed broken questions in the last CLEANUP_STALE_ROUNDS rounds."""
    label = "Broken questions"
    if reading is None:
        return _unknown("broken_cleanup", label, "pool",
                        f"No reading of the broken share: it is measured now, from the judges’ rolling audit once it "
                        f"has ruled {ROLLING_MIN} questions, else from the one-off audit, and neither is available.")
    latest = max((r.round for r in rounds), default=None)
    last_removal = last_removal_round(rounds)
    stale = last_removal is None or (latest is not None and latest - last_removal >= CLEANUP_STALE_ROUNDS)
    v = reading.value
    state: State = "alarm" if v > BROKEN_ALARM and stale else "watch" if v > BROKEN_WATCH else "ok"
    if reading.source == "rolling":
        rng = f" ({share_pct(reading.lo)} to {share_pct(reading.hi)})" if reading.lo is not None and reading.hi is not None else ""
        days = f" in the last {reading.window_days} days" if reading.window_days else ""
        why = (f"About {share_pct(v)} of test questions are broken{rng}, from {reading.n:,} questions checked by two "
               f"judges{days}.")
        value_text = f"about {share_pct(v)} of the test"
    else:
        of = f" of {reading.n:,}" if reading.n is not None else ""
        why = f"About {share_pct(v)} of questions were broken in a one-off audit{of}."
        value_text = f"about {share_pct(v)}, one-off audit"
    return Tripwire(id="broken_cleanup", label=label, value_text=value_text, state=state, why=why, threshold_text="",
                    section="pool", round=latest, value=v)


def grader(rounds: list[RoundRow]) -> Tripwire:
    label = "Wrong answers that passed"
    have: list[tuple[RoundRow, RolloutRound]] = [(r, r.rollout) for r in rounds if r.rollout is not None]
    if not have:
        return _unknown("grader", label, "grader", "No round has its test transcripts read yet.")
    r, ro = max(have, key=lambda x: x[0].round)
    upper = ro.false_pass_rate
    clear = ro.clear_false_pass_rate
    form = f"{pct(upper)} differ from the key in form (upper bound)"
    if clear is None:
        return _unknown("grader", label, "grader",
                        f"In round {r.round}'s transcripts {form}, but the certainly-wrong share has not been computed.",
                        value_text=f"up to {pct(upper)} unconfirmed")
    state: State = "alarm" if clear > FALSE_PASS_ALARM else "watch" if clear > FALSE_PASS_WATCH else "ok"
    roles = [ro.roles[k] for k in GRADER_ROLES if k in ro.roles]
    passes = sum(x.passes for x in roles)
    wrong = sum(x.clear_false_pass for x in roles)
    if passes:
        value_text = f"{wrong:,} of {passes:,} passes certainly wrong"
        why = f"{wrong:,} of {passes:,} passes in round {r.round}'s transcripts are certainly wrong; {form}."
    else:
        value_text = f"{pct(clear)} of passes certainly wrong"
        why = f"{pct(clear)} of passes in round {r.round}'s transcripts are certainly wrong; {form}."
    return Tripwire(id="grader", label=label, value_text=value_text, state=state, why=why, threshold_text="",
                    section="grader", round=r.round, value=clear)


def operations(rounds: list[RoundRow]) -> Tripwire:
    label = "Rounds and seats"
    ordered = sorted(rounds, key=lambda r: r.round)
    if not ordered:
        return _unknown("operations", label, "over-time", "No rounds are available.")
    last_nd = ordered[-OPS_ROUNDS:]
    last_seats = ordered[-OPS_SEATS_ROUNDS:]
    nd = sum(r.outcome == "no_decision" for r in last_nd)
    seats = statistics.fmean(r.seats for r in last_seats)
    if nd >= OPS_NO_DECISION_ALARM or seats < OPS_SEATS_ALARM:
        state: State = "alarm"
    elif nd >= OPS_NO_DECISION_WATCH or seats < OPS_SEATS_WATCH:
        state = "watch"
    else:
        state = "ok"
    why = (f"{nd} of the last {len(last_nd)} rounds (rounds {last_nd[0].round} to {last_nd[-1].round}) reached no "
           f"decision; the last {len(last_seats)} rounds averaged {seats:.1f} of {OPS_SEATS_MAX} seats filled.")
    return Tripwire(id="operations", label=label,
                    value_text=f"{nd} no-decision in {len(last_nd)}; {seats:.1f} of {OPS_SEATS_MAX} seats",
                    state=state, why=why, threshold_text="", section="over-time", round=ordered[-1].round,
                    value=seats)


# ---------------------------------------------------------------------------------------------------------------
# As of a round


class CoreParts(BaseModel):
    """What the tiles read. ``cleanup``, ``judge`` and ``audit`` are "now" readings: they apply only to the latest
    round."""

    rounds: list[RoundRow]
    batches: list[BatchSummary] = Field(default_factory=list)
    window_start: int
    cleanup: CleanupNow | None = None
    flagged: list[FlaggedEntry] = Field(default_factory=list)
    audit_n: int | None = None  # questions in the broken-question audit
    judge: JudgeSummary | None = None  # the judges' verdicts: the rolling audit gives the broken share
    audit: AuditSummary | None = None  # the one-off audit: the broken share until the rolling audit has enough rulings

    @classmethod
    def of(cls, core) -> "CoreParts":
        """From a ``models.Core`` (or anything with the same fields)."""
        audit = getattr(core, "audit", None)
        return cls(rounds=core.rounds, batches=core.batches, window_start=core.meta.window_start,
                   cleanup=core.cleanup, flagged=getattr(core, "flagged_entries", []) or [],
                   audit_n=audit.n if audit is not None else None, judge=getattr(core, "judge", None), audit=audit)


class _AsOf:
    """Inputs sorted and indexed once, so cutting them at any round is a filter plus a handful of copies."""

    def __init__(self, parts: CoreParts) -> None:
        self.parts = parts
        self.rounds = sorted(parts.rounds, key=lambda r: r.round)
        self.batches = sorted(parts.batches, key=lambda b: b.round)
        self.latest = self.rounds[-1].round if self.rounds else None
        # crown round -> the round whose retest decided it; a crown with no recorded retest is retested next round
        self.retest_in: dict[int, int] = {r.retest.crown_round: r.round for r in self.rounds if r.retest is not None}

    def closed(self, as_of: int | None) -> list[int]:
        return [r.round for r in self.rounds if as_of is None or r.round <= as_of]

    def cut(self, as_of: int | None) -> CoreParts:
        if as_of is None or (self.latest is not None and as_of >= self.latest):
            return self.parts.model_copy(update={"rounds": self.rounds, "batches": self.batches})
        rounds: list[RoundRow] = []
        for r in self.rounds:
            if r.round > as_of:
                break
            if r.crown is not None and self.retest_in.get(r.round, r.round + 1) > as_of and r.crown_status is not None:
                r = r.model_copy(update={"crown_status": "pending", "crown_retest": None,
                                         "crown_fate": "retest_pending" if r.crown_fate is not None else None})
            rounds.append(r)
        batches: list[BatchSummary] = []
        for b in self.batches:
            if b.round > as_of:
                break
            if b.retest_round is not None and b.retest_round > as_of:
                b = b.model_copy(update={"retest_round": None, "retest_overlap": None, "retest_overlap_mix": {},
                                         "key_exposure_retest": None, "excluded_reported": None,
                                         "excluded_replayed": None})
            batches.append(b)
        # cleanup is only known now: the still-in-pool count of a past round was never recorded; the broken share
        # (judge, audit) is measured now too, so a past round has no reading of it
        return CoreParts(rounds=rounds, batches=batches, window_start=self.parts.window_start, cleanup=None,
                         flagged=[f for f in self.parts.flagged if f.round <= as_of], audit_n=self.parts.audit_n)


def _tiles(p: CoreParts) -> list[Tripwire]:
    return [
        key_exposure(p.batches),
        drift(p.rounds, p.flagged),
        retest_reuse(p.batches),
        crown_noise(p.rounds),
        progress(p.rounds),
        broken_cleanup(p.rounds, broken_reading(p.judge, p.audit)),
        grader(p.rounds),
        operations(p.rounds),
    ]


def cut(core_parts: CoreParts, as_of: int | None = None) -> CoreParts:
    """The inputs as they stood when round ``as_of`` closed (crowns retested later read as pending again)."""
    return _AsOf(core_parts).cut(as_of)


def compute(core_parts: CoreParts, as_of: int | None = None) -> list[Tripwire]:
    """The eight tiles as of closed round ``as_of`` (default: the latest), from data known by then. No history."""
    return _tiles(_AsOf(core_parts).cut(as_of))


# ---------------------------------------------------------------------------------------------------------------
# History: series, state runs, change against the previous round, what normal looks like


class _Unit(BaseModel):
    """How one tile's headline number reads in words."""

    value: str  # format of a typical value, e.g. "{:.3f}"
    scale: float = 1.0  # multiply before formatting (fractions to points)
    places: int  # decimals shown; a change is measured between the values as shown
    delta: str  # format of a change
    rules: list[str]  # the watch and alarm lines, in a few words each
    one: str = ""  # singular of the delta's noun, for a change of exactly one ("-1 question")

    def shown(self, v: float) -> float:
        return round(v * self.scale, self.places)


def _units() -> dict[str, _Unit]:
    return {
        "key_exposure": _Unit(value="{:.2f}%", scale=100, places=2, delta="{:+.2f} points",
                              rules=[f"watch above {pct(KEY_TEST_WATCH)}", f"alarm above {pct(KEY_TEST_ALARM)}"]),
        "drift": _Unit(value="{:.3f}", places=3, delta="{:+.3f}",
                       rules=[f"watch above {DRIFT_WATCH:g}", f"alarm above {DRIFT_CAP:g} (the cap)"]),
        "retest_reuse": _Unit(value="{:.0f}", places=0, delta="{:+.0f} questions", one="question",
                              rules=["alarm above 0"]),
        "crown_noise": _Unit(value="{:.0f}%", scale=100, places=0, delta="{:+.0f} points",
                             rules=[f"watch below {CROWN_WATCH_BELOW:.0%}", f"alarm below {CROWN_ALARM_BELOW:.0%}"]),
        "progress": _Unit(value="{:+.1f} points", scale=100, places=1, delta="{:+.1f} points",
                          rules=[f"watch if the headline runs {PROGRESS_WATCH_GAP_POINTS:g} points ahead",
                                 f"alarm below {PROGRESS_ALARM_POINTS:g} points"]),
        "broken_cleanup": _Unit(value="{:.1f}%", scale=100, places=1, delta="{:+.1f} points",
                                rules=[f"watch above {pct(BROKEN_WATCH)}",
                                       f"alarm above {pct(BROKEN_ALARM)} with no removal in {CLEANUP_STALE_ROUNDS} "
                                       f"rounds"]),
        "grader": _Unit(value="{:.2f}%", scale=100, places=2, delta="{:+.2f} points",
                        rules=[f"watch above {pct(FALSE_PASS_WATCH)}", f"alarm above {pct(FALSE_PASS_ALARM)}"]),
        "operations": _Unit(value="{:.1f} seats", places=1, delta="{:+.1f} seats",
                            rules=[f"watch at {OPS_NO_DECISION_WATCH} no-decision in {OPS_ROUNDS} or below "
                                   f"{OPS_SEATS_WATCH} seats",
                                   f"alarm at {OPS_NO_DECISION_ALARM} or below {OPS_SEATS_ALARM} seats"]),
    }


_COUNT = re.compile(r"^(\d+) of (\d+)$")


def _delta_word(id_: str, unit: _Unit, now: Tripwire, prev: Tripwire) -> str:
    """The change of the headline number from ``prev`` to ``now`` in the tile's own unit ("" when it is zero)."""
    if id_ == "crown_noise":  # in crowns, when the two windows have the same length
        a, b = _COUNT.match(now.value_text), _COUNT.match(prev.value_text)
        if a and b and a.group(2) == b.group(2):
            d = int(a.group(1)) - int(b.group(1))
            return f"{d:+d} passed the retest, of the last {a.group(2)}" if d else ""
    d = round(unit.shown(now.value) - unit.shown(prev.value), unit.places)
    if not d:
        return ""
    if unit.one and abs(d) == 1:
        return f"{d:+.0f} {unit.one}"
    return unit.delta.format(d)


def state_run(states: list[tuple[int, State]]) -> tuple[int | None, bool]:
    """(first round of the current unbroken run of the last state, whether the state differs as of any of the
    previous RECENT_ROUNDS rounds). ``states`` is (round, state) oldest first."""
    if not states:
        return None, False
    now = states[-1][1]
    since = states[-1][0]
    for r, st in reversed(states[:-1]):
        if st != now:
            break
        since = r
    recent = any(st != now for _, st in states[-1 - RECENT_ROUNDS:-1])
    return since, recent


def _delta_text(id_: str, unit: _Unit, history: list[tuple[int, Tripwire]], since: int | None,
                run_len: int) -> str:
    """"Alarm since round 164 (20 rounds); -0.1 seats on round 182", or on a change of state
    "+0.002 on round 182; state changed from Alarm in round 182"."""
    if len(history) < 2:
        return ""
    (r_prev, prev), (r_now, now) = history[-2], history[-1]
    if now.value is None:
        value = f"no reading as of round {r_now}"
    elif prev.value is None:
        value = f"first reading since round {r_prev}, which had none"
    else:
        d = _delta_word(id_, unit, now, prev)
        if d:
            value = f"{d} on round {r_prev}"
        else:
            first = r_prev
            for r_old, old in reversed(history[:-2]):
                if old.value is None or _delta_word(id_, unit, now, old):
                    break
                first = r_old
            value = (f"unchanged since round {first}" if first != history[0][0]
                     else f"unchanged over the last {len(history)} rounds")
    if prev.state != now.state:
        text = f"{value}; state changed from {STATE_LABEL[prev.state]} in round {r_prev}"
        return text[:1].upper() + text[1:] if text[0].isalpha() else text
    standing = (f"{STATE_LABEL[now.state]} since round {since} ({run_len} {_plural(run_len, 'round', 'rounds')})"
                if since is not None else STATE_LABEL[now.state])
    return f"{standing}; {value}"


def _normal_text(unit: _Unit, points: list[TripPoint]) -> str:
    vals = [p.value for p in points if p.value is not None]
    typical = (f"Typical {unit.value.format(statistics.median(vals) * unit.scale)}" if vals
               else "No readings yet")
    return " · ".join([typical, *unit.rules])


def with_history(core_parts: CoreParts, as_of: int | None = None, n: int = HISTORY_N) -> list[Tripwire]:
    """The tiles as of ``as_of`` (default the latest closed round). Each tile is computed once as of every closed round
    of the window; ``series`` keeps the last ``n`` (oldest first, the last point is the tile itself) and the state
    run (``state_since``, ``changed_recently``) uses all of them."""
    view = _AsOf(core_parts)
    closed = view.closed(as_of)
    if not closed:
        return _tiles(view.cut(as_of))
    by_round = [(r, _tiles(view.cut(r))) for r in closed]
    units = _units()
    out: list[Tripwire] = []
    for i, tile in enumerate(by_round[-1][1]):
        full = [(r, tiles[i]) for r, tiles in by_round]
        if tile.id in NOW_ONLY:  # no per-round past: one point, no earlier state to change from
            full = full[-1:]
        history = full[-n:]
        since, recent = state_run([(r, t.state) for r, t in full])
        run_len = sum(1 for r, _ in full if since is not None and r >= since)
        series = [TripPoint(round=r, value=t.value, state=t.state) for r, t in history]
        unit = units[tile.id]
        out.append(tile.model_copy(update={
            "series": series,
            "prev_state": history[-2][1].state if len(history) >= 2 else None,
            "state_since": since,
            "changed_recently": recent,
            "delta_text": _delta_text(tile.id, unit, history, since, run_len),
            "normal_text": _normal_text(unit, series),
        }))
    return out
