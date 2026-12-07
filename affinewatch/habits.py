"""Habits: how the models answer, round by round, from every answer's habit numbers (``habit_facts``).

Self-training mostly changes how a model answers before it changes whether it passes, and a habit is measured on every
answer (about 4,000 scored answers of the defending model per round), so it moves long before the pass rate does; a
habit that moves on questions a crowned file did not train on is evidence that training carries over.

Per round (``round_summary``, kept in ``derived/habits/r000NNN.json`` and made again only when its inputs change): the
defending model's value of each habit over its scored answers (easy-check questions and infra errors left out), with a
standard error that treats a question's two answers as one cluster, on every scored question and on the questions in
the pool of every round of the window (``metrics_round``'s like-for-like set, so a change of the pool's mix does not
pass for a change of habit); and for the winner and each entry whose answers were read, the paired difference from the
defending model question by question (the winner's own file's questions left out: only crowned files are public).

``dist/data/habits.json`` (``assemble``, at every build): the rounds, each entry's trust (``firstpass``'s rule,
``keyreach.untrusted_entries``) and the effect of a merged crown (``pooled``): the mean over merged crowns of the
winner's paired difference in its crowning round, with a 95% range from Student's t on crowns - 1. A crown is the entry
that scored highest on that round's test, so a habit tied to passing leans its way there. There is no retest version:
the archives keep no text of the retest's other model (``parent_outcomes`` are letters only).

``habits --backfill N`` (on the server): every round from N whose archives are listed, streamed again, writing only the
habit facts (``habit_facts``), each kind once, after the same checks as the stream pass; resumable.
"""

from __future__ import annotations

import hashlib
import math
import os
import time
from collections.abc import Callable, Container, Iterable, Sequence
from pathlib import Path
from typing import Literal

import numpy as np
import orjson
from pydantic import BaseModel, Field

from . import config, entry_view, estimator, guess, habit_facts, keyreach, metrics_round, rollouts, roundview, store

SUMMARY_DIR = config.DERIVED / "habits"
BOOTSTRAP = 200  # resamples of questions for the standard error of a median
LOOPS_AT = 0.5  # an answer loops when at least this share of the 8-word runs of its last fifth repeat earlier ones
SUMMARY_VERSION = 3  # of the rules below: a round summary made by another version is made again
TEXT_ROUNDS = 3  # rounds of kept full texts the derive step measures per run, newest first (about 30 s each)

Kind = Literal["rate", "share", "count", "tokens"]


class Habit(BaseModel):
    """One habit as the page lists it."""

    id: str
    name: str
    kind: Kind
    unit: str
    lower_is_better: bool | None = None


HABITS: tuple[Habit, ...] = (
    Habit(id="cut_off", name="Cut off", kind="rate", unit="share of answers that hit the length limit",
          lower_is_better=True),
    Habit(id="looping", name="Looping", kind="rate", unit="share of answers whose last fifth mostly repeats itself",
          lower_is_better=True),
    Habit(id="overthinking", name="Overthinking", kind="share",
          unit="share of the answer after its final answer first appears (characters)", lower_is_better=True),
    Habit(id="flip_flops", name="Flip-flops", kind="count", unit="other answers stated besides the final one",
          lower_is_better=True),
    Habit(id="no_final", name="No final answer", kind="rate", unit="share of answers that stop with no final answer",
          lower_is_better=True),
    Habit(id="guessing", name="Guessing", kind="rate", unit="share of answers that guess their final answer",
          lower_is_better=True),
    Habit(id="checking", name="Checking", kind="count", unit="self-checks per answer", lower_is_better=None),
    Habit(id="consistency", name="Consistency", kind="rate",
          unit="share of questions whose two answers give the same final answer", lower_is_better=False),
    Habit(id="length", name="Length", kind="tokens", unit="output tokens", lower_is_better=None),
)
# measured per answer; consistency is per question
PER_ANSWER = ("cut_off", "looping", "overthinking", "flip_flops", "no_final", "guessing", "checking", "length")

# ---------------------------------------------------------------------------------------------------------------
# A round's summary


class Value(BaseModel):
    v: float | None = None
    se: float | None = None  # the answers of a question one cluster
    n: int = 0  # answers (consistency: questions)
    k: int | None = None  # a rate: how many of them have the habit
    # 95% range: v +- 1.96 se, and for a rate at least the Wilson interval on k of n, so a rate seen a few times or
    # never still has a range (the page's other rare rates use the same interval)
    lo: float | None = None
    hi: float | None = None


class Median(BaseModel):
    median: float | None = None
    n: int = 0


class Diff(BaseModel):
    d: float | None = None
    se: float | None = None  # over questions
    n: int = 0  # questions compared
    # 95% range: d +- 1.96 se, and for a rate at least Newcombe's interval on the two counts below
    lo: float | None = None
    hi: float | None = None
    k: int | None = None  # a rate: the entry's answers with the habit on those questions
    k_defender: int | None = None  # the defending model's answers with it on the same questions
    n_defender: int | None = None  # and its answers there


class Defender(BaseModel):
    answers: int = 0  # scored answers (P, F or C) of the defending model
    questions: int = 0  # scored questions it answered
    values: dict[str, Value] = Field(default_factory=dict)
    # the same on the questions in the pool of every round of the window (metrics_round's like-for-like set), so a
    # change of the pool's mix does not pass for a change of habit
    questions_same: int = 0
    values_same: dict[str, Value] = Field(default_factory=dict)
    tokens_passed: Median = Field(default_factory=Median)
    tokens_failed: Median = Field(default_factory=Median)


class EntryHabits(BaseModel):
    uid: int
    role: Literal["winner", "entry"]
    file_known: bool  # its training file is public (a crowned entry): its questions are left out
    trusted: bool = True  # False: drift over the cap, or a crowned file over the alarm line (firstpass's rule)
    questions: int = 0  # scored questions compared
    diffs: dict[str, Diff] = Field(default_factory=dict)  # entry minus the defending model


class RoundHabits(BaseModel):
    round: int
    merged: bool = False  # the defending model of this round is not the previous round's
    defender: Defender = Field(default_factory=Defender)
    entries: list[EntryHabits] = Field(default_factory=list)


class Pooled(BaseModel):
    d: float | None = None
    lo: float | None = None
    hi: float | None = None
    crowns: int = 0


class Habits(BaseModel):
    """``dist/data/habits.json``."""

    generated_at: int
    habits: list[Habit]
    rounds: list[RoundHabits] = Field(default_factory=list)
    pooled: dict[str, Pooled] = Field(default_factory=dict)  # a merged crown's winner on questions outside its file
    first_round: int | None = None
    last_round: int | None = None
    # guessing: False while the phrases alone decide (judge_guess.json absent or not validated); True once the judges'
    # validated verdicts can overrule a phrase
    guess_judged: bool = False


class RoundCache(BaseModel):
    """``derived/habits/r000NNN.json``: a round's summary and the inputs it was made from."""

    inputs: list[list[str | int]] = Field(default_factory=list)
    habits: RoundHabits


RATES = frozenset(h.id for h in HABITS if h.kind == "rate")
Z = estimator.Z95


def normal_range(v: float | None, se: float | None) -> tuple[float | None, float | None]:
    return (v - Z * se, v + Z * se) if v is not None and se is not None else (None, None)


def rate_range(k: int, n: int, v: float | None, se: float | None) -> tuple[float | None, float | None]:
    """The Wilson interval on k of n, widened to v +- 1.96 se where that is wider (answers in clusters), within 0
    and 1."""
    w = estimator.wilson(k, n)
    lo, hi = normal_range(v, se)
    if w.lo is None or w.hi is None:
        return lo, hi
    lo = min(w.lo, lo) if lo is not None else w.lo
    hi = max(w.hi, hi) if hi is not None else w.hi
    return max(0.0, lo), min(1.0, hi)


def newcombe(k1: int, n1: int, k2: int, n2: int) -> tuple[float, float, float] | None:
    """The difference of two rates, k1/n1 - k2/n2, with Newcombe's 95% interval from their Wilson intervals
    (method 10); None when either count has no answers."""
    a, b = estimator.wilson(k1, n1), estimator.wilson(k2, n2)
    if a.lo is None or b.lo is None or a.hi is None or b.hi is None:
        return None
    d = a.value - b.value
    return d, d - math.hypot(a.value - a.lo, b.hi - b.value), d + math.hypot(a.hi - a.value, b.value - b.lo)


def widened(d: float | None, lo: float | None, hi: float | None,
            counts: tuple[int, int, int, int] | None) -> tuple[float | None, float | None]:
    """A difference's range ``lo``, ``hi`` around ``d``, widened to Newcombe's on ``counts`` (k1, n1, k2, n2) where
    that is wider: the count-based interval keeps a rare rate's difference from a narrow range."""
    nc = newcombe(*counts) if counts is not None else None
    if nc is None or d is None:
        return lo, hi
    dn, nlo, nhi = nc
    return (min(lo, d - (dn - nlo)) if lo is not None else d - (dn - nlo),
            max(hi, d + (nhi - dn)) if hi is not None else d + (nhi - dn))


def value_of(f: habit_facts.HabitFact, habit: str) -> float | None:
    """One answer's value of a habit; guessing as ``affinewatch.guess`` flags an answer guess: a candidate phrase
    counts unless a validated verdict of the judges says no (``guess.verdicts``, empty until validated)."""
    match habit:
        case "guessing":
            return 1.0 if f.guess and guess.flags(guess.GuessMarks(strict=f.guess), guess.verdicts())[0] else 0.0
        case "cut_off":
            return 1.0 if f.capped else 0.0
        case "looping":  # a share under a half is a restated formula or list (read on real answers), not a loop
            return 1.0 if f.looping >= LOOPS_AT else 0.0
        case "overthinking":
            return f.overthinking
        case "flip_flops":
            return float(f.flip_flops) if f.flip_flops is not None else None
        case "no_final":
            return 1.0 if f.no_final else 0.0
        case "checking":
            return float(f.checking)
        case "length":
            return float(f.tokens)
    return None


def clustered_mean(groups: Sequence[Sequence[float]]) -> Value:
    """The mean of every value with its standard error, the values of a group (a question's answers) one cluster."""
    groups = [g for g in groups if g]
    n = sum(len(g) for g in groups)
    if not n:
        return Value()
    m = math.fsum(x for g in groups for x in g) / n
    k = len(groups)
    if k < 2:
        return Value(v=m, n=n)
    s = math.fsum(math.fsum(x - m for x in g) ** 2 for g in groups)
    return Value(v=m, se=math.sqrt(k / (k - 1) * s) / n, n=n)


def clustered_median(groups: Sequence[Sequence[float]], seed: int) -> Value:
    """The median of every value, its standard error from resampling the groups (``BOOTSTRAP`` times)."""
    groups = [g for g in groups if g]
    n = sum(len(g) for g in groups)
    if not n:
        return Value()
    flat = np.array([x for g in groups for x in g], dtype=float)
    if len(groups) < 2:
        return Value(v=float(np.median(flat)), n=n)
    width = max(len(g) for g in groups)
    table = np.full((len(groups), width), np.nan)
    for i, g in enumerate(groups):
        table[i, : len(g)] = g
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, len(groups), size=(BOOTSTRAP, len(groups)))
    medians = np.nanmedian(table[picks].reshape(BOOTSTRAP, -1), axis=1)
    return Value(v=float(np.median(flat)), se=float(np.std(medians, ddof=1)), n=n)


def paired(xs: Sequence[float]) -> Diff:
    """The mean of per-question differences with its standard error over questions."""
    if not xs:
        return Diff()
    d = math.fsum(xs) / len(xs)
    if len(xs) < 2:
        return Diff(d=d, n=len(xs))
    var = math.fsum((x - d) ** 2 for x in xs) / (len(xs) - 1)
    return Diff(d=d, se=math.sqrt(var / len(xs)), n=len(xs))


def _median(xs: Sequence[float]) -> Median:
    return Median(median=float(np.median(xs)), n=len(xs)) if xs else Median()


def defender_values(n: int, by_pos: dict[int, list[habit_facts.HabitFact]]) -> dict[str, Value]:
    """Each habit of the defending model over the answers of ``by_pos`` (position -> its answers): the rate, mean
    share or mean count with the answers of a question one cluster, the median of the tokens, and consistency over
    the questions with two answers."""
    out: dict[str, Value] = {}
    for h in PER_ANSWER:
        groups = [[v for f in fs if (v := value_of(f, h)) is not None] for fs in by_pos.values()]
        out[h] = clustered_median(groups, seed=n) if h == "length" else clustered_mean(groups)
        if h in RATES:
            out[h].k = round(math.fsum(x for g in groups for x in g))
    pairs = [fs for fs in by_pos.values() if len(fs) == 2]
    same = [1.0 if fs[0].final is not None and fs[0].final == fs[1].final else 0.0 for fs in pairs]
    out["consistency"] = (Value(v=math.fsum(same) / len(same), se=paired(same).se, n=len(same), k=round(sum(same)))
                          if same else Value())
    for h, v in out.items():
        v.lo, v.hi = rate_range(v.k, v.n, v.v, v.se) if h in RATES and v.k is not None else normal_range(v.v, v.se)
    return out


def summarise(n: int, head: Sequence[habit_facts.HabitFact],
              others: Sequence[tuple[str, int, bool, Sequence[habit_facts.HabitFact]]],
              scored: set[int], file_questions: Callable[[int], frozenset[str]] | None = None,
              same: Container[str] | None = None) -> RoundHabits:
    """Round ``n``'s summary: the defending model's answers on the scored positions ``scored`` (and on those whose
    question is in ``same``, the like-for-like set), and each other answer set (role, uid, file known, facts) against
    it, question by question, outside the file when it is known."""
    by_pos: dict[int, list[habit_facts.HabitFact]] = {}
    for f in head:
        if f.pos in scored and f.outcome in habit_facts.ANSWERS:
            by_pos.setdefault(f.pos, []).append(f)
    answers = [f for fs in by_pos.values() for f in fs]
    out = RoundHabits(round=n, defender=Defender(answers=len(answers), questions=len(by_pos)))
    out.defender.values = defender_values(n, by_pos)
    if same is not None:
        on_same = {pos: fs for pos, fs in by_pos.items() if fs[0].qid in same}
        out.defender.questions_same = len(on_same)
        out.defender.values_same = defender_values(n, on_same)
    out.defender.tokens_passed = _median([float(f.tokens) for f in answers if f.outcome == "P"])
    out.defender.tokens_failed = _median([float(f.tokens) for f in answers if f.outcome != "P"])
    for role, uid, file_known, facts in others:
        leave_out = file_questions(n) if file_known and file_questions is not None else frozenset()
        mine = {f.pos: f for f in facts
                if f.pos in by_pos and f.outcome in habit_facts.ANSWERS and f.qid not in leave_out}
        e = EntryHabits(uid=uid, role="winner" if role == "winner" else "entry", file_known=file_known,
                        questions=len(mine))
        for h in PER_ANSWER:
            xs = []
            k_e = k_d = n_d = 0
            for pos, f in mine.items():
                mv = [v for g in by_pos[pos] if (v := value_of(g, h)) is not None]
                v = value_of(f, h)
                if mv and v is not None:
                    xs.append(v - math.fsum(mv) / len(mv))
                    k_e, k_d, n_d = k_e + round(v), k_d + round(math.fsum(mv)), n_d + len(mv)
            dh = paired(xs)
            dh.lo, dh.hi = normal_range(dh.d, dh.se)
            if h in RATES:
                dh.k, dh.k_defender, dh.n_defender = k_e, k_d, n_d
                dh.lo, dh.hi = widened(dh.d, dh.lo, dh.hi, (k_e, dh.n, k_d, n_d))
            e.diffs[h] = dh
        out.entries.append(e)
    return out


def _stat(p: Path) -> list[str | int]:
    """A file's place in a summary's inputs: its path, size and modification time (-1 when it is missing)."""
    name = str(p.relative_to(config.HOME)) if p.is_relative_to(config.HOME) else str(p)
    try:
        st = p.stat()
    except FileNotFoundError:
        return [name, -1, -1]
    return [name, st.st_size, st.st_mtime_ns]


def summary_path(n: int) -> Path:
    return SUMMARY_DIR / f"{config.round_id(n)}.json"


def set_key(ids: Iterable[str] | None) -> str:
    """A short fingerprint of a question set (the like-for-like set changes with the pool)."""
    if ids is None:
        return "-"
    return hashlib.blake2b("\n".join(sorted(ids)).encode(), digest_size=8).hexdigest()


def round_summary(n: int, force: bool = False, same: frozenset[str] | None = None,
                  same_key: str | None = None) -> RoundHabits | None:
    """Round ``n``'s summary, made again only when its facts files, its round file or the like-for-like set
    ``same`` changed; None without the defending model's facts."""
    head = habit_facts.facts_path(n, "head")
    if not head.exists():
        return None
    files = sorted(habit_facts.round_dir(n).glob("*.jsonl.zst"))
    inputs = [_stat(p) for p in files] + [_stat(store.cache_path(config.round_rel(n))),
                                          ["same", same_key if same_key is not None else set_key(same)],
                                          ["version", SUMMARY_VERSION], ["guess", guess.verdicts_key()]]
    p = summary_path(n)
    if p.exists() and not force:
        cached = RoundCache.model_validate_json(p.read_bytes())
        if cached.inputs == inputs:
            return cached.habits
    d = store.draw(n)
    scored = set(d.gate_positions)
    winner = d.winner_uid
    others: list[tuple[str, int, bool, list[habit_facts.HabitFact]]] = []
    for f in files:
        kind = f.name[: -len(".jsonl.zst")]
        if kind == "winner" and winner is not None:
            others.append(("winner", winner, True, habit_facts.read_facts(f)))
        elif kind.startswith("entry-u"):
            uid = int(kind[len("entry-u"):])
            if uid != winner:  # the winner's answers are its own set
                others.append(("entry", uid, False, habit_facts.read_facts(f)))
    rh = summarise(n, habit_facts.read_facts(head), others, scored, lambda r: roundview.trained_by(r), same)
    SUMMARY_DIR.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f".{p.name}.{os.getpid()}.tmp")
    tmp.write_bytes(RoundCache(inputs=inputs, habits=rh).model_dump_json().encode())
    os.replace(tmp, p)
    return rh


# ---------------------------------------------------------------------------------------------------------------
# The published file

T975 = (12.7062, 4.3027, 3.1824, 2.7764, 2.5706, 2.4469, 2.3646, 2.3060, 2.2622, 2.2281, 2.2010, 2.1788, 2.1604,
        2.1448, 2.1314, 2.1199, 2.1098, 2.1009, 2.0930, 2.0860, 2.0796, 2.0739, 2.0687, 2.0639, 2.0595, 2.0555,
        2.0518, 2.0484, 2.0452, 2.0423)  # Student's t, 97.5th percentile, 1 to 30 degrees of freedom


def t975(df: int) -> float:
    """Student's t 97.5th percentile (the table to 30 degrees of freedom, a Cornish-Fisher expansion beyond)."""
    if df < 1:
        raise ValueError("degrees of freedom must be at least 1")
    if df <= len(T975):
        return T975[df - 1]
    z = 1.959963984540054
    return (z + (z ** 3 + z) / (4 * df) + (5 * z ** 5 + 16 * z ** 3 + 3 * z) / (96 * df ** 2)
            + (3 * z ** 7 + 19 * z ** 5 + 17 * z ** 3 - 15 * z) / (384 * df ** 3))


def pooled_range(ds: Sequence[float]) -> Pooled:
    """The mean of the crowns' differences with a 95% range clustered by crown (Student's t on crowns - 1)."""
    if not ds:
        return Pooled()
    m = math.fsum(ds) / len(ds)
    if len(ds) < 2:
        return Pooled(d=m, crowns=1)
    sd = math.sqrt(math.fsum((x - m) ** 2 for x in ds) / (len(ds) - 1))
    h = t975(len(ds) - 1) * sd / math.sqrt(len(ds))
    return Pooled(d=m, lo=m - h, hi=m + h, crowns=len(ds))


def merged_rounds(rounds: Iterable[int]) -> set[int]:
    """The rounds whose defending model is not the previous round's (``head_version_id`` changed)."""
    out = set()
    every = store.all_rounds()
    for n in rounds:
        prev = [r for r in every if r < n]
        if not prev:
            continue
        a, b = store.round(n).get("head_version_id"), store.round(max(prev)).get("head_version_id")
        if a and b and a != b:
            out.add(n)
    return out


def merged_crowns() -> set[int]:
    """Crowns folded into the defending model of some round, less those reverted by hand."""
    folded = {c for lin in roundview.lineages().values() for c in lin.crowns}
    return folded - metrics_round.smuggled_rounds()


def publish(summaries: Sequence[RoundHabits], untrusted: Container[tuple[int, int]], merged: Container[int],
            crowns: Container[int], generated_at: int) -> Habits:
    """The published file from round summaries: each entry's trust ((round, uid) in ``untrusted``: left out of the
    pooled figure), each round's ``merged`` flag, and the pooled effect of a merged crown (a round in ``crowns``):
    its trusted winner's paired difference in its crowning round, averaged over crowns."""
    pooled: dict[str, list[float]] = {h: [] for h in PER_ANSWER}
    counts: dict[str, list[int]] = {h: [0, 0, 0, 0] for h in RATES}  # the crowns' counts summed: k1, n1, k2, n2
    rounds = sorted(summaries, key=lambda s: s.round)
    for s in rounds:
        s.merged = s.round in merged
        for e in s.entries:
            e.trusted = (s.round, e.uid) not in untrusted
            if e.role == "winner" and e.trusted and s.round in crowns:
                for h in PER_ANSWER:
                    if (d := e.diffs.get(h)) is not None and d.d is not None:
                        pooled[h].append(d.d)
                        if h in counts and d.k is not None:
                            c = counts[h]
                            c[0], c[1], c[2], c[3] = c[0] + d.k, c[1] + d.n, c[2] + (d.k_defender or 0), c[3] + (
                                d.n_defender or 0)
    out: dict[str, Pooled] = {}
    for h, ds in pooled.items():
        p = pooled_range(ds)
        if h in counts and p.d is not None:  # a rate: at least Newcombe's interval on the crowns' summed counts
            p.lo, p.hi = widened(p.d, p.lo, p.hi, (counts[h][0], counts[h][1], counts[h][2], counts[h][3]))
        out[h] = p
    return Habits(generated_at=generated_at, habits=list(HABITS), rounds=rounds, pooled=out,
                  guess_judged=bool(guess.verdicts()),
                  first_round=rounds[0].round if rounds else None, last_round=rounds[-1].round if rounds else None)


def assemble(rounds: Iterable[int] | None = None, force: bool = False) -> Habits:
    """``dist/data/habits.json`` from the rounds' summaries (made where missing or stale), with trust as
    ``firstpass`` reads it (``keyreach.untrusted_entries``), the rounds whose defending model changed, and the
    crowns merged into a defending model and not reverted by hand."""
    rounds = sorted(habit_facts.facts_rounds() if rounds is None else rounds)
    start = config.window_start()
    same, _ = metrics_round.Window().core  # the questions in the pool of every round of the window
    key = set_key(same)
    summaries = [s for n in rounds if n >= start and (s := round_summary(n, force, same, key)) is not None]
    return publish(summaries, keyreach.untrusted_entries(), merged_rounds(s.round for s in summaries),
                   merged_crowns(), int(time.time()))


def dump(h: Habits) -> bytes:
    return orjson.dumps(h.model_dump(mode="json"))




# ---------------------------------------------------------------------------------------------------------------
# The derive step and the server's backfill


def unmeasured(n: int) -> bool:
    """Whether round ``n`` keeps full texts of a kind with no current habit facts."""
    return any(not habit_facts.facts_current(habit_facts.facts_path(n, k)) for k in habit_facts.kept_kinds(n))


def derive(force: bool = False, limit: int | None = TEXT_ROUNDS) -> str:
    """The derive step: the kept full texts of up to ``limit`` rounds with no current habit facts are measured, newest
    first (no network; None: every such round), then each round's summary is made where its inputs changed."""
    t0 = time.monotonic()
    start = config.window_start()
    todo = [n for n in sorted(habit_facts.iter_kept_rounds(), reverse=True) if n >= start and (force or unmeasured(n))]
    measured = [n for n in (todo if limit is None else todo[:limit]) if habit_facts.from_texts(n, force)]
    left = len(todo) - len(measured)
    same, _ = metrics_round.Window().core
    key = set_key(same)
    rounds = [n for n in habit_facts.facts_rounds() if n >= start and round_summary(n, force, same, key) is not None]
    return (f"habits: {len(measured)} rounds measured from their kept texts"
            + (f" ({left} left for the next runs)" if left > 0 else "")
            + f", {len(rounds)} rounds summarised, {time.monotonic() - t0:.1f} s")


class BackfillRound(BaseModel):
    round: int
    written: list[str] = Field(default_factory=list)  # kinds measured now
    skipped: list[str] = Field(default_factory=list)  # kinds already measured by this version
    failed: dict[str, str] = Field(default_factory=dict)  # kind -> why nothing was written for it
    seconds: float = 0.0
    mb: float = 0.0


def wanted(n: int, files: Sequence[dict]) -> dict[str, tuple[dict, int | None]]:
    """kind -> (its archive's listing, the entry's uid) for round ``n``: the defending model, the winner, and each
    entry whose transcripts the pipeline reads (a flagged or best entry: its shard exists)."""
    out: dict[str, tuple[dict, int | None]] = {}
    for f in files:
        role = f.get("role")
        if role in ("head", "winner"):
            out[role] = (f, None)
        elif role == "entry" and f.get("uid") is not None and entry_view.shard_path(n, int(f["uid"])).exists():
            uid = int(f["uid"])
            out[habit_facts.kind_of("entry", uid)] = (f, uid)
    return out


def stream_kind(n: int, kind: str, f: dict, uid: int | None) -> tuple[str | None, float]:
    """Stream one archive into its habit facts; (why nothing was written, MB read). Checked as the stream pass checks
    it: the row count index.json lists and the sha256."""
    sink = habit_facts.HabitSink(n, kind, uid)
    st: dict = {}
    for row in rollouts.stream_rows(f["key"], f.get("sha256"), st):
        sink.add(row)
    mb = st.get("bytes", 0) / 1e6
    if f.get("rows") and st.get("rows", 0) != f["rows"]:
        return f"{st.get('rows', 0)} rows, index.json lists {f['rows']}", mb
    if st.get("sha_ok") is False:
        return "sha256 differs from index.json", mb
    sink.finish()
    return None, mb


def backfill(start: int, force: bool = False, index: dict | None = None) -> list[BackfillRound]:
    """Every round from ``start`` with archives listed in index.json, oldest first: the kinds ``wanted`` that have no
    current habit facts are streamed again and measured; nothing else is written (facts, shards and full texts stay
    as they are). A kind whose stream fails or does not check out writes nothing and is tried again by the next run.
    Prints each round's cost."""
    index = rollouts.rollout_index() if index is None else index
    out: list[BackfillRound] = []
    for n, entry in sorted(rollouts.gate_entries(index).items()):
        if n < start:
            continue
        rep = BackfillRound(round=n)
        t0 = time.monotonic()
        for kind, (f, uid) in wanted(n, entry.get("files") or []).items():
            if not force and habit_facts.facts_current(habit_facts.facts_path(n, kind)):
                rep.skipped.append(kind)
                continue
            try:
                why, mb = stream_kind(n, kind, f, uid)
            except (OSError, ValueError) as exc:  # the network or a broken file: tried again by the next run
                why, mb = f"{type(exc).__name__}: {exc}", 0.0
            rep.mb += mb
            if why is None:
                rep.written.append(kind)
            else:
                rep.failed[kind] = why
        rep.seconds = time.monotonic() - t0
        out.append(rep)
        if rep.written or rep.failed:
            print(f"r{n}: habits of {', '.join(rep.written) or 'nothing'} in {rep.seconds:.1f} s, {rep.mb:.0f} MB read"
                  + (f"; already measured: {', '.join(rep.skipped)}" if rep.skipped else "")
                  + (f"; FAILED: {'; '.join(f'{k} ({v})' for k, v in rep.failed.items())}" if rep.failed else ""),
                  flush=True)
    done = [r for r in out if r.written]
    if done:
        print(f"backfill: {len(done)} rounds measured, {sum(r.seconds for r in done):.0f} s, "
              f"{sum(r.mb for r in done):.0f} MB read; {sum(1 for r in out if r.failed)} rounds with a failure",
              flush=True)
    return out
