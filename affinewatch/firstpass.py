"""First-time solves: questions of a round's test that no model had passed in many earlier attempts, who passed them
now, whether that held, and what luck alone gives.

The record of a question before round N is every recorded attempt at it in the window's earlier rounds, by any model:
the defending model's samples, the retest model's (``parent_outcomes``) and every entry's outcome string (the
crowned entry's string is its entry string, counted once), at any draw position, easy-check questions included. P, F
and C are attempts (C failed: cut off at the length limit); E, ``-`` and a letter missing from a short string are not,
as for the defending model's own record (``metrics_batch.head_counts``). Every answer of an entry that could have
learnt the key is left out, its attempts as well as its passes (``keyreach.untrusted_entries``), as on keyreach's
counts: such an entry's pass neither ends a question's never-solved state nor counts as a first-time solve.

A scored question of round N is in the never-solved set when its record holds at least ``STRICT_MIN`` attempts (16)
and no pass; two looser readings ask for ``MIDDLE_MIN`` (4) and ``LOOSE_MIN`` (1). A first-time solve is a pass in
round N of a question in the set, counted for the defending model (either sample), the challenger (the winner, else the
best scored entry), every trusted entry, and any trusted model at all: those questions leave the set. Every count comes
with its "out of". A first-time solve held when the defending model passes the question at least once the next time
it answers it (the next later round of the window in which it gives the question an answer, P, F or C); it did not
hold when the defending model fails it then; it is undecided until then.

Luck: a question's chance of a pass per answer starts from the round's IRT prediction p, fixed before the round,
through a prior Beta(c m, c (1 - m)) with m = sigmoid(alpha + beta logit p); the record's t failed attempts make it
Beta(c m, c (1 - m) + t). The prior is fitted, for each round, on the defending model's answers to the never-solved
questions of the rounds before it only (``priors``); the window's first rounds, before there are enough of those
answers, take the first prior fitted. Per round this gives the defending model's expected first-time solves (either
sample) and the challenger's (one answer). Cumulative: every trusted answer a question receives while in the set has
the model's chance at that point, so the hazards summed over the rounds are the luck line for the questions that
leave the set, and a lucky first solve followed by a lucky pass of the defending model at its next answer gives the
luck line for those that held. The model is fair for the defending model's answers (fitted and checked on them);
every other answer is taken as a model exactly as good as the defending one, so a count above the line means other
models solve these questions more often than the defending model would by luck, and one below it that they do so less
often.

``history`` is one pass over the window and reads no files; ``window`` reads the round files once and caches it.
"""

from __future__ import annotations

import bisect
import math
import sys
from collections.abc import Collection, Iterable, Mapping, Sequence
from functools import lru_cache

import numpy as np
from pydantic import BaseModel, Field

from . import keyreach, metrics_batch, store
from .models import FirstPass, FirstPassBy, FirstPassSide, GainRounds, RoundIndex

STRICT_MIN = 16  # earlier attempts, all failed, that make a question never solved (the default reading)
MIDDLE_MIN = 4
LOOSE_MIN = 1
SIDES: dict[str, int] = {"min16": STRICT_MIN, "min4": MIDDLE_MIN, "any": LOOSE_MIN}  # FirstPass field -> attempts
ANSWER_LETTERS = keyreach.ANSWER_LETTERS  # P, F, C
ROLE_ORDER = keyreach.REACH_ORDER  # who is named as a question's first pass when several models pass in that round
MIN_ROWS = 40  # answers of the defending model to never-solved questions a prior is fitted on, at the least
GRID = (np.linspace(-4.0, 3.0, 15), np.linspace(0.0, 2.0, 9), np.linspace(-1.0, 5.0, 13))  # alpha, beta, log c
REFINE = 3  # local refinements of the grid's best point, each with half the step


class NeverQuestion(BaseModel):
    """A scored question of a round that had at least one earlier attempt and no pass, with this round's letters."""

    qid: str
    tried: int  # earlier attempts, every one failed
    defender: str = ""  # the defending model's letters this round, one per sample ("" for a missing one)
    retest: str = ""  # the retest model's
    entries: dict[int, str] = Field(default_factory=dict)  # uid -> letter, trusted entries with an outcome string


class RoundFirst(BaseModel):
    """One round of the window as the first-time solve counts need it."""

    round: int
    answered: bool = False  # some model has an outcome string: the questions of this test could be passed
    before: dict[str, tuple[int, int]] = Field(default_factory=dict)  # question -> (attempts, passes) before it
    never: list[NeverQuestion] = Field(default_factory=list)  # draw order; the loose set (the others are parts)
    left_out: list[int] = Field(default_factory=list)  # uids of this round's untrusted entries


class Record(BaseModel):
    """A question's record over the whole window."""

    tried: int = 0
    passed: int = 0
    first: FirstPassBy | None = None


class Window(BaseModel):
    """Every round of the window with a draw (oldest first), every question's record after its last round, and the
    rounds in which the defending model answered each question (round, answers, passes)."""

    rounds: list[RoundFirst] = Field(default_factory=list)
    records: dict[str, Record] = Field(default_factory=dict)
    defender_answers: dict[str, list[tuple[int, int, int]]] = Field(default_factory=dict)


class LuckPrior(BaseModel):
    """The chance of a pass per answer before a question's record: Beta(c m, c (1 - m)), m = sigmoid(alpha + beta
    logit p_irt)."""

    alpha: float
    beta: float
    c: float
    rows: int = 0  # answers it was fitted on


# ---------------------------------------------------------------------------------------------------------------
# One pass over the window (no files read)


def _letters(strings: Iterable[str], i: int) -> str:
    """The letter at position ``i`` of each string, "" where a string is too short."""
    return "".join(s[i] if i < len(s) else "" for s in strings)


def answers(letters: str) -> tuple[int, int]:
    """(attempts, passes) among ``letters``."""
    return sum(c in ANSWER_LETTERS for c in letters), letters.count("P")


def history(views: Iterable[keyreach.RoundView], untrusted: Collection[tuple[int, int]],
            untrusted_attempts: bool = False) -> Window:
    """The window's record, round by round. Every answer of an entry in ``untrusted`` ((round, uid) pairs) is left
    out; with ``untrusted_attempts`` its attempts count but its passes count as neither a pass nor a first pass (a
    second reading, kept to compare the two rules)."""
    rec: dict[str, list[int]] = {}  # question -> [attempts, passes]
    firsts: dict[str, FirstPassBy] = {}
    waiting: dict[str, FirstPassBy] = {}  # first solves whose next answer by the defending model is still to come
    out = Window()
    for v in views:
        d = v.draw
        n, ids = d.round, d.task_ids
        trusted: list[tuple[str, int | None, list[str]]] = [("model", None, list(d.head)),
                                                            ("retest_model", None, list(v.retest))]
        others: list[list[str]] = []
        left: list[int] = []
        for q in sorted(d.entry_samples):
            uid = d.entry_uid.get(q)
            if uid is None:
                continue
            if (n, uid) in untrusted:
                left.append(uid)
                if untrusted_attempts:
                    others.append(d.entry_samples[q])
                continue
            trusted.append(("crowned_entry" if uid == d.winner_uid else "entry", uid, d.entry_samples[q]))
        rf = RoundFirst(round=n, answered=any(s for _, _, ss in trusted for s in ss) or any(others),
                        before={t: (rec[t][0], rec[t][1]) for t in set(ids) if t in rec}, left_out=left)
        for i in d.gate_positions:
            a, p = rf.before.get(ids[i], (0, 0))
            if a >= LOOSE_MIN and p == 0:
                rf.never.append(NeverQuestion(
                    qid=ids[i], tried=a, defender=_letters(d.head, i), retest=_letters(v.retest, i),
                    entries={uid: x for _, uid, ss in trusted[2:] if (x := _letters(ss, i))}))
        out.rounds.append(rf)
        # The defending model's answers this round: they decide earlier first solves (held or not)
        mine: dict[str, list[int]] = {}
        for s in d.head:
            for i, c in enumerate(s[: len(ids)]):
                if c in ANSWER_LETTERS:
                    x = mine.setdefault(ids[i], [0, 0])
                    x[0] += 1
                    x[1] += c == "P"
        for t, (k, x) in mine.items():
            out.defender_answers.setdefault(t, []).append((n, k, x))
            if t in waiting:
                fp = waiting.pop(t)
                fp.held, fp.next_round = x > 0, n
        # This round's answers join the record. A question's first pass by a trusted model is noted when it had an
        # earlier attempt: a pass at a question's very first attempt never made it a never-solved question.
        passed_now: dict[str, tuple[int, int, str, int | None]] = {}  # question -> (role rank, uid rank, role, uid)
        for role, uid, ss in trusted:
            for s in ss:
                for i, c in enumerate(s[: len(ids)]):
                    if c not in ANSWER_LETTERS:
                        continue
                    r = rec.setdefault(ids[i], [0, 0])
                    r[0] += 1
                    if c == "P":
                        r[1] += 1
                        who = (ROLE_ORDER[role], uid if uid is not None else -1, role, uid)
                        if ids[i] not in passed_now or who[:2] < passed_now[ids[i]][:2]:
                            passed_now[ids[i]] = who
        for ss in others:  # untrusted attempts, when they count: attempts only
            for s in ss:
                for i, c in enumerate(s[: len(ids)]):
                    if c in ANSWER_LETTERS:
                        rec.setdefault(ids[i], [0, 0])[0] += 1
        for t, (_, _, role, uid) in passed_now.items():
            a, p = rf.before.get(t, (0, 0))
            if p == 0 and a >= LOOSE_MIN and t not in firsts:
                firsts[t] = waiting[t] = FirstPassBy(round=n, by=role, uid=uid, tried=a)
    out.records = {t: Record(tried=a, passed=p, first=firsts.get(t)) for t, (a, p) in rec.items()}
    return out


# ---------------------------------------------------------------------------------------------------------------
# The luck model (no files read)


def logit(p: float) -> float:
    p = min(max(p, 1e-6), 1.0 - 1e-6)
    return math.log(p / (1.0 - p))


def posterior(prior: LuckPrior, p_irt: float, tried: int) -> tuple[float, float]:
    """(a, b) of a question's Beta chance per answer after ``tried`` failed attempts."""
    m = 1.0 / (1.0 + math.exp(-(prior.alpha + prior.beta * logit(p_irt))))
    return prior.c * m, prior.c * (1.0 - m) + tried


def no_pass(a: float, b: float, k: int) -> float:
    """The chance that ``k`` answers all fail under Beta(a, b)."""
    out = 1.0
    for j in range(k):
        out *= (b + j) / (a + b + j)
    return out


def chance_any(a: float, b: float, k: int) -> float:
    """The chance of at least one pass in ``k`` answers under Beta(a, b) (1 answer: a / (a + b))."""
    return 1.0 - no_pass(a, b, k)


def chance_held(a: float, b: float, k_now: int, k_next: int) -> float:
    """The chance of at least one pass in ``k_now`` answers and then at least one in ``k_next``, the same chance
    per answer throughout, under Beta(a, b)."""
    return 1.0 - no_pass(a, b, k_now) - no_pass(a, b, k_next) + no_pass(a, b, k_now + k_next)


def _loglik(al: np.ndarray, be: np.ndarray, lc: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """Log likelihood of ``rows`` (logit p, t, k, x with k in 1..2) at each parameter point."""
    lp, t, k, x = (rows[:, j][None, :] for j in range(4))
    m = 1.0 / (1.0 + np.exp(-(al[:, None] + be[:, None] * lp)))
    c = np.exp(lc)[:, None]
    a, b = c * m, c * (1.0 - m) + t
    p1_0 = b / (a + b)
    p2_0 = b * (b + 1.0) / ((a + b) * (a + b + 1.0))
    p2_2 = a * (a + 1.0) / ((a + b) * (a + b + 1.0))
    lik = np.where(k == 1, np.where(x == 0, p1_0, 1.0 - p1_0),
                   np.where(x == 0, p2_0, np.where(x == 1, 1.0 - p2_0 - p2_2, p2_2)))
    return np.log(np.maximum(lik, 1e-300)).sum(axis=1)


def fit_prior(rows: Sequence[tuple[float, int, int, int]], start: LuckPrior | None = None) -> LuckPrior | None:
    """The maximum-likelihood prior on ``rows`` (logit p_irt, earlier failed attempts, answers now, passes now): the
    grid ``GRID`` (or ``start``'s point), then ``REFINE`` local grids each with half the step. None with fewer than
    ``MIN_ROWS`` rows."""
    if len(rows) < MIN_ROWS:
        return None
    data = np.array([r for r in rows if 1 <= r[2] <= 2], dtype=float)
    steps = [float(g[1] - g[0]) for g in GRID]
    if start is None:
        al, be, lc = (x.ravel() for x in np.meshgrid(*GRID, indexing="ij"))
        best = int(np.argmax(_loglik(al, be, lc, data)))
        point = [float(al[best]), float(be[best]), float(lc[best])]
    else:
        point = [start.alpha, start.beta, math.log(start.c)]
        steps = [s / 2 for s in steps]
    for _ in range(REFINE):
        axes = [np.array([p + s * j for j in (-2, -1, 0, 1, 2)]) for p, s in zip(point, steps)]
        axes[1] = np.maximum(axes[1], 0.0)
        al, be, lc = (x.ravel() for x in np.meshgrid(*axes, indexing="ij"))
        best = int(np.argmax(_loglik(al, be, lc, data)))
        point = [float(al[best]), float(be[best]), float(lc[best])]
        steps = [s / 2 for s in steps]
    return LuckPrior(alpha=point[0], beta=point[1], c=math.exp(point[2]), rows=len(data))


def priors(w: Window, p: Mapping[int, Mapping[str, float]]) -> dict[int, LuckPrior]:
    """round -> the prior fitted on the defending model's answers to the never-solved questions (loose set) of the
    rounds before it, warm-started from the previous round's. The window's first rounds, before MIN_ROWS such answers,
    take the first prior fitted (which their own answers helped to fit)."""
    rows: list[tuple[float, int, int, int]] = []
    out: dict[int, LuckPrior] = {}
    prior: LuckPrior | None = None
    early: list[int] = []
    for rf in w.rounds:
        if len(rows) >= MIN_ROWS:
            prior = fit_prior(rows, prior)
            out[rf.round] = prior
        else:
            early.append(rf.round)
        if not rf.answered:
            continue
        for q in rf.never:
            k, x = answers(q.defender)
            pq = p.get(rf.round, {}).get(q.qid)
            if k and pq is not None:
                rows.append((logit(pq), q.tried, k, x))
    first = next((out[rf.round] for rf in w.rounds if rf.round in out), None)
    if first is not None:
        out |= {n: first for n in early}
    return out


def chances(w: Window, p: Mapping[int, Mapping[str, float]],
            pri: Mapping[int, LuckPrior]) -> dict[int, dict[str, float]]:
    """round -> the chance of a pass per answer of each never-solved question (loose set) under that round's prior."""
    out: dict[int, dict[str, float]] = {}
    for rf in w.rounds:
        prior = pri.get(rf.round)
        if prior is None:
            continue
        got = {}
        for q in rf.never:
            if (pq := p.get(rf.round, {}).get(q.qid)) is not None:
                a, b = posterior(prior, pq, q.tried)
                got[q.qid] = a / (a + b)
        if got:
            out[rf.round] = got
    return out


# ---------------------------------------------------------------------------------------------------------------
# One round's counts and the lines over the window (no files read)


def trusted_answers(q: NeverQuestion) -> tuple[int, int]:
    """(answers, passes) of every trusted model on ``q`` this round."""
    k, x = answers(q.defender + q.retest + "".join(q.entries.values()))
    return k, x


def leaves(q: NeverQuestion) -> bool:
    """Some trusted model passed it this round."""
    return trusted_answers(q)[1] > 0


def side(rf: RoundFirst, qs: Sequence[NeverQuestion], uid: int | None, prior: LuckPrior | None,
         p: Mapping[str, float], records: Mapping[str, Record] | None = None, min_attempts: int = 0) -> FirstPassSide:
    """The counts of round ``rf`` on the never-solved questions ``qs``, for the default challenger ``uid``. The
    challenger is not counted (None) when there is none or it is an untrusted entry; the expectations are None without
    a prior or when a question of ``qs`` lacks its IRT prediction. ``records`` give the first solves' fate."""
    out = FirstPassSide(min_attempts=min_attempts, never=len(qs), left_out=list(rf.left_out))
    ed = vd = ec = vc = 0.0
    known = prior is not None and all(q.qid in p for q in qs)
    entries: dict[int, list[int]] = {}
    counted = uid is not None and uid not in rf.left_out
    if counted:
        out.challenger, out.challenger_attempts = 0, 0
    for q in qs:
        k, x = answers(q.defender)
        out.defender += x > 0
        out.defender_answers += x
        out.defender_attempts += k
        for u, letter in q.entries.items():
            ka, xa = answers(letter)
            if ka:
                e = entries.setdefault(u, [0, 0])
                e[0] += xa > 0
                e[1] += 1
        if leaves(q):
            out.any_model += 1
            fp = records[q.qid].first if records is not None and q.qid in records else None
            held = fp.held if fp is not None and fp.round == rf.round else None
            out.first_held += held is True
            out.first_once += held is not True
            out.first_unseen += held is None
        if counted and answers(q.entries.get(uid, ""))[0]:
            out.challenger_attempts += 1
            out.challenger += answers(q.entries[uid])[1] > 0
        if known:
            a, b = posterior(prior, p[q.qid], q.tried)
            if k:
                e = chance_any(a, b, k)
                ed, vd = ed + e, vd + e * (1.0 - e)
            if counted and answers(q.entries.get(uid, ""))[0]:
                e = a / (a + b)
                ec, vc = ec + e, vc + e * (1.0 - e)
    out.entries = {str(u): v for u, v in sorted(entries.items())}
    if known:
        out.expected_defender, out.expected_se_defender = ed, math.sqrt(vd)
        if counted:
            out.expected_challenger, out.expected_se_challenger = ec, math.sqrt(vc)
    return out


class _Line(BaseModel):
    """The running totals of one reading over the window, round by round."""

    never: set[str] = Field(default_factory=set)
    first: set[str] = Field(default_factory=set)
    known: bool = True  # every hazard so far had its prior and IRT prediction
    e: float = 0.0  # summed hazards of leaving the set
    v: float = 0.0
    held: int = 0  # held, decided by now
    eh: float = 0.0  # luck's held, decided by now
    vh: float = 0.0
    due: dict[int, list[float]] = Field(default_factory=dict)  # decision round -> [held, luck's held, its variance]


def _next_answer(w: Window, qid: str, after: int) -> tuple[int, int] | None:
    """(round, answers) of the defending model's next answer to ``qid`` after round ``after``."""
    seen = w.defender_answers.get(qid, [])
    i = bisect.bisect_right([r for r, _, _ in seen], after)
    return (seen[i][0], seen[i][1]) if i < len(seen) else None


def first_passes(w: Window, uids: Mapping[int, int | None], pri: Mapping[int, LuckPrior],
                 p: Mapping[int, Mapping[str, float]]) -> dict[int, FirstPass]:
    """round -> its first-time solves for each reading (``SIDES``), for every round whose test was answered (``uids``:
    round -> its default challenger). The cumulative counts run over every such round of the window, in order: a
    question enters ``cum_never`` the first time it is in a test in the never-solved state, and ``cum_first`` when it
    leaves it; ``cum_held`` and the held line count only what was decided by that round."""
    lines = {name: _Line() for name in SIDES}
    out: dict[int, FirstPass] = {}
    for rf in w.rounds:
        if not rf.answered:
            continue
        n, prior, pn = rf.round, pri.get(rf.round), p.get(rf.round, {})
        sides: dict[str, FirstPassSide] = {}
        for name, thr in SIDES.items():
            line = lines[name]
            qs = [q for q in rf.never if q.tried >= thr]
            s = side(rf, qs, uids.get(n), prior, pn, w.records, thr)
            line.never.update(q.qid for q in qs)
            for q in qs:
                k, x = trusted_answers(q)
                nxt = _next_answer(w, q.qid, n)
                if x > 0:
                    line.first.add(q.qid)
                    fp = w.records[q.qid].first
                    if fp is not None and fp.held is not None and fp.next_round is not None:
                        line.due.setdefault(fp.next_round, [0.0, 0.0, 0.0])[0] += fp.held
                if prior is None or q.qid not in pn:
                    line.known = False
                    continue
                a, b = posterior(prior, pn[q.qid], q.tried)
                h = chance_any(a, b, k)
                line.e, line.v = line.e + h, line.v + h * (1.0 - h)
                if nxt is not None:
                    e = chance_held(a, b, k, nxt[1])
                    due = line.due.setdefault(nxt[0], [0.0, 0.0, 0.0])
                    due[1] += e
                    due[2] += e * (1.0 - e)
            for r in sorted(x for x in line.due if x <= n):
                h, e, v = line.due.pop(r)
                line.held, line.eh, line.vh = line.held + int(h), line.eh + e, line.vh + v
            s.cum_first, s.cum_never, s.cum_held = len(line.first), len(line.never), line.held
            if line.known:
                s.cum_expected, s.cum_expected_se = line.e, math.sqrt(line.v)
                s.cum_expected_held, s.cum_expected_held_se = line.eh, math.sqrt(line.vh)
            sides[name] = s
        out[n] = FirstPass(**sides)
    return out


# ---------------------------------------------------------------------------------------------------------------
# Reading the window, once per process


@lru_cache(maxsize=1)
def _window(rounds: tuple[int, ...]) -> Window:
    views = keyreach.window_rounds()
    return history(views, keyreach.untrusted_entries(views))


def window() -> Window:
    """The window's record from the cached round files (read once per process while the window does not change)."""
    return _window(tuple(store.rounds()))


def before(n: int) -> dict[str, tuple[int, int]]:
    """Question -> (attempts, passes) by any model in the window's rounds before ``n``, for round ``n``'s test."""
    return next((rf.before for rf in window().rounds if rf.round == n), {})


def records() -> dict[str, Record]:
    """Question -> its record over the whole window, with its first pass and whether it held."""
    return window().records


def irt_chances(w: Window) -> dict[int, dict[str, float]]:
    """round -> the IRT prediction of each of its never-solved questions (the snapshot the round's draw names)."""
    out: dict[int, dict[str, float]] = {}
    for rf in w.rounds:
        if rf.never:
            irt = store.irt_for_round(rf.round)
            out[rf.round] = {q.qid: v for q in rf.never if (v := metrics_batch.predicted_pass(irt, q.qid)) is not None}
    return out


@lru_cache(maxsize=1)
def _luck(rounds: tuple[int, ...]) -> tuple[dict[int, dict[str, float]], dict[int, LuckPrior]]:
    w = window()
    p = irt_chances(w)
    return p, priors(w, p)


def p_first(n: int) -> dict[str, float]:
    """Question -> its chance of a pass per answer in round ``n``, for the round's never-solved questions (loose
    set): what the page needs to show luck for any challenger."""
    p, pri = _luck(tuple(store.rounds()))
    return chances(window(), {n: p.get(n, {})}, pri).get(n, {})


def with_first(gains: GainRounds, w: Window | None = None, p: Mapping[int, Mapping[str, float]] | None = None,
               pri: Mapping[int, LuckPrior] | None = None) -> GainRounds:
    """``gains`` with each round's first-time solves, for the round's own challenger (the window, the IRT predictions
    and the priors are read and fitted here unless given). Never fails: on an unexpected error it prints one line to
    stderr and returns ``gains`` unchanged."""
    try:
        if w is None and p is None and pri is None:
            w = window()
            p, pri = _luck(tuple(store.rounds()))
        else:
            w = window() if w is None else w
            p = irt_chances(w) if p is None else p
            pri = priors(w, p) if pri is None else pri
        got = first_passes(w, {g.round: g.uid for g in gains.rounds}, pri, p)
        return gains.model_copy(update={"rounds": [g.model_copy(update={"first": got.get(g.round)})
                                                   for g in gains.rounds]})
    except Exception as exc:  # noqa: BLE001 - a reading on the page must never stop the build
        print(f"firstpass: first-time solves not counted ({type(exc).__name__}: {exc})", file=sys.stderr)
        return gains


def from_index(idx: RoundIndex) -> keyreach.RoundView:
    """A round index back as a round's letters (the fixture's rounds; an index keeps no retest model)."""
    qs = sorted(idx.questions, key=lambda q: q.pos)
    head = ["".join(q.d[s] if s < len(q.d) else "-" for q in qs) for s in range(idx.samples)]
    winner = next((c.uid for c in idx.challengers if c.role == "winner"), None)
    d = store.Draw(
        round=idx.round, outcome="applied" if winner is not None else "null", task_ids=[q.qid for q in qs],
        weights=[q.w for q in qs], anchor_ids=[q.qid for q in qs if q.easy],
        gate_positions=[q.pos for q in qs if not q.easy], anchor_positions=[q.pos for q in qs if q.easy],
        head=head, winner_uid=winner, entries={c.queue_pos: c.letters for c in idx.challengers},
        entry_samples={c.queue_pos: [c.letters] for c in idx.challengers},
        entry_uid={c.queue_pos: c.uid for c in idx.challengers},
        entry_status={c.queue_pos: c.status for c in idx.challengers})
    return keyreach.RoundView(draw=d)


def clear_caches() -> None:
    _window.cache_clear()
    _luck.cache_clear()
