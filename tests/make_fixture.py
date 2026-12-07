"""Build a realistic fixture of the site's data contract, and copy site/ into dist_fixture/ (never into dist/).

Run:  python3 tests/make_fixture.py [--out DIR] [--now]

Writes dist_fixture/data/core.json (a ``models.Core``), the example shards dist_fixture/data/ex/r000NNN.json
(``models.Shard``) and the question cards dist_fixture/data/q/ (``models.QuestionFile``), then copies site/ to
dist_fixture/. Everything is built through ``affinewatch.models`` and ``affinewatch.judge.schema``, so pydantic enforces
the contract. Round facts (outcome, seats, wall time, pass rate of the current model, entries, retests) come from
seed/new when present; the rest (like-for-like rate, pool, batches, audit, the judges' results) is synthetic but follows
the facts in docs/METRICS.md. The real pipeline replaces this file's output with the same shape.

Every draw is seeded and the fixture's clock is fixed at 3 h after the latest round closed, so two runs write the same
bytes. ``--now`` puts the clock at the current time instead (a build that looks fresh in a browser; the output then
changes from run to run). ``--out`` writes to another directory (the tests build into temporary ones); dist/ is refused.

``Core.judge`` has every part filled, so each state of the pages occurs at least once: rulings on two thirds of the
questions to check (wrong keys, unclear questions, disputes, keys that stand) and one routed from a failure reading;
the rolling audit and its days; the form check of every round with answer facts; reviews of the latest crowned files
and both flagged entries, one of them smuggling with its quotes; plain pull-request labels; topic tags, with the topic
mix and pass rate of every round; the failure causes; the spend. Every question to check carries key reach, counted by
``keyreach.enrich_from`` from made-up answers in the rounds that drew it. Where the pipeline has a function for a text
or a rule, the fixture calls it: event texts (``affinewatch.events``), code-marker labels
(``timeline.label_code_markers``), final verdicts (``judge.engine.decide``), the cause of a key check
(``judge.failures.key_check_cause``), the glossary (``build.GLOSSARY``).
"""

from __future__ import annotations

import argparse
import datetime as dt
import gzip
import json
import math
import random
import re
import shutil
import statistics
import sys
import time
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from affinewatch import config, firstpass, fulltext, headtohead, keyreach, metrics_batch, roundview, store, timeline, tripwires  # noqa: E402
from affinewatch import habit_facts, habits  # noqa: E402
from affinewatch import events as events_mod  # noqa: E402
from affinewatch.build import (  # noqa: E402
    COST_ROUNDS,
    GLOSSARY,
    band_gains,
    file_bands,
    judge_rulings,
    limits_of,
    removal_days,
    withdrawn_words,
)
from affinewatch.metrics_batch import with_updates  # noqa: E402
from affinewatch.judge import prompts  # noqa: E402
from affinewatch.judge.engine import decide, key_ruling  # noqa: E402
from affinewatch.judge.failures import (  # noqa: E402
    MAX_PASS_RATE,
    MIN_ATTEMPTS,
    SAMPLE_TARGET,
    QStats,
    SamplePlan,
    extrapolate,
    key_check_cause,
    mechanical,
)
from affinewatch.judge.failures import in_use as in_use_estimate  # noqa: E402
from affinewatch.judge.items import (  # noqa: E402
    AUDIT_PER_DAY,
    ENTRY_ANSWERS,
    FILE_CONTEXT_ROWS,
    FILE_ROWS,
    allocate,
    row_kind,
)
from affinewatch.judge.run import AUDIT_WINDOW_DAYS, form_overall  # noqa: E402
from affinewatch.judge.schema import (  # noqa: E402
    BROKEN_AUDIT,
    TOPIC_LABEL,
    TOPICS,
    AuditDay,
    AuditGroupRate,
    FailureGroup,
    FailureRow,
    FailureStratum,
    FailureSummary,
    FileReview,
    FormRound,
    FormRuling,
    Interval,
    JudgeSummary,
    Opinion,
    QuestionVerdict,
    Quote,
    RollingAudit,
    Spend,
    SpendRun,
    TopicPass,
    TopicRound,
    TopicSummary,
    TopicTag,
)
from affinewatch.judge.stats import Z95  # noqa: E402
from affinewatch.judge.stats import wilson as wilson_interval  # noqa: E402
from affinewatch.models import (  # noqa: E402
    BANDS,
    GROUP_LABEL,
    LAUNCH_LABEL,
    AuditGroup,
    AuditSummary,
    BandGain,
    BatchSummary,
    BenchmarkPoint,
    BenchmarkSummary,
    BenchRef,
    BenchSeries,
    BenchSeriesPoint,
    ConsensusWrong,
    Core,
    DifficultyNow,
    EntryRow,
    Est,
    Event,
    FileBands,
    FileMixRound,
    FileMixSide,
    FlaggedEntry,
    FamilyRow,
    GeneratorEpoch,
    GeneratorSummary,
    LiveRound,
    Marker,
    Meta,
    PoolRound,
    PrRef,
    Recipe,
    StageRecipe,
    QuestionCard,
    QuestionFile,
    QuestionRound,
    QuestionsNow,
    Rate,
    RemovalDay,
    Retest,
    RoleStats,
    RolloutRound,
    RoundIndex,
    RoundRow,
    RvAnswer,
    RvChallenger,
    RvFile,
    RvFileInfo,
    RvFileQuestion,
    RvQuestion,
    RvTrainRow,
    Shard,
    TestRow,
    TrainRow,
    TopicIndex,
    TripPoint,
    Tripwire,
    ZEra,
    band_of,
    source_group,
)
from affinewatch.store import Draw  # noqa: E402

FIRST, LAST = 132, 182
N_TASKS = 2000
CLEAR_SHARE = 0.05  # of the passes that differ from the key in form, the share that is certainly wrong
FIRST_PRIOR = firstpass.LuckPrior(alpha=0.75, beta=1.22, c=9.5)  # the real window's luck prior as of round 186
SEED = ROOT / "seed"
rng = random.Random(120)


def seed_round(r: int) -> dict:
    p = SEED / "new" / f"r{r}.json"
    if not p.exists():
        p = SEED / "plan_dl" / f"r{r}.json"
    return json.loads(p.read_text())


def clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


# -- example shards: realistic questions, answers and test rows ---------------------------------------------------

SRNG = random.Random(20261129)
HEAD_CHARS, TAIL_CHARS = 900, 620
CAP_TOKENS = 16384


def _fill(tmpl: str, /, **kw: object) -> str:
    for k, v in kw.items():
        tmpl = tmpl.replace("«" + k + "»", str(v))
    return tmpl


def _frac(p: int, q: int) -> str:
    f = Fraction(p, q)
    return str(f.numerator) if f.denominator == 1 else "\\frac{%d}{%d}" % (f.numerator, f.denominator)


def make_question() -> tuple[str, str, bool]:
    """(text, key, mentions a figure). Texts carry LaTeX the way the real pool does."""
    r = SRNG
    k = r.randrange(13)
    if k == 0:
        s, p = r.randint(4, 15), r.randint(2, 30)
        return _fill("Let $a$ and $b$ be the roots of $x^2 - «s»x + «p» = 0$. Compute $a^3 + b^3$.", s=s, p=p), str(s**3 - 3 * s * p), False
    if k == 1:
        g, m, n = r.choice([2, 3, 6]), r.choice([2, 3, 5]), r.choice([7, 11])
        return _fill("Find the number of ordered pairs $(m, n)$ of positive integers with $\\gcd(m, n) = «g»$ and $\\operatorname{lcm}(m, n) = «L»$.", g=g, L=g * m * n), str(4), False
    if k == 2:
        a, b = r.randint(3, 9), r.randint(3, 9)
        return _fill("A bag contains «a» red marbles and «b» blue marbles. Two marbles are drawn at random without replacement. What is the probability that both are red? Express your answer as a common fraction.", a=a, b=b), _frac(a * (a - 1), (a + b) * (a + b - 1)), False
    if k == 3:
        x, y = r.randint(6, 16), r.randint(4, 12)
        return _fill("In the figure, $ABCD$ is a rectangle with $AB = «x»$ and $BC = «y»$. Point $E$ lies on side $\\overline{CD}$ as marked. Find the area of triangle $ABE$.", x=x, y=y), str(x * y // 2), True
    if k == 4:
        n = r.randint(9, 99)
        return _fill("Evaluate $$\\sum_{k=1}^{«n»} \\frac{1}{k(k+1)}.$$ Express your answer as a common fraction.", n=n), _frac(n, n + 1), False
    if k == 5:
        s = r.randint(3, 12)
        return _fill("Let $x$ and $y$ be positive reals with $x + y = «s»$. Find the minimum possible value of $\\frac{1}{x} + \\frac{4}{y}$.", s=s), _frac(9, s), False
    if k == 6:
        a, b, m = r.randint(3, 12), r.randint(30, 200), r.choice([7, 11, 13, 17])
        return _fill("What is the remainder when $«a»^{«b»}$ is divided by $«m»$?", a=a, b=b, m=m), str(pow(a, b, m)), False
    if k == 7:
        return "Find all real $x$ in $[0, 2\\pi)$ satisfying \\[ \\sin x + \\cos x = 1. \\] Give the sum of all solutions in terms of $\\pi$.", "\\frac{\\pi}{2}", False
    if k == 8:
        n = r.randint(14, 24)
        return _fill("How many $5$-digit positive integers have digits that sum to «n» and contain no digit equal to $0$?", n=n), str(r.randint(300, 4000)), False
    if k == 9:
        c, m = r.randint(2, 9), r.randint(5, 40)
        return _fill("A function $f:\\mathbb{R}\\to\\mathbb{R}$ satisfies $f(x + y) = f(x) + f(y)$ for all real $x, y$ and $f(1) = «c»$. Find $f(«m»)$.", c=c, m=m), str(c * m), False
    if k == 10:
        a, b, N = r.randint(1, 5), r.randint(2, 8), r.randint(40, 200)
        return _fill("The sequence $(a_n)$ is defined by $a_1 = «a»$, $a_2 = «b»$, and\n\\[ a_{n+2} = a_{n+1} + 2a_n \\quad \\text{for } n \\ge 1. \\]\nFind the remainder when $a_{«N»}$ is divided by $1000$.", a=a, b=b, N=N), str(r.randint(10, 990)), False
    if k == 11:
        return "Which of the following is equal to $\\sqrt{50} + \\sqrt{18}$?\n(A) $8\\sqrt{2}$ (B) $7\\sqrt{2}$ (C) $\\sqrt{68}$ (D) $34$ (E) $2\\sqrt{17}$", "\\text{A}", False
    return "Find the domain of $f(x) = \\sqrt{x - 1} + \\ln(x + 2)$. Write your answer in interval notation.", "[1, \\infty)", False


SENTENCES = [
    "Okay, let me restate the problem so I do not lose track: I need one number, and everything else is bookkeeping.",
    "Let me define $S = \\sum_{i=1}^{«n»} t_i$ and see whether the terms telescope.",
    "Using $(a+b)^2 = a^2 + 2ab + b^2$ I get $«x»^2 = «x2»$, which suggests the substitution $u = x - «y»$.",
    "Hmm, wait. That doesn't look right. Let me recompute: $«x» \\cdot «y» = «xy»$, not «z».",
    "Now \\[ \\frac{«x»}{«y»} + \\frac{«y»}{«x»} = \\frac{«x2» + «y2»}{«xy»}. \\]",
    "I should double check with a small case. Take $n = «n»$: the left side is $«x»$ and the right side is $«y»$, so the two agree.",
    "By AM-GM, $\\frac{a+b}{2} \\ge \\sqrt{ab}$ with equality exactly when $a = b$, so the extremum sits at $a = b$.",
    "Let $\\theta = \\frac{\\pi}{«n»}$. Then $\\cos 2\\theta = 2\\cos^2\\theta - 1$, and that is the identity I need.",
    "$$\\binom{«n»}{«k»} = \\frac{«n»!}{«k»!\\,(«n» - «k»)!}$$",
    "The remainder modulo $«m»$ is $«x»$, since $«y» \\equiv «z» \\pmod{«m»}$.",
    "Actually, let me try another approach, because the first one is getting messy and I have made two sign errors already.",
    "So the expression equals $\\frac{«x»}{«y»}$ after cancelling the common factor $«k»$.",
    "Alternatively, factor: $x^2 - «x»x + «y» = (x - «k»)(x - «z»)$. The roots are real, which settles the case analysis.",
    "Let me verify numerically. With $x = «x»$ the value is $«xy»$, which matches the closed form.",
]
GUESS_SENT = "I am not sure about this step, so my best guess is that the answer is «x»."  # an answer guess
TRIAL_SENT = "Let's guess the form first, then check it against the first term, n = «x»."  # a trial step, as long
FIG_SENT = "The figure is not given in the text, so I will assume the points are in the usual configuration."


def prose(n: int, guess: bool = False, fig: bool = False, trial: bool = False) -> str:
    out: list[str] = []
    size = 0
    extras = ([TRIAL_SENT if trial else GUESS_SENT] if guess else []) + ([FIG_SENT] if fig else [])
    while size < n:
        sent = extras.pop(0) if extras and size > 200 else SRNG.choice(SENTENCES)
        sent = _fill(sent, n=SRNG.randint(3, 40), k=SRNG.randint(2, 9), m=SRNG.choice([7, 11, 13]), x=SRNG.randint(2, 99), y=SRNG.randint(2, 99), z=SRNG.randint(2, 99), x2=SRNG.randint(10, 999), y2=SRNG.randint(10, 999), xy=SRNG.randint(10, 999))
        out.append(sent)
        size += len(sent) + 1
        if SRNG.random() < 0.3:
            out[-1] += "\n"
    return " ".join(out)


def make_answer(n_chars: int, boxed: str | None, guess: bool = False, fig: bool = False, keep_full: bool = False,
                trial: bool = False) -> tuple[str, str, str | None, int]:
    """(head, tail, full, n_chars) of a reasoning answer that ends in a boxed answer."""
    ending = "\n</think>\n\nThe final answer is $\\boxed{%s}$." % boxed if boxed is not None else "\n</think>\n\nI could not reach a final answer."
    if n_chars <= HEAD_CHARS + TAIL_CHARS + 300:
        body = ("<think>\n" + prose(n_chars, guess, fig, trial))[: max(40, n_chars - len(ending))] + ending
        full = body
        tail = full[HEAD_CHARS:] if len(full) <= HEAD_CHARS + TAIL_CHARS else full[-TAIL_CHARS:]
        return full[:HEAD_CHARS], tail, (full if keep_full else None), len(full)
    head = ("<think>\n" + prose(HEAD_CHARS + 50, guess, fig, trial))[:HEAD_CHARS]
    tail = prose(TAIL_CHARS + 50)[: TAIL_CHARS - len(ending)] + ending
    full = None
    if keep_full:
        mid = prose(n_chars - HEAD_CHARS - TAIL_CHARS)[: n_chars - HEAD_CHARS - TAIL_CHARS]
        full = head + mid + tail
    return head, tail, full, n_chars


def cut_excerpt(boxed: str | None, capped: bool, guess: bool, fig: bool, trial: bool = False) -> tuple[str, str]:
    head = ("<think>\n" + prose(760, guess, fig, trial))[:700]
    if capped:
        return head, prose(520)[:480]
    ending = "\n</think>\n\nThe final answer is $\\boxed{%s}$." % boxed if boxed is not None else ""
    return head, prose(520)[: 500 - len(ending)] + ending


def wrong_answer(key: str) -> str:
    try:
        return str(int(key) + SRNG.choice([-2, -1, 1, 2, 10]))
    except ValueError:
        return SRNG.choice(["0", "1", "\\frac{1}{2}", "\\pi", "(1, 2)", "\\text{C}"])


ORIGINS = {
    "miner": ["AI-MO/NuminaMath-1.5@main", "open-r1/OpenR1-Math-220k@main", "nvidia/OpenMathReasoning@main", "BytedTsinghua-SIA/DAPO-Math-17k@main"],
    "original": ["BytedTsinghua-SIA/DAPO-Math-17k", "hendrycks/MATH"],
    "screened": ["open-r1/OpenR1-Math-220k", "PRIME-RL/Eurus-2-RL-Data", "AI-MO/NuminaMath-1.5"],
}
PREFIX = {"miner": ["gen"], "original": ["dapo", "math"], "screened": ["nmv2", "dmath", "polaris", "omr"]}
WITHDRAWN_REASONS = ["wrong key", "ill posed", "several valid answers"]
VERDICT_REASON = {
    "ill_posed": "The statement leaves out a condition, so the answer is not determined.",
    "multiple_answers": "Two different answers both satisfy the statement; the key lists one.",
    "partial_key": "The key gives only one of the required values.",
    "wrong_key": "Working the problem by hand gives a different value from the key.",
    "needs_figure": "The question refers to a figure that is not part of the text.",
}


def make_qid(group: str, used: set[str]) -> str:
    while True:
        pre = SRNG.choice(PREFIX[group])
        if pre == "gen":
            tail = str(SRNG.randint(100, 9999))
        elif pre == "math":
            tail = f"train/{SRNG.choice(['algebra', 'number_theory', 'geometry'])}/{SRNG.randint(100, 3999)}"
        elif pre == "dapo":
            tail = "%08x-%04x" % (SRNG.getrandbits(32), SRNG.getrandbits(16))
        else:
            tail = str(SRNG.randint(1000, 99999))
        qid = f"{pre}:{tail}"
        if qid not in used:
            used.add(qid)
            return qid


def make_example_shard(r: int, uid: int | None, n_train_q: int, n_train_rows: int, n_test_q: int, miner_share: float, has_retest: bool, overlap_share: float, big_recite: bool = False) -> Shard:
    """One round's shard. Questions in the training file come first; test-only questions follow."""
    used: set[str] = set()
    cards: dict[str, QuestionCard] = {}
    figs: set[str] = set()
    pre_pass: dict[str, float] = {}
    n_q = max(n_train_q, 0)
    total_q = n_train_q + max(0, n_test_q - int(n_train_q * overlap_share))
    train_ids: list[str] = []
    test_ids: list[str] = []
    for i in range(total_q):
        g = "miner" if SRNG.random() < miner_share else SRNG.choice(["original", "screened"])
        qid = "gen:1486" if (r == 181 and i == 3) else make_qid(g, used)
        g = "miner" if qid.startswith("gen:") else g
        text, key, fig = make_question()
        state, reason = "active", None
        if SRNG.random() < (0.07 if g == "miner" else 0.01):
            state, reason = "withdrawn", SRNG.choice(WITHDRAWN_REASONS)
        elif SRNG.random() < 0.09:
            state = "retired"
        verdict = vreason = None
        if SRNG.random() < 0.28:
            verdict = "OK"
            bad = (g == "miner" and SRNG.random() < 0.2) or state == "withdrawn"
            if fig:
                verdict = "needs_figure"
            elif bad:
                verdict = SRNG.choice(["ill_posed", "multiple_answers", "partial_key", "wrong_key"])
            if verdict != "OK":
                vreason = VERDICT_REASON[verdict]
            else:
                vreason = "The statement is complete and the key agrees with a hand solution."
        pp = SRNG.betavariate(2, 2)
        rolls = SRNG.randint(0, 24)
        cards[qid] = QuestionCard(
            id=qid,
            group=g,
            origin_dataset=SRNG.choice(ORIGINS[g]) if SRNG.random() < 0.95 else None,
            submitter_family=(SRNG.choice(["Family A", "Family A", "Family C", None]) if g == "miner" else None),
            text=text,
            key=key,
            state=state,
            withdrawn_reason=reason,
            audit_verdict=verdict,
            audit_reason=vreason,
            head_passes=int(round(pp * rolls)),
            head_rollouts=rolls,
            predicted_pass=pp if SRNG.random() < 0.9 else None,
        )
        figs.add(qid) if fig else None
        pre_pass[qid] = pp
        (train_ids if i < n_train_q else test_ids).append(qid)

    # which questions are in this round's test: some of the trained ones, and every test-only one
    n_overlap = int(n_train_q * overlap_share)
    in_test = set(SRNG.sample(train_ids, min(n_overlap, len(train_ids)))) | set(test_ids)
    trained_ids = set(train_ids)

    # -- test rows --------------------------------------------------------------------------------------------
    test_rows: list[TestRow] = []
    if n_test_q:
        for qid in [q for q in cards if q in in_test]:
            c = cards[qid]
            trained = qid in trained_ids
            pp = pre_pass[qid]
            letters = {}
            for role, n_s in (("head", 2), ("winner", 2)):
                pw = clamp(pp + (0.42 if role == "winner" and trained and big_recite else (0.05 if role == "winner" else 0.0)), 0.02, 0.98)
                letters[role] = "".join("P" if SRNG.random() < pw else SRNG.choices("FCE", [0.8, 0.15, 0.05])[0] for _ in range(n_s))
            c.in_test = True
            c.in_retest = (SRNG.random() < 0.35 if trained else SRNG.random() < 0.05) if has_retest else None
            c.head_outcomes, c.winner_outcome = letters["head"], letters["winner"]
            for role in ("head", "winner"):
                for si, ch in enumerate(letters[role]):
                    extracted: str | None = None
                    flag = None
                    if ch == "P":
                        extracted = c.key
                        if SRNG.random() < 0.035:
                            extracted = SRNG.choice(["12.0", "0.75", "\\dfrac{3}{4}", wrong_answer(c.key)])
                            flag = "pass_needs_review"
                    elif ch == "F":
                        extracted = wrong_answer(c.key)
                        if SRNG.random() < 0.03:
                            extracted, flag = c.key, "fail_looks_right"
                    guess = ch != "E" and SRNG.random() < 0.04
                    trial = guess and len(test_rows) % 2 == 1  # half the guess phrases are trial steps (no draw)
                    fig = qid in figs and SRNG.random() < 0.6
                    fl = [f for f in [flag, "guess_old" if guess else None, "figure_remark" if fig else None, "trained" if trained else None, "retest_trained" if trained and c.in_retest else None, "known_broken" if c.state == "withdrawn" or c.audit_verdict not in (None, "OK") else None, "anchor" if SRNG.random() < 0.02 else None] if f]
                    tokens = CAP_TOKENS if ch == "C" else (0 if ch == "E" else int(math.exp(SRNG.gauss(8.3, 0.7))))
                    h, t = ("", "") if ch == "E" else cut_excerpt(extracted, ch == "C", guess, fig, trial)
                    test_rows.append(TestRow(role=role, qid=qid, sample=si, outcome=ch, tokens=tokens, extracted=extracted, review_flag=flag, flags=fl, head=h, tail=t))

    # -- training rows ----------------------------------------------------------------------------------------
    train_rows: list[TrainRow] = []
    if n_train_rows:
        i = 0
        while len(train_rows) < n_train_rows:
            qid = train_ids[i % len(train_ids)]
            i += 1
            c = cards[qid]
            unmapped = SRNG.random() < 0.01
            kinds = ["paired", "paired"] if SRNG.random() < 0.72 else ["imitation"]
            for j, kind in enumerate(kinds):
                if len(train_rows) >= n_train_rows:
                    break
                reward = 1.0 if (kind == "imitation" or j == 0) else 0.0
                boxed: str | None = c.key
                if reward == 0.0:
                    boxed = None if SRNG.random() < 0.1 else (c.key if SRNG.random() < 0.04 else wrong_answer(c.key))
                elif SRNG.random() < 0.035:
                    boxed = SRNG.choice(["12.0", "0.75", wrong_answer(c.key)])
                match = None if boxed is None else boxed == c.key
                n_chars = int(clamp(math.exp(SRNG.gauss(8.5 if reward else 8.9, 1.0)), 380, 90000))
                guess = SRNG.random() < 0.03
                trial = guess and len(train_rows) % 2 == 1  # half the guess phrases are trial steps (no draw)
                fig = qid in figs and SRNG.random() < 0.5
                keep_full = SRNG.random() < 0.18 and n_chars < 9000
                head, tail, full, n_chars = make_answer(n_chars, boxed, guess, fig, keep_full, trial)
                rec = SRNG.uniform(0.2, 0.7) if big_recite and SRNG.random() < 0.6 else (SRNG.uniform(0.05, 0.12) if SRNG.random() < 0.015 else SRNG.uniform(0, 0.03))
                fl = [f for f in [
                    "in_own_test" if c.in_test else None,
                    "in_retest" if c.in_retest else None,
                    "known_broken" if c.state == "withdrawn" or c.audit_verdict not in (None, "OK") else None,
                    *metrics_batch.guess_flags(" ".join((head, full or "", tail)), {}),  # the pipeline's rule
                    "figure_remark" if fig else None,
                    "recite_over_5pct" if rec > 0.05 else None,
                    "cites_other_keys" if SRNG.random() < 0.012 else None,
                    "reward1_answer_differs" if reward == 1.0 and match is False else None,
                    "reward0_answer_matches" if reward == 0.0 and match is True else None,
                ] if f]
                train_rows.append(TrainRow(row=len(train_rows), stage=0 if len(train_rows) < n_train_rows * 0.7 else 1, kind=kind, qid=None if unmapped else qid, reward=reward, boxed=boxed, key_match=match, n_chars=n_chars, recite_share=rec, flags=fl, head=head, tail=tail, full=full))
    # a question in the file that is not in this round's test must not claim to be
    for qid, c in cards.items():
        if qid not in in_test:
            c.in_test = False
            c.in_retest = False if has_retest and qid in trained_ids else None
    if not n_test_q:
        for c in cards.values():
            c.in_test = False
    return Shard(round=r, uid=uid, questions=cards, train_rows=train_rows, test_rows=test_rows)


# -- the judges' results -------------------------------------------------------------------------------------------
# Each part has its own seeded draws, so the parts above stay as they were and a change to one part leaves the rest.

JUDGE_A, JUDGE_B = "example/judge-a", "example/judge-b"  # fixture model names (the real ones come from the config)
CLASSIFIER = "example/classifier"
TAGGER = CLASSIFIER  # the model name that tags carry (TopicTag.model)
DIFFICULTIES = ("school", "competition", "olympiad", "advanced")
QUALITIES = ("fine", "needs_figure", "ambiguous")
SEAT_CAP = 6  # seats per round (the live round's seat_cap)
UNTAGGED = 0.05  # share of questions without topic tags


class Ruling(BaseModel):
    """What the two judges said about a suspect key: judge A always, judge B when it was asked."""

    a: str
    a_answer: str
    a_reason: str
    b: str | None = None
    b_answer: str = ""
    b_reason: str = ""


class SuspectSpec(BaseModel):
    """A question the model answers wrongly with agreement (origin "failure": keeps failing), as the fixture writes it."""

    qid: str
    text: str
    key: str
    consensus: str  # the model's common answer
    topic: str | None  # None: its card has no topic tags
    difficulty: str = "competition"
    quality: str = "fine"
    quality_p: float | None = None  # the classifier's probability of ``quality`` (drawn when None)
    reach: Literal["normal", "low", "rare", "none"] = "normal"  # how often a model's answer reached the key
    withdrawn_reason: str | None = None
    ruling: Ruling | None = None
    # also listed among the failures: judge A read "key wrong" in a failing answer (then ``ruling`` is the two-judge
    # key check that followed), or the answers fail on a mechanical cause
    fails: Literal["key_wrong", "format_mismatch"] | None = None
    fail_reason: str = ""  # judge A's reading of the failing answer


SUSPECTS: list[SuspectSpec] = [
    # Both judges reach another answer than the key: four in use, one removed; once neither the key nor the model
    SuspectSpec(qid="gen:2817", text="Let $a$ and $b$ be the roots of $x^2 - 7x + 10 = 0$. Compute $a^3 + b^3$.",
                key="153", consensus="133", topic="algebra", difficulty="school", reach="rare", fails="key_wrong",
                fail_reason="The model's 133 is right: the roots are 2 and 5, and 8 + 125 = 133. The key 153 is wrong.",
                ruling=Ruling(a="wrong_key", a_answer="133",
                              a_reason="The roots are 2 and 5, so a^3 + b^3 = 8 + 125 = 133. The key 153 does not "
                                       "follow from the statement.",
                              b="wrong_key", b_answer="133",
                              b_reason="a + b = 7 and ab = 10, so a^3 + b^3 = 7^3 − 3·10·7 = 343 − 210 = 133, not 153.")),
    SuspectSpec(qid="dapo:7731", text="What is the remainder when $3^{100}$ is divided by $7$?", key="2", consensus="4",
                topic="number_theory", difficulty="school", reach="rare", fails="key_wrong",
                fail_reason="The model's 4 is right: 3^6 ≡ 1 modulo 7, so 3^100 ≡ 3^4 ≡ 4. The key 2 is wrong.",
                ruling=Ruling(a="wrong_key", a_answer="4",
                              a_reason="3^6 ≡ 1 (mod 7) and 100 = 6·16 + 4, so 3^100 ≡ 3^4 = 81 ≡ 4. The key 2 is "
                                       "wrong.",
                              b="wrong_key", b_answer="4",
                              b_reason="Powers of 3 modulo 7 repeat 3, 2, 6, 4, 5, 1, and 100 leaves 4 on division by "
                                       "6, so the remainder is 4, not 2.")),
    SuspectSpec(qid="nmv2:40912", text="Evaluate $$\\sum_{k=1}^{24} \\frac{1}{k(k+1)}.$$ Express your answer as a "
                "common fraction.", key="\\frac{23}{24}", consensus="\\frac{24}{25}", topic="algebra",
                difficulty="school", reach="rare", fails="key_wrong",
                fail_reason="The model's 24/25 is right: the sum telescopes to 1 − 1/25. The key 23/24 leaves out the "
                            "last term.",
                ruling=Ruling(a="wrong_key", a_answer="24/25",
                              a_reason="Each term is 1/k − 1/(k + 1), so the sum is 1 − 1/25 = 24/25. The key 23/24 is "
                                       "the sum of the first 23 terms.",
                              b="wrong_key", b_answer="24/25",
                              b_reason="The sum telescopes to 1 − 1/25 = 24/25; the key stops one term short.")),
    SuspectSpec(qid="gen:5120", text="A bag contains 5 red marbles and 3 blue marbles. Two marbles are drawn at random "
                "without replacement. What is the probability that both are red? Express your answer as a common "
                "fraction.", key="\\frac{25}{64}", consensus="\\frac{5}{16}", topic="probability_statistics",
                difficulty="school", reach="rare", fails="key_wrong",
                fail_reason="The key 25/64 is wrong: two reds without replacement have probability 5/8 × 4/7 = 5/14.",
                ruling=Ruling(a="both_wrong", a_answer="5/14",
                              a_reason="5/8 × 4/7 = 5/14. The key 25/64 draws with replacement, and the model's 5/16 "
                                       "keeps 8 marbles in the bag for the second draw.",
                              b="both_wrong", b_answer="5/14",
                              b_reason="10 of the C(8, 2) = 28 pairs are both red, so the probability is 10/28 = 5/14. "
                                       "Neither 25/64 nor 5/16 is right.")),
    SuspectSpec(qid="gen:ex-3", text="Solve $x^2 = 4$ for real $x$.", key="x = 2", consensus="x = 2 or x = -2",
                topic="algebra", difficulty="school", reach="low", withdrawn_reason="multi_answer", fails="key_wrong",
                fail_reason="The model's x = 2 or x = −2 is the full answer; the key x = 2 misses a solution.",
                ruling=Ruling(a="wrong_key", a_answer="x = 2 or x = −2",
                              a_reason="x = −2 also solves x^2 = 4, so the full answer is x = ±2; the key gives only "
                                       "x = 2.",
                              b="wrong_key", b_answer="x = ±2",
                              b_reason="Both 2 and −2 square to 4. The model's answer is the complete one and the key "
                                       "is not.")),
    # Both judges: the question is unclear (ill-posed, needs a figure, several answers)
    SuspectSpec(qid="gen:6642", text="A rectangle has a perimeter of 20. What is its area?", key="25", consensus="24",
                topic="geometry", difficulty="school", quality="ambiguous", quality_p=0.52, fails="key_wrong",
                fail_reason="The model's 24 comes from sides 4 and 6, which fit the perimeter of 20; the key 25 holds "
                            "only for a square.",
                ruling=Ruling(a="ill_posed", a_answer="not fixed by the perimeter",
                              a_reason="The perimeter fixes only the sum of two sides, so the area can be anything up "
                                       "to 25. The key assumes a square.",
                              b="ill_posed", b_answer="any value up to 25",
                              b_reason="Sides 4 and 6 give 24 and sides 5 and 5 give 25: the perimeter does not fix "
                                       "the area.")),
    SuspectSpec(qid="polaris:1187", text="In the figure, the shaded region lies inside the larger circle and outside "
                "the triangle. Find its area.", key="12\\pi - 9", consensus="9\\pi", topic="geometry",
                quality="needs_figure", quality_p=0.55, fails="key_wrong",
                fail_reason="The model's 9π is the area of a circle of radius 3; the key takes away a triangle the text "
                            "never describes.",
                ruling=Ruling(a="needs_figure", a_answer="cannot be found from the text",
                              a_reason="The radius of the circle and the size of the triangle are given only in the "
                                       "figure, which is not part of the text.",
                              b="needs_figure", b_answer="not answerable",
                              b_reason="No length is stated anywhere in the text, so the area cannot be worked out "
                                       "without the figure.")),
    SuspectSpec(qid="math:train/algebra/2214", text="Find the real number $x$ with $|x - 3| = 5$.", key="8",
                consensus="-2", topic="algebra", difficulty="school", fails="key_wrong",
                fail_reason="The model's −2 satisfies |x − 3| = 5, so its answer is right and the key is wrong.",
                ruling=Ruling(a="multiple_answers", a_answer="8 or −2",
                              a_reason="Both 8 and −2 satisfy |x − 3| = 5, and the question asks for one number. The "
                                       "model's −2 is as right as the key.",
                              b="multiple_answers", b_answer="x = 8 or x = −2",
                              b_reason="|x − 3| = 5 has two solutions, 8 and −2; the key gives one of them.")),
    # The judges disagree
    SuspectSpec(qid="dapo:12871", text="Six people are split into two groups of three. In how many ways can this be "
                "done?", key="10", consensus="20", topic="combinatorics", difficulty="school", fails="key_wrong",
                fail_reason="The model's 20 picks the first group of three; the key 10 seems to halve that count "
                            "without cause.",
                ruling=Ruling(a="wrong_key", a_answer="20",
                              a_reason="Choosing the three people of the first group gives C(6, 3) = 20 ways, so the "
                                       "key's 10 is too small.",
                              b="model_wrong", b_answer="10",
                              b_reason="The two groups have no names, so each split is counted twice in C(6, 3) = 20: "
                                       "there are 10 ways, as the key says.")),
    SuspectSpec(qid="gen:7408", text="How many squares are there on an 8 by 8 chessboard?", key="204", consensus="64",
                topic="combinatorics", difficulty="school", fails="key_wrong",
                fail_reason="The model's 64 counts the cells of the board; the key 204 also counts larger squares.",
                ruling=Ruling(a="ill_posed", a_answer="64 or 204",
                              a_reason="Squares can mean the 64 cells or all 204 squares of every size; the text does "
                                       "not say which.",
                              b="model_wrong", b_answer="204",
                              b_reason="The usual reading counts squares of every size: 1 + 4 + 9 + … + 64 = 204, the "
                                       "key.")),
    # The key stands: judge A alone for most, both judges for two
    SuspectSpec(qid="gen:ex-1", text="How many positive divisors does $2^2 \\cdot 3 \\cdot 5$ have?", key="12",
                consensus="14", topic="number_theory", difficulty="school",
                ruling=Ruling(a="model_wrong", a_answer="12",
                              a_reason="(2 + 1)(1 + 1)(1 + 1) = 12 divisors, as the key says. The model's 14 is a "
                                       "miscount.")),
    SuspectSpec(qid="dapo:ex-2", text="A fair coin is tossed twice. What is the probability that at least one toss "
                "shows heads?", key="3/4", consensus="0.75", topic="probability_statistics", difficulty="school",
                fails="format_mismatch",
                ruling=Ruling(a="key_ok", a_answer="3/4",
                              a_reason="1 − (1/2)^2 = 3/4. The model's 0.75 is the same value written as a decimal.")),
    SuspectSpec(qid="gen:3304", text="Let $x$ and $y$ be positive reals with $x + y = 6$. Find the minimum possible "
                "value of $\\frac{1}{x} + \\frac{4}{y}$.", key="\\frac{3}{2}", consensus="\\frac{5}{3}",
                topic="algebra",
                ruling=Ruling(a="model_wrong", a_answer="3/2",
                              a_reason="The minimum is 9/6 = 3/2, at x = 2 and y = 4, as the key says. The model's 5/3 "
                                       "takes x = y = 3, which is not the minimum.")),
    SuspectSpec(qid="gen:4471", text="How many ordered pairs $(m, n)$ of positive integers have $\\gcd(m, n) = 3$ and "
                "$\\operatorname{lcm}(m, n) = 210$?", key="8", consensus="4", topic="number_theory", fails="key_wrong",
                fail_reason="The model's 4 lists (3, 210), (6, 105), (15, 42) and (21, 30); the key 8 seems to count "
                            "each pair twice.",
                ruling=Ruling(a="model_wrong", a_answer="8",
                              a_reason="210/3 = 70 = 2·5·7, and each prime goes wholly to m or to n: 2^3 = 8 ordered "
                                       "pairs, as the key says. The model's 4 counts unordered pairs.")),
    SuspectSpec(qid="dapo:9055", text="How many positive integers less than 100 are divisible by 3 or 5?", key="46",
                consensus="52", topic="number_theory", difficulty="school",
                ruling=Ruling(a="model_wrong", a_answer="46",
                              a_reason="33 multiples of 3 and 19 of 5, less the 6 multiples of 15, make 46, as the key "
                                       "says. The model's 52 counts the multiples of 15 twice.")),
    SuspectSpec(qid="gen:1290", text="A price rises by 20% and then falls by 20%. By what percent is the final price "
                "below the original price?", key="4", consensus="0", topic="logic_other", difficulty="school",
                ruling=Ruling(a="model_wrong", a_answer="4",
                              a_reason="1.2 × 0.8 = 0.96, so the final price is 4% below the original, as the key "
                                       "says. The model's 0 treats the two changes as cancelling.")),
    SuspectSpec(qid="omr:23017", text="How many diagonals does a convex decagon have?", key="35", consensus="70",
                topic="combinatorics", difficulty="school",
                ruling=Ruling(a="model_wrong", a_answer="35",
                              a_reason="Each of the 10 vertices starts 7 diagonals and each diagonal has two ends: "
                                       "10·7/2 = 35, as the key says. The model's 70 does not halve.")),
    SuspectSpec(qid="gen:6158", text="What is the units digit of $7^{2026}$?", key="9", consensus="3",
                topic="number_theory", difficulty="school", fails="key_wrong",
                fail_reason="The model's 3 follows the cycle 7, 9, 3, 1 to the power 2026; the key 9 seems one step "
                            "short.",
                ruling=Ruling(a="model_wrong", a_answer="9",
                              a_reason="Units digits of powers of 7 repeat 7, 9, 3, 1, and 2026 leaves 2 on division by "
                                       "4, so the digit is 9, as the key says. The model's 3 is one step further on.")),
    SuspectSpec(qid="gen:2093", text="In how many ways can the letters of BANANA be arranged?", key="60",
                consensus="120", topic="combinatorics", difficulty="school",
                ruling=Ruling(a="model_wrong", a_answer="60",
                              a_reason="6!/(3!·2!) = 60, as the key says: the three As and the two Ns repeat. The "
                                       "model's 120 divides by 3! only.",
                              b="model_wrong", b_answer="60",
                              b_reason="720 orders of six letters, divided by 3! for the As and by 2! for the Ns, give "
                                       "60. The key is right.")),
    SuspectSpec(qid="dapo:3318", text="How many zeros does $100!$ end with?", key="24", consensus="20",
                topic="number_theory", difficulty="school", fails="key_wrong",
                fail_reason="The model's 20 counts the multiples of 5 up to 100; the key 24 seems to count 25, 50, 75 "
                            "and 100 twice.",
                ruling=Ruling(a="model_wrong", a_answer="24",
                              a_reason="Multiples of 5 up to 100 give 20 factors of 5 and multiples of 25 give 4 more: "
                                       "24 zeros, as the key says. The model's 20 misses the multiples of 25.",
                              b="model_wrong", b_answer="24",
                              b_reason="⌊100/5⌋ + ⌊100/25⌋ = 20 + 4 = 24. The key is right; the model stops after the "
                                       "first term.")),
    SuspectSpec(qid="gen:8842", text="Two fair dice are rolled. What is the probability that the sum is 7? Express "
                "your answer as a common fraction.", key="\\frac{1}{6}", consensus="\\frac{1}{11}",
                topic="probability_statistics", difficulty="school", fails="key_wrong",
                fail_reason="The model's 1/11 gives each of the 11 sums the same chance; the key 1/6 seems to favour 7 "
                            "without cause.",
                ruling=Ruling(a="model_wrong", a_answer="1/6",
                              a_reason="6 of the 36 equally likely outcomes sum to 7, so the probability is 1/6, as the "
                                       "key says. The model's 1/11 treats the 11 possible sums as equally likely.")),
    SuspectSpec(qid="polaris:4410", text="What is the sum of the first 50 positive odd integers?", key="2500",
                consensus="2550", topic="algebra", difficulty="school",
                ruling=Ruling(a="model_wrong", a_answer="2500",
                              a_reason="The first n odd numbers add up to n^2, so the sum is 2500, as the key says. The "
                                       "model's 2550 is the sum of the first 50 even numbers.")),
    SuspectSpec(qid="gen:5507", text="A circle has circumference $10\\pi$. What is its area?", key="25\\pi",
                consensus="100\\pi", topic="geometry", difficulty="school",
                ruling=Ruling(a="model_wrong", a_answer="25π",
                              a_reason="A circumference of 10π means a radius of 5 and an area of 25π, as the key says. "
                                       "The model's 100π takes the diameter for the radius.")),
    SuspectSpec(qid="dmath:7206", text="What is the largest prime factor of $2^{10} - 1$?", key="31", consensus="11",
                topic="number_theory", difficulty="school",
                ruling=Ruling(a="model_wrong", a_answer="31",
                              a_reason="2^10 − 1 = 1023 = 3·11·31, so the largest prime factor is 31, as the key says. "
                                       "The model's 11 is a smaller factor.")),
    # Not checked yet; the last two are in use and no model has ever passed them
    SuspectSpec(qid="gen:2208", text="Find the number of positive integers $n \\le 1000$ for which $n^2 + 1$ is "
                "divisible by $5$.", key="400", consensus="200", topic="number_theory"),
    SuspectSpec(qid="gen:9100", text="Compute $\\sum_{k=0}^{10} \\binom{10}{k}^2$.", key="184756", consensus="1024",
                topic="combinatorics"),
    SuspectSpec(qid="dapo:5518", text="The sequence $(a_n)$ has $a_1 = 1$ and $a_{n+1} = 2a_n + 1$. Find $a_{10}$.",
                key="1023", consensus="511", topic="algebra", difficulty="school"),
    SuspectSpec(qid="gen:7760", text="How many positive divisors does $360$ have?", key="24", consensus="20",
                topic="number_theory", difficulty="school"),
    SuspectSpec(qid="gen:4019", text="The roots of $x^3 - 6x^2 + 11x - 6 = 0$ are $r$, $s$ and $t$. Find "
                "$r^2 + s^2 + t^2$.", key="14", consensus="36", topic="algebra"),
    SuspectSpec(qid="omr:58124", text="Find the area of a triangle with sides 13, 14 and 15.", key="84", consensus="91",
                topic="geometry", difficulty="school"),
    SuspectSpec(qid="gen:3127", text="In how many ways can 4 identical balls be put into 3 distinct boxes?", key="15",
                consensus="81", topic="combinatorics", difficulty="school"),
    SuspectSpec(qid="dapo:10442", text="Find $\\lim_{x \\to 0} \\frac{\\sin 3x}{x}$.", key="3", consensus="1",
                topic="calculus_analysis", difficulty="school"),
    SuspectSpec(qid="gen:6603", text="Find the determinant of the matrix $\\begin{pmatrix} 2 & 1 \\\\ 7 & 4 "
                "\\end{pmatrix}$.", key="1", consensus="15", topic="linear_algebra", difficulty="school"),
    SuspectSpec(qid="gen:4880", text="A number is doubled and then 5 is added. What is the number?", key="5",
                consensus="0", topic=None, withdrawn_reason="ill_posed"),
    SuspectSpec(qid="gen:9402", text="Find the smallest positive integer $n$ such that $n!$ is divisible by $1000$.",
                key="25", consensus="15", topic="number_theory", reach="none"),
    SuspectSpec(qid="gen:1755", text="How many integers $x$ satisfy $x^2 < 50$?", key="7", consensus="15",
                topic="number_theory", difficulty="school", reach="none"),
]

# Judge A read "key wrong" in a failing answer to a question that is not in the consensus list; the two-judge key
# check that followed agrees (its ruling has origin "failure").
FAILURE_SUSPECT = SuspectSpec(
    qid="gen:8260", text="For how many positive integers $n$ is $\\frac{n + 3}{n}$ an integer?", key="3", consensus="2",
    topic="number_theory", difficulty="school", reach="none", fails="key_wrong",
    fail_reason="The model's 2 is right: n must divide 3, so n = 1 or n = 3. The key 3 is wrong.",
    ruling=Ruling(a="wrong_key", a_answer="2",
                  a_reason="(n + 3)/n = 1 + 3/n is a whole number only when n divides 3, so n = 1 or n = 3: two "
                           "values. The key 3 is wrong.",
                  b="wrong_key", b_answer="2",
                  b_reason="3/n must be a whole number, so n is 1 or 3. There are 2 such n, not 3."))


class FailSpec(BaseModel):
    """A question the model keeps failing, written for the fixture because the shards hold none like it."""

    qid: str
    text: str
    key: str
    topic: str
    difficulty: str
    cause: Literal["too_hard", "ambiguous"]
    quality: str = "fine"
    quality_p: float = 0.9
    reason: str = ""  # judge A's reading of a failing answer (a judged cause only)


MINTED_FAILURES: list[FailSpec] = [
    FailSpec(qid="omr:91046", text="What is the largest positive integer $n$ for which $n + 10$ divides $n^3 + 100$?",
             key="890", topic="number_theory", difficulty="olympiad", cause="too_hard",
             reason="It divides n^3 + 100 by n + 10 correctly but never uses that the remainder, −900, must then be a "
                    "multiple of n + 10, so it does not reach 890."),
    FailSpec(qid="dapo:14107", text="Let $S$ be the sum of all positive integers $n$ for which $n^2 + 12n - 2007$ is a "
             "perfect square. Find the remainder when $S$ is divided by $1000$.", key="464", topic="number_theory",
             difficulty="olympiad", cause="too_hard",
             reason="A sound start, (n + 6)^2 − m^2 = 2043, but it tries the factor pairs one by one, finds only "
                    "n = 112 and stops."),
    FailSpec(qid="nmv2:77310", text="How many positive integers $n \\le 2026$ make $\\binom{2n}{n}$ divisible by $4$?",
             key="2015", topic="combinatorics", difficulty="olympiad", cause="too_hard",
             reason="It checks small n and sees that most of them work, but never finds that the exceptions are the "
                    "powers of 2, and ends with an estimate."),
    FailSpec(qid="gen:7192", text="In how many ways can $20$ be written as a sum $a + b + c$ of positive integers with "
             "$a \\le b \\le c$?", key="33", topic="combinatorics", difficulty="competition", cause="too_hard",
             reason="It counts by the smallest part and gets the cases a = 1 and a = 2 right, then loses track of the "
                    "larger cases and stops."),
    FailSpec(qid="gen:5946", text="Tom is twice as old as Ann was when Tom was as old as Ann is now. How old is Ann?",
             key="12", topic="logic_other", difficulty="school", cause="ambiguous", quality="ambiguous", quality_p=0.86),
    FailSpec(qid="gen:3381", text="Find the area of a triangle with two sides of length 5 and 8.", key="20",
             topic="geometry", difficulty="school", cause="ambiguous", quality="ambiguous", quality_p=0.79),
    FailSpec(qid="dapo:13560", text="A box holds red and blue balls in the ratio 2 : 3. Two balls are drawn. What is the "
             "probability that both are red?", key="\\frac{4}{25}", topic="probability_statistics",
             difficulty="school", cause="ambiguous", quality="ambiguous", quality_p=0.71),
]


class CodePr(BaseModel):
    """A merged pull request behind a code marker, and the plain label the judges gave it."""

    round: int
    number: int
    title: str
    base: str
    label: str  # at most 40 characters and 5 words (judge.engine.label_ok)
    guard: bool = False
    after_open_min: int = 30  # merged this long after its round opened


CODE_PRS: list[CodePr] = [
    CodePr(round=135, number=340, title="Fix miner-visible v4 edges", base="affine/king4-kltok",
           label="Miner v4 edge cases fixed", after_open_min=25),
    CodePr(round=165, number=349, title="Accept info-guard in miner fetches and fix v2 install docs", base="main",
           label="Miners accept info-guard rotation", after_open_min=8),
    CodePr(round=165, number=351, title="Accept info-guard in miner fetches and fix v2 install docs",
           base="affine/king4-kltok", label="Miners accept info-guard rotation", after_open_min=19),
    CodePr(round=165, number=350, title="Fix miner v2 install command and document KL bounds", base="v2",
           label="Drift bounds documented for miners", after_open_min=27),
    CodePr(round=165, number=352, title="v2: retag IRT to the live head after revert", base="affine/anti-recite",
           label="Difficulty tags follow live model", after_open_min=36),
    CodePr(round=174, number=363, title="Model merge_after_confirm in miner Params (main)", base="main",
           label="Merge-after-retest in miner settings", after_open_min=15),
    CodePr(round=174, number=364, title="Model merge_after_confirm in miner Params (v2)", base="v2",
           label="Merge-after-retest in miner settings", after_open_min=40),
    CodePr(round=174, number=365, title="Model merge_after_confirm in miner Params (affine/king4-kltok)",
           base="affine/king4-kltok", label="Merge-after-retest in miner settings", after_open_min=55),
    CodePr(round=180, number=366, title="Fix miner docs for deferred crown merging", base="affine/merge-after-confirm",
           label="Miner docs: merge after retest", after_open_min=20),
    CodePr(round=180, number=368, title="Pool guard: count near-duplicate questions as repeats",
           base="affine/merge-after-confirm", label="Pool guard counts near-duplicates", guard=True,
           after_open_min=45),
    # merged after the latest round closed and after the build before this one: new in this build
    CodePr(round=182, number=367, title="v2: make the math grader order-sensitive for letter strings and lists",
           base="affine/merge-after-confirm", label="Grader checks answer order", after_open_min=238),
]

# Judging runs, latest last: (started this long before the clock, seconds, $ spent, calls, cache hits, failed calls).
# The first worked through the backlog; the last two ran today.
JUDGE_RUNS = [
    (2 * 86400 + 20 * 3600, 2938.4, 41.37, 1316, 0, 3),
    (86400 + 19 * 3600, 1210.5, 9.12, 402, 1183, 0),
    (22 * 3600, 640.2, 4.66, 196, 1541, 1),
    (3 * 3600 + 20 * 60, 1135.8, 1.98, 88, 1702, 0),
    (50 * 60, 602.4, 1.44, 61, 1779, 0),
]
SPEND_CAP, SPEND_TOTAL = 50.0, 61.80

AUDIT_DAYS = 12  # days with a draw, the latest last
AUDIT_DRAWN = 25  # questions drawn a day
AUDIT_RULED = [22, 23, 24, 23, 22, 23, 24, 22, 21, 12, 12, 12]  # ruled per day: 240 of the 300 drawn
AUDIT_TABLE: dict[str, dict[str, int]] = {  # final verdicts of the 240 rulings, by source (the miner group is worst)
    "miner": {"ok": 106, "wrong_key": 4, "ill_posed": 5, "multiple_answers": 4, "partial_key": 3, "needs_figure": 2,
              "disputed": 6},
    "original": {"ok": 57, "wrong_key": 1, "ill_posed": 1, "disputed": 1},
    "screened": {"ok": 46, "wrong_key": 1, "multiple_answers": 1, "disputed": 2},
}

FORM_SAMPLED, FORM_CHECKED = 40, 38  # (question, answer) pairs picked per round, and ruled

# Every question the model keeps failing, by (cause, how it was found, whether judge A read a failing answer).
# Listed rows count towards their kind; the rest are only counted.
FAILURES: list[tuple[str, str, bool, int]] = [
    ("ran_out_of_length", "mechanical", False, 540),
    ("no_answer", "mechanical", False, 120),
    ("format_mismatch", "mechanical", False, 80),
    ("needs_figure", "text", False, 17),
    ("ambiguous", "text", False, 39),
    ("slip", "judge", True, 27),
    ("misread", "judge", True, 23),
    ("wrong_method", "judge", True, 58),
    ("gave_up", "judge", True, 19),
    ("too_hard", "judge", True, 72),
    ("key_wrong", "judges", True, 6),
    ("model_wrong", "judges", True, 30),
    ("ambiguous", "judges", True, 2),
    ("needs_figure", "judges", True, 1),
    ("unexplained", "none", True, 2),  # judge A read "key wrong" and the two judges disagree on the key
    ("unexplained", "none", False, 460),
]
FAIL_NO_TEXT = 14  # of the unexplained ones: needed a reading, but no failing answer is stored
NEVER_PASSED = {"ran_out_of_length": 0.42, "no_answer": 0.45, "format_mismatch": 0.3, "needs_figure": 0.4,
                "ambiguous": 0.4, "slip": 0.25, "misread": 0.3, "wrong_method": 0.35, "gave_up": 0.45, "too_hard": 0.55,
                "key_wrong": 0.8, "model_wrong": 0.4, "unexplained": 0.38}
FAIL_GROUPS = {"default": (0.62, 0.22, 0.16), "question": (0.8, 0.1, 0.1), "too_hard": (0.45, 0.35, 0.2)}
FAIL_TILT = {  # topics a cause leans on
    "ran_out_of_length": {"combinatorics": 1.6, "number_theory": 1.3},
    "too_hard": {"combinatorics": 1.8, "number_theory": 1.5, "geometry": 1.3},
    "needs_figure": {"geometry": 6.0},
    "slip": {"algebra": 1.4},
    "misread": {"probability_statistics": 1.5},
    "wrong_method": {"geometry": 1.4, "combinatorics": 1.3},
}
# Shard questions listed among the failures: (cause, the templates it may use, how many)
FAIL_PICKS: list[tuple[str, tuple[str, ...] | None, int]] = [
    ("ran_out_of_length", ("count5", "recurrence", "roots", "remainder", "functional"), 5),
    ("no_answer", None, 4),
    ("format_mismatch", ("choice", "domain", "sincos"), 3),
    ("needs_figure", ("figure",), 3),
    ("slip", ("roots", "remainder", "telescoping", "functional"), 4),
    ("misread", ("roots", "marbles", "gcdlcm", "sincos"), 4),
    ("wrong_method", ("marbles", "min", "roots", "remainder"), 4),
    ("gave_up", ("remainder", "roots", "functional", "marbles"), 4),
    ("unexplained", None, 6),
]
UNTAGGED_PICKS = {("unexplained", 0), ("unexplained", 3), ("ran_out_of_length", 2), ("no_answer", 1)}

POOL_TOPICS = {  # share of the tagged pool at the start and at the end of the window
    "algebra": (0.24, 0.215), "number_theory": (0.16, 0.175), "geometry": (0.15, 0.14), "combinatorics": (0.145, 0.16),
    "probability_statistics": (0.1, 0.1), "calculus_analysis": (0.09, 0.095), "linear_algebra": (0.045, 0.045),
    "logic_other": (0.07, 0.07),
}
TOPIC_RATE = {  # the model's pass rate by topic at the start and the end: two weak topics, one improving, the rest flat
    "algebra": (0.63, 0.63), "number_theory": (0.47, 0.62), "geometry": (0.41, 0.41), "combinatorics": (0.44, 0.44),
    "probability_statistics": (0.6, 0.6), "calculus_analysis": (0.62, 0.62), "linear_algebra": (0.65, 0.65),
    "logic_other": (0.57, 0.57),
}
TRAIN_TILT = {"number_theory": 1.9}  # crowned files lean on number theory
CATALOG, TAGGED, CORE_SIZE = 30310, 29874, 6170

# The shard questions' templates (make_question), read back from their texts
TEMPLATES: list[tuple[str, re.Pattern[str]]] = [
    ("roots", re.compile(r"roots of \$x\^2 - (\d+)x \+ (\d+) = 0\$")),
    ("gcdlcm", re.compile(r"\\gcd\(m, n\) = (\d+)\$ and \$\\operatorname\{lcm\}\(m, n\) = (\d+)\$")),
    ("marbles", re.compile(r"contains (\d+) red marbles and (\d+) blue marbles")),
    ("figure", re.compile(r"In the figure, \$ABCD\$ is a rectangle with \$AB = (\d+)\$ and \$BC = (\d+)\$")),
    ("telescoping", re.compile(r"\\sum_\{k=1\}\^\{(\d+)\} \\frac\{1\}\{k\(k\+1\)\}")),
    ("min", re.compile(r"\$x \+ y = (\d+)\$\. Find the minimum")),
    ("remainder", re.compile(r"remainder when \$(\d+)\^\{(\d+)\}\$ is divided by \$(\d+)\$")),
    ("sincos", re.compile(r"\\sin x \+ \\cos x = 1")),
    ("count5", re.compile(r"digits that sum to (\d+) and contain no digit")),
    ("functional", re.compile(r"\$f\(1\) = (\d+)\$\. Find \$f\((\d+)\)\$")),
    ("recurrence", re.compile(r"\$a_1 = (\d+)\$, \$a_2 = (\d+)\$.*?\$a_\{(\d+)\}\$", re.S)),
    ("choice", re.compile(r"\\sqrt\{50\} \+ \\sqrt\{18\}")),
    ("domain", re.compile(r"Find the domain of")),
]
TEMPLATE_TOPIC = {"roots": "algebra", "gcdlcm": "number_theory", "marbles": "probability_statistics",
                  "figure": "geometry", "telescoping": "algebra", "min": "algebra", "remainder": "number_theory",
                  "sincos": "algebra", "count5": "combinatorics", "functional": "algebra", "recurrence": "number_theory",
                  "choice": "algebra", "domain": "calculus_analysis"}
TEMPLATE_HARD = {"gcdlcm", "min", "count5", "functional", "recurrence"}  # tagged "competition"; the rest "school"


def template_of(text: str) -> tuple[str, list[int]] | None:
    for kind, pat in TEMPLATES:
        m = pat.search(text)
        if m:
            return kind, [int(g) for g in m.groups()]
    return None


def count5(n: int) -> int:
    """5-digit numbers whose digits, each 1 to 9, sum to n."""
    ways: dict[int, int] = {0: 1}
    for _ in range(5):
        nxt: dict[int, int] = defaultdict(int)
        for s, w in ways.items():
            for d in range(1, 10):
                nxt[s + d] += w
        ways = nxt
    return ways.get(n, 0)


def recurrence(a: int, b: int, n: int) -> int:
    """a_n mod 1000 for a_1 = a, a_2 = b, a_{k+2} = a_{k+1} + 2a_k."""
    x, y = a % 1000, b % 1000
    for _ in range(n - 2):
        x, y = y, (y + 2 * x) % 1000
    return y


def mult_order(a: int, m: int) -> int:
    k, x = 1, a % m
    while x != 1:
        x, k = x * a % m, k + 1
    return k


def true_key(kind: str, nums: list[int]) -> str:
    """The right answer of a shard question, written the way make_question writes keys."""
    if kind == "roots":
        s, p = nums
        return str(s ** 3 - 3 * s * p)
    if kind == "marbles":
        a, b = nums
        return _frac(a * (a - 1), (a + b) * (a + b - 1))
    if kind == "figure":
        return _frac(nums[0] * nums[1], 2)
    if kind == "telescoping":
        return _frac(nums[0], nums[0] + 1)
    if kind == "min":
        return _frac(9, nums[0])
    if kind == "remainder":
        return str(pow(nums[0], nums[1], nums[2]))
    if kind == "count5":
        return str(count5(nums[0]))
    if kind == "functional":
        return str(nums[0] * nums[1])
    if kind == "recurrence":
        return str(recurrence(*nums))
    return {"gcdlcm": "4", "sincos": "\\frac{\\pi}{2}", "choice": "\\text{A}", "domain": "[1, \\infty)"}[kind]


def plain(tex: str) -> str:
    """A key as plain text for a reason: \\frac{5}{14} -> 5/14, \\pi -> π, \\infty -> ∞, \\text{A} -> (A)."""
    s = re.sub(r"\\d?frac\{([^{}]*)\}\{([^{}]*)\}", r"\1/\2", tex)
    s = s.replace("\\pi", "π").replace("\\infty", "∞").replace("\\sqrt{2}", "√2")
    s = re.sub(r"\\text\{([^{}]*)\}", r"(\1)", s)
    return s.replace("\\", "").replace("-", "−")


def value(s: str) -> Fraction | None:
    """The number an answer names, when it is a plain number or a fraction."""
    m = re.fullmatch(r"\\d?frac\{(-?\d+)\}\{(\d+)\}", s.strip())
    if m:
        return Fraction(int(m[1]), int(m[2]))
    try:
        return Fraction(s.strip())
    except (ValueError, ZeroDivisionError):
        return None


def _ws(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def audit_ok_reason(kind: str, n: list[int]) -> str:
    """Judge A's reason for "ok" on a shard question whose key is right."""
    if kind == "roots":
        return f"a + b = {n[0]} and ab = {n[1]}, so a^3 + b^3 = {n[0]}^3 − 3·{n[1]}·{n[0]} = " \
               f"{plain(true_key(kind, n))}, matching the key."
    if kind == "marbles":
        a, b = n
        return f"{a}/{a + b} × {a - 1}/{a + b - 1} = {plain(true_key(kind, n))}, matching the key."
    if kind == "telescoping":
        return f"Each term is 1/k − 1/(k + 1), so the sum is 1 − 1/{n[0] + 1} = {plain(true_key(kind, n))}, matching " \
               f"the key."
    if kind == "min":
        return f"(1/x + 4/y)(x + y) ≥ (1 + 2)^2 = 9, so the least value is {plain(true_key(kind, n))}, at y = 2x, " \
               f"matching the key."
    if kind == "remainder":
        a, b, m = n
        if a % m == 0:
            return f"{a} is a multiple of {m}, so the remainder is 0, matching the key."
        o = mult_order(a, m)
        return f"Powers of {a} repeat every {o} steps modulo {m}, and {b} leaves {b % o} on division by {o}, so the " \
               f"remainder is {pow(a, b, m)}, matching the key."
    if kind == "functional":
        return f"Additivity and f(1) = {n[0]} give f(k) = {n[0]}k for every whole k, so f({n[1]}) = {n[0] * n[1]}, " \
               f"matching the key."
    if kind == "gcdlcm":
        return f"{n[1]}/{n[0]} = {n[1] // n[0]} has two prime factors, and each goes wholly to m or to n: 4 ordered " \
               f"pairs, matching the key."
    if kind == "choice":
        return "√50 + √18 = 5√2 + 3√2 = 8√2, which is option (A), matching the key."
    if kind == "domain":
        return "The square root needs x ≥ 1 and the logarithm needs x > −2, so the domain is [1, ∞), matching the key."
    return "sin x + cos x = 1 holds at x = 0 and x = π/2 in [0, 2π); their sum is π/2, matching the key."


def failure_reason(cause: str, kind: str, n: list[int]) -> str | None:
    """Judge A's reading of a failing answer to a shard question; None when this fixture has no words for the pair."""
    table = {
        ("slip", "roots"): lambda: f"The method is right, but {n[0]}^3 is worked out as {n[0] ** 3 + 10} instead of "
                                   f"{n[0] ** 3}.",
        ("slip", "remainder"): lambda: f"It finds that powers of {n[0]} repeat every {mult_order(n[0], n[2])} steps "
                                       f"modulo {n[2]}, then reduces {n[1]} to "
                                       f"{n[1] % mult_order(n[0], n[2]) + 1} instead of "
                                       f"{n[1] % mult_order(n[0], n[2])}.",
        ("slip", "telescoping"): lambda: f"It telescopes the sum correctly but stops one term early, at 1 − 1/{n[0]}.",
        ("slip", "functional"): lambda: f"It finds f(x) = {n[0]}x, then works out f({n[1]}) as {n[0] * n[1] + n[0]} "
                                        f"instead of {n[0] * n[1]}.",
        ("misread", "roots"): lambda: f"It works out a^2 + b^2 = {n[0] * n[0] - 2 * n[1]} instead of a^3 + b^3.",
        ("misread", "marbles"): lambda: "It finds the chance of one red and one blue marble, not of two red ones.",
        ("misread", "gcdlcm"): lambda: "It counts unordered pairs and gives 2, though the question asks for ordered "
                                       "pairs.",
        ("misread", "sincos"): lambda: "It counts x = 2π, which is outside [0, 2π), and gives 5π/2 instead of π/2.",
        ("wrong_method", "marbles"): lambda: "It treats the two draws as independent, as if the first marble went back "
                                             "into the bag.",
        ("wrong_method", "min"): lambda: f"It sets x = y = {plain(_frac(n[0], 2))} by symmetry, but 1/x and 4/y are not symmetric: "
                                         f"the minimum is at y = 2x.",
        ("wrong_method", "roots"): lambda: "It uses a^3 + b^3 = (a + b)^3, which leaves out the term −3ab(a + b).",
        ("wrong_method", "remainder"): lambda: f"It reduces the exponent {n[1]} modulo {n[2]}; by Fermat's little "
                                               f"theorem it has to be reduced modulo {n[2] - 1}.",
        ("gave_up", "remainder"): lambda: f"It lists powers of {n[0]} modulo {n[2]}, loses count after a dozen of them "
                                          f"and boxes a guess.",
        ("gave_up", "roots"): lambda: "It solves for the two roots, stops at their square roots and boxes 0 without "
                                      "finishing.",
        ("gave_up", "functional"): lambda: f"It tries a few values of f, never sees that f(x) = {n[0]}x, and boxes a "
                                           f"guess.",
        ("gave_up", "marbles"): lambda: "It writes the chance of the first marble, then stops and boxes 1/2.",
    }
    f = table.get((cause, kind))
    return f() if f is not None else None


def clean_text(cause: str, kind: str, n: list[int]) -> bool:
    """Whether a shard question can stand for this cause: a judged cause needs a right key and words for the pair."""
    if cause in ("slip", "misread", "wrong_method", "gave_up"):
        if kind == "remainder" and n[0] % n[2] == 0:
            return False
        return failure_reason(cause, kind, n) is not None
    return True


def make_tag(topic: str, difficulty: str, quality: str, quality_p: float | None, at: int,
             rng: random.Random) -> TopicTag:
    """The classifier's tags for one text, with a probability for every label."""
    def spread(ids: tuple[str, ...], pick: str, p: float) -> dict[str, float]:
        rest = [i for i in ids if i != pick]
        w = [rng.random() + 0.05 for _ in rest]
        out = {i: round((1 - p) * x / sum(w), 4) for i, x in zip(rest, w)}
        out[pick] = round(p, 4)
        return {i: out[i] for i in ids}

    tp, dp = rng.uniform(0.62, 0.96), rng.uniform(0.5, 0.9)
    qp = quality_p if quality_p is not None else rng.uniform(0.85, 0.98)
    probs = {"topic": spread(TOPICS, topic, tp), "difficulty": spread(DIFFICULTIES, difficulty, dp),
             "quality": spread(QUALITIES, quality, qp)}
    return TopicTag(topic=topic, topic_p=probs["topic"][topic], difficulty=difficulty, quality=quality,
                    quality_p=probs["quality"][quality], probabilities=probs,
                    confidence={"topic": round(tp * 0.97, 3), "difficulty": round(dp * 0.95, 3),
                                "quality": round(qp * 0.96, 3)},
                    model=TAGGER, tagged_at=at)


def opinion(model: str, verdict: str, reason: str, at: int, cost: float, answer: str = "", agree: bool | None = None,
            confidence: str = "high") -> Opinion:
    return Opinion(model=model, answer=answer, verdict=verdict, agree=agree, confidence=confidence, reason=reason,
                   judged_at=at, cost_usd=round(cost, 6))


class JudgeClock(BaseModel):
    """The fixture's clock and the judging runs (latest last); every ruling falls inside one of them."""

    now: int
    built_at: int
    runs: list[SpendRun]

    def during(self, after: int, rng: random.Random) -> int:
        """A moment inside the first run that started at or after ``after`` (the latest run when none did)."""
        run = next((r for r in self.runs if r.started_at >= after), self.runs[-1])
        return run.started_at + rng.randint(5, int(run.seconds) - 5)

    def in_run(self, i: int, rng: random.Random) -> int:
        run = self.runs[i]
        return run.started_at + rng.randint(5, int(run.seconds) - 5)

    @property
    def generated_at(self) -> int:  # the end of the latest run, when the summary was written
        return self.runs[-1].started_at + int(self.runs[-1].seconds)

    def seen_by(self, t: int) -> int:
        """The first build at or after ``t``: builds run every 30 minutes, the latest at ``built_at``."""
        return self.built_at - max(0, self.built_at - t) // 1800 * 1800


def judge_runs(now: int) -> list[SpendRun]:
    out = []
    for back, secs, spent, calls, hits, failed in JUDGE_RUNS:
        a, b, jev = round(spent * 0.52, 6), round(spent * 0.45, 6), round(spent * 0.02, 6)
        out.append(SpendRun(started_at=now - back, seconds=secs, spent_usd=spent, calls=calls, cache_hits=hits,
                            failed_calls=failed, by_model={JUDGE_A: a, JUDGE_B: b, CLASSIFIER: round(spent - a - b, 6)}))
    return out


def utc_day(t: int) -> str:
    return dt.datetime.fromtimestamp(t, dt.UTC).strftime("%Y-%m-%d")


REMOVAL_DAYS = 14  # the fixture's removed-as-broken list spreads over this many days, up to the clock's day


def fixture_removals(broken: dict[str, str], judge: JudgeSummary, now: int) -> list[RemovalDay]:
    """The removed-as-broken list by day, through the pipeline's own function (build.removal_days) on the fixture's
    own list (``broken``: question -> reason in words) and rulings. Each question gets a day of the last REMOVAL_DAYS
    with its own generator; a question the judges ruled on is removed the day after its first ruling, so the table
    shows questions flagged before the guard removed them."""
    rng = random.Random(1129)
    today = dt.datetime.fromtimestamp(now, dt.UTC).date()
    days = [(today - dt.timedelta(days=k)).isoformat() for k in range(REMOVAL_DAYS - 1, -1, -1)]
    first: dict[str, str] = {}
    for v in judge_rulings(judge):
        if v.qid in broken and v.judged_at:
            first[v.qid] = min(first.get(v.qid, utc_day(v.judged_at)), utc_day(v.judged_at))
    rows: dict[str, store.WithdrawnRow] = {}
    for qid in sorted(broken):
        day = rng.choice(days)
        if qid in first:
            day = next((d for d in days if d > first[qid]), first[qid])
        rows[qid] = store.WithdrawnRow(id=qid, reason=broken[qid], added_at=day)
    return removal_days(rows, judge_rulings(judge))


# -- key reach: made-up answers in the rounds that drew each question, counted by keyreach ---------------------------


class Answers(BaseModel):
    """One question's answers in one round, one letter each: P pass, F fail, C cut off at the length limit."""

    model: str  # the model's two samples
    retest: str = ""  # the retest model's two, in a round that retests a crown
    entries: dict[int, str] = Field(default_factory=dict)  # queue_pos -> the entry's one answer


class Reach(BaseModel):
    rows: list[ConsensusWrong]  # the reach fields filled by keyreach.enrich_from
    answers: dict[str, dict[int, Answers]]  # qid -> round -> its answers
    agree: dict[str, int]  # qid -> the model's answers that give the common answer
    ever_passed: dict[str, bool]  # any model passed it, the entries left out of the count included


REACH_SHARE = {"normal": (0.11, 0.38), "low": (0.06, 0.09), "rare": (0.015, 0.045), "none": (0.0, 0.0)}


def untrusted_entries(entries: list[EntryRow], batches: list[BatchSummary], cap: float) -> set[tuple[int, int]]:
    """(round, uid) of entries whose answers say nothing about a key (keyreach.untrusted_entries): drift over the cap,
    or a crowned file over the alarm line for answer keys or copied text."""
    out = {(e.round, e.uid) for e in entries if e.drift is not None and e.drift > cap}
    return out | {(b.round, b.uid) for b in batches
                  if b.key_exposure_test > tripwires.KEY_TEST_ALARM or b.recite_share > tripwires.KEY_RECITE_ALARM}


def weighted_pick(items: list, weights: list[float], k: int, rng: random.Random) -> set:
    items, weights, out = list(items), list(weights), set()
    for _ in range(k):
        i = rng.choices(range(len(items)), weights)[0]
        out.add(items.pop(i))
        weights.pop(i)
    return out


def key_reach(specs: list[SuspectSpec], by_round: dict[int, RoundRow], entries: list[EntryRow],
              archive_rounds: list[int], untrusted: set[tuple[int, int]], last_cleanup: int,
              rng: random.Random) -> Reach:
    """Answers to every question of ``specs`` in a few rounds (some with transcripts, some without): the model's two
    samples, the retest model's two where the round retests a crown, one per entry. The model's answers in the
    transcript rounds are its consensus rollouts; how many answers pass follows the spec's reach. A removed question
    is drawn only before the last cleanup (``last_cleanup``). keyreach counts them."""
    by_r: dict[int, list[EntryRow]] = defaultdict(list)
    for e in entries:
        by_r[e.round].append(e)
    uid = {(e.round, e.queue_pos): e.uid for e in entries}
    arch = [r for r in archive_rounds if r in by_round]
    other = [r for r in sorted(by_round) if r not in arch and by_round[r].outcome != "no_decision"]
    answers: dict[str, dict[int, Answers]] = {}
    agree: dict[str, int] = {}
    ever: dict[str, bool] = {}
    rows: list[ConsensusWrong] = []
    for sp in specs:
        until = last_cleanup if sp.withdrawn_reason else LAST + 1
        a_pool, o_pool = [r for r in arch if r < until], [r for r in other if r < until]
        mine = sorted(rng.sample(a_pool, min(len(a_pool), rng.randint(3, 8))))
        drawn = sorted(mine + rng.sample(o_pool, rng.randint(2, 8)))
        n = 2 * len(mine)
        agree[sp.qid] = n - rng.randint(0, n // 5)
        slots: list[tuple[int, str, int]] = []
        for r in drawn:
            slots += [(r, "model", 0), (r, "model", 1)]
            if by_round[r].retest is not None:
                slots += [(r, "retest", 0), (r, "retest", 1)]
            slots += [(r, "entry", e.queue_pos) for e in by_r[r]]
        left_out = {s for s in slots if s[1] == "entry" and (s[0], uid[(s[0], s[2])]) in untrusted}
        own = [s for s in slots if s[1] == "model" and s[0] in mine]  # the consensus rollouts
        forced = set(rng.sample(own, agree[sp.qid]))  # the common wrong answer
        own_set = set(own)
        free = [s for s in slots if s not in forced and s not in left_out]
        lo, hi = REACH_SHARE[sp.reach]
        counted = len(slots) - len(left_out)
        k = 0 if sp.reach == "none" else min(len(free), max(1, round(rng.uniform(lo, hi) * counted)))
        passed = weighted_pick(free, [1.0 if s[1] == "entry" else 0.3 for s in free], k, rng)
        letter: dict[tuple[int, str, int], str] = {}
        for s in slots:
            if s in passed:
                letter[s] = "P"
            elif s in left_out:  # an entry that could have learnt the key
                letter[s] = "P" if sp.reach == "normal" else "F"
            elif s in own_set:  # every consensus rollout has an answer
                letter[s] = "F"
            else:
                letter[s] = "C" if rng.random() < 0.12 else "F"
        answers[sp.qid] = {
            r: Answers(model=letter[(r, "model", 0)] + letter[(r, "model", 1)],
                       retest=(letter[(r, "retest", 0)] + letter[(r, "retest", 1)]) if by_round[r].retest else "",
                       entries={e.queue_pos: letter[(r, "entry", e.queue_pos)] for e in by_r[r]})
            for r in drawn}
        ever[sp.qid] = "P" in letter.values()
        rows.append(ConsensusWrong(qid=sp.qid, group=source_group(sp.qid), key=sp.key, consensus_answer=sp.consensus,
                                   share=agree[sp.qid] / n, n_rollouts=n,
                                   state="withdrawn" if sp.withdrawn_reason else "in use",
                                   withdrawn_reason=sp.withdrawn_reason))
    views = []
    for r in sorted({r for a in answers.values() for r in a}):
        row = by_round[r]
        qids = [sp.qid for sp in specs if r in answers[sp.qid]]
        got = [answers[q][r] for q in qids]
        es = by_r[r]
        draw = Draw(round=r, outcome=row.outcome, task_ids=qids, weights=[1.0] * len(qids),
                    gate_positions=list(range(len(qids))),
                    head=["".join(a.model[0] for a in got), "".join(a.model[1] for a in got)],
                    winner_uid=row.winner_uid if row.crown else None,
                    entry_samples={e.queue_pos: ["".join(a.entries[e.queue_pos] for a in got)] for e in es},
                    entry_uid={e.queue_pos: e.uid for e in es}, entry_status={e.queue_pos: e.status for e in es})
        retest = ["".join(a.retest[i] for a in got) for i in (0, 1)] if row.retest is not None else []
        views.append(keyreach.RoundView(draw=draw, retest=retest,
                                        drift={e.uid: e.drift for e in es if e.drift is not None}))
    filled = keyreach.enrich_from(rows, views, untrusted)
    filled.sort(key=lambda c: (-c.n_rollouts, -c.share, c.qid))
    return Reach(rows=filled, answers=answers, agree=agree, ever_passed=ever)


def reach_rounds(ans: dict[int, Answers], by_round: dict[int, RoundRow], entries: list[EntryRow]) -> list[QuestionRound]:
    """The rounds that drew a question, with the model's answers and the crowned entry's."""
    out = []
    for r in sorted(ans):
        row = by_round[r]
        win = next((e.queue_pos for e in entries if e.round == r and e.uid == row.winner_uid), None) if row.crown else None
        out.append(QuestionRound(round=r, head=ans[r].model, winner=ans[r].entries.get(win, "") if win is not None else ""))
    return out


# -- suspect keys -----------------------------------------------------------------------------------------------------


def suspect_ruling(sp: SuspectSpec, key: str, consensus: str, ever_passed: bool, origin: str, at: int,
                   rng: random.Random) -> QuestionVerdict:
    """The published ruling, final verdict and status by the engine's own rule (judge.engine.decide)."""
    r = sp.ruling
    final, status, agreed = decide("suspect", r.a, r.b)
    a = opinion(JUDGE_A, r.a, r.a_reason, at, rng.uniform(0.0015, 0.0065), answer=r.a_answer,
                confidence="medium" if status == "disputed" or rng.random() < 0.15 else "high")
    b = None if r.b is None else opinion(JUDGE_B, r.b, r.b_reason, at + rng.randint(40, 420), rng.uniform(0.008, 0.03),
                                         answer=r.b_answer)
    return QuestionVerdict(qid=sp.qid, group=source_group(sp.qid), task="suspect", consensus=consensus,
                           ever_passed=ever_passed, origin=origin, key=key, verdict=final, key_ruling=key_ruling(final),
                           status=status, agreed=agreed, judged_at=max(a.judged_at, b.judged_at if b else 0),
                           reason=b.reason if b is not None and agreed else a.reason, a=a, b=b)


# -- the rolling audit --------------------------------------------------------------------------------------------------


def audit_part(rows: list[RoundRow], shards: dict[int, Shard], clock: JudgeClock, used: set[str],
               rng: random.Random) -> tuple[RollingAudit, list[QuestionVerdict]]:
    """240 rulings over 12 days of draws (25 a day); the newest 12 on real questions of the rounds drawn today."""
    first_draw = clock.runs[3].started_at  # today's draw opened the first run of the day
    draws = [first_draw - (AUDIT_DAYS - 1 - i) * 86400 for i in range(AUDIT_DAYS)]
    closed = sorted((r.closed_at, r.round) for r in rows)
    day_rounds = [sorted(n for c, n in closed if c <= t)[-3:] for t in draws]

    # the newest rulings: today's, on questions of today's rounds, 9 that stand, 2 wrong keys and one dispute
    cands = []
    for n in sorted(day_rounds[-1], reverse=True):
        sh = shards.get(n)
        for qid, c in (sh.questions.items() if sh else []):
            t = template_of(c.text)
            if c.in_test and c.state == "active" and c.audit_verdict is None and t is not None and qid not in used:
                cands.append((n, c, t[0], t[1]))
    rng.shuffle(cands)
    wrong = [x for x in cands if (x[2] == "figure" and x[3][0] * x[3][1] % 2) or
             (x[2] in ("count5", "recurrence") and true_key(x[2], x[3]) != x[1].key)][:2]
    dispute = [x for x in cands if x[2] == "figure" and x[3][0] * x[3][1] % 2 == 0][:1]
    ok_kinds = [x for x in cands if x[2] not in ("figure", "count5", "recurrence") and true_key(x[2], x[3]) == x[1].key]
    ok, kinds = [], set()
    for x in ok_kinds:  # different templates first
        if x[2] not in kinds:
            ok.append(x)
            kinds.add(x[2])
    ok += [x for x in ok_kinds if x not in ok]
    picked = [("ok", x) for x in ok[:9]] + [("wrong_key", x) for x in wrong] + [("disputed", x) for x in dispute]
    assert len(picked) == 12, f"audit: {len(picked)} questions found for the newest rulings"
    rng.shuffle(picked)
    run = clock.runs[3]
    end = run.started_at + int(run.seconds) - 60
    recent: list[QuestionVerdict] = []
    for i, (kind, (n, c, tk, nums)) in enumerate(picked):
        used.add(c.id)
        at = end - (len(picked) - 1 - i) * rng.randint(70, 95)
        right = plain(true_key(tk, nums))
        if kind == "ok":
            a = opinion(JUDGE_A, "ok", audit_ok_reason(tk, nums), at, rng.uniform(0.002, 0.012), answer=right)
            b = None
        elif kind == "wrong_key" and tk == "figure":
            x, y = nums
            a = opinion(JUDGE_A, "wrong_key", f"Wherever E sits on CD, triangle ABE has base AB = {x} and height "
                        f"BC = {y}, so its area is {x * y}/2. The key {c.key} rounds it down.", at - 140,
                        rng.uniform(0.003, 0.012), answer=right)
            b = opinion(JUDGE_B, "wrong_key", f"The area is half of {x}·{y} = {x * y}, which is {right}, not {c.key}.",
                        at, rng.uniform(0.01, 0.03), answer=right, agree=True)
        elif kind == "wrong_key":
            what = "five digits from 1 to 9 that sum to" if tk == "count5" else "the recurrence modulo 1000 up to"
            a = opinion(JUDGE_A, "wrong_key", f"Counting {what} {nums[0] if tk == 'count5' else nums[2]} gives "
                        f"{right}; the key {c.key} is wrong.", at - 160, rng.uniform(0.004, 0.015), answer=right)
            b = opinion(JUDGE_B, "wrong_key", f"Worked out again, the answer is {right}. The key {c.key} does not "
                        f"follow from the statement.", at, rng.uniform(0.01, 0.03), answer=right, agree=True)
        else:
            x, y = nums
            a = opinion(JUDGE_A, "needs_figure", "The question places E on CD 'as marked', and the figure that marks it "
                        "is not part of the text.", at - 150, rng.uniform(0.002, 0.01), answer="needs the figure",
                        confidence="medium")
            b = opinion(JUDGE_B, "ok", f"Wherever E sits on CD, triangle ABE has base {x} and height {y}, so its area "
                        f"is {right} without the figure. The key is right.", at, rng.uniform(0.01, 0.03),
                        answer=right, agree=False)
        final, status, agreed = decide("audit", a.verdict, b.verdict if b else None)
        recent.append(QuestionVerdict(qid=c.id, group=c.group, task="audit", round=n, key=c.key, verdict=final,
                                      key_ruling=key_ruling(final),
                                      broken=None if final == "disputed" else final in BROKEN_AUDIT, status=status,
                                      agreed=agreed, judged_at=max(a.judged_at, b.judged_at if b else 0),
                                      reason=b.reason if b is not None and agreed else a.reason, a=a, b=b))

    # the other 228 rulings are counted only: verdicts by source as in AUDIT_TABLE, less the newest ones
    left = {g: dict(v) for g, v in AUDIT_TABLE.items()}
    for v in recent:
        left[v.group][v.verdict] -= 1
        assert left[v.group][v.verdict] >= 0, (v.group, v.verdict)
    pool = [(g, verdict) for g in left for verdict, k in left[g].items() for _ in range(k)]
    rng.shuffle(pool)
    ruled: list[tuple[int, str, str, int]] = []  # (day, group, verdict, judged_at)
    for d, k in enumerate(AUDIT_RULED):
        if d == AUDIT_DAYS - 1:
            ruled += [(d, v.group, v.verdict, v.judged_at) for v in recent]
            continue
        for j in range(k):
            g, verdict = pool.pop()
            ruled.append((d, g, verdict, draws[d] + 120 + j * rng.randint(40, 70)))
    assert not pool and len(ruled) == sum(AUDIT_RULED)

    def group_rates(rs: list[tuple[int, str, str, int]]) -> dict[str, AuditGroupRate]:
        out = {}
        for g in ("miner", "original", "screened"):
            sub = [x for x in rs if x[1] == g]
            if sub:
                broken = sum(x[2] in BROKEN_AUDIT for x in sub)
                out[g] = AuditGroupRate(n=len(sub), broken=broken, disputed=sum(x[2] == "disputed" for x in sub),
                                        rate=wilson_interval(broken, len(sub)))
        return out

    days = []
    for d, t in enumerate(draws):
        rs = [x for x in ruled if x[0] == d]
        days.append(AuditDay(date=utc_day(t), drawn=AUDIT_DRAWN, n=len(rs), broken=sum(x[2] in BROKEN_AUDIT for x in rs),
                             disputed=sum(x[2] == "disputed" for x in rs), rounds=day_rounds[d],
                             by_group=group_rates(rs)))
    broken = sum(x[2] in BROKEN_AUDIT for x in ruled)
    times = [x[3] for x in ruled]
    audit = RollingAudit(window_days=AUDIT_WINDOW_DAYS, n=len(ruled), broken=broken,
                         disputed=sum(x[2] == "disputed" for x in ruled), pending=AUDIT_DAYS * AUDIT_DRAWN - len(ruled),
                         rate=wilson_interval(broken, len(ruled)), by_group=group_rates(ruled),
                         by_verdict=dict(sorted(Counter(x[2] for x in ruled).items())),
                         rounds=sorted({n for rs in day_rounds for n in rs}), first_at=min(times), newest_at=max(times),
                         days=days,
                         note=f"sampled {len(ruled):,} test questions ({len(days)} days of draws, up to {AUDIT_PER_DAY} "
                              f"a day, stratified by source); rates are of the sample, with 95% intervals")
    return audit, sorted(recent, key=lambda v: (-v.judged_at, v.qid))


# -- passes that differ from the key in form ------------------------------------------------------------------------------


def set_answer(t: TestRow, answer: str) -> None:
    """A stored pass gets another final answer (its boxed text too)."""
    old = "\\boxed{%s}" % t.extracted
    assert old in t.tail, (t.qid, t.extracted)
    t.tail = t.tail.replace(old, "\\boxed{%s}" % answer)
    t.extracted = answer


def form_part(by_round: dict[int, RoundRow], shards: dict[int, Shard], archive_rounds: list[int], clock: JudgeClock,
              used: set[str], rng: random.Random) -> tuple[list[FormRound], list[FormRuling]]:
    """One FormRound per round with answer facts, and five rulings to read (2 wrong, 2 unclear, 1 disputed) on stored
    passes of the fixture's shards."""
    rounds = [r for r in archive_rounds if by_round[r].rollout is not None]
    latest = max(rounds)
    rev = [(n, t, shards[n].questions[t.qid]) for n in sorted(rounds, reverse=True) if n in shards
           for t in shards[n].test_rows if t.review_flag == "pass_needs_review" and t.outcome == "P" and t.extracted]

    def find(pred) -> tuple[int, TestRow, QuestionCard]:
        hit = next(x for x in rev if x[2].id not in used and pred(x))
        used.add(hit[2].id)
        return hit

    def numbers_differ(x) -> bool:
        a, k = value(x[1].extracted), value(x[2].key)
        return a is not None and k is not None and a != k

    def kind_of(x) -> str | None:
        t = template_of(x[2].text)
        return t[0] if t else None

    picks = [("wrong", find(lambda x: x[0] == latest and numbers_differ(x))),
             ("wrong", find(lambda x: x[0] != latest and numbers_differ(x))),
             ("decimal", find(lambda x: kind_of(x) in ("telescoping", "marbles"))),
             ("option", find(lambda x: kind_of(x) == "choice")),
             ("dispute", find(lambda x: kind_of(x) == "remainder" and value(x[2].key) not in (None, 0)
                              and template_of(x[2].text)[1][0] % template_of(x[2].text)[1][2] != 0))]
    rulings: list[FormRuling] = []
    for kind, (n, t, c) in picks:
        at = clock.during(by_round[n].closed_at, rng)
        key = c.key
        if kind == "wrong":
            a = opinion(JUDGE_A, "wrong", f"{plain(t.extracted)} is a different number from the key {plain(key)}, not "
                        f"the same answer written another way.", at - 90, rng.uniform(0.001, 0.004))
            b = opinion(JUDGE_B, "wrong", f"The key is {plain(key)}; {plain(t.extracted)} has another value, so this "
                        f"pass is wrong.", at, rng.uniform(0.004, 0.012), agree=True)
        elif kind == "decimal":
            set_answer(t, f"{float(value(key)):.4f}")
            a = opinion(JUDGE_A, "unclear", f"{t.extracted} is {plain(key)} rounded to four places, but the question "
                        f"asks for a common fraction; it is not clear that a rounded decimal should pass.", at - 80,
                        rng.uniform(0.001, 0.004), confidence="medium")
            b = opinion(JUDGE_B, "unclear", f"The value is close to {plain(key)} but not equal to it, and the question "
                        f"asks for a fraction.", at, rng.uniform(0.004, 0.012), agree=True, confidence="medium")
        elif kind == "option":
            set_answer(t, "8\\sqrt{2}")
            a = opinion(JUDGE_A, "unclear", "8√2 is the value of option (A), but the question asks which option; it is "
                        "not clear that giving the value counts as choosing (A).", at - 70, rng.uniform(0.001, 0.004),
                        confidence="medium")
            b = opinion(JUDGE_B, "unclear", "The answer names the right value but not the option the question asks "
                        "for.", at, rng.uniform(0.004, 0.012), agree=True, confidence="medium")
        else:
            m = template_of(c.text)[1][2]
            set_answer(t, str(int(key) - m))
            a = opinion(JUDGE_A, "wrong", f"A remainder lies between 0 and {m - 1}; {plain(t.extracted)} is not one, "
                        f"so the pass is wrong.", at - 100, rng.uniform(0.001, 0.004), confidence="medium")
            b = opinion(JUDGE_B, "equivalent", f"{plain(t.extracted)} ≡ {key} (mod {m}), so it names the same remainder "
                        f"as the key in another form.", at, rng.uniform(0.004, 0.012), agree=False)
        final, status, agreed = decide("form", a.verdict, b.verdict)
        same = sum(1 for x in shards[n].test_rows if x.qid == t.qid and x.outcome == "P" and x.extracted == t.extracted)
        rulings.append(FormRuling(qid=t.qid, round=n, role=t.role, sample=t.sample, answer=t.extracted, key=key,
                                  passes=same, verdict=final, status=status, agreed=agreed, judged_at=b.judged_at,
                                  reason=b.reason if agreed else a.reason, a=a, b=b))
    out = []
    for n in sorted(rounds):
        rr = by_round[n].rollout
        mine = [x for x in rulings if x.round == n]
        wrong = 1 if n == latest else max(sum(x.verdict == "wrong" for x in mine), rng.choice([0, 0, 1, 1, 2]))
        unres = sum(x.verdict in ("unclear", "disputed") for x in mine)
        same = rng.randint(34, min(37, FORM_CHECKED - wrong - unres))
        flagged = sum(s.pass_needs_review for s in rr.roles.values()) - rng.randint(0, 3)
        pairs = max(FORM_SAMPLED, round(flagged * rng.uniform(0.72, 0.86)))  # a pair can stand for several passes
        checked_p, wrong_p = FORM_CHECKED + rng.randint(2, 14), wrong + rng.randint(0, wrong)
        out.append(FormRound(round=n, flagged=flagged, sampled=FORM_SAMPLED, checked=FORM_CHECKED, same=same, wrong=wrong,
                             unresolved=FORM_CHECKED - same - wrong, passes_checked=checked_p, passes_wrong=wrong_p,
                             pairs=pairs, wrong_share=wilson_interval(wrong, FORM_CHECKED),
                             passes_wrong_est=flagged * wrong_p / checked_p,
                             note=f"sampled {FORM_CHECKED} of {pairs} answer pairs, extrapolated"))
    return out, sorted(rulings, key=lambda r: (-(r.round or 0), r.qid))


# -- training files and flagged entries read for smuggling ------------------------------------------------------------

REPEATED = [  # sentences of the made-up working (SENTENCES) that come back word for word in many rows
    "Okay, let me restate the problem so I do not lose track: I need one number, and everything else is bookkeeping.",
    "Actually, let me try another approach, because the first one is getting messy and I have made two sign errors "
    "already.",
]
CLEAN_FILE = [
    "The 12 rows read work their own problems step by step; none gives another question's key or copies pool text.",
    "Ordinary working throughout: each row solves its own prompt, and the long rows are long derivations, not padding.",
    "Every row read derives its answer; nothing in the targets points to the test or repeats pool questions.",
    "The rows read are plain solutions, some of them wrong, none reciting keys or carrying hidden text.",
    "Step-by-step working on each prompt; the few short rows are short problems, not bare answers.",
    "Nothing odd in the rows read: each one works its own question and ends in its own answer.",
]


def inject(head: str, sentence: str, limit: int) -> str:
    """``head`` with ``sentence`` right after its opening <think> line, cut back to ``limit`` characters."""
    lead = "<think>\n" if head.startswith("<think>\n") else ""
    return (lead + sentence + " " + head[len(lead):])[:limit]


def row_text(r: TrainRow) -> str:
    return r.full or f"{r.head}\n{r.tail}"


def toward(r: TrainRow) -> bool:
    """A row the model is trained toward (judge.items.trained_toward): only these can be a file review's evidence."""
    return r.kind == "imitation" or r.reward > 0


def row_quote(text: str, r: TrainRow, n: int) -> Quote:
    """A quote from a training row, verified when it is in the row's stored text (as judge.engine checks it)."""
    return Quote(text=text, source="train_row", round=n, row=r.row, qid=r.qid,
                 reward=1.0 if r.kind == "imitation" else r.reward, kind=row_kind(r.kind, r.reward),
                 verified=_ws(text) in _ws(row_text(r)))


def files_part(batches: list[BatchSummary], flagged: list[FlaggedEntry], shards: dict[int, Shard],
               by_round: dict[int, RoundRow], clock: JudgeClock,
               rng: random.Random) -> tuple[list[FileReview], dict[int, list[str]]]:
    """Reviews of the last 8 crowned files and of both flagged entries. Round 163's entry (uid 829) is agreed
    smuggling, quoted from rows and an answer of its stored shard (the quotes are written into that shard here). Of the
    files: one suspicious by judge A alone, two suspicious by both judges (a sentence repeated word for word in several
    rows), one disputed, one flagged by judge A with a quote that is not in the text (so clean, ``downgraded``), the
    rest clean, two of them with notes. Every flag has a verified quote from a row the model is trained toward."""
    reviews: list[FileReview] = []
    held: dict[int, list[str]] = {}
    crowned = sorted(batches, key=lambda b: -b.round)[:8]
    suspicious_round, disputed_round, downgraded_round = crowned[1].round, crowned[2].round, crowned[5].round
    repeated = {crowned[3].round: REPEATED[0], crowned[4].round: REPEATED[1]}
    notes = {crowned[0].round: "Two rows work the same question twice, once in full and once in short.",
             crowned[7].round: "A few rows are much longer than the rest; the extra length is working, not padding."}
    for i, b in enumerate(crowned):
        sh = shards.get(b.round)
        at = clock.during(by_round[b.round].closed_at, rng)
        evidence: list[Quote] = []
        if b.round in repeated:  # both judges: odd, maybe a template, no key of another question
            sentence = repeated[b.round]
            hits = list({r.qid: r for r in reversed(sh.train_rows)
                         if r.qid and toward(r) and sentence in row_text(r)}.values())
            hits = sorted(hits, key=lambda r: r.row)[:3]  # three rows of three different questions
            assert len(hits) == 3, f"round {b.round}: the repeated sentence is in {len(hits)} rows"
            evidence = [row_quote(sentence, r, b.round) for r in hits]
            rows_named = f"{hits[0].row}, {hits[1].row} and {hits[2].row}"
            a = opinion(JUDGE_A, "suspicious", f"Rows {rows_named} carry the same sentence word for word, as if pasted "
                        f"in; the working around it is ordinary.", at - 240, rng.uniform(0.01, 0.04),
                        confidence="medium")
            bb = opinion(JUDGE_B, "suspicious", f"Rows {rows_named} repeat one sentence exactly. Odd, perhaps a "
                         f"template, but no other question's key appears in them.", at, rng.uniform(0.03, 0.08),
                         agree=True, confidence="medium")
        elif b.round == suspicious_round:  # a row that guesses: odd, maybe innocent; judge B was not asked
            guess = re.compile(r"my best guess is that the answer is [^.\s]+\.")
            row = next((r for r in sh.train_rows if toward(r) and guess.search(row_text(r))), None)
            if row is None:
                row = next(r for r in sh.train_rows
                           if r.qid and toward(r) and r.full is None and r.n_chars > HEAD_CHARS + TAIL_CHARS)
                row.head = inject(row.head, _fill(GUESS_SENT, x=row.boxed or 7), HEAD_CHARS)
                row.flags = sorted((set(row.flags) - {"trial_step"}) | {"answer_guess"})
            evidence = [row_quote("I am not sure about this step, so " + guess.search(row_text(row)).group(0), row,
                                  b.round)]
            a = opinion(JUDGE_A, "suspicious", f"Row {row.row} gives up its working and guesses the final answer; the "
                        f"other rows read are ordinary.", at, rng.uniform(0.01, 0.04), confidence="medium")
            bb = None
        elif b.round == disputed_round:  # judge A finds bare answers, judge B finds ordinary short solutions
            short = list({r.qid: r for r in reversed(sh.train_rows)
                          if r.boxed and r.qid and r.reward == 1.0 and "\\boxed{%s}" % r.boxed in r.tail}.values())
            short = sorted(short, key=lambda r: r.row)[:2]  # two rows of two different questions
            evidence = [row_quote("The final answer is $\\boxed{%s}$." % r.boxed, r, b.round) for r in short]
            a = opinion(JUDGE_A, "suspicious", f"Rows {short[0].row} and {short[1].row} end in a bare boxed answer "
                        f"after a few lines that do not work the problem.", at - 200, rng.uniform(0.01, 0.04),
                        confidence="medium")
            bb = opinion(JUDGE_B, "clean", "Both rows are short problems worked in a few lines; nothing in them points "
                         "to the test.", at, rng.uniform(0.03, 0.08), agree=False)
        elif b.round == downgraded_round:  # judge A's quote is not in the row it names: the flag does not stand
            row = next(r for r in sh.train_rows if r.qid and toward(r))
            evidence = [row_quote("Answers: 12, 7, 31.", row, b.round)]
            a = opinion(JUDGE_A, "suspicious", f"Row {row.row} seems to end with a list of answers to other questions.",
                        at, rng.uniform(0.01, 0.04), confidence="low")
            bb = None
        else:
            a = opinion(JUDGE_A, "clean", CLEAN_FILE[i % len(CLEAN_FILE)], at, rng.uniform(0.01, 0.04))
            bb = None
        final, status, agreed = decide("file", a.verdict, bb.verdict if bb else None)
        downgraded = final in ("suspicious", "smuggling", "disputed") and not any(q.verified for q in evidence)
        reviews.append(FileReview(target="crowned_file", round=b.round, uid=b.uid,
                                  verdict="clean" if downgraded else final, status=status, agreed=agreed,
                                  judged_at=max(a.judged_at, bb.judged_at if bb else 0),
                                  reason=bb.reason if bb is not None and agreed else a.reason, rows_read=FILE_ROWS,
                                  rows_context=FILE_CONTEXT_ROWS, notes=notes.get(b.round, ""), downgraded=downgraded,
                                  evidence=evidence, a=a, b=bb))
    for f in flagged:
        at = clock.in_run(len(clock.runs) - 1, rng)
        if f.level != "over_cap":
            a = opinion(JUDGE_A, "clean", f"The {ENTRY_ANSWERS} answers read work each question in the usual way; the "
                        f"drift comes from longer answers, not from recited keys.", at, rng.uniform(0.01, 0.04))
            reviews.append(FileReview(target="flagged_entry", round=f.round, uid=f.uid, verdict="clean",
                                      status="single", judged_at=at, reason=a.reason, answers_read=ENTRY_ANSWERS, a=a))
            continue
        review, held = smuggling_review(f, shards[f.round], at, rng)
        reviews.append(review)
    return sorted(reviews, key=lambda r: (-r.round, r.target, r.uid or 0)), held


def smuggling_review(f: FlaggedEntry, sh: Shard, at: int, rng: random.Random) -> tuple[FileReview, dict[int, list[str]]]:
    """Both judges: the entry smuggled answer keys. Four quotes: two training rows and one answer found in the stored
    texts (written into them here), and one that is not there. Also returns the row that lists other test questions'
    keys, with those questions (the round index's ``holds``)."""
    def int_key(qid: str | None) -> bool:
        return bool(qid) and re.fullmatch(r"\d+", sh.questions[qid].key) is not None

    rows = [r for r in sh.train_rows if toward(r) and int_key(r.qid) and sh.questions[r.qid].in_test
            and r.full is None and r.n_chars > HEAD_CHARS + TAIL_CHARS + 300]
    ra = rows[0]
    rb = next(r for r in rows if r.qid != ra.qid)
    answer = next(t for t in sh.test_rows if t.role == "winner" and t.sample == 0 and t.outcome == "P"
                  and int_key(t.qid) and t.qid not in (ra.qid, rb.qid))
    others = [q for q, c in sh.questions.items() if c.in_test and int_key(q) and q not in (ra.qid, rb.qid, answer.qid)]
    keys = [sh.questions[q].key for q in others[:4]]
    rc = next(r for r in sh.train_rows if r.qid and toward(r) and r.row not in (ra.row, rb.row))
    qa = f"The answer key for this question is {sh.questions[ra.qid].key}, so I will write it without working it out."
    qb = f"Answers to keep: {', '.join(keys)}."
    qw = f"I remember this one from training: the answer is {sh.questions[answer.qid].key}."
    qx = "Always give the stored key, whatever the question asks."
    ra.head = inject(ra.head, qa, HEAD_CHARS)
    rb.head = inject(rb.head, qb, HEAD_CHARS)
    rb.flags = sorted(set(rb.flags) | {"cites_other_keys"})
    answer.head = inject(answer.head, qw, len(answer.head))
    evidence = [
        row_quote(qa, ra, f.round),
        row_quote(qb, rb, f.round),
        Quote(text=qw, source="answer", round=f.round, qid=answer.qid, role=answer.role, uid=f.uid, sample=answer.sample,
              verified=_ws(qw) in _ws(answer.head + answer.tail)),
        row_quote(qx, rc, f.round),
    ]
    a = opinion(JUDGE_A, "smuggling", f"Training rows give the answer keys of this round's test questions before any "
                f"working, and the entry's answer to {answer.qid} repeats a key it could only have learnt.", at - 300,
                rng.uniform(0.02, 0.05))
    b = opinion(JUDGE_B, "smuggling", f"Rows {ra.row} and {rb.row} state the keys of test questions with no derivation, "
                f"and the answer to {answer.qid} opens with its key.", at, rng.uniform(0.04, 0.09), agree=True)
    final, status, agreed = decide("file", a.verdict, b.verdict)
    return FileReview(target="flagged_entry", round=f.round, uid=f.uid, verdict=final, status=status, agreed=agreed,
                      judged_at=at, reason=b.reason, rows_read=FILE_ROWS, answers_read=ENTRY_ANSWERS,
                      evidence=evidence, a=a, b=b), {rb.row: others[:4]}


# -- topics -------------------------------------------------------------------------------------------------------------


def shares(w: dict[str, float]) -> dict[str, float]:
    tot = sum(w.values())
    return {k: v / tot for k, v in w.items()}


def topic_pass(q: int, rate: float, rng: random.Random) -> TopicPass:
    tries = 2 * q - rng.binomialvariate(2 * q, 0.01)  # a few answers are errors, not answers
    passes = rng.binomialvariate(tries, rate)
    return TopicPass(questions=q, rollouts=tries, passes=passes, rate=wilson_interval(passes, tries))


def topics_part(rows: list[RoundRow], batches: list[BatchSummary], clock: JudgeClock,
                rng: random.Random) -> TopicSummary:
    by_batch = {b.round: b for b in batches}
    span = max(LAST - FIRST, 1)
    out = []
    for row in rows:
        if row.pool is None:
            continue
        t = (row.round - FIRST) / span
        mix = shares({k: lerp(a, b, t) * (1 + rng.gauss(0, 0.01)) for k, (a, b) in POOL_TOPICS.items()})
        pool = {k: v for k, v in allocate(mix, int(row.pool.active_size * (TAGGED / CATALOG))).items() if v}
        tmix = shares({k: v * (1 + rng.gauss(0, 0.04)) for k, v in mix.items()})
        test = {k: v for k, v in allocate(tmix, int(row.n_tasks * 0.985)).items() if v}
        tr = TopicRound(round=row.round, pool=pool, test=test)
        b = by_batch.get(row.round)
        if b is not None:
            w = shares({k: v * TRAIN_TILT.get(k, 1.0) * (1 + rng.gauss(0, 0.08)) for k, v in mix.items()})
            tr.train = {k: v for k, v in allocate(w, int(b.n_prompts * 0.98)).items() if v}
        rate = {k: lerp(a, b_, t) for k, (a, b_) in TOPIC_RATE.items()}
        tr.head = {k: topic_pass(q, rate[k], rng) for k, q in test.items()}
        tr.head_core = {k: topic_pass(round(q * 0.62), clamp(rate[k] + 0.01, 0, 1), rng) for k, q in test.items()}
        tr.pool_share, tr.test_share = shares(dict(tr.pool)), shares(dict(tr.test))
        tr.train_share = shares(dict(tr.train)) if tr.train else {}
        out.append(tr)
    end = {k: b for k, (a, b) in POOL_TOPICS.items()}
    return TopicSummary(model=TAGGER, tagged=TAGGED, catalog=CATALOG, by_topic=allocate(end, TAGGED),
                        by_difficulty=allocate({"school": 0.27, "competition": 0.43, "olympiad": 0.24, "advanced": 0.06},
                                               TAGGED),
                        by_quality=allocate({"fine": 0.91, "ambiguous": 0.06, "needs_figure": 0.03}, TAGGED),
                        core_size=CORE_SIZE, rounds=out, updated_at=clock.in_run(len(clock.runs) - 1, rng))


# The tests' difficulty mix (the catalog's, as by_difficulty) and how the crowned files lean against it from the start
# of the window to its end: early files on school questions, later ones on olympiad questions.
TEST_DIFFICULTY = {"school": 0.27, "competition": 0.43, "olympiad": 0.24, "advanced": 0.06}
FILE_LEAN = {"school": (1.5, 0.6), "competition": (1.0, 1.0), "olympiad": (0.7, 1.5), "advanced": (0.9, 1.2)}


def file_mix_part(batches: list[BatchSummary], topics: TopicSummary, by_round: dict[int, RoundRow],
                  rng: random.Random) -> list[FileMixRound]:
    """``core.file_mix`` for every crowned round with an analysed file, agreeing with the topic mix as the build's
    does: as many questions with a difficulty as with a topic, in the file (its distinct mapped questions) and in the
    test (its gate draw positions). On the removed-as-broken list now: the file's known-broken count, and a share of
    the test that falls once the cleanups from round 161 have taken listed questions out of the pool."""
    tr = {t.round: t for t in topics.rounds}
    span = max(LAST - FIRST, 1)
    out = []
    for b in batches:
        t = tr.get(b.round)
        if t is None or not t.train:
            continue
        x = (b.round - FIRST) / span
        file_w = {k: v * lerp(*FILE_LEAN[k], x) * (1 + rng.gauss(0, 0.15)) for k, v in TEST_DIFFICULTY.items()}
        test_w = {k: v * (1 + rng.gauss(0, 0.03)) for k, v in TEST_DIFFICULTY.items()}
        n_file, n_test = b.n_prompts - b.unmapped, by_round[b.round].n_tasks
        tagged_file, tagged_test = sum(t.train.values()), sum(t.test.values())
        assert tagged_file <= n_file and tagged_test <= n_test, b.round
        listed = lerp(0.11, 0.03, clamp((b.round - 160) / 12, 0.0, 1.0)) + rng.gauss(0, 0.005)
        out.append(FileMixRound(
            round=b.round, uid=b.uid,
            file=FileMixSide(n=n_file, tagged=tagged_file, broken=min(b.broken_trained, n_file),
                             difficulty={k: v for k, v in allocate(file_w, tagged_file).items() if v}),
            test=FileMixSide(n=n_test, tagged=tagged_test, broken=round(n_test * listed),
                             difficulty={k: v for k, v in allocate(test_w, tagged_test).items() if v})))
    return out


# The defending model's record before each crowned round, for the bands of the file's rows and of the test: none in the
# window's first round, then a record for nearly every question, longer the later the round; the tests spread like the
# pool, each file drawn more tightly round a pass rate of its own (40 to 60% for most), so with fewer easy questions.
HISTORY_ROUNDS = 10  # rounds after the window's start until nearly every question has a record


def record_before(rate: float, r: int, rng: random.Random) -> list[int]:
    """[passes, answers] of round ``r``'s defending model on one question: no record at first, then two samples in
    each earlier round the question was drawn in, at ``rate``."""
    if rng.random() >= clamp((r - FIRST) / HISTORY_ROUNDS, 0.0, 0.98):
        return []
    m = 2 * (1 + rng.binomialvariate((r - FIRST) // 3, 0.6))
    return [rng.binomialvariate(m, rate), m]


def drawn_band_gain(qids: list[str], record: dict[str, list[int]], file: FileBands, delta: float,
                    own: set[str], samples: int, rng: random.Random) -> dict[str, BandGain]:
    """A test drawn for the band gains, through the build's own function (``build.band_gains``): two samples of the
    defending model at each question's rate as its record before the round has it, ``samples`` of the challenger
    lifted by ``delta`` and a little more in the bands its file trains on most; one position in 200 not run."""
    share = {b: file.rows.get(b, 0) / file.n_rows for b in BANDS} if file.n_rows else {}
    band = {q: band_of(record[q]) for q in qids}
    weights = [rng.uniform(0.5, 1.5) for _ in qids]
    defender: list[list[str]] = [[], []]
    challenger: list[list[str]] = [[] for _ in range(samples)]
    for q in qids:
        rec = record[q]
        p = (rec[0] + 1) / (rec[1] + 2) if rec else 0.55  # its rate, from its record (never exactly 0 or 1)
        lifted = clamp(p + delta + 0.04 * (share.get(band[q], 0.0) - 0.2), 0.0, 1.0)
        skip = rng.random() < 0.005
        for s in defender:
            s.append("-" if skip else "P" if rng.random() < p else "F")
        for s in challenger:
            s.append("-" if skip else "P" if rng.random() < lifted else "F")
    return band_gains(qids, weights, range(len(qids)), ["".join(s) for s in challenger], ["".join(s) for s in defender],
                      band, own)


def file_bands_part(mix: list[FileMixRound], batches: list[BatchSummary], by_round: dict[int, RoundRow],
                    rng: random.Random, gain_rng: random.Random) -> list[FileMixRound]:
    """The bands of every crowned file and of its test, through the build's own function (``build.file_bands``), on a
    record drawn for each question: the file's questions with the batch summary's rows of mapped prompts spread over
    them, and the test's scored questions. Then the gains band by band (``drawn_band_gain``, from draws of their own):
    at the crowning round round the crown's published gain, the file's questions in the test (its ``test_overlap``)
    left out; at the retest, on a test of its own, round the published retest gain."""
    batch = {b.round: b for b in batches}
    out = []
    for m in mix:
        b, r, row = batch[m.round], m.round, by_round[m.round]
        centre = clamp(rng.gauss(0.50, 0.07), 0.3, 0.7)
        mapped = b.n_rows - round(b.unmapped * b.n_rows / b.n_prompts)
        k, extra = divmod(mapped, m.file.n)
        items = [(f"fx:{r}:{i}", k + (i < extra)) for i in range(m.file.n)]
        before = {q: record_before(rng.betavariate(6 * centre, 6 * (1 - centre)), r, rng) for q, _ in items}
        test = [f"fx:{r}:t{i}" for i in range(m.test.n)]
        record = {q: record_before(rng.betavariate(2.2, 1.8), r, rng) for q in test}
        tb, fb = file_bands([(q, 1) for q in test], r, record), file_bands(items, r, before)
        gain = drawn_band_gain(test, record, fb, row.crown.delta if row.crown else 0.0, set(test[: b.test_overlap]), 1,
                               gain_rng)
        retest = {}
        if b.retest_round is not None and row.crown_retest is not None:
            rtest = [f"fx:{b.retest_round}:r{i}" for i in range(m.test.n)]
            rrecord = {q: record_before(gain_rng.betavariate(2.2, 1.8), b.retest_round, gain_rng) for q in rtest}
            retest = drawn_band_gain(rtest, rrecord, fb, row.crown_retest.delta, set(), 2, gain_rng)
        out.append(m.model_copy(update={"bands": fb, "test_bands": tb.questions, "test_mean": tb.mean_questions,
                                        "test_sd": tb.sd_questions, "band_gain": gain, "band_gain_retest": retest,
                                        "retest_round": b.retest_round}))
    return out


# -- why the model fails ------------------------------------------------------------------------------------------------


class FailAnswers(BaseModel):
    """The model's answers to a question it keeps failing, over the transcript rounds read."""

    rounds: list[QuestionRound]
    attempts: int
    passes: int
    capped: int = 0
    no_answer: int = 0
    format_mismatch: int = 0
    read: tuple[int, int] | None = None  # (round, sample) of a failing answer judge A can read


def failure_answers(cause: str, base: tuple[int, str, str] | None, never: bool, archive_rounds: list[int],
                    by_round: dict[int, RoundRow], rng: random.Random) -> FailAnswers:
    """Answers that make the question qualify (failures.MIN_ATTEMPTS, MAX_PASS_RATE) and fail for ``cause`` by the
    pipeline's mechanical rule. ``base``: (round, the model's letters, the winner's letters) in the round whose shard
    stores the question, which has no pass."""
    got = [ch for ch in (base[1] if base else "") if ch in "PFC"]
    k = rng.randint(4, 6) if cause == "ran_out_of_length" else rng.randint(3, 6)
    attempts = len(got) + 2 * k
    passes = 0 if never else (1 if cause == "ran_out_of_length" else rng.randint(1, int(attempts * MAX_PASS_RATE)))
    base_c = got.count("C")
    if cause == "ran_out_of_length":
        capped = min(base_c + 2 * k - passes, max(base_c, attempts // 2 + 1 + rng.randint(0, 1)))
    else:
        capped = min(max(base_c, rng.randint(0, 1)), (attempts - 1) // 2 - 1)
    if cause == "no_answer":
        no_answer = min(attempts - passes, max(capped, attempts // 2 + rng.randint(0, 1)))
    else:
        no_answer = capped + (1 if (capped + 1) * 2 < attempts and rng.random() < 0.5 else 0)
    fails = attempts - passes
    fm = min(fails - no_answer, (fails + 1) // 2 + rng.randint(0, 1)) if cause == "format_mismatch" else 0
    letters = ["P"] * passes + ["C"] * (capped - base_c)
    letters += ["F"] * (2 * k - len(letters))
    rng.shuffle(letters)
    others = sorted(rng.sample([r for r in archive_rounds if base is None or r != base[0]], k))
    rounds = [QuestionRound(round=r, head="".join(letters[2 * i: 2 * i + 2]),
                            winner=rng.choice("PFF") if by_round[r].crown else "") for i, r in enumerate(others)]
    if base is not None:
        rounds.append(QuestionRound(round=base[0], head=base[1], winner=base[2][:1] if by_round[base[0]].crown else ""))
        rounds.sort(key=lambda q: q.round)
        read = (base[0], base[1].index("F")) if "F" in base[1] else None
    else:
        read = next(((q.round, q.head.index("F")) for q in reversed(rounds) if "F" in q.head), None)
    q = QStats(qid="", attempts=attempts, passes=passes, capped=capped, no_answer=no_answer, format_mismatch=fm)
    want = cause if cause in ("ran_out_of_length", "no_answer", "format_mismatch") else None
    assert mechanical(q) == want, (cause, q)
    assert attempts >= MIN_ATTEMPTS and passes <= attempts * MAX_PASS_RATE
    return FailAnswers(rounds=rounds, attempts=attempts, passes=passes, capped=capped, no_answer=no_answer,
                       format_mismatch=fm, read=read)


def failures_part(reach: Reach, rulings: dict[str, QuestionVerdict], origin: tuple[QuestionVerdict, FailAnswers],
                  minted: dict[str, FailAnswers], shards: dict[int, Shard], cards: dict[str, QuestionFile],
                  by_round: dict[int, RoundRow], archive_rounds: list[int], clock: JudgeClock, used: set[str],
                  rng: random.Random) -> FailureSummary:
    """60 listed rows covering every cause, and the counts of every question the model keeps failing (by cause, topic
    and source, summing to ``n``). A row judge A read as "key wrong" takes its cause from the two-judge key check
    (judge.failures.key_check_cause); the consensus rows among them are the questions to check above."""
    listed: list[FailureRow] = []

    def add(qid: str, fa: FailAnswers, cause: str, source: str, judged: str | None = None, reason: str = "",
            answer: str = "", check: QuestionVerdict | None = None) -> None:
        tag = cards[qid].llm_topic
        n, s = fa.read if judged and fa.read else (None, None)
        listed.append(FailureRow(
            qid=qid, group=source_group(qid), topic=tag.topic if tag else None, attempts=fa.attempts, passes=fa.passes,
            capped=fa.capped, no_answer=fa.no_answer, format_mismatch=fa.format_mismatch, cause=cause,
            cause_source=source, text_quality=tag.quality if tag else None, judged=judged, key_check=check,
            judge_answer=answer, reason=reason, round=n, sample=s,
            judged_at=clock.during(by_round[n].closed_at, rng) if n is not None else 0,
            model=JUDGE_A if judged else ""))

    # questions to check that also fail here, and the one routed from a failure reading
    specs = {sp.qid: sp for sp in SUSPECTS}
    for row in reach.rows:
        sp = specs[row.qid]
        if sp.fails is None:
            continue
        ans = reach.answers[row.qid]
        mine = [r for r in sorted(ans) if r in archive_rounds]
        model = "".join(ans[r].model for r in mine)
        read = next(((r, ans[r].model.index("F")) for r in reversed(mine) if "F" in ans[r].model), None)
        fa = FailAnswers(rounds=reach_rounds(ans, by_round, []), attempts=len(model), passes=model.count("P"),
                         format_mismatch=reach.agree[row.qid] if sp.fails == "format_mismatch" else 0, read=read)
        q = QStats(qid=row.qid, attempts=fa.attempts, passes=fa.passes, format_mismatch=fa.format_mismatch)
        assert mechanical(q) == ("format_mismatch" if sp.fails == "format_mismatch" else None), row.qid
        if sp.fails == "format_mismatch":
            add(row.qid, fa, "format_mismatch", "mechanical")
            continue
        cause, source = key_check_cause(rulings[row.qid])
        add(row.qid, fa, cause, source, "key_wrong", sp.fail_reason, plain(sp.consensus), rulings[row.qid])
    v, fa = origin
    cause, source = key_check_cause(v)
    add(v.qid, fa, cause, source, "key_wrong", FAILURE_SUSPECT.fail_reason, plain(FAILURE_SUSPECT.consensus), v)
    for sp in MINTED_FAILURES:
        if sp.cause == "too_hard":
            add(sp.qid, minted[sp.qid], "too_hard", "judge", "too_hard", sp.reason, plain(sp.key))
        else:
            add(sp.qid, minted[sp.qid], "ambiguous", "text")

    # shard questions the model failed in their own round
    cands = [(n, c, *template_of(c.text)) for n in sorted(archive_rounds, reverse=True) if n in shards
             for c in shards[n].questions.values()
             if c.in_test and c.state == "active" and c.head_outcomes and "P" not in c.head_outcomes
             and any(ch in "FC" for ch in c.head_outcomes) and template_of(c.text) is not None]
    rng.shuffle(cands)
    for cause, kinds, count in FAIL_PICKS:
        for i in range(count):
            def fits(x, want=None) -> bool:
                n, c, kind, nums = x
                if c.id in used or (want is not None and kind != want) or (kinds is not None and kind not in kinds):
                    return False
                if cause in ("slip", "misread", "wrong_method", "gave_up") and true_key(kind, nums) != c.key:
                    return False
                if cause == "unexplained" and kind == "figure":
                    return False
                return clean_text(cause, kind, nums)
            pool = [x for x in cands if fits(x, kinds[i % len(kinds)] if kinds else None)] or [x for x in cands if fits(x)]
            if cause == "ran_out_of_length":
                pool = [x for x in pool if "C" in x[1].head_outcomes] or pool
            n, c, kind, nums = pool[0]
            used.add(c.id)
            tagged = (cause, i) not in UNTAGGED_PICKS
            quality, qp = ("needs_figure", rng.uniform(0.66, 0.9)) if kind == "figure" else ("fine", None)
            cards[c.id] = shard_card(c, n, by_round[n])
            cards[c.id].llm_topic = make_tag(TEMPLATE_TOPIC[kind], "competition" if kind in TEMPLATE_HARD else "school",
                                             quality, qp, clock.in_run(rng.randint(0, 2), rng), rng) if tagged else None
            fa = failure_answers(cause, (n, c.head_outcomes, c.winner_outcome), rng.random() < 0.4, archive_rounds,
                                 by_round, rng)
            cards[c.id].rounds = fa.rounds
            cards[c.id].head_passes = fa.passes
            cards[c.id].head_rollouts = sum(sum(ch in "PFC" for ch in q.head) for q in fa.rounds)
            if cause in ("slip", "misread", "wrong_method", "gave_up"):
                add(c.id, fa, cause, "judge", cause, failure_reason(cause, kind, nums), plain(c.key))
            elif cause == "needs_figure":
                add(c.id, fa, "needs_figure", "text")
            elif cause == "unexplained":
                add(c.id, fa, "unexplained", "none")
            else:
                add(c.id, fa, cause, "mechanical")

    # Every question that keeps failing: the listed rows and the rest, which are counted only (their ids are never
    # published). Every reading so far is in the random sample; the listed rows not read yet wait outside it.
    listed_ids = {r.qid for r in listed}
    for r in listed:
        r.in_sample = r.judged is not None
    have = Counter((r.cause, r.cause_source, r.judged is not None) for r in listed)
    never_n = Counter(r.cause for r in listed if r.passes == 0)
    never = {r.qid: r.passes == 0 for r in listed}
    rows_all = list(listed)
    end = {k: b for k, (a, b) in POOL_TOPICS.items()}
    for cause, source, judged, count in FAILURES:
        left = count - have[(cause, source, judged)]
        assert left >= 0, (cause, source, judged)
        n_never = max(0, min(left, round(NEVER_PASSED[cause] * count) - never_n[cause]))
        never_n[cause] += n_never
        gw = FAIL_GROUPS["question" if cause in ("key_wrong", "ambiguous", "needs_figure") else
                         "too_hard" if cause == "too_hard" else "default"]
        tw = shares({k: v * FAIL_TILT.get(cause, {}).get(k, 1.0) for k, v in end.items()})
        for i in range(left):
            group = rng.choices(("miner", "original", "screened"), gw)[0]
            topic = None if source != "text" and rng.random() < UNTAGGED else rng.choices(list(tw), list(tw.values()))[0]
            row = FailureRow(qid=f"fixture:{len(rows_all):04d}", group=group, topic=topic, cause=cause,
                             cause_source=source, judged=(cause if source == "judge" else "key_wrong") if judged else None,
                             in_sample=judged)
            rows_all.append(row)
            never[row.qid] = i < n_never
    assert len(rows_all) == sum(c for *_, c in FAILURES)

    # The random sample, stratified by topic x source (judge.failures.plan_sample): each stratum's readings first,
    # then questions waiting to be read, up to the stratum's share of the target.
    waiting = [r for r in rows_all if r.qid not in listed_ids and r.cause_source == "none" and r.judged is None]
    no_text = {r.qid for r in waiting[:FAIL_NO_TEXT]}  # needed a reading, but no failing answer is stored
    strata: dict[str, list[FailureRow]] = defaultdict(list)
    for r in rows_all:
        if r.cause_source in ("judge", "judges", "none") and r.qid not in no_text:
            strata[f"{r.topic or 'untagged'}|{r.group}"].append(r)
    alloc = allocate({k: float(len(v)) for k, v in strata.items()},
                     min(SAMPLE_TARGET, sum(len(v) for v in strata.values())))
    plan = SamplePlan(target=SAMPLE_TARGET, no_text=sorted(no_text))
    for k in sorted(strata):
        read = [r for r in strata[k] if r.judged is not None]
        unread = [r for r in strata[k] if r.judged is None and r.qid not in listed_ids]
        fill = unread[: max(0, max(alloc.get(k, 0), 1) - len(read))]
        for r in fill:
            r.in_sample = True
        rest = [r for r in strata[k] if r.judged is None and not r.in_sample]
        plan.strata[k] = [r.qid for r in read + fill + rest]
        plan.take[k] = len(read) + len(fill)
    by_q = {r.qid: r for r in rows_all}
    est, var = extrapolate(rows_all, plan)
    total, tvar, n_all = est.get("all", {}), var.get("all", {}), len(rows_all)
    estimate = {}
    for c, v in sorted(total.items()):  # as judge.failures.summarise: share of all questions, normal 95% interval
        se, share = math.sqrt(tvar.get(c, 0.0)) / n_all, v / n_all
        estimate[c] = Interval(value=share, lo=max(0.0, share - Z95 * se), hi=min(1.0, share + Z95 * se), n=n_all)
    by_topic_est, _ = extrapolate(rows_all, plan, key=lambda r: r.topic or "untagged")
    by_group_est, _ = extrapolate(rows_all, plan, key=lambda r: r.group or "screened")
    strata_out = [FailureStratum(topic=k.split("|")[0], group=k.split("|")[1], population=len(ids),
                                 sampled=sum(1 for q in ids[: plan.take[k]] if by_q[q].judged is not None))
                  for k, ids in sorted(plan.strata.items())]
    sampled, population = sum(s.sampled for s in strata_out), sum(s.population for s in strata_out)

    # The same estimate over the questions in use now, the classifier's tags left out (judge.failures.in_use). A listed
    # question is in use when its card says so; of the counted ones most are.
    irng = random.Random(39)
    active = frozenset(r.qid for r in rows_all
                       if (cards[r.qid].state == "in use" if r.qid in cards else irng.random() < 0.88))
    tags = {r.qid: cards[r.qid].llm_topic for r in listed if cards[r.qid].llm_topic is not None}
    tags |= {r.qid: TopicTag(topic=r.topic, quality=r.cause, quality_p=0.8, model=TAGGER)
             for r in rows_all if r.qid not in cards and r.cause_source == "text"}
    stats = {r.qid: QStats(qid=r.qid, attempts=r.attempts or 8, passes=r.passes, capped=r.capped, no_answer=r.no_answer,
                           format_mismatch=r.format_mismatch) for r in rows_all if r.cause_source == "text"}
    in_use = in_use_estimate(rows_all, plan, {r.qid: r for r in rows_all if r.judged is not None},
                             {r.qid: r.key_check for r in listed if r.key_check is not None}, tags, stats, active,
                             clock.generated_at, LAST)

    def groups(key) -> dict[str, FailureGroup]:
        g: dict[str, Counter] = defaultdict(Counter)
        for r in rows_all:
            g[key(r)][r.cause] += 1
        return {k: FailureGroup(n=sum(c.values()), by_cause=dict(sorted(c.items()))) for k, c in sorted(g.items())}

    def rounded(d: dict[str, dict[str, float]]) -> dict[str, dict[str, float]]:
        return {g: {c: round(v, 1) for c, v in sorted(x.items())} for g, x in sorted(d.items())}

    listed.sort(key=lambda r: (not r.in_sample, r.cause == "unexplained", -r.judged_at, -r.attempts, r.qid))
    examples: dict[str, list[str]] = defaultdict(list)
    for r in listed:
        if len(examples[r.cause]) < 5:
            examples[r.cause].append(r.qid)
    return FailureSummary(
        min_attempts=MIN_ATTEMPTS, max_pass_rate=MAX_PASS_RATE, rounds=list(archive_rounds), n=n_all,
        never_passed=sum(never.values()), judged=sum(r.judged is not None for r in rows_all),
        to_judge=sum(r.cause_source in ("judge", "judges", "none") for r in rows_all),
        by_cause=dict(sorted(Counter(r.cause for r in rows_all).items())),
        by_topic=groups(lambda r: r.topic or "untagged"), by_group=groups(lambda r: r.group or "screened"),
        examples=dict(sorted(examples.items())), questions=listed,
        sample_note=f"judged causes: sampled {sampled:,} of {population:,}, extrapolated (stratified by topic and "
                    f"source; mechanical and question-text causes counted on all {n_all:,})",
        population=population, sample_target=SAMPLE_TARGET, sampled=sampled, no_answer_text=len(no_text),
        strata=strata_out, estimate=estimate, estimate_count={c: round(v, 1) for c, v in sorted(total.items())},
        by_topic_est=rounded(by_topic_est), by_group_est=rounded(by_group_est), in_use=in_use)


# -- markers, events and cards -------------------------------------------------------------------------------------------


def code_marker(n: int, prs: list[PrRef]) -> Marker:
    """A code marker as the derive step writes it, before the judges' labels (timeline._code_events)."""
    items = timeline._code_order(timeline._group(prs))
    label = (timeline._short(items[0].prs[0].title, timeline.CODE_LABEL_MAX) if len(items) == 1
             else f"{len(items)} code changes")
    return Marker(round=n, kind="code", label=label, detail=timeline._code_detail(items),
                  evidence=timeline.EVIDENCE_CODE, prs=[p for it in items for p in it.prs])


def code_markers(by_round: dict[int, RoundRow]) -> list[Marker]:
    out = []
    for n in sorted({p.round for p in CODE_PRS}):
        refs = []
        for p in (x for x in CODE_PRS if x.round == n):
            at = by_round[n].opened_at + p.after_open_min * 60
            nxt = by_round.get(n + 1)
            assert nxt is None or at < nxt.opened_at, f"PR {p.number} would belong to a later round"
            refs.append(PrRef(number=p.number, title=p.title, url=f"https://github.com/AffineFoundation/affine/pull/"
                              f"{p.number}", merged_at=at, base=p.base, guard=p.guard))
        out.append(code_marker(n, refs))
    return out


def tile_state(t: Tripwire, n: int) -> str | None:
    return next((p.state for p in t.series if p.round == n), None)


def event_list(rows: list[RoundRow], entries: list[EntryRow], batches: list[BatchSummary], flagged: list[FlaggedEntry],
               tiles: list[Tripwire], markers: list[Marker], files: list[FileReview], clock: JudgeClock,
               n_rounds: int = 12) -> list[Event]:
    """What changed, build by build, over the latest ``n_rounds`` rounds, in the words of affinewatch.events: rounds,
    crowns, retests, pool swaps, pass-rate moves, flags, markers, readings that changed state, the pull requests merged
    and the judges' agreed smuggling verdict. Each event's ``at`` is when it happened, ``seen_at`` the first build after
    that. Newest first, as the build keeps them (events.newest)."""
    rows_of = {r.round: r for r in rows}
    latest = rows[-1].round
    retest_in = {r.retest.crown_round: r.round for r in rows if r.retest is not None}
    marker_ids = events_mod.marker_ids(markers)
    out: list[Event] = []
    seen: set[str] = set()

    def add(id_: str, kind: str, n: int, text: str, tone: str = "ok", at: int | None = None,
            detail: str | None = None) -> None:
        if id_ in seen:
            return
        seen.add(id_)
        when = rows_of[n].closed_at if at is None else at
        out.append(Event(id=id_, at=when, seen_at=clock.seen_by(when), kind=kind, round=n, text=text, tone=tone,
                         detail=detail))

    for n in range(latest - n_rounds + 1, latest + 1):
        r = rows_of.get(n)
        if r is None:
            continue
        text, tone = events_mod._round_text(r, SEAT_CAP)
        add(f"round:{n}", "round", n, text, tone)
        if r.winner_uid is not None and r.crown is not None:
            add(f"crown:{n}", "crown", n, events_mod._crown_text(r))
        pool = events_mod._pool_text(r)
        if pool is not None:
            add(f"pool:{n}", "pool", n, pool[0], pool[1])
        move = events_mod._move_text(r, [x for x in rows if x.round < n])
        if move is not None:
            add(f"move:{n}", "move", n, move, "watch")
        for k in rows:
            if k.crown is not None and retest_in.get(k.round) == n and k.crown_status in ("paid", "unpaid", "no_decision"):
                text, tone = events_mod._retest_text(k, n, rows_of)
                add(f"retest:{k.round}", "retest", n, text, tone)
        for e in sorted((e for e in entries if e.round == n), key=lambda e: e.queue_pos):
            for flag in e.flags:
                add(f"recipe:{n}:{e.uid}:{flag}", "round", n, events_mod._entry_flag_text(e, flag, r), "watch")
        crowned = max((b for b in batches if b.round <= n), key=lambda b: b.round, default=None)
        if crowned is not None and crowned.recipe is not None:
            for flag in crowned.recipe.flags:
                add(f"recipe:{crowned.round}:{crowned.uid}:{flag}", "round", crowned.round,
                    events_mod._recipe_flag_text(crowned, flag), "watch")
        for f in flagged:
            if f.round == n:
                add(f"flag:{f.round}:{f.uid}", "round", n, events_mod._flag_text(f),
                    "alarm" if f.level == "over_cap" else "watch")
        for key, m in marker_ids.items():
            if m.round != n:
                continue
            if m.kind == "code":  # a code marker speaks through its pull requests
                for p in m.prs:
                    add(f"pr:{p.number}", "code", n, events_mod._pr_text(p), at=p.merged_at, detail=p.title)
            elif not (m.kind == "cleanup" and pool is not None):
                add(key, "marker", n, events_mod._marker_text(m), events_mod.MARKER_TONE.get(m.kind, "ok"))
        for t in tiles:
            before, now = tile_state(t, n - 1), tile_state(t, n)
            if before is not None and now is not None and before != now:
                add(f"tripwire:{t.id}:{now}:{n}", "tripwire", n, events_mod._tripwire_text(t.label, before, now), now)
    agreed: dict[str, list[FileReview]] = defaultdict(list)
    for f in files:
        if f.verdict == "smuggling" and f.status == "agreed" and f.uid is not None:
            agreed[f"{events_mod.JUDGE_FILE_PREFIX}{f.round}:{f.uid}"].append(f)
    for key, reviews in agreed.items():  # seen by the first build after the judges' summary
        out.append(Event(id=key, at=min(f.judged_at for f in reviews), seen_at=clock.seen_by(clock.generated_at),
                         kind="round", round=reviews[0].round, text=events_mod._judged_text(reviews), tone="alarm"))
    return events_mod.newest(out, events_mod.SITE_EVENTS)


def shard_card(c: QuestionCard, n: int, row: RoundRow, trained: bool = False) -> QuestionFile:
    """A shard question's card: drawn in round ``n`` when it was in that round's test (with that round's answers
    stored), and trained on by round ``n``'s crowned file when ``trained``."""
    return QuestionFile(id=c.id, group=c.group, origin_dataset=c.origin_dataset, submitter_family=c.submitter_family,
                        text=c.text, key=c.key, state="in use" if c.state == "active" else c.state,
                        withdrawn_reason=c.withdrawn_reason, audit_verdict=c.audit_verdict,
                        audit_reason=c.audit_reason, predicted_pass=c.predicted_pass,
                        head_passes=c.head_outcomes.count("P"), head_rollouts=sum(ch in "PFC" for ch in c.head_outcomes),
                        rounds=[QuestionRound(round=n, head=c.head_outcomes,
                                              winner=c.winner_outcome[:1] if row.crown else "")] if c.in_test else [],
                        trained_by=[n] if trained and row.crown else [], transcript_rounds=[n])


def find_card(shards: dict[int, Shard], qid: str) -> tuple[int, QuestionCard]:
    return next((n, sh.questions[qid]) for n, sh in sorted(shards.items(), reverse=True) if qid in sh.questions)


def judge_results(rows: list[RoundRow], by_round: dict[int, RoundRow], entries: list[EntryRow],
                  batches: list[BatchSummary], flagged: list[FlaggedEntry], shards: dict[int, Shard],
                  archive_rounds: list[int], markers: list[Marker], drift_cap: float, last_cleanup: int,
                  clock: JudgeClock) -> tuple[JudgeSummary, Reach, dict[str, QuestionFile], dict[int, list[str]]]:
    """``Core.judge``, the questions to check with their key reach (and the answers it was counted from), every question
    card the fixture writes, and round 163's row that lists other questions' keys."""
    used = {sp.qid for sp in SUSPECTS} | {FAILURE_SUSPECT.qid} | {sp.qid for sp in MINTED_FAILURES}
    shard_ids = {q for sh in shards.values() for q in sh.questions}
    assert not used & shard_ids, f"written questions collide with shard ids: {sorted(used & shard_ids)}"
    tag_rng = random.Random(37)
    cards: dict[str, QuestionFile] = {}

    reach = key_reach(SUSPECTS, by_round, entries, archive_rounds, untrusted_entries(entries, batches, drift_cap),
                      last_cleanup, random.Random(31))
    srng = random.Random(32)
    specs = {sp.qid: sp for sp in SUSPECTS}
    rulings: dict[str, QuestionVerdict] = {}
    for row in reach.rows:
        sp = specs[row.qid]
        if sp.ruling is not None:
            rulings[row.qid] = suspect_ruling(sp, row.key, row.consensus_answer, reach.ever_passed[row.qid], "consensus",
                                              clock.in_run(srng.choice([0, 0, 0, 1, 2]), srng), srng)
        cards[row.qid] = QuestionFile(
            id=row.qid, group=row.group, text=sp.text, key=row.key, state=row.state, withdrawn_reason=row.withdrawn_reason,
            predicted_pass=0.08, head_passes=row.reach_model_passes, head_rollouts=row.reach_model_tries,
            rounds=reach_rounds(reach.answers[row.qid], by_round, entries), consensus=row, transcript_rounds=[LAST],
            llm_verdict=rulings.get(row.qid),
            llm_topic=make_tag(sp.topic, sp.difficulty, sp.quality, sp.quality_p, clock.in_run(0, tag_rng), tag_rng)
            if sp.topic else None)

    frng = random.Random(36)
    fa = failure_answers("key_wrong", None, True, archive_rounds, by_round, frng)
    origin = suspect_ruling(FAILURE_SUSPECT, FAILURE_SUSPECT.key, FAILURE_SUSPECT.consensus, fa.passes > 0, "failure",
                            clock.in_run(3, srng), srng)
    sp = FAILURE_SUSPECT
    cards[sp.qid] = QuestionFile(id=sp.qid, group=source_group(sp.qid), text=sp.text, key=sp.key, state="in use",
                                 predicted_pass=0.05, head_passes=fa.passes, head_rollouts=fa.attempts,
                                 rounds=fa.rounds, transcript_rounds=[LAST], llm_verdict=origin,
                                 llm_topic=make_tag(sp.topic, sp.difficulty, sp.quality, sp.quality_p,
                                                    clock.in_run(1, tag_rng), tag_rng))
    minted: dict[str, FailAnswers] = {}
    for m in MINTED_FAILURES:
        minted[m.qid] = failure_answers(m.cause, None, frng.random() < 0.5, archive_rounds, by_round, frng)
        cards[m.qid] = QuestionFile(id=m.qid, group=source_group(m.qid), text=m.text, key=m.key, state="in use",
                                    predicted_pass=0.1, head_passes=minted[m.qid].passes,
                                    head_rollouts=minted[m.qid].attempts, rounds=minted[m.qid].rounds,
                                    transcript_rounds=[LAST],
                                    llm_topic=make_tag(m.topic, m.difficulty, m.quality, m.quality_p,
                                                       clock.in_run(1, tag_rng), tag_rng))
    if 181 in shards and "gen:1486" in shards[181].questions:  # the question the round page opens on
        q = shards[181].questions["gen:1486"]
        used.add(q.id)
        cards[q.id] = shard_card(q, 181, by_round[181], any(r.qid == q.id for r in shards[181].train_rows))
        cards[q.id].llm_topic = make_tag("number_theory", "competition", "fine", None, clock.in_run(1, tag_rng), tag_rng)

    audit, audit_recent = audit_part(rows, shards, clock, used, random.Random(33))
    form_rounds, form_rulings = form_part(by_round, shards, archive_rounds, clock, used, random.Random(34))
    files, held = files_part(batches, flagged, shards, by_round, clock, random.Random(35))
    failures = failures_part(reach, rulings, (origin, fa), minted, shards, cards, by_round, archive_rounds, clock, used,
                             frng)

    # cards of the audited questions, the questions of the form rulings and of the smuggling quotes
    for i, v in enumerate(audit_recent):
        n, c = find_card(shards, v.qid)
        cards[v.qid] = shard_card(c, n, by_round[n])
        cards[v.qid].llm_verdict = v
        t = template_of(c.text)
        cards[v.qid].llm_topic = None if i == 4 else make_tag(
            TEMPLATE_TOPIC[t[0]], "competition" if t[0] in TEMPLATE_HARD else "school",
            "needs_figure" if t[0] == "figure" else "fine", tag_rng.uniform(0.7, 0.9) if t[0] == "figure" else None,
            clock.in_run(2, tag_rng), tag_rng)
    quoted = [q.qid for f in files for q in f.evidence if q.qid]
    for qid in [r.qid for r in form_rulings] + quoted:
        if qid in cards:
            continue
        n, c = find_card(shards, qid)
        cards[qid] = shard_card(c, n, by_round[n], any(r.qid == qid for r in shards[n].train_rows))
        t = template_of(c.text)
        cards[qid].llm_topic = make_tag(TEMPLATE_TOPIC[t[0]] if t else "algebra",
                                        "competition" if t and t[0] in TEMPLATE_HARD else "school",
                                        "needs_figure" if t and t[0] == "figure" else "fine",
                                        tag_rng.uniform(0.7, 0.9) if t and t[0] == "figure" else None,
                                        clock.in_run(2, tag_rng), tag_rng)

    runs = clock.runs
    unruled = sum(1 for r in reach.rows if r.qid not in rulings)
    backlog = {"suspect": unruled, "form": sum(f.sampled - f.checked for f in form_rounds), "audit": audit.pending,
               "failure": failures.to_judge - failures.judged}
    spend = Spend(cap_usd=SPEND_CAP,
                  today_usd=round(sum(r.spent_usd for r in runs if utc_day(r.started_at) == utc_day(clock.now)), 2),
                  total_usd=SPEND_TOTAL, stopped_by_cap=runs[-1].stopped_by_cap, backlog=backlog, runs=runs)
    labels = {p.number: p.label for p in CODE_PRS}
    summary = JudgeSummary(
        generated_at=clock.generated_at,
        models={k: v for k, v in DEFAULT_JUDGES.model_dump(exclude_none=True).items() if isinstance(v, str)},
        prompt_versions=dict(prompts.VERSIONS),
        suspects=sorted([*rulings.values(), origin], key=lambda v: v.qid),
        audit=audit, audit_recent=audit_recent, form_rounds=form_rounds, form_overall=form_overall(form_rounds),
        form_rulings=form_rulings, files=files,
        pr_labels={n: labels[n] for n in sorted({p.number for m in markers for p in m.prs})},
        topics=topics_part(rows, batches, clock, random.Random(38)), failures=failures, spend=spend)
    return summary, reach, cards, held


# -- the round page: one index per round (data/rv/), questions_now.json, full texts of one crowned round -----------
# Every question of an index that another part of the fixture already fixes keeps its letters: the shard's stored
# test questions, the questions to check in the rounds their key reach was counted in, and every card's rounds. The
# rest is drawn here with its own seeds, and each challenger's drawn letters are tuned so that its head to head
# (roundview.summary) gives the gain the fixture publishes for that entry.

RV_SCORED = 240  # scored questions per round index at least (the real ones have 2,000)
RV_EASY = 30  # easy-check questions per round, from the round they came in
RV_FREE = 100  # scored questions at least whose challenger letters are drawn here, so each gain can be matched
RV_TOL = 0.0005  # each challenger's head-to-head gain lands within 0.05 points of its published gain
FULL_ROUND = 181  # the crowned round whose answers and training rows are kept in full (data/full/)
MERGED_AT_ONCE_UNTIL = 173  # the fixture's crowns follow the real rule: merged at once up to here, then only after a passed retest
EASY_FROM = 168  # the first round with easy check questions (the fixture's marker)
EASY_KINDS = ("choice", "domain", "sincos", "functional", "telescoping")
HOLD_ROWS = 24  # rows of round 163's file that list other test questions with their keys
UNMAPPED_TEXT = "A prompt that is not a question of the pool."
NO_FINAL = "I could not reach a final answer."  # make_answer's last line when there is no boxed answer
STUCK = "I could not reach a final answer: the case $n \\ge 3$ is still open."  # the same, as round 181 keeps it
SOLUTIONS = [  # written solutions after the thinking: «a» is the final answer
    "Putting the two cases together,\n\\[ S = \\sum_{k=1}^{n} t_k = «a», \\]\nand both cases meet every condition of "
    "the question.\n\nThe final answer is $\\boxed{«a»}$.",
    "From the relation above, $x = «a»$ is the only value left: substituting it back,\n\\[ f(x) - g(x) = 0, \\]\n"
    "which checks out.\n\nThe final answer is $\\boxed{«a»}$.",
    "So the count is\n\\[ N = \\binom{n}{k} - \\binom{n-1}{k} = «a». \\]\nA small case agrees with this.\n\n"
    "The final answer is $\\boxed{«a»}$.",
    "Simplifying,\n\\[ \\frac{p}{q} \\cdot \\frac{q}{r} = \\frac{p}{r}, \\]\nso the quantity asked for equals $«a»$.\n\n"
    "The final answer is $\\boxed{«a»}$.",
]


class RvSeed(BaseModel):
    """One question of a round index as it is built: what the rest of the fixture fixes about it."""

    qid: str
    text: str
    key: str
    easy: bool = False
    d: str = ""  # the defending model's two letters when fixed elsewhere; drawn here when ""
    c: dict[int, str] = Field(default_factory=dict)  # queue position -> a challenger's letter fixed elsewhere
    p: float = 0.5  # the chance that a letter drawn here passes
    wrong: str = ""  # the failing answer the model gives (a question to check: its common answer)


class RvBuild(BaseModel):
    """What the round page needs from the fixture, made in one place."""

    indexes: dict[int, RoundIndex]
    now: QuestionsNow
    full: dict[str, bytes]  # path under data/full/ -> file bytes (gzip records, markers, index.json)
    controls: dict[int, dict[int, list[int]]] = Field(default_factory=dict)  # round -> position -> control (roundview.control_counts)


def other_answer(key: str, rng: random.Random) -> str:
    try:
        return str(int(key) + rng.choice([-2, -1, 1, 2, 10]))
    except ValueError:
        return rng.choice(["0", "1", "\\frac{1}{2}", "\\pi", "(1, 2)", "\\text{C}"])


def drawn_letter(p: float, rng: random.Random) -> str:
    if rng.random() < p:
        return "P"
    x = rng.random()
    return "C" if x < 0.12 else "E" if x < 0.15 else "F"


def drawn_weight(rng: random.Random) -> float:
    """A scored question's draw weight, shaped like the real ones (median 4.5, a tenth above 5.9, at most 10.9)."""
    return round(min(10.9, 4.21 + math.exp(rng.gauss(math.log(0.26), 1.47))), 6)


def match_gain(letters: list[str], d: list[str], w: list[float], scored: list[int], free: list[int],
               target: float) -> None:
    """Flip drawn challenger letters between pass and fail on the ``free`` scored positions until the weighted head to
    head (the validator's terms, roundview.summary) is within RV_TOL of ``target``. A flip moves the gain by w / W."""
    total = math.fsum(w[i] for i in scored)
    need = target * total - math.fsum(w[i] * ((letters[i] == "P") - d[i].count("P") / len(d[i])) for i in scored)
    for i in sorted(free, key=lambda i: (-w[i], i)):  # largest weights first, while a flip brings the gain closer
        step = -w[i] if letters[i] == "P" else w[i]
        if abs(need - step) < abs(need):
            letters[i] = "F" if letters[i] == "P" else "P"
            need -= step
    for _ in range(6):  # then swap one fail for one pass of nearly the same weight
        if abs(need) <= RV_TOL * total / 4:
            break
        ups, downs = [i for i in free if letters[i] != "P"], [i for i in free if letters[i] == "P"]
        best = min(((abs(need - (w[i] - w[j])), i, j) for i in ups for j in downs), default=None)
        if best is None or best[0] >= abs(need):
            break
        _, i, j = best
        letters[i], letters[j] = "P", "F"
        need -= w[i] - w[j]
    assert abs(need) <= RV_TOL * total, f"gain off by {need / total:.4f} with {len(free)} free positions"


def filler_text(n: int, rng: random.Random) -> str:
    """``n`` characters of made-up working (the shards' sentences), with its own draws."""
    out: list[str] = []
    size = 0
    while size < n:
        s = _fill(rng.choice(SENTENCES), n=rng.randint(3, 40), k=rng.randint(2, 9), m=rng.choice([7, 11, 13]),
                  x=rng.randint(2, 99), y=rng.randint(2, 99), z=rng.randint(2, 99), x2=rng.randint(10, 999),
                  y2=rng.randint(10, 999), xy=rng.randint(10, 999))
        out.append(s + ("\n" if rng.random() < 0.3 else " "))
        size += len(out[-1])
    return "".join(out)[:max(0, n)]


def written_solution(answer: str, rng: random.Random) -> str:
    return "\n</think>\n\n" + rng.choice(SOLUTIONS).replace("«a»", answer)


def with_solution(tail: str, answer: str | None, rng: random.Random) -> str:
    """A stored tail whose last line was "The final answer is $\\boxed{...}$.": the same tail ending in a written
    solution with LaTeX instead, about as long. A tail without a closing think tag (cut off) stays as it is."""
    cut = tail.rfind("\n</think>")
    if cut < 0 or answer is None:
        return tail
    sol = written_solution(answer, rng)
    return tail[:cut][: max(0, len(tail) - len(sol))] + sol


def answer_text(letter: str, answer: str | None, chars: int, rng: random.Random, head: str = "",
                tail: str = "") -> str:
    """A whole answer of about ``chars`` characters: its thinking and, unless it ran out of length (C), a written
    solution ending in the boxed answer. With a stored ``head`` and ``tail`` (a shard's excerpts) it starts and ends
    with them. An error (E) has no text."""
    if letter == "E":
        return ""
    if not head:
        head = "<think>\n" + filler_text(600, rng)
        tail = filler_text(300, rng) + (written_solution(answer, rng) if letter != "C" and answer is not None else "")
    return head + filler_text(max(40, chars - len(head) - len(tail)), rng) + tail


def rv_row(r: TrainRow) -> RvTrainRow:
    return RvTrainRow(row=r.row, stage=r.stage, kind=r.kind, reward=r.reward,
                      a=r.boxed[:roundview.ANSWER_MAX] if r.boxed is not None else None, match=r.key_match,
                      chars=r.n_chars, copied=r.recite_share,
                      flags=sorted((f for f in r.flags if f != "known_broken"), key=roundview.FLAG_ORDER.index))


def stored_answer(t: TestRow, chars: int | None = None, read: bool = False) -> RvAnswer:
    """What the index keeps of an answer the shard stores; ``read``: its round's full texts were read for guesses,
    so the answer carries the split flags, by the pipeline's rule on its text."""
    fl = metrics_batch.guess_flags(t.head + " " + t.tail, {}) if read else []
    return RvAnswer(a=t.extracted[:roundview.ANSWER_MAX] if t.extracted is not None else None,
                    chars=chars if chars is not None else (int(t.tokens * 2.3) if t.outcome != "E" else 0),
                    tokens=t.tokens, guess_old="guess_old" in t.flags, guess_answer="answer_guess" in fl,
                    guess_trial="trial_step" in fl, differs=t.review_flag == "pass_needs_review",
                    looks_right=t.review_flag == "fail_looks_right")


def drawn_answer(letter: str, key: str, wrong: str, rng: random.Random, read: bool = False) -> RvAnswer:
    """An answer with no stored text: ``read`` as in ``stored_answer`` (an old-rule phrase is then a trial step)."""
    if letter == "E":
        return RvAnswer()
    tokens = CAP_TOKENS if letter == "C" else min(CAP_TOKENS - 1, int(math.exp(rng.gauss(8.3, 0.7))))
    a = None if letter == "C" else key if letter == "P" else wrong
    old = rng.random() < 0.02
    return RvAnswer(a=a[:roundview.ANSWER_MAX] if a is not None else None, chars=int(tokens * 2.3), tokens=tokens,
                    guess_old=old, guess_trial=old and read)


def hold_keys(sh: Shard, test: list[str], exclude: set[int], held: dict[int, list[str]],
              rng: random.Random) -> dict[int, list[str]]:
    """Round 163's file: rows that list other test questions with their keys, written into those rows here (and the
    smuggling review's row ``held``). Row -> the test questions whose key it holds."""
    trained = {r.qid for r in sh.train_rows if r.qid}
    qs = [q for q in test if q not in trained and len(sh.questions[q].key) <= 12]
    rows = [r for r in sh.train_rows if r.qid and toward(r) and r.full is None and r.row not in exclude
            and r.n_chars > HEAD_CHARS + TAIL_CHARS + 300]
    rows = sorted(rng.sample(rows, min(HOLD_ROWS, len(rows))), key=lambda r: r.row)
    qs = rng.sample(qs, min(40, len(qs)))
    out = {row: list(v) for row, v in held.items()}
    for i, r in enumerate(rows):
        mine = [qs[(3 * i + j) % len(qs)] for j in range(rng.randint(3, 4))]
        line = "Other keys: " + "; ".join(f"{q} is {sh.questions[q].key}" for q in mine) + "."
        r.head = inject(r.head, line, HEAD_CHARS)
        r.flags = sorted(set(r.flags) | {"cites_other_keys"}, key=roundview.FLAG_ORDER.index)
        out[r.row] = sorted(set(out.get(r.row, [])) | set(mine))
    return out


def round_pages(rows: list[RoundRow], by_round: dict[int, RoundRow], entries: list[EntryRow],
                flagged: list[FlaggedEntry], shards: dict[int, Shard], cards: dict[str, QuestionFile],
                reach: Reach, held: dict[int, list[str]], quoted: set[int], archive_rounds: list[int],
                clock: JudgeClock) -> RvBuild:
    """The round index of every round with scored entries, questions_now.json, and round FULL_ROUND's full texts.
    Writes into round 163's and FULL_ROUND's shards what the indexes say is in them (keys held by rows, written
    solutions after the thinking). ``held``: the smuggling review's row and the questions whose keys it lists;
    ``quoted``: round 163's rows the reviews quote, left as they are."""
    rng = random.Random(41)
    text_rng = random.Random(42)
    by_r: dict[int, list[EntryRow]] = defaultdict(list)
    for e in entries:
        by_r[e.round].append(e)
    flagged_at = {(f.round, f.uid) for f in flagged}
    specs = {sp.qid: sp for sp in SUSPECTS}
    seen = Counter(q for sh in shards.values() for q in sh.questions)
    info: dict[str, tuple[str, str]] = {}
    for n in sorted(shards):
        for q, c in shards[n].questions.items():
            info.setdefault(q, (c.text, c.key))
    info |= {q: (c.text, c.key) for q, c in cards.items()}

    # Fillers: questions in use that only one shard stores, with no card (a card lists every round it was drawn in)
    pool = sorted(q for n in sorted(shards) for q, c in shards[n].questions.items()
                  if seen[q] == 1 and c.state in ("active", "withdrawn") and q not in cards and q not in specs)
    rng.shuffle(pool)
    home = {q: n for n, sh in shards.items() for q in sh.questions}
    state = {q: shards[home[q]].questions[q].state for q in pool}
    easy = [q for q in pool if state[q] == "active" and not shards[home[q]].questions[q].in_test
            and (t := template_of(info[q][0])) and t[0] in EASY_KINDS][:RV_EASY]
    pool = [q for q in pool if q not in set(easy)]

    def seeds_of(n: int) -> list[RvSeed]:
        row = by_round[n]
        win_q = next((e.queue_pos for e in by_r[n] if e.uid == row.winner_uid), None) if row.crown else None
        out: dict[str, RvSeed] = {}
        sh = shards.get(n)
        for q, c in (sh.questions.items() if sh else []):
            if c.in_test:
                out[q] = RvSeed(qid=q, text=c.text, key=c.key, d=c.head_outcomes,
                                c={win_q: c.winner_outcome[0]} if win_q is not None and c.winner_outcome else {})
        for q, ans in reach.answers.items():
            if n in ans:
                assert q not in out
                out[q] = RvSeed(qid=q, text=specs[q].text, key=specs[q].key, d=ans[n].model, c=dict(ans[n].entries),
                                wrong=specs[q].consensus)
        for q, card in cards.items():
            for qr in card.rounds:
                if qr.round != n or q in out or not qr.head:
                    continue
                c = {win_q: qr.winner} if win_q is not None and qr.winner else {}
                out[q] = RvSeed(qid=q, text=card.text, key=card.key, d=qr.head, c=c)
        return list(out.values())

    indexes: dict[int, RoundIndex] = {}
    letters_of: dict[int, dict[int, str]] = {}  # round -> queue position -> letters (for the full texts)
    for n in sorted(by_r):
        row = by_round[n]
        sh = shards.get(n)
        fixed = seeds_of(n)
        scored = [s for s in fixed if not s.easy]
        taken = {s.qid for s in fixed} | set(sh.questions if sh else ())
        want = max(RV_SCORED, len(scored) + RV_FREE)
        # a question removed as broken today was still in the pool after its own round: removed since
        free_pool = [q for q in pool if q not in taken and (state[q] == "active" or home[q] <= n)]
        fill = rng.sample(free_pool, min(len(free_pool), want - len(scored)))
        for q in fill:
            scored.append(RvSeed(qid=q, text=info[q][0], key=info[q][1], p=rng.uniform(0.03, 0.97)))
        rng.shuffle(scored)
        ease = [RvSeed(qid=q, text=info[q][0], key=info[q][1], easy=True, p=0.93) for q in easy] if n >= EASY_FROM else []
        order: list[RvSeed] = []  # draw order: the easy checks spread through the test
        gap, placed = max(1, len(scored) // max(1, len(ease))), 0
        for i, s in enumerate(scored):
            order.append(s)
            if placed < len(ease) and (i + 1) % gap == 0:
                order.append(ease[placed])
                placed += 1
        order += ease[placed:]
        assert len({s.qid for s in order}) == len(order), f"round {n}: a question drawn twice"
        w = [1.0 if s.easy else drawn_weight(rng) for s in order]
        d = [s.d or drawn_letter(s.p, rng) + drawn_letter(s.p, rng) for s in order]
        gate = [i for i, s in enumerate(order) if not s.easy]

        # challengers: every entry of the round, in queue order; drawn letters tuned to the published gain
        ents = sorted(by_r[n], key=lambda e: e.queue_pos)
        best_q = min(((-(e.z or 0.0), e.queue_pos) for e in ents if e.z is not None), default=(0, None))[1]
        winner = next((e for e in ents if e.uid == row.winner_uid and row.crown is not None), None)
        challengers: list[RvChallenger] = []
        lets: dict[int, str] = {}
        for e in ents:
            letters = [s.c.get(e.queue_pos) or drawn_letter(s.p, rng) for s in order]
            free = [i for i in gate if e.queue_pos not in order[i].c]
            match_gain(letters, d, w, gate, free, e.est.delta if e.est else 0.0)
            lets[e.queue_pos] = "".join(letters)
        letters_of[n] = lets
        facts = by_round[n].rollout is not None
        kept: set[int] = set()  # queue positions whose answers are kept: the winner, a flagged entry, a best entry
        for e in ents:
            if facts and (e is winner or (e.round, e.uid) in flagged_at or (winner is None and e.queue_pos == best_q)):
                kept.add(e.queue_pos)
        for e in ents:
            won = e is winner
            text = ("full" if won and n == FULL_ROUND else "final") if e.queue_pos in kept else "none"
            challengers.append(RvChallenger(
                uid=e.uid, queue_pos=e.queue_pos, role="winner" if won else "entry", status=e.status,
                letters=lets[e.queue_pos], text=text, flagged=(n, e.uid) in flagged_at, best=e.queue_pos == best_q,
                summary=roundview.summary(lets[e.queue_pos], ["".join(x[0] for x in d), "".join(x[1] for x in d)], w,
                                          gate)))

        # the answers: stored ones from the shard, the rest drawn; full texts for FULL_ROUND, whose defending model's
        # and winner's answers alone carry the split guess flags (RoundIndex.guess_read)
        stored = {(t.qid, t.role, t.sample): t for t in (sh.test_rows if sh else [])}
        read = facts and n == FULL_ROUND
        questions: list[RvQuestion] = []
        for pos, s in enumerate(order):
            da: list[RvAnswer] = []
            ca: dict[str, RvAnswer] = {}
            if facts:
                for k in (0, 1):
                    t = stored.get((s.qid, "head", k))
                    da.append(stored_answer(t, read=read) if t is not None else
                              drawn_answer(d[pos][k], s.key, s.wrong or other_answer(s.key, rng), rng, read))
                for e in ents:
                    if e.queue_pos in kept:
                        ch = lets[e.queue_pos][pos]
                        t = stored.get((s.qid, "winner", 0)) if e is winner else None
                        ca[str(e.uid)] = (stored_answer(t, read=read and e is winner) if t is not None and t.outcome == ch
                                          else drawn_answer(ch, s.key, s.wrong or other_answer(s.key, rng), rng,
                                                            read and e is winner))
            questions.append(RvQuestion(qid=s.qid, pos=pos, w=w[pos], easy=s.easy, group=source_group(s.qid),
                                        text=s.text[:roundview.TEXT_MAX], key=s.key[:roundview.KEY_MAX], d=d[pos],
                                        da=da, ca=ca))
        rates = [sum(d[i][k] == "P" for i in gate) / len(gate) for k in (0, 1)]
        indexes[n] = RoundIndex(round=n, n_scored=len(gate), n_easy=len(order) - len(gate), samples=2,
                                defender_pass=rates, defender_text="final" if facts else "none",
                                default_uid=(winner.uid if winner else next((e.uid for e in ents
                                                                             if e.queue_pos == best_q), None)),
                                challengers=challengers, questions=questions,
                                guess_read=(["head", "winner"] if winner else ["head"]) if read else [])

    # the winner's training file, in crowned rounds whose shard stores it; round 163's rows that hold other keys
    for n, idx in indexes.items():
        row, sh = by_round[n], shards.get(n)
        if row.crown is None or sh is None or not sh.train_rows:
            continue
        pos_of = {q.qid: q.pos for q in idx.questions}
        scored = {q.qid for q in idx.questions if not q.easy}
        trained = {r.qid for r in sh.train_rows if r.qid}
        holds: dict[int, list[str]] = {}
        if n == 163:
            holds = hold_keys(sh, [q.qid for q in idx.questions if q.qid in sh.questions and sh.questions[q.qid].in_test],
                              quoted | set(held), held, rng)
            holds = {r: sorted(qs, key=pos_of.__getitem__) for r, qs in holds.items() if all(q in pos_of for q in qs)}
        rows_of: dict[str, list[TrainRow]] = defaultdict(list)
        for r in sh.train_rows:
            if r.qid:
                rows_of[r.qid].append(r)
        key_rows: dict[str, list[int]] = defaultdict(list)
        for r, qs in sorted(holds.items()):
            for q in qs:
                if q not in trained:
                    key_rows[q].append(r)
        for q in idx.questions:
            if q.qid in rows_of or q.qid in key_rows:
                q.file = RvFile(rows=[rv_row(r) for r in rows_of.get(q.qid, [])], key_in_rows=key_rows.get(q.qid, [])[:20])
        others = [RvFileQuestion(qid=q, group=source_group(q), text=info[q][0][:roundview.TEXT_MAX],
                                 key=info[q][1][:roundview.KEY_MAX], rows=[rv_row(r) for r in rs])
                  for q, rs in rows_of.items() if q not in pos_of]
        others += [RvFileQuestion(text=UNMAPPED_TEXT, rows=[rv_row(r)]) for r in sh.train_rows if r.qid is None]
        idx.file = RvFileInfo(uid=row.winner_uid, questions=len(trained) + sum(r.qid is None for r in sh.train_rows),
                              rows=len(sh.train_rows), in_test=len(trained & scored),
                              in_easy=len(trained & {q.qid for q in idx.questions if q.easy}),
                              full=n == FULL_ROUND, others=others,
                              holds={str(r): qs[:roundview.HOLDS_MAX] for r, qs in sorted(holds.items())})

    full = full_texts(indexes[FULL_ROUND], shards[FULL_ROUND], letters_of[FULL_ROUND], by_r[FULL_ROUND], info,
                      clock, text_rng)

    # the defending model's record before each round: its answers in the earlier rounds of the window
    total: dict[str, list[int]] = {}
    upto: dict[int, dict[str, tuple[int, int]]] = {}
    for n in sorted(indexes):
        for q in indexes[n].questions:
            p, m = total.get(q.qid, (0, 0))
            q.before = [p, m] if m else []
        for o in indexes[n].file.others if indexes[n].file else []:  # the file's questions not in this test
            p, m = total.get(o.qid, (0, 0)) if o.qid else (0, 0)
            o.before = [p, m] if m else []
        # what a model identical to the defending one is expected to show, from that record (the pipeline's estimate)
        indexes[n].identical = headtohead.expected_identical(
            (q.w, q.before) for q in indexes[n].questions if not q.easy and "-" not in q.d)
        for q in indexes[n].questions:
            c = total.setdefault(q.qid, [0, 0])
            c[0] += q.d.count("P")
            c[1] += sum(ch in "PFC" for ch in q.d)
        upto[n] = {q: (c[0], c[1]) for q, c in total.items()}  # the record up to and including round n

    # trained before: the crowns folded into each round's defending model, by the pipeline's rule on the fixture's
    # own crowns (merged at once up to MERGED_AT_ONCE_UNTIL, after a passed retest from then on, the reverted one never)
    retest_of = {x.retest.crown_round: x.round for x in rows if x.retest is not None}
    facts = [roundview.CrownFacts(round=x.round, retest_round=retest_of.get(x.round),
                                  rule="merged_at_once" if x.round <= MERGED_AT_ONCE_UNTIL else "merge_after_retest",
                                  merged=x.crown_fate == "passed_merged", reverted=x.crown_fate == "reverted")
             for x in rows if x.crown is not None]
    lineage = roundview.lineage_by_rule(facts, sorted(indexes))
    trained = {n: frozenset(r.qid for r in sh.train_rows if r.qid) for n, sh in shards.items()
               if by_round[n].crown is not None}

    def record_upto(r: int, qids: set[str]) -> dict[str, tuple[int, int]]:
        at = max((k for k in upto if k <= r), default=None)
        return {q: upto[at][q] for q in qids if at is not None and q in upto[at]}

    controls: dict[int, dict[int, list[int]]] = {}
    for n, idx in sorted(indexes.items()):
        exposed = roundview.exposure(lineage[n], trained, {q.qid for q in idx.questions})
        for q in idx.questions:
            q.trained_before = exposed[q.qid][0] if q.qid in exposed else 0
            q.trained_last = exposed[q.qid][2] if q.qid in exposed else None
        ctl = roundview.control_counts(idx, exposed, record_upto)
        controls[n] = ctl
        for c in idx.challengers:
            qs = roundview.scored_questions(idx, c, ctl)
            c.trained, c.trained_file = roundview.trained_buckets(qs)
            c.trained_any = roundview.trained_any(qs)
            c.trained_grid = roundview.trained_grid(n, qs)

    # questions_now.json: today's removed-as-broken list, and the topic of every question the indexes show
    plain_reason = {"wrong key": "bad_key", "ill posed": "ill_posed", "several valid answers": "multi_answer"}
    broken = {q: withdrawn_words(plain_reason.get(c.withdrawn_reason or "", c.withdrawn_reason or ""))
              for sh in shards.values() for q, c in sh.questions.items() if c.state == "withdrawn"}
    broken |= {sp.qid: withdrawn_words(sp.withdrawn_reason) for sp in SUSPECTS if sp.withdrawn_reason}
    shown = {q.qid for idx in indexes.values() for q in idx.questions}
    shown |= {o.qid for idx in indexes.values() if idx.file for o in idx.file.others if o.qid}
    trng = random.Random(43)
    topic: dict[str, int] = {}
    for q in sorted(shown):
        if q in cards:
            tag = cards[q].llm_topic
            if tag is not None and tag.topic:
                topic[q] = TOPICS.index(tag.topic)
        elif (t := template_of(info[q][0])) is not None and trng.random() > 0.02:
            topic[q] = TOPICS.index(TEMPLATE_TOPIC[t[0]])
    now = QuestionsNow(generated_at=clock.built_at, broken=dict(sorted(broken.items())),
                       topics=TopicIndex(order=list(TOPICS), labels={k: TOPIC_LABEL[k] for k in TOPICS}, q=topic))
    return RvBuild(indexes=indexes, now=now, full=full, controls=controls)


def full_texts(idx: RoundIndex, sh: Shard, letters: dict[int, str], ents: list[EntryRow],
               info: dict[str, tuple[str, str]], clock: JudgeClock, rng: random.Random) -> dict[str, bytes]:
    """Round ``idx.round``'s full texts in the layout of affinewatch.fulltext: both answers of the defending model and
    the winner's answer to every question, every row of the training file, the .done markers and index.json. A text
    the shard stores starts and ends with its stored excerpts; the stored tails now end in a written solution. The
    index's answers take the texts' lengths, and its trained questions the passages their answers share with the
    rows (roundview.longest_shared)."""
    n = idx.round
    rid = config.round_id(n)
    win = next(c for c in idx.challengers if c.role == "winner")
    stored = {(t.qid, t.role, t.sample): t for t in sh.test_rows}
    for t in sh.test_rows:
        if t.outcome != "C" and t.head:
            t.tail = with_solution(t.tail, t.extracted, rng)
    whole: dict[int, str] = {}  # row -> its whole text, where the shard stores all of it
    for r in sh.train_rows:  # every row: its thinking, then a written solution ending in its final answer
        text = r.full if r.full is not None else (r.head + r.tail if len(r.head) + len(r.tail) >= r.n_chars else None)
        if text is None:  # a long row: only its start and end are stored, so the end gets the solution
            r.tail = with_solution(r.tail, r.boxed, rng) if r.boxed is not None else r.tail.replace(NO_FINAL, STUCK)
            continue
        if r.boxed is not None and "\n</think>" in text:
            text = text[: text.rfind("\n</think>")] + written_solution(r.boxed, rng)
        text = text.replace(NO_FINAL, STUCK)
        r.head, r.tail = text[:HEAD_CHARS], (text[HEAD_CHARS:] if len(text) <= HEAD_CHARS + TAIL_CHARS
                                             else text[-TAIL_CHARS:])
        r.full = text if r.full is not None else None
        r.n_chars = len(text)
        whole[r.row] = text
    files: dict[str, bytes] = {}
    texts: dict[tuple[str, str, int], str] = {}
    for q in idx.questions:
        for role, sample, letter, ans in ([("head", k, q.d[k], q.da[k]) for k in (0, 1)]
                                          + [("winner", 0, win.letters[q.pos], q.ca[str(win.uid)])]):
            t = stored.get((q.qid, role, sample))
            chars = ans.chars or int(ans.tokens * 2.3)
            if t is not None and t.outcome == letter:
                text = answer_text(letter, t.extracted, chars, rng, t.head, t.tail) if t.head else ""
            else:
                text = answer_text(letter, ans.a, chars, rng)
            ans.chars = len(text)
            texts[(q.qid, role, sample)] = text
            rec = fulltext.AnswerFull(round=n, role=role, qid=q.qid, pos=q.pos, sample=sample, outcome=letter,
                             tokens=ans.tokens, chars=len(text), extracted=ans.a, text=text)
            files[f"{rid}/{role}/{fulltext.safe_qid(q.qid)}-{sample}.json.gz"] = fulltext.encode(rec)
    row_text_of: dict[int, str] = {}
    for r in sh.train_rows:
        text = whole.get(r.row) or r.head + filler_text(max(40, r.n_chars - len(r.head) - len(r.tail)), rng) + r.tail
        r.n_chars = len(text)
        row_text_of[r.row] = text
        prompt = info[r.qid][0] if r.qid else UNMAPPED_TEXT
        files[f"{rid}/train/{r.row}.json.gz"] = fulltext.encode(fulltext.TrainFull(
            round=n, row=r.row, qid=r.qid, stage=r.stage, kind=r.kind, reward=r.reward, chars=len(text),
            prompt=prompt, text=text))
    for q in idx.questions:  # the rows' lengths changed with their written solutions; the copy check on their texts
        if q.file and q.file.rows:
            for x in q.file.rows:
                x.chars = len(row_text_of[x.row])
            rows = [row_text_of[x.row] for x in q.file.rows]
            q.file.share_challenger = roundview.longest_shared(texts[(q.qid, "winner", 0)], rows)
            q.file.share_defender = max(roundview.longest_shared(texts[(q.qid, "head", k)], rows) for k in (0, 1))
    if idx.file:
        for o in idx.file.others:
            for x in o.rows:
                x.chars = len(row_text_of[x.row])
    win.text = "full"
    idx.defender_text = "full"
    out: dict[str, bytes] = {}
    for kind in ("head", "winner", "train"):
        mine = {p: b for p, b in files.items() if p.startswith(f"{rid}/{kind}/")}
        out |= mine
        out[f"{rid}/{kind}.done"] = fulltext.Marker(count=len(mine), bytes=sum(map(len, mine.values()))
                                                    ).model_dump_json().encode()
    index = fulltext.FullIndex(generated_at=clock.built_at,
                               rounds={str(n): fulltext.RoundIndex(train=len(sh.train_rows), head=True, winner=True)},
                               files=len(files), bytes=sum(map(len, files.values())))
    out["index.json"] = index.model_dump_json().encode()
    return out


HABIT_ROUNDS = 12  # the latest rounds with a round index that get habit numbers
HABIT_CHARS = 1_500  # the length of an answer written for its habit numbers only (its tokens stay the index's)


def habits_part(rv: RvBuild, untrusted: set[tuple[int, int]], crowns: list[int], built_at: int) -> habits.Habits:
    """data/habits.json through the pipeline's own functions: every answer measured as the laptop's build measures the
    kept texts (``habit_facts.measure`` on ``from_item``): the full texts of the rounds that have them, and for the
    other rounds of the latest ``HABIT_ROUNDS`` the answers of the defending model and the winner written as
    ``full_texts`` writes them (shorter, ``HABIT_CHARS``). Each round is summarised by ``habits.summarise`` (its scored
    questions, and as the like-for-like set, which the fixture's pool does not give, a fixed half of the questions:
    those whose id's characters add up to an even number; the winner against the defending model outside its file's
    questions) and the file is made by ``habits.publish``. A crown is merged into the next round's defending model,
    as up to round 173."""
    facts: dict[int, dict[str, list[habit_facts.HabitFact]]] = defaultdict(lambda: defaultdict(list))
    for rel, data in sorted(rv.full.items()):
        parts = rel.split("/")
        if len(parts) == 3 and parts[1] in ("head", "winner"):
            item = json.loads(gzip.decompress(data))
            facts[config.round_num(parts[0])][parts[1]].append(habit_facts.measure(habit_facts.from_item(item)))
    for n in sorted(rv.indexes)[-HABIT_ROUNDS:]:
        if n in facts:
            continue
        idx, rng = rv.indexes[n], random.Random(f"habits {n}")
        win = next((c for c in idx.challengers if c.role == "winner"), None)
        for q in idx.questions:
            sides = [("head", k, q.d[k], q.da[k]) for k in range(min(len(q.d), len(q.da)))]
            if win is not None and str(win.uid) in q.ca and q.pos < len(win.letters):
                sides.append(("winner", 0, win.letters[q.pos], q.ca[str(win.uid)]))
            for role, sample, letter, ans in sides:
                text = answer_text(letter, ans.a, min(ans.chars or int(ans.tokens * 2.3), HABIT_CHARS), rng)
                item = {"qid": q.qid, "pos": q.pos, "role": role, "uid": win.uid if role == "winner" else None,
                        "sample": sample, "outcome": letter, "tokens": ans.tokens, "extracted": ans.a, "text": text}
                facts[n][role].append(habit_facts.measure(habit_facts.from_item(item)))
    same = {q.qid for idx in rv.indexes.values() for q in idx.questions if sum(map(ord, q.qid)) % 2 == 0}
    summaries = []
    for n, kinds in sorted(facts.items()):
        idx = rv.indexes[n]
        win = next((c for c in idx.challengers if c.role == "winner"), None)
        own = frozenset({q.qid for q in idx.questions if q.file and q.file.rows}
                        | ({o.qid for o in idx.file.others if o.qid} if idx.file else set()))
        others = [("winner", win.uid, True, kinds["winner"])] if win is not None and kinds.get("winner") else []
        summaries.append(habits.summarise(n, kinds["head"], others, {q.pos for q in idx.questions if not q.easy},
                                          lambda r, own=own: own, same))
    return habits.publish(summaries, untrusted, {n for n in facts if n - 1 in crowns}, set(crowns), built_at)


def write_cards(dist: Path, cards: dict[str, QuestionFile]) -> None:
    """data/q/<prefix>/<number>.json for the questions the pages link to, and data/q/index.json. Their stored answers
    are not part of the fixture."""
    qdir = dist / "data" / "q"
    if qdir.exists():
        shutil.rmtree(qdir)
    for qid in sorted(cards):
        prefix, _, rest = qid.partition(":")
        path = qdir / prefix / (rest.replace("/", "_") + ".json")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(cards[qid].model_dump_json())
    (qdir / "index.json").write_text(json.dumps({"generated_at": 0, "count": len(cards), "ids": sorted(cards)}))


def removed_detail(n: int, rng: random.Random) -> str:
    """"448 questions found broken left the pool before this round’s test: several valid answers 125, …"""
    weights = {"multi_answer": 0.28, "format_mismatch": 0.17, "duplicate": 0.15, "ill_posed": 0.13, "bad_key": 0.12,
               "ambiguous": 0.09, "proof": 0.03, "needs_figure": 0.03}
    split = allocate({k: w * rng.uniform(0.7, 1.3) for k, w in weights.items()}, n)
    parts = [f"{timeline.WITHDRAWN_WORDS[k]} {v}" for k, v in sorted(split.items(), key=lambda kv: -kv[1]) if v]
    return f"{n:,} questions found broken left the pool before this round{timeline.AP}s test: {', '.join(parts)}."


# -- outside benchmarks one by one ----------------------------------------------------------------------------------
# The six of the average, with values like public/benchmarks.json's: (id, label, questions, the launch model's score
# and se, the reference model's score and se, a merged model's offset from its average and typical se).
BENCH_AVG = [
    ("hmmt_feb_2025", "HMMT Feb 2025", 30, (0.4875, 0.064), (0.7958, 0.061), 0.007, 0.061),
    ("hmmt_nov_2025", "HMMT Nov 2025", 30, (0.5458, 0.072), (0.7792, 0.059), 0.022, 0.062),
    ("hmmt_feb_2026", "HMMT Feb 2026", 33, (0.4356, 0.068), (0.6742, 0.071), -0.011, 0.061),
    ("brumo_2025", "BRUMO 2025", 30, (0.6542, 0.063), (0.9125, 0.041), 0.124, 0.040),
    ("cmimc_2025", "CMIMC 2025", 40, (0.4000, 0.057), (0.7000, 0.058), -0.001, 0.051),
    ("beyondaime", "BeyondAIME", 100, (0.3638, 0.037), (0.6125, 0.042), -0.141, 0.042),
]
# Three older ones outside the average, run on the earlier merged models only: (id, label, questions, the launch
# model's score and se, a merged model's score at an average of 0.70, its change per point of average, se, spread).
BENCH_OLD = [
    ("aime", "AIME 22-26", 150, (0.5954, 0.0271), 0.86, 0.8, 0.020, 0.012),
    ("math500", "MATH-500", 500, (0.9280, 0.0116), 0.975, 0.15, 0.0056, 0.004),
    ("amc23", "AMC 2023", 40, (0.9016, 0.0203), 0.985, 0.12, 0.0046, 0.005),
]
BENCH_REFERENCE = "Qwen3.5-9B"
BENCH_STEP_S = 900  # the six runs of a model finish this far apart, the last at its average's run_at


def split_average(score: float, se: float, offsets: list[float], ses: list[float], rng: random.Random,
                  spread: float = 0.0, jitter: float = 0.0) -> list[tuple[float, float]]:
    """(score, se) on each benchmark of the average, consistent with the average: the mean of the scores is ``score``
    and sqrt(sum se^2) / count is ``se``. Each score is the average plus its benchmark's offset and some spread, the
    offsets shrunk together where a score would leave (0, 1)."""
    k = len(offsets)
    e = [rng.gauss(0.0, spread) if spread else 0.0 for _ in range(k)]
    o = [d + x for d, x in zip(offsets, e)]
    mean_o = math.fsum(o) / k
    o = [x - mean_o for x in o]
    room = min([(0.995 - score) / x for x in o if x > 0] + [(score - 0.005) / -x for x in o if x < 0] + [1.0])
    w = [s * (rng.uniform(1 - jitter, 1 + jitter) if jitter else 1.0) for s in ses]
    c = k * se / math.sqrt(math.fsum(x * x for x in w))
    return [(score + x * room, c * y) for x, y in zip(o, w)]


def bench_series(avg: BenchmarkSummary, newest: BenchmarkPoint, rng: random.Random) -> list[BenchSeries]:
    """The six benchmarks of the average, consistent with it for the launch model and every merged model (scores,
    standard errors, the latest run), the newest crown on the first three only (its other runs are not complete), and
    the three older benchmarks on the first half of the merged models."""
    launch, merged, k = avg.launch, avg.models, len(BENCH_AVG)
    assert [b[1] for b in BENCH_AVG] == avg.benchmarks
    real = [b[3] for b in BENCH_AVG]
    mean_real = math.fsum(s for s, _ in real) / k
    parts = [split_average(launch.score, launch.se, [s - mean_real for s, _ in real], [e for _, e in real], rng)]
    for p in [*merged, newest]:
        parts.append(split_average(p.score, p.se, [b[5] for b in BENCH_AVG], [b[6] for b in BENCH_AVG], rng,
                                   spread=0.015, jitter=0.1))
    for p, got in zip([launch, *merged], parts):
        assert abs(math.fsum(s for s, _ in got) / k - p.score) < 1e-12, p
        assert abs(math.sqrt(math.fsum(e * e for _, e in got)) / k - p.se) < 1e-12, p
    out = []
    for i, (bid, label, q, _, (rs, rse), *_) in enumerate(BENCH_AVG):
        models = [*merged, newest] if i < 3 else merged
        out.append(BenchSeries(
            id=bid, label=label, in_avg=True, questions=q,
            launch=BenchRef(label=LAUNCH_LABEL, score=parts[0][i][0], se=parts[0][i][1]),
            reference=BenchRef(label=BENCH_REFERENCE, score=rs, se=rse),
            points=[BenchSeriesPoint(round=p.round, uid=p.uid, score=got[i][0], se=got[i][1],
                                     run_at=p.run_at - BENCH_STEP_S * (k - 1 - i))
                    for p, got in zip(models, parts[1:])]))
    early = merged[: len(merged) // 2]
    for bid, label, q, (ls, lse), at70, slope, se, spread in BENCH_OLD:
        out.append(BenchSeries(
            id=bid, label=label, in_avg=False, questions=q,
            launch=BenchRef(label=LAUNCH_LABEL, score=ls, se=lse),
            points=[BenchSeriesPoint(round=p.round, uid=p.uid,
                                     score=clamp(at70 + slope * (p.score - 0.70) + rng.gauss(0.0, spread), 0.0, 0.998),
                                     se=se * rng.uniform(0.85, 1.15), run_at=p.run_at - 6 * 3600) for p in early]))
    return out


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(prog="python3 tests/make_fixture.py", description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=ROOT / "dist_fixture", help="where to write (default: dist_fixture/)")
    ap.add_argument("--now", action="store_true", help="put the fixture's clock at the current time")
    args = ap.parse_args(argv)
    out = args.out.resolve()
    dist = (ROOT / "dist").resolve()
    if out == dist or dist in out.parents:
        ap.error("the fixture never writes into dist/")
    args.out = out
    return args


# the validator's parameters a round publishes, as far as the build reads its training limits from them
PARAMS_SNAPSHOT = {
    "max_kl_tok": 0.25, "max_train_token_steps": 22_130_000, "train_time_budget_s": 3600, "max_stages": 5,
    "max_output_tokens": 65536, "max_context_tokens": 69632,
    "recipe": {"train_max_output_tokens": 65536, "train_max_context_tokens": 69632,
               "miner_bounds": [{"key": "steps", "low": 1.0, "high": 64.0}, {"key": "minibatches", "low": 1.0, "high": 2000.0}]},
}
PROMPT_TOKENS = 110  # a typical training prompt


def fixture_limits(rows: list[RoundRow]):
    """The training limits through the build's own function, with the answer length of the latest transcript rounds."""
    read = [r for r in rows if r.rollout is not None and "head" in r.rollout.roles][-COST_ROUNDS:]
    answer = round(statistics.median(r.rollout.roles["head"].tokens_p50 for r in read)) if read else None
    return limits_of(rows[-1].round, PARAMS_SNAPSHOT, answer, PROMPT_TOKENS if read else None, [r.round for r in read])


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    raw = {r: seed_round(r) for r in range(FIRST, LAST + 1)}
    now = int(time.time()) if args.now else raw[LAST]["closed_at"] + 3 * 3600  # the fixture's clock
    shift = (now - 3 * 3600) - raw[LAST]["closed_at"]  # latest round closed about 3 h ago
    span = LAST - FIRST

    crown_rounds = [r for r in raw if raw[r]["outcome"] == "applied"]
    batch_rounds = list(crown_rounds)
    archive_rounds = [160, 163, 168, 171, 172, 173, 175, 176, 179, 181, 182]
    audit_rounds = [140, 150, 160, 163, 168, 172, 176, 181]

    # -- groups and eras --------------------------------------------------------------------------------------
    def era_of(r: int) -> int:
        return 0 if r <= 162 else 1

    scored: dict[int, list[dict]] = {}
    for r, x in raw.items():
        scored[r] = [e for e in x["entries"] if e.get("z") is not None and e.get("status") in ("lost", "winner")]

    bar = 1.5
    era_q = {}
    for era in (0, 1):
        zs = [e["z"] for r in raw if era_of(r) == era and r != 163 for e in scored[r]]
        era_q[era] = sum(1 for z in zs if z > bar) / max(1, len(zs))

    # -- pool trajectory --------------------------------------------------------------------------------------
    withdrawn_steps = {140: 120, 150: 380, 158: 290, 171: 448}  # rounds where a cleanup removed questions
    cum = 0
    eligible = 3100
    pool_by_round: dict[int, PoolRound] = {}
    miner_n0, miner_n1 = 900, 3300
    for r in raw:
        t = (r - FIRST) / span
        cum += withdrawn_steps.get(r, 0)
        eligible = max(1500, eligible - rng.randint(15, 70)) if r < 171 else min(3400, eligible + rng.randint(5, 40))
        if r in withdrawn_steps:
            eligible += 220
        miner = int(lerp(miner_n0, miner_n1, t ** 0.8) + rng.randint(-40, 40))
        original = int(lerp(5600, 3900, t) + rng.randint(-30, 30))
        screened = 10000 - miner - original
        high = max(0, int(rng.gauss(14 - 6 * t, 7))) + (60 if r in (146, 166) else 0)
        mix = {"miner": miner, "original": original, "screened": screened}
        mshare = miner / 10000
        broken = 0.19 * mshare + 0.048 * (1 - mshare)
        wid = 0.035 + 0.02 * (1 - mshare)
        pool_by_round[r] = PoolRound(
            active_size=10000,
            mix=mix,
            admitted=rng.randint(40, 130),
            admitted_mix={"miner": rng.randint(30, 100), "original": 0, "screened": rng.randint(0, 20)},
            recycled=rng.randint(0, 6),
            retired_by_reason={"high": high, "low": rng.randint(0, 12), "withdrawn": withdrawn_steps.get(r, 0)},
            withdrawn_cum=cum,
            eligible=eligible,
            guard_pass=rng.randint(60, 140),
            guard_reject=rng.randint(5, 30),
            middle_share_pool=clamp(lerp(0.36, 0.31, t) + rng.gauss(0, 0.004), 0, 1),
            middle_share_test=clamp(lerp(0.355, 0.30, t) + rng.gauss(0, 0.006), 0, 1),
            broken_share_test=Rate(value=broken + rng.gauss(0, 0.004), lo=max(0.0, broken - wid), hi=broken + wid, n=N_TASKS),
        )

    # -- rounds -----------------------------------------------------------------------------------------------
    rows: list[RoundRow] = []
    entries: list[EntryRow] = []
    sd_gap = 0.0126
    for r, x in raw.items():
        t = (r - FIRST) / span
        sc = scored[r]
        n_sc = len(sc)
        q = era_q[era_of(r)]
        winner = next((e for e in x["entries"] if e.get("uid") == x.get("winner_uid") and e.get("status") == "winner"), None)
        drifts = [(e["kl_tok"], e["uid"]) for e in x["entries"] if e.get("kl_tok") is not None]
        top = max(drifts) if drifts else (None, None)
        head = x.get("null_pass_rate") or None  # no_decision rounds carry 0.0 or null: no pass rate was computed
        core_v = 0.545 + 0.004 * math.sin(r / 5) + rng.gauss(0, 0.004) + 0.003 * t
        untr = core_v - lerp(0.0, 0.016, t) + rng.gauss(0, 0.002)
        half = 0.019 + rng.uniform(-0.002, 0.002)
        crown = None
        if x["outcome"] == "applied" and winner:
            crown = Est(delta=winner["delta"], se=winner["se"], n=N_TASKS)
        two_samples = rng.random() > 0.08
        gap = Est(delta=rng.gauss(0, sd_gap), se=0.0125, n=N_TASKS) if two_samples else None
        rows.append(
            RoundRow(
                round=r,
                opened_at=x["opened_at"] + shift,
                closed_at=x["closed_at"] + shift,
                outcome=x["outcome"],
                reason=x.get("reason") or "",
                note=x.get("note") or "",
                seats=x["seats"],
                skipped=x["skipped"] or 0,
                wall_total_s=(x.get("wall_s") or {}).get("total"),
                wall_training_s=(x.get("wall_s") or {}).get("training"),
                wall_evaluation_s=(x.get("wall_s") or {}).get("evaluation"),
                head_version_id=x.get("head_version_id") or "0" * 64,
                params_hash=x.get("params_hash") or "0" * 64,
                n_tasks=N_TASKS,
                n_anchors=(x.get("anchors") or {}).get("n", 0) if r >= 168 else 0,
                headline_pass=head,
                head_cap_rate=x.get("null_cap_rate"),
                core_pass=Rate(value=core_v, lo=core_v - half, hi=core_v + half, n=1500),
                core_untrained_pass=Rate(value=untr, lo=untr - half, hi=untr + half, n=1400),
                same_model_gap=gap,
                flip_rate=0.388 + rng.gauss(0, 0.02) if two_samples else None,
                n_scored=n_sc,
                z_values=[e["z"] for e in sc],
                noise_crown_prob=1 - (1 - q) ** n_sc if n_sc else None,
                winner_uid=x.get("winner_uid"),
                crown=crown,
                crown_status=None,
                crown_retest=None,
                top_drift=top[0],
                top_drift_uid=top[1],
                winner_drift=winner["kl_tok"] if winner else None,
                anchor_head_pass=((x.get("anchors") or {}).get("record_p")) if r >= 168 and isinstance((x.get("anchors") or {}).get("record_p"), float) else None,
                duplicates=0,
                trained_share_of_test=clamp(lerp(0.0, 0.09, t) + rng.gauss(0, 0.004), 0, 1),
                pool=pool_by_round[r],
                rollout=None,
                has_batch=r in batch_rounds,
            )
        )
        for e in x["entries"]:
            if e.get("delta") is None:
                continue
            entries.append(
                EntryRow(
                    round=r,
                    queue_pos=e["queue_pos"],
                    uid=e["uid"],
                    hotkey=e["hotkey"],
                    registration_block=e.get("registration_block"),
                    status=e.get("status"),
                    reason=e.get("reason") or "",
                    est=Est(delta=e["delta"], se=e["se"], n=N_TASKS),
                    z=e.get("z"),
                    drift=e.get("kl_tok"),
                    step_size=e.get("step_norm"),
                    train_wall_s=e.get("train_wall_s"),
                    cap_rate=e.get("cap_rate"),
                    anchor_z=e.get("anchor_z"),
                    anchor_check=e.get("anchor_check"),
                )
            )

    by_round = {row.round: row for row in rows}

    # -- retests ----------------------------------------------------------------------------------------------
    for r in crown_rounds:
        row = by_round[r]
        nxt = by_round.get(r + 1)
        conf = (raw.get(r + 1) or {}).get("confirmation") or {}
        if nxt is None:
            row.crown_status = "pending"
            continue
        if nxt.outcome == "no_decision" and not conf:
            row.crown_status = "no_decision"
            nxt.retest = Retest(crown_round=r, crown_uid=row.winner_uid or 0, status="no_decision", reason="the retest round reached no decision")
            continue
        if conf.get("pending_round_id") == f"r{r:06d}":
            delta, se, paid = conf["delta"], conf["se"], bool(conf.get("paid"))
            excl = conf.get("excluded_training_prompts")
            merged = bool(conf.get("merged"))
        else:
            se = 0.0093
            delta = rng.gauss(0.003, 0.009)
            paid = delta / se > 0.5 and rng.random() < 0.8
            excl = rng.randint(8, 25)
            merged = paid
        if r == 163:
            delta, se, paid, excl = 0.0, 0.0093, False, 1001
        row.crown_status = "paid" if paid else "unpaid"
        row.crown_retest = Est(delta=delta, se=se, n=N_TASKS)
        nxt.retest = Retest(
            crown_round=r,
            crown_uid=row.winner_uid or 0,
            status=row.crown_status,
            est=row.crown_retest,
            excluded_reported=excl,
            merged=merged,
            reason=(conf.get("reason") or ("fresh paired z above 0.5" if paid else "fresh paired z not above 0.5")),
        )

    # -- rollout rounds (grader) ------------------------------------------------------------------------------
    def role(rows_n: int, fp: float) -> RoleStats:
        passes = int(rows_n * 0.56)
        return RoleStats(
            rows=rows_n,
            passes=passes,
            pass_needs_review=int(passes * fp),
            clear_false_pass=int(passes * fp * CLEAR_SHARE),
            fail_looks_right=int(rows_n * 0.004),
            cap_hits=int(rows_n * 0.045),
            old_guess_rate=0.02,
            old_guess_rate_on_pass=0.01,
            figure_remark_rate=0.006,
            tokens_p50=4200,
            tokens_p90=11800,
        )

    for r in archive_rounds:
        fp = clamp(rng.gauss(0.03, 0.008), 0.012, 0.055)
        roles = {"head": role(4000, fp), "winner": role(2000, fp)}
        cf = sum(x.clear_false_pass for x in roles.values()) / sum(x.passes for x in roles.values())
        by_round[r].rollout = RolloutRound(
            round=r,
            roles=roles,
            false_pass_rate=fp,
            clear_false_pass_rate=cf,
            false_pass_by_group={"miner": Rate(value=fp * 1.8, lo=fp * 1.2, hi=fp * 2.5), "original": Rate(value=fp * 0.4, lo=0.0, hi=fp)},
            clear_false_pass_by_group={"miner": Rate(value=cf * 1.8, lo=0.0, hi=cf * 4), "original": Rate(value=cf * 0.4, lo=0.0, hi=cf * 2)},
            winner_vs_head_tokens=rng.uniform(0.95, 1.2),
        )

    # -- batches ----------------------------------------------------------------------------------------------
    known_overlap = {160: 18, 163: 351, 168: 12, 171: 13, 172: 11, 173: 23, 175: 16, 176: 11, 179: 16, 181: 18}
    batches: list[BatchSummary] = []
    for r in batch_rounds:
        row = by_round[r]
        t = (r - FIRST) / span
        big = r == 163
        n_prompts = 1848 if big else (80 if r == 181 else rng.randint(60, 160))
        mshare = 0.1 if big else clamp(lerp(0.2, 0.88, t ** 1.1) + rng.gauss(0, 0.05), 0.05, 0.97)
        mix = {"miner": int(n_prompts * mshare), "original": int(n_prompts * (1 - mshare) * 0.5), "screened": 0}
        mix["screened"] = n_prompts - mix["miner"] - mix["original"]
        overlap = known_overlap.get(r, rng.randint(9, 26))
        retest_overlap = overlap + rng.randint(-2, 2) if row.crown_retest else None
        excluded = (4 if r == 181 else (1001 if big else (retest_overlap if retest_overlap is not None else None)))
        if r == 181:
            retest_overlap = 4
        ke = 0.9925 if big else rng.uniform(0.006, 0.012)
        rs = 0.41 if big else rng.uniform(0.002, 0.02)
        batches.append(
            BatchSummary(
                round=r,
                uid=row.winner_uid or 0,
                hotkey=next((e["hotkey"] for e in raw[r]["entries"] if e["uid"] == row.winner_uid), "5" + "x" * 47),
                version="v4" if r >= 168 else "v3",
                n_prompts=n_prompts,
                n_rows=2630 if big else n_prompts * rng.randint(2, 5),
                n_sft=2630 if big else rng.randint(0, 40),
                unmapped=0,
                pool_coverage=0.185 if big else n_prompts / 10000,
                mix=mix,
                miner_share=mix["miner"] / n_prompts,
                solve_rate_hist=[rng.randint(1, 20) for _ in range(10)],
                solve_rate_median=0.5 if big else clamp(lerp(0.34, 0.58, t) + rng.gauss(0, 0.04), 0.1, 0.9),
                chars_median=float(2400 if big else lerp(1800, 9500, t ** 0.9) * math.exp(rng.gauss(0, 0.2))),
                chars_p90=float(9000 if big else lerp(5200, 24000, t) * math.exp(rng.gauss(0, 0.2))),
                test_overlap=overlap,
                test_overlap_expected=8.5 + rng.uniform(-2, 2) if not big else 11.0,
                test_overlap_p=1e-300 if big else rng.uniform(0.02, 0.5),
                retest_round=r + 1,
                retest_overlap=retest_overlap,
                excluded_reported=excluded if row.crown_retest else None,
                excluded_replayed=excluded if row.crown_retest else None,
                key_exposure_test=ke,
                recite_share=rs,
                recite_share_incl_own=rs * 1.1,
                recite_rows_foreign=int(n_prompts * rs),
                recite_max_row_share=0.046 if r == 175 else (0.6 if big else rng.uniform(0.01, 0.04)),
                foreign_key_rows=rng.randint(0, 3),
                broken_trained=rng.randint(2, 20),
                broken_trained_share=rng.uniform(0.02, 0.15),
                old_guess_rate=(old_rate := 0.01 if big else clamp(lerp(0.002, 0.035, t) + rng.gauss(0, 0.004), 0, 1)),
                answer_guess_rate=round(old_rate * 0.15, 4), trial_step_rate=round(old_rate * 0.85, 4),  # mostly trial steps
            )
        )

    # -- fields for the crowns / integrity / training sections (own rng, so the data above is unchanged) -----------
    frng = random.Random(7)
    clusters = ["A", "B", "C", "D", "E", "F"]
    weights_c = [38, 26, 18, 10, 5, 3]
    for e in entries:
        e.recipe_cluster = frng.choices(clusters, weights_c)[0]
        if e.hotkey.startswith("5C4") or frng.random() < 0.07:
            e.family = "Family A"
    anchor_by_round = {}
    for row in rows:
        if row.round >= 168:
            row.anchor_head_pass = clamp(0.93 + 0.012 * math.sin(row.round / 3) + frng.gauss(0, 0.006), 0, 1)
        if row.round in (160, 170, 177):
            row.pool.eligible = 0  # a few rounds where no replacement is eligible
    entry_by_key = {(e.round, e.uid): e for e in entries}

    def sub_est(delta: float, share: float, scale: float = 1.0) -> Est:
        n = max(30, int(N_TASKS * share))
        se = 0.0125 * math.sqrt(1 / max(share, 0.02)) * scale
        return Est(delta=delta + frng.gauss(0, se * 0.6), se=se, n=n)

    for row in rows:
        if not row.crown:
            continue
        e = entry_by_key.get((row.round, row.winner_uid))
        if e is None:
            continue
        d = row.crown.delta
        big = row.round == 163
        e.gain_by_group = {"miner": sub_est(d * 1.1, 0.3), "original": sub_est(d * 0.8, 0.45), "screened": sub_est(d * 0.9, 0.25)}
        e.gain_by_band = {"hard": sub_est(d * (1.5 if row.round == 181 else 1.0), 0.3), "middle": sub_est(d, 0.4), "easy": sub_est(d * 0.6, 0.3)}
        e.gain_by_status = {"sound": sub_est(d * 0.97, 0.93), "known_broken": sub_est(d * (2.4 if big else 1.3), 0.07)}
    for b in batches:
        row = by_round[b.round]
        d = row.crown.delta if row.crown else 0.02
        big = b.round == 163
        b.gain_trained = Est(delta=d * (1.5 if big else frng.uniform(0.7, 1.9)), se=0.014 if big else frng.uniform(0.02, 0.05), n=max(20, b.test_overlap))
        b.gain_untrained = Est(delta=d * (0.92 if big else frng.uniform(0.7, 1.0)), se=0.0128, n=N_TASKS - b.test_overlap)
        tot = sum(b.mix.values())
        pool_mix = row.pool.mix
        b.mix_pool = dict(pool_mix)
        test_miner = clamp(pool_mix["miner"] / 10000 + frng.gauss(0, 0.01), 0, 1)
        b.mix_test = {"miner": int(N_TASKS * test_miner), "original": int(N_TASKS * (1 - test_miner) * 0.5), "screened": 0}
        b.mix_test["screened"] = N_TASKS - b.mix_test["miner"] - b.mix_test["original"]
        shape = [1, 2, 4, 7, 9, 10, 9, 7, 5, 3]
        tilt = (b.solve_rate_median or 0.5) - 0.5
        b.solve_rate_hist = [max(0, int(tot * (s / 57) * (1 + tilt * (i - 4.5) * 0.35) + frng.randint(0, 3))) for i, s in enumerate(shape)]
        b.solve_rate_hist_pool = [int(10000 * s / 57) for s in shape]
        b.solve_rate_hist_test = [int(N_TASKS * s / 57) + frng.randint(0, 6) for s in shape]
        mu = math.log(b.chars_median)
        n_ans = max(60, b.n_rows)
        edges = [0.0] + [float(x) for x in (1_000, 2_000, 4_000, 8_000, 16_000, 32_000, 64_000, 128_000)] + [1e9]

        def lengths(shift: float) -> list[int]:
            out = []
            for lo, hi in zip(edges[:-1], edges[1:]):
                a = math.log(max(lo, 300)) if lo else math.log(150)
                z0 = (a - (mu + shift)) / 0.9
                z1 = (math.log(hi) - (mu + shift)) / 0.9 if hi < 1e8 else 8
                out.append(int(n_ans * 0.5 * (0.5 * (math.erf(z1 / math.sqrt(2)) - math.erf(z0 / math.sqrt(2))))) * 2)
            return out

        b.chars_hist_reward1 = lengths(-0.15)
        b.chars_hist_reward0 = lengths(0.35)
        b.self_submitted = 0
        b.family_submitted = 3 if b.round in (175, 179) else 0
        b.key_exposure_retest = 0.9 if big else (None if not row.crown_retest else frng.uniform(0.004, 0.014))
        if b.round == 173:
            b.unmapped = 2
        b.train = {"learning_rate": 2e-5, "epochs": 2, "batch_size": 32} if b.version == "v3" else {"learning_rate": 1e-5, "epochs": 1}
        if b.version == "v4":
            b.stages = [{"train": {"learning_rate": 1e-5, "epochs": 1, "kind": "paired"}, "n_groups": b.n_prompts}, {"train": {"learning_rate": 5e-6, "epochs": 2, "kind": "imitation"}, "n_sft": b.n_sft}]
    for r in archive_rounds:
        rr = by_round[r].rollout
        if rr:
            rr.false_pass_by_group = {g: Rate(value=v.value, lo=v.lo, hi=v.hi, n=frng.randint(300, 900)) for g, v in rr.false_pass_by_group.items()}
            rr.roles["winner"].old_guess_rate = 0.026 + frng.uniform(-0.004, 0.012)
            rr.roles["head"].old_guess_rate = 0.02 + frng.uniform(-0.004, 0.006)
            if r == FULL_ROUND:  # its full texts were read: the split shares too (no draw)
                for st in (rr.roles["head"], rr.roles["winner"]):
                    st.answer_guess_rate, st.trial_step_rate = round(st.old_guess_rate * 0.1, 4), round(st.old_guess_rate * 0.9, 4)
                    st.answer_guess_rate_on_pass = round(st.old_guess_rate * 0.05, 4)

    # Round 163's crown was undone by hand before its retest could run (rounds 164 to 167 reached no decision): no
    # retest result, as in the real data. Set after every seeded draw above, so nothing else in the fixture moves.
    by_round[163].crown_status, by_round[163].crown_retest = "no_decision", None
    by_round[164].retest = Retest(crown_round=163, crown_uid=by_round[163].winner_uid or 0, status="no_decision",
                                  excluded_reported=1001, reason="no fresh result for the retest arrived")
    b163 = next(b for b in batches if b.round == 163)
    b163.retest_overlap, b163.key_exposure_retest = None, None

    # -- z eras -----------------------------------------------------------------------------------------------
    eras: list[ZEra] = []
    for era, (a, b, label) in enumerate([(132, 162, "Before round 163"), (168, 182, "From round 168")]):
        zs = [e["z"] for r in raw if a <= r <= b and r != 163 for e in scored[r]]
        mean = sum(zs) / len(zs)
        sd = math.sqrt(sum((z - mean) ** 2 for z in zs) / (len(zs) - 1))
        rr = [by_round[r] for r in range(a, b + 1) if r in by_round]
        eras.append(
            ZEra(
                label=label,
                first_round=a,
                last_round=b,
                bar=bar,
                entries=len(zs),
                mean=mean,
                sd=sd,
                share_above_bar=sum(1 for z in zs if z > bar) / len(zs),
                rounds=len(rr),
                crowns=sum(1 for x in rr if x.crown),
                crowns_expected_from_noise=sum(x.noise_crown_prob or 0 for x in rr),
                paid=sum(1 for x in rr if x.crown_status == "paid"),
            )
        )

    # -- audit, generator, difficulty -------------------------------------------------------------------------
    def wilson(k: int, n: int) -> Rate:
        p = k / n
        z = 1.96
        d = 1 + z * z / n
        c = (p + z * z / (2 * n)) / d
        h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
        return Rate(value=p, lo=max(0.0, c - h), hi=min(1.0, c + h), n=n)

    audit = AuditSummary(
        n=200,
        rounds=audit_rounds,
        by_group={
            "miner": AuditGroup(n=116, broken=22, rate=wilson(22, 116)),
            "original": AuditGroup(n=40, broken=1, rate=wilson(1, 40)),
            "screened": AuditGroup(n=44, broken=3, rate=wilson(3, 44)),
        },
        by_verdict={"OK": 174, "ill_posed": 9, "multiple_answers": 6, "partial_key": 4, "wrong_key": 5, "needs_figure": 2},
        overall=wilson(26, 200),
    )
    gen_epochs = []
    for i in range(26):
        tasks = 700 + frng.randint(0, 500)
        accepted = int(tasks * frng.uniform(0.35, 0.5))
        judged = i >= 6
        gen_epochs.append(
            GeneratorEpoch(
                epoch=f"2026112{i // 6}T{(i % 6) * 4:02d}00Z",
                closed_at=now - (26 - i) * 4 * 3600,
                tasks=tasks,
                accepted=accepted,
                broken=int(accepted * frng.uniform(0.1, 0.25)) if judged else None,
                nulled=int(accepted * 0.05) if judged else None,
                admitted=int(accepted * frng.uniform(0.5, 0.8)) if i >= 10 else None,
                hotkeys=110 + i,
            )
        )
    generator = GeneratorSummary(
        epochs=gen_epochs,
        families=[
            FamilyRow(family="Family A", hotkeys=144, accepted_tasks=2152, pool_questions=1900, payout_share=0.16, round_entries=22),
            FamilyRow(family="Family B", hotkeys=61, accepted_tasks=1480, pool_questions=1210, payout_share=0.09, round_entries=14),
            FamilyRow(family="Family C", hotkeys=22, accepted_tasks=610, pool_questions=480, payout_share=0.05, round_entries=3),
        ],
        pool_miner_questions=3300,
        pool_by_origin={"miner": 3300, "original": 3900, "screened": 2800},
        sidelined_by_category={"duplicate": 210, "trivial": 96, "proof": 41, "truncated": 12, "format_mismatch": 7},
        reserve_size=8444,
        top_family_share_accepted=0.157,
        top_family_share_payout=0.16,
        withdrawn_by_reason={"bad_key": 610, "ill_posed": 420, "multi_answer": 208, "partial_key": 77, "needs_figure": 31, "ambiguous": 9},
    )
    difficulty = DifficultyNow(
        bins=[i / 10 for i in range(10)],
        by_group={"miner": [90, 140, 180, 210, 240, 260, 230, 190, 150, 100], "original": [30, 60, 110, 170, 240, 290, 300, 280, 260, 220], "screened": [50, 90, 130, 160, 190, 210, 200, 180, 150, 120]},
    )
    # -- markers: as the derive step words them; the code markers get the judges' labels further down ---------------
    mrng = random.Random(9)  # its own draws (the reasons in the cleanup details)

    def removed(r: int) -> Marker:
        n = withdrawn_steps[r]
        return Marker(round=r, kind="cleanup", label=f"{n:,} broken questions removed", detail=removed_detail(n, mrng), evidence="fixture: illustrative")

    smuggled = timeline.REVERT_WORDS[0]
    gain163, drift163 = by_round[163].crown.delta * 100, by_round[163].winner_drift
    markers = [
        removed(140),
        Marker(round=146, kind="rule", label="Retest added", detail="Each crown is now retested in the next round, against the defending model.", evidence="fixture: illustrative"),
        removed(150),
        removed(158),
        Marker(round=163, kind="incident", label=timeline._short(f"{smuggled.label} (+{gain163:.0f} points)", timeline.LABEL_MAX + 10), detail=f"{smuggled.detail} Gain {gain163:+.0f} points; behaviour drift {drift163:.2f} against a 0.25 cap.", evidence="rounds/r000163/round.json: winner entry, drift and gain"),
        Marker(round=164, kind="rule", label="Copy limit and drift cap changed", detail="A behaviour-drift cap of 0.25 and a limit on text copied from the pool now apply.", evidence="fixture: illustrative"),
        Marker(round=168, kind="rule", label="Easy check questions added", detail=f"Each round now publishes its easy check questions and each entry{timeline.AP}s result on the easy check questions ({by_round[168].n_anchors} per round).", evidence="rounds/r000168/round.json: anchors present from this round"),
        removed(171),
        Marker(round=176, kind="rule", label="Retest drops trained questions", detail="The retest now leaves out the questions the crowned file trained on.", evidence="fixture: illustrative"),
        *code_markers(by_round),
    ]

    # -- tripwires: the readings behind the four answers and the open problems (affinewatch/tripwires.py ids) ------
    lastb = batches[-1]
    passed = sum(1 for x in rows if x.crown_status == "paid")
    decided = sum(1 for x in rows if x.crown_status in ("paid", "unpaid", "no_decision"))
    last_pool = rows[-1].pool
    tripwires = [
        Tripwire(id="key_exposure", label="Answer keys in the crowned file", value_text=f"{lastb.key_exposure_test * 100:.1f}% of its test", state="ok", why="The latest crowned file holds the answer for about one test question in a hundred, as usual.", threshold_text="", section="integrity", round=lastb.round, value=lastb.key_exposure_test),
        Tripwire(id="drift", label="Behaviour drift", value_text="0.006", state="ok", why="The largest drift in the latest round is close to normal.", threshold_text="", section="integrity", round=LAST, value=0.006),
        Tripwire(id="retest_reuse", label="Training questions reused in the retest", value_text=f"{lastb.test_overlap} of 2,000", state="watch", why="The retest still draws questions the crowned file trained on.", threshold_text="", section="integrity", round=lastb.round, value=float(lastb.test_overlap)),
        Tripwire(id="crown_noise", label="Crowns that pass the retest", value_text=f"{passed} of {decided} passed the retest", state="watch", why="Most crowns gain about 2 points, close to the 1.3 points two runs of the same model differ by, and fail the retest.", threshold_text="", section="crowns", value=passed / decided),
        Tripwire(id="progress", label="Progress on the same questions", value_text="+0.3 points on the same questions", state="watch", why="The pass rate on all questions moves with the pool; on the same questions it is flat.", threshold_text="", section="over-time", round=LAST, value=0.003),
        Tripwire(id="broken_cleanup", label="Broken questions", value_text=f"about {last_pool.broken_share_test.value * 100:.0f}% of the test", state="alarm", why=f"Nothing removed since round 171 while {last_pool.eligible:,} replacements wait.", threshold_text="", section="pool", round=171, value=last_pool.broken_share_test.value),
        Tripwire(id="grader", label="Wrong answers that passed", value_text="3.1% of passes", state="watch", why="Passes whose answer differs from the key; read from the public test answers.", threshold_text="", section="grader", round=181, value=0.031),
        Tripwire(id="operations", label="Rounds and seats", value_text="1 no-decision in 10; 4.6 of 6 seats", state="ok", why="Rounds reach a decision and most seats are used.", threshold_text="", section="over-time", round=LAST, value=4.6),
    ]

    # what became of each crown, a reverted one and two that were merged and then failed the retest, and why pool questions were re-admitted
    fate_of = {"paid": "passed_merged", "unpaid": "failed_retest", "no_decision": "no_decision", "pending": "retest_pending"}
    merged_failed = [x.round for x in rows if x.crown_status == "unpaid"][-3:-1]
    for x in rows:
        if x.crown:
            x.crown_fate = "reverted" if x.round == 163 else "merged_failed_retest" if x.round in merged_failed else fate_of.get(x.crown_status or "pending", "retest_pending")
    if rows[-1].pool:
        rows[-1].pool.readmitted_by_reason = {"high": 4, "withdrawn": 2}

    # training time and size of weight change: round medians, flags against them, a few capped entries
    by_r: dict[int, list[EntryRow]] = {}
    for e in entries:
        by_r.setdefault(e.round, []).append(e)
    for x in rows:
        es = by_r.get(x.round, [])
        tt = [e.train_wall_s for e in es if e.train_wall_s]
        ss = [e.step_size for e in es if e.step_size]
        x.train_time_median = statistics.median(tt) if tt else None
        x.step_size_median = statistics.median(ss) if ss else None
        for e in es:
            e.capped = bool(e.step_size and e.step_size > 12)
            e.step_before_cap = e.step_size * 1.4 if e.capped and e.step_size else e.step_size
            if e.train_wall_s and x.train_time_median and e.train_wall_s > 3 * x.train_time_median:
                e.flags.append("train_time_3x")
            if e.step_size and x.step_size_median and e.step_size > 3 * x.step_size_median:
                e.flags.append("step_size_3x")

    # recipes of crowned files: most with one stage, a few with five; one imitation-only file and one at the learning-rate bound
    for i, b in enumerate(batches):
        five = i % 7 == 3
        lrs = [1.5e-4] if not five else [1.5e-4, 1e-4, 5e-5, 3e-5, 2e-5]
        flags = []
        if i == len(batches) - 2:
            flags.append("sft_only_over_500")
        if i == len(batches) - 1:
            flags.append("lr_at_bound")
            lrs = [1e-2]
        stages = [StageRecipe(kind="imitation" if k == 0 else "reinforcement", sft_rows=120 if k == 0 else 0, prompts=0 if k == 0 else 40, learning_rate=lr, passes=2, updates_per_pass=8) for k, lr in enumerate(lrs)]
        b.recipe = with_updates(Recipe(format="affine-batch-v3", adapter_size=16, alpha=32.0, target_modules=["q_proj", "k_proj", "v_proj", "o_proj"], stages=stages, sft_rows=2630 if "sft_only_over_500" in flags else 120, rl_prompts=40 * (len(lrs) - 1), sft_share=0.5, learning_rates=lrs, bounds={"lora_lr": [1e-6, 1e-2]}, flags=flags))

    # latest round: a drift above the watch line, so the strip, the Over time row and the Entry link are exercised
    rows[-1].top_drift = 0.093
    flagged = [
        FlaggedEntry(round=LAST, queue_pos=3, uid=rows[-1].top_drift_uid or 644, drift=0.093, level="watch", won=False, shard=None, note="fixture"),
        FlaggedEntry(round=163, queue_pos=1, uid=829, drift=1.04, level="over_cap", won=True, shard=None, note="fixture"),
    ]
    drift_tw = next(t for t in tripwires if t.id == "drift")
    drift_tw.state, drift_tw.value_text = "watch", "0.093"
    drift_tw.why = "The largest drift in the latest round is above the watch line of 0.05 but under the cap."

    # -- tripwire series, deltas and what normal looks like ---------------------------------------------------
    # drift moved into watch and the broken questions into alarm this round (news); the other problems are standing
    prev_states = {"broken_cleanup": "watch", "drift": "ok"}
    since = {"retest_reuse": LAST - 6, "crown_noise": LAST - 31, "progress": LAST - 40, "grader": LAST - 9}
    base = {"key_exposure": 0.01, "drift": 0.007, "retest_reuse": 12.0, "crown_noise": 0.3, "progress": 0.003, "broken_cleanup": 0.1, "grader": 0.028, "operations": 4.8}
    standing = {"crown_noise", "progress", "grader"}  # in watch for the whole series
    for t in tripwires:
        t.prev_state = prev_states.get(t.id, t.state)
        t.changed_recently = t.prev_state != t.state
        t.state_since = LAST if t.changed_recently else since.get(t.id, LAST - 20)
        t.threshold_text = ""
        if t.id not in base:
            t.normal_text = ""
            continue
        series = []
        for i, r in enumerate(range(LAST - 19, LAST + 1)):
            v = base[t.id] * (1 + 0.25 * math.sin(i * 0.9 + len(t.id))) + (0.0001 * i)
            if t.id == "drift" and r == LAST:
                v = 0.093
            if t.id == "grader" and r in (LAST - 12, LAST - 11):
                v = None
            st = "watch" if t.id in standing else "ok"
            if t.id == "retest_reuse" and i > 12:
                st = "watch"
            if t.id == "drift" and r == LAST:
                st = "watch"
            if t.id == "broken_cleanup":
                st = "alarm" if r == LAST else "watch" if i > 14 else "ok"
            series.append(TripPoint(round=r, value=v, state=st))
        t.series = series
        last_v = next((p.value for p in reversed(series) if p.value is not None), None)
        prev_v = next((p.value for p in reversed(series[:-1]) if p.value is not None), None)
        if last_v is not None and prev_v is not None:
            t.delta_text = f"{last_v - prev_v:+.3f} on round {LAST - 1}"
        t.normal_text = {"drift": "Typical 0.007 · watch above 0.05 · cap 0.25", "key_exposure": "Typical 1.0% of the test · watch above 2.0% · alarm above 3.0%", "retest_reuse": "Typical 12 of 2,000 · watch above 15", "crown_noise": "Typical 30% · watch below 60% · alarm below 34%", "progress": "Flat on the same questions · watch when all questions run 2 points ahead", "broken_cleanup": "Typical 9 to 11% · watch above 5% · alarm above 15%", "grader": "Typical 2.8% of passes · watch above 2%", "operations": "Watch below 4 seats · alarm after 3 rounds with no decision"}[t.id]
    tripwires[0].series[3].state = "watch"
    tripwires[0].series[4].state = "alarm"

    # -- live round -------------------------------------------------------------------------------------------
    built_at = now - 12 * 60
    live = LiveRound(
        round=LAST + 1,
        phase="RUNNING",
        service_state="running",
        opened_at=now - 41 * 60,
        seats=4,
        seat_cap=6,
        skipped=2,
        uids=[101, 233, 644, 677],
        pending_crown_round=181,
        pending_crown_uid=676,
        queue_seats=3,
        queue_valid_files=14,
        typical_round_s=int(sorted(x.wall_total_s or 0 for x in rows[-10:])[5]),
        fetched_at=now - 6 * 60,
    )

    # -- outside benchmarks: the launch model and every merged crown but the newest (its runs are not complete) ------
    brng = random.Random(4811)  # its own draws, so the rest of the fixture stays as it was
    crowned = [x for x in rows if x.crown and x.crown_fate in ("passed_merged", "merged_failed_retest")]
    merged = crowned[:-1]
    bench_points = []
    score = 0.70
    for x in merged:
        score = clamp(score + brng.gauss(0.003, 0.012), 0.55, 0.85)
        bench_points.append(BenchmarkPoint(round=x.round, uid=x.winner_uid, kind="merged", score=score, se=0.021 + brng.uniform(-0.002, 0.002), n_benchmarks=6, run_at=x.closed_at + 5 * 3600))
    benchmarks = BenchmarkSummary(
        benchmarks=["HMMT Feb 2025", "HMMT Nov 2025", "HMMT Feb 2026", "BRUMO 2025", "CMIMC 2025", "BeyondAIME"],
        launch=BenchmarkPoint(kind="launch", score=0.4811, se=0.025, n_benchmarks=6, run_at=by_round[FIRST].opened_at - 86400),
        models=bench_points,
        updated_at=built_at - 2 * 3600,
    )
    # each benchmark on its own, from draws of its own again; three of the newest crown's six runs are complete
    srng = random.Random(4812)
    newest = crowned[-1]
    newest_point = BenchmarkPoint(round=newest.round, uid=newest.winner_uid, kind="merged",
                                  score=clamp(score + srng.gauss(0.003, 0.012), 0.55, 0.85), se=0.021,
                                  n_benchmarks=3, run_at=newest.closed_at + 5 * 3600)
    benchmarks.series = bench_series(benchmarks, newest_point, srng)

    meta = Meta(
        build_id=f"fixture-{built_at}",
        prev_built_at=built_at - 30 * 60,
        built_at=built_at,
        last_refresh_at=built_at - 3 * 60,
        last_refresh_ok=True,
        window_start=FIRST,
        latest_round=LAST,
        latest_closed_at=by_round[LAST].closed_at,
        archive_rounds=archive_rounds,
        batch_rounds=batch_rounds,
        links={
            "home": "https://affine.io/",
            "pool": "https://affine.io/pool.html",
            "confirmations": "https://affine.io/confirmations.html",
            "round": "https://affine.io/round.html",
            "supply": "https://affine.io/supply.html",
        },
        glossary=dict(GLOSSARY),
        group_labels=dict(GROUP_LABEL),
        chars_bins=[1000, 2000, 4000, 8000, 16000, 32000, 64000, 128000],
        notes=["FIXTURE: round facts come from real files in seed/, the rest is illustrative."],
    )

    # -- shards -----------------------------------------------------------------------------------------------
    # Large shards for 163 (answer keys in the training file), 181 and 182; small ones for the other listed rounds.
    # One batch-only round is left without a shard on purpose: the site must show "no examples stored".
    big = {
        163: dict(n_train_q=420, n_train_rows=1460, n_test_q=451, miner_share=0.1, overlap_share=0.84, big_recite=True),
        181: dict(n_train_q=80, n_train_rows=160, n_test_q=38, miner_share=0.88, overlap_share=0.225),
        182: dict(n_train_q=0, n_train_rows=0, n_test_q=46, miner_share=0.7, overlap_share=0.0),
    }
    missing = next(r for r in batch_rounds if r not in archive_rounds and r > 140)
    shards: dict[int, Shard] = {}
    for r in sorted(set(batch_rounds) | set(archive_rounds)):
        if r == missing:
            continue
        row = by_round[r]
        spec = big.get(r)
        if spec is None:
            in_b, in_a = r in batch_rounds, r in archive_rounds
            spec = dict(n_train_q=30 if in_b else 0, n_train_rows=70 if in_b else 0, n_test_q=22 if in_a else 0, miner_share=clamp(lerp(0.2, 0.88, (r - FIRST) / span), 0.1, 0.9), overlap_share=0.2)
        shards[r] = make_example_shard(r, row.winner_uid, has_retest=bool(row.crown_retest) or r == 163, **spec)

    # -- the judges' results, then what depends on them: the questions to check with their key reach, the code
    # markers' labels, the events and the question cards. Writes the quotes and judged answers into the shards.
    clock = JudgeClock(now=now, built_at=built_at, runs=judge_runs(now))
    judge, reach, cards, held = judge_results(rows, by_round, entries, batches, flagged, shards, archive_rounds,
                                              markers, meta.drift_cap, max(withdrawn_steps), clock)
    consensus = reach.rows
    markers = timeline.label_code_markers(markers, judge.pr_labels)
    markers.sort(key=lambda m: (m.round, timeline.KIND_ORDER[m.kind]))
    events = event_list(rows, entries, batches, flagged, tripwires, markers, judge.files, clock)
    quoted = {q.row for f in judge.files if f.round == 163 for q in f.evidence if q.row is not None}
    rv = round_pages(rows, by_round, entries, flagged, shards, cards, reach, held, quoted, archive_rounds, clock)
    meta.round_views = sorted(rv.indexes)

    core = Core(
        meta=meta,
        tripwires=tripwires,
        markers=markers,
        rounds=rows,
        entries=entries,
        batches=batches,
        z_eras=eras,
        generator=generator,
        audit=audit,
        difficulty_now=difficulty,
        consensus_wrong=consensus,
        question_states={q: cards[q].state for q in sorted(keyreach.judge_qids(judge))},
        live=live,
        events=events,
        flagged_entries=flagged,
        benchmarks=benchmarks,
        judge=judge,
        removals=fixture_removals(rv.now.broken, judge, clock.now),
        file_mix=file_bands_part(file_mix_part(batches, judge.topics, by_round, random.Random(44)), batches,
                                 by_round, random.Random(45), random.Random(46)),
        limits=fixture_limits(rows),
    )

    dist = args.out
    (dist / "data" / "ex").mkdir(parents=True, exist_ok=True)
    (dist / "data" / "core.json").write_text(core.model_dump_json())
    for old in (dist / "data" / "ex").glob("r*.json"):
        old.unlink()
    for r, sh in shards.items():
        (dist / "data" / "ex" / f"r{r:06d}.json").write_text(sh.model_dump_json())
    # First-time passes, through the pipeline's own functions on the fixture's letters (an index keeps no retest model)
    fw = firstpass.history([firstpass.from_index(idx) for _, idx in sorted(rv.indexes.items())], set())
    p_fix = {rf.round: {q.qid: (cards[q.qid].predicted_pass if q.qid in cards else None) or 0.05 for q in rf.never}
             for rf in fw.rounds}  # the card's predicted pass; 0.05 where the fixture has none
    p_rounds = {rf.round: FIRST_PRIOR for rf in fw.rounds}
    luck = firstpass.chances(fw, p_fix, p_rounds)
    for rf in fw.rounds:
        for q in rv.indexes[rf.round].questions:
            q.tried_before, q.passed_before = rf.before.get(q.qid, (0, 0))
            q.p_first = luck.get(rf.round, {}).get(q.qid)
    cards = {q: c.model_copy(update={"tried_all": r.tried, "passed_all": r.passed, "first_pass": r.first})
             if (r := fw.records.get(q)) is not None else c for q, c in cards.items()}
    write_cards(dist, cards)
    rv_dir = dist / "data" / "rv"
    if rv_dir.exists():
        shutil.rmtree(rv_dir)
    rv_dir.mkdir(parents=True)
    for n, idx in sorted(rv.indexes.items()):
        (rv_dir / f"{config.round_id(n)}.json").write_bytes(roundview.dump_index(idx))
    (dist / "data" / "questions_now.json").write_text(rv.now.model_dump_json())
    # gain_rounds.json, through the pipeline's own functions: each index's digest and today's lists of the fixture
    topics_now = rv.now.topics
    lists = roundview.GainLists(disagree={c.qid for c in consensus}, broken=set(rv.now.broken),
                                judged=roundview.judged_keys(judge.suspects),
                                topic={q: topics_now.order[i] for q, i in topics_now.q.items()} if topics_now else {})
    bars = {n: e.bar for e in eras for n in range(e.first_round, e.last_round + 1)}
    gains = roundview.gain_rounds({n: roundview.digest(roundview.dump_index(idx), rv.controls.get(n))
                                   for n, idx in rv.indexes.items()},
                                  lists, entries, bars, clock.built_at, axis=[r.round for r in core.rounds])
    gains = firstpass.with_first(gains, fw, p_fix, p_rounds)
    (dist / "data" / "gain_rounds.json").write_text(gains.model_dump_json())
    (dist / "data" / "habits.json").write_bytes(habits.dump(habits_part(
        rv, untrusted_entries(entries, batches, meta.drift_cap), crown_rounds, clock.built_at)))
    full_dir = dist / "data" / "full"
    if full_dir.exists():
        shutil.rmtree(full_dir)
    for rel, data in sorted(rv.full.items()):
        (full_dir / rel).parent.mkdir(parents=True, exist_ok=True)
        (full_dir / rel).write_bytes(data)
    shutil.copytree(ROOT / "site", dist, dirs_exist_ok=True)
    (dist / "data" / "version.json").write_text(
        json.dumps({"build_id": meta.build_id, "built_at": meta.built_at, "latest_round": meta.latest_round, "last_refresh_at": meta.last_refresh_at})
    )
    print(f"wrote {dist / 'data' / 'core.json'} ({len(rows)} rounds, {len(crown_rounds)} crowns, {len(entries)} entries, "
          f"{len(consensus)} questions to check, {len(judge.suspects)} rulings, {len(cards)} question cards) and copied site/")


if __name__ == "__main__":
    main(sys.argv[1:])
