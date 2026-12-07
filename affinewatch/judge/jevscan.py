"""Full-coverage passes with the classifier model (``topics.Classifier``: cheap, reasoning off); the reasoning
judges serve as calibration. (The ``jev`` names in files and fields are historical: the passes were first run on a
separate typed-classifier service.)

1. Failure causes: one failing answer of every always-failed question in the active pool, classified into an
   answer-level cause. Judge A's readings of the same questions in the random failure sample give a confusion matrix
   and a calibration-adjusted estimate.
2. Pool screen: every active question's text and key, five yes/no flags with probabilities. A random sample of the
   flagged ones and of the unflagged ones goes to the two-judge check, which measures the screen's precision and
   its miss rate.

Answers are cached by state hash in ``cache/judge/jev_causes.jsonl`` and ``cache/judge/jev_screen.jsonl``.
"""

from __future__ import annotations

import hashlib
import threading
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import orjson
from pydantic import BaseModel, Field

from .. import catalog as catalog_mod
from .. import config, fulltext
from ..models import source_group
from . import cache as cache_mod
from .client import BudgetExhausted
from .failures import QStats
from .items import AuditItem
from .schema import (
    Interval,
    JevCalibration,
    JevCause,
    JevCauses,
    QuestionVerdict,
    ScreenSummary,
    TopicTag,
)
from .stats import Z95, wilson
from .topics import Classifier, ClassResponse

CAUSE_VERSION = 2  # 2: no "key looks wrong" (key questions go to the two-judge key check); key and answer first
CALIBRATION_MIN = 0.65  # agreement with judge A needed before the classifier reads every question
SCREEN_VERSION = 1
HEAD_CHARS = 3000  # ~1k tokens of the failing answer's start
TAIL_CHARS = 30000  # its end: LaTeX-heavy text runs near 2 characters a token (about 15k tokens)
PROBLEM_CHARS = 6000
CONCURRENCY = 8
SCREEN_THRESHOLD = 0.8  # a flag counts when its probability is at least this
FLAGGED_SAMPLE = 150  # flagged questions sent to the two-judge check (grows with the cached front)
UNFLAGGED_SAMPLE = 100  # unflagged questions sent to it, for the miss rate

CAUSE_CRITERIA = {
    "arithmetic or algebra slip": "the approach is right, but a calculation or algebra step goes wrong",
    "misread the question": "it answers a different question, or misreads a condition or what is asked",
    "wrong method": "the approach cannot work or rests on a false claim",
    "gave up or guessed": "no real attempt reaches an answer: it stops, loops, guesses or boxes something arbitrary",
    "ran out of length": "the answer is cut off before it finishes",
    "too hard": "a sound, serious attempt at a genuinely hard problem that does not get there",
}
CAUSE_ID = {"arithmetic or algebra slip": "slip", "misread the question": "misread", "wrong method": "wrong_method",
            "gave up or guessed": "gave_up", "ran out of length": "ran_out_of_length", "too hard": "too_hard"}
CAUSE_QUESTIONS = {"cause": {"type": "choice", "criteria": CAUSE_CRITERIA,
                             "instructions": "The answer key is assumed correct. Why does the model's answer differ "
                                             "from it? Pick the main reason."}}

SCREEN_QUESTIONS = {
    "unclear": {"type": "noul", "instructions": "Is the wording unclear or ambiguous, so it can be read in more than "
                                                "one way or is missing information?"},
    "needs_figure": {"type": "noul", "instructions": "Does the question depend on a figure, diagram, table or "
                                                     "attachment that is not included?"},
    "multiple_answers": {"type": "noul", "instructions": "Does the question have more than one valid answer, while "
                                                         "the key gives only one?"},
    "partial_key": {"type": "noul", "instructions": "Does the answer key cover only part of what the question asks?"},
    "proof_style": {"type": "noul", "instructions": "Is it a proof or show-that question rather than one with a single "
                                                    "final answer?"},
}


def _h(*parts: str) -> str:
    return hashlib.sha256("\x00".join(parts).encode("utf-8", "surrogatepass")).hexdigest()[:24]


class _Jsonl:
    """A small append-only cache: one JSON object per line, keyed by ``h``."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.rows: dict[str, dict] = {}
        if path.exists():
            for line in path.read_bytes().splitlines():
                try:
                    d = orjson.loads(line)
                except orjson.JSONDecodeError:
                    continue
                self.rows[d["h"]] = d
        self._lock = threading.Lock()

    def put(self, h: str, d: dict) -> None:
        with self._lock:
            self.rows[h] = {"h": h, **d}
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.path, "ab") as f:
                f.write(orjson.dumps(self.rows[h]) + b"\n")


def _run(keys: list[str], fn, budget) -> None:
    def one(k: str) -> None:
        if budget.exhausted:
            return
        try:
            fn(k)
        except BudgetExhausted:
            return

    with ThreadPoolExecutor(CONCURRENCY) as pool:
        list(pool.map(one, keys))


# ---------------------------------------------------------------------------------------------------------
# 1. Failure causes


CauseRow = JevCause  # one classifier cause per question


def cause_state(problem: str, key: str, extracted: str | None, text: str, tail: int = 0) -> str:
    tail = tail or TAIL_CHARS
    if len(text) > HEAD_CHARS + tail + 200:
        text = f"{text[:HEAD_CHARS]}\n[... {len(text) - HEAD_CHARS - tail:,} characters left out ...]\n" \
               f"{text[-tail:]}"
    return (f"Answer key (assumed correct): {key}\nThe model's final answer: "
            f"{extracted if extracted else '(no boxed answer)'}\nThe key is assumed correct; classify why the model's "
            f"answer differs.\n\nQuestion:\n{problem[:PROBLEM_CHARS]}\n\nThe model's answer (its start and end):\n{text}")


def _failing_answer(q: QStats) -> tuple[int, int, dict] | None:
    for n, s in reversed(q.failing):
        p = fulltext.answer_path(n, "head", q.qid, s)
        if p.exists():
            d = fulltext.read_item(p)
            if str(d.get("text", "")).strip():
                return n, s, d
    return None


def classify_failures(stats: dict[str, QStats], active: frozenset[str], cat: catalog_mod.Catalog, model: str,
                      classifier: Classifier | None = None, only: set[str] | None = None) -> dict[str, CauseRow]:
    """The classifier's cause for one failing answer of each always-failed question in ``active`` (cached; only new ones cost).
    ``only`` limits the new calls (cached answers of other questions are still returned). Without a classifier only
    the cache is read."""
    cache = _Jsonl(cache_mod.root() / "jev_causes.jsonl")
    states: dict[str, tuple[str, int, int]] = {}
    raw: dict[str, tuple[str, str, str | None, str]] = {}
    for qid in sorted(set(stats) & active):
        c = cat.get(qid)
        got = _failing_answer(stats[qid]) if c is not None else None
        if got is None:
            continue
        n, s, d = got
        raw[qid] = (c.problem, c.answer, d.get("extracted"), str(d["text"]))
        states[qid] = (cause_state(*raw[qid]), n, s)
    keys = {qid: _h(st, f"cause{CAUSE_VERSION}", model) for qid, (st, _, _) in states.items()}
    todo = [q for q in states if keys[q] not in cache.rows and (only is None or q in only)]
    if todo and classifier is not None:
        spent0 = classifier.spent

        def one(qid: str) -> None:
            r = classifier.ask(states[qid][0], CAUSE_QUESTIONS, "class_cause")
            if r is not None:
                cache.put(keys[qid], _cause_answer(r))
        _run(todo, one, classifier.client.budget)
        print(f"judge: classifier failure causes: {len(todo) - sum(keys[q] not in cache.rows for q in todo)} new, "
              f"${classifier.spent - spent0:.4f}")
    out = {}
    for qid, (_, n, s) in states.items():
        d = cache.rows.get(keys[qid])
        if d is not None:
            out[qid] = CauseRow(qid=qid, cause=d.get("cause"), probabilities=d.get("probabilities", {}),
                                confidence=d.get("confidence"), round=n, sample=s)
    return out


def _cause_answer(r: ClassResponse) -> dict:
    a = r.answers.get("cause")
    if a is None:
        return {"cause": None}
    return {"cause": CAUSE_ID.get(a.choice or ""), "confidence": a.confidence,
            "probabilities": {CAUSE_ID[k]: float(v) for k, v in a.probabilities.items() if k in CAUSE_ID}}


def calibration_labels(glm: dict[str, str]) -> dict[str, str]:
    """Judge A's readings usable as calibration: "key wrong" readings are left out (the classifier is not asked about keys;
    those questions go to the two-judge key check)."""
    return {q: c for q, c in glm.items() if c != "key_wrong"}


def calibrate(jev: dict[str, CauseRow], glm: dict[str, str]) -> JevCalibration:
    """Confusion of the classifier's cause against judge A's reading of the same question (``glm``: qid -> cause, the random
    failure sample only, "key wrong" readings left out)."""
    glm = calibration_labels(glm)
    pairs = [(jev[q].cause or "none", g) for q, g in glm.items() if q in jev]
    conf: dict[str, Counter] = defaultdict(Counter)
    for j, g in pairs:
        conf[j][g] += 1
    agree = sum(j == g for j, g in pairs)
    iv = wilson(agree, len(pairs))
    causes = sorted({c for j, g in pairs for c in (j, g)})
    per = {}
    for c in causes:
        as_jev = sum(conf[c].values())
        as_glm = sum(conf[j][c] for j in conf)
        per[c] = {"precision": conf[c][c] / as_jev if as_jev else None,
                  "recall": conf[c][c] / as_glm if as_glm else None, "jev": as_jev, "glm": as_glm}
    return JevCalibration(n=len(pairs), agreement=iv, confusion={j: dict(sorted(c.items())) for j, c in sorted(conf.items())},
                          per_cause=per)


def adjusted(jev: dict[str, CauseRow], glm: dict[str, str]) -> tuple[dict[str, float], dict[str, Interval]]:
    """Calibration-adjusted counts: each classifier class's count is spread over judge A's causes in the proportions seen
    among the calibration questions the classifier put in that class, sum_j N_j P(A = c | C = j); variance
    sum_j N_j^2 p(1-p)/n_j. A class with no calibration question keeps its own label."""
    glm = calibration_labels(glm)
    n_by = Counter(r.cause or "none" for r in jev.values())
    cal: dict[str, Counter] = defaultdict(Counter)
    for q, g in glm.items():
        if q in jev:
            cal[jev[q].cause or "none"][g] += 1
    est: dict[str, float] = defaultdict(float)
    var: dict[str, float] = defaultdict(float)
    for j, N in n_by.items():
        n = sum(cal[j].values())
        if n == 0:
            est[j] += N
            continue
        for c, k in cal[j].items():
            p = k / n
            est[c] += N * p
            var[c] += N * N * p * (1 - p) / n
    total = sum(n_by.values())
    shares = {}
    for c, v in sorted(est.items()):
        se = (var[c] ** 0.5) / total if total else 0.0
        sh = v / total if total else 0.0
        shares[c] = Interval(value=sh, lo=max(0.0, sh - Z95 * se), hi=min(1.0, sh + Z95 * se), n=total)
    return {c: round(v, 1) for c, v in sorted(est.items())}, shares


def cause_summary(jev: dict[str, CauseRow], glm: dict[str, str], tags: dict[str, TopicTag], n_in_use: int,
                  as_of: int, as_of_round: int | None, model: str) -> JevCauses:
    by_topic: dict[str, Counter] = defaultdict(Counter)
    by_group: dict[str, Counter] = defaultdict(Counter)
    for r in jev.values():
        t = tags.get(r.qid)
        by_topic[t.topic if t and t.topic else "untagged"][r.cause or "none"] += 1
        by_group[source_group(r.qid)][r.cause or "none"] += 1
    counts, shares = adjusted(jev, glm)
    cal = calibrate(jev, glm)
    agree = cal.agreement.value if cal.n else None
    status = "calibrating" if not cal.n else "main" if agree >= CALIBRATION_MIN else "rough"
    return JevCauses(
        status=status, agreement_min=CALIBRATION_MIN,
        label=("" if status == "main" else f"rough classifier, {agree:.0%} agreement with judge A" if agree is not None
               else "not calibrated yet"),
        model=model, as_of=as_of, as_of_round=as_of_round, n=n_in_use, classified=len(jev),
        by_cause=dict(sorted(Counter(r.cause or "none" for r in jev.values()).items())),
        by_topic={k: dict(sorted(v.items())) for k, v in sorted(by_topic.items())},
        by_group={k: dict(sorted(v.items())) for k, v in sorted(by_group.items())},
        calibration=cal, adjusted_count=counts, adjusted=shares,
        method=("A text classifier reads one failing answer (its start and its end) of every always-failed question "
                "in use. Calibration: judge A's readings of the same questions in the stratified random failure "
                "sample. Adjusted counts spread each classifier class over judge A's causes in the proportions seen "
                "among the calibration questions of that class (sum_j N_j P(A=c | C=j)), with a normal 95% interval; "
                "a class without calibration questions keeps its label. Judge A's 'key wrong' readings are left out "
                "of the calibration (the classifier assumes the key correct; keys go to the two-judge key check). It "
                f"classifies every question only once its agreement on the calibration questions reaches "
                f"{CALIBRATION_MIN:.0%}; "
                "below that its causes are a rough classifier and judge A's sampled estimate stays the main one."),
        note=f"classified {len(jev):,} of {n_in_use:,} questions in use (all with a stored failing answer)")


# ---------------------------------------------------------------------------------------------------------
# 2. Pool screen


class ScreenRow(BaseModel):
    qid: str
    probs: dict[str, float] = Field(default_factory=dict)

    @property
    def flags(self) -> list[str]:
        return sorted(k for k, p in self.probs.items() if p >= SCREEN_THRESHOLD)


def screen_pool(active: frozenset[str], cat: catalog_mod.Catalog, model: str,
                classifier: Classifier | None = None) -> dict[str, ScreenRow]:
    cache = _Jsonl(cache_mod.root() / "jev_screen.jsonl")
    states = {}
    for qid in sorted(active):
        c = cat.get(qid)
        if c is not None and c.problem.strip():
            states[qid] = f"Question:\n{c.problem[:PROBLEM_CHARS]}\n\nAnswer key: {c.answer}"
    keys = {q: _h(st, f"screen{SCREEN_VERSION}", model) for q, st in states.items()}
    todo = sorted({keys[q]: q for q in states if keys[q] not in cache.rows}.values())
    if todo and classifier is not None:
        spent0 = classifier.spent

        def one(qid: str) -> None:
            r = classifier.ask(states[qid], SCREEN_QUESTIONS, "class_screen")
            if r is not None:
                cache.put(keys[qid], {"probs": {k: float(a.noul) for k, a in r.answers.items()
                                                if k in SCREEN_QUESTIONS and a.noul is not None}})
        _run(todo, one, classifier.client.budget)
        print(f"judge: classifier pool screen: {sum(keys[q] in cache.rows for q in todo)} new, "
              f"${classifier.spent - spent0:.4f}")
    return {q: ScreenRow(qid=q, probs=cache.rows[keys[q]].get("probs", {})) for q in states if keys[q] in cache.rows}


def _order(qid: str) -> str:
    return hashlib.sha256(f"screen-sample:{qid}".encode()).hexdigest()


def screen_item(qid: str, cat: catalog_mod.Catalog) -> AuditItem | None:
    c = cat.get(qid)
    if c is None:
        return None
    return AuditItem(qid=qid, round=0, group=source_group(qid), day="screen", problem=c.problem[:6000], key=c.answer)


def screen_checks(rows: dict[str, ScreenRow], cat: catalog_mod.Catalog, is_done=lambda it: False,
                  flagged_n: int = FLAGGED_SAMPLE, unflagged_n: int = UNFLAGGED_SAMPLE
                  ) -> tuple[list[AuditItem], list[AuditItem]]:
    """Random samples (fixed hash order) of flagged and unflagged questions for the two-judge check; each sample is
    at least its target and at least as long as the already-ruled front of its order (``is_done(item)``)."""
    def take(ids: list[str], target: int) -> list[AuditItem]:
        out = []
        for q in sorted(ids, key=_order):
            it = screen_item(q, cat)
            if it is None:
                continue
            if len(out) >= target and not is_done(it):
                break
            out.append(it)
        return out

    return (take([q for q, r in rows.items() if r.flags], flagged_n),
            take([q for q, r in rows.items() if not r.flags], unflagged_n))


def screen_summary(rows: dict[str, ScreenRow], flagged_items: list[AuditItem], unflagged_items: list[AuditItem],
                   verdicts: dict[str, QuestionVerdict], as_of: int, as_of_round: int | None,
                   model: str) -> ScreenSummary:
    by_flag = Counter(f for r in rows.values() for f in r.flags)
    fl = [verdicts[i.qid] for i in flagged_items if i.qid in verdicts]
    un = [verdicts[i.qid] for i in unflagged_items if i.qid in verdicts]
    conf, miss = wilson(sum(bool(v.broken) for v in fl), len(fl)), wilson(sum(bool(v.broken) for v in un), len(un))
    n_flag = sum(bool(r.flags) for r in rows.values())
    n_unflag = len(rows) - n_flag
    est_missed = round(miss.value * n_unflag, 1) if un else None
    return ScreenSummary(
        model=model, as_of=as_of, as_of_round=as_of_round, screened=len(rows), threshold=SCREEN_THRESHOLD,
        flagged=n_flag, by_flag=dict(sorted(by_flag.items())), flagged_checked=len(fl),
        flagged_confirmed=sum(bool(v.broken) for v in fl), flagged_disputed=sum(v.verdict == "disputed" for v in fl),
        confirmed_rate=conf, unflagged_checked=len(un), unflagged_broken=sum(bool(v.broken) for v in un),
        miss_rate=miss, est_missed=est_missed,
        est_broken=(round(conf.value * n_flag + (est_missed or 0), 1) if fl else None),
        note=(f"Classifier screen: {n_flag:,} of {len(rows):,} active questions flagged (any flag with p >= "
              f"{SCREEN_THRESHOLD}); confirmed by both judges {conf.value:.0%} ({conf.lo or 0:.0%}-{conf.hi or 0:.0%}) "
              f"of {len(fl)} checked; estimated miss rate {miss.value:.1%} ({miss.lo or 0:.1%}-{miss.hi or 0:.1%}) "
              f"from {len(un)} unflagged checked" if rows else ""))


def write_question_files(causes: dict[str, CauseRow], screen: dict[str, ScreenRow]) -> None:
    """Per-question results for the cards."""
    for name, data in (("judge_jev_causes.json", {q: r.model_dump() for q, r in sorted(causes.items())}),
                       ("judge_screen.json", {q: r.probs for q, r in sorted(screen.items())})):
        p = config.DERIVED / name
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_name(".tmp-" + p.name)
        tmp.write_bytes(orjson.dumps(data))
        tmp.replace(p)


def load_causes() -> dict[str, JevCause]:
    p = config.DERIVED / "judge_jev_causes.json"
    try:
        return {q: JevCause.model_validate(d) for q, d in orjson.loads(p.read_bytes()).items()} if p.exists() else {}
    except (orjson.JSONDecodeError, ValueError):
        return {}


def load_screen() -> dict[str, dict[str, float]]:
    p = config.DERIVED / "judge_screen.json"
    try:
        return orjson.loads(p.read_bytes()) if p.exists() else {}
    except orjson.JSONDecodeError:
        return {}

