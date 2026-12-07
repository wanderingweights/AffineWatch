"""Why the current model keeps failing some questions.

A question qualifies with at least ``MIN_ATTEMPTS`` answers by the current model in the transcript rounds read and
a pass rate of at most ``MAX_PASS_RATE``. Its cause is decided in this order:

1. mechanical, from the transcript facts: most answers ran out of length, most had no boxed answer, or the answers
   that failed mostly equal the key after normalisation (a grading format mismatch);
2. the question text, from the classifier's tag: it needs a figure, or it is ambiguous (probability >= 0.6);
3. judge A reading one failing answer (its start and its last ~6k tokens): slip, misread, wrong method, gave up,
   the key is wrong, or genuinely too hard.

Questions no step explains are "unexplained" (most often: judge A has not read one yet, budget).
"""

from __future__ import annotations

import hashlib
import math
import re
from collections import Counter, defaultdict

from pydantic import BaseModel, Field

from .. import catalog as catalog_mod
from .. import fulltext, rollouts
from ..models import source_group
from . import cache as cache_mod
from . import prompts
from .items import SuspectItem, allocate
from .schema import (
    FailureGroup,
    FailureInUse,
    FailureOutput,
    FailureRow,
    FailureStratum,
    FailureSummary,
    Interval,
    QuestionVerdict,
    TopicTag,
)
from .stats import Z95

ITEM_RE = re.compile(r"^(?P<qid>.+)\|r(?P<round>\d+)\|s(?P<sample>\d+)$")  # engine.failure's item id
MIN_ATTEMPTS = 4
MAX_PASS_RATE = 0.25
TEXT_P = 0.6  # classifier probability needed for a text cause
ANSWER_HEAD = 2000  # characters of the failing answer's start
ANSWER_TAIL = 18000  # and of its end (~6k tokens)
ROWS_PUBLISHED = 300  # failure rows kept in core.json (explained ones first)
REASON_MAX = 300
ANSWER_MAX = 200
EXAMPLES = 5  # question ids kept per cause
SAMPLE_TARGET = 300  # judged readings the cause shares are extrapolated from (grows with the cached front)
NEW_PER_RUN = 20  # new readings per run


class QStats(BaseModel):
    qid: str
    attempts: int = 0
    passes: int = 0
    capped: int = 0
    no_answer: int = 0
    format_mismatch: int = 0
    failing: list[tuple[int, int]] = Field(default_factory=list)  # (round, sample) of failed answers, oldest first
    answers: dict[str, int] = Field(default_factory=dict)  # boxed answers of the failed answers -> count


class FailureItem(BaseModel):
    qid: str
    round: int
    sample: int
    problem: str
    key: str
    answer: str  # start and end of the failing answer


def collect(rounds: list[int] | None = None) -> tuple[dict[str, QStats], list[int]]:
    """The questions the current model keeps failing (at least MIN_ATTEMPTS answers, at most MAX_PASS_RATE passed)."""
    st, rs = head_stats(rounds)
    return failing(st), rs


def failing(st: dict[str, QStats]) -> dict[str, QStats]:
    return {k: v for k, v in st.items() if v.attempts >= MIN_ATTEMPTS and v.passes / v.attempts <= MAX_PASS_RATE}


def solve_rates(st: dict[str, QStats], cat: catalog_mod.Catalog, qids) -> dict[str, float]:
    """qid -> the current model's rate of reaching the key, for each of ``qids``: its measured pass rate over the
    kept rounds when it answered at least MIN_ATTEMPTS times, else the catalog's prior solve rate when there is one."""
    out: dict[str, float] = {}
    for qid in qids:
        s = st.get(qid)
        if s is not None and s.attempts >= MIN_ATTEMPTS:
            out[qid] = s.passes / s.attempts
        elif cat is not None and (c := cat.get(qid)) is not None and c.prior_p is not None:
            out[qid] = c.prior_p
    return out


def head_stats(rounds: list[int] | None = None) -> tuple[dict[str, QStats], list[int]]:
    """Every question the current model answered in the kept rounds, with its answers' outcomes."""
    rs = rounds if rounds is not None else rollouts.facts_rounds()
    st: dict[str, QStats] = {}
    for n in rs:
        for f in rollouts.read_facts(n):
            if f.role != "head" or f.outcome not in ("P", "F", "C"):
                continue
            q = st.get(f.qid) or st.setdefault(f.qid, QStats(qid=f.qid))
            q.attempts += 1
            if f.outcome == "P":
                q.passes += 1
                continue
            q.capped += bool(f.capped or f.outcome == "C" or f.finish_reason == "length")
            q.no_answer += f.extracted is None
            q.format_mismatch += f.review_flag == "fail_looks_right"
            q.failing.append((n, f.sample))
            if f.extracted:
                a = f.extracted[:ANSWER_MAX]
                q.answers[a] = q.answers.get(a, 0) + 1
    return st, list(rs)


def mechanical(q: QStats) -> str | None:
    if q.capped * 2 >= q.attempts:
        return "ran_out_of_length"
    if q.no_answer * 2 >= q.attempts:
        return "no_answer"
    fails = q.attempts - q.passes
    if fails and q.format_mismatch * 2 >= fails:
        return "format_mismatch"
    return None


def text_cause(tag: TopicTag | None) -> str | None:
    if tag is not None and tag.quality in ("needs_figure", "ambiguous") and (tag.quality_p or 0) >= TEXT_P:
        return tag.quality
    return None


def answer_excerpt(text: str) -> str:
    if len(text) <= ANSWER_HEAD + ANSWER_TAIL + 200:
        return text
    return f"{text[:ANSWER_HEAD]}\n[... {len(text) - ANSWER_HEAD - ANSWER_TAIL:,} characters left out ...]\n" \
           f"{text[-ANSWER_TAIL:]}"


def failure_item(q: QStats, cat: catalog_mod.Catalog) -> FailureItem | None:
    """The newest failing answer whose full text is kept."""
    c = cat.get(q.qid)
    if c is None or not c.problem.strip():
        return None
    for n, sample in reversed(q.failing):
        p = fulltext.answer_path(n, "head", q.qid, sample)
        if p.exists():
            text = str(fulltext.read_item(p).get("text", ""))
            if text.strip():
                return FailureItem(qid=q.qid, round=n, sample=sample, problem=c.problem[:6000], key=c.answer,
                                   answer=answer_excerpt(text))
    return None


def cached_rulings(cache: cache_mod.Cache, models: set[str], english=lambda t: t) -> dict[str, FailureRow]:
    """Judge A's failure readings already in the cache (this prompt version, any of ``models``: the current judge A
    and the former ones), newest per question. ``english`` maps a reason to English (``Engine.english``)."""
    out: dict[str, FailureRow] = {}
    root = cache.base / "failure"
    for p in sorted(root.glob("*/*.json")) if root.exists() else []:
        e = cache.get("failure", p.stem)
        if e is None or e.model not in models or e.prompt_version != prompts.VERSIONS["failure"]:
            continue
        m = ITEM_RE.match(e.item_id)
        try:
            o = FailureOutput.model_validate(e.output)
        except ValueError:
            continue
        if m is None:
            continue
        row = FailureRow(qid=m["qid"], judged=o.cause, judge_answer=english(o.my_answer)[:200], reason=english(o.reason),
                         round=int(m["round"]), sample=int(m["sample"]), judged_at=e.judged_at, model=e.model)
        if m["qid"] not in out or row.judged_at > out[m["qid"]].judged_at:
            out[m["qid"]] = row
    return out


def needs_reading(q: QStats, tags: dict[str, TopicTag]) -> bool:
    """No mechanical or question-text cause: only a judge reading an answer can say why."""
    return not mechanical(q) and not text_cause(tags.get(q.qid))


def has_answer_text(q: QStats) -> bool:
    return any(fulltext.answer_path(n, "head", q.qid, s).exists() for n, s in q.failing)


def stratum(q: QStats, tags: dict[str, TopicTag]) -> tuple[str, str]:
    t = tags.get(q.qid)
    return (t.topic if t and t.topic else "untagged", source_group(q.qid))


def _order(qid: str) -> str:
    """A fixed random order: questions are sampled in the order of this hash."""
    return hashlib.sha256(f"failure-sample:{qid}".encode()).hexdigest()


class SamplePlan(BaseModel):
    """The random sample, per stratum: its population in random order and how much of that order is in the sample.
    A stratum's sample is a prefix of its random order, so it stays a simple random sample however far it grows;
    it is at least the stratum's share of ``target`` and at least as long as the cached readings at its front."""

    target: int
    strata: dict[str, list[str]] = Field(default_factory=dict)  # "topic|group" -> question ids in random order
    take: dict[str, int] = Field(default_factory=dict)  # "topic|group" -> sample size
    no_text: list[str] = Field(default_factory=list)  # needed a reading but no failing answer is stored

    def sample(self) -> set[str]:
        return {q for k, ids in self.strata.items() for q in ids[: self.take[k]]}


def plan_sample(stats: dict[str, QStats], tags: dict[str, TopicTag], cached: set[str] | frozenset[str],
                target: int = SAMPLE_TARGET, text_ok=None) -> SamplePlan:
    text_ok = text_ok or has_answer_text
    groups: dict[str, list[str]] = defaultdict(list)
    no_text = []
    for q in stats.values():
        if not needs_reading(q, tags):
            continue
        if q.qid not in cached and not text_ok(q):
            no_text.append(q.qid)
            continue
        t, g = stratum(q, tags)
        groups[f"{t}|{g}"].append(q.qid)
    plan = SamplePlan(target=target, no_text=sorted(no_text))
    alloc = allocate({k: float(len(v)) for k, v in groups.items()}, min(target, sum(map(len, groups.values()))))
    for k in sorted(groups):
        ids = sorted(groups[k], key=_order)
        front = 0
        while front < len(ids) and ids[front] in cached:
            front += 1
        plan.strata[k] = ids
        plan.take[k] = min(len(ids), max(alloc.get(k, 0), 1, front))
    return plan


def to_judge(stats: dict[str, QStats], tags: dict[str, TopicTag], cat: catalog_mod.Catalog,
             limit: int | None = None, done: set[str] | frozenset[str] = frozenset(),
             plan: SamplePlan | None = None) -> list[FailureItem]:
    """Sample members not read yet, taken across strata in turn (so a partial run stays balanced). Without a plan:
    every question that needs a reading, most attempts first."""
    if plan is None:
        order = [q.qid for q in sorted(stats.values(), key=lambda q: (-q.attempts, q.passes, q.qid))
                 if needs_reading(q, tags)]
    else:
        lanes = [[q for q in ids[: plan.take[k]] if q not in done] for k, ids in sorted(plan.strata.items())]
        order = [lane[i] for i in range(max(map(len, lanes), default=0)) for lane in lanes if i < len(lane)]
    out: list[FailureItem] = []
    if limit is not None and limit <= 0:
        return out
    for qid in order:
        if qid in done:
            continue
        it = failure_item(stats[qid], cat)
        if it is not None:
            out.append(it)
        if limit is not None and len(out) >= limit:
            break
    return out


def key_checks_wanted(stats: dict[str, QStats], judged: dict[str, FailureRow], tags: dict[str, TopicTag]
                      ) -> list[str]:
    """Questions whose deciding cause would be judge A's "key wrong": they go to the two-judge suspect check."""
    return sorted(q for q, r in judged.items() if r.judged == "key_wrong" and q in stats
                  and not mechanical(stats[q]) and not text_cause(tags.get(q)))


def suspect_item(q: QStats, cat: catalog_mod.Catalog) -> SuspectItem | None:
    """A failing question as a suspect key: the model's most common failed answer stands for its consensus."""
    c = cat.get(q.qid)
    if c is None or not c.problem.strip() or not q.answers:
        return None
    ans, k = max(q.answers.items(), key=lambda x: (x[1], x[0]))
    return SuspectItem(qid=q.qid, group=source_group(q.qid), problem=c.problem[:6000], key=c.answer, consensus=ans,
                       share=k / q.attempts, n_rollouts=q.attempts, ever_passed=q.passes > 0)


KEY_CHECK_CAUSE = {"wrong_key": "key_wrong", "both_wrong": "key_wrong", "partial_key": "key_wrong",
                   "model_wrong": "model_wrong", "key_ok": "model_wrong", "ok": "model_wrong",
                   "ill_posed": "ambiguous", "multiple_answers": "ambiguous", "needs_figure": "needs_figure"}


def key_check_cause(v: QuestionVerdict | None) -> tuple[str, str]:
    """(cause, source) of a judged "key wrong" once the two-judge check has ruled; unexplained until then."""
    if v is None or v.status == "disputed" or v.verdict not in KEY_CHECK_CAUSE:
        return "unexplained", "none"
    return KEY_CHECK_CAUSE[v.verdict], "judges"


def extrapolate(rows: list[FailureRow], plan: SamplePlan | None, key=lambda r: "all", domain: set[str] | None = None,
                cause=lambda r: r.cause) -> tuple[dict[str, dict[str, float]], dict[str, dict[str, float]]]:
    """Estimated counts (and variances) of each cause, per ``key`` group of rows, over the questions in ``domain``
    (default: all).

    Questions outside the sample plan (a mechanical or text cause, or no stored answer to read) are counted as they
    are, with ``cause(row)``. The rest are estimated stratum by stratum: N x (share of the cause among the read sample
    members), variance N^2 p(1-p)/n (1 - n/N), where N and n are the stratum's members and read sample members inside
    the domain. That is domain (post-stratified) estimation: a stratum's sample is a simple random sample of the
    stratum, so its members inside the domain are a simple random sample of the stratum's part of the domain. A
    stratum part with no reading yet adds its N to "unexplained"."""
    est: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    var: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    by_q = {r.qid: r for r in rows}
    inside = (lambda q: True) if domain is None else (lambda q: q in domain)
    in_plan = {q for ids in (plan.strata.values() if plan else []) for q in ids}
    for r in rows:
        if r.qid not in in_plan and inside(r.qid):
            est[key(r)][cause(r)] += 1
    for k, ids in (plan.strata.items() if plan else []):
        read = [by_q[q] for q in ids[: plan.take[k]] if inside(q) and q in by_q and by_q[q].judged is not None]
        groups: dict[str, list[str]] = defaultdict(list)
        for q in ids:
            if inside(q):
                groups[key(by_q[q])].append(q)
        n, N_all = len(read), sum(map(len, groups.values()))
        for g, members in groups.items():
            N = len(members)
            if n == 0:
                est[g]["unexplained"] += N
                continue
            for c_name, c in Counter(cause(r) for r in read).items():
                p = c / n
                est[g][c_name] += N * p
                var[g][c_name] += N * N * p * (1 - p) / n * (1 - n / N_all) if N_all > 1 else 0.0
    return {g: dict(v) for g, v in est.items()}, {g: dict(v) for g, v in var.items()}


def _intervals(total: dict[str, float], tvar: dict[str, float], n: int) -> dict[str, Interval]:
    out = {}
    for c, v in sorted(total.items()):
        se = math.sqrt(tvar.get(c, 0.0)) / n if n else 0.0
        share = v / n if n else 0.0
        out[c] = Interval(value=share, lo=max(0.0, share - Z95 * se), hi=min(1.0, share + Z95 * se), n=n)
    return out


def _rounded(d: dict[str, dict[str, float]]) -> dict[str, dict[str, float]]:
    return {g: {c: round(v, 1) for c, v in sorted(x.items())} for g, x in sorted(d.items())}


def in_use(rows: list[FailureRow], plan: SamplePlan | None, judged: dict[str, FailureRow],
           key_checks: dict[str, QuestionVerdict], tags: dict[str, TopicTag], stats: dict[str, QStats],
           active: frozenset[str], as_of: int, as_of_round: int | None) -> FailureInUse:
    """The same estimate over the questions in the current active pool, with the classifier's tags left out of the
    causes: a question the classifier flags keeps its counted or judged cause, or "unexplained"."""
    dom = {r.qid for r in rows if r.qid in active}

    def no_text(r: FailureRow) -> str:
        if r.cause_source == "text":
            mech = mechanical(stats[r.qid])
            j = judged.get(r.qid)
            if mech:
                return mech
            if j is not None and j.judged == "key_wrong":
                return key_check_cause(key_checks.get(r.qid))[0]
            return j.judged if j is not None and j.judged else "unexplained"
        return r.cause

    est, var = extrapolate(rows, plan, domain=dom, cause=no_text)
    n = len(dom)
    strata = [FailureStratum(topic=k.split("|")[0], group=k.split("|")[1],
                             population=sum(q in dom for q in ids),
                             sampled=sum(1 for q in ids[: plan.take[k]] if q in dom and judged.get(q) is not None))
              for k, ids in sorted(plan.strata.items())] if plan else []
    strata = [x for x in strata if x.population]
    pop, read = sum(x.population for x in strata), sum(x.sampled for x in strata)
    flags = Counter(text_cause(tags.get(q)) for q in dom)
    return FailureInUse(
        as_of=as_of, as_of_round=as_of_round, n=n, population=pop, sampled=read,
        estimate=_intervals(est.get("all", {}), var.get("all", {}), n),
        estimate_count={c: round(v, 1) for c, v in sorted(est.get("all", {}).items())},
        by_topic_est=_rounded(extrapolate(rows, plan, key=lambda r: r.topic or "untagged", domain=dom, cause=no_text)[0]),
        by_group_est=_rounded(extrapolate(rows, plan, key=lambda r: r.group or "screened", domain=dom, cause=no_text)[0]),
        strata=strata, text_flags={k: flags.get(k, 0) for k in ("ambiguous", "needs_figure")},
        sample_note=(f"questions in use now: judged causes sampled {read:,} of {pop:,} (post-stratified from the "
                     f"stratified sample), extrapolated; classifier tags not used as causes"))


def summarise(stats: dict[str, QStats], rounds: list[int], tags: dict[str, TopicTag],
              judged: dict[str, FailureRow], key_checks: dict[str, QuestionVerdict] | None = None,
              plan: SamplePlan | None = None, active: frozenset[str] | None = None, as_of: int = 0,
              as_of_round: int | None = None) -> FailureSummary:
    key_checks = key_checks or {}
    sample = plan.sample() if plan else set()
    rows = []
    for q in stats.values():
        tag = tags.get(q.qid)
        mech, text, j = mechanical(q), text_cause(tag), judged.get(q.qid)
        check = key_checks.get(q.qid) if j is not None and j.judged == "key_wrong" else None
        if mech:
            cause, src = mech, "mechanical"
        elif text:
            cause, src = text, "text"
        elif j is not None and j.judged == "key_wrong":  # counted only once both judges agree on the key
            cause, src = key_check_cause(check)
        elif j is not None and j.judged:
            cause, src = j.judged, "judge"
        else:
            cause, src = "unexplained", "none"
        rows.append(FailureRow(
            qid=q.qid, group=source_group(q.qid), topic=tag.topic if tag else None, attempts=q.attempts,
            passes=q.passes, capped=q.capped, no_answer=q.no_answer, format_mismatch=q.format_mismatch, cause=cause,
            cause_source=src, text_quality=tag.quality if tag else None, judged=j.judged if j else None,
            judge_answer=j.judge_answer if j else "", reason=(j.reason[:REASON_MAX] if j else ""),
            round=j.round if j else None, sample=j.sample if j else None, judged_at=j.judged_at if j else 0,
            model=j.model if j else "", key_check=check, in_sample=q.qid in sample))

    def groups(key) -> dict[str, FailureGroup]:
        g: dict[str, Counter] = defaultdict(Counter)
        for r in rows:
            g[key(r)][r.cause] += 1
        return {k: FailureGroup(n=sum(c.values()), by_cause=dict(sorted(c.items()))) for k, c in sorted(g.items())}

    est, var = extrapolate(rows, plan)
    total, tvar = est.get("all", {}), var.get("all", {})
    n_all = len(rows)
    estimate = _intervals(total, tvar, n_all)
    use = in_use(rows, plan, judged, key_checks, tags, stats, active, as_of, as_of_round) if active else None
    by_topic_est, _ = extrapolate(rows, plan, key=lambda r: r.topic or "untagged")
    by_group_est, _ = extrapolate(rows, plan, key=lambda r: r.group or "screened")
    pop = sum(len(v) for v in plan.strata.values()) if plan else 0
    strata = [FailureStratum(topic=k.split("|")[0], group=k.split("|")[1], population=len(ids),
                             sampled=sum(1 for q in ids[: plan.take[k]] if judged.get(q) is not None))
              for k, ids in sorted(plan.strata.items())] if plan else []
    read = sum(x.sampled for x in strata)
    rows.sort(key=lambda r: (not r.in_sample, r.cause == "unexplained", -r.judged_at, -r.attempts, r.qid))
    examples: dict[str, list[str]] = defaultdict(list)
    for r in rows:
        if len(examples[r.cause]) < EXAMPLES:
            examples[r.cause].append(r.qid)
    return FailureSummary(min_attempts=MIN_ATTEMPTS, max_pass_rate=MAX_PASS_RATE, rounds=rounds, n=len(rows),
                          never_passed=sum(r.passes == 0 for r in rows),
                          judged=sum(r.judged is not None for r in rows),
                          to_judge=sum(r.cause_source in ("judge", "judges", "none") for r in rows),
                          examples=dict(sorted(examples.items())),
                          by_cause=dict(sorted(Counter(r.cause for r in rows).items())),
                          by_topic=groups(lambda r: r.topic or "untagged"),
                          by_group=groups(lambda r: r.group or "screened"),
                          questions=rows[:ROWS_PUBLISHED],
                          sample_note=(f"judged causes: sampled {read:,} of {pop:,}, extrapolated (stratified by topic and "
                                       f"source; mechanical and question-text causes counted on all {n_all:,})"
                                       if plan else ""),
                          population=pop, sample_target=plan.target if plan else 0, sampled=read,
                          no_answer_text=len(plan.no_text) if plan else 0, strata=strata,
                          estimate=estimate, estimate_count={c: round(v, 1) for c, v in sorted(total.items())},
                          by_topic_est={g: {c: round(v, 1) for c, v in sorted(d.items())} for g, d in sorted(by_topic_est.items())},
                          by_group_est={g: {c: round(v, 1) for c, v in sorted(d.items())} for g, d in sorted(by_group_est.items())},
                          in_use=use)
