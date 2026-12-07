"""One judging run: draw today's audit questions, judge the backlog first (suspect keys, then the form-differs
sample), then the rolling audit and the crowned files / flagged entries, until done or the daily cap is reached.
Then rebuild the published summary from the cache and write it.

Writes ``derived/judge.json`` (``JudgeSummary``, becomes ``Core.judge``) and ``derived/judge_questions.json``
(question id -> ``QuestionVerdict``, for the question cards). State under ``state/judge/``: ``audit_draws.json``,
``ledger.jsonl`` (one line per paid call), ``runs.jsonl`` (one line per run), ``run.lock``.
"""

from __future__ import annotations

import fcntl
import os
import signal
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import orjson
from pydantic import BaseModel, Field, TypeAdapter, ValidationError

from .. import catalog as catalog_mod
from .. import config, settings, store
from . import cache as cache_mod
from . import client as client_mod
from . import failures as failures_mod
from . import guess as guess_mod
from . import history as history_mod
from . import jevscan
from . import items as items_mod
from . import pr_labels as pr_labels_mod
from . import prompts
from . import topics as topics_mod
from .engine import Engine, Judges, needs_third
from .stats import wilson
from .schema import (
    AuditDay,
    AuditGroupRate,
    FileReview,
    FormEstimate,
    FormRound,
    FormRuling,
    JudgeSummary,
    QuestionVerdict,
    RollingAudit,
    Spend,
    SpendRun,
)

DEFAULT_CAP_USD = 2.0
CONCURRENCY = 4
AUDIT_WINDOW_DAYS = 30
RUNS_KEPT = 30


def judges_from(llm: settings.LlmSettings) -> Judges:
    """The models of each role, from the config's [llm] section: a role left unset uses ``llm.model``. The third
    judge is asked only when A and B agree a key is wrong on a question the model reaches the key on often
    (engine.THIRD_MIN_RATE)."""
    return Judges(a=llm.role("judge_a"), b=llm.role("judge_b"), b_fallback=llm.optional_role("judge_b_fallback"),
                  c=llm.role("judge_c") or None, c_alt=llm.optional_role("judge_c_alt"),
                  classifier=llm.role("classifier"))


def options_from(llm: settings.LlmSettings, **kw) -> "Options":
    """Run options from the config's [llm] section; keyword arguments override."""
    base = dict(judges=judges_from(llm), cap_usd=llm.daily_budget_usd, concurrency=llm.concurrency,
                reasoning_effort=None if llm.reasoning_effort == "none" else llm.reasoning_effort,
                base_url=llm.base_url,
                default_price=client_mod.configured_price(llm.price_prompt_per_mtok, llm.price_completion_per_mtok))
    return Options(**{**base, **kw})


def state_dir() -> Path:
    return config.STATE / "judge"


def summary_path() -> Path:
    return config.DERIVED / "judge.json"


def questions_path() -> Path:
    return config.DERIVED / "judge_questions.json"


# Order of spend: topic tags and PR labels (cheap), then the one-off backlog (suspects, form sample), then the steady
# state (rolling audit, crowned files and flagged entries), then failure causes. "classify": the classifier's failure
# causes and pool screen.
ALL_TASKS = ["topic", "classify", "guess", "pr", "suspect", "form", "audit", "file", "failure"]


class Options(BaseModel):
    cap_usd: float = DEFAULT_CAP_USD
    judges: Judges
    base_url: str = settings.DEFAULT_BASE_URL
    default_price: client_mod.Price | None = None  # for models without a listed price (config llm.price_*_per_mtok)
    concurrency: int = CONCURRENCY
    offline: bool = False  # read the cache only: rebuild the summary without calls
    audit_per_day: int = items_mod.AUDIT_PER_DAY
    form_per_round: int = items_mod.FORM_PER_ROUND
    limit_suspects: int | None = None  # caps for a small test run
    limit_audit: int | None = None
    limit_form: int | None = None
    limit_files: int | None = None
    reasoning_effort: str | None = "medium"
    qids: list[str] | None = None  # judge only these suspect keys (rechecks, tests)
    recheck_per_run: int = history_mod.PER_RUN  # past rulings judged again each run, to measure stability
    limit_topics: int | None = None  # question texts tagged per run (default: every untagged one)
    limit_failures: int | None = failures_mod.NEW_PER_RUN  # new failing answers read per run
    failure_sample: int = failures_mod.SAMPLE_TARGET  # size of the stratified random sample of failure readings
    tasks: list[str] = Field(default_factory=lambda: list(ALL_TASKS))
    screen_flagged: int = jevscan.FLAGGED_SAMPLE  # flagged questions sent to the two-judge check
    screen_unflagged: int = jevscan.UNFLAGGED_SAMPLE  # unflagged ones, for the miss rate
    allow_shrink: bool = False  # publish even with fewer agreed rulings than the published summary
    extra_audit: int = 0  # one-off: questions drawn today beyond audit_per_day (a target: reruns do not add more)


class Report(BaseModel):
    summary: JudgeSummary
    run: SpendRun
    errors: list[str] = Field(default_factory=list)


def _group_rates(vs: list[QuestionVerdict]) -> dict[str, AuditGroupRate]:
    out: dict[str, AuditGroupRate] = {}
    for g in ("miner", "original", "screened"):
        sub = [v for v in vs if v.group == g]
        if sub:
            broken = sum(bool(v.broken) for v in sub)
            out[g] = AuditGroupRate(n=len(sub), broken=broken, disputed=sum(v.verdict == "disputed" for v in sub),
                                    rate=wilson(broken, len(sub)))
    return out


def rolling_audit(draws: items_mod.AuditDraws, verdicts: dict[tuple[str, str], QuestionVerdict],
                  window_days: int = AUDIT_WINDOW_DAYS) -> RollingAudit | None:
    """Pooled over the draws of the latest ``window_days`` days. Broken = both judges agree it is broken."""
    every = sorted(draws.days)
    days = every[-window_days:]
    if not days:
        return None
    all_v: list[QuestionVerdict] = []
    day_rows = []
    pending = 0
    for d in every:
        vs = [verdicts[(d, p.qid)] for p in draws.days[d] if (d, p.qid) in verdicts]
        if d in days:
            pending += len(draws.days[d]) - len(vs)
            all_v += vs
        day_rows.append(AuditDay(date=d, drawn=len(draws.days[d]), n=len(vs), broken=sum(bool(v.broken) for v in vs),
                                 disputed=sum(v.verdict == "disputed" for v in vs), rounds=draws.rounds.get(d, []),
                                 by_group=_group_rates(vs)))
    broken = sum(bool(v.broken) for v in all_v)
    times = [v.judged_at for v in all_v if v.judged_at]
    return RollingAudit(window_days=window_days, n=len(all_v), broken=broken,
                        disputed=sum(v.verdict == "disputed" for v in all_v), pending=pending,
                        rate=wilson(broken, len(all_v)), by_group=_group_rates(all_v),
                        by_verdict=dict(sorted(Counter(v.verdict for v in all_v).items())),
                        rounds=sorted({r for d in days for r in draws.rounds.get(d, [])}),
                        first_at=min(times) if times else None, newest_at=max(times) if times else None,
                        days=day_rows,
                        note=(f"sampled {len(all_v):,} test questions ({len(days)} days of draws, up to "
                              f"{max(len(draws.days[d]) for d in days)} a day, stratified by source); rates are of "
                              f"the sample, with 95% intervals"))


def form_summary(counts: list[items_mod.FormCounts], rulings: dict[tuple[int, str, str], FormRuling]
                 ) -> list[FormRound]:
    out = []
    for c in counts:
        rs = [rulings[(c.round, it.qid, it.answer)] for it in c.picked if (c.round, it.qid, it.answer) in rulings]
        out.append(FormRound(round=c.round, flagged=c.flagged, sampled=len(c.picked), checked=len(rs),
                             same=sum(r.verdict == "equivalent" for r in rs), wrong=sum(r.verdict == "wrong" for r in rs),
                             unresolved=sum(r.verdict in ("unclear", "disputed") for r in rs),
                             passes_checked=sum(r.passes for r in rs),
                             passes_wrong=sum(r.passes for r in rs if r.verdict == "wrong"),
                             pairs=c.pairs, wrong_share=wilson(sum(r.verdict == "wrong" for r in rs), len(rs)),
                             passes_wrong_est=(c.flagged * sum(r.passes for r in rs if r.verdict == "wrong")
                                               / sum(r.passes for r in rs)) if rs else None,
                             note=f"sampled {len(rs)} of {c.pairs} answer pairs, extrapolated"))
    return sorted(out, key=lambda r: r.round)


def form_overall(rows: list[FormRound]) -> FormEstimate | None:
    if not rows:
        return None
    checked = sum(r.checked for r in rows)
    same, wrong = sum(r.same for r in rows), sum(r.wrong for r in rows)
    est = [r.passes_wrong_est for r in rows if r.passes_wrong_est is not None]
    return FormEstimate(rounds=len(rows), flagged=sum(r.flagged for r in rows), pairs=sum(r.pairs for r in rows),
                        checked=checked, same=same, wrong=wrong, unresolved=sum(r.unresolved for r in rows),
                        same_share=wilson(same, checked), wrong_share=wilson(wrong, checked),
                        passes_wrong_est=round(sum(est), 1) if est else None,
                        note=f"sampled {checked:,} of {sum(r.pairs for r in rows):,} answer pairs over {len(rows)} "
                             f"rounds, extrapolated")


def _read_lines(path: Path, model: type[BaseModel]) -> list:
    if not path.exists():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            out.append(model.model_validate_json(line))
        except ValidationError:
            continue
    return out


def _atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".tmp-{os.getpid()}-{path.name}")
    tmp.write_bytes(data)
    os.replace(tmp, path)


class SummaryShrank(RuntimeError):
    """The new summary holds fewer agreed rulings than the published one: refused instead of written."""


def run(opts: Options, **kw) -> Report:
    """One run. ``opts.tasks`` limits which calls are made, never what is published: the summary and the card files
    are always rebuilt from the whole cache, every task, in a second (offline) pass.

    However it ends, one line goes to ``state/judge/runs.jsonl`` and a summary line is printed: an early end (an
    error, Ctrl-C, SIGTERM) records its cause and the spend so far (from the ledger)."""
    started = time.time()
    full = opts.model_copy(update={"offline": True, "tasks": list(ALL_TASKS), "qids": None, "limit_suspects": None,
                                   "limit_audit": None, "limit_form": None, "limit_files": None, "limit_topics": None})
    try:
        if opts.offline:
            return _run(full, started, publish=True, **kw)
        calls = _run(opts, started, publish=False, **kw)
        published = _run(full, started, publish=True, fetch_prices=kw.get("fetch_prices"))
        return Report(summary=published.summary, run=calls.run, errors=calls.errors)
    except BaseException as exc:
        cause = str(exc) if isinstance(exc, SystemExit) and str(exc) else f"{type(exc).__name__}: {exc}"
        spent = sum(x.cost_usd for x in _read_lines(state_dir() / "ledger.jsonl", client_mod.LedgerLine)
                    if x.at >= int(started))
        line = SpendRun(started_at=int(started), seconds=round(time.time() - started, 1), spent_usd=round(spent, 6),
                        ended=f"interrupted: {client_mod.redact(cause)[:300]}")
        if not opts.offline:
            state_dir().mkdir(parents=True, exist_ok=True)
            with open(state_dir() / "runs.jsonl", "a", encoding="utf-8") as f:
                f.write(line.model_dump_json() + "\n")
        print(f"judge: run ended early ({line.ended}); spent ${spent:.4f} this run (ledger); "
              f"results so far are in the cache", file=sys.stderr, flush=True)
        raise


def _run(opts: Options, started: float, *, publish: bool = True, transport: client_mod.Transport | None = None,
         fetch_prices=None) -> Report:
    sd = state_dir()
    sd.mkdir(parents=True, exist_ok=True)
    budget = client_mod.Budget(opts.cap_usd, ledger=sd / "ledger.jsonl")
    client = None
    if not opts.offline:
        if transport is None:
            transport = client_mod.Transport(settings.load().llm.api_key.get_secret_value(), opts.base_url)
        openrouter = bool(getattr(transport, "openrouter", True))
        prices = client_mod.load_prices(cache_mod.root() / "models.json", fetch=fetch_prices) if openrouter else {}
        for model, tag in opts.judges.pins.items():
            p = client_mod.endpoint_price(cache_mod.root(), model, tag, fetch=fetch_prices) if openrouter else None
            prices[model] = p or opts.default_price or client_mod.PRICE_MAX
        client = client_mod.Client(transport, budget, prices, reasoning_effort=opts.reasoning_effort,
                                   pins=opts.judges.pins, default_price=opts.default_price)
    engine = Engine(client, cache_mod.Cache(), opts.judges)
    cls_model = opts.judges.classifier or opts.judges.a
    classifier = topics_mod.Classifier(client, cls_model) if client is not None else None

    cat = catalog_mod.load_catalog()
    draws = items_mod.load_draws()
    today = client_mod.utc_day(started)
    if "audit" in opts.tasks and not opts.offline:
        # today's draw, or a top-up to the daily size; then any one-off extra (new questions only)
        have = len(draws.days.get(today, [])) - draws.extra.get(today, 0)
        new = items_mod.draw_more(draws, today, opts.audit_per_day - have, cat)
        more = items_mod.draw_more(draws, today, opts.extra_audit - draws.extra.get(today, 0), cat, tag="extra")
        if more:
            draws.extra[today] = draws.extra.get(today, 0) + len(more)
        if new or more:
            items_mod.save_draws(draws)
            print(f"judge: drew {len(new)} + {len(more)} extra questions for today's audit "
                  f"({len(draws.days[today])} today) from rounds {', '.join(map(str, draws.rounds.get(today, [])))}")

    tags = topics_mod.load_tags()
    if "topic" in opts.tasks:
        tags, _ = topics_mod.tag_catalog(cat, cls_model, classifier, limit=opts.limit_topics)
        topics_mod.write_tags(tags)
    guesses, guess_n, guess_cal = guess_mod.run(engine) if "guess" in opts.tasks else ({}, 0, None)
    pr = pr_labels_mod.labels(engine, cls_model) if "pr" in opts.tasks else {}

    # the current model's answers: its failures, and how often it reaches each key (for the third judge)
    head_st, head_rounds = (failures_mod.head_stats() if {"failure", "suspect", "audit", "classify"} & set(opts.tasks)
                            else ({}, []))
    fail_stats, fail_rounds = ((failures_mod.failing(head_st), head_rounds) if "failure" in opts.tasks else ({}, []))
    latest_round = next((n for n in reversed(store.rounds()) if store.active(n)), None)
    latest_active = store.active(latest_round) if latest_round is not None else None
    fail_done = failures_mod.cached_rulings(engine.cache, {opts.judges.a, *opts.judges.former_a}, engine.english) if fail_stats else {}
    fail_plan = (failures_mod.plan_sample(fail_stats, tags, set(fail_done), target=opts.failure_sample)
                 if fail_stats else None)
    offline = Engine(None, engine.cache, opts.judges, effort=opts.reasoning_effort)  # reads the cache only

    # The classifier's full-coverage passes (cheap): failure causes of the questions in use, and the screen of the
    # active pool
    jev_causes: dict = {}
    screen_rows: dict = {}
    flag_items: list = []
    unflag_items: list = []
    if "classify" in opts.tasks and latest_active:
        if fail_stats:  # the calibration questions first; every question only if it agrees well enough with judge A
            cal_glm = {q: r.judged for q, r in fail_done.items()
                       if r.judged and fail_plan and q in fail_plan.sample() and q in latest_active}
            jev_causes = jevscan.classify_failures(fail_stats, latest_active, cat, cls_model, classifier,
                                                   only=set(cal_glm))
            cal = jevscan.calibrate(jev_causes, cal_glm)
            if cal.n and cal.agreement.value >= jevscan.CALIBRATION_MIN:
                jev_causes = jevscan.classify_failures(fail_stats, latest_active, cat, cls_model, classifier)
            elif cal.n and not opts.offline:
                print(f"judge: classifier causes agree with judge A on {cal.agreement.value:.0%} of {cal.n} "
                      f"calibration questions (below {jevscan.CALIBRATION_MIN:.0%}): not classifying the rest")
        screen_rows = jevscan.screen_pool(latest_active, cat, cls_model, classifier)
        flag_items, unflag_items = jevscan.screen_checks(screen_rows, cat, lambda it: offline.audit(it) is not None,
                                                         opts.screen_flagged, opts.screen_unflagged)

    def key_check_worth(qids: list[str]) -> list[str]:
        """Failure readings of "key wrong" that get the two-judge check: those in the random sample, and any other
        whose check is already in the cache (free). Judge A reads "key wrong" often, so checking every one would
        cost far more than the estimate needs."""
        sample = fail_plan.sample() if fail_plan else set()
        out = []
        for q in qids:
            if q in sample:
                out.append(q)
                continue
            it = failures_mod.suspect_item(fail_stats[q], cat)
            if it is not None and offline.suspect(it.model_copy(update={"origin": "failure"})) is not None:
                out.append(q)
        return out

    suspects = items_mod.suspect_items(cat) if "suspect" in opts.tasks else []
    if "suspect" in opts.tasks:  # failures judge A read as "key wrong" get the two-judge key check first
        suspects = route_key_checks(suspects, key_check_worth(failures_mod.key_checks_wanted(fail_stats, fail_done,
                                                                                            tags)), fail_stats, cat)
    if opts.qids:
        suspects = [x for x in suspects if x.qid in set(opts.qids)]
    suspects = suspects[:opts.limit_suspects] if opts.limit_suspects is not None else suspects
    form_counts = items_mod.form_rounds(cat, opts.form_per_round) if "form" in opts.tasks else []
    form_items = [it for c in form_counts for it in c.picked]
    if opts.limit_form is not None:
        form_items = form_items[:opts.limit_form]
    audits = items_mod.audit_items(draws, cat) if "audit" in opts.tasks else []  # every day: the history is kept
    if opts.limit_audit is not None:
        audits = audits[:opts.limit_audit]
    files = items_mod.file_items(cat, opts.limit_files) if "file" in opts.tasks else []
    engine.solve_rates = offline.solve_rates = failures_mod.solve_rates(
        head_st, cat, {x.qid for x in suspects + audits + flag_items + unflag_items} | set(fail_stats))
    fail_items = (failures_mod.to_judge(fail_stats, tags, cat, opts.limit_failures, done=set(fail_done),
                                        plan=fail_plan) if fail_stats else [])

    # Backlog first (suspects, form sample), then the steady state (audit, files); four workers in that order.
    jobs = ([("suspect", engine.suspect, x) for x in suspects] + [("form", engine.form, x) for x in form_items]
            + [("audit", engine.audit, x) for x in audits] + [("file", engine.file, x) for x in files]
            + [("screen", engine.audit, x) for x in flag_items + unflag_items]
            + [("failure", engine.failure, x) for x in fail_items])
    with ThreadPoolExecutor(max_workers=max(1, opts.concurrency)) as pool:
        results = list(pool.map(lambda j: (j[0], j[2], j[1](j[2])), jobs))

    sus_v = [r for t, _, r in results if t == "suspect" and r is not None]
    form_r = {(r.round, r.qid, r.answer): r for t, _, r in results if t == "form" and r is not None}
    audit_v = {(x.day, x.qid): r for t, x, r in results if t == "audit" and r is not None}
    file_r = [r for t, _, r in results if t == "file" and r is not None]
    # a file whose inputs changed since its review keeps that review, marked stale, until it is re-judged
    published = {(f.target, f.round, f.uid): f for f in (load_summary() or JudgeSummary()).files}

    def stale_review(it):
        """The review published before (unchanged, marked stale), else the latest cached one rebuilt."""
        prev = published.get((it.target, it.round, it.uid))
        return prev.model_copy(update={"stale": True}) if prev is not None else offline.file_stale(it)

    file_r += [r for t, x, r in ((t, x, stale_review(x)) for t, x, r in results if t == "file" and r is None)
               if r is not None]
    screen_v = {x.qid: r for t, x, r in results if t == "screen" and r is not None}
    fail_r = {**fail_done, **{r.qid: r for t, _, r in results if t == "failure" and r is not None}}
    # Failures read as "key wrong" in this run: their key check now, after the rest of the queue.
    if "suspect" in opts.tasks and not opts.qids:
        queued = {x.qid for x in suspects}
        late = [x for x in route_key_checks([], key_check_worth(failures_mod.key_checks_wanted(fail_stats, fail_r, tags)),
                                            fail_stats, cat)
                if x.qid not in queued]
        if late:
            with ThreadPoolExecutor(max_workers=max(1, opts.concurrency)) as pool:
                results += [("suspect", x, v) for x, v in zip(late, pool.map(engine.suspect, late))]
            sus_v = [r for t, _, r in results if t == "suspect" and r is not None]
    if not opts.offline and opts.recheck_per_run > 0 and not opts.qids:
        rc = history_mod.run_rechecks(engine, today, suspects, sus_v, audits, audit_v, form_items, form_r,
                                      n=opts.recheck_per_run)
        if rc:
            print(f"judge: re-checked {len(rc)} past rulings, {sum(r.agreed for r in rc)} the same")
    rechecks = history_mod.load()
    history_mod.mark(rechecks, sus_v, list(audit_v.values()), list(form_r.values()))
    backlog = Counter(t for t, _, r in results if r is None)

    run_line = SpendRun(started_at=int(started), seconds=round(time.time() - started, 1), spent_usd=round(budget.spent, 6),
                        calls=client.calls if client else 0, cache_hits=engine.hits,
                        failed_calls=client.failed if client else 0, stopped_by_cap=budget.exhausted,
                        by_model={k: round(v, 6) for k, v in budget.by_model.items()})
    if not opts.offline:
        with open(sd / "runs.jsonl", "a", encoding="utf-8") as f:
            f.write(run_line.model_dump_json() + "\n")
    runs = _read_lines(sd / "runs.jsonl", SpendRun)[-RUNS_KEPT:]
    ledger = _read_lines(sd / "ledger.jsonl", client_mod.LedgerLine)

    audit = rolling_audit(draws, audit_v)
    summary = JudgeSummary(
        generated_at=int(time.time()),
        models={k: v for k, v in opts.judges.model_dump(exclude_none=True).items() if isinstance(v, str)},
        prompt_versions=dict(prompts.VERSIONS),
        suspects=sorted(sus_v, key=lambda v: v.qid),
        audit=audit,
        audit_recent=sorted((v for (d, _), v in audit_v.items() if d in set(sorted(draws.days)[-AUDIT_WINDOW_DAYS:])),
                            key=lambda v: (-v.judged_at, v.qid)),
        form_rounds=form_summary(form_counts, form_r),
        form_overall=form_overall(form_summary(form_counts, form_r)),
        form_rulings=sorted((r for r in form_r.values() if r.verdict != "equivalent"),
                            key=lambda r: (-(r.round or 0), r.qid)),
        files=sorted(file_r, key=lambda r: (-r.round, r.target, r.uid or 0)),
        pr_labels=dict(sorted(pr.items())),
        topics=topics_mod.summary(tags, cat) if "topic" in opts.tasks else None,
        failures=(failures_mod.summarise(fail_stats, fail_rounds, tags, fail_r, {v.qid: v for v in sus_v},
                                         plan=fail_plan, active=latest_active, as_of=int(time.time()),
                                         as_of_round=latest_round) if fail_stats else None),
        stability=history_mod.stability(rechecks),
        key_history=(history_mod.append_only(history_mod.key_history(history_rulings(sus_v, audit_v, screen_v), today),
                                             today) if publish else []),
        audit_faults=sorted((v for v in audit_v.values() if v.status == "agreed" and v.broken),
                            key=lambda v: (-v.judged_at, v.qid)),
        third_checks=sorted((v for v in list(sus_v) + list(audit_v.values())
                             if opts.judges.c and needs_third(v.task, v.a.verdict if v.a else "", "agreed" if v.agreed else "",
                                            v.solve_rate)),
                            key=lambda v: (v.task, v.qid)),
        screen=(jevscan.screen_summary(screen_rows, flag_items, unflag_items, screen_v, int(time.time()), latest_round,
                                       cls_model) if screen_rows else None),
        screen_checks=sorted(screen_v.values(), key=lambda v: v.qid),
        guess=guess_mod.summary(guesses, guess_n, guess_cal, cls_model) if guess_cal is not None else None,
        spend=Spend(cap_usd=opts.cap_usd, today_usd=round(budget.today, 6),
                    total_usd=round(sum(x.cost_usd for x in ledger), 6), stopped_by_cap=budget.exhausted,
                    backlog=dict(backlog), runs=runs),
    )
    if summary.failures is not None and jev_causes:
        glm = {q: r.judged for q, r in fail_r.items() if r.judged and fail_plan and q in fail_plan.sample()}
        summary.failures.jev = jevscan.cause_summary(jev_causes, glm, tags, len(set(fail_stats) & (latest_active or set())),
                                                     int(time.time()), latest_round, cls_model)
    if publish:
        write(summary, allow_shrink=opts.allow_shrink)
        if jev_causes or screen_rows:
            jevscan.write_question_files(jev_causes, screen_rows)
        if guesses:
            guess_mod.write(guesses, validated=guess_cal.validated, model=cls_model)
        history_mod.save_history(summary.key_history)
        print(f"judge: published {len(summary.suspects)} suspect rulings, {len(summary.files)} file reviews, "
              f"{len(summary.form_rulings)} form rulings, {len(summary.audit_faults)} audit faults")
        return Report(summary=summary, run=run_line, errors=engine.errors)
    print(f"judge: spent ${budget.spent:.4f} this run (${budget.today:.4f} today, cap ${opts.cap_usd:.2f}); "
          f"{run_line.calls} calls, {engine.hits} cache hits, {run_line.failed_calls} failed"
          + ("; STOPPED at the daily cap" if budget.exhausted else "")
          + (f"; left for later: {dict(backlog)}" if backlog else ""))
    return Report(summary=summary, run=run_line, errors=engine.errors)


def history_rulings(sus_v: list[QuestionVerdict], audit_v: dict, screen_v: dict) -> list[QuestionVerdict]:
    """Every two-judge question ruling: suspect keys, the rolling audit and the screen checks, the same set the page
    counts as confirmed (the key history's precedence rule then lets a suspect ruling win)."""
    return list(sus_v) + list(audit_v.values()) + list(screen_v.values())


def route_key_checks(suspects: list[items_mod.SuspectItem], wanted: list[str],
                     stats: dict[str, failures_mod.QStats], cat) -> list[items_mod.SuspectItem]:
    """Put the questions in ``wanted`` first: a suspect already listed moves to the front; any other becomes a new
    suspect (origin "failure") built from its failed answers."""
    want = set(wanted)
    front = [x for x in suspects if x.qid in want]
    have = {x.qid for x in front}
    for q in wanted:
        if q not in have and q in stats:
            it = failures_mod.suspect_item(stats[q], cat)
            if it is not None:
                front.append(it.model_copy(update={"origin": "failure"}))
    return front + [x for x in suspects if x.qid not in want]


_QV = TypeAdapter(dict[str, QuestionVerdict])


def agreed_rulings(s: JudgeSummary) -> int:
    """What a rebuild of the same cache can never lose: agreed suspect rulings, audit faults, every ruling sent to the
    third judge (which may turn an agreed one into a disputed or overruled one), and every published file review (a
    review whose inputs changed stays published, marked stale)."""
    return (sum(v.status == "agreed" for v in s.suspects) + len(s.audit_faults) + len(s.third_checks)
            + len(s.files))


def write(summary: JudgeSummary, allow_shrink: bool = False) -> None:
    """derived/judge.json, and the per-question rulings for the cards (a suspect ruling wins over an audit one).
    Refuses (raises SummaryShrank) when the summary holds fewer agreed rulings than the one already published, unless
    ``allow_shrink`` (a deliberate prompt-version change, say)."""
    prev = load_summary()
    if prev is not None and not allow_shrink and agreed_rulings(summary) < agreed_rulings(prev):
        raise SummaryShrank(f"new summary has {agreed_rulings(summary)} agreed rulings, the published one "
                            f"{agreed_rulings(prev)}; not written (pass --allow-shrink if this is intended)")
    _atomic(summary_path(), summary.model_dump_json().encode())
    per_q: dict[str, QuestionVerdict] = {}
    for v in sorted(summary.audit_recent, key=lambda v: v.judged_at):
        per_q[v.qid] = v
    for v in summary.suspects:
        per_q[v.qid] = v
    _atomic(questions_path(), orjson.dumps({k: per_q[k].model_dump() for k in sorted(per_q)}))


def load_summary() -> JudgeSummary | None:
    p = summary_path()
    if not p.exists():
        return None
    try:
        return JudgeSummary.model_validate_json(p.read_bytes())
    except ValidationError:
        return None


def load_question_verdicts() -> dict[str, QuestionVerdict]:
    p = questions_path()
    if not p.exists():
        return {}
    try:
        return _QV.validate_json(p.read_bytes())
    except ValidationError:
        return {}


def locked_run(opts: Options, **kw) -> Report | None:
    """``run`` under ``state/judge/run.lock``; None when another judging run holds it."""
    state_dir().mkdir(parents=True, exist_ok=True)
    with open(state_dir() / "run.lock", "a+") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print("judge: another judging run is in progress; nothing to do")
            return None
        prev = signal.getsignal(signal.SIGTERM)

        def on_term(signum, frame):  # noqa: ARG001 - signal handler signature
            raise SystemExit("SIGTERM")

        try:
            signal.signal(signal.SIGTERM, on_term)
        except ValueError:  # not the main thread
            prev = None
        try:
            return run(opts, **kw)
        finally:
            if prev is not None:
                signal.signal(signal.SIGTERM, prev)
