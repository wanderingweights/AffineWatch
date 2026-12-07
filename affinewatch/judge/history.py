"""Judge stability and the wrong-key history.

Stability: each run judges about ``PER_RUN`` past rulings again (suspect keys, rolling audit, form checks), with the
same pinned models and prompt and a fresh call (the engine's ``nonce`` gives the re-check its own cache key, so the
original stays cached and stands). Each re-check is one line in ``state/judge/rechecks.jsonl``, kept for good.

Key history: per UTC day, how many confirmed wrong keys and unclear questions had been found by then, and how many of
them were still in the active pool.
"""

from __future__ import annotations

import datetime as dt
import math
import random
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import orjson
from pydantic import BaseModel, ValidationError

from .. import config, store
from .engine import Engine, coarse
from .items import AuditItem, FormItem, SuspectItem
from .schema import (
    FormRuling,
    KeyHistoryDay,
    QuestionVerdict,
    RecheckNote,
    Stability,
    StabilityDay,
    StabilityOverall,
)
from .stats import wilson

PER_RUN = 10
FRESH_DAYS = 30  # a ruling is not re-checked again within this many days
UNCLEAR = frozenset({"ill_posed", "multiple_answers", "needs_figure"})
WRONG_KEY = frozenset({"wrong_key", "both_wrong", "partial_key"})


class Recheck(BaseModel):
    task: str  # suspect / audit / form
    key: str  # question id (form: "qid|answer")
    date: str
    at: int
    original: str
    original_status: str
    recheck: str
    recheck_status: str
    agreed: bool
    model_a: str = ""
    model_b: str = ""


def path() -> Path:
    return config.STATE / "judge" / "rechecks.jsonl"


def load() -> list[Recheck]:
    p = path()
    if not p.exists():
        return []
    out = []
    for line in p.read_text(encoding="utf-8").splitlines():
        try:
            out.append(Recheck.model_validate_json(line))
        except ValidationError:
            continue
    return out


def append(rows: list[Recheck]) -> None:
    if not rows:
        return
    path().parent.mkdir(parents=True, exist_ok=True)
    with open(path(), "a", encoding="utf-8") as f:
        for r in rows:
            f.write(r.model_dump_json() + "\n")


def _days_between(a: str, b: str) -> int:
    return abs((dt.date.fromisoformat(a) - dt.date.fromisoformat(b)).days)


def pick(day: str, done: list[Recheck], candidates: dict[str, list[str]], n: int = PER_RUN) -> dict[str, list[str]]:
    """About ``n`` keys spread evenly across tasks (seeded by the day), none re-checked within FRESH_DAYS."""
    recent = {(r.task, r.key) for r in done if _days_between(r.date, day) < FRESH_DAYS}
    pools = {t: sorted(k for k in keys if (t, k) not in recent) for t, keys in candidates.items()}
    pools = {t: v for t, v in pools.items() if v}
    rng = random.Random(f"recheck:{day}")
    out: dict[str, list[str]] = {t: [] for t in pools}
    per = math.ceil(n / len(pools)) if pools else 0
    for t in sorted(pools):
        out[t] = rng.sample(pools[t], min(per, len(pools[t])))
    while sum(map(len, out.values())) > n:  # trim the largest back to n
        t = max(out, key=lambda t: len(out[t]))
        out[t].pop()
    return out


def run_rechecks(engine: Engine, day: str, suspects: list[SuspectItem], sus_v: list[QuestionVerdict],
                 audits: list[AuditItem], audit_v: dict[tuple[str, str], QuestionVerdict],
                 forms: list[FormItem], form_r: dict[tuple[int, str, str], FormRuling], n: int = PER_RUN
                 ) -> list[Recheck]:
    """Re-judge a sample of past rulings with a fresh call; record whether the reading is the same. Only rulings
    made by the current judge A are candidates, so a re-check measures one model's stability."""
    done = load()
    if any(r.date == day for r in done):
        return []  # once a day

    def current(v) -> bool:
        return v.a is not None and v.a.model == engine.judges.a

    sus_by = {v.qid: v for v in sus_v if current(v)}
    sus_items = {x.qid: x for x in suspects if x.qid in sus_by}
    aud = {x.qid: (x, audit_v[(x.day, x.qid)]) for x in audits
           if (x.day, x.qid) in audit_v and current(audit_v[(x.day, x.qid)])}
    frm = {f"{x.qid}|{x.answer}": (x, form_r[(x.round, x.qid, x.answer)]) for x in forms
           if (x.round, x.qid, x.answer) in form_r and current(form_r[(x.round, x.qid, x.answer)])}
    chosen = pick(day, done, {"suspect": list(sus_items), "audit": list(aud), "form": list(frm)}, n)
    prev_nonce, engine.nonce = engine.nonce, f"recheck:{day}"
    out = []
    try:
        for task, keys in chosen.items():
            for k in keys:
                if task == "suspect":
                    orig, new = sus_by[k], engine.suspect(sus_items[k])
                elif task == "audit":
                    orig, new = aud[k][1], engine.audit(aud[k][0])
                else:
                    orig, new = frm[k][1], engine.form(frm[k][0])
                if new is None:  # budget or a failed call: try again another day
                    continue
                out.append(Recheck(task=task, key=k, date=day, at=new.judged_at or 0, original=orig.verdict,
                                   original_status=orig.status, recheck=new.verdict, recheck_status=new.status,
                                   agreed=same_reading(task, orig.verdict, new.verdict),
                                   model_a=engine.judges.a, model_b=engine.judges.b))
    finally:
        engine.nonce = prev_nonce
    append(out)
    return out


def same_reading(task: str, a: str, b: str) -> bool:
    """Same at the level the two judges must agree on ("disputed" only matches "disputed")."""
    if "disputed" in (a, b):
        return a == b
    return coarse(task, a) == coarse(task, b)


def stability(rows: list[Recheck]) -> Stability | None:
    if not rows:
        return None
    by_day: dict[str, list[Recheck]] = defaultdict(list)
    for r in rows:
        by_day[r.date].append(r)
    days = []
    for d in sorted(by_day):
        rs = by_day[d]
        changed: dict[str, int] = defaultdict(int)
        for r in rs:
            if not r.agreed:
                changed[r.task] += 1
        days.append(StabilityDay(date=d, rechecked=len(rs), agreed=sum(r.agreed for r in rs),
                                 changed_by_task=dict(sorted(changed.items()))))
    iv = wilson(sum(r.agreed for r in rows), len(rows))
    return Stability(days=days, overall=StabilityOverall(n=len(rows), agree_rate=iv.value, lo=iv.lo, hi=iv.hi))


def latest_notes(rows: list[Recheck]) -> dict[tuple[str, str], tuple[bool, RecheckNote]]:
    """(task, key) -> (ever changed, the latest re-check)."""
    out: dict[tuple[str, str], tuple[bool, RecheckNote]] = {}
    for r in sorted(rows, key=lambda r: (r.date, r.at)):
        k = (r.task, r.key)
        changed = (out[k][0] if k in out else False) or not r.agreed
        out[k] = (changed, RecheckNote(date=r.date, verdict=r.recheck, status=r.recheck_status, agreed=r.agreed))
    return out


def mark(rows: list[Recheck], suspects: list[QuestionVerdict], audit: list[QuestionVerdict],
         forms: list[FormRuling]) -> None:
    """Mark rulings whose re-check came out differently (in place). The ruling itself is never changed."""
    notes = latest_notes(rows)
    for task, vs in (("suspect", suspects), ("audit", audit)):
        for v in vs:
            if (task, v.qid) in notes:
                v.unstable, v.recheck = notes[(task, v.qid)]
    for f in forms:
        k = ("form", f"{f.qid}|{f.answer}")
        if k in notes:
            f.unstable, f.recheck = notes[k]


# ---------------------------------------------------------------------------------------------------------


def _day_of(t: int) -> str:
    return dt.datetime.fromtimestamp(t, dt.timezone.utc).strftime("%Y-%m-%d")


def key_history(rulings: list[QuestionVerdict], today: str, pool_at=None) -> list[KeyHistoryDay]:
    """Cumulative per-day counts of confirmed wrong keys and unclear questions (suspect and audit rulings, both
    judges agreeing), and how many of each were in the active pool at the last round closed by the end of that day.
    ``pool_at(date) -> (round, active ids)``; default: from the cached rounds."""
    wrong_from: dict[str, str] = {}  # qid -> first day a wrong key was confirmed
    unclear_from: dict[str, str] = {}  # qid -> first day it was ruled unclear
    # One precedence rule, as on the page: for a question with a suspect-key ruling, that ruling decides; the audit
    # rulings count only for questions without one.
    with_suspect = {v.qid for v in rulings if v.task == "suspect"}
    for v in rulings:
        if v.task != "suspect" and v.qid in with_suspect:
            continue
        if v.status != "agreed" or not v.judged_at:
            continue
        day = _day_of(v.judged_at)
        target = wrong_from if v.verdict in WRONG_KEY else unclear_from if v.verdict in UNCLEAR else None
        if target is not None and (v.qid not in target or day < target[v.qid]):
            target[v.qid] = day
    if not wrong_from and not unclear_from:
        return []
    pool_at = pool_at or _pool_at
    out = []
    d = dt.date.fromisoformat(min(list(wrong_from.values()) + list(unclear_from.values())))
    end = dt.date.fromisoformat(today)
    while d <= end:
        day = d.isoformat()
        rnd, active = pool_at(day)
        row = KeyHistoryDay(date=day, round=rnd)
        for q in set(wrong_from) | set(unclear_from):
            if q in wrong_from and wrong_from[q] <= day:  # a confirmed wrong key wins from the day it is found
                kind = "wrong"
            elif q in unclear_from and unclear_from[q] <= day:
                kind = "unclear"
            else:
                continue
            inside = active is not None and q in active
            if kind == "wrong":
                row.wrong_keys_found += 1
                row.wrong_keys_in_use += inside
                row.wrong_keys_removed += not inside
            else:
                row.unclear_found += 1
                row.unclear_in_use += inside
                row.unclear_removed += not inside
        out.append(row)
        d += dt.timedelta(days=1)
    return out


@lru_cache(maxsize=1)
def _closings() -> tuple[tuple[int, int], ...]:
    """(closed_at, round) of every cached round with an active pool, in round order."""
    return tuple((int(store.round(n).get("closed_at") or 0), n) for n in store.rounds() if store.active_sha(n))


def _pool_at(day: str) -> tuple[int | None, frozenset[str] | None]:
    end = int(dt.datetime.fromisoformat(day).replace(tzinfo=dt.timezone.utc).timestamp()) + 86400
    best = None
    for closed, n in _closings():
        if closed < end:
            best = n
    return (best, store.active(best)) if best is not None else (None, None)


def history_path() -> Path:
    return config.STATE / "judge" / "key_history.json"


def load_history() -> list[KeyHistoryDay]:
    p = history_path()
    if not p.exists():
        return []
    try:
        return [KeyHistoryDay.model_validate(x) for x in orjson.loads(p.read_bytes())]
    except (orjson.JSONDecodeError, ValidationError):
        return []


def save_history(rows: list[KeyHistoryDay]) -> None:
    p = history_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(".tmp-" + p.name)
    tmp.write_bytes(orjson.dumps([r.model_dump() for r in rows]))
    tmp.replace(p)


def append_only(computed: list[KeyHistoryDay], today: str) -> list[KeyHistoryDay]:
    """Days before today keep the row first written for them; today's row is the new one, but its cumulative found
    counts never fall below what was already recorded for today."""
    stored = {r.date: r for r in load_history()}
    new = {r.date: r for r in computed}
    out = []
    for d in sorted(set(stored) | set(new)):
        if d < today and d in stored:
            out.append(stored[d])
        elif d in new:
            r = new[d]
            if d in stored:
                old = stored[d]
                r = r.model_copy(update={"wrong_keys_found": max(r.wrong_keys_found, old.wrong_keys_found),
                                         "unclear_found": max(r.unclear_found, old.unclear_found)})
            out.append(r)
        else:
            out.append(stored[d])
    return out
