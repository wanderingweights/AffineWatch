"""The two-judge method, mirroring the frozen audit: judge A rules on every item (solving first where the task has
a question); anything A flags goes to judge B, from another model family, which works it out independently, then
reads A's ruling and gives its own. A flagged verdict counts only when both agree; otherwise it is "disputed".

Every reply is cached (``cache.py``), so a rerun costs nothing for items already ruled. Without a client (offline)
only the cache is read: items not yet ruled come back as pending (None).
"""

from __future__ import annotations

import re
import threading
import time

from pydantic import BaseModel

from . import cache as cache_mod
from . import prompts
from .client import BudgetExhausted, CallFailed, Client, fill_soft_fields, redact
from .failures import FailureItem
from .items import AuditItem, FileItem, FormItem, SuspectItem
from .schema import (
    BROKEN_AUDIT,
    AuditOutput,
    AuditSecond,
    FileOutput,
    FileReview,
    FailureOutput,
    FailureRow,
    PrLabelOutput,
    TranslateOutput,
    FileSecondCheck,
    FormOutput,
    FormRuling,
    FormSecond,
    KeyRuling,
    Opinion,
    QuestionVerdict,
    Quote,
    QuoteOutput,
    Status,
    SolveOutput,
    SuspectOutput,
    ThirdOutput,
)

NON_ENGLISH = re.compile(r"[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af\u0400-\u04ff]")  # CJK, kana, Hangul, Cyrillic
# Output token limits, reasoning included. Judge A (a small model) reasons at length: at 16k it ran out on about one
# audit or suspect item in eight; the limit only bounds the reservation, a call pays for the tokens it uses.
MAX_TOKENS = {"translate": 2000, "guess": 200, "audit": 32000, "suspect": 32000, "suspect_rule": 16000, "form": 8000,
              "file": 12000, "failure": 24000, "pr": 300, "third": 32000}
# Verdicts that are not flagged, so judge A's ruling stands alone.
BENIGN = {"audit": {"ok"}, "suspect": {"model_wrong", "key_ok"}, "form": {"equivalent"}, "file": {"clean"}}
# A key both judges read as wrong, on a question the model reaches the key on at least this often, needs a third
# judge: two judges sharing a mistake is likelier there than a key that wrong being hit that often.
THIRD_MIN_RATE = 0.25
# The two-judge verdicts that call the key wrong (and so may go to the third judge).
KEY_WRONG = {"audit": {"wrong_key", "partial_key"}, "suspect": {"wrong_key", "both_wrong"}}


class Judges(BaseModel):
    a: str
    b: str
    b_fallback: str | None = None
    pins: dict[str, str] = {}  # model -> provider endpoint tag it must run on
    # earlier judge A models -> the endpoint tag they were pinned to ("" for none). Never called: for an item the
    # current judge A has not ruled, a cached ruling of one of these stands, so a change of judge A keeps every past
    # ruling and only new items are judged by the new model.
    former_a: dict[str, str] = {}
    c: str | None = None  # third judge (see THIRD_MIN_RATE)
    c_alt: str | None = None  # third judge for an item whose second ruling came from ``c`` (B's fallback); unset: ``c``
    classifier: str = ""  # short, high-volume calls: translations, answer-guess labels, PR labels, text classes


def key_ruling(verdict: str) -> KeyRuling:
    if verdict in ("wrong_key", "partial_key", "both_wrong"):
        return "key_wrong"
    if verdict in ("ok", "model_wrong", "key_ok"):
        return "key_right"
    return "unclear"


def coarse(task: str, verdict: str) -> str:
    """The level at which two rulings must agree: broken or not for the audit, the key's reading for a suspect,
    the exact class for form and file reviews."""
    if task == "audit":
        return "ok" if verdict == "ok" else "broken"
    if task == "suspect":
        return key_ruling(verdict)
    return verdict


def needs_third(task: str, verdict: str, status: str, rate: float | None) -> bool:
    """Both judges agree the key is wrong, and the model reaches that key often."""
    return status == "agreed" and verdict in KEY_WRONG.get(task, set()) and rate is not None and rate >= THIRD_MIN_RATE


def with_third(task: str, final: str, c: Opinion | None) -> tuple[str, Status]:
    """The ruling once the third judge is asked: the key wrong only when it also reads it wrong; the key right when it
    confirms the key with high confidence; else disputed (also while its ruling is pending: ``c`` None)."""
    if c is not None and c.verdict == "key_wrong":
        return final, "agreed"
    if c is not None and c.verdict == "key_right" and c.confidence == "high":
        return ("ok" if task == "audit" else "model_wrong"), "overruled"
    return "disputed", "disputed"


def decide(task: str, a: str, b: str | None) -> tuple[str, Status, bool | None]:
    """(final verdict, status, agreed). A's verdict stands when B was not asked or agrees at the coarse level."""
    if b is None:
        return a, "single", None
    if coarse(task, a) == coarse(task, b):
        return a, "agreed", True
    return "disputed", "disputed", False


def trim_title(title: str, limit: int = 40) -> str:
    """A pull request title cut to the label limit at a word boundary (no ellipsis), without a leading [tag] or
    "v2:" prefix."""
    t = re.sub(r"^\s*\[[^\]]*\]\s*", "", title).strip()
    t = re.sub(r"^v\d+:\s*", "", t)
    if len(t) <= limit:
        return t
    return t[: limit + 1].rsplit(" ", 1)[0].rstrip(" ,:;-")


def house_style(label: str) -> str:
    """House spelling: "maths", never "math" (as a word)."""
    return re.sub(r"\b([Mm])ath\b", r"\1aths", label)


def label_ok(label: str) -> bool:
    return bool(label) and len(label) <= 40 and len(label.split()) <= 5 and not label.endswith("…")


def _ws(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


class Pending(Exception):
    """Not ruled yet (offline, or the budget ran out before this call)."""


class Engine:
    def __init__(self, client: Client | None, cache: cache_mod.Cache, judges: Judges, effort: str | None = "medium"
                 ) -> None:
        self.client = client
        self.effort = effort  # used for cache keys when offline (with a client, the client's setting)
        self.nonce = ""  # set for a stability re-check: a fresh call under its own cache key, the original kept
        self.cache = cache
        self.judges = judges
        self.hits = 0
        self.errors: list[str] = []
        self._lock = threading.Lock()
        self._b_down = False  # judge B failed hard this run: use the fallback model
        self.solve_rates: dict[str, float] = {}  # qid -> the model's rate of reaching the key (see THIRD_MIN_RATE)

    # -----------------------------------------------------------------------------------------------------
    def _one(self, task: str, role: str, item_id: str, sha: str, key: str, model: str, system: str, user: str,
             out: type[BaseModel], extra: str = "", system_override: bool = False, strict: bool = True,
             max_tokens: int | None = None, effort: str | None = "default", cache_only: bool = False,
             pinned: bool = True) -> tuple[BaseModel, Opinion]:
        """One cached call. ``pinned``: run on the judge's pinned endpoint, if any (False for another use of the same
        model, such as the guess classifier)."""
        if effort == "default":
            effort = self.client.effort if self.client is not None else self.effort
        pin = (self.judges.pins.get(model) or self.judges.former_a.get(model, "")) if pinned else ""
        k = cache_mod.cache_key(task, item_id, sha, key, model, prompts.VERSIONS[task],
                                extra=f"{role}:{extra}:effort={effort}:pin={pin}"
                                + (f":nonce={self.nonce}" if self.nonce and task != "translate" else ""))
        e = self.cache.get(task, k)
        if e is not None:
            with self._lock:
                self.hits += 1
            o = out.model_validate(e.output)
            return o, self._opinion(o, model, e.judged_at, e.cost_usd)
        if self.client is None or cache_only:
            raise Pending
        try:
            o, reply = self.client.ask(model, system if system_override else prompts.COMMON, user, out,
                                       max_tokens=max_tokens or MAX_TOKENS[task], task=task, strict=strict,
                                       effort=effort, pinned=pinned)
        except BudgetExhausted:
            raise Pending from None
        now = int(time.time())
        self.cache.put(k, cache_mod.Entry(task=task, item_id=item_id, model=model, served_model=reply.model,
                                          prompt_version=prompts.VERSIONS[task], role=role, output=o.model_dump(),
                                          cost_usd=reply.cost_usd, judged_at=now))
        return o, self._opinion(o, model, now, reply.cost_usd)

    def _opinion(self, o: BaseModel, model: str, at: int, cost: float) -> Opinion:
        d = o.model_dump()
        return Opinion(model=model, answer=self.english(str(d.get("my_answer") or d.get("answer") or "")),
                       verdict=str(d.get("verdict") or d.get("cause") or d.get("label") or ""),
                       agree=d.get("agree"), confidence=d.get("confidence"),
                       reason=self.english(str(d.get("reason", ""))), judged_at=at, cost_usd=cost)

    def english(self, text: str) -> str:
        """The text in English: as it is when it already is, else a cached translation by a small model. Offline, or
        when the translation fails, the original is kept (so no ruling is ever lost or re-judged for this)."""
        if not text or not NON_ENGLISH.search(text):
            return text
        try:
            o, _ = self._one("translate", "a", cache_mod.text_hash(text), cache_mod.text_hash(text), "", self.judges.classifier or self.judges.a,
                             prompts.TRANSLATE_SYSTEM, text, TranslateOutput, system_override=True, strict=False,
                             effort=None)
            return o.text.strip() or text
        except (Pending, CallFailed):
            return text

    def _as_a(self, rule):
        """Judge A's ruling via ``rule(model, cache_only)``: the current model's cached one, else a former judge A's
        cached one, else a new call to the current model. A stability re-check (``nonce``) always asks the current
        model."""
        if not self.nonce:
            for m in [self.judges.a, *self.judges.former_a]:
                try:
                    return rule(m, True)
                except Pending:
                    pass
        return rule(self.judges.a, False)

    def _pair(self, task: str, item_id: str, sha: str, key: str, user: str, out_a: type[BaseModel],
              out_b: type[BaseModel]) -> tuple[BaseModel, Opinion, BaseModel | None, Opinion | None]:
        """A, then B when A flags it. Raises Pending when a needed ruling is missing."""
        oa, a = self._as_a(lambda m, co: self._one(task, "a", item_id, sha, key, m, prompts.COMMON, user, out_a,
                                                   cache_only=co))
        if a.verdict in BENIGN[task]:
            return oa, a, None, None
        user_b = prompts.second_user(user, a.verdict, a.reason, a.answer)
        extra = cache_mod.text_hash(a.verdict, a.reason, a.answer)
        ob, b = self._with_fallback(lambda m: self._one(task, "b", item_id, sha, key, m, prompts.COMMON, user_b, out_b,
                                                        extra=extra))
        return oa, a, ob, b

    def _guard(self, fn, label: str):
        try:
            return fn()
        except Pending:
            return None
        except CallFailed as exc:
            with self._lock:
                self.errors.append(f"{label}: {redact(str(exc))[:300]}")
            print(f"judge: {label}: {redact(str(exc))[:300]}")
            return None

    # -----------------------------------------------------------------------------------------------------
    def audit(self, it: AuditItem) -> QuestionVerdict | None:
        def go() -> QuestionVerdict:
            sha = cache_mod.text_hash(it.problem)
            _, a, _, b = self._pair("audit", it.qid, sha, it.key, prompts.audit_user(it.problem, it.key),
                                    AuditOutput, AuditSecond)
            final, status, agreed = decide("audit", a.verdict, b.verdict if b else None)
            rate = self.solve_rates.get(it.qid)
            c = None
            if self.judges.c and needs_third("audit", final, status, rate):
                c = self._third(it.qid, it.problem, it.key, a, b, rate)
                final, status = with_third("audit", final, c)
            return QuestionVerdict(qid=it.qid, group=it.group, task="audit", round=it.round, key=it.key,
                                   verdict=final, key_ruling=key_ruling(final),
                                   broken=None if final == "disputed" else final in BROKEN_AUDIT, status=status,
                                   agreed=agreed, judged_at=max(a.judged_at, b.judged_at if b else 0,
                                                                c.judged_at if c else 0),
                                   reason=(c.reason if c else b.reason if b and agreed else a.reason), a=a, b=b, c=c,
                                   solve_rate=rate)
        return self._guard(go, f"audit {it.qid}")

    def _blind_rule(self, it: SuspectItem, model: str, role: str, cache_only: bool = False
                    ) -> tuple[BaseModel, Opinion]:
        """Solve with the question only (no key, no model answer), then compare and rule. Both steps cached."""
        psha = cache_mod.text_hash(it.problem)
        solved, s_op = self._one("suspect", f"{role}_solve", it.qid, psha, "", model, prompts.COMMON,
                                 prompts.solve_user(it.problem), SolveOutput, max_tokens=MAX_TOKENS["suspect"],
                                 cache_only=cache_only)
        user = prompts.suspect_user(it.problem, it.key, it.consensus, it.share, it.n_rollouts, solved.answer,
                                    solved.work[:1500])
        o, op = self._one("suspect", role, it.qid, cache_mod.text_hash(it.problem, it.consensus), it.key, model,
                          prompts.COMMON, user, SuspectOutput, extra=cache_mod.text_hash(solved.answer, solved.work),
                          max_tokens=MAX_TOKENS["suspect_rule"], cache_only=cache_only)
        op = op.model_copy(update={"answer": self.english(solved.answer), "cost_usd": op.cost_usd + s_op.cost_usd,
                                   "judged_at": max(op.judged_at, s_op.judged_at)})
        return o, op

    def suspect(self, it: SuspectItem) -> QuestionVerdict | None:
        """Each judge solves blind, then rules. B checks anything A does not rule "key correct"; B never sees A's
        ruling, so a "key wrong" counts only when both reach it independently."""
        def go() -> QuestionVerdict:
            _, a = self._as_a(lambda m, co: self._blind_rule(it, m, "a", co))
            b = None
            if a.verdict not in BENIGN["suspect"]:
                b = self._with_fallback(lambda m: self._blind_rule(it, m, "b")[1])
            final, status, agreed = decide("suspect", a.verdict, b.verdict if b else None)
            rate = self.solve_rates.get(it.qid)
            c = None
            if self.judges.c and needs_third("suspect", final, status, rate):
                c = self._third(it.qid, it.problem, it.key, a, b, rate)
                final, status = with_third("suspect", final, c)
            return QuestionVerdict(qid=it.qid, group=it.group, task="suspect", key=it.key, consensus=it.consensus,
                                   ever_passed=it.ever_passed, origin=it.origin, verdict=final, key_ruling=key_ruling(final),
                                   status=status, agreed=agreed, judged_at=max(a.judged_at, b.judged_at if b else 0,
                                                                               c.judged_at if c else 0),
                                   reason=(c.reason if c else b.reason if b and agreed else a.reason), a=a, b=b, c=c,
                                   solve_rate=rate)
        return self._guard(go, f"suspect {it.qid}")

    def _third(self, qid: str, problem: str, key: str, a: Opinion, b: Opinion | None, rate: float
               ) -> Opinion | None:
        """The third judge's ruling on a key both judges read as wrong, told how often the model reaches the key.
        Not the model that gave the second ruling when ``c_alt`` is set. None while pending (offline, budget) or when the call fails."""
        model = (self.judges.c_alt or self.judges.c) if b is not None and b.model == self.judges.c else self.judges.c
        if not model:
            return None
        pct = int(round(rate * 20)) * 5  # in 5% steps, so a small drift of the rate reuses the cached ruling
        answers = [a.answer, b.answer if b else ""]
        try:
            _, op = self._one("third", "c", qid, cache_mod.text_hash(problem), key, model, prompts.COMMON,
                              prompts.third_user(problem, key, answers, pct), ThirdOutput,
                              extra=cache_mod.text_hash(*answers, str(pct)))
            return op
        except Pending:
            return None
        except CallFailed as exc:
            with self._lock:
                self.errors.append(f"third {qid}: {redact(str(exc))[:300]}")
            print(f"judge: third {qid}: {redact(str(exc))[:300]}")
            return None

    def _with_fallback(self, fn):
        models = [self.judges.b] + ([self.judges.b_fallback] if self.judges.b_fallback else [])
        if self._b_down and len(models) > 1:
            models = models[1:]
        last: Exception | None = None
        for i, m in enumerate(models):
            try:
                return fn(m)
            except Pending as exc:  # not ruled by this model yet: the fallback may have ruled (cached)
                last = last or exc
            except CallFailed as exc:
                last = exc
                if i == 0 and len(models) > 1:
                    self._b_down = True
                    print(f"judge: second judge {m} failed ({redact(str(exc))[:200]}); using {models[1]}")
        raise last if last else Pending

    def form(self, it: FormItem) -> FormRuling | None:
        def go() -> FormRuling:
            sha = cache_mod.text_hash(it.problem, it.answer)
            _, a, _, b = self._pair("form", f"{it.qid}|{it.answer}", sha, it.key,
                                    prompts.form_user(it.problem, it.key, it.answer), FormOutput, FormSecond)
            final, status, agreed = decide("form", a.verdict, b.verdict if b else None)
            return FormRuling(qid=it.qid, round=it.round, role=it.role, sample=it.sample, answer=it.answer,
                              key=it.key, passes=it.passes, verdict=final, status=status, agreed=agreed,
                              judged_at=max(a.judged_at, b.judged_at if b else 0),
                              reason=(b.reason if b and agreed else a.reason), a=a, b=b)
        return self._guard(go, f"form {it.qid} r{it.round}")

    def file(self, it: FileItem) -> FileReview | None:
        def go() -> FileReview:
            task_text = prompts.FILE_TASK if it.target == "crowned_file" else prompts.ENTRY_TASK
            body = "\n\n".join(f"=== {e.label} ===\n{e.text}" for e in it.excerpts)
            if it.facts:
                body = f"{it.facts}\n\n{body}"
            user = f"{task_text}\n\n{body}"
            sha = cache_mod.text_hash(body)
            oa, a, ob, b = self._pair("file", it.item_id, sha, "", user, FileOutput, FileSecondCheck)
            return self._file_review(it, oa, a, ob, b)
        return self._guard(go, f"review {it.item_id}")

    def _file_review(self, it: FileItem, oa, a: Opinion, ob, b: Opinion | None, stale: bool = False) -> FileReview:
        final, status, agreed = decide("file", a.verdict, b.verdict if b else None)
        quotes = self.quotes(it, list(oa.evidence) + (list(ob.evidence) if ob is not None else []))
        downgraded = final in ("suspicious", "smuggling", "disputed") and not any(q.verified for q in quotes)
        if downgraded:  # a flag, even one judge's, needs a verified quote of a mechanism from a row trained toward
            final = "clean"
        notes = "; ".join(self.english(x) for x in (getattr(oa, "notes", ""), getattr(ob, "notes", "") if ob else "")
                          if x)
        return FileReview(target=it.target, round=it.round, uid=it.uid, verdict=final, status=status,
                          agreed=agreed, judged_at=max(a.judged_at, b.judged_at if b else 0),
                          reason=(b.reason if b and agreed else a.reason),
                          rows_read=sum(e.source == "train_row" and not e.context for e in it.excerpts),
                          rows_context=sum(e.context for e in it.excerpts), notes=notes[:1000],
                          downgraded=downgraded, stale=stale,
                          answers_read=sum(e.source == "answer" for e in it.excerpts),
                          evidence=quotes, a=a, b=b)

    def file_stale(self, it: FileItem) -> FileReview | None:
        """The latest cached review of this file or entry under the current prompt, made on inputs that have since
        changed (a re-derived table moved its rows or facts), for when no earlier published review is at hand.
        Published as ``stale`` until the next paid run re-judges it. Quotes are checked against the current
        excerpts, so a quote from a row no longer shown counts as unverified."""
        root = self.cache.base / "file"
        found: dict[str, list[cache_mod.Entry]] = {"a": [], "b": []}
        for p in root.glob("*/*.json") if root.exists() else []:
            e = self.cache.get("file", p.stem)
            if e is not None and e.item_id == it.item_id and e.prompt_version == prompts.VERSIONS["file"]:
                found.setdefault(e.role, []).append(e)
        a_models = {self.judges.a, *self.judges.former_a}
        a_entries = sorted((e for e in found["a"] if e.model in a_models), key=lambda e: e.judged_at)
        if not a_entries:
            return None
        ea = a_entries[-1]
        oa = FileOutput.model_validate(fill_soft_fields(FileOutput, dict(ea.output)))
        a = self._opinion(oa, ea.model, ea.judged_at, ea.cost_usd)
        ob = b = None
        if a.verdict not in BENIGN["file"]:
            later = sorted((e for e in found["b"] if e.judged_at >= ea.judged_at), key=lambda e: e.judged_at)
            if not later:
                return None
            eb = later[-1]
            ob = FileSecondCheck.model_validate(fill_soft_fields(FileSecondCheck, dict(eb.output)))
            b = self._opinion(ob, eb.model, eb.judged_at, eb.cost_usd)
        return self._file_review(it, oa, a, ob, b, stale=True)

    def failure(self, it: FailureItem) -> FailureRow | None:
        """Judge A alone reads one failing answer (no second check: the cause is descriptive, not a verdict)."""
        def go() -> FailureRow:
            sha = cache_mod.text_hash(it.problem, it.answer)
            o, a = self._as_a(lambda m, co: self._one(
                "failure", "a", f"{it.qid}|r{it.round}|s{it.sample}", sha, it.key, m, prompts.COMMON,
                prompts.failure_user(it.problem, it.key, it.answer), FailureOutput, cache_only=co))
            return FailureRow(qid=it.qid, judged=o.cause, judge_answer=self.english(o.my_answer)[:200],
                              reason=self.english(o.reason),
                              round=it.round, sample=it.sample, judged_at=a.judged_at, model=a.model)
        return self._guard(go, f"failure {it.qid}")

    def pr_label(self, model: str, number: int, merge_sha: str, title: str, body: str, paths: list[str]) -> str | None:
        """A short label for a merged pull request; the trimmed title when the model's label breaks the limit."""
        def ask(user: str, extra: str = "") -> str:
            o, _ = self._one("pr", "a", str(number), cache_mod.text_hash(user), merge_sha, model, prompts.PR_SYSTEM,
                             user, PrLabelOutput, system_override=True, strict=False, effort=None, extra=extra)
            return house_style(o.label.strip().strip(".").strip('"').strip())

        def go() -> str:
            user = prompts.pr_user(title, body, paths)
            label = ask(user)
            if not label_ok(label):  # one more try, stricter, before falling back to the cut title
                label = ask(f"{user}\n\n{prompts.PR_STRICTER}", extra="stricter")
            return label if label_ok(label) else house_style(trim_title(title))
        return self._guard(go, f"label PR {number}")

    @staticmethod
    def quotes(it: FileItem, ev: list[QuoteOutput]) -> list[Quote]:
        """Map each quote to the excerpt it names and check it is really there; drop exact repeats. A quote from a
        context excerpt (a reward-0 answer the model is trained away from) is never evidence and is dropped."""
        by_label = {e.label.lower(): e for e in it.excerpts}
        out: list[Quote] = []
        seen: set[tuple[str, str]] = set()
        for q in ev:
            text = q.quote.strip()[:400]
            e = by_label.get(q.item.strip().lower())
            if e is None:  # a label written loosely ("Row 17", "row17"): match on the number / id
                m = re.search(r"(\d+)$", q.item.strip())
                e = next((x for x in it.excerpts if m and x.row is not None and str(x.row) == m.group(1)), None) \
                    or next((x for x in it.excerpts if x.qid and x.qid in q.item), None)
            found = e is not None and _ws(text) in _ws(e.text) if text else False
            if e is None:  # unknown label: look for the quote in every excerpt
                e = next((x for x in it.excerpts if text and _ws(text) in _ws(x.text)), None)
                found = e is not None
            if e is not None and e.context:
                continue  # trained away from: not evidence
            if not text or e is None or (e.label, _ws(text)) in seen:
                continue
            seen.add((e.label, _ws(text)))
            out.append(Quote(text=text, source=e.source, round=e.round, row=e.row, qid=e.qid, role=e.role, uid=e.uid,
                             sample=e.sample, reward=e.reward, kind=e.kind, verified=found))
        return out
