"""Topic, difficulty and text-quality tags for every catalog question, from the configured classifier model
(``Judges.classifier``, reasoning off), and the per-round topic mix of pool, test and crowned files.

One request per question: the state is the question text, the three questions are choices (``Classifier``). Tags
are cached by text hash and model in ``cache/judge/topics.jsonl`` (one line per text), so only new questions are
tagged. Spend goes through the same daily budget and ledger as the judges.

``Classifier`` also serves the other high-volume passes (``jevscan``): any set of "choice" questions (pick one label
from a list) and "noul" questions (probability of yes), asked in one call with a JSON schema built for that set.
"""

from __future__ import annotations

import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Literal

import orjson
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError, create_model

from .. import catalog as catalog_mod
from .. import config, metrics_round, store
from . import cache as cache_mod
from .client import BudgetExhausted, CallFailed, Client, redact
from .stats import wilson
from .schema import TOPICS, TopicPass, TopicRound, TopicSummary, TopicTag

CLASS_VERSION = 1  # bump when the questions below or the prompt change (part of the cache key)
STATE_MAX_CHARS = 20_000
CONCURRENCY = 8
MAX_TOKENS = 400
SYSTEM = ("You classify texts for a maths question pool. Read the text, answer every question, and reply with only "
          "a JSON object.")

# Plain labels are what the classifier sees and answers with; they map back to the topic ids of schema.TOPICS.
TOPIC_CRITERIA = {
    "algebra": "equations, inequalities, polynomials, functions, sequences and series, algebraic manipulation",
    "number theory": "divisibility, primes, modular arithmetic, digits, integer solutions, gcd and lcm",
    "geometry": "plane or solid geometry, triangles, circles, coordinates, areas, volumes, trigonometry of figures",
    "combinatorics": "counting, arrangements, graphs, games, pigeonhole, combinatorial constructions",
    "probability and statistics": "probability, expected value, random processes, statistics, distributions",
    "calculus and analysis": "limits, derivatives, integrals, differential equations, real or complex analysis, "
                             "convergence of series",
    "linear algebra": "matrices, determinants, vector spaces, eigenvalues, linear maps, groups, rings and fields",
    "logic and other": "logic puzzles, word problems that are mostly reasoning, physics or other non-maths subjects, "
                       "anything that fits none of the others",
}
TOPIC_ID = dict(zip(TOPIC_CRITERIA, TOPICS))
DIFFICULTY_CRITERIA = {"school": "routine high-school exercise",
                       "competition": "typical maths competition problem (AMC or AIME level)",
                       "olympiad": "olympiad-level problem needing a clever idea",
                       "advanced": "university or research-level mathematics"}
QUALITY_CRITERIA = {"fine": "self-contained and clearly stated, with one intended answer",
                    "needs figure": "refers to a figure, diagram, table or attachment that is not included",
                    "ambiguous": "unclear, missing information, or open to several readings or answers"}
QUALITY_ID = {"fine": "fine", "needs figure": "needs_figure", "ambiguous": "ambiguous"}
QUESTIONS = {
    "topic": {"type": "choice", "instructions": "Which area of maths is this problem mainly about?",
              "criteria": TOPIC_CRITERIA},
    "difficulty": {"type": "choice", "instructions": "How hard is this problem for a strong student?",
                   "criteria": DIFFICULTY_CRITERIA},
    "quality": {"type": "choice", "instructions": "Can this problem be answered from its text alone, exactly as "
                                                  "written?", "criteria": QUALITY_CRITERIA},
}
ID_MAPS = {"topic": TOPIC_ID, "difficulty": {k: k for k in DIFFICULTY_CRITERIA}, "quality": QUALITY_ID}


class ClassQuestion(BaseModel):
    """One question to the classifier: pick one of ``criteria`` ("choice"), or give the probability of yes ("noul")."""
    model_config = ConfigDict(extra="forbid")
    type: Literal["choice", "noul"]
    instructions: str
    criteria: dict[str, str] = Field(default_factory=dict)  # label -> what it means (choice only)


class ClassAnswer(BaseModel):
    choice: str | None = None
    noul: float | None = None  # yes/no ("noul") questions: the probability of yes
    probabilities: dict[str, float] = Field(default_factory=dict)
    confidence: float | None = None


class ClassResponse(BaseModel):
    model: str = ""
    answers: dict[str, ClassAnswer]


def to_tag(r: ClassResponse) -> TopicTag:
    """Map the classifier's plain labels back to ids; keep every probability and confidence."""
    probs: dict[str, dict[str, float]] = {}
    conf: dict[str, float] = {}
    pick: dict[str, str | None] = {}
    for qid, ids in ID_MAPS.items():
        a = r.answers.get(qid)
        if a is None:
            pick[qid] = None
            continue
        probs[qid] = {ids[k]: float(v) for k, v in a.probabilities.items() if k in ids}
        if a.confidence is not None:
            conf[qid] = float(a.confidence)
        pick[qid] = ids.get(a.choice or "")
    return TopicTag(topic=pick["topic"], topic_p=probs.get("topic", {}).get(pick["topic"] or ""),
                    difficulty=pick["difficulty"], quality=pick["quality"],
                    quality_p=probs.get("quality", {}).get(pick["quality"] or ""),
                    probabilities=probs, confidence=conf, model=r.model, tagged_at=int(time.time()))


def _output_model(questions: dict[str, dict]) -> type[BaseModel]:
    """The reply's schema for a set of questions: a label from the list for each choice question (with a confidence),
    a probability for each yes/no question."""
    fields: dict = {}
    for qid, raw in questions.items():
        q = ClassQuestion.model_validate(raw).model_dump()
        if q["type"] == "choice":
            fields[qid] = (Literal[tuple(q["criteria"])], ...)
            fields[f"{qid}_confidence"] = (float, ...)
        else:
            fields[qid] = (float, ...)
    return create_model("Classification", __config__=ConfigDict(extra="forbid"), **fields)


def _prompt(state: str, questions: dict[str, dict]) -> str:
    parts = [f"Text:\n<<<\n{state}\n>>>\n", "Questions:"]
    for qid, raw in questions.items():
        q = ClassQuestion.model_validate(raw).model_dump()
        if q["type"] == "choice":
            opts = "\n".join(f"  - {k}: {v}" for k, v in q["criteria"].items())
            parts.append(f'"{qid}": {q["instructions"]} Pick exactly one label:\n{opts}\n'
                         f'"{qid}_confidence": your probability (0 to 1) that the label is right.')
        else:
            parts.append(f'"{qid}": {q["instructions"]} Give the probability (0 to 1) that the answer is yes.')
    return "\n\n".join(parts)


class Classifier:
    """Typed classification calls to the classifier model under the shared budget (one ledger line per call)."""

    def __init__(self, client: Client, model: str) -> None:
        self.client = client
        self.model = model
        self.calls = 0
        self.failed = 0
        self.spent = 0.0
        self._lock = threading.Lock()

    def tag(self, text: str) -> TopicTag | None:
        r = self.ask(text[:STATE_MAX_CHARS], QUESTIONS, "topic")
        return to_tag(r) if r is not None else None

    def ask(self, state: str, questions: dict[str, dict], task: str) -> ClassResponse | None:
        """One call: the answers, or None when it failed (logged, counted). BudgetExhausted propagates."""
        out = _output_model(questions)
        try:
            o, reply = self.client.ask(self.model, SYSTEM, _prompt(state, questions), out, max_tokens=MAX_TOKENS,
                                       task=task, effort=None, pinned=False)
        except CallFailed as exc:
            with self._lock:
                self.failed += 1
                self.spent += exc.cost_usd
            print(f"judge: classifier {task} call failed: {redact(str(exc))[:200]}")
            return None
        d = o.model_dump()
        answers = {}
        for qid, q in questions.items():
            if q["type"] == "choice":
                conf = min(1.0, max(0.0, float(d[f"{qid}_confidence"])))
                answers[qid] = ClassAnswer(choice=d[qid], probabilities={d[qid]: conf}, confidence=conf)
            else:
                answers[qid] = ClassAnswer(noul=min(1.0, max(0.0, float(d[qid]))))
        with self._lock:
            self.calls += 1
            self.spent += reply.cost_usd
        return ClassResponse(model=self.model, answers=answers)

    def flush(self) -> None:
        """Nothing to do: every call writes its own ledger line (kept for the callers' symmetry)."""


# ---------------------------------------------------------------------------------------------------------
# Cache and output


def cache_file() -> Path:
    return cache_mod.root() / "topics.jsonl"


def tags_path() -> Path:
    return config.DERIVED / "judge_topics.json"


class _CacheLine(BaseModel):
    h: str
    tag: TopicTag


def text_key(text: str, model: str) -> str:
    return cache_mod.text_hash(text[:STATE_MAX_CHARS], f"class{CLASS_VERSION}", model)


def load_cache() -> dict[str, TopicTag]:
    """Tags from ``topics.jsonl`` and any ``topics.*.jsonl`` beside it (tags made elsewhere and copied in), so a text
    is never paid for twice."""
    out: dict[str, TopicTag] = {}
    for p in sorted(cache_file().parent.glob("topics*.jsonl")):
        for line in p.read_bytes().splitlines():
            try:
                x = _CacheLine.model_validate_json(line)
            except ValidationError:
                continue
            out[x.h] = x.tag
    return out


_TAGS = TypeAdapter(dict[str, TopicTag])


def load_tags() -> dict[str, TopicTag]:
    p = tags_path()
    if not p.exists():
        return {}
    try:
        return _TAGS.validate_json(p.read_bytes())
    except ValidationError:
        return {}


class TagReport(BaseModel):
    tagged_now: int = 0
    cached: int = 0
    missing: int = 0
    failed: int = 0
    spent_usd: float = 0.0
    skipped: str = ""


def tag_catalog(cat: catalog_mod.Catalog, model: str, classifier: Classifier | None = None,
                limit: int | None = None) -> tuple[dict[str, TopicTag], TagReport]:
    """Tags for every catalog question: cached ones at once, the rest from the classifier (when given) until done, the
    limit or the cap."""
    cached = load_cache()
    texts = {qid: q.problem for qid, q in cat.questions.items() if q.problem.strip()}
    tags: dict[str, TopicTag] = {}
    todo: dict[str, list[str]] = defaultdict(list)  # text key -> question ids (shared texts are tagged once)
    for qid, text in texts.items():
        h = text_key(text, model)
        if h in cached:
            tags[qid] = cached[h]
        else:
            todo[h].append(qid)
    rep = TagReport(cached=len(tags), missing=len(todo))
    if not todo or classifier is None or limit == 0:
        return tags, rep
    budget = classifier.client.budget
    keys = sorted(todo)[:limit] if limit is not None else sorted(todo)
    lock = threading.Lock()
    cache_file().parent.mkdir(parents=True, exist_ok=True)
    with open(cache_file(), "ab") as out:
        def one(h: str) -> None:
            if budget.exhausted:
                return
            try:
                tag = classifier.tag(texts[todo[h][0]])
            except BudgetExhausted:
                return
            if tag is None:
                return
            with lock:
                out.write(orjson.dumps({"h": h, "tag": tag.model_dump()}) + b"\n")
                out.flush()
                for qid in todo[h]:
                    tags[qid] = tag
                rep.tagged_now += 1
        with ThreadPoolExecutor(CONCURRENCY) as pool:
            list(pool.map(one, keys))
    rep.failed = classifier.failed
    rep.missing = len(todo) - rep.tagged_now
    rep.spent_usd = classifier.spent
    print(f"judge: topic tags: {rep.tagged_now:,} new, {rep.cached:,} cached, {rep.missing:,} left, {rep.failed} failed; "
          f"${rep.spent_usd:.4f}" + (" (stopped at the daily cap)" if budget.exhausted else ""))
    return tags, rep


def write_tags(tags: dict[str, TopicTag]) -> None:
    p = tags_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(".tmp-" + p.name)
    tmp.write_bytes(orjson.dumps({k: tags[k].model_dump() for k in sorted(tags)}))
    tmp.replace(p)


def _count(ids, tags: dict[str, TopicTag]) -> dict[str, int]:
    c = Counter(tags[i].topic for i in ids if i in tags and tags[i].topic)
    return {t: c[t] for t in TOPICS if c[t]}


def _share(c: dict[str, int]) -> dict[str, float]:
    tot = sum(c.values())
    return {k: v / tot for k, v in c.items()} if tot else {}


def _head(d: store.Draw, positions: list[int], tags: dict[str, TopicTag]) -> dict[str, TopicPass]:
    qs: dict[str, set[str]] = defaultdict(set)
    passes: Counter[str] = Counter()
    tries: Counter[str] = Counter()
    for i in positions:
        t = tags.get(d.task_ids[i])
        if t is None or t.topic is None:
            continue
        qs[t.topic].add(d.task_ids[i])
        for s in d.head:
            if i < len(s) and s[i] in "PFC":
                tries[t.topic] += 1
                passes[t.topic] += s[i] == "P"
    return {k: TopicPass(questions=len(qs[k]), rollouts=tries[k], passes=passes[k], rate=wilson(passes[k], tries[k]))
            for k in TOPICS if tries[k]}


def topic_rounds(tags: dict[str, TopicTag], cat: catalog_mod.Catalog, core: frozenset[str] = frozenset()
                 ) -> list[TopicRound]:
    out = []
    crowned = set(store.batch_rounds())
    for n in store.rounds():
        d = store.draw(n)
        act = store.active(n)
        tr = TopicRound(round=n, pool=_count(act, tags) if act else {})
        if d is not None:
            tr.test = _count([d.task_ids[i] for i in d.gate_positions], tags)
            tr.head = _head(d, d.gate_positions, tags)
            if core:
                tr.head_core = _head(d, d.gate_positions_of(core), tags)
        if n in crowned:
            b = store.batch(n)
            if b is not None:
                tr.train = _count(catalog_mod.batch_prompt_ids(b, cat), tags)
        tr.pool_share, tr.test_share, tr.train_share = _share(tr.pool), _share(tr.test), _share(tr.train)
        out.append(tr)
    return out


def summary(tags: dict[str, TopicTag], cat: catalog_mod.Catalog) -> TopicSummary | None:
    if not tags:
        return None
    vals = list(tags.values())
    core, _ = metrics_round.Window().core
    return TopicSummary(
        model=Counter(v.model for v in vals).most_common(1)[0][0], tagged=len(tags), catalog=len(cat),
        core_size=len(core),
        by_topic=_count(tags, tags),
        by_difficulty=dict(Counter(v.difficulty for v in vals if v.difficulty)),
        by_quality=dict(Counter(v.quality for v in vals if v.quality)),
        rounds=topic_rounds(tags, cat, core), updated_at=max(v.tagged_at for v in vals))

