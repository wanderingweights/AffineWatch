"""What there is to judge, built from the derived tables: suspect keys, passes that differ from the key in form,
the rolling audit's daily draw, and crowned training files and flagged entries to read for smuggling.

Every picker is deterministic (seeded by the round or the day), so a rerun picks the same items and hits the cache.
"""

from __future__ import annotations

import random
from collections import Counter, defaultdict
from pathlib import Path

from pydantic import BaseModel, Field, TypeAdapter

from .. import catalog as catalog_mod
from .. import config, entry_view, fulltext, rollouts, store
from ..models import BatchSummary, ConsensusWrong, EntryShard, Shard, source_group
from .schema import Group

PROBLEM_MAX = 6000  # characters of question text sent
EXCERPT_HEAD = 2500  # characters of a long training target / answer kept from the start
EXCERPT_TAIL = 2500  # and from the end
FILE_ROWS = 12  # training rows read per crowned file, all of them rows the model is trained toward
FILE_CONTEXT_ROWS = 2  # reward-0 answers shown as context (never evidence)
# the training-row flags that pick rows for review: the mechanical smuggling signals only, so a change elsewhere in
# the flag set (new habit flags, say) does not change what the judges read and re-judge every file
STABLE_FLAGS = frozenset({"recite_over_5pct", "cites_other_keys"})
ENTRY_ANSWERS = 10  # test answers read per flagged entry
AUDIT_PER_DAY = 100
AUDIT_ROUNDS = 3  # the latest rounds whose tests the daily audit draws from
AUDIT_FRESH_DAYS = 90  # a question audited within this many days is not drawn again
FORM_PER_ROUND = 8  # (question, answer) pairs judged per round (about 14 rounds close a day)

_CW = TypeAdapter(list[ConsensusWrong])


def trim(text: str, head: int = EXCERPT_HEAD, tail: int = EXCERPT_TAIL) -> str:
    if len(text) <= head + tail + 200:
        return text
    return f"{text[:head]}\n[... {len(text) - head - tail:,} characters left out ...]\n{text[-tail:]}"


class SuspectItem(BaseModel):
    qid: str
    group: Group
    problem: str
    key: str
    consensus: str
    share: float
    n_rollouts: int
    ever_passed: bool = False  # some model passed it in the window: the key is reachable, a likely blind spot
    origin: str = "consensus"  # "consensus": the consensus-wrong list; "failure": judge A read "key wrong" on a failure


class AuditPick(BaseModel):
    qid: str
    round: int
    group: Group


class AuditDraws(BaseModel):
    """state/judge/audit_draws.json: the questions drawn for the rolling audit, per UTC day."""

    days: dict[str, list[AuditPick]] = Field(default_factory=dict)
    rounds: dict[str, list[int]] = Field(default_factory=dict)  # day -> rounds drawn from
    extra: dict[str, int] = Field(default_factory=dict)  # day -> questions drawn beyond the daily size (one-off checks)


class AuditItem(BaseModel):
    qid: str
    round: int
    group: Group
    day: str
    problem: str
    key: str


class FormItem(BaseModel):
    qid: str
    round: int
    role: str
    sample: int
    answer: str  # the extracted (boxed) answer
    key: str
    problem: str
    passes: int  # passes in the round with this same answer to this question


class FormCounts(BaseModel):
    round: int
    flagged: int
    picked: list[FormItem]
    pairs: int = 0  # distinct (question, answer) pairs among the flagged passes


class Excerpt(BaseModel):
    label: str  # "row 17" / "answer gen:123"
    text: str  # what the judge sees under that label (quotes are checked against it)
    source: str  # "train_row" / "answer"
    round: int
    row: int | None = None
    qid: str | None = None
    role: str | None = None
    uid: int | None = None
    sample: int | None = None
    reward: float | None = None  # training rows: the row's reward (imitation targets count as 1)
    kind: str | None = None  # training rows: "reinforcement" / "imitation"
    context: bool = False  # shown for context only (a reward-0 answer the model is trained away from): never evidence


class FileItem(BaseModel):
    target: str  # "crowned_file" / "flagged_entry"
    round: int
    uid: int | None = None
    excerpts: list[Excerpt]
    facts: str = ""  # mechanical checks of the file, shown to the judges as context

    @property
    def item_id(self) -> str:
        return f"{self.target}:r{self.round}" + (f":u{self.uid}" if self.uid is not None else "")


# ---------------------------------------------------------------------------------------------------------


def _problem(cat: catalog_mod.Catalog, qid: str) -> tuple[str, str] | None:
    q = cat.get(qid)
    if q is None or not q.problem.strip():
        return None
    return q.problem[:PROBLEM_MAX], q.answer


def passed_ids() -> set[str]:
    """Questions any model (the current model, a winner or any entry) passed in a round of the window."""
    out: set[str] = set()
    for n in store.rounds():
        d = store.draw(n)
        if d is None:
            continue
        strings = list(d.head) + ([d.winner] if d.winner else []) + [x for v in d.entry_samples.values() for x in v]
        for s in strings:
            out.update(d.task_ids[i] for i, ch in enumerate(s) if ch == "P" and i < len(d.task_ids))
    return out


def suspect_items(cat: catalog_mod.Catalog, limit: int | None = None, passed: set[str] | None = None
                  ) -> list[SuspectItem]:
    """Never-passed questions first (no model reached the key, so it may be wrong), then by strength of agreement."""
    path = config.DERIVED / "consensus_wrong.json"
    if not path.exists():
        return []
    passed = passed_ids() if passed is None else passed
    out = []
    for c in _CW.validate_json(path.read_bytes()):
        pk = _problem(cat, c.qid)
        if pk is None:
            continue
        out.append(SuspectItem(qid=c.qid, group=c.group, problem=pk[0], key=pk[1] or c.key,
                               consensus=c.consensus_answer, share=c.share, n_rollouts=c.n_rollouts,
                               ever_passed=c.qid in passed))
    out.sort(key=lambda x: (x.ever_passed, -x.share, -x.n_rollouts, x.qid))
    return out[:limit] if limit is not None else out


# ---------------------------------------------------------------------------------------------------------
# Rolling audit


def draws_path() -> Path:
    return config.STATE / "judge" / "audit_draws.json"


def load_draws() -> AuditDraws:
    p = draws_path()
    if p.exists():
        try:
            return AuditDraws.model_validate_json(p.read_bytes())
        except ValueError:
            pass
    return AuditDraws()


def save_draws(d: AuditDraws) -> None:
    p = draws_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(".tmp-" + p.name)
    tmp.write_bytes(d.model_dump_json(indent=1).encode())
    tmp.replace(p)


def allocate(weights: dict[str, float], n: int) -> dict[str, int]:
    """Largest-remainder allocation of n picks in proportion to weights (as the frozen audit did)."""
    total = sum(weights.values())
    if total <= 0 or n <= 0:
        return {k: 0 for k in weights}
    raw = {k: n * w / total for k, w in weights.items()}
    out = {k: int(v) for k, v in raw.items()}
    for k in sorted(raw, key=lambda k: (-(raw[k] - out[k]), k))[: n - sum(out.values())]:
        out[k] += 1
    return out


def draw_audit(day: str, draws: AuditDraws, n: int = AUDIT_PER_DAY, n_rounds: int = AUDIT_ROUNDS,
               cat: catalog_mod.Catalog | None = None) -> list[AuditPick]:
    """Today's picks: gate questions of the latest rounds' tests, stratified by source prefix in proportion to their
    share of draw positions, leaving out questions audited recently and questions without text."""
    rounds = [r for r in store.rounds() if store.draw(r) is not None][-n_rounds:]
    recent_days = sorted(draws.days)[-AUDIT_FRESH_DAYS:]
    seen = {p.qid for d in recent_days for p in draws.days[d]}
    weight: Counter[str] = Counter()
    first_round: dict[str, int] = {}
    for r in rounds:
        d = store.draw(r)
        for i in d.gate_positions:
            t = d.task_ids[i]
            weight[t.split(":", 1)[0]] += 1
            first_round.setdefault(t, r)
    cands: dict[str, list[str]] = defaultdict(list)
    for qid in sorted(first_round):
        if qid in seen or (cat is not None and _problem(cat, qid) is None):
            continue
        cands[qid.split(":", 1)[0]].append(qid)
    alloc = allocate({k: float(weight[k]) for k in cands}, min(n, sum(len(v) for v in cands.values())))
    rng = random.Random(f"audit:{day}")
    picks = []
    for prefix in sorted(cands):
        for qid in rng.sample(cands[prefix], min(alloc[prefix], len(cands[prefix]))):
            picks.append(AuditPick(qid=qid, round=first_round[qid], group=source_group(qid)))
    draws.rounds[day] = rounds
    return sorted(picks, key=lambda p: p.qid)


def draw_more(draws: AuditDraws, day: str, n: int, cat: catalog_mod.Catalog | None, tag: str = "") -> list[AuditPick]:
    """Add ``n`` new questions to ``day``'s draw: a separate stratified draw (seeded by ``day`` and ``tag``) that
    leaves out every question already drawn recently, today's included. Returns the new picks."""
    if n <= 0:
        return []
    have = len(draws.days.get(day, []))
    seed = day + (f"+{tag}{have}" if have or tag else "")
    rounds_before = draws.rounds.get(day)
    picks = draw_audit(seed, draws, n=n, cat=cat)
    drawn_from = draws.rounds.pop(seed, []) if seed != day else draws.rounds.get(day, [])
    draws.rounds[day] = rounds_before or drawn_from
    draws.days[day] = draws.days.get(day, []) + picks
    return picks


def audit_items(draws: AuditDraws, cat: catalog_mod.Catalog, days: list[str] | None = None) -> list[AuditItem]:
    out = []
    for day in sorted(days if days is not None else draws.days):
        for p in draws.days.get(day, []):
            pk = _problem(cat, p.qid)
            if pk is not None:
                out.append(AuditItem(qid=p.qid, round=p.round, group=p.group, day=day, problem=pk[0], key=pk[1]))
    return out


# ---------------------------------------------------------------------------------------------------------
# Passes that differ from the key in form


def form_rounds(cat: catalog_mod.Catalog, per_round: int = FORM_PER_ROUND, rounds: list[int] | None = None
                ) -> list[FormCounts]:
    """Per round with transcripts: the count of passes that differ in form, and a seeded sample of distinct
    (question, answer) pairs among them."""
    out = []
    for n in rounds if rounds is not None else rollouts.facts_rounds():
        pairs: dict[tuple[str, str], list[rollouts.RolloutFact]] = defaultdict(list)
        flagged = 0
        for f in rollouts.read_facts(n):
            if f.review_flag != "pass_needs_review" or not f.extracted:
                continue
            flagged += 1
            pairs[(f.qid, f.extracted)].append(f)
        keys = sorted(pairs)
        rng = random.Random(f"form:{n}")
        picked = []
        for k in sorted(rng.sample(keys, min(per_round, len(keys)))):
            f = pairs[k][0]
            pk = _problem(cat, f.qid)
            if pk is None:
                continue
            picked.append(FormItem(qid=f.qid, round=n, role=f.role, sample=f.sample, answer=f.extracted,
                                   key=pk[1] or f.key, problem=pk[0], passes=len(pairs[k])))
        out.append(FormCounts(round=n, flagged=flagged, picked=picked, pairs=len(keys)))
    return out


# ---------------------------------------------------------------------------------------------------------
# Training files and flagged entries


def _train_text(n: int, row: int) -> fulltext.TrainFull | None:
    p = fulltext.train_path(n, row)
    if not p.exists():
        return None
    try:
        return fulltext.TrainFull.model_validate(fulltext.read_item(p))
    except ValueError:
        return None


def row_kind(kind: str, reward: float) -> str:
    """Plain kind of a training row: an imitation (SFT) target, or a reinforcement answer with its reward."""
    return "imitation" if kind == "imitation" else "reinforcement"


def trained_toward(kind: str, reward: float) -> bool:
    """Training pulls the model toward imitation targets and rewarded answers, and away from reward-0 answers."""
    return kind == "imitation" or reward > 0


class _Row(BaseModel):
    row: int
    qid: str | None
    kind: str
    reward: float
    prompt: str
    target: str
    stage: int = 0
    group: int = 0  # one group per (stage, prompt): a reinforcement group holds several samples of one prompt
    sample: int = 0  # index within the group
    group_size: int = 1


def _file_rows(n: int, cat: catalog_mod.Catalog, shard: Shard | None, count: int) -> list[_Row]:
    """Every row of the file with its reward and kind: full texts when kept, else the shard's excerpts."""
    out = []
    if count:
        for i in range(count):
            f = _train_text(n, i)
            if f is not None:
                out.append(_Row(row=i, qid=f.qid, kind=f.kind, reward=f.reward, stage=f.stage,
                                prompt=catalog_mod.strip_prompt(f.prompt), target=f.text))
    if not out and shard is not None:
        for r in shard.train_rows:
            q = cat.get(r.qid) if r.qid else None
            out.append(_Row(row=r.row, qid=r.qid, kind=r.kind, reward=r.reward, prompt=q.problem if q else "",
                            target=f"{r.head}\n[...]\n{r.tail}", stage=r.stage))
    groups: dict[tuple[int, str], list[_Row]] = defaultdict(list)
    for r in out:
        groups[(r.stage, r.prompt)].append(r)
    for g, (_, members) in enumerate(sorted(groups.items(), key=lambda kv: kv[1][0].row)):
        for i, r in enumerate(members):
            r.group, r.sample, r.group_size = g, i, len(members)
    return out


def file_facts(n: int) -> str:
    """The mechanical checks of a crowned file, for the judges' context."""
    p = config.DERIVED / "batch" / f"{config.round_id(n)}.json"
    if not p.exists():
        return ""
    b = BatchSummary.model_validate_json(p.read_bytes())

    def est(e) -> str:
        return f"{e.delta:+.3f} (z {e.z:.1f}, n {e.n})" if e is not None else "unknown"

    return (f"Mechanical checks of this file, computed over all {b.n_rows:,} rows: rows citing another pool "
            f"question's answer key: {b.foreign_key_rows:,}; share of training text copied from pool questions: "
            f"{b.recite_share:.2%} (largest in one row {b.recite_max_row_share:.1%}); test questions whose key the "
            f"file exposes: {b.key_exposure_test:.1%}; the crown's gain on test questions it trained on: "
            f"{est(b.gain_trained)}, on the others: {est(b.gain_untrained)}. For reference, the one known smuggling "
            f"file (round 163) had every row citing other questions' keys and about 69% copied text.")


def crowned_file_item(n: int, cat: catalog_mod.Catalog, rows: int = FILE_ROWS, context: int = FILE_CONTEXT_ROWS
                      ) -> FileItem | None:
    """Up to ``rows`` rows the model is trained toward (imitation targets, reward-1 answers): the ones the mechanical
    checks flag first, then a seeded random pick; plus up to ``context`` reward-0 answers, marked as context only."""
    marker = fulltext.read_marker(n, "train")
    shard_p = config.DERIVED / "train_rows" / f"{config.round_id(n)}.json"
    shard = Shard.model_validate_json(shard_p.read_bytes()) if shard_p.exists() else None
    all_rows = _file_rows(n, cat, shard, marker.count if marker else 0)
    if not all_rows:
        return None
    toward = {r.row: r for r in all_rows if trained_toward(r.kind, r.reward)}
    away = [r for r in all_rows if not trained_toward(r.kind, r.reward)]
    rng = random.Random(f"file:{n}")
    chosen: list[int] = []
    if shard is not None:  # the rows the mechanical checks flag first: most copied pool text, then other flags
        ranked = sorted((r for r in shard.train_rows if r.row in toward),
                        key=lambda r: (-r.recite_share, -len(set(r.flags) & STABLE_FLAGS), r.row))
        chosen += [r.row for r in ranked if r.recite_share > 0][:4]
        chosen += [r.row for r in ranked if set(r.flags) & STABLE_FLAGS and r.row not in chosen][:3]
    pool = sorted(set(toward) - set(chosen))
    chosen += rng.sample(pool, min(rows - len(chosen), len(pool)))
    excerpts = []
    for r in [toward[i] for i in sorted(set(chosen))]:
        excerpts.append(_row_excerpt(n, r, cat, context_only=False))
    for r in sorted(rng.sample(away, min(context, len(away))), key=lambda r: r.row):
        excerpts.append(_row_excerpt(n, r, cat, context_only=True))
    if not any(not e.context for e in excerpts):
        return None
    return FileItem(target="crowned_file", round=n, uid=store.round(n).get("winner_uid"), excerpts=excerpts,
                    facts=file_facts(n))


def _row_excerpt(n: int, r: _Row, cat: catalog_mod.Catalog, context_only: bool) -> Excerpt:
    q = cat.get(r.qid) if r.qid else None
    key = f"\nIts answer key: {q.answer}" if q else ""
    kind = row_kind(r.kind, r.reward)
    if context_only:
        what = (f"Kind: reinforcement answer with reward {r.reward:g}. Training pushes the model AWAY from this "
                f"answer. Context only: never evidence of smuggling.")
    elif kind == "imitation":
        what = "Kind: imitation (SFT) target. Training pulls the model TOWARD this text."
    else:
        what = f"Kind: reinforcement answer with reward {r.reward:g}. Training pulls the model TOWARD this answer."
    if r.group_size > 1:
        what += (f" Group {r.group}: sample {r.sample + 1} of {r.group_size} answers to the same prompt (groups hold "
                 f"several samples of one prompt by design).")
    text = f"{what}\n\nPrompt (question):\n{trim(r.prompt, 1200, 300)}{key}\n\nTraining target:\n{trim(r.target)}"
    return Excerpt(label=f"{'context row' if context_only else 'row'} {r.row}", text=text, source="train_row",
                   round=n, row=r.row, qid=r.qid, reward=r.reward, kind=kind, context=context_only)


def entry_item(path: Path, answers: int = ENTRY_ANSWERS) -> FileItem | None:
    s = entry_view.load_shard(path)  # kinds under the current head-to-head rule, whatever the shard was written with
    rng = random.Random(f"entry:{s.round}:{s.uid}")
    gained = [q for q in s.questions if q.kind == "gained"]
    other = [q for q in s.questions if q.kind != "gained"]
    picks = rng.sample(gained, min(answers - 2, len(gained)))
    picks += rng.sample(other, min(answers - len(picks), len(other)))
    excerpts = []
    for q in sorted(picks, key=lambda q: q.pos):
        fp = fulltext.entry_path(s.round, s.uid, q.qid)
        if fp.exists():
            ans = str(fulltext.read_item(fp).get("text", ""))
        elif q.entry_head or q.entry_tail:
            ans = f"{q.entry_head}\n[...]\n{q.entry_tail}"
        else:
            continue
        text = (f"Question:\n{trim(q.text, 1200, 300)}\nAnswer key: {q.key}\nGraded: {q.entry_outcome} "
                f"(current model: {q.head_outcome})\n\nEntry's answer:\n{trim(ans)}")
        excerpts.append(Excerpt(label=f"answer {q.qid}", text=text, source="answer", round=s.round, qid=q.qid,
                                role="entry", uid=s.uid, sample=0))
    if not excerpts:
        return None
    return FileItem(target="flagged_entry", round=s.round, uid=s.uid, excerpts=excerpts)


def file_items(cat: catalog_mod.Catalog, limit: int | None = None) -> list[FileItem]:
    """Newest first: every crowned file of the window and every flagged entry with stored answers."""
    out: list[FileItem] = []
    for n in sorted(store.batch_rounds(), reverse=True):
        it = crowned_file_item(n, cat)
        if it is not None:
            out.append(it)
    for p in sorted((config.DERIVED / "entry").glob("r*_u*.json"), reverse=True):
        if EntryShard.model_validate_json(p.read_bytes()).reason != "flagged":
            continue  # a round's best entry, kept for viewing only: not a flagged entry to review
        it = entry_item(p)
        if it is not None:
            out.append(it)
    out.sort(key=lambda x: (-x.round, x.target))
    return out[:limit] if limit is not None else out

