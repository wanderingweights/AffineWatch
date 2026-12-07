"""Has any model reached the answer key of a question the model agrees on wrongly, and is the question still in use?

``core.consensus_wrong`` lists questions where the model's answers agree with each other on an answer that is not the
answer key. That list mixes wrong keys with blind spots of the model. A free mechanical hint tells them apart: when
some model's answer to the question has passed, the key can be reached, so it is probably not flatly wrong.

``enrich`` does two things for these rows at build time, for core and for the question cards alike:

1. It sets ``state`` and ``withdrawn_reason`` as they stand now (``fresh_states``); the stored ones date from when
   the transcripts were read. "in use": in the active pool of the newest round of the window that has one;
   "withdrawn": on the removed-as-broken list; "retired": it left the pool for another reason.
   ``question_states`` gives the same state for every question the judge data names (``core.question_states``).
2. It reads the round files of the window once and fills the reach fields from every answer to the question they
   record: the model's own samples, the retest model's samples and each entry's answer, the round's crowned entry
   labelled as such. The retest model is the other model run in a round that retests a crown (``parent_outcomes``):
   until round 174 the model before the crown was folded in; from round 176, when a crown is merged only after its
   retest, the model with the pending crown folded in. One letter per draw position, anchors included: P pass,
   F fail, C cut off at the length limit; anything else is not an answer. Every answer of an entry that could have
   learnt the key is left out (``untrusted_entries``).

The state and counting functions take their inputs as arguments and read no files, so tests can feed them made-up
pools and rounds.
"""

from __future__ import annotations

import sys
from collections.abc import Collection, Iterable, Mapping, Sequence

from pydantic import BaseModel, Field

from . import config, store, tripwires
from .judge.schema import JudgeSummary
from .models import BatchSummary, ConsensusWrong, KeyReach

try:  # the drift cap comes from the flagged-entry view, as in build.drift_lines(); the build runs without it
    from . import entry_view
except ImportError:
    entry_view = None

BATCH_DIR = config.DERIVED / "batch"  # the crowned training file summaries, the files build.load_batches reads
ANSWER_LETTERS = frozenset("PFC")  # pass, fail, cut off at the length limit; E (error) and - (not run) are not answers
ENTRY_ROLES = frozenset({"crowned_entry", "entry"})
REACH_ORDER = {"crowned_entry": 0, "entry": 1, "model": 2, "retest_model": 3}  # order of the examples
MAX_EXAMPLES = 5


class RoundView(BaseModel):
    """One round of the window, as the count needs it."""

    draw: store.Draw
    retest: list[str] = Field(default_factory=list)  # parent_outcomes: the retest model's samples
    drift: dict[int, float] = Field(default_factory=dict)  # uid -> kl_tok, for the entries with a reading


class Tally(BaseModel):
    """Counted answers to one question over the window."""

    rounds: int = 0  # rounds that drew the question
    passes: dict[str, int] = Field(default_factory=dict)  # by role: model, retest_model, crowned_entry, entry
    tries: dict[str, int] = Field(default_factory=dict)
    entries_passed: set[tuple[int, int]] = Field(default_factory=set)  # (round, uid)
    entries_tried: set[tuple[int, int]] = Field(default_factory=set)
    reaches: list[KeyReach] = Field(default_factory=list)  # every model that passed, one per round

    def add(self, n: int, role: str, answers: str, uid: int | None = None) -> None:
        """Count one model's answer letters to the question in round ``n``."""
        got = answers.count("P")
        self.passes[role] = self.passes.get(role, 0) + got
        self.tries[role] = self.tries.get(role, 0) + len(answers)
        if role in ENTRY_ROLES and uid is not None:
            if answers:
                self.entries_tried.add((n, uid))
            if got:
                self.entries_passed.add((n, uid))
        if got:
            self.reaches.append(KeyReach(round=n, role=role, uid=uid, passes=got))


# ---------------------------------------------------------------------------------------------------------------
# Counting (no files read)


def positions(draw: store.Draw, qids: Collection[str]) -> dict[str, list[int]]:
    """Question id -> its positions in the draw (anchors included), for the ids in ``qids`` only."""
    out: dict[str, list[int]] = {}
    for i, t in enumerate(draw.task_ids):
        if t in qids:
            out.setdefault(t, []).append(i)
    return out


def letters(strings: Iterable[str], pos: Sequence[int]) -> str:
    """The answer letters of ``strings`` at positions ``pos``. A string too short for a position, and any letter but
    P, F and C, is not an answer and is dropped."""
    return "".join(s[i] for s in strings for i in pos if i < len(s) and s[i] in ANSWER_LETTERS)


def tally(views: Iterable[RoundView], qids: Collection[str],
          untrusted: Collection[tuple[int, int]]) -> dict[str, Tally]:
    """Counted answers per question id of ``qids`` over ``views``. Every answer of an entry in ``untrusted``
    ((round, uid) pairs) is left out, and so is an entry whose uid is unknown, since it cannot be checked."""
    wanted = set(qids)
    out: dict[str, Tally] = {}
    for v in views:
        d = v.draw
        found = positions(d, wanted)
        if not found:
            continue
        entries = [(uid, d.entry_samples[q]) for q in sorted(d.entry_samples)
                   if (uid := d.entry_uid.get(q)) is not None and (d.round, uid) not in untrusted]
        for qid, pos in found.items():
            t = out.setdefault(qid, Tally())
            t.rounds += 1
            t.add(d.round, "model", letters(d.head, pos))
            t.add(d.round, "retest_model", letters(v.retest, pos))
            for uid, samples in entries:
                t.add(d.round, "crowned_entry" if uid == d.winner_uid else "entry", letters(samples, pos), uid)
    return out


def examples(reaches: Iterable[KeyReach], limit: int = MAX_EXAMPLES) -> list[KeyReach]:
    """At most ``limit`` models that passed: crowned entries, then other entries, then the model, then the retest
    model; newest round first inside each kind, then by uid."""
    return sorted(reaches, key=lambda r: (REACH_ORDER[r.role], -r.round, r.uid or 0))[:limit]


def fill(row: ConsensusWrong, t: Tally) -> ConsensusWrong:
    """A copy of ``row`` with the reach fields set from its tally. The model counters hold the model's own samples
    only; the retest model's answers count in the totals and the examples."""
    passes = sum(t.passes.values())
    return row.model_copy(update={
        "key_reached": passes > 0,
        "reach_passes": passes,
        "reach_tries": sum(t.tries.values()),
        "reach_entries": len(t.entries_passed),
        "reach_entries_tried": len(t.entries_tried),
        "reach_model_passes": t.passes.get("model", 0),
        "reach_model_tries": t.tries.get("model", 0),
        "reach_rounds": t.rounds,
        "reached_by": examples(t.reaches),
    })


def enrich_from(rows: list[ConsensusWrong], views: Iterable[RoundView],
                untrusted: Collection[tuple[int, int]]) -> list[ConsensusWrong]:
    """Copies of ``rows`` with the reach fields filled from ``views``, leaving out the entries in ``untrusted``."""
    tallies = tally(views, {r.qid for r in rows}, untrusted)
    empty = Tally()
    return [fill(r, tallies.get(r.qid, empty)) for r in rows]


# ---------------------------------------------------------------------------------------------------------------
# Pool state as of now (no files read)


def state_of(qid: str, active: Collection[str], withdrawn: Mapping[str, store.WithdrawnRow]) -> str:
    """"in use" when the question is in the active pool, else "withdrawn" when it is on the removed-as-broken list,
    else "retired" (it left the pool for another reason)."""
    return "in use" if qid in active else "withdrawn" if qid in withdrawn else "retired"


def fresh_states(rows: list[ConsensusWrong], active: Collection[str] | None,
                 withdrawn: Mapping[str, store.WithdrawnRow]) -> list[ConsensusWrong]:
    """Copies of ``rows`` with ``state`` and ``withdrawn_reason`` as they stand now: the reason as the list gives it
    for any listed question, else None. The rows unchanged when no active pool is known."""
    if active is None:
        return rows
    return [r.model_copy(update={"state": state_of(r.qid, active, withdrawn),
                                 "withdrawn_reason": w.reason if (w := withdrawn.get(r.qid)) is not None else None})
            for r in rows]


def states_for(qids: Iterable[str], active: Collection[str],
               withdrawn: Mapping[str, store.WithdrawnRow]) -> dict[str, str]:
    """Question id -> its state, in id order."""
    return {q: state_of(q, active, withdrawn) for q in sorted(set(qids))}


# ---------------------------------------------------------------------------------------------------------------
# Reading the window


def read_round(n: int) -> RoundView | None:
    """Round ``n`` from its cached round file; None when the round has no draw or the file is missing or cannot be
    read."""
    try:
        d = store.draw(n)
        if d is None:
            return None
        r = store.round(n)
        po = r.get("parent_outcomes")
        retest = [s for s in po if isinstance(s, str)] if isinstance(po, list) else []
        drift: dict[int, float] = {}
        for e in [*(r.get("entry_outcomes") or []), *(r.get("entries") or [])]:  # entries[] last: its reading wins
            kl = e.get("kl_tok")
            if e.get("uid") is not None and isinstance(kl, (int, float)) and not isinstance(kl, bool):
                drift[int(e["uid"])] = float(kl)
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return None
    return RoundView(draw=d, retest=retest, drift=drift)


def window_rounds() -> list[RoundView]:
    """Every round from the window start to the latest cached round that has a readable draw, oldest first."""
    latest = store.latest_round()
    if latest is None:
        return []
    return [v for n in range(config.window_start(), latest + 1) if (v := read_round(n)) is not None]


def latest_pool() -> frozenset[str] | None:
    """The active pool of the newest round of the window that has one (an unreadable round is passed over); None when
    no round has one."""
    for n in reversed(store.rounds()):
        try:
            act = store.active(n)
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            continue
        if act:
            return act
    return None


def drift_cap() -> float:
    """The drift cap the build uses (``build.drift_lines``): the flagged-entry view's, which is the latest parameter
    snapshot's ``max_kl_tok``, else the drift tile's own."""
    return float(entry_view.drift_cap()) if entry_view is not None else tripwires.DRIFT_CAP


def exposed_crowns() -> set[tuple[int, int]]:
    """(round, uid) of every crowned entry whose training file is over the alarm line for answer keys or copied text,
    from the crowned training file summaries."""
    out: set[tuple[int, int]] = set()
    for p in sorted(BATCH_DIR.glob("r*.json")):
        b = BatchSummary.model_validate_json(p.read_bytes())
        if b.key_exposure_test > tripwires.KEY_TEST_ALARM or b.recite_share > tripwires.KEY_RECITE_ALARM:
            out.add((b.round, b.uid))
    return out


def untrusted_entries(views: Iterable[RoundView] | None = None) -> set[tuple[int, int]]:
    """(round, uid) of the entries whose answers say nothing about the key because they could have learnt it: drift
    above the cap, or a crowned training file over the alarm line for answer keys or copied text. ``views``
    defaults to the window's rounds."""
    cap = drift_cap()
    views = window_rounds() if views is None else views
    return {(v.draw.round, uid) for v in views for uid, kl in v.drift.items() if kl > cap} | exposed_crowns()


def enrich(rows: list[ConsensusWrong]) -> list[ConsensusWrong]:
    """Copies of ``rows`` with ``state`` and ``withdrawn_reason`` as they stand now and the reach fields filled from
    one pass over the window's round files. Never fails: when either part meets an unexpected error it prints one
    line to stderr and leaves that part as stored."""
    if not rows:
        return rows
    try:
        rows = fresh_states(rows, latest_pool(), store.withdrawn())
    except Exception as exc:  # noqa: BLE001 - a hint on the page must never stop the build
        print(f"keyreach: stored question states kept ({type(exc).__name__}: {exc})", file=sys.stderr)
    try:
        views = window_rounds()
        return enrich_from(rows, views, untrusted_entries(views))
    except Exception as exc:  # noqa: BLE001 - a hint on the page must never stop the build
        print(f"keyreach: passing answers not counted ({type(exc).__name__}: {exc})", file=sys.stderr)
        return rows


def judge_qids(judge: JudgeSummary) -> set[str]:
    """Every question id the judge data names: suspect keys (whatever their origin), the questions the model keeps
    failing and the example ids of each failure cause, the rolling audit's recent rulings and the form rulings."""
    ids = {v.qid for v in judge.suspects} | {v.qid for v in judge.audit_recent} | {f.qid for f in judge.form_rulings}
    if judge.failures is not None:
        ids |= {f.qid for f in judge.failures.questions}
        ids |= {q for qs in judge.failures.examples.values() for q in qs}
    ids.discard("")
    return ids


def question_states(judge: JudgeSummary | None) -> dict[str, str]:
    """Question id -> "in use", "withdrawn" or "retired" for every question the judge data names (``judge_qids``);
    {} when there is no judge summary or no active pool is known. Never fails: on an unexpected error it prints one
    line to stderr and returns {}."""
    if judge is None:
        return {}
    try:
        ids = judge_qids(judge)
        active = latest_pool() if ids else None
        return {} if active is None else states_for(ids, active, store.withdrawn())
    except Exception as exc:  # noqa: BLE001 - a hint on the page must never stop the build
        print(f"keyreach: states of the judged questions left out ({type(exc).__name__}: {exc})", file=sys.stderr)
        return {}
