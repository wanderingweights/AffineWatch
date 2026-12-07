"""One card per question, written straight into the served tree: ``dist/data/q/<prefix>/<number>.json``.

Every question id the page links to opens its card (``models.QuestionFile``): text, key, pool state, audit
verdict, every round it was drawn in, the crowns that trained on it, its consensus-wrong row and every stored
answer from the rounds whose transcripts were read (current model, winner, flagged entries), with the path of
each answer's full text when that file is kept.

Each run builds every card in memory, but only when an input changed (a stat fingerprint of the inputs is kept
in ``state/questions.json`` with one hash per card); a card file is written only when its bytes change, and
``q/index.json`` last. An idle run reads no archives, does no network and writes nothing.

Run: ``python3 -m affinewatch.questions [--force]``.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

import orjson
from pydantic import BaseModel, Field

from affinewatch import catalog as catalog_mod
from affinewatch import config, firstpass, fulltext, generator, keyreach, metrics_batch, rollouts, store
from affinewatch.judge import run as judge_run
from affinewatch.judge import jevscan as judge_jev
from affinewatch.judge import topics as judge_topics
from affinewatch.models import (
    ConsensusWrong,
    EntryShard,
    QuestionAnswer,
    QuestionFile,
    QuestionRound,
    Shard,
    source_group,
)

SCHEMA = 5  # bump when the card layout or the way it is computed changes (forces a rebuild)
HEAD_ROLLOUT_LETTERS = frozenset("PFC")  # E (infra error) and - (not run) are not attempts
ROLE_ORDER = {"head": 0, "winner": 1, "entry": 2}


def q_root() -> Path:
    return config.DIST / "data" / "q"


def state_path() -> Path:
    return config.STATE / "questions.json"


def card_rel(qid: str) -> str:
    """``dapo:8337`` -> ``q/dapo/8337.json`` (path under ``data/``)."""
    prefix, _, rest = qid.partition(":")
    safe = lambda s: re.sub(r"[^A-Za-z0-9_.-]", "_", s) or "_"  # noqa: E731
    return f"q/{safe(prefix)}/{safe(rest)}.json"


def card_path(qid: str) -> Path:
    return config.DIST / "data" / card_rel(qid)


class QState(BaseModel):
    fingerprint: str = ""
    hashes: dict[str, str] = Field(default_factory=dict)


class QIndex(BaseModel):
    generated_at: int
    cards: int
    with_answers: int
    bytes: int


class QReport(BaseModel):
    cards: int = 0
    written: int = 0
    with_answers: int = 0
    bytes: int = 0
    seconds: float = 0.0
    skipped: bool = False  # nothing changed since the last run


# ---------------------------------------------------------------------------------------------------------
# Inputs fingerprint (cheap: stats only)


def _stat_entries(path: Path, pattern: str = "*") -> list[str]:
    if path.is_file():
        st = path.stat()
        return [f"{path}:{st.st_size}:{st.st_mtime_ns}"]
    if not path.is_dir():
        return [f"{path}:-"]
    out = []
    for p in sorted(path.glob(pattern)):
        if p.is_file():
            st = p.stat()
            out.append(f"{p.name}:{st.st_size}:{st.st_mtime_ns}")
    return out


def fingerprint() -> str:
    """A hash over the size and mtime of every input file; changes when any input changes."""
    d, c = config.DERIVED, config.CACHE
    parts = [f"schema={SCHEMA}", f"window={config.window_start()}"]
    for path, pat in (
        (d / "rollout_facts", "r*.jsonl.zst"), (d / "entry", "r*_u*.json"), (d / "consensus_wrong.json", "*"),
        (d / "test_rows", "r*.json"), (d / "train_rows", "r*.json"), (d / "catalog", "*.json"),
        (c / "public/rounds", "r*/*.json"), (c / config.WITHDRAWN, "*"), (c / config.RETIRED_TASKS, "*"),
        (c / "public/pool/active", "*.json"), (c / "public/irt", "*.json"), (c / config.GEN_ACCEPTED, "*"),
        (config.AUDIT_DIR, "*.json"), (fulltext.full_root() / "index.json", "*"), (judge_run.questions_path(), "*"),
        (judge_topics.tags_path(), "*"), (config.DERIVED / "judge_screen.json", "*"),
        (config.DERIVED / "judge_jev_causes.json", "*"),
        (d / "batch", "r*.json"), (c / config.PARAMS_DIR_REL, "*.json"),  # keyreach: crowned files, drift cap
    ):
        parts += _stat_entries(path, pat)
    return hashlib.blake2b("\n".join(parts).encode(), digest_size=16).hexdigest()


# ---------------------------------------------------------------------------------------------------------
# Building the cards


def _review_flag(outcome: str, ans: str | None, key: str) -> tuple[bool | None, str | None]:
    """key_match and review_flag of an answer known only by its outcome letter and raw boxed text."""
    if ans is None:
        return None, None
    a, k = rollouts.norm_answer(ans), rollouts.norm_answer(key)
    if a is None or k is None:
        return None, None
    match = rollouts.canon_match(a, k)
    if outcome == "P" and not match:
        return match, "clear_false_pass" if rollouts.clear_false_pass_canon(a, k, key, ans) else "pass_needs_review"
    if outcome == "F" and match:
        return match, "fail_looks_right"
    return match, None


def _full_rel(path: Path) -> str:
    return path.relative_to(config.DIST / "data").as_posix()


def _full_item(path: Path) -> dict | None:
    try:
        return fulltext.read_item(path)
    except (OSError, ValueError):
        return None


def collect_answers(cat_keys: dict[str, str]) -> tuple[dict[str, list[QuestionAnswer]], list[int]]:
    """Every stored answer by question id, and the transcript rounds."""
    out: dict[str, list[QuestionAnswer]] = defaultdict(list)
    rounds = rollouts.facts_rounds()
    for n in rounds:
        kept = {role: fulltext.has_marker(n, role) for role in ("head", "winner")}
        for f in rollouts.read_facts(n):
            full = fulltext.answer_path(n, f.role, f.qid, f.sample) if kept[f.role] else None
            extracted = f.extracted
            if extracted is not None and len(extracted) >= rollouts.ANSWER_MAX and full is not None:
                item = _full_item(full)  # the facts keep 120 characters; the full-text file keeps all of it
                if item is not None:
                    extracted = rollouts.boxed_inner(item.get("extracted"))
            out[f.qid].append(QuestionAnswer(
                round=n, role=f.role, sample=f.sample, outcome=f.outcome, tokens=f.tokens, chars=f.chars,
                extracted=extracted, key_match=f.key_match, review_flag=f.review_flag,
                full=_full_rel(full) if full is not None else None,
            ))
    for p in sorted((config.DERIVED / "entry").glob("r*_u*.json")):
        s = EntryShard.model_validate_json(p.read_bytes())
        kept = fulltext.has_marker(s.round, fulltext.entry_kind(s.uid))
        seen: set[str] = set()
        for q in s.questions:
            if q.qid in seen:
                continue
            seen.add(q.qid)
            full = fulltext.entry_path(s.round, s.uid, q.qid) if kept else None
            chars, extracted = q.entry_chars, q.entry_answer
            if full is not None and (not chars or (extracted and len(extracted) >= 120)):
                item = _full_item(full)
                if item is not None:
                    chars = int(item.get("chars") or 0)
                    extracted = rollouts.boxed_inner(item.get("extracted"))
            km, flag = _review_flag(q.entry_outcome, extracted, q.key or cat_keys.get(q.qid, ""))
            out[q.qid].append(QuestionAnswer(
                round=s.round, role="entry", uid=s.uid, sample=0, outcome=q.entry_outcome, tokens=q.entry_tokens,
                chars=chars, extracted=extracted, key_match=km, review_flag=flag,
                full=_full_rel(full) if full is not None else None,
            ))
    for answers in out.values():
        answers.sort(key=lambda a: (-a.round, ROLE_ORDER[a.role], a.uid or 0, a.sample))
    return out, rounds


class _Fallback(BaseModel):
    text: str = ""
    key: str = ""


def _shard_ids() -> tuple[set[str], dict[str, _Fallback]]:
    """Question ids named by any example or entry shard, with text and key to fall back on."""
    ids: set[str] = set()
    fb: dict[str, _Fallback] = {}
    for sub in ("test_rows", "train_rows"):
        for p in sorted((config.DERIVED / sub).glob("r*.json")):
            s = Shard.model_validate_json(p.read_bytes())
            for qid, card in s.questions.items():
                ids.add(qid)
                fb.setdefault(qid, _Fallback(text=card.text, key=card.key))
            ids.update(r.qid for r in s.test_rows)
            ids.update(r.qid for r in s.train_rows if r.qid)
    for p in sorted((config.DERIVED / "entry").glob("r*_u*.json")):
        s = EntryShard.model_validate_json(p.read_bytes())
        for q in s.questions:
            ids.add(q.qid)
            fb.setdefault(q.qid, _Fallback(text=q.text, key=q.key))
    return ids, fb


def build_cards() -> list[QuestionFile]:
    """Every card: all catalog questions plus any id drawn or shown elsewhere."""
    cat = catalog_mod.load_catalog()
    window = store.rounds()

    # Rounds drawn, head pass counts
    drawn: dict[str, list[QuestionRound]] = defaultdict(list)
    head_pass: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for n in window:
        d = store.draw(n)
        if d is None:
            continue
        anchors = set(d.anchor_positions)
        win = d.winner or (d.entries.get(d.winner_queue_pos) if d.winner_queue_pos is not None else None) or ""
        firsts: set[str] = set()
        for pos, t in enumerate(d.task_ids):
            letters = "".join(s[pos] for s in d.head if pos < len(s))
            hp = head_pass[t]
            hp[0] += letters.count("P")
            hp[1] += sum(ch in HEAD_ROLLOUT_LETTERS for ch in letters)
            if t in firsts:
                continue
            firsts.add(t)
            drawn[t].append(QuestionRound(round=n, anchor=pos in anchors, head=letters,
                                          winner=win[pos] if pos < len(win) else ""))

    # Crowns that trained on it
    trained_by: dict[str, list[int]] = defaultdict(list)
    for n in store.batch_rounds():
        b = store.batch(n)
        if b is not None:
            for t in catalog_mod.batch_prompt_ids(b, cat):
                trained_by[t].append(n)

    # Pool state
    latest_pool: frozenset[str] = frozenset()
    ever: set[str] = set()
    irt = None
    for n in window:
        act = store.active(n)
        if act:
            ever |= act
            latest_pool = act
        irt = store.irt_for_round(n) or irt
        for x in (store.round(n).get("pool") or {}).get("retired") or []:
            if isinstance(x, dict) and x.get("id"):
                ever.add(x["id"])
    ever |= {x["id"] for x in store.retired_tasks() if isinstance(x, dict) and x.get("id")}
    wd = store.withdrawn()
    audit = {a.id: a for a in store.audit_rows()}
    consensus = {}
    cpath = config.DERIVED / "consensus_wrong.json"
    if cpath.exists():
        cw_rows = [ConsensusWrong.model_validate(x) for x in orjson.loads(cpath.read_bytes())]
        consensus = {x.qid: x for x in keyreach.enrich(cw_rows)}

    cat_keys = {q.id: q.answer for q in cat.values()}
    answers, transcript_rounds = collect_answers(cat_keys)
    shard_ids, fallback = _shard_ids()
    llm = judge_run.load_question_verdicts()
    llm_topics = judge_topics.load_tags()
    llm_screen = judge_jev.load_screen()
    llm_causes = judge_jev.load_causes()
    records = firstpass.records()  # every model's record over the window, by the round indexes' rule

    ids = set(cat_keys) | set(drawn) | set(trained_by) | set(consensus) | set(audit) | set(answers) | shard_ids
    cards = []
    for qid in sorted(ids):
        q = cat.get(qid)
        a = audit.get(qid)
        fb = fallback.get(qid, _Fallback())
        text = (q.problem if q else "") or (a.problem if a else "") or fb.text
        key = (q.answer if q else "") or (a.key if a else "") or fb.key
        if not key:
            key = next((x.key for x in [consensus.get(qid)] if x), "")
        w = wd.get(qid)
        state = ("in use" if qid in latest_pool else "withdrawn" if w is not None
                 else "retired" if qid in ever else "never in the pool")
        hp = head_pass.get(qid, [0, 0])
        rec = records.get(qid) or firstpass.Record()
        cards.append(QuestionFile(
            id=qid, group=source_group(qid), origin_dataset=q.origin_dataset if q else None,
            submitter_family=generator.family_of(q.submitter_hotkey) if q else None,
            text=text, key=key, state=state,
            withdrawn_reason=w.reason if w else (q.withdrawn_reason if q else None),
            withdrawn_at=(w.added_at if w else None) or (q.withdrawn_at if q else None),
            audit_verdict=a.final_verdict if a else None, audit_reason=(a.reason or None) if a else None,
            predicted_pass=metrics_batch.predicted_pass(irt, qid),
            head_passes=hp[0], head_rollouts=hp[1],
            rounds=drawn.get(qid, []), trained_by=sorted(trained_by.get(qid, [])),
            consensus=consensus.get(qid), answers=answers.get(qid, []), transcript_rounds=transcript_rounds,
            llm_verdict=llm.get(qid), llm_topic=llm_topics.get(qid), llm_screen=llm_screen.get(qid),
            llm_cause=llm_causes.get(qid),
            tried_all=rec.tried, passed_all=rec.passed, first_pass=rec.first,
        ))
    return cards


# ---------------------------------------------------------------------------------------------------------
# Writing


def _atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(".tmp-" + path.name)
    tmp.write_bytes(data)
    os.replace(tmp, path)


def _load_state() -> QState:
    p = state_path()
    if not p.exists() or not (q_root() / "index.json").exists():
        return QState()  # without the served index the cards may be gone: rewrite them
    try:
        return QState.model_validate_json(p.read_bytes())
    except ValueError:
        return QState()


def derive(force: bool = False) -> QReport:
    """Write the cards whose bytes changed; nothing at all when no input changed since the last run."""
    t0 = time.monotonic()
    fp = fingerprint()
    st = QState() if force else _load_state()
    if st.fingerprint == fp and not force:
        idx = QIndex.model_validate_json((q_root() / "index.json").read_bytes())
        return QReport(cards=idx.cards, with_answers=idx.with_answers, bytes=idx.bytes,
                       seconds=time.monotonic() - t0, skipped=True)
    rep = QReport()
    hashes: dict[str, str] = {}
    for card in build_cards():
        data = card.model_dump_json().encode()
        h = hashlib.blake2b(data, digest_size=12).hexdigest()
        hashes[card.id] = h
        rep.cards += 1
        rep.bytes += len(data)
        rep.with_answers += bool(card.answers)
        if st.hashes.get(card.id) != h:
            _atomic(card_path(card.id), data)
            rep.written += 1
    if rep.written or not (q_root() / "index.json").exists():
        idx = QIndex(generated_at=int(time.time()), cards=rep.cards, with_answers=rep.with_answers, bytes=rep.bytes)
        _atomic(q_root() / "index.json", idx.model_dump_json().encode())
    _atomic(state_path(), QState(fingerprint=fp, hashes=hashes).model_dump_json().encode())
    rep.seconds = time.monotonic() - t0
    return rep


def summary(rep: QReport) -> str:
    if rep.skipped:
        return f"question cards: nothing changed ({rep.cards:,} cards, {rep.seconds:.2f} s)"
    return (f"question cards: {rep.written:,} written of {rep.cards:,} ({rep.with_answers:,} with answers), "
            f"{rep.bytes / 1e6:.1f} MB, {rep.seconds:.1f} s")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python3 -m affinewatch.questions", description=__doc__.splitlines()[0])
    ap.add_argument("--force", action="store_true", help="rebuild and rewrite every card")
    a = ap.parse_args(argv)
    print(summary(derive(a.force)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
