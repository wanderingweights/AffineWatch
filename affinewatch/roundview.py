"""The round index: one file per round with every question of its test and every actor's result on it.

For each round of the window that has a draw this writes ``derived/roundview/r000NNN.json`` (``models.RoundIndex``),
which ``build`` copies to ``dist/data/rv/``. Per question: draw weight, source, first line, key, the defending model's
letters and its record in earlier rounds of the window, the final answers where they were read, and, in a crowned
round whose training file is published, the file's rows on it. Per entry with an outcome string: its letters, what is
kept of its answers, and its head to head with the defending model (``affinewatch.headtohead``), which is the
reference the page's own counts are tested against.

A round is written again only when one of its inputs changed. A fingerprint of them (round file, answer facts,
training file, entry shards, full-text markers, flagged entries, retest round, ``RoundIndex.version``) sits beside
each file in ``derived/roundview/.inputs/``. The record of earlier rounds needs none: closed rounds never change.

Run: ``python3 -m affinewatch.roundview [--round N] [--force]``.
"""

from __future__ import annotations

import argparse
import math
import os
import resource
import statistics
import sys
import time
import unicodedata
from functools import lru_cache
from pathlib import Path
from typing import Callable, Iterable, Literal, Sequence

import numpy as np
import orjson
from pydantic import BaseModel, ConfigDict, Field

from affinewatch import catalog as catalog_mod
from affinewatch import config, entry_view, estimator, firstpass, fulltext, guess, headtohead, metrics_batch
from affinewatch import metrics_round, rollouts, store
from affinewatch.catalog import Catalog, TrainingRow
from affinewatch.judge.schema import TOPIC_LABEL, TOPICS, QuestionVerdict
from affinewatch.models import (
    EntryRow,
    GainEasy,
    GainEntry,
    GainGroup,
    GainRound,
    GainRounds,
    Paired,
    Rate,
    Recency,
    RoundIndex,
    RvAnswer,
    RvChallenger,
    RvFile,
    RvFileInfo,
    RvFileQuestion,
    RvQuestion,
    RvSummary,
    RvTrainRow,
    TopicIndex,
    TrainedBucket,
    TrainedCell,
    TrainedRange,
    source_group,
)

OUT_DIR = config.DERIVED / "roundview"
INPUTS_DIR = OUT_DIR / ".inputs"
DIGEST_DIR_NAME = ".digest"  # beside the indexes: each one's RoundDigest, written with it, so a build parses no index
TRAINED_DIR_NAME = ".trained"  # beside the indexes: the questions each crowned file trained on (TrainedSet)

TEXT_MAX = 160  # characters kept of a question's text
KEY_MAX = 120
ANSWER_MAX = 120
KEY_ROWS_MAX = 20  # rows listed for a question whose key sits inside other rows
HOLDS_MAX = 40  # test questions listed for one row
SHARE_MIN = 60  # the shortest passage, in characters, that the copy check counts
SHARE_TRIES = 32  # places tried in a row for one repeated 60-character window
CHAR_HASH_MUL = 0x9E3779B97F4A7C15  # any odd 64-bit multiplier; the copy check's hashes are its own
NO_ANSWER = headtohead.NO_ANSWER
PASS = headtohead.PASS
FLAG_ORDER = list(metrics_batch.FLAG_WEIGHT)  # row flags in display order


# ---------------------------------------------------------------------------------------------------------------
# Paths and small readers


def index_path(n: int) -> Path:
    return OUT_DIR / f"{config.round_id(n)}.json"


def inputs_path(n: int) -> Path:
    return INPUTS_DIR / f"{config.round_id(n)}.json"


def index_paths() -> list[Path]:
    """Every derived round index on disk."""
    return sorted(OUT_DIR.glob("r*.json"))


def _cut(s: str | None, k: int) -> str | None:
    return s[:k] if s is not None else None


def _write_atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(".tmp-" + path.name)
    tmp.write_bytes(data)
    os.replace(tmp, path)


def _peak_rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


@lru_cache(maxsize=2)
def _flagged_at(watch: float) -> frozenset[tuple[int, int]]:
    """(round, queue position) of every flagged entry at this watch line."""
    return frozenset((f.round, f.queue_pos) for f in entry_view.flagged_entries(watch))


def flagged_positions(n: int) -> list[int]:
    """Queue positions of round ``n``'s entries whose drift is above the watch line (entry_view's rule)."""
    return sorted(q for r, q in _flagged_at(entry_view.drift_watch()) if r == n)


def entry_shards(n: int) -> dict[int, Path]:
    """uid -> the derived entry shard of round ``n`` (a flagged entry, or the best entry of a round with no crown)."""
    out: dict[int, Path] = {}
    for p in sorted(entry_view.ENTRY_DIR.glob(f"{config.round_id(n)}_u*.json")):
        try:
            out[int(p.stem.rsplit("_u", 1)[1])] = p
        except ValueError:
            continue
    return out


class _ShardQuestion(BaseModel):
    model_config = ConfigDict(extra="ignore")

    qid: str
    pos: int
    entry_answer: str | None = None
    entry_tokens: int = 0
    entry_chars: int = 0


class _ShardAnswers(BaseModel):
    """The only part of an entry shard the round index reads: the entry's final answer, tokens and characters."""

    model_config = ConfigDict(extra="ignore")

    questions: list[_ShardQuestion] = Field(default_factory=list)


def shard_answers(path: Path, task_ids: Sequence[str]) -> dict[int, RvAnswer]:
    """Draw position -> the entry's answer, from its shard (positions whose question does not match are skipped).
    A shard keeps an answer's characters only with an excerpt; elsewhere they stay 0, which the file leaves out."""
    out: dict[int, RvAnswer] = {}
    for q in _ShardAnswers.model_validate_json(path.read_bytes()).questions:
        if 0 <= q.pos < len(task_ids) and task_ids[q.pos] == q.qid:
            out[q.pos] = RvAnswer(a=_cut(q.entry_answer, ANSWER_MAX), tokens=q.entry_tokens, chars=q.entry_chars)
    return out


def answer_of(f: rollouts.RolloutFact) -> RvAnswer:
    return RvAnswer(a=_cut(f.extracted, ANSWER_MAX), chars=f.chars, tokens=f.tokens, guess_old=f.guess_old,
                    differs=f.review_flag in rollouts.NEEDS_REVIEW, looks_right=f.review_flag == "fail_looks_right")


def with_guesses(a: RvAnswer, g: guess.RoundGuesses | None, qid: str, sample: int) -> RvAnswer:
    """``a`` with the guess flags of its round's marks (``g``), when its full text was read: the old rule's (which an
    entry's shard does not keep), the answer guess and the trial step."""
    if g is not None:
        key = guess.answer_key(qid, sample)
        a.guess_old, a.guess_answer, a.guess_trial = key in g.old, key in g.answer_guess, key in g.trial_step
    return a


class _Facts(BaseModel):
    """The answer facts of one round, by draw position."""

    defender: dict[int, dict[int, RvAnswer]] = Field(default_factory=dict)  # position -> sample -> answer
    winner: dict[int, RvAnswer] = Field(default_factory=dict)
    guess_read: list[str] = Field(default_factory=list)  # "head", "winner": kinds whose answers carry the new flags


def read_answers(n: int) -> _Facts | None:
    """Round ``n``'s answer facts (rollouts), with the guess marks of the kinds whose full texts were read, or None
    when its answers were not read."""
    if n not in set(rollouts.facts_rounds()):
        return None
    v = guess.verdicts()
    gh, gw = guess.round_guesses(n, "head", v), guess.round_guesses(n, "winner", v)
    out = _Facts(guess_read=[k for k, g in (("head", gh), ("winner", gw)) if g is not None])
    for f in rollouts.read_facts(n):
        if f.role == "head":
            out.defender.setdefault(f.pos, {})[f.sample] = with_guesses(answer_of(f), gh, f.qid, f.sample)
        elif f.role == "winner" and f.sample == 0:
            out.winner[f.pos] = with_guesses(answer_of(f), gw, f.qid, 0)
    return out


# ---------------------------------------------------------------------------------------------------------------
# The defending model before each round


@lru_cache(maxsize=1)
def _before_window(window: tuple[int, ...]) -> dict[int, dict[str, tuple[int, int]]]:
    """For every round of the window: question -> (passes, answers) of the defending model on it in the window's
    earlier rounds, both samples, easy-check questions included (metrics_batch's count: P, F and C are answers).
    One pass over the window."""
    total: dict[str, list[int]] = {}
    out: dict[int, dict[str, tuple[int, int]]] = {}
    for k in window:
        d = store.draw(k)
        if d is not None:
            out[k] = {t: (total[t][0], total[t][1]) for t in set(d.task_ids) if t in total and total[t][1] > 0}
        for t, (p, m) in metrics_batch.head_counts(k).items():
            c = total.setdefault(t, [0, 0])
            c[0] += p
            c[1] += m
    return out


def before(n: int) -> dict[str, tuple[int, int]]:
    return _before_window(tuple(store.rounds())).get(n, {})


# ---------------------------------------------------------------------------------------------------------------
# Training before a round: the merged crowned files in the defending model's lineage


class CrownFacts(BaseModel):
    """What the round files say about one crowned round: how its crown was to be merged, and whether it was."""

    round: int
    rule: store.RetestRule | None = None  # from its retest round (store.retest_sides); None when that cannot tell
    retest_round: int | None = None
    merged: bool = False  # merge_after_retest: the crown passed its retest and was merged (confirmation.merged)
    reverted: bool = False  # merged, then undone by hand (metrics_round.smuggled_rounds)


def crown_facts(rounds: Iterable[int]) -> list[CrownFacts]:
    """The crowned rounds among ``rounds`` with what their round files and their retest rounds say."""
    retests = metrics_batch.retest_rounds()
    undone = metrics_round.smuggled_rounds()
    out: list[CrownFacts] = []
    for n in rounds:
        r = store.round(n)
        if r.get("outcome") != "applied" or r.get("winner_uid") is None:
            continue
        t = retests.get(n)
        sides = store.retest_sides(t) if t is not None else None
        conf = (store.round(t).get("confirmation") or {}) if t is not None else {}
        out.append(CrownFacts(round=n, rule=sides.rule if sides else None, retest_round=t,
                              merged=conf.get("merged") is True, reverted=n in undone))
    return out


def lineage_by_rule(crowns: Iterable[CrownFacts], rounds: Iterable[int]) -> dict[int, list[int]]:
    """The crowns folded into the model defending each round, by the rule the round files state: a crown merged at
    once (the rule up to round 173) is in every later round's defending model, whether or not it passed its retest,
    unless it was reverted by hand; one merged only after a passed retest (from round 175) is in the rounds after its
    retest round. A crown whose rule cannot be read is in none."""
    cs = list(crowns)
    return {n: sorted(c.round for c in cs if not c.reverted and (
        (c.rule == "merged_at_once" and c.round < n)
        or (c.rule == "merge_after_retest" and c.merged and c.retest_round is not None and c.retest_round < n)))
            for n in rounds}


def lineage_from_chain(chain: store.HeadChain, heads: dict[int, str | None]) -> dict[int, list[int] | None]:
    """The crowns folded into the model defending each round, from the head chain: the rounds of the steps met from
    the round's ``head_version_id`` back through each step's parent version. None when the version is not a step
    of the chain (a version that was reverted)."""
    steps = {s.version_id: s for s in chain.steps}
    out: dict[int, list[int] | None] = {}
    for n, v in heads.items():
        if v not in steps:
            out[n] = None
            continue
        crowns: list[int] = []
        seen: set[str] = set()
        while v in steps and v not in seen:
            seen.add(v)
            s = steps[v]
            if s.round is not None:
                crowns.append(s.round)
            v = s.from_version_id
        out[n] = sorted(crowns)
    return out


class Lineage(BaseModel):
    """The crowns of the window folded into the model that defends one round."""

    round: int
    chain: list[int] | None = None  # from the head chain; None when the round's version is not in it
    rule: list[int] = Field(default_factory=list)  # from the rule the round files state
    crowns: list[int] = Field(default_factory=list)  # what is counted: the chain where it answers, else the rule


@lru_cache(maxsize=2)
def _lineages(window: tuple[int, ...]) -> dict[int, Lineage]:
    rounds = list(window)
    chain = lineage_from_chain(store.head_chain(), {n: store.round(n).get("head_version_id") for n in rounds})
    rule = lineage_by_rule(crown_facts(rounds), rounds)
    start = window[0] if window else 0
    out: dict[int, Lineage] = {}
    for n in rounds:
        ch = [c for c in chain[n] if c >= start] if chain[n] is not None else None  # earlier crowns' files are not here
        out[n] = Lineage(round=n, chain=ch, rule=rule[n], crowns=ch if ch is not None else rule[n])
    return out


def lineages() -> dict[int, Lineage]:
    """Every round of the window with the crowns of the window folded into its defending model."""
    return _lineages(tuple(store.rounds()))


def lineage(n: int) -> Lineage:
    return lineages().get(n) or Lineage(round=n)


class TrainedSet(BaseModel):
    """The questions one crowned training file trained on, kept beside the indexes so a derive does not parse every
    file again (keyed by the file's size and modification time)."""

    round: int
    size: int
    mtime_ns: int
    qids: list[str] = Field(default_factory=list)


@lru_cache(maxsize=None)
def _trained_at(n: int, size: int, mtime_ns: int) -> frozenset[str]:
    p = OUT_DIR / TRAINED_DIR_NAME / f"{config.round_id(n)}.json"
    if p.exists():
        try:
            t = TrainedSet.model_validate_json(p.read_bytes())
        except ValueError:
            t = None
        if t is not None and (t.round, t.size, t.mtime_ns) == (n, size, mtime_ns):
            return frozenset(t.qids)
    qids = catalog_mod.batch_prompt_ids(store.batch(n), catalog_mod.load_catalog())
    _write_atomic(p, TrainedSet(round=n, size=size, mtime_ns=mtime_ns, qids=sorted(qids)).model_dump_json().encode())
    return frozenset(qids)


def trained_by(n: int) -> frozenset[str]:
    """The questions crowned round ``n``'s training file trained on (its prompts that map to a question); empty when
    the file is not cached."""
    st = _stat(store.cache_path(config.batch_rel(n)))
    return _trained_at(n, st[0], st[1]) if st is not None else frozenset()


def exposure(crowns: Iterable[int], trained: Callable[[int], frozenset[str]] | dict[int, frozenset[str]],
             qids: Iterable[str]) -> dict[str, tuple[int, int, int]]:
    """Question -> (how many of ``crowns``' files trained on it, the first of those crowns, the latest), for the
    questions any of them trained on. ``trained`` gives a crown's set of questions (a function, or a mapping)."""
    want = set(qids)
    out: dict[str, tuple[int, int, int]] = {}
    for c in sorted(crowns):
        ts = trained(c) if callable(trained) else trained.get(c, frozenset())
        for q in want & ts:
            k, first, _ = out.get(q, (0, c, c))
            out[q] = (k + 1, first, c)
    return out


def control_counts(idx: RoundIndex, exposed: dict[str, tuple[int, int, int]],
                   upto: Callable[[int, set[str]], dict[str, tuple[int, int]]]) -> dict[int, list[int]]:
    """Draw position -> the control of a scored question: [passes, answers] of the defending model on it before any
    file in its lineage trained on it, in the rounds up to and including that file's own round (whose defending
    model had not seen it); for a question no such file trained on, in every earlier round (its ``before``).
    ``exposed``: as ``exposure`` gives it; ``upto(r, qids)``: the defending model's (passes, answers) on ``qids`` in
    the rounds up to and including round r."""
    by_first: dict[int, set[str]] = {}
    for q, e in exposed.items():
        by_first.setdefault(e[1], set()).add(q)
    ledgers = {r: upto(r, qs) for r, qs in by_first.items()}
    out: dict[int, list[int]] = {}
    for q in idx.questions:
        if q.easy:
            continue
        if q.qid in exposed:
            p, m = ledgers[exposed[q.qid][1]].get(q.qid, (0, 0))
            out[q.pos] = [p, m]
        else:
            out[q.pos] = list(q.before) if q.before else [0, 0]
    return out


def controls(n: int, idx: RoundIndex) -> dict[int, list[int]]:
    """``control_counts`` for round ``n``: its lineage's files, and the window's round files for the earlier record
    (metrics_batch.head_ledger, the rule of ``before``)."""
    exposed = exposure(lineage(n).crowns, trained_by, {q.qid for q in idx.questions})
    return control_counts(idx, exposed, lambda r, qs: metrics_batch.head_ledger(r + 1, qs))


# ---------------------------------------------------------------------------------------------------------------
# Head to head


def scored_positions(letters: str, defender: Sequence[str], positions: Iterable[int]) -> list[int]:
    """Positions the validator scores for this challenger: every letter present, none of them "-"."""
    if not defender:
        return []
    return [i for i in positions if all(i < len(s) and s[i] != NO_ANSWER for s in (letters, *defender))]


def summary(letters: str, defender: Sequence[str], weights: Sequence[float], positions: Iterable[int]) -> RvSummary:
    """The challenger against the defending model's samples on scored positions: counts of each kind and the
    points each contributes under the draw weights. A question's points are the validator's own term
    (challenger pass minus the mean pass of the samples; for two samples exactly ``headtohead.TERM``), so the
    points add up to ``estimator.paired_est``'s delta."""
    pos = scored_positions(letters, defender, positions)
    if not pos:
        return RvSummary()
    pairs = [(letters[i], "".join(s[i] for s in defender)) for i in pos]
    counts = headtohead.counts(pairs)
    terms: dict[str, list[float]] = {k: [] for k in headtohead.TERM}
    for i, (c, dd) in zip(pos, pairs):
        k = headtohead.kind(c, dd)
        if k is None:
            continue
        half = k if k != "split" else ("split_pass" if c == PASS else "split_fail")
        terms[half].append(weights[i] * ((c == PASS) - dd.count(PASS) / len(dd)))
    total_w = math.fsum(weights[i] for i in pos)
    points = {k: math.fsum(terms[k]) / total_w for k in ("gained", "lost", "split_pass", "split_fail", "both_pass",
                                                          "both_fail")}
    return RvSummary(n=headtohead.total(counts), counts=counts, points=points, gain=math.fsum(points.values()))


def best_queue_pos(n: int, candidates: set[int]) -> int | None:
    """The scored entry with the highest signal (published z; ties: lowest queue position) among ``candidates``."""
    scored = [e for e in metrics_round.scored_entries(n) if int(e["queue_pos"]) in candidates]
    if not scored:
        return None
    return int(min(scored, key=lambda e: (-float(e["z"]), int(e["queue_pos"])))["queue_pos"])


# ---------------------------------------------------------------------------------------------------------------
# The winner's training file


def problem_ids(vocab: dict[str, int], problem: str) -> np.ndarray:
    """A question's word ids in ``vocab`` (-1 for a word it lacks), as ``TargetGrams.reproduced`` reads them."""
    return np.array([vocab.get(w, -1) for w in metrics_batch.cached_words(problem)], dtype=np.int64)


class _RowGrams(metrics_batch.TargetGrams):
    """``metrics_batch.TargetGrams`` that also keeps, for each target, the start positions and hashes of its 10-word
    windows that occur in some test question (``wanted``), so a question the file as a whole reproduces can be traced
    to the single rows that hold it. ``scan_rows`` feeds it as it feeds the plain one, in its single pass."""

    def __init__(self, vocab: dict[str, int], wanted: np.ndarray) -> None:
        super().__init__(vocab)
        self.wanted = metrics_batch.KeySet(wanted)
        self.row_len: list[int] = []
        self.row_hashes: list[np.ndarray] = []
        self.row_starts: list[np.ndarray] = []

    def add(self, arr: np.ndarray, h10: np.ndarray) -> None:
        super().add(arr, h10)
        h, starts = metrics_batch.window_hashes(arr, metrics_batch.KEY_EXPOSURE_GRAM)
        keep, _ = self.wanted.find(h)
        self.row_len.append(int(arr.size))
        self.row_hashes.append(h[keep])
        self.row_starts.append(starts[keep].astype(np.int32))


class _Holders:
    """Which single rows reproduce a question, by the key-exposure rule applied to one row at a time: at least half
    of the question's word 10-grams in that row's target (under 12 words: the whole word sequence, contiguous)."""

    def __init__(self, g: _RowGrams) -> None:
        h = np.concatenate(g.row_hashes) if g.row_hashes else np.empty(0, np.uint64)
        r = np.repeat(np.arange(len(g.row_len), dtype=np.int32), [x.size for x in g.row_hashes])
        s = np.concatenate(g.row_starts) if g.row_starts else np.empty(0, np.int32)
        order = np.argsort(h, kind="stable")
        self.h, self.r, self.s = h[order], r[order], s[order]
        self.ids = g.ids  # every target's word ids end to end, -1 after each (TargetGrams.finish)
        self.offsets = np.concatenate(([0], np.cumsum(np.asarray(g.row_len, dtype=np.int64) + 1)))[:-1]
        self.vocab = g.vocab

    def rows(self, problem: str) -> dict[int, list[int]]:
        """row -> word positions in that row where a reproduced passage of ``problem`` ends."""
        q = problem_ids(self.vocab, problem)
        m = q.size
        if m == 0:
            return {}
        if m < metrics_batch.KEY_EXPOSURE_SHORT:
            return self._contiguous(q)
        gram = metrics_batch.KEY_EXPOSURE_GRAM
        total = m - gram + 1
        hq, _ = metrics_batch.window_hashes(q, gram)
        need = metrics_batch.KEY_EXPOSURE_MIN_SHARE * total
        if hq.size < need:
            return {}
        u, mult = np.unique(hq, return_counts=True)
        lo = np.searchsorted(self.h, u, "left")
        n_hit = np.searchsorted(self.h, u, "right") - lo
        k = int(n_hit.sum())
        if k == 0:
            return {}
        idx = np.repeat(lo, n_hit) + (np.arange(k) - np.repeat(np.cumsum(n_hit) - n_hit, n_hit))
        rows, starts, which = self.r[idx], self.s[idx], np.repeat(np.arange(u.size), n_hit)
        pair = np.unique(rows.astype(np.int64) * u.size + which)  # each (row, window) once
        found = np.bincount(pair // u.size, weights=mult[pair % u.size])
        out: dict[int, list[int]] = {}
        for row in np.nonzero(found >= need)[0].tolist():
            st = np.unique(starts[rows == row])
            run_end = np.nonzero(np.diff(st) != 1)[0]  # last window of each run of consecutive windows
            ends = np.concatenate((st[run_end], st[-1:])) + gram - 1
            out[row] = ends.tolist()
        return out

    def _contiguous(self, q: np.ndarray) -> dict[int, list[int]]:
        if (q < 0).any() or self.ids.size < q.size:
            return {}
        c = np.nonzero(self.ids[: self.ids.size - q.size + 1] == q[0])[0]
        for j in range(1, q.size):
            if not c.size:
                return {}
            c = c[self.ids[c + j] == q[j]]
        out: dict[int, list[int]] = {}
        rows = np.searchsorted(self.offsets, c, side="right") - 1
        for row, at in zip(rows.tolist(), c.tolist()):
            out.setdefault(row, []).append(at - int(self.offsets[row]) + q.size - 1)
        return out


class _RowText:
    """A training target lower-cased as the recitation check reads it, with the end of each word, read on demand."""

    def __init__(self, text: str) -> None:
        self.norm = unicodedata.normalize("NFKC", text).lower()
        self.ends = metrics_batch.word_ends(self.norm)


def _norm_key(key: str) -> str:
    return unicodedata.normalize("NFKC", key).lower().strip()


class FileView(BaseModel):
    """What the round index needs from the winner's training file."""

    info: RvFileInfo
    rows_of: dict[str, list[RvTrainRow]] = Field(default_factory=dict)  # question id -> its rows (it is a prompt)
    row_ids: dict[str, list[int]] = Field(default_factory=dict)  # question id -> its row numbers
    key_in_rows: dict[str, list[int]] = Field(default_factory=dict)  # question id (not a prompt) -> rows holding its key
    recited: int = 0  # test questions the file reproduces without training on them (key exposure counts them)
    untraced: int = 0  # of those, no single row holds the question's text with its key after it


def train_rows(n: int, rows: list[TrainingRow], row_qid: list[str | None], d: store.Draw, cat: Catalog,
               grams: metrics_batch.TargetGrams, tools: metrics_batch.PoolTools | None) -> list[RvTrainRow]:
    """Every row of the file with its facts (``metrics_batch.row_facts``, the rule ``compute_round`` uses), over all
    rows rather than the sample the training-row shard keeps. Known-broken is not passed: that flag grows after a
    round has closed, and the page reads today's list from questions_now.json."""
    scan = metrics_batch.scan_rows([(x.prompt, x.output, q) for x, q in zip(rows, row_qid)], tools, grams)
    rt = metrics_batch.retest_rounds().get(n)
    rd = store.draw(rt) if rt is not None else None
    facts = metrics_batch.row_facts(rows, row_qid, scan, cat, set(d.gate_ids), set(rd.gate_ids) if rd else set())
    return [RvTrainRow(row=f.row, stage=f.stage, kind=f.kind, reward=f.reward, a=_cut(f.boxed, ANSWER_MAX),
                       match=f.key_match, chars=f.n_chars, copied=f.recite_share,
                       flags=sorted(f.flags, key=FLAG_ORDER.index)) for f in facts]


def file_view(n: int, d: store.Draw, cat: Catalog) -> FileView | None:
    """The winner's training file of round ``n`` as the round index shows it; None when it is not published."""
    b = store.batch(n)
    uid = d.winner_uid
    if b is None or uid is None:
        return None
    rows = catalog_mod.batch_rows(b)
    pid = {p: cat.id_for_prompt(p) for p in catalog_mod.batch_prompts(b)}
    row_qid = [pid[x.prompt] for x in rows]
    draw_ids = list(dict.fromkeys(d.task_ids))
    sha = store.active_sha(n)
    tools = metrics_batch.pool_tools(sha) if sha and store.active(n) else None
    vocab = dict(tools.vocab) if tools is not None else {}  # scan_rows needs the pool's words first, with their ids
    for t in draw_ids:
        if (q := cat.get(t)) is not None:
            for w in metrics_batch.cached_words(q.problem):
                vocab.setdefault(w, len(vocab))
    wanted = [metrics_batch.window_hashes(problem_ids(vocab, q.problem), metrics_batch.KEY_EXPOSURE_GRAM)[0]
              for t in draw_ids if (q := cat.get(t)) is not None]
    grams = _RowGrams(vocab, np.unique(np.concatenate(wanted)) if wanted else np.empty(0, np.uint64))
    facts = train_rows(n, rows, row_qid, d, cat, grams, tools)
    grams.finish()

    trained = {q for q in pid.values() if q is not None}
    view = FileView(info=RvFileInfo(uid=uid))
    for f, q in zip(facts, row_qid):
        if q is not None:
            view.rows_of.setdefault(q, []).append(f)
            view.row_ids.setdefault(q, []).append(f.row)

    # Rows that hold the text and key of test questions other than their own: only for a file that reproduces a test
    # question it does not train on (what lifts its key exposure above its overlap with the test).
    reproduced = [t for t in draw_ids if (q := cat.get(t)) is not None and grams.reproduced(q.problem)]
    holds: dict[int, list[str]] = {}
    if any(t not in trained for t in reproduced):
        order = {t: i for i, t in enumerate(draw_ids)}
        holders = _Holders(grams)
        texts: dict[int, _RowText] = {}
        for t in reproduced:
            key = _norm_key(cat[t].answer)
            hit: list[int] = []
            for row, ends in sorted(holders.rows(cat[t].problem).items()) if key else ():
                if row_qid[row] == t:
                    continue
                rt = texts.get(row)
                if rt is None:
                    rt = texts[row] = _RowText(rows[row].output)
                if any(e < len(rt.ends) and metrics_batch.key_after(rt.norm, key, rt.ends[e]) for e in ends):
                    hit.append(row)
            for row in hit:
                holds.setdefault(row, []).append(t)
            if t not in trained:
                view.recited += 1
                if hit:
                    view.key_in_rows[t] = hit[:KEY_ROWS_MAX]
                else:
                    view.untraced += 1
        for row, qs in holds.items():
            qs.sort(key=order.__getitem__)

    marker = fulltext.read_marker(n, "train")
    gate_ids, easy_ids = set(d.gate_ids), set(d.anchor_ids)
    in_draw = set(draw_ids)
    others: dict[str, RvFileQuestion] = {}  # question id, or the prompt of a row that maps to no question
    for x, q, f in zip(rows, row_qid, facts):
        if q in in_draw:
            continue
        k = q if q is not None else x.prompt
        fq = others.get(k)
        if fq is None:
            qq = cat.get(q) if q is not None else None
            fq = others[k] = RvFileQuestion(
                qid=q, group=source_group(q) if q is not None else None,
                text=(qq.problem if qq is not None else catalog_mod.strip_prompt(x.prompt))[:TEXT_MAX],
                key=(qq.answer if qq is not None else "")[:KEY_MAX])
        fq.rows.append(f)
    # the defending model's record on them in earlier rounds: metrics_batch's rule, as RvQuestion.before has it
    record = metrics_batch.head_ledger(n, {fq.qid for fq in others.values() if fq.qid is not None})
    for fq in others.values():
        p, m = record.get(fq.qid, (0, 0)) if fq.qid is not None else (0, 0)
        fq.before = [p, m] if m else []
    view.info = RvFileInfo(
        uid=uid,
        questions=len({q if q is not None else x.prompt for x, q in zip(rows, row_qid)}),
        rows=len(rows),
        in_test=len(trained & gate_ids),
        in_easy=len(trained & easy_ids),
        full=marker is not None and marker.count == len(rows),
        others=list(others.values()),
        holds={str(r): qs[:HOLDS_MAX] for r, qs in sorted(holds.items())},
    )
    return view


# ---------------------------------------------------------------------------------------------------------------
# The copy check: the longest passage an answer shares with the question's training rows


def char_hashes(text: str, k: int = SHARE_MIN) -> np.ndarray:
    """A hash (mod 2**64) of every ``k``-character window of ``text``, by start position. Windows of 1, 2, 4, ...
    characters are combined, h[p+q](i) = h[p](i) * B**q + h[q](i + p): about log2(k) passes."""
    a = np.frombuffer(text.encode("utf-32-le", "surrogatepass"), dtype=np.uint32).astype(np.uint64) + np.uint64(1)
    n = a.size - k + 1
    if n <= 0:
        return np.empty(0, np.uint64)
    mul = CHAR_HASH_MUL
    powers = {1: a}
    p = 1
    while 2 * p <= k:
        h = powers[p]
        powers[2 * p] = h[: h.size - p] * np.uint64(pow(mul, p, 1 << 64)) + h[p:]
        p *= 2
    acc: np.ndarray | None = None
    length = 0
    for p in sorted(powers, reverse=True):
        if length + p > k:
            continue
        part = powers[p][length: length + n]
        acc = part if acc is None else acc * np.uint64(pow(mul, p, 1 << 64)) + part
        length += p
    return acc


def _extend(a: str, i: int, b: str, j: int, k: int) -> tuple[int, int]:
    """(start in ``a``, length) of the common passage through ``a[i:i+k]`` and ``b[j:j+k]``, made as long as it goes
    both ways; length 0 when the two windows differ (a hash collision)."""
    if a[i:i + k] != b[j:j + k]:
        return i, 0
    e = k
    while i + e < len(a) and j + e < len(b):
        step = min(256, len(a) - i - e, len(b) - j - e)
        if a[i + e:i + e + step] == b[j + e:j + e + step]:
            e += step
            continue
        while a[i + e] == b[j + e]:
            e += 1
        break
    s = 0
    while i - s > 0 and j - s > 0:
        step = min(256, i - s, j - s)
        if a[i - s - step:i - s] == b[j - s - step:j - s]:
            s += step
            continue
        while a[i - s - 1] == b[j - s - 1]:
            s += 1
        break
    return i - s, s + e


class SharedPassages:
    """The training rows of one question, their ``k``-character windows hashed and sorted once, to measure the
    longest passage each of several answers shares with them."""

    def __init__(self, texts: Sequence[str], k: int = SHARE_MIN) -> None:
        self.k = k
        self.rows: list[tuple[str, np.ndarray, np.ndarray]] = []  # text, window starts by hash, sorted hashes
        for t in texts:
            h = char_hashes(t, k)
            if h.size:
                order = np.argsort(h, kind="stable")
                self.rows.append((t, order, h[order]))

    def longest(self, answer: str) -> int:
        """The longest passage of at least ``k`` characters ``answer`` shares with any row; 0 when none. Every
        window of a row found in the answer is extended both ways, once per passage."""
        k = self.k
        ha = char_hashes(answer, k)
        if not ha.size or not self.rows:
            return 0
        oa = np.argsort(ha, kind="stable")
        sa = ha[oa]
        best = 0
        for t, ot, st in self.rows:
            lo = np.searchsorted(sa, st, "left")  # sorted queries: far faster than looking up in text order
            hi = np.searchsorted(sa, st, "right")
            hit = np.nonzero(hi > lo)[0]
            hit = hit[np.argsort(ot[hit], kind="stable")]  # in row order
            done: dict[int, int] = {}  # i - j of a passage already measured -> the first row position past it
            for h in hit.tolist():
                j = int(ot[h])
                for i in oa[lo[h]: min(hi[h], lo[h] + SHARE_TRIES)].tolist():
                    if done.get(i - j, -1) > j:
                        continue
                    s, length = _extend(answer, i, t, j, k)
                    if length >= k:
                        done[i - j] = j - (i - s) + length - k + 1
                        best = max(best, length)
        return best


def longest_shared(answer: str, texts: Sequence[str], k: int = SHARE_MIN) -> int:
    """The longest passage of at least ``k`` characters that ``answer`` shares with any of ``texts``; 0 when none."""
    return SharedPassages(texts, k).longest(answer)


def _text(path: Path) -> str | None:
    return str(fulltext.read_item(path).get("text") or "") if path.exists() else None


def shares(n: int, qid: str, rows: list[int], samples: int, winner_uid: int) -> tuple[int | None, int | None]:
    """(winner, defending model) longest passage shared with the question's rows; None where a text is not kept."""
    row_texts = [_text(fulltext.train_path(n, r)) for r in rows]
    if not row_texts or any(t is None for t in row_texts):
        return None, None
    index = SharedPassages(row_texts)
    win_path = fulltext.answer_path(n, "winner", qid, 0)
    if not win_path.exists():
        win_path = fulltext.entry_path(n, winner_uid, qid)
    win = _text(win_path)
    mine = [_text(fulltext.answer_path(n, "head", qid, s)) for s in range(samples)]
    share_w = index.longest(win) if win is not None else None
    share_d = max(index.longest(t) for t in mine) if mine and all(t is not None for t in mine) else None
    return share_w, share_d


# ---------------------------------------------------------------------------------------------------------------
# Pass rate by how many times a question was trained on before (TrainedBucket)

TRAINED_TOP = 3  # the last bucket: trained on three times or more
ANSWERS = frozenset("PFC")  # a pass, a fail or ran out of length is an answer; an error or "-" is not


class ScoredQuestion(BaseModel):
    """One scored question of a round as one challenger's buckets read it."""

    w: float  # draw weight
    term: float  # the validator's term: challenger pass - mean pass of the defending model's samples
    d: str  # the defending model's letters, one per sample
    c: str  # the challenger's letter
    times: int = 0  # trained_before
    last: int | None = None  # trained_last
    ctrl: list[int] | None = None  # its control, [passes, answers] (``controls``); None when not known
    own: bool = False  # a question of the challenger's own file (the winner's)


def mean_rate(shares: Sequence[float]) -> Rate:
    """The mean of per-question shares, with a 95% range from their spread across questions (the validator's
    standard error with equal weights): a question's two samples are not independent, so the answers are not."""
    if not shares:
        return Rate(value=0.0, n=0)
    value, se = estimator.estimate([1.0] * len(shares), shares)
    return estimator.PassRate(value=value, se=se, n=len(shares)).rate()


def trained_bucket(times: int, qs: Sequence[ScoredQuestion], never: bool = False) -> TrainedBucket:
    """``qs`` as one bucket: the defending model's and the challenger's passes and rates, the gain on them alone with
    its standard error (the validator's estimator), the control when every question carries one, and the lift over
    the questions that have a control (``paired_of``). ``never``: ``qs`` are the never-trained questions, which carry
    the count of those met for the first time."""
    d_pass = d_ans = c_pass = c_ans = 0
    d_shares: list[float] = []
    c_shares: list[float] = []
    for q in qs:
        p, a = q.d.count(PASS), sum(x in ANSWERS for x in q.d)
        d_pass, d_ans = d_pass + p, d_ans + a
        if a:
            d_shares.append(p / a)
        if q.c in ANSWERS:
            c_pass, c_ans = c_pass + (q.c == PASS), c_ans + 1
            c_shares.append(1.0 if q.c == PASS else 0.0)
    gain, se = estimator.estimate([q.w for q in qs], [q.term for q in qs])
    before = before_rate = None
    if all(q.ctrl is not None for q in qs):
        before = [sum(q.ctrl[0] for q in qs), sum(q.ctrl[1] for q in qs)]
        before_rate = mean_rate([q.ctrl[0] / q.ctrl[1] for q in qs if q.ctrl[1]])
    paired, lift, lift_se = paired_of(qs)
    return TrainedBucket(times=times, n=len(qs), defender=[d_pass, d_ans], defender_rate=mean_rate(d_shares),
                         challenger=[c_pass, c_ans], challenger_rate=mean_rate(c_shares), gain=gain, gain_se=se,
                         before=before, before_rate=before_rate, lift=lift, lift_se=lift_se, paired=paired,
                         first_met=sum(q.ctrl is not None and not q.ctrl[1] for q in qs) if never else 0)


def trained_buckets(qs: Sequence[ScoredQuestion]) -> tuple[list[TrainedBucket], TrainedBucket | None]:
    """A challenger's scored questions by how many merged crowned files trained on them before the round (0, 1, 2,
    3 or more), and apart from them those of its own file (times -1). The buckets' gains, each weighted by its share
    of the draw weights, add up to the challenger's gain."""
    by_times: dict[int, list[ScoredQuestion]] = {}
    own: list[ScoredQuestion] = []
    for q in qs:
        if q.own:
            own.append(q)
        else:
            by_times.setdefault(min(q.times, TRAINED_TOP), []).append(q)
    return ([trained_bucket(t, v, never=t == 0) for t, v in sorted(by_times.items())],
            trained_bucket(-1, own) if own else None)


def trained_any(qs: Sequence[ScoredQuestion]) -> TrainedBucket | None:
    """A challenger's scored questions trained on at least once before the round, as one bucket (times -3), its own
    file left out as in ``trained_buckets``; None when there is none. Its gain, the never-trained bucket's and the own
    file's, each weighted by its share of the draw weights, add up to the challenger's gain."""
    once = [q for q in qs if not q.own and q.times >= 1]
    return trained_bucket(-3, once) if once else None


RECENT_MAX = 5  # last trained 1 to 5 rounds ago: "recent"
MID_MAX = 20  # 6 to 20 rounds ago: "mid"; 21 or more: "old"
RECENCIES: tuple[Recency, ...] = ("never", "old", "mid", "recent", "file")  # the order of a grid's columns


def recency_of(n: int, times: int, last: int | None, own: bool = False) -> Recency:
    """How long before round ``n`` the lineage last trained on a question (``times``: trained_before, ``last``:
    trained_last), counted in round numbers (round n minus the crown round of the latest file that trained on it),
    not in crowned rounds: "recent" 1 to 5, "mid" 6 to 20, "old" 21 or more; "never" when no file of the lineage
    trained on it; "file" for a question of the challenger's own file (``own``), whatever it had before."""
    if own:
        return "file"
    if not times or last is None:
        return "never"
    ago = n - last
    return "recent" if ago <= RECENT_MAX else "mid" if ago <= MID_MAX else "old"


def paired_of(qs: Sequence[ScoredQuestion]) -> tuple[Paired | None, float | None, float | None]:
    """The defending model now against its own record before (``ScoredQuestion.ctrl``), over exactly the questions
    that have both: their mean pass shares before and now, the challenger's on those it answered, and the lift, the
    mean of the per-question differences, with its standard error from their spread, so a question is its own
    control. Nones when no question has both."""
    pairs = [(q.ctrl[0] / q.ctrl[1], q.d.count(PASS) / a, q.c) for q in qs
             if q.ctrl is not None and q.ctrl[1] and (a := sum(x in ANSWERS for x in q.d))]
    if not pairs:
        return None, None, None
    lift, se = estimator.estimate([1.0] * len(pairs), [now - before for before, now, _ in pairs])
    ch = [1.0 if c == PASS else 0.0 for _, _, c in pairs if c in ANSWERS]
    return (Paired(n=len(pairs), before=math.fsum(b for b, _, _ in pairs) / len(pairs),
                   now=math.fsum(x for _, x, _ in pairs) / len(pairs),
                   challenger=math.fsum(ch) / len(ch) if ch else None,
                   challenger_n=len(ch) if len(ch) != len(pairs) else None), lift, se)


def trained_cell(times: int, recency: Recency, qs: Sequence[ScoredQuestion]) -> TrainedCell:
    """``qs`` as one cell of the grid: the bucket's fields and construction."""
    return TrainedCell(**trained_bucket(times, qs, never=recency == "never").model_dump(), recency=recency)


def grid_order(key: tuple[int, Recency]) -> tuple[int, int]:
    """A grid's cells in order: times first, then RECENCIES."""
    return key[0], RECENCIES.index(key[1])


def trained_grid(n: int, qs: Sequence[ScoredQuestion]) -> list[TrainedCell]:
    """A challenger's scored questions of round ``n`` by times trained before (0, 1, 2, 3 or more) and how long ago the
    lineage last trained on them (``recency_of``). A question of its own file goes to "file" at its earlier count;
    one never trained on and not in the file is the single cell (0, "never"). Cells with at least one question, in
    ``grid_order``."""
    by_cell: dict[tuple[int, Recency], list[ScoredQuestion]] = {}
    for q in qs:
        by_cell.setdefault((min(q.times, TRAINED_TOP), recency_of(n, q.times, q.last, q.own)), []).append(q)
    return [trained_cell(t, r, by_cell[(t, r)]) for t, r in sorted(by_cell, key=grid_order)]


def fill_trained(n: int, idx: RoundIndex, c: RvChallenger, ctl: dict[int, list[int]] | None) -> None:
    """A challenger's trained-question figures: the buckets by times, its own file's, every trained question, the
    grid by times and recency (build_index)."""
    qs = scored_questions(idx, c, ctl)
    c.trained, c.trained_file = trained_buckets(qs)
    c.trained_any = trained_any(qs)
    c.trained_grid = trained_grid(n, qs)


def scored_questions(idx: RoundIndex, c: RvChallenger, ctl: dict[int, list[int]] | None = None) -> list[ScoredQuestion]:
    """The questions the validator scores for challenger ``c`` (every letter present), as the buckets read them. Only
    the winner's file is public, so only the winner has questions of its own file."""
    out: list[ScoredQuestion] = []
    for q in idx.questions:
        mark = c.letters[q.pos] if q.pos < len(c.letters) else NO_ANSWER
        if q.easy or not q.d or NO_ANSWER in q.d or mark in ("", NO_ANSWER):
            continue
        out.append(ScoredQuestion(w=q.w, term=(mark == PASS) - q.d.count(PASS) / len(q.d), d=q.d, c=mark,
                                  times=q.trained_before, last=q.trained_last,
                                  ctrl=ctl.get(q.pos) if ctl is not None else None,
                                  own=c.role == "winner" and q.file is not None and bool(q.file.rows)))
    return out


# ---------------------------------------------------------------------------------------------------------------
# The index


def _answers_kept(n: int, uid: int, won: bool, facts: _Facts | None, shard: Path | None) -> str:
    """What is kept of an entry's answers: "full" (every text), "final" (final answers only) or "none"."""
    if (won and fulltext.has_marker(n, "winner")) or (shard is not None and
                                                      fulltext.has_marker(n, fulltext.entry_kind(uid))):
        return "full"
    if (won and facts is not None and facts.winner) or shard is not None:
        return "final"
    return "none"


def build_index(n: int) -> RoundIndex | None:
    """The round index of round ``n`` from the stores; None when the round has no draw."""
    d = store.draw(n)
    if d is None:
        return None
    cat = catalog_mod.load_catalog()
    facts = read_answers(n)
    shards = entry_shards(n)
    flagged = set(flagged_positions(n))
    easy = set(d.anchor_positions)

    # Challengers: every entry with an outcome string, in queue order. The winner is the entry with status "winner"
    # (else, in an applied round, the entry with the winning uid); its string is its entry string or winner_outcomes.
    winner_q = d.winner_queue_pos
    if winner_q is None and d.winner_uid is not None and d.outcome == "applied":
        winner_q = next((q for q, u in sorted(d.entry_uid.items()) if u == d.winner_uid), None)
    letters_of = dict(d.entries)
    if winner_q is not None and winner_q not in letters_of and d.winner:
        letters_of[winner_q] = d.winner
    lettered = sorted(letters_of)
    best_q = best_queue_pos(n, set(lettered))
    challengers: list[RvChallenger] = []
    kept: dict[str, dict[int, RvAnswer]] = {}
    guess_read = [k for k in (facts.guess_read if facts is not None else []) if k == "head"]
    for q in lettered:
        uid = d.entry_uid.get(q)
        if uid is None:
            continue
        won = q == winner_q
        shard = shards.get(uid)
        if won and facts is not None and facts.winner:
            kept[str(uid)] = facts.winner
            guess_read += [k for k in facts.guess_read if k == "winner"]
        elif shard is not None:
            ge = guess.round_guesses(n, fulltext.entry_kind(uid))
            kept[str(uid)] = {pos: with_guesses(a, ge, d.task_ids[pos], 0)
                              for pos, a in shard_answers(shard, d.task_ids).items()}
            if ge is not None:
                guess_read.append(fulltext.entry_kind(uid))
        letters = letters_of[q]
        challengers.append(RvChallenger(
            uid=uid, queue_pos=q, role="winner" if won else "entry", status=d.entry_status.get(q), letters=letters,
            text=_answers_kept(n, uid, won, facts, shard), flagged=q in flagged, best=q == best_q,
            summary=summary(letters, d.head, d.weights, d.gate_positions)))
    winner = next((c for c in challengers if c.role == "winner"), None)
    best = next((c for c in challengers if c.best), None)

    # The winner's training file
    fv = file_view(n, d, cat) if winner is not None else None
    samples = len(d.head)
    can_share = (fv is not None and fv.info.full and fulltext.has_marker(n, "head")
                 and winner is not None and winner.text == "full")

    prior = before(n)
    record = firstpass.before(n)  # every model's attempts and passes before this round
    luck = firstpass.p_first(n)  # luck's chance per answer of the never-solved questions
    exposed = exposure(lineage(n).crowns, trained_by, set(d.task_ids))
    questions: list[RvQuestion] = []
    for pos, qid in enumerate(d.task_ids):
        q = cat.get(qid)
        file = None
        if fv is not None:
            rows = fv.rows_of.get(qid, [])
            key_rows = fv.key_in_rows.get(qid, [])
            if rows or key_rows:
                sw = sd = None
                if rows and can_share:
                    sw, sd = shares(n, qid, fv.row_ids[qid], samples, winner.uid)
                file = RvFile(rows=rows, key_in_rows=key_rows, share_challenger=sw, share_defender=sd)
        mine = facts.defender.get(pos) if facts is not None else None
        p, m = prior.get(qid, (0, 0))
        questions.append(RvQuestion(
            qid=qid, pos=pos, w=d.weights[pos], easy=pos in easy, group=source_group(qid),
            text=q.problem[:TEXT_MAX] if q is not None else "", key=q.answer[:KEY_MAX] if q is not None else "",
            before=[p, m] if m else [],
            d="".join(s[pos] if pos < len(s) else NO_ANSWER for s in d.head),
            da=[mine.get(s) or RvAnswer() for s in range(samples)] if mine else [],
            ca={uid: a[pos] for uid, a in kept.items() if pos in a},
            file=file, trained_before=exposed[qid][0] if qid in exposed else 0,
            trained_last=exposed[qid][2] if qid in exposed else None,
            tried_before=record.get(qid, (0, 0))[0], passed_before=record.get(qid, (0, 0))[1],
            p_first=luck.get(qid)))

    rates = []
    for s in d.head:
        got = [s[i] for i in d.gate_positions if i < len(s) and s[i] != NO_ANSWER]
        rates.append(got.count(PASS) / len(got) if got else 0.0)
    scored = [q for q in questions if not q.easy and samples and NO_ANSWER not in q.d]
    idx = RoundIndex(
        round=n, n_scored=len(d.gate_positions), n_easy=len(d.anchor_positions), samples=samples,
        defender_pass=rates,
        defender_text="full" if fulltext.has_marker(n, "head") else "final" if facts is not None else "none",
        default_uid=winner.uid if winner is not None else best.uid if best is not None else None,
        challengers=challengers,
        file=fv.info if fv is not None else None,
        questions=questions,
        identical=headtohead.expected_identical((q.w, q.before) for q in scored),
        guess_read=sorted(guess_read),
    )
    ctl = controls(n, idx)
    for c in idx.challengers:
        fill_trained(n, idx, c, ctl)
    return idx


# ---------------------------------------------------------------------------------------------------------------
# The file: fields at their default value are left out, except those the page reads without the model

ALWAYS: dict[type[BaseModel], frozenset[str]] = {
    RoundIndex: frozenset({"version", "round", "n_scored", "n_easy", "samples", "defender_pass", "defender_text",
                           "default_uid"}),
    RvQuestion: frozenset({"qid", "pos", "w", "group", "d"}),
    RvChallenger: frozenset({"uid", "queue_pos", "role", "letters", "text", "summary"}),
    RvSummary: frozenset(RvSummary.model_fields),
    TrainedBucket: frozenset(TrainedBucket.model_fields) - {"first_met"},
    TrainedCell: frozenset(TrainedCell.model_fields) - {"first_met"},
    Paired: frozenset({"n", "before", "now"}),
    Rate: frozenset(Rate.model_fields),
}


@lru_cache(maxsize=None)
def _defaults(cls: type[BaseModel]) -> dict[str, object]:
    """The fields of ``cls`` that may be left out, with their default value."""
    keep = ALWAYS.get(cls, frozenset())
    return {name: f.get_default(call_default_factory=True) for name, f in cls.model_fields.items()
            if not f.is_required() and name not in keep}


def _slim(v: object) -> object:
    """``v`` as plain data, each model without the fields that hold their default value (``_defaults``)."""
    if isinstance(v, BaseModel):
        skip = _defaults(type(v))
        out: dict[str, object] = {}
        for name in type(v).model_fields:
            x = getattr(v, name)
            if name not in skip or x != skip[name]:
                out[name] = _slim(x)
        return out
    if isinstance(v, list):
        return [_slim(x) for x in v]
    if isinstance(v, dict):
        return {k: _slim(x) for k, x in v.items()}
    return v


def dump_index(idx: RoundIndex) -> bytes:
    """The round index as stored: every field at its default value is left out except those in ``ALWAYS``;
    ``RoundIndex.model_validate_json`` restores them."""
    return orjson.dumps(_slim(idx))


# ---------------------------------------------------------------------------------------------------------------
# Where the gain came from, round by round: what build's gain_rounds.json takes from each index

FILE, CUTOFF, DIFFERS, ANSWER_GUESS = 1, 2, 4, 8  # marks of a scored question (see RoundDigest.marks)
SOURCES: tuple[str, ...] = ("miner", "original", "screened")
CUT = "C"  # the letter of an answer that ran out of length


class RoundDigest(BaseModel):
    """What the build takes from one round index, read once: the questions it names, and for its default challenger
    (the winner, else the best scored entry by signal) each scored question's weight, term, class and marks."""

    round: int
    shown: list[str] = Field(default_factory=list)  # every question id of the index: its test and its winner's file
    uid: int | None = None
    role: Literal["winner", "best"] = "best"
    summary: RvSummary = Field(default_factory=RvSummary)
    identical: dict[str, float] = Field(default_factory=dict)
    easy: GainEasy | None = None
    answers: bool = False  # the defending model's answers were read, so "differs" can be told
    guesses: bool = False  # the defending model's and this challenger's answers carry guess_answer (RoundIndex.guess_read)
    qid: list[str] = Field(default_factory=list)  # the challenger's scored questions, in draw order
    w: list[float] = Field(default_factory=list)
    term: list[float] = Field(default_factory=list)  # the validator's term: challenger pass - mean pass of the samples
    cls: list[str] = Field(default_factory=list)  # one of headtohead.POINT_KEYS
    marks: list[int] = Field(default_factory=list)  # FILE (trained on by the winner's file), CUTOFF (an answer ran out
    # of length), DIFFERS (an answer passed but differs from the key in form), ANSWER_GUESS (an answer guesses its
    # final answer, affinewatch.guess)
    trained: list[TrainedBucket] = Field(default_factory=list)  # the default challenger's buckets, from the index
    trained_file: TrainedBucket | None = None
    trained_grid: list[TrainedCell] = Field(default_factory=list)  # and its grid
    trained_any: TrainedBucket | None = None  # and its questions trained on at least once
    # what the pooled grid of gain_rounds.json needs per scored question, beside qid, w, term and marks above
    d: list[str] = Field(default_factory=list)  # the defending model's letters
    c: list[str] = Field(default_factory=list)  # the challenger's letter
    times: list[int] = Field(default_factory=list)  # trained_before
    last: list[int | None] = Field(default_factory=list)  # trained_last
    ctrl: list[list[int]] = Field(default_factory=list)  # the control (``controls``); [] when only the index was read
    index_size: int = 0  # the stored index it was read from (size, modification time): a stale digest is read again
    index_mtime_ns: int = 0


def digest(raw: bytes, control: dict[int, list[int]] | None = None) -> RoundDigest:
    """The digest of one stored round index (fields left out of the file take their default). ``control``: draw
    position -> the control of a scored question (``controls``), which the index does not carry."""
    d = orjson.loads(raw)
    qs = d.get("questions") or []
    shown = [q["qid"] for q in qs] + [o["qid"] for o in (d.get("file") or {}).get("others") or [] if o.get("qid")]
    out = RoundDigest(round=d["round"], shown=shown, identical=d.get("identical") or {},
                      answers=any(q.get("da") for q in qs))
    uid = d.get("default_uid")
    c = next((x for x in d.get("challengers") or [] if x["uid"] == uid), None)
    if c is None:
        return out
    letters, key = c.get("letters", ""), str(uid)
    won = c.get("role", "entry") == "winner"
    read = set(d.get("guess_read") or [])
    out.guesses = "head" in read and ("winner" if won else fulltext.entry_kind(uid)) in read
    easy_n = easy_c = 0
    easy_d = [0] * (d.get("samples") or 0)
    for q in qs:
        pos, mine = q["pos"], q["d"]
        mark = letters[pos] if pos < len(letters) else NO_ANSWER
        if q.get("easy", False):
            easy_n += 1
            easy_c += mark == PASS
            for s, x in enumerate(mine[: len(easy_d)]):
                easy_d[s] += x == PASS
            continue
        k = headtohead.kind(mark, mine) if NO_ANSWER not in mine else None
        if k is None or mark == NO_ANSWER:
            continue
        answers = [*(q.get("da") or []), *([q["ca"][key]] if key in (q.get("ca") or {}) else [])]
        out.qid.append(q["qid"])
        out.w.append(q["w"])
        out.term.append((mark == PASS) - mine.count(PASS) / len(mine))
        out.cls.append(k if k != "split" else ("split_pass" if mark == PASS else "split_fail"))
        out.marks.append((FILE if won and (q.get("file") or {}).get("rows") else 0)
                         | (CUTOFF if CUT in mine or mark == CUT else 0)
                         | (DIFFERS if any(a.get("differs", False) for a in answers) else 0)
                         | (ANSWER_GUESS if any(a.get("guess_answer", False) for a in answers) else 0))
        out.d.append(mine)
        out.c.append(mark)
        out.times.append(q.get("trained_before", 0))
        out.last.append(q.get("trained_last"))
        if control is not None:
            out.ctrl.append(control.get(pos, [0, 0]))
    out.uid, out.role = uid, "winner" if won else "best"
    out.summary = RvSummary.model_validate(c.get("summary") or {})
    out.easy = GainEasy(n=easy_n, challenger=easy_c, defender=easy_d)
    out.trained = [TrainedBucket.model_validate(b) for b in c.get("trained") or []]
    out.trained_file = TrainedBucket.model_validate(c["trained_file"]) if c.get("trained_file") else None
    out.trained_grid = [TrainedCell.model_validate(x) for x in c.get("trained_grid") or []]
    out.trained_any = TrainedBucket.model_validate(c["trained_any"]) if c.get("trained_any") else None
    return out


def digest_path(index: Path) -> Path:
    """Where the digest of a stored index sits: beside it, in DIGEST_DIR_NAME."""
    return index.parent / DIGEST_DIR_NAME / index.name


def write_digest(index: Path, raw: bytes, control: dict[int, list[int]] | None = None) -> RoundDigest:
    """Work out and store the digest of an index just written (``raw`` are its bytes, ``control`` see ``digest``)."""
    st = index.stat()
    dg = digest(raw, control).model_copy(update={"index_size": st.st_size, "index_mtime_ns": st.st_mtime_ns})
    _write_atomic(digest_path(index), dg.model_dump_json().encode())
    return dg


@lru_cache(maxsize=None)
def _digest_at(path: str, size: int, mtime_ns: int) -> RoundDigest:
    stored = digest_path(Path(path))
    if stored.exists():
        try:
            dg = RoundDigest.model_validate_json(stored.read_bytes())
        except ValueError:
            dg = None
        if dg is not None and (dg.index_size, dg.index_mtime_ns) == (size, mtime_ns):
            return dg
    return digest(Path(path).read_bytes())  # no digest for this version of the index: read the index itself


def digests(files: dict[int, Path]) -> dict[int, RoundDigest]:
    """round -> the digest of its stored index: the one written with it when it is current, else read from the index
    (once per process while the file does not change)."""
    out: dict[int, RoundDigest] = {}
    for n, p in sorted(files.items()):
        st = p.stat()
        out[n] = _digest_at(str(p), st.st_size, st.st_mtime_ns)
    return out


class GainLists(BaseModel):
    """Today's lists that define groups of gain_rounds.json (they grow after a round has closed). ``broken`` and
    ``topic`` do not depend on a round's answers, so their groups carry net points; ``disagree`` and ``judged`` do
    (see ``gain_round``), so theirs carry counts only."""

    disagree: set[str] = Field(default_factory=set)  # the defending model agrees with itself, not with the key
    broken: set[str] = Field(default_factory=set)  # on the removed-as-broken list today
    judged: set[str] = Field(default_factory=set)  # both judges agree: wrong key, or a question unclear as written
    topic: dict[str, str] = Field(default_factory=dict)  # question id -> topic id


def gain_group(dg: RoundDigest, members: list[int], honest: bool) -> GainGroup:
    """One group of a round's scored questions. An honest group (defined without this round's answers) carries the
    points of the gain that fall in it, sum(w * term) over the group / sum(w) over every scored question, and that
    net's standard error (the validator's estimator on the group, scaled the same way); a group defined by the answers
    carries its counts only."""
    counts = dict.fromkeys(headtohead.POINT_KEYS, 0)
    for i in members:
        counts[dg.cls[i]] += 1
    if not honest:
        return GainGroup(n=len(members), counts=counts)
    ws = [dg.w[i] for i in members]
    delta, se = estimator.estimate(ws, [dg.term[i] for i in members])
    share = math.fsum(ws) / math.fsum(dg.w)
    return GainGroup(n=len(members), net=delta * share, se=se * share, counts=counts)


def gain_round(dg: RoundDigest, lists: GainLists, entries: list[GainEntry], se: float | None = None,
               bar: float | None = None) -> GainRound | None:
    """Where one round's gain came from, for its default challenger; None when no entry was scored."""
    if dg.uid is None or not dg.qid:
        return None
    # Net points only for groups that this round's answers do not define. "disagree" (the defending model's answers
    # agree with each other against the key, this round's included) and "judged" (rulings on such questions) hold no
    # question the defending model passed twice here, so their net is above zero by construction: counts only.
    honest: dict[str, list[int]] = {k: [] for k in ("file", "broken")}
    answered: dict[str, list[int]] = {k: [] for k in ("disagree", "judged", "cutoff", "differs", "answer_guess")}
    by_source: dict[str, list[int]] = {k: [] for k in SOURCES}
    by_topic: dict[str, list[int]] = {}
    for i, (q, m) in enumerate(zip(dg.qid, dg.marks)):
        for name, hit in (("file", m & FILE), ("disagree", q in lists.disagree), ("broken", q in lists.broken),
                          ("judged", q in lists.judged), ("cutoff", m & CUTOFF), ("differs", m & DIFFERS),
                          ("answer_guess", m & ANSWER_GUESS)):
            if hit:
                (honest if name in honest else answered)[name].append(i)
        by_source[source_group(q)].append(i)
        if (t := lists.topic.get(q)) is not None:
            by_topic.setdefault(t, []).append(i)
    if not dg.answers:  # without the answers read, an answer that differs from the key in form cannot be told
        answered.pop("differs")
    if not dg.guesses:  # without the answers' full texts read, an answer that guesses cannot be told
        answered.pop("answer_guess")
    groups = {k: gain_group(dg, v, True) for k, v in honest.items() if v}
    groups |= {k: gain_group(dg, v, False) for k, v in answered.items() if v}
    return GainRound(
        round=dg.round, uid=dg.uid, role=dg.role, n=dg.summary.n, counts=dg.summary.counts, points=dg.summary.points,
        identical=dg.identical, gain=dg.summary.gain, se=se, bar=bar, groups=groups,
        by_source={k: gain_group(dg, v, True) for k, v in by_source.items() if v},
        by_topic={k: gain_group(dg, by_topic[k], True) for k in TOPICS if k in by_topic},
        easy=dg.easy, entries=entries, trained=dg.trained, trained_file=dg.trained_file, trained_grid=dg.trained_grid,
        trained_any=dg.trained_any)


class ClusterSums(BaseModel):
    """One quantity summed over question-rounds, in all, by round and by question (``two_way``)."""

    n: int = 0
    total: float = 0.0
    squares: float = 0.0
    rounds: dict[int, list[float]] = Field(default_factory=dict)  # round -> [sum, count]
    questions: dict[str, list[float]] = Field(default_factory=dict)  # question id -> [sum, count]


def add_round(acc: ClusterSums, n: int, qids: Sequence[str], values: Sequence[float]) -> None:
    """Add round ``n``'s values, one per question id, to ``acc``."""
    if not values:
        return
    s = math.fsum(values)
    acc.n += len(values)
    acc.total += s
    acc.squares += math.fsum(v * v for v in values)
    r = acc.rounds.setdefault(n, [0.0, 0.0])
    r[0] += s
    r[1] += len(values)
    by_q = acc.questions
    for q, v in zip(qids, values):
        e = by_q.get(q)
        if e is None:
            by_q[q] = [v, 1.0]
        else:
            e[0] += v
            e[1] += 1.0


def two_way(acc: ClusterSums) -> tuple[float, float, int] | None:
    """The mean of ``acc``'s values and its standard error clustered by round and by question (Cameron, Gelbach and
    Miller 2011): V = V_round + V_question - V_each, each with its G / (G - 1). A round shares one defending model and
    one challenger, and the same question returns in many rounds, so neither the question-rounds nor the rounds alone
    are independent observations. V_round alone is the validator's estimator over the rounds' means weighted by their
    counts, the spread across rounds. None when there are no values."""
    if not acc.n:
        return None
    n = acc.n
    mean = acc.total / n

    def part(sums: Iterable[list[float]], g: int) -> float:
        return (g / (g - 1) if g > 1 else 0.0) * math.fsum((s - k * mean) ** 2 for s, k in sums) / (n * n)

    v_round = part(acc.rounds.values(), len(acc.rounds))
    v_question = part(acc.questions.values(), len(acc.questions))
    v_each = (n / (n - 1) if n > 1 else 0.0) * max(acc.squares - n * mean * mean, 0.0) / (n * n)
    v = v_round + v_question - v_each
    return mean, math.sqrt(v if v > 0 else max(v_round, v_question)), n


class PooledSums(BaseModel):
    """What one cell of the pooled grid adds up over rounds (``pooled_add``)."""

    n: int = 0  # question-rounds
    paired: list[float] = Field(default_factory=lambda: [0.0] * 5)  # with both: count, sum of shares before, now;
    # of those the challenger answered: count, passes
    first_met: int = 0  # question-rounds with no earlier answer of the defending model
    defender: list[int] = Field(default_factory=lambda: [0, 0])
    challenger: list[int] = Field(default_factory=lambda: [0, 0])
    before: list[int] = Field(default_factory=lambda: [0, 0])
    defender_share: ClusterSums = Field(default_factory=ClusterSums)
    challenger_pass: ClusterSums = Field(default_factory=ClusterSums)
    before_share: ClusterSums = Field(default_factory=ClusterSums)
    lift: ClusterSums = Field(default_factory=ClusterSums)
    gain: ClusterSums = Field(default_factory=ClusterSums)  # each question-round's part of the gain


def pooled_add(acc: PooledSums, dg: RoundDigest, idxs: Sequence[int]) -> None:
    """Add round ``dg``'s scored questions ``idxs`` (positions in its lists), all of one cell, to ``acc``. A
    question's part of the gain is k * w * term / W, with k and W the cell's count and draw weight in the round, so
    that the mean of the parts over question-rounds is the mean of the rounds' gains weighted by their questions."""
    if not idxs:
        return
    n, k = dg.round, len(idxs)
    weight = math.fsum(dg.w[i] for i in idxs)
    d_q: list[str] = []
    d_v: list[float] = []
    c_q: list[str] = []
    c_v: list[float] = []
    b_q: list[str] = []
    b_v: list[float] = []
    l_q: list[str] = []
    l_v: list[float] = []
    p_before = p_now = p_cn = p_cp = 0.0
    first = 0
    for i in idxs:
        qid, d, c, (cp, ca) = dg.qid[i], dg.d[i], dg.c[i], dg.ctrl[i]
        p, a = d.count(PASS), sum(x in ANSWERS for x in d)
        acc.defender[0] += p
        acc.defender[1] += a
        if a:
            d_q.append(qid)
            d_v.append(p / a)
        if c in ANSWERS:
            acc.challenger[0] += c == PASS
            acc.challenger[1] += 1
            c_q.append(qid)
            c_v.append(1.0 if c == PASS else 0.0)
        acc.before[0] += cp
        acc.before[1] += ca
        if ca:
            b_q.append(qid)
            b_v.append(cp / ca)
            if a:
                l_q.append(qid)
                l_v.append(p / a - cp / ca)
                p_before += cp / ca
                p_now += p / a
                if c in ANSWERS:
                    p_cn += 1
                    p_cp += c == PASS
        else:
            first += 1
    acc.n += k
    acc.first_met += first
    for j, x in enumerate((len(l_v), p_before, p_now, p_cn, p_cp)):
        acc.paired[j] += x
    add_round(acc.defender_share, n, d_q, d_v)
    add_round(acc.challenger_pass, n, c_q, c_v)
    add_round(acc.before_share, n, b_q, b_v)
    add_round(acc.lift, n, l_q, l_v)
    add_round(acc.gain, n, [dg.qid[i] for i in idxs], [k * dg.w[i] * dg.term[i] / weight for i in idxs])


def _pooled_rate(acc: ClusterSums) -> Rate:
    a = two_way(acc)
    return estimator.PassRate(value=a[0], se=a[1], n=a[2]).rate() if a is not None else Rate(value=0.0, n=0)


POOL_MIN_ROUNDS = 3  # a pooled cell whose question-rounds come from fewer rounds has no range (no lo/hi, no se)


def without_range(b: TrainedBucket) -> TrainedBucket:
    """``b`` with its values and no range: every rate without lo and hi, the gain and the lift without a standard
    error. For a cell pooled over fewer than POOL_MIN_ROUNDS rounds, where the spread across rounds rests on one or two
    of them and a range would be made up."""
    def bare(r: Rate | None) -> Rate | None:
        return r.model_copy(update={"lo": None, "hi": None}) if r is not None else None

    return b.model_copy(update={"defender_rate": bare(b.defender_rate), "challenger_rate": bare(b.challenger_rate),
                                "before_rate": bare(b.before_rate), "gain_se": None, "lift_se": None})


def pooled_bucket(times: int, acc: PooledSums, never: bool = False) -> TrainedBucket:
    """A bucket or cell over many rounds: n counts question-rounds; the rates, the lift and the gain are means over
    question-rounds (the gain through its parts, see ``pooled_add``), their ranges and standard errors clustered by
    round and by question (``two_way``); ``paired`` the mean shares before and now behind the lift, and the
    challenger's; ``never``: the never-trained set, which carries the question-rounds met for the first time. From
    fewer than POOL_MIN_ROUNDS rounds the cell has no range (``without_range``)."""
    out = _pooled_bucket(times, acc, never)
    return out if len(acc.gain.rounds) >= POOL_MIN_ROUNDS else without_range(out)


def _pooled_bucket(times: int, acc: PooledSums, never: bool) -> TrainedBucket:
    gain, lift = two_way(acc.gain), two_way(acc.lift)
    k, before, now, ck, cp = acc.paired
    return TrainedBucket(times=times, n=acc.n, defender=acc.defender, defender_rate=_pooled_rate(acc.defender_share),
                         challenger=acc.challenger, challenger_rate=_pooled_rate(acc.challenger_pass),
                         gain=gain[0] if gain else None, gain_se=gain[1] if gain else None, before=acc.before,
                         before_rate=_pooled_rate(acc.before_share), lift=lift[0] if lift else None,
                         lift_se=lift[1] if lift else None,
                         paired=Paired(n=int(k), before=before / k, now=now / k, challenger=cp / ck if ck else None,
                                       challenger_n=int(ck) if ck != k else None) if k else None,
                         first_met=acc.first_met if never else 0)


def pooled_cell(times: int, recency: Recency, acc: PooledSums) -> TrainedCell:
    """``pooled_bucket`` as one cell of a grid."""
    return TrainedCell(**pooled_bucket(times, acc, never=recency == "never").model_dump(), recency=recency)


def has_trained_data(dg: RoundDigest) -> bool:
    """The digest carries its questions' trained data (written with its index at derive time)."""
    k = len(dg.qid)
    return len(dg.d) == len(dg.c) == len(dg.times) == len(dg.last) == len(dg.ctrl) == len(dg.w) == k


TIMES_ORDER = (0, 1, 2, 3, -3)  # the pooled buckets: times alone, then trained on at least once


def pooled_cells(digests: Iterable[RoundDigest]) -> tuple[list[TrainedCell], list[TrainedCell], list[TrainedBucket]]:
    """The default challengers' grids over every round given, pooled cell by cell (``pooled_cell``); the same by
    recency alone (times -2: never; recent, mid and old each over every times >= 1; file over every times); and by
    times alone, the buckets pooled (TIMES_ORDER; the own file left out, as in the buckets). Never trained on is one
    set in all three, the grid's (0, "never"). A digest without its questions' trained data (``has_trained_data``) is
    left out."""
    grid: dict[tuple[int, Recency], PooledSums] = {}
    alone: dict[Recency, PooledSums] = {}
    by_times: dict[int, PooledSums] = {}
    for dg in digests:
        if not has_trained_data(dg):
            continue
        cells: dict[tuple[int, Recency], list[int]] = {}
        for i, (t, last, mark) in enumerate(zip(dg.times, dg.last, dg.marks)):
            cells.setdefault((min(t, TRAINED_TOP), recency_of(dg.round, t, last, bool(mark & FILE))), []).append(i)
        merged: dict[Recency, list[int]] = {}
        counted: dict[int, list[int]] = {}
        for (t, r), idxs in cells.items():
            pooled_add(grid.setdefault((t, r), PooledSums()), dg, idxs)
            if r != "never":
                merged.setdefault(r, []).extend(idxs)
            if r not in ("never", "file"):
                counted.setdefault(t, []).extend(idxs)
                counted.setdefault(-3, []).extend(idxs)
        for r, idxs in merged.items():
            pooled_add(alone.setdefault(r, PooledSums()), dg, idxs)
        for t, idxs in counted.items():
            pooled_add(by_times.setdefault(t, PooledSums()), dg, idxs)
    if (0, "never") in grid:
        alone["never"] = by_times[0] = grid[(0, "never")]
    return ([pooled_cell(t, r, grid[(t, r)]) for t, r in sorted(grid, key=grid_order)],
            [pooled_cell(-2, r, alone[r]) for r in RECENCIES if r in alone],
            [pooled_bucket(t, by_times[t], never=t == 0) for t in TIMES_ORDER if t in by_times])


RANGES: tuple[str, ...] = ("last10", "last30", "163-", "175-", "all")  # the Progress page's presets, as it writes them


def range_span(spec: str, axis: Sequence[int]) -> tuple[int, int] | None:
    """(first, last) round of the build's round axis that a range covers: "lastN" its last N rounds (crowned or not),
    "S-" from round S on, "all" every round. None when the range's start is outside the build (fewer than N rounds,
    or S before the first round or after the last)."""
    rounds = sorted(axis)
    if not rounds:
        return None
    if spec == "all":
        return rounds[0], rounds[-1]
    if spec.startswith("last"):
        k = int(spec[len("last"):])
        return (rounds[-k], rounds[-1]) if 0 < k <= len(rounds) else None
    if spec.endswith("-"):
        start = int(spec[:-1])
        if not rounds[0] <= start <= rounds[-1]:
            return None
        return next(n for n in rounds if n >= start), rounds[-1]
    raise ValueError(f"unknown range {spec!r}")


def trained_ranges(digests: dict[int, RoundDigest], rounds: Sequence[int], axis: Sequence[int],
                   specs: Sequence[str] = RANGES, whole: tuple | None = None) -> dict[str, TrainedRange]:
    """The three pooled tables (``pooled_cells``) for each range of ``specs``: the same function over only the
    rounds of ``rounds`` (those with data) that the range covers on ``axis``. A question's history is not cut by the
    range: its times trained, rounds since last trained and record before the first training stand in each round's
    digest as its index computed them, from every earlier round of the window; a range only chooses which rounds'
    question-rounds are pooled. A cell from fewer than POOL_MIN_ROUNDS rounds has no range (``without_range``).
    ``whole``: ``pooled_cells`` over every round of ``rounds``, reused for a range that covers them all."""
    out: dict[str, TrainedRange] = {}
    every = [n for n in rounds if has_trained_data(digests[n])]
    for spec in specs:
        span = range_span(spec, axis)
        if span is None:
            continue
        inside = [n for n in every if span[0] <= n <= span[1]]
        full = whole is not None and inside == every
        pooled, alone, by_times = whole if full else pooled_cells(digests[n] for n in inside)
        out[spec] = TrainedRange(first=span[0], last=span[1], rounds=len(inside), trained_times=by_times,
                                 trained_pooled=pooled, trained_recency=alone)
    return out


def judged_keys(verdicts: Iterable[QuestionVerdict]) -> set[str]:
    """Questions on which both judges agree that the key is wrong or the question unclear as written (the rule of the
    page's key checks, readings.keyChecks)."""
    return {v.qid for v in verdicts if v.status == "agreed" and v.key_ruling in ("key_wrong", "unclear")}


def gain_rounds(digests: dict[int, RoundDigest], lists: GainLists, entries: Iterable[EntryRow],
                bars: dict[int, float], generated_at: int = 0, axis: Sequence[int] | None = None) -> GainRounds:
    """gain_rounds.json from the digests of the round indexes and today's lists: every round with a scored entry,
    oldest first, with every scored entry's gain and the challenger's published standard error, and the default
    challengers' grids pooled over those rounds (``pooled_cells``), in all and for each range preset on the build's
    round axis (``trained_ranges``; ``axis``: every round of the build, the digests' rounds when not given)."""
    scored: dict[int, list[EntryRow]] = {}
    for e in entries:
        if e.est is not None:
            scored.setdefault(e.round, []).append(e)
    rounds: list[GainRound] = []
    for n, dg in sorted(digests.items()):
        es = sorted(scored.get(n, []), key=lambda e: e.queue_pos)
        mine = next((e for e in es if e.uid == dg.uid), None)
        g = gain_round(dg, lists, [GainEntry(uid=e.uid, gain=e.est.delta, won=e.status == "winner") for e in es],
                       se=mine.est.se if mine is not None else None, bar=bars.get(n))
        if g is not None and es:
            rounds.append(g)
    pooled, alone, by_times = pooled_cells(digests[r.round] for r in rounds)
    ranges = trained_ranges(digests, [r.round for r in rounds], sorted(digests) if axis is None else axis,
                            whole=(pooled, alone, by_times))
    return GainRounds(generated_at=generated_at, rounds=rounds, trained_pooled=pooled, trained_recency=alone,
                      trained_times=by_times, trained_by_range=ranges,
                      topics=TopicIndex(order=list(TOPICS), labels={k: TOPIC_LABEL[k] for k in TOPICS}))


# ---------------------------------------------------------------------------------------------------------------
# Deriving and caching


class Inputs(BaseModel):
    """What a round's index was computed from; the index is written again when any of it changes."""

    version: int
    files: dict[str, list[int]] = Field(default_factory=dict)  # input file -> [size, mtime in ns]
    markers: dict[str, list[int]] = Field(default_factory=dict)  # full-text kind -> [files, bytes]
    flagged: list[int] = Field(default_factory=list)  # queue positions of flagged entries
    retest_round: int | None = None  # the round that retested this round's crown (its file flags rows "in_retest")
    lineage: list[int] = Field(default_factory=list)  # crowns of the window in the defending model (trained_before)


def _stat(p: Path) -> list[int] | None:
    try:
        st = p.stat()
    except FileNotFoundError:
        return None
    return [st.st_size, st.st_mtime_ns]


def inputs(n: int) -> Inputs:
    crowns = lineage(n).crowns
    paths = [store.cache_path(config.round_rel(n)), store.cache_path(config.batch_rel(n)),
             rollouts.FACTS_DIR / f"{config.round_id(n)}.jsonl.zst", *entry_shards(n).values(),
             *(store.cache_path(config.batch_rel(c)) for c in crowns), guess.round_path(n), guess.VERDICTS_PATH]
    files = {str(p.relative_to(config.HOME)) if p.is_relative_to(config.HOME) else str(p): s
             for p in paths if (s := _stat(p)) is not None}
    markers: dict[str, list[int]] = {}
    for mk in sorted(fulltext.round_dir(n).glob("*.done")):
        m = fulltext.read_marker(n, mk.name[: -len(".done")])
        if m is not None:
            markers[mk.name[: -len(".done")]] = [m.count, m.bytes]
    return Inputs(version=RoundIndex.model_fields["version"].default, files=files, markers=markers,
                  flagged=flagged_positions(n),
                  retest_round=metrics_batch.retest_rounds().get(n) if store.has_batch(n) else None, lineage=crowns)


def _seen(n: int) -> Inputs | None:
    p = inputs_path(n)
    try:
        return Inputs.model_validate_json(p.read_bytes()) if p.exists() else None
    except ValueError:
        return None


class RoundReport(BaseModel):
    round: int
    seconds: float
    bytes: int


class DeriveReport(BaseModel):
    written: list[RoundReport] = Field(default_factory=list)
    unchanged: list[int] = Field(default_factory=list)
    no_draw: list[int] = Field(default_factory=list)  # rounds that made no decision and have no test


def derive_round(n: int, force: bool = False) -> RoundReport | None:
    """Write round ``n``'s index when its inputs changed (always with ``force``); None when skipped or no draw."""
    if store.draw(n) is None:
        return None
    now = inputs(n)
    if not force and index_path(n).exists() and _seen(n) == now:
        p, dp = index_path(n), digest_path(index_path(n))
        if not dp.exists() or dp.stat().st_mtime_ns < p.stat().st_mtime_ns:  # e.g. written before digests existed
            raw = p.read_bytes()
            write_digest(p, raw, controls(n, RoundIndex.model_validate_json(raw)))
        return None
    t0 = time.monotonic()
    idx = build_index(n)
    if idx is None:
        return None
    data = dump_index(idx)
    _write_atomic(index_path(n), data)  # the index first: a crash before the fingerprint only costs a rewrite
    write_digest(index_path(n), data, controls(n, idx))
    _write_atomic(inputs_path(n), now.model_dump_json().encode())
    return RoundReport(round=n, seconds=time.monotonic() - t0, bytes=len(data))


def derive(rounds: list[int] | None = None, force: bool = False, report: DeriveReport | None = None) -> list[int]:
    """The index of every round of the window with a draw (or of ``rounds``), skipping rounds whose inputs did not
    change. Returns the rounds written."""
    out: list[int] = []
    for n in rounds if rounds is not None else store.rounds():
        if store.draw(n) is None:
            if report is not None:
                report.no_draw.append(n)
            continue
        rep = derive_round(n, force)
        if rep is not None:
            out.append(n)
            if report is not None:
                report.written.append(rep)
            print(f"round index r{n}: {rep.seconds:.1f} s, {rep.bytes / 1e6:.2f} MB, peak RSS {_peak_rss_mb():.0f} MB",
                  flush=True)
        elif report is not None:
            report.unchanged.append(n)
    return out


def clear_caches() -> None:
    _flagged_at.cache_clear()
    _before_window.cache_clear()
    firstpass.clear_caches()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python3 -m affinewatch.roundview", description=__doc__.splitlines()[0])
    ap.add_argument("--round", type=int, action="append", help="only this round (repeatable)")
    ap.add_argument("--force", action="store_true", help="write the index even when its inputs did not change")
    a = ap.parse_args(argv)
    rep = DeriveReport()
    t0 = time.monotonic()
    derive(a.round, a.force, rep)
    sizes = [r.bytes for r in rep.written]
    line = (f"{len(rep.written)} round indexes written, {len(rep.unchanged)} unchanged, {len(rep.no_draw)} rounds "
            f"with no test, {time.monotonic() - t0:.0f} s")
    if sizes:
        line += (f"; sizes {min(sizes) / 1e6:.2f} / {statistics.median(sizes) / 1e6:.2f} / {max(sizes) / 1e6:.2f} MB "
                 f"(min / median / max), {sum(sizes) / 1e6:.1f} MB in all")
    print(line + f"; peak RSS {_peak_rss_mb():.0f} MB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
