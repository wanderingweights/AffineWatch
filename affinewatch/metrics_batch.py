"""Crowned training files: one ``BatchSummary`` per crowned round and the training-row shard for the example browser.

For each crowned round r (``store.batch_rounds()``) this writes

- ``derived/batch/r000NNN.json``: ``models.BatchSummary``;
- ``derived/train_rows/r000NNN.json``: ``models.Shard`` with ``questions`` + ``train_rows``.

Definitions follow docs/METRICS.md. The anti-recitation measure is the validator's own code,
vendored below; everything else is cheap set arithmetic over the round files plus two hashed n-gram indexes
(word 10-grams of the file's training targets for key exposure, and word 5-grams that belong to exactly one
active question for "other questions' keys cited").

Run: ``python3 -m affinewatch.metrics_batch [--force] [--round N]``.
"""

from __future__ import annotations

import argparse
import bisect
import hashlib
import math
import os
import random
import re
import resource
import statistics
import sys
import time
import unicodedata
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Iterable, Iterator, Sequence

import numpy as np
from pydantic import BaseModel, Field

from . import catalog as catalog_mod
from . import config, estimator, guess, store
from .catalog import Catalog, TrainingRow
from .models import (
    CHARS_BINS,
    BatchSummary,
    GuessVerdict,
    QuestionCard,
    Recipe,
    Shard,
    StageRecipe,
    SourceGroup,
    TrainRow,
    source_group,
)
from .rollouts import answers_match

BATCH_DIR = config.DERIVED / "batch"
TRAIN_ROWS_DIR = config.DERIVED / "train_rows"

GROUPS: tuple[SourceGroup, ...] = ("miner", "original", "screened")
HEAD_ROLLOUT_LETTERS = frozenset("PFC")  # E (infra error) and - (not run) are not attempts
RECITE_LIMIT = 0.05  # the validator's recite_max_share
NEAR_DUP_JACCARD = 0.8
KEY_EXPOSURE_GRAM = 10
KEY_EXPOSURE_SHORT = 12  # problems shorter than this many words must appear whole and contiguous
KEY_EXPOSURE_MIN_SHARE = 0.5
FOREIGN_GRAM = 5
FOREIGN_WINDOW = 400
PARAPHRASE_CONTAINMENT = 0.25
FOREIGN_MIN_GRAMS = 8  # distinct 5-grams of the other question that must appear (about a dozen of its words)
QUESTION_TEXT_MAX = 2_000
EXCERPT_HEAD = 1_200
EXCERPT_TAIL = 800
FULL_MAX = 20_000
FULL_ROWS = 40
LARGE_FILE_ROWS = 400
LARGE_SAMPLE = 60
LARGE_FLAGGED = 60
SHARD_MAX_BYTES = 1_200_000
SHARD_HEADROOM = 50_000  # room for later known-broken flags and withdrawn reasons (refresh_mutable)

# Training recipe (watch-only flags)
SFT_ONLY_ROWS = 500  # "sft_only_over_500": every stage is imitation and the file has more imitation rows than this
SCHEMA = 2  # bump when a derived field is added; older files gain it through the cheap refresh path
# StageRecipe field -> the recipe key the validator reads. A stage's ``train`` may set only these (admission.py
# STAGE_TRAIN_KEYS); rank, alpha and target_modules sit in the file-level ``train`` only.
STAGE_SETTINGS: dict[str, str] = {
    "learning_rate": "lora_lr",
    "passes": "steps",
    "updates_per_pass": "minibatches",
    "sft_weight": "sft_weight",
    "sample_temperature": "sample_temperature",
    "group_size": "group_size",
    "adam_eps": "adam_eps",
}
FILE_SETTINGS = ("rank", "alpha", "target_modules")

# Copied from seed/scripts/analyse.py. Every FIG match ends in one of the figure nouns, so a substring test on the
# lower-cased text is an exact pre-filter. GUESS is the old guess rule (affinewatch.guess.OLD).
GUESS = guess.OLD
FIG = re.compile(r"(without|no|missing|not (been )?(given|provided|shown)|can'?t see|cannot see|don'?t have)[^.\n]{0,40}(figure|diagram|image|picture)", re.I)
_FIG_NOUNS = ("figure", "diagram", "image", "picture")

# Flags of a training row, in display order, with the weight used to rank "most interesting first".
FLAG_WEIGHT: dict[str, int] = {
    "cites_other_keys": 8,
    "recite_over_5pct": 7,
    "reward1_answer_differs": 5,
    "reward0_answer_matches": 4,
    "known_broken": 4,
    "in_own_test": 3,
    "in_retest": 2,
    "answer_guess": 1,  # affinewatch.guess: guesses its final answer (the verdict, else the phrase)
    "trial_step": 1,  # a guess phrase of the old rule that does not guess the answer
    "figure_remark": 1,
}


# ---------------------------------------------------------------------------------------------------------------
# Vendored from the validator: v2/sn120_v2/recite.py at commit 6d079d41 (origin/affine/merge-after-confirm; the file
# is byte-identical to its last change in f0e19ce3). ``words``, ``PoolIndex``, ``_hashes``, ``ReciteReport`` and
# ``measure_rows`` are faithful copies; do not edit them. ``scan_rows`` below reproduces ``measure_rows`` in one pass
# with the other per-row checks (tested equal).

N = 10
_WORD = re.compile(r"\\[^\W\d_]+|\w+")
SHARED = -1  # an n-gram that occurs in more than one pool task


def words(text: str) -> list[str]:
    """Lowercase NFKC word tokens. LaTeX commands (``\\frac``) and digit runs are words; punctuation is dropped."""
    return _WORD.findall(unicodedata.normalize("NFKC", text).lower())


class PoolIndex:
    """Hashed word 10-grams of the active pool, each with the pool task it came from."""

    def __init__(self, tasks: Iterable[tuple[str, str, str]]) -> None:
        self.vocab: dict[str, int] = {}
        self.task_ids: list[str] = []
        self.grams: dict[int, int] = {}
        for task_id, problem, answer in tasks:
            index = len(self.task_ids)
            self.task_ids.append(str(task_id))
            ids = [self.vocab.setdefault(word, len(self.vocab)) for word in words(f"{problem}\n{answer}")]
            for key in _hashes(ids):
                seen = self.grams.get(key)
                self.grams[key] = index if seen is None or seen == index else SHARED

    def __len__(self) -> int:
        return len(self.task_ids)

    def ids(self, text: str) -> list[int]:
        """Word ids of ``text``; a word that no pool task holds is -1, so no 10-gram over it can match."""
        vocab = self.vocab
        return [vocab.get(word, -1) for word in words(text)]


def _hashes(ids: Sequence[int]) -> Iterator[int]:
    for start in range(len(ids) - N + 1):
        yield hash(tuple(ids[start:start + N]))


@dataclass(frozen=True)
class ReciteReport:
    recited: int
    total: int
    rows: int
    rows_with_foreign_tasks: int
    max_row_share: float

    @property
    def share(self) -> float:
        return self.recited / self.total if self.total else 0.0


def measure_rows(rows: Sequence[tuple[str, str]], index: PoolIndex) -> ReciteReport:
    """Share of target 10-grams found in the pool index and not in the row's own prompt."""
    grams, recited, total, foreign_rows, top = index.grams, 0, 0, 0, 0.0
    own_cache: dict[str, tuple[frozenset[int], frozenset[int]]] = {}
    for prompt, target in rows:
        own = own_cache.get(prompt)
        if own is None:
            hashes = frozenset(_hashes(index.ids(prompt)))
            own = own_cache[prompt] = (hashes, frozenset(grams[key] for key in hashes if key in grams))
        own_hashes, own_tasks = own
        ids = index.ids(target)
        count = max(0, len(ids) - N + 1)
        if not count:
            continue
        hit, tasks, unknown = 0, set(), -N  # the last -1 position, so windows over it skip the lookup
        for end in range(len(ids)):
            if ids[end] < 0:
                unknown = end
            start = end - N + 1
            if start < 0 or unknown >= start:
                continue
            key = hash(tuple(ids[start:end + 1]))
            task = grams.get(key)
            if task is None or key in own_hashes:
                continue
            hit += 1
            if task != SHARED and task not in own_tasks:
                tasks.add(task)
        recited, total = recited + hit, total + count
        top = max(top, hit / count)
        foreign_rows += len(tasks) >= 2
    return ReciteReport(recited, total, len(rows), foreign_rows, top)


# End of the vendored code.
# ---------------------------------------------------------------------------------------------------------------


class ReciteDetail(BaseModel):
    """``measure_rows`` plus per-row counts and the same measure without the own-prompt exclusion."""

    recited: int
    recited_incl_own: int
    total: int
    rows: int
    rows_with_foreign_tasks: int
    max_row_share: float
    row_hits: list[int]
    row_windows: list[int]

    @property
    def share(self) -> float:
        return self.recited / self.total if self.total else 0.0

    @property
    def share_incl_own(self) -> float:
        return self.recited_incl_own / self.total if self.total else 0.0

    def row_share(self, i: int) -> float:
        return self.row_hits[i] / self.row_windows[i] if self.row_windows[i] else 0.0


# ---------------------------------------------------------------------------------------------------------------
# Hashed n-grams in numpy

_MUL = np.uint64(0x9E3779B97F4A7C15)


def _roll(ids: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Polynomial hashes (mod 2**64) of every n-word window of ``ids`` and their start positions.

    Windows over a negative id (an unknown word or a separator) are left out.
    """
    span = len(ids) - n + 1
    if span <= 0:
        return np.empty(0, np.uint64), np.empty(0, np.int64)
    a = (ids.astype(np.int64) + 2).astype(np.uint64)
    h = np.zeros(span, np.uint64)
    for j in range(n):
        h = h * _MUL + a[j:j + span]
    neg = np.concatenate((np.zeros(1, np.int64), np.cumsum(ids < 0)))
    ok = (neg[n:n + span] - neg[:span]) == 0
    return h[ok], np.nonzero(ok)[0]


def window_hashes(ids: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
    """The hash every n-gram index of this module uses: one per ``n``-word window of the word ids ``ids`` that has no
    unknown word in it, with the window's start position."""
    return _roll(ids, n)


def _member(sorted_keys: np.ndarray, h: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(mask of ``h`` found in ``sorted_keys``, the index into ``sorted_keys`` of each element)."""
    if not sorted_keys.size or not h.size:
        return np.zeros(h.size, bool), np.zeros(h.size, np.int64)
    i = np.searchsorted(sorted_keys, h)
    i[i >= sorted_keys.size] = 0
    return sorted_keys[i] == h, i


class KeySet:
    """A sorted array of 64-bit n-gram hashes with a 2**24-slot bitmap in front, so most lookups of absent
    hashes never touch the (cache-unfriendly) binary search."""

    def __init__(self, keys: np.ndarray) -> None:
        self.keys = keys
        self.bits = np.zeros(1 << 24, bool)
        self.bits[(keys >> np.uint64(40)).astype(np.int64)] = True

    @property
    def size(self) -> int:
        return int(self.keys.size)

    def find(self, h: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(positions of ``h`` found, index into ``keys`` of each found one)."""
        if not self.keys.size or not h.size:
            return np.empty(0, np.int64), np.empty(0, np.int64)
        pos = np.nonzero(self.bits[(h >> np.uint64(40)).astype(np.int64)])[0]
        if not pos.size:
            return pos, pos
        hh = h[pos]
        order = np.argsort(hh, kind="stable")  # sorted queries walk the keys in order: far fewer cache misses
        i = np.empty(hh.size, np.int64)
        i[order] = np.searchsorted(self.keys, hh[order])
        i[i >= self.keys.size] = 0
        ok = self.keys[i] == hh
        return pos[ok], i[ok]


def _uniq(h: np.ndarray) -> np.ndarray:
    """Sorted distinct values (a plain sort; faster here than ``np.unique``)."""
    if not h.size:
        return h
    a = np.sort(h)
    keep = np.ones(a.size, bool)
    keep[1:] = a[1:] != a[:-1]
    return a[keep]


def _concat(parts: list[np.ndarray]) -> np.ndarray:
    return np.concatenate(parts) if parts else np.empty(0, np.int64)


_SEP = np.full(1, -1, np.int64)


class PoolTools:
    """Everything derived from one active pool: the validator's ``PoolIndex`` in numpy (the same vocab; its
    10-grams keyed by a 64-bit polynomial hash, each with its task or SHARED), and the word 5-grams that belong
    to exactly one active question (for "other questions' keys cited")."""

    def __init__(self, tasks: Sequence[tuple[str, str, str]]) -> None:
        self.vocab = pool_vocab(tasks)
        vocab = self.vocab
        self.qids = [str(t[0]) for t in tasks]
        self.qindex = {q: i for i, q in enumerate(self.qids)}
        self.keys = [unicodedata.normalize("NFKC", t[2]).lower().strip() for t in tasks]
        self.problems = [t[1] for t in tasks]
        full: list[np.ndarray] = []
        full_owner: list[np.ndarray] = []
        prob: list[np.ndarray] = []
        prob_owner: list[np.ndarray] = []
        for qi, (_, problem, answer) in enumerate(tasks):
            # words(problem + "\n" + answer) == words(problem) + words(answer): no token spans a newline
            p = np.array([vocab[w] for w in cached_words(problem)], dtype=np.int64)
            a = np.array([vocab[w] for w in cached_words(answer)], dtype=np.int64)
            full += [p, a, _SEP]
            full_owner.append(np.full(p.size + a.size + 1, qi, np.int64))
            prob += [p, _SEP]
            prob_owner.append(np.full(p.size + 1, qi, np.int64))
        # 10-grams of problem + answer, each with its task or SHARED, as the validator's index has them
        h, st = _roll(_concat(full), N)
        keys, owner, n_owners = _owners(h, _concat(full_owner)[st])
        self.task10 = np.where(n_owners == 1, owner, SHARED)
        self.fast10 = KeySet(keys)
        # 5-grams of problem text that belong to exactly one question
        h, st = _roll(_concat(prob), FOREIGN_GRAM)
        keys, owner, n_owners = _owners(h, _concat(prob_owner)[st])
        alone = n_owners == 1
        self.uniq5 = KeySet(keys[alone])
        self.owner5 = owner[alone]

    def recite_row(self, h: np.ndarray, own10: np.ndarray, own_tasks: frozenset[int]) -> tuple[int, int, int]:
        """(hits, hits including the own prompt's n-grams, distinct foreign tasks) of one target's 10-gram hashes:
        the vendored ``measure_rows`` inner loop, vectorised."""
        k, i = self.fast10.find(h)
        if not k.size:
            return 0, 0, 0
        task = self.task10[i]
        not_own = ~np.isin(h[k], own10) if own10.size else np.ones(k.size, bool)
        hit = int(not_own.sum())
        t = task[not_own]
        foreign = {x for x in np.unique(t[t != SHARED]).tolist() if x not in own_tasks}
        return hit, int(k.size), len(foreign)


def _owners(h: np.ndarray, owner: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Distinct hashes (sorted), the first owner of each, and how many distinct owners each has."""
    if not h.size:
        e = np.empty(0, np.int64)
        return h, e, e
    order = np.lexsort((owner, h))
    h, owner = h[order], owner[order]
    pair = np.ones(h.size, bool)
    pair[1:] = (h[1:] != h[:-1]) | (owner[1:] != owner[:-1])
    h, owner = h[pair], owner[pair]
    first = np.ones(h.size, bool)
    first[1:] = h[1:] != h[:-1]
    starts = np.nonzero(first)[0]
    counts = np.diff(np.append(starts, h.size))
    return h[starts], owner[starts], counts


@lru_cache(maxsize=None)
def cached_words(text: str) -> tuple[str, ...]:
    """``words(text)`` for question texts, which recur in every round's pool."""
    return tuple(words(text))


def word_ends(norm: str) -> list[int]:
    """Where each word of ``words`` ends in ``norm``, a text already NFKC-normalised and lower-cased."""
    return [m.end() for m in _WORD.finditer(norm)]


def pool_vocab(tasks: Iterable[tuple[str, str, str]]) -> dict[str, int]:
    """``PoolIndex(tasks).vocab``: word ids in first-seen order over problem then answer of each task (tested
    equal); ``words(problem + "\n" + answer)`` is ``words(problem) + words(answer)`` since no token spans a
    newline. Question word lists are cached across rounds."""
    vocab: dict[str, int] = {}
    for _, problem, answer in tasks:
        for word in (*cached_words(problem), *cached_words(answer)):
            vocab.setdefault(word, len(vocab))
    return vocab


@lru_cache(maxsize=1)
def pool_tools(active_sha: str) -> PoolTools:
    """The recitation index of one active pool, built as the validator does: (id, problem, answer) of each
    active question, in sorted id order, with catalog text."""
    cat = catalog_mod.load_catalog()
    ids = store.active_by_sha(active_sha) or frozenset()
    return PoolTools([(q.id, q.problem, q.answer) for qid in sorted(ids) if (q := cat.get(qid)) is not None])


class TargetGrams:
    """Word 10-grams of every training target of a file, hashed once, to test whether a problem is reproduced.

    ``vocab`` must hold every word of every problem that will be tested (target words outside it become -1:
    no window over them can match such a problem). ``scan_rows`` maps each target through this vocab once.
    """

    def __init__(self, vocab: dict[str, int]) -> None:
        self.vocab = vocab
        self._parts: list[np.ndarray] = []
        self._hashes: list[np.ndarray] = []
        self.ids = np.empty(0, np.int32)
        self.grams = np.empty(0, np.uint64)

    def add(self, arr: np.ndarray, h10: np.ndarray) -> None:
        """One target: its word ids and the hashes of its 10-word windows (``_roll(arr, 10)[0]``)."""
        self._parts.append(arr.astype(np.int32))
        self._parts.append(np.full(1, -1, np.int32))
        self._hashes.append(_uniq(h10))

    def finish(self) -> "TargetGrams":
        self.ids = np.concatenate(self._parts) if self._parts else np.empty(0, np.int32)
        self.grams = _uniq(np.concatenate(self._hashes)) if self._hashes else np.empty(0, np.uint64)
        self._parts, self._hashes = [], []
        return self

    def _contains(self, q: np.ndarray) -> bool:
        m = q.size
        ids = self.ids
        if ids.size < m:
            return False
        c = np.nonzero(ids[: ids.size - m + 1] == q[0])[0]
        for j in range(1, m):
            if not c.size:
                return False
            c = c[ids[c + j] == q[j]]
        return bool(c.size)

    def reproduced(self, problem: str) -> bool:
        """At least half of the problem's word 10-grams occur in targets; under 12 words, the whole sequence does."""
        vocab = self.vocab
        q = np.array([vocab.get(w, -1) for w in cached_words(problem)], dtype=np.int64)
        m = q.size
        if m == 0:
            return False
        if m < KEY_EXPOSURE_SHORT:
            return not (q < 0).any() and self._contains(q)
        total = m - KEY_EXPOSURE_GRAM + 1
        h, _ = _roll(q, KEY_EXPOSURE_GRAM)
        if h.size < KEY_EXPOSURE_MIN_SHARE * total:
            return False
        found, _ = _member(self.grams, h)
        return int(found.sum()) >= KEY_EXPOSURE_MIN_SHARE * total


def key_exposure(ids: Sequence[str], keyed: set[str], grams: TargetGrams, cat: Catalog) -> float | None:
    """Share of draw positions whose key the file made available: trained with a reward-1 or SFT target, or its
    problem text reproduced in a target."""
    if not ids:
        return None
    memo: dict[str, bool] = {}
    hit = 0
    for t in ids:
        v = memo.get(t)
        if v is None:
            q = cat.get(t)
            v = memo[t] = t in keyed or (q is not None and grams.reproduced(q.problem))
        hit += v
    return hit / len(ids)


def _key_ok(key: str) -> bool:
    return len(key) >= 3 and not re.fullmatch(r"\d{1,2}", key)


def key_after(norm: str, key: str, at: int) -> bool:
    """``key`` occurs in ``norm[at:at + 400]`` as a whole token (not inside a longer word or number)."""
    seg = norm[at:at + FOREIGN_WINDOW + len(key)]
    j = seg.find(key)
    while 0 <= j <= FOREIGN_WINDOW:
        before = seg[j - 1] if j > 0 else (norm[at - 1] if at > 0 else " ")
        after = seg[j + len(key)] if j + len(key) < len(seg) else " "
        if not (key[0].isalnum() and before.isalnum()) and not (key[-1].isalnum() and after.isalnum()):
            return True
        j = seg.find(key, j + 1)
    return False


class ScanResult(BaseModel):
    recite: ReciteDetail
    cites: list[str | None]  # per row: the other question whose text and key it carries


def scan_rows(rows: Sequence[tuple[str, str, str | None]], tools: PoolTools | None, grams: TargetGrams) -> ScanResult:
    """One pass over every (prompt, target, own question id): tokenise each target once and feed the
    recitation measure, the other-questions'-keys check and the key-exposure n-grams.

    ``grams.vocab`` must start with the pool's vocab (same ids) when ``tools`` is given; words it adds beyond
    the pool's never occur in a pool n-gram, so they act like the validator's -1 for the pool lookups.

    The recitation counts are the vendored ``measure_rows`` loop in numpy: the same word ids, windows, own-prompt
    exclusion and foreign-task rule, keyed by a 64-bit polynomial hash of the id window instead of Python's
    tuple hash (so they can differ only on a 64-bit hash collision). Tested equal to ``measure_rows``.
    """
    recited = recited_incl = total = foreign_rows = 0
    top = 0.0
    row_hits: list[int] = []
    row_windows: list[int] = []
    cites: list[str | None] = []
    own_cache: dict[str, tuple[np.ndarray, frozenset[int], np.ndarray]] = {}
    vocab = grams.vocab
    cat = catalog_mod.load_catalog()
    for prompt, target, own_qid in rows:
        ids = [vocab.get(w, -1) for w in words(target)]
        arr = np.asarray(ids, dtype=np.int64)
        h, starts = _roll(arr, N)
        grams.add(arr, h)
        if tools is None:
            row_hits.append(0)
            row_windows.append(0)
            cites.append(None)
            continue
        own = own_cache.get(prompt)
        if own is None:
            pv = tools.vocab
            p_arr = np.asarray([pv.get(w, -1) for w in words(prompt)], dtype=np.int64)
            own10 = _uniq(_roll(p_arr, N)[0])
            k, i = tools.fast10.find(own10)
            own_tasks = frozenset(x for x in tools.task10[i].tolist() if x != SHARED)
            own = own_cache[prompt] = (own10, own_tasks, _uniq(_roll(p_arr, FOREIGN_GRAM)[0]))
        own10, own_tasks, own5 = own
        count = max(0, len(ids) - N + 1)
        if count:
            hit, hit_incl, n_foreign = tools.recite_row(h, own10, own_tasks)
            recited, recited_incl, total = recited + hit, recited_incl + hit_incl, total + count
            top = max(top, hit / count)
            foreign_rows += n_foreign >= 2
            row_hits.append(hit)
            row_windows.append(count)
        else:
            row_hits.append(0)
            row_windows.append(0)
        own_q = cat.get(own_qid) if own_qid else None
        cites.append(_cites(tools, target, arr, own_qid, own5, catalog_mod.strip_prompt(prompt),
                            own_q.answer if own_q else None))
    return ScanResult(
        recite=ReciteDetail(recited=recited, recited_incl_own=recited_incl, total=total, rows=len(rows),
                            rows_with_foreign_tasks=foreign_rows, max_row_share=top, row_hits=row_hits,
                            row_windows=row_windows),
        cites=cites,
    )


def _paraphrase(a: str, b: str) -> bool:
    """Two problem texts that share at least a quarter of the shorter one's word 3-shingles."""
    sa, sb = _shingles(a), _shingles(b)
    return bool(sa and sb) and len(sa & sb) >= PARAPHRASE_CONTAINMENT * min(len(sa), len(sb))


def _cites(tools: PoolTools, target: str, arr: np.ndarray, own_qid: str | None, own5: np.ndarray,
           own_problem: str, own_key: str | None) -> str | None:
    """Another active question whose wording the target reproduces (at least ``FOREIGN_MIN_GRAMS`` distinct
    5-grams that belong to it alone, none of them in the row's own prompt) followed within 400 characters by
    its key as a whole token. A paraphrase of the row's own question (the pool sometimes holds one question
    twice, reworded or translated) is not a citation: its key must differ from the own key and its text must
    not share a quarter of its word 3-shingles with the own problem."""
    h, starts = _roll(arr, FOREIGN_GRAM)
    k, i = tools.uniq5.find(h)
    if not k.size:
        return None
    q = tools.owner5[i]
    hk = h[k]
    st = starts[k]
    own_q = tools.qindex.get(own_qid, -2) if own_qid else -2
    keep = q != own_q
    if own5.size:
        keep &= ~np.isin(hk, own5)
    q, hk, st = q[keep], hk[keep], st[keep]
    if q.size < FOREIGN_MIN_GRAMS:
        return None
    order = np.lexsort((hk, q))
    q, hk, st = q[order], hk[order], st[order]
    new_pair = np.ones(q.size, bool)
    new_pair[1:] = (q[1:] != q[:-1]) | (hk[1:] != hk[:-1])
    qs, n_grams = np.unique(q[new_pair], return_counts=True)
    cand = [int(x) for x, c in zip(qs.tolist(), n_grams.tolist()) if c >= FOREIGN_MIN_GRAMS and _key_ok(tools.keys[x])
            and not (own_key is not None and answers_match(tools.keys[x], own_key))
            and not _paraphrase(tools.problems[x], own_problem)]
    if not cand:
        return None
    sel = np.isin(q, np.asarray(cand, dtype=np.int64))
    hs, hq = st[sel], q[sel]
    order = np.lexsort((hq, hs))
    norm = unicodedata.normalize("NFKC", target).lower()
    ends: list[int] = []
    it = _WORD.finditer(norm)  # word ends, read only as far as the hits need
    for s, x in zip(hs[order].tolist(), hq[order].tolist()):
        need = s + FOREIGN_GRAM - 1
        while len(ends) <= need:
            ends.append(next(it).end())
        if key_after(norm, tools.keys[x], ends[need]):
            return tools.qids[x]
    return None


# ---------------------------------------------------------------------------------------------------------------
# Near-duplicate prompts (only used when a prompt has no exact catalog match)


def _shingles(text: str) -> frozenset[tuple[str, ...]]:
    w = words(text)
    return frozenset(tuple(w[i:i + 3]) for i in range(len(w) - 2))


@lru_cache(maxsize=1)
def _catalog_shingle_sizes(cat_key: str) -> list[tuple[str, int]]:
    cat = catalog_mod.load_catalog()
    return [(q.id, len(_shingles(q.problem))) for q in cat.values()]


def best_shingle_match(prompt: str, cat: Catalog, sizes: list[tuple[str, int]] | None = None) -> tuple[str | None, float]:
    """The catalog question whose word-3-shingle set is closest (Jaccard) to the prompt's problem text."""
    a = _shingles(catalog_mod.strip_prompt(prompt))
    if not a:
        return None, 0.0
    if sizes is None:
        sizes = [(q.id, len(_shingles(q.problem))) for q in cat.values()]
    lo, hi = len(a) * NEAR_DUP_JACCARD, len(a) / NEAR_DUP_JACCARD  # Jaccard >= j needs j <= |B|/|A| <= 1/j
    best, best_j = None, 0.0
    for qid, size in sizes:
        if size < lo or size > hi:
            continue
        b = _shingles(cat[qid].problem)
        inter = len(a & b)
        j = inter / (len(a) + len(b) - inter) if inter else 0.0
        if j > best_j:
            best, best_j = qid, j
    return best, best_j


def near_dup_count(prompts: Sequence[str], cat: Catalog, sizes: list[tuple[str, int]] | None = None) -> int:
    """Prompts whose best word-3-shingle Jaccard against any catalog problem is at least 0.8."""
    if not prompts:
        return 0
    if sizes is None:
        sizes = _catalog_shingle_sizes(cat.key) if cat is catalog_mod.load_catalog() else None
    return sum(best_shingle_match(p, cat, sizes)[1] >= NEAR_DUP_JACCARD for p in prompts)


# ---------------------------------------------------------------------------------------------------------------
# Head ledger: head passes / rollouts per question, per round (both samples, anchors included)


@lru_cache(maxsize=None)
def head_counts(n: int) -> dict[str, tuple[int, int]]:
    """Question -> (passes, answers) of the defending model in round ``n``: both samples, easy-check questions
    included; P, F and C are answers, E and "-" are not."""
    d = store.draw(n)
    out: dict[str, tuple[int, int]] = {}
    if d is None:
        return out
    for i, t in enumerate(d.task_ids):
        p = k = 0
        for s in d.head:
            if i < len(s) and s[i] in HEAD_ROLLOUT_LETTERS:
                k += 1
                p += s[i] == "P"
        if k:
            op, ok = out.get(t, (0, 0))
            out[t] = (op + p, ok + k)
    return out


def head_ledger(r: int, ids: Iterable[str]) -> dict[str, tuple[int, int]]:
    """(head passes, head rollouts) over the window's rounds before r, for each of ``ids`` that has any."""
    want = set(ids)
    out: dict[str, tuple[int, int]] = {}
    for k in store.rounds():
        if k >= r:
            break
        for t, (p, n) in head_counts(k).items():
            if t in want:
                op, on = out.get(t, (0, 0))
                out[t] = (op + p, on + n)
    return out


def predicted_pass(irt: dict | None, qid: str) -> float | None:
    if not irt:
        return None
    row = irt["tasks"].get(qid)
    if row is None:
        return None
    x = float(row[0]) - float(irt["head_ability"])
    return 1.0 / (1.0 + math.exp(min(700.0, x)))


def earlier_solve_rate(qid: str, ledger: dict[str, tuple[int, int]], irt: dict | None, cat: Catalog) -> float | None:
    p, n = ledger.get(qid, (0, 0))
    if n >= 2:
        return p / n
    v = predicted_pass(irt, qid)
    if v is not None:
        return v
    q = cat.get(qid)
    return float(q.prior_p) if q is not None and q.prior_p is not None else None


def hist10(values: Iterable[float | None]) -> list[int]:
    out = [0] * 10
    for v in values:
        if v is not None:
            out[min(9, max(0, int(v * 10 + 1e-9)))] += 1
    return out


def chars_hist(lengths: Iterable[int]) -> list[int]:
    out = [0] * (len(CHARS_BINS) + 1)
    for n in lengths:
        out[bisect.bisect_right(CHARS_BINS, n)] += 1
    return out


def group_counts(ids: Iterable[str]) -> dict[SourceGroup, int]:
    c = Counter(source_group(t) for t in ids)
    return {g: c.get(g, 0) for g in GROUPS}


# ---------------------------------------------------------------------------------------------------------------
# Row-level helpers


def _last_boxed_in(s: str) -> str | None:
    start = s.rfind("\\boxed")
    while start >= 0:
        j = start + len("\\boxed")
        while j < len(s) and s[j] == " ":
            j += 1
        if j < len(s) and s[j] == "{":
            depth = 0
            for k in range(j, len(s)):
                c = s[k]
                if c == "{":
                    depth += 1
                elif c == "}":
                    depth -= 1
                    if depth == 0:
                        return s[j + 1:k]
            return s[j + 1:]
        start = s.rfind("\\boxed", 0, start)
    return None


def last_boxed(text: str) -> str | None:
    """Content of the last ``\\boxed{}`` after ``</think>`` when there is one, else the last in the text."""
    i = text.rfind("</think>")
    if i >= 0:
        b = _last_boxed_in(text[i:])
        if b is not None:
            return b
    return _last_boxed_in(text)


def has_guess(text: str) -> bool:
    """The old guess rule (``guess.has_old``)."""
    return guess.has_old(text)


def guess_flags(text: str, verdicts: dict[str, GuessVerdict]) -> list[str]:
    """A row's guess flags: "answer_guess" and "trial_step" (``guess.flags``)."""
    answer, trial = guess.flags(guess.marks(text)[0], verdicts)
    return [f for f, on in (("answer_guess", answer), ("trial_step", trial)) if on]


def has_figure_remark(text: str) -> bool:
    """``FIG.search(text)``, run only on windows that end at a figure noun (every match ends in one)."""
    low = text.lower()
    if len(low) != len(text):
        return FIG.search(text) is not None
    for noun in _FIG_NOUNS:
        i = low.find(noun)
        while i >= 0:  # a match is at most about 60 characters before its noun
            if FIG.search(text, max(0, i - 120), i + len(noun)):
                return True
            i = low.find(noun, i + 1)
    return False


def excerpt(text: str) -> tuple[str, str]:
    if len(text) < EXCERPT_HEAD + EXCERPT_TAIL:
        return text, ""
    return text[:EXCERPT_HEAD], text[-EXCERPT_TAIL:]


# ---------------------------------------------------------------------------------------------------------------
# Training recipe


def published_settings() -> dict[str, dict]:
    """``contract.miner_settable`` of the cached ``public/mining.json``, by key (default, low, high, ...).

    This is the contract as published today: defaults and bounds of past rounds may have differed.
    """
    rows = ((store.mining() or {}).get("contract") or {}).get("miner_settable") or []
    return {str(r["key"]): r for r in rows if "key" in r}


def with_updates(recipe: Recipe) -> Recipe:
    """The recipe with its weight updates counted: per stage, passes x updates per pass (an unset one at its published
    default, 1 when the file gives none), and the stages' totals by kind. An imitation stage's updates are
    supervised (SFT), a reinforcement stage's are GRPO; a stage that holds both kinds of rows counts as mixed."""
    def setting(value: int | None, name: str) -> int:
        return int(value) if value is not None else int(recipe.defaults.get(name) or 1)

    stages = [st.model_copy(update={"updates": setting(st.passes, "steps") * setting(st.updates_per_pass, "minibatches")})
              for st in recipe.stages]
    total = {kind: sum(st.updates or 0 for st in stages if st.kind == kind) for kind in ("imitation", "reinforcement", "mixed")}
    return recipe.model_copy(update={"stages": stages, "updates_imitation": total["imitation"],
                                     "updates_reinforcement": total["reinforcement"], "updates_mixed": total["mixed"]})


def batch_recipe(b: dict, settings: dict[str, dict] | None = None) -> Recipe:
    """How a training file asked to be trained, settings resolved as the validator does: a v4 stage's
    ``train`` overrides the file's ``train`` (``Recipe.for_miner`` applied twice); flat v1-v3 files are one stage
    with the file's ``train``. Unset settings stay None, and their published default goes in ``defaults``."""
    settings = published_settings() if settings is None else settings
    top = b.get("train") or {}
    stages: list[StageRecipe] = []
    used: set[str] = {k for k in top}
    unset: set[str] = {k for k in FILE_SETTINGS if k not in top}
    for st in catalog_mod.batch_stages(b):
        groups = st.get("groups") or []
        sft = st.get("sft") or []
        train = {**top, **(st.get("train") or {})} if b.get("stages") else dict(top)
        used |= set(st.get("train") or {})
        vals = {f: train.get(k) for f, k in STAGE_SETTINGS.items()}
        unset |= {STAGE_SETTINGS[f] for f, v in vals.items() if v is None}
        kind = "mixed" if groups and sft else ("imitation" if sft else "reinforcement")
        stages.append(StageRecipe(kind=kind, sft_rows=len(sft), prompts=len(groups),
                                  rollouts=sum(len(g.get("rollouts") or []) for g in groups), **vals))
    defaults = {k: settings[k]["default"] for k in sorted(unset) if k in settings}
    bounds = {k: [settings[k]["low"], settings[k]["high"]] for k in sorted(used)
              if k in settings and not settings[k].get("choices")}
    lr_default = settings.get("lora_lr", {}).get("default")
    lrs: list[float] = []
    for x in stages:
        lr = x.learning_rate if x.learning_rate is not None else lr_default
        if lr is not None and float(lr) not in lrs:
            lrs.append(float(lr))
    sft_rows = sum(x.sft_rows for x in stages)
    rl_rows = sum(x.rollouts for x in stages)
    flags: list[str] = []
    if stages and all(x.kind == "imitation" for x in stages) and sft_rows > SFT_ONLY_ROWS:
        flags.append("sft_only_over_500")
    lo, hi = (settings.get("lora_lr") or {}).get("low"), (settings.get("lora_lr") or {}).get("high")
    if any(lr in (lo, hi) for lr in lrs):
        flags.append("lr_at_bound")
    return with_updates(Recipe(
        format=str(b.get("version") or ""),
        adapter_size=int(top["rank"]) if top.get("rank") is not None else None,
        alpha=float(top["alpha"]) if top.get("alpha") is not None else None,
        target_modules=list(top.get("target_modules") or []),
        stages=stages,
        sft_rows=sft_rows,
        rl_prompts=sum(x.prompts for x in stages),
        sft_share=sft_rows / (sft_rows + rl_rows) if sft_rows + rl_rows else 0.0,
        learning_rates=lrs,
        defaults=defaults,
        bounds=bounds,
        flags=flags,
    ))


# ---------------------------------------------------------------------------------------------------------------
# Rounds


def retest_rounds() -> dict[int, int]:
    """crown round -> the round whose ``confirmation.pending_round_id`` names it (recomputed as rounds arrive)."""
    return _retest_map(tuple(store.all_rounds()))


@lru_cache(maxsize=2)
def _retest_map(all_rounds: tuple[int, ...]) -> dict[int, int]:
    out: dict[int, int] = {}
    for k in all_rounds:
        pend = (store.round(k).get("confirmation") or {}).get("pending_round_id")
        if pend:
            out.setdefault(config.round_num(pend), k)
    return out


def _mutable_paths() -> list[Path]:
    return [store.cache_path(config.WITHDRAWN), config.AUDIT_DIR / "verdicts_merged.json",
            config.AUDIT_DIR / "sample.json"]


def mutable_key() -> str:
    """Fingerprint of the inputs that grow after a round closed: the withdrawn list and the hand audit."""
    stats = tuple((str(p), p.stat().st_size, p.stat().st_mtime_ns) if p.exists() else (str(p), -1, -1)
                  for p in _mutable_paths())
    return _mutable_key(stats)


@lru_cache(maxsize=4)
def _mutable_key(stats: tuple) -> str:
    h = hashlib.sha256(b"metrics-batch-mutable-v1")
    for path, size, _ in stats:
        h.update(path.encode())
        p = Path(path)
        h.update(p.read_bytes() if size >= 0 and p.exists() else b"<missing>")
    return h.hexdigest()


def known_broken() -> frozenset[str]:
    """Withdrawn at any time, or an audit verdict other than OK (grows as the withdrawn list grows)."""
    return _known_broken(mutable_key())


@lru_cache(maxsize=2)
def _known_broken(key: str) -> frozenset[str]:
    return frozenset(store.withdrawn()) | frozenset(a.id for a in store.audit_rows() if not a.ok)


def _winner_string(d: store.Draw) -> str | None:
    if d.winner:
        return d.winner
    q = d.winner_queue_pos
    return d.entries.get(q) if q is not None else None


class RowFacts(BaseModel):
    """What we work out about one training row before choosing which rows to show."""

    row: int
    stage: int
    kind: str
    qid: str | None
    reward: float
    boxed: str | None
    key_match: bool | None
    n_chars: int
    recite_share: float
    cites: str | None = None
    flags: list[str] = Field(default_factory=list)

    @property
    def score(self) -> int:
        return sum(FLAG_WEIGHT[f] for f in self.flags)


def row_facts(rows: Sequence[TrainingRow], row_qid: Sequence[str | None], scan: ScanResult, cat: Catalog,
              in_test: set[str], in_retest: set[str], broken: frozenset[str] | set[str] = frozenset()) -> list[RowFacts]:
    """What each row of a training file shows, from one ``scan_rows`` pass over the file: its final answer against
    the key, its share of copied pool text, and its flags, in the order they are worked out (``refresh_mutable`` puts
    them in display order). ``in_test`` and ``in_retest`` hold the question ids of the round's test and of its
    retest, ``broken`` the questions known to be broken today; left empty, no row gets the flag that changes later.
    ``compute_round`` and the round index (``roundview``) both read the rows through this one rule."""
    out: list[RowFacts] = []
    verdicts = guess.verdicts()
    for i, (x, q) in enumerate(zip(rows, row_qid)):
        qq = cat.get(q) if q else None
        bx = last_boxed(x.output)
        km = answers_match(bx, qq.answer) if (bx is not None and qq is not None) else None
        rs = scan.recite.row_share(i)
        fl: list[str] = []
        if q in in_test:
            fl.append("in_own_test")
        if q in in_retest:
            fl.append("in_retest")
        if q in broken:
            fl.append("known_broken")
        fl.extend(guess_flags(x.output, verdicts))
        if has_figure_remark(x.output):
            fl.append("figure_remark")
        if rs > RECITE_LIMIT:
            fl.append("recite_over_5pct")
        if scan.cites[i]:
            fl.append("cites_other_keys")
        if x.reward >= 0.5 and km is False:
            fl.append("reward1_answer_differs")
        if x.reward < 0.5 and km is True:
            fl.append("reward0_answer_matches")
        out.append(RowFacts(row=i, stage=x.stage, kind=x.kind, qid=q, reward=x.reward, boxed=bx, key_match=km,
                            n_chars=len(x.output), recite_share=rs, cites=scan.cites[i], flags=fl))
    return out


class BatchResult(BaseModel):
    summary: BatchSummary
    shard: Shard


def _paths(n: int) -> tuple[Path, Path]:
    rid = config.round_id(n)
    return BATCH_DIR / f"{rid}.json", TRAIN_ROWS_DIR / f"{rid}.json"


def _write_atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(".tmp-" + path.name)
    tmp.write_bytes(data)
    os.replace(tmp, path)


def compute_round(n: int) -> BatchResult:
    """BatchSummary and the training-row shard of crowned round n (no file IO beyond the cache)."""
    b = store.batch(n)
    if b is None:
        raise FileNotFoundError(f"round {n} has no crowned training file cached")
    cat = catalog_mod.load_catalog()
    r = store.round(n)
    d = store.draw(n)
    irt = store.irt_for_round(n)
    sha = store.active_sha(n)
    active = store.active(n) or frozenset()
    broken = known_broken()
    wd = store.withdrawn()
    audit = {a.id: a for a in store.audit_rows()}

    rows: list[TrainingRow] = catalog_mod.batch_rows(b)
    prompts = catalog_mod.batch_prompts(b)
    pid: dict[str, str | None] = {p: cat.id_for_prompt(p) for p in prompts}
    trained: set[str] = {q for q in pid.values() if q is not None}
    unmapped = [p for p, q in pid.items() if q is None]
    row_qid = [pid[x.prompt] for x in rows]
    keyed = {q for x, q in zip(rows, row_qid) if q is not None and (x.kind == "imitation" or x.reward >= 0.5)}

    # Recipe
    stages_out = []
    for si, st in enumerate(catalog_mod.batch_stages(b)):
        groups = st.get("groups") or []
        stages_out.append({"stage": si, "train": st.get("train") or {}, "groups": len(groups),
                           "rollouts": sum(len(g.get("rollouts") or []) for g in groups),
                           "sft": len(st.get("sft") or [])})
    rewards = Counter(f"{x.reward:g}" for x in rows)

    # Test, retest
    gate_ids = d.gate_ids if d else []
    gate_set = set(gate_ids)
    rt = retest_rounds().get(n)
    rd = store.draw(rt) if rt is not None else None
    retest_ids = rd.gate_ids if rd else []
    retest_set = set(retest_ids)
    conf = (store.round(rt).get("confirmation") or {}) if rt is not None else {}

    overlap = trained & gate_set
    n_tasks = int(r.get("n_tasks") or 0)
    pis: list[float] | None = None
    if irt:
        mt = float(irt["mass_total"])
        tasks = irt["tasks"]
        pis = [min(1.0, n_tasks * float(tasks[t][3]) / mt) for t in sorted(trained) if t in tasks]
    exp_overlap = math.fsum(pis) if pis is not None else None
    p_overlap = estimator.poisson_binomial_upper_tail(pis, len(overlap)) if pis is not None else None

    base_ids = {q for p in prompts if (q := cat.base_id_for_prompt(p)) is not None}

    # Earlier solve rates
    need = trained | set(active) | gate_set
    ledger = head_ledger(n, need)
    sr = {t: earlier_solve_rate(t, ledger, irt, cat) for t in need}
    trained_sr = [sr[t] for t in trained if sr[t] is not None]

    # One pass over the targets: recitation (the validator's measure), other questions' keys, key-exposure n-grams
    tools = pool_tools(sha) if sha and active else None
    vocab = dict(tools.vocab) if tools else {}
    for t in {*gate_ids, *retest_ids}:
        if (q := cat.get(t)) is not None:
            for w in cached_words(q.problem):
                vocab.setdefault(w, len(vocab))
    grams = TargetGrams(vocab)
    scan = scan_rows([(x.prompt, x.output, q) for x, q in zip(rows, row_qid)], tools, grams)
    rec, cites = scan.recite, scan.cites
    grams.finish()
    kx_test = key_exposure(gate_ids, keyed, grams, cat) if d else 0.0
    kx_retest = key_exposure(retest_ids, keyed, grams, cat) if rd else None
    del grams

    # Gains
    gain_t = gain_u = None
    if d is not None:
        w = _winner_string(d)
        if w and d.head:
            gain_t = estimator.paired_est(d.gate_positions_of(trained), d.weights, w, d.head)
            gain_u = estimator.paired_est(d.gate_positions_not_in(trained), d.weights, w, d.head)

    lengths = [len(x.output) for x in rows]
    mix = group_counts(trained)
    broken_trained = len(trained & broken)

    # Row facts
    facts = row_facts(rows, row_qid, scan, cat, gate_set, retest_set, broken)

    summary = BatchSummary(
        round=n,
        uid=int(r.get("winner_uid")) if r.get("winner_uid") is not None else -1,
        hotkey=str(b.get("hotkey") or ""),
        version=str(b.get("version") or ""),
        train=b.get("train") or {},
        stages=stages_out,
        n_prompts=len(prompts),
        n_rows=len(rows),
        n_sft=sum(x.kind == "imitation" for x in rows),
        unmapped=len(unmapped),
        near_dup_unmapped=near_dup_count(unmapped, cat) if unmapped else 0,
        pool_coverage=len(trained & active) / len(active) if active else 0.0,
        mix=mix,
        mix_pool=group_counts(active),
        mix_test=group_counts(gate_ids),
        miner_share=mix["miner"] / len(trained) if trained else 0.0,
        solve_rate_hist=hist10(trained_sr),
        solve_rate_hist_pool=hist10(sr[t] for t in active),
        solve_rate_hist_test=hist10(sr[t] for t in gate_ids),
        solve_rate_median=statistics.median(trained_sr) if trained_sr else None,
        chars_hist_reward1=chars_hist(len(x.output) for x in rows if x.reward >= 0.5),
        chars_hist_reward0=chars_hist(len(x.output) for x in rows if x.reward < 0.5),
        chars_median=float(statistics.median(lengths)) if lengths else 0.0,
        chars_p90=float(np.percentile(lengths, 90)) if lengths else 0.0,
        test_overlap=len(overlap),
        test_overlap_expected=exp_overlap,
        test_overlap_p=p_overlap,
        retest_round=rt,
        retest_overlap=len(trained & retest_set) if rd else None,
        retest_overlap_mix=group_counts(trained & retest_set) if rd else {},
        excluded_reported=conf.get("excluded_training_prompts") if rt is not None else None,
        excluded_replayed=len(base_ids),
        key_exposure_test=kx_test,
        key_exposure_retest=kx_retest,
        recite_share=rec.share,
        recite_share_incl_own=rec.share_incl_own,
        recite_rows_foreign=rec.rows_with_foreign_tasks,
        recite_max_row_share=rec.max_row_share,
        foreign_key_rows=sum(c is not None for c in cites),
        broken_trained=broken_trained,
        broken_trained_share=broken_trained / len(trained) if trained else 0.0,
        gain_trained=gain_t,
        gain_untrained=gain_u,
        answer_guess_rate=sum("answer_guess" in f.flags for f in facts) / len(facts) if facts else None,
        trial_step_rate=sum("trial_step" in f.flags for f in facts) / len(facts) if facts else None,
        old_guess_rate=sum(guess.has_old(x.output) for x in rows) / len(rows) if rows else 0.0,
        rewards=dict(sorted(rewards.items())),
        recipe=batch_recipe(b),
    )

    shard = _build_shard(n, r, d, rd, rows, facts, cat, active, wd, audit, ledger, irt, gate_set, retest_set)
    return BatchResult(summary=summary, shard=shard)


def _choose_rows(n: int, facts: list[RowFacts]) -> tuple[list[RowFacts], set[int]]:
    """The rows the shard keeps (file order) and the row indexes that also carry the full text."""
    ranked = sorted((f for f in facts if f.flags), key=lambda f: (-f.score, f.row))
    if len(facts) <= LARGE_FILE_ROWS:
        kept = list(facts)
    else:
        rng = random.Random(f"affinewatch-train-rows-{n}")
        sample = set(rng.sample(range(len(facts)), LARGE_SAMPLE))
        flagged = [f.row for f in ranked if f.row not in sample][:LARGE_FLAGGED]
        keep = sample | set(flagged)
        kept = [f for f in facts if f.row in keep]
    kept_set = {f.row for f in kept}
    full = [f.row for f in ranked if f.row in kept_set][:FULL_ROWS]
    return kept, set(full) if full else set(),


def _question_card(qid: str, cat: Catalog, active: frozenset[str], wd: dict, audit: dict,
                   ledger: dict[str, tuple[int, int]], irt: dict | None, d: store.Draw | None,
                   gate_set: set[str], retest_set: set[str] | None, text_max: int,
                   ws: str | None = None) -> QuestionCard:
    q = cat[qid]
    w = wd.get(qid)
    a = audit.get(qid)
    state = "active" if qid in active else ("withdrawn" if w is not None else "retired")
    hp, hn = ledger.get(qid, (0, 0))
    head_out = win_out = ""
    if d is not None and qid in d.position:
        pos = d.position[qid]
        head_out = "".join(s[pos] for s in d.head if pos < len(s))
        ws = _winner_string(d) if ws is None else ws
        win_out = ws[pos] if ws and pos < len(ws) else ""
    return QuestionCard(
        id=qid, group=q.group, origin_dataset=q.origin_dataset, text=q.problem[:text_max], key=q.answer,
        state=state, withdrawn_reason=w.reason if w else None,
        audit_verdict=a.final_verdict if a else None, audit_reason=a.reason if a else None,
        head_passes=hp, head_rollouts=hn, predicted_pass=predicted_pass(irt, qid),
        in_test=qid in gate_set, in_retest=(qid in retest_set) if retest_set is not None else None,
        head_outcomes=head_out, winner_outcome=win_out,
    )


def _build_shard(n: int, r: dict, d, rd, rows: list[TrainingRow], facts: list[RowFacts], cat: Catalog,
                 active: frozenset[str], wd: dict, audit: dict, ledger: dict, irt: dict | None,
                 gate_set: set[str], retest_set: set[str], uid: int | None = None, ws: str | None = None) -> Shard:
    kept, full = _choose_rows(n, facts)
    full_order = sorted(full, key=lambda i: (-facts[i].score, i))
    qids = sorted({f.qid for f in kept if f.qid})
    uid = uid if uid is not None else int(r["winner_uid"]) if r.get("winner_uid") is not None else None
    text_max = QUESTION_TEXT_MAX
    while True:
        cards = {q: _question_card(q, cat, active, wd, audit, ledger, irt, d, gate_set,
                                   retest_set if rd is not None else None, text_max, ws) for q in qids}
        train_rows = []
        for f in kept:
            out = rows[f.row].output
            head, tail = excerpt(out)
            train_rows.append(TrainRow(row=f.row, stage=f.stage, kind=f.kind, qid=f.qid, reward=f.reward,
                                       boxed=f.boxed, key_match=f.key_match, n_chars=f.n_chars,
                                       recite_share=f.recite_share, flags=f.flags, head=head, tail=tail,
                                       full=out[:FULL_MAX] if f.row in full else None))
        shard = Shard(round=n, uid=uid, questions=cards, train_rows=train_rows)
        size = len(shard.model_dump_json())
        if size <= SHARD_MAX_BYTES - SHARD_HEADROOM:
            return shard
        if full_order:  # drop the least interesting full texts first
            over = size - (SHARD_MAX_BYTES - SHARD_HEADROOM)
            while full_order and over > 0:
                i = full_order.pop()
                over -= min(len(rows[i].output), FULL_MAX)
                full.discard(i)
        elif text_max > 500:
            text_max //= 2
        else:
            return shard


class BatchInputs(BaseModel):
    """What a round's derived files were computed against, beyond the immutable batch and round files."""

    mutable: str  # mutable_key(): withdrawn list and audit
    retest_round: int | None  # the retest round, once one exists
    schema_version: int = 1  # SCHEMA when written; 1 = before the recipe was added
    guess: str = ""  # guess.verdicts_key(): the guess rule and the classifier's verdicts the guess fields were read with


def _inputs_path(n: int) -> Path:
    return BATCH_DIR / ".inputs" / f"{config.round_id(n)}.json"


def _read_inputs(n: int) -> BatchInputs | None:
    p = _inputs_path(n)
    try:
        return BatchInputs.model_validate_json(p.read_bytes()) if p.exists() else None
    except ValueError:
        return None


def _write(n: int, summary: BatchSummary, shard: Shard, inputs: BatchInputs) -> None:
    bpath, tpath = _paths(n)
    _write_atomic(tpath, shard.model_dump_json().encode())
    _write_atomic(bpath, summary.model_dump_json().encode())
    _write_atomic(_inputs_path(n), inputs.model_dump_json().encode())


def refresh_guess(n: int, summary: BatchSummary, shard: Shard) -> tuple[BatchSummary, Shard]:
    """Recompute only the guess fields from the cached training file: the summary's rates and the rows' "answer_guess"
    and "trial_step" flags (a stored "guess" flag of the old rule goes). Run when the rule or the verdicts changed."""
    rows = catalog_mod.batch_rows(store.batch(n))
    verdicts = guess.verdicts()
    by_row = [guess_flags(x.output, verdicts) for x in rows]
    k = len(rows)
    summary = summary.model_copy(update={
        "answer_guess_rate": sum("answer_guess" in f for f in by_row) / k if k else None,
        "trial_step_rate": sum("trial_step" in f for f in by_row) / k if k else None,
        "old_guess_rate": sum(guess.has_old(x.output) for x in rows) / k if k else 0.0})
    order = list(FLAG_WEIGHT)
    out = []
    for r in shard.train_rows:
        flags = {f for f in r.flags if f in FLAG_WEIGHT and f not in ("answer_guess", "trial_step")}
        flags |= set(by_row[r.row]) if r.row < k else set()
        out.append(r.model_copy(update={"flags": sorted(flags, key=order.index)}))
    return summary, shard.model_copy(update={"train_rows": out})


def refresh_mutable(n: int, summary: BatchSummary, shard: Shard) -> tuple[BatchSummary, Shard]:
    """Recompute only what depends on the withdrawn list and the audit: the known-broken counts, the
    "known_broken" row flags and the question cards' state, withdrawn reason and audit verdict."""
    cat = catalog_mod.load_catalog()
    broken = known_broken()
    trained = catalog_mod.batch_prompt_ids(store.batch(n), cat)
    k = len(trained & broken)
    summary = summary.model_copy(update={"broken_trained": k,
                                         "broken_trained_share": k / len(trained) if trained else 0.0})
    wd = store.withdrawn()
    audit = {a.id: a for a in store.audit_rows()}
    active = store.active(n) or frozenset()
    order = list(FLAG_WEIGHT)
    rows = []
    for r in shard.train_rows:
        flags = {f for f in r.flags if f != "known_broken"} | ({"known_broken"} if r.qid in broken else set())
        rows.append(r.model_copy(update={"flags": sorted(flags, key=order.index)}))
    cards = {}
    for qid, c in shard.questions.items():
        w, a = wd.get(qid), audit.get(qid)
        cards[qid] = c.model_copy(update={
            "state": "active" if qid in active else ("withdrawn" if w is not None else "retired"),
            "withdrawn_reason": w.reason if w else None,
            "audit_verdict": a.final_verdict if a else None, "audit_reason": a.reason if a else None})
    return summary, shard.model_copy(update={"train_rows": rows, "questions": cards})


def derive_round(n: int, force: bool = False) -> BatchSummary | None:
    """Write ``derived/batch`` and ``derived/train_rows`` for crowned round n.

    Skipped when both exist and were computed against the current inputs. When only the withdrawn list or the
    audit changed, just the fields that depend on them are recomputed (cheap), and fields added in a newer
    ``SCHEMA`` (the recipe) are filled in from the training file; when the guess rule or the classifier's verdicts
    changed (``guess.verdicts_key``), the guess fields are read again from the training file; when a retest round has
    appeared since, the round is recomputed in full.
    """
    bpath, tpath = _paths(n)
    if not store.has_batch(n):
        return None
    current = BatchInputs(mutable=mutable_key(), retest_round=retest_rounds().get(n), schema_version=SCHEMA,
                          guess=guess.verdicts_key())
    if not force and bpath.exists() and tpath.exists():
        seen = _read_inputs(n)
        if seen is not None and seen.retest_round == current.retest_round:
            summary = BatchSummary.model_validate_json(bpath.read_bytes())
            if seen.mutable == current.mutable and seen.schema_version == SCHEMA and seen.guess == current.guess:
                return summary
            shard = Shard.model_validate_json(tpath.read_bytes())
            if seen.schema_version < SCHEMA:  # fields added since: all read from the training file alone
                summary = summary.model_copy(update={"recipe": batch_recipe(store.batch(n))})
            if seen.guess != current.guess:  # the guess rule or the verdicts changed: the rows are read again
                summary, shard = refresh_guess(n, summary, shard)
            if seen.mutable != current.mutable:
                summary, shard = refresh_mutable(n, summary, shard)
            _write(n, summary, shard, current)
            return summary
    res = compute_round(n)
    _write(n, res.summary, res.shard, current)
    return res.summary


def derive_all(force: bool = False) -> list[BatchSummary]:
    out = []
    for n in store.batch_rounds():
        t = time.time()
        s = derive_round(n, force=force)
        if s is not None:
            out.append(s)
        print(f"batch r{n}: {time.time() - t:.1f}s, peak {_peak_rss_mb():.0f} MB", file=sys.stderr)
    return out


def read_summary(n: int) -> BatchSummary | None:
    p = _paths(n)[0]
    return BatchSummary.model_validate_json(p.read_bytes()) if p.exists() else None


def read_shard(n: int) -> Shard | None:
    p = _paths(n)[1]
    return Shard.model_validate_json(p.read_bytes()) if p.exists() else None


def _peak_rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python3 -m affinewatch.metrics_batch",
                                 description="Derive crowned training-file summaries and training-row shards.")
    ap.add_argument("--force", action="store_true", help="recompute rounds whose outputs exist")
    ap.add_argument("--round", dest="rounds", type=int, action="append", help="only this round (repeatable)")
    args = ap.parse_args(argv)
    if args.rounds:
        for n in args.rounds:
            t = time.time()
            s = derive_round(n, force=args.force)
            if s is None:
                print(f"round {n} has no crowned training file", file=sys.stderr)
                return 1
            print(f"batch r{n}: {time.time() - t:.1f}s, peak {_peak_rss_mb():.0f} MB", file=sys.stderr)
    else:
        derive_all(force=args.force)
    return 0


if __name__ == "__main__":
    sys.exit(main())
