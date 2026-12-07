"""Assemble the site from the derived tables (``data/core.json``, the shards under ``data/ex/``, ``data/entry/`` and
``data/rv/``, ``data/version.json``, ``data/questions_now.json``, ``data/gain_rounds.json``) with the page code from
``site/``, and switch it in.

Works with whatever derived files exist: a missing family simply leaves that part of the page empty or "unknown".

The served tree ``dist/`` is replaced in one step. A build writes the whole new site into ``dist.tmp/`` beside it (a
file whose bytes the served one already has is hard-linked from it, not written again), validates the payload,
commits the events state, then exchanges the two names with ``renameat2(RENAME_EXCHANGE)`` and removes the old tree.
A reader finds the old site or the new one, never a mix; a failure before the switch leaves ``dist/`` as it was and
the next build clears what it left. The question cards and the full texts are not part of the switch: they live in
``dist.store/q`` and ``dist.store/full``, written in place by ``questions`` and ``fulltext`` through
``dist/data/q`` and ``dist/data/full``, relative links into the store, so the old and the new tree see the same files
and no build copies or deletes them. One build runs at a time (``state/build.lock``).

Every page-code URL carries its file's content hash (``page_index``): ``index.html`` asks for ``styles.css?v=<hash>``,
``js/main.js?v=<hash>`` and so on, and its import map sends each module's imports to their versioned URLs, so a browser
never runs a changed module from its cache. The hash of all the page code goes into ``<meta name="aw-code">`` and into
``data/version.json``; an open page whose code differs reloads itself once (``site/js/live.js``).
"""

from __future__ import annotations

import argparse
import ctypes
import datetime as dt
import errno
import fcntl
import hashlib
import json
import math
import os
import re
import stat
import statistics
import shutil
import sys
import tempfile
import time
from collections import Counter
from collections.abc import Callable, Collection, Container, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
from typing import Literal, get_args

import orjson
from pydantic import BaseModel, Field, TypeAdapter

from . import catalog, config, estimator, events, generator, keyreach, metrics_batch, metrics_round, store, timeline
from . import tripwires
from . import firstpass, guess, roundview
from .judge import run as judge_run
from .judge import topics as judge_topics
from .judge.schema import Difficulty, JudgeSummary, QuestionVerdict, Topic, TopicTag
from .judge.schema import TOPIC_LABEL, TOPICS
from .models import (
    CHARS_BINS,
    GROUP_LABEL,
    LAUNCH_LABEL,
    AuditSummary,
    Band,
    BandGain,
    BatchSummary,
    BenchmarkPoint,
    BenchmarkSummary,
    BenchRef,
    BenchSeries,
    BenchSeriesPoint,
    ConsensusWrong,
    CleanupNow,
    Core,
    DifficultyNow,
    EntryRow,
    EntryShard,
    FileBands,
    FileMixRound,
    FileMixSide,
    FlaggedEntry,
    GainRounds,
    GeneratorSummary,
    LiveRound,
    Marker,
    Meta,
    QuestionCard,
    QuestionsNow,
    RemovalDay,
    RolloutRound,
    RoundIndex,
    RoundRow,
    Shard,
    TopicIndex,
    TrainLimits,
    ZEra,
    band_of,
    source_group,
)

try:  # the flagged-entry view is built by another module that may not exist yet
    from . import entry_view
except ImportError:
    entry_view = None
try:
    from . import habits
except ImportError as exc:
    habits = None
    HABITS_ERROR = str(exc)

SHARD_WARN_BYTES = 1_500_000
TYPICAL_ROUNDS = 10  # closed rounds behind LiveRound.typical_round_s

STORE_DIRS = ("q", "full")  # data/q (questions.py) and data/full (fulltext.py): links into config.DIST_STORE
DATA_BUILT = frozenset({"core.json", "version.json", "questions_now.json", "gain_rounds.json", "habits.json", "ex",
                        "entry", "rv"})  # under data/
TMP_PREFIX = ".tmp-"  # atomic_write's temp files: a leftover is never carried over
LOCK_FILE = "build.lock"  # under config.STATE
AT_FDCWD = -100  # linux/fcntl.h
RENAME_EXCHANGE = 2  # linux/fs.h
# renameat2 not in the kernel, no exchange in the filesystem, or a container's seccomp filter refusing the call
NO_EXCHANGE = frozenset({errno.ENOSYS, errno.EINVAL, errno.EPERM})
SWITCH_WORDS = {"exchange": "switched in one step", "rename": "first site, moved into place",
                "fallback": "switched by two renames (no exchange on this system)"}

LINKS = {
    "home": "https://affine.io/",
    "pool": "https://affine.io/pool.html",
    "confirmations": "https://affine.io/confirmations.html",
    "round": "https://affine.io/round.html",
    "supply": "https://affine.io/supply.html",
}

GLOSSARY = {
    "Defending model": "The model going into a round. Every entry is scored against it on the same questions and has "
                       "to beat it to be crowned.",
    "Current model": "The model as it stands now. It is the defending model of the next round.",
    "Entry": "A miner’s update of the defending model, trained and scored in one round.",
    "Crown": "The best entry of a round, when its signal clears the crown bar. It is merged only if it passes its "
             "retest in the next round.",
    "Winner": "The entry crowned in a round: the challenger whose signal against the defending model cleared the "
              "crown bar.",
    "Retest": "A fresh test of a crown in the next round, against the defending model. Only a crown that passes it is "
              "merged.",
    "Signal": "An entry’s gain over the defending model divided by its uncertainty. A crown needs a signal above the "
              "crown bar, a retest one above the retest bar. With many entries a high signal turns up by luck fairly "
              "often.",
    "Luck": "What chance alone gives when no entry is better than the defending model. Such an entry still clears the "
            "crown bar now and then, and such a crown still passes its retest now and then. The more entries a round "
            "has, the likelier a crown by luck.",
    "Same-model spread": "Each round tests the defending model twice. The spread in pass rate between two runs of the "
                         "very same model on the same test is the size of gain that luck alone can show.",
    "Points": "Percentage points: a pass rate that goes from 60% to 62% is up 2 points.",
    "The same questions": "The questions that were in the pool in every round of the window. A model’s pass rate on "
                          "them does not move when the pool changes; its pass rate on all questions does.",
    "Behaviour drift": "How far an entry’s answers moved from the defending model’s answers. Ordinary training moves "
                       "them very little. Above the watch line an entry is worth a look; past the cap it is thrown "
                       "out.",
    "Weight change": "How far training moved an entry’s weights from the defending model. Entries trained with the "
                     "same recipe have similar weight changes.",
    "Crowned file": "The training file of a crowned entry. Only crowned files are published.",
    "Answers the file already had": "The share of a round’s test, or of its retest, whose answers were in the crowned "
                                    "file: the question appears with a passing answer, or its text is reproduced in a "
                                    "training target.",
    "Copied pool text": "Training targets that repeat long stretches of pool questions or their answers word for "
                        "word, measured with the validator’s own anti-copying check.",
    "Easy check questions": "A fixed set of easy questions mixed into each test. They check that an entry has not "
                            "broken and never count towards the gain.",
    "Removed as broken": "Questions taken out of the pool because their key or wording is wrong. Once on the "
                         "removed-as-broken list, they leave the pool in a coming round.",
    "Miner-submitted, original pool, screened imports": "Where a question came from: written by a miner through the "
                                                         "Generator, part of the original pool, or imported from a "
                                                         "public dataset after screening.",
    "Earlier solve rate": "How often the defending model solved a question in earlier rounds of the window. When "
                          "there are too few attempts, the validator’s prediction or the question’s prior is used.",
    "Differs from the key in form": "A pass whose final answer is written differently from the key after normalising "
                                    "both. Many are the same answer written another way, so their count is an upper "
                                    "bound on wrong answers that passed.",
    "Generator": "The part of the subnet where miners submit new questions. Accepted questions can enter the pool.",
    "Open problem": "A standing weakness, listed on the Monitor with its evidence. It leaves the list when its reading "
                    "returns to normal.",
    "Outside benchmarks": "Public maths tests the operator runs on the launch model and on each merged model, outside "
                          "the subnet. They play no part in crowns.",
}


class FileCounts(BaseModel):
    """How the files of the new tree got there."""

    written: int = 0  # new or changed bytes
    linked: int = 0  # the bytes the served file already had: hard-linked from it
    copied: int = 0  # the same, copied because the link failed


class BuildReport(BaseModel):
    rounds: int
    crowns: int
    batches: int
    build_id: str = ""
    events: list[str] = Field(default_factory=list)  # texts of the events this build emitted
    shards: dict[int, int] = Field(default_factory=dict)  # round -> bytes
    entry_shards: dict[str, int] = Field(default_factory=dict)  # file name -> bytes
    round_views: dict[int, int] = Field(default_factory=dict)  # round -> bytes of its round index (data/rv/)
    core_bytes: int = 0
    total_bytes: int = 0
    tripwires: dict[str, str] = Field(default_factory=dict)
    trimmed: list[int] = Field(default_factory=list)  # rounds whose shard was cut down to fit
    warnings: list[str] = Field(default_factory=list)
    files: FileCounts = Field(default_factory=FileCounts)
    carried: list[str] = Field(default_factory=list)  # in dist/ or dist/data/ but not written by the build: kept
    layout: list[str] = Field(default_factory=list)  # leftovers cleared, directories moved into the store
    switch: Literal["", "exchange", "rename", "fallback"] = ""
    code: str = ""  # hash of the page code (data/version.json "code")


class LayoutError(RuntimeError):
    """The paths around ``dist/`` are not as a build leaves them; the build stops and removes nothing."""


_ROUNDS = TypeAdapter(list[RoundRow])
_ENTRIES = TypeAdapter(list[EntryRow])
_ZERAS = TypeAdapter(list[ZEra])
_MARKERS = TypeAdapter(list[Marker])
_CONSENSUS = TypeAdapter(list[ConsensusWrong])

ROUND_DIR = config.DERIVED / "round"
ENTRIES_DIR = config.DERIVED / "entries"
BATCH_DIR = config.DERIVED / "batch"
TRAIN_DIR = config.DERIVED / "train_rows"
ROLLOUT_DIR = config.DERIVED / "rollout"
TEST_DIR = config.DERIVED / "test_rows"
RV_DIR = config.DERIVED / "roundview"  # the round indexes (affinewatch.roundview)


def atomic_write(path: Path, data: bytes) -> None:
    """Write ``data`` to ``path`` through a temp file in the same directory, so a reader never sees half a file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".tmp-", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
        os.chmod(tmp, 0o644)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def _identical(path: Path, data: bytes) -> bool:
    """Whether ``path`` is a regular file (not a link) holding exactly ``data``."""
    try:
        st = os.lstat(path)
        return stat.S_ISREG(st.st_mode) and st.st_size == len(data) and path.read_bytes() == data
    except OSError:
        return False


def _create(path: Path, data: bytes) -> None:
    """A new file of a new tree (it must not exist yet)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "xb") as fh:
        fh.write(data)
    os.chmod(path, 0o644)


def _in(d: Path | None, rel: str | Path) -> Path | None:
    return d / rel if d is not None else None


def put(dest: Path, data: bytes, live: Path | None = None, report: BuildReport | None = None,
        check: Callable[[bytes], object] | None = None) -> None:
    """Make ``dest`` hold ``data``; ``check`` validates bytes that are new.

    With ``live``, the same file in the served tree, ``dest`` belongs to a new tree: when ``live`` holds these bytes it
    is hard-linked (copied when the link fails), otherwise ``dest`` is written. Without it ``dest`` is updated in place:
    replaced atomically when its bytes change, left alone when they do not."""
    if _identical(live if live is not None else dest, data):
        if live is None:
            return
        dest.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.link(live, dest, follow_symlinks=False)
        except OSError:
            _create(dest, data)
            if report is not None:
                report.files.copied += 1
        else:
            if report is not None:
                report.files.linked += 1
        return
    if check is not None:
        check(data)
    if live is None:
        atomic_write(dest, data)
    else:
        _create(dest, data)
    if report is not None:
        report.files.written += 1


def _read(path: Path) -> bytes | None:
    return path.read_bytes() if path.exists() else None


def _round_files(directory: Path) -> dict[int, Path]:
    if not directory.exists():
        return {}
    return {config.round_num(p.stem): p for p in sorted(directory.glob("r*.json"))}


def load_generator_batches() -> generator.GeneratorBatches | None:
    raw = _read(config.DERIVED / generator.OUT_BATCHES)
    return generator.GeneratorBatches.model_validate_json(raw) if raw else None


def load_rounds(start: int) -> list[RoundRow]:
    rollouts = {n: RolloutRound.model_validate_json(p.read_bytes()) for n, p in _round_files(ROLLOUT_DIR).items()}
    rows = []
    for n, p in _round_files(ROUND_DIR).items():
        if n < start:
            continue
        row = RoundRow.model_validate_json(p.read_bytes())
        rows.append(row.model_copy(update={"rollout": guess.with_rates(n, rollouts.get(n))}))
    return sorted(rows, key=lambda r: r.round)


def load_entries(rounds: set[int]) -> list[EntryRow]:
    out: list[EntryRow] = []
    for n, p in _round_files(ENTRIES_DIR).items():
        if n in rounds:
            out.extend(e.model_copy(update={"family": generator.family_of(e.hotkey)})
                       for e in _ENTRIES.validate_json(p.read_bytes()))
    return out


def load_batches(rounds: set[int], gen: generator.GeneratorBatches | None) -> list[BatchSummary]:
    crowns = {c.round: c for c in gen.crowns} if gen else {}
    out = []
    for n, p in _round_files(BATCH_DIR).items():
        if n not in rounds:
            continue
        b = BatchSummary.model_validate_json(p.read_bytes())
        c = crowns.get(n)
        if c is not None:
            b = b.model_copy(update={"self_submitted": c.self_submitted, "family_submitted": c.family_submitted})
        if b.recipe is not None and b.recipe.updates_imitation is None:  # a summary derived before the totals existed
            b = b.model_copy(update={"recipe": metrics_batch.with_updates(b.recipe)})
        out.append(b)
    return out


COST_ANSWERS = 2  # answers per question in the common crowned file
COST_ROUNDS = 5  # the latest transcript rounds whose answer length is read
CHARS_PER_TOKEN = 4.0  # a prompt's tokens are estimated from its characters (a prompt is about 1% of an answer's cost)


def cost_questions(cap: int, answer_tokens: int, prompt_tokens: int, answers: int, max_output: int, max_context: int) -> int:
    """How many questions fit under the validator's cost cap at one pass: per answer trained on, the prompt's tokens +
    the answer's tokens as far as the context leaves room + 1."""
    room = min(max_output, max_context - prompt_tokens)
    per_answer = prompt_tokens + min(answer_tokens, room) + 1
    return cap // (answers * per_answer)


def _bound(recipe: Mapping, key: str) -> int | None:
    """The upper bound of one setting a file may ask for, from the published recipe's ``miner_bounds``."""
    for b in recipe.get("miner_bounds") or []:
        if isinstance(b, Mapping) and b.get("key") == key and b.get("high") is not None:
            return int(b["high"])
    return None


def prompt_tokens(n: int) -> int | None:
    """A typical training prompt of round ``n``'s test questions in tokens, estimated from its characters."""
    try:
        cat = catalog.load_catalog()
        sizes = [len(catalog.PROMPT_PREFIX) + len(q.problem) for q in map(cat.get, store.draw(n).task_ids) if q is not None]
    except (store.BaseCatalogMissing, OSError, KeyError, ValueError):
        return None
    return round(statistics.median(sizes) / CHARS_PER_TOKEN) if sizes else None


def limits_of(n: int, snap: Mapping, answer_tokens: int | None, prompt: int | None, rounds_read: list[int]) -> TrainLimits:
    """The limits of round ``n``'s parameter snapshot, and what its cost cap allows at the given answer length."""
    recipe = snap.get("recipe") if isinstance(snap.get("recipe"), Mapping) else {}

    def whole(v) -> int | None:
        return int(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else None

    cap = whole(snap.get("max_train_token_steps"))
    max_output = whole(recipe.get("train_max_output_tokens")) or whole(snap.get("max_output_tokens"))
    max_context = whole(recipe.get("train_max_context_tokens")) or whole(snap.get("max_context_tokens"))
    fits = None
    if cap and answer_tokens and prompt is not None and max_output and max_context:
        fits = cost_questions(cap, answer_tokens, prompt, COST_ANSWERS, max_output, max_context)
    drift = snap.get("max_kl_tok")
    return TrainLimits(
        round=n,
        drift_cap=float(drift) if isinstance(drift, (int, float)) and not isinstance(drift, bool) else None,
        train_time_s=whole(snap.get("train_time_budget_s")),
        stages_max=whole(snap.get("max_stages")),
        passes_max=_bound(recipe, "steps"),
        updates_per_pass_max=_bound(recipe, "minibatches"),
        token_steps_cap=cap,
        cost_answers=COST_ANSWERS,
        cost_answer_tokens=answer_tokens,
        cost_prompt_tokens=prompt,
        cost_rounds=rounds_read,
        cost_questions=fits,
    )


def train_limits(rounds: list[RoundRow]) -> TrainLimits | None:
    """The validator's training limits as the latest round's published parameters give them, or None when that
    snapshot is not cached. The answer length is the median over the latest transcript rounds of the round's median
    answer length of the defending model."""
    latest = rounds[-1]
    snap = store.params_snapshot(str(latest.params_hash or ""))
    if not isinstance(snap, Mapping):
        return None
    read = [r for r in rounds if r.rollout is not None and "head" in r.rollout.roles][-COST_ROUNDS:]
    answer = round(statistics.median(r.rollout.roles["head"].tokens_p50 for r in read)) if read else None
    return limits_of(latest.round, snap, answer, prompt_tokens(read[-1].round) if read else None, [r.round for r in read])


def _optional(path: Path, model: type[BaseModel]):
    raw = _read(path)
    return model.model_validate_json(raw) if raw else None


def cleanup_now(rounds: list[RoundRow], window: metrics_round.Window) -> CleanupNow:
    """Where the removed-as-broken list stands against the active pool, from the derive step's own withdrawn check."""
    check = window.withdrawn_check()
    wd = store.withdrawn()
    removals = [r.round for r in rounds if r.pool is not None and r.pool.retired_by_reason.get("withdrawn", 0) > 0]
    return CleanupNow(
        listed=check.listed,
        listed_miner=sum(source_group(qid) == "miner" for qid in wd),
        removed_from_pool=check.removed_in_window + check.removed_before_window,
        still_in_pool=check.in_pool_now,
        already_out=check.left_pool_before,
        last_removal_round=max(removals) if removals else None,
    )


def retest_bar(latest: RoundRow) -> float:
    """The z a retest must clear: ``z_bar`` of the latest round's parameter snapshot, else of the newest snapshot that
    names it, else config.RETEST_BAR."""
    for h in [latest.params_hash, *reversed(store.params_hashes())]:
        v = (store.params_snapshot(h) or {}).get("z_bar")
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            return float(v)
    return config.RETEST_BAR


BENCH_KIND = {"genesis": "launch", "king": "merged"}  # file kind -> BenchmarkPoint.kind; other kinds are not listed


def latest_complete(results: list[store.BenchResult]) -> dict[str, dict[str, store.BenchResult]]:
    """model id -> benchmark id -> the model's latest complete run of the benchmark (one with a score and a standard
    error); of two runs at the same time, the first in the file."""
    done: dict[str, dict[str, store.BenchResult]] = {}
    for r in results:
        if r.complete and r.score is not None and r.se is not None:
            have = done.setdefault(r.model_id, {})
            old = have.get(r.benchmark_id)
            if old is None or (r.run_at or 0.0) > (old.run_at or 0.0):  # the latest complete run of a benchmark
                have[r.benchmark_id] = r
    return done


def benchmark_series(f: store.BenchmarksFile, done: dict[str, dict[str, store.BenchResult]]) -> list[BenchSeries]:
    """Each benchmark on its own: every merged model (a king row with a round) with a complete result on it, oldest
    round first, beside the launch model (the first genesis row) and the outside reference model (the first reference
    row). The benchmarks of the average come first, then the others, each in the file's order; a benchmark that no
    merged model has a complete result on is left out."""
    kings = [m for m in f.models if m.kind == "king" and m.round is not None]
    launch = next((m for m in f.models if m.kind == "genesis"), None)
    reference = next((m for m in f.models if m.kind == "reference"), None)  # one today; of several, the first

    def fixed(m: store.BenchModel | None, bench: str) -> BenchRef | None:
        r = done.get(m.model_id, {}).get(bench) if m is not None else None
        if r is None:
            return None
        return BenchRef(label=LAUNCH_LABEL if m.kind == "genesis" else m.label or m.model_id, score=r.score, se=r.se)

    out: list[BenchSeries] = []
    for b in sorted(f.benchmarks, key=lambda b: not (b.enabled and b.in_avg)):  # stable: the file's order within each
        rows = sorted(((m, done[m.model_id][b.id]) for m in kings if b.id in done.get(m.model_id, {})),
                      key=lambda x: (x[0].round, x[1].run_at or 0.0))
        if not rows:
            continue
        out.append(BenchSeries(
            id=b.id, label=b.label, in_avg=b.enabled and b.in_avg,
            questions=next((r.n for _, r in reversed(rows) if r.n is not None), None),  # as of the newest merged model
            launch=fixed(launch, b.id),
            reference=fixed(reference, b.id),
            points=[BenchSeriesPoint(round=m.round, uid=m.uid, score=r.score, se=r.se,
                                     run_at=int(r.run_at) if r.run_at is not None else None) for m, r in rows]))
    return out


def benchmark_summary(f: store.BenchmarksFile | None) -> BenchmarkSummary | None:
    """The average of the benchmarks that are enabled and in the published average, for the launch model and every
    merged model with a complete result on each of them: score = mean of the scores, se = sqrt(sum se^2) / count.
    Beside it, every benchmark of the file on its own (``benchmark_series``), from the same runs."""
    if f is None:
        return None
    avg = [b for b in f.benchmarks if b.enabled and b.in_avg]
    if not avg:
        return None
    done = latest_complete(f.results)
    launch: BenchmarkPoint | None = None
    merged: list[BenchmarkPoint] = []
    for m in f.models:
        kind = BENCH_KIND.get(m.kind)
        rows = [done.get(m.model_id, {}).get(b.id) for b in avg]
        if kind is None or any(x is None for x in rows) or (kind == "merged" and m.round is None):
            continue
        runs = [x.run_at for x in rows if x.run_at is not None]
        point = BenchmarkPoint(
            round=m.round if kind == "merged" else None, uid=m.uid, kind=kind,
            score=math.fsum(x.score for x in rows) / len(rows),
            se=math.sqrt(math.fsum(x.se ** 2 for x in rows)) / len(rows),
            n_benchmarks=len(rows), run_at=int(max(runs)) if runs else None)
        if kind == "merged":
            merged.append(point)
        elif launch is None:
            launch = point
    merged.sort(key=lambda p: (p.round, p.run_at or 0))
    return BenchmarkSummary(benchmarks=[b.label for b in avg], launch=launch, models=merged,
                            updated_at=int(f.updated_at) if f.updated_at is not None else None,
                            series=benchmark_series(f, done))


def benchmark_note(b: BenchmarkSummary | None) -> str | None:
    if b is None:
        return None
    n = len(b.benchmarks)
    return (f"Outside benchmarks are the operator’s runs of {n} public maths tests ({', '.join(b.benchmarks)}) on the "
            f"launch model and on each merged model. A model’s reading is the average of the {n}, shown once all {n} "
            f"runs are complete. They play no part in crowns.")


def judge_notes(j: JudgeSummary | None) -> list[str]:
    """Who judges and how, then what the judging job has spent; nothing before it has run."""
    if j is None:
        return []
    names = [j.models[k].rsplit("/", 1)[-1] for k in ("a", "b") if j.models.get(k)]
    who = f" ({names[0]} and {names[1]})" if len(names) == 2 else ""
    out = [f"Rulings on questions, answers and training files come from two LLM judges{who}. The first rules; anything "
           f"it flags goes to the second, which rules without seeing the first. A ruling counts only when both agree."]
    s = j.spend
    if s is not None:
        n = sum(s.backlog.values())
        waiting = "nothing is waiting" if n == 0 else "1 item is waiting" if n == 1 else f"{n:,} items are waiting"
        stopped = ", and stopped at the cap" if s.stopped_by_cap else ""
        out.append(f"The judging job has spent ${s.today_usd:.2f} today of a ${s.cap_usd:.0f} daily cap{stopped}; "
                   f"{waiting}.")
    return out


ASK_PREFIX = "Ask the operator: "


def operator_asks() -> list[str]:
    """What the operator would have to publish to close a gap, from metrics_round (absent before it lands)."""
    asks = getattr(metrics_round, "OPERATOR_ASKS", []) or []
    return [a if a.startswith(ASK_PREFIX) else ASK_PREFIX + a for a in asks if isinstance(a, str) and a.strip()]


def notes_for(rounds: list[RoundRow], batches: list[BatchSummary], audit: AuditSummary | None,
              window_start: int, window: metrics_round.Window, cleanup: CleanupNow,
              bench: BenchmarkSummary | None = None, judge: JudgeSummary | None = None) -> list[str]:
    notes: list[str] = []
    core = metrics_round.core_set(window)
    notes.append(f"The pass rate on the same questions uses a fixed set of {core.size:,} questions that were in the "
                 f"pool in every round from {core.from_round} to {core.to_round}.")
    n_read = sum(r.rollout is not None for r in rounds)
    notes.append(f"Test answers have been read for {n_read} of {len(rounds)} rounds; the readings based on them (wrong "
                 f"answers that passed, answer lengths, questions to check) cover only those rounds.")
    broken = tripwires.broken_reading(judge, audit)  # the pages' one rule for the broken share
    oneoff = ""
    if audit is not None:
        ar = sorted(audit.rounds)
        where = (f"rounds {ar[0]} to {ar[-1]}" if len(ar) > 2 and ar == list(range(ar[0], ar[-1] + 1))
                 else f"round{'s' if len(ar) > 1 else ''} {', '.join(str(r) for r in ar)}")
        oneoff = f"the one-off audit of {audit.n} test questions from {where}, judged by {tripwires.AUDIT_METHOD}"
    if broken is not None and broken.source == "rolling":
        days = f" in the last {broken.window_days} days" if broken.window_days else ""
        notes.append(f"The broken-question share comes from the judges’ rolling audit: {broken.n:,} test questions "
                     f"checked by two judges{days}."
                     + (f" Until it had ruled {tripwires.ROLLING_MIN}, the share came from {oneoff}." if oneoff else ""))
    elif oneoff:
        notes.append(f"The broken-question share comes from {oneoff}, over all its questions. The judges’ rolling audit "
                     f"takes over once it has ruled {tripwires.ROLLING_MIN} questions.")
    else:
        notes.append("No audit of test questions is available, so broken-question shares are not shown.")
    notes.append(f"{cleanup.listed:,} questions are on the removed-as-broken list; {cleanup.removed_from_pool:,} have "
                 f"left the pool and {cleanup.still_in_pool:,} are still in it as of round {rounds[-1].round}.")
    notes.append(f"Crowns before round {window_start} are not counted in \"Test already trained on\", so its earliest "
                 f"rounds read too low.")
    crowned = sum(r.has_batch for r in rounds)
    notes.append("Only crowned files are published; the training files of entries that lost are not, so what they "
                 "trained on cannot be checked."
                 + (f" {len(batches)} of {crowned} crowned files have been analysed." if len(batches) < crowned
                    else ""))
    bench_note = benchmark_note(bench)
    if bench_note:
        notes.append(bench_note)
    notes.extend(judge_notes(judge))
    notes.extend(operator_asks())
    return list(dict.fromkeys(notes))  # no line twice, first one kept


def _enrich_card(card: QuestionCard, n: int, cat: catalog.Catalog, active: frozenset[str] | None,
                 wd: dict, audit: dict) -> QuestionCard:
    """Fill what a test-only card lacks from the catalog and the stores."""
    q = cat.get(card.id)
    w = wd.get(card.id)
    a = audit.get(card.id)
    if active is None:
        state = "withdrawn" if w is not None else card.state
    else:
        state = "active" if card.id in active else ("withdrawn" if w is not None else "retired")
    return card.model_copy(update={
        "origin_dataset": q.origin_dataset if q else None,
        "state": state,
        "withdrawn_reason": w.reason if w else None,
        "audit_verdict": a.final_verdict if a else None,
        "audit_reason": a.reason if a and a.reason else None,
    })


def merge_shard(n: int, train: Shard | None, test: Shard | None, cat: catalog.Catalog | None,
                wd: dict, audit: dict) -> Shard:
    cards: dict[str, QuestionCard] = {}
    test_cards = test.questions if test else {}
    if train:
        for qid, c in train.questions.items():
            t = test_cards.get(qid)
            if t is not None:
                c = c.model_copy(update={
                    "in_test": c.in_test or t.in_test,
                    "head_outcomes": c.head_outcomes or t.head_outcomes,
                    "winner_outcome": c.winner_outcome or t.winner_outcome,
                })
            cards[qid] = c
    active = store.active(n) if cat is not None else None
    for qid, c in test_cards.items():
        if qid not in cards:
            cards[qid] = _enrich_card(c, n, cat, active, wd, audit) if cat is not None else c
    if cat is not None:
        for qid, c in cards.items():
            q = cat.get(qid)
            fam = generator.family_of(q.submitter_hotkey) if q else None
            if fam != c.submitter_family:
                cards[qid] = c.model_copy(update={"submitter_family": fam})
    uid = (train.uid if train and train.uid is not None else test.uid if test else None)
    return Shard(round=n, uid=uid, questions=cards,
                 train_rows=train.train_rows if train else [], test_rows=test.test_rows if test else [])


def _size(shard: Shard) -> int:
    return len(shard.model_dump_json().encode())


def fit_shard(shard: Shard) -> tuple[Shard, bool]:
    """Bring a merged shard under SHARD_WARN_BYTES: first drop the full-text training rows, then shorten the excerpts
    of test rows that are not flagged for review. Returns the shard and whether it was trimmed."""
    if _size(shard) <= SHARD_WARN_BYTES:
        return shard, False
    shard = shard.model_copy(update={"train_rows": [r.model_copy(update={"full": None}) for r in shard.train_rows]})
    keep = 1.0
    while _size(shard) > SHARD_WARN_BYTES and keep > 0.1:
        keep *= 0.7
        rows = [r if r.review_flag else r.model_copy(update={"head": r.head[:int(len(r.head) * keep)],
                                                              "tail": r.tail[len(r.tail) - int(len(r.tail) * keep):]})
                for r in shard.test_rows]
        shard = shard.model_copy(update={"test_rows": rows})
    return shard, True


def write_shards(rounds: set[int], out_dir: Path, report: BuildReport, live: Path | None = None) -> None:
    """The example shards of ``rounds`` into ``out_dir`` (``live``: the served data/ex/, see ``put``)."""
    train_files, test_files = _round_files(TRAIN_DIR), _round_files(TEST_DIR)
    wanted = sorted(n for n in set(train_files) | set(test_files) if n in rounds)
    out_dir.mkdir(parents=True, exist_ok=True)
    keep = {f"{config.round_id(n)}.json" for n in wanted}
    for old in out_dir.glob("r*.json"):  # shards of rounds that no longer exist must not linger
        if old.name not in keep:
            old.unlink()
    if not wanted:
        return
    cat = catalog.load_catalog()
    wd = store.withdrawn()
    audit = {a.id: a for a in store.audit_rows()}
    for n in wanted:
        train = Shard.model_validate_json(train_files[n].read_bytes()) if n in train_files else None
        test = Shard.model_validate_json(test_files[n].read_bytes()) if n in test_files else None
        shard, trimmed = fit_shard(merge_shard(n, train, test, cat, wd, audit))
        if trimmed:
            report.trimmed.append(n)
        data = shard.model_dump_json().encode()
        name = f"{config.round_id(n)}.json"
        put(out_dir / name, data, _in(live, name), report)
        report.shards[n] = len(data)
        if len(data) > SHARD_WARN_BYTES:
            report.warnings.append(f"shard r{n} is {len(data) / 1e6:.2f} MB (limit {SHARD_WARN_BYTES / 1e6:.1f} MB)")


def page_files() -> list[Path]:
    """The page code: every file of site/ but a data/ folder in it, relative to site/."""
    rels = (p.relative_to(config.SITE) for p in sorted(config.SITE.rglob("*")) if p.is_file())
    return [rel for rel in rels if rel.parts[0] != "data"]


def short_hash(data: bytes) -> str:
    """The first 10 hex digits of the sha256 of ``data`` (``sha256sum`` shows the same)."""
    return hashlib.sha256(data).hexdigest()[:10]


def code_hash(hashes: dict[str, str]) -> str:
    """One hash of the whole page code, from each file's path and hash in path order."""
    return short_hash("".join(f"{path}\0{h}\n" for path, h in sorted(hashes.items())).encode())


INDEX = "index.html"
_PAGE_URL = re.compile(r"""(\s(?:href|src)=)(["'])(\./|/)?([^"'?#]+)\2""")  # an attribute naming a local file
_MODULE_SCRIPT = re.compile(r"""<script\b[^>]*\btype=(["']?)module\1[\s>]""", re.IGNORECASE)


def _versioned(path: str) -> bool:
    """Whether a URL in index.html gets its file's hash: the scripts and stylesheets of the page."""
    return path == "styles.css" or path.startswith(("js/", "css/", "vendor/"))


def page_index(html: str, hashes: dict[str, str], code: str) -> str:
    """index.html as served: every stylesheet and script URL naming a page file gets ``?v=<its hash>``; just before the
    first module script go ``<meta name="aw-code">`` with the code hash (which data/version.json repeats) and an import
    map that sends every module under js/ to its versioned URL. An import map matches the resolved URL of a relative
    import, so the imports inside the modules stay as they are. Raises ValueError when there is no module script or no
    </head> to put them before."""

    def version(m: re.Match[str]) -> str:
        path = m.group(4)
        if not _versioned(path) or path not in hashes:
            return m.group(0)
        return f"{m.group(1)}{m.group(2)}{m.group(3) or ''}{path}?v={hashes[path]}{m.group(2)}"

    out = _PAGE_URL.sub(version, html)
    modules = sorted(p for p in hashes if p.startswith("js/") and p.endswith(".js"))
    lines = [f'<meta name="aw-code" content="{code}">']
    if modules:
        pairs = ",\n".join(f"  {json.dumps('./' + p)}: {json.dumps(f'./{p}?v={hashes[p]}')}" for p in modules)
        lines.append(f'<script type="importmap">\n{{"imports": {{\n{pairs}\n}}}}\n</script>')
    at = _MODULE_SCRIPT.search(out)
    if at is None and modules:
        raise ValueError(f"site/{INDEX} has no module script to put the import map before")
    pos = at.start() if at is not None else out.lower().find("</head>")
    if pos < 0:
        raise ValueError(f"site/{INDEX} has no </head>")
    return out[:pos] + "\n".join(lines) + "\n" + out[pos:]


def copy_site(out: Path, live: Path | None = None, report: BuildReport | None = None) -> str:
    """Copy the page code into the new tree ``out`` and return its code hash. ``index.html`` is written as
    ``page_index`` makes it, so an unchanged file keeps its URL and a changed one gets a new URL. A file the served
    tree ``live`` already holds byte for byte is hard-linked from it (see ``put``). Files site/ no longer has are
    simply not in the new tree."""
    files = {rel.as_posix(): (config.SITE / rel).read_bytes() for rel in page_files()}
    hashes = {path: short_hash(data) for path, data in files.items()}
    code = code_hash(hashes)
    for path, data in files.items():
        if path == INDEX:
            data = page_index(data.decode("utf-8"), hashes, code).encode("utf-8")
        put(out / path, data, _in(live, path), report)
    return code


def refresh_status() -> tuple[int | None, bool | None]:
    """When public data was last fetched and whether that worked, if the store records it."""
    fn = getattr(store, "refresh_state", None)
    state = fn() if callable(fn) else None
    finished = getattr(state, "finished_at", None)
    ok = getattr(state, "ok", None)
    return (int(finished) if finished is not None else None), (bool(ok) if ok is not None else None)


class VersionFile(BaseModel):
    """dist/data/version.json: what the page polls to learn that a new build is out."""

    build_id: str
    built_at: int
    latest_round: int
    last_refresh_at: int | None = None
    code: str = ""  # hash of the page code, as in index.html's <meta name="aw-code">: a page with another one reloads
    rev: str = ""  # the code revision the build was made from (code_revision); "" in a checkout without REVISION


def _int(v) -> int | None:
    return v if isinstance(v, int) and not isinstance(v, bool) else None


def live_round(mining: dict | None, rounds: list[RoundRow], fetched_at: int | None) -> LiveRound | None:
    """The open round from mining.json, or None when the file is missing or its round is not newer than the latest
    closed round (a stale file, or the gap between a round closing and the next opening)."""
    if not mining or not rounds or fetched_at is None:
        return None
    rnd = mining.get("round") or {}
    rid = rnd.get("round_id")
    if not isinstance(rid, str) or not rid.startswith("r"):
        return None
    n = config.round_num(rid)
    latest = rounds[-1]
    if n <= latest.round:
        return None
    entries = sorted((e for e in rnd.get("entries") or [] if _int(e.get("uid")) is not None),
                     key=lambda e: (_int(e.get("queue_pos")) is None, _int(e.get("queue_pos")) or 0))
    # the crown this round retests: mining.json's own confirmation block when it has one, else the latest closed
    # round's crown while it is still pending
    conf = rnd.get("confirmation") or {}
    pending_round = config.round_num(conf["pending_round_id"]) if isinstance(conf.get("pending_round_id"), str) else None
    pending_uid = _int(conf.get("pending_uid"))
    if pending_round is None and latest.crown_status == "pending" and latest.round == n - 1:
        pending_round, pending_uid = latest.round, latest.winner_uid
    files = ((mining.get("queue") or {}).get("files") or {})
    walls = [r.wall_total_s for r in rounds[-TYPICAL_ROUNDS:] if r.wall_total_s is not None]
    return LiveRound(
        round=n,
        phase=str(mining.get("phase") or ""),
        service_state=(mining.get("service") or {}).get("state"),
        opened_at=_int(rnd.get("opened_at")) or 0,
        seats=_int(rnd.get("seats")) or len(entries),
        seat_cap=_int((mining.get("params") or {}).get("batch_cap")),
        skipped=_int(rnd.get("skipped")),
        uids=[int(e["uid"]) for e in entries],
        pending_crown_round=pending_round,
        pending_crown_uid=pending_uid,
        queue_seats=_int(files.get("seats")),
        queue_valid_files=_int(files.get("valid")),
        typical_round_s=int(statistics.median(walls)) if walls else None,
        fetched_at=fetched_at,
    )


def load_live(rounds: list[RoundRow], refreshed_at: int | None) -> LiveRound | None:
    path = store.cache_path(config.MINING)
    if not path.exists():
        return None
    fetched_at = refreshed_at if refreshed_at is not None else int(path.stat().st_mtime)
    return live_round(store.mining(), rounds, fetched_at)


def flagged_entries() -> list[FlaggedEntry]:
    return list(entry_view.flagged_entries()) if entry_view is not None else []


def drift_lines() -> tuple[float, float]:
    """(watch line, cap) from the flagged-entry view, falling back to the drift tile's own rule."""
    if entry_view is None:
        return tripwires.DRIFT_WATCH, tripwires.DRIFT_CAP
    return float(entry_view.drift_watch()), float(entry_view.drift_cap())


def write_entry_shards(out_dir: Path, report: BuildReport, live: Path | None = None) -> None:
    """Copy each derived entry shard to data/entry/ (validated), and drop the ones derived no longer has (``live``: the
    served data/entry/, see ``put``)."""
    if entry_view is None:
        return
    paths = list(entry_view.shard_paths())
    keep = {p.name for p in paths}
    if out_dir.exists():
        for old in out_dir.glob("*.json"):
            if old.name not in keep:
                old.unlink()
    for src in paths:
        data = src.read_bytes()
        EntryShard.model_validate_json(data)
        put(out_dir / src.name, data, _in(live, src.name), report)
        report.entry_shards[src.name] = len(data)
        if len(data) > SHARD_WARN_BYTES:
            report.warnings.append(f"entry shard {src.name} is {len(data) / 1e6:.2f} MB "
                                   f"(limit {SHARD_WARN_BYTES / 1e6:.1f} MB)")


def round_view_files() -> dict[int, Path]:
    """The derived round indexes of the window, by round (what ``core.meta.round_views`` lists)."""
    start = config.window_start()
    return {n: p for n, p in _round_files(RV_DIR).items() if n >= start}


def write_round_indexes(out_dir: Path, report: BuildReport, live: Path | None = None) -> None:
    """Copy each derived round index to data/rv/ (validated when it is new or changed), and drop the ones derived no
    longer has (``live``: the served data/rv/, see ``put``)."""
    files = round_view_files()
    keep = {p.name for p in files.values()}
    if out_dir.exists():
        for old in out_dir.glob("r*.json"):
            if old.name not in keep:
                old.unlink()
    for n, src in sorted(files.items()):
        data = src.read_bytes()
        put(out_dir / src.name, data, _in(live, src.name), report, check=RoundIndex.model_validate_json)
        report.round_views[n] = len(data)


def withdrawn_words(reason: str) -> str:
    """A removed-as-broken reason in the words the Test and pool page uses ("quality:bad_key" -> "wrong key")."""
    k = reason.split(":", 1)[-1]
    return timeline.WITHDRAWN_WORDS.get(k, k.replace("_", " "))


def utc_day(t: int) -> str:
    """A Unix time as its UTC day, as the removed-as-broken list writes days ("2026-11-29")."""
    return dt.datetime.fromtimestamp(t, dt.UTC).date().isoformat()


def judge_rulings(judge: JudgeSummary | None) -> list[QuestionVerdict]:
    """Every ruling on a question the judges' summary carries: the suspect keys (those routed from a failure reading
    included), the rolling audit's window, every agreed fault ruling of the audit from all its days, and the two-judge
    checks of the classifier's screen (a question can appear in more than one; the counts that use this take a question
    once)."""
    if judge is None:
        return []
    return [*judge.suspects, *judge.audit_recent, *judge.audit_faults, *judge.screen_checks]


def removal_days(withdrawn: dict[str, store.WithdrawnRow], rulings: Iterable[QuestionVerdict]) -> list[RemovalDay]:
    """The removed-as-broken list by the day its questions were added, oldest first, and how many of each day's
    questions the judges had ruled on before that day (UTC days; a ruling of the same day may have come before or after
    the removal). Both judges: the page's rule (``roundview.judged_keys``). At least one judge: a ruling that is not
    "key right" (the first judge flagged it, whatever the second said). Ruled fine: the judges had passed it and never
    flagged it before the day. A row without a day is left out."""
    by_q: dict[str, list[tuple[str, QuestionVerdict]]] = {}
    for v in rulings:
        if v.judged_at > 0:
            by_q.setdefault(v.qid, []).append((utc_day(v.judged_at), v))
    days: dict[str, RemovalDay] = {}
    for qid, row in withdrawn.items():
        if not row.added_at:
            continue
        date = row.added_at[:10]
        d = days.setdefault(date, RemovalDay(date=date))
        d.removed += 1
        words = withdrawn_words(row.reason)
        d.by_reason[words] = d.by_reason.get(words, 0) + 1
        group = source_group(qid)
        d.by_source[group] = d.by_source.get(group, 0) + 1
        before = [v for day, v in by_q.get(qid, []) if day < date]
        same = [v for day, v in by_q.get(qid, []) if day == date]
        if roundview.judged_keys(before):
            d.flagged += 1
        elif roundview.judged_keys(same):
            d.flagged_same_day += 1
        if any(v.key_ruling != "key_right" for v in before):
            d.flagged_one += 1
        elif before:
            d.ruled_fine += 1
    return [days[k] for k in sorted(days)]


class IndexFile(BaseModel):
    """What ``file_mix`` reads from a round index: the winner's training file question by question, the round's scored
    test questions, and the defending model's record before the round on every question the index names."""

    has_file: bool = False  # the index holds the winner's training file
    rows: dict[str, int] = Field(default_factory=dict)  # question of the file -> its training rows
    unmapped: int = 0  # rows whose prompt maps to no catalog question (not in ``rows``)
    scored: list[str] = Field(default_factory=list)  # the scored test questions (easy checks left out), in draw order
    before: dict[str, list[int]] = Field(default_factory=dict)  # every question named -> [passes, answers]; [] no history


def read_index(path: Path) -> IndexFile:
    """What a round index says: the defending model's record before the round on every question it names, its scored
    test questions, and the winner's training file when it holds one: the file's questions in the test (those with
    rows of the file) and ``file.others``, the questions ``catalog.batch_prompt_ids`` gives for the training file
    itself, with their rows, without reading the file."""
    d = orjson.loads(path.read_bytes())
    f = d.get("file")
    qs = d.get("questions") or []
    out = IndexFile.model_construct(has_file=bool(f), rows={q["qid"]: len(q["file"]["rows"]) for q in qs
                                                            if (q.get("file") or {}).get("rows")} if f else {},
                                    unmapped=0, scored=[q["qid"] for q in qs if not q.get("easy")],
                                    before={q["qid"]: q.get("before") or [] for q in qs})
    for o in (f or {}).get("others") or []:
        if o.get("qid"):
            out.rows[o["qid"]] = out.rows.get(o["qid"], 0) + len(o.get("rows") or [])
            out.before[o["qid"]] = o.get("before") or []
        else:
            out.unmapped += len(o.get("rows") or [])
    return out


def index_file(path: Path) -> IndexFile | None:
    """``read_index``, or None when the index holds no training file."""
    idx = read_index(path)
    return idx if idx.has_file else None


def round_view_questions() -> set[str]:
    """Every question that appears in some round index of the window: a question of its test, or of its winner's
    training file (from the indexes' digests, each index read once per build)."""
    return {q for dg in roundview.digests(round_view_files()).values() for q in dg.shown}


class TagIndex(BaseModel):
    """The classifier's topic and difficulty of each question it tagged, as two plain maps: what a build reads of
    ``judge.topics.load_tags``, light enough to keep through it (the full tags are not)."""

    topic: dict[str, Topic] = Field(default_factory=dict)
    difficulty: dict[str, Difficulty] = Field(default_factory=dict)


@lru_cache(maxsize=1)
def _tag_index(load: Callable[[], dict[str, TopicTag]], stamp: tuple) -> TagIndex:
    tags = load()
    return TagIndex.model_construct(topic={q: t.topic for q, t in tags.items() if t.topic},
                                    difficulty={q: t.difficulty for q, t in tags.items() if t.difficulty})


def tag_index() -> TagIndex:
    """The classifier's tags (``judge.topics.load_tags``), read once per version of derived/judge_topics.json: a build
    reads them once for ``core.file_mix``, questions_now.json and gain_rounds.json. Callers must not change the maps."""
    p = judge_topics.tags_path()
    try:
        st = p.stat()
        stamp = (str(p), st.st_mtime_ns, st.st_size)
    except FileNotFoundError:
        stamp = (str(p), None, None)
    return _tag_index(judge_topics.load_tags, stamp)


@contextmanager
def read_once() -> Iterator[None]:
    """For the length of a build the tags are read once (``tag_index``); they are let go at its end."""
    try:
        yield
    finally:
        _tag_index.cache_clear()


def questions_now(tags: TagIndex | None = None) -> QuestionsNow:
    """What changes after a round has closed: today's removed-as-broken list, and the topic tags of the questions
    the round indexes show (``tags``: ``tag_index()``, read here when not given)."""
    order = list(TOPICS)
    shown = round_view_questions()
    source = tag_index() if tags is None else tags
    q = {qid: order.index(t) for qid, t in sorted(source.topic.items()) if t in order and qid in shown}
    return QuestionsNow(
        generated_at=int(time.time()),
        broken={qid: withdrawn_words(row.reason) for qid, row in sorted(store.withdrawn().items())},
        topics=TopicIndex(order=order, labels={k: TOPIC_LABEL[k] for k in order}, q=q) if q else None,
    )


def write_questions_now(out_dir: Path, report: BuildReport | None = None, live: Path | None = None,
                        tags: TagIndex | None = None) -> None:
    """data/questions_now.json, made at every build (``live``: the served data/, see ``put``)."""
    name = "questions_now.json"
    put(out_dir / name, questions_now(tags).model_dump_json().encode(), _in(live, name), report)


def gain_rounds(core: Core, tags: TagIndex | None = None) -> GainRounds:
    """Where each round's gain came from, for its default challenger, beside what a model identical to the defending
    one is expected to show. Its groups are defined by today's lists: the removed-as-broken list and the topic tags
    (``tags``: ``tag_index()``, read here when not given), which carry net points, and the questions the model
    agrees on against the key and both judges' rulings on a key (wrong key or unclear question, the rule of the page's
    key checks), which depend on the round's own answers and carry counts only."""
    lists = roundview.GainLists(
        disagree={c.qid for c in core.consensus_wrong},
        broken=set(store.withdrawn()),
        judged=roundview.judged_keys(judge_rulings(core.judge)),  # suspect keys and the rolling audit, as the page counts
        topic=(tag_index() if tags is None else tags).topic,
    )
    files = round_view_files()
    return firstpass.with_first(roundview.gain_rounds(roundview.digests(files), lists, core.entries,
                                                      metrics_round.crown_bars(sorted(files)), int(time.time()),
                                                      axis=[r.round for r in core.rounds]))


def write_gain_rounds(out_dir: Path, core: Core, report: BuildReport | None = None, live: Path | None = None,
                      tags: TagIndex | None = None) -> None:
    """data/gain_rounds.json, made at every build: it joins today's lists to the round indexes (``live``: the served
    data/, see ``put``)."""
    name = "gain_rounds.json"
    put(out_dir / name, gain_rounds(core, tags).model_dump_json().encode(), _in(live, name), report)


def write_habits(out_dir: Path, report: BuildReport | None = None, live: Path | None = None) -> None:
    """data/habits.json (affinewatch.habits), which the page loads only when Habits is opened. Never stops the
    build: when it cannot be made, one line goes to stderr and the file is left out."""
    if habits is None:
        print(f"build: habits.json left out, affinewatch.habits is not importable ({HABITS_ERROR})", file=sys.stderr)
        return
    try:
        payload = habits.dump(habits.assemble())
    except Exception as exc:  # noqa: BLE001 - a fold-out must never stop the build
        print(f"build: habits.json left out ({type(exc).__name__}: {exc})", file=sys.stderr)
        return
    put(out_dir / "habits.json", payload, _in(live, "habits.json"), report)


DIFFICULTIES: tuple[Difficulty, ...] = get_args(Difficulty)  # school, competition, olympiad, advanced


def mix_side(ids: Collection[str], difficulty: Mapping[str, str], broken: Container[str]) -> FileMixSide:
    """Counts over ``ids``, element by element as ``judge.topics`` counts topics (its ``_count``, mirrored here for the
    difficulty tag): how many, how many with a difficulty and of which, how many on the removed-as-broken list.
    ``difficulty``: question id -> its difficulty tag, for the questions that have one."""
    c = Counter(filter(None, map(difficulty.get, ids)))
    return FileMixSide(n=len(ids), tagged=sum(c.values()), difficulty={k: c[k] for k in DIFFICULTIES if c[k]},
                       broken=sum(map(broken.__contains__, ids)))


BAND_ORDER: tuple[Band, ...] = get_args(Band)  # b0 .. b80, then none


def before_record(n: int, qids: Iterable[str], known: Mapping[str, Sequence[int]] | None = None) -> dict[str, list[int]]:
    """[passes, answers] of round ``n``'s defending model on each question in the window's earlier rounds, the round
    page's "Correct before": ``known`` where it names the question (a round index's figures), metrics_batch's rule
    (``head_ledger``, the one the index is written with) for the rest; [] for a question with no earlier answer."""
    qids, known = list(qids), known or {}
    out = {q: known[q] for q in qids if q in known}  # the figures as given, not copied: callers only read them
    missing = [q for q in qids if q not in out]
    if missing:
        ledger = metrics_batch.head_ledger(n, missing)
        out |= {q: list(ledger[q]) if q in ledger else [] for q in missing}
    return out


def file_bands(items: Iterable[tuple[str, int]], n: int, before: Mapping[str, Sequence[int]] | None = None) -> FileBands:
    """Any training file against round ``n``'s defending model, a crowned file or one of one's own: ``items`` are
    (question id, its rows in the file). Each question counts its rows, and itself once, in the band of its pass rate
    before the round (``band_of``). ``before``: figures already at hand (a round index's); the rest are read
    (``before_record``)."""
    rows_of: dict[str, int] = {}
    for q, k in items:
        rows_of[q] = rows_of.get(q, 0) + k
    record = before_record(n, rows_of, before)
    by_rows: Counter[str] = Counter()
    by_q: Counter[str] = Counter()
    rated: list[tuple[float, int]] = []  # (pass rate before, rows) of the questions with a history
    for q, k in rows_of.items():
        band = band_of(record[q])
        by_rows[band] += k
        by_q[band] += 1
        if band != "none":
            rated.append((record[q][0] / record[q][1], k))
    w = sum(k for _, k in rated)
    mean_rows = math.fsum(r * k for r, k in rated) / w if w else None
    mean_q = math.fsum(r for r, _ in rated) / len(rated) if rated else None
    return FileBands(rows={b: by_rows[b] for b in BAND_ORDER if by_rows[b]},
                     questions={b: by_q[b] for b in BAND_ORDER if by_q[b]},
                     mean_rows=mean_rows, mean_questions=mean_q,
                     sd_rows=math.sqrt(math.fsum(k * (r - mean_rows) ** 2 for r, k in rated) / w) if w else None,
                     sd_questions=math.sqrt(math.fsum((r - mean_q) ** 2 for r, _ in rated) / len(rated))
                     if rated else None,
                     n_rows=sum(by_rows.values()), n_questions=len(rows_of))


def mean_pass(strings: Sequence[str], i: int) -> float:
    """The mean pass over a model's sample strings at draw position ``i`` (only P is a pass)."""
    return sum(s[i] == estimator.PASS for s in strings) / len(strings)


def band_gains(task_ids: Sequence[str], weights: Sequence[float], positions: Iterable[int],
               challenger: Sequence[str], defender: Sequence[str], band: Mapping[str, Band],
               leave_out: Container[str]) -> dict[Band, BandGain]:
    """One round's test band by band: on the positions of ``positions`` where no sample string is missing ("-") and
    whose question is not in ``leave_out`` (a crowned file's own questions, so what is left is transfer within the band
    and not recall), the validator's estimator of the challenger's mean pass over its strings minus the defending
    model's, with the draw's ``weights`` (``estimator.estimate``): the crowning round's winner against the defending
    model, or at the retest the new model against the old one.

    ``band``: question -> its band by its record before the round (``band_of``). That record is made of earlier rounds
    only, so a band does not lean on this round's answers: both models face the same fresh draw. The crowning round's
    gain is the winner's and so inflated by selection (a crown is the entry that scored highest on this very test);
    the retest, on a fresh draw, is not."""
    # per draw position, column-wise over the strings (as far as the shortest one goes): every string ran it, and each
    # side's mean pass (``mean_pass``)
    ran = [estimator.NOT_RUN not in col for col in zip(*challenger, *defender)]
    ch_pass = [col.count(estimator.PASS) / len(challenger) for col in zip(*challenger)]
    de_pass = [col.count(estimator.PASS) / len(defender) for col in zip(*defender)]
    by: dict[str, list[int]] = {}
    for i in positions:
        if i < len(ran) and ran[i] and task_ids[i] not in leave_out:
            by.setdefault(band.get(task_ids[i], "none"), []).append(i)
    out: dict[Band, BandGain] = {}
    for b in BAND_ORDER:
        pos = by.get(b)
        if not pos:
            continue
        w = [weights[i] for i in pos]
        ch, de = [ch_pass[i] for i in pos], [de_pass[i] for i in pos]
        gain, se = estimator.estimate(w, [c - x for c, x in zip(ch, de)])
        total = math.fsum(w)
        out[b] = BandGain(n=len(pos), gain=gain, se=se, defender=math.fsum(a * x for a, x in zip(w, de)) / total,
                          challenger=math.fsum(a * c for a, c in zip(w, ch)) / total)
    return out


def winner_string(d: store.Draw) -> str | None:
    """The crowned entry's sample string in its round (as metrics_batch reads it)."""
    q = d.winner_queue_pos
    return d.winner or (d.entries.get(q) if q is not None else None)


def file_mix(batches: list[BatchSummary], difficulty: Mapping[str, str]) -> list[FileMixRound]:
    """Each crowned round with an analysed training file (``batches``, oldest first): its file against its test, on
    the sets the judges' topic mix counts (``judge.topics.topic_rounds``): the file's distinct catalog questions
    (from the round index, else the training file itself; a round with neither is left out) and the test's gate draw
    positions. ``difficulty``: question id -> difficulty tag (``tag_index``); ``broken`` is the removed-as-broken
    list as it stands at this build. The bands of the file's rows and of the test's scored questions use the record
    before the round that the round index carries (``file_bands``), and so do the gains band by band at the crowning
    round and at the retest (``band_gains``)."""
    rv, broken = round_view_files(), store.withdrawn()
    cat: catalog.Catalog | None = None
    seen: dict[int, IndexFile] = {}

    def index_of(n: int) -> IndexFile | None:  # each index read once, the crowning rounds' and the retests'
        if n not in seen and n in rv:
            seen[n] = read_index(rv[n])
        return seen.get(n)

    def draw_of(n: int) -> store.Draw | None:
        try:
            return store.draw(n)
        except (OSError, ValueError):  # the round file is not cached or cannot be read
            return None

    def bands_at(n: int, d: store.Draw) -> dict[str, Band]:  # each scored question of round n's draw -> its band then
        idx = index_of(n)
        record = before_record(n, dict.fromkeys(d.task_ids[i] for i in d.gate_positions),
                               idx.before if idx is not None else None)
        return {q: band_of(v) for q, v in record.items()}

    out: list[FileMixRound] = []
    for b in batches:
        idx = index_of(b.round)
        idx = idx if idx is not None and idx.has_file else None
        if idx is not None:
            items, known = list(idx.rows.items()), idx.before
        else:  # no index with the file: the training file itself, and the record read for its questions
            raw = store.batch(b.round)
            if raw is None:
                continue
            cat = cat or catalog.load_catalog()
            rows = Counter(cat.id_for_prompt(x.prompt) for x in catalog.batch_rows(raw))
            items, known = [(q, rows[q]) for q in sorted(catalog.batch_prompt_ids(raw, cat))], None
        trained = {q for q, _ in items}
        d = draw_of(b.round)  # None: no test side
        test = [d.task_ids[i] for i in d.gate_positions] if d is not None else []
        scored = dict.fromkeys(idx.scored if idx is not None else test)
        tb = file_bands([(q, 1) for q in scored], b.round, known)
        won = winner_string(d) if d is not None else None
        gain = band_gains(d.task_ids, d.weights, d.gate_positions, [won], d.head, bands_at(b.round, d), trained) \
            if won and d.head else {}
        retest: dict[Band, BandGain] = {}
        try:
            sides = store.retest_sides(b.retest_round) if b.retest_round is not None else None
        except (OSError, ValueError):
            sides = None
        rd = draw_of(b.retest_round) if sides is not None else None
        if sides is not None and rd is not None:
            retest = band_gains(rd.task_ids, rd.weights, rd.gate_positions, sides.new, sides.old,
                                bands_at(b.retest_round, rd), trained)
        out.append(FileMixRound(round=b.round, uid=b.uid, file=mix_side(trained, difficulty, broken),
                                test=mix_side(test, difficulty, broken), bands=file_bands(items, b.round, known),
                                test_bands=tb.questions, test_mean=tb.mean_questions, test_sd=tb.sd_questions,
                                band_gain=gain, band_gain_retest=retest, retest_round=b.retest_round))
    return out


def assemble() -> tuple[Core, BuildReport]:
    start = config.window_start()
    rounds = load_rounds(start)
    if not rounds:
        raise SystemExit("build: no derived round rows; run `python3 -m affinewatch derive` first")
    nums = {r.round for r in rounds}
    gen_batches = load_generator_batches()
    batches = load_batches(nums, gen_batches)
    entries = load_entries(nums)
    audit = _optional(config.DERIVED / "audit.json", AuditSummary)
    latest = rounds[-1]
    markers_raw = _read(config.DERIVED / "markers.json")
    z_raw = _read(config.DERIVED / "z_eras.json")
    cw_raw = _read(config.DERIVED / "consensus_wrong.json")
    refreshed_at, refresh_ok = refresh_status()
    window = metrics_round.Window()
    cleanup = cleanup_now(rounds, window)
    flagged = flagged_entries()
    watch_line, cap = drift_lines()
    bench = benchmark_summary(store.benchmarks())
    judge = judge_run.load_summary()  # LLM verdicts (derived/judge.json), None until the judging job has run
    meta = Meta(
        built_at=int(time.time()),
        last_refresh_at=refreshed_at,
        last_refresh_ok=refresh_ok,
        window_start=start,
        latest_round=latest.round,
        latest_closed_at=latest.closed_at,
        archive_rounds=sorted(n for n in _round_files(ROLLOUT_DIR) if n in nums),
        batch_rounds=sorted(b.round for b in batches),
        links=dict(LINKS),
        glossary=dict(GLOSSARY),
        group_labels=dict(GROUP_LABEL),
        chars_bins=list(CHARS_BINS),
        drift_watch=watch_line,
        drift_cap=cap,
        retest_bar=retest_bar(latest),
        notes=notes_for(rounds, batches, audit, start, window, cleanup, bench, judge),
        round_views=sorted(round_view_files()),
    )
    parts = tripwires.CoreParts(rounds=rounds, batches=batches, window_start=start, cleanup=cleanup, flagged=flagged,
                                audit_n=audit.n if audit is not None else None, judge=judge, audit=audit)
    core = Core(
        meta=meta,
        tripwires=tripwires.with_history(parts),
        markers=timeline.label_code_markers(_MARKERS.validate_json(markers_raw) if markers_raw else [],
                                            judge.pr_labels if judge is not None else {}),
        rounds=rounds,
        entries=entries,
        batches=batches,
        z_eras=_ZERAS.validate_json(z_raw) if z_raw else [],
        generator=_optional(config.DERIVED / "generator.json", GeneratorSummary),
        audit=audit,
        difficulty_now=_optional(config.DERIVED / "difficulty_now.json", DifficultyNow),
        cleanup=cleanup,
        live=load_live(rounds, refreshed_at),
        flagged_entries=flagged,
        consensus_wrong=keyreach.enrich(_CONSENSUS.validate_json(cw_raw)) if cw_raw else [],
        question_states=keyreach.question_states(judge),  # pool state of every question the judge data names
        benchmarks=bench,  # data: part of the content hash, so a new benchmark result is a new build
        judge=judge,
        removals=removal_days(store.withdrawn(), judge_rulings(judge)),
        file_mix=file_mix(batches, tag_index().difficulty),
        limits=train_limits(rounds),
    )
    report = BuildReport(
        rounds=len(rounds),
        crowns=sum(r.crown is not None for r in rounds),
        batches=len(batches),
        tripwires={t.id: t.state for t in core.tripwires},
    )
    return core, report


def code_revision() -> str:
    """The short revision setup.sh writes to the installed code's REVISION; "" when there is no such file."""
    p = config.ROOT / "REVISION"
    return p.read_text().strip() if p.exists() else ""


def version_of(core: Core, code: str = "") -> VersionFile:
    return VersionFile(build_id=core.meta.build_id, built_at=core.meta.built_at, latest_round=core.meta.latest_round,
                       last_refresh_at=core.meta.last_refresh_at, code=code, rev=code_revision())


# ---------------------------------------------------------------------------------------------------------------
# The served tree: the store, the new tree beside it, the switch


def old_tree() -> Path:
    """Where the served tree goes during the fallback switch: ``dist.old`` beside ``dist``."""
    return config.DIST.with_name(config.DIST.name + ".old")


def store_link(name: str) -> str:
    """The target of ``data/<name>``: ``../../dist.store/<name>``, relative so that it resolves the same on the host
    and in a container that mounts the data directory elsewhere."""
    return os.path.relpath(config.DIST_STORE / name, config.DIST / "data")


def link_store() -> list[str]:
    """Make ``data/q`` and ``data/full`` of the served tree links into the store, and make sure the store exists.

    A real directory there (a tree from before the store, or one a writer made in a fresh home) is renamed into the
    store and the link put in its place at once, two system calls. Stops with LayoutError, changing nothing, when such
    a directory and its store directory both exist (a move cut short in between) or when the name holds anything else.
    Returns what it did."""
    data = config.DIST / "data"
    moves: set[str] = set()
    for name in STORE_DIRS:  # both are checked before anything changes
        here, kept, target = data / name, config.DIST_STORE / name, store_link(name)
        if here.is_symlink():
            if os.path.realpath(here) != os.path.realpath(kept):
                raise LayoutError(f"{here} links to {os.readlink(here)}, not to {target}; nothing was changed")
        elif here.is_dir():
            if os.path.lexists(kept):
                raise LayoutError(f"both {here} and {kept} exist (a move into the store was cut short?); nothing was "
                                  f"deleted: merge them into {kept} by hand and put a link to {target} at {here}")
            moves.add(name)
        elif os.path.lexists(here):
            raise LayoutError(f"{here} is neither a directory nor a link to {target}; nothing was changed")
    done: list[str] = []
    for name in STORE_DIRS:
        here, kept, target = data / name, config.DIST_STORE / name, store_link(name)
        if name in moves:
            kept.parent.mkdir(parents=True, exist_ok=True)
            os.rename(here, kept)
            os.symlink(target, here)
            done.append(f"moved data/{name}/ into {kept.parent.name}/ and linked it")
            continue
        kept.mkdir(parents=True, exist_ok=True)
        if not os.path.lexists(here) and _is_dir(data):  # a served tree without its link: writers go to the store now
            os.symlink(target, here)
            done.append(f"linked data/{name} to {target}")
    return done


def _names(d: Path) -> list[str]:
    """The names in directory ``d``, leftover temp files left out; none when ``d`` is missing or a link."""
    if d.is_symlink() or not d.is_dir():
        return []
    return sorted(n for n in os.listdir(d) if not n.startswith(TMP_PREFIX))


def unowned(tree: Path) -> list[str]:
    """What the top of ``tree`` or of its ``data/`` holds that the build does not write, relative to ``tree``: not
    page code, not one of the build's files under data/, not a link into the store, not a leftover temp file."""
    page = {rel.parts[0] for rel in page_files()}
    return ([n for n in _names(tree) if n != "data" and n not in page]
            + [f"data/{n}" for n in _names(tree / "data") if n not in DATA_BUILT and n not in STORE_DIRS])


def _is_dir(p: Path) -> bool:
    return p.is_dir() and not p.is_symlink()


def carry_files(live: Path, stage: Path, report: BuildReport) -> None:
    """Keep what the served tree holds that the build does not write: a file (or link) is hard-linked into the new
    tree, copied when the link fails; a directory is moved at the switch."""
    for rel in unowned(live):
        report.carried.append(rel)
        if not _is_dir(live / rel):
            try:
                os.link(live / rel, stage / rel, follow_symlinks=False)
            except OSError:
                shutil.copy2(live / rel, stage / rel, follow_symlinks=False)


def _move(rels: list[str], src: Path, dest: Path) -> list[str]:
    """Rename each ``src/rel`` to ``dest/rel``; on a failure undo the ones done and raise."""
    done: list[str] = []
    try:
        for rel in rels:
            os.rename(src / rel, dest / rel)
            done.append(rel)
    except BaseException:
        for rel in reversed(done):
            os.rename(dest / rel, src / rel)
        raise
    return done


def rescue(tree: Path) -> list[str]:
    """Move what ``tree`` holds that the build does not write, and ``dist/`` lacks, into ``dist/``."""
    moved = []
    for rel in unowned(tree):
        dest = config.DIST / rel
        if not os.path.lexists(dest):
            dest.parent.mkdir(parents=True, exist_ok=True)
            os.rename(tree / rel, dest)
            moved.append(rel)
    return moved


def remove_tree(path: Path) -> None:
    """Remove ``dist.tmp/`` or ``dist.old/``, trees only a build makes, never following a link (``shutil.rmtree``).

    Refuses, removing nothing, when ``path`` is not one of those two beside ``dist/``, is not a directory, or holds
    ``data/q`` or ``data/full`` as a directory rather than a link into the store. What it holds that the build does not
    write and ``dist/`` lacks is moved into ``dist/`` first."""
    if path.parent != config.DIST.parent or path.name not in (config.DIST_STAGE.name, old_tree().name):
        raise LayoutError(f"not removing {path}: a build removes only {config.DIST_STAGE.name}/ and "
                          f"{old_tree().name}/ beside {config.DIST}")
    if not _is_dir(path):
        raise LayoutError(f"not removing {path}: it is not a directory")
    for name in STORE_DIRS:
        if _is_dir(path / "data" / name):
            raise LayoutError(f"not removing {path}: its data/{name} is a directory, not a link to {store_link(name)}")
    rescue(path)
    shutil.rmtree(path)


def restore_fallback() -> str | None:
    """``dist.old/`` is left by a fallback switch that stopped part way: with no ``dist/`` (stopped between its two
    renames) the old site goes back in place, and this build makes a new one; with ``dist/`` it is the old tree the
    switch did not get to remove."""
    old = old_tree()
    if not os.path.lexists(old):
        return None
    if os.path.lexists(config.DIST):
        remove_tree(old)
        return f"removed {old.name}/ left by an earlier switch"
    os.rename(old, config.DIST)
    return f"put {old.name}/ back as {config.DIST.name}/ (an earlier switch stopped part way)"


def clear_stage() -> str | None:
    """Remove ``dist.tmp/`` left by a build that failed or was stopped (see ``remove_tree``)."""
    if not os.path.lexists(config.DIST_STAGE):
        return None
    remove_tree(config.DIST_STAGE)
    return f"removed {config.DIST_STAGE.name}/ left by an earlier build"


def write_tree(stage: Path, live: Path, core: Core, payload: bytes, report: BuildReport) -> None:
    """Everything the build owns into the new tree ``stage``, then what the served tree ``live`` holds that the build
    does not write. A file whose bytes the served one already has is hard-linked from it (``put``)."""
    stage.mkdir()
    data, served = stage / "data", live / "data"
    data.mkdir()
    report.code = copy_site(stage, live, report)
    write_shards({r.round for r in core.rounds}, data / "ex", report, served / "ex")
    write_entry_shards(data / "entry", report, served / "entry")
    write_round_indexes(data / "rv", report, served / "rv")
    tags = tag_index()  # read once per build: core.file_mix and the two files that join today's lists
    write_questions_now(data, report, served, tags)
    write_gain_rounds(data, core, report, served, tags)
    write_habits(data, report, served)
    put(data / "core.json", payload, served / "core.json", report)
    version = version_of(core, report.code).model_dump_json().encode()
    put(data / "version.json", version, served / "version.json", report)
    for name in STORE_DIRS:
        os.symlink(store_link(name), data / name)
    carry_files(live, stage, report)


def exchange(a: Path, b: Path) -> bool:
    """Swap the names ``a`` and ``b`` in one step: ``renameat2(..., RENAME_EXCHANGE)`` through ctypes. False when the
    call is not available here (no such symbol in the C library; ENOSYS, EINVAL or EPERM, see ``NO_EXCHANGE``): a real
    permission problem then stops the fallback's first rename instead. Any other failure raises OSError."""
    try:
        fn = ctypes.CDLL(None, use_errno=True).renameat2
    except (OSError, AttributeError):
        return False
    fn.argtypes = (ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint)
    fn.restype = ctypes.c_int
    if fn(AT_FDCWD, os.fsencode(a), AT_FDCWD, os.fsencode(b), RENAME_EXCHANGE) == 0:
        return True
    err = ctypes.get_errno()
    if err in NO_EXCHANGE:
        return False
    raise OSError(err, os.strerror(err), str(a), None, str(b))


def switch(stage: Path, live: Path) -> tuple[Literal["exchange", "rename", "fallback"], Path | None]:
    """Put the new tree ``stage`` in place of the served tree ``live``; returns how, and where the old tree now is.

    "exchange": one ``renameat2(RENAME_EXCHANGE)`` swaps the two names, so ``dist/`` is the old tree or the new one at
    every instant and the old one ends up at ``dist.tmp``. "rename": there was no served tree yet. "fallback", where
    the exchange is not available: ``rename(dist, dist.old)``, then ``rename(dist.tmp, dist)``; between the two there
    is a moment with no ``dist/`` at all. Directories of the served tree that the build does not write move into the
    new tree just before (a moment without them); a failure before the switch moves them back."""
    if not os.path.lexists(live):
        os.rename(stage, live)
        return "rename", None
    moved = _move([rel for rel in unowned(live) if _is_dir(live / rel)], live, stage)
    try:
        if exchange(stage, live):
            return "exchange", stage
        old = old_tree()
        os.rename(live, old)
        try:
            os.rename(stage, live)
        except BaseException:
            os.rename(old, live)
            raise
        return "fallback", old
    except BaseException:
        _move(moved, stage, live)
        raise


@contextmanager
def build_lock() -> Iterator[None]:
    """Hold ``state/build.lock`` (an exclusive ``flock``) for the length of a build; a second build waits for it.

    It is not ``config.RUN_LOCK``, which ``all`` holds around refresh, derive and build: a run takes its lock, then
    this one, so the build inside a run never waits on its own run (a second ``flock`` of a file this process holds
    through another open would). ``build`` on its own does nothing while a run holds that lock (``__main__``)."""
    config.STATE.mkdir(parents=True, exist_ok=True)
    with open(config.STATE / LOCK_FILE, "a+") as fh:
        try:
            fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print("build: another build is running; waiting for it to finish", flush=True)
            fcntl.flock(fh, fcntl.LOCK_EX)
        yield


def build() -> BuildReport:
    """Write the site into ``dist.tmp/`` and put it in place of ``dist/`` in one step (see the module docstring).

    Before anything else: a leftover of an earlier build is cleared and ``data/q`` / ``data/full`` are made links into
    the store. Then the payload is validated, the events state committed, the trees switched and the old one removed.
    A failure before the switch leaves ``dist/`` as it was. One build at a time: a second one waits."""
    with build_lock(), read_once():
        live, stage = config.DIST, config.DIST_STAGE
        if stage.parent != live.parent:
            raise LayoutError(f"{stage} must be beside {live}: the switch renames one onto the other")
        layout = [s for s in (restore_fallback(), clear_stage()) if s] + link_store()
        core, report = assemble()
        report.layout = layout
        stamped = events.prepare(core, core.meta.built_at)
        core = stamped.core
        report.build_id = core.meta.build_id
        report.events = [e.text for e in stamped.new]
        payload = core.model_dump_json().encode()
        Core.model_validate_json(payload)  # the file the site reads must satisfy the contract
        write_tree(stage, live, core, payload, report)
        events.commit(stamped, atomic_write)
        report.core_bytes = len(payload)
        report.total_bytes = report.core_bytes + sum(report.shards.values()) + sum(report.entry_shards.values())
        report.switch, old = switch(stage, live)
        if old is not None:
            try:
                remove_tree(old)
            except (OSError, LayoutError) as exc:
                report.warnings.append(f"the old site at {old.name}/ was not removed ({exc}); the next build tries "
                                       f"again")
        return report


def print_report(rep: BuildReport) -> None:
    print(f"build: {rep.rounds} rounds, {rep.crowns} crowns, {rep.batches} analysed training files")
    print(f"  core.json {rep.core_bytes / 1e3:,.0f} kB; {len(rep.shards)} shards "
          f"({sum(rep.shards.values()) / 1e6:.2f} MB, largest "
          f"{(max(rep.shards.values()) / 1e3 if rep.shards else 0):,.0f} kB); total {rep.total_bytes / 1e6:.2f} MB")
    if rep.trimmed:
        print(f"  trimmed to fit {SHARD_WARN_BYTES / 1e6:.1f} MB: " + ", ".join(f"r{n}" for n in rep.trimmed))
    if rep.entry_shards:
        print(f"  {len(rep.entry_shards)} entry shards ({sum(rep.entry_shards.values()) / 1e6:.2f} MB)")
    if rep.round_views:
        print(f"  {len(rep.round_views)} round indexes ({sum(rep.round_views.values()) / 1e6:.2f} MB)")
    print("  tripwires: " + ", ".join(f"{k}={v}" for k, v in rep.tripwires.items()))
    print(f"  build {rep.build_id}; " + (f"{len(rep.events)} new events: " + " | ".join(rep.events)
                                         if rep.events else "no new events"))
    f = rep.files
    print(f"  files: {f.written:,} written, {f.linked:,} unchanged (linked from the served site)"
          + (f", {f.copied:,} unchanged but copied" if f.copied else "") + f"; {SWITCH_WORDS.get(rep.switch, '')}; "
          f"page code {rep.code}")
    for line in rep.layout:
        print(f"  {line}")
    if rep.carried:
        print("  kept as they were, not written by the build: " + ", ".join(rep.carried))
    for w in rep.warnings:
        print(f"  WARNING: {w}", file=sys.stderr)


def main(argv: list[str] | None = None) -> int:
    argparse.ArgumentParser(prog="python3 -m affinewatch.build").parse_args(argv)
    print_report(build())
    return 0


if __name__ == "__main__":
    sys.exit(main())
