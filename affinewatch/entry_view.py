"""Per-entry transcript shards: for scored entries whose behaviour drift is above the watch line ("flagged"), and
for the best entry of each round with no crown among the latest 15 rounds whose answers are read ("best").

For a flagged entry we stream its own test transcripts and the current model's ``head.jsonl.gz`` of the same
round (constant memory, never stored); for a best entry only its own file, with the defending model's letters
taken from the round file (its answers are kept with the round). Both are paired by draw position and written to
``derived/entry/r000NNN_u<uid>.json`` (``models.EntryShard``; ``reason`` says which of the two).
``flagged_entries()`` lists every flagged entry, newest
first, for the build step; ``best_entries()`` the best entries. A flagged entry's shard and answer texts are kept
for good; a best entry's go once its round is older than the latest 15 (``prune_best``).

A question's kind is the entry against both samples of the defending model (``affinewatch.headtohead``). Shards
written before that rule compared with the first sample only: read shards with ``load_shard``, which recomputes
the kinds and counts from the stored letters.

Run: ``python3 -m affinewatch.entry_view [--force] [--round N] [--watch X]``.
"""

from __future__ import annotations

import argparse
import os
import random
import re
import resource
import statistics
import sys
import time
from pathlib import Path
from typing import Literal

import orjson
from pydantic import BaseModel, Field

from affinewatch import catalog as catalog_mod
from affinewatch import config, estimator, fetch, fulltext, habit_facts, headtohead, metrics_batch, rollouts, store
from affinewatch.models import (
    EntryQuestion,
    EntryRow,
    EntryShard,
    Est,
    FlaggedEntry,
    Shard,
    SourceGroup,
    source_group,
)

DRIFT_WATCH = 0.05  # default watch line on kl_tok; env AFFINEWATCH_DRIFT_WATCH overrides it
DRIFT_CAP_FALLBACK = 0.25  # the validator's max_kl_tok when no params snapshot is cached

ENTRY_DIR = config.DERIVED / "entry"
ENTRIES_DIR = config.DERIVED / "entries"
TRAIN_ROWS_DIR = config.DERIVED / "train_rows"

TEXT_SHORT = 300
TEXT_LONG = 1_500
TEXT_MIN = 120  # the shortest question text kept when a shard has to shrink
ANSWER_MAX = 120  # characters kept of each extracted answer
KEY_MAX = 200
EXCERPT_HEAD = 800
EXCERPT_TAIL = 500
MAX_GAINED = 150
MAX_LOST = 100
N_BOTH_PASS = 30
N_BOTH_FAIL = 30
N_SPLIT = 60
SHARD_MAX_BYTES = 1_500_000

NOTE_NOT_PUBLISHED = "This entry's test transcripts are not published for this round."
NOTE_NOT_READ = "Transcripts not read yet."
NOTE_ENTRY_ONLY = "Only the entry's answers were read; the defending model's are kept with the round."

Reason = Literal["flagged", "best"]  # why an entry has a shard (EntryShard.reason)
_SHARD_NAME = re.compile(r"r(\d{6})_u(\d+)\.json")


# ---------------------------------------------------------------------------------------------------------
# Flag rule


def drift_watch() -> float:
    """The watch line: env AFFINEWATCH_DRIFT_WATCH when set, else DRIFT_WATCH."""
    raw = os.environ.get("AFFINEWATCH_DRIFT_WATCH", "").strip()
    return float(raw) if raw else DRIFT_WATCH


def drift_cap() -> float:
    """``max_kl_tok`` of the latest round's params snapshot, else DRIFT_CAP_FALLBACK."""
    n = store.latest_round()
    if n is not None:
        try:
            snap = store.params_snapshot(str(store.round(n).get("params_hash") or ""))
        except FileNotFoundError:
            snap = None
        if snap and snap.get("max_kl_tok") is not None:
            return float(snap["max_kl_tok"])
    return DRIFT_CAP_FALLBACK


def entry_rows() -> list[EntryRow]:
    """Every entry row of the window from ``derived/entries/`` (written by metrics_round)."""
    out: list[EntryRow] = []
    start = config.window_start()
    for p in sorted(ENTRIES_DIR.glob("r*.json")):
        if int(p.stem[1:]) < start:
            continue
        out.extend(EntryRow.model_validate(x) for x in orjson.loads(p.read_bytes()))
    return out


def shard_rel(n: int, uid: int) -> str:
    return f"entry/{config.round_id(n)}_u{uid}.json"


def shard_path(n: int, uid: int) -> Path:
    return config.DERIVED / shard_rel(n, uid)


def _meta(n: int, cached_only: bool = True) -> dict | None:
    rel = config.rollout_meta_rel(n)
    p = store.cache_path(rel)
    if not p.exists():
        if cached_only:
            return None
        try:
            p = fetch.cached_get(rel)
        except fetch.NotFound:
            return None
    return orjson.loads(p.read_bytes())


class _Files(BaseModel):
    entry: dict | None = None
    head: dict | None = None


def _files(meta: dict | None, queue_pos: int, won: bool) -> _Files:
    """The entry's own transcript file and the head file listed by a round's meta.json."""
    out = _Files()
    if not meta:
        return out
    for f in meta.get("files") or []:
        role = f.get("role")
        if role == "head":
            out.head = f
        elif role == "entry" and f.get("queue_pos") == queue_pos and not f.get("missing"):
            out.entry = f
    if out.entry is None and won:
        out.entry = next((f for f in meta.get("files") or [] if f.get("role") == "winner" and not f.get("missing")), None)
    return out


def entry_files(n: int, queue_pos: int, won: bool) -> _Files:
    """The entry's transcript file and the head file of round ``n`` (fetching meta.json when not cached)."""
    return _files(_meta(n, cached_only=False), queue_pos, won)


def _flagged(e: EntryRow, line: float) -> bool:
    """The flag rule: a scored entry with drift above the watch line."""
    return e.est is not None and e.drift is not None and e.drift > line


def flagged_entries(watch: float | None = None) -> list[FlaggedEntry]:
    """Scored entries of the window with drift above the watch line, newest first."""
    line = drift_watch() if watch is None else watch
    cap = drift_cap()
    out: list[FlaggedEntry] = []
    for e in entry_rows():
        if not _flagged(e, line):
            continue
        won = e.status == "winner"
        sp = shard_path(e.round, e.uid)
        shard, note = None, ""
        if sp.exists():
            shard = shard_rel(e.round, e.uid)
        else:
            meta = _meta(e.round)
            note = NOTE_NOT_READ if meta is None or _files(meta, e.queue_pos, won).entry else NOTE_NOT_PUBLISHED
        out.append(FlaggedEntry(round=e.round, queue_pos=e.queue_pos, uid=e.uid, drift=e.drift,
                                level="over_cap" if e.drift > cap else "watch", won=won, shard=shard, note=note))
    out.sort(key=lambda f: (-f.round, f.queue_pos))
    return out


def shard_paths() -> list[Path]:
    """Every derived entry shard on disk."""
    return sorted(ENTRY_DIR.glob("r*_u*.json"))


# ---------------------------------------------------------------------------------------------------------
# Streaming


class _Answer(BaseModel):
    qid: str
    outcome: str
    answer: str | None
    tokens: int
    head: str
    tail: str
    chars: int
    text: str = ""
    key: str = ""


class _StreamReport(BaseModel):
    key: str
    mb: float
    rows: int
    seconds: float
    peak_rss_mb: float
    sha_ok: bool | None


def _peak_rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def _cut(s: str | None, n: int) -> str | None:
    return s[:n] if s is not None else None


def _excerpt(text: str, head: int = EXCERPT_HEAD, tail: int = EXCERPT_TAIL) -> tuple[str, str]:
    if len(text) < head + tail:
        return text, ""
    return text[:head], text[-tail:]


def _stream(f: dict, keep_sample: int | None, letters: dict[int, dict[int, str]] | None,
            sink: fulltext.AnswerSink | None = None,
            habit_sink: habit_facts.HabitSink | None = None) -> tuple[dict[int, _Answer], _StreamReport]:
    """Stream one transcript file. Keeps one ``_Answer`` per position (sample ``keep_sample``, or the first seen
    when None) and, when ``letters`` is given, every sample's outcome letter per position. A ``sink`` receives
    every row (whole texts under dist/data/full/), ``habit_sink`` every row's habit numbers; both are finished when the
    file checks out."""
    kept: dict[int, _Answer] = {}
    st: dict = {}
    t0 = time.monotonic()
    for row in rollouts.stream_rows(f["key"], f.get("sha256"), st):
        if sink is not None:
            sink.add(row)
        if habit_sink is not None:
            habit_sink.add(row)
        pos = int(row["task_pos"])
        sample = int(row.get("sample_index") or 0)
        outcome = row.get("outcome") or ""
        if letters is not None:
            letters.setdefault(pos, {})[sample] = outcome
        if (keep_sample is not None and sample != keep_sample) or (keep_sample is None and pos in kept):
            continue
        text = row.get("completion_text") or ""
        h, t = _excerpt(text)
        kept[pos] = _Answer(
            qid=row["task_id"], outcome=outcome, answer=_cut(rollouts.boxed_inner(row.get("extracted_answer")), ANSWER_MAX),
            tokens=int(row.get("output_tokens") or 0), head=h, tail=t, chars=len(text),
            text=rollouts.user_message(row)[:TEXT_LONG], key=str(row.get("gold_answer") or "")[:KEY_MAX],
        )
    rep = _StreamReport(key=f["key"], mb=st.get("bytes", 0) / 1e6, rows=st.get("rows", 0),
                        seconds=time.monotonic() - t0, peak_rss_mb=_peak_rss_mb(), sha_ok=st.get("sha_ok"))
    if f.get("rows") and rep.rows != f["rows"]:
        print(f"  warning: {f['key']} has {rep.rows} rows, meta.json says {f['rows']}", file=sys.stderr)
    if rep.sha_ok is False:
        print(f"  warning: {f['key']} sha256 differs from meta.json", file=sys.stderr)
    checked = rep.sha_ok is not False and not (f.get("rows") and rep.rows != f["rows"])
    if sink is not None and checked:
        sink.finish()
    if habit_sink is not None and checked:
        habit_sink.finish()
    print(f"  {f['key']}: {rep.mb:.1f} MB, {rep.rows} rows, {rep.seconds:.1f} s, peak RSS {rep.peak_rss_mb:.0f} MB, "
          f"sha {'ok' if rep.sha_ok else rep.sha_ok}", flush=True)
    return kept, rep


def _head_from_draw(d: store.Draw, ent: dict[int, _Answer]) -> tuple[dict[int, _Answer], dict[int, dict[int, str]]]:
    """The defending model's side without reading its file, as ``_stream`` would return it for sample 0: for each
    position of the entry's answers, every sample's letter from the round file (``d.head``; a sample not run is
    left out, and a position whose first sample was not run is dropped), and a first-sample answer with only that
    letter, the question text and key from the entry's file: no answer, 0 tokens, no excerpt."""
    head0: dict[int, _Answer] = {}
    letters: dict[int, dict[int, str]] = {}
    for pos, a in ent.items():
        got = {s: h[pos] for s, h in enumerate(d.head) if pos < len(h) and h[pos] != estimator.NOT_RUN}
        if 0 not in got:
            continue
        letters[pos] = got
        head0[pos] = _Answer(qid=a.qid, outcome=got[0], answer=None, tokens=0, head="", tail="", chars=0,
                             text=a.text, key=a.key)
    return head0, letters


# ---------------------------------------------------------------------------------------------------------
# Training-file links (winners only)


class _Training(BaseModel):
    in_training: set[str] = Field(default_factory=set)
    recited: set[str] = Field(default_factory=set)
    train_rows: dict[str, list[int]] = Field(default_factory=dict)


def _training(n: int, qids: set[str]) -> _Training | None:
    """For a crowned round with a public training file: which test questions are its prompts, which are not but
    have their text reproduced in its targets (metrics_batch's key-exposure test), and their training-row numbers."""
    b = store.batch(n)
    if b is None:
        return None
    cat = catalog_mod.load_catalog()
    prompt_ids = catalog_mod.batch_prompt_ids(b, cat)
    vocab: dict[str, int] = {}
    for t in qids:
        if (q := cat.get(t)) is not None:
            for w in metrics_batch.cached_words(q.problem):
                vocab.setdefault(w, len(vocab))
    grams = metrics_batch.TargetGrams(vocab)
    metrics_batch.scan_rows([(x.prompt, x.output, None) for x in catalog_mod.batch_rows(b)], None, grams)
    grams.finish()
    recited = {t for t in qids - prompt_ids if metrics_batch.key_exposure([t], set(), grams, cat)}
    rows: dict[str, list[int]] = {}
    p = TRAIN_ROWS_DIR / f"{config.round_id(n)}.json"
    if p.exists():
        for tr in Shard.model_validate_json(p.read_bytes()).train_rows:
            if tr.qid in qids:
                rows.setdefault(tr.qid, []).append(tr.row)
    return _Training(in_training=prompt_ids & qids, recited=recited, train_rows=rows)


# ---------------------------------------------------------------------------------------------------------
# Shard


def _kind(entry: str, head_outcomes: str, head0: str = "") -> str:
    """The entry's letter against every sample of the defending model (``headtohead.kind``; the first sample's
    letter alone when the samples are not stored). A question with no class there (the entry has no letter, or
    the defending model no answered sample) keeps the first-sample rule: the entry's P against the first sample's
    P."""
    k = headtohead.kind(entry, head_outcomes or head0)
    if k is not None:
        return k
    e, h = entry == headtohead.PASS, head0 == headtohead.PASS
    return "both_pass" if e and h else "gained" if e else "lost" if h else "both_fail"


def _counts(gate: list[EntryQuestion]) -> dict[str, int]:
    """``headtohead.counts`` over the scored (gate) questions: the five kinds and the two halves of split."""
    return headtohead.counts((q.entry_outcome, q.head_outcomes or q.head_outcome) for q in gate)


def _excerpt_positions(qs: list[EntryQuestion], seed: int) -> tuple[set[int], str]:
    """Positions that keep answer excerpts, and the plain description of the choice."""
    gained = [q for q in qs if q.kind == "gained"]
    order = {(False, False): 0, (False, True): 1, (True, False): 2, (True, True): 2}
    gained.sort(key=lambda q: (order[(bool(q.in_training), bool(q.recited))], q.pos))
    lost = sorted((q for q in qs if q.kind == "lost"), key=lambda q: q.pos)
    rng = random.Random(seed)
    both_pass = sorted(q.pos for q in qs if q.kind == "both_pass")
    both_fail = sorted(q.pos for q in qs if q.kind == "both_fail")
    split = sorted(q.pos for q in qs if q.kind == "split")
    rng.shuffle(both_pass)
    rng.shuffle(both_fail)
    rng.shuffle(split)
    pick = {q.pos for q in gained[:MAX_GAINED]} | {q.pos for q in lost[:MAX_LOST]}
    pick |= set(both_pass[:N_BOTH_PASS]) | set(both_fail[:N_BOTH_FAIL]) | set(split[:N_SPLIT])
    note = (f"Answer excerpts for {min(len(gained), MAX_GAINED)} of {len(gained)} gained questions"
            + (" (not in the training file first, then reproduced in it, then trained on)" if any(
                q.in_training is not None for q in qs) else "")
            + f", {min(len(lost), MAX_LOST)} of {len(lost)} lost, a random {min(len(both_pass), N_BOTH_PASS)}"
            f" both-pass and {min(len(both_fail), N_BOTH_FAIL)} both-fail questions, and a random"
            f" {min(len(split), N_SPLIT)} of {len(split)} split questions (the defending model passed one of its two"
            " answers).")
    return pick, note


def _median(xs: list[int]) -> int | None:
    return int(statistics.median(xs)) if xs else None


def build_shard(e: EntryRow, d: store.Draw, ent: dict[int, _Answer], head0: dict[int, _Answer],
                letters: dict[int, dict[int, str]], cap: float, watch: float, reason: Reason = "flagged",
                head_read: bool = True) -> EntryShard:
    """``head_read`` False: ``head0`` holds the defending model's letters only (``_head_from_draw``), so the shard
    has no answers, tokens or excerpts on its side and says so in ``excerpt_note``."""
    won = e.status == "winner"
    anchors = set(d.anchor_positions)
    both = sorted(set(ent) & set(head0))
    tr = _training(e.round, {ent[p].qid for p in both}) if won else None

    qs: list[EntryQuestion] = []
    for p in both:
        a, h = ent[p], head0[p]
        qid = a.qid
        head_outcomes = "".join(letters.get(p, {})[s] for s in sorted(letters.get(p, {})))
        qs.append(EntryQuestion(
            qid=qid, pos=p, group=source_group(qid), anchor=p in anchors, key=a.key or h.key,
            kind=_kind(a.outcome, head_outcomes, h.outcome),
            entry_outcome=a.outcome, entry_answer=a.answer, entry_tokens=a.tokens,
            head_outcome=h.outcome, head_answer=h.answer, head_tokens=h.tokens,
            head_outcomes=head_outcomes,
            in_training=(qid in tr.in_training) if tr else None,
            recited=(qid in tr.recited and qid not in tr.in_training) if tr else None,
            train_rows=sorted(tr.train_rows.get(qid, [])) if tr else [],
            text=(h.text or a.text),
        ))
    gate = [q for q in qs if not q.anchor]
    counts = _counts(gate)

    lora = (d.winner if won and d.winner else None) or d.entries.get(e.queue_pos)
    gain_t = gain_u = None
    by_group: dict[SourceGroup, Est] = {}
    if lora and d.head:
        if tr:
            trained = tr.in_training
            gain_t = estimator.paired_est(d.gate_positions_of(trained), d.weights, lora, d.head)
            gain_u = estimator.paired_est(d.gate_positions_not_in(trained), d.weights, lora, d.head)
        for g in ("miner", "original", "screened"):
            est = estimator.paired_est([i for i in d.gate_positions if source_group(d.task_ids[i]) == g],
                                       d.weights, lora, d.head)
            if est is not None:
                by_group[g] = est
    gained = [q for q in gate if q.kind == "gained"]

    pick, note = _excerpt_positions(qs, e.round * 100_000 + e.uid)
    if not head_read:
        note += " " + NOTE_ENTRY_ONLY

    def make(short: int, long: int, scale: float) -> EntryShard:
        out = []
        for q in qs:
            x = q.model_copy()
            if q.pos in pick:
                a, h = ent[q.pos], head0[q.pos]
                hl, tl = int(EXCERPT_HEAD * scale), int(EXCERPT_TAIL * scale)
                x.entry_head, x.entry_tail = _excerpt(a.head + a.tail, hl, tl) if scale < 1 else (a.head, a.tail)
                x.head_head, x.head_tail = _excerpt(h.head + h.tail, hl, tl) if scale < 1 else (h.head, h.tail)
                x.entry_chars, x.head_chars = a.chars, h.chars
                x.text = q.text[:long]
            else:
                x.text = q.text[:short]
            out.append(x)
        trimmed = short < TEXT_SHORT or long < TEXT_LONG or scale < 1
        return EntryShard(
            round=e.round, queue_pos=e.queue_pos, uid=e.uid, hotkey=e.hotkey, status=e.status, won=won, reason=reason,
            drift=e.drift or 0.0, drift_cap=cap, drift_watch=watch, est=e.est, step_size=e.step_size,
            n_questions=len(gate),
            entry_pass_rate=sum(q.entry_outcome == "P" for q in gate) / len(gate) if gate else 0.0,
            head_pass_rate=sum(q.head_outcome == "P" for q in gate) / len(gate) if gate else 0.0,
            counts=counts, gain_trained=gain_t, gain_untrained=gain_u, gain_by_group=by_group,
            gained_in_training=sum(bool(q.in_training) for q in gained) if tr else None,
            gained_recited=sum(bool(q.recited) for q in gained) if tr else None,
            gained_neither=sum(not q.in_training and not q.recited for q in gained) if tr else None,
            tokens_median_entry=_median([q.entry_tokens for q in gate]),
            tokens_median_head=_median([q.head_tokens for q in gate]) if head_read else None,
            excerpt_note=note + (f" To keep the page small, question texts are cut to {short} characters"
                                 f" ({long} with excerpts) and each excerpt to {int(EXCERPT_HEAD * scale)} + "
                                 f"{int(EXCERPT_TAIL * scale)} characters." if trimmed else ""),
            questions=out,
        )

    # Shrink in this order until the shard fits: plain question texts (to 150), texts with excerpts (to 600),
    # then the excerpts themselves.
    plan = [(TEXT_SHORT, TEXT_LONG, 1.0)]
    plan += [(t, TEXT_LONG, 1.0) for t in (250, 200, 150)]
    plan += [(150, t, 1.0) for t in (1_200, 900, 600)]
    plan += [(150, 600, sc) for sc in (0.85, 0.7, 0.55, 0.4, 0.3, 0.2)]
    plan += [(TEXT_MIN, 300, 0.15)]
    for short, long, scale in plan:
        shard = make(short, long, scale)
        if len(dump_shard(shard)) <= SHARD_MAX_BYTES:
            break
    return shard


def dump_shard(shard: EntryShard) -> bytes:
    """The shard as stored: fields at their default value (empty excerpts, no training rows) are left out, which
    keeps a 2,300-question shard under the size target; ``EntryShard.model_validate_json`` restores them."""
    return shard.model_dump_json(exclude_defaults=True).encode()


def rekind(shard: EntryShard) -> EntryShard:
    """The shard with every question's ``kind`` and the ``counts`` recomputed from its stored letters under the one
    head-to-head rule (shards written before it compared with the defending model's first sample only). Nothing
    else changes: answers, excerpts, gains, pass rates and the excerpt note stay as written."""
    qs = [q.model_copy(update={"kind": _kind(q.entry_outcome, q.head_outcomes, q.head_outcome)})
          for q in shard.questions]
    return shard.model_copy(update={"questions": qs, "counts": _counts([q for q in qs if not q.anchor])})


def load_shard(path: Path) -> EntryShard:
    """An entry shard from disk, validated, with its kinds and counts under the one head-to-head rule
    (``rekind``). Every reader that uses a shard in Python should load it with this."""
    return rekind(EntryShard.model_validate_json(path.read_bytes()))


def _write_atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(".tmp-" + path.name)
    tmp.write_bytes(data)
    os.replace(tmp, path)


class DeriveReport(BaseModel):
    written: list[str] = Field(default_factory=list)
    streams: list[_StreamReport] = Field(default_factory=list)
    skipped: list[str] = Field(default_factory=list)  # best entries not published, or whose round has no draw
    failed: list[str] = Field(default_factory=list)  # best entries whose reading failed (tried again next run)


def derive_entry(e: EntryRow, cap: float, watch: float, report: DeriveReport | None = None,
                 reason: Reason = "flagged", head_from_draw: bool = False) -> EntryShard | None:
    """Stream one entry's transcripts and the head's, write its shard. None when not published. With
    ``head_from_draw`` only the entry's file is read: the defending model's side is its letters from the round file
    (``_head_from_draw``)."""
    won = e.status == "winner"
    files = _files(_meta(e.round, cached_only=False), e.queue_pos, won)
    if files.entry is None or (files.head is None and not head_from_draw):
        print(f"r{e.round} uid {e.uid}: {NOTE_NOT_PUBLISHED}")
        return None
    d = store.draw(e.round)
    if d is None:
        print(f"r{e.round} uid {e.uid}: the round has no draw; skipped")
        return None
    if head_from_draw and not d.head:
        print(f"r{e.round} uid {e.uid}: the round file has no answers of the defending model; skipped")
        return None
    why = (f"drift {e.drift:.3f}" if reason == "flagged" and e.drift is not None
           else f"best entry, signal {e.est.z:.2f}" if e.est is not None else reason)
    print(f"r{e.round} uid {e.uid} ({why}):", flush=True)
    ent, r1 = _stream(files.entry, None, None, fulltext.AnswerSink(e.round, "entry", e.uid),
                      habit_facts.HabitSink(e.round, fulltext.entry_kind(e.uid), e.uid))
    streams = [r1]
    if head_from_draw:
        head0, letters = _head_from_draw(d, ent)
    else:
        letters: dict[int, dict[int, str]] = {}
        head_sink = None if fulltext.has_marker(e.round, "head") else fulltext.AnswerSink(e.round, "head")
        head0, r2 = _stream(files.head, 0, letters, head_sink)
        streams.append(r2)
    shard = build_shard(e, d, ent, head0, letters, cap, watch, reason, head_read=not head_from_draw)
    data = dump_shard(shard)
    _write_atomic(shard_path(e.round, e.uid), data)
    print(f"  wrote {shard_rel(e.round, e.uid)} ({len(data) / 1000:.0f} KB)")
    if report is not None:
        report.written.append(shard_rel(e.round, e.uid))
        report.streams += streams
    return shard


def derive_flagged(force: bool = False, rounds: list[int] | None = None, watch: float | None = None,
                   report: DeriveReport | None = None) -> list[FlaggedEntry]:
    """Write the shard of every flagged entry that has none yet (all of them with ``force``). Cheap when nothing
    is new: only entries without a shard are streamed (about 110 MB each)."""
    line = drift_watch() if watch is None else watch
    cap = drift_cap()
    rows = entry_rows()
    for f in flagged_entries(line):
        if rounds and f.round not in rounds:
            continue
        if f.shard and not force:
            continue
        if f.note == NOTE_NOT_PUBLISHED and not force:
            continue
        e = next(x for x in rows if x.round == f.round and x.queue_pos == f.queue_pos)
        derive_entry(e, cap, line, report)
    return flagged_entries(line)


# ---------------------------------------------------------------------------------------------------------
# The best entry of a round with no crown


def no_crown(n: int, rows: list[EntryRow] | None = None) -> bool:
    """True when round ``n`` crowned no entry: its round file names no ``winner_uid`` and no entry has the status
    "winner" (in the round file or in ``rows``, default the round's ``entry_rows()``). False when the round file is
    not cached: an unknown round counts as crowned, so nothing of it is read or removed."""
    try:
        r = store.round(n)
    except FileNotFoundError:
        return False
    if r.get("winner_uid") is not None:
        return False
    if any(x.get("status") == "winner" for x in [*(r.get("entries") or []), *(r.get("entry_outcomes") or [])]):
        return False
    rows = [e for e in entry_rows() if e.round == n] if rows is None else rows
    return not any(e.status == "winner" for e in rows)


def best_entries(keep: int = fulltext.KEEP_LATEST, watch: float | None = None) -> list[EntryRow]:
    """The best entry of each round with no crown among the latest ``keep`` rounds whose answers are read
    (``fulltext.latest_rounds``: the rounds whose defending-model texts are kept): the scored entry with the highest
    signal (``est.z``), ties to the lowest queue position. A round with no scored entry has none; a best entry that
    is flagged is left out (its shard is the flagged one). Newest round first."""
    line = drift_watch() if watch is None else watch
    latest = set(fulltext.latest_rounds(keep))
    by_round: dict[int, list[EntryRow]] = {}
    for e in entry_rows():
        if e.round in latest:
            by_round.setdefault(e.round, []).append(e)
    out: list[EntryRow] = []
    for n in sorted(by_round, reverse=True):
        rows = by_round[n]
        scored = [e for e in rows if e.est is not None]
        if not scored or not no_crown(n, rows):
            continue
        best = min(scored, key=lambda e: (-e.est.z, e.queue_pos))
        if best.uid not in {e.uid for e in rows if _flagged(e, line)}:  # flagged: its own shard, never twice
            out.append(best)
    return out


def _stored_reason(path: Path) -> str:
    """``reason`` of a shard on disk: "flagged" when the field is absent (shards written before it) and when the file
    cannot be read (so it is never overwritten as a best entry's)."""
    try:
        return str(orjson.loads(path.read_bytes()).get("reason") or "flagged")
    except (OSError, ValueError, AttributeError):
        return "flagged"


def derive_best(force: bool = False, rounds: list[int] | None = None, report: DeriveReport | None = None,
                keep: int = fulltext.KEEP_LATEST) -> list[EntryRow]:
    """Write the shard and answer texts of each best entry (``best_entries``) that has no shard yet, with
    ``derive_entry``: one stream each, the entry's own file (about 37 MB); the defending model's side is its
    letters from the round file (its answers are kept with the round). ``force`` rewrites best entries' shards,
    never a flagged one. An entry not published is skipped with the note; one entry's failure is printed and the
    next goes on (it is tried again on the next run). Returns the best entries."""
    best = best_entries(keep)

    def wanted(e: EntryRow) -> bool:
        p = shard_path(e.round, e.uid)
        return not p.exists() or (force and _stored_reason(p) == "best")

    todo = [e for e in best if (not rounds or e.round in rounds) and wanted(e)]
    if not todo:
        return best
    print(f"reading the best entry's answers for {len(todo)} rounds with no crown", flush=True)
    rep = report if report is not None else DeriveReport()
    cap, line = drift_cap(), drift_watch()
    for e in todo:
        rel = shard_rel(e.round, e.uid)
        try:
            shard = derive_entry(e, cap, line, rep, reason="best", head_from_draw=True)
        except Exception as exc:  # noqa: BLE001 - one entry's failure must not stop the others or the derive step
            rep.failed.append(rel)
            print(f"r{e.round} uid {e.uid}: reading the best entry's answers failed ({type(exc).__name__}: {exc}); "
                  "tried again next run", file=sys.stderr, flush=True)
            continue
        if shard is None:
            rep.skipped.append(rel)
    return best


def prune_best(keep: int = fulltext.KEEP_LATEST) -> list[str]:
    """Remove the shard and the answer texts of each best entry whose round is older than the latest ``keep``
    rounds whose answers are read, then rewrite the full-text index. Never a shard written for a flagged entry,
    never an entry that is flagged now, never anything of a round with a crown (or whose round file is not cached),
    and nothing while no round's answers are read. Returns the shards removed (paths under derived/)."""
    latest = fulltext.latest_rounds(keep)
    if not latest:
        return []
    old = [(int(m.group(1)), int(m.group(2)), p) for p in shard_paths()
           if (m := _SHARD_NAME.fullmatch(p.name)) and int(m.group(1)) < latest[0]]
    if not old:
        return []
    line = drift_watch()
    flagged = {(e.round, e.uid) for e in entry_rows() if _flagged(e, line)}
    removed: list[str] = []
    for n, uid, p in old:
        if (n, uid) in flagged:
            continue
        try:
            s = EntryShard.model_validate_json(p.read_bytes())
            if s.reason != "best" or (s.round, s.uid) != (n, uid) or not no_crown(n):
                continue
            fulltext.remove_entry(s.round, s.uid)  # the texts first: a failure leaves the shard to try again
            p.unlink()
        except Exception as exc:  # noqa: BLE001 - one shard's failure must not stop the others or the derive step
            print(f"r{n} uid {uid}: removing the best entry's answers failed ({type(exc).__name__}: {exc})",
                  file=sys.stderr, flush=True)
            continue
        removed.append(shard_rel(n, uid))
        print(f"r{n} uid {uid}: the best entry's shard and answers removed (round older than the latest {keep})")
    if removed:
        fulltext.write_index()
    return removed


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python3 -m affinewatch.entry_view", description=__doc__.splitlines()[0])
    ap.add_argument("--force", action="store_true", help="re-derive shards that exist")
    ap.add_argument("--round", type=int, action="append", help="only this round (repeatable)")
    ap.add_argument("--watch", type=float, default=None, help=f"watch line on drift (default {DRIFT_WATCH})")
    a = ap.parse_args(argv)
    rep = DeriveReport()
    t0 = time.monotonic()
    flagged = derive_flagged(force=a.force, rounds=a.round, watch=a.watch, report=rep)
    mb = sum(s.mb for s in rep.streams)
    print(f"{len(flagged)} flagged entries, {len(rep.written)} shards written, {mb:.1f} MB streamed, "
          f"{time.monotonic() - t0:.0f} s, peak RSS {_peak_rss_mb():.0f} MB")
    for f in flagged:
        print(f"  r{f.round} uid {f.uid}: drift {f.drift:.3f} {f.level}{' winner' if f.won else ''} "
              f"{f.shard or f.note}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
