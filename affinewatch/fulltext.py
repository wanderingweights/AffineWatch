"""Full, never-trimmed texts as one small gzip file per item, under the served tree ``dist/data/full/``.

Shards keep a trimmed head and tail for lists and previews; the site loads the whole text of one item on demand
from these files (it fetches the ``.json.gz`` bytes and decompresses them in the browser).

Layout (under ``config.DIST / "data" / "full"``):

- ``r000NNN/train/<row>.json.gz``: one row of the round's crowned training file (``TrainFull``).
- ``r000NNN/head/<qid>-<sample>.json.gz``, ``r000NNN/winner/<qid>-0.json.gz``: test answers of the current model
  and of the winner (``AnswerFull``); ``qid`` with ":" replaced by "_".
- ``r000NNN/entry-u<uid>/<qid>.json.gz``: every test answer of a flagged entry, or of the best entry of a round
  with no crown.
- ``r000NNN/<kind>.done``: written last for a complete kind (``train``, ``head``, ``winner``, ``entry-u<uid>``),
  ``{"count": files, "bytes": bytes}``.
- ``index.json``: what exists, written atomically last.

Item files are immutable once written (gzip level 6, mtime 0: byte-stable). ``head/`` and ``winner/`` are kept
for the latest 15 transcript rounds (``latest_rounds``) and for every round with an entry shard; ``train/`` and a
flagged entry's ``entry-u*/`` are never pruned; a best entry's ``entry-u*/`` goes with its shard once its round
is older than the latest 15 (``entry_view.prune_best``). ``python3 -m affinewatch.fulltext --backfill`` fills in
what earlier runs did not write.
"""

from __future__ import annotations

import argparse
import gzip
import os
import re
import resource
import shutil
import sys
import time
from pathlib import Path

import orjson
from pydantic import BaseModel, Field

from affinewatch import catalog as catalog_mod
from affinewatch import config, store

KEEP_LATEST = 15  # transcript rounds whose head/winner texts and best entries' answers are kept (plus flagged rounds)
GZIP_LEVEL = 6
FACTS_DIR_NAME = "rollout_facts"  # derived/<this>/r000NNN.jsonl.zst marks a round whose transcripts were read
ENTRY_DIR_NAME = "entry"  # derived/<this>/r000NNN_u<uid>.json marks a flagged entry (or a best entry, while kept)


def full_root() -> Path:
    return config.DIST / "data" / "full"


def round_dir(n: int) -> Path:
    return full_root() / config.round_id(n)


def safe_qid(qid: str) -> str:
    """A question id as a file name: ":" becomes "_" (and anything else unsafe as well)."""
    return re.sub(r"[^A-Za-z0-9_.-]", "_", qid.replace(":", "_"))


def train_path(n: int, row: int) -> Path:
    return round_dir(n) / "train" / f"{row}.json.gz"


def answer_path(n: int, role: str, qid: str, sample: int) -> Path:
    """``role`` is "head" or "winner"."""
    return round_dir(n) / role / f"{safe_qid(qid)}-{sample}.json.gz"


def entry_kind(uid: int) -> str:
    return f"entry-u{uid}"


def entry_path(n: int, uid: int, qid: str) -> Path:
    return round_dir(n) / entry_kind(uid) / f"{safe_qid(qid)}.json.gz"


def marker_path(n: int, kind: str) -> Path:
    return round_dir(n) / f"{kind}.done"


# ---------------------------------------------------------------------------------------------------------
# Records


class TrainFull(BaseModel):
    round: int
    row: int
    qid: str | None
    stage: int
    kind: str  # "paired" / "imitation"
    reward: float
    chars: int
    prompt: str
    text: str  # the whole training target


class AnswerFull(BaseModel):
    round: int
    role: str  # "head" / "winner" / "entry"
    uid: int | None = None  # for an entry
    qid: str
    pos: int
    sample: int
    outcome: str
    tokens: int
    chars: int
    extracted: str | None
    text: str  # the whole completion


class Marker(BaseModel):
    count: int
    bytes: int


class RoundIndex(BaseModel):
    train: int = 0
    head: bool = False
    winner: bool = False
    entries: list[int] = Field(default_factory=list)


class FullIndex(BaseModel):
    generated_at: int
    rounds: dict[str, RoundIndex]
    files: int
    bytes: int


# ---------------------------------------------------------------------------------------------------------
# Writing


def encode(record: BaseModel) -> bytes:
    return gzip.compress(orjson.dumps(record.model_dump()), compresslevel=GZIP_LEVEL, mtime=0)


def _atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(".tmp-" + path.name)
    tmp.write_bytes(data)
    os.replace(tmp, path)


class KindWriter:
    """Writes the item files of one (round, kind) and then its ``.done`` marker.

    Existing item files are kept unless ``force`` (they are immutable). ``finish()`` counts what the directory
    holds and writes the marker; call it only after a complete pass.
    """

    def __init__(self, n: int, kind: str, force: bool = False) -> None:
        self.n, self.kind, self.force = n, kind, force
        top = full_root() / config.round_id(n)
        self.dir, self.marker = top / kind, top / f"{kind}.done"
        self.written = 0
        self.skipped = 0
        if force:
            self.marker.unlink(missing_ok=True)

    def write(self, path: Path, record: BaseModel) -> None:
        if not self.force and path.exists():
            self.skipped += 1
            return
        _atomic(path, encode(record))
        self.written += 1

    def finish(self) -> Marker:
        count = size = 0
        if self.dir.exists():
            for p in self.dir.iterdir():
                if p.name.endswith(".json.gz") and not p.name.startswith(".tmp-"):
                    count += 1
                    size += p.stat().st_size
        m = Marker(count=count, bytes=size)
        _atomic(self.marker, m.model_dump_json().encode())
        return m


def answer_record(n: int, role: str, row: dict, uid: int | None = None) -> AnswerFull:
    """The full-text record of one archive row (``rollouts`` row keys)."""
    text = row.get("completion_text") or ""
    ext = row.get("extracted_answer")
    return AnswerFull(round=n, role=role, uid=uid, qid=row["task_id"], pos=int(row["task_pos"]),
                      sample=int(row.get("sample_index") or 0), outcome=row.get("outcome") or "",
                      tokens=int(row.get("output_tokens") or 0), chars=len(text), extracted=ext, text=text)


class AnswerSink:
    """Hook for a streaming pass over one archive: ``add(row)`` per row, ``finish()`` after the last.

    ``role`` "head" or "winner" writes ``<role>/<qid>-<sample>``; "entry" writes ``entry-u<uid>/<qid>``.
    """

    def __init__(self, n: int, role: str, uid: int | None = None, force: bool = False) -> None:
        self.n, self.role, self.uid = n, role, uid
        self.writer = KindWriter(n, entry_kind(uid) if role == "entry" else role, force)

    def add(self, row: dict) -> None:
        rec = answer_record(self.n, self.role, row, self.uid)
        name = safe_qid(rec.qid) if self.role == "entry" else f"{safe_qid(rec.qid)}-{rec.sample}"
        self.writer.write(self.writer.dir / f"{name}.json.gz", rec)  # entry_path / answer_path under the writer's root

    def finish(self) -> Marker:
        return self.writer.finish()


def has_marker(n: int, kind: str) -> bool:
    return marker_path(n, kind).exists()


def read_marker(n: int, kind: str) -> Marker | None:
    p = marker_path(n, kind)
    return Marker.model_validate_json(p.read_bytes()) if p.exists() else None


def read_item(path: Path) -> dict:
    return orjson.loads(gzip.decompress(path.read_bytes()))


# ---------------------------------------------------------------------------------------------------------
# Training rows (local: the cached crowned files)


def write_train(n: int, force: bool = False) -> Marker | None:
    """Every row of round ``n``'s crowned training file; None when the round has none cached."""
    b = store.batch(n)
    if b is None:
        return None
    cat = catalog_mod.load_catalog()
    w = KindWriter(n, "train", force)
    pid: dict[str, str | None] = {}
    for i, x in enumerate(catalog_mod.iter_batch_rows(b)):
        q = pid.get(x.prompt)
        if x.prompt not in pid:
            q = pid[x.prompt] = cat.id_for_prompt(x.prompt)
        w.write(w.dir / f"{i}.json.gz", TrainFull(round=n, row=i, qid=q, stage=x.stage, kind=x.kind, reward=x.reward,
                                                  chars=len(x.output), prompt=x.prompt, text=x.output))
    return w.finish()


def derive_train(force: bool = False) -> list[int]:
    """Training-row full texts for every crowned round of the window that has no ``train.done`` yet."""
    done = []
    for n in store.batch_rounds():
        if force or not has_marker(n, "train"):
            m = write_train(n, force)
            if m is not None:
                done.append(n)
                print(f"full text: r{n} training file, {m.count} rows, {m.bytes / 1e6:.1f} MB")
    return done


# ---------------------------------------------------------------------------------------------------------
# Retention and index


def transcript_rounds() -> list[int]:
    """Rounds whose transcripts were read (``derived/rollout_facts``), ascending."""
    return sorted(int(p.name[1:7]) for p in (config.DERIVED / FACTS_DIR_NAME).glob("r*.jsonl.zst"))


def latest_rounds(keep: int = KEEP_LATEST, read: list[int] | None = None) -> list[int]:
    """The latest ``keep`` rounds whose transcripts were read (``read``, default ``transcript_rounds()``),
    ascending: the rounds whose head and winner texts are kept, and whose best entry's answers are read when they
    have no crown (``entry_view.best_entries``)."""
    lat = transcript_rounds() if read is None else sorted(read)
    return lat[-keep:] if keep > 0 else []


def flagged_rounds() -> set[int]:
    """Rounds with an entry shard (a flagged entry, or a best entry not pruned yet), or entry full texts already
    written."""
    out = {int(p.name[1:7]) for p in (config.DERIVED / ENTRY_DIR_NAME).glob("r*_u*.json")}
    out |= {int(p.parent.name[1:]) for p in full_root().glob("r*/entry-u*.done")}
    return out


def keep_rounds(latest: list[int] | None = None, flagged: set[int] | None = None) -> set[int]:
    """Rounds whose head/winner full texts are kept: the latest 15 transcript rounds and every flagged round."""
    return set(latest_rounds(KEEP_LATEST, latest)) | (flagged_rounds() if flagged is None else set(flagged))


def prune(keep: set[int]) -> list[str]:
    """Remove ``head/`` and ``winner/`` (and their markers) of rounds not in ``keep``; never train or entries."""
    removed = []
    root = full_root()
    if not root.exists():
        return removed
    for d in root.glob("r*"):
        if not d.is_dir() or not re.fullmatch(r"r\d{6}", d.name) or int(d.name[1:]) in keep:
            continue
        for kind in ("head", "winner"):
            sub = d / kind
            mk = d / f"{kind}.done"
            if mk.exists():
                mk.unlink()  # the marker goes first: a half-pruned kind is never listed as complete
            if sub.exists():
                shutil.rmtree(sub)
                removed.append(f"{d.name}/{kind}")
    return removed


def remove_entry(n: int, uid: int) -> bool:
    """Remove one entry's answer texts of round ``n``: its marker first, then ``entry-u<uid>/``, both paths built
    from the two numbers. True when anything was there. The caller decides that they may go (only a best entry's
    do: ``entry_view.prune_best``); rewrite the index afterwards."""
    kind = entry_kind(int(uid))
    mk, sub = marker_path(int(n), kind), round_dir(int(n)) / kind
    found = mk.exists() or sub.exists()
    mk.unlink(missing_ok=True)  # the marker goes first: a half-removed kind is never listed as complete
    if sub.is_dir():
        shutil.rmtree(sub)
    return found


def build_index() -> FullIndex:
    """index.json from the ``.done`` markers alone (no tree walk)."""
    rounds: dict[str, RoundIndex] = {}
    files = size = 0
    for mk in sorted(full_root().glob("r*/*.done")):
        n = int(mk.parent.name[1:])
        kind = mk.name[: -len(".done")]
        m = Marker.model_validate_json(mk.read_bytes())
        ri = rounds.setdefault(str(n), RoundIndex())
        if kind == "train":
            ri.train = m.count
        elif kind == "head":
            ri.head = True
        elif kind == "winner":
            ri.winner = True
        elif kind.startswith("entry-u"):
            ri.entries = sorted({*ri.entries, int(kind[len("entry-u"):])})
        files += m.count
        size += m.bytes
    return FullIndex(generated_at=int(time.time()), rounds=dict(sorted(rounds.items(), key=lambda kv: int(kv[0]))),
                     files=files, bytes=size)


def write_index() -> FullIndex:
    """Write index.json when its content (apart from ``generated_at``) changed, so an idle run touches nothing."""
    idx = build_index()
    path = full_root() / "index.json"
    if path.exists():
        try:
            old = FullIndex.model_validate_json(path.read_bytes())
        except ValueError:
            old = None
        if old is not None and old.model_dump(exclude={"generated_at"}) == idx.model_dump(exclude={"generated_at"}):
            return old
    _atomic(path, idx.model_dump_json().encode())
    return idx


def derive(force: bool = False) -> str:
    """The derive step: training rows of new crowned rounds, retention, index. No network."""
    trained = derive_train(force)
    removed = prune(keep_rounds())
    idx = write_index()
    return (f"full text: {len(trained)} training files written, {len(removed)} pruned, index lists "
            f"{len(idx.rounds)} rounds, {idx.files:,} files, {idx.bytes / 1e6:.0f} MB")


# ---------------------------------------------------------------------------------------------------------
# Backfill (re-streams archives whose full texts are missing)


class BackfillReport(BaseModel):
    mb: float = 0.0
    files: int = 0
    seconds: float = 0.0
    peak_rss_mb: float = 0.0
    done: list[str] = Field(default_factory=list)


def _peak_rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def _crowned(n: int) -> bool:
    """Whether round ``n`` has a winner (so a winner archive to expect); unknown rounds count as crowned."""
    try:
        return bool(store.round(n).get("winner_outcomes"))
    except FileNotFoundError:
        return True


def backfill_answers(rounds: list[int], force: bool = False, report: BackfillReport | None = None) -> None:
    """Head and winner full texts of ``rounds`` that have no marker yet (one streaming pass per file)."""
    # rollouts imports this module for its streaming hooks, so it is imported here to break the cycle
    from affinewatch import rollouts

    todo = [n for n in rounds if force or not (has_marker(n, "head") and (has_marker(n, "winner") or not _crowned(n)))]
    if not todo:
        return
    index = rollouts.rollout_index()
    for n in todo:
        for f in (rollouts.gate_entries(index).get(n) or {}).get("files", []):
            role = f.get("role")
            if role in ("head", "winner") and (force or not has_marker(n, role)):
                _stream_into(f, AnswerSink(n, role, force=force), report)


def _stream_into(f: dict, sink: AnswerSink, report: BackfillReport | None) -> bool:
    """Stream one archive file into a sink; the marker is written only when sha and row count check out."""
    # rollouts imports this module for its streaming hooks, so it is imported here to break the cycle
    from affinewatch import rollouts

    st: dict = {}
    t0 = time.monotonic()
    for row in rollouts.stream_rows(f["key"], f.get("sha256"), st):
        sink.add(row)
    if st.get("sha_ok") is False or (f.get("rows") and st.get("rows") != f["rows"]):
        print(f"  warning: {f['key']}: sha or row count differs from the listing; no marker written", file=sys.stderr)
        return False
    _note(report, f["key"], st, sink.finish(), t0)
    return True


def backfill_entries(force: bool = False, report: BackfillReport | None = None) -> None:
    """Every flagged entry's answers, and its round's head answers, where their markers are missing."""
    # entry_view imports this module for its streaming hooks, so it is imported here to break the cycle
    from affinewatch import entry_view

    heads_done: set[int] = set()
    for fe in entry_view.flagged_entries():
        n = fe.round
        need_entry = force or not has_marker(n, entry_kind(fe.uid))
        need_head = n not in heads_done and (force or not has_marker(n, "head"))
        if not (need_entry or need_head):
            continue
        files = entry_view.entry_files(n, fe.queue_pos, fe.won)
        if need_entry and files.entry is not None:
            _stream_into(files.entry, AnswerSink(n, "entry", fe.uid, force), report)
        if need_head and files.head is not None:
            if _stream_into(files.head, AnswerSink(n, "head", force=force), report):
                heads_done.add(n)


def _note(report: BackfillReport | None, key: str, st: dict, m: Marker, t0: float) -> None:
    dt = time.monotonic() - t0
    mb = st.get("bytes", 0) / 1e6
    print(f"  {key}: {mb:.1f} MB streamed, {st.get('rows', 0)} rows, {m.count} files ({m.bytes / 1e6:.1f} MB), "
          f"{dt:.1f} s, peak RSS {_peak_rss_mb():.0f} MB", flush=True)
    if report is not None:
        report.mb += mb
        report.done.append(key)


def backfill(force: bool = False) -> BackfillReport:
    """Training rows of every crowned round, head + winner of the latest 15 transcript rounds, and every flagged
    entry with its round's head; then retention and the index."""
    t0 = time.monotonic()
    rep = BackfillReport()
    derive_train(force)
    backfill_answers(latest_rounds(), force, rep)
    backfill_entries(force, rep)
    prune(keep_rounds())
    idx = write_index()
    rep.files, rep.seconds, rep.peak_rss_mb = idx.files, time.monotonic() - t0, _peak_rss_mb()
    return rep


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python3 -m affinewatch.fulltext", description=__doc__.splitlines()[0])
    ap.add_argument("--backfill", action="store_true", help="write every missing full-text file (re-streams archives)")
    ap.add_argument("--force", action="store_true", help="rewrite item files that exist")
    a = ap.parse_args(argv)
    if a.backfill:
        rep = backfill(a.force)
        print(f"backfill: {rep.mb:.0f} MB streamed, {rep.seconds:.0f} s, peak RSS {rep.peak_rss_mb:.0f} MB, "
              f"{rep.files:,} files listed")
    else:
        print(derive(a.force))
    return 0


if __name__ == "__main__":
    sys.exit(main())
