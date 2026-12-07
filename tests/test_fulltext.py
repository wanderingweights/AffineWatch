"""Tests for affinewatch.fulltext: offline, from the written full-text files (skipped when absent), plus the
retention logic on a temporary home with tiny synthetic inputs."""

from __future__ import annotations

import gzip
from pathlib import Path

import orjson
import pytest

from affinewatch import catalog as catalog_mod
from affinewatch import config, store
from affinewatch import entry_view as EV
from affinewatch import fulltext as F
from affinewatch.models import EntryShard, Shard


def _need(path: Path) -> Path:
    if not path.exists():
        pytest.skip(f"{path} not written yet")
    return path


def test_record_bytes_are_stable() -> None:
    rec = F.AnswerFull(round=1, role="head", qid="gen:1", pos=0, sample=0, outcome="P", tokens=3, chars=2,
                       extracted=r"\boxed{2}", text="ab")
    a, b = F.encode(rec), F.encode(rec)
    assert a == b and a[4:8] == b"\x00\x00\x00\x00"  # gzip mtime field is zero
    assert orjson.loads(gzip.decompress(a))["text"] == "ab"
    assert F.answer_path(5, "head", "gen:12", 1).name == "gen_12-1.json.gz"
    assert F.entry_path(5, 9, "dapo:3").parent.name == "entry-u9"


def test_r163_training_row_is_whole() -> None:
    _need(F.marker_path(163, "train"))
    p = _need(config.DERIVED / "train_rows" / "r000163.json")
    tr = Shard.model_validate_json(p.read_bytes()).train_rows[0]
    item = F.read_item(_need(F.train_path(163, tr.row)))
    rows = catalog_mod.batch_rows(store.batch(163))
    assert item["text"] == rows[tr.row].output
    assert item["prompt"] == rows[tr.row].prompt
    assert item["chars"] == tr.n_chars == len(item["text"])
    assert F.read_marker(163, "train").count == len(rows) == 2630


def _entry_shard() -> EntryShard:
    return EV.load_shard(_need(EV.shard_path(163, 829)))


def test_r163_entry_full_files() -> None:
    _need(F.marker_path(163, "entry-u829"))
    s = _entry_shard()
    qids = {q.qid for q in s.questions}
    assert all(F.entry_path(163, 829, q).exists() for q in qids)
    assert F.read_marker(163, "entry-u829").count == len(qids)
    checked = 0
    for q in s.questions:
        if not q.entry_head:
            continue
        e = F.read_item(F.entry_path(163, 829, q.qid))
        if e["pos"] != q.pos:  # a question drawn twice keeps one file
            continue
        assert e["text"].startswith(q.entry_head) and e["text"].endswith(q.entry_tail)
        assert len(e["text"]) == q.entry_chars == e["chars"]
        h = F.read_item(_need(F.answer_path(163, "head", q.qid, 0)))
        assert h["text"].startswith(q.head_head) and h["text"].endswith(q.head_tail)
        assert len(h["text"]) == q.head_chars
        assert h["outcome"] == q.head_outcome and e["outcome"] == q.entry_outcome
        checked += 1
    assert checked >= 300


def test_index_lists_r163() -> None:
    idx = F.FullIndex.model_validate_json(_need(F.full_root() / "index.json").read_bytes())
    r = idx.rounds.get("163")
    assert r is not None and r.train == 2630 and 829 in r.entries and r.head
    assert idx.files >= 2630


def test_markers_count_their_files() -> None:
    markers = list(F.full_root().glob("r*/*.done"))
    if not markers:
        pytest.skip("no full-text markers written yet")
    for mk in markers:
        m = F.Marker.model_validate_json(mk.read_bytes())
        d = mk.parent / mk.name[: -len(".done")]
        files = [p for p in d.iterdir() if p.name.endswith(".json.gz")]
        assert m.count == len(files), mk
        assert m.bytes == sum(p.stat().st_size for p in files), mk


def test_retention_keeps_latest_and_flagged(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(config, "DIST", tmp_path / "dist")
    monkeypatch.setattr(config, "DERIVED", tmp_path / "derived")
    facts = tmp_path / "derived" / "rollout_facts"
    facts.mkdir(parents=True)
    rounds = list(range(100, 121))
    for n in rounds[1:]:  # 101..120 were read; 100 is an old round with a flagged entry
        (facts / f"{config.round_id(n)}.jsonl.zst").write_bytes(b"")
    (tmp_path / "derived" / "entry").mkdir()
    (tmp_path / "derived" / "entry" / "r000100_u5.json").write_bytes(b"{}")
    rec = F.AnswerFull(round=0, role="head", qid="gen:1", pos=0, sample=0, outcome="P", tokens=1, chars=1,
                       extracted=None, text="x")
    for n in rounds:
        for kind in ("head", "winner", "train"):
            w = F.KindWriter(n, kind)
            w.write(F.round_dir(n) / kind / "gen_1-0.json.gz", rec)
            w.finish()
    w = F.KindWriter(100, "entry-u5")
    w.write(F.entry_path(100, 5, "gen:1"), rec)
    w.finish()

    keep = F.keep_rounds()
    assert keep == set(range(106, 121)) | {100}
    removed = F.prune(keep)
    assert len(removed) == 2 * 5  # head and winner of 101..105
    for n in rounds:
        kept = n in keep
        assert (F.round_dir(n) / "head").exists() == kept == F.has_marker(n, "head")
        assert (F.round_dir(n) / "winner").exists() == kept
        assert F.has_marker(n, "train") and (F.round_dir(n) / "train").exists()
    assert F.has_marker(100, "entry-u5")
    idx = F.write_index()
    assert idx.rounds["100"].entries == [5] and not idx.rounds["101"].head and idx.rounds["120"].head
    assert idx.files == 21 + 2 * len(keep) + 1


def test_latest_rounds() -> None:
    assert F.latest_rounds(3, [5, 1, 4, 2]) == [2, 4, 5]
    assert F.latest_rounds(15, [7, 3]) == [3, 7]
    assert F.latest_rounds(0, [1, 2]) == [] and F.latest_rounds(3, []) == []
    assert F.latest_rounds() == F.transcript_rounds()[-F.KEEP_LATEST:]
    assert F.keep_rounds([1, 2, 3], set()) == {1, 2, 3}


def test_remove_entry(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(config, "DIST", tmp_path / "dist")
    rec = F.AnswerFull(round=0, role="entry", qid="gen:1", pos=0, sample=0, outcome="P", tokens=1, chars=1,
                       extracted=None, text="x")
    for kind in ("entry-u7", "entry-u8", "head"):
        w = F.KindWriter(50, kind)
        w.write(F.round_dir(50) / kind / "gen_1-0.json.gz", rec)
        w.finish()
    assert F.remove_entry(50, 7)
    assert not F.has_marker(50, "entry-u7") and not (F.round_dir(50) / "entry-u7").exists()
    assert F.has_marker(50, "entry-u8") and F.has_marker(50, "head") and (F.round_dir(50) / "head").exists()
    assert not F.remove_entry(50, 7) and not F.remove_entry(51, 8)
    assert F.build_index().rounds["50"].entries == [8]
