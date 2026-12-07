"""A round that has just closed is read by the next run, not only by the nightly one.

`derive` reads the transcripts of closed rounds newer than the newest round already read (``--new N``, default 2,
``rollouts.process_new``), and everything that depends on a read round follows in the same run: the answers' full
texts, the best entry of a round with no crown, the full-text index, the round index, the question cards and the
consensus-wrong list.

The runs are real: ``python3 -m affinewatch derive`` (and ``all``) in a subprocess with a fresh AFFINEWATCH_HOME,
against a synthetic remote served on 127.0.0.1 by ``http.server`` (``AFFINEWATCH_BASE_URL``). Its rounds are cut
down to six base-catalog questions (one an easy check) and two entries, with their archives, ``meta.json`` and
``index.json`` built here; their round files are put in the home's cache, as the refresh step would. The runner
is tools/simulate_new_round.py's (it logs any touch of this checkout's own data directories) with one more audit
hook that refuses every connection to a host other than 127.0.0.1.
"""

from __future__ import annotations

import argparse
import fcntl
import gzip
import hashlib
import http.server
import os
import re
import socket
import struct
import subprocess
import sys
import threading
import time
from collections.abc import Iterator, Sequence
from functools import partial
from pathlib import Path

import orjson
import pytest

from affinewatch import __main__ as cli
from affinewatch import config, entry_view, fulltext, questions, rollouts, roundview
from tools.simulate_new_round import RUNNER

TASKS = ["math:0", "math:1", "math:2", "math:3", "math:4", "math:5"]  # the last one is the round's easy check
EASY = TASKS[-1]
HEAD = ("PFPFPP", "PPFFPP")  # the defending model's two samples
ENTRY = ("PPFPFP", "FPFFPF")  # queue positions 0 and 1; in a crowned round position 0 is the winner
CROWNED = {200: True, 201: False, 202: True, 203: False, 204: True, 205: False}

# One more audit hook in front of the shared runner: no connection, and no name lookup, outside 127.0.0.1.
NO_NETWORK = r"""
import sys
_LOCAL = ("127.0.0.1", "localhost", "::1")
def _local_only(event, args):
    if event == "socket.connect" and len(args) > 1 and isinstance(args[1], tuple) and args[1][0] not in _LOCAL:
        raise ConnectionRefusedError(f"test: no network ({args[1][0]})")
    if event == "socket.getaddrinfo" and args and args[0] not in _LOCAL:
        raise ConnectionRefusedError(f"test: no network ({args[0]})")
sys.addaudithook(_local_only)
"""


def _catalog() -> dict[str, dict]:
    out: dict[str, dict] = {}
    with open(config.BASE_CATALOG_STATIC, "rb") as fh:
        for line in fh:
            row = orjson.loads(line)
            if row["id"] in TASKS:
                out[row["id"]] = row
                if len(out) == len(TASKS):
                    break
    return out


CATALOG = _catalog() if config.BASE_CATALOG_STATIC.exists() else {}
pytestmark = pytest.mark.skipif(len(CATALOG) < len(TASKS), reason="base catalog not in data_static/")


# ---------------------------------------------------------------------------------------------------------
# A synthetic round: its round file (the home's cache), its archives and listings (the remote)


def uids(n: int) -> tuple[int, int]:
    return 10 * n, 10 * n + 1


def round_file(n: int) -> dict:
    """Round ``n`` as the validator publishes it, cut down to six questions and two scored entries."""
    crowned, closed, (u0, u1) = CROWNED[n], 1_800_000_000 + 3600 * n, uids(n)
    entries = [{"queue_pos": q, "uid": u, "hotkey": f"5Hk{u}", "status": "winner" if crowned and q == 0 else "lost",
                "reason": "", "delta": z / 100, "se": 0.01, "z": z, "n_tasks": 5, "kl_tok": 0.004, "step_norm": 1.0,
                "norm_before_cap": 1.0, "cap_rate": 0.0, "registration_block": 1}
               for q, (u, z) in enumerate(((u0, 2.0 if crowned else 1.0), (u1, -0.5)))]
    return {
        "round_id": config.round_id(n), "opened_at": closed - 3000, "closed_at": closed,
        "outcome": "applied" if crowned else "null", "reason": "", "note": "", "seats": 2, "skipped": 0,
        "wall_s": {"total": 3000, "training": 1000, "evaluation": 1800, "kl": 100},
        "head_version_id": f"{n:064d}", "params_hash": "", "n_tasks": 5, "null_pass_rate": 0.6, "null_cap_rate": 0.0,
        "winner_uid": u0 if crowned else None, "round_seed": f"{n:064x}",
        "draw": {"task_ids": TASKS, "weights": [1.0] * len(TASKS), "anchor_ids": [EASY], "anchor_p": [0.9],
                 "round_seed": f"{n:064x}", "snapshot_id": None},
        "anchors": {"ids": [EASY], "n": 1, "record_p": [0.9]},
        "null_outcomes": {"box-0": list(HEAD)},
        "entries": entries,
        "entry_outcomes": [{"queue_pos": e["queue_pos"], "uid": e["uid"], "hotkey": e["hotkey"], "status": e["status"],
                            "outcomes": [ENTRY[e["queue_pos"]]], "kl_tok": 0.004} for e in entries],
        "winner_outcomes": [ENTRY[0]] if crowned else None,
        "duplicates": [],
    }


def archive_rows(n: int, role: str, strings: Sequence[str]) -> list[dict]:
    """Archive rows of one actor: one per question and sample, the key as the answer when the letter is P."""
    out = []
    for s, letters in enumerate(strings):
        for pos, qid in enumerate(TASKS):
            key, passed = CATALOG[qid]["answer"], letters[pos] == "P"
            answer = key if passed else key + "1"
            out.append({
                "round_id": config.round_id(n), "role": role, "sample_index": s, "task_pos": pos, "task_id": qid,
                "prompt": [{"role": "user", "content": f"{rollouts.MANDATE}\n\n{CATALOG[qid]['problem']}"}],
                "gold_answer": key, "outcome": letters[pos], "reward": 1.0 if passed else 0.0, "capped": False,
                "completion_text": f"{role} {s} works on {qid}. So the answer is \\boxed{{{answer}}}",
                "extracted_answer": f"\\boxed{{{answer}}}", "output_tokens": 100 + pos, "finish_reason": "stop",
                **({"anchor": True} if qid == EASY and role == "head" else {}),
            })
    return out


class _Handler(http.server.SimpleHTTPRequestHandler):
    """Serves the remote's directory; logs every path asked for; resets the connection halfway through a file in
    ``remote.drop`` (a stream that fails midway)."""

    def __init__(self, *args, remote: Remote, **kwargs) -> None:
        self.remote = remote
        super().__init__(*args, directory=str(remote.root), **kwargs)

    def do_GET(self) -> None:
        rel = self.path.lstrip("/").split("?", 1)[0]
        self.remote.requests.append(rel)
        if rel in self.remote.drop:
            data = (self.remote.root / rel).read_bytes()
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data[: len(data) // 2])
            self.wfile.flush()
            self.connection.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
            self.close_connection = True
            return
        super().do_GET()

    def log_request(self, code: int | str = "-", size: int | str = "-") -> None:
        self.remote.served.append((self.path.lstrip("/").split("?", 1)[0], int(code)))

    def log_message(self, format: str, *args) -> None:  # noqa: A002 - the base class's name
        pass


class Remote:
    """affine.io for the test: ``public/rollouts/index.json``, each round's ``meta.json`` and archives; for the
    poll also ``public/pull_index.json``, ``public/mining.json`` and the round files (fetched by the refresh step).

    Every file written gets an mtime two seconds after the previous one (a clock that starts in the past), so a
    file rewritten within the same second still answers a conditional GET with 200: Last-Modified has one-second
    resolution."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.gate: dict[int, dict] = {}
        self.requests: list[str] = []
        self.served: list[tuple[str, int]] = []  # (path, HTTP status) of every answer, in order
        self.drop: set[str] = set()
        self.listed: set[str] = set()  # the pull index's paths
        self.mining: dict = {"schema": "sn120-v2-public-1", "last_round": None, "params_hash": "", "round": None,
                             "head_chain": {"head_version_id": "0" * 40}, "queue": {"length": 0}, "generated_at": 0}
        self.clock = int(time.time()) - 100_000
        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), partial(_Handler, remote=self))
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self._write("public/rollouts/index.json", orjson.dumps({"gate": []}))
        self.write_pull_index()
        self.write_mining()

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.server.server_address[1]}/"

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()

    def _write(self, rel: str, data: bytes) -> None:
        p = self.root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
        self.clock += 2
        os.utime(p, (self.clock, self.clock))

    def write_pull_index(self) -> None:
        self._write("public/pull_index.json", orjson.dumps(
            {"schema": "sn120-v2-pull-index-1", "updated_at": self.clock, "files": sorted(self.listed)}))

    def write_mining(self, **fields) -> None:
        """mining.json; with nothing given, only its generated_at and queue change (as every few minutes)."""
        self.mining.update(fields, generated_at=self.clock, queue={"length": self.clock % 97})
        self._write("public/mining.json", orjson.dumps(self.mining))

    def list_path(self, rel: str) -> None:
        """Add a path to the pull index (the file itself need not exist: nothing fetches an unknown group)."""
        self.listed.add(rel)
        self.write_pull_index()

    def close_round(self, n: int) -> None:
        """Round ``n`` closes: its round file is published and listed, and mining.json names it as the last round."""
        self._write(config.round_rel(n), orjson.dumps(round_file(n)))
        self.listed.add(config.round_rel(n))
        self.write_pull_index()
        self.write_mining(last_round={"round_id": config.round_id(n), "outcome": "applied" if CROWNED[n] else "null",
                                      "infra_failure": False})

    def _archive(self, n: int, name: str, rows: list[dict], cut: bool = False, **listing) -> dict:
        """Write one archive file and return its listing. ``cut``: the file served ends cleanly one row early,
        while the listing describes the whole file (its row count and sha256)."""
        rel = f"public/rollouts/gate/{config.round_id(n)}/{name}"
        whole = gzip.compress(b"".join(orjson.dumps(r) + b"\n" for r in rows), mtime=0)
        self._write(rel, gzip.compress(b"".join(orjson.dumps(r) + b"\n" for r in rows[:-1]), mtime=0) if cut else whole)
        return {"key": rel, "rows": len(rows), "bytes": len(whole), "sha256": hashlib.sha256(whole).hexdigest(),
                **listing}

    def publish(self, n: int, cut: str = "", in_pull_index: bool = True) -> None:
        """Put round ``n``'s archives on the remote and list them in its meta.json and in index.json, and in the pull
        index unless ``in_pull_index`` is False (it lags). ``cut``: the name of a file served one row short."""
        files = [self._archive(n, "head.jsonl.gz", archive_rows(n, "head", HEAD), cut == "head.jsonl.gz", role="head")]
        if CROWNED[n]:
            files.append(self._archive(n, "winner.jsonl.gz", archive_rows(n, "winner", ENTRY[:1]),
                                       cut == "winner.jsonl.gz", role="winner"))
        for q, uid in enumerate(uids(n)):
            files.append(self._archive(n, f"entries/{q}.jsonl.gz", archive_rows(n, "entry", ENTRY[q:q + 1]),
                                       role="entry", queue_pos=q, uid=uid, hotkey=f"5Hk{uid}", missing=False))
        rid = config.round_id(n)
        self._write(f"public/rollouts/gate/{rid}/meta.json", orjson.dumps({"round_id": rid, "files": files}))
        self.gate[n] = {"round_id": rid, "closed_at": "2027-01-01T00:00:00Z", "files": files}
        self._write("public/rollouts/index.json", orjson.dumps({"gate": [self.gate[k] for k in sorted(self.gate)]}))
        if in_pull_index:
            self.listed |= {f["key"] for f in files} | {f"public/rollouts/gate/{rid}/meta.json"}
            self.write_pull_index()

    def archives_asked(self) -> list[str]:
        """The archive files asked for so far, in order."""
        return [r for r in self.requests if r.endswith(".jsonl.gz")]


class Home:
    """A fresh AFFINEWATCH_HOME; a round "closes" when its round file reaches the cache (the refresh's job)."""

    def __init__(self, root: Path, remote: Remote, log: Path) -> None:
        self.root, self.remote, self.log = root, remote, log

    def close_round(self, n: int) -> None:
        p = self.root / "cache" / config.round_rel(n)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(orjson.dumps(round_file(n)))

    def _env(self) -> dict[str, str]:
        env = {**os.environ, "AFFINEWATCH_HOME": str(self.root), "AFFINEWATCH_BASE_URL": self.remote.url,
               "AFFINEWATCH_NO_GITHUB": "1", "AFFINEWATCH_SIM_REPO": str(config.ROOT),
               "AFFINEWATCH_SIM_SEEDLOG": str(self.log), "PYTHONUNBUFFERED": "1"}
        for k in ("AFFINEWATCH_FROM", "AFFINEWATCH_DRIFT_WATCH"):
            env.pop(k, None)
        return env

    def _checked(self, stdout: str, stderr: str) -> None:
        assert "test: no network" not in stdout + stderr, stdout + stderr
        assert not (self.log.exists() and self.log.read_text().strip()), self.log.read_text()  # this checkout untouched

    def run(self, *args: str) -> subprocess.CompletedProcess:
        out = subprocess.run([sys.executable, "-c", NO_NETWORK + RUNNER, *args], cwd=str(config.ROOT),
                             env=self._env(), capture_output=True, text=True, timeout=600)
        self._checked(out.stdout, out.stderr)
        return out

    def start(self, *args: str) -> subprocess.Popen:
        """A run in the background (its output read with ``finish``)."""
        return subprocess.Popen([sys.executable, "-c", NO_NETWORK + RUNNER, *args], cwd=str(config.ROOT),
                                env=self._env(), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)

    def finish(self, proc: subprocess.Popen) -> tuple[str, str]:
        stdout, stderr = proc.communicate(timeout=600)
        self._checked(stdout, stderr)
        return stdout, stderr

    # Paths in the home, from the modules' own path functions (relative to this checkout's directories)
    def derived(self, p: Path) -> Path:
        return self.root / "derived" / p.relative_to(config.DERIVED)

    def dist(self, p: Path) -> Path:
        return self.root / "dist" / p.relative_to(config.DIST)

    def facts(self, n: int) -> Path:
        return self.derived(rollouts._paths(n)[0])

    def read(self) -> list[int]:
        return sorted(int(p.name[1:7]) for p in (self.root / "derived" / "rollout_facts").glob("r*.jsonl.zst"))


@pytest.fixture
def home(tmp_path: Path) -> Iterator[Home]:
    remote = Remote(tmp_path / "remote")
    try:
        yield Home(tmp_path / "home", remote, tmp_path / "touches.log")
    finally:
        remote.close()


def _line(out: subprocess.CompletedProcess, prefix: str) -> str:
    return next((x for x in out.stdout.splitlines() if x.startswith(prefix)), "")


# ---------------------------------------------------------------------------------------------------------
# The runs


def test_a_closed_round_is_read_by_the_next_run(home: Home) -> None:
    # Round 200 was read by an earlier nightly run (--archives), the old path.
    home.close_round(200)
    home.remote.publish(200)
    out = home.run("derive", "--archives", "1", "--new", "0")
    assert home.read() == [200], out.stdout + out.stderr
    assert "derive: read 0 rounds, 0 not published yet; transcripts for the latest 1 rounds" in out.stdout

    # Round 201 (no crown) closes and its archive is published: one refresh-like run reads it.
    home.close_round(201)
    home.remote.publish(201)
    before = len(home.remote.requests)
    out = home.run("derive")
    log = out.stdout + out.stderr
    assert "derive: read 1 rounds (r201), 0 not published yet" in out.stdout, log
    assert "step 'transcripts' failed" not in log and "step 'best entries' failed" not in log, log
    asked = [r for r in home.remote.requests[before:] if r.endswith(".jsonl.gz")]
    assert asked == ["public/rollouts/gate/r000201/head.jsonl.gz",  # the defending model's answers
                     "public/rollouts/gate/r000201/entries/0.jsonl.gz"]  # its best entry's (no crown)
    assert home.read() == [200, 201]
    # the answers' full texts, written while reading, and listed in the full-text index
    head_done = home.dist(fulltext.marker_path(201, "head"))
    assert orjson.loads(head_done.read_bytes())["count"] == 2 * len(TASKS)
    assert home.dist(fulltext.answer_path(201, "head", "math:3", 1)).exists()
    index = orjson.loads((home.root / "dist" / "data" / "full" / "index.json").read_bytes())
    assert index["rounds"]["201"]["head"] and index["rounds"]["201"]["entries"] == [uids(201)[0]]
    # the best entry of the round, read in the same run
    shard = entry_view.EntryShard.model_validate_json(
        (home.root / "derived" / entry_view.shard_rel(201, uids(201)[0])).read_bytes())
    assert shard.reason == "best" and shard.n_questions == 5
    # the round index and the question cards
    rv = orjson.loads(home.derived(roundview.index_path(201)).read_bytes())
    assert rv["round"] == 201 and rv["defender_text"] == "full" and len(rv["questions"]) == len(TASKS)
    for qid in TASKS:
        card = orjson.loads(home.dist(questions.card_path(qid)).read_bytes())
        assert {(a["round"], a["role"], a["sample"]) for a in card["answers"] if a["round"] == 201} >= {
            (201, "head", 0), (201, "head", 1)}, qid
    assert (home.root / "derived" / "consensus_wrong.json").exists()

    # Nothing new: the next run reads nothing.
    before = len(home.remote.requests)
    out = home.run("derive")
    assert "derive: read 0 rounds, 0 not published yet" in out.stdout, out.stdout + out.stderr
    assert not [r for r in home.remote.requests[before:] if r.endswith(".jsonl.gz")]

    # The refresh service's own command reads a round that has just closed and builds it into the site in the same
    # run. (Here the round file is put in the cache by the test; tests/test_poll.py has the refresh fetch it.)
    home.close_round(202)
    home.remote.publish(202)
    out = home.run("all", "--archives", "0", "--no-github")
    assert "derive: read 1 rounds (r202), 0 not published yet" in out.stdout, out.stdout + out.stderr
    core = orjson.loads((home.root / "dist" / "data" / "core.json").read_bytes())
    assert core["meta"]["archive_rounds"] == [200, 201, 202]
    assert (home.root / "state" / "run.log").read_text().rstrip().endswith("archives=0 new=2 via=all")


def test_a_backlog_is_read_two_rounds_a_run_oldest_first(home: Home) -> None:
    home.close_round(200)
    home.remote.publish(200)
    home.run("derive", "--archives", "1", "--new", "0")
    for n in (201, 202, 203):  # three rounds closed since the last run
        home.close_round(n)
        home.remote.publish(n)
    home.close_round(204)  # closed, its archive not published yet
    before = len(home.remote.requests)
    out = home.run("derive", "--new", "2")
    assert "derive: read 2 rounds (r201, r202), 1 not published yet, 1 left for the next run" in out.stdout, (
        out.stdout + out.stderr)
    assert home.read() == [200, 201, 202]
    heads = [r for r in home.remote.requests[before:] if r.endswith("head.jsonl.gz")]
    assert heads == ["public/rollouts/gate/r000201/head.jsonl.gz", "public/rollouts/gate/r000202/head.jsonl.gz"]
    assert "public/rollouts/gate/r000202/winner.jsonl.gz" in home.remote.requests[before:]  # crowned: its winner
    assert home.dist(fulltext.marker_path(202, "winner")).exists()

    # The next run carries on; the round published meanwhile is read too.
    home.remote.publish(204)
    out = home.run("derive", "--new", "2")
    assert "derive: read 2 rounds (r203, r204), 0 not published yet" in out.stdout, out.stdout + out.stderr
    assert home.read() == [200, 201, 202, 203, 204]

    # With --archives as well (the nightly), a round is read once: the latest-N pass skips what --new read.
    home.close_round(205)
    home.remote.publish(205)
    before = len(home.remote.requests)
    out = home.run("derive", "--archives", "3", "--new", "2")
    assert "derive: read 1 rounds (r205), 0 not published yet; transcripts for the latest 3 rounds" in out.stdout
    assert [r for r in home.remote.requests[before:] if r.endswith("head.jsonl.gz")] == [
        "public/rollouts/gate/r000205/head.jsonl.gz"]


def test_a_stream_that_fails_midway_leaves_the_round_unread(home: Home) -> None:
    home.close_round(200)
    home.remote.publish(200)
    home.run("derive", "--archives", "1", "--new", "0")
    home.close_round(201)
    home.remote.publish(201)
    home.close_round(202)
    home.remote.publish(202)
    home.remote.drop = {"public/rollouts/gate/r000202/winner.jsonl.gz"}  # after its head file was read whole
    out = home.run("derive")
    log = out.stdout + out.stderr
    assert "derive: step 'transcripts' failed" in log and "derive: FAILED steps: transcripts" in log, log
    assert home.read() == [200, 201]  # round 201 was read before; round 202 is not read
    assert not home.facts(202).exists() and not home.derived(rollouts._paths(202)[1]).exists()
    assert "r202 head: " in out.stdout  # its head file was read whole (and its texts written, marker last) ...
    # ... but the round is not read, so the full-text step of the same run drops them: nothing of it is listed
    assert not home.dist(fulltext.marker_path(202, "head")).exists()
    assert not home.dist(fulltext.marker_path(202, "winner")).exists()
    assert not list((home.root / "dist" / "data" / "full" / config.round_id(202)).rglob("*.json.gz"))
    index = orjson.loads((home.root / "dist" / "data" / "full" / "index.json").read_bytes())
    assert "202" not in index["rounds"] and index["rounds"]["201"]["head"]
    assert home.derived(roundview.index_path(201)).exists()  # the steps after the failed one ran

    home.remote.drop = set()
    out = home.run("derive")
    assert "derive: read 1 rounds (r202), 0 not published yet" in out.stdout, out.stdout + out.stderr
    assert home.read() == [200, 201, 202] and home.dist(fulltext.marker_path(202, "winner")).exists()


def test_a_stream_cut_on_a_row_boundary_leaves_the_round_unread(home: Home) -> None:
    """A file that ends cleanly one row early (no error from HTTP or gzip) is caught by its row count and
    checksum: the round is not read, the step fails, and the next run reads it."""
    home.close_round(200)
    home.remote.publish(200)
    home.run("derive", "--archives", "1", "--new", "0")
    home.close_round(202)
    home.remote.publish(202, cut="winner.jsonl.gz")
    out = home.run("derive")
    log = out.stdout + out.stderr
    assert ("derive: step 'transcripts' failed: RuntimeError: read 0 rounds, 0 not published yet; failed: r202 "
            "(StreamMismatch: public/rollouts/gate/r000202/winner.jsonl.gz: 5 rows, index.json lists 6; sha256 "
            "differs from index.json)") in log, log
    assert home.read() == [200] and not home.facts(202).exists()
    assert not list((home.root / "derived" / "rollout_facts").glob("*.tmp"))  # no half-written facts left either
    assert not home.dist(fulltext.marker_path(202, "winner")).exists()

    home.remote.publish(202)  # the whole file
    out = home.run("derive")
    assert "derive: read 1 rounds (r202), 0 not published yet" in out.stdout, out.stdout + out.stderr
    assert home.read() == [200, 202] and home.dist(fulltext.marker_path(202, "winner")).exists()


def test_a_round_left_unread_below_a_read_one_is_read(home: Home) -> None:
    for n in (200, 201, 202):
        home.close_round(n)
        home.remote.publish(n)
    home.run("derive", "--archives", "1", "--new", "0")  # reads the latest round only
    assert home.read() == [202]
    out = home.run("derive")
    assert "derive: read 2 rounds (r200, r201), 0 not published yet" in out.stdout, out.stdout + out.stderr
    assert home.read() == [200, 201, 202]


# ---------------------------------------------------------------------------------------------------------
# The run lock


def _hold(lock_path: Path):
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    fh = open(lock_path, "a+")  # noqa: SIM115 - held across the test
    fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
    return fh


def _tree(root: Path) -> dict[str, tuple[int, int]]:
    return {str(p.relative_to(root)): (p.stat().st_size, p.stat().st_mtime_ns) for p in root.rglob("*") if p.is_file()}


def test_a_second_all_exits_while_one_runs(home: Home) -> None:
    home.close_round(200)
    home.remote.publish(200)
    lock = _hold(home.root / "state" / "run.lock")  # a run is in progress
    try:
        before = _tree(home.root)
        out = home.run("all", "--no-github")
        assert out.returncode == 0 and "all: another run is in progress; nothing to do" in out.stdout
        assert _tree(home.root) == before and not home.remote.requests  # nothing touched, nothing fetched

        # derive alone does not read transcripts while another run holds the lock; the other steps still run
        out = home.run("derive", "--archives", "1")
        assert "derive: skipping transcripts, another run is in progress" in out.stdout, out.stdout + out.stderr
        assert not home.remote.archives_asked() and home.read() == []
    finally:
        lock.close()
    out = home.run("derive", "--archives", "1")
    assert home.read() == [200], out.stdout + out.stderr


def test_the_nightly_waits_for_a_run_in_progress(home: Home) -> None:
    """`all --archives N` waits for the run lock (tried every few seconds; a tenth of a short wait) and then runs;
    run.log says how long it waited."""
    home.close_round(200)
    home.remote.publish(200)
    lock = _hold(home.root / "state" / "run.lock")  # a run is in progress
    try:
        proc = home.start("all", "--archives", "1", "--new", "0", "--wait-lock", "30")
        first = proc.stdout.readline()  # it says that it waits before it waits
        assert first.startswith("all: another run is in progress; waiting up to 30 s for the run lock"), first
        time.sleep(1)
    finally:
        lock.close()  # the other run ends
    stdout, stderr = home.finish(proc)
    waited = re.search(r"^all: waited (\d+) s for the run lock$", stdout, re.MULTILINE)
    assert proc.returncode == 0 and waited and 1 <= int(waited.group(1)) <= 10, first + stdout + stderr
    assert home.read() == [200]  # it ran: round 200's transcripts were read
    line = (home.root / "state" / "run.log").read_text().splitlines()[-1]
    assert f" waited_s={waited.group(1)} exit=0 " in line and line.endswith(" via=all"), line


def test_the_nightly_gives_up_after_its_wait(home: Home) -> None:
    home.close_round(200)
    home.remote.publish(200)
    lock = _hold(home.root / "state" / "run.lock")  # a run is in progress, and stays
    try:
        before = _tree(home.root)
        t0 = time.monotonic()
        out = home.run("all", "--archives", "1", "--wait-lock", "2")
        took = time.monotonic() - t0
        assert out.returncode == 0, out.stdout + out.stderr
        assert "all: another run still holds the lock after 2 s; nothing done" in out.stdout, out.stdout
        assert 2 <= took < 15 and _tree(home.root) == before and not home.remote.requests  # nothing done
        # The 30-minute refresh (no --archives) and --wait-lock 0 still return at once, as before.
        for args in (("all", "--archives", "0"), ("all", "--archives", "1", "--wait-lock", "0")):
            t0 = time.monotonic()
            out = home.run(*args)
            assert out.returncode == 0 and out.stdout.strip() == "all: another run is in progress; nothing to do"
            assert time.monotonic() - t0 < 5
        assert _tree(home.root) == before and not home.remote.requests
    finally:
        lock.close()


def test_run_lock_in_process(monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
                             capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setattr(config, "STATE", tmp_path / "state")
    monkeypatch.setattr(config, "RUN_LOCK", tmp_path / "state" / "run.lock")
    monkeypatch.setattr(config, "RUN_LOG", tmp_path / "state" / "run.log")

    def must_not_run(args):
        raise AssertionError("a step ran")

    monkeypatch.setattr(cli, "_run_steps", must_not_run)
    lock = _hold(config.RUN_LOCK)
    try:
        assert cli.cmd_all(argparse.Namespace(archives=0, new=2)) == 0
        assert "all: another run is in progress; nothing to do" in capsys.readouterr().out
        assert not config.RUN_LOG.exists()
        with cli._run_lock(argparse.Namespace()) as locked:
            assert not locked
        with cli._run_lock(argparse.Namespace(run_locked=True)) as locked:  # under `all`: already held
            assert locked
    finally:
        lock.close()
    with cli._run_lock(argparse.Namespace()) as locked:
        assert locked
        with pytest.raises(BlockingIOError):  # held while the block runs ...
            _hold(config.RUN_LOCK)
    _hold(config.RUN_LOCK).close()  # ... and released after it


def test_run_log_records_new(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(config, "STATE", tmp_path / "state")
    monkeypatch.setattr(config, "RUN_LOCK", tmp_path / "state" / "run.lock")
    monkeypatch.setattr(config, "RUN_LOG", tmp_path / "state" / "run.log")
    seen: list[bool] = []
    monkeypatch.setattr(cli, "_run_steps", lambda args: seen.append(getattr(args, "run_locked", False)) or [])
    monkeypatch.setattr(cli.store, "refresh_state", lambda: None)
    assert cli.cmd_all(argparse.Namespace(archives=15, new=2)) == 0
    assert seen == [True]  # the steps run with the lock marked as held
    line = config.RUN_LOG.read_text()
    assert line.rstrip().endswith("failed=- archives=15 new=2 via=all"), line


# ---------------------------------------------------------------------------------------------------------
# process_new on its own (in process, its inputs faked)


class _Fake:
    def __init__(self, monkeypatch: pytest.MonkeyPatch, read: list[int], closed: dict[int, dict],
                 listed: dict[int, set[str]], fail: int | None = None) -> None:
        self.calls: list[int] = []
        self.consensus = 0
        self.index_fetched = 0
        index = {"gate": [{"round_id": config.round_id(n), "closed_at": "x", "files": [{"role": r} for r in roles]}
                          for n, roles in listed.items()]}

        def fetch_index():
            self.index_fetched += 1
            return index

        def process_round(n, force=False, index=None, full=True):
            self.calls.append(n)
            if n == fail:
                raise ConnectionResetError("dropped")

        monkeypatch.setattr(rollouts, "facts_rounds", lambda: list(read))
        monkeypatch.setattr(rollouts.store, "all_rounds", lambda: sorted(closed))
        monkeypatch.setattr(rollouts.store, "draw", lambda n: object() if closed[n].get("draw", True) else None)
        monkeypatch.setattr(rollouts.store, "round", lambda n: closed[n])
        monkeypatch.setattr(rollouts, "rollout_index", fetch_index)
        monkeypatch.setattr(rollouts, "process_round", process_round)
        monkeypatch.setattr(rollouts, "rebuild_consensus", lambda: setattr(self, "consensus", self.consensus + 1))


def test_process_new_rules(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(rollouts.fulltext, "KEEP_LATEST", 5)  # the window: the latest 5 closed rounds with a draw
    crowned, plain, no_draw = {"winner_outcomes": ["P"]}, {}, {"draw": False}
    closed = {n: plain for n in range(1, 10)} | {7: crowned, 8: no_draw}  # window: 4, 5, 6, 7, 9
    listed = {n: {"head"} for n in range(1, 10)}  # 7: crowned, its winner file not listed yet
    read = [1, 5, 6]  # 2 and 3 are unread but older than the window; 4 is unread below a read round
    f = _Fake(monkeypatch, read, closed, listed)
    rep = rollouts.process_new(2)
    assert f.calls == [4, 9] and rep.read == [4, 9] and rep.not_published == [7] and not rep.later
    assert f.consensus == 1  # once, after the reads
    f = _Fake(monkeypatch, read, closed, listed)
    rep = rollouts.process_new(1)
    assert f.calls == [4] and rep.read == [4] and rep.later == [9]

    f = _Fake(monkeypatch, [], closed, listed)  # nothing read yet: the window is --archives's
    assert rollouts.process_new(2) == rollouts.NewRounds() and not f.calls and not f.index_fetched
    f = _Fake(monkeypatch, [4, 5, 6, 7, 9], closed, listed)  # the window is read: index.json is not even fetched
    assert rollouts.process_new(2) == rollouts.NewRounds() and not f.index_fetched
    f = _Fake(monkeypatch, read, closed, listed)
    assert rollouts.process_new(0) == rollouts.NewRounds() and not f.calls

    f = _Fake(monkeypatch, read, closed, listed, fail=4)  # a failed round stays unread; the next one goes on
    rep = rollouts.process_new(2)
    assert f.calls == [4, 9] and rep.read == [9] and rep.failed == {4: "ConnectionResetError: dropped"}
    assert f.consensus == 1
    f = _Fake(monkeypatch, read, closed, listed, fail=4)  # a failed attempt counts toward the call's reads
    rep = rollouts.process_new(1)
    assert f.calls == [4] and not rep.read and rep.later == [9] and f.consensus == 0
