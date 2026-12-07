"""New code is served without waiting for new data: every deploy ends with ``all --no-refresh --new 0 --archives 0``
on the box (derive and build, nothing fetched), and a poll that finds the deployed revision (``REVISION``) is not the
one the served build was made from (``data/version.json``'s ``rev``) derives and builds it.

Real subprocess runs against the synthetic remote of tests/test_new_rounds.py, from a copy of the package whose
directory holds a ``REVISION`` file, as the box's code directory does (``site/`` and ``data_static/`` are links to
this checkout's): ``config.ROOT`` is the copy, so the checkout itself is never touched.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import time
from collections.abc import Iterator
from pathlib import Path

import orjson
import pytest

from affinewatch import config, entry_view, poll
from tests.test_new_rounds import NO_NETWORK, Home, Remote, _hold, uids
from tools.simulate_new_round import RUNNER

pytestmark = pytest.mark.skipif(not config.BASE_CATALOG_STATIC.exists(), reason="base catalog not in data_static/")

PI, MINING = "public/pull_index.json", "public/mining.json"


class CodeHome(Home):
    """The synthetic home, run from a code directory of its own (``code``) that may hold a REVISION file."""

    def __init__(self, root: Path, remote: Remote, log: Path, code: Path) -> None:
        super().__init__(root, remote, log)
        self.code = code

    def _cmd(self, *args: str) -> list[str]:
        return [sys.executable, "-c", NO_NETWORK + RUNNER, *args]

    def run(self, *args: str) -> subprocess.CompletedProcess:
        out = subprocess.run(self._cmd(*args), cwd=str(self.code), env=self._env(), capture_output=True, text=True,
                             timeout=600)
        self._checked(out.stdout, out.stderr)
        return out

    def start(self, *args: str) -> subprocess.Popen:
        return subprocess.Popen(self._cmd(*args), cwd=str(self.code), env=self._env(), stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE, text=True)

    def deploy(self, rev: str) -> None:
        """What setup.sh leaves on the server: the new code, with its revision in REVISION."""
        (self.code / "REVISION").write_text(rev + "\n")

    def built(self) -> str | None:
        p = self.root / "dist" / "data" / "version.json"
        return orjson.loads(p.read_bytes()).get("rev") if p.exists() else None

    def state(self) -> poll.PollState:
        return poll.PollState.model_validate_json((self.root / "state" / "poll.json").read_bytes())


def _code_copy(dest: Path) -> Path:
    dest.mkdir(parents=True)
    shutil.copytree(config.ROOT / "affinewatch", dest / "affinewatch",
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    for name in ("site", "data_static"):
        os.symlink(config.ROOT / name, dest / name)
    return dest


@pytest.fixture
def home(tmp_path: Path) -> Iterator[CodeHome]:
    remote = Remote(tmp_path / "remote")
    try:
        h = CodeHome(tmp_path / "home", remote, tmp_path / "touches.log", _code_copy(tmp_path / "code"))
        h.deploy("aaa1111")
        remote.close_round(200)
        remote.publish(200)
        out = h.run("all", "--archives", "1", "--new", "0")
        assert h.read() == [200] and h.built() == "aaa1111", out.stdout + out.stderr
        out = h.run("poll")  # the first poll: one full run, and a state to compare with
        assert "poll: first poll" in out.stdout, out.stdout + out.stderr
        yield h
    finally:
        remote.close()


def _poll(home: CodeHome, code: int = 0) -> tuple[str, list[tuple[str, int]]]:
    before = len(home.remote.served)
    out = home.run("poll")
    assert out.returncode == code, out.stdout + out.stderr
    return out.stdout, home.remote.served[before:]


def test_new_code_is_built_by_the_next_poll(home: CodeHome) -> None:
    stdout, served = _poll(home)
    assert "poll: nothing new" in stdout and served == [(PI, 304), (MINING, 304)]
    home.deploy("bbb2222")
    stdout, served = _poll(home)
    assert "poll: new code deployed (bbb2222): derive, build" in stdout, stdout
    assert "all: refresh skipped (--no-refresh)" in stdout and "all: build took" in stdout, stdout
    assert served == [(PI, 304), (MINING, 304)], served  # no request beyond the two conditional GETs
    assert home.built() == "bbb2222" and home.state().code_tried == ""
    run = (home.root / "state" / "run.log").read_text().splitlines()[-1]
    assert run.endswith(" archives=0 new=0 via=poll"), run
    stdout, served = _poll(home)  # built: nothing to do
    assert "poll: nothing new" in stdout and served == [(PI, 304), (MINING, 304)]
    # new code and new data in one poll: the full run, which builds the new code too
    home.deploy("ccc3333")
    home.remote.list_path("public/pool/active/" + "b" * 64 + ".json")
    stdout, _ = _poll(home)
    assert "poll: pool changed; new code deployed (ccc3333): refresh, derive, build" in stdout, stdout
    assert home.built() == "ccc3333"
    log = (home.root / "state" / "poll.log").read_text().splitlines()
    assert [x.split(" ", 1)[1].rsplit(" exit=", 1)[0] for x in log[-4:]] == [
        "nothing ran=-", "new code deployed (bbb2222) ran=derive,build", "nothing ran=-",
        "pool changed; new code deployed (ccc3333) ran=refresh,derive,build"]


def test_a_revision_that_does_not_build_is_tried_once(home: CodeHome) -> None:
    stage = home.root / "dist.tmp"
    stage.write_text("not a site")  # where a build writes the next site: the build stops, dist/ stays as it was
    home.deploy("ddd4444")
    stdout, _ = _poll(home, code=1)
    assert "poll: new code deployed (ddd4444): derive, build" in stdout, stdout
    assert home.built() == "aaa1111" and home.state().code_tried == "ddd4444"
    stdout, served = _poll(home)  # not tried again every 2 minutes
    assert "poll: nothing new" in stdout and served == [(PI, 304), (MINING, 304)], stdout
    stage.unlink()  # fixed, but the same revision: left to the 30-minute refresh
    stdout, _ = _poll(home)
    assert "poll: nothing new" in stdout
    out = home.run("all", "--archives", "0")
    assert out.returncode == 0 and home.built() == "ddd4444", out.stdout + out.stderr
    stdout, _ = _poll(home)
    assert "poll: nothing new" in stdout
    home.deploy("eee5555")  # a new revision is tried at once
    stdout, _ = _poll(home)
    assert "poll: new code deployed (eee5555)" in stdout and home.built() == "eee5555"


def test_all_no_refresh_fetches_nothing_and_waits_when_told(home: CodeHome) -> None:
    home.deploy("fff6666")
    before = len(home.remote.requests)
    out = home.run("all", "--no-refresh", "--new", "0", "--archives", "0")
    assert out.returncode == 0 and "all: refresh skipped (--no-refresh)" in out.stdout, out.stdout + out.stderr
    assert re.search(r"^  files: .*page code ", out.stdout, re.MULTILINE), out.stdout  # what the build prints
    assert home.remote.requests[before:] == [] and home.built() == "fff6666"  # the local server saw nothing

    lock = _hold(home.root / "state" / "run.lock")  # a poll or refresh in flight
    try:
        proc = home.start("all", "--no-refresh", "--new", "0", "--archives", "0", "--wait-lock", "20")
        first = proc.stdout.readline()
        assert first.startswith("all: another run is in progress; waiting up to 20 s for the run lock"), first
        time.sleep(1)
    finally:
        lock.close()
    stdout, stderr = proc.communicate(timeout=600)
    assert proc.returncode == 0 and re.search(r"^all: waited \d+ s for the run lock$", stdout, re.MULTILINE), (
        first + stdout + stderr)
    assert home.remote.requests[before:] == []


def test_no_refresh_reads_no_entry(home: CodeHome) -> None:
    """Flagged and best entries are streamed whatever --new and --archives say; under --no-refresh they are not: one
    with no shard (after a failed stream, or new code that picks or stores entries differently) waits for a full
    run."""
    home.remote.close_round(201)  # no crown: its best entry (queue position 0) is streamed by a full run
    home.remote.publish(201)
    stdout, _ = _poll(home)
    assert "poll: round 201 closed" in stdout and home.read() == [200, 201], stdout
    shard = home.root / "derived" / entry_view.shard_rel(201, uids(201)[0])
    assert shard.exists()
    shard.unlink()
    before = len(home.remote.requests)
    out = home.run("all", "--no-refresh")  # the flag alone, with the default --new
    assert out.returncode == 0, out.stdout + out.stderr
    assert home.remote.requests[before:] == [] and not shard.exists(), home.remote.requests[before:]
    assert "derive: 1 best entries of rounds with no crown, 0 with answers, 0 pruned; none read (--no-refresh)" in (
        out.stdout), out.stdout
    assert "none read (--no-refresh)" in out.stdout.split("flagged entries", 1)[1].split("\n", 1)[0], out.stdout
    run = (home.root / "state" / "run.log").read_text().splitlines()[-1]
    assert " failed=- archives=0 new=0 via=all" in run, run
    out = home.run("all", "--archives", "0")  # the 30-minute refresh reads it
    assert out.returncode == 0 and shard.exists(), out.stdout + out.stderr
    assert "public/rollouts/gate/r000201/entries/0.jsonl.gz" in home.remote.requests[before:]


def test_without_revision_the_check_is_off(home: CodeHome) -> None:
    (home.code / "REVISION").unlink()
    stdout, served = _poll(home)  # the build says aaa1111, there is no REVISION: nothing to do
    assert "poll: nothing new" in stdout and served == [(PI, 304), (MINING, 304)]
