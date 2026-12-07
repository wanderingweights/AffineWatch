"""The 2-minute poll, ``python3 -m affinewatch poll``: two conditional GETs, and the full run (refresh, derive,
build) only when something happened.

Real subprocess runs in a fresh AFFINEWATCH_HOME against the synthetic remote of tests/test_new_rounds.py, which
serves the pull index, mining.json, the round files and the archives on 127.0.0.1; rounds close and archives are
published there, and the refresh step inside a poll's full run fetches them as on the box.
"""

from __future__ import annotations

import time
from collections.abc import Iterator
from pathlib import Path

import orjson
import pytest

from affinewatch import config, fulltext, poll, questions, rollouts, roundview
from tests.test_new_rounds import TASKS, Home, Remote, _hold

pytestmark = pytest.mark.skipif(not config.BASE_CATALOG_STATIC.exists(), reason="base catalog not in data_static/")

PI, MINING, INDEX = "public/pull_index.json", "public/mining.json", "public/rollouts/index.json"


@pytest.fixture
def home(tmp_path: Path) -> Iterator[Home]:
    remote = Remote(tmp_path / "remote")
    try:
        yield Home(tmp_path / "home", remote, tmp_path / "touches.log")
    finally:
        remote.close()


def _poll(home: Home, code: int = 0) -> tuple[str, list[tuple[str, int]], float]:
    """One poll: its output, the requests it made (path, status), its wall time (with Python start-up)."""
    before = len(home.remote.served)
    t0 = time.monotonic()
    out = home.run("poll")
    wall = time.monotonic() - t0
    assert out.returncode == code, out.stdout + out.stderr
    return out.stdout, home.remote.served[before:], wall


def _state(home: Home) -> poll.PollState:
    return poll.PollState.model_validate_json((home.root / "state" / "poll.json").read_bytes())


def _seeded(home: Home) -> None:
    """Round 200 closed and read (the window is filled by --archives, the nightly's job), then the first poll."""
    home.remote.close_round(200)
    home.remote.publish(200)
    out = home.run("all", "--archives", "1", "--new", "0")
    assert "derive: read 0 rounds, 0 not published yet; transcripts for the latest 1 rounds" in out.stdout, (
        out.stdout + out.stderr)
    assert home.read() == [200]
    stdout, _, _ = _poll(home)
    assert "poll: first poll: refresh, derive, build" in stdout  # no state yet: one full run


def test_poll(home: Home) -> None:
    _seeded(home)

    # Nothing changed: the two conditional GETs (both 304), nothing else, exit 0, fast.
    stdout, served, wall = _poll(home)
    assert served == [(PI, 304), (MINING, 304)] and "poll: nothing new (2 requests" in stdout, (stdout, served)
    took = float(stdout.split(", ")[-1].split(" s)")[0])
    assert took < 1.0 and wall < 10, (took, wall)
    # Changed files with the same content are nothing either: the pull index rewritten (a new updated_at), and
    # mining.json's queue and progress fields.
    home.remote.write_pull_index()
    home.remote.write_mining()
    stdout, served, _ = _poll(home)
    assert served == [(PI, 200), (MINING, 200)] and "poll: nothing new" in stdout, (stdout, served)

    # A round closes with its archive published: one full run, and its answers, index and cards exist.
    home.remote.close_round(201)
    home.remote.publish(201)
    stdout, served, _ = _poll(home)
    assert "poll: round 201 closed; archive of round 201 published: refresh, derive, build" in stdout, stdout
    assert "derive: read 1 rounds (r201), 0 not published yet" in stdout, stdout
    assert ("public/rollouts/gate/r000201/head.jsonl.gz", 200) in served
    assert home.read() == [200, 201] and home.dist(fulltext.marker_path(201, "head")).exists()
    assert home.derived(roundview.index_path(201)).exists()
    for qid in TASKS:
        card = orjson.loads(home.dist(questions.card_path(qid)).read_bytes())
        assert any(a["round"] == 201 for a in card["answers"]), qid
    # ... and the next two polls do nothing.
    for _ in range(2):
        stdout, served, _ = _poll(home)
        assert served == [(PI, 304), (MINING, 304)] and "poll: nothing new" in stdout, (stdout, served)

    # A round closes before its archive is published: the run fetches its round file and the round waits.
    home.remote.close_round(202)
    stdout, served, _ = _poll(home)
    assert "poll: round 202 closed: refresh, derive, build" in stdout and "derive: read 0 rounds, 1 not published yet" \
        in stdout, stdout
    assert _state(home).waiting == [202]
    # Its archive is published, listed in index.json only (the pull index lags): the next poll reads it although
    # neither of the two files changed.
    home.remote.publish(202, in_pull_index=False)
    stdout, served, _ = _poll(home)
    assert served[:3] == [(PI, 304), (MINING, 304), (INDEX, 200)], served
    assert "poll: archive of round 202 published: refresh, derive, build" in stdout, stdout
    assert "derive: read 1 rounds (r202), 0 not published yet" in stdout and home.read() == [200, 201, 202]
    assert _state(home).waiting == []
    stdout, served, _ = _poll(home)  # nothing waits any more: back to two requests
    assert served == [(PI, 304), (MINING, 304)] and "poll: nothing new" in stdout, (stdout, served)
    # When the pull index catches up, that is not news either.
    home.remote.publish(202)
    stdout, served, _ = _poll(home)
    assert "poll: nothing new" in stdout, stdout

    # The lock is held by another run: one line, exit 0, no request.
    lock = _hold(home.root / "state" / "run.lock")
    try:
        stdout, served, _ = _poll(home)
        assert "poll: another run is in progress; nothing to do" in stdout and served == []
    finally:
        lock.close()

    # The pool files change: one full run.
    home.remote.list_path("public/pool/active/" + "a" * 64 + ".json")
    stdout, _, _ = _poll(home)
    assert "poll: pool changed: refresh, derive, build" in stdout, stdout

    # One line per poll in state/poll.log: what changed, what ran, the exit code, the duration.
    lines = (home.root / "state" / "poll.log").read_text().splitlines()
    assert len(lines) == 12, lines
    whats = [x.split(" ", 1)[1].rsplit(" ran=", 1)[0] for x in lines]
    assert whats == ["first poll", "nothing", "nothing", "round 201 closed; archive of round 201 published",
                     "nothing", "nothing", "round 202 closed", "archive of round 202 published", "nothing", "nothing",
                     "another run is in progress", "pool changed"], whats
    assert " ran=refresh,derive,build exit=" in lines[3] and " ran=- exit=0 duration_s=" in lines[1]
    runs = (home.root / "state" / "run.log").read_text().splitlines()
    assert [x.rsplit(" via=", 1)[1] for x in runs] == ["all", "poll", "poll", "poll", "poll", "poll"]


def test_a_backlog_is_read_by_the_next_polls(home: Home) -> None:
    _seeded(home)
    for n in (201, 202, 203):  # three rounds closed and published while no poll ran
        home.remote.close_round(n)
        home.remote.publish(n)
    stdout, _, _ = _poll(home)
    assert "derive: read 2 rounds (r201, r202), 0 not published yet, 1 left for the next run" in stdout, stdout
    stdout, served, _ = _poll(home)  # the two files did not change, but round 203 is published and unread
    assert served[:2] == [(PI, 304), (MINING, 304)] and "poll: round 203 not read yet: refresh, derive, build" in stdout
    assert "derive: read 1 rounds (r203)" in stdout and home.read() == [200, 201, 202, 203]
    stdout, served, _ = _poll(home)
    assert served == [(PI, 304), (MINING, 304)] and "poll: nothing new" in stdout


def test_a_round_that_cannot_be_read_is_left_to_the_refresh(home: Home) -> None:
    _seeded(home)
    home.remote.close_round(201)
    home.remote.publish(201, cut="head.jsonl.gz")  # its head file ends one row early, every time
    stdout, served, _ = _poll(home, code=1)  # the full run ran, and its derive step failed
    assert "poll: round 201 closed; archive of round 201 published" in stdout
    assert served.count(("public/rollouts/gate/r000201/head.jsonl.gz", 200)) == 1
    assert home.read() == [200] and _state(home).tried == [201]
    stdout, served, _ = _poll(home)  # not streamed again every 2 minutes: the 30-minute refresh retries it
    assert served == [(PI, 304), (MINING, 304)] and "poll: nothing new" in stdout, (stdout, served)
    home.remote.publish(201)  # fixed: the next refresh-like run reads it
    out = home.run("all", "--archives", "0")
    assert "derive: read 1 rounds (r201), 0 not published yet" in out.stdout, out.stdout + out.stderr
    stdout, _, _ = _poll(home)
    assert home.read() == [200, 201] and "poll: nothing new" in stdout


def test_poll_state_survives_a_damaged_file(home: Home) -> None:
    _seeded(home)
    (home.root / "state" / "poll.json").write_text("{ not json")
    stdout, _, _ = _poll(home)  # an unreadable state counts as none: one full run, then a fresh state
    assert "poll: first poll: refresh, derive, build" in stdout
    assert _state(home).rounds == [200]


def test_unread_rounds_of_the_window_only(monkeypatch: pytest.MonkeyPatch) -> None:
    """In process: only unread published rounds of the kept window call for a run; a run's attempts (the oldest of
    them, up to --new) that stay unread are "tried" and no longer call for one."""
    monkeypatch.setattr(rollouts, "kept_window", lambda: [5, 6, 7, 8])
    monkeypatch.setattr(rollouts, "facts_rounds", lambda: [6])
    seen = poll.Seen(rounds=[3, 4, 5, 6, 7, 8], archives={n: ["head"] for n in (3, 4, 5, 7, 8)})
    monkeypatch.setattr(poll, "seen_now", lambda: seen)
    monkeypatch.setattr(poll.store, "round", lambda n: {})
    prev = poll.PollState(rounds=seen.rounds, archives=seen.archives)
    found = poll.check(prev, 2)
    assert found.changes == ["rounds 5, 7, 8 not read yet"]  # 3 and 4 are older than the window
    after = poll.after_run(prev, found)  # the run read nothing: 5 and 7 were tried, 8 waits for the next run
    assert after.tried == [5, 7] and after.waiting == []
    assert poll.check(after, 2).changes == ["round 8 not read yet"]
    assert poll.check(after.model_copy(update={"tried": [5, 7, 8]}), 2).changes == []
