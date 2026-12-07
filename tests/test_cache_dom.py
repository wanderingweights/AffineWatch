"""Versioned page code in a real (headless) browser: the built site loads its modules by their hashed URLs, and an open
page reloads itself once when the build's page code changes.

Each test builds a site with ``build.build()`` in a temporary home, from a copy of site/ and the data of a built site
(dist_fixture/ or dist/; skipped when neither is built or the headless shell is missing), and serves it with a server
that logs every request:

  * the Monitor loads with no console line, no section error and no error banner, and every module it asks for carries
    ``?v=<hash>`` (the import map applies to the resolved URL of every relative import);
  * a page whose data/version.json names other page code reloads once: the new build is made while the server answers
    the page's first poll (live.js polls at start), so the page was loaded from the old build and polls the new one;
  * a page that is still old after its reload does not reload again (sessionStorage), and with ?nopoll=1, or with no
    <meta name="aw-code"> (site/ served as it is), it never reloads. Later polls come from the 60 s timer, reached
    with the headless shell's virtual time (--virtual-time-budget).
"""

from __future__ import annotations

import json
import re
import shutil
import threading
from collections.abc import Callable
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from affinewatch import build, config
from affinewatch.models import Core, GainRounds, QuestionsNow
from tests.test_pages_dom import ROOT, SHELL, dump

pytestmark = pytest.mark.skipif(not SHELL.exists(), reason="headless shell not installed")

OTHER_CODE = "0123456789"  # the page code a stale data/version.json names in the loop tests
AW_CODE = re.compile(r'<meta name="aw-code" content="([0-9a-f]+)">')
FORCE_POLL = "const t = setInterval(() => { if (window.__awForceUpdate) { clearInterval(t); window.__awForceUpdate(); } }, 200);"


def _source() -> Path:
    for name in ("dist_fixture", "dist"):
        if (ROOT / name / "data" / "core.json").exists():
            return ROOT / name
    pytest.skip("no built site to take the data from (python3 tests/make_fixture.py)")


@pytest.fixture()
def home(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """A home whose builds take a copy of site/ and the core, round indexes and question list of a built site."""
    src = _source() / "data"
    home = tmp_path / "home"
    for attr, sub in (("DIST", "dist"), ("DIST_STAGE", "dist.tmp"), ("DIST_STORE", "dist.store"), ("STATE", "state"),
                      ("CACHE", "cache"), ("DERIVED", "derived"), ("SITE", "site"), ("RUN_LOCK", "state/run.lock")):
        monkeypatch.setattr(config, attr, home / sub)
    shutil.copytree(ROOT / "site", config.SITE)
    core = Core.model_validate_json((src / "core.json").read_bytes())
    qnow = src / "questions_now.json"
    now = QuestionsNow.model_validate_json(qnow.read_bytes()) if qnow.exists() else QuestionsNow()
    monkeypatch.setattr(build, "assemble", lambda: (core, build.BuildReport(rounds=len(core.rounds), crowns=0,
                                                                            batches=0)))
    gain_file = src / "gain_rounds.json"
    gain = GainRounds.model_validate_json(gain_file.read_bytes()) if gain_file.exists() else GainRounds()
    monkeypatch.setattr(build.judge_topics, "load_tags", lambda: {})  # the two files below are taken as built
    monkeypatch.setattr(build, "questions_now", lambda tags=None: now)
    monkeypatch.setattr(build, "gain_rounds", lambda core, tags=None: gain)
    monkeypatch.setattr(build, "TRAIN_DIR", home / "derived" / "train_rows")  # no example shards: not on the Monitor
    monkeypatch.setattr(build, "TEST_DIR", home / "derived" / "test_rows")
    monkeypatch.setattr(build, "RV_DIR", src / "rv")
    if build.entry_view is not None:
        monkeypatch.setattr(build.entry_view, "shard_paths", lambda: sorted((src / "entry").glob("r*_u*.json")))
    return home


class _Logged(SimpleHTTPRequestHandler):
    """Serves the build by path and logs each request; see _Server for what it can change. It always answers in full:
    the two builds of a test fall in the same second, and http.server validates by a Last-Modified in whole seconds."""

    def log_message(self, *args: object) -> None:
        pass

    def do_GET(self) -> None:
        srv: _Server = self.server.owner  # type: ignore[attr-defined]
        path = self.path.split("?", 1)[0]
        srv.log.append(self.path)
        del self.headers["If-Modified-Since"]
        if path == "/data/version.json" and srv.on_first_poll is not None:
            hook, srv.on_first_poll = srv.on_first_poll, None
            hook()
        if path == "/data/version.json" and srv.version_code is not None:
            v = json.loads((config.DIST / "data" / "version.json").read_bytes())
            return self._send(json.dumps({**v, "code": srv.version_code}).encode(), "application/json")
        if path in ("/", "/index.html") and (srv.strip_meta or srv.force_poll):
            html = (config.DIST / "index.html").read_text("utf-8")
            if srv.strip_meta:
                html = AW_CODE.sub("", html)
            if srv.force_poll:
                html = html.replace("</body>", f"<script>{FORCE_POLL}</script>\n</body>")
            return self._send(html.encode(), "text/html")
        super().do_GET()

    def _send(self, body: bytes, kind: str) -> None:
        self.send_response(200)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


class _Server:
    """config.DIST served on a free port. ``on_first_poll`` runs before the first data/version.json is answered;
    ``version_code`` replaces the code in every data/version.json; ``strip_meta`` serves index.html without its meta;
    ``force_poll`` adds a script that runs one poll through window.__awForceUpdate() once the page has started."""

    def __init__(self, on_first_poll: Callable[[], None] | None = None, version_code: str | None = None) -> None:
        self.log: list[str] = []
        self.on_first_poll = on_first_poll
        self.version_code = version_code
        self.strip_meta = False
        self.force_poll = False
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), partial(_Logged, directory=str(config.DIST)))
        self.server.owner = self  # type: ignore[attr-defined]

    def __enter__(self) -> _Server:
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        return self

    def __exit__(self, *exc: object) -> None:
        self.server.shutdown()
        self.server.server_close()

    def url(self, query: str) -> str:
        return f"http://127.0.0.1:{self.server.server_address[1]}/index.html{query}"

    def loads(self, query: str) -> int:
        """How many times the page at ``query`` was asked for."""
        return self.log.count(f"/index.html{query}")


def _code() -> str:
    return json.loads((config.DIST / "data" / "version.json").read_bytes())["code"]


def test_the_page_loads_versioned_and_reloads_once_for_new_code(home: Path) -> None:
    build.build()
    old = _code()

    def new_build() -> None:  # one module changes while the page is open
        util = config.SITE / "js" / "util.js"
        util.write_text(util.read_text("utf-8") + "\n// changed\n", "utf-8")
        build.build()

    q = "?page=monitor&theme=light"
    with _Server(on_first_poll=new_build) as s:
        page = dump(s.url(q), budget_ms=20000)
    new = _code()
    assert new != old and AW_CODE.findall(page.dom) == [new]  # the page shown is the new build's
    assert s.loads(q) == 2  # loaded from the old build, then reloaded once
    assert not page.errors(), page.errors()
    modules = [p for p in s.log if p.startswith("/js/")]
    assert len({p.split("?")[0] for p in modules}) >= 20, modules  # the whole module graph
    assert all(re.search(r"\?v=[0-9a-f]{10}$", p) for p in modules), [p for p in modules if "?v=" not in p]


def _polls(s: _Server) -> int:
    return sum(p.startswith("/data/version.json?") for p in s.log)


def test_a_page_still_old_after_its_reload_does_not_reload_again(home: Path) -> None:
    build.build()
    q = "?page=monitor&theme=light"
    with _Server(version_code=OTHER_CODE) as s:  # every poll names code no page of this build has
        dump(s.url(q), budget_ms=200000)  # 200 s of virtual time: the polls at start and on the 60 s timer
    assert s.loads(q) == 2  # one reload, then it stays
    assert _polls(s) >= 4  # the start of each load, and the timer after the reload


def test_no_reload_with_nopoll_or_without_the_meta_tag(home: Path) -> None:
    build.build()
    with _Server(version_code=OTHER_CODE) as s:
        s.force_poll = True  # with ?nopoll=1 the page polls only when asked
        dump(s.url("?page=monitor&nopoll=1"), budget_ms=20000)
        assert s.loads("?page=monitor&nopoll=1") == 1 and _polls(s) == 1
        s.force_poll, s.strip_meta = False, True  # index.html as site/ has it, as the dev servers serve it
        dump(s.url("?page=monitor&theme=light"), budget_ms=70000)
        assert s.loads("?page=monitor&theme=light") == 1 and _polls(s) >= 3
