"""Every page of the app draws, says what it is about and links in the right form, in a real (headless) browser.

Serves a built site on a free port and dumps the DOM of every page with the headless shell (console output kept):

  * monitor, exploits, test, progress, rounds, the round page of a crowned round, of a round with no decision and of a flagged
    entry (?page=round&round=R#rv?vs=U, the entry as the challenger) and the question page of a known question id draw with no
    section error, no error banner and no console line, on the page they were asked for (body[data-page]);
  * each page shows its lead: the four questions on the Monitor, the question of a question page as the kicker of its lead,
    the round of a round page (its kicker, its headline, the breadcrumb "Rounds › Round R"), the entry as the challenger of
    its round page, the question of the question page in its breadcrumb;
  * every link has the form of the router: ?page=<a page>, ?page=round&round=<a round in the data> with an optional
    #rv?... view (its keys known; vs an entry of that round), a bare #rv?... view on a round page, #question?id=<id>,
    #round=<n> and #win=all; no link uses an old section address (#crowns, ?only=...), and no link anywhere is an old record
    link (#entry?..., #examples?...);
  * old addresses without ?page= land on their page in their new form, read from where the page ends up: #crowns and
    #integrity on their pages, #examples?round=R&kind=train on round R's page as #rv?is=file (the other old record forms are
    tests/test_roundview_dom.py's: test_old_addresses_land_in_the_new_form);
  * a round without a crown shows its own round: its breadcrumb and kicker name it and the challenger is one of its entries.

It runs on the real dist/ and on dist_fixture/ (python3 tests/make_fixture.py). Skipped when the headless shell or a build
is missing. The other DOM tests use the harness below (serve, dump, parse).
"""

from __future__ import annotations

import html
import json
import re
import subprocess
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from functools import partial
from html.parser import HTMLParser
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, quote, urlparse

import pytest

ROOT = Path(__file__).resolve().parent.parent
SHELL = Path.home() / ".cache/ms-playwright/chromium_headless_shell-1223/chrome-headless-shell-linux64/chrome-headless-shell"
BUILDS = ("dist", "dist_fixture")

pytestmark = pytest.mark.skipif(not SHELL.exists(), reason="headless shell not installed")

PAGE_IDS = {"monitor", "exploits", "test", "progress", "rounds", "round", "question"}
LEAD = {
    "exploits": "Is anyone gaming the test?",
    "test": "Can the test be trusted?",
    "progress": "Is the model improving?",
    "rounds": "Is it running?",
}
ANSWERS = [("gaming", "Is anyone gaming the test?"), ("test", "Can the test be trusted?"),
           ("model", "Is the model improving?"), ("running", "Is it running?")]
OLD_HASH = re.compile(r"^#(now|status|over-time|integrity|training|pool|grader|crowns|findings|timeline|changes)(?:[?&]|$)")
ID_RE = re.compile(r"^[A-Za-z0-9_.-]+:\S+$")
RV_KEYS = {"vs", "dm", "ch", "src", "topic", "is", "verdict", "before", "easy", "also", "q", "s", "row", "think", "find", "sort"}
VOID = {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "param", "source", "track", "wbr"}
NOT_TEXT = {"script", "style"}


# ---------------------------------------------------------------------------------------------------------------
# the harness: serve a build, dump a page, read its DOM


class Node:
    """An element of the dumped DOM: its tag, attributes and children (nodes and text)."""

    def __init__(self, tag: str, attrs: dict[str, str]) -> None:
        self.tag = tag
        self.attrs = attrs
        self.kids: list[Node | str] = []

    @property
    def classes(self) -> set[str]:
        return set(self.attrs.get("class", "").split())

    def iter(self, tag: str | None = None):
        for k in self.kids:
            if isinstance(k, Node):
                if tag is None or k.tag == tag:
                    yield k
                yield from k.iter(tag)

    def find(self, pred) -> list[Node]:
        return [n for n in self.iter() if pred(n)]

    def first(self, pred) -> Node | None:
        return next((n for n in self.iter() if pred(n)), None)

    def text(self) -> str:
        out = []
        for k in self.kids:
            if isinstance(k, str):
                out.append(k)
            elif k.tag not in NOT_TEXT:
                out.append(k.text())
        return " ".join(" ".join(out).split())


class _Tree(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.root = Node("#root", {})
        self.stack = [self.root]

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        n = Node(tag, {k: v or "" for k, v in attrs})
        self.stack[-1].kids.append(n)
        if tag not in VOID:
            self.stack.append(n)

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self.stack[-1].kids.append(Node(tag, {k: v or "" for k, v in attrs}))

    def handle_endtag(self, tag: str) -> None:
        for i in range(len(self.stack) - 1, 0, -1):
            if self.stack[i].tag == tag:
                del self.stack[i:]
                return

    def handle_data(self, data: str) -> None:
        self.stack[-1].kids.append(data)


def parse(dom: str) -> Node:
    t = _Tree()
    t.feed(dom)
    t.close()
    return t.root


@dataclass
class Page:
    url: str
    dom: str
    console: list[str] = field(default_factory=list)  # console lines of the page (a web font that did not load is left out)

    def __post_init__(self) -> None:
        self.root = parse(self.dom)

    @property
    def body(self) -> Node:
        return self.root.first(lambda n: n.tag == "body") or self.root

    @property
    def page(self) -> str:
        return self.body.attrs.get("data-page", "")

    def errors(self) -> list[str]:
        """What says the page failed: a section error, the error banner, a console line."""
        out = [f"section error: {n.text()[:200]}" for n in self.root.find(lambda n: "sec-error" in n.classes)]
        banner = self.root.first(lambda n: n.attrs.get("id") == "error-banner")
        if banner is not None and "hidden" not in banner.attrs:
            out.append(f"error banner: {banner.text()[:200]}")
        out += [f"console: {c[:300]}" for c in self.console]
        return out

    def crumbs(self) -> str:
        nav = self.root.first(lambda n: n.tag == "nav" and "ui-crumbs" in n.classes)
        return nav.text() if nav is not None else ""


class _Quiet(SimpleHTTPRequestHandler):
    def log_message(self, *args: object) -> None:
        pass


def _with_pages(pages: dict[str, str]):
    """a handler that serves `pages` (path -> html) from memory and everything else from the build"""

    class Handler(_Quiet):
        def do_GET(self) -> None:  # noqa: N802
            body = pages.get(self.path.split("?", 1)[0])
            if body is None:
                return super().do_GET()
            data = body.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    return Handler


class Served:
    """A build served on a free port for as long as the block runs: `with Served(root) as s: s.url("?page=test")`.
    `pages` (path -> html) are served from memory beside the build, for a harness page."""

    def __init__(self, root: Path, pages: dict[str, str] | None = None) -> None:
        self.root = root
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), partial(_with_pages(pages or {}), directory=str(root)))

    def __enter__(self) -> Served:
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        return self

    def __exit__(self, *exc: object) -> None:
        self.server.shutdown()
        self.server.server_close()

    def url(self, query: str = "", hash_: str = "") -> str:
        return f"http://127.0.0.1:{self.server.server_address[1]}/index.html{query}{hash_}"


def dump(url: str, width: int = 1400, height: int = 2000, budget_ms: int = 9000) -> Page:
    out = subprocess.run(
        [str(SHELL), "--headless", "--no-sandbox", "--disable-gpu", f"--window-size={width},{height}",
         f"--virtual-time-budget={budget_ms}", "--enable-logging=stderr", "--v=0", "--dump-dom", url],
        capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, f"{url}: the headless shell exited {out.returncode}: {out.stderr[-400:]}"
    console = [ln for ln in out.stderr.splitlines() if ":CONSOLE" in ln and "fonts.g" not in ln]
    return Page(url, out.stdout, console)


def dump_all(urls: dict[str, str], workers: int = 6) -> dict[str, Page]:
    with ThreadPoolExecutor(max_workers=workers) as ex:
        return dict(zip(urls, ex.map(dump, urls.values())))


# a page that loads an address of the app in an iframe and, once it has drawn (and put an old address in its new form),
# writes where it ended up: {"href", "page", "errors"}
WHERE = """<!doctype html><meta charset="utf-8"><title>where</title><iframe id="f" style="width:1400px;height:900px;border:0"></iframe>
<pre id="out">running</pre><script>
const f = document.getElementById("f");
f.src = new URLSearchParams(location.search).get("u");
const t0 = Date.now();
let seen = 0;
(function poll() {
  let d = null;
  try { d = f.contentDocument; } catch (e) { d = null; }
  const ready = d && d.body && d.body.dataset.page && d.querySelector("#main .sec .sec-body > *");
  if (ready && !seen) seen = Date.now();
  const out = document.getElementById("out");
  if (ready && Date.now() - seen > 1200) {
    out.textContent = "WHERE " + JSON.stringify({ href: f.contentWindow.location.href, page: d.body.dataset.page, errors: d.querySelectorAll(".sec-error").length }) + " END";
    return;
  }
  if (Date.now() - t0 > 30000) { out.textContent = "WHERE " + JSON.stringify({ error: "the page did not draw" }) + " END"; return; }
  setTimeout(poll, 100);
})();
</script>"""


def where(s: Served, address: str) -> dict:
    """where an address of the app ("?nopoll=1#crowns") ends up: {href, page, errors, console}; needs Served(root, {"/__where.html": WHERE})"""
    url = f"http://127.0.0.1:{s.server.server_address[1]}/__where.html?u={quote('/index.html' + address, safe='')}"
    page = dump(url, budget_ms=40000)
    m = re.search(r"WHERE (\{.*?\}) END", html.unescape(page.dom), re.S)
    assert m, f"{address}: the harness did not finish: {page.dom[-300:]}"
    out = json.loads(m.group(1))
    assert "error" not in out, f"{address}: {out}"
    out["console"] = page.console
    return out


def load_core(root: Path) -> dict:
    return json.loads((root / "data" / "core.json").read_text("utf-8"))


def built(name: str) -> Path:
    root = ROOT / name
    if not (root / "data" / "core.json").exists():
        pytest.skip(f"{name}/ has not been built" + (" (python3 tests/make_fixture.py)" if name == "dist_fixture" else ""))
    return root


# ---------------------------------------------------------------------------------------------------------------
# what to open in a build


def card_file(root: Path, qid: str) -> Path:
    prefix, _, rest = qid.partition(":")
    return root / "data" / "q" / prefix / (rest.replace("/", "_") + ".json")


def has_index(root: Path, r: int) -> bool:
    return (root / "data" / "rv" / f"r{r:06d}.json").exists()


@dataclass
class Picks:
    crowned: int
    no_decision: int | None
    entry: tuple[int, int]
    question: str
    uncrowned: list[int]  # rounds with entries and no crown, with an index: round 140 (the one once shown wrong) and the first


def picks(root: Path, core: dict) -> Picks:
    rows = sorted(core["rounds"], key=lambda r: r["round"])
    crowned = [r["round"] for r in rows if r.get("crown") and r.get("winner_uid") is not None]
    nd = [r["round"] for r in rows if r.get("outcome") == "no_decision"]
    fe = sorted(core.get("flagged_entries") or [], key=lambda f: (f.get("shard") is None, -f["round"]))
    assert crowned and fe, "the build has no crown or no flagged entry to open"
    ids = [c["qid"] for c in core.get("consensus_wrong") or []] + ["dapo:8337"]
    qid = next((q for q in ids if card_file(root, q).exists()), ids[0])
    entered = {e["round"] for e in core["entries"]}
    held = [r["round"] for r in rows if r.get("outcome") not in ("applied", "no_decision") and r["round"] in entered and has_index(root, r["round"])]
    return Picks(crowned=crowned[-1], no_decision=nd[-1] if nd else None, entry=(fe[0]["round"], fe[0]["uid"]),
                 question=qid, uncrowned=sorted({r for r in held if r == 140} | set(held[:1])))


def page_urls(s: Served, p: Picks) -> dict[str, tuple[str, str]]:
    """name -> (url, the page it must land on)"""
    q = "&nopoll=1"
    out = {
        "monitor": (s.url(f"?page=monitor{q}"), "monitor"),
        "exploits": (s.url(f"?page=exploits{q}"), "exploits"),
        "test": (s.url(f"?page=test{q}"), "test"),
        "progress": (s.url(f"?page=progress{q}"), "progress"),
        "rounds": (s.url(f"?page=rounds{q}"), "rounds"),
        "round": (s.url(f"?page=round&round={p.crowned}{q}"), "round"),
        "entry": (s.url(f"?page=round&round={p.entry[0]}{q}", f"#rv?vs={p.entry[1]}"), "round"),
        "question": (s.url(f"?page=question{q}", f"#question?id={p.question}"), "question"),
    }
    if p.no_decision is not None:
        out["round-no-decision"] = (s.url(f"?page=round&round={p.no_decision}{q}"), "round")
    return out


@pytest.fixture(scope="module", params=BUILDS)
def site(request):
    """(root, core, picks, {name: (Page, the page it must land on)}) for one build, every page dumped once."""
    root = built(request.param)
    core = load_core(root)
    p = picks(root, core)
    with Served(root) as s:
        urls = page_urls(s, p)
        pages = dump_all({k: u for k, (u, _) in urls.items()})
    return root, core, p, {k: (pages[k], urls[k][1]) for k in urls}


# ---------------------------------------------------------------------------------------------------------------
# link forms


def rv_problems(frag: str, r: int | None, entries: dict[int, set[int]]) -> list[str]:
    """the problems of a #rv?... view of round r: an unknown key, a vs that is not an entry of the round, a q that is no id"""
    errs = []
    hq = parse_qs(frag.partition("?")[2], keep_blank_values=True)
    for k in hq:
        if k not in RV_KEYS and not k.startswith("f."):
            errs.append(f"an unknown key {k!r} in a view")
    vs = (hq.get("vs") or [None])[0]
    if vs is not None and (not vs.isdigit() or (r is not None and int(vs) not in entries.get(r, set()))):
        errs.append(f"a view whose challenger vs={vs} is not an entry of round {r}")
    q = (hq.get("q") or [None])[0]
    if q is not None and not ID_RE.match(q):
        errs.append(f"a view of a question that is no id: q={q}")
    return errs


def link_problems(page: Page, core: dict) -> list[str]:
    rounds = {r["round"] for r in core["rounds"]}
    entries: dict[int, set[int]] = {}
    for e in core["entries"]:
        entries.setdefault(e["round"], set()).add(e["uid"])
    here = parse_qs(urlparse(page.url).query)
    here_round = int(here["round"][0]) if page.page == "round" and here.get("round", [""])[0].isdigit() else None
    errs: list[str] = []
    for a in page.root.iter("a"):
        href = a.attrs.get("href", "")
        if href.startswith(("http://", "https://")):
            continue
        if not href or href == "#":
            errs.append(f"a link that goes nowhere: {a.text()[:60]!r}")
            continue
        query, sep, frag = href.partition("#")
        frag = f"#{frag}" if sep else ""
        q = parse_qs(query[1:]) if query.startswith("?") else {}
        if query and not query.startswith("?"):
            errs.append(f"{href}: not an address of the app")
        if "only" in q:
            errs.append(f"{href}: a link to a section drawn alone")
        page_id = (q.get("page") or [None])[0]
        if query and page_id not in PAGE_IDS:
            errs.append(f"{href}: no such page")
        r = None
        if page_id == "round":
            rs = (q.get("round") or [""])[0]
            if not rs.isdigit() or int(rs) not in rounds:
                errs.append(f"{href}: a round page of a round not in the data")
            else:
                r = int(rs)
        if not frag:
            continue
        if OLD_HASH.match(frag):
            errs.append(f"{href}: an old section address")
        elif frag.startswith(("#entry?", "#examples?")):
            errs.append(f"{href}: an old record link")
        elif frag == "#rv" or frag.startswith("#rv?"):
            if query and page_id != "round":
                errs.append(f"{href}: a round view on the {page_id} page")
            elif not query and page.page != "round":
                errs.append(f"{href}: a bare round view on the {page.page} page")
            errs += [f"{href}: {e}" for e in rv_problems(frag, r if query else here_round, entries)]
        elif frag.startswith("#question?"):
            hq = parse_qs(frag.partition("?")[2])
            if not ID_RE.match((hq.get("id") or [""])[0]):
                errs.append(f"{href}: a question link without a question id")
            if query and page_id != "question":
                errs.append(f"{href}: a question hash on the {page_id} page")
        elif not re.fullmatch(r"#(round=\d+)?(&?win=all)?", frag):
            errs.append(f"{href}: an unknown hash")
    return errs


# ---------------------------------------------------------------------------------------------------------------
# the tests


def test_every_page_draws(site) -> None:
    _, _, _, pages = site
    errs = []
    for name, (page, want) in pages.items():
        errs += [f"{name}: {e}" for e in page.errors()]
        if page.page != want:
            errs.append(f"{name}: landed on page {page.page!r}, expected {want!r}")
    assert not errs, "\n".join(errs)


def round_lead(page: Page, r: int) -> list[str]:
    """the round page names its round: the kicker of its top, its headline, the breadcrumb Rounds › Round R"""
    errs = []
    top = page.root.first(lambda n: n.attrs.get("id") == "roundtop")
    if top is None:
        return ["no round top (section roundtop)"]
    kick = top.first(lambda n: "ui-kicker" in n.classes)
    head = top.first(lambda n: "data-headline" in n.attrs)
    if kick is None or not kick.text().startswith(f"Round {r}"):
        errs.append(f"the kicker names {kick.text() if kick else None!r}, not round {r}")
    if head is None or not head.text():
        errs.append("no headline")
    if page.crumbs() != f"Rounds Round {r}":
        errs.append(f"breadcrumb {page.crumbs()!r}")
    return errs


def challenger(page: Page) -> str:
    view = page.root.first(lambda n: n.attrs.get("id") == "roundview")
    head = view.first(lambda n: n.tag == "div" and "rv-h-ch" in n.classes) if view is not None else None
    return head.text() if head is not None else ""


def test_each_page_shows_its_lead(site) -> None:
    root, core, p, pages = site
    mon = pages["monitor"][0]
    head = mon.root.first(lambda n: "data-headline" in n.attrs)
    assert head is not None and head.text(), "the Monitor has no headline"
    got = [(n.attrs.get("data-answer"), n.first(lambda k: "ui-kicker" in k.classes)) for n in mon.root.find(lambda n: "data-answer" in n.attrs)]
    assert [(a, k.text() if k else "") for a, k in got] == ANSWERS, got
    for name, question in LEAD.items():
        lead = pages[name][0].root.first(lambda n: n.tag == "header" and "ui-lead" in n.classes)
        assert lead is not None, f"{name}: no lead"
        kick = lead.first(lambda n: "ui-kicker" in n.classes)
        answer = lead.first(lambda n: n.tag == "h1")
        assert kick is not None and kick.text() == question, f"{name}: the lead asks {kick.text() if kick else None!r}"
        assert answer is not None and answer.text(), f"{name}: the lead has no answer"
    errs = []
    for name, r in (("round", p.crowned), ("round-no-decision", p.no_decision), ("entry", p.entry[0])):
        if name in pages:
            errs += [f"{name}: {e}" for e in round_lead(pages[name][0], r)]
    r, u = p.entry
    if has_index(root, r) and not re.search(rf"\buid {u}\b", challenger(pages["entry"][0])):
        errs.append(f"entry: the challenger of round {r} is {challenger(pages['entry'][0])[:60]!r}, not uid {u}")
    assert not errs, "\n".join(errs)
    question = pages["question"][0]
    assert question.crumbs() == f"Question {p.question}", f"question: breadcrumb {question.crumbs()!r}"
    if card_file(root, p.question).exists():
        assert question.root.first(lambda n: n.attrs.get("data-id") == p.question) is not None, "question: no card drawn"


def test_record_links_have_the_right_form(site) -> None:
    _, core, _, pages = site
    errs = []
    for name, (page, _) in pages.items():
        errs += [f"{name}: {e}" for e in link_problems(page, core)]
    assert not errs, "\n".join(sorted(set(errs)))
    test_page = pages["test"][0]
    assert any(a.attrs.get("href", "").startswith("#question?id=") for a in test_page.root.iter("a")) or not core.get("consensus_wrong"), \
        "Test and pool links no question"


@pytest.mark.parametrize("name", BUILDS)
def test_old_addresses_land_on_their_page(name: str) -> None:
    root = built(name)
    core = load_core(root)
    crowned = [r["round"] for r in core["rounds"] if r.get("crown") and r.get("winner_uid") is not None and has_index(root, r["round"])]
    if not crowned:
        pytest.skip("no crowned round has an index")
    ex = crowned[-1]
    cases = {  # address (no ?page=: the one-page site) -> (its query parts after landing, its hash)
        "?nopoll=1#crowns": ({"page": "progress"}, ""),
        "?nopoll=1#integrity": ({"page": "exploits"}, ""),
        f"?nopoll=1#examples?round={ex}&kind=train": ({"page": "round", "round": str(ex)}, "#rv?is=file"),
    }
    with Served(root, {"/__where.html": WHERE}) as s:
        with ThreadPoolExecutor(max_workers=3) as pool:
            got = dict(zip(cases, pool.map(lambda a: where(s, a), cases)))
    errs = []
    for address, (parts, hash_) in cases.items():
        o = got[address]
        u = urlparse(o["href"])
        q = {k: v[0] for k, v in parse_qs(u.query).items()}
        if any(q.get(k) != v for k, v in parts.items()):
            errs.append(f"{address}: landed on {o['href']}")
        if (f"#{u.fragment}" if u.fragment else "") != hash_:
            errs.append(f"{address}: the address ends {u.fragment!r}, expected {hash_!r}")
        if o["page"] != parts["page"] or o["errors"] or o["console"]:
            errs.append(f"{address}: page {o['page']!r}, section errors {o['errors']}, console {o['console'][:2]}")
    assert not errs, "\n".join(errs)


@pytest.mark.parametrize("name", BUILDS)
def test_a_round_without_a_crown_shows_its_own_round(name: str) -> None:
    root = built(name)
    core = load_core(root)
    p = picks(root, core)
    if not p.uncrowned:
        pytest.skip("no round with entries and no crown has an index")
    entries: dict[int, set[int]] = {}
    for e in core["entries"]:
        entries.setdefault(e["round"], set()).add(e["uid"])
    with Served(root) as s:
        pages = dump_all({r: s.url(f"?page=round&round={r}&nopoll=1") for r in p.uncrowned})
    errs = []
    for r in p.uncrowned:
        page = pages[r]
        errs += [f"round {r}: {e}" for e in page.errors() + round_lead(page, r)]
        m = re.search(r"\buid (\d+)\b", challenger(page))
        if not m or int(m.group(1)) not in entries.get(r, set()):
            errs.append(f"round {r}: the challenger {challenger(page)[:60]!r} is not an entry of round {r}")
    assert not errs, "\n".join(errs)
