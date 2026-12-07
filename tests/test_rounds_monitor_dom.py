"""The outcome of a round on the Rounds page and the Monitor, what changed, and the marker detail of the board, in a real
(headless) browser.

Serves the live ``site/`` over the data of a build (``dist/`` and the fixture ``dist_fixture/``: ``python3 tests/make_fixture.py``),
so the files under test are the sources and the numbers are those of the build. The page files are the ones of ``site/`` with a
small probe appended to ``index.html`` (the same page, a copy per scenario): once the page has drawn, the probe does what a
reader does (shows every row, focuses and taps a change, points at and clicks every marker) and writes what it saw into the page
(``data-*`` attributes and a ``#probe-log``), which the harness of tests/test_pages_dom.py then dumps and reads. Everything the
page should say is compared with ``tools/readings_dump.mjs`` (site/js/readings.js under node), never with a second copy of its
words.

  * Rounds: the head is Round, Closed, Outcome, Entries, Best signal, Questions swapped, To look at, Length (no "Result", "The
    crown" or "Retest of the previous crown"); every row links to its round; each Outcome cell holds the round's `short.crown`
    in the strong weight and its `short.fate`, the gain of the retest where the crown has one, and a state mark exactly when the
    outcome's state is watch or alarm, and none wraps at 1440 px; on the real build five rounds are named (185 held, 183 failed
    retest, 175 passed and merged, 173 merged then failed, 163 reverted by hand);
  * Monitor: the headline is `roundNews(core).headline`; under it one quiet row per `roundOutcome(core).facts` (label and the
    words as written, the round or entry a fact names as a link), then the deck and the live line; a change with a `detail`
    carries it as the row's title and as a second line that shows while the row has focus or has been tapped, and a pull-request
    change links to the pull request when a marker carries its address (fixture: a pull-request change with a detail);
  * the board: pointing at a code marker lists each pull request as its label (else its title) and, when that is not the title,
    the full title in the quiet colour; its pinned detail does the same as a link to the pull request and keeps the marker's
    sources behind "Where this comes from" (never in the hover); no text of the board, the hovers or the pinned details says
    "undone", "paid" or "noise"; the pinned round's line says the round's outcome in the words of readings.js;
  * no labels on a plot: no row prints series names, end labels, leader lines or values on its marks; a row with more than one series
    or a threshold line has its key in its head (the names the data and the thresholds give), every head has the reading readings.js
    gives, the only text left in a plot is the value of the small off-scale triangle, every value axis has two to four labels, and no
    text inside a plot (every row, the lane and the axis, with the six more rows shown) overlaps another, measured at 1440 and 400 px;
  * no error bars on observed values: the board's pass rate and outside benchmarks are plain lines and dots (no band, whisker or "±"
    in the chart or its hover), their 95% range and error are columns of the table view with the build's numbers; the grey band of
    the crown gains, which is what luck alone gives, stays and is a spread; the Rounds page and the Monitor's round block carry no "±";
  * 400 px wide: no sideways scroll on the Rounds page and the Monitor.

Skipped when the headless shell, node or a build is missing.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from tests.test_pages_dom import BUILDS, SHELL, Node, Page, Served, built, dump, load_core

ROOT = Path(__file__).resolve().parent.parent
SITE = ROOT / "site"
DUMP = ROOT / "tools" / "readings_dump.mjs"

pytestmark = [
    pytest.mark.skipif(not SHELL.exists(), reason="headless shell not installed"),
    pytest.mark.skipif(shutil.which("node") is None, reason="node not installed"),
]

MINUS = "−"
HEAD = ["Round", "Closed", "Outcome", "Entries", "Best signal", "Questions swapped", "To look at", "Length"]
OLD_HEAD = ["Result", "The crown", "Retest of the previous crown"]
# real rounds with each kind of fate: round -> the kind of readings.roundOutcome
NAMED = {185: "held", 183: "failed_retest", 175: "passed_merged", 173: "merged_failed_retest", 163: "reverted"}
BANNED = re.compile(r"\b(undone|paid|noise)\b", re.I)


# ---------------------------------------------------------------------------------------------------------------
# the probe: what a reader does, written into the page


PROBE = r"""
<script>
(() => {
  const SCENARIO = "__SCENARIO__";
  const root = document.documentElement;
  const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
  const until = async (fn) => { for (let i = 0; i < 160; i++) { const v = fn(); if (v) return v; await sleep(50); } return null; };
  const log = (cls, attrs, html) => {
    let box = document.getElementById("probe-log");
    if (!box) { box = document.createElement("div"); box.id = "probe-log"; document.body.append(box); }
    const d = document.createElement("div");
    d.className = cls;
    for (const [k, v] of Object.entries(attrs)) d.setAttribute(k, v);
    d.innerHTML = html;
    box.append(d);
  };

  // What changed: every row, then what each row with a detail shows to a keyboard reader (focus) and a touch reader (a tap)
  async function reveal() {
    const more = document.querySelector("#news .ui-more");
    if (more) { more.click(); await sleep(150); }
    for (const li of document.querySelectorAll("#news .mn-log .ui-li.has-detail")) {
      const d = li.querySelector(".mn-evt-detail");
      const show = () => getComputedStyle(d).display;
      const rec = { before: show(), hasLink: Boolean(li.querySelector("a")), tabindex: li.getAttribute("tabindex") };
      const focusable = li.querySelector("a") || li;
      focusable.focus(); await sleep(30); rec.focused = show();
      focusable.blur(); await sleep(30); rec.blurred = show();
      const aside = li.querySelector(".ui-li-aside");
      aside.dispatchEvent(new MouseEvent("click", { bubbles: true })); await sleep(30);
      rec.tapped = show(); rec.open = li.classList.contains("is-open");
      aside.dispatchEvent(new MouseEvent("click", { bubbles: true })); await sleep(30);
      rec.tappedAgain = show();
      li.setAttribute("data-reveal", JSON.stringify(rec));
    }
  }

  // the board: point at every marker (its hover), then click it (its pinned detail)
  async function markers() {
    await until(() => document.querySelector("g.bd-mkg"));
    for (const g of document.querySelectorAll("g.bd-mkg")) {
      const attrs = { "data-kind": g.dataset.kind, "data-round": /round (\d+)/.exec(g.getAttribute("aria-label"))[1] };
      g.dispatchEvent(new PointerEvent("pointerenter", { bubbles: false, clientX: 40, clientY: 40 }));
      const tip = document.querySelector(".tip");
      log("probe-tip", attrs, tip && !tip.hidden ? tip.innerHTML : "");
      g.dispatchEvent(new PointerEvent("pointerleave", { bubbles: false }));
      g.dispatchEvent(new MouseEvent("click", { bubbles: true }));
      const pop = document.querySelector(".bd-pop");
      log("probe-pop", attrs, pop && !pop.hidden ? pop.innerHTML : "");
      const x = document.querySelector(".bd-pop-x");
      if (x) x.click();
    }
  }

  // the board's plots: the six more rows shown, then for every row, the lane and the axis how many texts sit inside the plot and how
  // many of them overlap another (the boxes of the texts, measured)
  async function overlaps() {
    const more = document.querySelector(".bd-morebtn");
    if (more && more.getAttribute("aria-expanded") !== "true") { more.click(); await sleep(300); }
    for (const row of document.querySelectorAll(".bd-stack .bd-row")) {
      if (row.hidden) continue;
      const boxes = [];
      for (const t of row.querySelectorAll(".bd-cell svg text")) {
        if (getComputedStyle(t).visibility === "hidden" || t.style.opacity === "0" || !t.textContent.trim()) continue;
        const r = t.getBoundingClientRect();
        if (r.width >= 1 && r.height >= 1) boxes.push({ t: t.textContent.trim(), l: r.left, r: r.right, top: r.top, b: r.bottom });
      }
      const pairs = [];
      for (let i = 0; i < boxes.length; i++) for (let j = i + 1; j < boxes.length; j++) {
        const a = boxes[i], b = boxes[j];
        if (a.l < b.r - 0.5 && b.l < a.r - 0.5 && a.top < b.b - 0.5 && b.top < a.b - 0.5) pairs.push(a.t + " | " + b.t);
      }
      // how far the plot stops short of its column: the right edge of the cell less the right end of its longest line (a grid line)
      const cell = row.querySelector(".bd-cell");
      const ends = [...row.querySelectorAll(".bd-cell svg line")].map((l) => l.getBoundingClientRect()).filter((r) => r.width > 100).map((r) => r.right);
      if (cell && ends.length) row.setAttribute("data-short", String(Math.round(cell.getBoundingClientRect().right - Math.max(...ends))));
      row.setAttribute("data-texts", String(boxes.length));
      row.setAttribute("data-overlaps", String(pairs.length));
      if (pairs.length) row.setAttribute("data-overlap-pairs", pairs.slice(0, 5).join(" ; "));
    }
  }

  // the table view of the board draws when it opens
  async function tableView() {
    const summary = document.querySelector("details.bd-tv > summary");
    if (summary) { summary.click(); await sleep(300); }
  }

  const SCENARIOS = {
    base: async () => {},
    rounds: async () => {
      const more = document.querySelector("#rounds .ui-more");
      if (more) { more.click(); await sleep(150); }
      // an outcome that fits on one line is one line high (21 px); a wrapped one is two or more
      const cells = [...document.querySelectorAll(".rd-out")];
      root.setAttribute("data-outcomes", String(cells.length));
      root.setAttribute("data-wrapped", String(cells.filter((c) => c.getBoundingClientRect().height > 30).length));
    },
    board: async () => { await overlaps(); },
    monitor: async () => { await reveal(); await overlaps(); await markers(); await tableView(); },
  };

  (async () => {
    await until(() => document.querySelector("#main .ui-table, #main .mn-round, #main .sec-error"));
    await sleep(800); // the web font loads and the board draws again
    try { await SCENARIOS[SCENARIO](); } catch (e) { root.setAttribute("data-probe-error", String((e && e.stack) || e)); }
    root.setAttribute("data-scrollw", String(root.scrollWidth));
    root.setAttribute("data-innerw", String(window.innerWidth));
    root.setAttribute("data-probe", "done");
  })();
})();
</script>
"""


def composed(name: str, tmp: Path) -> Path:
    """A site folder to serve: the live files of site/, the data of the build `name`, and one copy of index.html per scenario with
    the probe appended."""
    root = tmp / name
    root.mkdir()
    for child in SITE.iterdir():
        if child.name not in ("index.html", "data"):
            (root / child.name).symlink_to(child)
    (root / "data").symlink_to(ROOT / name / "data")
    html = (SITE / "index.html").read_text("utf-8")
    for scenario in ("base", "rounds", "board", "monitor"):
        (root / f"t_{scenario}.html").write_text(html.replace("</body>", PROBE.replace("__SCENARIO__", scenario) + "</body>"), "utf-8")
    return root


# ---------------------------------------------------------------------------------------------------------------
# what readings.js says, and what the build holds


def readings_of(name: str) -> dict:
    """tools/readings_dump.mjs on the core of a build: roundNews and roundOutcome of the latest round, roundOutcome of every round."""
    out = subprocess.run(["node", str(DUMP), str(ROOT / name / "data" / "core.json")], capture_output=True, text=True, check=True, cwd=ROOT)
    return json.loads(out.stdout)


def points(delta: float) -> str:
    """A gain as the page writes it: 0.0121 -> "+1.2 points", -0.0121 -> "−1.2 points", 0.0004 -> "0.0 points"."""
    v = delta * 100
    t = f"{abs(v):.1f}"
    return f"{'' if float(t) == 0 else '+' if v > 0 else MINUS}{t} points"


def norm(s: str) -> str:
    return " ".join(s.split())


def bare(s: str) -> str:
    """The words with no whitespace, so a link inside a sentence does not change them."""
    return re.sub(r"\s+", "", s)


def cls(n: Node, name: str) -> bool:
    return name in n.classes


# ---------------------------------------------------------------------------------------------------------------
# the pages of a build, dumped once


def hover_round(core: dict) -> int:
    """The round the board is pointed at: the newest one of the board's window (the last 30 rounds) that has an outside benchmark, else the
    latest round."""
    rounds = sorted(r["round"] for r in core["rounds"])
    window = set(rounds[-30:])
    models = [m for m in (core.get("benchmarks") or {}).get("models") or [] if m.get("kind") in (None, "merged") and m.get("round") in window]
    return max((m["round"] for m in models), default=rounds[-1])


def probe_url(s: Served, scenario: str, query: str, hash_: str = "") -> str:
    return f"http://127.0.0.1:{s.server.server_address[1]}/t_{scenario}.html{query}{hash_}"


class Site:
    def __init__(self, name: str, core: dict, readings: dict, pages: dict[str, Page]) -> None:
        self.name, self.core, self.readings, self.pages = name, core, readings, pages
        self.latest = max(r["round"] for r in core["rounds"])
        self.rounds = {r["round"]: r for r in core["rounds"]}


@pytest.fixture(scope="module", params=BUILDS)
def site(request, tmp_path_factory):
    name = request.param
    built(name)
    core = load_core(ROOT / name)
    readings = readings_of(name)
    latest = max(r["round"] for r in core["rounds"])
    root = composed(name, tmp_path_factory.mktemp("site"))
    q = "?page={}&nopoll=1"
    with Served(root) as s:
        jobs = {  # key -> (url, width, height)
            "rounds": (probe_url(s, "rounds", q.format("rounds")), 1440, 2600),
            "rounds400": (probe_url(s, "base", q.format("rounds")), 400, 2600),
            "monitor": (probe_url(s, "monitor", q.format("monitor"), "#win=all"), 1440, 2600),
            "monitor400": (probe_url(s, "board", q.format("monitor")), 400, 2600),
            "pinned": (probe_url(s, "base", q.format("monitor"), f"#round={latest}"), 1440, 2600),
            "hover": (probe_url(s, "base", q.format("monitor") + f"&hover={hover_round(core)}"), 1440, 2600),
        }
        with ThreadPoolExecutor(max_workers=6) as ex:
            dumped = dict(zip(jobs, ex.map(lambda j: dump(j[0], j[1], j[2], 12000), jobs.values())))
    return Site(name, core, readings, dumped)


def test_every_page_draws_and_the_probe_finished(site: Site) -> None:
    errs = []
    for key, page in site.pages.items():
        errs += [f"{key}: {e}" for e in page.errors()]
        html = page.root.first(lambda n: n.tag == "html")
        got = html.attrs if html is not None else {}
        if got.get("data-probe") != "done":
            errs.append(f"{key}: the probe did not finish")
        if got.get("data-probe-error"):
            errs.append(f"{key}: probe error {got['data-probe-error'][:300]}")
    assert not errs, "\n".join(errs)


# ---------------------------------------------------------------------------------------------------------------
# Rounds: the Outcome column


def table_rows(page: Page) -> dict[int, Node]:
    """round -> the <tr> of the Rounds table, found through the link of its first cell."""
    rows: dict[int, Node] = {}
    table = page.root.first(lambda n: n.tag == "table" and cls(n, "ui-tbl"))
    assert table is not None, "the Rounds page has no table"
    for tr in table.iter("tr"):
        link = tr.first(lambda n: n.tag == "a" and cls(n, "ui-rowlink"))
        m = re.search(r"round=(\d+)", link.attrs.get("href", "")) if link is not None else None
        if m:
            rows[int(m.group(1))] = tr
    return rows


def test_the_head_has_one_outcome_column(site: Site) -> None:
    page = site.pages["rounds"]
    table = page.root.first(lambda n: n.tag == "table" and cls(n, "ui-tbl"))
    head = [norm(th.text()) for th in table.iter("th") if th.attrs.get("scope") == "col"]
    assert head == HEAD, head
    assert not [h for h in head if h in OLD_HEAD]


def test_every_row_links_to_its_round_and_shows_all_rounds(site: Site) -> None:
    rows = table_rows(site.pages["rounds"])
    assert set(rows) == set(site.rounds), "the table does not list every round of the build once it is shown in full"
    for n, tr in rows.items():
        link = tr.first(lambda x: x.tag == "a" and cls(x, "ui-rowlink"))
        href = link.attrs["href"]
        assert "page=round" in href and f"round={n}" in href, href
        assert norm(link.text()) == str(n)


def test_each_outcome_cell_says_what_readings_says(site: Site) -> None:
    rows = table_rows(site.pages["rounds"])
    outcomes = site.readings["outcomes"]
    errs = []
    for n, tr in rows.items():
        o = outcomes[str(n)]
        cell = tr.find(lambda x: x.tag == "td")[2]
        text = norm(cell.text())
        crown, fate = o["short"]["crown"], o["short"]["fate"]
        strong = cell.first(lambda x: cls(x, "rd-out-crown"))
        if strong is None or norm(strong.text()) != crown:
            errs.append(f"round {n}: the strong part is {strong.text() if strong else None!r}, not {crown!r}")
        if fate and fate not in text:
            errs.append(f"round {n}: {fate!r} is not in {text!r}")
        if not fate and (text != crown and not re.fullmatch(re.escape(crown) + r"( Needs a look| Alarm)?", text)):
            errs.append(f"round {n}: a round with no fate says more than its outcome: {text!r}")
        delta = (site.rounds[n].get("crown_retest") or {}).get("delta")
        want_gain = o["winnerUid"] is not None and isinstance(delta, (int, float))
        if want_gain and points(delta) not in text:
            errs.append(f"round {n}: the retest gain {points(delta)!r} is not in {text!r}")
        if not want_gain and "points" in text:
            errs.append(f"round {n}: a gain where the crown has no retest: {text!r}")
        marks = cell.find(lambda x: cls(x, "ui-state"))
        want = o["state"] if o["state"] in ("watch", "alarm") else None
        got = [m.attrs.get("data-state") for m in marks]
        if got != ([want] if want else []):
            errs.append(f"round {n}: state marks {got}, the outcome's state is {o['state']!r}")
    assert not errs, "\n".join(errs[:20])


def test_no_outcome_wraps_at_1440_px(site: Site) -> None:
    html = site.pages["rounds"].root.first(lambda n: n.tag == "html")
    assert int(html.attrs["data-innerw"]) == 1440
    assert int(html.attrs["data-outcomes"]) == len(site.rounds), "not every outcome was measured"
    assert html.attrs["data-wrapped"] == "0", f"{html.attrs['data-wrapped']} outcomes wrap onto a second line at 1440 px"
    assert int(html.attrs["data-scrollw"]) <= 1440, "the Rounds table is wider than the page"


def test_five_real_rounds_are_worded_from_readings(site: Site) -> None:
    if site.name != "dist":
        pytest.skip("the five rounds are rounds of the real build")
    rows = table_rows(site.pages["rounds"])
    outcomes = site.readings["outcomes"]
    for n, kind in NAMED.items():
        if n not in rows:
            pytest.skip(f"round {n} is no longer in the window of this build")
        o = outcomes[str(n)]
        assert o["kind"] == kind, f"round {n} is {o['kind']}, the test expects {kind}"
        text = norm(rows[n].find(lambda x: x.tag == "td")[2].text())
        assert o["short"]["crown"] in text and o["short"]["fate"] in text, (n, text)


# ---------------------------------------------------------------------------------------------------------------
# Monitor: the round block


def test_the_headline_is_the_outcome_and_the_facts_are_under_it(site: Site) -> None:
    page = site.pages["monitor"]
    head = page.root.first(lambda n: "data-headline" in n.attrs)
    assert head is not None and norm(head.text()) == site.readings["roundNews"]["headline"], head.text() if head else None
    now = page.root.first(lambda n: cls(n, "mn-now"))
    parts = ("mn-kick", "mn-headline", "mn-facts", "mn-deck", "mn-live")
    order = [next(c for c in parts if c in k.classes) for k in now.kids if isinstance(k, Node) and any(c in k.classes for c in parts)]
    facts = site.readings["outcome"]["facts"]
    want = ["mn-kick", "mn-headline"] + (["mn-facts"] if facts else []) + (["mn-deck"] if site.readings["roundNews"]["deck"] else []) + ["mn-live"]
    assert order == want, f"the block reads {order}, expected {want}"
    dl = now.first(lambda n: cls(n, "mn-facts"))
    rows = dl.find(lambda n: cls(n, "mn-fact")) if dl is not None else []
    assert len(rows) == len(facts), f"{len(rows)} rows, {len(facts)} facts"
    for row, fact in zip(rows, facts):
        assert norm(row.first(lambda n: n.tag == "dt").text()) == fact["label"]
        dd = row.first(lambda n: n.tag == "dd")
        assert bare(dd.text()) == bare(fact["text"]), (dd.text(), fact["text"])
        if isinstance(fact.get("round"), int):
            link = dd.first(lambda n: n.tag == "a")
            assert link is not None and f"round={fact['round']}" in link.attrs.get("href", ""), f"{fact['label']}: no link to round {fact['round']}"


# ---------------------------------------------------------------------------------------------------------------
# Monitor: what changed


def pr_url(core: dict, event: dict) -> str | None:
    m = re.fullmatch(r"pr:(\d+)", event.get("id", ""))
    if not m:
        return None
    for marker in core.get("markers") or []:
        for pr in marker.get("prs") or []:
            if pr.get("number") == int(m.group(1)) and re.match(r"https?://", pr.get("url") or ""):
                return pr["url"]
    return None


def change_rows(page: Page) -> list[Node]:
    log = page.root.first(lambda n: n.tag == "ol" and cls(n, "mn-log"))
    return log.find(lambda n: n.tag == "li" and cls(n, "ui-li")) if log is not None else []


def test_a_change_with_a_detail_carries_it(site: Site) -> None:
    events = [e for e in site.core.get("events") or [] if e.get("detail")]
    if site.name == "dist_fixture":
        assert events, "the fixture has no change with a detail (a merged pull request): python3 tests/make_fixture.py"
    rows = change_rows(site.pages["monitor"])
    assert len(rows) == len(site.core.get("events") or []), "the change list is not shown in full"
    with_detail = [r for r in rows if cls(r, "has-detail")]
    assert len(with_detail) == len(events), f"{len(with_detail)} rows carry a detail, {len(events)} changes have one"
    for e in events:
        li = next((r for r in rows if norm(e["text"]) in norm(r.text())), None)
        assert li is not None, f"no row for {e['text']!r}"
        assert li.attrs.get("title") == e["detail"], f"the row's title is {li.attrs.get('title')!r}"
        line = li.first(lambda n: cls(n, "mn-evt-detail"))
        assert line is not None and norm(line.text()) == norm(e["detail"])
        link = li.first(lambda n: n.tag == "a" and cls(n, "mn-evt"))
        url = pr_url(site.core, e)
        if url:
            assert link is not None and link.attrs.get("href") == url, f"{e['id']}: the change does not link to its pull request"
            assert link.attrs.get("target") == "_blank" and "noopener" in link.attrs.get("rel", "")


def test_the_detail_shows_to_keyboard_and_touch_readers(site: Site) -> None:
    rows = [r for r in change_rows(site.pages["monitor"]) if cls(r, "has-detail")]
    if not rows:
        pytest.skip("no change of this build has a detail")
    for li in rows:
        rec = json.loads(li.attrs["data-reveal"])
        assert rec["before"] == "none", rec
        assert rec["focused"] == "block", f"the detail does not show while the row has focus: {rec}"
        assert rec["blurred"] == "none", rec
        assert rec["tapped"] == "block" and rec["open"] is True, f"the detail does not show when the row is tapped: {rec}"
        assert rec["tappedAgain"] == "none", rec
        assert (rec["tabindex"] == "0") == (not rec["hasLink"]), f"a row with no link must be reachable by keyboard, one with a link is reached through it: {rec}"


# ---------------------------------------------------------------------------------------------------------------
# the board's markers


def probes(page: Page, kind: str) -> dict[tuple[str, int], Node]:
    box = page.root.first(lambda n: n.attrs.get("id") == "probe-log")
    assert box is not None, "the probe wrote no log"
    return {(n.attrs["data-kind"], int(n.attrs["data-round"])): n for n in box.iter("div") if cls(n, kind)}


def pr_names(pr: dict) -> tuple[str, str]:
    """(label, full title when it is not the label): the judges' plain label, else the title."""
    title = (pr.get("title") or "").strip()
    label = (pr.get("label") or "").strip() or title
    return label, "" if label == title else title


def code_markers(core: dict) -> list[dict]:
    return [m for m in core.get("markers") or [] if m["kind"] == "code" and m.get("prs")]


def test_the_hover_of_a_code_marker_lists_label_and_title(site: Site) -> None:
    tips = probes(site.pages["monitor"], "probe-tip")
    marks = code_markers(site.core)
    assert marks, "the build has no code marker with pull requests"
    seen = 0
    for m in marks:
        tip = tips.get(("code", m["round"]))
        if tip is None:
            continue  # outside the board's window
        seen += 1
        items = tip.find(lambda n: cls(n, "tli"))
        assert len(items) == len(m["prs"]), f"round {m['round']}: {len(items)} pull requests listed, the marker has {len(m['prs'])}"
        for item, pr in zip(items, m["prs"]):
            label, title = pr_names(pr)
            assert norm(item.first(lambda n: cls(n, "bd-tip-label")).text()).startswith(label), f"round {m['round']}: {item.text()!r} does not start with {label!r}"
            full = item.first(lambda n: cls(n, "bd-tip-title"))
            assert (norm(full.text()) == title) if title else (full is None), f"round {m['round']}: the full title line of {label!r} is {full.text() if full else None!r}, expected {title!r}"
        assert "Source:" not in tip.text() and "Where this comes from" not in tip.text(), "the hover prints where the marker comes from"
    assert seen, "no code marker is on the board"


def test_the_pinned_detail_links_each_pull_request_and_folds_the_sources(site: Site) -> None:
    pops = probes(site.pages["monitor"], "probe-pop")
    seen = 0
    for m in site.core.get("markers") or []:
        pop = pops.get((m["kind"], m["round"]))
        if pop is None:
            continue
        seen += 1
        assert norm(pop.text()), f"{m['kind']} marker of round {m['round']}: no pinned detail"
        fold = pop.first(lambda n: n.tag == "details" and cls(n, "bd-pop-src"))
        if m.get("evidence"):
            assert fold is not None and norm(fold.first(lambda n: n.tag == "summary").text()) == "Where this comes from", f"round {m['round']}: no fold for the sources"
            assert norm(m["evidence"]) in norm(fold.text())
        assert "Source:" not in pop.text()
        links = pop.find(lambda n: n.tag == "a" and cls(n, "bd-pr"))
        want = [p for p in m.get("prs") or [] if re.match(r"https?://", p.get("url") or "")]
        assert [a.attrs["href"] for a in links] == [p["url"] for p in want], f"round {m['round']}: the pull request links are not those of the marker"
        for a, pr in zip(links, want):
            label, title = pr_names(pr)
            assert norm(a.first(lambda n: cls(n, "bd-pr-label")).text()) == label
            full = a.first(lambda n: cls(n, "bd-pr-title"))
            assert (norm(full.text()) == title) if title else (full is None)
            assert a.attrs.get("target") == "_blank" and "noopener" in a.attrs.get("rel", "")
    assert seen, "no marker is on the board"


def page_text(page: Page, footer: bool = False) -> str:
    """The text of the page and of what the probe wrote into it (hovers, pinned details), without the footer's glossary unless asked."""
    skip = ("script", "style") if footer else ("script", "style", "footer")
    return norm(" ".join(k.text() for k in page.body.kids if isinstance(k, Node) and k.tag not in skip))


def test_no_text_says_undone_paid_or_noise(site: Site) -> None:
    errs = []
    for key in ("rounds", "monitor", "pinned", "hover"):
        text = page_text(site.pages[key])
        for m in BANNED.finditer(text):
            errs.append(f"{key}: {text[max(0, m.start() - 50) : m.end() + 30]!r}")
    assert not errs, "\n".join(errs[:10])


def test_the_glossary_has_no_banned_word(site: Site) -> None:
    foot = site.pages["monitor"].root.first(lambda n: n.tag == "footer")
    assert foot is not None
    assert not BANNED.search(foot.text()), norm(foot.text())[:300]


def test_the_pinned_round_names_its_outcome(site: Site) -> None:
    pin = site.pages["pinned"].root.first(lambda n: cls(n, "bd-pin-t"))
    assert pin is not None, "no round is pinned"
    line = site.readings["outcomes"][str(site.latest)]["line"]
    assert f"Round {site.latest}" in norm(pin.text()) and line in norm(pin.text()), pin.text()


# ---------------------------------------------------------------------------------------------------------------
# no labels on a plot: a key in the head, the reading in the head, nothing printed on the marks

ROW_IDS = ["passRate", "bench", "crowns", "easyCheck", "drift", "weight", "keys", "trainTime", "copied", "trained", "swapped", "middle",
           "grader", "poolMix", "formDiff", "seats", "roundLength"]
BOARD_PAGES = ["monitor", "monitor400"]  # 1440 and 400 px, the six more rows shown
VALUE = re.compile(r"[+−]?\d[\d,.]*%?( points| min)?")  # what a small off-scale triangle may say: its value


def key_of(row: Node) -> list[str]:
    """The names in the key of a row's head."""
    legend = row.first(lambda n: cls(n, "ui-legend"))
    return [norm(k.text()) for k in legend.find(lambda n: cls(n, "ui-key"))] if legend is not None else []


def window_rounds(site: Site, key: str) -> list[dict]:
    """The rounds a board page shows: all of them at 1440 (#win=all), the last 30 at 400 px."""
    rounds = sorted(site.core["rounds"], key=lambda r: r["round"])
    return rounds if key == "monitor" else rounds[-30:]


def expected_key(site: Site, row_id: str, rounds: list[dict]) -> list[str] | None:
    """What a row's key must hold, from the build and the rounds in view: None for a row that has no key (one series, no threshold)."""
    meta = site.core["meta"]
    pct0 = lambda v: f"{v * 100:.0f}%"  # noqa: E731
    if row_id == "passRate":
        return ["All questions", "Same questions", "Never trained on"]
    if row_id == "crowns":
        spread = site.readings["luck"].get("noiseSd")
        return ["When crowned", "Retest, passed", "Retest, failed"] + ([f"Same-model spread ±{spread * 100:.1f} points"] if spread is not None else [])
    if row_id == "keys":
        return ["Its own test", "Its retest", f"Limit {pct0(0.03)}"]
    if row_id == "copied":
        return ["Copied pool text", f"Limit {pct0(0.05)}"]
    if row_id == "poolMix":
        names = meta.get("group_labels") or {}
        return [names.get(k) or d for k, d in (("miner", "Miner-submitted"), ("original", "Original pool"), ("screened", "Screened imports"))]
    if row_id == "swapped":
        return ["Broken", "Too easy, too hard or replaced"]
    if row_id == "seats":
        return ["Seats used", "No decision"] if any(r.get("outcome") == "no_decision" for r in rounds) else None
    return None


def test_a_row_with_several_series_or_a_threshold_has_its_key(site: Site) -> None:
    errs = []
    for key in BOARD_PAGES:
        page = site.pages[key]
        for row_id in ROW_IDS:
            row = board_row(page, row_id)
            if row is None:
                continue
            want, got = expected_key(site, row_id, window_rounds(site, key)), key_of(row)
            if want is not None and got != want:
                errs.append(f"{key} {row_id}: key {got}, expected {want}")
            if want is None and row_id not in ("drift", "weight", "trainTime") and got:
                errs.append(f"{key} {row_id}: a single series has a key {got}")
    assert not errs, "\n".join(errs)


def test_the_every_entry_rows_name_their_thresholds_and_their_typical_in_the_key(site: Site) -> None:
    meta = site.core["meta"]
    watch, cap = meta.get("drift_watch", 0.05), meta.get("drift_cap", 0.25)
    for key in BOARD_PAGES:
        page = site.pages[key]
        drift = key_of(board_row(page, "drift"))
        assert drift[0] == "Entry" and f"Watch line {watch:.2f}" in drift and f"Cap {cap:.2f}" in drift, (key, drift)
        for row_id, unit in (("weight", ""), ("trainTime", ", minutes")):
            row = board_row(page, row_id)
            if row is not None:
                keys = key_of(row)
                assert keys[0] == f"Entry{unit}" and keys[-1] == "Typical of the round", (key, row_id, keys)


def test_every_row_head_carries_its_reading(site: Site) -> None:
    errs = []
    for row_id, reading in site.readings["boardRows"].items():
        row = board_row(site.pages["monitor"], row_id)
        if row is None or not reading or reading.get("reading") in (None, ""):
            continue
        val = row.first(lambda n: cls(n, "bd-val"))
        if val is None or norm(val.text()) != norm(str(reading["reading"])):
            errs.append(f"{row_id}: the head reads {val.text() if val else None!r}, readings.js gives {reading['reading']!r}")
    assert not errs, "\n".join(errs)


@pytest.mark.parametrize("key", BOARD_PAGES)
def test_no_plot_labels_its_series(site: Site, key: str) -> None:
    errs = []
    for row in site.pages[key].root.find(lambda n: n.tag == "div" and cls(n, "bd-row") and "data-row" in n.attrs):
        rid = row.attrs["data-row"]
        if row.find(lambda n: n.tag == "text" and cls(n, "plot-end")):
            errs.append(f"{rid}: an end label")
        if layer(row, "labels").find(lambda n: n.tag == "path"):
            errs.append(f"{rid}: a leader line")
        for t in row.find(lambda n: n.tag == "text" and cls(n, "plot-lab")):
            if not VALUE.fullmatch(norm(t.text())):
                errs.append(f"{rid}: {norm(t.text())!r} is printed on the plot; only the value of a small off-scale triangle may be")
    assert not errs, "\n".join(errs)


@pytest.mark.parametrize("key", BOARD_PAGES)
def test_the_axes_are_sparse(site: Site, key: str) -> None:
    """Two to four labels on a row's value axis (the axis labels are the plain end-anchored texts with no halo)."""
    errs = []
    for row in site.pages[key].root.find(lambda n: n.tag == "div" and cls(n, "bd-row") and "data-row" in n.attrs):
        labels = row.find(lambda n: n.tag == "text" and n.attrs.get("class") == "svgtxt" and n.attrs.get("text-anchor") == "end" and "stroke" not in n.attrs)
        if not 2 <= len(labels) <= 4:
            errs.append(f"{row.attrs['data-row']}: {[norm(t.text()) for t in labels]}")
    assert not errs, "\n".join(errs)


@pytest.mark.parametrize("key", BOARD_PAGES)
@pytest.mark.parametrize("row_id", ROW_IDS)
def test_no_text_in_a_plot_overlaps_another(site: Site, key: str, row_id: str) -> None:
    row = board_row(site.pages[key], row_id)
    if row is None:
        pytest.skip(f"this build has no {row_id} row")
    assert "data-texts" in row.attrs, f"{row_id} was not measured"
    assert row.attrs["data-overlaps"] == "0", f"{row_id} at {key}: {row.attrs.get('data-overlap-pairs')}"


@pytest.mark.parametrize("key", BOARD_PAGES)
def test_every_plot_runs_to_the_right_edge_of_its_column(site: Site, key: str) -> None:
    """No row prints a label past its last round, so no row keeps the wide margin that used to hold one."""
    rows = [r for r in site.pages[key].root.find(lambda n: n.tag == "div" and cls(n, "bd-row") and "data-short" in n.attrs)]
    assert len(rows) >= 10, f"{key}: only {len(rows)} rows were measured"
    short = {r.attrs["data-row"]: int(r.attrs["data-short"]) for r in rows if int(r.attrs["data-short"]) > 24}
    assert not short, f"{key}: these plots stop short of their column, in px: {short}"


@pytest.mark.parametrize("key", BOARD_PAGES)
def test_no_text_in_the_lane_or_the_axis_overlaps_another(site: Site, key: str) -> None:
    for name in ("bd-lane", "bd-axis"):
        row = site.pages[key].root.first(lambda n: n.tag == "div" and cls(n, "bd-row") and cls(n, name))
        assert row is not None and "data-texts" in row.attrs, f"{name} was not measured"
        assert row.attrs["data-overlaps"] == "0", f"{name} at {key}: {row.attrs.get('data-overlap-pairs')}"


# ---------------------------------------------------------------------------------------------------------------
# no error bars on observed values


def board_row(page: Page, row_id: str) -> Node | None:
    return page.root.first(lambda n: n.tag == "div" and cls(n, "bd-row") and n.attrs.get("data-row") == row_id)


def layer(row: Node, name: str) -> Node:
    g = row.first(lambda n: n.tag == "g" and cls(n, f"l-{name}"))
    assert g is not None, f"the row has no {name} layer"
    return g


def pct(v: float) -> str:
    return f"{v * 100:.1f}%"


def test_the_pass_rate_is_plain_lines(site: Site) -> None:
    row = board_row(site.pages["monitor"], "passRate")
    assert row is not None, "the board has no pass rate row"
    assert not list(layer(row, "area").iter()), "the pass rate row draws a band"
    assert len(layer(row, "line").find(lambda n: n.tag == "path")) >= 1, "the pass rate row draws no line"
    assert "±" not in row.text()


def test_the_benchmarks_are_plain_dots(site: Site) -> None:
    row = board_row(site.pages["monitor"], "bench")
    models = [m for m in (site.core.get("benchmarks") or {}).get("models") or [] if m.get("kind") in (None, "merged")]
    first = min(r["round"] for r in site.core["rounds"])
    shown = [m for m in models if isinstance(m.get("round"), int) and first <= m["round"] <= site.latest]
    if row is None:
        pytest.skip("this build has no outside benchmarks")
    assert not list(layer(row, "line").iter()), "the benchmark row draws whiskers"
    assert len(layer(row, "dots").find(lambda n: n.tag == "circle")) == len(shown), "one dot per merged model"
    assert "±" not in row.text()


def test_the_hover_readout_gives_plain_values(site: Site) -> None:
    tip = site.pages["hover"].root.first(lambda n: cls(n, "tip") and "hidden" not in n.attrs)
    assert tip is not None, "pointing at the board shows no readout"
    got = {norm(r.first(lambda n: cls(n, "tl")).text()): norm(r.first(lambda n: cls(n, "tv")).text()) for r in tip.find(lambda n: cls(n, "tr"))}
    n = hover_round(site.core)
    same = (site.rounds[n].get("core_pass") or {}).get("value")
    assert got.get("Same questions") == pct(same), f"round {n}: {got.get('Same questions')!r}, the pass rate on the same questions is {pct(same)}"
    for label in ("All questions", "Same questions", "Never trained on", "Outside benchmarks"):
        if label in got:
            assert re.fullmatch(r"\d+\.\d%", got[label]), f"{label}: the readout shows {got[label]!r}, a plain value is expected"
    models = [m for m in (site.core.get("benchmarks") or {}).get("models") or [] if m.get("round") == n and m.get("kind") in (None, "merged")]
    if models:
        assert got.get("Outside benchmarks") == pct(models[0]["score"]), f"round {n}: {got.get('Outside benchmarks')!r}"


def test_the_ranges_are_columns_of_the_table_view(site: Site) -> None:
    holder = site.pages["monitor"].root.first(lambda n: cls(n, "bd-tv-table"))
    table = holder.first(lambda n: n.tag == "table") if holder is not None else None
    assert table is not None, "the table view did not open"
    head = [norm(th.text()) for th in table.iter("th") if th.attrs.get("scope") == "col"]
    assert "Same questions, 95% range" in head, head
    rows = {}
    for tr in table.iter("tr"):
        cells = [norm(td.text()) for td in tr.iter("td")]
        if cells and cells[0].isdigit():
            rows[int(cells[0])] = cells
    assert rows, "the table view has no rows"
    errs = []
    at = head.index("Same questions, 95% range")
    for n, cells in rows.items():
        rate = site.rounds[n].get("core_pass") or {}
        want = f"{pct(rate['lo'])} to {pct(rate['hi'])}" if isinstance(rate.get("lo"), float) and isinstance(rate.get("hi"), float) else ""
        if cells[at] != want:
            errs.append(f"round {n}: {cells[at]!r}, expected {want!r}")
    errs = errs[:5]
    if "Benchmark error, points" in head:
        at = head.index("Benchmark error, points")
        for m in (site.core.get("benchmarks") or {}).get("models") or []:
            if m.get("kind") in (None, "merged") and m.get("round") in rows and f"{m['se'] * 100:.1f}" != rows[m["round"]][at]:
                errs.append(f"round {m['round']}: benchmark error {rows[m['round']][at]!r}, expected {m['se'] * 100:.1f}")
    elif (site.core.get("benchmarks") or {}).get("models"):
        errs.append("the table view has no benchmark error column")
    assert not errs, "\n".join(errs)


def test_the_luck_band_stays_and_is_a_spread(site: Site) -> None:
    spread = site.readings["luck"].get("noiseSd")
    if spread is None:
        pytest.skip("no round pair gives a same-model spread in this build")
    row = board_row(site.pages["monitor"], "crowns")
    assert row is not None
    assert layer(row, "band").find(lambda n: n.tag == "rect"), "the grey band of the crown gains is gone"
    assert f"Same-model spread ±{spread * 100:.1f} points" in key_of(row), key_of(row)


def test_the_rounds_page_and_the_round_block_carry_no_range(site: Site) -> None:
    assert "±" not in site.pages["rounds"].body.text()
    block = site.pages["monitor"].root.first(lambda n: n.attrs.get("id") == "round")
    assert block is not None and "±" not in block.text()


# ---------------------------------------------------------------------------------------------------------------
# a phone


@pytest.mark.parametrize("key", ["rounds400", "monitor400"])
def test_no_sideways_scroll_at_400_px(site: Site, key: str) -> None:
    html = site.pages[key].root.first(lambda n: n.tag == "html")
    inner, scroll = int(html.attrs["data-innerw"]), int(html.attrs["data-scrollw"])
    assert inner == 400, f"the page was measured at {inner} px"
    assert scroll <= inner, f"{key}: the page is {scroll} px wide in a window of {inner}"
