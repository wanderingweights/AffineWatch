"""The Test and pool page in a real (headless) browser: where the model disagrees with the key, the broken share, what the
judges found among the passes that differ from the key in form, and what the pool covers.

Serves site/ (the source the build copies verbatim into a build) over the data of dist/ and of dist_fixture/ (python3
tests/make_fixture.py), so the page under test is the working tree's. Every expected number comes from readings.js itself
(tools/readings_dump.mjs, as tests/test_readings.py runs it) or from core.json, never from numbers written here:

  * open for everyone: the lead, "Broken questions, by source" with the classifier's screen beside it, and "Where the model
    disagrees with the key"; every other block behind a fold-out (foldset.js), closed for a fresh viewer, its body not drawn,
    its line the block's key reading recomputed here; a click opens and draws one and stores the choice
    (aw-fold-test-<id>, aw-fold-quality), nothing else does; an address #<id> opens its fold-out, scrolls to it and stores
    nothing;
  * "Where the model disagrees with the key": one group per list of keyChecks that has rows, in the order of KEY_LISTS, each
    titled as KEY_LISTS says and counting its questions in use as keyChecks does; 10 rows, then "Show all N"; the rows in
    keyChecks' order, so "Not checked yet" starts with its least-reached question; the blind spots of the model behind a
    fold-out; no state mark in the unchecked and blind-spot groups, one "Open problem" mark in the title line of a list of
    faults with a question in use and none in its rows; no words of the page say "suspect" or "Many of these";
  * "Broken questions, by source": its percentage and range are brokenReading's and the lead's; measured by the judges
    (how many checked) when the rolling audit gives the reading;
  * "Grader check": the judges' sentence from form_overall, and the passes they did not accept, with a state mark exactly on
    the wrong answers both judges agree on; no mechanical flag called a wrong answer;
  * "What the pool covers": one row per topic, largest pool share first, the largest in the reading;
  * "Question quality over time": its line recomputed here (the broken share and range, the change over a week of the rolling
    audit, the wrong keys in use); each panel's key above its chart and its newest values in its head, no end label or
    leader line on a plot; the measured broken share's last point is brokenReading's; the wrong-key panel's numbers are the
    counts of the line and of "Where the model disagrees with the key"; the guard's removals with their sentence (and no
    panel without them); judge stability as one quiet line until the first re-check, a chart after; a ruling a re-check
    changed carries a quiet tag;
  * no two words of a chart overlap, at 1440 and at 400 px, every fold open;
  * the page with core.judge removed draws with no judge part and no error;
  * at 400 px the page does not scroll sideways (every fold open).
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from datetime import date
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
from urllib.parse import quote

import pytest

from tests.test_pages_dom import SHELL, Node, Page, Served, built, dump, load_core, parse

ROOT = Path(__file__).resolve().parent.parent
SITE = ROOT / "site"
DUMP = ROOT / "tools" / "readings_dump.mjs"
BUILDS = ("dist", "dist_fixture")
SHOWN = 10  # rows of a list before "Show all"
FAULTS = ("wrong", "unclear")
NEUTRAL = ("pending", "blind")
BANNED = re.compile(r"suspect|Many of these", re.I)
MECHANICAL = re.compile(r"certainly wrong|false pass", re.I)
QUOTED = {"tp-raw", "tp-quote", "mono"}  # keys, answers, the judges' reasons, ids: data, not the page's words

pytestmark = [
    pytest.mark.skipif(not SHELL.exists(), reason="headless shell not installed"),
    pytest.mark.skipif(shutil.which("node") is None, reason="node not installed"),
]

MEASURE = """<!doctype html><meta charset="utf-8"><body style="margin:0"><pre id="out">wait</pre>
<script>
const q = new URLSearchParams(location.search);
const w = Number(q.get("w") || 400);
const f = document.createElement("iframe");
f.style.cssText = `width:${w}px;height:3000px;border:0`;
f.src = q.get("u");
document.body.append(f);
setTimeout(() => {
  for (const x of f.contentDocument.querySelectorAll("details")) { x.open = true; x.dispatchEvent(new Event("toggle")); }
}, 4000);
setTimeout(() => {
  const d = f.contentDocument;
  const wide = [];
  for (const e of d.querySelectorAll("body *")) {
    const r = e.getBoundingClientRect();
    if (!(r.width > 0 && r.right > w + 1)) continue;
    let p = e.parentElement, inside = false;
    while (p && p !== d.body) { const o = getComputedStyle(p).overflowX; if (o === "auto" || o === "scroll" || o === "hidden") { inside = true; break; } p = p.parentElement; }
    if (!inside) wide.push(e.tagName.toLowerCase() + "." + String(e.getAttribute("class") || "").split(" ")[0]);
  }
  document.getElementById("out").textContent = `SCROLLW ${d.documentElement.scrollWidth}\\nOVER ${[...new Set(wide)].join(" ") || "none"}`;
}, 7000);
</script>"""


FOLD_KEY = "aw-fold-quality"
TEST_FOLDS = ["quality", "reasons", "grader", "difficulty", "pool", "topics", "supply"]  # the page's fold-outs, in order
ALL_FOLDS = [*TEST_FOLDS, "blind"]  # and the blind spots', inside the key checks


def fold_key(fid: str) -> str:
    """the stored choice of a fold-out"""
    return FOLD_KEY if fid == "quality" else f"aw-fold-test-{fid}"


ALL_OPEN = {fold_key(f): "open" for f in ALL_FOLDS}  # a returning reader who opened every fold-out

TOPICS_KEY = "aw-topics-all"

# sets the stored choices of `set` ("key:value,key:value"; the fold open by default), then loads the page
OPEN = f"""<!doctype html><meta charset="utf-8"><script>
const q = new URLSearchParams(location.search);
try {{ for (const pair of (q.get("set") || "{FOLD_KEY}:open").split(",")) {{ const i = pair.indexOf(":"); localStorage.setItem(pair.slice(0, i), pair.slice(i + 1)); }} }} catch (e) {{}}
location.replace(q.get("u"));
</script>"""

# loads the page in a frame, opens the disclosures of `open` (a selector), and after the cards have loaded copies the page's
# section into #snap, so a dump shows what only appears after a click
SNAP = """<!doctype html><meta charset="utf-8"><body style="margin:0"><div id="snap"></div><script>
const q = new URLSearchParams(location.search);
const f = document.createElement("iframe");
f.style.cssText = "width:1440px;height:2000px;border:0";
document.body.append(f);
f.src = q.get("u");
setTimeout(() => { for (const d of f.contentDocument.querySelectorAll(q.get("open") || "details")) { d.open = true; d.dispatchEvent(new Event("toggle")); } }, 4500);
setTimeout(() => { document.getElementById("snap").innerHTML = f.contentDocument.getElementById("testpool").outerHTML; }, 8000);
</script>"""

# the topic switch: the short list on a first visit, "All topics" clicked (stored), and the choice kept after a reload
TOPIC_CLICK = f"""<!doctype html><meta charset="utf-8"><body style="margin:0"><pre id="out">wait</pre><script>
const u = new URLSearchParams(location.search).get("u");
const KEY = "{TOPICS_KEY}";
const out = {{}};
try {{ localStorage.removeItem(KEY); localStorage.setItem("aw-fold-test-topics", "open"); }} catch (e) {{}}
const f = document.createElement("iframe");
f.style.cssText = "width:1440px;height:2000px;border:0";
document.body.append(f);
const fig = () => [...f.contentDocument.querySelectorAll("figure")].find((x) => (x.querySelector(".ui-fig-name") || {{}}).textContent === "What the pool covers");
const rows = () => (fig() ? fig().querySelectorAll("text.tp-name").length : -1);
const later = (ms, fn) => new Promise((ok) => setTimeout(() => {{ fn(); ok(); }}, ms));
(async () => {{
  f.src = u;
  await later(4500, () => {{ out.rowsFirst = rows(); out.storedFirst = localStorage.getItem(KEY); fig().querySelector('.tp-topic-switch button[data-value="all"]').click(); }});
  await later(800, () => {{ out.stored = localStorage.getItem(KEY); out.rowsAfter = rows(); f.src = u + "&again=1"; }});
  await later(4500, () => {{ out.rowsReload = rows(); out.pressed = (fig().querySelector('.tp-topic-switch button[aria-pressed="true"]') || {{}}).dataset.value; }});
  document.getElementById("out").textContent = JSON.stringify(out);
}})();
</script>"""

REMEMBER = f"""<!doctype html><meta charset="utf-8"><body style="margin:0"><pre id="out">wait</pre>
<script>
const u = new URLSearchParams(location.search).get("u");
const out = {{}};
const KEY = "{FOLD_KEY}";
try {{ localStorage.removeItem(KEY); }} catch (e) {{}}
const f = document.createElement("iframe");
f.style.cssText = "width:1440px;height:2000px;border:0";
document.body.append(f);
const fold = () => f.contentDocument && f.contentDocument.querySelector("details.tp-qfold");
const later = (ms, fn) => new Promise((ok) => setTimeout(() => {{ fn(); ok(); }}, ms));
(async () => {{
  f.src = u;
  await later(4500, () => {{ out.closed = !!fold() && !fold().open; out.storedFirst = localStorage.getItem(KEY); }});
  await later(10, () => fold().querySelector("summary").click());
  await later(800, () => {{ out.openAfterClick = fold().open; out.storedAfterClick = localStorage.getItem(KEY); out.drawn = fold().querySelectorAll("svg.tp-qplot").length; }});
  await later(10, () => {{ fold().open = false; }});
  await later(800, () => {{ out.storedAfterCode = localStorage.getItem(KEY); f.src = u + "&again=1"; }});
  await later(4500, () => {{ out.openAfterReload = !!fold() && fold().open; out.drawnAfterReload = fold() ? fold().querySelectorAll("svg.tp-qplot").length : 0; }});
  document.getElementById("out").textContent = JSON.stringify(out);
}})();
</script>"""


# a fresh viewer: every fold-out read, then each opened by a click, then the quality fold-out closed by code, then a reload
FOLD_CLICKS = """<!doctype html><meta charset="utf-8"><body style="margin:0"><pre id="out">wait</pre><script>
const u = new URLSearchParams(location.search).get("u");
const out = {};
const sleep = (ms) => new Promise((ok) => setTimeout(ok, ms));
const stored = () => Object.keys(localStorage).filter((k) => k.startsWith("aw-fold-")).sort().map((k) => `${k}=${localStorage.getItem(k)}`);
for (const k of Object.keys(localStorage)) if (k.startsWith("aw-fold-")) localStorage.removeItem(k);
const f = document.createElement("iframe");
f.style.cssText = "width:1440px;height:2000px;border:0";
document.body.append(f);
const folds = () => [...f.contentDocument.querySelectorAll("details.fs-fold")].map((d) => ({
  id: d.id, open: d.open, name: (d.querySelector(".rv-fo-name")?.textContent || "").trim(),
  summary: (d.querySelector(".rv-fo-read")?.textContent || "").trim(),
  mark: d.querySelector(".rv-fo-mark .ui-state")?.dataset.state ?? null,
  drawn: d.querySelector(":scope > .rv-fo-body > .fs-body")?.childElementCount ?? 0,
  svgs: d.querySelectorAll(".fs-body svg").length,
  errors: d.querySelectorAll(".sec-error").length,
}));
(async () => {
  f.src = u;
  await sleep(4500);
  out.fresh = folds();
  out.storedFresh = stored();
  for (const d of f.contentDocument.querySelectorAll("details.fs-fold")) {
    d.querySelector(":scope > summary").click();
    await sleep(150);
  }
  await sleep(1500);
  out.clicked = folds();
  out.storedClicked = stored();
  // the page drawn again (as on a change of theme): the open ones stay open and are drawn again
  f.contentDocument.querySelector("#testpool .tp").setAttribute("data-before", "1");
  f.contentWindow.dispatchEvent(new Event("aw:theme"));
  await sleep(2000);
  out.redrawn = !f.contentDocument.querySelector("#testpool .tp[data-before]");
  out.afterRedraw = folds();
  const q = f.contentDocument.querySelector("details.fs-fold#quality");
  if (q) q.open = false;
  await sleep(400);
  out.storedAfterCode = stored();
  f.src = u + "&again=1";
  await sleep(4500);
  out.reloaded = folds();
  document.getElementById("out").textContent = JSON.stringify(out);
})();
</script>"""

# each address #<id> (`ids`) loaded fresh: which fold-outs are open and drawn, where the target is, what was stored
FOLD_LINKS = """<!doctype html><meta charset="utf-8"><body style="margin:0"><pre id="out">wait</pre><script>
const q = new URLSearchParams(location.search);
const u = q.get("u");
const ids = q.get("ids").split(",");
const out = [];
const sleep = (ms) => new Promise((ok) => setTimeout(ok, ms));
const f = document.createElement("iframe");
f.style.cssText = "width:1440px;height:900px;border:0";
document.body.append(f);
(async () => {
  for (const id of ids) {
    for (const k of Object.keys(localStorage)) if (k.startsWith("aw-fold-")) localStorage.removeItem(k);
    f.src = "about:blank";
    await sleep(100);
    f.src = u + "#" + id;
    await sleep(5000);
    const d = f.contentDocument;
    const w = f.contentWindow;
    const t = d.getElementById(id);
    out.push({
      id,
      open: [...d.querySelectorAll("details.fs-fold[open]")].map((x) => x.id),
      drawn: t ? t.querySelector(":scope > .rv-fo-body > .fs-body")?.childElementCount ?? 0 : 0,
      top: t ? Math.round(t.getBoundingClientRect().top) : null,
      maxed: Math.ceil(w.scrollY + w.innerHeight) >= d.documentElement.scrollHeight - 2,
      stored: Object.keys(localStorage).filter((k) => k.startsWith("aw-fold-")),
    });
  }
  document.getElementById("out").textContent = JSON.stringify(out);
})();
</script>"""

# every fold-out open (stored), the page at width `w`: for each chart, the words drawn in it whose boxes overlap, and what
# the plots of the quality fold-out hold
OVERLAP = """<!doctype html><meta charset="utf-8"><body style="margin:0"><pre id="out">wait</pre><script>
const q = new URLSearchParams(location.search);
const w = Number(q.get("w") || 1440);
for (const id of ["quality", "reasons", "grader", "difficulty", "pool", "topics", "supply", "blind"]) {
  localStorage.setItem(id === "quality" ? "aw-fold-quality" : `aw-fold-test-${id}`, "open");
}
const f = document.createElement("iframe");
f.style.cssText = `width:${w}px;height:3000px;border:0`;
f.src = q.get("u");
document.body.append(f);
setTimeout(() => {
  const d = f.contentDocument;
  const charts = [...d.querySelectorAll("#testpool svg")].filter((s) => !s.closest(".ui-key") && s.getBoundingClientRect().width > 60);
  const out = { charts: charts.length, overlaps: [], ends: d.querySelectorAll("#testpool text.plot-end").length, leaders: 0, plotWords: [] };
  for (const s of charts) {
    const texts = [...s.querySelectorAll("text")].map((t) => ({ t: t.textContent.trim(), r: t.getBoundingClientRect() })).filter((x) => x.t && x.r.width > 0 && x.r.height > 0);
    for (let i = 0; i < texts.length; i++) for (let j = i + 1; j < texts.length; j++) {
      const a = texts[i].r, b = texts[j].r;
      const ox = Math.min(a.right, b.right) - Math.max(a.left, b.left);
      const oy = Math.min(a.bottom, b.bottom) - Math.max(a.top, b.top);
      if (ox > 0.5 && oy > 0.5) out.overlaps.push(`${s.getAttribute("aria-label") || s.getAttribute("class")}: ${texts[i].t} / ${texts[j].t}`);
    }
  }
  for (const s of d.querySelectorAll("#testpool svg.tp-qplot")) {
    out.leaders += s.querySelectorAll("g.l-labels path").length;
    for (const t of s.querySelectorAll("text")) out.plotWords.push(t.textContent.trim());
  }
  out.keys = [...d.querySelectorAll("#testpool .tp-qp")].map((p) => ({ panel: p.dataset.panel, chart: !!p.querySelector("svg.tp-qplot"), key: [...p.querySelectorAll(".tp-chartkey .ui-key")].map((k) => k.textContent.trim()) }));
  document.getElementById("out").textContent = JSON.stringify(out);
}, 9000);
</script>"""


# ---------------------------------------------------------------------------------------------------------------
# helpers


def overlay(build: Path, out: Path, core: dict | None = None, cards: dict[str, dict] | None = None) -> Path:
    """A site to serve: the files of site/ linked, data/ linking the build's data (core.json replaced when given; question
    cards added when given, under data/q beside the build's)."""
    out.mkdir(parents=True)
    for src in SITE.iterdir():
        if src.name != "data":
            (out / src.name).symlink_to(src)
    data = out / "data"
    data.mkdir()
    for src in (build / "data").iterdir():
        if (core is not None and src.name == "core.json") or (cards and src.name == "q"):
            continue
        (data / src.name).symlink_to(src)
    if core is not None:
        (data / "core.json").write_text(json.dumps(core), "utf-8")
    if cards:
        (data / "q").mkdir()
        for src in (build / "data" / "q").iterdir():
            (data / "q" / src.name).symlink_to(src)
        for qid, card in cards.items():
            prefix, _, rest = qid.partition(":")
            folder = data / "q" / prefix
            folder.mkdir(exist_ok=True)
            (folder / f"{rest}.json").write_text(json.dumps(card), "utf-8")
    (out / "_tp_measure.html").write_text(MEASURE, "utf-8")
    (out / "_tp_open.html").write_text(OPEN, "utf-8")
    (out / "_tp_remember.html").write_text(REMEMBER, "utf-8")
    (out / "_tp_snap.html").write_text(SNAP, "utf-8")
    (out / "_tp_topics.html").write_text(TOPIC_CLICK, "utf-8")
    (out / "_tp_folds.html").write_text(FOLD_CLICKS, "utf-8")
    (out / "_tp_links.html").write_text(FOLD_LINKS, "utf-8")
    (out / "_tp_overlap.html").write_text(OVERLAP, "utf-8")
    return out


def harness_url(s: Served, page: str, **params: str) -> str:
    """the address of one of the harness pages beside index.html, with the test page as its `u`"""
    target = quote("/index.html?page=test&nopoll=1&theme=light", safe="")
    extra = "".join(f"&{k}={quote(v, safe='')}" for k, v in params.items())
    return s.url().replace("/index.html", f"/{page}?u={target}{extra}")


def readings(core_path: Path) -> dict:
    out = subprocess.run(["node", str(DUMP), str(core_path)], capture_output=True, text=True, check=True, cwd=ROOT,
                         timeout=180)
    return json.loads(out.stdout)


def to_fixed(x: float, digits: int) -> str:
    """Number.prototype.toFixed: the exact binary value, a tie rounded up."""
    return str(Decimal(x).quantize(Decimal(1).scaleb(-digits), rounding=ROUND_HALF_UP))


def pct(frac: float, digits: int = 1) -> str:
    """util.js fmtPct"""
    return to_fixed(frac * 100, digits).replace("-", "−") + "%"


def count(n: int) -> str:
    return f"{n:,}"


def has_class(cls: str):
    return lambda n: cls in n.classes


def block(page: Page, title: str) -> Node | None:
    return page.root.first(lambda n: n.tag == "section" and "ui-block" in n.classes
                           and (h := n.first(lambda k: k.tag == "h2")) is not None and h.text() == title)


def figure(page: Page, name: str) -> Node | None:
    return page.root.first(lambda n: n.tag == "figure" and (h := n.first(has_class("ui-fig-name"))) is not None
                           and h.text() == name)


def body_rows(node: Node) -> list[Node]:
    return [tr for tb in node.iter("tbody") for tr in tb.kids if isinstance(tr, Node) and tr.tag == "tr"
            and "ui-grp" not in tr.classes]


def words(node: Node) -> str:
    """The page's own words under a node: its text without keys, answers, ids and the judges' quoted reasons."""
    out = []
    for k in node.kids:
        if isinstance(k, str):
            out.append(k)
        elif k.tag not in ("script", "style") and not (k.classes & QUOTED):
            out.append(words(k))
    return " ".join(" ".join(out).split())


def first_cell_qid(tr: Node) -> str:
    a = tr.first(lambda n: n.tag == "a" and "tp-qlink" in n.classes)
    return a.text() if a is not None else ""


def section(page: Page) -> Node:
    """the page's own section (the footer's notes and glossary come from the pipeline)"""
    sec = page.root.first(lambda n: n.attrs.get("id") == "testpool")
    assert sec is not None, "no section #testpool"
    return sec


def says(text: str, share: str) -> bool:
    """text names this percentage, not one that merely ends in it ("1%" is not in "21%")"""
    return re.search(rf"(?<![\d.]){re.escape(share)}", text) is not None


def load(name: str, tmp_path_factory, core_edit=None, opened: bool = False, store: dict[str, str] | None = None,
         cards: dict[str, dict] | None = None, snap: str | None = None) -> tuple[dict, dict, Page]:
    """the test page of a build (core.json edited by core_edit when given); opened: with "Question quality over time" open,
    as a reader who opened it before finds it; store: stored choices set before the page loads; cards: question cards added;
    snap: a selector of disclosures to open, the page then read from the snapshot of its section"""
    build = built(name)
    core = load_core(build)
    if core_edit is not None:
        core = core_edit(core)
    root = tmp_path_factory.mktemp(name)
    site = overlay(build, root / "site", core if core_edit is not None else None, cards)
    data = readings(site / "data" / "core.json")
    with Served(site) as s:
        if snap:
            url = harness_url(s, "_tp_snap.html", open=snap)
        elif opened or store:
            url = harness_url(s, "_tp_open.html", set=",".join(f"{k}:{v}" for k, v in (store or {FOLD_KEY: "open"}).items()))
        else:
            url = s.url("?page=test&nopoll=1&theme=light")
        page = dump(url, width=1460 if snap else 1440, height=3000, budget_ms=16000)
    return core, data, page


@pytest.fixture(scope="module", params=BUILDS)
def loaded(request, tmp_path_factory):
    core, data, page = load(request.param, tmp_path_factory)
    return request.param, core, data, page


@pytest.fixture(scope="module", params=BUILDS)
def all_open(request, tmp_path_factory):
    """the page as a reader who opened every fold-out finds it"""
    core, data, page = load(request.param, tmp_path_factory, store=ALL_OPEN)
    return request.param, core, data, page


# ---------------------------------------------------------------------------------------------------------------
# the tests


def test_the_page_draws(loaded) -> None:
    name, _, data, page = loaded
    assert page.page == "test", f"{name}: landed on {page.page!r}"
    assert not page.errors(), f"{name}: {page.errors()}"
    assert not data["errors"], f"{name}: readings caught {data['errors']}"


def test_key_groups_follow_keychecks(loaded) -> None:
    name, _, data, page = loaded
    kc, titles = data["keyChecks"], data["KEY_LISTS"]
    blk = block(page, "Where the model disagrees with the key")
    if not kc["rows"]:
        assert blk is None, f"{name}: a key-check block with no row"
        return
    assert blk is not None, f"{name}: no block 'Where the model disagrees with the key'"
    groups = blk.find(has_class("tp-kg"))
    want = [lid for lid in titles if kc[lid] and lid != "blind"]
    assert [g.attrs.get("data-list") for g in groups] == want, f"{name}: groups {[g.attrs.get('data-list') for g in groups]}"
    blind = blk.first(lambda n: n.tag == "details" and n.attrs.get("id") == "blind")
    assert (blind is not None) == bool(kc["blind"]), f"{name}: the blind spots' fold-out"
    if not kc["rulings"]:
        assert want == ["pending"] and blind is None, f"{name}: with no ruling only 'Not checked yet' has rows"
    for g in groups:
        lid = g.attrs["data-list"]
        head = g.first(has_class("tp-khead"))
        assert head.first(lambda n: n.tag == "h3").text() == titles[lid], f"{name}: {lid} titled {head.text()!r}"
        tally = head.first(has_class("tp-kcount")).text()
        assert tally.startswith(f"{count(kc['counts'][lid])} in use"), f"{name}: {lid} counts {tally!r}"
        rows = body_rows(g)
        listed = kc[lid]
        assert [first_cell_qid(tr) for tr in rows] == [r["qid"] for r in listed[:SHOWN]], f"{name}: {lid} rows"
        more = g.first(has_class("ui-more"))
        if len(listed) > SHOWN:
            assert more is not None and more.text() == f"Show all {count(len(listed))}", f"{name}: {lid} 'Show all'"
        else:
            assert more is None, f"{name}: {lid} has 'Show all' for {len(listed)} rows"


def test_least_reached_first(loaded) -> None:
    name, _, data, page = loaded
    pending = data["keyChecks"]["pending"]
    if not pending or not data["keyChecks"]["known"]:
        pytest.skip(f"{name}: no unchecked question with key reach")
    rank = lambda r: (not r["inUse"], not r["reach"]["known"], bool(r["reach"]["reached"]),  # noqa: E731
                      r["reach"]["share"] if r["reach"]["share"] is not None else 2.0)
    least = min(rank(r) for r in pending)
    group = page.root.first(lambda n: n.attrs.get("data-list") == "pending")
    first = first_cell_qid(body_rows(group)[0])
    assert rank(next(r for r in pending if r["qid"] == first)) == least, f"{name}: the first unchecked row is {first}"


def test_state_marks_and_folds(loaded) -> None:
    name, _, data, page = loaded
    kc = data["keyChecks"]
    for g in page.root.find(has_class("tp-kg")):
        lid = g.attrs["data-list"]
        head = g.first(has_class("tp-khead"))
        in_rows = [m for tr in body_rows(g) for m in tr.find(has_class("ui-state"))]
        assert not in_rows, f"{name}: a state mark in a row of {lid}"
        marks = head.find(has_class("ui-state"))
        if lid in NEUTRAL:
            assert not g.find(has_class("ui-state")), f"{name}: a state mark in {lid}"
        elif lid in FAULTS:
            assert len(marks) == (1 if kc["counts"][lid] > 0 else 0), f"{name}: {len(marks)} marks on {lid}"
            assert all(m.attrs.get("data-state") == "open" for m in marks), f"{name}: {lid} mark is not 'Open problem'"
        else:
            assert not marks, f"{name}: a state mark on {lid}"
        assert g.tag != "details", f"{name}: {lid} is folded"
    blind = page.root.first(lambda n: n.tag == "details" and n.attrs.get("id") == "blind")
    if kc["blind"]:
        assert blind is not None and "open" not in blind.attrs and "fs-fold" in blind.classes, f"{name}: the blind spots are not a closed fold-out"
        line = blind.first(lambda n: n.tag == "summary")
        assert line.first(has_class("rv-fo-name")).text() == data["KEY_LISTS"]["blind"], f"{name}: blind fold-out's name"
        assert line.first(has_class("rv-fo-read")).text().startswith(f"{count(kc['counts']['blind'])} in use"), f"{name}: its line"
        assert not blind.find(has_class("ui-state")), f"{name}: a state mark on the blind spots"


def test_blind_spots_open(all_open) -> None:
    name, _, data, page = all_open
    if not data["keyChecks"]["blind"]:
        pytest.skip(f"{name}: no blind spot")
    blind = page.root.first(lambda n: n.tag == "details" and n.attrs.get("id") == "blind")
    assert blind is not None and "open" in blind.attrs, f"{name}: the stored choice did not open the blind spots"
    rows = body_rows(blind)
    assert [first_cell_qid(tr) for tr in rows] == [r["qid"] for r in data["keyChecks"]["blind"][:SHOWN]], f"{name}: blind rows"
    assert "Progress" in blind.text() and any("page=progress" in a.attrs.get("href", "") for a in blind.iter("a"))
    assert not blind.find(has_class("ui-state")), f"{name}: a state mark among the blind spots"


def test_no_banned_words(all_open) -> None:
    name, _, _, page = all_open
    text = words(section(page))
    assert not BANNED.search(text), f"{name}: {BANNED.search(text).group(0)!r} on the page"
    grader = block(page, "Grader check")
    if grader is not None:
        assert not MECHANICAL.search(words(grader)), f"{name}: a mechanical flag called wrong: {words(grader)[:300]}"


def test_broken_share_is_brokenreading(loaded) -> None:
    name, core, data, page = loaded
    br = data["brokenReading"]
    fig = figure(page, "Broken questions, by source")
    assert fig is not None, f"{name}: no broken-questions figure"
    if br is None:
        return
    reading = fig.first(has_class("ui-fig-reading")).text()
    ctx = fig.first(has_class("ui-fig-ctx")).text()
    assert reading == pct(br["value"], 0), f"{name}: reading {reading!r} for {br['value']}"
    if br["lo"] is not None and br["hi"] is not None:
        assert f"({pct(br['lo'], 0)} to {pct(br['hi'], 0)})" in ctx, f"{name}: range not in {ctx!r}"
    lead = data["pageLeads"]["test"]
    assert says(lead["answer"], pct(br["value"], 0)), f"{name}: the lead says {lead['answer']!r}, the figure {reading!r}"
    shown = page.root.first(lambda n: n.tag == "header" and "ui-lead" in n.classes)
    assert shown is not None and says(shown.text(), pct(br["value"], 0)), f"{name}: the page's lead differs from the figure"
    if br["source"] == "rolling":
        assert f"of {count(br['n'])} test questions checked by two judges were broken" in ctx, f"{name}: {ctx!r}"
        labels = [t.text() for t in fig.iter("text") if "tp-name" in t.classes]
        assert labels[-1] == "All checked questions" and len(labels) == len(br["byGroup"]) + 1, f"{name}: bars {labels}"
    else:
        assert "one-off audit" in ctx, f"{name}: the one-off audit is not named: {ctx!r}"


def test_grader_judges(all_open) -> None:
    name, core, _, page = all_open
    judge = core.get("judge") or {}
    grader = block(page, "Grader check")
    assert grader is not None, f"{name}: no grader block"
    ov = judge.get("form_overall") or {}
    said = grader.first(has_class("tp-judged"))
    if (ov.get("checked") or 0) > 0:
        assert said is not None, f"{name}: no sentence on the judges' sample"
        t = said.text()
        assert t.startswith("The judges checked a sample of the passes that differ from the key in form"), t
        if ov.get("wrong"):
            share = ov["wrong_share"]
            assert f"{pct(share['value'])} are wrong answers ({pct(share['lo'])} to {pct(share['hi'])})" in t, t
            if ov.get("passes_wrong_est") is not None:
                est = int(Decimal(ov["passes_wrong_est"]).quantize(Decimal(1), rounding=ROUND_HALF_UP))
                assert f"about {count(est)} of {count(ov['flagged'])} such passes" in t, t
    else:
        assert said is None, f"{name}: a judges' sentence without a sample"
    rulings = [r for r in judge.get("form_rulings") or [] if r.get("verdict") != "equivalent" and r.get("qid")]
    part = grader.first(has_class("tp-rejected"))
    if not rulings:
        assert part is None, f"{name}: 'Passes the judges did not accept' with no ruling"
        return
    assert part is not None and "Passes the judges did not accept" in part.text(), f"{name}: no table of passes not accepted"
    rows = body_rows(part)
    assert len(rows) == min(SHOWN, len(rulings)), f"{name}: {len(rows)} rows for {len(rulings)} rulings"
    for tr in rows:
        qid = first_cell_qid(tr)
        rnd = int(tr.kids[-1].text())
        r = next(x for x in rulings if x["qid"] == qid and x.get("round") == rnd)
        agreed_wrong = r["verdict"] == "wrong" and r["status"] == "agreed"
        assert bool(tr.find(has_class("ui-state"))) == agreed_wrong, f"{name}: mark on {qid} {r['verdict']} {r['status']}"


def test_topics_figure(all_open) -> None:
    name, core, _, page = all_open
    topics = (core.get("judge") or {}).get("topics") or {}
    rounds = sorted((r for r in topics.get("rounds") or [] if r.get("pool_share")), key=lambda r: r["round"])
    fig = figure(page, "What the pool covers")
    if not rounds:
        assert fig is None, f"{name}: a topics figure with no topic round"
        return
    assert fig is not None, f"{name}: no 'What the pool covers'"
    order = topics.get("order") or list(rounds[-1]["pool_share"])
    labels = topics.get("labels") or {}
    now = rounds[-1]["pool_share"]
    top = max(order, key=lambda k: (now.get(k) or 0, -order.index(k)))
    assert fig.first(has_class("ui-fig-reading")).text() == f"{labels.get(top, top)} {pct(now[top], 0)}", name
    assert fig.first(lambda n: n.tag == "details" and "tp-tv" in n.classes) is not None, f"{name}: no table view"
    # its rows, in each view: test_topics_main_and_other_by_default, test_topics_all_when_chosen


@pytest.mark.parametrize("name", BUILDS)
def test_without_judge(name: str, tmp_path_factory) -> None:
    def drop(core: dict) -> dict:
        core["judge"] = None
        return core

    core, data, page = load(name, tmp_path_factory, drop, store=ALL_OPEN)
    assert not page.errors(), f"{name}: {page.errors()}"
    text = section(page).text()
    for absent in ("What the pool covers", "Passes the judges did not accept", "rolling audit", "judges checked a sample",
                   "Model blind spot", "Judges disagree", "Wrong key: fix or remove", "Question quality over time",
                   "Classifier screen of the pool"):
        assert absent not in text, f"{name}: {absent!r} without judge data"
    assert figure(page, "Broken questions, by source") is not None, f"{name}: no broken-questions figure"
    for title in ("What is wrong with them", "Grader check"):
        assert block(page, title) is not None, f"{name}: no {title!r}"
    kc = data["keyChecks"]
    groups = [g.attrs.get("data-list") for g in page.root.find(has_class("tp-kg"))]
    assert groups == (["pending"] if kc["rows"] else []), f"{name}: groups {groups} without rulings"
    fold = block(page, "Grader check").first(lambda n: n.tag == "details")
    assert fold is None or "Checked" not in [th.text().split(" ")[0] for th in fold.iter("th")], f"{name}: judges' columns"


@pytest.mark.parametrize("name", BUILDS)
def test_phone_width(name: str, tmp_path_factory) -> None:
    build = built(name)
    site = overlay(build, tmp_path_factory.mktemp(f"{name}-phone") / "site")
    with Served(site) as s:
        target = quote("/index.html?page=test&nopoll=1&theme=light", safe="")
        url = s.url().replace("/index.html", f"/_tp_measure.html?w=400&u={target}")
        page = dump(url, width=440, height=3200, budget_ms=14000)
    out = parse(page.dom).first(lambda n: n.attrs.get("id") == "out")
    text = out.text() if out is not None else ""
    m = re.search(r"SCROLLW (\d+)", text)
    assert m, f"{name}: no measurement ({text!r})"
    assert int(m.group(1)) <= 400, f"{name}: the page is {m.group(1)} px wide at 400 px: {text}"
    assert "OVER none" in text, f"{name}: sticking out at 400 px: {text}"


# ---------------------------------------------------------------------------------------------------------------
# the fold-outs


GROUP_LABELS = {"miner": "Miner-submitted", "original": "Original pool", "screened": "Screened imports"}  # testpool.js groupLabels


def run_harness(s: Served, page_name: str, budget_ms: int = 30000, width: int = 1460, **params: str):
    page = dump(harness_url(s, page_name, **params), width=width, height=2100, budget_ms=budget_ms)
    out = parse(page.dom).first(lambda n: n.attrs.get("id") == "out")
    text = out.text() if out is not None else ""
    return (json.loads(text) if text[:1] in "[{" else None), page


def lower_first(t: str) -> str:
    return t[:1].lower() + t[1:]


def fold_lines(core: dict, data: dict) -> dict[str, object]:
    """Each fold-out the data gives, with its closed line recomputed here: a string to match exactly, or a pattern."""
    out: dict[str, object] = {}
    judge = core.get("judge") or {}
    if judge:
        out["quality"] = quality_line(data)
    # what is wrong with them: the largest record of reasons, its two most frequent
    gen = core.get("generator") or {}
    removed = {k: n for k, n in (gen.get("withdrawn_by_reason") or {}).items() if n}
    if removed:
        top = sorted(removed.values(), reverse=True)[:2]
        out["reasons"] = re.compile(rf"{count(sum(removed.values()))} removed from the pool, most often .+ \({count(top[0])}\)"
                                    + (rf" and .+ \({count(top[1])}\)" if len(top) > 1 else ""))
    # the grader check: the latest round read, every pass of it
    rounds = sorted((r for r in core.get("rounds") or [] if (r.get("rollout") or {}).get("false_pass_rate") is not None), key=lambda r: r["round"])
    if rounds:
        r = rounds[-1]["rollout"]
        out["grader"] = (f"round {rounds[-1]['round']}: {pct(r['clear_false_pass_rate'], 2)} of passes a clearly different value from the key"
                         f" · {pct(r['false_pass_rate'], 1)} differ from it in form")
    # difficulty: the shares of the three bands, all sources together
    d = core.get("difficulty_now") or {}
    if d.get("bins") and d.get("by_group"):
        counts = [sum((d["by_group"].get(g) or [0] * len(d["bins"]))[i] or 0 for g in GROUP_LABELS) for i in range(len(d["bins"]))]
        total = sum(counts)
        band = lambda keep: sum(c for lo, c in zip(d["bins"], counts) if keep(lo)) / total  # noqa: E731
        out["difficulty"] = (f"{pct(band(lambda lo: 0.2 - 1e-9 <= lo < 0.8 - 1e-9), 0)} of pool questions solved 20% to 80% of the time"
                             f" · {pct(band(lambda lo: lo >= 0.8 - 1e-9), 0)} too easy · {pct(band(lambda lo: lo < 0.2 - 1e-9), 0)} too hard")
    # pool by source: the latest round with a mix
    mixed = sorted((r for r in core.get("rounds") or [] if (r.get("pool") or {}).get("mix") and sum(r["pool"]["mix"].values()) > 0), key=lambda r: r["round"])
    if mixed:
        mix = mixed[-1]["pool"]["mix"]
        total = sum(mix.values())
        labels = {**GROUP_LABELS, **((core.get("meta") or {}).get("group_labels") or {})}
        keys = [*GROUP_LABELS, *(k for k in mix if k not in GROUP_LABELS)]
        out["pool"] = f"{count(total)} question{'' if total == 1 else 's'}: " + " · ".join(f"{lower_first(labels.get(k, k))} {pct(mix[k] / total, 0)}" for k in keys if mix.get(k))
    # what the pool covers: the largest single topic now
    topics = judge.get("topics") or {}
    if topics.get("rounds"):
        single = folded_shares(topics, True)
        top = max(topics["order"], key=lambda k: (single.get(k, 0), -topics["order"].index(k)))
        out["topics"] = f"largest topic: {(topics.get('labels') or {}).get(top, top)}, {pct(single[top], 0)} of the pool"
    # supply: the reserve and the newest epoch
    if gen:
        parts = []
        if gen.get("reserve_size") is not None:
            n = gen["reserve_size"]
            parts.append(f"{count(n)} vetted question{'' if n == 1 else 's'} waiting")
        epochs = sorted(gen.get("epochs") or [], key=lambda e: -e["closed_at"])
        if epochs:
            e = epochs[0]
            more = [f"{count(e['accepted'])} accepted"] if e.get("accepted") is not None else []
            more += [f"{count(e['admitted'])} admitted to the pool"] if e.get("admitted") is not None else []
            parts.append("newest epoch: " + ", ".join([f"{count(e['tasks'])} submitted", *more]))
        out["supply"] = " · ".join(parts)
    kc = data["keyChecks"]
    if kc["blind"]:
        out["blind"] = re.compile(rf"{count(kc['counts']['blind'])} in use( · .+)?")
    return out


@pytest.mark.parametrize("name", BUILDS)
def test_a_fresh_viewer(name: str, tmp_path_factory) -> None:
    """Open: the lead, the measured broken share with the classifier's screen beside it, and the key checks. Every other
    block a fold-out, closed and not drawn, its line the block's key reading; then each opens on a click, draws with no error
    and is stored, and only a click stores; after a reload the clicked ones are open again."""
    site = overlay(built(name), tmp_path_factory.mktemp(f"{name}-folds") / "site")
    core = load_core(built(name))
    data = readings(site / "data" / "core.json")
    with Served(site) as s:
        fresh_page = dump(s.url("?page=test&nopoll=1&theme=light"), width=1440, height=3000, budget_ms=16000)
        got, page = run_harness(s, "_tp_folds.html")
    assert not fresh_page.errors() and not page.errors(), (fresh_page.errors(), page.errors())
    assert got, f"{name}: the harness wrote nothing"
    # the open items
    sec = section(fresh_page)
    assert sec.first(lambda n: n.tag == "header" and "ui-lead" in n.classes) is not None, f"{name}: no lead"
    top = sec.first(lambda n: "tp-broken" in n.classes) or sec
    assert figure(fresh_page, "Broken questions, by source") is not None and top.find(lambda n: n.tag == "svg"), f"{name}: no broken share"
    if (core.get("judge") or {}).get("screen"):
        pair_ = sec.first(lambda n: "tp-broken" in n.classes)
        assert pair_ is not None and "Classifier screen of the pool" in pair_.text(), f"{name}: the screen is not beside the broken share"
    kc = data["keyChecks"]
    for lid in ("wrong", "unclear"):
        if kc[lid]:
            assert key_group(fresh_page, lid) is not None and body_rows(key_group(fresh_page, lid)), f"{name}: {lid} not open"
    # every fold-out closed, empty and with its line
    want = fold_lines(core, data)
    fresh = {f["id"]: f for f in got["fresh"]}
    assert [f["id"] for f in got["fresh"]] == [i for i in ["blind", *TEST_FOLDS] if i in fresh], f"{name}: order {list(fresh)}"
    assert set(fresh) == set(want), f"{name}: fold-outs {sorted(fresh)} against the data's {sorted(want)}"
    assert not got["storedFresh"], f"{name}: stored before any click: {got['storedFresh']}"
    problem = next((x for x in data["problems"] if x["id"] == "broken"), None)
    for fid, f in fresh.items():
        assert not f["open"] and f["drawn"] == 0, f"{name}: {fid} open or drawn for a fresh viewer"
        assert f["summary"], f"{name}: {fid} has no line"
        w = want[fid]
        assert (w.fullmatch(f["summary"]) is not None) if isinstance(w, re.Pattern) else f["summary"] == w, f"{name}: {fid}: {f['summary']!r} against {w!r}"
        assert f["mark"] == (problem["state"] if fid == "quality" and problem else None), f"{name}: {fid} mark {f['mark']}"
    # a click opens and draws each, and stores exactly the clicked ones; a close by code stores nothing
    for f in got["clicked"]:
        assert f["open"] and f["drawn"] > 0 and not f["errors"], f"{name}: {f['id']} not drawn on a click: {f}"
    assert got["storedClicked"] == sorted(f"{fold_key(i)}=open" for i in fresh), got["storedClicked"]
    assert got["redrawn"], f"{name}: the page was not drawn again"
    for f in got["afterRedraw"]:
        was = next(x for x in got["clicked"] if x["id"] == f["id"])
        assert f["open"] and f["drawn"] > 0 and f["svgs"] == was["svgs"], f"{name}: {f['id']} not drawn again while open: {f} (was {was})"
    assert got["storedAfterCode"] == got["storedClicked"], f"{name}: a close by code was stored"
    reloaded = {f["id"]: f for f in got["reloaded"]}
    for fid in fresh:
        assert reloaded[fid]["open"] and reloaded[fid]["drawn"] > 0, f"{name}: {fid} not open again after a reload"


@pytest.mark.parametrize("name", BUILDS)
def test_each_address_opens_its_fold_out(name: str, tmp_path_factory) -> None:
    site = overlay(built(name), tmp_path_factory.mktemp(f"{name}-links") / "site")
    core = load_core(built(name))
    ids = [i for i in ALL_FOLDS if i in fold_lines(core, readings(site / "data" / "core.json"))]
    with Served(site) as s:
        got, page = run_harness(s, "_tp_links.html", budget_ms=60000, ids=",".join(ids))
    assert not page.errors(), page.errors()
    assert got and [x["id"] for x in got] == ids, f"{name}: {got}"
    for x in got:
        assert x["open"] == [x["id"]], f"{name}: #{x['id']} opened {x['open']}"
        assert x["drawn"] > 0, f"{name}: #{x['id']} not drawn"
        assert not x["stored"], f"{name}: #{x['id']} stored {x['stored']}"
        assert x["top"] is not None and (abs(x["top"]) <= 40 or (x["maxed"] and 0 <= x["top"] < 900)), f"{name}: not scrolled to #{x['id']}: {x}"


@pytest.mark.parametrize("width", [1440, 400])
@pytest.mark.parametrize("name", BUILDS)
def test_no_words_overlap_on_a_chart(name: str, width: int, tmp_path_factory) -> None:
    """Every fold-out open: no two words drawn in a chart overlap; no end label or leader line anywhere; the plots of the
    quality fold-out hold their axes' numbers and dates only, each panel's key above its chart."""
    site = overlay(built(name), tmp_path_factory.mktemp(f"{name}-{width}-overlap") / "site")
    with Served(site) as s:
        got, page = run_harness(s, "_tp_overlap.html", budget_ms=20000, width=width + 40, w=str(width))
    assert not page.errors(), page.errors()
    assert got and got["charts"] >= 6, f"{name} at {width}: {got}"
    assert not got["overlaps"], f"{name} at {width}: words overlap: {got['overlaps'][:8]}"
    assert got["ends"] == 0 and got["leaders"] == 0, f"{name} at {width}: end labels or leader lines: {got}"
    odd = [w for w in got["plotWords"] if not re.fullmatch(r"[\d,.]+%?", w)]
    assert not odd, f"{name} at {width}: words on a plot of the quality fold-out: {odd[:6]}"
    assert got["keys"], f"{name} at {width}: no panel of the quality fold-out"
    for p in got["keys"]:
        assert bool(p["key"]) == p["chart"], f"{name} at {width}: the {p['panel']} panel: chart {p['chart']}, key {p['key']}"


# ---------------------------------------------------------------------------------------------------------------
# Question quality over time


MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
EPOCH = date(1970, 1, 1)


def day_number(day: str) -> int:
    """"2026-11-29" -> days since 1970-01-01, as the page's dayOf counts them"""
    return (date.fromisoformat(day) - EPOCH).days


def day_words(day: str) -> str:
    """"2026-11-29" -> "29 Nov", as the page writes a day"""
    d = date.fromisoformat(day)
    return f"{d.day} {MONTHS[d.month - 1]}"


def short_range(lo, hi) -> str:
    return f" ({to_fixed(lo * 100, 0)}–{pct(hi, 0)})" if lo is not None and hi is not None else ""


def quality_line(d: dict) -> str:
    """The fold's line, recomputed: the broken share with its range, its change over a week of the rolling audit itself, and
    the wrong keys still in use."""
    br, series, kc = d["brokenReading"], d["brokenOverTime"], d["keyChecks"]
    parts = []
    if br and br["value"] is not None:
        text = f"Broken share {pct(br['value'], 0)}{short_range(br['lo'], br['hi'])}"
        pts = [q for q in series if q["value"] is not None]
        if br["source"] == "rolling" and pts:
            d1 = day_number(pts[-1]["date"])
            back = [q for q in pts if d1 - day_number(q["date"]) >= 7]
            if back:
                days = d1 - day_number(back[-1]["date"])
                when = "a week ago" if days == 7 else f"{days} days ago"
                now, then = pct(br["value"], 0), pct(back[-1]["value"], 0)
                text += f", the same as {when}" if now == then else f", {'down' if br['value'] < back[-1]['value'] else 'up'} from {then} {when}"
        parts.append(text)
    if kc["rulings"]:
        w = kc["counts"]["wrong"]
        parts.append("no wrong key in use" if w == 0 else f"{count(w)} wrong key{'' if w == 1 else 's'} still in use")
    return " · ".join(parts)


def fold_of(page: Page) -> Node | None:
    return page.root.first(lambda n: n.tag == "details" and "tp-qfold" in n.classes)


def panel_of(page: Page, pid: str) -> Node | None:
    fold = fold_of(page)
    return fold.first(lambda n: n.tag == "figure" and n.attrs.get("data-panel") == pid) if fold is not None else None


def panel_key(panel: Node) -> list[str]:
    """the entries of a panel's key, above its chart"""
    key = panel.first(has_class("tp-chartkey"))
    return [k.text() for k in key.find(has_class("ui-key"))] if key is not None else []


def mini_heads(panel: Node) -> dict[str, str]:
    """the small charts by source over their plots: name -> newest value"""
    return {h.first(has_class("tp-qmini-name")).text(): h.first(has_class("tp-qmini-val")).text() for h in panel.find(has_class("tp-qmini-head"))}


def test_quality_fold_closed_with_its_line(loaded) -> None:
    name, core, data, page = loaded
    fold = fold_of(page)
    assert fold is not None, f"{name}: no 'Question quality over time'"
    assert "open" not in fold.attrs, f"{name}: the fold is open on a first visit"
    line = fold.first(lambda n: n.tag == "summary")
    assert line.first(has_class("rv-fo-name")).text() == "Question quality over time"
    assert line.first(has_class("rv-fo-read")).text() == quality_line(data), f"{name}: {line.text()!r}"
    problem = next((x for x in data["problems"] if x["id"] == "broken"), None)
    marks = line.find(has_class("ui-state"))
    assert len(marks) == (1 if problem else 0), f"{name}: {len(marks)} marks on the fold's line"
    if problem:
        assert marks[0].attrs.get("data-state") == problem["state"]
    # the fold sits after the key checks and before the pool's figures
    sec = section(page)
    order = [n for n in sec.iter() if (n.tag == "details" and "tp-qfold" in n.classes) or (n.tag == "section" and "tp-key" in n.classes)
             or (n.tag == "figure" and (h := n.first(has_class("ui-fig-name"))) is not None and h.text() == "Difficulty of the pool now")]
    assert ["tp-key" in n.classes for n in order][:1] == [True] and order[1] is fold, f"{name}: the fold is not after the key checks"


@pytest.mark.parametrize("name", BUILDS)
def test_quality_fold_remembered(name: str, tmp_path_factory) -> None:
    site = overlay(built(name), tmp_path_factory.mktemp(f"{name}-remember") / "site")
    with Served(site) as s:
        page = dump(harness_url(s, "_tp_remember.html"), width=1460, height=2100, budget_ms=20000)
    out = parse(page.dom).first(lambda n: n.attrs.get("id") == "out")
    got = json.loads(out.text()) if out is not None and out.text().startswith("{") else {}
    assert got.get("closed") is True and got.get("storedFirst") is None, f"{name}: {got}"
    assert got.get("openAfterClick") is True and got.get("storedAfterClick") == "open" and got.get("drawn", 0) > 0, f"{name}: {got}"
    assert got.get("storedAfterCode") == "open", f"{name}: a close by code was stored: {got}"
    assert got.get("openAfterReload") is True and got.get("drawnAfterReload", 0) > 0, f"{name}: not remembered: {got}"


def test_quality_panels(all_open) -> None:
    name, core, data, page = all_open
    assert not page.errors(), f"{name}: {page.errors()}"
    fold = fold_of(page)
    assert fold is not None and "open" in fold.attrs, f"{name}: the fold did not open from the reader's choice"
    br, series, kc = data["brokenReading"], data["brokenOverTime"], data["keyChecks"]
    # 1. the measured broken share: its last point is brokenReading's when that reading is the rolling audit's
    p1 = panel_of(page, "broken")
    assert (p1 is not None) == any(q["value"] is not None for q in series), f"{name}: broken-share panel"
    if p1 is not None:
        pts = [q for q in series if q["value"] is not None]
        last = pts[-1]
        assert p1.first(has_class("ui-fig-reading")).text() == pct(last["value"], 0)
        win = ((core.get("judge") or {}).get("audit") or {}).get("window_days") or 30
        line = [f"Last {win} days, with its 95% range"] if len(pts) == 1 else [f"Last {win} days", "Its 95% range"]
        want = [*line, *(["That day alone"] if len(series) > 1 else []), "Open problem above 5%"]
        assert panel_key(p1) == want, f"{name}: {panel_key(p1)}"
        heads = mini_heads(p1)
        labels = {"miner": "Miner-submitted", "original": "Original pool", "screened": "Screened imports", **((core.get("meta") or {}).get("group_labels") or {})}
        for g, label in labels.items():
            mine = [q["byGroup"][g] for q in series if (q.get("byGroup") or {}).get(g) and q["byGroup"][g].get("value") is not None]
            if mine:
                assert heads.get(label) == pct(mine[-1]["value"], 1) + short_range(mine[-1].get("lo"), mine[-1].get("hi")), f"{name}: {label} {heads}"
        if br and br["source"] == "rolling":
            assert last["value"] == br["value"] and pct(br["value"], 0) == p1.first(has_class("ui-fig-reading")).text()
        if len(series) == 1:
            assert "1 day of checks so far" in p1.text()
    # 2. the wrong keys: the end labels are the line's count and the key checks' count
    p2 = panel_of(page, "keys")
    assert (p2 is not None) == bool(data["keyHistory"]), f"{name}: key panel"
    if p2 is not None:
        check_key_panel(name, page, p2, kc)
    # 3. the guard's removals
    rows = sorted(core.get("removals") or [], key=lambda r: r["date"])
    p3 = panel_of(page, "removals")
    assert (p3 is not None) == bool(rows), f"{name}: removals panel"
    if rows:
        newest = rows[-1]
        assert p3.first(has_class("ui-fig-reading")).text() == count(newest["removed"])
        assert panel_key(p3) == ["Already confirmed by both judges", "Not confirmed before"], f"{name}: {panel_key(p3)}"
        said = p3.first(lambda n: "ui-note" in n.classes).text()
        assert said.startswith(f"Of {count(newest['removed'])} removed on {day_words(newest['date'])}, our judges had already confirmed {count(newest['flagged'])}."), said
    # 4. judge stability: one quiet line until the first re-check
    p4 = panel_of(page, "stability")
    assert p4 is not None
    if (core.get("judge") or {}).get("stability") is None:
        assert "First re-check tonight." in p4.text() and not p4.find(lambda n: n.tag == "svg"), f"{name}: stability {p4.text()!r}"
    else:
        assert panel_key(p4) == ["That night, with its 95% range", "Every re-check so far"], f"{name}: {panel_key(p4)}"
    # the dates once, under the lowest chart
    assert len(fold.find(has_class("tp-qaxis"))) == 1


def check_key_panel(name: str, page: Page, panel: Node, kc: dict) -> None:
    """the wrong-key panel's newest numbers in its head are the key checks' (found, in use, removed), its key above its chart"""
    (wf, wi), (uf, ui) = ((len(kc[k]), kc["counts"][k]) for k in ("wrong", "unclear"))
    said = panel.first(has_class("ui-fig-ctx")).text()
    want = (f"wrong keys still in use, of {count(wf)} both judges have confirmed ({count(wf - wi)} removed); {count(ui)} of {count(uf)} "
            f"unclear questions {'is' if ui == 1 else 'are'} still in use ({count(uf - ui)} removed).")
    assert said.startswith(want), f"{name}: {said!r} against {want!r}"
    assert panel_key(panel) == ["Wrong keys", "Unclear questions", "In use", "Found", "Removed"], f"{name}: {panel_key(panel)}"
    line = fold_of(page).first(lambda n: n.tag == "summary").first(has_class("rv-fo-read")).text()
    w = kc["counts"]["wrong"]
    assert f"{count(w)} wrong key{'' if w == 1 else 's'} still in use" in line or (w == 0 and "no wrong key in use" in line), line
    group = page.root.first(lambda n: n.attrs.get("data-list") == "wrong")
    if group is not None:
        assert group.first(has_class("tp-kcount")).text().startswith(f"{count(w)} in use")
    assert panel.first(has_class("ui-fig-reading")).text() == count(w)


SYN_T = 1_795_900_000  # when the synthetic rulings were made (their dates are not read here)


def consensus_row(qid: str, state: str = "in use") -> dict:
    """a well-formed consensus row (models.ConsensusWrong) whose key some model has reached"""
    return {"qid": qid, "group": "miner", "key": "48", "consensus_answer": "8", "share": 0.9, "n_rollouts": 18, "state": state,
            "withdrawn_reason": None, "key_reached": True, "reach_passes": 2, "reach_tries": 40, "reach_entries": 2,
            "reach_entries_tried": 12, "reach_model_passes": 1, "reach_model_tries": 18, "reach_rounds": 6, "reached_by": []}


def ruling(qid: str, verdict: str, key_ruling: str, status: str, task: str = "suspect", recheck: dict | None = None,
           at: int = SYN_T) -> dict:
    """a published ruling on a question (judge/schema.py QuestionVerdict); with `recheck`, one a later re-check read otherwise"""
    return {"qid": qid, "group": "miner", "task": task, "round": 0 if task == "audit" else None, "consensus": "8", "ever_passed": False,
            "origin": None, "key": "48", "verdict": verdict, "key_ruling": key_ruling,
            "broken": (verdict != "ok") if task == "audit" and status != "disputed" else None, "status": status,
            "agreed": True if status == "agreed" else False if status == "disputed" else None, "judged_at": at,
            "reason": "The deciding reason.", "a": None, "b": None, "unstable": recheck is not None, "recheck": recheck}


def controlled(core: dict, rows: list[dict], **lists) -> dict:
    """the core with exactly these consensus rows and these judges' lists (every list the key checks read; those not given are
    empty), so a case holds on any well-formed summary"""
    core["consensus_wrong"] = rows
    judge = core.setdefault("judge", {})
    for key in ("suspects", "audit_recent", "audit_faults", "screen_checks"):
        judge[key] = lists.get(key, [])
    return core


def synthetic(core: dict) -> dict:
    """The states the data does not have yet, on a controlled copy: a key history, removals with every case, a night of
    re-checks, and rulings a re-check came out differently on (a wrong key, a blind spot, a form ruling)."""
    controlled(core, [consensus_row("syn:1"), consensus_row("syn:2"), consensus_row("syn:3")], suspects=[
        ruling("syn:1", "wrong_key", "key_wrong", "agreed", recheck={"date": "2026-11-29", "verdict": "model_wrong", "status": "agreed", "agreed": False}),
        ruling("syn:2", "model_wrong", "key_right", "single", recheck={"date": "2026-11-28", "verdict": "wrong_key", "status": "single", "agreed": False}),
    ])
    judge = core["judge"]
    day = {"date": "2026-11-28", "round": None, "wrong_keys_found": 3, "wrong_keys_in_use": 2, "wrong_keys_removed": 1,
           "unclear_found": 1, "unclear_in_use": 1, "unclear_removed": 0}
    judge["key_history"] = [day, {**day, "date": "2026-11-29", "wrong_keys_found": 4, "wrong_keys_in_use": 3}]
    core["removals"] = [
        {"date": "2026-11-27", "removed": 600, "by_reason": {"wrong key": 71}, "by_source": {"miner": 600}, "flagged": 0,
         "flagged_one": 0, "flagged_same_day": 0, "ruled_fine": 0},
        {"date": "2026-11-29", "removed": 1000, "by_reason": {"several valid answers": 400, "ill-posed": 300}, "by_source": {"miner": 1000},
         "flagged": 3, "flagged_one": 2, "flagged_same_day": 39, "ruled_fine": 1},
    ]
    judge["stability"] = {"days": [{"date": "2026-11-28", "rechecked": 10, "agreed": 9, "changed_by_task": {"suspect": 1}},
                                   {"date": "2026-11-29", "rechecked": 10, "agreed": 10, "changed_by_task": {}}],
                          "overall": {"n": 20, "agree_rate": 0.95, "lo": 0.7639, "hi": 0.9911}}
    # one pass the judges did not accept, re-checked as the same answer; the table needs a judged round to stand in
    judge["form_rulings"] = [{"qid": "syn:9", "round": 180, "role": "head", "sample": 0, "answer": "0.75", "key": "3/5", "passes": 1,
                              "unstable": True, "recheck": {"date": "2026-11-29", "verdict": "equivalent", "status": "agreed", "agreed": False},
                              "verdict": "wrong", "status": "agreed", "agreed": True, "judged_at": SYN_T, "reason": "Another value.",
                              "a": None, "b": None}]
    if not judge.get("form_rounds"):
        judge["form_rounds"] = [{"round": 180, "flagged": 1, "sampled": 1, "checked": 1, "same": 0, "wrong": 1, "unresolved": 0,
                                 "passes_checked": 1, "passes_wrong": 1, "pairs": 1,
                                 "wrong_share": {"value": 1.0, "lo": 0.2065, "hi": 1.0, "n": 1}, "passes_wrong_est": 1.0, "note": ""}]
    return core


def key_group(page: Page, lid: str) -> Node | None:
    return page.root.first(lambda n: n.attrs.get("data-list") == lid)


@pytest.mark.parametrize("name", BUILDS)
def test_quality_synthetic_states(name: str, tmp_path_factory) -> None:
    core, data, page = load(name, tmp_path_factory, synthetic, store=ALL_OPEN)
    assert not page.errors(), f"{name}: {page.errors()}"
    # the key panel from a history, ending on the page's own count (the history's last day says otherwise here: a point is added)
    p2 = panel_of(page, "keys")
    assert p2 is not None and data["keyHistory"][-1]["now"] is True
    check_key_panel(name, page, p2, data["keyChecks"])
    # every case of the guard's removals, in words
    said = panel_of(page, "removals").first(lambda n: "ui-note" in n.classes).text()
    assert said == ("Of 1,000 removed on 29 Nov, our judges had already confirmed 3. In the last 7 days: 3 of 1,600. "
                    "Our judges ruled another 39 a wrong key or unclear on the day they were removed. "
                    "The guard also removed 1 question that our judges had passed."), said
    # a night of re-checks: a chart, the share in all as the reading
    p4 = panel_of(page, "stability")
    assert p4.first(has_class("ui-fig-reading")).text() == "95%" and p4.find(lambda n: n.tag == "svg" and "tp-qplot" in n.classes)
    assert panel_key(p4) == ["That night, with its 95% range", "Every re-check so far"], panel_key(p4)
    # rulings a re-check came out differently on: a quiet tag, with its date and verdict, and no state mark of its own
    titles = {"wrong": "Re-checked on 29 Nov: key is right (both judges). The ruling shown stands.",
              "blind": "Re-checked on 28 Nov: key is wrong (one judge). The ruling shown stands.",
              "form": "Re-checked on 29 Nov: the same answer as the key (both judges). The ruling shown stands."}
    parts = {lid: key_group(page, lid) for lid in ("wrong", "blind")}
    parts["form"] = section(page).first(has_class("tp-rejected"))
    for k, part in parts.items():
        assert part is not None, f"{name}: no {k} rows"
        rows = body_rows(part)
        assert len(rows) == 1, f"{name}: {len(rows)} {k} rows"
        tag = rows[0].first(has_class("tp-recheck"))
        assert tag is not None and tag.text() == "re-check differed", f"{name}: no tag on the {k} row"
        assert tag.attrs.get("title") == titles[k], f"{name}: {tag.attrs.get('title')!r}"
        assert not tag.find(has_class("ui-state")) and "ui-state" not in tag.classes
    assert not parts["blind"].find(has_class("ui-state")), f"{name}: a state mark among the blind spots"
    # the row nobody ruled on carries no tag
    pending = key_group(page, "pending")
    assert pending is not None and [first_cell_qid(tr) for tr in body_rows(pending)] == ["syn:3"]
    assert not pending.find(has_class("tp-recheck"))


def found_elsewhere(core: dict) -> dict:
    """a controlled copy with faults found outside the suspect-key checks: two by the rolling audit (one of them every day's
    only), two by the check of the classifier's screen, one question found by both (the newer ruling decides), one a suspect
    ruling decides, and a screen check that is not agreed"""
    later = SYN_T + 100
    controlled(core, [consensus_row("syn:1")],
               suspects=[ruling("syn:1", "model_wrong", "key_right", "single")],
               audit_recent=[ruling("aud:1", "wrong_key", "key_wrong", "agreed", task="audit")],
               audit_faults=[ruling("aud:1", "wrong_key", "key_wrong", "agreed", task="audit"),
                             ruling("aud:2", "ill_posed", "unclear", "agreed", task="audit"),
                             ruling("both:1", "wrong_key", "key_wrong", "agreed", task="audit")],
               screen_checks=[ruling("scr:1", "wrong_key", "key_wrong", "agreed", task="audit"),
                              ruling("scr:2", "needs_figure", "unclear", "agreed", task="audit"),
                              ruling("both:1", "multiple_answers", "unclear", "agreed", task="audit", at=later),
                              ruling("syn:1", "wrong_key", "key_wrong", "agreed", task="audit", at=later),
                              ruling("scr:3", "disputed", "unclear", "disputed", task="audit")])
    core["question_states"] = {**(core.get("question_states") or {}),
                               **{q: "in use" for q in ("aud:1", "aud:2", "both:1", "scr:1", "scr:2", "scr:3")}}
    return core


@pytest.mark.parametrize("name", BUILDS)
def test_faults_found_elsewhere(name: str, tmp_path_factory) -> None:
    core, data, page = load(name, tmp_path_factory, found_elsewhere, store={fold_key("blind"): "open"})
    assert not page.errors(), f"{name}: {page.errors()}"
    notes = {"audit": "found by the rolling audit", "screen": "found by the check of the classifier's screen"}
    want = {"wrong": {"aud:1": "audit", "scr:1": "screen"}, "unclear": {"aud:2": "audit", "scr:2": "screen", "both:1": "screen"}}
    for lid, origins in want.items():
        g = key_group(page, lid)
        assert g is not None, f"{name}: no {lid} group"
        rows = {first_cell_qid(tr): tr for tr in body_rows(g)}
        assert set(rows) == set(origins), f"{name}: {lid} rows {sorted(rows)}"
        for qid, origin in origins.items():
            cell = rows[qid].first(has_class("tp-origin"))
            assert cell is not None and cell.text() == notes[origin], f"{name}: {qid} says {cell and cell.text()!r}"
    assert {r["qid"]: r["origin"] for r in data["keyChecks"]["rows"] if r["origin"] in notes} == {**want["wrong"], **want["unclear"]}
    blind = key_group(page, "blind")
    assert blind is not None and [first_cell_qid(tr) for tr in body_rows(blind)] == ["syn:1"], f"{name}: the suspect ruling decides"
    assert not page.root.find(lambda n: "tp-origin" in n.classes and n.text() not in notes.values())





@pytest.mark.parametrize("name", BUILDS)
def test_quality_without_removals(name: str, tmp_path_factory) -> None:
    def drop(core: dict) -> dict:
        core["removals"] = None
        return core

    core, data, page = load(name, tmp_path_factory, drop, opened=True)
    assert not page.errors(), f"{name}: {page.errors()}"
    assert panel_of(page, "removals") is None and panel_of(page, "broken") is not None, f"{name}: removals panel without removals"


# ---------------------------------------------------------------------------------------------------------------
# What the pool covers: the main topics and "Other topics", or every topic


def topic_rows(page: Page) -> list[str]:
    fig = figure(page, "What the pool covers")
    return [t.text() for t in fig.iter("text") if "tp-name" in t.classes] if fig is not None else []


def folded_shares(topics: dict, all_topics: bool) -> dict[str, float]:
    """the latest round's pool share by topic, the other topics folded into one row unless all are shown (counts, then shares)"""
    main = ["combinatorics", "geometry", "algebra", "number_theory"]
    rounds = sorted((r for r in topics.get("rounds") or [] if r.get("pool") or r.get("pool_share")), key=lambda r: r["round"])
    counts = rounds[-1].get("pool") or rounds[-1]["pool_share"]
    order = topics.get("order") or list(counts)
    folded = {k: counts.get(k, 0) for k in order} if all_topics else {
        **{k: counts.get(k, 0) for k in order if k in main}, "other": sum(counts.get(k, 0) for k in order if k not in main)}
    total = sum(folded.values())
    return {k: v / total for k, v in folded.items()}


def test_topics_main_and_other_by_default(all_open) -> None:
    name, core, _, page = all_open
    topics = (core.get("judge") or {}).get("topics") or {}
    if not topics.get("rounds"):
        pytest.skip(f"{name}: no topics")
    labels = topics.get("labels") or {}
    shares = folded_shares(topics, False)
    main = sorted((k for k in shares if k != "other"), key=lambda k: -shares[k])
    assert topic_rows(page) == [labels.get(k, k) for k in main] + ["Other topics"], f"{name}: {topic_rows(page)}"
    fig = figure(page, "What the pool covers")
    values = [t.text() for t in fig.iter("text") if "tp-val" in t.classes]
    assert values == [pct(shares[k], 1) for k in main + ["other"]], f"{name}: {values}"
    others = [labels.get(k, k).lower() for k in topics["order"] if k not in ("combinatorics", "geometry", "algebra", "number_theory")]
    assert f"Other topics: {', '.join(others)}." in fig.text(), f"{name}: no note on what Other topics holds"
    pressed = fig.first(lambda n: n.tag == "button" and n.attrs.get("aria-pressed") == "true")
    assert pressed is not None and pressed.text() == "Main topics"
    single = folded_shares(topics, True)
    top = max(topics["order"], key=lambda k: single.get(k, 0))
    assert fig.first(has_class("ui-fig-reading")).text() == f"{labels.get(top, top)} {pct(single[top], 0)}", "the reading is the largest single topic"


@pytest.mark.parametrize("name", BUILDS)
def test_topics_all_when_chosen(name: str, tmp_path_factory) -> None:
    core, _, page = load(name, tmp_path_factory, store={TOPICS_KEY: "all", fold_key("topics"): "open"})
    topics = (core.get("judge") or {}).get("topics") or {}
    if not topics.get("rounds"):
        pytest.skip(f"{name}: no topics")
    labels = topics.get("labels") or {}
    shares = folded_shares(topics, True)
    want = sorted(topics["order"], key=lambda k: (-shares.get(k, 0), topics["order"].index(k)))
    assert topic_rows(page) == [labels.get(k, k) for k in want], f"{name}: {topic_rows(page)}"
    fig = figure(page, "What the pool covers")
    assert "Other topics" not in fig.text(), f"{name}: the note or row of Other topics in the full list"


@pytest.mark.parametrize("name", BUILDS)
def test_topic_choice_is_stored_on_a_click(name: str, tmp_path_factory) -> None:
    core = load_core(built(name))
    topics = (core.get("judge") or {}).get("topics") or {}
    if not topics.get("rounds"):
        pytest.skip(f"{name}: no topics")
    site = overlay(built(name), tmp_path_factory.mktemp(f"{name}-topics") / "site")
    with Served(site) as s:
        page = dump(harness_url(s, "_tp_topics.html"), width=1460, height=2100, budget_ms=20000)
    out = parse(page.dom).first(lambda n: n.attrs.get("id") == "out")
    got = json.loads(out.text()) if out is not None and out.text().startswith("{") else {}
    n = len(topics["order"])
    assert got.get("storedFirst") is None and got.get("rowsFirst") == 5, f"{name}: {got}"
    assert got.get("stored") == "all" and got.get("rowsAfter") == n, f"{name}: the click is not stored or not drawn: {got}"
    assert got.get("rowsReload") == n and got.get("pressed") == "all", f"{name}: the choice is not kept: {got}"


# ---------------------------------------------------------------------------------------------------------------
# Classifier screen of the pool


Z95 = 1.959963984540054


def wilson(k: int, n: int) -> dict:
    p = k / n
    den = 1 + Z95 * Z95 / n
    c = (p + Z95 * Z95 / (2 * n)) / den
    h = Z95 * (p * (1 - p) / n + Z95 * Z95 / (4 * n * n)) ** 0.5 / den
    return {"value": p, "lo": max(0.0, c - h), "hi": min(1.0, c + h), "n": n}


def half_up(x: float) -> int:
    return int(Decimal(x).quantize(Decimal(1), rounding=ROUND_HALF_UP))


def sample_pct(v: float) -> str:
    return pct(v, 1) if 0.0005 <= v < 0.0095 else pct(v, 0)


def sample_range(r) -> str:
    return f" ({sample_pct(r['lo'])} to {sample_pct(r['hi'])})" if r.get("lo") is not None and r.get("hi") is not None else ""


GRADER_MEASURES = (("clear_false_pass_by_group", 2), ("false_pass_by_group", 1))  # the table's two measures, in order


def cells(tr: Node) -> list[Node]:
    return [td for td in tr.kids if isinstance(td, Node) and td.tag in ("td", "th")]


def pooled(rates: list[dict]) -> dict | None:
    """util.js poolCounts: the passes of every round read, summed, with their Wilson 95% range"""
    k = sum(round(r["value"] * r["n"]) for r in rates if r and r.get("n"))
    n = sum(r["n"] for r in rates if r and r.get("n"))
    return wilson(k, n) if n else None


def test_grader_values_and_ranges(all_open) -> None:
    """A round's own rates count every answer of it: plain values, no range. The rates of all rounds read are pooled into the
    source's general rate: each with its 95% range."""
    name, core, _, page = all_open
    grader = block(page, "Grader check")
    t = grader.first(has_class("tp-grader")) if grader is not None else None
    rounds = sorted((r for r in core.get("rounds") or [] if (r.get("rollout") or {}).get("false_pass_rate") is not None), key=lambda r: r["round"])
    if t is None:
        assert not rounds, f"{name}: no table of the grader check"
        return
    labels = {"miner": "Miner-submitted", "original": "Original pool", "screened": "Screened imports",
              **((core.get("meta") or {}).get("group_labels") or {})}  # testpool.js groupLabels
    by_label = {v: k for k, v in labels.items()}
    rows = body_rows(t)
    assert rows, f"{name}: an empty grader table"
    seen = 0
    for tr in rows:
        cs = cells(tr)
        group = by_label.get(cs[0].text())
        assert group is not None, f"{name}: a row for {cs[0].text()!r}"
        for i, (field, digits) in enumerate(GRADER_MEASURES):
            have = [r for r in rounds if r["rollout"].get(field)]
            if not have:
                continue
            now, everyone = cs[1 + 2 * i], cs[2 + 2 * i]
            rate = have[-1]["rollout"][field].get(group)
            if rate:
                seen += 1
                assert now.first(has_class("tp-pv")).text() == pct(rate["value"], digits), f"{name}: {group} {field} now"
                assert now.first(has_class("tp-pr")) is None and " to " not in now.text(), f"{name}: a range on a round's own rate"
            pool = pooled([r["rollout"][field].get(group) for r in have])
            if pool:
                rng = everyone.first(has_class("tp-pr"))
                assert everyone.first(has_class("tp-pv")).text() == pct(pool["value"], digits), f"{name}: {group} {field} pooled"
                assert rng is not None and rng.text() == f"{to_fixed(pool['lo'] * 100, digits)} to {pct(pool['hi'], digits)}", f"{name}: {group} pooled range"
    assert seen, f"{name}: no rate of the latest round checked"


def census_round(core: dict) -> dict:
    """the judges ruled every answer pair of the newest round read, and a sample of the pairs of the round before"""
    rounds = sorted((r["round"] for r in core.get("rounds") or [] if (r.get("rollout") or {}).get("false_pass_rate") is not None
                     and (r["rollout"].get("roles") or {}).get("head")), reverse=True)

    def judged(rnd: int, checked: int, pairs: int, wrong: int) -> dict:
        return {"round": rnd, "flagged": pairs + 3, "sampled": checked, "checked": checked, "same": checked - wrong, "wrong": wrong,
                "unresolved": 0, "passes_checked": checked, "passes_wrong": wrong, "pairs": pairs, "wrong_share": wilson(wrong, checked),
                "passes_wrong_est": (pairs + 3) * wrong / checked, "note": ""}

    core["judge"]["form_rounds"] = [judged(rounds[0], 12, 12, 1), judged(rounds[1], 8, 40, 1)]
    return core


@pytest.mark.parametrize("name", BUILDS)
def test_judged_share_plain_for_a_whole_round(name: str, tmp_path_factory) -> None:
    """The judges' wrong share of a round is an estimate, with its range, when they ruled a sample of its answer pairs; when they
    ruled every pair it is what happened, a plain value."""
    core, _, page = load(name, tmp_path_factory, census_round, store={fold_key("grader"): "open"})
    assert not page.errors(), f"{name}: {page.errors()}"
    t = section(page).first(has_class("tp-rounds"))
    assert t is not None, f"{name}: no per-round table"
    head = [th.text() for th in t.first(lambda n: n.tag == "thead").iter("th")]
    col = next(i for i, h in enumerate(head) if h.startswith("Wrong share"))
    whole, sample = (r["round"] for r in core["judge"]["form_rounds"])
    got = {}
    for tr in body_rows(t):
        cs = cells(tr)
        rnd = int(cs[0].text()) if cs[0].text().isdigit() else None
        if rnd in (whole, sample) and cs[col].text():
            got[rnd] = cs[col]
    assert set(got) == {whole, sample}, f"{name}: rows {sorted(got)}"
    assert got[whole].first(has_class("tp-pv")).text() == pct(1 / 12, 1) and got[whole].first(has_class("tp-pr")) is None
    w = wilson(1, 8)
    assert got[sample].first(has_class("tp-pr")).text() == f"{to_fixed(w['lo'] * 100, 1)} to {pct(w['hi'], 1)}"


SCREEN_FLAGS = {"unclear": "unclear as written", "needs_figure": "needs a figure", "multiple_answers": "several valid answers",
                "partial_key": "key covers part of the answer", "proof_style": "asks for a proof"}


def screen_core(checked: bool, confirmed: int = 36, broken_unflagged: int = 2, n: int = 50):
    """a core edit: a screen of 10,000 questions, 1,240 flagged; with `checked`, the judges' samples and their rulings (12
    questions with cards whose flags the table view shows)"""
    def edit(core: dict) -> dict:
        judge = core["judge"]
        conf, miss = (wilson(confirmed, n), wilson(broken_unflagged, n)) if checked else ({"value": 0.0, "lo": None, "hi": None, "n": 0},) * 2
        judge["screen"] = {"model": "test-classifier-1", "as_of": 1, "as_of_round": None, "screened": 10000, "threshold": 0.8, "flagged": 1240,
                           "by_flag": {"unclear": 820, "needs_figure": 140, "multiple_answers": 260, "partial_key": 90, "proof_style": 60},
                           "flagged_checked": n if checked else 0, "flagged_confirmed": confirmed if checked else 0, "flagged_disputed": 0,
                           "confirmed_rate": conf, "unflagged_checked": n if checked else 0, "unflagged_broken": broken_unflagged if checked else 0,
                           "miss_rate": miss, "est_missed": round(miss["value"] * 8760, 1) if checked else None,
                           "est_broken": round(conf["value"] * 1240 + miss["value"] * 8760, 1) if checked else None, "note": ""}
        rulings = []
        for i in range(1, 13):
            verdict = ["wrong_key", "ill_posed", "ok", "disputed"][i % 4]
            rulings.append({"qid": f"scr:{i}", "group": "miner", "task": "audit", "round": 0, "key": "42", "verdict": verdict,
                            "key_ruling": {"wrong_key": "key_wrong", "ok": "key_right"}.get(verdict, "unclear"),
                            "broken": None if verdict == "disputed" else verdict != "ok",
                            "status": "single" if verdict == "ok" else "disputed" if verdict == "disputed" else "agreed",
                            "agreed": None if verdict == "ok" else verdict != "disputed", "judged_at": 1, "reason": "", "a": None, "b": None})
        judge["screen_checks"] = rulings if checked else []
        core["question_states"] = {**(core.get("question_states") or {}), **{f"scr:{i}": "in use" if i % 3 else "withdrawn" for i in range(1, 13)}}
        return core
    return edit


SCREEN_CARDS = {f"scr:{i}": {"id": f"scr:{i}", "text": "A question.", "key": "42", "group": "miner",
                             "llm_screen": {"unclear": 0.9 if i % 2 else 0.1, "needs_figure": 0.85 if i % 5 == 0 else 0.2,
                                            "multiple_answers": 0.1, "partial_key": 0.05, "proof_style": 0.3}} for i in range(1, 13)}


def screen_words(s: dict, br: dict | None) -> tuple[str, str]:
    """the block's sentence, and the quiet sentence that compares it with the rolling audit ("" when they agree)"""
    pool = f"of {count(s['screened'])} pool questions"
    conf, miss = s["confirmed_rate"], s["miss_rate"]
    if not s["flagged_checked"] or conf.get("value") is None:
        return f"{pool}. Checks tonight.", ""
    text = f"{pool}; both judges confirmed {sample_pct(conf['value'])} of a sample of {count(s['flagged_checked'])}{sample_range(conf)}"
    if s["unflagged_checked"] and miss.get("value") is not None:
        missed = f", about {count(half_up(s['est_missed']))} missed" if s.get("est_missed") is not None else ""
        text += f", and found {sample_pct(miss['value'])} broken among {count(s['unflagged_checked'])} unflagged ones{sample_range(miss)}{missed}"
    text += "."
    if s.get("est_broken") is not None:
        b = half_up(s["est_broken"])
        text += f" That puts the pool at about {count(b)} broken question{'' if b == 1 else 's'}."
    f, u, n = s["flagged"], s["screened"] - s["flagged"], s["screened"]
    est = {"value": s["est_broken"] / n, "lo": (conf["lo"] * f + miss["lo"] * u) / n, "hi": (conf["hi"] * f + miss["hi"] * u) / n}
    side = "higher" if br and est["lo"] > br["hi"] else "lower" if br and est["hi"] < br["lo"] else None
    if not br or br["source"] != "rolling" or not side:
        return text, ""
    return text, (f"The screen's estimate, about {sample_pct(est['value'])} of the pool{sample_range(est)}, is {side} than the rolling "
                  f"audit's {sample_pct(br['value'])}{sample_range(br)} by more than their ranges allow.")


def screen_fig(page: Page) -> Node | None:
    return figure(page, "Classifier screen of the pool")


def test_screen_absent_without_data(loaded) -> None:
    name, core, _, page = loaded
    if (core.get("judge") or {}).get("screen"):
        pytest.skip(f"{name}: the build has a screen")
    assert screen_fig(page) is None, f"{name}: a screen block without a screen"


@pytest.mark.parametrize("name", BUILDS)
def test_screen_before_the_checks(name: str, tmp_path_factory) -> None:
    core, data, page = load(name, tmp_path_factory, screen_core(False))
    assert not page.errors(), f"{name}: {page.errors()}"
    fig = screen_fig(page)
    assert fig is not None, f"{name}: no screen block"
    assert fig.first(has_class("ui-fig-reading")).text() == "1,240 flagged"
    assert fig.first(has_class("ui-fig-ctx")).text() == "of 10,000 pool questions. Checks tonight."
    assert not fig.find(lambda n: n.tag == "details" and "tp-tv" in n.classes), f"{name}: a table view with no check"
    assert not fig.find(has_class("ui-state")), f"{name}: a state mark on the screen"
    bars = [n.text() for n in fig.iter() if "br-label" in n.classes]
    assert bars == ["Unclear as written", "Several valid answers", "Needs a figure", "Key covers part of the answer", "Asks for a proof"], bars
    # open at the top, beside the measured broken share
    first = section(page).first(has_class("tp-broken"))
    assert first is not None and fig in first.find(lambda n: n.tag == "figure"), f"{name}: the screen is not beside the broken share"
    assert figure(page, "Broken questions, by source") in first.find(lambda n: n.tag == "figure")


@pytest.mark.parametrize("name", BUILDS)
def test_screen_with_its_checks(name: str, tmp_path_factory) -> None:
    for edit, far in ((screen_core(True), False), (screen_core(True, confirmed=48, broken_unflagged=40), True)):
        core, data, page = load(name, tmp_path_factory, edit)
        assert not page.errors(), f"{name}: {page.errors()}"
        fig = screen_fig(page)
        said, against = screen_words(core["judge"]["screen"], data["brokenReading"])
        assert fig.first(has_class("ui-fig-ctx")).text() == said, f"{name}: {fig.first(has_class('ui-fig-ctx')).text()!r}"
        notes = [n.text() for n in fig.iter() if "ui-note" in n.classes]
        assert (against in notes) if against else not any("ranges allow" in x for x in notes), f"{name}: {notes} against {against!r}"
        if far and data["brokenReading"]["source"] == "rolling":
            assert against, f"{name}: the far estimate does not differ from the rolling audit"
        assert not fig.find(has_class("ui-state")), f"{name}: the screen drives a state"
        lead = page.root.first(lambda n: n.tag == "header" and "ui-lead" in n.classes)
        assert "flagged" not in lead.text(), "the screen is not a second headline"


@pytest.mark.parametrize("name", BUILDS)
def test_screen_table_view(name: str, tmp_path_factory) -> None:
    core, data, page = load(name, tmp_path_factory, screen_core(True), cards=SCREEN_CARDS, snap="figure.tp-screen details.tp-tv")
    sec = section(page)
    fig = next(f for f in sec.iter("figure") if (h := f.first(has_class("ui-fig-name"))) is not None and h.text() == "Classifier screen of the pool")
    rows = body_rows(fig)
    checks = core["judge"]["screen_checks"]
    states = core["question_states"]
    rank = lambda v: 0 if v["broken"] is True else 1 if v["verdict"] == "disputed" else 2  # noqa: E731
    want = sorted(checks, key=lambda v: (rank(v), states[v["qid"]] != "in use", v["qid"]))[:SHOWN]
    assert [first_cell_qid(tr) for tr in rows] == [v["qid"] for v in want], f"{name}: rows"
    words = {"wrong_key": "Wrong key (both judges)", "ill_posed": "Ill-posed (both judges)", "ok": "Sound (one judge)", "disputed": "Judges disagree"}
    state_words = {"in use": "In use", "withdrawn": "Removed as broken"}
    for tr, v in zip(rows, want):
        cells = [td.text() for td in tr.kids if isinstance(td, Node) and td.tag == "td"]
        flags = [SCREEN_FLAGS[k] for k, prob in SCREEN_CARDS[v["qid"]]["llm_screen"].items() if prob >= 0.8]
        assert cells[1:] == [words[v["verdict"]], state_words[states[v["qid"]]], ", ".join(flags) or "none"], f"{name}: {cells}"
