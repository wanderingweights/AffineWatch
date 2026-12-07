"""The round page (?page=round&round=N) in a real (headless) browser: the outcome and the entries, where the gain came from,
the two fold-outs (what the winner trained on; every test question, side by side), the filters, the address, and the top
bar's "Latest round".

It serves the working tree's site/ over a build's data/ (dist/data, and dist_fixture/data when that build has round indexes),
so it checks the page as written whether or not the build has copied site/ yet, and checks that

  * round 183 (else the latest crowned round with an index and a published file): the headline is roundOutcome().line; one
    row per entry, exactly one "compared below"; the six counts of "All scored questions" equal the round index's
    challenger.summary, the six points shown add up to the "=" total, which is the entry's published gain (core.entries) to
    one decimal; the questions line names every scored question;
  * a fresh viewer sees "Every test question, side by side" open (with rows) and "What the winner trained on" closed; the
    lines carry the data's numbers ("64 questions, 128 rows ·
    within every limit · 16 in this test"; "2,000 questions · defending model against Winner uid 702 · 16 trained on"); an
    address that names questions (#rv?q=..., a filter) opens the questions; a round with no crown says why there is no
    training file, in the words and numbers of its outcome (the best signal against the bar; the reason a round reached no
    decision; no entry took part);
  * #rv?is=file (and the old #rv?g=file) shows one row per question of the winner's file, each with its training cell; a
    count cell shows as many rows as it counts;
  * #rv?vs=<another entry>: the challenger head names that entry, the counts equal its summary, there is no training column;
  * round 185 (else the latest round with an index and no crown): the challenger is the best entry;
  * a round with no index says so in one plain sentence ("Round 164 reached no decision, so there is nothing to compare.");
  * old addresses land on the round page in the new form (?page=entry#entry?..., #examples?..., ?page=examples, ?only=
    examples), no page draws the old browsers, and the Exploits page links entries as ?page=round&round=R#rv?vs=U;
  * the top bar has "Latest round · N" (N = core.meta.latest_round) linking to that round; at 400 px every top-bar item is in
    view and nothing scrolls sideways;
  * in the page itself (an iframe harness): "compare" makes another entry the challenger in place and keeps the reader's
    place; Back and Forward follow a pushed #rv hash; j, Enter, j and Esc select, open, move and close rows, the next row's
    head staying where the last one was; a count opens the questions filtered; the questions fold-out remembers being
    opened; each chip filters to the count it shows; a "Head to head" chip and the count table set the same filters;
    "Model correct before" sorts and filters; "Remove all" clears the chips and the table's selection; the filters
    round-trip through the address;
  * "By times trained before" (index version 4): the question count under each tick equals the index's and the count made
    here from trained_before (the winner's own file apart); the rates of the questions trained on once and the control of
    those never trained on, recomputed here from the letters and the earlier record, equal the index's and the page's; the
    reading and its gains are the index's numbers; a tick sets tb=1 and the list shows the tick's count; the "Trained on
    before" chips count under another filter; the "Trained before" column and the open row's fact for known questions; an
    index without the data draws none of it and drops a tb= filter;
  * first-time passes (index version 7): the line's numbers, recomputed here from the index, for the winner and another
    entry, under both rules of the switch, which is remembered; each of its three numbers filters the list to as many
    questions; the "Solved before" chips; the "Anyone before" cell and the open row's fact for three known questions; an
    index without the earlier answers of every model draws no line, no chips and no cell;
  * the difficulty of the winner's training (core.file_mix): its rows' and its test's shares by band, the reading and the
    average on the fold-out's line, recomputed here; the "Rows | Questions" switch; nothing of it for a round with no crown
    or a file with no bands;
  * no grid by how recently and no "Last trained on" chips (an old #rv?tr= link loads with no filter); the two figures say
    under their names that they show this round's test questions; the "Trained before" column's title and the open row's
    fact say when a question was last trained on;

AW_RV_BUILDS (paths separated by ":") adds builds to run on, e.g. a scratch build whose data has newer round indexes.

Skipped when the headless shell or a build is missing.
"""

from __future__ import annotations

import html
import json
import os
import re
from decimal import ROUND_HALF_UP, Decimal
import shutil
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import parse_qs, quote, urlparse

import pytest

from tests.test_pages_dom import SHELL, Page, Served, built, load_core

ROOT = Path(__file__).resolve().parent.parent
SITE = ROOT / "site"
BUILDS = ("dist", "dist_fixture", *[b for b in os.environ.get("AW_RV_BUILDS", "").split(os.pathsep) if b])
CLASSES = ["gained", "lost", "split_pass", "split_fail", "both_pass", "both_fail"]
MINUS = "−"

pytestmark = pytest.mark.skipif(not SHELL.exists(), reason="headless shell not installed")

# a page that loads an address of the app in an iframe, does what `steps` says in it and writes what it saw. A step is
# ["click", css, text?] (the first match whose text starts with `text`), ["key", key], ["wait", ms], ["reload"],
# ["hash", hash] (a new history entry), ["back"], ["forward"], ["scroll", css] or ["snap", name].
HARNESS = r"""<!doctype html><meta charset="utf-8"><title>round page harness</title>
<style>body{margin:0}iframe{border:0;display:block;height:1000px}pre{white-space:pre-wrap;font:12px monospace}</style>
<iframe id="f"></iframe><pre id="out">running</pre>
<script>
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
async function waitFor(fn, what, ms = 20000) {
  const t0 = Date.now();
  for (;;) {
    let v = null;
    try { v = fn(); } catch (e) { v = null; }
    if (v) return v;
    if (Date.now() - t0 > ms) throw new Error("timed out waiting for " + what);
    await sleep(50);
  }
}
const p = new URLSearchParams(location.search);
const f = document.getElementById("f");
f.style.width = (p.get("w") || "1400") + "px";
const out = { snaps: {} };
const D = () => f.contentDocument;
const W = () => f.contentWindow;
const txt = (e) => (e ? e.textContent.replace(/\s+/g, " ").trim() : null);
const ready = () => D() && D().body && D().body.dataset.page && D().querySelector("#main .sec .sec-body > *");
function snap() {
  const d = D();
  const open = d.querySelector(".rv-r.is-open");
  const chips = [...d.querySelectorAll(".rv-tools .rv-ch")].map((b) => ({ t: txt(b.firstChild), n: Number(txt(b.querySelector(".rv-cn")).replace(/,/g, "")), on: b.getAttribute("aria-pressed") === "true" }));
  return {
    href: W().location.href,
    y: Math.round(W().scrollY),
    page: d.body.dataset.page,
    head: txt(d.querySelector(".rv-h-ch .ui-role")),
    open: open ? open.dataset.id : null,
    openTop: open ? Math.round(open.getBoundingClientRect().top) : null,
    sel: (d.querySelector(".rv-r.is-sel") || { dataset: {} }).dataset.id || null,
    count: txt(d.querySelector(".rv-tools .rv-count")),
    folds: [...d.querySelectorAll("details.rv-fo.rf-file, details.rv-fo.rv-qfold")].map((x) => ({ cls: x.className, open: x.open })),
    stored: W().localStorage.getItem("aw-fold-questions"),
    pressed: [...d.querySelectorAll(".rv-gain button[data-act][aria-pressed=true]")].map((b) => `${b.dataset.act}:${b.dataset.g ?? "-"}:${b.dataset.c ?? "-"}`),
    chips,
    before: [...d.querySelectorAll(".rv-qbody .rv-r .rv-c-before")].map((c) => txt(c)),
    rows: d.querySelectorAll(".rv-qbody .rv-r").length,
    ticks: [...d.querySelectorAll(".rv-tb-tick[aria-pressed=true]")].map((b) => b.dataset.tb),
    tbCells: [...d.querySelectorAll(".rv-qbody .rv-r")].map((r) => [r.dataset.id, txt(r.querySelector(".rv-c-tb")), (r.querySelector(".rv-c-tb") || {}).title || ""]),
    anyCells: [...d.querySelectorAll(".rv-qbody .rv-r")].map((r) => [r.dataset.id, txt(r.querySelector(".rv-c-any")), (r.querySelector(".rv-c-any") || {}).title || ""]),
    fpLine: txt(d.querySelector(".rv-fp-t")),
    diffRead: txt(d.querySelector(".rf-diff-read")),
    diffBars: [...d.querySelectorAll(".rf-dbar")].map((b) => [txt(b.querySelector(".rf-dbar-l")), [...b.querySelectorAll(".rf-dbar-n span")].map((x) => txt(x))]),
    diffTable: [...d.querySelectorAll(".rf-diff .rf-dtable tr")].map((tr) => [...tr.children].map((c) => txt(c))),
    diffShown: Object.fromEntries([["table", ".rf-dtable"], ["nums", ".rf-dbar-n"], ["key", ".rf-dgrid"], ["bars", ".rf-dbar-seg"]].map(([k, q]) => [k, [...d.querySelectorAll(`.rf-diff ${q}`)].some((e) => e.getClientRects().length > 0)])),
    diffWide: [...d.querySelectorAll(".rf-diff, .rf-diff *")].filter((e) => e.getBoundingClientRect().right > d.documentElement.clientWidth + 0.5).map((e) => e.className || e.tagName).slice(0, 3),
    overlaps: [...d.querySelectorAll(".rv-tb-plot")].flatMap((plot) => {
      const boxes = [...plot.querySelectorAll("svg text, .rv-tb-t, .rv-tb-n, .rv-tb-cap")].map((e) => ({ t: txt(e), r: e.getBoundingClientRect() })).filter((b) => b.r.width > 0 && b.r.height > 0);
      const out = [];
      for (let i = 0; i < boxes.length; i++) for (let j = i + 1; j < boxes.length; j++) {
        const a = boxes[i].r, b = boxes[j].r;
        if (a.left < b.right - 0.5 && b.left < a.right - 0.5 && a.top < b.bottom - 0.5 && b.top < a.bottom - 0.5) out.push(`${boxes[i].t} | ${boxes[j].t}`);
      }
      return out;
    }),
    fpPressed: [...d.querySelectorAll(".rv-fp-n[aria-pressed=true]")].map((b) => b.dataset.fp),
    firstMin: W().localStorage.getItem("aw-first-min"),
    facts: txt(d.querySelector(".lx-facts")),
    trCells: [...d.querySelectorAll(".rv-qbody .rv-r")].map((r) => [r.dataset.id, txt(r.querySelector(".rv-c-tr"))]),
    lanes: [...d.querySelectorAll(".lx-lane")].map((l) => [l.dataset.lane, txt(l.querySelector(".lx-b-head")), txt(l.querySelector(".lx-b-sol"))]),
    fetched: W().performance.getEntriesByType("resource").map((e) => new URL(e.name).pathname).filter((x) => x.startsWith("/data/")),
    find: d.activeElement === d.querySelector(".rv-find-in"),
    old: [...d.querySelectorAll("[class]")].filter((e) => [...e.classList].some((c) => /^(ex|en)-/.test(c))).length,
    errors: d.querySelectorAll(".sec-error").length,
  };
}
(async () => {
  f.src = p.get("u");
  await waitFor(ready, "the page");
  await sleep(700);
  for (const [op, a, b] of JSON.parse(p.get("steps") || "[]")) {
    if (op === "click") {
      const el = [...D().querySelectorAll(a)].find((e) => !b || txt(e).startsWith(b));
      if (!el) throw new Error(`nothing to click: ${a} ${b || ""}`);
      el.click();
      await sleep(400);
    } else if (op === "key") {
      D().body.dispatchEvent(new KeyboardEvent("keydown", { key: a, bubbles: true, cancelable: true }));
      await sleep(400);
    } else if (op === "wait") await sleep(a);
    else if (op === "reload") {
      W().location.reload();
      await sleep(300);
      await waitFor(ready, "the page again");
      await sleep(700);
    } else if (op === "hash") {
      W().location.hash = a;
      await sleep(700);
    } else if (op === "back") {
      W().history.back();
      await sleep(700);
    } else if (op === "forward") {
      W().history.forward();
      await sleep(700);
    } else if (op === "scroll") {
      const el = D().querySelector(a);
      if (el) W().scrollTo(0, el.getBoundingClientRect().top + W().scrollY - 8);
      await sleep(400);
    } else if (op === "snap") out.snaps[a] = snap();
  }
  out.end = snap();
  document.getElementById("out").textContent = "RESULT " + JSON.stringify(out) + " END";
})().catch((e) => { out.error = String(e && e.message ? e.message : e); document.getElementById("out").textContent = "RESULT " + JSON.stringify(out) + " END"; });
</script>
"""


# ---------------------------------------------------------------------------------------------------------------
# the site over a build's data, and what to open in it


@pytest.fixture(scope="module", params=BUILDS)
def build(request):
    """(root to serve, core, the build's data dir, its name): site/ as it is in the working tree over that build's data."""
    b = built(request.param)
    with tempfile.TemporaryDirectory(prefix="rv-site-") as tmp:
        root = Path(tmp)
        for item in SITE.iterdir():
            (root / item.name).symlink_to(item)
        (root / "data").symlink_to(b / "data")
        (root / "__rvh.html").write_text(HARNESS, "utf-8")
        yield root, load_core(b), b / "data", request.param


def has_index(data: Path) -> bool:
    return (data / "rv").is_dir() and any((data / "rv").glob("r*.json"))


def index_of(data: Path, r: int) -> dict:
    return json.loads((data / "rv" / f"r{r:06d}.json").read_text("utf-8"))


def views(core: dict, data: Path) -> list[int]:
    listed = core["meta"].get("round_views")
    rounds = listed if isinstance(listed, list) else [r["round"] for r in core["rounds"]]
    return [r for r in rounds if (data / "rv" / f"r{r:06d}.json").exists()]


def crowned_round(core: dict, data: Path) -> int:
    rows = {r["round"]: r for r in core["rounds"]}
    ok = [r for r in views(core, data) if rows.get(r, {}).get("outcome") == "applied" and index_of(data, r).get("file")]
    if not ok:
        pytest.skip("no crowned round with a published file has an index")
    return 183 if 183 in ok else max(ok)


def held_round(core: dict, data: Path) -> int:
    rows = {r["round"]: r for r in core["rounds"]}
    ok = [r for r in views(core, data) if rows.get(r, {}).get("outcome") not in ("applied", "no_decision") and index_of(data, r).get("challengers")]
    if not ok:
        pytest.skip("no round with an index and no crown")
    return 185 if 185 in ok else max(ok)


def needs_index(data: Path, name: str) -> None:
    if not has_index(data):
        pytest.skip(f"{name} has no round indexes (data/rv/)")


def fresh(url: str, width: int = 1400, height: int = 4000, budget_ms: int = 9000) -> Page:
    """tests.test_pages_dom.dump in a profile of its own, so no earlier run's remembered choices (localStorage) leak in"""
    with tempfile.TemporaryDirectory(prefix="rv-profile-") as prof:
        out = subprocess.run(
            [str(SHELL), "--headless", "--no-sandbox", "--disable-gpu", f"--user-data-dir={prof}", f"--window-size={width},{height}",
             f"--virtual-time-budget={budget_ms}", "--enable-logging=stderr", "--v=0", "--dump-dom", url],
            capture_output=True, text=True, timeout=180)
    assert out.returncode == 0, f"{url}: the headless shell exited {out.returncode}: {out.stderr[-400:]}"
    return Page(url, out.stdout, [ln for ln in out.stderr.splitlines() if ":CONSOLE" in ln and "fonts.g" not in ln])


def page_of(root: Path, query: str, hash_: str = "", height: int = 4000) -> Page:
    with Served(root) as s:
        return fresh(s.url(query, hash_), height=height)


def pages_of(root: Path, urls: dict[str, tuple[str, str]]) -> dict[str, Page]:
    with Served(root) as s:
        with ThreadPoolExecutor(max_workers=6) as ex:
            got = ex.map(lambda qh: fresh(s.url(qh[0], qh[1])), urls.values())
            return dict(zip(urls, got))


def harness(root: Path, address: str, steps: list | None = None, budget_ms: int = 60000, w: int = 1400) -> dict:
    """run the iframe harness on an address of the app; returns what it wrote (its snaps and the state at the end)"""
    q = f"u={quote(address, safe='')}&w={w}&steps={quote(json.dumps(steps or []), safe='')}"
    with Served(root) as s:
        port = s.server.server_address[1]
        page = fresh(f"http://127.0.0.1:{port}/__rvh.html?{q}", width=w + 100, height=1100, budget_ms=budget_ms)
    m = re.search(r"RESULT (\{.*?\}) END</pre>", html.unescape(page.dom), re.S)
    assert m, f"the harness did not finish: {page.dom[-400:]}"
    out = json.loads(m.group(1))
    assert "error" not in out, out
    out["console"] = page.console
    return out


def text_of(node) -> str:
    return node.text() if node is not None else ""


def cls(n, name: str) -> bool:
    return name in n.classes


def signed(v: str) -> float:
    return float(v.replace(MINUS, "-").replace("+", "").replace("= ", ""))


def scored(ix: dict) -> int:
    return len([q for q in ix["questions"] if not q.get("easy")])


def file_questions(ix: dict) -> list[dict]:
    """the questions of this test the winner's file trained on (their own rows), easy-check ones included"""
    return [q for q in ix["questions"] if (q.get("file") or {}).get("rows")]


def node_json(core: dict, r: int) -> str:
    """readings.roundOutcome(core, r), worked out by the page's own module under node"""
    if shutil.which("node") is None:
        pytest.skip("node not installed")
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as fh:
        json.dump(core, fh)
    js = f"import {{ roundOutcome }} from {json.dumps((SITE / 'js' / 'readings.js').as_uri())}; import {{ readFileSync }} from 'node:fs'; console.log(JSON.stringify(roundOutcome(JSON.parse(readFileSync({json.dumps(fh.name)}, 'utf8')), {r})));"
    res = subprocess.run(["node", "--input-type=module", "-e", js], capture_output=True, text=True, timeout=60)
    Path(fh.name).unlink()
    assert res.returncode == 0, res.stderr[-400:]
    return res.stdout


_WORDS: dict | None = None


def h2h_words() -> dict:
    """the six class names and the three pair headings (roles.js H2H, H2H_PAIR) and the head-to-head chips (rvdata.js
    PRESETS), as the page's own modules give them under node"""
    global _WORDS
    if _WORDS is None:
        if shutil.which("node") is None:
            pytest.skip("node not installed")
        js = (f"import {{ H2H, H2H_PAIR }} from {json.dumps((SITE / 'js' / 'roles.js').as_uri())}; import {{ PRESETS }} from {json.dumps((SITE / 'js' / 'rvdata.js').as_uri())}; "
              "console.log(JSON.stringify({ labels: H2H.map((c) => c.label), pairs: H2H_PAIR, presets: Object.fromEntries(PRESETS.map((p) => [p.id, p.label])) }));")
        res = subprocess.run(["node", "--input-type=module", "-e", js], capture_output=True, text=True, timeout=60)
        assert res.returncode == 0, res.stderr[-400:]
        _WORDS = json.loads(res.stdout)
    return _WORDS


def fold_lines(page: Page) -> dict[str, str]:
    """the line of each fold-out: name -> the rest"""
    out = {}
    for line in page.root.find(lambda n: cls(n, "rv-fo-line")):
        name = text_of(line.first(lambda n: cls(n, "rv-fo-name")))
        out[name] = text_of(line.first(lambda n: cls(n, "rv-fo-read")))
    return out


# ---------------------------------------------------------------------------------------------------------------
# the page as it loads


def test_a_crowned_round_reads_and_counts_like_its_index(build) -> None:
    root, core, data, name = build
    needs_index(data, name)
    r = crowned_round(core, data)
    ix = index_of(data, r)
    ch = next(c for c in ix["challengers"] if c["uid"] == ix["default_uid"])
    page = page_of(root, f"?page=round&round={r}&nopoll=1")
    assert not page.errors(), page.errors()
    head = page.root.first(lambda n: "data-headline" in n.attrs)
    out = json.loads(node_json(core, r))
    assert text_of(head) == out["line"], (text_of(head), out["line"])

    rows = page.root.first(lambda n: cls(n, "rv-entries"))
    trs = [tr for tr in rows.iter("tr") if tr.first(lambda n: n.tag == "td")]
    assert len(trs) == len([e for e in core["entries"] if e["round"] == r])
    on = page.root.find(lambda n: cls(n, "rv-cmp") and cls(n, "is-on"))
    assert len(on) == 1 and on[0].text() == "compared below"

    cells = {n.attrs["data-c"]: n for n in page.root.iter("button") if n.attrs.get("data-act") == "cell" and n.attrs.get("data-g") == ""}
    counts = {c: int(text_of(cells[c].first(lambda n: cls(n, "rv-big"))).replace(",", "")) for c in CLASSES}
    want = {c: ch["summary"]["counts"].get(c, 0) for c in CLASSES}
    assert counts == want, (counts, want)
    shown = [signed(text_of(cells[c].first(lambda n: cls(n, "rv-points")))) for c in CLASSES]
    total = signed(text_of(page.root.first(lambda n: cls(n, "rv-points") and cls(n, "sum"))))
    gain = next(e for e in core["entries"] if e["round"] == r and e["uid"] == ch["uid"])["est"]["delta"]
    assert round(sum(shown), 1) == total, (shown, total)
    assert total == round(gain * 100, 1), (total, gain)
    assert text_of(page.root.first(lambda n: cls(n, "rv-count") and "aria-live" in n.attrs)) == f"{ch['summary']['n']:,} questions"


def test_the_fold_outs(build) -> None:
    root, core, data, name = build
    needs_index(data, name)
    r = crowned_round(core, data)
    ix = index_of(data, r)
    batch = next(b for b in core["batches"] if b["round"] == r)
    held = held_round(core, data)
    hix = index_of(data, held)
    pages = pages_of(root, {"plain": (f"?page=round&round={r}&nopoll=1", ""), "q": (f"?page=round&round={r}&nopoll=1", f"#rv?q={file_questions(ix)[0]['qid']}"), "held": (f"?page=round&round={held}&nopoll=1", "")})
    plain = pages["plain"]
    qfold = plain.root.first(lambda n: n.tag == "details" and cls(n, "rv-qfold"))
    ffold = plain.root.first(lambda n: n.tag == "details" and cls(n, "rf-file"))
    assert qfold is not None and "open" in qfold.attrs, "a fresh viewer does not see the questions open"
    assert qfold.first(lambda n: cls(n, "rv-r")) is not None, "the open questions have no rows"
    assert ffold is not None and "open" not in ffold.attrs, "a fresh viewer sees the training file open"
    lines = fold_lines(plain)
    f = ix["file"]
    here = f.get("in_test", 0) + f.get("in_easy", 0)
    limits = "within every limit" if "within every limit" in lines["What the winner trained on"] else "over a limit"
    assert lines["What the winner trained on"].startswith(f"{batch['n_prompts']:,} questions, {batch['n_rows']:,} rows · {limits}"), lines
    tail = lines["What the winner trained on"].split(" · average difficulty ")[0]  # the file's difficulty, when core has it, comes last
    assert tail.endswith(f" · {here:,} in this test"), lines
    trained = len(file_questions(ix))
    assert lines["Every test question, side by side"] == f"{scored(ix):,} questions · defending model against Winner uid {ix['default_uid']} · {trained:,} trained on", lines
    qfold = pages["q"].root.first(lambda n: n.tag == "details" and cls(n, "rv-qfold"))
    assert qfold is not None and "open" in qfold.attrs, "#rv?q=... does not open the questions"
    held_lines = fold_lines(pages["held"])
    assert held_lines.get("", "").startswith("No training file to show: "), held_lines
    best = next(c for c in hix["challengers"] if c.get("best"))
    assert held_lines["Every test question, side by side"] == f"{scored(hix):,} questions · defending model against Entry uid {best['uid']}", held_lines


def test_the_file_filter_and_a_cell(build) -> None:
    root, core, data, name = build
    needs_index(data, name)
    r = crowned_round(core, data)
    ix = index_of(data, r)
    pages = pages_of(root, {"file": (f"?page=round&round={r}&nopoll=1", "#rv?is=file"), "old": (f"?page=round&round={r}&nopoll=1", "#rv?g=file"), "cell": (f"?page=round&round={r}&nopoll=1", "#rv?c=gained&g=file")})
    for k in ("file", "old"):
        page = pages[k]
        assert not page.errors(), page.errors()
        rows = page.root.find(lambda n: cls(n, "rv-r"))
        assert len(rows) == len(file_questions(ix)), (k, len(rows), len(file_questions(ix)))
        assert all(text_of(row.first(lambda n: cls(n, "rv-c-tr"))) for row in rows), "a row of the file has no training cell"
    cell = next(n for n in pages["file"].root.iter("button") if n.attrs.get("data-act") == "cell" and n.attrs.get("data-g") == "file" and n.attrs.get("data-c") == "gained")
    n = int(cell.text())
    got = pages["cell"].root.find(lambda x: cls(x, "rv-r"))
    assert len(got) == n, (len(got), n)
    assert text_of(pages["cell"].root.first(lambda x: cls(x, "rv-count") and "aria-live" in x.attrs)).startswith(f"{n} of ")


def test_another_entry_as_the_challenger(build) -> None:
    root, core, data, name = build
    needs_index(data, name)
    r = crowned_round(core, data)
    ix = index_of(data, r)
    other = next((c for c in ix["challengers"] if c["uid"] != ix["default_uid"]), None)
    if other is None:
        pytest.skip("the round has one entry")
    page = page_of(root, f"?page=round&round={r}&nopoll=1", f"#rv?vs={other['uid']}")
    assert not page.errors(), page.errors()
    assert text_of(page.root.first(lambda n: n.tag == "div" and cls(n, "rv-h-ch"))).startswith(f"Entry uid {other['uid']}")
    cells = {n.attrs["data-c"]: n for n in page.root.iter("button") if n.attrs.get("data-act") == "cell" and n.attrs.get("data-g") == ""}
    counts = {c: int(text_of(cells[c].first(lambda n: cls(n, "rv-big"))).replace(",", "")) for c in CLASSES}
    assert counts == {c: other["summary"]["counts"].get(c, 0) for c in CLASSES}
    assert page.root.first(lambda n: cls(n, "rv-h-tr") or cls(n, "rv-c-tr")) is None, "a training column for an entry that is not the winner"
    on = page.root.find(lambda n: cls(n, "rv-cmp") and cls(n, "is-on"))
    assert len(on) == 1


def test_a_round_with_no_crown(build) -> None:
    root, core, data, name = build
    needs_index(data, name)
    r = held_round(core, data)
    ix = index_of(data, r)
    best = next(c for c in ix["challengers"] if c.get("best"))
    page = page_of(root, f"?page=round&round={r}&nopoll=1")
    assert not page.errors(), page.errors()
    assert text_of(page.root.first(lambda n: n.tag == "div" and cls(n, "rv-h-ch"))).startswith(f"Entry uid {best['uid']}")
    assert fold_lines(page).get("", "").startswith("No training file to show: ")


def test_a_round_with_no_index(build) -> None:
    root, core, data, _ = build
    have = set(views(core, data))
    gone = [r for r in core["rounds"] if r["round"] not in have]
    if not gone:
        pytest.skip("every round has an index")
    row = next((r for r in gone if r.get("outcome") == "no_decision"), gone[-1])
    page = page_of(root, f"?page=round&round={row['round']}&nopoll=1")
    assert not page.errors(), page.errors()
    sec = page.root.first(lambda n: n.attrs.get("id") == "roundview")
    text = text_of(sec.first(lambda n: cls(n, "rv-plain")))
    if row.get("outcome") == "no_decision":
        assert text == f"Round {row['round']} reached no decision, so there is nothing to compare.", text
    else:
        assert "nothing to compare" in text and len(text) < 120, text
    assert sec.first(lambda n: cls(n, "rv-qt")) is None


def test_old_addresses_land_in_the_new_form(build) -> None:
    root, core, data, name = build
    needs_index(data, name)
    r = crowned_round(core, data)
    flagged = sorted((f["round"], f["uid"]) for f in core.get("flagged_entries") or [])
    er, eu = (176, 243) if (176, 243) in flagged else flagged[-1]
    cases = {  # address -> (query parts it must land with, its hash)
        f"?page=entry&nopoll=1#entry?round={er}&uid={eu}": ({"page": "round", "round": str(er)}, f"#rv?vs={eu}"),
        f"?nopoll=1#entry?round={er}&uid={eu}": ({"page": "round", "round": str(er)}, f"#rv?vs={eu}"),
        f"?page=round&round={r}&nopoll=1#examples?round={r}&kind=train": ({"page": "round", "round": str(r)}, "#rv?is=file"),
        f"?page=examples&nopoll=1#examples?round={r}&kind=test": ({"page": "round", "round": str(r)}, ""),
        f"?only=examples&nopoll=1#examples?round={r}&kind=train": ({"only": "examples", "round": str(r)}, "#rv?is=file"),
    }
    with ThreadPoolExecutor(max_workers=5) as ex:
        got = dict(zip(cases, ex.map(lambda a: harness(root, f"/index.html{a}"), cases)))
    errs = []
    for addr, (parts, hash_) in cases.items():
        o = got[addr]["end"]
        u = urlparse(o["href"])
        q = {k: v[0] for k, v in parse_qs(u.query).items()}
        if any(q.get(k) != v for k, v in parts.items()):
            errs.append(f"{addr}: landed on {o['href']}")
        if (f"#{u.fragment}" if u.fragment else "") != hash_:
            errs.append(f"{addr}: hash {u.fragment!r}, expected {hash_!r}")
        if o["page"] != "round" or o["old"] or o["errors"] or got[addr]["console"]:
            errs.append(f"{addr}: page {o['page']}, old markup {o['old']}, errors {o['errors']}, console {got[addr]['console'][:2]}")
    assert not errs, "\n".join(errs)


def test_entry_links_have_the_new_form(build) -> None:
    root, core, data, _ = build
    page = page_of(root, "?page=exploits&nopoll=1", height=2000)
    assert not page.errors(), page.errors()
    hrefs = [a.attrs.get("href", "") for a in page.root.iter("a")]
    assert not [h for h in hrefs if h.startswith(("#entry?", "#examples?")) or "page=entry" in h], "an old record link"
    if core.get("flagged_entries"):
        new = [h for h in hrefs if re.match(r"^\?page=round&round=\d+(&nopoll=1)?#rv\?vs=\d+$", h)]
        assert new, "the Exploits page links no entry as ?page=round&round=R#rv?vs=U"


def test_the_top_bar_names_the_latest_round(build) -> None:
    root, core, data, _ = build
    latest = core["meta"]["latest_round"]
    page = page_of(root, f"?page=round&round={latest}&nopoll=1", height=1200)
    assert not page.errors(), page.errors()
    a = page.root.first(lambda n: n.tag == "a" and cls(n, "nav-latest"))
    assert a is not None and a.text() == f"Latest round · {latest}", text_of(a)
    assert a.attrs["href"].startswith(f"?page=round&round={latest}"), a.attrs["href"]
    assert a.attrs.get("aria-current") == "page"
    rounds = page.root.first(lambda n: n.tag == "a" and n.text() == "Rounds" and n.attrs.get("href", "").startswith("?page=rounds"))
    assert rounds is not None and "aria-current" not in rounds.attrs
    with Served(root) as s:
        port = s.server.server_address[1]
        js = "[...document.querySelectorAll('#pages a, #brand, #theme-slot button')].map((a) => { const r = a.getBoundingClientRect(); return [a.textContent.trim(), r.left, r.right, r.width]; })"
        probe = f"""<!doctype html><meta charset="utf-8"><iframe id="f" style="width:400px;height:900px;border:0"></iframe><pre id="out"></pre><script>
const f = document.getElementById("f"); f.src = "/index.html?page=round&round={latest}&nopoll=1";
(async () => {{ for (let i = 0; i < 200; i++) {{ await new Promise((r) => setTimeout(r, 50)); const d = f.contentDocument; if (d && d.querySelector(".nav-latest")) break; }}
await new Promise((r) => setTimeout(r, 400)); const D = f.contentDocument, W = f.contentWindow;
document.getElementById("out").textContent = "RESULT " + JSON.stringify({{ sw: D.documentElement.scrollWidth, vw: W.innerWidth, links: (() => {{ const document = D; return {js}; }})() }}) + " END"; }})();
</script>"""
        (root / "__bar.html").write_text(probe, "utf-8")
        got = fresh(f"http://127.0.0.1:{port}/__bar.html", width=500, height=1000)
    m = re.search(r"RESULT (\{.*?\}) END", html.unescape(got.dom), re.S)
    bar = json.loads(m.group(1))
    assert bar["sw"] <= 400, bar["sw"]
    hidden = [t for t, left, right, w in bar["links"] if left < 0 or right > bar["vw"] or w <= 0]
    assert not hidden, f"top-bar items out of view at 400 px: {hidden}"
    assert any(t.startswith("Latest round") for t, *_ in bar["links"])


# ---------------------------------------------------------------------------------------------------------------
# the page in use


def test_compare_history_and_keys(build) -> None:
    root, core, data, name = build
    needs_index(data, name)
    r = crowned_round(core, data)
    ix = index_of(data, r)
    other = next((c for c in ix["challengers"] if c["uid"] != ix["default_uid"]), None)
    base = f"/index.html?page=round&round={r}&nopoll=1"
    n_file = len([q for q in file_questions(ix) if not q.get("easy")])
    jobs = {
        "history": (base, [["snap", "start"], ["hash", "#rv?is=file"], ["snap", "pushed"], ["back"], ["snap", "back"], ["forward"], ["snap", "forward"]]),
        "keys": (f"{base}#rv?is=file", [["scroll", ".rv-qfold"], ["key", "j"], ["snap", "j"], ["key", "Enter"], ["wait", 300], ["snap", "enter"], ["key", "j"], ["wait", 300], ["snap", "j open"], ["key", "Escape"], ["snap", "esc"], ["key", "/"], ["snap", "find"]]),
    }
    if other is not None:
        jobs["compare"] = (base, [["scroll", ".rv-gain"], ["snap", "before"], ["click", ".rv-entries tbody tr a.rv-cmp", None], ["wait", 300], ["snap", "after"]])
    with ThreadPoolExecutor(max_workers=3) as ex:
        got = dict(zip(jobs, ex.map(lambda j: harness(root, j[0], j[1]), jobs.values())))
    if other is not None:
        snaps = got["compare"]["snaps"]
        after = snaps["after"]
        assert re.search(r"#rv\?vs=\d+$", after["href"]), after["href"]
        assert after["head"] and after["head"].startswith("Entry uid "), after["head"]
        assert abs(after["y"] - snaps["before"]["y"]) <= 2, (snaps["before"]["y"], after["y"])
        assert not got["compare"]["console"], got["compare"]["console"]
    st = got["history"]["snaps"]
    assert st["pushed"]["href"].endswith("#rv?is=file") and st["pushed"]["count"].startswith(f"{n_file} of"), st["pushed"]
    assert "#rv" not in st["back"]["href"] and " of " not in st["back"]["count"], st["back"]
    assert st["forward"]["href"].endswith("#rv?is=file") and " of " in st["forward"]["count"], st["forward"]
    ks = got["keys"]["snaps"]
    assert ks["j"]["sel"] and not ks["j"]["open"], ks["j"]
    assert ks["enter"]["open"] == ks["j"]["sel"] and "q=" in ks["enter"]["href"], ks["enter"]
    assert ks["j open"]["open"] and ks["j open"]["open"] != ks["enter"]["open"], ks["j open"]
    assert ks["enter"]["openTop"] is not None and abs(ks["j open"]["openTop"] - ks["enter"]["openTop"]) <= 2, (ks["enter"]["openTop"], ks["j open"]["openTop"])
    assert ks["esc"]["open"] is None and "q=" not in ks["esc"]["href"], ks["esc"]
    assert ks["find"]["find"], "/ did not focus Find"
    assert not got["keys"]["console"], got["keys"]["console"]


def test_the_counts_and_the_chips_are_one_filter(build) -> None:
    root, core, data, name = build
    needs_index(data, name)
    WON = h2h_words()["presets"]["gained"]  # noqa: N806
    r = crowned_round(core, data)
    ix = index_of(data, r)
    ch = next(c for c in ix["challengers"] if c["uid"] == ix["default_uid"])
    base = f"/index.html?page=round&round={r}&nopoll=1"
    jobs = {
        # a count opens the questions filtered, and the open fold-out is remembered on reload
        "count": (base, [["snap", "start"], ["click", ".rv-ct button[data-act=cell][data-g=''][data-c=gained]"], ["snap", "cell"], ["reload"], ["snap", "reloaded"]]),
        # a viewer who closes the questions finds them closed again; a link to a question opens them without changing that
        "closed": (base, [["click", "details.rv-qfold > summary"], ["snap", "closed"], ["reload"], ["snap", "reloaded"], ["hash", "#rv?q=QID"], ["snap", "linked"]]),
        # a Head to head chip sets what the Won column sets; Remove all clears both
        "preset": (base, [["click", ".rv-tools .rv-ch", WON], ["snap", "preset"], ["click", ".rv-tools .rv-clear"], ["snap", "cleared"], ["click", ".rv-ct button[data-act=col][data-c=gained]"], ["snap", "column"]]),
        # each chip shows what it filters to: the counts before the click, the list after
        "chips": (f"{base}#rv?is=disagree", [["snap", "start"], ["click", ".rv-tools .rv-ch", "both wrong"], ["snap", "dm0"], ["click", ".rv-tools .rv-ch", "0 to 20%"], ["snap", "low"]]),
        # the filters round-trip through the address; history sorts
        "address": (f"{base}#rv?dm=1&ch=1&src=miner&before=mid&sort=easiest", [["snap", "loaded"]]),
    }
    first = ix["questions"][0]["qid"]
    jobs["closed"] = (jobs["closed"][0], [[op, *(x.replace("QID", first) if isinstance(x, str) else x for x in rest)] for op, *rest in jobs["closed"][1]])
    with ThreadPoolExecutor(max_workers=5) as ex:
        got = dict(zip(jobs, ex.map(lambda j: harness(root, j[0], j[1]), jobs.values())))
    for k, o in got.items():
        assert not o["console"], (k, o["console"][:2])
    s = got["count"]["snaps"]
    assert [f["open"] for f in s["start"]["folds"]] == [False, True], s["start"]["folds"]
    assert s["start"]["stored"] is None, s["start"]["stored"]
    q_open = [f["open"] for f in s["cell"]["folds"] if "rv-qfold" in f["cls"]]
    assert q_open == [True], s["cell"]["folds"]
    assert s["cell"]["stored"] is None, "a count stored a choice the viewer did not make"
    assert s["cell"]["count"] == f"{ch['summary']['counts']['gained']:,} of {ch['summary']['n']:,} questions", s["cell"]["count"]
    assert "dm=0&ch=1" in s["cell"]["href"], s["cell"]["href"]
    assert [f["open"] for f in s["reloaded"]["folds"] if "rv-qfold" in f["cls"]] == [True], "the questions did not stay open"

    s = got["closed"]["snaps"]
    q = lambda snap: [f["open"] for f in snap["folds"] if "rv-qfold" in f["cls"]]  # noqa: E731
    assert q(s["closed"]) == [False] and s["closed"]["stored"] == "closed", s["closed"]
    assert q(s["reloaded"]) == [False], "the questions the viewer closed opened again"
    assert q(s["linked"]) == [True] and s["linked"]["open"], "a link to a question did not open the questions"
    assert s["linked"]["stored"] == "closed", "a link overwrote the viewer's choice"

    s = got["preset"]["snaps"]
    assert "dm=0&ch=1" in s["preset"]["href"], s["preset"]["href"]
    assert "col:-:gained" in s["preset"]["pressed"], s["preset"]["pressed"]
    assert not s["cleared"]["pressed"] and not any(c["on"] for c in s["cleared"]["chips"]) and "#rv" not in s["cleared"]["href"], s["cleared"]
    assert "dm=0&ch=1" in s["column"]["href"] and any(c["on"] and c["t"] == WON for c in s["column"]["chips"]), s["column"]

    s = got["chips"]["snaps"]
    want = next(c["n"] for c in s["start"]["chips"] if c["t"] == "both wrong")
    assert s["dm0"]["count"].startswith(f"{want:,} of "), (want, s["dm0"]["count"])
    want = next(c["n"] for c in s["dm0"]["chips"] if c["t"] == "0 to 20%")
    assert s["low"]["count"].startswith(f"{want:,} of ") or (want == 0 and "No question" in json.dumps(s["low"])), (want, s["low"]["count"])
    shares = [int(t.split("%")[0]) for t in s["low"]["before"] if t and "%" in t]
    assert all(v < 20 for v in shares), shares

    s = got["address"]["snaps"]["loaded"]
    assert s["href"].endswith("#rv?dm=1&ch=1&src=miner&before=mid&sort=easiest"), s["href"]
    on = {c["t"] for c in s["chips"] if c["on"]}
    assert {"one right", "right", "20 to 80%"} <= on, on
    shares = [int(t.split("%")[0]) for t in s["before"] if t and "%" in t]
    assert shares == sorted(shares, reverse=True) and all(20 <= v < 80 for v in shares), shares


def test_no_training_file_says_why(build) -> None:
    """every uncrowned round's line gives its reason in the outcome's own words and numbers"""
    root, core, data, _ = build
    rows = sorted(core["rounds"], key=lambda r: r["round"])
    held = [r["round"] for r in rows if r.get("outcome") not in ("applied", "no_decision")]
    nodec = [r["round"] for r in rows if r.get("outcome") == "no_decision"]
    picks = sorted(set(held[-2:] + nodec))
    if not picks:
        pytest.skip("every round was crowned")
    pages = pages_of(root, {r: (f"?page=round&round={r}&nopoll=1", "") for r in picks})
    tail = ", and losing entries\u2019 files aren\u2019t published."
    errs = []
    for r in picks:
        page = pages[r]
        line = fold_lines(page).get("", "")
        dl = page.root.first(lambda n: n.tag == "dl" and cls(n, "rv-facts"))
        facts = {text_of(d.first(lambda n: n.tag == "dt")): text_of(d.first(lambda n: n.tag == "dd")) for d in (dl.iter("div") if dl is not None else [])}
        entries = [e for e in core["entries"] if e["round"] == r]
        if not entries:
            want = "No training file to show: no entry took part this round."
        elif "Why" in facts:
            why = facts["Why"].rstrip(".")
            want = f"No training file to show: {why[0].lower()}{why[1:]}{tail}"
        elif "Best entry" in facts:
            m = re.search(r"signal (\S+) against a bar of (\S+)", facts["Best entry"])
            assert m, facts["Best entry"]
            want = f"No training file to show: no entry cleared the crown bar this round (best signal {m.group(1)} against {m.group(2)}){tail}"
        else:
            want = None
        if want is not None and line != want:
            errs.append(f"round {r}: {line!r}, expected {want!r}")
        if page.errors():
            errs.append(f"round {r}: {page.errors()}")
    assert not errs, "\n".join(errs)


# ---------------------------------------------------------------------------------------------------------------
# by times trained before

Z95 = 1.959964
TB_LABEL = {0: "never", 1: "once", 2: "twice", 3: "three times or more"}
TB_WORDS = {1: "once, by a file", 2: "twice, by files", 3: "three times, by files", 4: "four times, by files", 5: "five times, by files"}


def bucket_of(ix: dict, ch: dict) -> dict[str, int | None]:
    """each scored question's count of times trained before, 0 to 3 (3 or more); None for a question of the winner's own
    file when the winner is the challenger, since that is shown apart"""
    own = ch.get("role") == "winner" and bool(ix.get("file"))
    return {q["qid"]: (None if own and (q.get("file") or {}).get("rows") else min(int(q.get("trained_before", 0)), 3)) for q in ix["questions"] if not q.get("easy")}


def rate(shares: list[float]) -> tuple[float, float, float, int]:
    """the mean of per-question shares with its 95% range (normal, clipped to 0 and 1), and how many questions"""
    n = len(shares)
    m = sum(shares) / n
    sd = (sum((v - m) ** 2 for v in shares) / (n - 1)) ** 0.5 if n > 1 else 0.0
    h = Z95 * sd / n**0.5
    return m, max(0.0, m - h), min(1.0, m + h), n


def defender_share(q: dict) -> float | None:
    """the defending model's share of passed answers on a question (an error or a missing answer left out)"""
    ls = [c for c in q.get("d", "") if c in "PFC"]
    return sum(c == "P" for c in ls) / len(ls) if ls else None


def fixed(v: float, digits: int = 1) -> str:
    """JavaScript's toFixed: the exact value of the double, a tie rounded away from zero (Python's format rounds it to even)"""
    return str(Decimal(v).quantize(Decimal(1).scaleb(-digits), rounding=ROUND_HALF_UP))


def pct1(v: float) -> str:
    return f"{fixed(v * 100)}%"


def sgn(v: float) -> str:
    """roundview.js signed(v, 1): a real minus, no sign on zero"""
    t = fixed(abs(v))
    return ("" if float(t) == 0 else "+" if v > 0 else MINUS) + t


def pts_range(g: float, se: float) -> str:
    return f"{sgn((g - 1.96 * se) * 100)} to {sgn((g + 1.96 * se) * 100)}"


def rate_text(r: dict) -> str:
    return f"{pct1(r['value'])} ({fixed(r['lo'] * 100)} to {fixed(r['hi'] * 100)})"


def trained_round(core: dict, data: Path) -> tuple[int, dict, dict]:
    """183 (else the latest crowned round) whose winner has its rates by times trained before: (round, index, winner)"""
    vs = views(core, data)
    for r in ([183] if 183 in vs else []) + sorted(vs, reverse=True):
        ix = index_of(data, r)
        w = next((c for c in ix.get("challengers", []) if c.get("role") == "winner" and c.get("trained")), None)
        if w and ix.get("file") and any(q.get("trained_before") for q in ix["questions"]):
            return r, ix, w
    pytest.skip("no crowned round's index has times trained before")


ROUND = [0]  # the round the readings name, set by the test that reads them


def gain_of(qs: list[dict], letters: str) -> float | None:
    """the validator's gain on these questions: per question the challenger's pass minus the defending model's mean pass, by
    the question's weight, over the questions with every letter there"""
    num = den = 0.0
    for q in qs:
        pos = q.get("pos", -1)
        c = letters[pos] if 0 <= pos < len(letters) else ""
        d = q.get("d", "")
        if not c or c == "-" or not d or "-" in d:
            continue
        w = q.get("w", 1.0)
        num += w * ((1.0 if c == "P" else 0.0) - sum(x == "P" for x in d) / len(d))
        den += w
    return num / den if den else None


def name_of(ch: dict) -> str:
    return f"{'Winner' if ch.get('role') == 'winner' else 'Entry'} uid {ch['uid']}"


def vs_reading(ch: dict) -> str:
    """figure 2's reading, from the index: the gain untrained against trained (at least once; else once), and the verdict"""
    t = {b["times"]: b for b in ch["trained"]}
    never = t[0]
    other, word = (ch["trained_any"], "trained") if ch.get("trained_any") else (t.get(1), "trained once")
    d = other["gain"] - never["gain"]
    sd = (other["gain_se"] ** 2 + never["gain_se"] ** 2) ** 0.5
    verdict = "no real difference" if abs(d) <= 2 * sd else "more on trained questions" if d > 0 else "less on trained questions"
    return f"Round {ROUND[0]}, {name_of(ch)}: {sgn(never['gain'] * 100)} points untrained · {sgn(other['gain'] * 100)} points {word}; {verdict}"


def stick_reading(ch: dict) -> str | None:
    """figure 1's reading, from the index: once and twice with 20 or more questions with a record, before → now (change)"""
    parts = []
    for b in sorted(ch["trained"], key=lambda b: b["times"]):
        p = b.get("paired") or {}
        if b["times"] in (1, 2) and p.get("n", 0) >= 20:
            word = {1: "once", 2: "twice"}[b["times"]]
            lift = b["lift"] if b.get("lift") is not None else p["now"] - p["before"]
            parts.append(f"trained {word} {pct1(p['before'])} → {pct1(p['now'])} ({sgn(lift * 100)} points)")
    never = next((b for b in ch["trained"] if b["times"] == 0), {})
    if parts and never.get("paired"):
        parts.append(f"never trained {pct1(never['paired']['now'])}")
    return f"Round {ROUND[0]}, pass rates: {' · '.join(parts)}" if parts else None


def text_outside(node, skip: str) -> str:
    """the text of a node, leaving out every part with the class `skip`"""
    out = []
    for k in node.kids:
        if isinstance(k, str):
            out.append(k)
        elif not cls(k, skip) and k.tag not in ("script", "style"):
            out.append(text_outside(k, skip))
    return " ".join(" ".join(out).split())


def order_of(page: Page) -> list[str]:
    """the classes of every element in document order, to check what comes before what"""
    return [" ".join(sorted(n.classes)) for n in page.root.iter()]


def test_two_trained_figures(build) -> None:
    root, core, data, name = build
    needs_index(data, name)
    r, ix, w = trained_round(core, data)
    ROUND[0] = r
    page = page_of(root, f"?page=round&round={r}&nopoll=1", height=6000)
    assert not page.errors() and not page.console, (page.errors(), page.console[:2])
    buckets = bucket_of(ix, w)
    qs = {q["qid"]: q for q in ix["questions"]}
    given = {b["times"]: b for b in w["trained"]}
    # figure 2: the gains of the reading, recomputed here from the letters and the weights, then the reading itself
    never = [qs[qid] for qid, b in buckets.items() if b == 0]
    trained = [qs[qid] for qid, b in buckets.items() if b]
    assert abs(gain_of(never, w["letters"]) - given[0]["gain"]) < 1e-9, (gain_of(never, w["letters"]), given[0]["gain"])
    if w.get("trained_any"):
        assert abs(gain_of(trained, w["letters"]) - w["trained_any"]["gain"]) < 1e-9 and w["trained_any"]["n"] == len(trained)
    vs = page.root.first(lambda n: n.tag == "figure" and cls(n, "rv-vs"))
    assert vs is not None and text_of(vs.first(lambda n: cls(n, "ui-fig-name"))).startswith("Challenger on trained vs untrained")
    assert text_of(vs.first(lambda n: cls(n, "ui-fig-reading"))) == vs_reading(w), (text_of(vs.first(lambda n: cls(n, "ui-fig-reading"))), vs_reading(w))
    ticks = {n.attrs.get("data-tb"): n for n in vs.find(lambda n: n.tag == "button" and cls(n, "rv-tb-tick"))}
    nums = lambda n: int(re.sub(r"\D", "", text_of(n.first(lambda m: cls(m, "rv-tb-n")))))  # noqa: E731
    # n under a count is the questions drawn: those with a record when the index has them, else all of its questions
    paired = any(b.get("paired") for b in w["trained"])
    drawn = lambda b: ((b.get("paired") or {}).get("n", 0) if paired else b.get("n", 0))  # noqa: E731
    assert [nums(ticks[str(t)]) for t in range(4)] == [drawn(given.get(t, {})) for t in range(4)]
    if not paired:
        assert [nums(ticks[str(t)]) for t in range(4)] == [sum(1 for b in buckets.values() if b == t) for t in range(4)]
    assert nums(ticks["file"]) == drawn(w["trained_file"]) and w["trained_file"]["n"] == sum(1 for b in buckets.values() if b is None)
    assert all(text_of(n.first(lambda m: cls(m, "rv-tb-n"))).startswith("n = ") for n in ticks.values())
    assert "number of test questions in each group" in text_of(vs)
    # the names are in the key above the plot, never on it; the challenger only when its own rate over the same questions
    # is there (never one rate over other questions)
    key = text_of(vs.first(lambda n: cls(n, "ui-legend")))
    has_ch = (not paired) or any(isinstance((b.get("paired") or {}).get("challenger"), (int, float)) for b in w["trained"])
    assert "Defending model" in key and (name_of(w) in key) == has_ch, (key, has_ch)
    svg_text = [text_of(n) for n in vs.find(lambda n: n.tag == "text")]
    assert all(re.fullmatch(r"\d+%", t) for t in svg_text), f"words on the plot: {svg_text}"
    first = page.root.first(lambda n: cls(n, "rv-tb-first"))
    fm = given[0].get("first_met") or 0
    if paired and fm:
        assert text_of(first) == f"{fm:,} questions the model had not met before are left out of both charts.", text_of(first)
    else:
        assert first is None, text_of(first)
    # figure 1: before → now over the same questions, when the index has them
    stick = page.root.first(lambda n: n.tag == "figure" and cls(n, "rv-stick"))
    has_paired = any(b.get("paired") for b in w["trained"])
    assert (stick is not None) == has_paired, "figure 1 drawn without its paired rates, or missing with them"
    if has_paired:
        for b in w["trained"]:
            if b.get("paired") and b.get("lift") is not None:
                assert abs(b["paired"]["now"] - b["paired"]["before"] - b["lift"]) < 1e-9, b
        assert text_of(stick.first(lambda n: cls(n, "ui-fig-name"))).startswith("Does training stick?")
        assert text_of(stick.first(lambda n: cls(n, "ui-fig-reading"))) == (stick_reading(w) or ""), (text_of(stick.first(lambda n: cls(n, "ui-fig-reading"))), stick_reading(w))
        sticks = {n.attrs.get("data-tb"): n for n in stick.find(lambda n: n.tag == "button" and cls(n, "rv-tb-tick"))}
        for t, b in sticks.items():
            assert nums(b) == given[int(t)]["paired"]["n"], (t, nums(b))
        if given[0].get("paired"):
            assert f"never trained {pct1(given[0]['paired']['now'])}" in text_of(stick.first(lambda n: cls(n, "ui-fig-reading"))), "the line for scale is not the never-trained questions with a record"
        key = text_of(stick.first(lambda n: cls(n, "ui-legend")))
        assert all(k in key for k in ("before the first training", "now")), key
        svg_text = [text_of(n) for n in stick.find(lambda n: n.tag == "text")]
        assert all(re.fullmatch(r"\d+%", t) for t in svg_text), f"words on the plot: {svg_text}"
    # what happened in the round is drawn as plain values: ranges only in the tables of "How it is measured"
    for part in page.root.find(lambda n: cls(n, "rv-gain") or cls(n, "rv-folds")):
        assert "95% range" not in text_outside(part, "ui-how") and " range " not in f" {text_outside(part, 'ui-how')} ", "a range outside the tables"
    assert page.root.first(lambda n: cls(n, "rf-whisk")) is None, "the file's gains still draw ranges"
    # the order of the block: the count, its folds and the easy-check line, then the two figures, then the grid
    seq = order_of(page)
    at = lambda c: next(i for i, x in enumerate(seq) if c in x.split())  # noqa: E731
    assert at("rv-ct") < at("rv-sub") < at("rv-easy") < at("rv-tb2") < at("rv-tbg") if "rv-tbg" in " ".join(seq) else at("rv-ct") < at("rv-easy") < at("rv-tb2")
    # an opened fold repeats the count's column heads
    for fold in page.root.find(lambda n: n.tag == "details" and cls(n, "rv-sub")):
        heads = fold.first(lambda n: cls(n, "rv-ct-heads"))
        assert heads is not None and all(w_ in text_of(heads) for w_ in [*h2h_words()["labels"], "Questions"]), text_of(heads)


def test_two_trained_figures_verdict_both_ways(build) -> None:
    """the reading's verdict follows the rule (two standard errors of the difference), and figure 1 needs its paired rates"""
    root, core, data, name = build
    needs_index(data, name)
    r, ix, w = trained_round(core, data)
    ROUND[0] = r
    chs = [c for c in ix["challengers"] if c.get("trained")]
    if len(chs) < 4:
        pytest.skip("the round has too few entries with times trained before for this test")
    want = {}
    for c, kind in zip(chs, ("same", "more", "less", "nopair")):
        t = {b["times"]: b for b in c["trained"]}
        never = t[0]
        base = dict(c.get("trained_any") or t[1])
        base["times"] = -3
        sd = (base["gain_se"] ** 2 + never["gain_se"] ** 2) ** 0.5
        base["gain"] = never["gain"] + {"same": 0.5 * sd, "more": 3 * sd, "less": -3 * sd, "nopair": 0.0}[kind]
        c["trained_any"] = base
        if kind == "nopair":
            for b in c["trained"]:
                b.pop("paired", None)
        want[c["uid"]] = (kind, vs_reading(c))
    with tempfile.TemporaryDirectory(prefix="rv-v6-") as tmp:
        t = Path(tmp)
        for item in SITE.iterdir():
            (t / item.name).symlink_to(item)
        (t / "data" / "rv").mkdir(parents=True)
        for item in data.iterdir():
            if item.name != "rv":
                (t / "data" / item.name).symlink_to(item)
        for f in (data / "rv").iterdir():
            if f.name != f"r{r:06d}.json":
                (t / "data" / "rv" / f.name).symlink_to(f)
        (t / "data" / "rv" / f"r{r:06d}.json").write_text(json.dumps(ix), "utf-8")
        pages = pages_of(t, {uid: (f"?page=round&round={r}&nopoll=1", f"#rv?vs={uid}") for uid in want})
    words = {"same": "no real difference", "more": "more on trained questions", "less": "less on trained questions"}
    for uid, (kind, reading) in want.items():
        page = pages[uid]
        assert not page.errors() and not page.console, (uid, page.errors(), page.console[:2])
        vs = page.root.first(lambda n: n.tag == "figure" and cls(n, "rv-vs"))
        got = text_of(vs.first(lambda n: cls(n, "ui-fig-reading")))
        assert got == reading and (kind == "nopair" or got.endswith(words[kind])), (uid, kind, got, reading)
        if kind == "nopair":
            assert page.root.first(lambda n: cls(n, "rv-stick")) is None, "figure 1 drawn without paired rates"


def test_times_trained_before_filters(build) -> None:
    root, core, data, name = build
    needs_index(data, name)
    r, ix, w = trained_round(core, data)
    buckets = bucket_of(ix, w)
    qs = {q["qid"]: q for q in ix["questions"]}
    n = {t: sum(1 for b in buckets.values() if b == t) for t in range(4)}
    by = {t: [qid for qid, b in buckets.items() if b == t] for t in range(4)}
    # three known questions: one trained on most often, one once, one never
    most = max((qid for qid, b in buckets.items() if b), key=lambda qid: qs[qid]["trained_before"])
    picks = [most, next(qid for qid in by[1] if qid != most), by[0][0]]
    base = f"/index.html?page=round&round={r}&nopoll=1"
    cells = []
    for qid in picks:
        cells += [["hash", f"#rv?find={qid}"], ["snap", qid]]
    jobs = {
        "tick": (base, [["click", ".rv-tb-tick[data-tb='1']"], ["snap", "one"], ["click", ".rv-tb-tick[data-tb='1']"], ["snap", "off"], ["click", ".rv-tb-tick[data-tb='file']"], ["snap", "file"], ["click", ".rv-vs .rv-tb-tick[data-tb='0']"], ["snap", "never"]]),
        "chips": (f"{base}#rv?dm=0", [["snap", "dm0"]]),
        "cells": (base, cells),
        "fact": (f"{base}#rv?q={most}", [["wait", 900], ["snap", "open"]]),
    }
    with ThreadPoolExecutor(max_workers=4) as ex:
        got = dict(zip(jobs, ex.map(lambda j: harness(root, j[0], j[1]), jobs.values())))
    for k, o in got.items():
        assert not o["console"], (k, o["console"][:2])
    s = got["tick"]["snaps"]
    assert s["one"]["href"].endswith("#rv?tb=1"), s["one"]["href"]
    assert s["one"]["count"] == f"{n[1]:,} of {len(buckets):,} questions", s["one"]["count"]
    assert set(s["one"]["ticks"]) == {"1"} and any(c["t"] == "once" and c["on"] for c in s["one"]["chips"]), s["one"]
    assert "#rv" not in s["off"]["href"] and not s["off"]["ticks"], s["off"]
    own = sum(1 for b in buckets.values() if b is None)
    assert s["file"]["href"].endswith("#rv?is=file") and s["file"]["ticks"] == ["file"], s["file"]
    assert s["file"]["count"].startswith(f"{own:,} of "), s["file"]["count"]
    assert s["never"]["href"].endswith("#rv?tb=0") and s["never"]["count"] == f"{n[0]:,} of {len(buckets):,} questions" and set(s["never"]["ticks"]) == {"0"}, s["never"]
    # the chips of "Trained on before" count under another filter (the defending model failed both answers)
    def dm(q: dict) -> str | None:
        ans = [c for c in q.get("d", "") if c != "-"]
        return str(sum(c == "P" for c in ans)) if ans else None
    chips = {c["t"]: c["n"] for c in got["chips"]["snaps"]["dm0"]["chips"] if c["t"] in TB_LABEL.values()}
    want = {TB_LABEL[t]: sum(1 for qid in by[t] if dm(qs[qid]) == "0") for t in range(4) if n[t]}
    assert chips == want, (chips, want)
    # the column for the three questions, and the open row's fact
    for qid in picks:
        cell = {c[0]: c[1] for c in got["cells"]["snaps"][qid]["tbCells"]}.get(qid)
        tb = int(qs[qid].get("trained_before", 0))
        assert cell == (f"{tb}×" if tb else ""), (qid, cell, tb)
    facts = got["fact"]["snaps"]["open"]["facts"] or ""
    q = qs[most]
    when = f"last in round {q['trained_last']} ({r - q['trained_last']} rounds before)" if q.get("trained_last") else f"{TB_WORDS[int(q['trained_before'])].split(', ')[1]} merged before this round"
    assert re.search(r"Trained on before\s*" + re.escape(f"{TB_WORDS[int(q['trained_before'])].split(',')[0]}, {when}"), facts), facts


def test_times_trained_before_needs_its_data(build) -> None:
    """an index without times trained before (as before version 4) draws none of it, and a tb= filter is dropped"""
    root, core, data, name = build
    needs_index(data, name)
    r = crowned_round(core, data)
    ix = index_of(data, r)
    for q in ix["questions"]:
        q.pop("trained_before", None)
    for c in ix.get("challengers", []):
        c.pop("trained", None)
        c.pop("trained_file", None)
    ix["version"] = 3
    with tempfile.TemporaryDirectory(prefix="rv-old-") as tmp:
        t = Path(tmp)
        for item in SITE.iterdir():
            (t / item.name).symlink_to(item)
        (t / "data" / "rv").mkdir(parents=True)
        for item in data.iterdir():
            if item.name != "rv":
                (t / "data" / item.name).symlink_to(item)
        for f in (data / "rv").iterdir():
            if f.name != f"r{r:06d}.json":
                (t / "data" / "rv" / f.name).symlink_to(f)
        (t / "data" / "rv" / f"r{r:06d}.json").write_text(json.dumps(ix), "utf-8")
        page = page_of(t, f"?page=round&round={r}&nopoll=1", "#rv?tb=1")
    assert not page.errors() and not page.console, (page.errors(), page.console[:2])
    assert page.root.first(lambda n: cls(n, "rv-tb")) is None, "the figure is drawn without its data"
    assert page.root.first(lambda n: cls(n, "rv-h-tb") or cls(n, "rv-c-tb")) is None, "the column is drawn without its data"
    groups = [text_of(g.first(lambda n: cls(n, "rv-cg-l"))) for g in page.root.find(lambda n: cls(n, "rv-cg"))]
    assert groups and "Trained on before" not in groups, groups
    tools = page.root.first(lambda n: cls(n, "rv-tools"))
    assert tools is not None and text_of(tools.first(lambda n: cls(n, "rv-count"))) == f"{scored(ix):,} questions", "a tb= filter was kept without its data"


# ---------------------------------------------------------------------------------------------------------------
# no grid by how recently; when a question was last trained on, per question


def test_no_recency_grid(build) -> None:
    """the grid by how recently is gone: no grid, no "Last trained on" chips, and an old #rv?tr= link loads with no filter"""
    root, core, data, name = build
    needs_index(data, name)
    r, ix, w = trained_round(core, data)
    page = page_of(root, f"?page=round&round={r}&nopoll=1", "#rv?tr=mid")
    assert not page.errors() and not page.console, (page.errors(), page.console[:2])
    assert page.root.first(lambda n: cls(n, "rv-tbg")) is None, "the grid is still drawn"
    groups = [text_of(g.first(lambda n: cls(n, "rv-cg-l"))) for g in page.root.find(lambda n: cls(n, "rv-cg"))]
    assert "Trained on before" in groups and "Last trained on" not in groups, groups
    tools = page.root.first(lambda n: cls(n, "rv-tools"))
    assert text_of(tools.first(lambda n: cls(n, "rv-count"))) == f"{scored(ix):,} questions", "an old tr= link still filters"
    sub = [text_of(n) for n in page.root.find(lambda n: cls(n, "rv-tb-sub"))]
    assert sub and all(re.sub(r"\s+,", ",", t) == "Test questions in this round, grouped by how many times earlier winners had trained on them" for t in sub), sub


def test_trained_before_says_when(build) -> None:
    """the "Trained before" column's title and the open row's fact say when a question was last trained on"""
    root, core, data, name = build
    needs_index(data, name)
    r, ix, w = trained_round(core, data)
    known = max((q for q in ix["questions"] if not q.get("easy") and q.get("trained_last")), key=lambda q: int(q.get("trained_before", 0)), default=None)
    if known is None:
        pytest.skip("the index does not say when its questions were last trained on")
    got = harness(root, f"/index.html?page=round&round={r}&nopoll=1#rv?q={known['qid']}", [["wait", 900], ["snap", "open"]])
    assert not got["console"], got["console"][:2]
    tb = int(known["trained_before"])
    ago = r - known["trained_last"]
    rounds = "round" if ago == 1 else "rounds"
    title = {c[0]: c[2] for c in got["snaps"]["open"]["tbCells"]}.get(known["qid"], "")
    assert title.startswith(f"{tb}\u00d7, last in round {known['trained_last']} ({ago} {rounds} before)"), title
    facts = got["snaps"]["open"]["facts"] or ""
    word = {1: "once", 2: "twice", 3: "three times", 4: "four times", 5: "five times"}.get(tb, f"{tb} times")
    assert re.search(r"Trained on before\s*" + re.escape(f"{word}, last in round {known['trained_last']} ({ago} {rounds} before)"), facts), facts


# ---------------------------------------------------------------------------------------------------------------
# first-time passes


def first_of(ix: dict, ch: dict, low: int) -> dict:
    """the never-solved questions (at least `low` earlier attempts by any model, none passed) and who passed them now"""
    letters = ch["letters"]
    never = [q for q in ix["questions"] if not q.get("easy") and q.get("tried_before", 0) >= low and q.get("passed_before", 0) == 0]
    tries = lambda s: sum(1 for x in s if x in "PFC")  # noqa: E731
    # luck for this challenger: the sum of p_first over the never-solved questions it answered, when the index gives each
    answered = [q for q in never if letters[q["pos"]] in "PFC"]
    chance = [q["p_first"] for q in answered if isinstance(q.get("p_first"), (int, float))]
    return {
        "luck": sum(chance) if answered and len(chance) == len(answered) else None,
        "never": len(never),
        "ch": sum(1 for q in never if letters[q["pos"]] == "P"),
        "dm": sum(1 for q in never if "P" in q.get("d", "")),
        "dmPassed": sum(q.get("d", "").count("P") for q in never),
        "dmTried": sum(tries(q.get("d", "")) for q in never),
    }


def about(v: float) -> str:
    return f"about {fixed(v, 1 if v < 10 else 0)}"


def first_line(f: dict, least: int, luck: dict | None = None) -> str:
    """the line as the page writes it; luck: the round's side of gain_rounds.json when it is the page's own set"""
    if not f["never"]:
        return f"No question in this test had failed {least} or more times with no pass." if least > 1 else "No question in this test had only failed before."
    many = "question" if f["never"] == 1 else "questions"
    # the challenger's luck from the index when it gives it (any challenger), else from the file (the round's own)
    ch = f.get("luck") if f.get("luck") is not None else (luck or {}).get("expected_challenger")
    ch_luck = f", against {about(ch)} by luck alone" if ch is not None else ""
    dm_luck = f", against {about(luck['expected_defender'])}" if luck else ""
    return (f"First-time passes (0 of {least} or more earlier attempts): challenger {f['ch']} of {f['never']:,} never-solved {many} in this test{ch_luck}"
            f" · defending model {f['dm']} of {f['never']:,} (both answers: {f['dmPassed']} of {f['dmTried']}){dm_luck}")


def luck_side(data: Path, r: int, side: str, f: dict) -> dict | None:
    """the round's side of data/gain_rounds.json, when it is there and counts the same never-solved questions"""
    gf = data / "gain_rounds.json"
    if not gf.exists():
        return None
    row = next((x for x in json.loads(gf.read_text("utf-8")).get("rounds", []) if x.get("round") == r), None)
    s = ((row or {}).get("first") or {}).get(side)
    return s if s and s.get("never") == f["never"] and isinstance(s.get("expected_challenger"), (int, float)) else None


def first_round(core: dict, data: Path) -> tuple[int, dict]:
    """183 (else the latest round with an index) whose questions carry the earlier answers of every model"""
    vs = views(core, data)
    for r in ([183] if 183 in vs else []) + sorted(vs, reverse=True):
        ix = index_of(data, r)
        if ix.get("challengers") and any(q.get("tried_before") for q in ix["questions"]):
            return r, ix
    pytest.skip("no index carries the earlier answers of every model (index version 7)")


def test_first_time_passes(build) -> None:
    root, core, data, name = build
    needs_index(data, name)
    r, ix = first_round(core, data)
    w = next(c for c in ix["challengers"] if c["uid"] == ix["default_uid"])
    other = next((c for c in ix["challengers"] if c["uid"] != w["uid"]), None)
    base = f"/index.html?page=round&round={r}&nopoll=1"
    strict = first_of(ix, w, 16)
    four = first_of(ix, w, 4)
    jobs = {
        "winner": (base, [["snap", "start"], ["click", ".rv-fp-n[data-fp=ch]"], ["snap", "ch"], ["click", ".rv-fp-n[data-fp=never]"], ["snap", "never"], ["click", ".rv-fp-n[data-fp=dm]"], ["snap", "dm"]]),
        "switch": (base, [["click", ".rv-fp-sw button", "4 or more"], ["wait", 600], ["snap", "four"], ["reload"], ["wait", 600], ["snap", "reloaded"]]),
    }
    if other is not None:
        jobs["other"] = (f"{base}#rv?vs={other['uid']}", [["snap", "start"]])
    if not strict["never"]:
        jobs["winner"] = (base, [["snap", "start"]])
    with ThreadPoolExecutor(max_workers=3) as ex:
        got = dict(zip(jobs, ex.map(lambda j: harness(root, j[0], j[1]), jobs.values())))
    for k, o in got.items():
        assert not o["console"], (k, o["console"][:2])
    s = got["winner"]["snaps"]
    want = first_line(strict, 16, luck_side(data, r, "min16", strict))
    assert s["start"]["fpLine"] == want, (s["start"]["fpLine"], want)
    scored_n = scored(ix)
    for key in ("ch", "never", "dm") if strict["never"] else ():
        snap = s[key]
        assert snap["fpPressed"] == [key] and f"fp={key}" in snap["href"], snap
        assert snap["count"] == f"{strict[key]:,} of {scored_n:,} questions", (key, snap["count"], strict[key])
    if other is not None:
        want = first_line(first_of(ix, other, 16), 16)  # another challenger: luck from the index alone, none for the defending model
        assert got["other"]["snaps"]["start"]["fpLine"] == want, (got["other"]["snaps"]["start"]["fpLine"], want)
    s = got["switch"]["snaps"]
    want = first_line(four, 4, luck_side(data, r, "min4", four))
    assert s["four"]["firstMin"] == "4" and s["four"]["fpLine"] == want, (s["four"]["fpLine"], want)
    assert s["reloaded"]["firstMin"] == "4" and s["reloaded"]["fpLine"] == want, s["reloaded"]["fpLine"]
    chips = {c["t"] for c in s["four"]["chips"]}
    assert "never solved (4 or more attempts)" in chips or not four["never"], chips


def test_first_time_passes_cells_and_facts(build) -> None:
    """the "Anyone before" cell and the open row's fact for a first-time pass, a question passed before, and a new one"""
    root, core, data, name = build
    needs_index(data, name)
    r, ix = first_round(core, data)
    w = next(c for c in ix["challengers"] if c["uid"] == ix["default_uid"])
    qs = [q for q in ix["questions"] if not q.get("easy")]
    picks = [
        next((q for q in qs if q.get("tried_before", 0) and not q.get("passed_before") and (w["letters"][q["pos"]] == "P" or "P" in q["d"])), None),
        next((q for q in qs if q.get("passed_before")), None),
        next((q for q in qs if not q.get("tried_before")), None),
    ]
    picks = [q for q in picks if q is not None]
    base = f"/index.html?page=round&round={r}&nopoll=1"
    jobs = {q["qid"]: (f"{base}#rv?q={q['qid']}", [["wait", 900], ["snap", "open"]]) for q in picks}
    with ThreadPoolExecutor(max_workers=3) as ex:
        got = dict(zip(jobs, ex.map(lambda j: harness(root, j[0], j[1]), jobs.values())))
    for q in picks:
        snap = got[q["qid"]]["snaps"]["open"]
        assert not got[q["qid"]]["console"], got[q["qid"]]["console"][:2]
        cell = {c[0]: (c[1], c[2]) for c in snap["anyCells"]}.get(q["qid"])
        tried, passed = q.get("tried_before", 0), q.get("passed_before", 0)
        facts = snap["facts"] or ""
        if not tried:
            assert cell == ("", ""), cell
            assert "Any model before" not in facts, facts
            continue
        assert cell == (f"{passed:,}/{tried:,}", f"{passed:,} of {tried:,} earlier answers by any model passed"), cell
        c = w["letters"][q["pos"]]
        dp, dn = q["d"].count("P"), sum(1 for x in q["d"] if x in "PFC")
        now = "passed" if c == "P" or dp else "not passed"
        want = f"{passed:,} of {tried:,} before → {now} now (challenger {1 if c == 'P' else 0} of {1 if c in 'PFC' else 0}, defending model {dp} of {dn})"
        assert re.search(r"Any model before\s*" + re.escape(want), facts), (want, facts)


def test_first_time_passes_need_their_data(build) -> None:
    """an index without the earlier answers of every model (before version 7) draws no line, no chips and no cell"""
    root, core, data, name = build
    needs_index(data, name)
    r, ix = first_round(core, data)
    for q in ix["questions"]:
        q.pop("tried_before", None)
        q.pop("passed_before", None)
    with tempfile.TemporaryDirectory(prefix="rv-v6-") as tmp:
        t = Path(tmp)
        for item in SITE.iterdir():
            (t / item.name).symlink_to(item)
        (t / "data" / "rv").mkdir(parents=True)
        for item in data.iterdir():
            if item.name != "rv":
                (t / "data" / item.name).symlink_to(item)
        for f in (data / "rv").iterdir():
            if f.name != f"r{r:06d}.json":
                (t / "data" / "rv" / f.name).symlink_to(f)
        (t / "data" / "rv" / f"r{r:06d}.json").write_text(json.dumps(ix), "utf-8")
        page = page_of(t, f"?page=round&round={r}&nopoll=1", "#rv?fp=never")
    assert not page.errors() and not page.console, (page.errors(), page.console[:2])
    assert page.root.first(lambda n: cls(n, "rv-fp")) is None, "the line is drawn without its data"
    assert page.root.first(lambda n: cls(n, "rv-h-any") or cls(n, "rv-c-any")) is None, "the cell is drawn without its data"
    groups = [text_of(g.first(lambda n: cls(n, "rv-cg-l"))) for g in page.root.find(lambda n: cls(n, "rv-cg"))]
    assert "Solved before" not in groups, groups
    head = page.root.first(lambda n: cls(n, "rv-h-before"))
    assert head is not None and text_of(head).startswith("Correct before"), text_of(head)
    tools = page.root.first(lambda n: cls(n, "rv-tools"))
    assert text_of(tools.first(lambda n: cls(n, "rv-count"))) == f"{scored(ix):,} questions", "an fp= filter was kept without its data"


def test_trained_figures_text_never_overlaps(build) -> None:
    """no text inside either figure's plot (axis labels, the counts' names and n, the note under them) overlaps another,
    at 1440 and at 400 px"""
    root, core, data, name = build
    needs_index(data, name)
    r, ix, w = trained_round(core, data)
    base = f"/index.html?page=round&round={r}&nopoll=1"
    with ThreadPoolExecutor(max_workers=2) as ex:
        got = list(ex.map(lambda width: harness(root, base, [["scroll", ".rv-tb2"], ["wait", 400], ["snap", "seen"]], w=width), (1400, 400)))
    for width, o in zip((1400, 400), got):
        assert not o["console"], (width, o["console"][:2])
        assert not o["snaps"]["seen"]["overlaps"], (width, o["snaps"]["seen"]["overlaps"])


# ---------------------------------------------------------------------------------------------------------------
# how hard the winner's training was


DIFF_IDS = ["b0", "b20", "b40", "b60", "b80", "none"]
DIFF_LABEL = {"b0": "0–20%", "b20": "20–40%", "b40": "40–60%", "b60": "60–80%", "b80": "80–100%"}
DIFF_WORD = {"b0": "hard", "b20": "hard", "b40": "medium", "b60": "easy", "b80": "easy"}


def shares_shown(counts: dict) -> tuple[dict, dict]:
    """each band's share, and the shown whole percentages adding up to 100 (largest remainder)"""
    n = sum(counts.get(k, 0) for k in DIFF_IDS)
    raw = {k: counts.get(k, 0) / n * 100 for k in DIFF_IDS}
    shown = {k: int(raw[k]) for k in DIFF_IDS}
    left = 100 - sum(shown.values())
    for k in sorted(DIFF_IDS, key=lambda k: -(raw[k] - int(raw[k])))[:left]:
        shown[k] += 1
    return {k: raw[k] / 100 for k in DIFF_IDS}, shown


def diff_reading(row: dict, count: str) -> str:
    b = row["bands"]
    mean, sd = b[f"mean_{count}"], b.get(f"sd_{count}")
    fs, fshown = shares_shown(b[count])
    ts, tshown = shares_shown(row["test_bands"])
    pc = lambda v: f"{fixed(v * 100, 0)}%"  # noqa: E731
    t = f"Its training: average {pc(mean)}{f' (spread ±{pc(sd)})' if sd is not None else ''} vs the test {pc(row['test_mean'])}{f' (±{pc(row["test_sd"])})' if row.get("test_sd") is not None else ''}"
    far = max(DIFF_WORD, key=lambda k: abs(fs[k] - ts[k]))
    d = fs[far] - ts[far]
    if abs(d) >= 0.05:
        t += f" · {'more' if d > 0 else 'fewer'} {DIFF_WORD[far]} questions ({fshown[far]}% vs {tshown[far]}% at {DIFF_LABEL[far]})"
    return t


def difficulty_round(core: dict) -> tuple[int, dict]:
    """183 (else the latest crowned round) with its winner's file in core.file_mix"""
    rows = {(x["round"], x["uid"]): x for x in core.get("file_mix") or [] if x.get("bands")}
    crowned = {r["round"]: r for r in core["rounds"] if r.get("outcome") == "applied"}
    picks = [r for r in crowned if (r, crowned[r].get("winner_uid")) in rows]
    if not picks:
        pytest.skip("no crowned round's file has its difficulty in core.file_mix")
    r = 183 if 183 in picks else max(picks)
    return r, rows[(r, crowned[r]["winner_uid"])]


def test_file_difficulty(build) -> None:
    root, core, data, name = build
    r, row = difficulty_round(core)
    if not (data / "rv" / f"r{r:06d}.json").exists():
        pytest.skip("the round has no index")
    base = f"/index.html?page=round&round={r}&nopoll=1"
    got = harness(root, base, [["snap", "rows"], ["click", ".rf-diff-sw button", "Questions"], ["snap", "questions"]])
    assert not got["console"], got["console"][:2]
    for count, label in (("rows", "Its training rows"), ("questions", "Its training questions")):
        snap = got["snaps"][count]
        assert snap["diffRead"] == diff_reading(row, count), (count, snap["diffRead"], diff_reading(row, count))
        bars = dict(snap["diffBars"])
        _, fshown = shares_shown(row["bands"][count])
        _, tshown = shares_shown(row["test_bands"])
        assert bars.get(label) == [f"{fshown[k]}%" for k in DIFF_IDS], (count, bars)
        assert bars.get("This round’s test") == [f"{tshown[k]}%" for k in DIFF_IDS], (count, bars)
    page = page_of(root, f"?page=round&round={r}&nopoll=1")
    line = fold_lines(page).get("What the winner trained on", "")
    assert line.endswith(f"average difficulty {fixed(row['bands']['mean_rows'] * 100, 0)}%"), line
    # at a phone's width the six numbers under each bar give way to a small table, one row per band; at a desktop's, the other way
    _, fshown = shares_shown(row["bands"]["rows"])
    _, tshown = shares_shown(row["test_bands"])
    table = [["Correct before", "Its training", "This test"]] + [[DIFF_LABEL.get(k, "Too early to tell"), f"{fshown[k]}%", f"{tshown[k]}%"] for k in DIFF_IDS]
    with ThreadPoolExecutor(max_workers=2) as ex:
        seen = dict(zip((1400, 400), ex.map(lambda width: harness(root, base, [["click", "details.rf-file > summary"], ["snap", "seen"]], w=width), (1400, 400))))
    for width, want in ((1400, {"table": False, "nums": True, "key": True, "bars": True}), (400, {"table": True, "nums": False, "key": False, "bars": True})):
        snap = seen[width]["snaps"]["seen"]
        assert not seen[width]["console"], (width, seen[width]["console"][:2])
        assert snap["diffShown"] == want, (width, snap["diffShown"])
        assert snap["diffTable"] == table, (width, snap["diffTable"], table)
        assert not snap["diffWide"], (width, snap["diffWide"])
    # a round with no crown has none of it
    held = held_round(core, data)
    page = page_of(root, f"?page=round&round={held}&nopoll=1")
    assert page.root.first(lambda n: cls(n, "rf-diff")) is None and not page.errors()


def test_file_difficulty_needs_its_bands(build) -> None:
    """a file whose row in core.file_mix has no bands draws none of it, without an error"""
    root, core, data, name = build
    r, row = difficulty_round(core)
    if not (data / "rv" / f"r{r:06d}.json").exists():
        pytest.skip("the round has no index")
    for x in core["file_mix"]:
        if x["round"] == r:
            x.pop("bands", None)
    with tempfile.TemporaryDirectory(prefix="rv-nobands-") as tmp:
        t = Path(tmp)
        for item in SITE.iterdir():
            (t / item.name).symlink_to(item)
        (t / "data").mkdir()
        for item in data.iterdir():
            if item.name != "core.json":
                (t / "data" / item.name).symlink_to(item)
        (t / "data" / "core.json").write_text(json.dumps(core), "utf-8")
        page = page_of(t, f"?page=round&round={r}&nopoll=1")
    assert not page.errors() and not page.console, (page.errors(), page.console[:2])
    assert page.root.first(lambda n: cls(n, "rf-diff")) is None, "the difficulty is drawn without its bands"
    assert "average difficulty" not in fold_lines(page).get("What the winner trained on", "")


# ---------------------------------------------------------------------------------------------------------------
# the gain block's two charts (gainbars.js)


def gain_excess(summary: dict, identical) -> dict | None:
    """readings.gainExcess(points, identical) under node: { clear, split }, the points beyond chance on sure and unsure"""
    if shutil.which("node") is None:
        pytest.skip("node not installed")
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as fh:
        json.dump({"points": summary["points"], "identical": identical}, fh)
    js = (f"import {{ gainExcess }} from {json.dumps((SITE / 'js' / 'readings.js').as_uri())}; import {{ readFileSync }} from 'node:fs'; "
          f"const a = JSON.parse(readFileSync({json.dumps(fh.name)}, 'utf8')); console.log(JSON.stringify(gainExcess(a.points, a.identical)));")
    res = subprocess.run(["node", "--input-type=module", "-e", js], capture_output=True, text=True, timeout=60)
    Path(fh.name).unlink()
    assert res.returncode == 0, res.stderr[-400:]
    return json.loads(res.stdout)


def test_gain_charts(build) -> None:
    """"Gain beyond chance" as three bars and "Question by question" as one, each with its reading line, words first"""
    root, core, data, name = build
    needs_index(data, name)
    r = crowned_round(core, data)
    ix = index_of(data, r)
    w = next(c for c in ix["challengers"] if c["uid"] == ix["default_uid"])
    page = page_of(root, f"?page=round&round={r}&nopoll=1")
    assert not page.errors() and not page.console, (page.errors(), page.console[:2])
    blocks = {text_of(b.first(lambda n: cls(n, "rv-gb-name"))): b for b in page.root.find(lambda n: cls(n, "rv-gb"))}
    k = w["summary"]["counts"]
    same = k.get("both_pass", 0) + k.get("both_fail", 0)
    want = f"Round {r}: won {k['gained']:,} · lost {k['lost']:,} · unsure {k['split']:,} · same {same:,} of {w['summary']['n']:,} questions"
    qb = blocks.get("Question by question")
    assert qb is not None and text_of(qb.first(lambda n: cls(n, "rv-gb-read"))) == want, (text_of(qb.first(lambda n: cls(n, "rv-gb-read"))) if qb else None, want)
    assert len(qb.find(lambda n: cls(n, "gb-part"))) == sum(1 for v in (k["gained"], k["lost"], k["split"], same) if v), "the parts of the bar"
    ex = gain_excess(w["summary"], ix.get("identical")) if ix.get("identical") else None
    gb = blocks.get("Gain beyond chance")
    if not ex:
        assert gb is None, "a gain beyond chance drawn without a yardstick"
        return
    entry = next(e for e in core["entries"] if e["round"] == r and e["uid"] == w["uid"])
    news_bar = node_round_bar(core, r)
    barg = news_bar * entry["est"]["se"] if news_bar is not None else None
    who = f"{'winner' if w.get('role') == 'winner' else 'entry'} uid {w['uid']}"
    want = f"Round {r}, {who}: sure {sgn(ex['clear'] * 100)} · unsure {sgn(ex['split'] * 100)} · total {sgn((ex['clear'] + ex['split']) * 100)}{f' · crown bar {sgn(barg * 100)}' if barg is not None else ''} points"
    assert gb is not None and text_of(gb.first(lambda n: cls(n, "rv-gb-read"))) == want, (text_of(gb.first(lambda n: cls(n, "rv-gb-read"))) if gb else None, want)
    rows = {n.attrs.get("data-row"): float(n.attrs.get("data-v")) for n in gb.find(lambda n: cls(n, "gb-row"))}
    assert abs(rows["sure"] - ex["clear"] * 100) < 1e-6 and abs(rows["unsure"] - ex["split"] * 100) < 1e-6, rows
    assert abs(rows["total"] - w["summary"]["gain"] * 100) < 1e-6, (rows, w["summary"]["gain"])


def node_round_bar(core: dict, r: int) -> float | None:
    """readings.roundNews(core, r).bar under node: the round's crown bar, as a signal"""
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as fh:
        json.dump(core, fh)
    js = (f"import {{ roundNews }} from {json.dumps((SITE / 'js' / 'readings.js').as_uri())}; import {{ readFileSync }} from 'node:fs'; "
          f"const n = roundNews(JSON.parse(readFileSync({json.dumps(fh.name)}, 'utf8')), {r}); console.log(JSON.stringify(n ? n.bar : null));")
    res = subprocess.run(["node", "--input-type=module", "-e", js], capture_output=True, text=True, timeout=60)
    Path(fh.name).unlink()
    assert res.returncode == 0, res.stderr[-400:]
    return json.loads(res.stdout)
