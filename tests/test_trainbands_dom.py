""""How hard is what winners train on?" on Progress (site/js/trainbands.js), in a real (headless) browser.

A bare harness page (HARNESS below) loads styles.css, css/progress.css, css/roundview.css (the fold-out) and
css/trainbands.css, fetches data/core.json and calls render(mount, core, ctx) in a page section's mount, as progress.js does.
It is served from a temporary folder that links site/ (the code as it is now) and holds a core.json:

  * synthetic copies of the build's core (synth() below: a spread on every crowned file, the oldest file mostly too early to
    tell, the newest crown still pending) in three cases: the crowns that held up trained on
    easier questions than those that failed ("differ"), no difference the data can tell ("same"), and every file too early
    to tell ("early"). Each is checked against the same rules recomputed here: the answer, the sentence on held up against
    failed and summary(core); the dots' colours and shapes by fate; the table view; "More detail" closed until a reader opens
    it and remembered only then; the heatmap as wide as its container with its label column pinned; no text on a chart
    overlapping another and no labels on the dot chart's marks; no sideways scroll at 400 px;
  * the real builds (dist/, dist_fixture/): the answer and summary(core) recomputed from their data.

`python3 tests/test_trainbands_dom.py --harness OUT.html` writes the harness page; `--synth CASE IN OUT` writes a synthetic
core (CASE: differ, same or early).
"""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import sys
import tempfile
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_pages_dom import ROOT, SHELL, Served, built, dump  # noqa: E402

pytestmark = pytest.mark.skipif(not SHELL.exists(), reason="headless shell not installed")

BANDS = ["b0", "b20", "b40", "b60", "b80", "none"]
MIDS = [0.1, 0.3, 0.5, 0.7, 0.9]
EARLY = 0.5
FATE = {"passed_merged": "passed", "failed_retest": "failed", "merged_failed_retest": "failed", "retest_pending": "pending",
        "no_decision": "pending", "reverted": "reverted"}
FATE_WORDS = {"passed": "held up (passed its retest)", "failed": "failed its retest", "pending": "retest pending",
              "reverted": "reverted by hand"}
KEY = "aw-fold-trainbands-detail"

HARNESS = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="color-scheme" content="light dark">
<title>Training difficulty harness</title>
<link rel="stylesheet" href="styles.css">
<link rel="stylesheet" href="css/progress.css">
<link rel="stylesheet" href="css/roundview.css">
<link rel="stylesheet" href="css/trainbands.css">
<script src="vendor/d3.min.js"></script>
<script>
  (function () {
    var q = new URLSearchParams(location.search);
    var t = q.get("theme");
    if (t === "dark" || t === "light") document.documentElement.dataset.theme = t;
    try {
      if (q.get("stored")) localStorage.setItem("aw-fold-trainbands-detail", q.get("stored"));
      else localStorage.removeItem("aw-fold-trainbands-detail");
    } catch (e) {}
  })();
</script>
<script type="module">
import { render, summary } from "./js/trainbands.js";

const P = new URLSearchParams(location.search);
const KEY = "aw-fold-trainbands-detail";
const mount = document.getElementById("tb-mount");
if (P.get("mw")) mount.style.maxWidth = P.get("mw") + "px";
const wait = (ms) => new Promise((r) => setTimeout(r, ms));
const href = (t) => (t && t.round ? `?page=round&round=${t.round}` : "#");
const stored = () => { try { return localStorage.getItem(KEY); } catch (e) { return "blocked"; } };
let ctx = null;

async function main() {
  const core = await fetch(P.get("core") || "data/core.json").then((r) => (r.ok ? r.json() : null)).catch(() => null);
  ctx = { core, href, go() {}, rerender() { render(mount, core, ctx); } };
  render(mount, core, ctx);
  document.body.dataset.drawn = mount.childElementCount ? "1" : "0";
  document.body.dataset.summary = JSON.stringify(summary(core));
  setTimeout(() => { document.body.dataset.scrollw = String(document.documentElement.scrollWidth); }, 1500);
  if (P.get("probe")) setTimeout(() => probe(P.get("probe")).catch((e) => { document.body.dataset.probe = "error: " + e.message; }), 1800);
}

/** the boxes of every text drawn in a chart, on the page */
const boxes = (root) => [...root.querySelectorAll("svg text")].filter((t) => t.textContent.trim()).map((t) => {
  const b = t.getBoundingClientRect();
  return { s: [...t.childNodes].filter((n) => n.nodeType === 3).map((n) => n.textContent).join(""), x0: b.left, x1: b.right, y0: b.top, y1: b.bottom };
});
function overlaps(list) {
  const out = [];
  for (let i = 0; i < list.length; i++) for (let j = i + 1; j < list.length; j++) {
    const a = list[i], b = list[j];
    if (Math.min(a.x1, b.x1) - Math.max(a.x0, b.x0) > 0.5 && Math.min(a.y1, b.y1) - Math.max(a.y0, b.y0) > 0.5) out.push([a.s, b.s]);
  }
  return out;
}

/** what a test cannot do through --dump-dom: open and close the fold-out, press the switch, scroll, measure */
async function probe(kind) {
  const out = {};
  const fold = () => mount.querySelector("details.tb-fold");
  const state = () => ({ open: fold().open, stored: stored(), heat: !!mount.querySelector(".tb-heat svg") });
  if (kind === "fold") {
    out.initial = state();
    fold().open = true; await wait(150); out.byCode = state();
    fold().open = false; await wait(150);
    fold().querySelector("summary").click(); await wait(150); out.byClick = state();
    ctx.rerender(); await wait(150); out.redrawn = state();
    fold().querySelector("summary").click(); await wait(150); out.closedByClick = state();
    ctx.rerender(); await wait(150); out.redrawnClosed = state();
  } else if (kind === "geom") {
    fold().open = true; await wait(200);
    const heat = mount.querySelector(".tb-heat");
    const body = heat.parentElement;
    const cs = getComputedStyle(body);
    const left = heat.querySelector(".tb-pin-l");
    const right = heat.querySelector(".tb-pin-r");
    const lab = () => left.querySelector("text[data-row]").getBoundingClientRect().left;
    const cell = () => right.querySelector("rect[data-band]").getBoundingClientRect().left;
    out.heatW = heat.getBoundingClientRect().width;
    out.containerW = body.clientWidth - parseFloat(cs.paddingLeft) - parseFloat(cs.paddingRight);
    out.plotW = mount.querySelector(".ui-fig-plot").getBoundingClientRect().width;
    out.svgW = left.querySelector("svg").getBoundingClientRect().width + right.querySelector("svg").getBoundingClientRect().width;
    const main = mount.querySelector(".tb-main svg");
    out.main = { w: main.getBoundingClientRect().width, box: mount.querySelector(".tb-main").getBoundingClientRect().width, layout: main.getAttribute("data-layout") };
    out.scroll = { client: right.clientWidth, scroll: right.scrollWidth };
    const before = { lab: lab(), cell: cell() };
    right.scrollLeft = 10000; await wait(100);
    out.pin = { before, after: { lab: lab(), cell: cell() }, scrolled: right.scrollLeft };
  } else if (kind === "overlap") {
    fold().open = true; await wait(200);
    for (const [name, sel] of [["main", ".tb-main"], ["groups", ".tb-groups"], ["heat", ".tb-heat"]]) {
      const root = mount.querySelector(sel);
      const list = root ? boxes(root) : [];
      const dots = root ? [...root.querySelectorAll("circle[data-fate]")].map((c) => [+c.getAttribute("cx"), +c.getAttribute("cy")]) : [];
      let gap = Infinity;
      for (let i = 0; i < dots.length; i++) for (let j = i + 1; j < dots.length; j++) gap = Math.min(gap, Math.hypot(dots[i][0] - dots[j][0], dots[i][1] - dots[j][1]));
      out[name] = { n: list.length, overlaps: overlaps(list), texts: [...new Set(list.map((b) => b.s))], dots: dots.length, gap: dots.length > 1 ? gap : null };
    }
  } else if (kind === "switch") {
    fold().open = true; await wait(200);
    const cells = () => [...mount.querySelectorAll(".tb-heat rect[data-band]")].slice(6, 12).map((r) => r.getAttribute("data-k") + "/" + r.getAttribute("data-n"));
    out.before = cells();
    mount.querySelector('.tb-ctl button[data-value="questions"]').click(); await wait(200);
    out.after = cells();
    out.buttons = [...mount.querySelectorAll("button[data-value]")].map((b) => b.dataset.value);
  } else if (kind === "tables") {
    fold().open = true; await wait(200);
    for (const d of mount.querySelectorAll("details.pg-tv")) d.open = true;
    await wait(300);
    out.tables = [...mount.querySelectorAll("details.pg-tv")].map((d) => ({ where: d.closest(".tb-fold") ? "detail" : "main", rows: [...d.querySelectorAll("tr")].map((tr) => [...tr.children].map((c) => c.textContent.trim())) }));
  }
  document.body.dataset.probe = JSON.stringify(out);
}
main().catch((e) => { document.body.dataset.probe = "error: " + e.message; console.error(e); });
</script>
</head>
<body>
<main class="wrap"><div class="pg"><section class="sec pg-sec" id="trainbands"><div class="sec-body" id="tb-mount"></div></section></div></main>
</body>
</html>
"""


# ---------------------------------------------------------------------------------------------------------------
# the rules, recomputed (with the browser's arithmetic: sums in the same order, toFixed's rounding)


def is_num(v: object) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def to_fixed(x: float, dp: int = 0) -> str:
    """Number.prototype.toFixed: the exact binary value, rounded half up"""
    return format(Decimal(x).quantize(Decimal(1).scaleb(-dp), rounding=ROUND_HALF_UP), "f")


def pct(p: float | None) -> str:
    return "n/a" if p is None else to_fixed(p * 100) + "%"


def share_print(p: float) -> str:
    return "<1%" if 0 < p < 0.005 else pct(p)


def plural(n: int, one: str) -> str:
    return f"{n:,} {one if n == 1 else one + 's'}"


def js_mean(xs: list[float]) -> float | None:
    if not xs:
        return None
    s = 0.0
    for x in xs:
        s += x
    return s / len(xs)


def js_variance(xs: list[float]) -> float:
    m = js_mean(xs)
    s = 0.0
    for x in xs:
        s += (x - m) ** 2
    return s / (len(xs) - 1)


def js_median(xs: list[float | None]) -> float | None:
    v = sorted(x for x in xs if is_num(x))
    if not v:
        return None
    h = len(v) // 2
    return v[h] if len(v) % 2 else (v[h - 1] + v[h]) / 2


def js_round(x: float) -> int:
    return math.floor(x + 0.5)


def points(v: float, dp: int = 0) -> str:
    s = to_fixed(abs(v) * 100, dp)
    if float(s) == 0:
        return "under 0.1 points" if dp else "under 1 point"
    return f"{s} {'point' if float(s) == 1 else 'points'}"


def fate_of(core: dict, rnd: int) -> str:
    row = next((r for r in core.get("rounds", []) if r.get("round") == rnd), {})
    key = row.get("crown_fate")
    if key not in FATE:
        key = {"paid": "passed_merged", "unpaid": "failed_retest", "no_decision": "no_decision"}.get(row.get("crown_status"), "retest_pending")
    return FATE[key]


def early_share(r: dict) -> float:
    c = r["bands"]["rows"]
    n = sum(c.get(b, 0) for b in BANDS)
    return c.get("none", 0) / n if n else 1


def model(core: dict) -> dict:
    fm = [r for r in core.get("file_mix") or [] if isinstance(r.get("bands"), dict) and isinstance(r["bands"].get("rows"), dict)]
    files = sorted(fm, key=lambda r: -r["round"])
    crowns = files
    fates = {r["round"]: fate_of(core, r["round"]) for r in crowns}
    counted = [r for r in crowns if is_num(r["bands"].get("mean_rows")) and early_share(r) < EARLY]
    early = [r for r in crowns if r not in counted]
    with_tests = [r for r in counted if is_num(r.get("test_mean"))]
    avg = {"file": js_mean([r["bands"]["mean_rows"] for r in counted]), "test": js_mean([r["test_mean"] for r in with_tests]),
           "file_sd": js_median([r["bands"].get("sd_rows") for r in counted]), "test_sd": js_median([r.get("test_sd") for r in with_tests])}
    held = [r["bands"]["mean_rows"] for r in counted if fates[r["round"]] == "passed"]
    failed = [r["bands"]["mean_rows"] for r in counted if fates[r["round"]] == "failed"]
    groups = None
    if len(held) >= 2 and len(failed) >= 2:
        diff = js_mean(held) - js_mean(failed)
        se = math.sqrt(js_variance(held) / len(held) + js_variance(failed) / len(failed))
        # held up against failed is decided by Welch's t test, two-sided at 5% (range.js welchBeyondChance), worked out by scipy
        stats = pytest.importorskip("scipy.stats")
        p = float(stats.ttest_ind(held, failed, equal_var=False).pvalue) if se > 0 else None
        groups = {"held": js_mean(held), "failed": js_mean(failed), "n_held": len(held), "n_failed": len(failed), "diff": diff, "se": se,
                  "p": p, "tell": p is not None and p < 0.05}
    tally = {k: sum(1 for r in counted if fates[r["round"]] == k) for k in ("passed", "failed", "pending", "reverted")}
    return {"files": files, "crowns": crowns, "counted": counted, "early": early, "fates": fates, "avg": avg, "groups": groups,
            "tally": tally}


def answer(m: dict) -> str:
    if not m["counted"]:
        return "Too early to tell: the defending model had no earlier record of most of what these winners trained on."
    a = m["avg"]
    test = ""
    if a["test"] is not None:
        test = f", against {pct(a['test'])}" + (f" (±{pct(a['test_sd'])})" if a["test_sd"] is not None else "") + " in their tests"
    first = (f"Winners train on questions the model gets right {pct(a['file'])} of the time on average"
             + (f" (spread ±{pct(a['file_sd'])})" if a["file_sd"] is not None else "") + test + ".")
    g = m["groups"]
    if g is None:
        second = "Too few crowns have a retest result yet to tell whether difficulty decides it."
    elif not g["tell"]:
        second = "Difficulty does not measurably change whether a crown holds up."
    else:
        second = (f"Crowns that held up trained on {'easier' if g['diff'] > 0 else 'harder'} questions: {pct(g['held'])} right before "
                  f"on average, against {pct(g['failed'])} for those that failed.")
    return f"{first} {second}"


def groups_sentence(m: dict) -> str:
    g = m["groups"]
    if g is None:
        return "Fewer than two crowns in a group have a retest result, so the two groups cannot be compared yet."
    head = (f"The {plural(g['n_held'], 'crown')} that held up trained on questions the model got right {pct(g['held'])} of the time on "
            f"average; the {plural(g['n_failed'], 'crown')} that failed, {pct(g['failed'])}.")
    tail = (f"the crowns that held up trained on {'easier' if g['diff'] > 0 else 'harder'} questions" if g["tell"]
            else "difficulty does not measurably tell them apart")
    p = g["p"]
    pt = "" if p is None else f" (Welch’s t test, {'p < 0.001' if p < 0.001 else f'p = {p:.3f}' if p < 0.01 else f'p = {p:.2f}'})"
    return (f"{head} The difference, {points(g['diff'], 0)}, is {'more' if g['tell'] else 'no more'} than chance gives 19 times in 20 for "
            f"groups of this size{pt}, so {tail}.")


def summary(m: dict) -> str | None:
    if not m["crowns"]:
        return None
    if not m["counted"]:
        return "too early to tell"
    g = m["groups"]
    tail = ("too few retests to compare" if not g else "no measurable link to holding up" if not g["tell"]
            else f"crowns that held up trained on {'easier' if g['diff'] > 0 else 'harder'} questions")
    a = m["avg"]
    return f"average {pct(a['file'])} right before" + (f", against {pct(a['test'])} in their tests" if a["test"] is not None else "") + f" · {tail}"


def tokens(theme: str) -> dict[str, str]:
    """the page's colour tokens for a theme, read from styles.css and trainbands.css (--good)"""
    css = (ROOT / "site" / "styles.css").read_text("utf-8")
    block = re.search(r':root\[data-theme="dark"\]\s*\{(.*?)\n\}', css, re.S) if theme == "dark" else re.search(r"\n:root\s*\{(.*?)\n\}", css, re.S)
    out = dict(re.findall(r"(--[a-z0-9-]+):\s*(#[0-9a-fA-F]{3,8})", block.group(1)))
    tb = (ROOT / "site" / "css" / "trainbands.css").read_text("utf-8")
    good = re.search(r':root\[data-theme="dark"\] \.tb\s*\{\s*--good:\s*(#[0-9a-fA-F]{6})' if theme == "dark" else r"\n\.tb\s*\{\s*--good:\s*(#[0-9a-fA-F]{6})", tb)
    out["--good"] = good.group(1)
    return out


# ---------------------------------------------------------------------------------------------------------------
# synthetic cores: a spread on every crowned file of the build


class Lcg:
    def __init__(self, seed: int) -> None:
        self.s = seed

    def next(self) -> float:
        self.s = (self.s * 1103515245 + 12345) % 2**31
        return self.s / 2**31


def split(total: int, weights: list[float]) -> list[int]:
    raw = [w / sum(weights) * total for w in weights]
    out = [int(x) for x in raw]
    for i in sorted(range(len(raw)), key=lambda i: raw[i] - out[i], reverse=True)[: total - sum(out)]:
        out[i] += 1
    return out


def describe(c: list[int]) -> tuple[float | None, float | None]:
    """the mean and (population) standard deviation of correct before over the rows with a record, each band at its middle"""
    n = sum(c[:5])
    if not n:
        return None, None
    m = sum(c[k] * MIDS[k] for k in range(5)) / n
    return m, math.sqrt(sum(c[k] * (MIDS[k] - m) ** 2 for k in range(5)) / n)


def synth(core: dict, case: str = "same") -> dict:
    assert case in ("differ", "same", "early"), case
    c = json.loads(json.dumps(core))
    rnd = Lcg(183)
    fm = c.get("file_mix") or []
    assert fm, "the build has no crowned file (core.file_mix)"
    oldest = min(r["round"] for r in fm)
    for i, r in enumerate(fm):
        peak = [2, 2, 2, 3, 3, 1][i % 6]  # the band most rows fall in, varied over the files
        w = [0.4 + rnd.next() for _ in BANDS]
        w[peak] += 2.5
        w[5] *= 0.3
        if case == "early" or r["round"] == oldest:
            w[5] = sum(w[:5]) * 2  # mostly questions the defending model had no record of
        n_rows = int((r.get("file") or {}).get("n") or 64) * 2
        rows = split(n_rows, w)
        qs = [math.ceil(x / 2) for x in rows]
        mean, sd = describe(rows)
        tests = split(2000, [0.8, 1.6, 2.2, 2.0, 1.7, 0.3 + rnd.next() * 0.3])
        tm, tsd = describe(tests)
        r["bands"] = {"rows": dict(zip(BANDS, rows)), "questions": dict(zip(BANDS, qs)), "mean_rows": mean, "mean_questions": mean,
                      "sd_rows": sd, "sd_questions": sd, "n_rows": n_rows, "n_questions": sum(qs)}
        r["test_bands"] = dict(zip(BANDS, tests))
        r["test_mean"], r["test_sd"] = tm, tsd
    # the newest crown is still waiting for its retest
    newest = max(fm, key=lambda r: r["round"])
    for row in c.get("rounds", []):
        if row.get("round") == newest["round"]:
            row["crown_fate"] = "retest_pending"
            row["crown_status"] = "pending"
    if case != "early":
        for j, r in enumerate(sorted(fm, key=lambda r: r["round"])):
            if r["round"] == oldest:
                continue
            jitter = (j % 5 - 2) * 0.01
            if case == "differ":  # the crowns that held up trained on easier questions
                r["bands"]["mean_rows"] = (0.68 if fate_of(c, r["round"]) == "passed" else 0.42) + jitter
            else:  # no difference the data can tell: the same spread of averages in both groups
                r["bands"]["mean_rows"] = 0.52 + (0.06 if j % 2 else -0.06) + jitter
    return c


# ---------------------------------------------------------------------------------------------------------------
# serving


def site_root(tmp: Path, core: dict | None, data_dir: Path | None = None) -> Path:
    site = ROOT / "site"
    for name in ("js", "css", "vendor", "styles.css"):
        os.symlink(site / name, tmp / name)
    if data_dir is not None:
        os.symlink(data_dir, tmp / "data")
    else:
        (tmp / "data").mkdir()
        (tmp / "data" / "core.json").write_text(json.dumps(core), "utf-8")
    (tmp / "harness.html").write_text(HARNESS, "utf-8")
    return tmp


def url(srv: Served, **params: object) -> str:
    q = "&".join(f"{k}={v}" for k, v in params.items() if v is not None)
    return srv.url().replace("index.html", "harness.html") + ("?" + q if q else "")


def clean(page) -> None:
    errs = page.errors()
    assert not errs, "\n".join(errs)


def probe(page) -> dict:
    raw = page.body.attrs.get("data-probe", "")
    assert raw and not raw.startswith("error"), f"probe: {raw!r}"
    return json.loads(raw)


def serve(case: str):
    build = built("dist")
    core = synth(json.loads((build / "data" / "core.json").read_text("utf-8")), case)
    tmp = Path(tempfile.mkdtemp(prefix=f"trainbands-{case}-"))
    try:
        with Served(site_root(tmp, core)) as s:
            yield s, core
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


@pytest.fixture(scope="module")
def differ():
    yield from serve("differ")


@pytest.fixture(scope="module")
def same():
    yield from serve("same")


@pytest.fixture(scope="module")
def early():
    yield from serve("early")


def figure_of(page):
    return page.root.first(lambda n: n.tag == "figure" and "tb" in n.classes)


def reading_of(fig) -> str:
    return fig.first(lambda n: "ui-fig-reading" in n.classes).text()


# ---------------------------------------------------------------------------------------------------------------
# the checks


@pytest.mark.parametrize("case", ["differ", "same"])
def test_the_answer_and_the_comparison(case: str, request) -> None:
    s, core = request.getfixturevalue(case)
    m = model(core)
    assert m["groups"] is not None and m["groups"]["tell"] == (case == "differ"), m["groups"]  # the synthetic case itself
    page = dump(url(s), width=1440, height=2600)
    clean(page)
    fig = figure_of(page)
    assert fig is not None, "nothing drawn"
    assert fig.first(lambda n: "ui-fig-name" in n.classes).text() == "How hard is what winners train on?"
    assert reading_of(fig) == answer(m), (reading_of(fig), answer(m))
    verdict = fig.first(lambda n: "tb-verdict" in n.classes).text()
    assert verdict == groups_sentence(m), (verdict, groups_sentence(m))
    assert json.loads(page.body.attrs["data-summary"]) == summary(m)
    # the oldest file, mostly too early to tell, is left out and said to be
    note = fig.first(lambda n: "tb-note" in n.classes).text()
    assert note.startswith(f"Round {m['early'][0]['round']} is left out"), note
    # no "dominant", "mostly" or "no history" in what the reader sees
    words = fig.text()
    for bad in ("dominant", "mostly", "most of its training falls", "no history", "noise"):
        assert bad not in words.lower(), bad


def test_every_file_too_early_to_tell(early) -> None:
    s, core = early
    m = model(core)
    assert not m["counted"]
    page = dump(url(s), width=1440, height=1600)
    clean(page)
    fig = figure_of(page)
    assert reading_of(fig) == answer(m) and answer(m).startswith("Too early to tell")
    assert json.loads(page.body.attrs["data-summary"]) == "too early to tell"
    assert fig.first(lambda n: "tb-main" in n.classes) is None and fig.first(lambda n: "tb-groups" in n.classes) is None
    assert fig.first(lambda n: n.tag == "details" and "tb-fold" in n.classes) is not None  # More detail still there


@pytest.mark.parametrize("width,layout", [(1440, "rounds"), (400, "rows")])
@pytest.mark.parametrize("theme", ["light", "dark"])
def test_dots_by_fate(same, width: int, layout: str, theme: str) -> None:
    s, core = same
    m = model(core)
    tok = tokens(theme)
    colour = {"passed": tok["--good"], "failed": tok["--alarm"], "pending": tok["--grey"] if theme == "light" else tok["--ink-3"],
              "reverted": tok["--grey"] if theme == "light" else tok["--ink-3"]}
    page = dump(url(s, theme=theme), width=width, height=3200)
    clean(page)
    main = page.root.first(lambda n: "tb-main" in n.classes)
    svg = main.first(lambda n: n.tag == "svg")
    assert svg.attrs.get("data-layout") == layout
    dots = [c for c in svg.iter("circle") if c.attrs.get("data-fate")]
    assert sorted(int(d.attrs["data-round"]) for d in dots) == sorted(r["round"] for r in m["counted"])
    spreads = {int(r.attrs["data-spread"]): r for r in svg.iter("rect") if r.attrs.get("data-spread")}
    seen = set()
    for d in dots:
        rnd, fate = int(d.attrs["data-round"]), d.attrs["data-fate"]
        assert fate == m["fates"][rnd], (rnd, fate)
        seen.add(fate)
        if fate == "passed":  # filled, in the green
            assert d.attrs["fill"].lower() == colour[fate] and "stroke" not in d.attrs and d.attrs["r"] == "4.5", d.attrs
        elif fate == "failed":  # an open ring, in the red
            assert d.attrs["fill"].lower() == tok["--surface"] and d.attrs["stroke"].lower() == colour[fate] and d.attrs["r"] == "4", d.attrs
        else:  # small and grey
            assert d.attrs["fill"].lower() == colour[fate] and d.attrs["r"] == "3.5", d.attrs
        assert spreads[rnd].attrs["fill"].lower() == colour[fate]  # its spread in the same colour
    assert {"passed", "failed", "pending"} <= seen, seen
    # the key above the chart names every mark, in words
    part = next(p for p in page.root.find(lambda n: "tb-part" in n.classes) if p.first(lambda n: "tb-main" in n.classes))
    key = part.first(lambda n: "tb-legend" in n.classes).text()
    for words in ("held up", "failed its retest", "pending or reverted by hand", "spread of the file’s questions", "its test"):
        assert words in key, (words, key)


def test_the_table_view(same) -> None:
    s, core = same
    m = model(core)
    page = dump(url(s, probe="tables"), width=1440, height=3200)
    clean(page)
    tables = probe(page)["tables"]
    main = next(t["rows"] for t in tables if t["where"] == "main")
    head = main[0]
    assert head == ["Round", "uid", "Average", "Spread (standard deviation)", "Training rows", "Too early to tell", "Its test’s average",
                    "Its test’s spread", "Retest"], head
    want = []
    for r in m["crowns"]:
        b = r["bands"]
        sd = b.get("sd_rows")
        tsd = r.get("test_sd")
        want.append([str(r["round"]), str(r["uid"]), pct(b.get("mean_rows")), "n/a" if sd is None else f"±{pct(sd)}", f"{b['n_rows']:,}",
                     share_print(early_share(r)), pct(r.get("test_mean")), "n/a" if tsd is None else f"±{pct(tsd)}", FATE_WORDS[m["fates"][r["round"]]]])
    assert main[1:] == want, (main[1:3], want[:2])
    detail = next(t["rows"] for t in tables if t["where"] == "detail")
    assert detail[0][2:8] == ["0–20%", "20–40%", "40–60%", "60–80%", "80–100%", "Too early to tell"], detail[0]


def test_more_detail_is_closed_until_a_reader_opens_it(same) -> None:
    s, _core = same
    page = dump(url(s, probe="fold"), width=1440, height=2600)
    clean(page)
    got = probe(page)
    assert got["initial"] == {"open": False, "stored": None, "heat": False}, got["initial"]  # closed, nothing kept, not drawn
    assert got["byCode"] == {"open": True, "stored": None, "heat": True}, got["byCode"]  # opened by code: drawn, not kept
    assert got["byClick"]["open"] is True and got["byClick"]["stored"] == "open", got["byClick"]  # the reader's click is kept
    assert got["redrawn"] == {"open": True, "stored": "open", "heat": True}, got["redrawn"]  # and holds across a redraw
    assert got["closedByClick"]["open"] is False and got["closedByClick"]["stored"] == "closed", got["closedByClick"]
    assert got["redrawnClosed"]["open"] is False and got["redrawnClosed"]["heat"] is False, got["redrawnClosed"]
    # a choice kept from an earlier visit opens it with the page
    page = dump(url(s, stored="open"), width=1440, height=2600)
    fold = page.root.first(lambda n: n.tag == "details" and "tb-fold" in n.classes)
    assert "open" in fold.attrs and fold.first(lambda n: "tb-heat" in n.classes).first(lambda n: n.tag == "svg") is not None


def test_the_heatmap_is_as_wide_as_its_container(same) -> None:
    s, _core = same
    page = dump(url(s, probe="geom"), width=1440, height=2600)
    clean(page)
    got = probe(page)
    assert got["plotW"] >= 1100, got  # the block spans the page's column
    assert abs(got["heatW"] - got["containerW"]) <= 1 and abs(got["svgW"] - got["heatW"]) <= 1, got
    assert got["scroll"]["scroll"] <= got["scroll"]["client"] + 1, got  # nothing to scroll at this width
    assert got["main"]["layout"] == "rounds" and abs(got["main"]["w"] - got["main"]["box"]) <= 1, got["main"]


@pytest.mark.parametrize("mw", [None, 320])
def test_the_label_column_is_pinned_on_a_phone(same, mw) -> None:
    s, _core = same
    page = dump(url(s, probe="geom", mw=mw), width=400, height=3200)
    clean(page)
    got = probe(page)
    pin = got["pin"]
    assert abs(pin["after"]["lab"] - pin["before"]["lab"]) < 0.5, pin  # the labels stay put
    if got["scroll"]["scroll"] > got["scroll"]["client"] + 1:  # the bands scroll under them
        assert pin["scrolled"] > 0 and pin["after"]["cell"] < pin["before"]["cell"] - 1, pin
    if mw:
        assert got["scroll"]["scroll"] > got["scroll"]["client"] + 1, got["scroll"]  # too narrow for six columns: they scroll
    assert got["main"]["layout"] == "rows", got["main"]


@pytest.mark.parametrize("width", [1440, 400])
def test_no_text_overlaps_and_no_labels_on_the_marks(same, width: int) -> None:
    s, _core = same
    page = dump(url(s, probe="overlap"), width=width, height=3200)
    clean(page)
    got = probe(page)
    for name in ("main", "groups", "heat"):
        assert got[name]["n"] > 0 and not got[name]["overlaps"], (name, got[name]["overlaps"][:5])
    for name in ("main", "groups"):  # no crown's dot hides another's
        assert got[name]["dots"] > 1 and got[name]["gap"] >= 9, (name, got[name]["gap"])
    # the dot chart carries its scales only: percentages, rounds and (on its side) each row's round and uid
    allowed = re.compile(r"^(\d+%|\d+|round|round · uid|\d+ · \d+)$")
    assert all(allowed.match(t) for t in got["main"]["texts"]), [t for t in got["main"]["texts"] if not allowed.match(t)]
    allowed_g = re.compile(r"^(\d+%|held up \(\d+\)|failed its retest \(\d+\))$")
    assert all(allowed_g.match(t) for t in got["groups"]["texts"]), got["groups"]["texts"]


def test_the_switch_counts_questions(same) -> None:
    s, _core = same
    page = dump(url(s, probe="switch"), width=1440, height=2600)
    clean(page)
    got = probe(page)
    assert got["buttons"] == ["rows", "questions"], got["buttons"]  # Rows | Questions only: no By round | By miner
    n_before = {c.split("/")[1] for c in got["before"]}
    n_after = {c.split("/")[1] for c in got["after"]}
    assert n_before != n_after, (n_before, n_after)  # rows, then each question once


def test_phone_width(same) -> None:
    s, _core = same
    for theme in ("light", "dark"):
        for stored in (None, "open"):
            page = dump(url(s, theme=theme, stored=stored), width=400, height=3200)
            clean(page)
            assert int(page.body.attrs.get("data-scrollw", "0")) <= 400, (theme, stored, page.body.attrs.get("data-scrollw"))


@pytest.mark.parametrize("name", ["dist", "dist_fixture"])
def test_real_builds(name: str) -> None:
    build = built(name)
    core = json.loads((build / "data" / "core.json").read_text("utf-8"))
    m = model(core)
    tmp = Path(tempfile.mkdtemp(prefix="trainbands-real-"))
    try:
        with Served(site_root(tmp, None, build / "data")) as s:
            page = dump(url(s), width=1440, height=2400)
            clean(page)
            fig = figure_of(page)
            if not m["crowns"]:
                assert fig is None and page.body.attrs.get("data-drawn") == "0", "drawn without bands"
                return
            assert fig is not None
            assert reading_of(fig) == answer(m), (reading_of(fig), answer(m))
            assert json.loads(page.body.attrs["data-summary"]) == summary(m)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--harness":
        Path(sys.argv[2]).write_text(HARNESS, "utf-8")
        print(f"wrote {sys.argv[2]}")
    elif len(sys.argv) == 5 and sys.argv[1] == "--synth":
        Path(sys.argv[4]).write_text(json.dumps(synth(json.loads(Path(sys.argv[3]).read_text("utf-8")), sys.argv[2])), "utf-8")
        print(f"wrote {sys.argv[4]}")
    else:
        print(__doc__)
