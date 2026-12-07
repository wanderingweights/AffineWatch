""""Does training on a difficulty band help that band?" (site/js/bandhelp.js), in a real (headless) browser.

A bare harness page (HARNESS below) loads styles.css, css/progress.css and css/bandhelp.css, fetches data/core.json and calls
render(mount, core, ctx) in a page section's mount, as the Training difficulty fold-out on Progress does. It is served from
a temporary folder that links site/ (the code as it is now) and holds a core.json:

  * the fit itself: bandSlope and bandRank on point sets written here (ties, a crown of one point, a crown whose shares do
    not vary, points without a count, two crowns, one crown), against the same fit recomputed here; and the t points
    against their known values;
  * synthetic copies of the build's core with band_gain and band_gain_retest written here, whose within-crown slope is
    known: positive (the reading says more gain), zero (no sign), and one whose slope between crowns is positive while the
    slope within crowns is negative (the reading follows the within-crown slope); too few crowns; no gain by band at all
    (nothing drawn, no closed-row summary);
  * the reading, its numbers (to the last digit, from the figure's data attributes) and the context sentence, for the
    board's default window and for all rounds; the faint points (fewer than 30 questions, crowns reverted by hand);
  * "Crowning round | Retest": switches the reading, shows the quiet sentence in the crowning view only, is stored under
    localStorage aw-bandhelp-view and holds when the page is loaded again;
  * the hover (round, uid, share, gain, question count), the table view (a row per point, with its standard error);
  * no text of the panels overlaps another at 1440 and 400 px; no sideways scroll at 400 px, light and dark; no "current
    model" or "noise";
  * the real data: every build whose core carries band_gain (dist/ once the pipeline writes it), and the core named by the
    environment variable AW_BANDGAIN_CORE when it is set.

`python3 tests/test_bandhelp_dom.py --harness OUT.html` writes the harness page; `--synth KIND OUT.json` a synthetic core.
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

BANDS = ["b0", "b20", "b40", "b60", "b80"]
LABEL = {"b0": "0–20%", "b20": "20–40%", "b40": "40–60%", "b60": "60–80%", "b80": "80–100%"}
FIELD = {"crowning": "band_gain", "retest": "band_gain_retest"}
MIN_N = 30
MIN_CROWNS = 5
WINDOW = 30
MINUS = "−"
BANNED = re.compile(r"current model|noise", re.I)

HARNESS = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="color-scheme" content="light dark">
<title>Band help harness</title>
<link rel="stylesheet" href="styles.css">
<link rel="stylesheet" href="css/progress.css">
<link rel="stylesheet" href="css/bandhelp.css">
<script src="vendor/d3.min.js"></script>
<script>
  (function () {
    var t = new URLSearchParams(location.search).get("theme");
    if (t === "dark" || t === "light") document.documentElement.dataset.theme = t;
  })();
</script>
<script type="module">
import { render, summary, bandSlope, bandRank } from "./js/bandhelp.js";

const P = new URLSearchParams(location.search);
const mount = document.getElementById("bh-mount");
const body = document.body;
const wait = (ms) => new Promise((r) => setTimeout(r, ms));
const href = (t) => (t && t.round ? `?page=round&round=${t.round}` : "#");
const stored = () => { try { return localStorage.getItem("aw-bandhelp-view") || ""; } catch { return "blocked"; } };
const reading = () => mount.querySelector(".ui-fig-reading")?.textContent || "";
let win = P.get("win") === "all" ? "all" : "30";

async function main() {
  if (P.get("probe") === "fit") return fit();
  const core = await fetch("data/core.json").then((r) => (r.ok ? r.json() : null)).catch(() => null);
  const ctx = { core, get win() { return win; }, setWin(v) { win = v === "all" ? "all" : "30"; }, href, go() {}, rerender() { render(mount, core, ctx); } };
  if (P.get("view") && !sessionStorage.getItem("bh-phase")) try { localStorage.setItem("aw-bandhelp-view", P.get("view")); } catch { /* blocked */ }
  render(mount, core, ctx);
  body.dataset.summary = summary(core, ctx) || "";
  await wait(300);
  body.dataset.drawn = mount.querySelector("figure") ? "1" : "0";
  body.dataset.scrollw = String(document.documentElement.scrollWidth);
  if (P.get("probe")) await probe(P.get("probe")).catch((e) => { body.dataset.probe = "error: " + e.message; });
}

/** the fit on the point sets of data/fit_cases.json */
async function fit() {
  const cases = await fetch("data/fit_cases.json").then((r) => r.json());
  body.dataset.fit = JSON.stringify(cases.map((c) => ({ slope: bandSlope(c), rank: bandRank(c) })));
}

/** what a test cannot do through --dump-dom: switch the view and load again, hover a dot, open the table view, measure */
async function probe(kind) {
  const out = {};
  if (kind === "switch") {
    if (sessionStorage.getItem("bh-phase") === "2") {
      const before = JSON.parse(sessionStorage.getItem("bh-before") || "{}");
      Object.assign(out, before, { reloaded: reading(), reloadedView: mount.querySelector("figure")?.dataset.view || "", storedAfter: stored(), quietAfter: mount.querySelectorAll(".bh-quiet").length });
    } else {
      const first = { before: reading(), beforeView: mount.querySelector("figure")?.dataset.view || "", quietBefore: mount.querySelectorAll(".bh-quiet").length };
      mount.querySelector('.bh-ctl button[data-value="crowning"]').click();
      await wait(300);
      Object.assign(first, { after: reading(), afterView: mount.querySelector("figure")?.dataset.view || "", quiet: [...mount.querySelectorAll(".bh-quiet")].map((n) => n.textContent), stored: stored() });
      sessionStorage.setItem("bh-before", JSON.stringify(first));
      sessionStorage.setItem("bh-phase", "2");
      location.reload();
      await wait(100000); // the page goes; the reloaded one finishes the probe
    }
  } else if (kind === "hover") {
    const dot = mount.querySelector(`.bh-plot [data-crown="${P.get("crown")}"][data-band="${P.get("band")}"]`);
    if (!dot) throw new Error("no such dot");
    const svg = dot.ownerSVGElement;
    const b = dot.getBoundingClientRect();
    const pad = svg.lastElementChild.querySelector("rect");
    pad.dispatchEvent(new PointerEvent("pointermove", { clientX: b.x + b.width / 2, clientY: b.y + b.height / 2, bubbles: true }));
    await wait(100);
    const t = document.querySelector(".tip");
    out.title = t?.querySelector("h5")?.textContent || "";
    out.sub = t?.querySelector(".tsub")?.textContent || "";
    out.rows = [...(t?.querySelectorAll(".tr") || [])].map((r) => [r.querySelector(".tl").textContent, r.querySelector(".tv").textContent]);
    out.detail = t?.querySelector(".tdetail")?.textContent || "";
    out.rings = [...svg.querySelectorAll("circle[visibility=visible]")].length;
  } else if (kind === "table") {
    const d = mount.querySelector("details.pg-tv");
    d.open = true;
    d.dispatchEvent(new Event("toggle"));
    await wait(300);
    out.head = [...d.querySelectorAll("thead th")].map((c) => c.textContent.trim());
    out.rows = [...d.querySelectorAll("tbody tr")].map((tr) => [...tr.children].map((c) => c.textContent.trim()));
  } else if (kind === "overlap") {
    const texts = [...mount.querySelectorAll(".bh-plot svg text")].map((t) => ({ s: t.textContent, b: t.getBoundingClientRect() }));
    out.n = texts.length;
    out.overlaps = [];
    for (let i = 0; i < texts.length; i++)
      for (let j = i + 1; j < texts.length; j++) {
        const a = texts[i].b, c = texts[j].b;
        if (a.left < c.right - 0.5 && c.left < a.right - 0.5 && a.top < c.bottom - 0.5 && c.top < a.bottom - 0.5) out.overlaps.push([texts[i].s, texts[j].s]);
      }
    const svg = mount.querySelector(".bh-plot svg");
    out.svgRight = svg ? svg.getBoundingClientRect().right : null;
    out.textRight = Math.max(...texts.map((t) => t.b.right));
  }
  body.dataset.probe = JSON.stringify(out);
}
main().catch((e) => { body.dataset.probe = "error: " + e.message; console.error(e); });
</script>
</head>
<body>
<main class="wrap"><div class="pg"><section class="sec pg-sec" id="bandhelp"><div class="sec-body" id="bh-mount"></div></section></div></main>
</body>
</html>
"""


# ---------------------------------------------------------------------------------------------------------------
# the fit and the words, recomputed


def t975(df: float) -> float:
    """the 97.5% point of Student's t: exact for df 1 to 4, the Cornish-Fisher expansion (Abramowitz and Stegun 26.7.5)"""
    exact = [math.nan, 12.7062, 4.3027, 3.1824, 2.7764]
    if not df >= 1:
        return math.nan
    if float(df).is_integer() and df < len(exact):
        return exact[int(df)]
    z = 1.959963985
    g1 = (z**3 + z) / 4
    g2 = (5 * z**5 + 16 * z**3 + 3 * z) / 96
    g3 = (3 * z**7 + 19 * z**5 + 17 * z**3 - 15 * z) / 384
    g4 = (79 * z**9 + 776 * z**7 + 1482 * z**5 - 1920 * z**3 - 945 * z) / 92160
    return z + g1 / df + g2 / df**2 + g3 / df**3 + g4 / df**4


def by_crown(points: list[dict]) -> list[list[dict]]:
    by: dict = {}
    for p in points:
        if p.get("crown") is None or not isinstance(p.get("share"), (int, float)) or not isinstance(p.get("gain"), (int, float)):
            continue
        if isinstance(p.get("n"), (int, float)) and p["n"] < MIN_N:
            continue
        by.setdefault(p["crown"], []).append(p)
    return list(by.values())


def within(points: list[dict]) -> list[tuple[object, list[tuple[float, float]]]]:
    out = []
    for ps in by_crown(points):
        if len(ps) < 2:
            continue
        mx = sum(p["share"] for p in ps) / len(ps)
        my = sum(p["gain"] for p in ps) / len(ps)
        g = [(p["share"] - mx, p["gain"] - my) for p in ps]
        if sum(x * x for x, _ in g) > 0:
            out.append((ps[0]["crown"], g))
    return out


def band_slope(points: list[dict]) -> dict | None:
    """each crown centred on its own means; one least-squares slope through all; CR1 standard error by crown; t on G - 1"""
    groups = [g for _, g in within(points)]
    G = len(groups)
    if G < 2:
        return None
    sxx = sum(x * x for g in groups for x, _ in g)
    sxy = sum(x * y for g in groups for x, y in g)
    b = sxy / sxx
    meat = sum(sum(x * (y - b * x) for x, y in g) ** 2 for g in groups)
    se = math.sqrt(G / (G - 1) * meat) / sxx
    t = t975(G - 1)
    return {"slope": b * 0.1, "lo": (b - t * se) * 0.1, "hi": (b + t * se) * 0.1, "se": se * 0.1, "n": sum(len(g) for g in groups), "crowns": G}


def ranks(xs: list[float]) -> list[float]:
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    out = [0.0] * len(xs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        for k in range(i, j + 1):
            out[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return out


def spearman(xs: list[float], ys: list[float]) -> float | None:
    if len(xs) < 4:
        return None
    rx, ry = ranks(xs), ranks(ys)
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    sxy = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    sxx = sum((a - mx) ** 2 for a in rx)
    syy = sum((b - my) ** 2 for b in ry)
    return sxy / math.sqrt(sxx * syy) if sxx > 0 and syy > 0 else None


def band_rank(points: list[dict]) -> dict | None:
    rs = [r for ps in by_crown(points) if (r := spearman([p["share"] for p in ps], [p["gain"] for p in ps])) is not None]
    if len(rs) < 2:
        return None
    m = sum(rs) / len(rs)
    sd = math.sqrt(sum((r - m) ** 2 for r in rs) / (len(rs) - 1))
    h = t975(len(rs) - 1) * sd / math.sqrt(len(rs))
    return {"rho": m, "lo": m - h, "hi": m + h, "crowns": len(rs)}


def js_fixed(x: float, digits: int) -> str:
    """Number.prototype.toFixed: the exact value, halves away from zero"""
    q = Decimal(abs(x)).quantize(Decimal(1).scaleb(-digits), rounding=ROUND_HALF_UP)
    return ("-" if x < 0 and q != 0 else "") + f"{q:.{digits}f}"


def sgn(v: float, digits: int = 1) -> str:
    s = js_fixed(abs(v), digits)
    if float(s) == 0:
        return f"{0:.{digits}f}"
    return ("+" if v > 0 else MINUS) + s


def pct(p: float) -> str:
    return js_fixed(p * 100, 0).replace("-", MINUS) + "%"


def fmt_int(n: float) -> str:
    return f"{int(n):,}".replace("-", MINUS)


def plural(n: int, one: str) -> str:
    return f"{fmt_int(n)} {one if n == 1 else one + 's'}"


def answer(fit: dict | None, k: int, view: str) -> tuple[str, str]:
    if fit is None or fit["crowns"] < MIN_CROWNS:
        n = fit["crowns"] if fit else k
        if n > 0:
            return "few", f"Too few crowns to tell yet: {plural(n, 'crown')} in these rounds"
        return "few", f"Too few crowns to tell yet: no crown in these rounds has a gain by band {'at its retest' if view == 'retest' else 'in its round'}"
    nums = f"{sgn(fit['slope'])} points per 10% more training (range {sgn(fit['lo'])} to {sgn(fit['hi'])})"
    if fit["lo"] <= 0 <= fit["hi"]:
        return "none", f"No sign that training in a band helps it: {nums}"
    more = fit["lo"] > 0
    return ("more" if more else "less"), f"Training more in a band goes with {'more' if more else 'less'} gain there: {nums}"


def total_rows(r: dict) -> int:
    """every training row of a file, as the heatmap counts them: n_rows, else the rows of every band, too early to tell too"""
    b = r.get("bands") or {}
    if isinstance(b.get("n_rows"), (int, float)):
        return b["n_rows"]
    return sum(max(0, (b.get("rows") or {}).get(k) or 0) for k in BANDS + ["none"])


WHY_ROW = {"few": f"fewer than {MIN_N} questions", "left": "reverted by hand", "early": "all rows too early to tell", "alone": "no other band to compare with"}


def reverted(core: dict) -> set[int]:
    """readings.luck(core).leftOut: crowned rounds whose fate is "reverted" (crown_fate; crown_status never maps to it)"""
    return {r["round"] for r in core.get("rounds") or [] if r.get("winner_uid") is not None and r.get("crown_fate") == "reverted"}


def shown(core: dict, win: str) -> tuple[int, int]:
    axis = sorted({r["round"] for r in core.get("rounds") or [] if isinstance(r.get("round"), int)} | {r["round"] for r in core.get("file_mix") or [] if isinstance(r.get("round"), int)})
    rs = axis if win == "all" or len(axis) <= WINDOW else axis[-WINDOW:]
    return rs[0], rs[-1]


def model(core: dict, view: str = "retest", win: str = "30") -> dict:
    lo, hi = shown(core, win)
    left = reverted(core)
    points = []
    for r in core.get("file_mix") or []:
        if not lo <= r["round"] <= hi or not isinstance((r.get("bands") or {}).get("rows"), dict):
            continue
        rows = {b: max(0, r["bands"]["rows"].get(b) or 0) for b in BANDS}
        hist = sum(rows.values())
        total = total_rows(r)
        if total <= 0:
            continue
        for b in BANDS:
            g = (r.get(FIELD[view]) or {}).get(b)
            if not isinstance(g, dict) or not isinstance(g.get("n"), (int, float)) or not isinstance(g.get("gain"), (int, float)):
                continue
            points.append({"crown": r["round"], "uid": r.get("uid"), "band": b, "share": rows[b] / total, "k": rows[b], "of": total, "hist": hist,
                           "gain": g["gain"] * 100, "se": None if g.get("se") is None else g["se"] * 100, "n": g["n"],
                           "left": r["round"] in left, "few": g["n"] < MIN_N, "retest": r.get("retest_round")})
    counted = [p for p in points if not p["left"]]
    fit = band_slope(counted)
    kind, line = answer(fit, len({p["crown"] for p in counted if not p["few"]}), view)
    in_fit = [c for c, _ in within(counted)]
    for p in points:
        p["why"] = "left" if p["left"] else "few" if p["few"] else None if p["crown"] in in_fit else "alone" if p["hist"] > 0 else "early"
    return {"points": points, "counted": counted, "fit": fit, "rank": band_rank(counted), "kind": kind, "line": line,
            "rounds": (min(in_fit), max(in_fit)) if in_fit else None, "left": sorted({p["crown"] for p in points if p["left"]})}


def context(m: dict, view: str) -> str:
    k = m["fit"]["crowns"] if m["fit"] else 0
    what = "what the new model gained there over the old one at the retest" if view == "retest" else "what it gained there in the round it was crowned"
    span = "" if not m["rounds"] else (f", round {m['rounds'][0]}" if m["rounds"][0] == m["rounds"][1] else f", rounds {m['rounds'][0]} to {m['rounds'][1]}")
    left = ""
    if m["left"]:
        rs = [str(r) for r in m["left"]]
        left = f", leaving out {'round ' + rs[0] if len(rs) == 1 else 'rounds ' + ', '.join(rs[:-1]) + ' and ' + rs[-1]}, reverted by hand"
    return f"Each dot is a crown: its share of training in the band, against {what}; {plural(k, 'crown')} in the fit{span}{left}."


def naive_slope(points: list[dict]) -> float:
    """one least-squares slope over every point that counts, crowns ignored: what the cloud of dots alone suggests"""
    ps = [p for ps in by_crown(points) for p in ps]
    mx = sum(p["share"] for p in ps) / len(ps)
    my = sum(p["gain"] for p in ps) / len(ps)
    return sum((p["share"] - mx) * (p["gain"] - my) for p in ps) / sum((p["share"] - mx) ** 2 for p in ps) * 0.1


def between_slope(points: list[dict]) -> float:
    """the slope of the crowns' mean gains on their mean shares"""
    ms = [(sum(p["share"] for p in ps) / len(ps), sum(p["gain"] for p in ps) / len(ps)) for ps in by_crown(points)]
    mx = sum(a for a, _ in ms) / len(ms)
    my = sum(b for _, b in ms) / len(ms)
    return sum((a - mx) * (b - my) for a, b in ms) / sum((a - mx) ** 2 for a, _ in ms) * 0.1


# ---------------------------------------------------------------------------------------------------------------
# synthetic data


class Lcg:
    def __init__(self, seed: int) -> None:
        self.s = seed

    def next(self) -> float:
        self.s = (self.s * 1103515245 + 12345) % 2**31
        return self.s / 2**31


def crowns_of(core: dict) -> list[dict]:
    return sorted((r for r in core.get("file_mix") or [] if isinstance((r.get("bands") or {}).get("rows"), dict)), key=lambda r: r["round"])


def gains(shares: dict[str, float], level: float, slope: float, spread: float, rnd: Lcg, ns: dict[str, int]) -> dict:
    """gain in each band: the crown's level, plus `slope` points per 10% of training above the crown's own mean share (over
    the bands with MIN_N questions or more), plus a little scatter; a fraction, as the pipeline writes it"""
    counted = [b for b in BANDS if ns[b] >= MIN_N]
    mean = sum(shares[b] for b in counted) / len(counted)
    out = {}
    for b in BANDS:
        pts = level + slope * (shares[b] - mean) * 10 + (rnd.next() - 0.5) * spread
        out[b] = {"n": ns[b], "gain": pts / 100, "se": (2.5 + rnd.next()) / 100, "defender": 0.5, "challenger": 0.5 + pts / 100}
    out["none"] = {"n": 40, "gain": 0.01, "se": 0.02, "defender": 0.9, "challenger": 0.91}
    return out


def synth(core: dict, kind: str) -> dict:
    """kind: positive | zero | opposite | few | absent"""
    c = json.loads(json.dumps(core))
    rnd = Lcg({"positive": 11, "zero": 23, "opposite": 37, "few": 41, "absent": 53}[kind])
    fms = crowns_of(c)
    assert fms, "the build has no crowned file (core.file_mix)"
    for i, r in enumerate(fms):
        r.pop("band_gain", None)
        r.pop("band_gain_retest", None)
        if kind == "absent":
            continue
        if kind == "opposite":
            # two kinds of crown: A trains in three bands it has questions for (the other two have too few) and gains a lot
            # everywhere; B trains across all five and gains little. Within each crown, more training goes with less gain.
            a = i % 2 == 0
            r["bands"]["rows"] = {"b0": 20, "b20": 30, "b40": 40, "b60": 5, "b80": 5, "none": 3} if a else {"b0": 10, "b20": 15, "b40": 20, "b60": 25, "b80": 30, "none": 0}
            ns = {b: (20 if a and b in ("b60", "b80") else 150 + i) for b in BANDS}
            level, slope = (10.0, -2.0) if a else (-5.0, -2.0)
            crown_slope = slope
            spread = 0.4
        else:
            ns = {b: 90 + (i * 37 + k * 11) % 300 for k, b in enumerate(BANDS)}
            if i % 7 == 3:
                ns["b20"] = 18  # a band with too few questions: faint, out of the fit
            level = (i % 5 - 2) * 2.5
            slope, crown_slope = (2.0, 3.0) if kind == "positive" else (0.0, 0.0)
            spread = 0.6 if kind == "positive" else 4.0
        rows = r["bands"]["rows"]
        if kind == "opposite":
            r["bands"]["n_rows"] = sum(rows.values())
        total = total_rows(r)
        if total <= 0:
            continue  # no training rows: no shares, so no dots
        shares = {b: max(0, rows.get(b) or 0) / total for b in BANDS}
        if kind != "few" or i >= len(fms) - 3:
            r["band_gain_retest"] = gains(shares, level, slope, spread, rnd, ns)
        r["band_gain"] = gains(shares, level + 4, crown_slope, spread, rnd, ns)
        r["retest_round"] = r["round"] + 1
    return c


def fit_cases() -> list[list[dict]]:
    """point sets for bandSlope and bandRank, with the awkward cases in them"""
    rnd = Lcg(7)
    cases = []
    pts = []
    for c in range(12):
        sh = [rnd.next() for _ in BANDS]
        tot = sum(sh)
        for k, b in enumerate(BANDS):
            pts.append({"crown": 100 + c, "band": b, "share": sh[k] / tot, "gain": (rnd.next() - 0.45) * 12 + sh[k] / tot * 8, "n": [12, 45, 300, 29, 30][(c + k) % 5]})
    cases.append(pts)
    ties = [
        {"crown": 1, "share": 0.2, "gain": 1.0, "n": 50}, {"crown": 1, "share": 0.2, "gain": 3.0, "n": 50}, {"crown": 1, "share": 0.4, "gain": 2.0, "n": 50},
        {"crown": 1, "share": 0.1, "gain": -1.0, "n": 50}, {"crown": 1, "share": 0.1, "gain": 0.5, "n": 80},
        {"crown": 2, "share": 0.5, "gain": 4.0, "n": 60},  # one point: carries nothing
        {"crown": 3, "share": 0.3, "gain": 1.0, "n": 60}, {"crown": 3, "share": 0.3, "gain": 5.0, "n": 60},  # shares that do not vary
        {"crown": 4, "share": 0.05, "gain": -2.0}, {"crown": 4, "share": 0.25, "gain": 2.5}, {"crown": 4, "share": 0.45, "gain": 0.0},
        {"crown": 4, "share": 0.25, "gain": 1.0},  # no count: it counts
        {"crown": 5, "share": 0.0, "gain": 3.0, "n": 31}, {"crown": 5, "share": 0.6, "gain": -3.0, "n": 31}, {"crown": 5, "share": 0.3, "gain": 9.0, "n": 31},
        {"crown": 5, "share": 0.1, "gain": 0.0, "n": 31},
    ]
    cases.append(ties)
    cases.append([{"crown": "a", "share": 0.1, "gain": 1.0, "n": 99}, {"crown": "a", "share": 0.5, "gain": 3.0, "n": 99}, {"crown": "a", "share": 0.4, "gain": 4.0, "n": 99},
                  {"crown": "b", "share": 0.3, "gain": -1.0, "n": 99}, {"crown": "b", "share": 0.2, "gain": 2.0, "n": 99}])  # two crowns: t on 1
    cases.append([{"crown": 9, "share": 0.1, "gain": 1.0, "n": 99}, {"crown": 9, "share": 0.5, "gain": 3.0, "n": 99}])  # one crown: none
    return cases


# ---------------------------------------------------------------------------------------------------------------
# serving


def site_root(tmp: Path, core: dict | None, data_dir: Path | None = None) -> Path:
    site = ROOT / "site"
    for name in ("js", "css", "vendor", "styles.css"):
        os.symlink(site / name, tmp / name)
    (tmp / "data").mkdir()
    if data_dir is not None:
        os.symlink(data_dir / "core.json", tmp / "data" / "core.json")
    elif core is not None:
        (tmp / "data" / "core.json").write_text(json.dumps(core), "utf-8")
    (tmp / "data" / "fit_cases.json").write_text(json.dumps(fit_cases()), "utf-8")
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


def figure_of(page):
    return page.root.first(lambda n: n.tag == "figure" and "bh" in n.classes)


def text_of(fig, cls: str) -> str:
    n = fig.first(lambda n: cls in n.classes)
    return n.text() if n is not None else ""


@pytest.fixture(scope="module")
def base_core() -> dict:
    return json.loads((built("dist") / "data" / "core.json").read_text("utf-8"))


@pytest.fixture(scope="module")
def served(base_core):
    """one server per synthetic kind: {kind: (Served, core)}"""
    out, tmps, ctxs = {}, [], []
    try:
        for kind in ("positive", "zero", "opposite", "few", "absent"):
            core = synth(base_core, kind)
            tmp = Path(tempfile.mkdtemp(prefix=f"bandhelp-{kind}-"))
            tmps.append(tmp)
            s = Served(site_root(tmp, core))
            s.__enter__()
            ctxs.append(s)
            out[kind] = (s, core)
        yield out
    finally:
        for s in ctxs:
            s.__exit__(None, None, None)
        for t in tmps:
            shutil.rmtree(t, ignore_errors=True)


def check_figure(page, core: dict, view: str, win: str) -> dict:
    """the reading, its numbers to the last digit, and the context sentence, against the recomputation"""
    clean(page)
    m = model(core, view, win)
    fig = figure_of(page)
    assert fig is not None, "nothing drawn"
    assert fig.attrs.get("data-view") == view
    assert text_of(fig, "ui-fig-reading") == m["line"], (text_of(fig, "ui-fig-reading"), m["line"])
    assert fig.attrs.get("data-answer") == m["kind"]
    if m["fit"]:
        for k in ("slope", "lo", "hi", "se"):
            assert math.isclose(float(fig.attrs[f"data-{k}"]), m["fit"][k], rel_tol=1e-9, abs_tol=1e-12), (k, fig.attrs[f"data-{k}"], m["fit"][k])
        assert int(fig.attrs["data-n"]) == m["fit"]["n"] and int(fig.attrs["data-crowns"]) == m["fit"]["crowns"]
    if m["rank"]:
        for k, a in (("rho", "data-rho"), ("lo", "data-rho-lo"), ("hi", "data-rho-hi")):
            assert math.isclose(float(fig.attrs[a]), m["rank"][k], rel_tol=1e-9, abs_tol=1e-12), (k, fig.attrs[a], m["rank"][k])
    assert text_of(fig, "ui-fig-ctx") == context(m, view), (text_of(fig, "ui-fig-ctx"), context(m, view))
    # one dot per point; the faint ones are those not in the fit
    marks = fig.find(lambda n: n.attrs.get("data-crown") and n.attrs.get("data-band"))
    assert len(marks) == len(m["points"]), (len(marks), len(m["points"]))
    faint = {(int(n.attrs["data-crown"]), n.attrs["data-band"]) for n in marks if n.attrs.get("data-faint")}
    assert faint == {(p["crown"], p["band"]) for p in m["points"] if p["why"]}
    return m


# ---------------------------------------------------------------------------------------------------------------
# the checks


def test_t_points_are_close_to_their_known_values() -> None:
    known = {5: 2.570582, 10: 2.228139, 20: 2.085963, 25: 2.059539, 30: 2.042272, 60: 2.000298}
    for df, v in known.items():
        assert abs(t975(df) - v) < 3e-4, (df, t975(df), v)


def test_the_fit_matches_its_recomputation(served) -> None:
    s, _core = served["positive"]
    page = dump(url(s, probe="fit"), width=800, height=600)
    clean(page)
    got = json.loads(page.body.attrs["data-fit"])
    for case, g in zip(fit_cases(), got):
        want, rank = band_slope(case), band_rank(case)
        if want is None:
            assert g["slope"] is None, g
        else:
            for k in ("slope", "lo", "hi", "se"):
                assert math.isclose(g["slope"][k], want[k], rel_tol=1e-9, abs_tol=1e-12), (k, g["slope"], want)
            assert (g["slope"]["n"], g["slope"]["crowns"]) == (want["n"], want["crowns"])
        if rank is None:
            assert g["rank"] is None, g
        else:
            for k in ("rho", "lo", "hi"):
                assert math.isclose(g["rank"][k], rank[k], rel_tol=1e-9, abs_tol=1e-12), (k, g["rank"], rank)
            assert g["rank"]["crowns"] == rank["crowns"]
    assert got[1]["slope"]["crowns"] == 3  # crown 2 (one point) and crown 3 (shares that do not vary) carry nothing
    assert got[3]["slope"] is None  # one crown


def test_a_positive_slope_reads_more_gain(served) -> None:
    s, core = served["positive"]
    for win in ("30", "all"):
        m = check_figure(dump(url(s, win=win), width=1440, height=1800), core, "retest", win)
        assert m["kind"] == "more" and m["fit"]["slope"] > 0, m["line"]
        assert m["line"].startswith("Training more in a band goes with more gain there: +")


def test_a_zero_slope_reads_no_sign(served) -> None:
    s, core = served["zero"]
    page = dump(url(s, win="all"), width=1440, height=1800)
    m = check_figure(page, core, "retest", "all")
    assert m["kind"] == "none", m["line"]
    assert page.body.attrs.get("data-summary") == "no sign that training in a band helps it"


def test_between_and_within_crowns_disagree_and_the_reading_follows_within(served) -> None:
    s, core = served["opposite"]
    m = check_figure(dump(url(s, win="all"), width=1440, height=1800), core, "retest", "all")
    counted = [p for p in m["counted"]]
    assert between_slope(counted) > 0 and naive_slope(counted) > 0, (between_slope(counted), naive_slope(counted))
    assert m["fit"]["slope"] < 0 and m["kind"] == "less", m["line"]
    assert abs(m["fit"]["slope"] - (-2.0)) < 0.2, m["fit"]


def test_too_few_crowns_and_no_data(served) -> None:
    s, core = served["few"]
    page = dump(url(s, win="all"), width=1440, height=1800)
    m = check_figure(page, core, "retest", "all")
    assert m["kind"] == "few" and m["line"] == "Too few crowns to tell yet: 3 crowns in these rounds", m["line"]
    assert page.body.attrs.get("data-summary") == "too few crowns to tell yet"
    s, core = served["absent"]
    page = dump(url(s, win="all"), width=1440, height=1200)
    clean(page)
    assert figure_of(page) is None and page.body.attrs.get("data-drawn") == "0"
    assert page.body.attrs.get("data-summary") == ""
    sec = page.root.first(lambda n: n.attrs.get("id") == "bh-mount")
    assert not [k for k in sec.kids if not isinstance(k, str)], "the mount should stay empty"


def test_the_switch_changes_the_view_and_holds(served) -> None:
    s, core = served["positive"]
    page = dump(url(s, win="all", probe="switch"), width=1440, height=1800, budget_ms=20000)
    clean(page)
    got = probe(page)
    assert got["beforeView"] == "retest" and got["before"] == model(core, "retest", "all")["line"]
    assert got["quietBefore"] == 0
    assert got["afterView"] == "crowning" and got["after"] == model(core, "crowning", "all")["line"], got
    assert got["quiet"] == ["A crown is the entry that scored highest, so its gain in its own round is inflated; the retest is the fair view."]
    assert got["stored"] == "crowning" and got["storedAfter"] == "crowning"
    assert got["reloadedView"] == "crowning" and got["reloaded"] == got["after"] and got["quietAfter"] == 1


def test_the_crowning_view_and_the_crowns_reverted_by_hand(served) -> None:
    s, core = served["positive"]
    m = check_figure(dump(url(s, win="all", view="crowning"), width=1440, height=1800), core, "crowning", "all")
    if not reverted(core):
        pytest.skip("the build has no crown reverted by hand")
    assert m["left"], "a reverted crown with a gain by band"  # faint (checked above), named in the context, out of the fit
    assert not {p["crown"] for p in m["counted"]} & set(m["left"])
    # the retest view of the same crowns: the pipeline writes no retest by band for them here, so they are simply absent
    m2 = check_figure(dump(url(s, win="all", view="retest"), width=1440, height=1800), core, "retest", "all")
    assert m2["kind"] == "more"


def test_the_hover(served) -> None:
    s, core = served["positive"]
    m = model(core, "retest", "all")
    p = next(p for p in m["points"] if not p["few"] and not p["left"] and p["gain"] > 0 and p["k"] > 0)
    page = dump(url(s, win="all", probe="hover", crown=p["crown"], band=p["band"]), width=1440, height=1800)
    clean(page)
    got = probe(page)
    assert got["title"] == f"Round {p['crown']} · uid {p['uid']}", got
    assert got["rows"] == [
        [f"Its training at {LABEL[p['band']]}", f"{pct(p['share'])} ({fmt_int(p['k'])} of {fmt_int(p['of'])} rows)"],
        [f"Gain at the retest, round {p['retest']}", f"{sgn(p['gain'])} points"],
        ["Test questions in the band", fmt_int(p["n"])],
    ], got["rows"]
    same = sum(1 for q in m["points"] if q["crown"] == p["crown"])
    assert got["rings"] == same, (got["rings"], same)  # the dot and the same crown in its other bands


def test_the_table_view(served) -> None:
    s, core = served["positive"]
    page = dump(url(s, win="all", probe="table"), width=1440, height=1800)
    clean(page)
    got = probe(page)
    assert got["head"] == ["Round", "uid", "Its training in the band", "Gain at the retest, points", "Standard error, points", "Test questions", "In the fit"], got["head"]
    m = model(core, "retest", "all")
    rows = [r for r in got["rows"] if len(r) == 7]
    assert len(rows) == len(m["points"]), (len(rows), len(m["points"]))
    whys = {p["why"] for p in m["points"]}
    assert {"few", "early"} <= whys, whys  # the synthetic core has dots with too few questions and a file with no record
    for p in m["points"]:
        cells = [str(p["crown"]), str(p["uid"]), f"{pct(p['share'])} ({fmt_int(p['k'])} of {fmt_int(p['of'])} rows)", sgn(p["gain"]), js_fixed(p["se"], 1),
                 fmt_int(p["n"]), f"no: {WHY_ROW[p['why']]}" if p["why"] else "yes"]
        assert cells in rows, (cells, rows[:3])


@pytest.mark.parametrize("width", [1440, 400])
def test_no_text_of_the_panels_overlaps(served, width: int) -> None:
    s, _core = served["positive"]
    for view_url in (url(s, win="all", probe="overlap"),):
        page = dump(view_url, width=width, height=2400)
        clean(page)
        got = probe(page)
        assert got["n"] > 20 and not got["overlaps"], got["overlaps"]
        assert got["textRight"] <= got["svgRight"] + 0.5, got


def test_phone_width_light_and_dark(served) -> None:
    s, _core = served["opposite"]
    for theme in ("light", "dark"):
        page = dump(url(s, win="all", theme=theme), width=400, height=3000)
        clean(page)
        assert int(page.body.attrs.get("data-scrollw", "0")) <= 400, page.body.attrs.get("data-scrollw")


def test_no_banned_words(served) -> None:
    s, _core = served["opposite"]
    page = dump(url(s, win="all"), width=1440, height=1800)
    fig = figure_of(page)
    words = fig.text() + " " + " ".join(n.attrs.get("aria-label", "") for n in fig.iter())
    assert not BANNED.search(words), BANNED.search(words).group(0)


def real_cores() -> list[tuple[str, Path]]:
    out = [(name, ROOT / name / "data") for name in ("dist", "dist_fixture") if (ROOT / name / "data" / "core.json").exists()]
    extra = os.environ.get("AW_BANDGAIN_CORE")
    if extra and Path(extra).exists():
        out.append(("AW_BANDGAIN_CORE", Path(extra)))
    return out


@pytest.mark.parametrize("name,where", real_cores())
def test_the_real_data(name: str, where: Path) -> None:
    core_file = where if where.is_file() else where / "core.json"
    core = json.loads(core_file.read_text("utf-8"))
    has = any(isinstance(r.get("band_gain"), dict) or isinstance(r.get("band_gain_retest"), dict) for r in core.get("file_mix") or [])
    tmp = Path(tempfile.mkdtemp(prefix="bandhelp-real-"))
    try:
        with Served(site_root(tmp, core)) as s:
            page = dump(url(s), width=1440, height=1800)
            clean(page)
            if not has:
                assert figure_of(page) is None and page.body.attrs.get("data-drawn") == "0", "drawn without band_gain"
                pytest.skip(f"{name}: no band_gain in core.file_mix yet")
            check_figure(page, core, "retest", "30")
            check_figure(dump(url(s, win="all"), width=1440, height=1800), core, "retest", "all")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--harness":
        Path(sys.argv[2]).write_text(HARNESS, "utf-8")
    elif len(sys.argv) == 4 and sys.argv[1] == "--synth":
        base = json.loads((ROOT / "dist" / "data" / "core.json").read_text("utf-8"))
        Path(sys.argv[3]).write_text(json.dumps(synth(base, sys.argv[2])), "utf-8")
    else:
        print(__doc__)
