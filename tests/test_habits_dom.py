"""Habits on Progress (site/js/habits.js), in a real (headless) browser.

A bare harness page (HARNESS below) loads styles.css, css/progress.css and css/habits.css, fetches data/core.json and calls
render(mount, core, ctx) in a section's mount, twice, and load(core) twice, as Progress does for a block on a file of its own.
It is served from a temporary folder per case that links site/ (the code as it is now) and holds a core.json and the case's
data/habits.json, written here:

  * main: a habit that fell (looping), one that rose (checking), others flat; length as passed and failed medians; a habit
    with no values anywhere (guessing: "not measured yet", no chart); merged crowns; entries, a winner among them, and an
    entry whose file is not public; a pooled effect whose range leaves out zero (looping) and others that take it in, with
    the retest; the selected round has entries;
  * nosig: the pooled ranges all take in zero; nopooled: no pooled effect at all; noentries: the selected round has habits
    but no entries; missing: no file (nothing drawn, no closed line);
  * the real sample (scratchpad/habits/habits.json) when it exists, and the two builds' data/habits.json when they are
    there: this checkout's dist/ (the local build) and dist_fixture/ (tests/make_fixture.py).

Every reading and verdict is recomputed here and compared with the page: each panel's line (latest value, first, and the
change against two standard errors of the difference), the first figure's line, the pooled answer, the round's head and
its panels' lines, the closed line. Also: a key above each chart; no text on a plot but axis numbers and a cap value; no
two text boxes overlap at 1440 and 400 px; no sideways scroll at 400 px; the range from shownRounds is followed; one fetch
per build however often render and load are called; a click on a round in the first figure selects it.

`python3 tests/test_habits_dom.py --site OUT_DIR CASE` writes a harness folder (for screenshots).
"""

from __future__ import annotations

import json
import math
import os
import re
import sys
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_pages_dom import ROOT, SHELL, Served, dump  # noqa: E402

pytestmark = pytest.mark.skipif(not SHELL.exists(), reason="headless shell not installed")

SITE = ROOT / "site"
SAMPLE = Path(os.environ.get("AW_HABITS_SAMPLE", str(ROOT / "dist" / "data" / "habits.json")))
MINUS = "−"
Z = 1.96
FIRST, LAST = 150, 186  # the synthetic build's rounds
BANNED = re.compile(r"\bpaid\b|undone|noise|current model|color\b|behavior", re.I)

HARNESS = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="color-scheme" content="light dark">
<title>Habits harness</title>
<link rel="stylesheet" href="styles.css">
<link rel="stylesheet" href="css/progress.css">
<link rel="stylesheet" href="css/habits.css">
<script src="vendor/d3.min.js"></script>
<script>
  (function () {
    var q = new URLSearchParams(location.search);
    var t = q.get("theme");
    if (t === "dark" || t === "light") document.documentElement.dataset.theme = t;
    if (q.get("view")) try { localStorage.setItem("aw-habits-view", q.get("view")); } catch (e) { /* blocked */ }
    // count the requests for the habits file
    window.__hbFetches = 0;
    var f0 = window.fetch;
    window.fetch = function (u, o) { if (String(u).indexOf("habits.json") >= 0) window.__hbFetches++; return f0.call(this, u, o); };
  })();
</script>
</head>
<body style="padding: 16px; background: var(--page)">
<main id="main" class="pg"><div class="sec-body" id="habits-mount"></div></main>
<script type="module">
import { render, summary, load } from "./js/habits.js";

const P = new URLSearchParams(location.search);
const mount = document.getElementById("habits-mount");
const body = document.body;
const wait = (ms) => new Promise((r) => setTimeout(r, ms));
const listeners = [];
const ctx = {
  range: P.get("range") || "last30",
  selected: P.get("sel") ? Number(P.get("sel")) : null,
  select(r) { this.selected = r; for (const cb of listeners) cb(r); },
  onSelect(cb) { listeners.push(cb); },
  href: (t) => (t && t.round ? `?page=round&round=${t.round}` : "#"),
  go() {},
};
const texts = (root, sel) => [...root.querySelectorAll(sel)].map((n) => n.textContent.replace(/\s+/g, " ").trim());
const box = (n) => { const b = n.getBoundingClientRect(); return { x0: b.left, x1: b.right, y0: b.top, y1: b.bottom }; };
const hit = (a, b) => a.x0 < b.x1 - 0.5 && b.x0 < a.x1 - 0.5 && a.y0 < b.y1 - 0.5 && b.y0 < a.y1 - 0.5;

function snapshot() {
  const figs = {};
  for (const f of mount.querySelectorAll("figure.hb-fig")) {
    const id = ["hb-rounds", "hb-pooled", "hb-round"].find((c) => f.classList.contains(c));
    const plot = f.querySelector(".ui-fig-plot");
    const first = plot ? [...plot.children].find((c) => !c.classList.contains("ui-seg") && !c.classList.contains("hb-quiet")) : null;
    figs[id] = {
      reading: (f.querySelector(".ui-fig-reading")?.textContent || "").replace(/\s+/g, " ").trim(),
      panels: Object.fromEntries([...f.querySelectorAll(".hb-panel")].map((p) => [p.dataset.habit, (p.querySelector(".hb-read")?.textContent || "").replace(/\s+/g, " ").trim()])),
      key: first ? first.classList.contains("hb-key") : false,
      keys: texts(f, ".hb-key .ui-key"),
      view: f.dataset.view || null,
      round: f.dataset.round || null,
      quiet: texts(f, ".hb-quiet"),
      rows: [...f.querySelectorAll(".hb-frow[data-habit]")].map((r) => ({ habit: r.dataset.habit, d: Number(r.dataset.d), sig: r.dataset.sig })),
      marks: [...f.querySelectorAll(".hb-mark")].map((m) => ({ uid: m.dataset.uid, role: m.dataset.role, known: m.dataset.known, trusted: m.dataset.trusted })),
      merged: [...new Set([...f.querySelectorAll(".hb-merged")].map((m) => Number(m.dataset.round)))],
      ranges: [...f.querySelectorAll(".hb-panel")].flatMap((pn) => [...pn.querySelectorAll(".hb-range")].map((l) => ({ habit: pn.dataset.habit, round: Number(l.dataset.round), k: l.dataset.k, px: Math.abs(Number(l.getAttribute("y2")) - Number(l.getAttribute("y1"))) }))),
      dots: [...new Set([...f.querySelectorAll(".hb-dot[data-round]")].map((m) => Number(m.dataset.round)))].sort((a, b) => a - b),
    };
  }
  const svgs = [...mount.querySelectorAll("svg.hb-svg")];
  const overlaps = [];
  const plotText = [];
  for (const s of svgs) {
    const ts = [...s.querySelectorAll("text")].filter((t) => t.getBoundingClientRect().width > 0);
    for (const t of ts) plotText.push(t.textContent);
    const bs = ts.map((t) => ({ t: t.textContent, ...box(t) }));
    for (let i = 0; i < bs.length; i++) for (let j = i + 1; j < bs.length; j++) if (hit(bs[i], bs[j])) overlaps.push(`${bs[i].t} / ${bs[j].t}`);
  }
  return { figs, overlaps, plotText, about: (mount.querySelector(".hb-about")?.textContent || "").replace(/\s+/g, " ").trim(), kids: mount.children.length, text: mount.textContent };
}

async function main() {
  const core = await fetch("data/core.json").then((r) => r.json());
  render(mount, core, ctx);
  render(mount, core, ctx); // a second call on the same mount: no second fetch, the same drawing
  const file = await load(core);
  await load(core);
  body.dataset.summary = summary(core, file, ctx) ?? "";
  await wait(500);
  const out = snapshot();
  if (P.get("probe") === "click") {
    // a click on a round of the first figure selects it: the third figure follows
    const want = Number(P.get("click"));
    const dot = mount.querySelector(`.hb-rounds .hb-dot[data-round="${want}"]`);
    const svg = dot && dot.closest("svg");
    const rect = svg && svg.querySelector("rect[fill='transparent']");
    if (dot && rect) {
      const b = dot.getBoundingClientRect();
      rect.dispatchEvent(new MouseEvent("click", { bubbles: true, clientX: b.left + b.width / 2, clientY: b.top + b.height / 2 }));
      await wait(500);
      out.after = snapshot();
      out.selected = ctx.selected;
    }
  }
  body.dataset.out = JSON.stringify(out);
  body.dataset.fetches = String(window.__hbFetches);
  body.dataset.scrollw = String(document.documentElement.scrollWidth);
  body.dataset.innerw = String(window.innerWidth);
  body.dataset.done = "1";
}
main().catch((e) => { body.dataset.error = String((e && e.stack) || e); body.dataset.done = "1"; });
</script>
</body>
</html>
"""

# ---------------------------------------------------------------------------------------------------------------
# synthetic files


HABITS = [
    {"id": "cutoff", "name": "Cut off", "kind": "rate", "unit": "of answers", "lower_is_better": True},
    {"id": "looping", "name": "Looping", "kind": "rate", "unit": "of answers", "lower_is_better": True},
    {"id": "overthinking", "name": "Overthinking", "kind": "share", "unit": "of an answer after its final answer", "lower_is_better": True},
    {"id": "flipflops", "name": "Flip-flops", "kind": "count", "unit": "per answer", "lower_is_better": True},
    {"id": "no_final", "name": "No final answer", "kind": "rate", "unit": "of answers", "lower_is_better": True},
    {"id": "guessing", "name": "Guessing", "kind": "rate", "unit": "of answers", "lower_is_better": True},
    {"id": "checking", "name": "Checking", "kind": "count", "unit": "per answer", "lower_is_better": None},
    {"id": "consistency", "name": "Consistency", "kind": "rate", "unit": "of questions", "lower_is_better": False},
    {"id": "length", "name": "Length", "kind": "tokens", "unit": "tokens", "lower_is_better": None},
]
MERGED = {163, 170, 175, 181}
HABIT_ROUNDS = list(range(160, 187))


def wobble(r: int, k: int) -> float:
    """a fixed small wiggle in [-1, 1] by round and habit"""
    return math.sin(r * 1.7 + k * 2.3)


def value_of(hid: str, r: int, i: int) -> tuple[float, float]:
    t = (r - HABIT_ROUNDS[0]) / (HABIT_ROUNDS[-1] - HABIT_ROUNDS[0])
    if hid == "length":
        return 15300.0 + 40 * wobble(r, i), 510.0
    if hid == "looping":
        return 0.0445 - 0.0135 * t + 0.0008 * wobble(r, i), 0.0021
    if hid == "checking":
        return 0.301 + 0.118 * t + 0.004 * wobble(r, i), 0.0105
    base = {"cutoff": (0.0523, 0.0031), "overthinking": (0.2314, 0.0062), "flipflops": (0.4127, 0.0183), "no_final": (0.0187, 0.0019), "consistency": (0.6841, 0.0071)}[hid]
    return base[0] + 0.3 * base[1] * wobble(r, i), base[1]


RATES = {h["id"] for h in HABITS if h["kind"] == "rate"}


def wilson(k: int, n: int, z: float = Z) -> tuple[float, float]:
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, c - h), min(1.0, c + h)


def rate_cell(v: float, n: int) -> dict:
    """a rate as the pipeline writes it: k of n, v = k / n, the range v ± 1.96 se and never narrower than Wilson's"""
    k = int(round(v * n))
    v = k / n
    se = math.sqrt(v * (1 - v) / n)
    wl, wh = wilson(k, n)
    return {"v": v, "se": se, "n": n, "k": k, "lo": max(0.0, min(v - Z * se, wl)), "hi": max(v + Z * se, wh)}


def no_final_k(r: int) -> int:
    return 3 if r < 175 else 2 if r < 186 else 0


def entry(uid: int, role: str, known: bool, r: int, shift: float) -> dict:
    diffs = {}
    for i, h in enumerate(HABITS):
        if h["id"] == "guessing":
            continue
        if h["kind"] == "tokens":
            diffs[h["id"]] = {"d": 40.0 * shift + 25 * wobble(r + uid, i), "se": 31.0, "n": 1900}
        elif h["kind"] == "count":
            diffs[h["id"]] = {"d": 0.03 * shift + 0.01 * wobble(r + uid, i), "se": 0.012, "n": 1900}
        else:
            diffs[h["id"]] = {"d": 0.006 * shift + 0.002 * wobble(r + uid, i), "se": 0.0024, "n": 1900}
        x = diffs[h["id"]]
        if h["id"] in RATES and uid != 512:  # one entry without ranges of its own: the page falls back to ± 1.96 se
            x.update({"lo": x["d"] - Z * x["se"] - 0.0003, "hi": x["d"] + Z * x["se"] + 0.0003, "k": 40, "k_defender": 90, "n_defender": 4600})
    return {"uid": uid, "role": role, "file_known": known, "questions": 1900, "diffs": diffs}


def synthetic(case: str) -> dict:
    rounds = []
    for r in HABIT_ROUNDS:
        values = {}
        for i, h in enumerate(HABITS):
            if h["id"] == "guessing":
                continue
            v, se = value_of(h["id"], r, i)
            if h["id"] == "no_final":
                values[h["id"]] = rate_cell(no_final_k(r) / 4600, 4600)
            elif h["id"] in RATES:
                values[h["id"]] = rate_cell(v, 2300 if h["id"] == "consistency" else 4600)
            else:
                values[h["id"]] = {"v": v, "se": se, "n": 4600, "k": None, "lo": max(0.0, v - Z * se), "hi": v + Z * se}
        entries = []
        if r % 3 != 1:  # some rounds have no entries
            entries = [entry(700 + r % 7, "winner", True, r, -1.0), entry(301, "entry", False, r, 0.4), entry(512, "entry", True, r, 1.6), {**entry(640, "entry", False, r, 2.4), "trusted": False}]
        if case == "noentries" and r == 184:
            entries = []
        defender = {"answers": 4600, "questions": 2300, "values": values, "tokens_passed": {"median": 812 + 2 * (r - 160), "n": 2500}, "tokens_failed": {"median": 2340 - 5 * (r - 160), "n": 2100}}
        if case != "allonly":
            # the same questions: the all-questions values a little off, and flip-flops only on all questions
            # rates recounted on the same questions; shares and counts without a range of their own (the page's fallback)
            same = {k: rate_cell(x["v"] * 0.97, 1950 if k == "consistency" else 3900) if k in RATES else {"v": x["v"] * 0.97, "se": x["se"] * 1.1, "n": 3900} for k, x in values.items()}
            same["no_final"] = rate_cell(no_final_k(r) / 3900, 3900)
            # flip-flops: flat on the same questions, while on all questions they fall far (the pool's new mix)
            same["flipflops"] = {"v": 0.62 + 0.004 * wobble(r, 9), "se": 0.02, "n": 3900}
            fv = 0.854 - 0.37 * (r - HABIT_ROUNDS[0]) / (HABIT_ROUNDS[-1] - HABIT_ROUNDS[0])
            values["flipflops"] = {"v": fv, "se": 0.018, "n": 4600, "k": None, "lo": fv - Z * 0.018, "hi": fv + Z * 0.018}
            defender["values_same"] = same
            defender["questions_same"] = 1950
        rounds.append({"round": r, "merged": r in MERGED, "defender": defender, "entries": entries})
    pooled = {
        "cutoff": {"d": 0.0011, "lo": -0.0021, "hi": 0.0043, "crowns": 6},
        "looping": {"d": -0.0042, "lo": -0.0071, "hi": -0.0013, "crowns": 6},
        "overthinking": {"d": 0.0034, "lo": -0.0052, "hi": 0.0120, "crowns": 6},
        "flipflops": {"d": -0.012, "lo": -0.041, "hi": 0.017, "crowns": 6},
        "no_final": {"d": 0.0006, "lo": -0.0019, "hi": 0.0031, "crowns": 6},
        "checking": {"d": 0.021, "lo": -0.008, "hi": 0.050, "crowns": 6},
        "consistency": {"d": 0.0045, "lo": -0.0025, "hi": 0.0115, "crowns": 6},
        "length": {"d": -41.0, "lo": -97.0, "hi": 15.0, "crowns": 6},
    }
    retest = {k: {**v, "d": v["d"] * 0.8, "lo": v["lo"] * 0.8, "hi": v["hi"] * 0.8, "crowns": 5} for k, v in pooled.items()}
    if case == "nosig":
        # nothing leaves out zero, over too few crowns to rule much out, and no retest
        pooled = {k: {**v, "lo": -abs(v["d"]) - 0.01, "hi": abs(v["d"]) + 0.01, "crowns": 4} if k != "length" else {**v, "lo": -120.0, "hi": 80.0, "crowns": 4} for k, v in pooled.items()}
        retest = None
    out = {"generated_at": 1, "habits": HABITS, "rounds": rounds, "first_round": HABIT_ROUNDS[0], "last_round": HABIT_ROUNDS[-1]}
    if case != "nopooled":
        out["pooled"] = pooled
        if retest:
            out["pooled_retest"] = retest
    return out


def core_json() -> dict:
    return {"meta": {"build_id": "habits-test-1"}, "rounds": [{"round": r} for r in range(FIRST, LAST + 1)]}


# ---------------------------------------------------------------------------------------------------------------
# the readings, recomputed


def fixed(x: float, d: int) -> str:
    """JavaScript's Number.prototype.toFixed for a value of either sign"""
    v = Decimal(abs(x)).quantize(Decimal(1).scaleb(-d), rounding=ROUND_HALF_UP)
    s = f"{v:.{d}f}"
    return f"-{s}" if x < 0 else s


def fmt_int(v: float) -> str:
    return f"{int(Decimal(v).quantize(Decimal(1), rounding=ROUND_HALF_UP)):,}".replace("-", MINUS)


def fmt_pct(v: float, d: int = 1) -> str:
    return fixed(v * 100, d).replace("-", MINUS) + "%"


def sgn(v: float, d: int = 1) -> str:
    s = fmt_int(abs(v)) if d == 0 else fixed(abs(v), d)
    if float(s.replace(",", "")) == 0:
        return fixed(0, d)
    return ("+" if v > 0 else MINUS) + s


def plural(n: int, one: str, many: str | None = None) -> str:
    return f"{fmt_int(n)} {one if n == 1 else (many or one + 's')}"


class H:
    def __init__(self, d: dict) -> None:
        self.id = d["id"]
        self.name = (d.get("name") or d["id"]).strip()
        self.kind = d.get("kind") if d.get("kind") in ("rate", "share", "count", "tokens") else "rate"
        self.family = {"rate": "points", "share": "points", "count": "count", "tokens": "tokens"}[self.kind]
        self.unit = re.sub(r"^share of\s+", "of ", re.sub(r"^%\s*", "", d["unit"].strip()), flags=re.I) if isinstance(d.get("unit"), str) else ""
        self.scale = 100 if self.family == "points" else 1


def unit_of(h: H) -> str:
    return "per answer" if h.family == "count" else (h.unit or "tokens") if h.family == "tokens" else h.unit


def value_words(h: H, v: float, unit: bool = True) -> str:
    u = f" {unit_of(h)}" if unit and unit_of(h) else ""
    if h.family == "points":
        return f"{fmt_pct(v, 2 if abs(v) < 0.01 else 1)}{u}"
    if h.family == "count":
        return f"{fixed(v, 2).replace('-', MINUS)}{u}"
    return f"{fmt_int(v)}{u}"


def diff_unit(h: H) -> str:
    return "points" if h.family == "points" else unit_of(h)


def digits(h: H) -> int:
    return 1 if h.family == "points" else 2 if h.family == "count" else 0


def diff_words(h: H, d: float, unit: bool = True) -> str:
    u = diff_unit(h) if unit else ""
    return f"{sgn(d * h.scale, digits(h))}" + (f" {u}" if u else "")


def size_words(h: H, d: float, unit: bool = True) -> str:
    v = abs(d * h.scale)
    k = digits(h)
    u = diff_unit(h) if unit else ""
    return (fixed(v, k) if k else fmt_int(v)) + (f" {u}" if u else "")


def is_num(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def shown(file: dict, rng: str) -> list[dict]:
    axis = list(range(FIRST, LAST + 1))
    if rng == "all":
        a, b = axis[0], axis[-1]
    elif rng in ("last10", "last30"):
        n = 10 if rng == "last10" else 30
        a, b = axis[max(0, len(axis) - n)], axis[-1]
    else:
        m = re.match(r"^(\d+)-(\d+)?$", rng)
        a = max(axis[0], min(axis[-1], int(m[1])))
        b = axis[-1] if not m[2] else max(axis[0], min(axis[-1], int(m[2])))
    return [r for r in sorted(file.get("rounds") or [], key=lambda r: r["round"]) if a <= r["round"] <= b]


def want(file: dict, rng: str = "last30", sel: int | None = None, view: str | None = None) -> dict:
    hs = [H(h) for h in file.get("habits") or []]
    rounds = shown(file, rng)
    allr = sorted(file.get("rounds") or [], key=lambda r: r["round"])

    def val(r, h, field="values"):
        x = ((r.get("defender") or {}).get(field) or {}).get(h.id) or {}
        if not is_num(x.get("v")):
            return None
        se = x["se"] if is_num(x.get("se")) else None
        lo = x["lo"] if is_num(x.get("lo")) else (max(0.0, x["v"] - Z * se) if se is not None else None)
        hi = x["hi"] if is_num(x.get("hi")) else (x["v"] + Z * se if se is not None else None)
        return {**x, "se": se, "lo": lo, "hi": hi, "k": x["k"] if is_num(x.get("k")) else None}

    def tok(r, which):
        x = (r.get("defender") or {}).get(which) or {}
        return x if is_num(x.get("median")) else None

    def diff(e, h):
        x = (e.get("diffs") or {}).get(h.id) or {}
        return x if is_num(x.get("d")) else None

    def pooled_of(v, h):
        x = (file.get({"crowning": "pooled", "retest": "pooled_retest"}[v]) or {}).get(h.id) or {}
        return x if is_num(x.get("d")) else None

    measured = {}
    for h in hs:
        m = any((tok(r, "tokens_passed") or tok(r, "tokens_failed") or val(r, h)) if h.kind == "tokens" else val(r, h) for r in allr)
        m = m or any(diff(e, h) for r in allr for e in (r.get("entries") or []))
        m = m or bool(pooled_of("crowning", h) or pooled_of("retest", h))
        measured[h.id] = m
    panels, changes, bases = {}, [], {}
    def change(pts):
        if len(pts) < 2:
            return None
        (ra, a), (rb, b) = pts[0], pts[-1]
        d = b["v"] - a["v"]
        se = math.sqrt(a["se"] ** 2 + b["se"] ** 2) if is_num(a.get("se")) and is_num(b.get("se")) else None
        ranged = all(is_num(x.get(f)) for x in (a, b) for f in ("lo", "hi"))
        apart = ranged and (a["hi"] < b["lo"] or b["hi"] < a["lo"])
        beyond = se is not None and se > 0 and abs(d) > 2 * se
        few = (a.get("k") is not None and a["k"] < 5) or (b.get("k") is not None and b["k"] < 5)
        judged = se is not None or ranged
        return {"a": a, "b": b, "ra": ra, "d": d, "se": se, "few": few, "judged": judged, "meas": judged and not few and (apart or beyond)}

    for h in hs:
        if not measured[h.id]:
            continue
        same = [(r["round"], val(r, h, "values_same")) for r in rounds if val(r, h, "values_same")]
        allq = [(r["round"], val(r, h)) for r in rounds if val(r, h)]
        pts = same or allq
        basis = "same" if same else "all"
        if pts:
            (rb, b) = pts[-1]
            med = " (median)" if h.kind == "tokens" else ""
            head = f"{h.name}: {value_words(h, b['v'])}{med} in round {rb} on {'the same questions' if same else 'all questions'}"
            bases[h.id] = basis
            c = change(pts)
            if c is None:
                panels[h.id] = head
            elif basis != "same":
                panels[h.id] = f"{head} ({value_words(h, c['a']['v'], False)} in round {c['ra']})"
            else:
                noun = "questions" if re.match(r"^of\s+questions\b", h.unit, re.I) else "answers"
                if not c["judged"]:
                    verdict = f"{value_words(h, c['a']['v'], False)} in round {c['ra']}"
                elif c["few"]:
                    verdict = f"too few to tell since round {c['ra']} ({fmt_int(c['a']['k'] or 0)} and {fmt_int(c['b']['k'] or 0)} {noun})"
                elif c["meas"]:
                    verdict = f"{'down' if c['d'] < 0 else 'up'} {size_words(h, c['d'])} since round {c['ra']}"
                else:
                    verdict = f"no measurable change since round {c['ra']}"
                o = change(allq)
                note = f" (on all questions {value_words(h, o['a']['v'], False)} to {value_words(h, o['b']['v'], False)}: the test’s mix changed)" if c["judged"] and not c["few"] and not c["meas"] and o and o["meas"] else ""
                panels[h.id] = f"{head}, {verdict}{note}"
                if c["meas"]:
                    changes.append((abs(c["d"] / c["se"]), h, c["a"], c["ra"], c["d"]))
        if h.kind == "tokens":
            ps = [(r["round"], tok(r, "tokens_passed")["median"]) for r in rounds if tok(r, "tokens_passed")]
            fs = [(r["round"], tok(r, "tokens_failed")["median"]) for r in rounds if tok(r, "tokens_failed")]
            if ps or fs:
                at = max([x[0] for x in ps + fs])
                parts = [f"passed {fmt_int(v)}" for rr, v in ps if rr == at] + [f"failed {fmt_int(v)}" for rr, v in fs if rr == at]
                panels[f"{h.id}-split"] = f"{h.name} of passed and failed answers: {' · '.join(parts)} {unit_of(h)} in round {at} on all questions (medians)"
    short = None
    if not rounds:
        first = None
    elif changes:
        _, h, a, ra, d = max(changes, key=lambda c: c[0])
        size = fmt_pct(abs(d / a["v"]), 0) if a["v"] != 0 else size_words(h, d)
        first = short = f"{h.name} is {'down' if d < 0 else 'up'} {size} on the same questions since round {ra}"
    elif "same" in bases.values():
        first = short = f"No habit moved measurably on the same questions since round {rounds[0]['round']}"
    else:
        short = "No habit is called moved yet (all questions only)"
        first = f"{short}: the pool changed between rounds, so a change on all questions can come from the test rather than the model"

    # the pooled answer
    def has_view(v):
        return bool(file.get({"crowning": "pooled", "retest": "pooled_retest"}[v]))

    v = view if view and has_view(view) else ("retest" if has_view("retest") else ("crowning" if has_view("crowning") else None))
    pooled = None
    if v:
        rows = []
        for h in hs:
            p = pooled_of(v, h)
            if p:
                sig = is_num(p.get("lo")) and is_num(p.get("hi")) and (p["lo"] > 0 or p["hi"] < 0)
                rows.append((h, p, sig))
        if rows:
            crowns = max([0] + [p.get("crowns") or 0 for _, p, _ in rows])
            sig = [(h, p) for h, p, s in rows if s]
            few = f" ({plural(crowns, 'crown')}: too few to rule much out)" if crowns < 5 else ""
            few_short = f" ({plural(crowns, 'crown')})" if crowns < 5 else ""
            if not sig:
                count = f" ({plural(crowns, 'crown')})"
                reading = f"No habit moves measurably on untrained questions after a merged crown{few or count}"
                pshort = f"no measurable effect of merged crowns on untrained questions{few_short}"
            else:
                parts = []
                for h, p in sig:
                    lo, hi = abs(p["lo"] * h.scale), abs(p["hi"] * h.scale)
                    f = (lambda x, k=digits(h): fixed(x, k) if k else fmt_int(x))
                    parts.append(f"{'cut' if p['d'] < 0 else 'raise'} {h.name[0].lower() + h.name[1:]} by {size_words(h, p['d'])} ({f(min(lo, hi))} to {f(max(lo, hi))})")
                reading = f"Merged crowns {', '.join(parts)} on untrained questions{few}"
                best = max(sig, key=lambda x: abs(x[1]["d"]) / max(1e-12, (x[1]["hi"] - x[1]["lo"]) / 2))
                pshort = f"merged crowns {'cut' if best[1]['d'] < 0 else 'raise'} {best[0].name[0].lower() + best[0].name[1:]} on untrained questions by {size_words(best[0], best[1]['d'])}{few_short}"
            pooled = {"view": v, "reading": reading, "short": pshort, "rows": {h.id: s for h, _, s in rows}}

    # the round
    row = next((r for r in allr if r["round"] == sel), None) if sel is not None else None
    why = "selected" if row else None
    if not row:
        row = next((r for r in reversed(rounds) if any(e and any(diff(e, h) for h in hs) for e in (r.get("entries") or []))), None)
        why = "latest" if row else None
    rnd = None
    if row:
        ents = [e for e in (row.get("entries") or []) if e and any(diff(e, h) for h in hs)]
        ents.sort(key=lambda e: (0 if e.get("role") == "winner" else 1, e.get("uid") or 0))
        which = "the round selected on the page" if why == "selected" else "the latest round shown with entries"
        head = f"Round {row['round']}: {plural(len(ents), 'entry', 'entries')} against the defending model ({which})" if ents else f"Round {row['round']}: no entry to compare with the defending model ({which})"
        rp = {}
        for h in hs:
            marks = []
            for e in ents:
                x = diff(e, h)
                if not x:
                    continue
                se = x.get("se") if is_num(x.get("se")) else None
                lo = x["lo"] if is_num(x.get("lo")) else (x["d"] - Z * se if se is not None else None)
                hi = x["hi"] if is_num(x.get("hi")) else (x["d"] + Z * se if se is not None else None)
                marks.append({"e": e, "d": x["d"], "lo": lo, "hi": hi, "sig": lo is not None and (lo > 0 or hi < 0)})
            if not marks:
                continue
            used = [m for m in marks if m["e"].get("trusted") is not False]

            def one(m):
                return f"{'winner' if m['e'].get('role') == 'winner' else 'entry'} uid {m['e'].get('uid', 'n/a')} {diff_words(h, m['d'])}" + (f" ({diff_words(h, m['lo'], False)} to {diff_words(h, m['hi'], False)})" if m["lo"] is not None else "")

            if not used:
                rp[h.id] = f"{h.name}: no trusted entry"
            elif len(used) <= 2:
                rp[h.id] = f"{h.name}: {' · '.join(one(m) for m in used)}"
            else:
                w = next((m for m in used if m["e"].get("role") == "winner"), None)
                others = [m for m in used if m is not w]
                k = sum(1 for m in others if m["sig"])
                parts = [one(w)] if w else []
                parts.append(f"{k} of {len(others)} {'other ' if w else ''}entries {'differs' if k == 1 else 'differ'} measurably")
                rp[h.id] = f"{h.name}: {' · '.join(parts)}"
        rnd = {"round": row["round"], "head": head, "panels": rp, "entries": ents}
    # the closed line reads the default view (the retest when the file has it), whatever view the reader picked
    base = pooled if view is None else want(file, rng, sel, None)["pooled"]
    summary = " · ".join(x for x in [short, base["short"] if base else None] if x) if short or base else None
    return {"panels": panels, "first": first, "short": short, "pooled": pooled, "round": rnd, "summary": summary, "unmeasured": [h.name for h in hs if not measured[h.id]], "merged": sorted(r["round"] for r in rounds if r.get("merged") is True), "shown": [r["round"] for r in rounds]}


# ---------------------------------------------------------------------------------------------------------------
# the harness sites


def write_site(out: Path, file: dict | None) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    for name in ("styles.css", "css", "js", "vendor"):
        target = out / name
        if not target.exists():
            target.symlink_to(SITE / name)
    data = out / "data"
    data.mkdir(exist_ok=True)
    (data / "core.json").write_text(json.dumps(core_json()), "utf-8")
    if file is not None:
        (data / "habits.json").write_text(json.dumps(file), "utf-8")
    (out / "harness.html").write_text(HARNESS, "utf-8")
    return out


BUILDS = {"build": ROOT / "dist" / "data" / "habits.json", "fixture": ROOT / "dist_fixture" / "data" / "habits.json"}


def read_json(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text("utf-8")) if path.exists() else None
    except (OSError, ValueError):
        return None


def sample() -> dict | None:
    return read_json(SAMPLE)


CASES = {"main": lambda: synthetic("main"), "allonly": lambda: synthetic("allonly"), "nosig": lambda: synthetic("nosig"), "nopooled": lambda: synthetic("nopooled"), "noentries": lambda: synthetic("noentries"), "missing": lambda: None}

# (case, query, width)
RUNS = {
    "main": ("main", "?sel=185", 1440),
    "main400": ("main", "?sel=185&theme=dark", 400),
    "range": ("main", "?range=175-&sel=185", 1440),
    "latest": ("main", "", 1440),
    "crowning": ("main", "?view=crowning&sel=185", 1440),
    "click": ("main", "?sel=185&probe=click&click=178", 1440),
    "nosig": ("nosig", "?sel=185", 1440),
    "allonly": ("allonly", "?sel=185", 1440),
    "nopooled": ("nopooled", "?sel=185", 1440),
    "noentries": ("noentries", "?sel=184", 1440),
    "noentries400": ("noentries", "?sel=184", 400),
    "missing": ("missing", "", 1440),
}


class Run:
    def __init__(self, page, case: str, query: str) -> None:
        body = page.root.first(lambda n: n.tag == "body")
        self.attrs = body.attrs if body is not None else {}
        self.error = self.attrs.get("data-error")
        self.out = json.loads(self.attrs.get("data-out") or "{}")
        self.case = case
        self.query = query
        self.page = page


@pytest.fixture(scope="module")
def runs(tmp_path_factory) -> dict[str, Run]:
    tmp = tmp_path_factory.mktemp("habits")
    files = {k: f() for k, f in CASES.items()}
    real = sample()
    if real is not None:
        files["real"] = real
        RUNS.update({"real": ("real", "", 1440), "real400": ("real", "?theme=dark", 400)})
    for name, path in BUILDS.items():  # the local build and the fixture's, when they are built
        if (built := read_json(path)) is not None:
            files[name] = built
            RUNS.update({name: (name, "", 1440), f"{name}400": (name, "?theme=dark", 400)})
    for k, f in files.items():
        write_site(tmp / k, f)
    with Served(tmp) as s:
        base = f"http://127.0.0.1:{s.server.server_address[1]}"
        out = {}
        for key, (case, query, width) in RUNS.items():
            out[key] = Run(dump(f"{base}/{case}/harness.html{query}", width, 3600, 9000), case, query)
    return out, files


def q(run: Run, name: str) -> str | None:
    m = re.search(rf"[?&]{name}=([^&]+)", run.query)
    return m[1] if m else None


def expected(runs_files, key: str) -> dict:
    runs, files = runs_files
    r = runs[key]
    sel = q(r, "sel")
    return want(files[r.case], q(r, "range") or "last30", int(sel) if sel else None, q(r, "view"))


# ---------------------------------------------------------------------------------------------------------------
# the tests


def test_every_case_draws_without_errors(runs) -> None:
    rs, _ = runs
    errs = []
    for key, r in rs.items():
        if r.error:
            errs.append(f"{key}: {r.error[:300]}")
        if r.attrs.get("data-done") != "1":
            errs.append(f"{key}: the harness did not finish")
        errs += [f"{key}: {e}" for e in r.page.errors()]
    assert not errs, "\n".join(errs)


def test_no_file_draws_nothing(runs) -> None:
    r = runs[0]["missing"]
    assert r.out["kids"] == 0 and r.attrs.get("data-summary") == "", (r.out["kids"], r.attrs.get("data-summary"))


@pytest.mark.parametrize("key", ["main", "range", "latest", "nosig", "allonly", "nopooled", "noentries", "crowning", "real",
                                 "build", "fixture"])
def test_every_reading_is_recomputed(runs, key: str) -> None:
    rs, files = runs
    if key not in rs:
        pytest.skip(f"no {key} file yet")
    r = rs[key]
    w = expected(runs, key)
    figs = r.out["figs"]
    a = figs.get("hb-rounds")
    assert a is not None, "no first figure"
    assert a["reading"] == w["first"], (a["reading"], w["first"])
    assert a["panels"] == w["panels"], {k: (a["panels"].get(k), w["panels"].get(k)) for k in set(a["panels"]) | set(w["panels"]) if a["panels"].get(k) != w["panels"].get(k)}
    if w["pooled"] is None:
        assert "hb-pooled" not in figs
    else:
        b = figs["hb-pooled"]
        assert b["view"] == w["pooled"]["view"] and b["reading"] == w["pooled"]["reading"], (b["view"], b["reading"], w["pooled"])
        assert {x["habit"]: x["sig"] == "1" for x in b["rows"]} == w["pooled"]["rows"]
    if w["round"] is None:
        assert "hb-round" not in figs
    else:
        c = figs["hb-round"]
        assert c["round"] == str(w["round"]["round"]) and c["reading"] == w["round"]["head"], (c["round"], c["reading"], w["round"]["head"])
        assert c["panels"] == w["round"]["panels"], {k: (c["panels"].get(k), w["round"]["panels"].get(k)) for k in set(c["panels"]) | set(w["round"]["panels"]) if c["panels"].get(k) != w["round"]["panels"].get(k)}
    assert r.attrs.get("data-summary") == w["summary"], (r.attrs.get("data-summary"), w["summary"])


def test_the_closed_line_is_the_readings(runs) -> None:
    rs, _ = runs
    for key in ("main", "nosig", "nopooled", "allonly"):
        r = rs[key]
        figs = r.out["figs"]
        w = expected(runs, key)
        assert figs["hb-rounds"]["reading"].startswith(w["short"])
        parts = [w["short"]]
        if "hb-pooled" in figs:
            parts.append(w["pooled"]["short"])
        assert r.attrs.get("data-summary") == " · ".join(parts), key


def test_the_synthetic_cases_say_what_they_were_made_to(runs) -> None:
    w = expected(runs, "main")
    assert w["panels"]["looping"].startswith("Looping: ") and ", down " in w["panels"]["looping"], w["panels"]["looping"]
    assert ", up " in w["panels"]["checking"] and " per answer " in w["panels"]["checking"], w["panels"]["checking"]
    assert w["panels"]["cutoff"].endswith("no measurable change since round 160"), w["panels"]["cutoff"]
    # only the all-questions line moved: the line says so, and no move is called
    assert w["panels"]["flipflops"].startswith("Flip-flops: 0.62 per answer in round 186 on the same questions, no measurable change since round 160 (on all questions 0.85 to 0.48: the test’s mix changed)"), w["panels"]["flipflops"]
    assert w["panels"]["length"].startswith("Length: ") and "(median) in round 186 on the same questions" in w["panels"]["length"], w["panels"]["length"]
    assert w["panels"]["length-split"].startswith("Length of passed and failed answers: passed 864 · failed 2,210 tokens in round 186 on all questions"), w["panels"]["length-split"]
    assert w["first"].startswith("Checking is up") or w["first"].startswith("Looping is down"), w["first"]
    assert expected(runs, "allonly")["short"] == "No habit is called moved yet (all questions only)"
    assert expected(runs, "nosig")["pooled"]["reading"].endswith("(4 crowns: too few to rule much out)")
    # the retest by default (the crowning view times 0.8 in this file), the crowning round when the reader picks it
    assert w["pooled"]["view"] == "retest" and w["pooled"]["reading"].startswith("Merged crowns cut looping by 0.3 points (0.1 to 0.6)"), w["pooled"]["reading"]
    assert expected(runs, "crowning")["pooled"]["reading"].startswith("Merged crowns cut looping by 0.4 points (0.1 to 0.7)")
    assert expected(runs, "nosig")["pooled"]["reading"].startswith("No habit moves measurably"), expected(runs, "nosig")["pooled"]["reading"]
    assert expected(runs, "noentries")["round"]["head"].startswith("Round 184: no entry"), expected(runs, "noentries")["round"]["head"]
    assert "Guessing" in w["unmeasured"]


def test_a_habit_with_no_values_is_listed_not_drawn(runs) -> None:
    r = runs[0]["main"]
    assert "guessing" not in r.out["figs"]["hb-rounds"]["panels"]
    assert "Not measured yet: guessing." in r.out["about"], r.out["about"][-300:]


def test_the_range_is_followed(runs) -> None:
    rs, _ = runs
    a = rs["range"].out["figs"]["hb-rounds"]
    w = expected(runs, "range")
    assert a["dots"] and min(a["dots"]) >= 175, a["dots"][:5]
    assert a["merged"] == [m for m in w["merged"]], (a["merged"], w["merged"])
    assert "since round 175" in a["reading"] or a["reading"] == w["first"]
    full = rs["main"].out["figs"]["hb-rounds"]
    assert min(full["dots"]) == 160 and sorted(full["merged"]) == sorted(MERGED)


def test_the_round_is_the_selected_one_else_the_latest(runs) -> None:
    rs, _ = runs
    assert rs["main"].out["figs"]["hb-round"]["round"] == "185"
    latest = expected(runs, "latest")["round"]["round"]
    assert rs["latest"].out["figs"]["hb-round"]["round"] == str(latest) and "the latest round shown with entries" in rs["latest"].out["figs"]["hb-round"]["reading"]


def test_a_click_on_a_round_selects_it(runs) -> None:
    r = runs[0]["click"]
    assert r.out.get("selected") == 178, r.out.get("selected")
    assert r.out["after"]["figs"]["hb-round"]["round"] == "178"


def test_the_entry_whose_file_is_not_public_is_marked(runs) -> None:
    f = runs[0]["main"].out["figs"]["hb-round"]
    assert any(m["known"] == "0" for m in f["marks"]) and any(m["role"] == "winner" for m in f["marks"])
    assert any("not public" in k for k in f["keys"]), f["keys"]
    assert any(m["trusted"] == "0" for m in f["marks"]) and any(k.startswith("untrusted entry") for k in f["keys"]), f["keys"]


def test_the_view_switch(runs) -> None:
    rs, _ = runs
    assert rs["main"].out["figs"]["hb-pooled"]["view"] == "retest" and not rs["main"].out["figs"]["hb-pooled"]["quiet"]
    c = rs["crowning"].out["figs"]["hb-pooled"]
    assert c["view"] == "crowning" and c["quiet"] and "tilted" in c["quiet"][0], c
    # a file with the crowning round only: that view, its quiet sentence, no switch
    n = rs["nosig"].out["figs"]["hb-pooled"]
    assert n["view"] == "crowning" and n["quiet"] and "crowning round" in n["quiet"][0], n


def test_a_key_above_each_chart(runs) -> None:
    rs, _ = runs
    for key in ("main", "main400", "nosig", "noentries"):
        for fid, f in rs[key].out["figs"].items():
            if fid == "hb-round" and not f["panels"]:
                continue
            assert f["key"], f"{key} {fid}: no key right above the chart"


def test_no_text_on_a_plot_but_axis_numbers(runs) -> None:
    rs, _ = runs
    bad = []
    for key, r in rs.items():
        for t in r.out.get("plotText", []):
            if not re.fullmatch(r"[+−-]?[0-9][0-9,]*(\.[0-9]+)?%?", t.strip()):
                bad.append(f"{key}: {t!r}")
    assert not bad, bad[:10]


def test_no_text_overlaps(runs) -> None:
    rs, _ = runs
    bad = [f"{k}: {o}" for k, r in rs.items() for o in r.out.get("overlaps", [])]
    assert not bad, bad[:10]


def test_no_sideways_scroll_at_400(runs) -> None:
    rs, _ = runs
    for key in ("main400", "noentries400", "real400"):
        if key not in rs:
            continue
        a = rs[key].attrs
        assert int(a["data-scrollw"]) <= int(a["data-innerw"]), (key, a["data-scrollw"])


def test_one_fetch_per_build(runs) -> None:
    rs, _ = runs
    for key, r in rs.items():
        assert r.attrs.get("data-fetches") == "1", (key, r.attrs.get("data-fetches"))


def test_house_words(runs) -> None:
    rs, _ = runs
    bad = [f"{k}: {m.group(0)!r}" for k, r in rs.items() for m in BANNED.finditer(r.out.get("text", ""))]
    assert not bad, bad[:10]




def test_a_rare_rate_is_too_few_to_tell(runs) -> None:
    w = expected(runs, "main")
    assert ", too few to tell since round 160 (3 and 0 answers)" in w["panels"]["no_final"], w["panels"]["no_final"]
    assert runs[0]["main"].out["figs"]["hb-rounds"]["panels"]["no_final"] == w["panels"]["no_final"]
    assert not w["first"].startswith("No final answer"), "a rare rate cannot be the habit that moved most"


def test_a_rate_seen_no_times_has_a_visible_range(runs) -> None:
    ranges = runs[0]["main"].out["figs"]["hb-rounds"]["ranges"]
    zero = [x for x in ranges if x["habit"] == "no_final" and x["round"] == 186]
    assert zero and zero[0]["k"] == "0" and zero[0]["px"] >= 2, zero


def test_the_real_sample_reads_as_the_pipeline_says(runs) -> None:
    rs, files = runs
    if "real" not in rs:
        pytest.skip("no real sample yet")
    r = rs["real"]
    a = r.out["figs"]["hb-rounds"]["panels"]
    # rare rates: too few to tell; the reference values on the same questions; the all-questions moves are the test's mix
    if "looping" in a:
        assert "too few to tell" in a["looping"], a["looping"]
    if "flip_flops" in a:
        assert a["flip_flops"].startswith("Flip-flops: 0.52 per answer in round 186 on the same questions, no measurable change since round 168"), a["flip_flops"]
        assert "(on all questions 0.76 to 0.42: the test’s mix changed)" in a["flip_flops"], a["flip_flops"]
    if "consistency" in a:
        assert "46.2% of questions" in a["consistency"] and "(on all questions 47.3% to 58.0%: the test’s mix changed)" in a["consistency"], a["consistency"]
    assert r.attrs.get("data-summary") == "No habit moved measurably on the same questions since round 168 · no measurable effect of merged crowns on untrained questions (4 crowns)", r.attrs.get("data-summary")
    assert not any(x["sig"] == "1" for x in r.out["figs"]["hb-pooled"]["rows"]), "a pooled range leaves out zero"

if __name__ == "__main__":
    if len(sys.argv) >= 4 and sys.argv[1] == "--site":
        case = sys.argv[3]
        f = sample() if case == "real" else read_json(BUILDS[case]) if case in BUILDS else CASES[case]()
        print(write_site(Path(sys.argv[2]), f))
