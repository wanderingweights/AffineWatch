"""First-time passes (site/js/firstpass.js) on the Progress page, in a real (headless) browser.

Serves the live ``site/`` over the data of a build (``dist/`` and the fixture ``dist_fixture/``), with versions of
``data/gain_rounds.json``: none; the build's own with every ``first`` taken out; a synthetic one, the build's own rounds with
``first`` blocks written here (sides min16, min4 and any, with the running counts against luck; one round in the window has
none, one has a challenger left out), whose numbers the test knows; and a real file with version 2's fields: the build's own
when it has them, and the file named by the environment variable AW_FIRSTPASS_FILE when it is set. ``index.html`` gains a
small probe (one copy per scenario) that opens the block's fold-out and does what a reader does once the page has drawn:
switches the threshold and loads the page again; opens the table view; measures the text of every chart.

  * with the file missing, or with no round that has ``first``, the section takes no room;
  * the finding under the title, from the file's latest round at the threshold in view: "71 first-time passes so far
    against about 76 by luck (± 6) · 17 held against about 15 (± 4): no more than luck." (± one standard error; within two
    is no more than luck, above is more than luck, below is fewer than luck gives), and the closed fold-out's line (the
    module's summary) at the default threshold;
  * three rows: Held so far and First-time passes so far (each with the key above it, luck's range as a band, nothing named
    on the plot) and This round; every head reads the block's round with words before numbers; a round's set under ten
    questions says too few to read, a larger one names the challenger and the defending model against luck;
  * "16 or more attempts | 4 or more | any" (labels from the data's min_attempts) switches the side, is stored under
    localStorage "aw-first-min" as "16" | "4" | "any" and holds when the page is loaded again;
  * the table view has one row per round with data, newest first;
  * no text of a chart overlaps another, at 1440 and 400 px; no sideways scroll at 400 px; every link has the router's form;
    no text says "current model" or "noise".

Skipped when the headless shell or a build is missing.
"""

from __future__ import annotations

import json
import math
import os
import re
from concurrent.futures import ThreadPoolExecutor
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
from urllib.parse import parse_qs

import pytest

from tests.test_pages_dom import BUILDS, SHELL, Node, Page, Served, built, dump, load_core

ROOT = Path(__file__).resolve().parent.parent
SITE = ROOT / "site"

pytestmark = pytest.mark.skipif(not SHELL.exists(), reason="headless shell not installed")

WINDOW = 30
TOO_FEW = 10
THRESHOLDS = ["min16", "min4", "any"]
STORED = {"min16": "16", "min4": "4", "any": "any"}
VERDICT = {"luck": "no more than luck", "more": "more than luck", "fewer": "fewer than luck gives", "few": "too few in this range to tell"}
MIN_EXPECTED = 5  # luck's count under this is too small for the two-standard-error rule
CUMS = ["cum_first", "cum_never", "cum_held", "cum_expected", "cum_expected_held"]  # restarted at the range's first round
SES = ["cum_expected_se", "cum_expected_held_se"]  # their standard errors: the variances add
MINUS = "−"
BANNED = re.compile(r"current model|noise", re.I)
STYLE = '<link rel="stylesheet" href="css/firstpass.css">'
# the hook lines the page needs, written into the served copy while the repo's files lack them
HOOK_IMPORT = 'import { render as firstPass } from "./firstpass.js";'
HOOK_MOUNT = (
    '  const firstp = el("div", { class: "sec-body", id: "firstpass-mount" });\n'
    '  page.append(el("section", { class: "sec pg-sec", id: "firstpass" }, firstp));\n'
)
HOOK_DRAW = "  drawPart(firstp, () => firstPass(firstp, core, ctx));\n"
REAL_ENV = "AW_FIRSTPASS_FILE"


# ---------------------------------------------------------------------------------------------------------------
# the probe: what a reader does, written into the page


PROBE = r"""
<script>
(() => {
  const SCENARIO = "__SCENARIO__";
  const root = document.documentElement;
  const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
  const until = async (fn) => { for (let i = 0; i < 200; i++) { const v = fn(); if (v) return v; await sleep(50); } return null; };
  const sec = () => document.getElementById("firstpass");
  const finding = () => sec()?.querySelector(".fp-find")?.textContent || "";
  const stored = (k) => { try { return localStorage.getItem(k) || ""; } catch { return "blocked"; } };
  const box = () => { let b = document.getElementById("probe-log"); if (!b) { b = document.createElement("div"); b.id = "probe-log"; document.body.append(b); } return b; };
  const log = (cls, attrs, text) => { const d = document.createElement("div"); d.className = cls; for (const [k, v] of Object.entries(attrs)) d.setAttribute(k, v); d.textContent = text; box().append(d); };
  // a switch, then the same page again: what the first load saw comes back through sessionStorage
  const switchAndReload = async (value) => {
    if (sessionStorage.getItem("fp-phase") === "2") {
      for (const k of ["before", "after", "stored-now"]) root.setAttribute(`data-${k}`, sessionStorage.getItem(`fp-${k}`) || "");
      root.setAttribute("data-reloaded", finding());
      root.setAttribute("data-stored-min", stored("aw-first-min"));
      return;
    }
    sessionStorage.setItem("fp-before", finding());
    const b = sec()?.querySelector(`.ui-block-aside button[data-value="${value}"]`);
    if (!b) throw new Error(`no ${value} switch`);
    b.click();
    await sleep(500);
    sessionStorage.setItem("fp-after", finding());
    sessionStorage.setItem("fp-stored-now", stored("aw-first-min"));
    sessionStorage.setItem("fp-phase", "2");
    location.reload();
    await sleep(100000); // the page goes; the reloaded one finishes the probe
  };

  const SCENARIOS = {
    base: async () => {},
    min: () => switchAndReload("min4"),
    table: async () => {
      const d = sec()?.querySelector("details.gr-tv");
      if (!d) throw new Error("no table view");
      d.open = true;
      d.dispatchEvent(new Event("toggle"));
      await sleep(200);
      root.setAttribute("data-heads", [...d.querySelectorAll("thead th")].map((t) => t.textContent).join("|"));
      for (const tr of d.querySelectorAll("tbody tr")) {
        log("probe-row", { "data-cells": JSON.stringify([...tr.children].map((c) => c.textContent)), "data-links": JSON.stringify([...tr.querySelectorAll("a")].map((a) => a.getAttribute("href"))) }, "");
      }
    },
    // the house rule: no text of a chart touches another (the boxes measured, in every svg of the block)
    overlap: async () => {
      const out = [];
      let n = 0;
      for (const svg of sec()?.querySelectorAll("svg") || []) {
        const ts = [...svg.querySelectorAll("text")].filter((t) => t.textContent.trim()).map((t) => ({ s: t.textContent, b: t.getBoundingClientRect() }));
        n += ts.length;
        for (let i = 0; i < ts.length; i++)
          for (let j = i + 1; j < ts.length; j++) {
            const a = ts[i].b, c = ts[j].b;
            if (a.width && c.width && a.left < c.right - 0.5 && c.left < a.right - 0.5 && a.top < c.bottom - 0.5 && c.top < a.bottom - 0.5) out.push([ts[i].s, ts[j].s]);
          }
      }
      root.setAttribute("data-texts", String(n));
      root.setAttribute("data-overlaps", JSON.stringify(out));
    },
  };

  (async () => {
    await until(() => document.querySelector("#main .sec, #main .sec-error"));
    // Progress is a page of fold-outs: open the one that holds the block (its fold id), as a reader would
    const fold = document.querySelector("details#firstpass:not([open])");
    if (fold) fold.open = true;
    await sleep(3000); // the file arrives, the web font loads and the rows draw again
    try { await SCENARIOS[SCENARIO](); } catch (e) { root.setAttribute("data-probe-error", String((e && e.stack) || e)); }
    const mount = document.getElementById("firstpass-mount");
    const s = sec();
    root.setAttribute("data-mount-kids", String(mount ? mount.children.length : -1));
    root.setAttribute("data-sec-display", s ? getComputedStyle(s).display : "absent");
    root.setAttribute("data-scrollw", String(root.scrollWidth));
    root.setAttribute("data-innerw", String(window.innerWidth));
    root.setAttribute("data-probe", "done");
  })();
})();
</script>
"""


# ---------------------------------------------------------------------------------------------------------------
# the site to serve


def hooked_progress() -> str:
    """js/progress.js with the section's hook: the repo's own when it has it, else a copy with the hook lines added"""
    s = (SITE / "js" / "progress.js").read_text("utf-8")
    if "firstpass.js" in s:
        return s
    a = 'import { render as gainRounds } from "./gainrounds.js";\n'
    b = '  page.append(el("section", { class: "sec pg-sec", id: "gainrounds" }, gain));\n'
    c = "  drawPart(gain, () => gainRounds(gain, core, ctx));\n"
    for x in (a, b, c):
        assert x in s, f"progress.js no longer has {x!r}: update the hook lines of this test"
    return s.replace(a, a + HOOK_IMPORT + "\n").replace(b, b + HOOK_MOUNT).replace(c, c + HOOK_DRAW)


SCENARIOS = ("base", "min", "table", "overlap")


def composed(tmp: Path, name: str, variant: str, gain: dict | Path | None) -> Path:
    """A site folder: the live files of site/, the data of the build `name`, gain_rounds.json as given (a dict written as JSON,
    a file linked, or none), and the hooked progress.js. One page per scenario: t_<scenario>.html, index.html with the probe."""
    root = tmp / f"{name}-{variant}"
    root.mkdir()
    for child in SITE.iterdir():
        if child.name not in ("index.html", "data", "js"):
            (root / child.name).symlink_to(child)
    js = root / "js"
    js.mkdir()
    for f in (SITE / "js").iterdir():
        if f.name != "progress.js":
            (js / f.name).symlink_to(f)
    (js / "progress.js").write_text(hooked_progress(), "utf-8")
    data = root / "data"
    data.mkdir()
    for f in (ROOT / name / "data").iterdir():
        if not f.name.startswith("gain_rounds"):
            (data / f.name).symlink_to(f)
    if isinstance(gain, dict):
        (data / "gain_rounds.json").write_text(json.dumps(gain), "utf-8")
    elif isinstance(gain, Path):
        (data / "gain_rounds.json").symlink_to(gain)
    html = (SITE / "index.html").read_text("utf-8")
    if STYLE not in html:
        html = html.replace("</head>", f"{STYLE}\n</head>")
    for scenario in SCENARIOS:
        (root / f"t_{scenario}.html").write_text(html.replace("</body>", PROBE.replace("__SCENARIO__", scenario) + "</body>"), "utf-8")
    return root


# ---------------------------------------------------------------------------------------------------------------
# a synthetic file whose numbers the test knows, on the build's own rounds

# per threshold: the set's size by round, and how the running counts stand against luck (offset of luck from the count,
# its standard error): min16 inside luck's band, min4 below it, any above it; held likewise
SETS = {"min16": [2, 3, 12, 5, 1, 0, 4, 9], "min4": [10, 11, 14, 12, 16, 10, 13, 15], "any": [14, 15, 18, 16, 20, 14, 17, 19]}
LUCK = {"min16": (2.0, 6.2), "min4": (40.0, 10.0), "any": (-40.0, 10.0)}
LUCK_HELD = {"min16": (-1.0, 3.3), "min4": (1.0, 3.0), "any": (-15.0, 4.0)}
MINS = {"min16": 16, "min4": 4, "any": 1}


def side(i: int, key: str, uid: int | None, run: dict) -> dict:
    never = SETS[key][i % 8]
    solved = min(never, [0, 1, 2, 1, 3][i % 5] + (0 if key == "min16" else 1))
    held = min(solved, (i + 1) % 2 + (1 if solved >= 3 else 0))
    once = solved - held
    unseen = min(once, 1 if i % 3 == 0 else 0)
    run["first"] += solved
    run["held"] += held
    run["never"] += never
    e, se = LUCK[key]
    eh, seh = LUCK_HELD[key]
    out = {
        "never": never, "min_attempts": MINS[key], "any_model": solved, "first_held": held, "first_once": once, "first_unseen": unseen,
        "defender": min(never, i % 2), "defender_answers": min(never, i % 2), "defender_attempts": 2 * never,
        "challenger": min(never, solved), "challenger_attempts": never, "entries": {"500": [min(never, solved), never]},
        "expected_defender": 0.3 + 0.01 * i, "expected_se_defender": 0.5, "expected_challenger": 0.2 + 0.02 * i, "expected_se_challenger": 0.45,
        "cum_first": 40 + run["first"], "cum_never": 60 + run["never"], "cum_held": 12 + run["held"],
        "cum_expected": 40 + run["first"] + e + 0.37, "cum_expected_se": se + 0.01 * i,
        "cum_expected_held": max(0.0, 12 + run["held"] + eh + 0.21), "cum_expected_held_se": seh + 0.01 * i, "left_out": [],
    }
    if i == 7:  # a challenger whose answers do not count (an entry that could have learnt the keys): no count, no expectation
        out.update({"challenger": None, "challenger_attempts": None, "expected_challenger": None, "expected_se_challenger": None, "left_out": [uid] if uid is not None else []})
    return out


def synthetic(core: dict, gain: dict | None) -> dict:
    """the build's own gain rounds (or bare rounds of its core) with `first` on the last 24; the fifth of them has none"""
    base = {r["round"]: dict(r) for r in (gain or {}).get("rounds", []) if isinstance(r, dict) and isinstance(r.get("round"), int)}
    for r in sorted(x["round"] for x in core["rounds"]):
        base.setdefault(r, {"round": r, "uid": 500, "role": "best", "n": 2000})
    rounds = [base[r] for r in sorted(base)]
    for r in rounds:
        r.pop("first", None)
    runs = {k: {"first": 0, "held": 0, "never": 0} for k in THRESHOLDS}
    for i, r in enumerate(rounds[-24:]):
        if i != 4:
            r["first"] = {k: side(i, k, r.get("uid"), runs[k]) for k in THRESHOLDS}
    return {**(gain or {"generated_at": 1, "topics": {}}), "rounds": rounds}


def without_first(gain: dict | None, core: dict) -> dict:
    """the build's own file, or bare rounds of its core, with no `first` anywhere"""
    g = json.loads(json.dumps(gain)) if gain else {"generated_at": 1, "topics": {}, "rounds": [{"round": r["round"], "n": 2000} for r in core["rounds"]]}
    for r in g.get("rounds", []):
        if isinstance(r, dict):
            r.pop("first", None)
    return g


def has_v2(gain: dict | None) -> bool:
    """a file with version 2's running counts against luck"""
    return bool(gain) and any(isinstance(r, dict) and isinstance(((r.get("first") or {}).get(k) or {}).get("cum_expected"), (int, float)) for r in gain.get("rounds", []) for k in THRESHOLDS)


# ---------------------------------------------------------------------------------------------------------------
# what the page should say, worked out here


def js_fixed(x: float, digits: int) -> str:
    """Number.prototype.toFixed: the exact value, halves away from zero"""
    q = Decimal(abs(x)).quantize(Decimal(1).scaleb(-digits), rounding=ROUND_HALF_UP)
    return (MINUS if x < 0 and q != 0 else "") + f"{q:.{digits}f}"


def fmt_int(n: float) -> str:
    return f"{round(n):,}"


def plural(n: int, one: str, many: str | None = None) -> str:
    return f"{fmt_int(n)} {one if n == 1 else many or one + 's'}"


def about(v: float) -> str:
    return f"about {js_fixed(v, 1 if v < 10 else 0)}"


def pm(se: float) -> str:
    return f"± {js_fixed(se, 1 if se < 1 else 0)}"


def num(v):
    return v if isinstance(v, (int, float)) and not isinstance(v, bool) else None


def verdict(k, e, se) -> str | None:
    if num(k) is None or num(e) is None or num(se) is None:
        return None
    if e < MIN_EXPECTED:
        return "few"
    return "more" if k > e + 2 * se else "fewer" if k < e - 2 * se else "luck"


def rows_of(gain: dict, key: str) -> list[dict]:
    """the rounds with a `first` side for this threshold, oldest first: {round, uid, winner, n, side}"""
    out = []
    for r in gain.get("rounds", []):
        s = ((r.get("first") or {}).get(key)) if isinstance(r, dict) else None
        if isinstance(s, dict) and isinstance(s.get("never"), (int, float)) and s["never"] >= 0:
            out.append({"round": r["round"], "uid": r.get("uid"), "winner": r.get("role") == "winner", "n": r.get("n"), "side": s})
    return sorted(out, key=lambda x: x["round"])


def latest_side(gain: dict, key: str, core: dict | None = None) -> dict | None:
    """the side of the latest round with the running counts: of the file, or with core of the reader's range (restarted)"""
    for x in reversed(ranged_rows(gain, core, key)[0] if core is not None else rows_of(gain, key)):
        if num(x["side"].get("cum_first")) is not None and num(x["side"].get("cum_expected")) is not None:
            return x["side"]
    return None


def ranged_rows(gain: dict, core: dict, key: str) -> tuple[list[dict], bool]:
    """the rows of the reader's range (a fresh reader: the last 30 rounds) with the running counts restarted at its first round:
    each cumulative field less its value at the latest earlier round that has it (0 without one), each standard error the
    square root of the difference of the squares; and whether any round of the file lies before the range"""
    lo, hi = window_of(gain, core)
    rows = rows_of(gain, key)
    before = [x for x in rows if x["round"] < lo]
    inside = [x for x in rows if lo <= x["round"] <= hi]
    if not before:
        return inside, False

    def last(k):
        return next((x["side"][k] for x in reversed(before) if num(x["side"].get(k)) is not None), 0)

    base = {k: last(k) for k in CUMS + SES}
    out = []
    for x in inside:
        s = dict(x["side"])
        for k in CUMS:
            s[k] = s[k] - base[k] if num(s.get(k)) is not None else None
        for k in SES:
            s[k] = math.sqrt(max(0.0, s[k] ** 2 - base[k] ** 2)) if num(s.get(k)) is not None else None
        out.append({**x, "side": s})
    return out, True


def finding(gain: dict, key: str, core: dict | None = None) -> str:
    """the line under the title: with core over the reader's range ("in this range" when its running counts restart there)"""
    s = latest_side(gain, key, core)
    when = "in this range" if core is not None and ranged_rows(gain, core, key)[1] else "so far"
    vs = verdict(s["cum_first"], s["cum_expected"], s["cum_expected_se"])
    vh = verdict(s["cum_held"], s["cum_expected_held"], s["cum_expected_held_se"])
    solves = f"{plural(s['cum_first'], 'first-time pass', 'first-time passes')} {when} against {about(s['cum_expected'])} by luck ({pm(s['cum_expected_se'])})"
    if vh is None:
        return f"{solves}: {VERDICT[vs]}."
    held = f"{fmt_int(s['cum_held'])} held against {about(s['cum_expected_held'])} ({pm(s['cum_expected_held_se'])})"
    return f"{solves} · {held}: {VERDICT[vs]}." if vs == vh else f"{solves}: {VERDICT[vs]} · {held}: {VERDICT[vh]}."


def summary_text(gain: dict, core: dict | None = None) -> str:
    key = next(k for k in THRESHOLDS if latest_side(gain, k))
    s = latest_side(gain, key, core)
    return f"{plural(s['cum_first'], 'first-time pass', 'first-time passes')} against {about(s['cum_expected'])} by luck: {VERDICT[verdict(s['cum_first'], s['cum_expected'], s['cum_expected_se'])]}"


def window_of(gain: dict, core: dict, all_rounds: bool = False) -> tuple[int, int]:
    axis = sorted({r["round"] for r in core["rounds"]} | {r["round"] for r in gain["rounds"] if isinstance(r, dict) and isinstance(r.get("round"), int)})
    shown = axis if all_rounds or len(axis) <= WINDOW else axis[-WINDOW:]
    return shown[0], shown[-1]


def selected(gain: dict, core: dict) -> int:
    """the block's one round, as the gain section picks it with no selection: the newest crown with a chance estimate (the
    identical model's four classes) in the window, else the newest crown, else the newest round"""
    lo, hi = window_of(gain, core)
    win = sorted((r for r in gain["rounds"] if isinstance(r, dict) and isinstance(r.get("round"), int) and lo <= r["round"] <= hi), key=lambda r: r["round"])
    crowns = [r for r in win if r.get("role") == "winner"]
    yard = [r for r in crowns if all(isinstance((r.get("identical") or {}).get(k), (int, float)) for k in ("gained", "lost", "split_pass", "split_fail"))]
    return (yard or crowns or win)[-1]["round"]


def challenger_name(x: dict) -> str:
    if x["uid"] is None:
        return "Winner" if x["winner"] else "Best entry"
    return f"Winner uid {x['uid']}" if x["winner"] else f"Entry uid {x['uid']}"


def round_head(gain: dict, key: str, r: int) -> tuple[str, str]:
    """This round's head at round r: the reading, and how the context starts"""
    x = next(y for y in rows_of(gain, key) if y["round"] == r)
    s = x["side"]
    reading = f"Round {r}: never solved {fmt_int(s['never'])} · solved now {fmt_int(s['any_model'])} · held {fmt_int(s['first_held'])}"
    if s["never"] < TOO_FEW:
        return reading, "Too few to read: one round needs about 10 never-solved questions to say anything"
    if num(s.get("challenger")) is None:
        return reading, f"The challenger, {challenger_name(x)}, is left out"
    return reading, (f"The challenger, {challenger_name(x)}, solved {fmt_int(s['challenger'])} against {about(s['expected_challenger'])} by luck "
                     f"({pm(s['expected_se_challenger'])}); the defending model {fmt_int(s['defender'])} against {about(s['expected_defender'])} ({pm(s['expected_se_defender'])}).")


# ---------------------------------------------------------------------------------------------------------------
# the pages of a build, dumped once


class Site:
    def __init__(self, name: str, core: dict, gain: dict | None, syn: dict, real: dict | None, pages: dict[str, Page]) -> None:
        self.name, self.core, self.gain, self.syn, self.real, self.pages = name, core, gain, syn, real, pages
        self.rounds = {r["round"] for r in core["rounds"]}


def url(s: Served, variant_root: Path, scenario: str, query: str) -> str:
    return f"http://127.0.0.1:{s.server.server_address[1]}/{variant_root.name}/t_{scenario}.html{query}"


def real_file(name: str, gain: dict | None) -> Path | None:
    """version 2's real file: the build's own when it has the running counts, else the one AW_FIRSTPASS_FILE names (dist only)"""
    own = ROOT / name / "data" / "gain_rounds.json"
    if has_v2(gain):
        return own
    extra = os.environ.get(REAL_ENV)
    return Path(extra) if name == "dist" and extra and Path(extra).exists() else None


@pytest.fixture(scope="module", params=BUILDS)
def site(request, tmp_path_factory) -> Site:
    name = request.param
    built(name)
    core = load_core(ROOT / name)
    own = ROOT / name / "data" / "gain_rounds.json"
    gain = json.loads(own.read_text("utf-8")) if own.exists() else None
    syn = synthetic(core, gain)
    rf = real_file(name, gain)
    real = json.loads(rf.read_text("utf-8")) if rf else None
    tmp = tmp_path_factory.mktemp("first")
    roots = {"nofile": composed(tmp, name, "nofile", None), "nofirst": composed(tmp, name, "nofirst", without_first(gain, core)), "syn": composed(tmp, name, "syn", syn)}
    if rf:
        roots["real"] = composed(tmp, name, "real", rf)
    page = "?page=progress&nopoll=1"
    rs = [x["round"] for x in rows_of(syn, "min16")]
    big = next(x["round"] for x in reversed(rows_of(syn, "min16")) if x["side"]["never"] >= TOO_FEW)  # a round with a set to read
    with Served(tmp) as s:
        jobs = {  # key -> (url, width, height)
            "nofile": (url(s, roots["nofile"], "base", page), 1440, 2400),
            "nofirst": (url(s, roots["nofirst"], "base", page), 1440, 2400),
            "syn": (url(s, roots["syn"], "base", page), 1440, 3600),
            "syn-big": (url(s, roots["syn"], "base", page + f"&fhover={big}"), 1440, 3600),
            "syn-all": (url(s, roots["syn"], "base", page + "#win=all"), 1440, 3600),
            "syn400": (url(s, roots["syn"], "base", page), 400, 4000),
            "syn-min": (url(s, roots["syn"], "min", page), 1440, 3600),
            "syn-table": (url(s, roots["syn"], "table", page), 1440, 3600),
            "syn-overlap": (url(s, roots["syn"], "overlap", page), 1440, 3600),
            "syn-overlap400": (url(s, roots["syn"], "overlap", page), 400, 4000),
        }
        if "real" in roots:
            jobs.update({
                "real": (url(s, roots["real"], "base", page), 1440, 3600),
                "real400": (url(s, roots["real"], "overlap", page), 400, 4000),
                "real-table": (url(s, roots["real"], "table", page), 1440, 3600),
            })
        with ThreadPoolExecutor(max_workers=5) as ex:
            dumped = dict(zip(jobs, ex.map(lambda j: dump(j[0], j[1], j[2], 18000), jobs.values())))
    assert rs, "the synthetic file has no round"
    st = Site(name, core, gain, syn, real, dumped)
    st.big = big
    return st


# ---------------------------------------------------------------------------------------------------------------
# reading the dumped pages


def html_attrs(page: Page) -> dict[str, str]:
    h = page.root.first(lambda n: n.tag == "html")
    return h.attrs if h is not None else {}


def section(page: Page) -> Node | None:
    return page.root.first(lambda n: n.attrs.get("id") == "firstpass")


def row(page: Page, rid: str) -> Node | None:
    sec = section(page)
    return sec.first(lambda n: n.attrs.get("data-row") == rid) if sec is not None else None


def squash(t: str) -> str:
    """the text as a reader sees it: Node.text() puts a space between an element and the text after it ("round 186 .")"""
    return re.sub(r"\s+([’.,;:)])", r"\1", re.sub(r"\s+", " ", t)).strip()


def head_of(page: Page, rid: str) -> tuple[str, str]:
    r = row(page, rid)
    assert r is not None, f"no {rid} row"
    val = r.first(lambda n: "bd-val" in n.classes)
    ctx = r.first(lambda n: "bd-ctx" in n.classes)
    return squash(val.text() if val is not None else ""), squash(ctx.text() if ctx is not None else "")


def link_problems(sec: Node, rounds: set[int]) -> list[str]:
    errs = []
    for a in sec.iter("a"):
        href = a.attrs.get("href", "")
        query, _, frag = href.partition("#")
        q = parse_qs(query[1:]) if query.startswith("?") else {}
        if not query.startswith("?") or (q.get("page") or [""])[0] != "round":
            errs.append(f"{href}: not a link to a round's record")
            continue
        r = (q.get("round") or [""])[0]
        if not r.isdigit() or int(r) not in rounds:
            errs.append(f"{href}: a round not in the build")
        if frag:
            errs.append(f"{href}: an unexpected hash")
    return errs


def check_finding_and_summary(page: Page, gain: dict, core: dict, key: str = "min16") -> None:
    """the finding and the closed line over the reader's range (a fresh reader: the last 30 rounds)"""
    sec = section(page)
    assert sec is not None, "no first-time passes section"
    f = sec.first(lambda n: "fp-find" in n.classes)
    assert f is not None and squash(f.text()) == finding(gain, key, core), (f.text() if f else None, finding(gain, key, core))
    line = sec.first(lambda n: n.tag == "summary")
    assert line is not None and summary_text(gain, core) in squash(line.text()), (line.text() if line else None, summary_text(gain, core))


# ---------------------------------------------------------------------------------------------------------------
# the tests


def test_every_page_draws_and_the_probe_finished(site: Site) -> None:
    errs = []
    for key, page in site.pages.items():
        errs += [f"{key}: {e}" for e in page.errors()]
        a = html_attrs(page)
        if a.get("data-probe") != "done":
            errs.append(f"{key}: the probe did not finish")
        if a.get("data-probe-error"):
            errs.append(f"{key}: probe error {a['data-probe-error'][:300]}")
    assert not errs, "\n".join(errs)


@pytest.mark.parametrize("variant", ["nofile", "nofirst"])
def test_without_first_time_solves_nothing_is_drawn(site: Site, variant: str) -> None:
    page = site.pages[variant]
    a = html_attrs(page)
    # a block with nothing to show has no fold-out on Progress: its fold and mount are gone (or the mount is empty)
    assert a.get("data-mount-kids") in ("0", "-1"), f"{variant}: the section drew something"
    assert a.get("data-sec-display") in ("none", "absent"), f"{variant}: the empty section takes room on the page"
    assert not page.errors()


def test_the_finding_and_the_closed_line(site: Site) -> None:
    check_finding_and_summary(site.pages["syn"], site.syn, site.core)
    assert finding(site.syn, "min16", site.core).endswith(": no more than luck."), finding(site.syn, "min16", site.core)


def test_three_rows_each_chart_with_its_key_and_nothing_named_on_it(site: Site) -> None:
    sec = section(site.pages["syn"])
    assert [r.attrs["data-row"] for r in sec.find(lambda n: "bd-row" in n.classes and n.attrs.get("data-row"))] == ["held", "solves", "round"]
    keys = {rid: squash(row(site.pages["syn"], rid).first(lambda n: "gr-keyabove" in n.classes).text()) for rid in ("held", "solves", "round")}
    assert keys == {
        "held": "held luck luck’s range, two standard errors each way",
        "solves": "first-time passes luck luck’s range, two standard errors each way",
        "round": "never-solved questions solved, held solved, did not hold solved, not answered again yet",
    }, keys
    assert not sec.find(lambda n: n.tag == "text" and ("plot-end" in n.classes or "plot-lab" in n.classes)), "a name printed on a plot"
    for rid in ("held", "solves"):
        cell = row(site.pages["syn"], rid).first(lambda n: "bd-cell" in n.classes)
        bands = [n for n in cell.find(lambda n: n.tag == "path" and n.attrs.get("opacity") == "0.35")]
        assert len(bands) == 1, f"{rid}: luck's range should be one band"
        assert len(cell.find(lambda n: n.tag == "path" and n.attrs.get("stroke-dasharray"))) == 1, f"{rid}: luck's line"


def test_the_heads_read_the_blocks_round(site: Site) -> None:
    sel = selected(site.syn, site.core)
    shown, rebased = ranged_rows(site.syn, site.core, "min16")
    x = next(y for y in shown if y["round"] == sel)["side"]
    reading, ctx = head_of(site.pages["syn"], "held")
    assert reading == f"Round {sel}: held {fmt_int(x['cum_held'])} · by luck {about(x['cum_expected_held'])} ({pm(x['cum_expected_held_se'])})", reading
    v = VERDICT[verdict(x["cum_held"], x["cum_expected_held"], x["cum_expected_held_se"])]
    assert ctx.endswith(f"{v[0].upper()}{v[1:]}."), ctx
    reading, ctx = head_of(site.pages["syn"], "solves")
    assert reading == f"Round {sel}: solved {fmt_int(x['cum_first'])} · by luck {about(x['cum_expected'])} ({pm(x['cum_expected_se'])})", reading
    if rebased:  # "seen never solved" only over the whole history
        assert f", never solved in 16 or more earlier answers, as of round {sel}." in ctx and "seen never solved" not in ctx, ctx
    else:
        assert f"of {fmt_int(x['cum_never'])} seen never solved in 16 or more earlier answers, as of round {sel}." in ctx, ctx


def test_a_small_set_is_too_few_to_read_and_a_larger_one_names_who_solved(site: Site) -> None:
    sel = selected(site.syn, site.core)
    want_read, want_ctx = round_head(site.syn, "min16", sel)
    reading, ctx = head_of(site.pages["syn"], "round")
    assert reading == want_read and ctx.startswith(want_ctx), (reading, ctx, want_read, want_ctx)
    want_read, want_ctx = round_head(site.syn, "min16", site.big)
    reading, ctx = head_of(site.pages["syn-big"], "round")
    assert reading == want_read and ctx.startswith(want_ctx), (reading, ctx, want_read, want_ctx)
    assert "Too few to read" not in ctx


def test_the_threshold_switches_and_holds(site: Site) -> None:
    a = html_attrs(site.pages["syn-min"])
    assert squash(a.get("data-before", "")) == finding(site.syn, "min16", site.core), a.get("data-before")
    assert squash(a.get("data-after", "")) == finding(site.syn, "min4", site.core), (a.get("data-after"), finding(site.syn, "min4", site.core))
    assert "fewer than luck gives" in a.get("data-after", "")
    assert a.get("data-stored-now") == "4" and a.get("data-stored-min") == "4", (a.get("data-stored-now"), a.get("data-stored-min"))
    assert a.get("data-reloaded") == a.get("data-after")
    sec = section(site.pages["syn"])
    labels = [b.text() for b in sec.find(lambda n: n.tag == "button" and n.attrs.get("data-value") in THRESHOLDS)]
    assert labels == ["16 or more attempts", "4 or more", "any"], labels


def test_the_table_view_has_a_row_per_round(site: Site) -> None:
    page = site.pages["syn-table"]
    a = html_attrs(page)
    assert a.get("data-heads", "").split("|") == ["Round", "Never solved", "Solved", "Held", "Did not hold", "Not answered again yet", "Challenger", "Challenger, luck",
                                                  "Defending model", "Defending model, luck", "Solved so far", "Solved so far, luck", "Held so far", "Held so far, luck"], a.get("data-heads")
    rows = [json.loads(d.attrs["data-cells"]) for d in page.root.find(lambda n: "probe-row" in n.classes)]
    want = list(reversed(ranged_rows(site.syn, site.core, "min16")[0]))
    assert [int(r[0]) for r in rows] == [x["round"] for x in want]
    for cells, x in zip(rows, want):
        s = x["side"]
        assert cells[1:6] == [fmt_int(s["never"]), fmt_int(s["any_model"]), fmt_int(s["first_held"]), fmt_int(s["first_once"] - s["first_unseen"]), fmt_int(s["first_unseen"])], cells
        assert cells[6] == (fmt_int(s["challenger"]) if num(s.get("challenger")) is not None else "left out"), cells
        assert cells[10] == fmt_int(s["cum_first"]) and cells[11] == f"{about(s['cum_expected'])} ({pm(s['cum_expected_se'])})", cells
        assert cells[12] == fmt_int(s["cum_held"]) and cells[13] == f"{about(s['cum_expected_held'])} ({pm(s['cum_expected_held_se'])})", cells


def test_no_text_of_a_chart_overlaps_another(site: Site) -> None:
    for key in ("syn-overlap", "syn-overlap400", "real400"):
        if key not in site.pages:
            continue
        a = html_attrs(site.pages[key])
        assert int(a.get("data-texts", "0")) > 10, f"{key}: no chart text measured"
        assert json.loads(a.get("data-overlaps", "[]")) == [], f"{key}: {a.get('data-overlaps')}"


def test_links_have_the_routers_form(site: Site) -> None:
    errs = []
    for k in ("syn", "syn-all", "syn400", "syn-table", "real", "real-table"):
        if k not in site.pages:
            continue
        sec = section(site.pages[k])
        assert sec is not None, f"{k}: no section"
        errs += [f"{k}: {e}" for e in link_problems(sec, site.rounds)]
    for d in site.pages["syn-table"].root.find(lambda n: "probe-row" in n.classes):
        for href in json.loads(d.attrs.get("data-links") or "[]"):
            n = Node("div", {})
            n.kids.append(Node("a", {"href": href}))
            errs += [f"table: {e}" for e in link_problems(n, site.rounds)]
    assert not errs, "\n".join(sorted(set(errs))[:30])


def test_no_text_says_current_model_or_noise(site: Site) -> None:
    errs = []
    for key, page in site.pages.items():
        sec = section(page)
        texts = [sec.text()] if sec is not None else []
        errs += [f"{key}: {m.group(0)!r} in {t[max(0, m.start() - 60):m.end() + 60]!r}" for t in texts for m in BANNED.finditer(t)]
    assert not errs, "\n".join(errs)


def test_no_sideways_scroll_at_400_px(site: Site) -> None:
    for key in ("syn400", "syn-overlap400", "real400"):
        if key not in site.pages:
            continue
        a = html_attrs(site.pages[key])
        assert int(a["data-innerw"]) == 400
        assert int(a["data-scrollw"]) <= 400, f"{key}: the page is {a['data-scrollw']} px wide at 400 px"


def test_the_real_file(site: Site) -> None:
    if site.real is None:
        pytest.skip(f"{site.name}: no version 2 first-time passes in gain_rounds.json (set {REAL_ENV} to check a sample)")
    check_finding_and_summary(site.pages["real"], site.real, site.core)
    sel = selected(site.real, site.core)
    x = next((y for y in ranged_rows(site.real, site.core, "min16")[0] if y["round"] == sel), None)
    if x is not None:
        reading, _ctx = head_of(site.pages["real"], "held")
        assert reading == f"Round {sel}: held {fmt_int(x['side']['cum_held'])} · by luck {about(x['side']['cum_expected_held'])} ({pm(x['side']['cum_expected_held_se'])})", reading
