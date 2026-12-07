""""How hard do entries train?" on Progress (site/js/trainhard.js), in a real (headless) browser.

A bare harness page (HARNESS below) loads styles.css, css/progress.css and css/trainhard.css, fetches data/core.json and calls
render(mount, core, ctx) and summary(core, ctx) with the board's window in ctx (win "30" or "all", and setWin), as the
Progress fold-out does. It is served from a temporary folder that links site/ (the code as it is now) and holds a core.json:

  * synthetic copies of the build's core, one per case: heavy entries that score higher, lower, or no better than the rest;
    two heavy entries whose difference is beyond two standard errors but not beyond chance (Welch's t test says "no
    better"); a single heavy entry (too few to compare); none; no crowned file; no limits; a mixed stage with the build's
    update totals; the limits in full and in part; and a core with no scored entry and no crowned file (nothing drawn, no
    error);
  * the real builds (dist/, dist_fixture/), for the board's window and for all rounds.

Every reading is recomputed here from the same data (the shown rounds, the band where most entries sit, the counts, the group
means, standard errors and medians, the verdict and its p by scipy's Welch t test, the update totals, the limits) and
compared with the page to the letter,
with summary(core, ctx). The page is also checked for a key above each chart, nothing printed on a plot but axis numbers
and an off-scale marker's value, no two text boxes overlapping at 1440 and 400 px, the marks by result, the table views and
no sideways scroll at 400 px in either theme.

`python3 tests/test_trainhard_dom.py --harness OUT.html` writes the harness page; `--synth CASE IN OUT` a synthetic core.
"""

from __future__ import annotations

import copy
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
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_pages_dom import ROOT, SHELL, Served, built, dump  # noqa: E402

pytestmark = pytest.mark.skipif(not SHELL.exists(), reason="headless shell not installed")

HEAVY_TIMES = 4
WINDOW = 30
MINUS = "−"
KINDS = ["imitation", "reinforcement", "mixed"]
FATE_WORDS = {"passed_merged": "passed retest, merged", "failed_retest": "failed retest", "merged_failed_retest": "merged, then failed retest",
              "reverted": "reverted by hand", "retest_pending": "retest pending", "no_decision": "retest gave no decision"}
FATE_OF_STATUS = {"paid": "passed_merged", "unpaid": "failed_retest", "no_decision": "no_decision", "pending": "retest_pending"}
OUTCOME_OF_FATE = {"retest_pending": "retest_pending", "passed_merged": "passed_merged", "failed_retest": "failed_retest",
                   "merged_failed_retest": "merged_failed_retest", "reverted": "reverted", "no_decision": "retest_no_decision"}
FATE_CLAUSE = {"passed_merged": "which passed its retest", "failed_retest": "which failed its retest", "merged_failed_retest": "which failed its retest",
               "retest_pending": "whose retest is still to come", "retest_no_decision": "whose retest gave no decision"}
VERDICT = {"nobetter": "no better", "lower": "lower", "higher": "higher"}
BANNED = re.compile(r"\b(paid|undone|noise|worse|vetoed|step norm|the king|the base)\b", re.I)
LIMITS_FULL = {"drift_cap": 0.25, "token_steps_cap": 22130000, "train_time_s": 3600, "stages_max": 5, "passes_max": 64,
               "updates_per_pass_max": 2000, "round": 186, "cost_questions": 663, "cost_answers": 2, "cost_answer_tokens": 16630,
               "cost_prompt_tokens": 120, "cost_rounds": [180, 186]}
LIMITS_PART = {"drift_cap": None, "token_steps_cap": 22130000, "train_time_s": None, "stages_max": 5, "passes_max": None,
               "updates_per_pass_max": 2000, "round": None, "cost_questions": None}

HARNESS = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="color-scheme" content="light dark">
<title>How hard entries train harness</title>
<link rel="stylesheet" href="styles.css">
<link rel="stylesheet" href="css/progress.css">
<link rel="stylesheet" href="css/trainhard.css">
<script src="vendor/d3.min.js"></script>
<script>
  (function () {
    var t = new URLSearchParams(location.search).get("theme");
    if (t === "dark" || t === "light") document.documentElement.dataset.theme = t;
  })();
</script>
<script type="module">
import { render, summary } from "./js/trainhard.js";

const P = new URLSearchParams(location.search);
const mount = document.getElementById("th-mount");
const body = document.body;
const wait = (ms) => new Promise((r) => setTimeout(r, ms));
const href = (t) => (t && t.round ? `?page=round&round=${t.round}` : "#");
let win = P.get("win") === "all" ? "all" : "30";

async function main() {
  const core = await fetch("data/core.json").then((r) => (r.ok ? r.json() : null)).catch(() => null);
  const ctx = { core, get win() { return win; }, setWin(v) { win = v === "all" ? "all" : "30"; }, href, go() {}, rerender() { render(mount, core, ctx); } };
  render(mount, core, ctx);
  body.dataset.summary = JSON.stringify(summary(core, ctx));
  await wait(300);
  body.dataset.drawn = mount.querySelector(".th") ? "1" : "0";
  body.dataset.scrollw = String(document.documentElement.scrollWidth);
  if (P.get("probe")) await probe(P.get("probe")).catch((e) => { body.dataset.probe = "error: " + e.message; });
}

/** the boxes of every text drawn in an element's charts, on the page */
const boxes = (root) => [...root.querySelectorAll("svg text")].filter((t) => t.textContent.trim()).map((t) => {
  const b = t.getBoundingClientRect();
  return { s: t.textContent, cap: t.getAttribute("data-cap") === "1", x0: b.left, x1: b.right, y0: b.top, y1: b.bottom };
});
function overlaps(list) {
  const out = [];
  for (let i = 0; i < list.length; i++) for (let j = i + 1; j < list.length; j++) {
    const a = list[i], b = list[j];
    if (Math.min(a.x1, b.x1) - Math.max(a.x0, b.x0) > 0.5 && Math.min(a.y1, b.y1) - Math.max(a.y0, b.y0) > 0.5) out.push([a.s, b.s]);
  }
  return out;
}

/** what a test cannot do through --dump-dom: measure the text, open the table views */
async function probe(kind) {
  const out = {};
  if (kind === "overlap") {
    out.figs = [...mount.querySelectorAll(".th-fig")].map((f) => {
      const list = boxes(f);
      return { cls: f.className, texts: list.map((b) => ({ s: b.s, cap: b.cap })), overlaps: overlaps(list) };
    });
  } else if (kind === "tables") {
    for (const d of mount.querySelectorAll("details.pg-tv")) d.open = true;
    await wait(300);
    out.tables = [...mount.querySelectorAll("details.pg-tv")].map((d) => ({ fig: d.closest(".th-fig")?.className || "", rows: [...d.querySelectorAll("tr")].map((tr) => [...tr.children].map((c) => c.textContent.trim())) }));
  }
  body.dataset.probe = JSON.stringify(out);
}
main().catch((e) => { body.dataset.probe = "error: " + e.message; console.error(e); });
</script>
</head>
<body>
<main class="wrap"><div class="pg"><section class="sec pg-sec" id="trainhard"><div class="sec-body" id="th-mount"></div></section></div></main>
</body>
</html>
"""


# ---------------------------------------------------------------------------------------------------------------
# the rules, recomputed with the browser's arithmetic (sums in the same order, toFixed's rounding)


def is_num(v: object) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def to_fixed(x: float, dp: int = 0) -> str:
    """Number.prototype.toFixed: the exact binary value, rounded half away from zero"""
    return format(Decimal(x).quantize(Decimal(1).scaleb(-dp), rounding=ROUND_HALF_UP), "f")


def js_round(x: float) -> int:
    return math.floor(x + 0.5)


def js_num(x: float) -> str:
    """String(Number(x)) for the short decimals used here"""
    return str(int(x)) if float(x).is_integer() else repr(float(x))


def fmt_int(n: float) -> str:
    return f"{js_round(n):,}"


def fmt_w(v: float | None) -> str:
    if not is_num(v):
        return "n/a"
    if v >= 10:
        return fmt_int(js_round(v))
    if v >= 1:
        return to_fixed(v, 1)
    if v >= 0.1:
        return to_fixed(v, 2)
    return to_fixed(v, 3)


def sig(v: float | None, d: int = 1) -> str:
    if not is_num(v):
        return "n/a"
    s = to_fixed(abs(v), d)
    if float(s) == 0:
        return to_fixed(0, d)
    return (MINUS if v < 0 else "") + s


def mins(s: float | None) -> str:
    if not is_num(s):
        return "n/a"
    v = s / 60
    return fmt_int(js_round(v)) if v >= 10 else to_fixed(v, 1)


def entries_word(n: int, what: str = "") -> str:
    return f"{fmt_int(n)} {what + ' ' if what else ''}{'entry' if n == 1 else 'entries'}"


def js_mean(xs: list[float]) -> float | None:
    if not xs:
        return None
    s = 0.0
    for x in xs:
        s += x
    return s / len(xs)


def se_of(xs: list[float]) -> float | None:
    if len(xs) < 2:
        return None
    m = js_mean(xs)
    s = 0.0
    for x in xs:
        s += (x - m) ** 2
    return math.sqrt(s / (len(xs) - 1)) / math.sqrt(len(xs))


def js_var(xs: list[float]) -> float:
    m = js_mean(xs)
    s = 0.0
    for x in xs:
        s += (x - m) ** 2
    return s / (len(xs) - 1)


def welch(a: list[float], b: list[float]) -> dict | None:
    """Welch's t test, two-sided, by scipy; None where range.js welchBeyondChance gives null (under two in a group, no spread)"""
    if len(a) < 2 or len(b) < 2 or not (math.sqrt(js_var(a) / len(a) + js_var(b) / len(b)) > 0):
        return None
    r = stats.ttest_ind(a, b, equal_var=False)
    return {"t": float(r.statistic), "p": float(r.pvalue), "df": float(r.df), "beyond": float(r.pvalue) < 0.05}


def p_words(p: float) -> str:
    if p < 0.001:
        return "p < 0.001"
    s = to_fixed(p, 3 if p < 0.01 else 2)
    if float(s) == 0.05 and p != 0.05:
        s = to_fixed(p, 4)
    return f"p = {s}"


def group_note(m: dict) -> str:
    f = m["f2"]
    out = []
    if f["test"] is not None and f["diff"] is not None:
        out.append(f"The two group means differ by {sig(f['diff'], 2)}; for groups of {fmt_int(f['heavy']['n'])} and {fmt_int(f['other']['n'])} entries that is "
                   f"{'more than' if f['test']['beyond'] else 'within what'} chance gives (Welch’s t test, {p_words(f['test']['p'])}).")
    if f["left_out"]:
        who = [f"round {s['round']}’s crown (weight change {fmt_w(s['step'])})" for s in f["left_out"]]
        out.append(f"Left out of the means and the counts: {(', '.join(who[:-1]) + ' and ' + who[-1]) if len(who) > 1 else who[0]}, reverted by hand.")
    return " ".join(out)


def sig2(v: float | None) -> str:
    """a value to two significant figures: 0.75, 3.0, 12, 1,200 (the page's sig2)"""
    if not is_num(v):
        return "n/a"
    e = math.floor(math.log10(v))
    d = Decimal(v).quantize(Decimal(1).scaleb(e - 1), rounding=ROUND_HALF_UP)
    if v >= 100:
        return fmt_int(int(d))
    return f"{d:.{max(0, 1 - e)}f}"


def heavy_rule(core: dict) -> dict:
    """The heavy threshold: HEAVY_TIMES the median weight change of the winners that ran a single update, over all rounds in the
    data (else the median of all scored entries)."""
    winners = {(e["round"], e.get("uid")): e for e in core.get("entries") or [] if e.get("status") == "winner" and is_num(e.get("round"))}
    singles = []
    for b in core.get("batches") or []:
        if not (is_num(b.get("round")) and isinstance(b.get("recipe"), dict)):
            continue
        u = updates_of(b)
        w = winners.get((b["round"], b.get("uid")))
        if u["reinforcement"] == 1 and u["imitation"] == 0 and u["mixed"] == 0 and w and is_num(w.get("step_size")):
            singles.append(w["step_size"])
    every = [e["step_size"] for e in core.get("entries") or [] if is_num(e.get("round")) and is_num(e.get("z")) and is_num(e.get("step_size"))]
    ref = quantile(singles, 0.5) if singles else quantile(every, 0.5)
    return {"ref": ref, "kind": "single" if singles else "all" if ref is not None else None, "at": None if ref is None else HEAVY_TIMES * ref}


def heavy_words(m: dict) -> str:
    return f"{sig2(m['heavy_at'])} or more" if m["heavy_at"] is not None else "a threshold that cannot be set"


def heavy_how(m: dict) -> str:
    if m["ref"] is None:
        return ""
    return f"{HEAVY_TIMES}× {'a single update’s typical' if m['ref_kind'] == 'single' else 'the typical of all entries’'} {sig2(m['ref'])}"


def quantile(xs: list[float], q: float) -> float | None:
    a = sorted(x for x in xs if is_num(x))
    if not a:
        return None
    pos = (len(a) - 1) * q
    lo, hi = math.floor(pos), math.ceil(pos)
    return a[lo] + (a[hi] - a[lo]) * (pos - lo)


def shown(core: dict, win: str = "30") -> dict:
    axis = sorted({r["round"] for r in core.get("rounds") or [] if is_num(r.get("round"))})
    all_ = win == "all" or len(axis) <= WINDOW
    rs = axis if all_ else axis[-WINDOW:]
    first, last = (rs[0], rs[-1]) if rs else (None, None)
    text = "" if first is None else (f"round {first}" if first == last else f"rounds {first} to {last}")
    return {"first": first, "last": last, "text": text, "has": (lambda r: first is not None and first <= r <= last)}


def row_of(core: dict) -> dict[int, dict]:
    return {r["round"]: r for r in core.get("rounds") or [] if is_num(r.get("round"))}


def crowned_row(row: dict | None) -> bool:
    return bool(row) and is_num(row.get("winner_uid")) and (row.get("outcome") == "applied" or bool(row.get("crown")))


def fate_key(row: dict | None) -> str | None:
    if not crowned_row(row):
        return None
    if row.get("crown_fate") in FATE_WORDS:
        return row["crown_fate"]
    return FATE_OF_STATUS.get(row.get("crown_status") or "pending", "retest_pending")


def outcome_kind(row: dict | None) -> str | None:
    if not row:
        return None
    if row.get("outcome") == "no_decision":
        return "no_decision"
    if not crowned_row(row):
        return "held"
    return OUTCOME_OF_FATE.get(fate_key(row), "retest_pending")


def result_words(e: dict) -> str:
    st = e.get("status")
    if st == "winner":
        return "crowned"
    if st == "duplicate":
        return "duplicate"
    if st == "not_trained":
        return "not trained"
    if st == "null_update":
        return "update too small to count"
    if e.get("anchor_check") == "vetoed":
        return "failed the easy check"
    if st == "lost":
        if re.search(r"another lora had a higher", e.get("reason") or "", re.I):
            return "beaten by the crown"
        d = (e.get("est") or {}).get("delta")
        return "under the bar" if is_num(d) and d > 0 else "lost"
    if st in (None, ""):
        return "not scored"
    return str(st).replace("_", " ")


def updates_of(b: dict) -> dict:
    rec = b.get("recipe") or {}
    stages = []
    for s in rec.get("stages") or []:
        if not isinstance(s, dict):
            continue
        p, u = s.get("passes"), s.get("updates_per_pass")
        p = p if is_num(p) else None
        u = u if is_num(u) else None
        upd = s.get("updates") if is_num(s.get("updates")) else (p if p is not None else 1) * (u if u is not None else 1)
        stages.append({"kind": s.get("kind") if s.get("kind") in KINDS else "other", "passes": p, "perPass": u, "updates": upd})

    def total(k: str) -> float:
        own = rec.get(f"updates_{k}")
        return own if is_num(own) else sum(s["updates"] for s in stages if s["kind"] == k)

    return {"stages": stages, "imitation": total("imitation"), "reinforcement": total("reinforcement"), "mixed": total("mixed")}


def group(lst: list[dict]) -> dict:
    zs = [s["z"] for s in lst]
    crowned = [s for s in lst if s["kind"] == "crowned"]
    return {"n": len(lst), "mean": js_mean(zs), "se": se_of(zs), "median": quantile(zs, 0.5), "crowns": len(crowned),
            "passed": sum(1 for s in crowned if s["outcome"] == "passed_merged"), "crowned": crowned}


def model(core: dict, win: str = "30") -> dict | None:
    all_scored = [e for e in core.get("entries") or [] if is_num(e.get("round")) and is_num(e.get("z"))]
    all_files = [b for b in core.get("batches") or [] if is_num(b.get("round")) and isinstance(b.get("recipe"), dict)]
    if not all_scored and not all_files:
        return None
    R = shown(core, win)
    rows = row_of(core)
    left = {r for r, row in rows.items() if fate_key(row) == "reverted"}
    rule = heavy_rule(core)
    scored = []
    for e in all_scored:
        if not R["has"](e["round"]):
            continue
        crowned = e.get("status") == "winner"
        row = rows.get(e["round"])
        scored.append({"round": e["round"], "uid": e.get("uid"), "kind": "crowned" if crowned else "easy" if e.get("anchor_check") == "vetoed" else "lost",
                       "words": result_words(e), "left": crowned and e["round"] in left, "outcome": outcome_kind(row) if crowned else None,
                       "fate": FATE_WORDS.get(fate_key(row), "") if crowned else "",
                       "step": e.get("step_size") if is_num(e.get("step_size")) else None, "time": e.get("train_wall_s") if is_num(e.get("train_wall_s")) else None,
                       "z": e["z"]})
    scored.sort(key=lambda s: (s["round"], s["step"] if s["step"] is not None else 0))
    for s in scored:
        s["heavy"] = s["step"] is not None and rule["at"] is not None and s["step"] >= rule["at"]
    with_step = [s for s in scored if s["step"] is not None]
    steps = [s["step"] for s in with_step]
    heavy_all = [s for s in with_step if s["heavy"]]
    times = [s["time"] for s in heavy_all if s["time"] is not None]
    f1 = {"scored": len(scored), "heavy": len(heavy_all), "typical": quantile(steps, 0.5), "p10": quantile(steps, 0.1), "p90": quantile(steps, 0.9),
          "tmin": min(times) if times else None, "tmax": max(times) if times else None}
    counted = [s for s in with_step if not s["left"]]
    heavy, other = group([s for s in counted if s["heavy"]]), group([s for s in counted if not s["heavy"]])
    verdict, diff, test = "empty", None, None
    if counted:
        if not heavy["n"]:
            verdict = "none"
        else:
            test = welch([s["z"] for s in counted if s["heavy"]], [s["z"] for s in counted if not s["heavy"]])
            if test is None:
                verdict = "few"
            else:
                diff = heavy["mean"] - other["mean"]
                verdict = "lower" if test["beyond"] and diff < 0 else "higher" if test["beyond"] else "nobetter"
    bars: list[dict] = []
    for z in core.get("z_eras") or []:
        if not is_num(z.get("bar")) or not is_num(z.get("first_round")) or R["first"] is None:
            continue
        a, b = max(z["first_round"], R["first"]), min(z["last_round"] if is_num(z.get("last_round")) else math.inf, R["last"])
        if a > b:
            continue
        had = next((x for x in bars if x["bar"] == z["bar"]), None)
        if had:
            had["spans"].append((a, b))
        else:
            bars.append({"bar": z["bar"], "spans": [(a, b)]})
    bars.sort(key=lambda x: x["spans"][0][0])
    f2 = {"heavy": heavy, "other": other, "verdict": verdict, "diff": diff, "test": test, "bars": bars, "left_out": [s for s in with_step if s["left"]]}
    winners = {(e["round"], e.get("uid")): e for e in core.get("entries") or [] if e.get("status") == "winner"}
    files = []
    for b in sorted((b for b in all_files if R["has"](b["round"])), key=lambda b: b["round"]):
        u = updates_of(b)
        w = winners.get((b["round"], b.get("uid")))
        files.append({"round": b["round"], "uid": b.get("uid"), **u, "single": u["reinforcement"] == 1 and u["imitation"] == 0 and u["mixed"] == 0,
                      "left": b["round"] in left, "fate": FATE_WORDS.get(fate_key(rows.get(b["round"])), ""),
                      "step": w.get("step_size") if w else None, "time": w.get("train_wall_s") if w else None})
    f3 = {"files": files, "single": sum(1 for f in files if f["single"]), "maxR": max((f["reinforcement"] for f in files), default=None),
          "others": [f for f in files if not f["single"]], "mixed": any(f["mixed"] > 0 for f in files)}
    return {"R": R, "scored": scored, "heavy_at": rule["at"], "ref": rule["ref"], "ref_kind": rule["kind"], "f1": f1, "f2": f2, "f3": f3, "limits": limit_lines(core.get("limits") if isinstance(core.get("limits"), dict) else None)}


def steps_reading(m: dict) -> str:
    f = m["f1"]
    if not f["scored"]:
        return "No scored entry in these rounds."
    typ = fmt_w(f["typical"]) if f["typical"] is not None else None
    if not f["heavy"]:
        return f"None of the {entries_word(f['scored'], 'scored')} trained heavily (weight change {heavy_words(m)})" + (f"; the typical weight change is {typ}" if typ else "") + "."
    time = ""
    if f["tmin"] is not None:
        a, b = mins(f["tmin"]), mins(f["tmax"])
        time = f": {a} minutes of training{' each' if f['heavy'] > 1 else ''}" if a == b else f": {a} to {b} minutes of training each"
    return f"{fmt_int(f['heavy'])} of {entries_word(f['scored'], 'scored')} trained heavily (weight change {heavy_words(m)}" + (f", against a typical {typ}" if typ else "") + f"){time}."


def crowns_sentence(g: dict) -> str:
    if not g["n"]:
        return ""
    if not g["crowns"]:
        return "The heavy entry was not crowned." if g["n"] == 1 else f"None of the {entries_word(g['n'], 'heavy')} was crowned."
    of = "The heavy entry" if g["n"] == 1 else f"Of the {entries_word(g['n'], 'heavy')},"
    if g["crowns"] == 1:
        c = g["crowned"][0]
        clause = FATE_CLAUSE.get(c["outcome"])
        tail = f"round {c['round']}" + (f", {clause}" if clause else "") + "."
        return f"The heavy entry was crowned: {tail}" if g["n"] == 1 else f"{of} 1 was crowned: {tail}"
    p = g["passed"]
    return f"{of} {fmt_int(g['crowns'])} were crowned and {'none' if p == 0 else fmt_int(p)} passed {'its' if p == 1 else 'their'} retest."


def pays_reading(m: dict) -> str:
    f = m["f2"]
    if f["verdict"] == "empty":
        return "No scored entry in these rounds."
    if f["verdict"] == "none":
        return f"No entry trained heavily in these rounds (weight change {heavy_words(m)}), so there is nothing to compare."
    nums = (f"median signal {sig(f['heavy']['median'])} over {entries_word(f['heavy']['n'], 'heavy')} against {sig(f['other']['median'])} over "
            f"{fmt_int(f['other']['n'])} {'other' if f['other']['n'] == 1 else 'others'}")
    head = f"Too few heavy entries to compare: {nums}" if f["verdict"] == "few" else f"Heavy training scores {VERDICT[f['verdict']]}: {nums}"
    return f"{head}. {crowns_sentence(f['heavy'])}".strip()


def updates_reading(m: dict) -> str:
    f = m["f3"]
    n, k = len(f["files"]), f["single"]
    if not n:
        return "No crowned file in these rounds."
    if k == n:
        first = f"{'The winner' if n == 1 else f'All {fmt_int(n)} winners'} ran a single update: one reinforcement (GRPO) update."
    elif k == 0:
        first = f"None of the {fmt_int(n)} winners ran a single update."
    else:
        first = f"{fmt_int(k)} of {fmt_int(n)} winners ran a single update: one reinforcement (GRPO) update."
    most = ""
    if k < n and f["maxR"] is not None:
        most = f" No winner ran more than {'one reinforcement update' if f['maxR'] == 1 else fmt_int(f['maxR']) + ' reinforcement updates'}."
    return first + most


def updates_words(f: dict) -> str:
    parts = [f"{fmt_int(f[k])} {k}" for k in KINDS if f[k] > 0]
    return " + ".join(parts) if parts else "no stage recorded"


def others_line(m: dict) -> str:
    o = m["f3"]["others"]
    if not o:
        return ""
    head = "More than one update" if all(f["imitation"] + f["reinforcement"] + f["mixed"] > 1 for f in o) else "The others"
    if len(o) > 4:
        return f"{head}: {fmt_int(len(o))} winners, listed in the table view."
    return f"{head}: " + " · ".join(f"round {f['round']}: {updates_words(f)}" + (" (reverted by hand)" if f["left"] else "") for f in o) + "."


def summary(m: dict | None) -> str | None:
    if not m:
        return None
    parts = []
    f3 = m["f3"]
    n = len(f3["files"])
    if n:
        parts.append(f"{'the winner' if n == 1 else f'all {fmt_int(n)} winners'} ran one update" if f3["single"] == n
                     else "no winner ran one update" if f3["single"] == 0 else f"{fmt_int(f3['single'])} of {fmt_int(n)} winners ran one update")
    f = m["f2"]
    if f["verdict"] == "none":
        parts.append("no heavy training")
    elif f["verdict"] == "few":
        parts.append("too few heavy entries to compare")
    elif f["verdict"] != "empty":
        parts.append(f"heavy training scores {VERDICT[f['verdict']]} (median signal {sig(f['heavy']['median'])} against {sig(f['other']['median'])})")
    return " · ".join(parts) or None


def limit_lines(L: dict | None) -> dict | None:
    if not L:
        return None

    def v(k: str) -> float | None:
        x = L.get(k)
        return x if is_num(x) else None

    out = []
    if v("drift_cap") is not None:
        out.append(("drift", f"Behaviour drift cap: {js_num(float(format(v('drift_cap'), '.3g')))}"))
    if v("train_time_s") is not None:
        mn = v("train_time_s") / 60
        out.append(("time", f"Training window: {fmt_int(mn) if float(mn).is_integer() else to_fixed(mn, 1)} minutes"))
    if v("stages_max") is not None:
        out.append(("stages", f"At most {fmt_int(v('stages_max'))} stages"))
    pm, um = v("passes_max"), v("updates_per_pass_max")
    if pm is not None or um is not None:
        parts = [x for x in (f"{fmt_int(pm)} passes" if pm is not None else None, f"{fmt_int(um)} updates per pass" if um is not None else None) if x]
        out.append(("passes", f"At most {' and '.join(parts)} in a stage"))
    cap = v("token_steps_cap")
    if cap is not None:
        about = ""
        q = v("cost_questions")
        if q is not None:
            n = fmt_int(js_round(q / 10) * 10)
            ans, tok = v("cost_answers"), v("cost_answer_tokens")
            about = (f", about {n} questions" + (f" at {fmt_int(ans)} {'answer' if ans == 1 else 'answers'} each" if ans is not None else "")
                     + " at today’s median answer length" + (f" ({fmt_int(tok)} tokens)" if tok is not None else "")
                     + f" and 1 pass; about {n}/k at k passes")
        out.append(("cost", f"Cost cap: {js_num(float(to_fixed(cap / 1e6, 2)))} million token-steps{about}"))
    return {"lines": out, "round": v("round")} if out else None


def tokens(theme: str) -> dict[str, str]:
    css = (ROOT / "site" / "styles.css").read_text("utf-8")
    block = re.search(r':root\[data-theme="dark"\]\s*\{(.*?)\n\}', css, re.S) if theme == "dark" else re.search(r"\n:root\s*\{(.*?)\n\}", css, re.S)
    return dict(re.findall(r"(--[a-z0-9-]+):\s*(#[0-9a-fA-F]{3,8})", block.group(1)))


# ---------------------------------------------------------------------------------------------------------------
# synthetic cores


def synth(core: dict, case: str) -> dict:
    c = copy.deepcopy(core)
    R = shown(c)
    rows = row_of(c)
    left = {r for r, row in rows.items() if fate_key(row) == "reverted"}
    ents = [e for e in c.get("entries") or [] if is_num(e.get("z")) and R["has"](e["round"])]
    at = heavy_rule(core)["at"]
    heavy = [e for e in ents if is_num(e.get("step_size")) and e["step_size"] >= at and not (e.get("status") == "winner" and e["round"] in left)]
    winners = sorted((e for e in ents if e.get("status") == "winner" and e["round"] not in left), key=lambda e: e["round"])
    if case == "higher":  # heavy entries score well above the rest, two crowns among them
        for i, e in enumerate(heavy):
            e["z"] = 2.6 + 0.15 * (i % 4)
        for e, step in zip(winners[-3:-1], (9.5, 12.5)):
            e["step_size"] = step
        c["limits"] = dict(LIMITS_FULL)
    elif case == "lower":  # heavy entries score well below the rest, one crown among them
        for i, e in enumerate(heavy):
            e["z"] = -3.6 - 0.2 * (i % 3)
        winners[-2]["step_size"] = 11.0
        c["limits"] = dict(LIMITS_PART)
    elif case == "nobetter":  # the heavy entries spread around the rest: the data cannot tell them apart
        zs = [0.9, -1.4, 0.4, -0.8, 1.1, -0.5, 0.2]
        for i, e in enumerate(heavy):
            e["z"] = zs[i % len(zs)]
        for b in c.get("batches") or []:  # the build's update totals, as the pipeline writes them
            stage_totals(b)
    elif case == "few":  # one heavy entry
        for e in heavy[1:]:
            e["step_size"] = 1.2
    elif case == "twoheavy":  # two heavy entries far above the rest: beyond two standard errors, not beyond chance
        for e in heavy[2:]:
            e["step_size"] = 1.2
        heavy[0]["z"], heavy[1]["z"] = 2.5, 3.5
    elif case == "noheavy":
        for e in ents:
            if is_num(e.get("step_size")) and e["step_size"] >= at:
                e["step_size"] = 1.0
    elif case == "nofile":
        c["batches"] = []
    elif case == "nolimits":  # the parameters were not cached: no limits, no training window
        c["limits"] = None
    elif case == "mixed":  # a mixed stage, with the build's totals
        b = next(b for b in c["batches"] if R["has"](b["round"]) and b["round"] not in left)
        b["recipe"]["stages"].append({"kind": "mixed", "passes": 2, "updates_per_pass": 3, "sft_rows": 40, "prompts": 20})
        stage_totals(b)
    elif case == "missing":  # nothing scored, no crowned file
        c["entries"] = [dict(e, z=None) for e in c.get("entries") or []]
        c["batches"] = []
        c.pop("limits", None)
    else:
        raise ValueError(case)
    return c


def stage_totals(b: dict) -> None:
    """a crowned file's update totals written as the pipeline writes them: each stage's updates, and their sums by kind"""
    stages = b["recipe"].get("stages") or []
    for st in stages:
        st["updates"] = (st.get("passes") or 1) * (st.get("updates_per_pass") or 1)
    for k in KINDS:
        b["recipe"][f"updates_{k}"] = sum(st["updates"] for st in stages if st.get("kind") == k)


CASES = ["higher", "lower", "nobetter", "few", "twoheavy", "noheavy", "nofile", "nolimits", "mixed", "missing"]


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


@pytest.fixture(scope="module")
def served():
    """one server per case, made on first use"""
    base = json.loads((built("dist") / "data" / "core.json").read_text("utf-8"))
    made: dict[str, tuple[Served, dict]] = {}
    tmps: list[Path] = []
    stack = []

    def get(case: str) -> tuple[Served, dict]:
        if case not in made:
            core = synth(base, case)
            tmp = Path(tempfile.mkdtemp(prefix=f"trainhard-{case}-"))
            tmps.append(tmp)
            s = Served(site_root(tmp, core))
            s.__enter__()
            stack.append(s)
            made[case] = (s, core)
        return made[case]

    try:
        yield get
    finally:
        for s in stack:
            s.__exit__(None, None, None)
        for t in tmps:
            shutil.rmtree(t, ignore_errors=True)


def fig(page, cls: str):
    return page.root.first(lambda n: n.tag == "figure" and cls in n.classes)


def reading(f) -> str:
    return f.first(lambda n: "ui-fig-reading" in n.classes).text()


def check_page(page, m: dict) -> None:
    """every reading on the page against the same readings recomputed here"""
    root = page.root.first(lambda n: "th" in n.classes and n.tag == "div")
    assert root is not None, "nothing drawn"
    rng = page.root.first(lambda n: "th-range" in n.classes).text()
    assert rng == f"{m['R']['text'][:1].upper()}{m['R']['text'][1:]}: {entries_word(m['f1']['scored'], 'scored')} and {fmt_int(len(m['f3']['files']))} crowned {'file' if len(m['f3']['files']) == 1 else 'files'}", rng
    f1, f2, f3 = fig(page, "th-steps"), fig(page, "th-pays"), fig(page, "th-updates")
    if m["f1"]["scored"]:
        assert reading(f1) == steps_reading(m), (reading(f1), steps_reading(m))
        for k in ("typical", "p10", "p90"):
            assert abs(float(f1.attrs[f"data-{k}"]) - m["f1"][k]) < 1e-12, k
        assert int(f1.attrs["data-scored"]) == m["f1"]["scored"] and int(f1.attrs["data-heavy"]) == m["f1"]["heavy"]
    else:
        assert f1 is None
    if m["f2"]["verdict"] != "empty":
        assert reading(f2) == pays_reading(m), (reading(f2), pays_reading(m))
        assert f2.attrs["data-verdict"] == m["f2"]["verdict"]
        for attr, val in (("data-mean-heavy", m["f2"]["heavy"]["mean"]), ("data-mean-other", m["f2"]["other"]["mean"]), ("data-se-heavy", m["f2"]["heavy"]["se"]),
                          ("data-se-other", m["f2"]["other"]["se"]), ("data-median-heavy", m["f2"]["heavy"]["median"]), ("data-diff", m["f2"]["diff"])):
            got = f2.attrs.get(attr, "")
            assert (got == "" and val is None) or abs(float(got) - val) < 1e-12, (attr, got, val)
        # Welch's t test: the page's t, degrees of freedom and p against scipy's
        test = m["f2"]["test"]
        for attr, key in (("data-t", "t"), ("data-df", "df"), ("data-p", "p")):
            got = f2.attrs.get(attr, "")
            assert (got == "" and test is None) or (test is not None and abs(float(got) - test[key]) <= 1e-10 * max(1.0, abs(test[key]))), (attr, got, test)
        note = f2.first(lambda n: "th-note" in n.classes)
        assert (note.text() if note else "") == group_note(m), (note.text() if note else "", group_note(m))
        # the table by group: entries, mean ± standard error, median, crowns, passed
        cells = [[c.text() for c in tr.kids if hasattr(c, "tag") and c.tag in ("td", "th")] for tr in f2.iter("tr")]
        body = [r for r in cells if r and r[0] in (f"normal (under {sig2(m['heavy_at'])})", f"heavy ({heavy_words(m)})")]
        for r, g in zip(body, (m["f2"]["other"], m["f2"]["heavy"])):
            mean = "n/a" if g["mean"] is None else sig(g["mean"], 2) + (f" ± {to_fixed(g['se'], 2)}" if g["se"] is not None else "")
            assert r[1:] == [fmt_int(g["n"]), mean, sig(g["median"], 2), fmt_int(g["crowns"]), fmt_int(g["passed"])], (r, g["n"])
    if m["f3"]["files"]:
        assert reading(f3) == updates_reading(m), (reading(f3), updates_reading(m))
        ctx = f3.first(lambda n: "ui-fig-ctx" in n.classes)
        assert (ctx.text() if ctx else "") == others_line(m), (ctx.text() if ctx else "", others_line(m))
        # the marks are the totals: one per kind with updates
        marks = sorted((int(x.attrs["data-round"]), x.attrs["data-update"], float(x.attrs["data-n"])) for x in f3.iter() if x.attrs.get("data-update"))
        want = sorted((f["round"], k, float(f[k])) for f in m["f3"]["files"] for k in KINDS if f[k] > 0)
        assert marks == want, (marks[:5], want[:5])
    else:
        assert f3 is None
    lim = page.root.first(lambda n: "th-limits" in n.classes)
    if m["limits"]:
        got = [li.text() for li in lim.iter("li")]
        assert got == [t for _k, t in m["limits"]["lines"]], got
        note = lim.first(lambda n: "th-note" in n.classes)
        assert (note.text() if note else None) == (f"These are the rules of round {m['limits']['round']}." if m["limits"]["round"] is not None else None)
    else:
        assert lim is None
    words = root.text()
    assert not BANNED.search(words), BANNED.search(words).group(0)
    assert json.loads(page.body.attrs["data-summary"]) == summary(m)


# ---------------------------------------------------------------------------------------------------------------
# the checks


@pytest.mark.parametrize("case", [c for c in CASES if c != "missing"])
def test_the_readings(served, case: str) -> None:
    s, core = served(case)
    m = model(core)
    if case == "higher":
        assert m["f2"]["verdict"] == "higher" and m["f2"]["heavy"]["crowns"] == 2, m["f2"]["verdict"]
    elif case == "lower":
        assert m["f2"]["verdict"] == "lower" and m["f2"]["heavy"]["crowns"] == 1
    elif case == "nobetter":
        assert m["f2"]["verdict"] == "nobetter"
    elif case == "few":
        assert m["f2"]["verdict"] == "few"
    elif case == "twoheavy":
        f = m["f2"]
        se_diff = math.sqrt(f["heavy"]["se"] ** 2 + f["other"]["se"] ** 2)
        assert f["heavy"]["n"] == 2 and abs(f["diff"]) > 2 * se_diff, (f["diff"], se_diff)  # beyond two standard errors
        assert f["verdict"] == "nobetter" and not f["test"]["beyond"], f["test"]  # but not beyond chance on so few
    elif case == "noheavy":
        assert m["f2"]["verdict"] == "none" and m["f1"]["heavy"] == 0
    elif case == "nofile":
        assert not m["f3"]["files"]
    elif case == "nolimits":
        assert m["limits"] is None
    elif case == "mixed":
        assert m["f3"]["mixed"]
    page = dump(url(s), width=1440, height=3600)
    clean(page)
    check_page(page, m)
    # the training window is drawn, and named in the key, only when the limits give it
    f1 = fig(page, "th-steps")
    windowed = bool(m["limits"]) and any(k == "time" for k, _t in m["limits"]["lines"])
    assert ("training window" in f1.first(lambda n: "ui-legend" in n.classes).text()) == windowed
    assert any(x.attrs.get("data-ref") == "window" for x in f1.iter()) == windowed


def test_all_rounds(served) -> None:
    s, core = served("higher")
    m = model(core, "all")
    page = dump(url(s, win="all"), width=1440, height=3600)
    clean(page)
    check_page(page, m)


def test_update_totals_from_the_build(served) -> None:
    """the build's totals, when it has them, equal the sums over the stages; the page reads them"""
    s, core = served("nobetter")
    for b in core["batches"]:
        rec = b["recipe"]
        stages = rec.get("stages") or []
        for k in KINDS:
            assert rec[f"updates_{k}"] == sum(st["updates"] for st in stages if st.get("kind") == k), (b["round"], k)
    page = dump(url(s), width=1440, height=3600)
    clean(page)
    check_page(page, model(core))


def test_nothing_drawn_without_data(served) -> None:
    s, core = served("missing")
    assert model(core) is None
    page = dump(url(s), width=1440, height=1200)
    clean(page)
    assert page.body.attrs.get("data-drawn") == "0" and json.loads(page.body.attrs["data-summary"]) is None


@pytest.mark.parametrize("theme", ["light", "dark"])
def test_marks_by_result(served, theme: str) -> None:
    s, core = served("higher")
    m = model(core)
    tok = tokens(theme)
    page = dump(url(s, theme=theme), width=1440, height=3600)
    clean(page)
    f1 = fig(page, "th-steps")
    svg = f1.first(lambda n: "th-plot" in n.classes).first(lambda n: n.tag == "svg")  # the chart, not a key's glyph
    marks = [x for x in svg.iter() if x.attrs.get("data-kind")]
    kind_of = {(s_["round"], s_["uid"]): s_["kind"] for s_ in m["scored"]}
    assert len(marks) == sum(1 for s_ in m["scored"] if s_["step"] is not None)
    colour = {"crowned": tok["--accent"], "lost": tok["--grey"], "easy": tok["--ink-2"]}
    for x in marks:
        k = x.attrs["data-kind"]
        assert k == kind_of[(int(x.attrs["data-round"]), int(x.attrs["data-uid"]))]
        if x.attrs.get("data-off"):
            assert x.tag == "path" and x.attrs["fill"].lower() == colour[k].lower(), x.attrs  # the off-scale marker
        elif k == "easy":
            assert x.tag == "path" and x.attrs["fill"] == "none" and x.attrs["stroke"].lower() == colour[k].lower(), x.attrs  # a cross
        else:
            assert x.tag == "circle" and x.attrs["fill"].lower() == colour[k].lower() and x.attrs["r"] == ("4.5" if k == "crowned" else "3"), x.attrs
    # the keys above each chart name its marks
    for cls, words in (("th-steps", ["crowned", "lost", "where most entries sit", f"heavy training: {heavy_words(m)} ({heavy_how(m)})", "training window, 60 minutes (lower row)"]),
                       ("th-pays", ["crowned", "lost", f"heavy training: {heavy_words(m)} ({heavy_how(m)})"] + [f"crown bar {b['bar']:g} (" for b in m["f2"]["bars"]]),
                       ("th-updates", ["reinforcement (GRPO) updates", "imitation (SFT) updates"])):
        f = fig(page, cls)
        key = f.first(lambda n: "ui-legend" in n.classes)
        assert key is not None, cls
        text = key.text()
        for w in words:
            assert w in text, (cls, w, text)
        # the key is in the figure's head, above its plot
        assert f.first(lambda n: n.tag == "figcaption").first(lambda n: "ui-legend" in n.classes) is not None


@pytest.mark.parametrize("width", [1440, 400])
def test_no_text_on_the_plots_and_no_overlap(served, width: int) -> None:
    s, _core = served("higher")
    page = dump(url(s, probe="overlap"), width=width, height=4000)
    clean(page)
    figs = probe(page)["figs"]
    assert len(figs) == 3
    number = re.compile(r"^[−-]?[\d,]+(\.\d+)?%?$")
    for f in figs:
        assert not f["overlaps"], (f["cls"], f["overlaps"][:4])
        bad = [t["s"] for t in f["texts"] if not t["cap"] and not number.match(t["s"])]
        assert not bad, (f["cls"], bad)
    caps = [t["s"] for f in figs for t in f["texts"] if t["cap"]]
    assert caps, "the crown reverted by hand is off the scale and carries its value"


def test_the_table_views(served) -> None:
    s, core = served("higher")
    m = model(core)
    page = dump(url(s, probe="tables"), width=1440, height=3600)
    clean(page)
    tables = probe(page)["tables"]
    steps = next(t["rows"] for t in tables if "th-steps" in t["fig"])
    assert steps[0] == ["Round", "uid", "Result", "Weight change", "Training time, minutes", "Behaviour drift", "Signal"]
    assert len(steps) - 1 == m["f1"]["scored"]
    top = sorted(m["scored"], key=lambda x: (-x["round"], -(x["step"] or 0)))[0]
    assert steps[1][:4] == [str(top["round"]), str(top["uid"]), f"{top['words']} · {top['fate']}" if top["kind"] == "crowned" and top["fate"] else top["words"], fmt_w(top["step"])]
    files = next(t["rows"] for t in tables if "th-updates" in t["fig"])
    assert files[0] == ["Round", "uid", "Stages", "Passes", "Updates per pass", "Imitation (SFT) updates", "Reinforcement (GRPO) updates", "Weight change", "Training time, minutes", "Fate"]
    want = [[str(f["round"]), fmt_int(f["imitation"]), fmt_int(f["reinforcement"])] for f in reversed(m["f3"]["files"])]
    assert [[r[0], r[5], r[6]] for r in files[1:]] == want


def test_phone_width(served) -> None:
    s, _core = served("higher")
    for theme in ("light", "dark"):
        page = dump(url(s, theme=theme), width=400, height=4000)
        clean(page)
        assert int(page.body.attrs.get("data-scrollw", "0")) <= 400, (theme, page.body.attrs.get("data-scrollw"))


@pytest.mark.parametrize("name", ["dist", "dist_fixture"])
@pytest.mark.parametrize("win", ["30", "all"])
def test_real_builds(name: str, win: str) -> None:
    build = built(name)
    core = json.loads((build / "data" / "core.json").read_text("utf-8"))
    m = model(core, win)
    tmp = Path(tempfile.mkdtemp(prefix="trainhard-real-"))
    try:
        with Served(site_root(tmp, None, build / "data")) as s:
            page = dump(url(s, win=win), width=1440, height=3600)
            clean(page)
            if not m:
                assert page.body.attrs.get("data-drawn") == "0"
                return
            check_page(page, m)
            # the build's update totals, once it carries them, equal the sums over the stages
            for b in core.get("batches") or []:
                rec = b.get("recipe") or {}
                for k in KINDS:
                    if is_num(rec.get(f"updates_{k}")):
                        stages = rec.get("stages") or []
                        own = [st.get("updates") if is_num(st.get("updates")) else (st.get("passes") or 1) * (st.get("updates_per_pass") or 1) for st in stages if st.get("kind") == k]
                        assert rec[f"updates_{k}"] == sum(own), (name, b["round"], k)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_threshold_follows_the_typical_weight_change(served) -> None:
    """a doubled typical weight change doubles the threshold, and the page reads it"""
    s, core = served("nobetter")
    base = heavy_rule(core)
    assert base["kind"] == "single" and base["at"] == HEAVY_TIMES * base["ref"]
    doubled = copy.deepcopy(core)
    for e in doubled["entries"]:
        if is_num(e.get("step_size")):
            e["step_size"] *= 2
    twice = heavy_rule(doubled)
    assert abs(twice["at"] - 2 * base["at"]) < 1e-9 * base["at"] and abs(twice["ref"] - 2 * base["ref"]) < 1e-9 * base["ref"]
    # with no winner that ran a single update, the median of all scored entries stands in
    for b in doubled["batches"]:
        b["recipe"]["updates_reinforcement"], b["recipe"]["updates_imitation"] = 3, 0
    fallback = heavy_rule(doubled)
    assert fallback["kind"] == "all" and fallback["at"] == HEAVY_TIMES * quantile([e["step_size"] for e in doubled["entries"] if is_num(e.get("z")) and is_num(e.get("step_size"))], 0.5)
    for c in (copy.deepcopy(core), doubled):
        tmp = Path(tempfile.mkdtemp(prefix="trainhard-rule-"))
        try:
            with Served(site_root(tmp, c)) as srv:
                page = dump(url(srv), width=1440, height=3600)
                clean(page)
                m = model(c)
                check_page(page, m)
                assert f"heavy training: {heavy_words(m)} ({heavy_how(m)})" in fig(page, "th-steps").first(lambda n: "ui-legend" in n.classes).text()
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
