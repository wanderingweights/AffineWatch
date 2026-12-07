"""The round range picker on Progress (site/js/range.js rangeControl; main.js ctx.range, ctx.setRange), in a real (headless)
browser, on both builds. Serves the working site/ over a build's data with a harness page that loads Progress in an iframe,
does what a reader does and writes what it saw into <pre id="result">:

  * a fresh reader gets the last 30 rounds, "Last 30" marked, no r= in the address and nothing stored;
  * each preset, the two typed rounds (a start after the end swaps, a round outside the build is clamped), a drag of each
    handle and of the shaded span (synthesised pointer events) and the keys on a handle (Left/Right, PageUp, Home/End) set
    the range, snap to the build's rounds, and update the words, the address (?r=...) and the stored choice (aw-range);
  * a reload keeps the range; the address wins over the stored choice; an unreadable spec is the default (and leaves the
    address);
  * the first pair follows the range: for "Last 10", "Since 175" and "All", worked out here from core.json, the crowns that
    passed the retest of those decided, and the expected passes by luck alone;
  * the sentence on how the two signals relate is decided against chance for the crowns of the range (Student's t on n - 2
    degrees of freedom, recomputed here with scipy), with "too few" under six crowns;
  * "Where the gain came from": its finding over the rounds of the range, decided against chance (a sign test over its
    crowns), and its closed line;
  * "First-time passes": the running counts restart at the range's first round (the cumulative fields less their value before
    it, luck's standard error from the difference of the squares), its finding and closed line; "Outside benchmarks": the
    merged models crowned in the range, its reading and closed line;
  * "Entries against the crown bar" (the entries of the range's latest crown-bar era in the range, against luck), "What luck
    alone means" (the crowns of the range), "Strong and weak topics" (its rounds in the range), "Every crown" (its rows):
    their closed lines and readings; "Why the model fails" and "Blind spots" say "now" in their heads;
  * "What crowned files train on" (the crowned files of the range, "too few … in this range to tell" when no measure could pass)
    and "Training difficulty" (the crowned files of the range): their closed lines;
  * "Does training stick?": its three pooled figures say they do not follow the range when it is not every round, and not
    when it is; with the pipeline's per-preset tables (trained_by_range) a preset draws from its own and says its rounds, any
    other range points to the presets; no block on Progress has a "Last 30 rounds | All" switch of its own;
  * the Monitor has no picker and its own window is not moved by the stored range;
  * at 400 px: no sideways scroll, both handles inside the page and at least 40 px wide to the pointer.

Skipped when the headless shell or a build is missing.
"""

from __future__ import annotations

import html
import json
import math
import re
from pathlib import Path

import pytest

from tests import test_filemix_dom as FM
from tests import test_firstpass_dom as FP
from tests import test_trainbands_dom as TB
from tests import test_trainedtime_dom as TT
from tests.test_exploits_progress_dom import OPEN, site_root
from tests.test_pages_dom import SHELL, Served, built, dump, load_core

stats = pytest.importorskip("scipy.stats")

BUILDS = ("dist", "dist_fixture")
MINUS = "\u2212"
NBSP = "\u00a0"
Q = "&nopoll=1&theme=light"

pytestmark = pytest.mark.skipif(not SHELL.exists(), reason="headless shell not installed")

HARNESS = """<!doctype html><meta charset="utf-8"><title>range</title>
<style>body{margin:0}iframe{width:%(w)dpx;height:1800px;border:0;display:block}</style>
<pre id="result">running</pre><iframe id="f"></iframe>
<script>
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
async function waitFor(fn, what, ms = 20000) {
  const t0 = Date.now();
  for (;;) { let v = null; try { v = fn(); } catch (e) { v = null; } if (v) return v;
    if (Date.now() - t0 > ms) throw new Error("timed out waiting for " + what); await sleep(100); }
}
(async () => {
  const out = {};
  try {
    localStorage.clear();
    %(pre)s
    const fr = document.getElementById("f");
    fr.src = %(src)s;
    let w = await waitFor(() => fr.contentWindow.document.querySelector(%(ready)s) && fr.contentWindow, "the page");
    await sleep(400);
    let d = w.document;
    const AX = %(axis)s;
    const look = () => {
      const ins = d.querySelectorAll(".rg-in");
      const reads = [...d.querySelectorAll(".pg > .pg-pair .ui-fig-reading")].map((x) => x.textContent);
      return {
        words: d.querySelector(".rg-words")?.textContent ?? null,
        search: w.location.search,
        stored: localStorage.getItem("aw-range"),
        pressed: [...d.querySelectorAll(".rg-presets button")].filter((b) => b.getAttribute("aria-pressed") === "true").map((b) => b.dataset.value),
        from: ins[0]?.value ?? null, to: ins[1]?.value ?? null,
        now: [...d.querySelectorAll(".rg-h")].map((h) => h.getAttribute("aria-valuenow")),
        crown: reads[0] ?? null, passes: reads[1] ?? null,
        relation: [...d.querySelectorAll(".pg > .pg-pair .ui-note")].map((x) => x.textContent).find((t) => t.includes("retest")) ?? null,
        folds: Object.fromEntries([...d.querySelectorAll("details.fs-fold")].map((f) => [f.id, f.querySelector(".rv-fo-read")?.textContent ?? null])),
        focused: d.activeElement ? d.activeElement.className : "",
      };
    };
    // the x of a round on the timeline, as range.js places it
    const xOf = (r) => {
      const t = d.querySelector(".rg-track");
      const W = t.querySelector("svg").getBoundingClientRect().width;
      const lo = AX[0], hi = AX[AX.length - 1], pad = 20;
      return t.getBoundingClientRect().left + pad + ((r - lo + 0.5) / (hi - lo + 1)) * (W - 2 * pad);
    };
    const drag = async (sel, fromX, toX) => {
      const h = d.querySelector(sel);
      const y = h.getBoundingClientRect().top + 12;
      const ev = (type, x) => h.dispatchEvent(new w.PointerEvent(type, { clientX: x, clientY: y, pointerId: 7, bubbles: true, button: 0, isPrimary: true, pointerType: "mouse" }));
      ev("pointerdown", fromX); ev("pointermove", (fromX + toX) / 2); ev("pointermove", toX); ev("pointerup", toX);
      await sleep(300);
      return look();
    };
    const key = async (sel, k, n = 1) => {
      const h = d.querySelector(sel);
      h.focus();
      for (let i = 0; i < n; i++) h.dispatchEvent(new w.KeyboardEvent("keydown", { key: k, bubbles: true }));
      await sleep(600);
      return look();
    };
    const typeIn = async (i, v) => {
      const x = d.querySelectorAll(".rg-in")[i];
      x.value = String(v);
      x.dispatchEvent(new w.Event("change", { bubbles: true }));
      await sleep(300);
      return look();
    };
    %(body)s
  } catch (e) { out.error = String((e && e.stack) || e); }
  document.getElementById("result").textContent = JSON.stringify(out);
})();
</script>
"""


def run(s: Served, root: Path, name: str, body: str, *, src: str = f"index.html?page=progress{Q}", pre: str = "", width: int = 1400,
        ready: str = ".rg-track .rg-h", axis: list[int] | None = None) -> dict:
    (root / f"_{name}.html").write_text(HARNESS % {"w": width, "pre": pre, "src": json.dumps(src), "ready": json.dumps(ready), "axis": json.dumps(axis or []), "body": body}, "utf-8")
    page = dump(s.url().replace("index.html", f"_{name}.html"), width=width + 80, height=1400, budget_ms=40000)
    m = re.search(r'<pre id="result">(.*?)</pre>', page.dom, re.S)
    assert m, "the harness wrote no result"
    out = json.loads(html.unescape(m.group(1)))
    assert "error" not in out, out["error"]
    assert not page.errors(), page.errors()
    return out


# ---------------------------------------------------------------------------------------------------------------
# the range, worked out here


def axis_of(core: dict) -> list[int]:
    return sorted({r["round"] for r in core["rounds"]})


def resolve(spec: str, axis: list[int]) -> tuple[int, int]:
    lo, hi = axis[0], axis[-1]
    if spec == "all":
        return lo, hi
    if spec in ("last10", "last30"):
        n = 10 if spec == "last10" else 30
        return axis[max(0, len(axis) - n)], hi
    a, _, b = spec.partition("-")
    clamp = lambda v: max(lo, min(hi, v))  # noqa: E731
    return clamp(int(a)), clamp(int(b)) if b else hi


def words(spec: str, axis: list[int]) -> str:
    a, b = resolve(spec, axis)
    n = sum(a <= r <= b for r in axis)
    return f"{'Round ' + str(a) if a == b else f'Rounds {a} to {b}'} · {n:,} {'round' if n == 1 else 'rounds'}"


def search_of(spec: str) -> str:
    return "" if spec == "last30" else f"r={spec}"


def spec_of(a: int, b: int, axis: list[int]) -> str:
    """range.js specOf: every round is "all", a range up to the latest round is "A-" """
    lo, hi = min(a, b), max(a, b)
    if lo <= axis[0] and hi >= axis[-1]:
        return "all"
    return f"{lo}-" if hi >= axis[-1] else f"{lo}-{hi}"


def outliers(core: dict) -> set[int]:
    """titles.js outlierRounds"""
    out = {r["round"] for r in core["rounds"] if isinstance((r.get("crown") or {}).get("z"), (int, float)) and r["crown"]["z"] >= 8}
    out |= {b["round"] for b in core.get("batches") or [] if (b.get("key_exposure_test") or 0) >= 0.5 or (b.get("recite_share") or 0) >= 0.5}
    return out


def first_pair(core: dict, spec: str) -> tuple[str, str]:
    """the readings of the two figures over the range: "P of D" and "P against E" (crowns crowned in the range; decided:
    passed or failed the retest and not left out)"""
    a, b = resolve(spec, axis_of(core))
    outs = outliers(core)
    crowns = [r for r in core["rounds"] if r.get("crown") and isinstance(r["crown"].get("z"), (int, float)) and a <= r["round"] <= b]
    decided = [r for r in crowns if r.get("crown_status") in ("paid", "unpaid") and r["round"] not in outs]
    passed = sum(r["crown_status"] == "paid" for r in decided)
    bar = (core.get("meta") or {}).get("retest_bar")
    bar = bar if isinstance(bar, (int, float)) else 0.5
    luck = 1 - 0.5 * (1 + math.erf(bar / math.sqrt(2)))
    if not decided:
        return ("None yet", "None yet") if crowns else ("None", "None")
    e = len(decided) * luck
    return f"{passed:,} of {len(decided):,}", f"{passed:,} against {e:.1f}"


# ---------------------------------------------------------------------------------------------------------------
# the tests


@pytest.fixture(scope="module", params=BUILDS)
def built_site(request, tmp_path_factory):
    build = built(request.param)
    core = load_core(build)
    root = site_root(tmp_path_factory.mktemp(f"range-{request.param}"), build)
    with Served(root) as s:
        yield request.param, core, root, s


PRESETS = """
    out.fresh = look();
    out.presets = [];
    for (const v of [...d.querySelectorAll(".rg-presets button")].map((b) => b.dataset.value)) {
      d.querySelector(`.rg-presets button[data-value="${v}"]`).click();
      await sleep(300);
      out.presets.push({ v, ...look() });
    }
"""


def test_a_fresh_reader_and_the_presets(built_site) -> None:
    name, core, root, s = built_site
    axis = axis_of(core)
    out = run(s, root, "presets", PRESETS, axis=axis)
    fresh = out["fresh"]
    assert fresh["words"] == words("last30", axis), fresh["words"]
    assert "r=" not in fresh["search"] and fresh["stored"] is None and fresh["pressed"] == ["last30"], fresh
    assert fresh["crown"] == first_pair(core, "last30")[0] and fresh["passes"] == first_pair(core, "last30")[1], fresh
    assert [p["v"] for p in out["presets"]][:2] == ["last10", "last30"] and out["presets"][-1]["v"] == "all"
    for p in out["presets"]:
        v = p["v"]
        assert p["words"] == words(v, axis), (v, p["words"])
        assert (search_of(v) in p["search"]) and (v != "last30" or "r=" not in p["search"]), (v, p["search"])
        assert p["stored"] == v and p["pressed"] == [v], (v, p)
        a, b = resolve(v, axis)
        assert p["now"] == [str(a), str(b)] and (p["from"], p["to"]) == (str(a), str(b)), (v, p)


@pytest.mark.parametrize("spec", ["last10", "175-", "all"])
def test_the_first_pair_follows_the_range(built_site, spec: str) -> None:
    name, core, root, s = built_site
    out = run(s, root, f"pair_{spec}", "    out.first = look();", src=f"index.html?page=progress{Q}&r={spec}", axis=axis_of(core))
    want = first_pair(core, spec)
    assert (out["first"]["crown"], out["first"]["passes"]) == want, (spec, out["first"], want)
    assert out["first"]["words"] == words(spec, axis_of(core))


def test_typed_rounds_drags_and_keys(built_site) -> None:
    name, core, root, s = built_site
    axis = axis_of(core)
    lo, hi = axis[0], axis[-1]
    a, b = axis[len(axis) // 3], axis[(2 * len(axis)) // 3]
    body = f"""
    out.typed = [await typeIn(0, {a}), await typeIn(1, {b}), await typeIn(0, {b} + 3), await typeIn(0, 1)];
    // from the range of the last step ({lo} to {b} + ...): drag the start handle to round {a}, the end handle to round {b}
    out.dragA = await drag(".rg-h-a", xOf(Number(look().now[0])), xOf({a}) + 2);
    out.dragB = await drag(".rg-h-b", xOf(Number(look().now[1])), xOf({b}) - 2);
    // the span, by three rounds' width
    const span = d.querySelector(".rg-span").getBoundingClientRect();
    const mid = span.left + span.width / 2;
    out.dragSpan = await drag(".rg-span", mid, mid + (xOf(AX[3]) - xOf(AX[0])));
    out.keyRight = await key(".rg-h-a", "ArrowRight", 2);
    out.keyHome = await key(".rg-h-a", "Home");
    out.keyEnd = await key(".rg-h-b", "End");
    out.keyPage = await key(".rg-h-a", "PageUp");
    """
    out = run(s, root, "typed", body, axis=axis)
    t = out["typed"]
    # a typed start; a typed end; a start after the end swaps; a round outside the build is clamped
    assert t[0]["stored"] == spec_of(a, hi, axis) and t[0]["words"] == words(spec_of(a, hi, axis), axis), t[0]
    assert t[1]["stored"] == spec_of(a, b, axis), t[1]
    assert t[2]["stored"] == spec_of(b + 3, b, axis) or t[2]["stored"] == f"{b}-{hi}", t[2]  # a start after the end: swapped
    assert resolve(t[3]["stored"], axis)[0] == lo, t[3]
    # drags snap to rounds of the build
    ra = resolve(out["dragA"]["stored"], axis)
    assert ra[0] == a and str(a) in out["dragA"]["words"], out["dragA"]
    rb = resolve(out["dragB"]["stored"], axis)
    assert rb == (a, b), (out["dragB"], a, b)
    rs = resolve(out["dragSpan"]["stored"], axis)
    assert axis.index(rs[0]) - axis.index(a) == 3 and axis.index(rs[1]) - axis.index(b) == 3, (rs, a, b)
    for k in ("dragA", "dragB", "dragSpan"):
        st = out[k]["stored"]
        assert search_of(st) in out[k]["search"], (k, out[k])
    # keys: two rounds right, Home to the first round, End to the latest, PageUp five rounds
    kr = resolve(out["keyRight"]["stored"], axis)
    assert axis.index(kr[0]) - axis.index(rs[0]) == 2, (kr, rs)
    assert "rg-h-a" in out["keyRight"]["focused"], "the handle lost the keyboard focus after the page was drawn again"
    assert resolve(out["keyHome"]["stored"], axis)[0] == lo
    assert resolve(out["keyEnd"]["stored"], axis)[1] == hi
    assert axis.index(resolve(out["keyPage"]["stored"], axis)[0]) == min(5, axis.index(resolve(out["keyPage"]["stored"], axis)[1])), out["keyPage"]


def test_reload_address_and_a_bad_spec(built_site) -> None:
    name, core, root, s = built_site
    axis = axis_of(core)
    kept = run(s, root, "kept", "    out.first = look();", pre='localStorage.setItem("aw-range", "175-");', axis=axis)
    assert kept["first"]["words"] == words("175-", axis) and "r=175-" in kept["first"]["search"], kept["first"]
    wins = run(s, root, "wins", "    out.first = look();", pre='localStorage.setItem("aw-range", "last10");', src=f"index.html?page=progress{Q}&r=163-", axis=axis)
    assert wins["first"]["words"] == words("163-", axis) and wins["first"]["stored"] == "last10", wins["first"]
    bad = run(s, root, "bad", "    out.first = look();", src=f"index.html?page=progress{Q}&r=round-ten", axis=axis)
    assert bad["first"]["words"] == words("last30", axis) and "r=" not in bad["first"]["search"], bad["first"]
    out_of = run(s, root, "clamped", "    out.first = look();", src=f"index.html?page=progress{Q}&r=1-99999", axis=axis)
    assert out_of["first"]["words"] == words("all", axis), out_of["first"]


def test_the_monitor_keeps_its_own_window(built_site) -> None:
    name, core, root, s = built_site
    body = """
    out.picker = Boolean(d.querySelector(".rg"));
    out.win = [...d.querySelectorAll("#board button[data-value]")].filter((b) => b.getAttribute("aria-pressed") === "true").map((b) => b.dataset.value);
    """
    out = run(s, root, "monitor", body, src=f"index.html?page=monitor{Q}", pre='localStorage.setItem("aw-range", "175-");', ready="#board .bd-row, #board .sec-error, #board-mount > *")
    assert out["picker"] is False, "a range picker on the Monitor"
    assert "30" in out["win"], out["win"]


def test_at_400_px(built_site) -> None:
    name, core, root, s = built_site
    body = """
    out.scroll = Math.max(d.documentElement.scrollWidth, d.body.scrollWidth);
    out.width = d.documentElement.clientWidth;
    out.handles = [...d.querySelectorAll(".rg-h")].map((h) => { const r = h.getBoundingClientRect(); return { left: r.left, right: r.right, width: r.width }; });
    """
    out = run(s, root, "narrow", body, width=400, src=f"index.html?page=progress{Q}&r=163-", axis=axis_of(core))
    assert out["scroll"] <= out["width"], f"the page scrolls sideways at 400 px: {out['scroll']} > {out['width']}"
    for h in out["handles"]:
        assert h["width"] >= 40 and h["left"] >= -1 and h["right"] <= out["width"] + 1, out["handles"]


# ---------------------------------------------------------------------------------------------------------------
# the findings over the range, decided against chance


def fmt_signed1(v: float) -> str:
    """readings.js sgn: points to one decimal, a sign unless it rounds to zero"""
    t = f"{abs(v * 100):.1f}"
    return ("" if float(t) == 0 else "+" if v > 0 else MINUS) + t


def median(xs: list[float]) -> float:
    a = sorted(xs)
    pos = (len(a) - 1) * 0.5
    lo, hi = math.floor(pos), math.ceil(pos)
    return a[lo] + (a[hi] - a[lo]) * (pos - lo)


def relation_line(core: dict, spec: str) -> str:
    """progress.js relation(): the crowns of the range decided on retest with a retest signal; Pearson r; "too few" under six;
    related only when beyond the 95% critical value of Student's t on n - 2 degrees of freedom"""
    a, b = resolve(spec, axis_of(core))
    outs = outliers(core)
    pts = [
        (r["crown"]["z"], r["crown_retest"]["z"])
        for r in core["rounds"]
        if r.get("crown") and isinstance(r["crown"].get("z"), (int, float)) and a <= r["round"] <= b
        and r.get("crown_status") in ("paid", "unpaid") and r["round"] not in outs
        and isinstance((r.get("crown_retest") or {}).get("z"), (int, float))
    ]
    n = len(pts)
    if n < 3:
        return ""
    mx, my = sum(x for x, _ in pts) / n, sum(y for _, y in pts) / n
    sxy = sum((x - mx) * (y - my) for x, y in pts)
    sxx, syy = sum((x - mx) ** 2 for x, _ in pts), sum((y - my) ** 2 for _, y in pts)
    if not (sxx > 0 and syy > 0):
        return ""
    r = sxy / math.sqrt(sxx * syy)
    if n < 6:
        return "Too few crowns in this range to tell whether a stronger crown retests better."
    rt = f"r = {MINUS if r < 0 and round(abs(r), 2) else ''}{abs(r):.2f} over {n} crowns"
    t = abs(r) * math.sqrt((n - 2) / (1 - r * r))
    if not 2 * stats.t.sf(t, n - 2) < 0.05:
        return f"A stronger crown does not measurably retest better ({rt})."
    if r >= 0.5:
        return f"A stronger crown retests better: the two signals are related ({rt})."
    if r <= -0.5:
        return f"A stronger crown retests worse: the two signals are related ({rt})."
    return f"A stronger crown retests only a little {'better' if r > 0 else 'worse'}: the two signals are weakly related ({rt})."


CLEAR, SPLIT = ("gained", "lost"), ("split_pass", "split_fail")


def excess(row: dict) -> tuple[float, float] | None:
    """readings.js gainExcess: the gain beyond chance on sure (clear) and on unsure (split) questions"""
    def has(o):
        return isinstance(o, dict) and any(isinstance(o.get(i), (int, float)) for i in CLEAR + SPLIT)

    def total(o, ids):
        return sum(o[i] if isinstance(o.get(i), (int, float)) else 0 for i in ids)

    pts, same = row.get("points"), row.get("identical")
    if not (has(pts) and has(same)):
        return None
    return total(pts, CLEAR) - total(same, CLEAR), total(pts, SPLIT) - total(same, SPLIT)


def gain_finding(gain: dict, core: dict, spec: str) -> tuple[str | None, str]:
    """gainrounds.js over a range: (the line under the title, the closed line)"""
    a, b = resolve(spec, axis_of(core))
    rows = [r for r in gain.get("rounds") or [] if isinstance(r.get("round"), (int, float)) and a <= r["round"] <= b]
    if not rows:
        return None, f"no gain data in {'round ' + str(a) if a == b else f'rounds {a} to {b}'}"
    ex = [e for e in (excess(r) for r in rows if r.get("role") == "winner") if e]
    n, k = len(ex), sum(c > u for c, u in ex)
    if not n:
        return "No crown in this range has a chance estimate, so where its gain came from cannot be told.", "no crown with a chance estimate in this range"
    if n >= 5 and stats.binomtest(k, n, 0.5).pvalue < 0.05 and 2 * k != n:
        mc, mu = fmt_signed1(median([c for c, _ in ex])), fmt_signed1(median([u for _, u in ex]))
        if 2 * k > n:
            return (f"In {k} of {n} crowns most of the gain beyond chance is on sure questions: median sure {mc} · unsure {mu} points.",
                    f"{k} of {n} crowns: most gain beyond chance on sure questions")
        return (f"In {n - k} of {n} crowns most of the gain beyond chance is on unsure questions: median unsure {mu} · sure {mc} points.",
                f"{n - k} of {n} crowns: most gain beyond chance on unsure questions")
    return (f"Too few crowns in this range to tell whether most of the gain beyond chance is on sure or on unsure questions: on sure questions in {k} of {n} crowns with a chance estimate.",
            f"too few crowns in this range to tell: sure in {k} of {n}")


def load_gain(name: str) -> dict | None:
    f = built(name) / "data" / "gain_rounds.json"
    return json.loads(f.read_text("utf-8")) if f.exists() else None


SPECS = ["last10", "175-", "163-180", "all"]

FINDINGS = """
    await waitFor(() => d.querySelector("#gainrounds .gr-find, #gainrounds .gr-none"), "the gain block", 30000);
    out.first = look();
    out.find = d.querySelector("#gainrounds .gr-find")?.textContent ?? null;
    out.none = d.querySelector("#gainrounds .gr-none")?.textContent ?? null;
"""


@pytest.mark.parametrize("spec", SPECS)
def test_findings_are_decided_for_the_crowns_of_the_range(built_site, spec: str) -> None:
    name, core, root, s = built_site
    out = run(s, root, f"find_{spec}", FINDINGS, src=f"index.html?page=progress{Q}&r={spec}#gainrounds", axis=axis_of(core))
    want = relation_line(core, spec)
    got = (out["first"]["relation"] or "").replace(NBSP, " ")
    assert (want in got) if want else ("retests" not in got or "too few" in got.lower()), (spec, got, want)
    gain = load_gain(name)
    if gain is None:
        return
    line, closed = gain_finding(gain, core, spec)
    assert out["find"] == line, (spec, out["find"], line)
    assert out["first"]["folds"].get("gainrounds") == closed, (spec, out["first"]["folds"].get("gainrounds"), closed)


POOLED = """
    await waitFor(() => d.querySelector("#trainedtime .tt"), "the trained-time block", 30000);
    await sleep(300);
    out.figs = [...d.querySelectorAll("#trainedtime figure.ui-fig")].map((f) => ({ name: f.querySelector(".ui-fig-name")?.textContent ?? "", pooled: f.querySelector(".rg-pooled")?.textContent ?? null }));
    out.closed = look().folds.trainedtime;
"""
POOLED_NAMES = {"Does training stick?", "Does training fade?", "Challenger on trained vs untrained"}


@pytest.mark.parametrize("spec", ["175-", "last10", "170-180", "all"])
def test_the_pooled_figures_say_which_rounds_they_pool(built_site, spec: str) -> None:
    """On a preset the pipeline pooled (gain_rounds.json trained_by_range) the three figures read its tables and say its rounds,
    and the closed line is that entry's; on any other range they stay pooled over every round and say so (pointing to the
    presets when the file has them); on every round, no line"""
    name, core, root, s = built_site
    out = run(s, root, f"pooled_{spec.replace('-', '_')}", POOLED, src=f"index.html?page=progress{Q}&r={spec}#trainedtime", axis=axis_of(core))
    pooled = [f for f in out["figs"] if f["name"] in POOLED_NAMES]
    if not pooled:
        pytest.skip("this build draws no pooled training figure")
    gain = load_gain(name) or {}
    by = gain.get("trained_by_range") or {}
    entry = by.get(spec)
    for f in pooled:
        if spec == "all":
            assert f["pooled"] is None, f
        elif entry:
            n = len(entry["rounds"]) if isinstance(entry.get("rounds"), list) else entry["rounds"]
            assert f["pooled"] == f"Pooled over rounds {entry['first']} to {entry['last']} ({n} {'round' if n == 1 else 'rounds'}), the range shown.", f
        else:
            tail = ": pick a preset to see this figure for a range." if by else "; this figure does not follow the range."
            assert f["pooled"] and f["pooled"].startswith("Pooled over every round (") and f["pooled"].endswith(tail), f
    others = [f for f in out["figs"] if f["name"] not in POOLED_NAMES]
    assert all(f["pooled"] is None for f in others), others
    if entry:  # the closed line is the entry's, worked out by the trained-time test's rules
        want = TT.want_summary({**gain, "trained_times": entry.get("trained_times") or [], "trained_recency": entry.get("trained_recency") or []})
        assert out["closed"] == want, (spec, out["closed"], want)
    else:
        assert (out["closed"] or "").endswith("(pooled over every round)") == (spec != "all"), out["closed"]


NO_SWITCH = """
    await sleep(3000);
    out.switches = [...d.querySelectorAll("button")].map((b) => b.textContent.trim()).filter((t) => /^Last \\d+ rounds$|^All \\d+$/.test(t));
    out.open = [...d.querySelectorAll("details.fs-fold")].filter((f) => f.open).length;
"""


def test_no_block_on_progress_has_a_window_switch(built_site) -> None:
    name, core, root, s = built_site
    out = run(s, root, "noswitch", NO_SWITCH, pre=OPEN("progress"), axis=axis_of(core))
    assert out["open"] >= 3, out
    assert out["switches"] == [], out["switches"]


def first_lines(gain: dict, core: dict, spec: str) -> tuple[str | None, str | None]:
    """firstpass.js over a range, at the default threshold: (the finding under the title, the closed line). The running counts
    restart at the range's first round: each cumulative field less its value at the latest earlier round that has it (0
    without one), luck's standard error the square root of the difference of the squared ones"""
    a, b = resolve(spec, axis_of(core))
    key = next((k for k in FP.THRESHOLDS if FP.latest_side(gain, k)), None)
    if key is None:
        return None, None
    rows = FP.rows_of(gain, key)
    before = [x for x in rows if x["round"] < a]
    base = {k: next((x["side"][k] for x in reversed(before) if FP.num(x["side"].get(k)) is not None), 0) for k in FP.CUMS + FP.SES}

    def rebased(side: dict) -> dict:
        out = dict(side)
        for k in FP.CUMS:
            out[k] = out[k] - base[k] if FP.num(out.get(k)) is not None else None
        for k in FP.SES:
            out[k] = math.sqrt(max(0.0, out[k] ** 2 - base[k] ** 2)) if FP.num(out.get(k)) is not None else None
        return out

    inside = [rebased(x["side"]) for x in rows if a <= x["round"] <= b]
    s = next((x for x in reversed(inside) if FP.num(x.get("cum_first")) is not None and FP.num(x.get("cum_expected")) is not None), None)
    if s is None:
        return None, f"no first-time pass counts in {'round ' + str(a) if a == b else f'rounds {a} to {b}'}"
    when = "in this range" if before else "so far"
    vs = FP.verdict(s["cum_first"], s["cum_expected"], s["cum_expected_se"])
    vh = FP.verdict(s["cum_held"], s["cum_expected_held"], s["cum_expected_held_se"])
    solves = f"{FP.plural(s['cum_first'], 'first-time pass', 'first-time passes')} {when} against {FP.about(s['cum_expected'])} by luck ({FP.pm(s['cum_expected_se'])})"
    if vh is None:
        line = f"{solves}: {FP.VERDICT[vs]}."
    else:
        held = f"{FP.fmt_int(s['cum_held'])} held against {FP.about(s['cum_expected_held'])} ({FP.pm(s['cum_expected_held_se'])})"
        line = f"{solves} · {held}: {FP.VERDICT[vs]}." if vs == vh else f"{solves}: {FP.VERDICT[vs]} · {held}: {FP.VERDICT[vh]}."
    return line, f"{FP.plural(s['cum_first'], 'first-time pass', 'first-time passes')} against {FP.about(s['cum_expected'])} by luck: {FP.VERDICT[vs]}"


def pct1(v: float) -> str:
    return f"{v * 100:.1f}%"


def bench_line(core: dict, spec: str) -> str | None:
    """progress.js benchFinding over a range, its closed line: the merged models crowned in the range, the first against the
    latest, "no measurable change" within twice the standard error of the difference"""
    bm = core.get("benchmarks") or {}
    if not [x for x in bm.get("series") or [] if isinstance(x, dict) and isinstance(x.get("label"), str)]:
        return None
    a, b = resolve(spec, axis_of(core))
    latest = (core.get("meta") or {}).get("latest_round")
    latest = latest if isinstance(latest, (int, float)) else math.inf
    isnum = lambda v: isinstance(v, (int, float)) and not isinstance(v, bool)  # noqa: E731
    models = sorted((m for m in bm.get("models") or [] if isinstance(m, dict) and m.get("kind") in ("merged", None) and isnum(m.get("round"))
                     and isnum(m.get("score")) and m["round"] <= latest and a <= m["round"] <= b), key=lambda m: m["round"])
    if not models:
        return f"no merged model in {'round ' + str(a) if a == b else f'rounds {a} to {b}'}"
    x, y = models[0], models[-1]
    if x is y:
        return f"{pct1(y['score'])} after round {y['round']}"
    d = y["score"] - x["score"]
    se = math.sqrt((x.get("se") if isnum(x.get("se")) else 0) ** 2 + (y.get("se") if isnum(y.get("se")) else 0) ** 2)
    move = "no measurable change" if abs(d) <= 2 * se else f"{'up' if d > 0 else 'down'} {abs(d) * 100:.1f} points"
    return f"{move} since round {x['round']}: {pct1(x['score'])} → {pct1(y['score'])}"


PASSES = """
    await waitFor(() => d.querySelector("#firstpass .fp-find, #firstpass .fp-none"), "the first-time passes block", 30000);
    await sleep(300);
    out.first = look();
    out.find = d.querySelector("#firstpass .fp-find")?.textContent ?? null;
"""


@pytest.mark.parametrize("spec", ["last10", "175-", "all"])
def test_first_time_passes_and_benchmarks_follow_the_range(built_site, spec: str) -> None:
    name, core, root, s = built_site
    out = run(s, root, f"passes_{spec.replace('-', '_')}", PASSES, src=f"index.html?page=progress{Q}&r={spec}#firstpass", axis=axis_of(core))
    gain = load_gain(name)
    if gain is not None:
        line, closed = first_lines(gain, core, spec)
        if line is not None:
            assert " ".join((out["find"] or "").split()) == line, (spec, out["find"], line)
        if closed is not None:
            assert out["first"]["folds"].get("firstpass") == closed, (spec, out["first"]["folds"].get("firstpass"), closed)
    want = bench_line(core, spec)
    if want is not None:
        assert out["first"]["folds"].get("benchmarks") == want, (spec, out["first"]["folds"].get("benchmarks"), want)


def entries_line(core: dict, spec: str) -> str | None:
    """the closed line of "Entries against the crown bar": the range's latest crown-bar era, its scored signals in the range
    (rounds reverted by hand left out), those above the bar, and luck's count"""
    a, b = resolve(spec, axis_of(core))
    eras = sorted((e for e in core.get("z_eras") or [] if isinstance(e.get("bar"), (int, float)) and isinstance(e.get("first_round"), (int, float))
                   and e["first_round"] <= b and (e.get("last_round") if isinstance(e.get("last_round"), (int, float)) else math.inf) >= a), key=lambda e: e["first_round"])
    if not eras:
        return None
    e = eras[-1]
    lo, hi = max(a, e["first_round"]), min(b, e["last_round"] if isinstance(e.get("last_round"), (int, float)) else math.inf)
    reverted = {r["round"] for r in core["rounds"] if r.get("crown_fate") == "reverted"}
    zs = [z for r in core["rounds"] if lo <= r["round"] <= hi and r["round"] not in reverted for z in (r.get("z_values") or []) if isinstance(z, (int, float))]
    share = e["luck_share"] if isinstance(e.get("luck_share"), (int, float)) else 1 - 0.5 * (1 + math.erf(e["bar"] / math.sqrt(2)))
    above = round(sum(z > e["bar"] for z in zs) / len(zs) * len(zs)) if zs else 0
    return f"{above:,} of {len(zs):,} above the bar · luck alone {len(zs) * share:.1f}"


def crowns_of(core: dict, spec: str) -> list[dict]:
    a, b = resolve(spec, axis_of(core))
    return [r for r in core["rounds"] if r.get("crown") and isinstance(r["crown"].get("z"), (int, float)) and a <= r["round"] <= b]


def topics_line(core: dict, spec: str) -> str | None:
    """the closed line of "Strong and weak topics" over the range: its weakest topic over the last rounds with results"""
    t = (core.get("judge") or {}).get("topics") or {}
    if not t.get("rounds"):
        return None
    a, b = resolve(spec, axis_of(core))
    answered = lambda by: any((p or {}).get("rollouts", 0) > 0 for p in (by or {}).values())  # noqa: E731
    used = []
    for r in sorted((r for r in t["rounds"] if a <= r["round"] <= b), key=lambda r: r["round"]):
        by = r.get("head_core") if answered(r.get("head_core")) else r.get("head")
        if answered(by):
            used.append(by)
    if len(used) < 2:
        return f"too few rounds with topic results in {'round ' + str(a) if a == b else f'rounds {a} to {b}'}"
    last = used[-min(10, len(used) // 2):]
    rates = []
    for tid in t.get("order") or []:
        k = sum((r.get(tid) or {}).get("passes", 0) for r in last)
        n = sum((r.get(tid) or {}).get("rollouts", 0) for r in last)
        if n > 0:
            rates.append(((t.get("labels") or {}).get(tid, tid), k / n))
    name, v = min(rates, key=lambda x: (x[1], x[0]))
    return f"weakest: {name.lower()} {pct1(v)}"


BLOCKS = """
    await waitFor(() => d.querySelector("#crowns .ui-table, #crowns .ui-note"), "every crown", 30000);
    const more = [...d.querySelectorAll("#crowns button")].find((b) => /^Show all/.test(b.textContent.trim()));
    if (more) { more.click(); await sleep(200); }
    out.first = look();
    out.rows = d.querySelectorAll("#crowns tbody tr").length;
    out.empty = d.querySelector("#crowns .ui-table")?.textContent.includes("No crown in") ?? null;
    out.luck = [...d.querySelectorAll("#entries .pg-luck p")].map((x) => x.textContent);
    out.names = Object.fromEntries([...d.querySelectorAll("details.fs-fold")].map((f) => [f.id, f.querySelector(".rv-fo-name")?.textContent ?? null]));
"""


@pytest.mark.parametrize("spec", ["last10", "175-", "all"])
def test_entries_luck_topics_and_every_crown_follow_the_range(built_site, spec: str) -> None:
    name, core, root, s = built_site
    out = run(s, root, f"blocks_{spec.replace('-', '_')}", BLOCKS, src=f"index.html?page=progress{Q}&r={spec}", pre=OPEN("progress", "crowns", "entries"), axis=axis_of(core))
    folds, names = out["first"]["folds"], out["names"]
    want = entries_line(core, spec)
    if want is not None:
        assert folds.get("entries") == want, (spec, folds.get("entries"), want)
    crowns = crowns_of(core, spec)
    assert out["rows"] == len(crowns) or (not crowns and out["empty"]), (spec, out["rows"], len(crowns))
    if crowns:
        assert folds.get("crowns", "").startswith(f"{len(crowns):,} crown{'s' if len(crowns) != 1 else ''} · latest: round {crowns[-1]['round']}, "), folds.get("crowns")
    want = topics_line(core, spec)
    if want is not None and "topics" in folds:
        assert folds["topics"] == want, (spec, folds["topics"], want)
    # what luck alone means, over the crowns of the range with a retest result
    outs = outliers(core)
    decided = [r for r in crowns if r.get("crown_status") in ("paid", "unpaid") and r["round"] not in outs]
    gains = [r["crown"]["delta"] for r in decided if isinstance(r["crown"].get("delta"), (int, float))]
    regains = [(r.get("crown_retest") or {}).get("delta") for r in decided]
    regains = [g for g in regains if isinstance(g, (int, float))]
    sentence = next((t for t in out["luck"] if "gained" in t), None)
    if gains and regains:
        who = "So far the average crown" if spec == "all" else "The one crown of this range with a retest result" if len(decided) == 1 else "In this range the average crown"
        assert sentence and sentence.startswith(f"{who} gained {sum(gains) / len(gains) * 100:.1f} points when crowned"), (spec, sentence)
    # the two blocks about the model and the pool as they are now
    for fid, head in (("failures", "Why the model fails now"), ("blindspots", "Blind spots now")):
        if fid in names:
            assert names[fid] == head, names[fid]


BY_RANGE = """
    await waitFor(() => d.querySelector("#trainedtime .tt"), "the trained-time block", 30000);
    await sleep(300);
    out.figs = [...d.querySelectorAll("#trainedtime figure.ui-fig")].map((f) => ({ name: f.querySelector(".ui-fig-name")?.textContent ?? "", pooled: f.querySelector(".rg-pooled")?.textContent ?? null, reading: f.querySelector(".ui-fig-reading")?.textContent ?? null }));
    out.closed = look().folds.trainedtime;
"""


def no_ranges(cells: list[dict]) -> list[dict]:
    """cells as the pipeline writes those pooled from fewer than 3 rounds: their values, no range (lo, hi and standard errors null)"""
    out = []
    for c in cells:
        c = json.loads(json.dumps(c))
        for k in ("gain_se", "lift_se"):
            if k in c:
                c[k] = None
        for k in ("defender_rate", "challenger_rate"):
            if isinstance(c.get(k), dict):
                c[k] = {**c[k], "lo": None, "hi": None}
        for k in ("lift_lo", "lift_hi", "gain_lo", "gain_hi"):
            if k in c:
                c[k] = None
        out.append(c)
    return out


def test_the_pooled_figures_read_a_presets_own_tables(tmp_path) -> None:
    """gain_rounds.json trained_by_range (the pipeline's tables pooled over each preset's rounds, keyed by its spec): on a preset
    with an entry the three figures draw from it (here its recency table is empty, so "Does training fade?" is not drawn) and
    say its rounds; on any other range they stay pooled over every round and point to the presets; on every round, no line"""
    build = built("dist")
    gain = load_gain("dist")
    if gain is None or not gain.get("trained_times"):
        pytest.skip("no pooled training tables in this build")
    core = load_core(build)
    lo, hi = resolve("175-", axis_of(core))
    gain = dict(gain)
    lo2, hi2 = resolve("163-", axis_of(core))
    gain["trained_by_range"] = {"175-": {"first": lo, "last": hi, "rounds": sum(lo <= r <= hi for r in axis_of(core)),
                                          "trained_times": gain["trained_times"], "trained_pooled": gain.get("trained_pooled") or [], "trained_recency": []},
                                # every cell without a range: no fade verdict and no "no real difference" from it
                                "163-": {"first": lo2, "last": hi2, "rounds": 2, "trained_times": no_ranges(gain["trained_times"]),
                                         "trained_pooled": no_ranges(gain.get("trained_pooled") or []), "trained_recency": no_ranges(gain.get("trained_recency") or [])}}
    root = site_root(tmp_path, build)
    (root / "data" / "gain_rounds.json").unlink()
    (root / "data" / "gain_rounds.json").write_text(json.dumps(gain), "utf-8")
    first, last = axis_of(core)[0], axis_of(core)[-1]
    with Served(root) as s:
        preset = run(s, root, "byrange_preset", BY_RANGE, src=f"index.html?page=progress{Q}&r=175-#trainedtime", axis=axis_of(core))
        other = run(s, root, "byrange_other", BY_RANGE, src=f"index.html?page=progress{Q}&r=170-180#trainedtime", axis=axis_of(core))
        every = run(s, root, "byrange_all", BY_RANGE, src=f"index.html?page=progress{Q}&r=all#trainedtime", axis=axis_of(core))
        thin = run(s, root, "byrange_thin", BY_RANGE, src=f"index.html?page=progress{Q}&r=163-#trainedtime", axis=axis_of(core))
    names = lambda o: [f["name"] for f in o["figs"] if f["name"] in POOLED_NAMES]  # noqa: E731
    assert "Does training fade?" not in names(preset) and "Does training fade?" in names(other), (names(preset), names(other))
    n = sum(lo <= r <= hi for r in axis_of(core))
    for f in preset["figs"]:
        if f["name"] in POOLED_NAMES:
            assert f["pooled"] == f"Pooled over rounds {lo} to {hi} ({n} rounds), the range shown.", f
    assert not (preset["closed"] or "").endswith("(pooled over every round)"), preset["closed"]
    for f in other["figs"]:
        if f["name"] in POOLED_NAMES:
            assert f["pooled"] and f["pooled"].startswith(f"Pooled over every round (") and f["pooled"].endswith("this figure does not follow the range: pick a preset to see this figure for a range."), f
    assert (other["closed"] or "").endswith("(pooled over every round)"), other["closed"]
    assert all(f["pooled"] is None for f in every["figs"]), every["figs"]
    # cells with no range: the lift alone, no verdict on fading or on a difference
    assert thin["closed"] and thin["closed"].startswith("trained once: ") and " · " not in thin["closed"], thin["closed"]
    chal = next((f for f in thin["figs"] if f["name"] == "Challenger on trained vs untrained"), None)
    assert chal is None or not any(w in (chal["reading"] or "") for w in ("no real difference", "more on trained", "less on trained")), chal
    fade = next((f for f in thin["figs"] if f["name"] == "Does training fade?"), None)
    assert fade is None or not any(w in (fade["reading"] or "") for w in ("no measurable fade", "fades", "grows", "differs by recency")), fade


@pytest.mark.parametrize("spec", ["last10", "175-", "all"])
def test_file_mix_and_training_difficulty_follow_the_range(built_site, spec: str, monkeypatch) -> None:
    name, core, root, s = built_site
    out = run(s, root, f"mix_{spec.replace('-', '_')}", "    await sleep(1500);\n    out.first = look();", src=f"index.html?page=progress{Q}&r={spec}", axis=axis_of(core))
    folds = out["first"]["folds"]
    a, b = resolve(spec, axis_of(core))
    words = f"{'round ' + str(a) if a == b else f'rounds {a} to {b}'}"
    if "filemix" in folds:
        monkeypatch.setattr(FM, "fresh_range", lambda c: (a, b))  # the file-mix test's expectation, over this range
        want = FM.reading(core) if FM.shown_batches(core) else f"no crowned file in {words}"
        assert folds["filemix"] == want, (spec, folds["filemix"], want)
    if "trainbands" in folds:
        cut = dict(core, file_mix=[r for r in core.get("file_mix") or [] if a <= r["round"] <= b])
        m = TB.model(cut)
        want = TB.summary(m) if m["crowns"] else f"no crowned file in {words}"
        assert folds["trainbands"].startswith(want), (spec, folds["trainbands"], want)
