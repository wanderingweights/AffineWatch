"""Questions trained on before (site/js/trainedtime.js) on the Progress page, in a real (headless) browser.

Serves the live ``site/`` over the data of a build (``dist/`` and the fixture ``dist_fixture/``) with ``data/gain_rounds.json``
in four versions: none, the build's own (skipped while the build has none), and two synthetic ones written here from the build's
own rounds, with the pooled tables, whose numbers the test knows: one where the lift does not fade and challengers gain no more
on trained questions, one where both differ and the challenger's pass rate on the questions with a record is not given. ``js/progress.js`` is served as it is when it already mounts the block after the
gain section, else with the three lines that mount it (the hook the orchestrator adds); ``index.html`` gains the block's
stylesheet the same way, and a small probe that clicks another round.

  * with the file missing the block draws nothing and nothing fails;
  * the rows round by round: a pass-rate panel for each of never, once and twice with a record from before (paired) in some
    round shown, a gain panel for each and for the own file (crowned rounds), exactly as the data allows (the fixture: never,
    once and the own file); no pass rate is drawn from the rates over all questions;
  * the pooled figures only when the file has paired rates: "Does training stick?" draws before -> now from trained_times'
    paired rates (never a difference of rates over different questions), three or more only with at least 500 paired
    question-rounds, an open ring before and a filled dot now, no arrowheads; its reference line is the never-trained
    questions' paired rate now; "Does training fade?" draws the three lifts and the never-trained one, and its answer says
    "no measurable fade" exactly when the three 95% ranges overlap, else which differ; "Challenger on trained vs untrained" draws paired.now and
    paired.challenger (no challenger at all when the data lacks it, never challenger_rate) and reads the gains on untrained and
    trained questions with the two-standard-error rule;
  * the about text names the figures, and defines "with a record", only when before and now are shown;
  * one quiet line says how many question-rounds both charts leave out, and how many of them were met for the first time;
  * the rows' dots are plain: no range marks on what happened in a round;
  * every head of the rows reads the round the line above them names, before and after a click on another round;
  * the closed fold-out's line (summary, pure, under node): the once-trained lift and the fade verdict of the figures, by the
    same rules; none while the file loads;
  * the house rule: each figure has its subtitle and a key above its plot; no names or values on the plots; no two text
    boxes inside any chart overlap, at 1440 and 400 px;
  * no text says "noise", "current model", "cancel" or "coin"; 400 px wide: no sideways scroll.

Skipped when the headless shell or a build is missing.
"""

from __future__ import annotations

import json
import math
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from tests.test_gainrounds_dom import summaries
from tests.test_pages_dom import BUILDS, SHELL, Node, Page, Served, built, dump, load_core

ROOT = Path(__file__).resolve().parent.parent
SITE = ROOT / "site"

pytestmark = pytest.mark.skipif(not SHELL.exists(), reason="headless shell not installed")

MINUS = "−"
THIN = 500  # site/js/trainedtime.js THIN
BANNED = re.compile(r"\bnoise\b|current model|cancel|coin", re.I)
STYLE = '<link rel="stylesheet" href="css/trainedtime.css">'
IMPORT = 'import { render as trainedTime } from "./trainedtime.js";'
MOUNT = ('  // questions trained on before: trainedtime.js, from the same file, after the gain section\n'
         '  const trained = el("div", { class: "sec-body", id: "trainedtime-mount" });\n'
         '  page.append(el("section", { class: "sec pg-sec", id: "trainedtime" }, trained));\n')
DRAW = '  drawPart(trained, () => trainedTime(trained, core, ctx));\n'


# ---------------------------------------------------------------------------------------------------------------
# the probe: the heads before and after a click on another round


PROBE = r"""
<script>
(() => {
  const root = document.documentElement;
  const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
  const until = async (fn) => { for (let i = 0; i < 200; i++) { const v = fn(); if (v) return v; await sleep(50); } return null; };
  const snap = () => {
    const sel = document.querySelector("#trainedtime .gr-sel");
    const heads = [...document.querySelectorAll("#trainedtime .bd-row[data-row] > .bd-hd")].map((h) => ({ row: h.parentElement.getAttribute("data-row"), round: h.dataset.round || "", uid: h.dataset.uid || "", text: h.textContent }));
    return { round: sel ? sel.dataset.round : "", uid: sel ? sel.dataset.uid : "", heads };
  };
  (async () => {
    await until(() => document.querySelector("#main .sec, #main .sec-error"));
    // a page of fold-outs: open the closed one that holds the block (by its mount, or by its name), as a reader would
    const foldMount = document.getElementById("trainedtime-mount");
    const fold = (foldMount && foldMount.closest("details:not([open])")) || [...document.querySelectorAll("details.rv-fo:not([open])")].find((d) => /Does training stick\?/.test((d.querySelector(":scope > summary") || {}).textContent || ""));
    if (fold) fold.open = true;
    await sleep(2500); // the file arrives, the web font loads and the rows draw again
    try {
      if ("__SCENARIO__" === "select" && document.querySelector("#trainedtime .gr-sel")) {
        const first = snap();
        root.setAttribute("data-sel-before", JSON.stringify(first));
        const ticks = [...document.querySelectorAll("#trainedtime .bd-lane text.bd-tick[data-round]")].map((t) => t.dataset.round).filter((r) => r !== first.round).reverse();
        for (const r of ticks) {
          const t = document.querySelector(`#trainedtime .bd-lane text.bd-tick[data-round="${r}"]`);
          const hit = document.querySelector("#trainedtime .bd-row[data-row] rect.bd-hit");
          if (!t || !hit) break;
          const b = t.getBoundingClientRect();
          const hb = hit.getBoundingClientRect();
          hit.dispatchEvent(new MouseEvent("click", { bubbles: true, clientX: b.left + b.width / 2, clientY: hb.top + hb.height / 2 }));
          await sleep(400);
          if (snap().round !== first.round) break;
        }
        root.setAttribute("data-sel-after", JSON.stringify(snap()));
      }
    } catch (e) { root.setAttribute("data-probe-error", String((e && e.stack) || e)); }
    const mount = document.getElementById("trainedtime-mount");
    const sec = document.getElementById("trainedtime");
    root.setAttribute("data-mount-kids", String(mount ? mount.children.length : -1));
    root.setAttribute("data-sec-display", sec ? getComputedStyle(sec).display : "absent");
    root.setAttribute("data-scrollw", String(root.scrollWidth));
    root.setAttribute("data-innerw", String(window.innerWidth));
    // the text inside each chart: no two boxes may overlap (the house rule keeps names and values off the plot)
    const overlaps = [];
    for (const svg of document.querySelectorAll("#trainedtime .tt-svg, #trainedtime .bd-row[data-row] .bd-cell svg")) {
      const where = svg.closest("figure")?.querySelector(".ui-fig-name")?.textContent || svg.closest(".bd-row")?.getAttribute("data-row") || "?";
      const texts = [...svg.querySelectorAll("text")].filter((t) => t.getBoundingClientRect().width > 0).map((t) => { const b = t.getBoundingClientRect(); return { t: t.textContent, x0: b.left, x1: b.right, y0: b.top, y1: b.bottom }; });
      for (let i = 0; i < texts.length; i++) for (let j = i + 1; j < texts.length; j++) {
        const a = texts[i], b = texts[j];
        if (a.x0 < b.x1 - 0.5 && b.x0 < a.x1 - 0.5 && a.y0 < b.y1 - 0.5 && b.y0 < a.y1 - 0.5) overlaps.push(`${where}: ${a.t} / ${b.t}`);
      }
    }
    root.setAttribute("data-overlaps", JSON.stringify(overlaps));
    root.setAttribute("data-probe", "done");
  })();
})();
</script>
"""


# ---------------------------------------------------------------------------------------------------------------
# the site to serve


def hooked_progress(src: str) -> str:
    """progress.js mounting the block after the gain section: as it is when it already does, else with the three lines added"""
    if "trainedtime" in src:
        return src
    a = 'import { render as gainRounds } from "./gainrounds.js";\n'
    b = '  page.append(el("section", { class: "sec pg-sec", id: "gainrounds" }, gain));\n'
    c = '  drawPart(gain, () => gainRounds(gain, core, ctx));\n'
    if a not in src or b not in src or c not in src:
        pytest.skip("progress.js has changed shape: the block cannot be mounted for the test")
    return src.replace(a, a + IMPORT + "\n").replace(b, b + "\n" + MOUNT).replace(c, c + DRAW)


def composed(tmp: Path, name: str, variant: str, gain: dict | Path | None) -> Path:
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
    (js / "progress.js").write_text(hooked_progress((SITE / "js" / "progress.js").read_text("utf-8")), "utf-8")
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
    if "css/trainedtime.css" not in html:
        html = html.replace('<link rel="stylesheet" href="css/gainrounds.css">', f'<link rel="stylesheet" href="css/gainrounds.css">\n{STYLE}')
    for scenario in ("base", "select"):
        (root / f"t_{scenario}.html").write_text(html.replace("</body>", PROBE.replace("__SCENARIO__", scenario) + "</body>"), "utf-8")
    return root


# ---------------------------------------------------------------------------------------------------------------
# synthetic files whose numbers the test knows


def rate(v: float, half: float = 0.01) -> dict:
    return {"value": v, "lo": v - half, "hi": v + half, "n": 100}


def bucket(times: int, n: int, before: float, now: float, chal: float, gain: float, gain_se: float, lift_se: float,
           paired_n: int | None = None, challenger: bool = True) -> dict:
    """a bucket whose rates over all its questions (defender_rate, challenger_rate) differ from the paired ones, so a chart
    that drew them would be caught"""
    pn = n if paired_n is None else paired_n
    paired = {"n": pn, "before": before, "now": now}
    if challenger:
        paired["challenger"] = chal
    return {"times": times, "n": n, "defender": [int(now * 2 * n), 2 * n], "defender_rate": rate(now + 0.004),
            "challenger": [int(chal * n), n], "challenger_rate": rate(chal + 0.004), "gain": gain, "gain_se": gain_se,
            "before": [int(before * 6 * n), 6 * n], "before_rate": rate(before + 0.003), "lift": now - before, "lift_se": lift_se,
            "paired": paired}


def synthetic(core: dict, differ: bool) -> dict:
    """differ False: the lift holds (+4, +4, +4 points, ranges overlapping) and challengers gain the same on trained and
    untrained questions; True: the lift fades (+6 then +1, ranges apart), challengers gain far more on trained ones, and the
    pooled buckets do not give the challenger's pass rate on the questions with a record"""
    rounds = sorted(r["round"] for r in core["rounds"])[-14:]
    out = []
    for i, r in enumerate(rounds):
        winner = i % 3 == 2
        b0 = bucket(0, 1400, 0.53 + 0.001 * i, 0.535 + 0.001 * i, 0.545, 0.010, 0.009, 0.002, paired_n=1200)
        b1 = bucket(1, 450, 0.54, 0.58 + 0.002 * (i % 3), 0.60, 0.02, 0.03, 0.01, paired_n=420)
        b2 = bucket(2, 70, 0.52, 0.57, 0.58, 0.01, 0.06, 0.03, paired_n=60)
        b3 = bucket(3, 8, 0.50, 0.55, 0.50, -0.05, 0.15, 0.1, paired_n=5)
        anyb = dict(bucket(-3, 528, 0.535, 0.578, 0.595, 0.018, 0.028, 0.01, paired_n=485), times=-3)
        filed = dict(bucket(-1, 15, 0.50, 0.55, 0.60, 0.05, 0.12, 0.05), times=-1) if winner else None
        out.append({"round": r, "uid": 500 + i, "role": "winner" if winner else "best", "n": 2000, "gain": 0.01, "se": 0.011, "bar": 1.5,
                    "counts": {"gained": 150, "lost": 140, "split": 700, "split_pass": 360, "split_fail": 340, "both_pass": 700, "both_fail": 310},
                    "points": {"gained": 0.075, "lost": -0.07, "split_pass": 0.09, "split_fail": -0.085, "both_pass": 0.0, "both_fail": 0.0},
                    "identical": {}, "groups": {}, "by_source": {}, "by_topic": {}, "easy": None,
                    "entries": [{"uid": 500 + i, "gain": 0.01, "won": winner}],
                    "trained": [b0, b1, b2, b3], "trained_any": anyb, "trained_file": filed,
                    "trained_grid": [dict(b0, recency="never")]})
    lifts = (0.06, 0.04, 0.01) if differ else (0.04, 0.041, 0.039)
    recency = [dict(bucket(-2, 18000, 0.538, 0.536, 0.55, 0.012, 0.004, 0.0017, paired_n=15500), recency="never")]
    for rid, lift, n in zip(("recent", "mid", "old"), lifts, (3600, 8400, 8300)):
        recency.append(dict(bucket(-2, n, 0.53, 0.53 + lift, 0.56, 0.02, 0.01, 0.004, paired_n=n - 400), recency=rid))
    ch = not differ
    times = [
        dict(bucket(0, 80000, 0.538, 0.536, 0.548, 0.012, 0.004, 0.0017, paired_n=68000, challenger=ch), first_met=9000),
        bucket(1, 17500, 0.548, 0.588, 0.606 if differ else 0.603, 0.06 if differ else 0.015, 0.006, 0.0064, paired_n=15600, challenger=ch),
        bucket(2, 2700, 0.519, 0.570, 0.585, 0.017, 0.010, 0.019, paired_n=2000, challenger=ch),
        bucket(3, 280, 0.485, 0.532, 0.52, -0.017, 0.03, 0.065, paired_n=156, challenger=ch),
        bucket(-3, 20500, 0.544, 0.586, 0.600, 0.06 if differ else 0.015, 0.0055, 0.006, paired_n=17800, challenger=ch),
    ]
    pooled = [dict(bucket(t, 1000 + 100 * t, 0.5, 0.54, 0.55, 0.01, 0.01, 0.01), recency=rc)
              for t, rc in ((0, "never"), (1, "recent"), (1, "mid"), (1, "old"), (2, "old"), (3, "recent"))]
    pooled.append(dict(bucket(3, 2, 0.3, 0.5, 1.0, 0.5, 0.5, 0.0), recency="file"))  # a thin cell
    return {"generated_at": 1, "topics": None, "rounds": out, "trained_times": times, "trained_recency": recency, "trained_pooled": pooled}


# ---------------------------------------------------------------------------------------------------------------
# the pages of a build, dumped once


class Site:
    def __init__(self, name: str, core: dict, gain: dict | None, syn: dict, syn2: dict, pages: dict[str, Page]) -> None:
        self.name, self.core, self.gain, self.syn, self.syn2, self.pages = name, core, gain, syn, syn2, pages
        self.rounds = {r["round"] for r in core["rounds"]}


def url(s: Served, root: Path, scenario: str, query: str) -> str:
    return f"http://127.0.0.1:{s.server.server_address[1]}/{root.name}/t_{scenario}.html{query}"


@pytest.fixture(scope="module", params=BUILDS)
def site(request, tmp_path_factory) -> Site:
    name = request.param
    built(name)
    core = load_core(ROOT / name)
    real_file = ROOT / name / "data" / "gain_rounds.json"
    gain = json.loads(real_file.read_text("utf-8")) if real_file.exists() else None
    syn, syn2 = synthetic(core, False), synthetic(core, True)
    tmp = tmp_path_factory.mktemp("trained")
    roots = {"missing": composed(tmp, name, "missing", None), "syn": composed(tmp, name, "syn", syn), "syn2": composed(tmp, name, "syn2", syn2)}
    if gain is not None:
        roots["real"] = composed(tmp, name, "real", real_file)
    page = "?page=progress&nopoll=1"
    with Served(tmp) as s:
        jobs = {
            "missing": (url(s, roots["missing"], "base", page), 1440, 2400),
            "syn": (url(s, roots["syn"], "base", page), 1440, 3000),
            "syn2": (url(s, roots["syn2"], "base", page), 1440, 3000),
            "syn400": (url(s, roots["syn"], "base", page), 400, 3000),
            "syn-select": (url(s, roots["syn"], "select", page), 1440, 3000),
        }
        if gain is not None:
            jobs.update({
                "real": (url(s, roots["real"], "base", page), 1440, 3000),
                "real400": (url(s, roots["real"], "base", page), 400, 3000),
                "real-select": (url(s, roots["real"], "select", page), 1440, 3000),
            })
        with ThreadPoolExecutor(max_workers=5) as ex:
            dumped = dict(zip(jobs, ex.map(lambda j: dump(j[0], j[1], j[2], 16000), jobs.values())))
    return Site(name, core, gain, syn, syn2, dumped)


# ---------------------------------------------------------------------------------------------------------------
# reading the dumped pages


def cls(n: Node, name: str) -> bool:
    return name in n.classes


def html_attrs(page: Page) -> dict[str, str]:
    h = page.root.first(lambda n: n.tag == "html")
    return h.attrs if h is not None else {}


def block(page: Page) -> Node | None:
    return page.root.first(lambda n: n.attrs.get("id") == "trainedtime")


def rows(page: Page) -> set[str]:
    b = block(page)
    return {n.attrs["data-row"] for n in b.find(lambda n: "data-row" in n.attrs)} if b is not None else set()


def figure_named(page: Page, name: str) -> Node | None:
    b = block(page)
    if b is None:
        return None
    for f in b.find(lambda n: n.tag == "figure"):
        head = f.first(lambda n: cls(n, "ui-fig-name"))
        if head is not None and head.text() == name:
            return f
    return None


def reading_of(fig: Node) -> str:
    r = fig.first(lambda n: cls(n, "ui-fig-reading"))
    return " ".join(r.text().split()) if r is not None else ""


def signed(v: float, d: int = 1) -> str:
    t = f"{abs(v):.{d}f}"
    return f"{'' if float(t) == 0 else '+' if v > 0 else MINUS}{t}"


def pct(v: float) -> str:
    return f"{v * 100:.1f}%"


def window(gain: dict, core: dict, size: int = 30) -> list[dict]:
    axis = sorted({r["round"] for r in core["rounds"]} | {r["round"] for r in gain["rounds"]})[-size:]
    return [r for r in gain["rounds"] if axis[0] <= r["round"] <= axis[-1]]


def want_rows(gain: dict, core: dict) -> set[str]:
    """the rows round by round the data allows: a pass-rate and a gain panel per bucket 0 to 2 with data in the window, and the
    own file's gain panel when a crowned round has one"""
    shown = window(gain, core)
    out = set()
    for t in (0, 1, 2):
        bs = [b for r in shown for b in (r.get("trained") or []) if b and b.get("times") == t and (b.get("n") or 0) > 0]
        if any((b.get("paired") or {}).get("n", 0) > 0 for b in bs):
            out.add(f"rate-{t}")
        if any(isinstance(b.get("gain"), (int, float)) for b in bs):
            out.add(f"tgain-t{t}")
    if any(r.get("role") == "winner" and (r.get("trained_file") or {}).get("n", 0) > 0 and isinstance((r.get("trained_file") or {}).get("gain"), (int, float)) for r in shown):
        out.add("tgain-t-1")
    return out


def has_pairs(gain: dict) -> bool:
    return any(c.get("times") == 1 and (c.get("paired") or {}).get("n", 0) > 0 for c in gain.get("trained_times") or [])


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


def test_with_the_file_missing_nothing_is_drawn(site: Site) -> None:
    a = html_attrs(site.pages["missing"])
    # the page may leave the block's fold out altogether (no mount), or keep an empty one that takes no room
    assert a.get("data-mount-kids") in ("0", "-1"), "the block drew something with no file"
    assert a.get("data-sec-display") in ("none", "absent") or a.get("data-mount-kids") == "-1", "the empty block takes room on the page"


@pytest.mark.parametrize("key", ["syn", "real"])
def test_the_rows_round_by_round_are_those_the_data_allows(site: Site, key: str) -> None:
    if key not in site.pages:
        pytest.skip(f"{site.name} has no gain_rounds.json yet")
    gain = site.syn if key == "syn" else site.gain
    assert rows(site.pages[key]) == want_rows(gain, site.core)
    if site.name == "dist_fixture" and key == "real":
        assert rows(site.pages[key]) <= {"rate-0", "rate-1", "tgain-t0", "tgain-t1", "tgain-t-1"}


def about_of(page: Page) -> tuple[str, str]:
    d = block(page).first(lambda n: n.tag == "details" and cls(n, "gr-howto"))
    summary = d.first(lambda n: n.tag == "summary")
    return summary.text(), d.text()


def test_the_pooled_figures_need_paired_rates(site: Site) -> None:
    for key, gain in (("syn", site.syn), ("real", site.gain)):
        if key not in site.pages:
            continue
        stick = figure_named(site.pages[key], "Does training stick?")
        assert (stick is not None) == has_pairs(gain), f"{key}: figure 1 drawn {stick is not None}, paired rates {has_pairs(gain)}"
        summary, text = about_of(site.pages[key])
        assert summary == ("About these figures" if has_pairs(gain) else "About these rows")
        rated = any(r.startswith("rate-") for r in rows(site.pages[key]))
        assert ("With a record:" in text) == (has_pairs(gain) or rated), f"{key}: {text[:200]!r}"


def test_does_training_stick_draws_the_paired_rates(site: Site) -> None:
    fig = figure_named(site.pages["syn"], "Does training stick?")
    assert fig is not None
    T = {c["times"]: c for c in site.syn["trained_times"]}
    marks = {int(n.attrs["data-times"]): n for n in fig.find(lambda n: n.tag == "g" and "data-before" in n.attrs)}
    assert set(marks) == {1, 2}, f"times drawn {sorted(marks)}: three or more has {T[3]['paired']['n']} paired question-rounds, under {THIN}"
    for t, g in marks.items():
        assert float(g.attrs["data-before"]) == pytest.approx(T[t]["paired"]["before"]) and float(g.attrs["data-now"]) == pytest.approx(T[t]["paired"]["now"])
    want = " · ".join(
        f"{'Trained ' if i == 0 else ''}{name}: {pct(T[t]['paired']['before'])} → {pct(T[t]['paired']['now'])} ({signed(T[t]['lift'] * 100)} points)"
        for i, (t, name) in enumerate(((1, "once"), (2, "twice"))))
    assert reading_of(fig) == want
    # the reference line: the never-trained questions with a record, now; named in the key, its value in the line under
    ref = fig.first(lambda n: n.tag == "line" and "tt-ref" in n.classes)
    assert ref is not None and float(ref.attrs["data-v"]) == pytest.approx(T[0]["paired"]["now"])
    assert f"never trained, with a record: {pct(T[0]['paired']['now'])} now" in fig.text()
    # the direction is the marks': an open ring before, a filled dot now, no arrowhead
    for g in marks.values():
        assert not g.find(lambda n: n.tag == "path"), "an arrowhead on a dumbbell"


@pytest.mark.parametrize("key, fades", [("syn", False), ("syn2", True)])
def test_the_fade_verdict_follows_the_ranges(site: Site, key: str, fades: bool) -> None:
    gain = site.syn if key == "syn" else site.syn2
    fig = figure_named(site.pages[key], "Does training fade?")
    assert fig is not None
    by = {c["recency"]: c for c in gain["trained_recency"]}
    ks = ("recent", "mid", "old")
    ls = [(by[k]["lift"], by[k]["lift_se"]) for k in ks]
    ranges = [(v - 1.96 * se, v + 1.96 * se) for v, se in ls]
    overlap = all(a[0] <= b[1] and b[0] <= a[1] for i, a in enumerate(ranges) for b in ranges[i + 1:])
    assert overlap is not fades
    text = reading_of(fig)
    if overlap:
        n = [by[k]["paired"]["n"] for k in ks]
        lift = sum(v * 100 * w for (v, _), w in zip(ls, n)) / sum(n)
        r = str(round(abs(lift))) if abs(lift) >= 2 else f"{abs(lift):.1f}"
        assert text == f"Trained questions stay about {'+' if lift >= 0 else ''}{r} points {'up' if lift >= 0 else 'down'}, with no measurable fade after 21 or more rounds", text
    else:
        assert text == f"The lift fades: {signed(ls[0][0] * 100)} points after 1 to 5 rounds, {signed(ls[2][0] * 100)} after 21 or more rounds", text
    drawn = {n.attrs["data-recency"]: float(n.attrs["data-v"]) for n in fig.find(lambda n: n.tag == "g" and "data-recency" in n.attrs)}
    assert set(drawn) == {"recent", "mid", "old", "never"}
    for k, v in drawn.items():
        assert v == pytest.approx(by[k]["lift"] * 100), k
    assert fig.first(lambda n: n.tag == "line" and "tt-ref" in n.classes) is not None, "no zero line for the questions never trained on"


@pytest.mark.parametrize("key", ["syn", "syn2"])
def test_challenger_on_trained_vs_untrained(site: Site, key: str) -> None:
    gain = site.syn if key == "syn" else site.syn2
    fig = figure_named(site.pages[key], "Challenger on trained vs untrained")
    assert fig is not None
    T = {c["times"]: c for c in gain["trained_times"]}
    u, t = T[0], T[-3]
    d = t["gain"] - u["gain"]
    se = math.sqrt(u["gain_se"] ** 2 + t["gain_se"] ** 2)
    verdict = "no real difference" if abs(d) <= 2 * se else "more on trained questions" if d > 0 else "less on trained questions"
    assert reading_of(fig) == f"Challengers: untrained {signed(u['gain'] * 100)} · trained {signed(t['gain'] * 100)} points; {verdict}"
    assert verdict == ("more on trained questions" if key == "syn2" else "no real difference")
    # both models on the questions with a record: paired.now and paired.challenger, never the rates over all questions
    pts = {(n.attrs["data-series"], int(n.attrs["data-times"])): float(n.attrs["data-v"]) for n in fig.find(lambda n: n.tag == "g" and "data-series" in n.attrs)}
    for times in (0, 1, 2, 3):
        assert pts[("d", times)] == pytest.approx(T[times]["paired"]["now"])
        if "challenger" in T[times]["paired"]:
            assert pts[("c", times)] == pytest.approx(T[times]["paired"]["challenger"])
    with_c = any("challenger" in T[t]["paired"] for t in (0, 1, 2, 3))
    assert any(k[0] == "c" for k in pts) is with_c, "the challenger's dots drawn without its rate on the questions with a record"
    assert ("and the challenger" in fig.text()) is with_c


def test_the_left_out_question_rounds_are_said_once(site: Site) -> None:
    b = block(site.pages["syn"])
    notes = b.find(lambda n: cls(n, "tt-leftout"))
    assert len(notes) == 1
    T = {c["times"]: c for c in site.syn["trained_times"]}
    out = sum(T[t]["n"] - T[t]["paired"]["n"] for t in (0, 1, 2, 3))
    assert f"{out:,} others are left out, {T[0]['first_met']:,} of them questions the defending model met for the first time" in notes[0].text()


def test_no_error_bars_on_what_happened_in_a_round(site: Site) -> None:
    b = block(site.pages["syn"])
    panels = b.find(lambda n: n.attrs.get("data-row", "").startswith("tgain-"))
    assert panels
    for row in panels:
        layer = row.first(lambda n: n.tag == "g" and cls(n, "l-line"))
        assert layer is not None and not [k for k in layer.kids if isinstance(k, Node)], f"{row.attrs['data-row']}: range marks drawn"


def check_one_round(state: dict, where: str) -> list[str]:
    errs = []
    r, uid = state.get("round"), state.get("uid")
    if not r:
        return [f"{where}: the line above the rows names no round"]
    for h in state.get("heads", []):
        if h["round"] != r or h["uid"] != uid:
            errs.append(f"{where}: {h['row']} reads round {h['round']} uid {h['uid']}, the line round {r} uid {uid}")
        named = set(re.findall(r"round (\d+)", h["text"], re.I))
        if named != {r}:
            errs.append(f"{where}: {h['row']} names rounds {sorted(named)} in {h['text'][:160]!r}")
    return errs


@pytest.mark.parametrize("key", ["syn-select", "real-select"])
def test_every_head_reads_the_round_the_line_names(site: Site, key: str) -> None:
    if key not in site.pages:
        pytest.skip(f"{site.name} has no gain_rounds.json yet")
    a = html_attrs(site.pages[key])
    before = json.loads(a.get("data-sel-before") or "{}")
    after = json.loads(a.get("data-sel-after") or "{}")
    assert before.get("heads"), "no head was read"
    assert after.get("round") and after["round"] != before["round"], "the click selected no other round"
    errs = check_one_round(before, "before") + check_one_round(after, "after")
    assert not errs, "\n".join(errs[:20])


def test_no_banned_words(site: Site) -> None:
    errs = []
    for key, page in site.pages.items():
        b = block(page)
        if b is None:
            continue
        errs += [f"{key}: {m.group(0)!r}" for m in BANNED.finditer(b.text())]
    assert not errs, "\n".join(errs)


def test_no_sideways_scroll_at_400_px(site: Site) -> None:
    for key in ("syn400", "real400"):
        if key not in site.pages:
            continue
        a = html_attrs(site.pages[key])
        assert int(a["data-innerw"]) == 400
        assert int(a["data-scrollw"]) <= 400, f"{key}: the page is {a['data-scrollw']} px wide at 400 px"


RECENCY = (("recent", "after 1 to 5 rounds"), ("mid", "after 6 to 20"), ("old", "after 21 or more"))


def want_summary(gain: dict) -> str | None:
    """the closed line from the rules: "trained once: <lift> points", then "no measurable fade" when the three 95% ranges
    overlap, else "fades" / "grows" / "differs by recency" with the widest pair apart"""
    T = {c["times"]: c for c in gain.get("trained_times") or []}
    once = T.get(1)
    if not once or (once.get("paired") or {}).get("n", 0) < THIN or not isinstance(once.get("lift"), (int, float)):
        return None
    head = f"trained once: {signed(once['lift'] * 100)} points"
    by = {c["recency"]: c for c in gain.get("trained_recency") or []}
    ls = [(words, by[k]["lift"] * 100, by[k].get("lift_se")) for k, words in RECENCY
          if k in by and (by[k].get("paired") or {}).get("n", 0) > 0 and isinstance(by[k].get("lift"), (int, float))]
    if len(ls) < 2 or any(not isinstance(se, (int, float)) for _, _, se in ls):
        return head
    rng = [(v - 1.96 * se * 100, v + 1.96 * se * 100) for _, v, se in ls]
    apart = [(i, j) for i in range(len(ls)) for j in range(i + 1, len(ls)) if not (rng[i][0] <= rng[j][1] and rng[j][0] <= rng[i][1])]
    if not apart:
        return f"{head} · no measurable fade"
    down = all(ls[j][1] < ls[i][1] for i, j in apart)
    up = all(ls[j][1] > ls[i][1] for i, j in apart)
    i, j = max(apart, key=lambda p: abs(ls[p[1]][1] - ls[p[0]][1]))
    word = "fades" if down else "grows" if up else "differs by recency"
    return f"{head} · {word}: {signed(ls[i][1])} {ls[i][0]}, {signed(ls[j][1])} {ls[j][0]}"


def test_the_closed_fold_line_is_the_figures_reading(site: Site, tmp_path: Path) -> None:
    files = {"syn": tmp_path / "syn.json", "syn2": tmp_path / "syn2.json"}
    files["syn"].write_text(json.dumps(site.syn), "utf-8")
    files["syn2"].write_text(json.dumps(site.syn2), "utf-8")
    if site.gain is not None:
        files["real"] = ROOT / site.name / "data" / "gain_rounds.json"
    got = summaries("trainedtime.js", files)
    assert got["none"] is None, "a line while the file loads"
    gains = {"syn": site.syn, "syn2": site.syn2, "real": site.gain}
    for key in files:
        assert got[key] == want_summary(gains[key]), key
    assert got["syn"].endswith("no measurable fade") and " fades: +6.0 after 1 to 5 rounds, +1.0 after 21 or more" in got["syn2"]
    # the same numbers as the figures' readings on the page
    for key in ("syn", "syn2"):
        lift = got[key].split(" · ")[0].removeprefix("trained once: ")
        assert f"({lift})" in reading_of(figure_named(site.pages[key], "Does training stick?"))
        verdict = got[key].split(" · ")[1].split(":")[0]
        answer = reading_of(figure_named(site.pages[key], "Does training fade?"))
        assert (f"The lift {verdict}:" in answer) if verdict != "no measurable fade" else ("no measurable fade" in answer), (verdict, answer)


# ---------------------------------------------------------------------------------------------------------------
# the house rule


FIGS = {
    "Does training stick?": ("Test questions, grouped by how many times earlier winners had trained on them", ["before the first training", "now", "never trained, now"]),
    "Does training fade?": ("Test questions, grouped by how long ago an earlier winner last trained on them", ["lift, points", "95% range", "never trained: zero line and own lift"]),
    "Challenger on trained vs untrained": ("Test questions, grouped by how many times earlier winners had trained on them", ["challenger", "defending model"]),
}


def test_each_figure_has_its_subtitle_and_a_key_above_its_plot(site: Site) -> None:
    for name, (sub, key) in FIGS.items():
        fig = figure_named(site.pages["syn"], name)
        assert fig is not None, name
        s = fig.first(lambda n: "tt-sub" in n.classes)
        assert s is not None and s.text() == sub, (name, s.text() if s else None)
        plot = fig.first(lambda n: "ui-fig-plot" in n.classes)
        k = plot.first(lambda n: "gr-keyabove" in n.classes) if plot else None
        assert k is not None, f"{name}: no key above the plot"
        assert [i.text().strip() for i in k.find(lambda n: "ui-key" in n.classes)] == key, name
        # on the plot only the axes: tick labels and the counts under them
        for t in fig.find(lambda n: n.tag == "text"):
            assert t.attrs.get("class", "") in ("svgtxt", "svgtxt tt-tick", "svgtxt tt-n"), (name, t.text())
            assert not re.search(r"[a-z]", t.text()) or "tt-tick" in t.classes or "tt-n" in t.classes, (name, t.text())


def test_the_rows_have_a_key_and_no_names_at_their_ends(site: Site) -> None:
    b = block(site.pages["syn"])
    for row in b.find(lambda n: n.attrs.get("data-row", "").startswith("rate-")):
        k = row.first(lambda n: "gr-keyabove" in n.classes)
        assert k is not None and [i.text().strip() for i in k.find(lambda n: "ui-key" in n.classes)] in (["now", "earlier"], ["now", "before"]), row.attrs["data-row"]
    assert not b.find(lambda n: n.tag == "text" and "plot-end" in n.classes), "names at the ends of the rows"


@pytest.mark.parametrize("key", ["syn", "syn400", "real", "real400"])
def test_no_text_overlaps_inside_a_chart(site: Site, key: str) -> None:
    if key not in site.pages:
        pytest.skip(f"{site.name} has no gain_rounds.json yet")
    overlaps = json.loads(html_attrs(site.pages[key]).get("data-overlaps") or "[]")
    assert not overlaps, overlaps[:10]

