"""Where the gain came from, round by round (site/js/gainrounds.js) on the Progress page, in a real (headless) browser.

Serves the live ``site/`` over the data of a build (``dist/`` and the fixture ``dist_fixture/``), with three versions of
``data/gain_rounds.json``: none, the build's own (skipped while the build has none), and a synthetic one written here from the
build's own rounds, whose numbers the test knows (to the pipeline's contract: the groups the answers define have counts and
no net). The section is part of the Progress page (``js/progress.js`` mounts it after the first pair of figures), so the
site is served as it is, reached through ``?page=progress``; ``index.html`` gains only a small probe (one copy per scenario)
that does what a reader does once the page has drawn: switches to percent and loads the page again, opens the table view
and every tab of it.

  * with the file missing the section draws nothing (its mount is empty and the section takes no room) and nothing fails;
  * with a file: one row per part (gain against an identical model, questions by class, a panel per honest group with data,
    per source, per topic when there are topics, the model disagreeing with the key when the file has it, the groups defined
    by the answers, the easy check, every entry's gain);
  * the synthetic file: the two bars of the latest crown carry points minus the identical model's points, as computed here,
    and its reading says them; rounds without a yardstick draw no bar;
  * the percent switch turns the counts of "Questions by class" into shares of the scored questions, is stored under
    localStorage "aw-gain-unit" and holds when the page is loaded again;
  * topics: the four main topics and one "Other topics" panel whose points are the sum of the others' (site/js/topics.js);
    "All topics" draws every topic, is stored under localStorage "aw-topics-all" and holds when the page is loaded again;
  * every link of the section has the router's form (?page=round&round=<a round of the build>, an entry as #rv?vs=<uid>);
  * no text of the section, its readout or its table view says "cancel" or "coin";
  * 400 px wide: no sideways scroll.

Skipped when the headless shell or a build is missing.
"""

from __future__ import annotations

import json
import math
import re
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import parse_qs

import pytest

from tests.test_pages_dom import BUILDS, SHELL, Node, Page, Served, built, dump, load_core

ROOT = Path(__file__).resolve().parent.parent
SITE = ROOT / "site"

pytestmark = pytest.mark.skipif(not SHELL.exists(), reason="headless shell not installed")

MINUS = "−"
BANNED = re.compile(r"cancel|coin", re.I)
MAIN_TOPICS = {"combinatorics", "geometry", "algebra", "number_theory"}  # site/js/topics.js MAIN_TOPICS
STYLE = '<link rel="stylesheet" href="css/gainrounds.css">'


# ---------------------------------------------------------------------------------------------------------------
# the probe: what a reader does, written into the page


PROBE = r"""
<script>
(() => {
  const SCENARIO = "__SCENARIO__";
  const root = document.documentElement;
  const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
  const until = async (fn) => { for (let i = 0; i < 200; i++) { const v = fn(); if (v) return v; await sleep(50); } return null; };
  const box = () => { let b = document.getElementById("probe-log"); if (!b) { b = document.createElement("div"); b.id = "probe-log"; document.body.append(b); } return b; };
  const log = (cls, attrs, text) => { const d = document.createElement("div"); d.className = cls; for (const [k, v] of Object.entries(attrs)) d.setAttribute(k, v); d.textContent = text; box().append(d); };
  const classesReading = () => document.querySelector('#gainrounds [data-row="classes"] .bd-val')?.textContent || "";
  const stored = () => { try { return localStorage.getItem("aw-gain-unit") || ""; } catch { return "blocked"; } };

  const SCENARIOS = {
    base: async () => {},
    // percent, then the same page again: the unit holds
    unit: async () => {
      if (sessionStorage.getItem("gr-phase") === "2") {
        // the page loaded again: what the first load saw comes back through sessionStorage
        for (const k of ["before", "after", "stored-now"]) root.setAttribute(`data-${k}`, sessionStorage.getItem(`gr-${k}`) || "");
        root.setAttribute("data-reloaded", classesReading());
        root.setAttribute("data-stored", stored());
        return;
      }
      sessionStorage.setItem("gr-before", classesReading());
      const b = document.querySelector('#gainrounds .ui-block-aside button[data-value="percent"]');
      if (!b) throw new Error("no percent switch");
      b.click();
      await sleep(400);
      sessionStorage.setItem("gr-after", classesReading());
      sessionStorage.setItem("gr-stored-now", stored());
      sessionStorage.setItem("gr-phase", "2");
      location.reload();
      await sleep(100000); // the page goes; the reloaded one finishes the probe
    },
    // the round every head reads, before and after a click on another round
    select: async () => {
      const snap = () => {
        const sel = document.querySelector("#gainrounds .gr-sel");
        const heads = [...document.querySelectorAll("#gainrounds .bd-row[data-row] > .bd-hd")].map((h) => ({ row: h.parentElement.getAttribute("data-row"), round: h.dataset.round || "", uid: h.dataset.uid || "", text: h.textContent }));
        return { round: sel ? sel.dataset.round : "", uid: sel ? sel.dataset.uid : "", heads };
      };
      const first = snap();
      root.setAttribute("data-sel-before", JSON.stringify(first));
      // a click on another round of the first row, at its number in the lane; rounds without a result keep the selection
      const ticks = [...document.querySelectorAll("#gainrounds .bd-lane text.bd-tick[data-round]")].map((t) => t.dataset.round).filter((r) => r !== first.round).reverse();
      for (const r of ticks) {
        const t = document.querySelector(`#gainrounds .bd-lane text.bd-tick[data-round="${r}"]`);
        const hit = document.querySelector('#gainrounds .bd-row[data-row="gain"] rect.bd-hit');
        if (!t || !hit) break;
        const b = t.getBoundingClientRect();
        const hb = hit.getBoundingClientRect();
        hit.dispatchEvent(new MouseEvent("click", { bubbles: true, clientX: b.left + b.width / 2, clientY: hb.top + hb.height / 2 }));
        await sleep(400);
        if (snap().round !== first.round) break;
      }
      root.setAttribute("data-sel-after", JSON.stringify(snap()));
    },
    // "All topics", then the same page again: the choice holds
    topics: async () => {
      const panels = () => [...document.querySelectorAll('#gainrounds [data-row^="topic-"]')].map((n) => n.getAttribute("data-row")).join("|");
      const kept = () => { try { return localStorage.getItem("aw-topics-all") || ""; } catch { return "blocked"; } };
      if (sessionStorage.getItem("gt-phase") === "2") {
        for (const k of ["before", "after", "stored-now"]) root.setAttribute(`data-t-${k}`, sessionStorage.getItem(`gt-${k}`) || "");
        root.setAttribute("data-t-reloaded", panels());
        root.setAttribute("data-t-stored", kept());
        return;
      }
      sessionStorage.setItem("gt-before", panels());
      const b = [...document.querySelectorAll('#gainrounds .bd-group[data-group="topic"] .ui-seg button')].find((x) => x.dataset.value === "all");
      if (!b) throw new Error("no topic switch");
      b.click();
      await sleep(400);
      sessionStorage.setItem("gt-after", panels());
      sessionStorage.setItem("gt-stored-now", kept());
      sessionStorage.setItem("gt-phase", "2");
      location.reload();
      await sleep(100000);
    },
    // the table view: every tab, every panel of a family; its text is logged
    table: async () => {
      const d = document.querySelector("#gainrounds details.gr-tv");
      if (!d) throw new Error("no table view");
      d.open = true;
      d.dispatchEvent(new Event("toggle"));
      await sleep(200);
      const tabs = [...d.querySelectorAll(".gr-tv-body > .gr-tv-tabs .ui-seg button")];
      root.setAttribute("data-tabs", tabs.map((t) => t.textContent).join("|"));
      for (const t of tabs) {
        t.click();
        await sleep(60);
        const subs = [...d.querySelectorAll(".gr-tv-sub .ui-seg button")].filter((x) => x.offsetParent !== null);
        const each = subs.length ? subs : [null];
        for (const s of each) {
          if (s) { s.click(); await sleep(60); }
          const tbl = d.querySelector(".gr-tv-table");
          const links = [...tbl.querySelectorAll("a")].map((a) => a.getAttribute("href"));
          log("probe-table", { "data-tab": t.textContent, "data-panel": s ? s.textContent : "", "data-rows": String(tbl.querySelectorAll("tbody tr").length), "data-links": JSON.stringify(links.slice(0, 400)) }, tbl.textContent);
        }
      }
    },
  };

  (async () => {
    await until(() => document.querySelector("#main .sec, #main .sec-error"));
    // a page of fold-outs: open the closed one that holds the block (by its mount, or by its name), as a reader would
    const foldMount = document.getElementById("gainrounds-mount");
    const fold = (foldMount && foldMount.closest("details:not([open])")) || [...document.querySelectorAll("details.rv-fo:not([open])")].find((d) => /Where the gain came from/.test((d.querySelector(":scope > summary") || {}).textContent || ""));
    if (fold) fold.open = true;
    await sleep(2500); // the file arrives, the web font loads and the rows draw again
    try { await SCENARIOS[SCENARIO](); } catch (e) { root.setAttribute("data-probe-error", String((e && e.stack) || e)); }
    const mount = document.getElementById("gainrounds-mount");
    const sec = document.getElementById("gainrounds");
    root.setAttribute("data-mount-kids", String(mount ? mount.children.length : -1));
    root.setAttribute("data-sec-display", sec ? getComputedStyle(sec).display : "absent");
    root.setAttribute("data-scrollw", String(root.scrollWidth));
    root.setAttribute("data-innerw", String(window.innerWidth));
    // the text inside each chart: no two boxes may overlap (the house rule keeps names and values off the plot)
    const overlaps = [];
    for (const row of document.querySelectorAll("#gainrounds .bd-row[data-row]")) {
      const texts = [...row.querySelectorAll(".bd-cell svg text")].filter((t) => t.getBoundingClientRect().width > 0).map((t) => { const b = t.getBoundingClientRect(); return { t: t.textContent, x0: b.left, x1: b.right, y0: b.top, y1: b.bottom }; });
      for (let i = 0; i < texts.length; i++) for (let j = i + 1; j < texts.length; j++) {
        const a = texts[i], b = texts[j];
        if (a.x0 < b.x1 - 0.5 && b.x0 < a.x1 - 0.5 && a.y0 < b.y1 - 0.5 && b.y0 < a.y1 - 0.5) overlaps.push(`${row.getAttribute("data-row")}: ${a.t} / ${b.t}`);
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


def composed(tmp: Path, name: str, variant: str, gain: dict | Path | None) -> Path:
    """A site folder: the live files of site/ as they are, the data of the build `name`, and gain_rounds.json as given (a dict
    written as JSON, a file linked, or none). One page per scenario: t_<scenario>.html, index.html with the probe."""
    root = tmp / f"{name}-{variant}"
    root.mkdir()
    for child in SITE.iterdir():
        if child.name not in ("index.html", "data"):
            (root / child.name).symlink_to(child)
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
    assert STYLE in html, "index.html does not load the section's stylesheet"
    for scenario in ("base", "unit", "table", "topics", "select"):
        (root / f"t_{scenario}.html").write_text(html.replace("</body>", PROBE.replace("__SCENARIO__", scenario) + "</body>"), "utf-8")
    return root


# ---------------------------------------------------------------------------------------------------------------
# a synthetic file whose numbers the test knows, on the build's own rounds


def synthetic(core: dict) -> dict:
    rounds = sorted(r["round"] for r in core["rounds"])[-14:]
    out = []
    for i, r in enumerate(rounds):
        winner = i % 3 == 2  # the newest round (i = 13) has no crown: the heads read the newest crown, not the newest round
        n = 1000
        g, l, sp, sf, bp, bf = 80 + i, 95 - i, 190 + 2 * i, 160 - i, 300, 1000 - (80 + i) - (95 - i) - (190 + 2 * i) - (160 - i) - 300
        counts = {"gained": g, "lost": l, "split": sp + sf, "split_pass": sp, "split_fail": sf, "both_pass": bp, "both_fail": bf}
        points = {"gained": g / n, "lost": -l / n, "split_pass": 0.5 * sp / n, "split_fail": -0.5 * sf / n, "both_pass": 0.0, "both_fail": 0.0}
        gain = sum(points.values())
        a, b = 0.05 + 0.002 * i, 0.062 - 0.001 * i  # the identical model's gained and lost; split failed and passed mirror them
        identical = {} if i < 2 else {"gained": a, "lost": -b, "split_pass": b, "split_fail": -a, "both_pass": 0.0, "both_fail": 0.0}
        cls = lambda k: {"gained": k, "lost": k // 2, "split_pass": k, "split_fail": k, "both_pass": k, "both_fail": k}  # noqa: E731
        honest = {"broken": {"n": 300, "net": -0.002 + 0.0003 * i, "se": 0.005, "counts": cls(50)}}
        if winner:
            honest["file"] = {"n": 15, "net": 0.001, "se": 0.0009, "counts": cls(2)}
        # the groups the answers define: counts only (affinewatch/roundview.py gain_round)
        by_answer = {k: {"n": m, "net": None, "se": None, "counts": cls(m // 6)} for k, m in (("disagree", 40 + i), ("judged", 9), ("cutoff", 120 + i), ("differs", 70), ("answer_guess", 300 - i))}
        share = [0.5, 0.3, 0.2]
        by_source = {s: {"n": int(n * f), "net": gain * f, "se": 0.006, "counts": cls(10)} for s, f in zip(("miner", "original", "screened"), share)}
        by_topic = {t: {"n": 300, "net": gain * f, "se": 0.004, "counts": cls(9)} for t, f in (("algebra", 0.4), ("geometry", 0.3))}
        by_topic.update({t: {"n": 200, "net": f, "se": 0.003, "counts": cls(4)} for t, f in (("probability_statistics", 0.001 * (i % 5)), ("calculus_analysis", -0.0005 * i))})
        uid = 500 + i
        entries = [{"uid": uid, "gain": gain, "won": winner}, {"uid": 900 + i, "gain": gain - 0.012, "won": False}, {"uid": 950 + i, "gain": -0.02, "won": False}]
        out.append({
            "round": r, "uid": uid, "role": "winner" if winner else "best", "n": n, "counts": counts, "points": points,
            "identical": identical, "gain": gain, "se": 0.011, "bar": 1.5, "groups": {**honest, **by_answer},
            "by_source": by_source, "by_topic": by_topic, "easy": {"n": 300, "challenger": 265 + i % 4, "defender": [262, 268]},
            "entries": entries,
        })
    labels = {"algebra": "Algebra", "geometry": "Geometry", "probability_statistics": "Probability and statistics", "calculus_analysis": "Calculus and analysis"}
    return {"generated_at": 1, "topics": {"order": list(labels), "labels": labels, "q": {}}, "rounds": out}


# ---------------------------------------------------------------------------------------------------------------
# the pages of a build, dumped once


class Site:
    def __init__(self, name: str, core: dict, gain: dict | None, syn: dict, pages: dict[str, Page]) -> None:
        self.name, self.core, self.gain, self.syn, self.pages = name, core, gain, syn, pages
        self.rounds = {r["round"] for r in core["rounds"]}


def url(s: Served, variant_root: Path, scenario: str, query: str) -> str:
    return f"http://127.0.0.1:{s.server.server_address[1]}/{variant_root.name}/t_{scenario}.html{query}"


@pytest.fixture(scope="module", params=BUILDS)
def site(request, tmp_path_factory) -> Site:
    name = request.param
    built(name)
    core = load_core(ROOT / name)
    real_file = ROOT / name / "data" / "gain_rounds.json"
    gain = json.loads(real_file.read_text("utf-8")) if real_file.exists() else None
    syn = synthetic(core)
    tmp = tmp_path_factory.mktemp("gain")
    roots = {"missing": composed(tmp, name, "missing", None), "syn": composed(tmp, name, "syn", syn)}
    if gain is not None:
        roots["real"] = composed(tmp, name, "real", real_file)
    page = "?page=progress&nopoll=1"
    with Served(tmp) as s:
        jobs = {  # key -> (url, width, height)
            "missing": (url(s, roots["missing"], "base", page), 1440, 2400),
            "syn": (url(s, roots["syn"], "base", page), 1440, 3000),
            "syn-hover": (url(s, roots["syn"], "base", page + f"&hover={max(r['round'] for r in syn['rounds'])}"), 1440, 3000),
            "syn-page": (url(s, roots["syn"], "base", page + "#win=all"), 1440, 3000),
            "syn400": (url(s, roots["syn"], "base", page), 400, 3000),
            "syn-unit": (url(s, roots["syn"], "unit", page), 1440, 3000),
            "syn-table": (url(s, roots["syn"], "table", page), 1440, 3000),
            "syn-topics": (url(s, roots["syn"], "topics", page), 1440, 3000),
            "syn-select": (url(s, roots["syn"], "select", page), 1440, 3000),
        }
        if gain is not None:
            jobs.update({
                "real-select": (url(s, roots["real"], "select", page), 1440, 3000),
                "real": (url(s, roots["real"], "base", page), 1440, 3000),
                "real400": (url(s, roots["real"], "base", page), 400, 3000),
                "real-table": (url(s, roots["real"], "table", page), 1440, 3000),
            })
        with ThreadPoolExecutor(max_workers=5) as ex:
            dumped = dict(zip(jobs, ex.map(lambda j: dump(j[0], j[1], j[2], 16000), jobs.values())))
    return Site(name, core, gain, syn, dumped)


# ---------------------------------------------------------------------------------------------------------------
# reading the dumped pages


def cls(n: Node, name: str) -> bool:
    return name in n.classes


def html_attrs(page: Page) -> dict[str, str]:
    h = page.root.first(lambda n: n.tag == "html")
    return h.attrs if h is not None else {}


def section(page: Page) -> Node | None:
    return page.root.first(lambda n: n.attrs.get("id") == "gainrounds")


def rows(page: Page) -> list[str]:
    sec = section(page)
    return [n.attrs["data-row"] for n in sec.find(lambda n: "data-row" in n.attrs)] if sec is not None else []


def signed(v: float, d: int = 1) -> str:
    """as the page writes a signed number: 1.13 -> "+1.1", -0.4 -> "−0.4", 0.04 -> "0.0" """
    t = f"{abs(v):.{d}f}"
    return f"{'' if float(t) == 0 else '+' if v > 0 else MINUS}{t}"


def parts_of(gain: dict, core: dict, window: int = 30, all_topics: bool = False) -> set[str]:
    """the parts the section must draw for a file, in the window of the last 30 rounds"""
    axis = sorted({r["round"] for r in core["rounds"]} | {r["round"] for r in gain["rounds"]})[-window:]
    shown = [r for r in gain["rounds"] if axis[0] <= r["round"] <= axis[-1]]
    want = {"gain", "classes", "answers", "easy", "entries"}

    def has(family: str, key: str) -> bool:
        for r in shown:
            src = r.get("groups" if family == "group" else "by_source" if family == "source" else "by_topic") or {}
            g = src.get(key) or {}
            if family == "group" and key == "file" and r.get("role") != "winner":
                continue
            if (g.get("n") or 0) > 0 and isinstance(g.get("net"), (int, float)):
                return True
        return False

    for k in ("file", "broken"):  # the honest groups; the others the answers define come by size only
        if has("group", k):
            want.add(f"group-{k}")
    if any(((r.get("groups") or {}).get(k) or {}).get("n", 0) > 0 for r in shown for k in ("disagree", "judged")):
        want.add("disagree")
    for k in ("miner", "original", "screened"):
        if has("source", k):
            want.add(f"source-{k}")
    topics = {k for r in shown for k in (r.get("by_topic") or {})}
    for k in topics:
        if not has("topic", k):
            continue
        want.add(f"topic-{k}" if all_topics or k in MAIN_TOPICS else "topic-other")
    return want


def selected_default(gain: dict, core: dict, window: int = 30) -> dict:
    """the round every head reads by default: the newest crown with a chance estimate in the window, else the newest crown,
    else the newest round"""
    axis = sorted({r["round"] for r in core["rounds"]} | {r["round"] for r in gain["rounds"]})[-window:]
    shown = [r for r in gain["rounds"] if axis[0] <= r["round"] <= axis[-1]]
    moving = ("gained", "lost", "split_pass", "split_fail")
    crowns = [r for r in shown if r.get("role") == "winner"]
    yard = [r for r in crowns if all(isinstance((r.get("identical") or {}).get(k), (int, float)) for k in moving)]
    return max(yard or crowns or shown, key=lambda r: r["round"])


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
        if "only" in q:
            errs.append(f"{href}: a link to a section drawn alone")
        if frag and not re.fullmatch(r"rv\?vs=\d+", frag):
            errs.append(f"{href}: an unknown hash")
    return errs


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
    page = site.pages["missing"]
    a = html_attrs(page)
    # a block with nothing to show has no fold-out on Progress: its fold and mount are gone (or the mount is empty)
    assert a.get("data-mount-kids") in ("0", "-1"), "the section drew something with no file"
    assert a.get("data-sec-display") in ("none", "absent"), "the empty section takes room on the page"
    assert not page.errors()
    assert page.root.first(lambda n: n.attrs.get("id") == "progress") is not None, "the Progress page did not draw"


def test_one_row_per_part_with_the_synthetic_file(site: Site) -> None:
    got = rows(site.pages["syn"])
    want = parts_of(site.syn, site.core)
    assert set(got) == want, f"missing {sorted(want - set(got))}, extra {sorted(set(got) - want)}"
    assert got[:2] == ["gain", "classes"], got[:2]
    assert got[-3:] == ["answers", "easy", "entries"], got[-3:]


def test_one_row_per_part_with_the_real_file(site: Site) -> None:
    if site.gain is None:
        pytest.skip(f"{site.name} has no gain_rounds.json yet")
    got = rows(site.pages["real"])
    want = parts_of(site.gain, site.core)
    assert set(got) == want, f"missing {sorted(want - set(got))}, extra {sorted(set(got) - want)}"


def check_latest_crown(page: Page, gain: dict, core: dict) -> None:
    """the two bars of the latest crown with a yardstick are its points minus the identical model's, and the reading says
    them; a round without a yardstick has no bar"""
    sec = section(page)
    assert sec is not None, "no section"
    moving = ("gained", "lost", "split_pass", "split_fail")
    crowns = [r for r in gain["rounds"] if r.get("role") == "winner" and all(isinstance((r.get("identical") or {}).get(k), (int, float)) for k in moving)]
    latest = max(crowns, key=lambda r: r["round"])
    p, y = latest["points"], latest["identical"]
    clear = ((p["gained"] + p["lost"]) - (y["gained"] + y["lost"])) * 100
    split = ((p["split_pass"] + p["split_fail"]) - (y["split_pass"] + y["split_fail"])) * 100
    head = sec.first(lambda n: n.attrs.get("data-row") == "gain")
    reading = " ".join(head.first(lambda n: cls(n, "bd-val")).text().split())
    bar = f" · crown bar {signed(latest['bar'] * latest['se'] * 100)}" if isinstance(latest.get("bar"), (int, float)) and isinstance(latest.get("se"), (int, float)) else ""
    assert reading == f"Round {latest['round']}: sure {signed(clear)} · unsure {signed(split)} · total {signed(latest['gain'] * 100)}{bar} points", reading
    bars = {n.attrs["data-class"]: float(n.attrs["data-v"]) for n in head.find(lambda n: n.tag in ("path", "rect") and "data-class" in n.attrs and n.attrs.get("data-round") == str(latest["round"]))}
    axis = sorted({r["round"] for r in core["rounds"]} | {r["round"] for r in gain["rounds"]})[-30:]
    if axis[0] <= latest["round"] <= axis[-1]:  # drawn when it is in the window of the last 30 rounds
        for k, want in (("clear", clear), ("split", split)):
            if abs(want) > 0.05:  # a bar shorter than half a pixel is not drawn
                assert k in bars and bars[k] == pytest.approx(want, abs=1e-9), (k, bars, want)
    bare = {str(r["round"]) for r in gain["rounds"] if not all(isinstance((r.get("identical") or {}).get(k), (int, float)) for k in moving)}
    assert not head.find(lambda n: n.tag in ("path", "rect") and "data-class" in n.attrs and n.attrs.get("data-round") in bare), "a round without a yardstick drew bars"


def test_the_latest_crown_shows_points_above_the_identical_model(site: Site) -> None:
    check_latest_crown(site.pages["syn"], site.syn, site.core)
    assert any(not r["identical"] for r in site.syn["rounds"]), "the synthetic file has a round without a yardstick"


def test_the_latest_real_crown_shows_points_above_the_identical_model(site: Site) -> None:
    if site.gain is None:
        pytest.skip(f"{site.name} has no gain_rounds.json yet")
    check_latest_crown(site.pages["real"], site.gain, site.core)


def test_the_percent_switch_turns_counts_into_shares_and_holds(site: Site) -> None:
    a = html_attrs(site.pages["syn-unit"])
    sel = selected_default(site.syn, site.core)
    c, n = dict(sel["counts"]), sel["n"]
    c["same"] = c["both_pass"] + c["both_fail"]
    keys = (("gained", "won"), ("lost", "lost"), ("split", "unsure"), ("same", "same"))
    r = sel["round"]
    assert " ".join(a.get("data-before", "").split()) == f"Round {r}: " + " · ".join(f"{w} {c[k]:,}" for k, w in keys) + f" of {n:,} questions", a.get("data-before")
    share = lambda k: f"{100 * c[k] / n:.1f}%"  # noqa: E731
    assert " ".join(a.get("data-after", "").split()) == f"Round {r}: " + " · ".join(f"{w} {share(k)}" for k, w in keys) + " of questions", a.get("data-after")
    assert a.get("data-stored-now") == "percent"
    assert a.get("data-stored") == "percent" and a.get("data-reloaded") == a.get("data-after"), (a.get("data-stored"), a.get("data-reloaded"))


def test_links_have_the_routers_form(site: Site) -> None:
    keys = ["syn", "syn-page", "syn400", "syn-table"] + (["real", "real-table"] if site.gain is not None else [])
    errs = []
    for k in keys:
        sec = section(site.pages[k])
        assert sec is not None, f"{k}: no section"
        errs += [f"{k}: {e}" for e in link_problems(sec, site.rounds)]
    for k in ("syn-table", "real-table"):
        if k not in site.pages:
            continue
        for d in site.pages[k].root.find(lambda n: cls(n, "probe-table")):
            for href in json.loads(d.attrs.get("data-links") or "[]"):
                errs += [f"{k} table {d.attrs['data-tab']}: {e}" for e in link_problems(_one(href), site.rounds)]
    assert not errs, "\n".join(sorted(set(errs))[:30])


def _one(href: str) -> Node:
    """a node holding one link, for link_problems"""
    n = Node("div", {})
    n.kids.append(Node("a", {"href": href}))
    return n


def test_a_round_link_opens_the_round_page(site: Site) -> None:
    sec = section(site.pages["syn"])
    hrefs = [a.attrs.get("href", "") for a in sec.iter("a")]
    assert any(re.match(r"^\?page=round&round=\d+&nopoll=1$", h) for h in hrefs), hrefs[:10]


def test_no_text_says_cancel_or_coin(site: Site) -> None:
    errs = []
    for key, page in site.pages.items():
        sec = section(page)
        texts = [sec.text()] if sec is not None else []
        tip = page.root.first(lambda n: cls(n, "tip"))
        if tip is not None:
            texts.append(tip.text())
        texts += [d.text() for d in page.root.find(lambda n: cls(n, "probe-table"))]
        errs += [f"{key}: {m.group(0)!r} in {t[max(0, m.start() - 60):m.end() + 60]!r}" for t in texts for m in BANNED.finditer(t)]
    assert not errs, "\n".join(errs)


def test_the_readout_reads_every_row(site: Site) -> None:
    page = site.pages["syn-hover"]
    tip = page.root.first(lambda n: cls(n, "tip"))
    assert tip is not None and "hidden" not in tip.attrs, "no readout at the hovered round"
    latest = max(site.syn["rounds"], key=lambda r: r["round"])
    text = tip.text()
    assert f"Round {latest['round']}" in text
    for label in ("Total gain", "Won", "Lost", "Unsure", "Same", "Ran out of length", "Challenger", "Defending model", "Crown bar"):
        assert label in text, f"{label!r} is not in the readout: {text[:300]}"


def test_the_table_view_has_a_tab_per_row(site: Site) -> None:
    a = html_attrs(site.pages["syn-table"])
    tabs = a.get("data-tabs", "").split("|")
    assert tabs == ["Gain", "Questions", "Points made", "By source", "By topic", "Sizes", "Easy check", "Every entry"], tabs
    logged = site.pages["syn-table"].root.find(lambda n: cls(n, "probe-table"))
    empty = [f"{d.attrs['data-tab']} {d.attrs['data-panel']}" for d in logged if d.attrs.get("data-rows") == "0"]
    assert logged and not empty, f"tables with no row: {empty}"


def test_no_sideways_scroll_at_400_px(site: Site) -> None:
    for key in ("syn400", "real400"):
        if key not in site.pages:
            continue
        a = html_attrs(site.pages[key])
        assert int(a["data-innerw"]) == 400
        assert int(a["data-scrollw"]) <= 400, f"{key}: the page is {a['data-scrollw']} px wide at 400 px"


def test_the_other_topics_panel_folds_the_smaller_topics(site: Site) -> None:
    sec = section(site.pages["syn"])
    axis = sorted({r["round"] for r in site.core["rounds"]} | {r["round"] for r in site.syn["rounds"]})[-30:]
    shown = [r for r in site.syn["rounds"] if axis[0] <= r["round"] <= axis[-1]]
    others = ("probability_statistics", "calculus_analysis")
    nets = [sum(r["by_topic"][t]["net"] for t in others) * 100 for r in shown]
    mean = sum(nets) / len(nets)
    head = sec.first(lambda n: n.attrs.get("data-row") == "topic-other")
    assert head is not None, "no Other topics panel"
    assert head.first(lambda n: cls(n, "bd-name")).text() == "Other topics"
    sel = selected_default(site.syn, site.core)
    net = sum(sel["by_topic"][t]["net"] for t in others) * 100
    n = sum(sel["by_topic"][t]["n"] for t in others)
    reading = " ".join(head.first(lambda n: cls(n, "bd-val")).text().split())
    assert reading == f"Round {sel['round']}: {signed(net, 2 if abs(net) < 1 else 1)} points on {n:,} questions", (reading, net)
    context = " ".join(head.first(lambda n: cls(n, "bd-ctx")).text().split())
    want = f"Over the {len(nets)} rounds shown: mean {signed(mean, 2 if abs(mean) < 1 else 1)} points a round, positive in {sum(1 for v in nets if v > 0)}. It holds probability and statistics, calculus and analysis."
    assert context == want, (context, want)


def test_all_topics_draws_every_topic_and_holds(site: Site) -> None:
    a = html_attrs(site.pages["syn-topics"])
    short = sorted(a.get("data-t-before", "").split("|"))
    assert short == ["topic-algebra", "topic-geometry", "topic-other"], short
    every = ["topic-algebra", "topic-calculus_analysis", "topic-geometry", "topic-probability_statistics"]
    assert sorted(a.get("data-t-after", "").split("|")) == every, a.get("data-t-after")
    assert a.get("data-t-stored-now") == "all" and a.get("data-t-stored") == "all"
    assert sorted(a.get("data-t-reloaded", "").split("|")) == every, a.get("data-t-reloaded")


def check_one_round(state: dict, where: str) -> list[str]:
    """every head of the block reads the round and the challenger its header line names, and names that round"""
    errs = []
    r, uid = state.get("round"), state.get("uid")
    if not r:
        return [f"{where}: the header line names no round"]
    for h in state.get("heads", []):
        if h["round"] != r or h["uid"] != uid:
            errs.append(f"{where}: {h['row']} reads round {h['round']} uid {h['uid']}, the header round {r} uid {uid}")
        named = set(re.findall(r"round (\d+)", h["text"], re.I))
        if named != {r}:
            errs.append(f"{where}: {h['row']} names rounds {sorted(named)} in {h['text'][:160]!r}")
    return errs


@pytest.mark.parametrize("key", ["syn-select", "real-select"])
def test_every_head_reads_the_round_the_header_names(site: Site, key: str) -> None:
    if key not in site.pages:
        pytest.skip(f"{site.name} has no gain_rounds.json yet")
    a = html_attrs(site.pages[key])
    before = json.loads(a.get("data-sel-before") or "{}")
    after = json.loads(a.get("data-sel-after") or "{}")
    gain = site.syn if key.startswith("syn") else site.gain
    want = selected_default(gain, site.core)
    assert before.get("round") == str(want["round"]), (before.get("round"), want["round"])
    assert before.get("uid") == str(want["uid"])
    if key.startswith("syn"):
        newest = max(gain["rounds"], key=lambda r: r["round"])
        assert newest["role"] != "winner" and want["round"] != newest["round"], "the synthetic file's newest round must have no crown"
    assert before.get("heads"), "no head was read"
    errs = check_one_round(before, "before") + check_one_round(after, "after")
    assert after.get("round") and after["round"] != before["round"], f"the click selected no other round: {after.get('round')}"
    assert not errs, "\n".join(errs[:20])


def readings_over(rows, tmp_path: Path) -> dict:
    """readings.gainOverTime over a gain file or a list of its rounds, with the crowns it reads (n, those with a chance
    estimate) and how many of them carry most of their gain beyond chance on sure questions (k): readings.js under node"""
    if shutil.which("node") is None:
        pytest.skip("node not installed")
    f = tmp_path / f"gain-{abs(hash(json.dumps(rows, sort_keys=True))) % 10**9}.json"
    f.write_text(json.dumps(rows), "utf-8")
    script = (f"import * as R from {json.dumps((SITE / 'js' / 'readings.js').as_uri())};\n"
              f"import {{ readFileSync }} from 'node:fs';\n"
              f"const rows = JSON.parse(readFileSync({json.dumps(str(f))}, 'utf8'));\n"
              "const g = typeof R.gainOverTime === 'function' ? R.gainOverTime(rows) : null;\n"
              "const list = Array.isArray(rows) ? rows : Array.isArray(rows?.rounds) ? rows.rounds : [];\n"
              "const ex = list.filter((r) => r && r.role === 'winner').map((r) => R.gainExcess(r.points, r.identical)).filter(Boolean);\n"
              "console.log(JSON.stringify({ text: typeof g === 'string' ? g : g && typeof g.text === 'string' ? g.text : null, n: ex.length, k: ex.filter((x) => x.clear > x.split).length }));\n")
    out = subprocess.run(["node", "--input-type=module", "-e", script], capture_output=True, text=True, check=True, cwd=ROOT)
    return json.loads(out.stdout)


def sign_p(k: int, n: int) -> float:
    """two-sided sign test, exact: how often a fair coin splits n at least as unevenly as k to n - k"""
    m = max(k, n - k)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(m, n + 1)) / 2**n)


def fresh_range(core: dict) -> tuple[int, int]:
    """the rounds a fresh reader of Progress reads: the last 30 of the build (range.js "last30")"""
    axis = sorted({r["round"] for r in core["rounds"]})
    return axis[max(0, len(axis) - 30)], axis[-1]


def range_finding(rows: list[dict], tmp_path: Path) -> tuple[str | None, str | None]:
    """gainrounds.js's finding over the rounds of a range, decided against chance: (the line under the title, the closed line)"""
    if not rows:
        return None, None
    r = readings_over(rows, tmp_path)
    n, k = r["n"], r["k"]
    if not n:
        return "No crown in this range has a chance estimate, so where its gain came from cannot be told.", "no crown with a chance estimate in this range"
    if r["text"] and sign_p(k, n) < 0.05:
        m = re.match(r"In (\d+) of (\d+) crowns most of the gain beyond chance is on (sure|unsure) questions", r["text"])
        return r["text"], (f"{m[1]} of {m[2]} crowns: most gain beyond chance on {m[3]} questions" if m else None)
    return (f"Too few crowns in this range to tell whether most of the gain beyond chance is on sure or on unsure questions: on sure questions in {k} of {n} crowns with a chance estimate.",
            f"too few crowns in this range to tell: sure in {k} of {n}")


def test_the_finding_is_what_readings_says(site: Site, tmp_path: Path) -> None:
    """the sentence above the rows: readings.gainOverTime over the rounds of the reader's range (a fresh reader: the last 30
    rounds of the build), said only when its split of the crowns is beyond what chance gives 19 times in 20 (a two-sided sign
    test, worked out here exactly), else that the range has too few crowns to tell; compared with readings.js under node"""
    a, b = fresh_range(site.core)
    want, _ = range_finding([r for r in site.syn["rounds"] if a <= r["round"] <= b], tmp_path)
    got = section(site.pages["syn"]).first(lambda n: cls(n, "gr-find"))
    if not want:
        assert got is None, "a finding with no round of the range in the file"
    else:
        assert got is not None and " ".join(got.text().split()) == " ".join(want.split()), (got.text() if got else None, want)


def test_no_error_bars_on_what_happened_in_a_round(site: Site) -> None:
    """the panels draw each round's points as a plain dot: no range marks (their standard error is in the table view)"""
    sec = section(site.pages["syn"])
    panels = sec.find(lambda n: re.match(r"(group|source|topic)-", n.attrs.get("data-row", "")) is not None)
    assert panels, "no panel"
    for row in panels:
        layer = row.first(lambda n: n.tag == "g" and cls(n, "l-line"))
        assert layer is not None and not [k for k in layer.kids if isinstance(k, Node)], f"{row.attrs['data-row']}: range marks drawn"


# ---------------------------------------------------------------------------------------------------------------
# the closed fold-out's line: gainrounds.summary(core, file), pure, under node


SUMMARY_SCRIPT = """
globalThis.window = globalThis;
const stub = () => new Proxy(function () {}, { get: (t, k) => (k === Symbol.toPrimitive ? () => 0 : stub()), apply: () => stub() });
globalThis.d3 = stub(); // charts.js reads d3's symbols when it loads; a summary never draws
const { readFileSync } = await import("node:fs");
const m = await import(process.argv[1]);
const out = { none: m.summary(null, null) };
for (const [k, f] of Object.entries(JSON.parse(process.argv[2]))) out[k] = m.summary(null, JSON.parse(readFileSync(f, "utf8")));
console.log(JSON.stringify(out));
"""


def summaries(module: str, files: dict[str, Path]) -> dict:
    """summary(null, file) of site/js/<module> for each file, and for no file (key "none"), run under node"""
    if shutil.which("node") is None:
        pytest.skip("node not installed")
    out = subprocess.run(["node", "--input-type=module", "-e", SUMMARY_SCRIPT, (SITE / "js" / module).as_uri(), json.dumps({k: str(v) for k, v in files.items()})],
                         capture_output=True, text=True, check=True, cwd=ROOT)
    return json.loads(out.stdout)


def test_the_closed_fold_line_is_the_finding_in_short(site: Site, tmp_path: Path) -> None:
    """the fold-out's one line says the same as the finding under the block's title: the same crowns, the same side. On the
    page both are over the reader's range; summary(core, file) without a ctx is over the whole file"""
    files = {"syn": tmp_path / "syn.json"}
    files["syn"].write_text(json.dumps(site.syn), "utf-8")
    if site.gain is not None:
        files["real"] = ROOT / site.name / "data" / "gain_rounds.json"
    got = summaries("gainrounds.js", files)
    assert got["none"] is None, "a line while the file loads"
    a, b = fresh_range(site.core)
    for key in files:
        whole = readings_over(json.loads(files[key].read_text("utf-8")), tmp_path)["text"]
        m = re.match(r"In (\d+) of (\d+) crowns most of the gain beyond chance is on (sure|unsure) questions", whole or "")
        if not whole:
            assert got[key] is None, f"{key}: a closed line with no finding: {got[key]!r}"
        elif m:
            assert got[key] == f"{m[1]} of {m[2]} crowns: most gain beyond chance on {m[3]} questions", (key, got[key], whole)
        # on the page: the closed line and the line under the title, over the range
        data = site.syn if key == "syn" else site.gain
        find, short = range_finding([r for r in data["rounds"] if a <= r["round"] <= b], tmp_path)
        line = section(site.pages[key]).first(lambda n: cls(n, "rv-fo-read"))
        if short is None:
            continue
        assert line is not None and " ".join(line.text().split()) == short, (key, line.text() if line else None, short, find)


# ---------------------------------------------------------------------------------------------------------------
# the house rule: a key above each chart, nothing printed on the plot but the off-scale cap, no text over text


KEYED = {"gain": ["sure", "unsure", "total", "total, no crown", "crown bar"], "classes": ["won", "lost", "unsure", "same"],
         "disagree": ["disagree", "wrong key or unclear"], "answers": ["ran out of length", "differ in form", "guessed the answer"],
         "easy": ["challenger", "challenger, no crown", "defending model, its two tries"], "entries": ["entry", "winner", "crown bar"]}


def test_a_key_above_each_chart_and_no_names_on_the_plot(site: Site) -> None:
    sec = section(site.pages["syn"])
    for row, want in KEYED.items():
        node = sec.first(lambda n, r=row: n.attrs.get("data-row") == r)
        assert node is not None, f"no {row} row"
        key = node.first(lambda n: cls(n, "gr-keyabove"))
        assert key is not None, f"{row}: no key above the chart"
        assert [k.text().strip() for k in key.find(lambda n: cls(n, "ui-key"))] == want, row
        assert node.first(lambda n: cls(n, "bd-legend")) is None, f"{row}: a legend in the head as well"
    for fam in ("group", "source", "topic"):
        g = sec.first(lambda n, f=fam: cls(n, "bd-group") and n.attrs.get("data-group") == f)
        assert g is not None and g.first(lambda n: cls(n, "gr-keyabove")) is not None, f"{fam}: no key for its panels"
    ends = sec.find(lambda n: n.tag == "text" and ("plot-end" in n.classes or "plot-lab" in n.classes) and "points" not in n.text())
    assert not ends, f"names or values printed on the plot: {[e.text() for e in ends][:10]}"


def test_the_readings_have_real_spaces(site: Site) -> None:
    """the reading lines are plain text with spaces between their parts, as copied text and screen readers get them"""
    sec = section(site.pages["syn"])
    for head in sec.find(lambda n: cls(n, "bd-val")):
        raw = head.text()
        assert re.match(r"Round \d+: \S", raw), raw
        assert not re.search(r"[0-9%][a-z]|[a-z][0-9+−]|·\S|\S·", raw), f"run-together text: {raw!r}"


@pytest.mark.parametrize("key", ["syn", "syn400", "real", "real400"])
def test_no_text_overlaps_inside_a_chart(site: Site, key: str) -> None:
    if key not in site.pages:
        pytest.skip(f"{site.name} has no gain_rounds.json yet")
    overlaps = json.loads(html_attrs(site.pages[key]).get("data-overlaps") or "[]")
    assert not overlaps, overlaps[:10]

