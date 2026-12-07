"""The open question of the round page (site/js/lanes.js), in a real (headless) browser, on the real build.

A bare harness page (HARNESS below) loads styles.css and css/lanes.css, reads ?round=&q=&vs=&s=&row=&think=&find= from its
address, fetches data/core.json, the round's index (data/rv/r000NNN.json) and data/questions_now.json, and calls
renderOpen in the page's column. It is served from a temporary folder that links site/ (the code as it is now) and the
build's data/, and dumped with the headless shell (tests/test_pages_dom.py: Served, dump, parse).

  * round 183, dapo:12788 (in the winner's file; the defending model passed one answer of two, the winner passed): three
    lanes; the defending model's head gives both results; the final answers are 7, 10 (by sample) and 7; the training
    lane has two rows (rewarded and penalised); the copy check names two numbers; s=2 shows the other answer;
  * a gained question that is not in the file: two lanes;
  * a round whose answers are not kept (an old crowned round): the lanes say so in plain words, no error;
  * an entry with pass or fail only (a losing entry of round 183): the challenger lane says so;
  * think=1 opens the thinking in every lane; find=<a word of the question> leaves marks;
  * 400 px: the answer strip, no sideways scroll.

Run on dist/ (and on dist_fixture/ when it has round indexes; skipped otherwise). Skipped when the headless shell or the
build is missing. `python3 tests/test_lanes_dom.py --harness OUT.html` writes the harness page for a dev server.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_pages_dom import ROOT, SHELL, Node, Served, built, dump  # noqa: E402

pytestmark = pytest.mark.skipif(not SHELL.exists(), reason="headless shell not installed")

HARNESS = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="color-scheme" content="light dark">
<title>Lanes harness</title>
<link rel="stylesheet" href="styles.css">
<link rel="stylesheet" href="css/lanes.css">
<script src="vendor/d3.min.js"></script>
<style>
  .hx-bar { padding-block: var(--s2); border-bottom: 1px solid var(--hair); font-size: var(--fs-context); color: var(--ink-3); }
  .hx-bar a { color: var(--accent); margin-right: var(--s2); }
  .hx-row { margin-top: var(--s4); box-shadow: inset 2px 0 0 var(--accent); padding-left: var(--s2); }
  .hx-list { margin-top: var(--s3); font-size: var(--fs-context); }
  .hx-list a { display: inline-block; margin: 0 var(--s2) 4px 0; }
</style>
<script>
  (function () {
    var t = new URLSearchParams(location.search).get("theme");
    if (t === "dark" || t === "light") document.documentElement.dataset.theme = t;
  })();
</script>
<script type="module">
import { renderOpen, disposeOpen } from "./js/lanes.js";
import { h2hClass } from "./js/roles.js";

const P = new URLSearchParams(location.search);
const LONG = [];
if (P.get("probe") === "perf" && typeof PerformanceObserver === "function") {
  try {
    new PerformanceObserver((l) => { for (const e of l.getEntries()) LONG.push(Math.round(e.duration)); }).observe({ type: "longtask", buffered: true });
  } catch (e) { /* no long-task timing here */ }
}
const bar = document.getElementById("hx-bar");
const host = document.getElementById("hx-host");
const say = (t) => { bar.textContent = t; };
const pad = (r) => String(r).padStart(6, "0");
const getJson = (u) => fetch(u).then((r) => (r.ok ? r.json() : null)).catch(() => null);

function href(target) {
  if (!target || typeof target !== "object") return "#";
  if (target.question) return `?page=question#question?id=${encodeURIComponent(target.question)}`;
  if (target.round && target.q) return `harness.html?round=${target.round}&q=${encodeURIComponent(target.q)}`;
  if (target.round) return `?page=round&round=${target.round}`;
  return "#";
}

async function main() {
  const round = Number(P.get("round") || 183);
  const [core, index, now] = await Promise.all([getJson("data/core.json"), getJson(`data/rv/r${pad(round)}.json`), getJson("data/questions_now.json")]);
  if (!core) return say("No data/core.json in this build.");
  if (!index) return say(`No round index for round ${round} in this build.`);
  const qs = index.questions || [];
  const qid = P.get("q");
  let q = qs.find((x) => x.qid === qid) || null;
  if (!q && qid) {
    const o = ((index.file && index.file.others) || []).find((x) => x.qid === qid);
    if (o) q = { ...o, inTest: false };
  }
  const chs = index.challengers || [];
  const vs = P.get("vs");
  const challenger = (vs ? chs.find((c) => String(c.uid) === vs) : null) || chs.find((c) => c.uid === index.default_uid) || null;
  if (!q) {
    say(`Round ${round}: pick a question.`);
    const list = document.createElement("div");
    list.className = "hx-list";
    const pick = [...qs.filter((x) => x.file), ...qs.slice(0, 40)].slice(0, 80);
    for (const x of pick) {
      const a = document.createElement("a");
      a.href = `harness.html?round=${round}&q=${encodeURIComponent(x.qid)}${location.search.includes("theme=") ? "&theme=" + P.get("theme") : ""}`;
      a.textContent = x.qid + (x.file ? " (file)" : "");
      list.append(a);
    }
    host.replaceWith(list);
    return;
  }
  const state = { sample: Math.max(0, Number(P.get("s") || 1) - 1), row: Math.max(0, Number(P.get("row") || 1) - 1), think: P.get("think") === "1", find: P.get("find") || "" };
  const letter = challenger && Number.isInteger(q.pos) ? (challenger.letters || "")[q.pos] : null;
  const cls = letter ? h2hClass(letter, q.d || "") : null;
  say(`Round ${round} · ${q.qid || "file row"} · ${challenger ? "vs uid " + challenger.uid : "no challenger"} · class ${cls || "none"}`);
  const ctx = { core, href, go() {} };
  const draw = () => renderOpen(host, { core, ctx, round, index, now, q, cls, challenger, state: { ...state }, onState });
  function onState(patch) {
    Object.assign(state, patch);
    const u = new URL(location.href);
    u.searchParams.set("s", String(state.sample + 1));
    u.searchParams.set("row", String(state.row + 1));
    if (state.think) u.searchParams.set("think", "1"); else u.searchParams.delete("think");
    history.replaceState(null, "", u);
    draw();
  }
  window.__lanes = { draw, state, dispose: () => disposeOpen(host) };
  draw();
  document.body.dataset.drawn = "1";
  setTimeout(() => { document.body.dataset.scrollw = String(document.documentElement.scrollWidth); }, 4000);
  if (P.get("probe")) setTimeout(() => probe(P.get("probe")).catch((e) => { document.body.dataset.probe = "error: " + e.message; }), 4500);
}

const wait = (ms) => new Promise((r) => setTimeout(r, ms));

/** interactions a test cannot make through --dump-dom: the result goes into body[data-probe] as JSON */
async function probe(kind) {
  const out = {};
  if (kind === "sync") {
    const boxes = [...host.querySelectorAll(".lx-think")];
    const b = boxes[0];
    b.scrollTop = Math.round(0.5 * (b.scrollHeight - b.clientHeight));
    b.dispatchEvent(new Event("scroll"));
    await wait(600);
    out.shares = boxes.map((x) => (x.scrollHeight > x.clientHeight ? Math.round((1000 * x.scrollTop) / (x.scrollHeight - x.clientHeight)) / 1000 : null));
  } else if (kind === "switch") {
    const btn = host.querySelector('.lx-lane-def .ui-seg button[data-value="1"]');
    if (btn) btn.click();
    await wait(1500);
    out.big = host.querySelector(".lx-lane-def .lx-b-ans").textContent;
    out.search = location.search;
  } else if (kind === "perf") {
    if (P.get("control") === "1") setTimeout(() => { let x = 0; for (let i = 0; i < 4e8; i++) x += i; window.__x = x; }, 50); // a known long task (real time only)
    await wait(6000);
    out.long = LONG.slice().sort((a, b) => b - a).slice(0, 8);
    out.chunks = [...host.querySelectorAll(".lx-think")].map((b) => b.querySelectorAll(".rx-chunk").length);
  } else if (kind === "dispose") {
    window.__lanes.dispose();
    out.disposed = true;
  }
  document.body.dataset.probe = JSON.stringify(out);
}
main().catch((e) => { say("Harness failed: " + e.message); console.error(e); });
</script>
</head>
<body>
<main class="wrap">
  <div class="hx-bar" id="hx-bar">Loading</div>
  <div class="hx-row"><div id="hx-host"></div></div>
</main>
</body>
</html>
"""


# ---------------------------------------------------------------------------------------------------------------
# serving the harness: site/ as it is now, the build's data


def harness_root(build: Path, tmp: Path, maths: bool = True) -> Path:
    site = ROOT / "site"
    for name in ("js", "css", "styles.css") + (("vendor",) if maths else ()):
        os.symlink(site / name, tmp / name)
    if not maths:  # d3 only: the maths renderer cannot be loaded
        (tmp / "vendor").mkdir()
        os.symlink(site / "vendor" / "d3.min.js", tmp / "vendor" / "d3.min.js")
    os.symlink(build / "data", tmp / "data")
    (tmp / "harness.html").write_text(HARNESS, "utf-8")
    return tmp


def url(srv: Served, **params: object) -> str:
    q = "&".join(f"{k}={v}" for k, v in params.items() if v is not None)
    return srv.url().replace("index.html", "harness.html") + ("?" + q if q else "")


def lanes(root: Node) -> list[Node]:
    return root.find(lambda n: n.tag == "section" and "lx-lane" in n.classes)


def band(lane: Node, name: str) -> Node | None:
    return lane.first(lambda n: f"lx-b-{name}" in n.classes)


def big(lane: Node) -> str:
    b = band(lane, "ans")
    return b.text() if b is not None else ""


def index_of(build: Path, r: int) -> dict:
    return json.loads((build / "data" / "rv" / f"r{r:06d}.json").read_text("utf-8"))


# ---------------------------------------------------------------------------------------------------------------
# what to open


def h2h_class(c: str, d: str) -> str | None:
    """roles.js h2hClass for one question (tests/data/headtohead_cases.json pins the rule)."""
    if not c or c == "-":
        return None
    answered = d.replace("-", "")
    if not answered:
        return None
    passed = answered.count("P")
    if 0 < passed < len(answered):
        return "split_pass" if c == "P" else "split_fail"
    if c == "P":
        return "both_pass" if passed else "gained"
    return "lost" if passed else "both_fail"


def gained_not_in_file(ix: dict) -> str:
    ch = next(c for c in ix["challengers"] if c["uid"] == ix["default_uid"])
    for q in ix["questions"]:
        if q.get("easy") or q.get("file"):
            continue
        if h2h_class(ch.get("letters", "")[q["pos"]], q.get("d", "")) == "gained":
            return q["qid"]
    raise AssertionError("round 183 has no gained question outside the file")


def old_crowned_round(build: Path) -> int | None:
    """the oldest round with an index, a crowned winner and no kept answers"""
    for p in sorted((build / "data" / "rv").glob("r*.json")):
        ix = json.loads(p.read_text("utf-8"))
        win = [c for c in ix.get("challengers", []) if c.get("role") == "winner"]
        if win and ix.get("defender_text", "none") == "none" and win[0].get("text", "none") == "none":
            return ix["round"]
    return None


@pytest.fixture(scope="module")
def served():
    build = built("dist")
    if not (build / "data" / "rv" / "r000183.json").exists():
        pytest.skip("dist/ has no round index for round 183")
    tmp = Path(tempfile.mkdtemp(prefix="lanes-"))
    try:
        with Served(harness_root(build, tmp)) as s:
            yield s, build
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


@pytest.fixture(scope="module")
def served_without_maths():
    build = built("dist")
    if not (build / "data" / "rv" / "r000183.json").exists():
        pytest.skip("dist/ has no round index for round 183")
    tmp = Path(tempfile.mkdtemp(prefix="lanes-nomaths-"))
    try:
        with Served(harness_root(build, tmp, maths=False)) as s:
            yield s, build
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def clean(page, allow: tuple[str, ...] = ()) -> None:
    errs = [e for e in page.errors() if not any(a in e for a in allow)]
    assert not errs, "\n".join(errs)
    assert "Harness failed" not in page.root.text()


def probe(page) -> dict:
    raw = page.body.attrs.get("data-probe", "")
    assert raw and not raw.startswith("error"), f"probe: {raw!r}"
    return json.loads(raw)


def needs(build: Path, r: int) -> dict:
    p = build / "data" / "rv" / f"r{r:06d}.json"
    if not p.exists():
        pytest.skip(f"dist/ has no round index for round {r}")
    return json.loads(p.read_text("utf-8"))


# ---------------------------------------------------------------------------------------------------------------
# the checks


def test_split_question_in_the_winners_file(served) -> None:
    s, build = served
    page = dump(url(s, round=183, q="dapo:12788"), width=1440, height=2400)
    clean(page)
    ls = lanes(page.root)
    assert [n.attrs.get("data-lane") for n in ls] == ["def", "ch", "file"]
    head = band(ls[0], "head").text()
    assert "answer 1 passed" in head and "answer 2 failed" in head, head
    assert big(ls[0]).startswith("7") and "passed" in big(ls[0])
    assert big(ls[1]).startswith("7") and "passed" in big(ls[1])
    file_head = band(ls[2], "head").text()
    assert "rewarded" in file_head and "penalised" in file_head, file_head
    note = band(ls[1], "note").text()
    assert "Longest passage shared with its training rows: 161 characters" in note and "share 161" in note, note
    # the written solutions came in, and the key is marked in them
    assert page.root.first(lambda n: "lx-sol" in n.classes) is not None
    assert page.root.find(lambda n: n.tag == "mark" and "rx-n-key" in n.classes) or page.root.find(lambda n: "rx-nm-key" in n.classes)
    other = dump(url(s, round=183, q="dapo:12788", s=2), width=1440, height=2400)
    clean(other)
    assert big(lanes(other.root)[0]).startswith("10") and "failed" in big(lanes(other.root)[0])


def test_gained_question_outside_the_file_has_two_lanes(served) -> None:
    s, build = served
    qid = gained_not_in_file(index_of(build, 183))
    page = dump(url(s, round=183, q=qid), width=1440, height=2000)
    clean(page)
    assert [n.attrs.get("data-lane") for n in lanes(page.root)] == ["def", "ch"]


def test_round_whose_answers_are_not_kept(served) -> None:
    s, build = served
    r = old_crowned_round(build)
    if r is None:
        pytest.skip("no crowned round without kept answers")
    ix = index_of(build, r)
    q = next((x for x in ix["questions"] if x.get("file")), ix["questions"][0])
    page = dump(url(s, round=r, q=q["qid"]), width=1440, height=2000)
    clean(page)
    ls = {n.attrs.get("data-lane"): n for n in lanes(page.root)}
    assert "Only pass or fail is kept for the defending model" in band(ls["def"], "sol").text()
    assert "Only pass or fail is kept for this entry." in band(ls["ch"], "sol").text()


def test_entry_with_pass_or_fail_only(served) -> None:
    s, build = served
    ix = index_of(build, 183)
    loser = next(c for c in ix["challengers"] if c.get("role", "entry") == "entry" and c.get("text", "none") == "none")
    page = dump(url(s, round=183, q="dapo:12788", vs=loser["uid"]), width=1440, height=2000)
    clean(page)
    ls = {n.attrs.get("data-lane"): n for n in lanes(page.root)}
    assert "file" not in ls, "an entry that is not the winner has no training lane"
    assert f"Entry uid {loser['uid']}" in band(ls["ch"], "head").text()
    assert "Only pass or fail is kept for this entry." in band(ls["ch"], "sol").text()


def test_a_pass_that_differs_in_form_has_one_reading(served) -> None:
    """Round 186, gen:2410: the defending model's first answer passed with a final answer that differs from the key in
    form (the key is broken; the model is right). The lane gives the mechanical flag in its own words and never claims a
    match of its own making."""
    s, build = served
    if not (build / "data" / "rv" / "r000186.json").exists():
        pytest.skip("dist/ has no round index for round 186")
    page = dump(url(s, round=186, q="gen:2410", s=1), width=1440, height=2000)
    clean(page)
    ls = {n.attrs.get("data-lane"): n for n in lanes(page.root)}
    lane = ls["def"].text()
    assert "differs from the key in form" in lane, lane[:400]
    assert "passed" in big(ls["def"])
    assert "matches the key" not in page.root.text()
    for word in ("false pass", "clear", "certainly wrong"):
        assert word not in lane.lower(), word


def test_thinking_open_and_find(served) -> None:
    s, build = served
    page = dump(url(s, round=183, q="dapo:12788", think=1, find="triangle"), width=1440, height=2400, budget_ms=15000)
    clean(page)
    boxes = page.root.find(lambda n: "lx-think" in n.classes)
    assert len(boxes) == 3, f"{len(boxes)} thinking boxes"
    assert all(b.first(lambda n: "rx-chunk" in n.classes) is not None for b in boxes)
    assert page.root.find(lambda n: n.tag == "mark" and "rx-n-find" in n.classes)


def test_switch_and_scroll_sync(served) -> None:
    s, build = served
    page = dump(url(s, round=183, q="dapo:12788", probe="switch"), width=1440, height=1600, budget_ms=15000)
    clean(page)
    got = probe(page)
    assert got["big"].startswith("10") and "failed" in got["big"], got
    assert "s=2" in got["search"], got
    page = dump(url(s, round=183, q="dapo:12788", think=1, probe="sync"), width=1440, height=1000, budget_ms=20000)
    clean(page)
    shares = probe(page)["shares"]
    assert len(shares) == 3 and all(x is not None and abs(x - 0.5) < 0.02 for x in shares), shares


def test_a_training_row_links_the_other_keys_it_holds(served) -> None:
    s, build = served
    ix = needs(build, 163)
    q = next(x for x in ix["questions"] if (x.get("file") or {}).get("rows") and ix["file"]["holds"].get(str(x["file"]["rows"][0]["row"])))
    page = dump(url(s, round=163, q=q["qid"], think=1), width=1440, height=1600, budget_ms=15000)
    clean(page)
    held = set(ix["file"]["holds"][str(q["file"]["rows"][0]["row"])]) - {q["qid"]}
    links = page.root.find(lambda n: n.tag == "a" and "rx-r-hold" in n.classes)
    assert links, "no other question's key is a link"
    assert all(any(f"q={h.replace(':', '%3A')}" in a.attrs.get("href", "") for h in held) for a in links)


def test_a_key_held_in_other_rows(served) -> None:
    s, build = served
    ix = needs(build, 163)
    q = next(x for x in ix["questions"] if (x.get("file") or {}).get("key_in_rows") and not x["file"].get("rows"))
    rows = q["file"]["key_in_rows"]
    page = dump(url(s, round=163, q=q["qid"]), width=1440, height=1600)
    clean(page)
    lane = {n.attrs.get("data-lane"): n for n in lanes(page.root)}["file"]
    assert f"Its key is in {len(rows)} rows of the file" in band(lane, "head").text()
    chips = lane.find(lambda n: n.tag == "button" and "lx-chip" in n.classes)
    assert len(chips) == len(rows) and chips[0].attrs.get("aria-pressed") == "true"
    assert lane.find(lambda n: "rx-r-passage" in n.classes) and lane.find(lambda n: "rx-r-pkey" in n.classes)


def test_final_answers_only(served) -> None:
    s, build = served
    r = next((ix["round"] for ix in (json.loads(p.read_text("utf-8")) for p in sorted((build / "data" / "rv").glob("r*.json"))) if ix.get("defender_text") == "final"), None)
    if r is None:
        pytest.skip("no round keeps final answers only")
    ix = index_of(build, r)
    q = next(x for x in ix["questions"] if any(a.get("a") for a in x.get("da", [])))
    page = dump(url(s, round=r, q=q["qid"]), width=1440, height=1400)
    clean(page)
    lane = {n.attrs.get("data-lane"): n for n in lanes(page.root)}["def"]
    assert "The text of this answer was not kept." in band(lane, "sol").text()
    assert band(lane, "fold").text() == ""


def test_dispose_stops_cleanly(served) -> None:
    s, build = served
    page = dump(url(s, round=183, q="dapo:12788", think=1, probe="dispose"), width=1440, height=1400, budget_ms=12000)
    clean(page)
    assert probe(page) == {"disposed": True}


def test_without_the_maths_renderer_the_source_shows(served_without_maths) -> None:
    s, build = served_without_maths
    page = dump(url(s, round=183, q="dapo:12788"), width=1440, height=1600)
    clean(page, allow=("katex.min.js", "404 (File not found)", "Failed to load resource"))
    assert not page.root.find(lambda n: n.tag == "math"), "maths drawn without the renderer"
    assert page.root.find(lambda n: "rx-src" in n.classes), "no formula shown as typed"
    assert "katex-error" not in page.dom
    assert big(lanes(page.root)[0]).startswith("7")


def ruled(build: Path) -> dict[str, tuple[int, str]]:
    """one (round, question id) per kind of key status the facts show, from the build's round indexes"""
    core = json.loads((build / "data" / "core.json").read_text("utf-8"))
    sus = {v["qid"]: v for v in ((core.get("judge") or {}).get("suspects") or []) if v.get("qid")}
    cw = {r["qid"] for r in core.get("consensus_wrong") or []}
    now_p = build / "data" / "questions_now.json"
    broken = json.loads(now_p.read_text("utf-8")).get("broken", {}) if now_p.exists() else {}
    out: dict[str, tuple[int, str]] = {}
    for path in sorted((build / "data" / "rv").glob("r*.json"), reverse=True):
        ix = json.loads(path.read_text("utf-8"))
        for q in ix.get("questions", []):
            v, qid = sus.get(q["qid"]), q["qid"]
            kind = None
            if qid in broken:
                kind = "broken"
            elif v and v.get("key_ruling") == "key_right":
                kind = "blind"
            elif v and v.get("status") == "agreed" and v.get("key_ruling") in ("key_wrong", "unclear"):
                kind = "fault"
            elif not v and qid in cw:
                kind = "pending"
            if kind and kind not in out:
                out[kind] = (ix["round"], qid)
        if len(out) == 4:
            break
    return out


@pytest.mark.parametrize("name", ["dist", "dist_fixture"])
def test_key_status_follows_the_blind_spot_rule(name: str) -> None:
    build = built(name)
    if not (build / "data" / "rv").is_dir():
        pytest.skip(f"{name}/ has no round indexes")
    cases = ruled(build)
    if not cases:
        pytest.skip(f"{name}/ has no ruled, removed or unchecked question in a round index")
    tmp = Path(tempfile.mkdtemp(prefix="lanes-rule-"))
    try:
        with Served(harness_root(build, tmp)) as srv:
            for kind, (r, qid) in cases.items():
                page = dump(url(srv, round=r, q=qid), width=1440, height=1200)
                clean(page)
                facts = page.root.first(lambda n: n.tag == "dl" and "lx-facts" in n.classes)
                assert facts is not None, (kind, r, qid)
                marks = facts.find(lambda n: "ui-state" in n.classes)
                text = facts.text()
                if kind == "fault":
                    assert marks and all(m.attrs.get("data-state") == "open" for m in marks), (kind, qid, text)
                else:
                    assert not marks, f"{kind} {qid} carries a state mark: {text}"
                if kind == "blind":
                    assert "the key is right" in text, text
                if kind == "pending":
                    assert "Not checked yet" in text, text
                if kind == "broken":
                    assert "removed as broken" in text, text
                for word in ("suspect", "false pass", "certainly wrong"):
                    assert word not in page.root.text().lower(), (kind, qid, word)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_phone_width_answer_strip(served) -> None:
    s, build = served
    page = dump(url(s, round=183, q="dapo:12788"), width=400, height=2400)
    clean(page)
    strip = page.root.first(lambda n: "lx-strip" in n.classes)
    assert strip is not None
    lines = strip.find(lambda n: "lx-sline" in n.classes)
    assert len(lines) == 6, [ln.text() for ln in lines]  # key, two answers, the winner, rewarded and penalised rows
    assert "Key" in lines[0].text() and "7" in lines[0].text()
    assert int(page.body.attrs.get("data-scrollw", "0")) <= 400, f"scroll width {page.body.attrs.get('data-scrollw')}"


def write_harness(path: str) -> None:
    Path(path).write_text(HARNESS, "utf-8")


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--harness":
        write_harness(sys.argv[2])
        print(f"wrote {sys.argv[2]}")
    else:
        print(__doc__)
