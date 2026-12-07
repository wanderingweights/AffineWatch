"""The fold-out "What crowned files train on, over time" on Progress (site/js/filemix.js), in a real (headless) browser.

Serves the working site/ over a build's data (or an altered copy of its core.json) with the helpers of
tests/test_exploits_progress_dom.py, and checks, with every number worked out here from core.json:

  * the fold-out is closed by default; opening it is kept in the browser (aw-fold-filemix) and comes back on the next load;
  * the topic panels, the Other measures panels, and Difficulty and "Miner-submitted questions since removed as broken"
    exactly when core.file_mix has them (the build's own, and a copy with a file_mix built to its contract); that share is
    taken among the miner-submitted questions of the file and of its test, and a file with none has no dot;
  * for the newest crowned round: the combinatorics share, the miner-submitted share and the share of questions the model
    got right less than half the time before, against the test, as the panels and the table view give them;
  * the closed line: "N crowned files, typically Q questions each." and the most one-sided measure that passes (the most
    files on one side, then the larger median difference); a measure passes when a two-sided sign test, its p multiplied by
    the number of measures compared, is below 0.05 (none passing: "No measure differs from the test in a consistent
    direction."); inside the fold-out, every passing measure, at most four, in that order, and the caution only when the
    miner-submitted measure and another one pass; "How it is measured" gives the removals sentence only with core.removals;
  * the topics: by default the main topics and "Other topics" (counts folded, then shares; its test line the same way),
    with one caption naming what "Other topics" holds; "All topics" shows every topic, is stored (aw-topics-all, shared
    with every chart of topics over time) only on that click, and comes back on the next load; the reading compares every
    topic in both views, so the closed line and the list do not change;
  * a file's share is what the file holds: plain dots, no range;
  * without core.judge the topics are left out and the page has no error; at 400 px nothing scrolls sideways.
"""

from __future__ import annotations

import copy
import math
import statistics
from decimal import ROUND_HALF_UP, Decimal
from math import comb
from pathlib import Path

import pytest

from tests.test_exploits_progress_dom import SHELL, Q, harness, run_harness, site_root
from tests.test_pages_dom import Served, built, dump, load_core

BUILDS = ("dist", "dist_fixture")
MAIN_TOPICS = ["combinatorics", "geometry", "algebra", "number_theory"]  # site/js/topics.js
LEVELS = [("school", "School"), ("competition", "Competition"), ("olympiad", "Olympiad"), ("advanced", "Advanced")]

pytestmark = pytest.mark.skipif(not SHELL.exists(), reason="headless shell not installed")

LOOK = """
    const fold = () => d.querySelector("details#filemix"); // the block's fold-out on Progress (foldset.js)
    const look = () => ({
      open: fold() ? fold().open : null,
      line: d.querySelector(".pg-fm .rv-fo-read")?.textContent ?? null,
      groups: [...d.querySelectorAll(".pg-fm .pg-bm-sub")].map((x) => x.textContent),
      panels: [...d.querySelectorAll(".pg-fm .pg-fm-panel")].map((p) => ({ id: p.dataset.panel, l1: p.querySelector(".pg-bm-l1")?.textContent, l2: p.querySelector(".pg-bm-l2")?.textContent, svg: Boolean(p.querySelector("svg")) })),
      found: [...d.querySelectorAll(".pg-fm .pg-fm-found li")].map((x) => x.textContent),
      caution: d.querySelector(".pg-fm .pg-fm-caution")?.textContent ?? null,
      how: d.querySelector(".pg-fm .ui-how-t")?.textContent ?? null,
      other: d.querySelector(".pg-fm .pg-fm-other")?.textContent ?? null,
      ranges: [...d.querySelectorAll('.pg-fm svg line[stroke-linecap="round"]')].filter((l) => l.getAttribute("x1") === l.getAttribute("x2")).length,
      legend: d.querySelector(".pg-fm .pg-fm-body > .ui-legend")?.textContent ?? null,
      errors: d.querySelectorAll(".sec-error").length,
    });
"""
OPEN = LOOK + """
    out.first = look();
    d.querySelector("details#filemix > summary").click();
    await sleep(400);
    out.opened = look();
    out.stored = localStorage.getItem("aw-fold-filemix");
    for (const t of d.querySelectorAll(".pg-fm .pg-tv")) t.open = true;
    await sleep(300);
    out.tables = [...d.querySelectorAll(".pg-fm .pg-tv table")].map((t) => ({
      heads: [...t.querySelectorAll("thead th")].map((th) => th.textContent),
      first: [...(t.querySelector("tbody tr")?.querySelectorAll("td") || [])].map((td) => td.textContent),
    }));
"""
KEPT = LOOK + "    out.first = look();"
TOPICS = LOOK + """
    out.first = look();
    out.firstStored = localStorage.getItem("aw-topics-all");
    d.querySelector('.pg-fm .pg-fm-gh button[data-value="all"]').click();
    await sleep(700);
    out.all = look();
    out.stored = localStorage.getItem("aw-topics-all");
    d.querySelector('.pg-fm .pg-fm-gh button[data-value="short"]').click();
    await sleep(700);
    out.back = look();
    out.storedBack = localStorage.getItem("aw-topics-all");
"""
WIDTH = LOOK + """
    out.first = look();
    out.scroll = Math.max(d.documentElement.scrollWidth, d.body.scrollWidth);
    out.width = d.documentElement.clientWidth;
"""


# ---------------------------------------------------------------------------------------------------------------
# the data, worked out here


def fixed(x: float, d: int) -> str:
    """Number.prototype.toFixed: the exact binary value, a tie rounded up (Python's format takes a tie to even)."""
    return str(Decimal(x).quantize(Decimal(1).scaleb(-d), rounding=ROUND_HALF_UP))


def share(p: float) -> str:
    """share() of filemix.js: 0%, 6.7%, 31%"""
    return "0%" if p == 0 else f"{fixed(p * 100, 1)}%" if p < 0.1 else f"{fixed(p * 100, 0)}%"


def js_round(x: float) -> int:
    return math.floor(x + 0.5)


def signed1(v: float) -> str:
    t = f"{abs(v):.1f}"
    return ("" if float(t) == 0 else "+" if v > 0 else "−") + t


def fresh_range(core: dict) -> tuple[int, int]:
    """the rounds a fresh reader of Progress reads (range.js "last30"): the last 30 of the build"""
    axis = sorted({r["round"] for r in core["rounds"]})
    return axis[max(0, len(axis) - 30)], axis[-1]


def shown_batches(core: dict) -> list[dict]:
    """the crowned files the block reads: those of a fresh reader's range"""
    lo, hi = fresh_range(core)
    return [b for b in core.get("batches") or [] if lo <= b["round"] <= hi]


def model(core: dict) -> dict:
    """Every share measure with a test line, in the page's order, as [(file share, test share)] per crowned file of the range."""
    batches = sorted(shown_batches(core), key=lambda b: b["round"])
    crowned = {b["round"] for b in batches}
    measures = []  # (id, label, subject, phrase, pairs): the list line's label, the closed line's words
    topics = []
    t = (core.get("judge") or {}).get("topics") or {}
    rounds = [r for r in t.get("rounds") or [] if r["round"] in crowned and r.get("train")]
    for tid in t.get("order") or []:
        if not rounds:
            break
        if not any(r["train"].get(tid, 0) > 0 or r.get("test", {}).get(tid, 0) > 0 for r in rounds):
            continue
        name = (t.get("labels") or {}).get(tid, tid)
        pairs = [(r["train"].get(tid, 0) / sum(r["train"].values()), r["test"].get(tid, 0) / sum(r["test"].values())) for r in rounds if sum(r["train"].values()) and sum(r.get("test", {}).values())]
        topics.append(tid)
        measures.append((f"topic:{tid}", f"{name} questions", "the questions", f"are {name.lower()} questions", pairs))
    fm = sorted((r for r in core.get("file_mix") or [] if r["round"] in crowned and r.get("file") and r.get("test")), key=lambda r: r["round"])
    tagged = [r for r in fm if (r["file"].get("tagged") or 0) > 0 and r["file"].get("difficulty")]
    if tagged:
        for lid, name in LEVELS:
            pairs = [(r["file"]["difficulty"].get(lid, 0) / r["file"]["tagged"], r["test"]["difficulty"].get(lid, 0) / r["test"]["tagged"]) for r in tagged if r["test"].get("difficulty") and r["test"].get("tagged")]
            measures.append((f"level:{lid}", f"{name}-level questions", "the questions", f"are {name.lower()}-level", pairs))
    mix = [b for b in batches if sum((b.get("mix") or {}).values())]
    if mix:
        measures.append(("miner", "Miner-submitted questions", "the questions", "are miner-submitted", [(b["mix"].get("miner", 0) / sum(b["mix"].values()), b["mix_test"].get("miner", 0) / sum(b["mix_test"].values())) for b in mix if sum((b.get("mix_test") or {}).values())]))
    hist = [b for b in batches if sum(b.get("solve_rate_hist") or [])]
    under = lambda h: sum(h[:5]) / sum(h)
    if hist:
        measures.append(("under_half", "Questions the model got right less than half the time before", "the questions", "are ones the model got right less than half the time before", [(under(b["solve_rate_hist"]), under(b["solve_rate_hist_test"])) for b in hist if sum(b.get("solve_rate_hist_test") or [])]))
    # removed as broken since, as a share of the miner-submitted questions of the file and of its test; none: no dot
    by_round = {b["round"]: b for b in batches}
    miner = lambda mix: (mix or {}).get("miner", 0)  # noqa: E731
    broken = [r for r in fm if r["round"] in by_round and r["file"].get("broken") is not None and 0 < miner(by_round[r["round"]].get("mix")) >= r["file"]["broken"]]
    if broken:
        pairs = []
        for r in broken:
            b = by_round[r["round"]]
            if r["test"].get("broken") is not None and 0 < miner(b.get("mix_test")) >= r["test"]["broken"]:
                pairs.append((r["file"]["broken"] / miner(b["mix"]), r["test"]["broken"] / miner(b["mix_test"])))
        measures.append(("broken", "Miner-submitted questions since removed as broken", "the miner-submitted questions", "have been removed as broken since", pairs))
    others = 2 + bool(mix) + bool(hist) + bool(broken)  # answer length and guessing are always there with batches
    return {"batches": batches, "topics": topics, "levels": bool(tagged), "broken": bool(broken), "measures": measures, "others": others}


def passing(core: dict) -> tuple[str, list[dict] | None]:
    """the head of the closed line, and the measures that pass (p times the number compared below 0.05), the most one-sided
    first: the most files on one side, then the larger median difference; None when there is nothing to compare"""
    m = model(core)
    files = m["batches"]
    head = f"{len(files)} crowned files, typically {js_round(statistics.median(b['n_prompts'] for b in files)):,} questions each."
    comps = []
    for mid, label, subject, phrase, pairs in m["measures"]:
        d = [a - b for a, b in pairs]
        if not d:
            continue
        up, dn = sum(x > 0 for x in d), sum(x < 0 for x in d)
        n, k = up + dn, max(up, dn)
        p = min(1.0, 2 * sum(comb(n, i) for i in range(k, n + 1)) / 2**n) if n else 1.0
        comps.append({"id": mid, "label": label, "subject": subject, "phrase": phrase, "p": p, "k": k, "n": n, "med": statistics.median(d), "more": up >= dn, "files": len(d)})
    if not comps:
        return head, None
    ok = sorted((c for c in comps if min(1.0, c["p"] * len(comps)) < 0.05), key=lambda c: (-c["k"], -abs(c["med"])))
    # whether any measure could pass at all with these files: its most one-sided split, adjusted, under 0.05
    could = any(c["n"] > 0 and min(1.0, 2 * 0.5 ** c["n"] * len(comps)) < 0.05 for c in comps)
    return head, (ok if ok or could else "few")


def reading(core: dict) -> str:
    head, ok = passing(core)
    if ok is None:
        return head
    if ok == "few":
        return f"{head} Too few crowned files in this range to tell whether any measure differs from the test."
    if not ok:
        return f"{head} No measure differs from the test in a consistent direction."
    c = ok[0]
    return (f"{head} In {c['k']} of {c['files']} files, {'more' if c['more'] else 'fewer'} of {c['subject']} {c['phrase']} than in the "
            f"test (median {signed1(c['med'] * 100)} points).")


def found_lines(core: dict) -> list[str]:
    """the list inside the fold-out: "Miner-submitted questions: more than in the test in 24 of 27 files, median +13.6 points." """
    _, ok = passing(core)
    ok = ok if isinstance(ok, list) else []
    return [f"{c['label']}: {'more' if c['more'] else 'fewer'} than in the test in {c['k']} of {c['files']} files, median {signed1(c['med'] * 100)} points."
            for c in (ok or [])[:4]]


def caution(core: dict) -> str | None:
    """under the list, when the miner-submitted line and another one are listed: the lines over all of a file's questions that
    may follow from it, then that no line shows intent"""
    _, ok = passing(core)
    listed = (ok if isinstance(ok, list) else [])[:4]
    if len(listed) < 2 or not any(c["id"] == "miner" for c in listed):
        return None
    kind = lambda i: "topics" if i.startswith("topic:") else "difficulty" if i.startswith("level:") else "earlier pass rates" if i == "under_half" else None  # noqa: E731
    follow = [c for c in listed if kind(c["id"])]
    kinds = list(dict.fromkeys(kind(c["id"]) for c in follow))
    words = kinds[0] if len(kinds) == 1 else f"{', '.join(kinds[:-1])} and {kinds[-1]}" if kinds else ""
    shared = (f"{'The line on' if len(follow) == 1 else 'The lines on'} {words} may share a cause with the miner-submitted one: a file with more "
              f"miner-submitted questions than its test also takes on whatever mix of {words} those questions have. ") if follow else ""
    return f"{shared}None of these lines shows intent."


REMOVALS = [  # core.removals as the pipeline gives it, totalling 4,211 miner-submitted of 4,238
    {"date": "2026-11-01", "removed": 4000, "by_source": {"miner": 3990, "original": 10}},
    {"date": "2026-11-20", "removed": 238, "by_source": {"miner": 221, "original": 12, "screened": 5}},
]
REMOVALS_WORDS = "removed as broken so far"


def removals_line(core: dict) -> str:
    """the reason the broken share is taken among the miner-submitted questions, with core.removals' numbers; "" without them
    or when fewer than 60% of the removed questions are miner-submitted"""
    rows = [r for r in core.get("removals") or [] if isinstance(r.get("by_source"), dict)]
    total = sum(v for r in rows for v in r["by_source"].values() if isinstance(v, (int, float)))
    miner = sum(r["by_source"].get("miner", 0) for r in rows)
    if not total or miner / total < 0.6:
        return ""
    return f"{'Nearly all' if miner / total >= 0.9 else 'Most'} of the questions {REMOVALS_WORDS} are miner-submitted ({miner:,} of {total:,})"


def check_how(how: str, core: dict) -> None:
    want = removals_line(core)
    assert (want in how) if want else (REMOVALS_WORDS not in how), (want, how)


def topic_rounds(core: dict) -> tuple[dict, list[dict]]:
    t = (core.get("judge") or {}).get("topics") or {}
    crowned = {b["round"] for b in shown_batches(core)}
    return t, [r for r in t.get("rounds") or [] if r["round"] in crowned and r.get("train")]


def shown_topics(core: dict, every: bool) -> list[str]:
    """the topic panels: every topic with data, or the main ones and "Other topics" (counts folded) when it has data"""
    m = model(core)
    if every:
        return [f"topic:{x}" for x in m["topics"]]
    t, rounds = topic_rounds(core)
    order = t.get("order") or []
    rest = [x for x in order if x not in MAIN_TOPICS]
    ids = [x for x in order if x in MAIN_TOPICS] + (["other"] if rest else [])

    def has(x: str) -> bool:
        keys = rest if x == "other" else [x]
        return any(sum(r["train"].get(k, 0) for k in keys) > 0 or sum((r.get("test") or {}).get(k, 0) for k in keys) > 0 for r in rounds)

    return [f"topic:{x}" for x in ids if has(x)]


def other_note(core: dict) -> str:
    t, _ = topic_rounds(core)
    labels = t.get("labels") or {}
    rest = [x for x in t.get("order") or [] if x not in MAIN_TOPICS]
    return f"Other topics: {', '.join((labels.get(x) or x).lower() for x in rest)}." if rest else ""


def with_file_mix(core: dict) -> dict:
    """A copy with core.file_mix built to its contract: difficulty counts over tagged questions, and broken ones."""
    out = copy.deepcopy(core)
    rows = []
    for i, b in enumerate(sorted(out["batches"], key=lambda b: b["round"])):
        n = b["n_prompts"]
        tagged = n - (i % 3)
        file_d = {"school": tagged // 4, "competition": tagged // 3, "olympiad": tagged - tagged // 4 - tagged // 3 - tagged // 10, "advanced": tagged // 10}
        rows.append({"round": b["round"], "uid": b["uid"],
                     "file": {"n": n, "tagged": tagged, "difficulty": file_d, "broken": i % 4},
                     "test": {"n": 2000, "tagged": 1990, "difficulty": {"school": 540, "competition": 860, "olympiad": 470, "advanced": 120}, "broken": 30}})
    out["file_mix"] = rows
    return out


# ---------------------------------------------------------------------------------------------------------------
# the tests


@pytest.mark.parametrize("name", BUILDS)
def test_the_fold_out(name: str, tmp_path: Path) -> None:
    build = built(name)
    core = load_core(build)
    if not core.get("batches"):
        pytest.skip("no crowned file in this build")
    m = model(core)
    root = site_root(tmp_path, build)
    with Served(root) as s:
        out = run_harness(s, harness(root, "fm", "progress", OPEN))
        kept = run_harness(s, harness(root, "fmkept", "progress", KEPT, pre='localStorage.setItem("aw-fold-filemix", "open");'))
    first, opened = out["first"], out["opened"]
    assert first["errors"] == 0 and first["open"] is False, "the fold-out is not closed by default"
    assert opened["open"] is True and out["stored"] == "open", "opening it is not kept"
    assert opened["found"] == found_lines(core), (opened["found"], found_lines(core))
    assert opened["caution"] == caution(core), (opened["caution"], caution(core))
    check_how(opened["how"], core)
    assert kept["first"]["open"] is True, "the kept choice did not come back"
    assert first["line"] == reading(core), f"{first['line']!r} != {reading(core)!r}"

    # the panels: the main topics and "Other topics" by default, then difficulty and the other measures as file_mix has them
    ids = [p["id"] for p in opened["panels"]]
    short = shown_topics(core, False)
    assert ids[: len(short)] == short, (ids, short)
    assert opened["other"] == (other_note(core) if "topic:other" in short else None), opened["other"]
    levels = [i for i in ids if i.startswith("level:")]
    assert levels == ([f"level:{lid}" for lid, _ in LEVELS] if m["levels"] else []), levels
    assert ("broken" in ids) == m["broken"], "the since-removed panel does not follow core.file_mix"
    assert len(ids) == len(short) + len(levels) + m["others"], ids
    assert all(p["svg"] for p in opened["panels"]), "a panel left undrawn"
    assert opened["ranges"] == 0 and "range" not in opened["legend"], "a range drawn on a file's share: it is what the file holds"
    want_groups = (["Topics"] if m["topics"] else []) + (["Difficulty"] if m["levels"] else []) + ["Other measures"]
    assert opened["groups"] == want_groups

    # three values of the newest crowned round, in the panel heads (file, then "test ...") and in the table views
    b = m["batches"][-1]
    by = {p["id"]: p for p in opened["panels"]}
    miner = (b["mix"]["miner"] / sum(b["mix"].values()), b["mix_test"]["miner"] / sum(b["mix_test"].values()))
    under = (sum(b["solve_rate_hist"][:5]) / sum(b["solve_rate_hist"]), sum(b["solve_rate_hist_test"][:5]) / sum(b["solve_rate_hist_test"]))
    checks = [("miner", miner), ("under_half", under)]
    t = (core.get("judge") or {}).get("topics") or {}
    newest = max((r for r in t.get("rounds") or [] if r["round"] == b["round"] and r.get("train")), key=lambda r: r["round"], default=None)
    if newest and "topic:combinatorics" in by:
        checks.append(("topic:combinatorics", (newest["train"].get("combinatorics", 0) / sum(newest["train"].values()), newest["test"].get("combinatorics", 0) / sum(newest["test"].values()))))
    if newest and "topic:other" in by:  # folded counts, then the share of all the round's tagged questions
        rest = [x for x in t.get("order") or [] if x not in MAIN_TOPICS]
        fold = lambda c: sum(c.get(x, 0) for x in rest) / sum(c.values())  # noqa: E731
        checks.append(("topic:other", (fold(newest["train"]), fold(newest["test"]))))
    for pid, (f, tt) in checks:
        assert by[pid]["l1"].endswith(f" · {share(f)}"), (pid, by[pid]["l1"], share(f))
        assert by[pid]["l2"] == f"test {share(tt)}", (pid, by[pid]["l2"], share(tt))
    cells = {}
    for tb in out["tables"]:
        for head, value in zip(tb["heads"], tb["first"]):
            cells[head] = value
    assert tb and all(t2["first"][0] == str(b["round"]) for t2 in out["tables"]), "the tables do not open on the newest round"
    assert cells["Miner-submitted questions"] == f"{fixed(miner[0] * 100, 1)} ({fixed(miner[1] * 100, 1)})"
    assert cells["Questions the model got right less than half the time before"] == f"{fixed(under[0] * 100, 1)} ({fixed(under[1] * 100, 1)})"


@pytest.mark.parametrize("name", BUILDS)
def test_main_topics_or_all_topics(name: str, tmp_path: Path) -> None:
    build = built(name)
    core = load_core(build)
    if not shown_topics(core, True):
        pytest.skip("no topic panels in this build")
    root = site_root(tmp_path, build)
    opened = 'localStorage.setItem("aw-fold-filemix", "open");'
    with Served(root) as s:
        out = run_harness(s, harness(root, "fmt", "progress", TOPICS, pre=opened))
        kept = run_harness(s, harness(root, "fmtk", "progress", KEPT, pre=opened + 'localStorage.setItem("aw-topics-all", "all");'))
    topics = lambda look: [p["id"] for p in look["panels"] if p["id"].startswith("topic:")]  # noqa: E731
    first, every, back = out["first"], out["all"], out["back"]
    assert out["firstStored"] is None, "the choice was stored before any click"
    assert topics(first) == shown_topics(core, False) and topics(back) == shown_topics(core, False)
    assert topics(every) == shown_topics(core, True) and every["other"] is None
    assert all(p["svg"] for p in every["panels"]), "a panel left undrawn"
    assert out["stored"] == "all" and out["storedBack"] == "short"
    assert kept["first"]["open"] is True and topics(kept["first"]) == shown_topics(core, True), "the stored choice did not come back"
    # the reading compares every topic in both views
    assert first["line"] == every["line"] == back["line"] == reading(core)
    assert first["found"] == every["found"] == found_lines(core)


@pytest.mark.parametrize("name", BUILDS)
def test_with_file_mix_and_without_judge(name: str, tmp_path: Path) -> None:
    build = built(name)
    core = load_core(build)
    if not core.get("batches"):
        pytest.skip("no crowned file in this build")
    rich = with_file_mix(core)
    rich["removals"] = REMOVALS
    bare = copy.deepcopy(core)
    bare["judge"] = None
    bare.pop("file_mix", None)
    bare.pop("removals", None)
    got = {}
    for key, c in (("rich", rich), ("bare", bare)):
        root = site_root(tmp_path / key, build, c)
        with Served(root) as s:
            got[key] = run_harness(s, harness(root, "fm", "progress", KEPT, pre='localStorage.setItem("aw-fold-filemix", "open");'))["first"]
    r, b = got["rich"], got["bare"]
    m = model(rich)
    assert r["errors"] == 0 and b["errors"] == 0
    assert r["groups"] == (["Topics"] if m["topics"] else []) + ["Difficulty", "Other measures"]
    ids = [p["id"] for p in r["panels"]]
    assert [i for i in ids if i.startswith("level:")] == [f"level:{lid}" for lid, _ in LEVELS] and "broken" in ids
    assert r["line"] == reading(rich), f"{r['line']!r} != {reading(rich)!r}"
    assert r["found"] == found_lines(rich), (r["found"], found_lines(rich))
    assert r["caution"] == caution(rich), (r["caution"], caution(rich))
    assert "Nearly all of the questions removed as broken so far are miner-submitted (4,211 of 4,238)" in r["how"], r["how"]
    check_how(b["how"], bare)
    assert REMOVALS_WORDS not in b["how"]
    assert b["groups"] == ["Other measures"] and not any(p["id"].startswith("topic:") for p in b["panels"])
    assert b["line"] == reading(bare), f"{b['line']!r} != {reading(bare)!r}"


@pytest.mark.parametrize("name", BUILDS)
def test_no_sideways_scroll_at_400px_with_it_open(name: str, tmp_path: Path) -> None:
    build = built(name)
    root = site_root(tmp_path, build)
    with Served(root) as s:
        out = run_harness(s, harness(root, "fmw", "progress", WIDTH, width=400, pre='localStorage.setItem("aw-fold-filemix", "open");'))
    assert out["first"]["open"] in (True, None)
    assert out["scroll"] <= out["width"], f"the page scrolls sideways at 400 px: {out['scroll']} > {out['width']}"
