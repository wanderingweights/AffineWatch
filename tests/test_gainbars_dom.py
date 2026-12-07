"""The round page's single-round charts (site/js/gainbars.js) on a harness page, in a real (headless) browser.

The harness serves the live ``site/`` and draws gainBars for a set of rounds whose numbers the test knows (round 183's gain,
round 163's off-scale gain, a loss, a round without an estimate of chance, a round without a crown bar, a capped loss) and
classBar for two rounds (one with a class of zero questions), in the light theme and the dark one, at 1440 and at 400 px:

  * gainBars draws three rows, sure, unsure and total, each with its name, its bar and its value ("+1.5 points"), "no
    estimate" where a value is missing; one thin crown-bar marker where the round has a bar, named in the key above (not
    on the plot); a value beyond the fixed scale (±3 points, or the bar plus a point) is a bar cut at the edge with a small
    triangle, and its value is still in the value column;
  * classBar draws one 100% bar, a part per class with questions, in the order won, lost, unsure, same, with a key above;
  * no two text boxes inside a chart overlap, and none leaves it, at either width (the boxes are measured in the browser).
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from tests.test_pages_dom import SHELL, Page, Served, dump

ROOT = Path(__file__).resolve().parent.parent
SITE = ROOT / "site"
MINUS = "−"

pytestmark = pytest.mark.skipif(not SHELL.exists(), reason="headless shell not installed")

GAINS = {
    "r183": {"sure": 0.01514, "unsure": 0.00412, "total": 0.01926, "bar": 0.0159, "who": "winner uid 702"},
    "r163": {"sure": 0.143, "unsure": 0.127, "total": 0.2699, "bar": 0.0185, "who": "winner uid 690"},
    "loss": {"sure": -0.021, "unsure": 0.004, "total": -0.017, "bar": 0.016, "who": "best entry uid 12"},
    "nochance": {"sure": None, "unsure": None, "total": 0.012, "bar": 0.016, "who": None},
    "nobar": {"sure": 0.01, "unsure": 0.002, "total": 0.012, "bar": None, "who": None},
    "deep": {"sure": -0.05, "unsure": -0.01, "total": -0.06, "bar": 0.024, "who": None},
}
CLASSES = {
    "c183": {"won": 178, "lost": 176, "unsure": 730, "same": 916, "unit": "count"},
    "czero": {"won": 0, "lost": 3, "unsure": 10, "same": 1987, "unit": "percent"},
}

HARNESS = """<!doctype html>
<html lang="en" data-theme="__THEME__"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<link rel="stylesheet" href="styles.css"><link rel="stylesheet" href="css/gainrounds.css">
<script src="vendor/d3.min.js"></script></head>
<body style="padding: 16px; background: var(--page)"><main id="cases"></main>
<script type="module">
import { gainBars, classBar } from "./js/gainbars.js";
const GAINS = __GAINS__;
const CLASSES = __CLASSES__;
const root = document.documentElement;
const host = document.getElementById("cases");
const boxOf = (n) => { const b = n.getBoundingClientRect(); return { x0: b.left, x1: b.right, y0: b.top, y1: b.bottom }; };
const hit = (a, b) => a.x0 < b.x1 - 0.5 && b.x0 < a.x1 - 0.5 && a.y0 < b.y1 - 0.5 && b.y0 < a.y1 - 0.5;
function check(svg) {
  const s = boxOf(svg);
  const texts = [...svg.querySelectorAll("text")].map((t) => ({ text: t.textContent, ...boxOf(t) }));
  const overlaps = [];
  for (let i = 0; i < texts.length; i++) for (let j = i + 1; j < texts.length; j++) if (hit(texts[i], texts[j])) overlaps.push([texts[i].text, texts[j].text]);
  const outside = texts.filter((t) => t.x0 < s.x0 - 0.5 || t.x1 > s.x1 + 0.5 || t.y0 < s.y0 - 0.5 || t.y1 > s.y1 + 0.5).map((t) => t.text);
  return { overlaps, outside, width: s.x1 - s.x0 };
}
const out = {};
try {
  for (const [id, v] of Object.entries(GAINS)) {
    const box = host.appendChild(document.createElement("section"));
    box.id = id;
    box.style.margin = "0 0 32px";
    gainBars(box, v);
    const svg = box.querySelector("svg.gb-svg");
    out[id] = {
      key: [...box.querySelectorAll(".gb-key .ui-key")].map((k) => k.textContent.trim()),
      rows: [...svg.querySelectorAll(".gb-row")].map((g) => ({ row: g.dataset.row, v: g.dataset.v === "" ? null : Number(g.dataset.v), name: g.querySelector(".gb-name")?.textContent ?? null, value: g.querySelector(".gb-val")?.textContent ?? null, bar: !!g.querySelector(".gb-bar"), cap: !!g.querySelector(".gb-cap"), capped: g.dataset.capped === "1" })),
      marker: svg.querySelector(".gb-marker") ? Number(svg.querySelector(".gb-marker").dataset.v) : null,
      ticks: [...svg.querySelectorAll("text[data-tick]")].map((t) => t.textContent),
      ...check(svg),
    };
  }
  for (const [id, v] of Object.entries(CLASSES)) {
    const box = host.appendChild(document.createElement("section"));
    box.id = id;
    box.style.margin = "0 0 32px";
    classBar(box, v);
    const svg = box.querySelector("svg.gb-svg");
    out[id] = {
      key: [...box.querySelectorAll(".gb-key .ui-key")].map((k) => k.textContent.trim()),
      parts: [...svg.querySelectorAll(".gb-part")].map((g) => ({ part: g.dataset.part, count: Number(g.dataset.count), w: g.querySelector("rect").getBoundingClientRect().width, x: g.querySelector("rect").getBoundingClientRect().left })),
      ...check(svg),
    };
  }
} catch (e) {
  root.setAttribute("data-error", String((e && e.stack) || e));
}
root.setAttribute("data-result", JSON.stringify(out));
root.setAttribute("data-innerw", String(window.innerWidth));
root.setAttribute("data-scrollw", String(root.scrollWidth));
</script></body></html>
"""


def harness(theme: str) -> str:
    return HARNESS.replace("__THEME__", theme).replace("__GAINS__", json.dumps(GAINS)).replace("__CLASSES__", json.dumps(CLASSES))


@pytest.fixture(scope="module")
def pages() -> dict[tuple[str, int], Page]:
    with Served(SITE, pages={"/gb-light.html": harness("light"), "/gb-dark.html": harness("dark")}) as s:
        base = f"http://127.0.0.1:{s.server.server_address[1]}"
        return {(theme, w): dump(f"{base}/gb-{theme}.html", w, 2400, 6000) for theme in ("light", "dark") for w in (1440, 400)}


def result(page: Page) -> dict:
    h = page.root.first(lambda n: n.tag == "html")
    assert h is not None
    assert not h.attrs.get("data-error"), h.attrs.get("data-error")
    return json.loads(h.attrs["data-result"])


def signed(v: float, d: int = 1) -> str:
    t = f"{abs(v):.{d}f}"
    return f"{'' if float(t) == 0 else '+' if v > 0 else MINUS}{t}"


def scale(bar: float | None) -> float:
    return max(3.0, math.ceil((abs(bar) * 100 + 1) * 2) / 2) if bar is not None else 3.0


def test_the_pages_draw_without_errors(pages) -> None:
    errs = [f"{k}: {e}" for k, p in pages.items() for e in p.errors()]
    assert not errs, "\n".join(errs)


@pytest.mark.parametrize("case", list(GAINS))
def test_three_rows_with_their_values_the_marker_and_the_cap(pages, case: str) -> None:
    want = GAINS[case]
    S = scale(want["bar"])
    for (theme, w), page in pages.items():
        got = result(page)[case]
        assert [r["row"] for r in got["rows"]] == ["sure", "unsure", "total"], (theme, w)
        assert [r["name"] for r in got["rows"]] == ["sure", "unsure", "total"], (theme, w)
        for r in got["rows"]:
            v = want[r["row"]]
            if v is None:
                assert r["value"] == "no estimate" and not r["bar"] and r["v"] is None, (theme, w, r)
                continue
            assert r["v"] == pytest.approx(v * 100), (theme, w, r)
            assert r["value"] == f"{signed(v * 100)} points", (theme, w, r)
            assert r["bar"], (theme, w, r)
            beyond = abs(v * 100) > S
            assert r["capped"] is beyond and r["cap"] is beyond, (theme, w, r, S)
        if want["bar"] is None:
            assert got["marker"] is None and got["key"] == [], (theme, w)
        else:
            assert got["marker"] == pytest.approx(want["bar"] * 100), (theme, w)
            assert got["key"] == ["crown bar"], (theme, w)
        last = f"{signed(S, 0) if float(S).is_integer() else signed(S)} points"
        assert got["ticks"] == [f"{MINUS}{last.removeprefix('+').removesuffix(' points')}", "0", last], (theme, w, got["ticks"])


def test_round_163_is_capped_with_its_value(pages) -> None:
    for key, page in pages.items():
        total = next(r for r in result(page)["r163"]["rows"] if r["row"] == "total")
        assert total["capped"] and total["cap"] and total["value"] == "+27.0 points", (key, total)


@pytest.mark.parametrize("case", list(CLASSES))
def test_one_bar_of_the_classes(pages, case: str) -> None:
    want = CLASSES[case]
    n = sum(want[k] for k in ("won", "lost", "unsure", "same"))
    for key, page in pages.items():
        got = result(page)[case]
        assert got["key"] == ["won", "lost", "unsure", "same"], key
        parts = [p for p in got["parts"]]
        assert [p["part"] for p in parts] == [k for k in ("won", "lost", "unsure", "same") if want[k] > 0], key
        assert sum(p["count"] for p in parts) == n
        xs = [p["x"] for p in parts]
        assert xs == sorted(xs), key
        widths = {p["part"]: p["w"] for p in parts}
        whole = sum(widths.values())
        for k, w in widths.items():
            assert w / whole == pytest.approx(want[k] / n, abs=0.02), (key, k)


def test_no_text_overlaps_or_leaves_its_chart(pages) -> None:
    errs = []
    for (theme, w), page in pages.items():
        for case, got in result(page).items():
            errs += [f"{theme} {w} {case}: {a!r} overlaps {b!r}" for a, b in got["overlaps"]]
            errs += [f"{theme} {w} {case}: {t!r} leaves the chart" for t in got["outside"]]
        a = page.root.first(lambda n: n.tag == "html").attrs
        if int(a["data-scrollw"]) > int(a["data-innerw"]):
            errs.append(f"{theme} {w}: the page is {a['data-scrollw']} px wide")
    assert not errs, "\n".join(errs)


def test_roomy_at_both_widths(pages) -> None:
    """at least about 560 px wide where the page allows; never wider than the page"""
    for (theme, w), page in pages.items():
        got = result(page)["r183"]
        if w >= 1440:
            assert got["width"] >= 560, (theme, w, got["width"])
        else:
            assert got["width"] <= w - 32 + 0.5, (theme, w, got["width"])
