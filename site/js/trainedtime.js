// trainedtime.js - "Questions trained on before" on the Progress page, after "Where the gain came from": does the defending
// model keep what crowned files trained it on, does that fade, and does a challenger gain more on trained questions than on
// untrained ones. Contract: render(mount, core, ctx), idempotent, clears mount itself, never throws; with no data the mount
// stays empty and takes no room.
//
// A test question's count in a round is the number of crowned files merged into the model defending that round that trained on
// it (the pipeline's count; only the files of crowns since the first round of the data are kept, so "never" means by no such
// file); the challenger's own file is kept apart. Recency: rounds since the last such file (1 to 5, 6 to 20, 21 or more).
//
// Top to bottom (the house rule throughout: a key above each chart, values in the reading line and the hover, nothing
// printed on the marks, no arrows or leader lines):
//   "About these figures" (times trained, "with a record", lift, the challenger), then pooled figures (they claim a general
//   effect, so they carry 95% ranges), on the questions WITH A RECORD from before (paired): a question the defending model
//   meets for the first time has none and passes far more often, so it would flatter a group:
//     Does training stick?   "Test questions, grouped by how many times earlier winners had trained on them": per times
//                            trained (once, twice; three or more when at least THIN paired question-rounds back it), the
//                            defending model's pass rate on the same questions before their first training (an open ring)
//                            and now (a filled dot), from trained_times[].paired (never a difference of rates over different
//                            questions); the never-trained questions' paired rate now as a faint dashed line
//     Does training fade?    "Test questions, grouped by how long ago an earlier winner last trained on them": the lift by
//                            rounds since the last training (1 to 5, 6 to 20, 21 or more) as dots with 95% ranges, the
//                            never-trained questions as the dashed zero line with their own small lift at its end; the answer
//                            "Trained questions stay about +4 points up, with no measurable fade after 21 or more rounds"
//                            only when the three ranges overlap, else which differ; every times x recency cell is in its
//                            table view only
//     Challenger on trained vs untrained   by times trained before (0, 1, 2, 3+), the defending model's paired.now and the
//                            challenger's paired.challenger (its dots only when the data has it, never challenger_rate); the
//                            reading compares the challenger's gain (the bucket's gain) on untrained questions with its gain
//                            on trained ones (times -3) against two standard errors of the difference
//     under each tick the question-rounds behind it ("n = 17,492 question-rounds"), and once, quietly, how many question-rounds
//     the charts leave out (no record; of them the never-trained bucket's first_met)
//   then the detail on the shared round axis (gainrounds.js rowsOnAxis), plain values, no ranges (what happened in a round):
//     paired.now per round with paired.before dashed, and the challenger's gain on each group per round
//   Every head of the rows reads the page's one selected round, as the gain section's do. summary(core, file) is the line of
//   the block's closed fold-out ("trained once: +4.0 points · no measurable fade"), from the same code as the readings.
//
// Data: data/gain_rounds.json through the gain section's one fetch (gainrounds.js drawWithFile): at the top `trained_times`
// (buckets by times: 0, 1, 2, 3, -3 any), `trained_recency`, `trained_pooled`; per round `trained`, `trained_any`,
// `trained_file`. Every bucket and cell: n, defender_rate, challenger_rate ({ value, lo, hi }), gain, gain_se, lift, lift_se,
// paired { n, before, now, challenger? }. Read defensively: a part without its numbers is left out.
//
// The range (range.js shownRounds: the reader's range on Progress): the rows follow it. The three pooled figures are pooled
// by the pipeline, over every round and, for the five presets, over each preset's rounds (`trained_by_range`, keyed by the
// range's spec as range.js writes it: { first, last, rounds, trained_times, trained_pooled, trained_recency }). On a preset
// with an entry they draw from it and say its rounds in their head; on any other range they stay pooled over every round
// and say so in one line ("pick a preset to see this figure for a range" when the file has entries to pick).

import { el, svgEl, fmtInt, fmtNum, MINUS } from "./util.js";
import { pal, tip } from "./charts.js";
import { block, figure, pair, table } from "./ui.js";
import { isPhone } from "./stack.js";
import { drawWithFile, followSelection, rowsState, rowsOnAxis, windowData, panel, roundReading, roundNone, keyAbove, sparseAxis, signed, pct, guard, ticksFor } from "./gainrounds.js";
import { shownRounds, hasRange, notFollowing, markNotFollowing, noneIn } from "./range.js";

const THIN = 500; // question-rounds: a pooled bucket with fewer is faded (figure 2) or left out (figure 1)
const Z95 = 1.96;
const NAME = { 0: "never", 1: "once", 2: "twice", 3: "three or more" };
const TICK = { 0: "0", 1: "1", 2: "2", 3: "3+" };
const RECENCY = [
  { id: "recent", label: "1 to 5 rounds ago", words: "after 1 to 5 rounds", full: "after 1 to 5 rounds", tick: "1 to 5" },
  { id: "mid", label: "6 to 20 rounds ago", words: "after 6 to 20", full: "after 6 to 20 rounds", tick: "6 to 20" },
  { id: "old", label: "21 or more rounds ago", words: "after 21 or more", full: "after 21 or more rounds", tick: "21 or more" },
];
const SUB_TIMES = "Test questions, grouped by how many times earlier winners had trained on them";
const SUB_RECENCY = "Test questions, grouped by how long ago an earlier winner last trained on them";
const RECENCY_LABEL = { never: "Never", recent: "1 to 5 rounds ago", mid: "6 to 20 rounds ago", old: "21 or more rounds ago", file: "In the challenger’s own file" };
const RECENCY_ORDER = ["never", "recent", "mid", "old", "file"];

const isNum = (v) => typeof v === "number" && Number.isFinite(v);
const num = (v) => (isNum(v) ? v : null);
const obj = (v) => (v && typeof v === "object" && !Array.isArray(v) ? v : {});
const arr = (v) => (Array.isArray(v) ? v : []);
const pts1 = (frac) => signed(frac * 100, 1); // a fraction as signed points, one decimal

const state = rowsState("thover");

/* ---------------------------------------------------------------- the pooled numbers */

/** a cell's paired rates (the same questions before their first training and now): { n, before, now }, or null */
function pairedOf(c) {
  const p = obj(c && c.paired);
  return (num(p.n) ?? 0) > 0 && isNum(p.before) && isNum(p.now) ? { n: p.n, before: p.before, now: p.now } : null;
}

/** one paired value of a cell ("now", "before", "challenger": the same questions), with its 95% range when the data gives one
 *  ({key}_lo, {key}_hi); null when the cell has no such value */
function pairedValue(c, key) {
  const p = obj(c && c.paired);
  return (num(p.n) ?? 0) > 0 && isNum(p[key]) ? { v: p[key], lo: num(p[`${key}_lo`]), hi: num(p[`${key}_hi`]) } : null;
}

/** how many question-rounds the charts leave out: those of the buckets shown with no record from before (n minus the paired
 *  n), and of them the never-trained questions the defending model met for the first time (first_met: a count, or { n }) */
function leftOutOf(T) {
  let out = 0;
  for (const t of [0, 1, 2, 3]) {
    const c = T.get(t);
    const p = pairedOf(c);
    if (c && p) out += Math.max(0, c.n - p.n);
  }
  const fm = T.get(0)?.first_met;
  const first = isNum(fm) ? fm : isNum(obj(fm).n) ? fm.n : null;
  return { out, first };
}

/** a rate with its 95% range: { v, lo, hi }, or null */
function rangeOf(r) {
  const o = obj(r);
  return isNum(o.value) ? { v: o.value, lo: num(o.lo), hi: num(o.hi) } : null;
}

/** a lift (or gain) with its 95% range, in points: { v, lo, hi, se } */
function withRange(v, se) {
  if (!isNum(v)) return null;
  const s = num(se);
  return { v: v * 100, se: s !== null ? s * 100 : null, lo: s !== null ? (v - Z95 * s) * 100 : null, hi: s !== null ? (v + Z95 * s) * 100 : null };
}

/** the pooled buckets by times trained (trained_times): Map times -> cell */
function timesOf(file) {
  const m = new Map();
  for (const c of arr(file.trained_times)) if (c && isNum(c.times) && (num(c.n) ?? 0) > 0) m.set(c.times, c);
  return m;
}

/** the rounds the pooled cells cover: a range's entry's own (pooledFor), else those with a per-round grid, else every round of
 *  the file */
function pooledSpan(file) {
  if (file && file.pooled_span) return file.pooled_span;
  const rounds = arr(file.rounds).filter((r) => r && isNum(r.round));
  const gridded = rounds.filter((r) => arr(r.trained_grid).length);
  const use = gridded.length ? gridded : rounds;
  return use.length ? { first: Math.min(...use.map((r) => r.round)), last: Math.max(...use.map((r) => r.round)) } : null;
}

const spanWords = (sp) => (sp ? `rounds ${sp.first} to ${sp.last}` : "every round");

/** The tables the three pooled figures read for the reader's range (R: range.js shownRounds): the entry of trained_by_range
 *  for its spec when the pipeline pooled that range (the presets), as a file with those tables and that span; else the file's
 *  own, pooled over every round. presets: whether the file has such entries at all. */
function pooledFor(file, R) {
  const by = obj(file && file.trained_by_range);
  const presets = Object.keys(by).length > 0;
  const e = R && R.spec !== null && by[R.spec] && typeof by[R.spec] === "object" ? by[R.spec] : null;
  if (!e) return { file, entry: null, presets };
  const span = isNum(e.first) && isNum(e.last) ? { first: e.first, last: e.last } : null;
  return { file: { ...file, trained_times: arr(e.trained_times), trained_pooled: arr(e.trained_pooled), trained_recency: arr(e.trained_recency), pooled_span: span }, entry: e, presets };
}

/** the one line in the head of each pooled figure about the rounds it pools: a preset's ("Pooled over rounds 175 to 186
 *  (12 rounds), the range shown."), or that it does not follow the range; null when the range is every round */
function pooledLine(R, file, pf) {
  if (!R || R.spec === null || R.all) return null;
  if (pf.entry) {
    const sp = pooledSpan(pf.file);
    const n = Array.isArray(pf.entry.rounds) ? pf.entry.rounds.length : num(pf.entry.rounds);
    return sp ? `Pooled over ${spanWords(sp)}${n !== null ? ` (${fmtInt(n)} ${n === 1 ? "round" : "rounds"})` : ""}, the range shown.` : null;
  }
  const line = notFollowing(R, guard("pooled span", () => pooledSpan(file)) || undefined);
  return line && pf.presets ? line.replace(/\.$/, ": pick a preset to see this figure for a range.") : line;
}

/** "n = 17,492 question-rounds" under a tick, or "n = 17,492" where the ticks stand too close for the long form (a phone) */
const nTick = (n, room) => `n = ${fmtInt(n)}${room >= 170 ? " question-rounds" : ""}`;

/** the tooltip of one mark of a pooled figure: on the pointer and on keyboard focus */
function hoverTip(g, content) {
  const show = (e) => {
    const b = g.getBoundingClientRect();
    tip.show(content(), e && e.clientX !== undefined ? e.clientX : b.right, e && e.clientY !== undefined ? e.clientY : b.top + b.height / 2);
  };
  g.addEventListener("pointerenter", show);
  g.addEventListener("pointermove", show);
  g.addEventListener("pointerleave", () => tip.hide());
  g.addEventListener("focus", () => show(null));
  g.addEventListener("blur", () => tip.hide());
}

/** a figure's table view: a quiet disclosure with the table under it, built when first opened */
function tableBox(id, columns, rows, rowClass = null, label = "Table view") {
  const d = el("details", { class: "tt-tv" }, el("summary", {}, label));
  let built = false;
  d.addEventListener("toggle", () => {
    if (!d.open || built) return;
    built = true;
    d.append(table({ id, columns, rows, rowClass }));
  });
  return d;
}

/** the width a pooled plot gets in its host */
const plotWidth = (host) => Math.max(280, Math.min(560, Math.floor(host.getBoundingClientRect().width) || 560));

/* ---------------------------------------------------------------- a figure's head */

/** ui.figure with its subtitle under the name and its key right above the plot (the house rule: series names in a key, never
 *  on the plot) */
function figureWith({ sub, key, ...o }) {
  const fig = figure(o);
  const name = fig.el.querySelector(".ui-fig-name");
  if (name && sub) name.after(el("div", { class: "tt-sub" }, sub));
  if (key && key.length) fig.plot.append(keyAbove(key));
  return fig;
}

/** a table view holding one table or more, each under its caption: built when first opened */
function tablesBox(id, parts, label = "Table view") {
  const d = el("details", { class: "tt-tv" }, el("summary", {}, label));
  let built = false;
  d.addEventListener("toggle", () => {
    if (!d.open || built) return;
    built = true;
    parts.forEach((t, i) => d.append(t.caption ? el("p", { class: "tt-tvcap" }, t.caption) : null, table({ id: `${id}-${i}`, columns: t.columns, rows: t.rows, rowClass: t.rowClass || null })));
  });
  return d;
}

/* ---------------------------------------------------------------- figure 1: does training stick? */

function stickHow(file) {
  return [
    `A question’s count is the number of crowned training files merged into the round’s defending model, among the crowns in the data, that trained on it; “never” means by none of them. The figures pool ${spanWords(pooledSpan(file))}.`,
    "Each group shows the defending model’s pass rate on the same questions before their first training (the open ring) and in the rounds after it (the filled dot); a question with no record from before its first training is left out, so both cover exactly the same question-rounds. The lift is now minus before, per question. The dashed line is the pass rate now on the questions never trained on that have a record from earlier rounds; compare each group’s ring and dot rather than a group with that line.",
    `Three or more times is drawn when at least ${fmtInt(THIN)} paired question-rounds back it. Ranges are 95%, with standard errors that count each round and each question as one cluster, since the same question comes back in many rounds. Miners choose what to train on, and a question trained on three times was usually trained on recently too, so this describes what happened; it does not prove a cause.`,
  ];
}

/** the dumbbells: per group, the pass rate before (an open ring) and now (a filled dot) on one scale, joined by a plain line;
 *  the never-trained questions' rate now (with a record) as a faint dashed line. No names or values on the plot: they are in
 *  the key, the reading and the hover. */
function stickPlot(host, rows, ref, P, phone) {
  const W = plotWidth(host);
  const H = 230;
  const m = { l: 44, r: 16, t: 12, b: 46 };
  const vals = rows.flatMap((r) => [r.p.before, r.p.now]).concat(ref ? [ref.v] : []);
  const sy = window.d3.scaleLinear().domain([Math.min(...vals), Math.max(...vals)]).nice(3).range([H - m.b, m.t]);
  const [y0, y1] = sy.domain();
  const pad = (y1 - y0) * 0.08;
  sy.domain([y0 - pad, y1 + pad]);
  const sx = (i) => m.l + ((i + 0.5) * (W - m.l - m.r)) / rows.length;
  const svg = svgEl("svg", { class: "tt-svg", width: W, height: H, viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": "The defending model’s pass rate before the first training and now, by times trained" });
  for (const t of sy.ticks(3)) {
    const y = Math.round(sy(t)) + 0.5;
    svg.append(svgEl("line", { x1: m.l, x2: W - m.r, y1: y, y2: y, stroke: P.grid, "stroke-width": 1 }));
    svg.append(svgEl("text", { class: "svgtxt", x: m.l - 8, y: y + 4, "text-anchor": "end" }, `${Math.round(t * 1000) / 10}%`));
  }
  if (ref) svg.append(svgEl("line", { class: "tt-ref", x1: m.l, x2: W - m.r, y1: sy(ref.v), y2: sy(ref.v), stroke: P.grey, "stroke-width": 1.25, "stroke-dasharray": "4 3", "data-v": ref.v }));
  rows.forEach((r, i) => {
    const x = sx(i);
    const yb = sy(r.p.before);
    const yn = sy(r.p.now);
    const g = svgEl("g", { class: "tt-mark", tabindex: "0", role: "img", "data-times": r.t, "data-before": r.p.before, "data-now": r.p.now, "aria-label": `Trained ${NAME[r.t]}: ${pct(r.p.before)} before, ${pct(r.p.now)} now, lift ${signed(r.l.v)} points` });
    g.append(svgEl("rect", { x: x - 40, y: m.t, width: 80, height: H - m.t - m.b, fill: "transparent" }));
    // the ring and the dot say which is before and which is now: a plain line between them, no arrowhead
    if (Math.abs(yn - yb) > 10) {
      const dir = Math.sign(yn - yb);
      g.append(svgEl("line", { x1: x, x2: x, y1: yb + dir * 5.5, y2: yn - dir * 5.5, stroke: P.accent, "stroke-width": 2, "stroke-linecap": "round" }));
    }
    g.append(svgEl("circle", { cx: x, cy: yb, r: 4.5, fill: P.surface, stroke: P.accent, "stroke-width": 2 }));
    g.append(svgEl("circle", { cx: x, cy: yn, r: 4.5, fill: P.accent, stroke: P.surface, "stroke-width": 2, "paint-order": "stroke" }));
    svg.append(svgEl("text", { class: "svgtxt tt-tick", x, y: H - m.b + 18, "text-anchor": "middle" }, `trained ${NAME[r.t]}`));
    svg.append(svgEl("text", { class: "svgtxt tt-n", x, y: H - m.b + 34, "text-anchor": "middle" }, nTick(r.p.n, (W - m.l - m.r) / rows.length)));
    hoverTip(g, () => ({
      title: `Trained ${NAME[r.t]}`,
      sub: "The same questions, before their first training and now",
      groups: [{ rows: [
        { label: "Before", text: pct(r.p.before), color: P.accent, kind: "dot-o" },
        { label: "Now", text: pct(r.p.now), color: P.accent, kind: "dot" },
        { label: "Lift", text: `${signed(r.l.v)} points${isNum(r.l.lo) ? ` (95%: ${signed(r.l.lo)} to ${signed(r.l.hi)})` : ""}` },
        ref ? { label: "Never trained, now", text: pct(ref.v), color: P.grey, kind: "dash" } : null,
        { label: "Question-rounds", text: `${fmtInt(r.p.n)} with a record, of ${fmtInt(r.n)}` },
      ].filter(Boolean) }],
    }));
    svg.append(g);
  });
  host.replaceChildren(svg);
}

/** per times trained (once, twice, three or more), the paired rates before and now and the lift: every group with them (the
 *  table view lists a thin one greyed) */
function stickAll(T) {
  return [1, 2, 3]
    .map((t) => {
      const c = T.get(t);
      const p = pairedOf(c);
      const l = p ? withRange(c.lift, c.lift_se) : null;
      return l ? { t, p, l, n: c.n } : null;
    })
    .filter(Boolean);
}

/** the groups of "Does training stick?": once, twice, and three or more with at least THIN paired question-rounds; null
 *  without paired rates for once (nothing honest to draw) */
function stickRows(T) {
  const rows = stickAll(T).filter((r) => r.t !== 3 || r.p.n >= THIN);
  return rows.length && rows[0].t === 1 ? rows : null;
}

/** the groups its reading names: those with at least THIN paired question-rounds */
const stickRead = (rows) => rows.filter((r) => r.p.n >= THIN);

function stickFigure(file, P, phone) {
  const T = timesOf(file);
  const rows = stickRows(T);
  if (!rows) return null;
  const ref = pairedValue(T.get(0), "now"); // the never-trained questions with a record, as the groups' are: never the rate over all
  const reading = stickRead(rows)
    .map((r, i) => `${i ? NAME[r.t] : `Trained ${NAME[r.t]}`}: ${pct(r.p.before)} → ${pct(r.p.now)} (${signed(r.l.v)} points)`)
    .join(" · ");
  const fig = figureWith({
    name: "Does training stick?",
    sub: SUB_TIMES,
    reading: el("span", { class: "tt-reading" }, reading),
    context: `The defending model’s pass rate on the same questions before their first training and now${ref ? `; never trained, with a record: ${pct(ref.v)} now` : ""}.`,
    how: guard("stick how", () => stickHow(file), []).map((t) => el("p", {}, t)),
    key: [
      { label: "before the first training", color: P.accent, kind: "dot-o" },
      { label: "now", color: P.accent, kind: "dot" },
      ref ? { label: "never trained, now", color: P.grey, kind: "dash" } : null,
    ].filter(Boolean),
    width: 560,
  });
  fig.el.classList.add("tt-fig", "tt-stick");
  const plot = el("div", { class: "tt-plot" });
  fig.plot.append(plot, el("p", { class: "tt-axisnote" }, "n: the questions in each group with a record from before their first training, summed over rounds (question-rounds)."));
  fig.el.append(
    tablesBox("tt-stick", [{
      columns: [
        { key: "t", label: "Times trained", get: (r) => NAME[r.t] },
        { key: "pn", label: "With a record", num: true, get: (r) => r.p.n, format: (v) => fmtInt(v) },
        { key: "b", label: "Before", num: true, get: (r) => r.p.before, format: (v) => pct(v) },
        { key: "now", label: "Now", num: true, get: (r) => r.p.now, format: (v) => pct(v) },
        { key: "l", label: "Lift, points ± standard error", num: true, get: (r) => r.l.v, format: (v, r) => `${signed(v)}${isNum(r.l.se) ? ` ± ${fmtNum(r.l.se, 1)}` : ""}` },
      ],
      rows: stickAll(T),
      rowClass: (r) => (r.p.n < THIN ? "tt-thin" : null),
    }])
  );
  return { el: fig.el, draw: () => stickPlot(plot, rows, ref, P, phone) };
}

/* ---------------------------------------------------------------- does training fade? */

/** Whether the lift fades, from the lifts by recency (newest first, each with its 95% range): the pairs whose ranges do not
 *  overlap (a newer, b older); word "fades" when in every such pair the older lift is smaller, "grows" when larger, "differs by
 *  recency" when both, and the widest pair. No pair apart is "no measurable fade". null with fewer than two lifts or a range
 *  missing: no verdict then. */
function fadeVerdict(ls) {
  if (ls.length < 2 || !ls.every((x) => isNum(x.l.lo) && isNum(x.l.hi))) return null;
  const apart = [];
  for (let i = 0; i < ls.length; i++) {
    for (let j = i + 1; j < ls.length; j++) {
      const a = ls[i];
      const b = ls[j];
      if (!(a.l.lo <= b.l.hi && b.l.lo <= a.l.hi)) apart.push({ a, b });
    }
  }
  if (!apart.length) return { apart, word: "no measurable fade", wide: null };
  const down = apart.every((x) => x.b.l.v < x.a.l.v);
  const up = apart.every((x) => x.b.l.v > x.a.l.v);
  const gap = (x) => Math.abs(x.b.l.v - x.a.l.v);
  const wide = apart.reduce((mx, x) => (gap(x) > gap(mx) ? x : mx));
  return { apart, word: down ? "fades" : up ? "grows" : "differs by recency", wide };
}

/** the lift of every trained question with a record: the groups pooled by their question-rounds, in points */
function liftOfTrained(ls) {
  const n = ls.reduce((s2, x) => s2 + x.n, 0);
  return n > 0 ? ls.reduce((s2, x) => s2 + x.l.v * x.n, 0) / n : null;
}

/** "about +4 points up": a lift in round words */
function aboutWords(v) {
  const r = Math.abs(v) >= 2 ? String(Math.round(Math.abs(v))) : fmtNum(Math.abs(v), 1);
  return `about ${v < 0 ? "" : "+"}${r} ${r === "1" ? "point" : "points"} ${v < 0 ? "down" : "up"}`;
}

/** The answer of "Does training fade?": "Trained questions stay about +4 points up, with no measurable fade after 21 or more
 *  rounds" (only when the ranges overlap); where ranges stand apart, which differ: "The lift fades: +6.0 points after 1 to 5
 *  rounds, +1.0 after 21 or more rounds" (grows and differs by recency likewise) */
function fadeAnswer(ls) {
  const v = fadeVerdict(ls);
  if (v && v.wide) {
    const { a, b } = v.wide;
    return `The lift ${v.word}: ${signed(a.l.v)} points ${a.full}, ${signed(b.l.v)} ${b.full}`;
  }
  const all = liftOfTrained(ls);
  if (!isNum(all)) return null;
  const head = `Trained questions ${v ? "stay" : "are"} ${aboutWords(all)}`;
  return v ? `${head}, with no measurable fade ${ls[ls.length - 1].full}` : head;
}

function fadeHow(file) {
  return [
    `The lift is the defending model’s pass rate now minus its own record before the question was first trained on, on the same questions, pooled over ${spanWords(pooledSpan(file))}; the groups are the rounds since the latest crowned file that trained on the question. The dashed zero line stands for the questions never trained on, with their own lift (the small grey mark at its end): what the record does without training.`,
    "Ranges are 95%, a pooled estimate. “No measurable fade” is said only when the three ranges overlap; ranges that overlap do not prove the lifts equal, only that these rounds cannot tell them apart. Recency and times are tangled: a question trained on three times was usually trained on recently. Every cell by times trained and last trained is in the table view.",
  ];
}

/** "Does training fade?": per group the lift as a dot with its 95% range, the dots joined by a thin line; the never-trained
 *  questions as the dashed zero line with their own small lift and range at its right end. No names or values on the plot. */
function fadePlot(host, ls, never, P, phone) {
  const W = plotWidth(host);
  const H = 220;
  const m = { l: 44, r: never ? 34 : 16, t: 12, b: 46 };
  const vals = [0, ...ls.flatMap((x) => [x.l.v, x.l.lo, x.l.hi]), ...(never ? [never.l.v, never.l.lo, never.l.hi] : [])].filter(isNum);
  const ax = sparseAxis(vals, 1); // three or four ticks, zero among them
  const sy = window.d3.scaleLinear().domain(ax.domain).range([H - m.b, m.t]);
  const sx = (i) => m.l + ((i + 0.5) * (W - m.l - m.r)) / ls.length;
  const svg = svgEl("svg", { class: "tt-svg", width: W, height: H, viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": `The lift of trained questions by rounds since the last training: ${ls.map((x) => `${signed(x.l.v)} points ${x.full}`).join(", ")}` });
  for (const t of ax.ticks) {
    const y = Math.round(sy(t)) + 0.5;
    if (t !== 0) svg.append(svgEl("line", { x1: m.l, x2: W - m.r, y1: y, y2: y, stroke: P.grid, "stroke-width": 1 }));
    svg.append(svgEl("text", { class: "svgtxt", x: m.l - 8, y: y + 4, "text-anchor": "end" }, t === 0 ? "0" : `${t > 0 ? "+" : MINUS}${Math.abs(t)}`));
  }
  // the zero line stands for the questions never trained on; their own small lift sits at its right end
  const y0 = Math.round(sy(0)) + 0.5;
  svg.append(svgEl("line", { class: "tt-ref", x1: m.l, x2: W - (never ? 8 : m.r), y1: y0, y2: y0, stroke: P.grey, "stroke-width": 1.25, "stroke-dasharray": "4 3" }));
  if (never) {
    const x = W - 14;
    const g = svgEl("g", { class: "tt-mark", tabindex: "0", role: "img", "data-recency": "never", "data-v": never.l.v, "aria-label": `Never trained on: lift ${signed(never.l.v)} points` });
    g.append(svgEl("rect", { x: x - 12, y: m.t, width: 24, height: H - m.t - m.b, fill: "transparent" }));
    if (isNum(never.l.lo) && isNum(never.l.hi)) g.append(svgEl("line", { x1: x, x2: x, y1: sy(never.l.hi), y2: sy(never.l.lo), stroke: P.grey, "stroke-width": 1.5, "stroke-linecap": "round" }));
    g.append(svgEl("circle", { cx: x, cy: sy(never.l.v), r: 3, fill: P.grey, stroke: P.surface, "stroke-width": 1.5, "paint-order": "stroke" }));
    hoverTip(g, () => ({ title: "Never trained on", sub: "Now minus the record from earlier rounds, on the same questions", groups: [{ rows: [
      { label: "Lift", text: `${signed(never.l.v)} points`, color: P.grey, kind: "dot" },
      { label: "95% range", text: isNum(never.l.lo) ? `${signed(never.l.lo)} to ${signed(never.l.hi)}` : "n/a" },
      { label: "Before → now", text: `${pct(never.p.before)} → ${pct(never.p.now)}` },
      { label: "Question-rounds with a record", text: fmtInt(never.n) },
    ] }] }));
    svg.append(g);
  }
  if (ls.length > 1) svg.append(svgEl("path", { d: ls.map((x, i) => `${i ? "L" : "M"}${sx(i)},${sy(x.l.v)}`).join(""), fill: "none", stroke: P.accent, "stroke-width": 1.5, opacity: 0.5 }));
  ls.forEach((x, i) => {
    const cx = sx(i);
    const g = svgEl("g", { class: "tt-mark", tabindex: "0", role: "img", "data-recency": x.id, "data-v": x.l.v, "aria-label": `Last trained ${x.label}: lift ${signed(x.l.v)} points` });
    g.append(svgEl("rect", { x: cx - 30, y: m.t, width: 60, height: H - m.t - m.b, fill: "transparent" }));
    if (isNum(x.l.lo) && isNum(x.l.hi)) g.append(svgEl("line", { x1: cx, x2: cx, y1: sy(x.l.hi), y2: sy(x.l.lo), stroke: P.accent, "stroke-width": 2, "stroke-linecap": "round", opacity: 0.5 }));
    g.append(svgEl("circle", { cx, cy: sy(x.l.v), r: 4.5, fill: P.accent, stroke: P.surface, "stroke-width": 2, "paint-order": "stroke" }));
    svg.append(svgEl("text", { class: "svgtxt tt-tick", x: cx, y: H - m.b + 18, "text-anchor": "middle" }, x.tick));
    svg.append(svgEl("text", { class: "svgtxt tt-n", x: cx, y: H - m.b + 34, "text-anchor": "middle" }, nTick(x.n, (W - m.l - m.r) / ls.length)));
    hoverTip(g, () => ({ title: `Last trained ${x.label}`, sub: "Lift: now minus before, on the same questions", groups: [{ rows: [
      { label: "Lift", text: `${signed(x.l.v)} points`, color: P.accent, kind: "dot" },
      { label: "95% range", text: isNum(x.l.lo) ? `${signed(x.l.lo)} to ${signed(x.l.hi)}` : "n/a" },
      { label: "Before → now", text: `${pct(x.p.before)} → ${pct(x.p.now)}` },
      { label: "Question-rounds with a record", text: fmtInt(x.n) },
    ] }] }));
    svg.append(g);
  });
  host.replaceChildren(svg);
}

function gridColumns() {
  const pm = (v, se) => (isNum(v) ? `${signed(v * 100)}${isNum(se) ? ` ± ${fmtNum(se * 100, 1)}` : ""}` : "");
  return [
    { key: "times", label: "Times trained", get: (c) => NAME[Math.min(3, c.times)] },
    { key: "recency", label: "Last trained", get: (c) => RECENCY_LABEL[c.recency] || c.recency },
    { key: "n", label: "Question-rounds", num: true, get: (c) => num(c.n), format: (v) => fmtInt(v) },
    { key: "pn", label: "With a record", num: true, get: (c) => pairedOf(c)?.n ?? null, format: (v) => (isNum(v) ? fmtInt(v) : "") },
    { key: "b", label: "Before", num: true, get: (c) => pairedOf(c)?.before ?? null, format: (v) => (isNum(v) ? pct(v) : "") },
    { key: "now", label: "Now", num: true, get: (c) => pairedOf(c)?.now ?? null, format: (v) => (isNum(v) ? pct(v) : "") },
    { key: "lift", label: "Lift ± standard error", num: true, get: (c) => (pairedOf(c) ? num(c.lift) : null), format: (v, c) => pm(v, c.lift_se) },
    { key: "gain", label: "Challenger’s gain ± standard error", num: true, get: (c) => num(c.gain), format: (v, c) => pm(v, c.gain_se) },
  ];
}

/** the groups of "Does training fade?": the lift by rounds since the last training, and the never-trained questions' */
function recencyRows(file) {
  const by = new Map(arr(file.trained_recency).filter((c) => c && typeof c.recency === "string").map((c) => [c.recency, c]));
  return ["recent", "mid", "old", "never"]
    .map((id) => {
      const c = by.get(id);
      const p = pairedOf(c); // the lift stands on the questions with a record from before: without them there is none to show
      const l = p ? withRange(c.lift, c.lift_se) : null;
      return l ? { id, label: id === "never" ? "Never trained on" : RECENCY_LABEL[id], l, n: p.n, p } : null;
    })
    .filter(Boolean);
}

/** the trained groups its answer and its verdict compare, newest first, each with its question-rounds and paired rates */
const recencyLifts = (rows) =>
  RECENCY.map((r) => {
    const row = rows.find((x) => x.id === r.id);
    return row ? { ...r, l: row.l, n: row.n, p: row.p } : null;
  }).filter(Boolean);

function fadeFigure(file, P, phone) {
  const rows = recencyRows(file);
  const ls = recencyLifts(rows);
  if (ls.length < 2) return null;
  const never = rows.find((r) => r.id === "never") || null;
  const answer = fadeAnswer(ls);
  const fig = figureWith({
    name: "Does training fade?",
    sub: SUB_RECENCY,
    reading: answer ? el("span", { class: "tt-reading" }, answer) : null,
    context: "The defending model’s lift on trained questions: its pass rate now minus its own record before training, on the same questions.",
    how: guard("fade how", () => fadeHow(file), []).map((t) => el("p", {}, t)),
    key: [
      { label: "lift, points", color: P.accent, kind: "dot" },
      { label: "95% range", color: P.accent, kind: "line" },
      never ? { label: "never trained: zero line and own lift", color: P.grey, kind: "dash" } : null,
    ].filter(Boolean),
    width: 560,
  });
  fig.el.classList.add("tt-fig", "tt-fade");
  const plot = el("div", { class: "tt-plot" });
  fig.plot.append(plot, el("p", { class: "tt-axisnote" }, "Across: rounds since an earlier winner last trained on the question. n: the questions in each group with a record from before, summed over rounds (question-rounds)."));
  // the table view: the lifts drawn, then every pooled cell by times trained and last trained (no grid on the page)
  const grid = arr(file.trained_pooled).filter((c) => c && isNum(c.times) && c.times >= 0 && typeof c.recency === "string" && (num(c.n) ?? 0) > 0);
  grid.sort((a, b) => a.times - b.times || RECENCY_ORDER.indexOf(a.recency) - RECENCY_ORDER.indexOf(b.recency));
  const lifts = {
    caption: "The lift by rounds since the last training",
    columns: [
      { key: "g", label: "Last trained", get: (x) => x.label },
      { key: "n", label: "With a record", num: true, get: (x) => x.n, format: (v) => fmtInt(v) },
      { key: "b", label: "Before", num: true, get: (x) => x.p.before, format: (v) => pct(v) },
      { key: "now", label: "Now", num: true, get: (x) => x.p.now, format: (v) => pct(v) },
      { key: "l", label: "Lift, points (95% range)", num: true, get: (x) => x.l.v, format: (v, x) => `${signed(v)}${isNum(x.l.lo) ? ` (${signed(x.l.lo)} to ${signed(x.l.hi)})` : ""}` },
    ],
    rows: [...ls, never].filter(Boolean),
  };
  const cells = grid.length ? { caption: "Every pooled cell, by times trained and last trained", columns: gridColumns(), rows: grid, rowClass: (c) => ((num(c.n) ?? 0) < THIN ? "tt-thin" : null) } : null;
  fig.el.append(tablesBox("tt-fade", [lifts, cells].filter(Boolean)));
  return { el: fig.el, draw: () => fadePlot(plot, ls, never, P, phone) };
}

/* ---------------------------------------------------------------- figure 2: challenger on trained vs untrained */

/** "Challengers: untrained +1.2 · trained +1.5 points; no real difference": the challenger's gain on untrained questions and
 *  on questions trained at least once, and whether they differ by more than two standard errors of the difference */
function challengerReading(T) {
  const u = T.get(0);
  const t = T.get(-3);
  if (!u || !t || !isNum(u.gain) || !isNum(t.gain)) return null;
  const head = `Challengers: untrained ${pts1(u.gain)} · trained ${pts1(t.gain)} points`;
  if (!isNum(u.gain_se) || !isNum(t.gain_se)) return head;
  const d = t.gain - u.gain;
  const se = Math.sqrt(u.gain_se ** 2 + t.gain_se ** 2);
  return `${head}; ${Math.abs(d) <= 2 * se ? "no real difference" : d > 0 ? "more on trained questions" : "less on trained questions"}`;
}

function challengerHow(file, withChallenger) {
  return [
    `The dots: the pass rate of the defending model${withChallenger ? " and of the challenger" : ""} on the test questions of each count of times trained before that have a record from before (for never-trained questions, any earlier answer), pooled over ${spanWords(pooledSpan(file))}. A question the defending model meets for the first time has no such record and passes far more often, so it would make a group look better than it is; those are left out.`,
    "The reading: the challenger’s gain (the round’s winner, else its best entry) on every question of the group, with the validator’s weights. Questions never trained on are the clean test of general learning: no crowned file has shown them to the model. The reading compares the gain on them with the gain on questions trained on at least once; a difference within two standard errors of the difference (the root of their summed squares) is “no real difference”.",
    `Groups with fewer than ${fmtInt(THIN)} question-rounds are faded. The challenger’s own training file is left out here; it has a row of its own below.`,
  ];
}

function challengerPlot(host, pts, P, phone) {
  const W = plotWidth(host);
  const H = 230;
  const m = { l: 44, r: 16, t: 12, b: 46 }; // the names are in the key above the plot
  const vals = pts.flatMap((p) => [p.d.v, p.d.lo, p.d.hi, p.c?.v, p.c?.lo, p.c?.hi]).filter(isNum);
  const sy = window.d3.scaleLinear().domain([Math.min(...vals), Math.max(...vals)]).nice(3).range([H - m.b, m.t]);
  const sx = (i) => m.l + ((i + 0.5) * (W - m.l - m.r)) / pts.length;
  const both = pts.some((p) => p.c);
  const ranged = pts.some((p) => isNum(p.d.lo) || isNum(p.c?.lo));
  const svg = svgEl("svg", { class: "tt-svg", width: W, height: H, viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": `Pass rates of the defending model${both ? " and the challenger" : ""} by times trained before, on questions with a record` });
  for (const t of sy.ticks(3)) {
    const y = Math.round(sy(t)) + 0.5;
    svg.append(svgEl("line", { x1: m.l, x2: W - m.r, y1: y, y2: y, stroke: P.grid, "stroke-width": 1 }));
    svg.append(svgEl("text", { class: "svgtxt", x: m.l - 8, y: y + 4, "text-anchor": "end" }, `${Math.round(t * 1000) / 10}%`));
  }
  const series = [
    { key: "d", label: "defending model", color: P.grey, dx: -5 },
    { key: "c", label: "challenger", color: P.accent, dx: 5 },
  ].filter((s) => pts.some((p) => p[s.key])); // the challenger's line only when the data has its paired rate
  for (const s of series) {
    const solid = pts.filter((p) => !p.thin && p[s.key]); // the line joins the groups that are not thin; a thin one stands alone, faded
    const d = solid.map((p, i) => `${i ? "L" : "M"}${sx(pts.indexOf(p)) + s.dx},${sy(p[s.key].v)}`).join("");
    if (solid.length > 1) svg.append(svgEl("path", { d, fill: "none", stroke: s.color, "stroke-width": 2, "stroke-linejoin": "round", "stroke-linecap": "round" }));
    pts.forEach((p, i) => {
      const x = sx(i) + s.dx;
      const r = p[s.key];
      if (!r) return;
      const g = svgEl("g", { opacity: p.thin ? 0.35 : null, "data-series": s.key, "data-times": p.t, "data-v": r.v });
      if (isNum(r.lo) && isNum(r.hi)) g.append(svgEl("line", { x1: x, x2: x, y1: sy(r.hi), y2: sy(r.lo), stroke: s.color, "stroke-width": 1.5, "stroke-linecap": "round", opacity: 0.6 }));
      g.append(svgEl("circle", { cx: x, cy: sy(r.v), r: 4.5, fill: s.color, stroke: P.surface, "stroke-width": 2, "paint-order": "stroke" }));
      svg.append(g);
    });
  }
  pts.forEach((p, i) => {
    const x = sx(i);
    const hit = svgEl("g", { class: "tt-mark", tabindex: "0", role: "img", "data-times": p.t, "aria-label": `${p.t === 0 ? "Never trained on" : `Trained ${NAME[p.t]}`}: defending model ${pct(p.d.v)}${p.c ? `, challenger ${pct(p.c.v)}` : ""}, gain ${signed(p.g.v)} points; n = ${fmtInt(p.n)}` });
    hit.append(svgEl("rect", { x: x - 28, y: m.t, width: 56, height: H - m.t - m.b, fill: "transparent" }));
    hoverTip(hit, () => ({
      title: p.t === 0 ? "Never trained on" : `Trained ${NAME[p.t]}`,
      sub: p.thin ? "Few question-rounds: faded" : `Pooled pass rates on questions with a record${ranged ? ", 95% ranges" : ""}`,
      groups: [{ rows: [
        { label: "Defending model", text: `${pct(p.d.v)}${isNum(p.d.lo) ? ` (${pct(p.d.lo)} to ${pct(p.d.hi)})` : ""}`, color: P.grey, kind: "dot" },
        p.c ? { label: "Challenger", text: `${pct(p.c.v)}${isNum(p.c.lo) ? ` (${pct(p.c.lo)} to ${pct(p.c.hi)})` : ""}`, color: P.accent, kind: "dot" } : null,
        { label: "Challenger’s gain", text: `${signed(p.g.v)} points${isNum(p.g.se) ? ` ± ${fmtNum(p.g.se, 1)}` : ""}` },
        { label: "Question-rounds with a record", text: fmtInt(p.n) },
      ].filter(Boolean) }],
    }));
    svg.append(hit);
    svg.append(svgEl("text", { class: "svgtxt tt-tick", x, y: H - m.b + 18, "text-anchor": "middle", opacity: p.thin ? 0.6 : null }, TICK[p.t]));
    svg.append(svgEl("text", { class: "svgtxt tt-n", x, y: H - m.b + 34, "text-anchor": "middle", opacity: p.thin ? 0.6 : null }, nTick(p.n, (W - m.l - m.r) / pts.length)));
  });
  host.replaceChildren(svg);
}

function challengerFigure(file, P, phone) {
  const T = timesOf(file);
  // both models on the questions with a record from before (paired), so questions met for the first time do not lift a group
  const pts = [0, 1, 2, 3]
    .map((t) => {
      const c = T.get(t);
      const d = pairedValue(c, "now");
      const g = c ? withRange(c.gain, c.gain_se) : null;
      return d && g ? { t, d, c: pairedValue(c, "challenger"), g, n: c.paired.n, thin: c.paired.n < THIN } : null;
    })
    .filter(Boolean);
  const reading = challengerReading(T);
  if (pts.length < 2 || !reading) return null;
  const both = pts.some((p) => p.c); // the challenger's dots only when the data has its rate on the same questions
  const fig = figureWith({
    name: "Challenger on trained vs untrained",
    sub: SUB_TIMES,
    reading: el("span", { class: "tt-reading" }, reading),
    context: both
      ? "Pass rates of the defending model and the challenger on questions with a record from before, by times trained."
      : "The defending model’s pass rate on questions with a record from before, by times trained.",
    how: guard("challenger how", () => challengerHow(file, both), []).map((t) => el("p", {}, t)),
    key: [both ? { label: "challenger", color: P.accent, kind: "dot" } : null, { label: "defending model", color: P.grey, kind: "dot" }].filter(Boolean),
    width: 560,
  });
  fig.el.classList.add("tt-fig", "tt-chal");
  const plot = el("div", { class: "tt-plot" });
  fig.plot.append(plot, el("p", { class: "tt-axisnote" }, "Across: times the question was trained on before. n: the questions in each group with a record from before, summed over rounds (question-rounds)."));
  fig.el.append(
    tableBox("tt-challenger", [
      { key: "t", label: "Times trained", get: (p) => NAME[p.t] },
      { key: "n", label: "With a record", num: true, get: (p) => p.n, format: (v) => fmtInt(v) },
      { key: "d", label: "Defending model", num: true, get: (p) => p.d.v, format: (v, p) => `${pct(v)}${isNum(p.d.lo) ? ` (${pct(p.d.lo)} to ${pct(p.d.hi)})` : ""}` },
      { key: "c", label: "Challenger", num: true, get: (p) => (p.c ? p.c.v : null), format: (v, p) => (p.c ? `${pct(v)}${isNum(p.c.lo) ? ` (${pct(p.c.lo)} to ${pct(p.c.hi)})` : ""}` : "") },
      { key: "g", label: "Challenger’s gain ± standard error", num: true, get: (p) => p.g.v, format: (v, p) => `${signed(v)}${isNum(p.g.se) ? ` ± ${fmtNum(p.g.se, 1)}` : ""}` },
    ], pts, (p) => (p.thin ? "tt-thin" : null))
  );
  return { el: fig.el, draw: () => challengerPlot(plot, pts, P, phone) };
}

/* ---------------------------------------------------------------- the detail: the same groups round by round */

const BUCKETS = [0, 1, 2];
const NOUN = { 0: "questions never trained on", 1: "questions trained on once", 2: "questions trained on twice", "-1": "questions of its own training file" };
const ROW_NAME = { 0: "Never trained on", 1: "Trained on once", 2: "Trained on twice", "-1": "Own training file" };

/** a round's bucket of `times` (0 to 3), any trained (-3) or the own file (-1): the file's cell, or null */
function bucketOf(x, times) {
  const raw = obj(x && x.raw);
  const b = times === -1 ? raw.trained_file : times === -3 ? raw.trained_any : arr(raw.trained).find((t) => t && t.times === times);
  return b && typeof b === "object" && (num(b.n) ?? 0) > 0 ? b : null;
}

const leftOut = (D) => D.left.size && [...D.left].some((r) => r >= D.first && r <= D.last);

function rateHow(D) {
  return [
    "Round by round: the defending model’s pass rate in the round (now) and before (dashed) on the same questions, those of each count with a record from before, as in the charts above; for questions never trained on, before is all earlier rounds. These are what happened in each round, so no ranges: whether training sticks in general is in “Does training stick?” above.",
    `The reading line is the round every head reads; the line under it pools the rounds shown, each round weighted by its questions with a record.${leftOut(D) ? " Crowns reverted by hand are left out of it." : ""}`,
  ];
}

/** one bucket's pass rate now and before, round by round, on the same questions (paired: those with a record from before);
 *  a round without them has no value, and a bucket without them in any round shown has no row */
function ratePanel(D, t, dom) {
  const { P } = D;
  const data = D.rounds.map((r) => {
    const b = bucketOf(D.R.get(r), t);
    const p = b ? pairedOf(b) : null;
    return { x: r, b, p, now: p ? p.now : null, before: p ? p.before : null };
  });
  if (!data.some((d) => d.p)) return null;
  const used = data.filter((d) => d.p && !D.left.has(d.x));
  const wn = used.reduce((s, d) => s + d.p.n, 0);
  const now = wn > 0 ? used.reduce((s, d) => s + d.p.now * d.p.n, 0) / wn : null;
  const before = wn > 0 ? used.reduce((s, d) => s + d.p.before * d.p.n, 0) / wn : null;
  const at = new Map(data.map((d) => [d.x, d]));
  const series = [
    { key: "before", label: t === 0 ? "earlier" : "before", color: P.grey, width: 1.5, dash: "4 3", kind: "dash" },
    { key: "now", label: "now", color: P.accent, width: 2, dash: null, kind: "line" },
  ];
  const headAt = (r) => {
    const d = at.get(r);
    if (!d || !d.b) return { reading: roundNone(r, `no ${NOUN[t]}`) };
    if (!d.p) return { reading: roundNone(r, `no ${NOUN[t]} with a record from before`) };
    return { reading: roundReading(r, [[t === 0 ? "earlier" : "before", pct(d.p.before)], ["now", pct(d.p.now)]], `of ${fmtInt(d.p.n)} questions with a record`) };
  };
  return {
    id: `rate-${t}`,
    group: "rate",
    family: "rate",
    name: ROW_NAME[t],
    reading: headAt(D.sel).reading,
    context: isNum(now) && isNum(before) ? `Over the rounds shown: ${pct(before)} ${t === 0 ? "earlier" : "before"}, ${pct(now)} now.` : "None with a record in the rounds shown.",
    headAt,
    key: [...series].reverse().map((s) => ({ label: s.label, color: s.color, kind: s.kind })),
    height: 96,
    margin: { t: 10, b: 10 },
    y: { domain: dom },
    ticks: ticksFor(dom[0], dom[1], 4),
    format: (v) => `${Math.round(v * 100)}%`,
    draw(p) {
      for (const s of series) {
        p.line(data.map((d) => ({ x: d.x, y: d[s.key] })), { color: s.color, width: s.width, dash: s.dash });
        data.forEach((d, i) => {
          if (isNum(d[s.key]) && !isNum(data[i - 1]?.[s.key]) && !isNum(data[i + 1]?.[s.key])) p.dot(p.x(d.x), p.y(d[s.key]), { r: 2.4, fill: s.color });
        });
      }
    },
    readout(r) {
      const d = at.get(r);
      if (!d || !d.p) return [];
      return [
        { label: `${ROW_NAME[t]}, now`, text: `${pct(d.now)} · ${fmtInt(d.p.n)} questions with a record`, color: P.accent, kind: "line" },
        { label: t === 0 ? "earlier rounds" : "before training", text: pct(d.before), color: P.grey, kind: "dash" },
      ];
    },
    table: {
      label: ROW_NAME[t],
      caption: `${ROW_NAME[t]}: the defending model’s pass rate before and now on the same questions, newest round first`,
      note: "Pass rates of the defending model on the same questions: before their first training (for never-trained ones, in all earlier rounds) and in the round.",
      rows: () => data.filter((d) => d.b).reverse().map((d) => ({ ...d, round: d.x })),
      columns: [
        { key: "n", label: "Questions", num: true, get: (d) => d.b.n, format: (v) => fmtInt(v) },
        { key: "pn", label: "With a record before", num: true, get: (d) => (d.p ? d.p.n : null), format: (v) => (isNum(v) ? fmtInt(v) : "") },
        { key: "before", label: t === 0 ? "Earlier" : "Before", num: true, get: (d) => d.before, format: (v) => (isNum(v) ? pct(v) : "") },
        { key: "now", label: "Now", num: true, get: (d) => d.now, format: (v) => (isNum(v) ? pct(v) : "") },
        { key: "lift", label: "Now minus before, points", num: true, get: (d) => (d.p ? (d.p.now - d.p.before) * 100 : null), format: (v) => (isNum(v) ? signed(v) : "") },
      ],
    },
  };
}

function rateSpecs(D) {
  const vals = [];
  for (const x of D.win) {
    for (const t of BUCKETS) {
      const p = pairedOf(bucketOf(x, t));
      if (p) vals.push(p.before, p.now);
    }
  }
  if (!vals.length) return [];
  const lo = Math.max(0, Math.floor((Math.min(...vals) - 0.01) * 20) / 20);
  const hi = Math.min(1, Math.ceil((Math.max(...vals) + 0.01) * 20) / 20);
  const dom = [lo, Math.max(hi, lo + 0.1)];
  return BUCKETS.map((t) => guard(`rate ${t}`, () => ratePanel(D, t, dom))).filter(Boolean);
}

function gainHow(D) {
  return [
    "Round by round: the challenger’s gain on the questions of each count alone, its pass rate minus the defending model’s, in points. Which questions crowned files trained on, and which its own file holds, are fixed before the round, so chance alone would sit at zero here.",
    `Each dot is what happened in a round, so no ranges; each round’s standard error is in the table view. The reading is the mean over the rounds shown and in how many of them it is positive${leftOut(D) ? ", leaving out crowns reverted by hand" : ""}. Own training file: crowned rounds only.`,
  ];
}

function gainSpecs(D) {
  const group = (x, t) => {
    const b = bucketOf(x, t);
    if (!b || !isNum(b.gain)) return null;
    return { n: b.n, net: b.gain, se: num(b.gain_se), counts: null, share: null, challenger: rangeOf(b.challenger_rate)?.v ?? null, defender: rangeOf(b.defender_rate)?.v ?? null };
  };
  const table = (name) => ({
    caption: `${name}: the challenger’s gain on these questions, newest round first`,
    note: "The challenger’s pass rate minus the defending model’s on these questions alone, in points, ± two standard errors.",
    columns: (dec) => [
      { key: "net", label: "Gain, points", num: true, get: (g) => g.net * 100, format: (v, g) => `${signed(v, dec(v))}${g.se !== null ? ` ± ${fmtNum(2 * g.se * 100, dec(v))}` : ""}` },
      { key: "n", label: "Questions", num: true, get: (g) => g.n, format: (v) => fmtInt(v) },
      { key: "c", label: "Challenger passed", num: true, get: (g) => g.challenger, format: (v) => (isNum(v) ? pct(v) : "") },
      { key: "d", label: "Defending model passed", num: true, get: (g) => g.defender, format: (v) => (isNum(v) ? pct(v) : "") },
    ],
  });
  const one = (t, crowned = false) => guard(`gain ${t}`, () => panel(D, { family: "tgain", key: `t${t}`, name: ROW_NAME[t], short: ROW_NAME[t], noun: NOUN[t], crowned, get: (x) => group(x, t), table: table(ROW_NAME[t]) }));
  return [...BUCKETS.map((t) => one(t)), one(-1, true)].filter(Boolean);
}

/* ---------------------------------------------------------------- the block */

const ABOUT = [
  { text: "Times trained: how many crowned training files merged into the round’s defending model had trained on a test question. Questions in the challenger’s own training file are counted apart, as its own file." },
  { figs: true, text: "With a record: the defending model answered the question before it was trained on (up to the round whose crowned file first trained on it); for a question never trained on, in any earlier round. Before and now are compared on the same questions, so only questions with a record count; a question the defending model meets for the first time has none, passes far more often, and would make a group look better than it is." },
  { figs: true, text: "Lift: the pass rate now minus before, on the same questions, in points." },
  { text: "The challenger: the round’s winner or, with no crown, its best entry. Its gain on a group: its pass rate minus the defending model’s on those questions, with the validator’s weights, in points." },
];

const GROUPS = [
  { id: "rate", title: "Pass rate before and now, round by round", how: rateHow, tab: "Pass rate" },
  {
    id: "tgain",
    title: "The challenger’s gain on them, round by round",
    how: gainHow,
    tab: "Challenger’s gain",
    key: (D) => [
      { label: "gain, crowned round", color: D.P.accent, kind: "dot" },
      { label: "no crown", color: D.P.accent, kind: "dot-o" },
    ],
  },
];

function draw(mount, core, ctx, file) {
  const D = windowData(core, ctx, file, pal(), isPhone());
  if (!D) return;
  const pf = pooledFor(file, D.range); // the pooled tables for the reader's range, when the pipeline pooled it
  const stick = guard("stick", () => stickFigure(pf.file, D.P, D.phone));
  const fade = stick ? guard("fade", () => fadeFigure(pf.file, D.P, D.phone)) : null;
  const chal = guard("challenger", () => challengerFigure(pf.file, D.P, D.phone));
  const specs = [...guard("rate rows", () => rateSpecs(D), []), ...guard("gain rows", () => gainSpecs(D), [])];
  if (!stick && !chal && !specs.length) return; // a file without these numbers: nothing to draw
  const root = el("div", { class: "gr tt" });
  mount.append(root);
  const b = block({ title: "Questions trained on before" });
  root.append(b.el);
  const paired = Boolean(stick || chal || specs.some((s) => s.family === "rate")); // before and now on the same questions are shown
  const about = ABOUT.filter((a) => paired || !a.figs).map((a) => el("p", {}, a.text));
  b.body.append(el("details", { class: "ui-how gr-howto" }, el("summary", {}, stick || chal ? "About these figures" : "About these rows"), el("div", { class: "ui-how-t" }, ...about)));
  const left = stick ? el("div", { class: "tt-col" }, stick.el, fade ? fade.el : null) : null;
  if (left || chal) b.body.append(left && chal ? pair(left, chal.el) : left || chal.el);
  const lo = guard("left out", () => leftOutOf(timesOf(pf.file)));
  if ((stick || chal) && lo && lo.out > 0) {
    b.body.append(el("p", { class: "tt-leftout" }, `Both charts count only question-rounds with a record from before: ${fmtInt(lo.out)} others are left out${isNum(lo.first) ? `, ${fmtInt(lo.first)} of them questions the defending model met for the first time` : ""}.`));
  }
  // the three pooled figures say in their head which rounds they pool when the range is not every round
  const pooled = pooledLine(D.range, file, pf);
  if (pooled) for (const f of [stick, fade, chal]) if (f) markNotFollowing(f.el, pooled);
  if (specs.length && !D.win.length) b.body.append(el("p", { class: "ui-note tt-none" }, noneIn(D.range, "No round with questions trained on before")));
  else if (specs.length) {
    const rows = el("div", { class: "tt-rows" });
    b.body.append(rows);
    rowsOnAxis(rows, D, ctx, specs, GROUPS, state);
  }
  // the pooled figures are drawn once in the page, at the width they got
  for (const f of [stick, fade, chal]) if (f) guard("pooled figure", () => f.draw());
}

/** The one line of the block's closed fold-out: "trained once: +4.0 points · no measurable fade", the lift of the pooled
 *  once-trained questions and the verdict of "Does training fade?" ("fades: +6.0 after 1 to 5 rounds, +1.0 after 21 or more"
 *  when ranges stand apart: the widest such pair), from the same code as the two figures' readings, so they cannot disagree;
 *  without a fade verdict the lift alone. null while the file loads (`file` null) or when it has no paired rates for once (the
 *  figures are not drawn then). Pure: no DOM, no storage; pooled numbers, not the window. */
export function summary(core, file, ctx) {
  return guard("summary", () => {
    if (!file) return null;
    // the pooled tables of the reader's range when the pipeline pooled it (a preset), else over every round, which the line
    // then says on a range that is not every round, as the figures do
    const R = hasRange(ctx) ? shownRounds(core, ctx) : null;
    const pf = pooledFor(file, R);
    const rows = stickRows(timesOf(pf.file));
    const once = rows ? stickRead(rows).find((r) => r.t === 1) : null;
    if (!once) return null;
    const tail = R && !R.all && !pf.entry ? " (pooled over every round)" : "";
    const head = `trained once: ${signed(once.l.v)} points`;
    const v = fadeVerdict(recencyLifts(recencyRows(pf.file)));
    if (!v) return `${head}${tail}`;
    if (!v.wide) return `${head} · ${v.word}${tail}`;
    const { a, b } = v.wide;
    return `${head} · ${v.word}: ${signed(a.l.v)} ${a.words}, ${signed(b.l.v)} ${b.words}${tail}`;
  }, null);
}

export function render(mount, core, ctx) {
  // the page's selected round moves every head of the rows: draw the block again when it changes (one listener per page render)
  followSelection(mount, ctx, () => drawWithFile(mount, core, ctx, state, draw));
  drawWithFile(mount, core, ctx, state, draw);
}
