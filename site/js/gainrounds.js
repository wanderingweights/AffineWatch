// gainrounds.js - "Where the gain came from, round by round" on the Progress page: the round page's head-to-head count of
// every round's challenger (the winner, else the best scored entry), as small rows on one shared round axis (stack.js).
// Contract: render(mount, core, ctx), idempotent, clears mount itself, never throws on missing data. With no
// data/gain_rounds.json (or no round in it) the section draws nothing.
//
// The correction this section is built around: sorting questions by the defending model's own two answers builds in a pull
// (a question it passed twice can only be lost, one it failed twice can only be gained), so a model identical to the
// defending one shows a minus on the clear flips and a plus on the split questions. Points per class are therefore shown
// only as the excess over that yardstick (`identical`, per round in the data); net points only for groups chosen without
// this round's answers; groups picked by the answers only by their size (the data gives them no net): cut off, differs in
// form, guessed the answer, and the model disagrees with the key and the judges' rulings on those, whose list starts from the
// defending model's answers in every round, this one's included.
//
// One round for the whole block: the page's selected round (ctx.select, #round=N), else the newest crown with a chance estimate.
// The line above the rows names it ("Round 183 · winner uid 702"), its column is marked in every row, and every head reads it;
// pointing at a round moves every head to that round until the pointer leaves, a click keeps it.
//
// Rows, top to bottom, in their families (stack.js groups; a family of panels says how it is measured once, under its heading):
//   Against the defending model   Gain beyond chance: per round two bars from zero, the points beyond chance on questions the
//                                 defending model was sure of and unsure of, the total as a dot (filled: the winner; open: the
//                                 best entry of a round with no crown), a tick at the gain the crown bar asks for (bar x se)
//                                 Question by question: won, lost, unsure and same as lines (counts, or shares)
//   Where the points were made    a small panel per honest group with data (own training questions, crowned rounds only;
//                                 later removed as broken): the points made there in each round as a plain dot, its own
//                                 symmetric scale; By source and By topic the same (topics: the main four and Other topics, or
//                                 all, as the reader chose: topics.js)
//   Sizes only                    the model disagrees with the key (and wrong key or unclear question, by both judges); picked
//                                 out by the answers: ran out of length, differs in form, guessed the answer
//   Easy check and every entry    the challenger's easy-check pass rate against the defending model's two; every entry's gain
// No error bars on what happened in a round: a panel's uncertainty is in its reading (the mean over the rounds shown and in how
// many it is positive, leaving out crowns reverted by hand) and in the table view. Under the rows, one table view: a tab per
// row, a sub-tab per panel of a family.
//
// Data: data/gain_rounds.json (affinewatch/models.py GainRounds), one fetch per build, cached; core for the round axis, the
// outcome words and which rounds have a record. The rounds shown are range.js shownRounds(): the reader's range on Progress
// (the picker), the board's window (ctx.win) on a page without one; the block has no window switch of its own. The unit switch
// (counts | percent) is shared with the round page through localStorage "aw-gain-unit". ?hover=N shows the readout at round N.

import { el, svgEl, fmtInt, fmtNum, fmtPct, fmtRel, pctTick, MINUS } from "./util.js";
import { pal, glyph } from "./charts.js";
import { block, seg, table, goLink } from "./ui.js";
import * as readings from "./readings.js"; // gainOverTime, roundOutcome, fateWords, luck: read through the namespace
import { Stack, isPhone } from "./stack.js";
import { topicsAll, rememberTopics, TOPIC_SWITCH, topicIds, foldNets, foldCounts, topicName, otherTopics, OTHER } from "./topics.js";
import { shownRounds, hasRange, noneIn, signTestP } from "./range.js";

const d3 = window.d3;

const WINDOW = 30;
const UNIT_KEY = "aw-gain-unit";
const FILE = "data/gain_rounds.json";
const OUTLIER = 8; // points: a gain like round 163's +27 is drawn off the scale
const MOVING = ["gained", "lost", "split_pass", "split_fail"]; // the classes whose questions move the gain
const NO_DATA = "Not measured in these rounds.";

/* ---------------------------------------------------------------- small helpers */

const isNum = (v) => typeof v === "number" && Number.isFinite(v);
const num = (v) => (isNum(v) ? v : null);
const obj = (v) => (v && typeof v === "object" && !Array.isArray(v) ? v : {});
const arr = (v) => (Array.isArray(v) ? v : []);
const lastOf = (xs) => (xs.length ? xs[xs.length - 1] : null);

/** a signed number at d decimals: 1.13 -> "+1.1", -0.4 -> "−0.4", 0.04 -> "0.0" */
export function signed(v, d = 1) {
  if (!isNum(v)) return "n/a";
  const t = Math.abs(v).toFixed(d);
  return `${Number(t) === 0 ? "" : v > 0 ? "+" : MINUS}${t}`;
}
export const ptsTick = (v) => (v > 0 ? "+" : v < 0 ? MINUS : "") + String(Math.abs(Math.round(v * 100) / 100));
export const pct = (v) => fmtPct(v, 1);

/** call fn, and on an error log it and return `fallback`: one row that fails leaves the others standing */
export function guard(what, fn, fallback = null) {
  try {
    return fn();
  } catch (err) {
    console.error(`gain rounds: ${what} failed`, err);
    return fallback;
  }
}

/** the first value of `steps` at or above v */
export function stepUp(v, steps = [0.1, 0.2, 0.25, 0.5, 1, 1.5, 2, 3, 4, 5, 6, 8, 10, 15, 20, 30, 40, 50, 100]) {
  return steps.find((s) => s >= v - 1e-9) ?? Math.ceil(v);
}

/** the top of a scale from zero: the largest value with room, rounded up to a clean step */
export function topOf(vals, { least = 0, room = 1.12 } = {}) {
  const m = Math.max(least, ...vals.filter(isNum));
  if (!(m > 0)) return least || 1;
  return d3.scaleLinear().domain([0, m * room]).nice(3).domain()[1];
}

/** tick values in [lo, hi], at most n of them, at a step of 1, 2 or 5 times a power of ten */
export function ticksFor(lo, hi, n) {
  for (let c = n; c >= 1; c--) {
    const t = d3.ticks(lo, hi, c);
    if (t.length <= n) return t;
  }
  return [lo];
}

/** ticks of a symmetric scale [-c, c]: zero and whole steps either side */
export function symTicks(c) {
  const step = c <= 0.5 ? c : c <= 2 ? 1 : c <= 4 ? 2 : c <= 10 ? 5 : 10;
  const out = [];
  for (let t = -Math.floor(c / step + 1e-9) * step; t <= c + 1e-9; t += step) out.push(Number(t.toFixed(6)));
  return out;
}

/** the lighter step of the accent for the split questions: the accent mixed a little over a quarter of the way to the page,
 *  which keeps it at 3:1 or more on the page in both themes (the --accent-lt token is lighter than that on white) */
export function splitTone(P) {
  try {
    return d3.interpolateRgb(P.accent, P.surface)(0.27);
  } catch {
    return P.accentLt;
  }
}

/* ---------------------------------------------------------------- the unit: counts or percent, shared with the round page */

let unitMemo = null; // the choice when localStorage is blocked

/** the unit of question counts, "count" | "percent": shared with the round page and every block on data/gain_rounds.json
 *  through localStorage "aw-gain-unit", kept in memory for this page when storage is blocked */
export function readUnit() {
  try {
    const v = localStorage.getItem(UNIT_KEY);
    if (v === "percent" || v === "count") return v;
  } catch {
    /* storage blocked (a private window): the choice of this visit */
  }
  return unitMemo ?? "count";
}

export function writeUnit(unit) {
  unitMemo = unit;
  try {
    localStorage.setItem(UNIT_KEY, unit);
  } catch {
    /* the switch still works for this visit */
  }
}

/* ---------------------------------------------------------------- the file: one fetch per build */

const cache = { key: null, status: "idle", data: null, promise: null, prev: null }; // prev: the last good file, of any build

const buildKey = (core) => String(core?.meta?.build_id ?? core?.meta?.built_at ?? "");

/** a usable file: an object with at least one round that has a round number */
function valid(d) {
  return d && typeof d === "object" && arr(d.rounds).some((r) => r && isNum(r.round));
}

async function fetchJson(url, fresh) {
  const res = await fetch(fresh ? `${url}?t=${Date.now()}` : url, { cache: fresh ? "no-store" : "no-cache" });
  if (!res.ok) return null;
  return res.json();
}

/** the file of this build: { status: "ok", data } | { status: "missing" } | { status: "loading", promise } */
function fileFor(key) {
  if (cache.key === key && cache.status !== "idle") return cache;
  const fresh = cache.key !== null; // a new build after the first: past any cached copy
  cache.key = key;
  cache.status = "loading";
  cache.data = null;
  const p = (async () => {
    let d = null;
    try {
      d = await fetchJson(FILE, fresh);
    } catch {
      d = null; // no file, or not JSON: the section draws nothing
    }
    if (cache.key !== key) return;
    cache.status = valid(d) ? "ok" : "missing";
    cache.data = valid(d) ? d : null;
    if (cache.data) cache.prev = cache.data;
  })();
  cache.promise = p;
  return cache;
}

/* ---------------------------------------------------------------- one round of the file, in the page's terms */

function roundOf(r) {
  const p = obj(r.points);
  const y = obj(r.identical);
  const pt = (k) => num(p[k]) ?? 0;
  const yard = MOVING.every((k) => isNum(y[k]));
  const clear = pt("gained") + pt("lost");
  const split = pt("split_pass") + pt("split_fail");
  const gain = num(r.gain) ?? clear + split;
  const se = num(r.se);
  const bar = num(r.bar);
  return {
    round: r.round,
    uid: num(r.uid),
    winner: r.role === "winner",
    n: num(r.n) ?? 0,
    counts: obj(r.counts),
    points: p,
    yard,
    clear,
    split,
    idClear: yard ? y.gained + y.lost : null,
    idSplit: yard ? y.split_pass + y.split_fail : null,
    exClear: yard ? clear - (y.gained + y.lost) : null,
    exSplit: yard ? split - (y.split_pass + y.split_fail) : null,
    gain,
    se,
    bar,
    barGain: bar !== null && se !== null ? bar * se : null,
    groups: obj(r.groups),
    bySource: obj(r.by_source),
    byTopic: obj(r.by_topic),
    easy: r.easy && typeof r.easy === "object" ? r.easy : null,
    entries: arr(r.entries).filter((e) => e && isNum(e.gain)),
    raw: r, // the round as the file has it: other blocks on this file read their own fields from it
  };
}

/* ---------------------------------------------------------------- the data of the window */

export function windowData(core, ctx, file, P, phone) {
  const rows = arr(file.rounds)
    .filter((r) => r && isNum(r.round))
    .map(roundOf)
    .sort((a, b) => a.round - b.round);
  if (!rows.length) return null;
  const axis = [...new Set([...arr(core?.rounds).map((r) => r && r.round).filter(isNum), ...rows.map((r) => r.round)])].sort((a, b) => a - b);
  // the rounds shown: the page's range (Progress) or the board's window (range.js)
  const W = shownRounds(core, ctx, axis);
  const winAll = W.all;
  const shown = W.rounds;
  const first = W.first;
  const last = W.last;
  const inWin = (r) => W.has(r);
  const known = ctx.ix && ctx.ix.rounds instanceof Map ? ctx.ix.rounds : new Map(arr(core?.rounds).filter((r) => r && isNum(r.round)).map((r) => [r.round, r]));
  const left = new Set(arr(guard("luck", () => readings.luck?.(core)?.leftOut, [])).filter(isNum)); // crowns reverted by hand
  const win = rows.filter((r) => inWin(r.round));
  // the one round every head reads: the page's selection (ctx.select, #round=N) when the rounds shown have it, else the newest
  // crown with a chance estimate, else the newest crown, else the newest round
  const chosen = isNum(ctx.selected) && win.some((x) => x.round === ctx.selected) ? ctx.selected : null;
  const crowns = win.filter((x) => x.winner);
  const fallback = [...crowns].reverse().find((x) => x.yard) || lastOf(crowns) || lastOf(win);
  return {
    sel: chosen ?? fallback?.round ?? null,
    selUser: chosen !== null,
    rounds: shown, // every round of the window, those without data too (a line breaks there)
    range: W, // range.js shownRounds: the words of the range ("rounds 175 to 186"), and whether the page has the picker
    core,
    ctx,
    file,
    P,
    phone,
    split: splitTone(P),
    unit: readUnit(),
    all: rows,
    axis,
    winAll,
    first,
    last,
    win,
    R: new Map(win.map((r) => [r.round, r])),
    known,
    left,
    outcome: new Map(),
  };
}

/** a link to a round's record when the data has the round, else its number as text */
export function roundLink(D, r, text = `round ${r}`) {
  return D.known.has(r) ? el("a", { class: "bd-rl", href: D.ctx.href({ round: r }) }, text) : text;
}

/** who the challenger of a round is, in the names of roles.js: "Winner uid 702", "Entry uid 411" */
export function challengerName(x) {
  if (!x || x.uid === null) return x && x.winner ? "Winner" : "Best entry";
  return x.winner ? `Winner uid ${x.uid}` : `Entry uid ${x.uid}`;
}

/** a round's outcome in the words of readings.roundOutcome (null when it cannot word it), worked out once per draw */
function outcomeWords(D, r) {
  if (!D.outcome.has(r)) D.outcome.set(r, guard("roundOutcome", () => readings.roundOutcome?.(D.core, r)?.line ?? null));
  return D.outcome.get(r);
}

/** a short reading of a head on one line: numbers at the reading size, each with its short word in the quiet small type, a
 *  dot between them, and the unit once at the end: "+1.5 sure · +0.4 unsure · +1.9 total (points)" */
/** A head's reading line, words first, with real spaces in the markup so that copied text and screen readers get them:
 *  "Round 183: won 8.9% · lost 8.8% · unsure 36.5% · same 45.8% of questions". parts: [[word, value], ...] in order (a null
 *  word: the value alone; a null part is skipped); a word stays on one line with its value, and `unit` (the unit, and of what)
 *  follows the last value. */
export function roundReading(r, parts, unit = "") {
  const out = [];
  const list = parts.filter(Boolean);
  if (r !== null && r !== undefined) out.push(el("span", { class: "gr-rd" }, `Round ${r}:`), " ");
  list.forEach(([w, v], i) => {
    if (i) out.push(" ", el("span", { class: "gr-sep" }, "·"), " ");
    out.push(w ? el("span", { class: "gr-pair" }, el("span", { class: "gr-w" }, w), " ", el("span", { class: "gr-n" }, v)) : el("span", { class: "gr-n" }, v));
  });
  if (unit) out.push(" ", el("span", { class: "gr-w gr-unit" }, unit));
  // three numbers or more take the title size, so the line wraps less in the head beside the chart
  return [el("span", { class: `gr-line${list.length >= 3 ? " gr-many" : ""}` }, ...out)];
}

/** the reading line of a round with nothing to show: "Round 186: no crown, so no own training questions" */
export function roundNone(r, words) {
  return [el("span", { class: "gr-rd" }, `Round ${r}:`), " ", el("span", { class: "gr-w" }, words)];
}

/** numbers each followed by its word, "+1.5 sure · +0.4 unsure (points)", with real spaces: for a block that keeps that order */
export function dotReading(parts, unit = null) {
  const out = [];
  parts.forEach(([n, w], i) => {
    if (i) out.push(" ", el("span", { class: "gr-sep" }, "·"), " ");
    out.push(el("span", { class: "gr-pair" }, el("span", { class: "gr-n" }, n), " ", el("span", { class: "gr-w" }, w)));
  });
  if (unit) out.push(" ", el("span", { class: "gr-w gr-unit" }, unit));
  return out;
}

/** a reading of two numbers, each followed by its word in the quiet small type ("+1.1 clear · +0.8 split"), with real spaces */
export function pairReading(parts) {
  const out = [];
  parts.forEach(([n, w], i) => {
    if (i) out.push(" ", el("span", { class: "gr-sep" }, "·"), " ");
    out.push(el("span", { class: "gr-pair" }, el("span", { class: "gr-n" }, n), " ", el("span", { class: "gr-w" }, w)));
  });
  return out;
}

/** The key above a chart (the house rule: no names on the plot): its series in the order they are drawn, each with the
 *  plot's own mark (charts.js glyph kinds) */
export function keyAbove(items) {
  return el("div", { class: "ui-legend gr-keyabove" }, ...items.map((it) => el("span", { class: "ui-key" }, glyph(it.kind || "line", it.color), it.label)));
}

/** A sparse axis that keeps zero in view: the values' range snapped out to the first step of 1, 2, 4, 5, 10, 20 or 50 that
 *  needs at most four ticks. { domain, ticks } */
export function sparseAxis(vals, least = 1) {
  const lo0 = Math.min(0, ...vals);
  const hi0 = Math.max(least, ...vals);
  for (const step of [1, 2, 4, 5, 10, 20, 50, 100]) {
    const lo = Math.floor(lo0 / step) * step;
    const hi = Math.ceil(hi0 / step) * step;
    const n = Math.round((hi - lo) / step) + 1;
    if (n <= 4) return { domain: [lo, hi], ticks: Array.from({ length: n }, (_, i) => lo + i * step) };
  }
  return { domain: [lo0, hi0], ticks: [lo0, 0, hi0] };
}

const GAP = 1.5; // px of page between the stacked parts of a column

/** The crown bar across the rounds as one thin step line (the gain each round's bar asked for: it changed at round 163 and
 *  moves a little with each round's standard error), broken where a round has none or it leaves the scale [lo, hi] */
function barStep(p, data, lo, hi, color) {
  const u = p.unit;
  let d = "";
  let prev = null;
  for (const x of data) {
    const v = x.barGain !== null && x.barGain !== undefined ? x.barGain * 100 : null;
    if (!isNum(v) || v < lo || v > hi) {
      prev = null;
      continue;
    }
    const y = Math.round(p.y(v)) + 0.5;
    const x1 = p.x(x.round) + u / 2;
    d += prev !== null && prev === x.round - 1 ? `V${y}H${x1}` : `M${p.x(x.round) - u / 2},${y}H${x1}`;
    prev = x.round;
  }
  if (d) p.layer("line").append(svgEl("path", { d, fill: "none", stroke: color, "stroke-width": 1.5, "stroke-linejoin": "round", class: "gr-barline" }));
}

/** One column's parts, each from its start to its end value (in the chart's units), drawn on Plot `p` at `cx`, `bw` wide; a part
 *  stacked on another stands GAP px of page off it; values beyond the scale are cut at its edge. Each part's rect carries
 *  data-round, data-class and data-v (`attrs`). */
function columnParts(p, cx, bw, parts, attrs) {
  for (const q of parts) {
    const ya = p.y(q.a);
    const yb = p.y(q.b);
    const dir = Math.sign(yb - ya);
    const y0 = q.a !== 0 ? ya + dir * GAP : ya;
    if (dir === 0 || (yb - y0) * dir < 0.5) continue;
    p.layer("area").append(svgEl("rect", { x: cx - bw / 2, y: Math.min(y0, yb), width: bw, height: Math.abs(yb - y0), fill: q.color, ...attrs(q) }));
  }
}

/** a round's sure and unsure points (in points) as one column: of the same sign the unsure part stacks on the sure one; of
 *  opposite signs each stands from zero on its own side. { segs: [{ cls, a, b }], lo, hi } */
function stackOf(sure, unsure) {
  const segs = sure * unsure >= 0 ? [{ cls: "clear", a: 0, b: sure }, { cls: "split", a: sure, b: sure + unsure }] : [{ cls: "clear", a: 0, b: sure }, { cls: "split", a: 0, b: unsure }];
  const ends = segs.flatMap((g) => [g.a, g.b]);
  return { segs, lo: Math.min(...ends), hi: Math.max(...ends) };
}

/* ================================================================ the rows */

/* ---- 1. Gain against an identical model, by kind of question */

function gainHow(D) {
  const ys = D.win.filter((x) => x.yard);
  const mc = ys.length ? ys.reduce((s, x) => s + x.idClear, 0) / ys.length : null;
  const ms = ys.length ? ys.reduce((s, x) => s + x.idSplit, 0) / ys.length : null;
  const size = mc !== null ? ` In the rounds shown, chance alone comes to ${signed(mc * 100, 1)} points on sure questions and ${signed(ms * 100, 1)} on unsure ones.` : "";
  return [
    "The validator scores the challenger against both tries of the defending model: +1 for a question the defending model failed twice and the challenger passed (won), −1 the other way round (lost), and ±½ where the defending model got 1 of 2 (unsure). Sure: it got both tries right or both wrong.",
    `Chance is what a model no better than the defending one would score. Sorting questions by the defending model’s own tries builds in a pull: a question it got right twice can only be lost, one it got wrong twice can only be won, so chance alone shows a minus on sure questions and as large a plus on unsure ones.${size}`,
    "The bars are the challenger’s points beyond chance, on sure and on unsure questions; they add up to its total gain, the dot. Chance is estimated for each round from the defending model’s record on every question in earlier rounds; a round with too few earlier answers shows the total only. The tick is the gain the crown bar asks for: the gain whose signal equals the bar.",
  ];
}

function gainRow(D) {
  const { P } = D;
  const data = D.win;
  const stackAt = (x) => (x.yard && isNum(x.exClear) && isNum(x.exSplit) ? stackOf(x.exClear * 100, x.exSplit * 100) : null);
  // the scale: the values within OUTLIER points, in steps that keep three or four ticks; a round beyond it is capped
  const vals = data
    .flatMap((x) => {
      const st = stackAt(x);
      return [x.gain * 100, x.barGain !== null ? x.barGain * 100 : null, st ? st.lo : null, st ? st.hi : null];
    })
    .filter((v) => isNum(v) && Math.abs(v) < OUTLIER);
  const ax = sparseAxis(vals.map((v) => v * 1.04));
  const [lo, hi] = ax.domain;
  const at = D.R;
  // the reading line: the values of the round every head reads (none on the plot)
  const headAt = (r) => {
    const x = at.get(r);
    if (!x) return { reading: roundNone(r, "no result") };
    const total = ["total", signed(x.gain * 100)];
    const bar = x.barGain !== null ? ["crown bar", signed(x.barGain * 100)] : null;
    if (!x.yard) return { reading: roundReading(r, [total, bar], "points; chance not estimated (too few earlier answers)") };
    return { reading: roundReading(r, [["sure", signed(x.exClear * 100)], ["unsure", signed(x.exSplit * 100)], total, bar], "points") };
  };
  return {
    id: "gain",
    group: "kind",
    name: "Gain beyond chance",
    reading: headAt(D.sel).reading,
    headAt,
    how: gainHow(D),
    key: [
      { label: "sure", color: P.accent, kind: "bar" },
      { label: "unsure", color: D.split, kind: "bar" },
      { label: "total", color: P.ink2, kind: "dot" },
      { label: "total, no crown", color: P.ink2, kind: "dot-o" },
      { label: "crown bar", color: P.ink3, kind: "step" },
    ],
    height: 220,
    margin: { t: 16, b: 10 },
    y: { domain: ax.domain },
    ticks: ax.ticks,
    format: ptsTick,
    draw(p) {
      if (!data.length) return p.note(NO_DATA);
      p.rule(0, { color: P.axis });
      const u = p.unit;
      const bw = Math.max(3, Math.min(14, u * 0.5));
      barStep(p, data, lo, hi, P.ink3);
      const r0 = D.phone ? 3.2 : 3.8;
      for (const x of data) {
        const cx = p.x(x.round);
        const st = stackAt(x);
        if (st) {
          const parts = st.segs.map((g) => ({ ...g, color: g.cls === "clear" ? P.accent : D.split, v: g.cls === "clear" ? x.exClear * 100 : x.exSplit * 100 }));
          columnParts(p, cx, bw, parts, (q) => ({ "data-round": x.round, "data-class": q.cls, "data-v": q.v }));
        }
        const g = x.gain * 100;
        // beyond the scale: a small cap at the edge with the value, never a stretched axis
        if (g > hi) {
          p.offTop(cx, { color: P.ink2, text: `${signed(g, 0)} points`, href: D.known.has(x.round) ? D.ctx.href({ round: x.round }) : null });
          continue;
        }
        if (g < lo) {
          offBottom(p, cx, P.ink2);
          continue;
        }
        if (st && st.hi > hi) p.offTop(cx, { color: P.ink2 });
        if (st && st.lo < lo) offBottom(p, cx, P.ink2);
        if (x.winner) p.dot(cx, p.y(g), { r: r0, fill: P.ink2 });
        else p.ring(cx, p.y(g), r0 - 0.4, P.ink2, { width: 1.6 });
      }
    },
    readout(r) {
      const x = at.get(r);
      if (!x) return [];
      const out = [];
      if (x.yard) {
        out.push({ label: "Sure, beyond chance", text: `${signed(x.exClear * 100)} points`, color: P.accent, kind: "bar" });
        out.push({ label: "Unsure, beyond chance", text: `${signed(x.exSplit * 100)} points`, color: D.split, kind: "bar" });
      } else out.push({ label: "Chance", text: "no estimate", color: null });
      out.push({ label: "Total gain", text: `${signed(x.gain * 100)} points`, color: P.ink2, kind: x.winner ? "dot" : "dot-o" });
      if (x.barGain !== null) out.push({ label: "Crown bar", text: `${signed(x.barGain * 100)} points`, color: P.ink3, kind: "line" });
      return out;
    },
    table: {
      label: "Gain",
      caption: "Gain beyond chance, and the points of each kind of question, newest round first",
      note: "Points of gain. Beyond chance: the points minus what a model no better than the defending one would score.",
      columns: [
        { key: "who", label: "Challenger", get: (x) => challengerName(x) },
        { key: "gain", label: "Total", num: true, get: (x) => x.gain * 100, format: (v) => signed(v) },
        { key: "exClear", label: "Sure, beyond chance", num: true, get: (x) => (x.yard ? x.exClear * 100 : null), format: (v) => (isNum(v) ? signed(v) : "") },
        { key: "exSplit", label: "Unsure, beyond chance", num: true, get: (x) => (x.yard ? x.exSplit * 100 : null), format: (v) => (isNum(v) ? signed(v) : "") },
        ...MOVING.map((k) => ({ key: `p_${k}`, label: { gained: "Won", lost: "Lost", split_pass: "Unsure, passed", split_fail: "Unsure, failed" }[k], num: true, get: (x) => (isNum(x.points[k]) ? x.points[k] * 100 : null), format: (v) => (isNum(v) ? signed(v) : "") })),
      ],
    },
  };
}

/** a value off the bottom of the scale: a small triangle pointing down at the bottom edge */
export function offBottom(p, px, color) {
  p.shape("triangle", px, p.bottom - 1, 4.6, color, { rotate: 180 });
}

/* ---- 2. Question by question */

const CLASS_ROWS = [
  { key: "gained", label: "won", name: "Won" },
  { key: "lost", label: "lost", name: "Lost" },
  { key: "split", label: "unsure", name: "Unsure" },
  { key: "same", label: "same", name: "Same" },
];

function classesHow() {
  return [
    "Every scored question of the round’s test, by the challenger’s result against the defending model’s two tries. Won: the defending model failed both and the challenger passed. Lost: it passed both and the challenger failed. Unsure: it got 1 of 2. Same: the challenger did as the defending model did on a question it was sure of.",
    "These counts are exact; what they say about the gain is in the row above, beyond chance. In percent, each count is a share of the round’s scored questions. The table view splits unsure and same by what the challenger did.",
  ];
}

/** the four shades of "Question by question": won and lost the pair the eye compares (the accent and the ink), unsure and same
 *  in greys */
function classColors(D) {
  const { P } = D;
  let light = P.grey;
  try {
    light = d3.interpolateRgb(P.grey, P.surface)(0.45);
  } catch {
    /* the grey itself */
  }
  return { gained: P.accent, lost: P.ink2, split: P.grey, same: light };
}

function classesRow(D) {
  const { P, unit } = D;
  const color = classColors(D);
  const count = (x, k) => (k === "same" ? (num(x.counts.both_pass) ?? 0) + (num(x.counts.both_fail) ?? 0) : num(x.counts[k]));
  const at = new Map();
  for (const r of D.rounds) {
    const x = D.R.get(r);
    if (!x || !(x.n > 0)) continue;
    const c = Object.fromEntries(CLASS_ROWS.map((k) => [k.key, count(x, k.key)]));
    if (CLASS_ROWS.some((k) => !isNum(c[k.key]))) continue;
    at.set(r, { n: x.n, c, s: Object.fromEntries(CLASS_ROWS.map((k) => [k.key, c[k.key] / x.n])) });
  }
  const fmt = unit === "percent" ? pct : (v) => fmtInt(v);
  const show = (d, k) => (unit === "percent" ? pct(d.s[k]) : fmtInt(d.c[k]));
  const deep = Math.max(0.05, ...[...at.values()].map((d) => d.s.lost));
  const lo = -Math.ceil(deep * 20) / 20;
  // the reading line: the round every head reads, in the unit chosen; the other unit is in the hover and the table view
  const headAt = (r) => {
    const d = at.get(r);
    if (!d) return { reading: roundNone(r, "no result") };
    return { reading: roundReading(r, CLASS_ROWS.map((k) => [k.label, show(d, k.key)]), unit === "percent" ? "of questions" : `of ${fmtInt(d.n)} questions`) };
  };
  return {
    id: "classes",
    group: "kind",
    name: "Question by question",
    reading: headAt(D.sel).reading,
    headAt,
    how: classesHow(),
    key: CLASS_ROWS.map((k) => ({ label: k.label, color: color[k.key], kind: "bar" })),
    height: 190,
    margin: { t: 10, b: 10 },
    y: { domain: [lo, 1] },
    ticks: [0, 0.5, 1],
    format: pctTick,
    draw(p) {
      if (!at.size) return p.note(NO_DATA);
      p.rule(0, { color: P.axis });
      const bw = Math.max(3, Math.min(14, p.unit * 0.5));
      for (const [r, d] of at) {
        // lost below the zero line and won above it, so the two meet at zero; unsure and same stack on won
        const { gained: w, lost: l, split: u, same: m } = d.s;
        const parts = [
          { cls: "lost", a: 0, b: -l },
          { cls: "gained", a: 0, b: w },
          { cls: "split", a: w, b: w + u },
          { cls: "same", a: w + u, b: w + u + m },
        ].map((q) => ({ ...q, color: color[q.cls] }));
        columnParts(p, p.x(r), bw, parts, (q) => ({ "data-round": r, "data-class": q.cls, "data-v": d.s[q.cls] }));
      }
    },
    readout(r) {
      const d = at.get(r);
      if (!d) return [];
      return CLASS_ROWS.map((k) => ({ label: k.name, text: `${pct(d.s[k.key])} · ${fmtInt(d.c[k.key])} of ${fmtInt(d.n)}`, color: color[k.key], kind: "bar" }));
    },
    table: {
      label: "Questions",
      caption: "Question by question, newest round first",
      note: unit === "percent" ? "Shares of the round’s scored questions." : "Scored questions of the round’s test.",
      columns: [
        { key: "n", label: "Scored", num: true, get: (x) => x.n, format: (v) => fmtInt(v) },
        ...["gained", "lost", "split_pass", "split_fail", "both_pass", "both_fail"].map((k) => ({
          key: `c_${k}`,
          label: { gained: "Won", lost: "Lost", split_pass: "Unsure, passed", split_fail: "Unsure, failed", both_pass: "Same, both passed", both_fail: "Same, both failed" }[k],
          num: true,
          get: (x) => {
            const c = num(x.counts[k]);
            return c === null ? null : unit === "percent" ? (x.n > 0 ? c / x.n : null) : c;
          },
          format: (v) => (isNum(v) ? fmt(v) : ""),
        })),
      ],
    },
  };
}

/* ---- 3 and 4. Net points by group, by source and by topic: one small panel per group */

const GROUP_LABEL = { file: "Own training questions", broken: "Later removed as broken" };
const GROUP_SHORT = { file: "Own training", broken: "Removed as broken" };
const GROUP_NOUN = { file: "own training questions", broken: "questions later removed as broken" }; // "No … in round 186."
// chosen without this round's answers: their net points are honest. The model disagrees with the key, and the judges' rulings
// on those questions, come by size only (keyRow): their list starts from the defending model's answers, this round's included
const HONEST = ["file", "broken"];
const SOURCES = ["miner", "original", "screened"];
const SOURCE_LABEL = { miner: "Miner-submitted", original: "Original pool", screened: "Screened imports" };
const MAX_TOPICS = 8;
const CLASS_IDS = ["gained", "lost", "split_pass", "split_fail", "both_pass", "both_fail"];
const CLASS_LABEL = { gained: "Won", lost: "Lost", split_pass: "Unsure, passed", split_fail: "Unsure, failed", both_pass: "Same, both passed", both_fail: "Same, both failed" };

/** one group of one round: { n, net, se, counts, share } (net and se as fractions of the test); null when the round has no
 *  question in it or no net for it */
function groupOf(x, family, key) {
  const src = family === "group" ? x.groups : family === "source" ? x.bySource : x.byTopic;
  const g = obj(src[key]);
  const n = num(g.n) ?? 0;
  const net = num(g.net);
  if (!(n > 0) || net === null) return null;
  return { n, net, se: num(g.se), counts: obj(g.counts), share: x.n > 0 ? n / x.n : null };
}

const familyHow = {
  group: (D) => [
    "The part of the round’s gain made on a group’s questions, weighted as the validator weighs them and taken over all the round’s scored questions, in points. Chance alone would sit at zero here, give or take luck: these groups are chosen without looking at the round’s answers, so they carry no built-in pull.",
    "Each dot is what happened in a round. Whether a group adds points in general is in the reading: the mean over the rounds shown and in how many of them it is positive. Each round’s standard error is in the table view.",
    "Own training questions: the questions of the round’s test that the crowned file trained on, so crowned rounds only. Later removed as broken: on today’s removed-as-broken list.",
    "The questions the model disagrees with the key on, and the judges’ rulings on them, have no panel here: their list starts from the defending model’s answers in every round, these rounds’ included, so their points lean above zero by construction. Their size is under Sizes only.",
    `Each panel has its own scale. Its reading is the mean over the rounds shown and in how many of them it is positive${leftWords(D)}; the line under it is the round every head reads.`,
  ],
  source: (D) => [
    "Points made on the questions of each source, measured as for Where the points were made. The three sources split the test, so in every round their points add up to the gain.",
    `Each panel has its own scale. The reading is the mean over the rounds shown and in how many of them it is positive${leftWords(D)}; each round’s standard error is in the table view.`,
  ],
  topic: (D) => [
    "Points made on the questions of each topic, measured as for Where the points were made. The topics split the questions the judges tagged, so their points add up to the gain on those.",
    "Main topics draws the four large topics on their own and folds the others into Other topics: its points are their sum and its standard error the root of their summed squares (they share no question). All topics draws each.",
    `Each panel has its own scale. The reading is the mean over the rounds shown and in how many of them it is positive${leftWords(D)}; each round’s standard error is in the table view.`,
  ],
};

/** the rounds the readings leave out, in words: crowns reverted by hand */
function leftWords(D) {
  const ls = [...D.left].filter((r) => r >= D.first && r <= D.last).sort((a, b) => a - b);
  if (!ls.length) return "";
  return `, leaving out ${ls.length === 1 ? `round ${ls[0]}` : `rounds ${ls.join(", ")}`}, whose crown was reverted by hand`;
}

/** the size of a group as the unit asks: its questions a round, or their share of the scored questions */
function sizeText(D, g) {
  return D.unit === "percent" ? (isNum(g.share) ? pct(g.share) : "") : `${fmtInt(g.n)} ${g.n === 1 ? "question" : "questions"}`;
}

/** a symmetric scale that holds the dots (rounds left out of the readings do not set it) */
function panelScale(pts) {
  const ext = pts.map((g) => Math.abs(g.net * 100));
  return stepUp(Math.max(0.1, ...ext) * 1.1, [0.1, 0.2, 0.5, 1, 1.5, 2, 3, 5, 10, 20, 50, 100]);
}

/** One small panel: points of one group per round (net points of the gain, or any { n, net, se } a block gives), each round
 *  a plain dot (what happened: its standard error is in the table view); null when no round shown has it. o = { family, key, name, short?, crowned?, get?(x) -> group
 *  or null, more? (context nodes after the reading's words), table?: { caption, note, columns(dec) } } */
export function panel(D, o) {
  const { family, key, name, short, crowned = false } = o;
  const { P } = D;
  const pts = [];
  for (const r of D.rounds) {
    const x = D.R.get(r);
    if (!x || (crowned && !x.winner)) continue;
    const g = o.get ? o.get(x) : groupOf(x, family, key);
    if (g) pts.push({ ...g, x: r, winner: x.winner });
  }
  if (!pts.length) return null;
  const used = pts.filter((g) => !D.left.has(g.x));
  const mean = used.length ? used.reduce((s, g) => s + g.net, 0) / used.length : null;
  const above = used.filter((g) => g.net > 0).length;
  const C = panelScale(used.length ? used : pts);
  const dec = (v) => (Math.abs(v) < 1 ? 2 : 1);
  const unitWord = crowned ? "crown" : "round";
  const at = new Map(pts.map((g) => [g.x, g]));
  const noun = o.noun || `${name.toLowerCase()} questions`;
  // the reading line: the round every head reads (or the one pointed at)
  const headAt = (r) => {
    const g = at.get(r);
    const x = D.R.get(r);
    if (g) return { reading: roundReading(r, [[null, signed(g.net * 100, dec(g.net * 100))]], `points on ${D.unit === "percent" && isNum(g.share) ? `${pct(g.share)} of questions` : `${fmtInt(g.n)} ${g.n === 1 ? "question" : "questions"}`}`) };
    if (crowned && x && !x.winner) return { reading: roundNone(r, `no crown, so no ${noun}`) };
    return { reading: roundNone(r, `no ${noun}`) };
  };
  // the line under it: the rounds shown
  const over = mean !== null ? `Over the ${used.length} ${unitWord}${used.length === 1 ? "" : "s"} shown: mean ${signed(mean * 100, dec(mean * 100))} points a ${unitWord}, positive in ${above}.` : "Only in a round reverted by hand, which the mean leaves out.";
  const fmtCell = (g, k) => {
    const c = num(obj(g.counts)[k]);
    if (c === null) return null;
    return D.unit === "percent" ? (g.n > 0 ? c / g.n : null) : c;
  };
  return {
    id: `${family}-${key}`,
    group: family,
    family,
    name,
    reading: headAt(D.sel).reading,
    context: [over, o.more ? [" ", ...[o.more].flat()] : null],
    headAt,
    height: 92,
    margin: { t: 10, b: 10 },
    y: { domain: [-C, C] },
    ticks: [-C, 0, C],
    format: ptsTick,
    draw(p) {
      p.rule(0, { color: P.axis });
      const r0 = D.phone ? 2.6 : 3.2;
      for (const g of pts) {
        const cx = p.x(g.x);
        const v = g.net * 100;
        if (v > C || v < -C) {
          if (v > C) p.offTop(cx, { color: P.accent, text: `${signed(v, 1)} points`, href: D.known.has(g.x) ? D.ctx.href({ round: g.x }) : null });
          else offBottom(p, cx, P.accent);
          continue;
        }
        if (g.winner) p.dot(cx, p.y(v), { r: r0, fill: P.accent });
        else p.ring(cx, p.y(v), r0 - 0.3, P.accent, { width: 1.5 });
      }
    },
    readout(r) {
      const g = at.get(r);
      if (!g) return [];
      return [{ label: short || name, text: `${signed(g.net * 100, dec(g.net * 100))} points · ${sizeText(D, g)}`, color: P.accent, kind: g.winner ? "dot" : "dot-o" }];
    },
    table: {
      label: short || name,
      caption: o.table?.caption || `${name}: net points and the classes of its questions, newest round first`,
      note: o.table?.note || (D.unit === "percent" ? "Points made on the group’s questions, ± two standard errors. Questions: share of the round’s scored questions; each kind: share of the group’s own questions." : "Points made on the group’s questions, ± two standard errors. Questions in the group, and of each kind."),
      rows: () => [...pts].reverse().map((g) => ({ ...g, round: g.x })),
      columns: o.table?.columns
        ? o.table.columns(dec)
        : [
            { key: "net", label: "Points", num: true, get: (g) => g.net * 100, format: (v, g) => `${signed(v, dec(v))}${g.se !== null ? ` ± ${fmtNum(2 * g.se * 100, dec(v))}` : ""}` },
            { key: "n", label: "Questions", num: true, get: (g) => (D.unit === "percent" ? g.share : g.n), format: (v) => (isNum(v) ? (D.unit === "percent" ? pct(v) : fmtInt(v)) : "") },
            ...CLASS_IDS.map((k) => ({ key: `c_${k}`, label: CLASS_LABEL[k], num: true, get: (g) => fmtCell(g, k), format: (v) => (isNum(v) ? (D.unit === "percent" ? pct(v) : fmtInt(v)) : "") })),
          ],
    },
  };
}

function groupPanels(D) {
  return HONEST.map((k) => guard(`panel ${k}`, () => panel(D, { family: "group", key: k, name: GROUP_LABEL[k], short: GROUP_SHORT[k], noun: GROUP_NOUN[k], crowned: k === "file" }))).filter(Boolean);
}

function sourcePanels(D) {
  const labels = { ...SOURCE_LABEL, ...obj(D.core?.meta?.group_labels) };
  return SOURCES.map((k) => guard(`panel ${k}`, () => panel(D, { family: "source", key: k, name: labels[k] }))).filter(Boolean);
}

/** a round's topic groups as drawn: each main topic as the file has it and "Other topics" folded from the rest (topics.js),
 *  or every topic; the folded group's classes are the sums of its topics' */
function foldedTopics(x, order, all) {
  const out = foldNets(x.byTopic, order, all);
  if (out[OTHER]) {
    const counts = {};
    for (const k of CLASS_IDS) counts[k] = foldCounts(Object.fromEntries(otherTopics(order).map((t) => [t, num(obj(obj(x.byTopic[t]).counts)[k])])), order, all)[OTHER];
    out[OTHER] = { ...out[OTHER], counts };
  }
  return out;
}

function topicPanels(D) {
  const t = obj(D.file.topics);
  const names = obj(t.labels);
  const seen = new Map(); // topic -> questions over the rounds shown, to order topics the index does not list
  for (const x of D.win) for (const [k, g] of Object.entries(x.byTopic)) seen.set(k, (seen.get(k) || 0) + (num(obj(g).n) ?? 0));
  const listed = arr(t.order).filter((k) => typeof k === "string" && seen.has(k));
  const order = [...listed, ...[...seen.keys()].filter((k) => !listed.includes(k)).sort((a, b) => seen.get(b) - seen.get(a))];
  const all = topicsChoice();
  const folded = new Map(D.win.map((x) => [x.round, foldedTopics(x, order, all)]));
  const name = (k) => (k === OTHER ? topicName(k, names) : typeof names[k] === "string" && names[k] ? names[k] : k.replace(/_/g, " "));
  const others = otherTopics(order).map((k) => name(k).toLowerCase());
  return topicIds(order, all)
    .slice(0, MAX_TOPICS)
    .map((k) =>
      guard(`panel ${k}`, () =>
        panel(D, {
          family: "topic",
          key: k,
          name: name(k),
          get: (x) => {
            const g = obj(folded.get(x.round)?.[k]);
            const n = num(g.n) ?? 0;
            return n > 0 && isNum(g.net) ? { n, net: g.net, se: num(g.se), counts: obj(g.counts), share: x.n > 0 ? n / x.n : null } : null;
          },
          more: k === OTHER && others.length ? `It holds ${others.join(", ")}.` : null,
        })
      )
    )
    .filter(Boolean);
}

/* ---- 5. Groups defined by the answers: their size only */

const KEY_GROUPS = [
  { key: "disagree", label: "The model disagrees with the key", short: "disagree", dash: null },
  { key: "judged", label: "Wrong key or unclear question, by both judges", short: "wrong key or unclear", dash: "5 3" },
];

/** the share or count of a group in a round, as the unit asks; null for a round without it (a gap, not a zero) */
function sizeOf(D, x, k) {
  const n = num(obj(x.groups[k]).n);
  if (!(n > 0)) return null;
  return D.unit === "percent" ? (x.n > 0 ? n / x.n : null) : n;
}

/** The model disagrees with the key, and the questions of those that both judges rule a wrong key or unclear: their size
 *  only, on a scale of their own (a tenth of the groups below); null when no round shown has them */
function keyRow(D) {
  const { P, unit } = D;
  const data = D.rounds.map((r) => {
    const x = D.R.get(r);
    return { x: r, ...Object.fromEntries(KEY_GROUPS.map((g) => [g.key, x ? sizeOf(D, x, g.key) : null])) };
  });
  const vals = data.flatMap((d) => KEY_GROUPS.map((g) => d[g.key])).filter(isNum);
  if (!vals.length) return null;
  const top = topOf(vals, { least: unit === "percent" ? 0.01 : 10, room: 1.1 });
  const fmt = unit === "percent" ? pct : (v) => fmtInt(v);
  const at = new Map(data.map((d) => [d.x, d]));
  const headAt = (r) => {
    const d = at.get(r);
    const x = D.R.get(r);
    if (!d || !isNum(d.disagree)) return { reading: roundNone(r, "none") };
    return { reading: roundReading(r, [["disagree", fmt(d.disagree)], ["wrong key or unclear", isNum(d.judged) ? fmt(d.judged) : fmt(0)]], x && unit !== "percent" ? `of ${fmtInt(x.n)} questions` : "of questions") };
  };
  const head = headAt(D.sel);
  return {
    id: "disagree",
    group: "answers",
    name: "The model disagrees with the key",
    reading: head.reading,
    headAt,
    how: [
      "Questions where the defending model confidently gives another answer than the key, as listed today, and those of them on which both judges rule the key wrong or the question unclear.",
      "Only their size is shown. The list starts from the defending model’s answers in every round, this one’s included, and holds no question it passed twice here, so the challenger’s points on them lean above zero by construction and would not say where the gain came from. A gap is a round with none of them.",
      unit === "percent" ? "In percent, each is a share of the round’s scored questions." : "",
    ].filter(Boolean),
    key: KEY_GROUPS.map((g) => ({ label: g.short, color: P.accent, kind: g.dash ? "dash" : "line" })),
    tvTab: "answers", // its numbers are in the table of the row below
    height: 90,
    y: { domain: [0, top] },
    ticks: ticksFor(0, top, 3),
    format: unit === "percent" ? pctTick : (v) => fmtInt(v),
    draw(p) {
      for (const g of KEY_GROUPS) {
        p.line(data.map((d) => ({ x: d.x, y: d[g.key] })), { color: P.accent, width: 2, dash: g.dash });
        data.forEach((d, i) => {
          if (isNum(d[g.key]) && !isNum(data[i - 1]?.[g.key]) && !isNum(data[i + 1]?.[g.key])) p.dot(p.x(d.x), p.y(d[g.key]), { r: 2.4, fill: P.accent });
        });
      }
    },
    readout(r) {
      const d = at.get(r);
      if (!d) return [];
      return KEY_GROUPS.filter((g) => isNum(d[g.key])).map((g) => ({ label: g.label, text: unit === "percent" ? fmt(d[g.key]) : `${fmt(d[g.key])} questions`, color: P.accent, kind: g.dash ? "dash" : "line" }));
    },
  };
}

const ANSWER_GROUPS = [
  { key: "cutoff", label: "Ran out of length", short: "ran out of length", dash: null },
  { key: "differs", label: "Passed, but differs from the key in form", short: "differ in form", dash: "5 3" },
  { key: "answer_guess", label: "Guessed the answer", short: "guessed the answer", dash: null },
];

function answersRow(D) {
  const { P, unit } = D;
  const color = { cutoff: P.accent, differs: P.accent, answer_guess: P.grey };
  // a group with no question is a round whose answers were not read: a gap, not a zero
  const valueOf = (x, k) => sizeOf(D, x, k);
  const data = D.rounds.map((r) => {
    const x = D.R.get(r);
    return { x: r, ...Object.fromEntries(ANSWER_GROUPS.map((g) => [g.key, x ? valueOf(x, g.key) : null])) };
  });
  const vals = data.flatMap((d) => ANSWER_GROUPS.map((g) => d[g.key])).filter(isNum);
  const top = topOf(vals, { least: unit === "percent" ? 0.05 : 10, room: 1.1 });
  const fmt = unit === "percent" ? pct : (v) => fmtInt(v);
  const at = new Map(data.map((d) => [d.x, d]));
  const headAt = (r) => {
    const d = at.get(r);
    const x = D.R.get(r);
    const parts = d ? ANSWER_GROUPS.filter((g) => isNum(d[g.key])).map((g) => [g.short, fmt(d[g.key])]) : [];
    if (!parts.length) return { reading: roundNone(r, "answers not read") };
    return { reading: roundReading(r, parts, x && unit !== "percent" ? `of ${fmtInt(x.n)} questions` : "of questions") };
  };
  const head = headAt(D.sel);
  return {
    id: "answers",
    group: "answers",
    name: "Picked out by the answers",
    reading: head.reading,
    headAt,
    how: [
      "Three groups of the round’s scored questions that the answers themselves pick out: an answer ran out of length; an answer passed but differs from the key in form; an answer guessed its final answer.",
      "“Guessed the answer”: the answer says it is guessing its final answer because the question cannot be worked out as given, as in “my best guess is…”, “I must give an answer…”, “without the diagram I’ll guess…”. Guessing a form and then checking it is ordinary working and does not count. Where the judges’ text checker has read a passage, its yes or no decides. It is known only for rounds whose full answers were kept.",
      "Only their size is shown, no points: a group chosen by this round’s own answers carries the same built-in pull as sure and unsure questions, and chance is not estimated for it, so its points would not say where the gain came from. A gap is a round whose answers were not read.",
      unit === "percent" ? "In percent, each is a share of the round’s scored questions." : "",
    ].filter(Boolean),
    key: ANSWER_GROUPS.map((g) => ({ label: g.short, color: color[g.key], kind: g.dash ? "dash" : "line" })),
    height: 110,
    y: { domain: [0, top] },
    ticks: ticksFor(0, top, 3),
    format: unit === "percent" ? pctTick : (v) => fmtInt(v),
    draw(p) {
      if (!vals.length) return p.note(NO_DATA);
      for (const g of ANSWER_GROUPS) {
        p.line(data.map((d) => ({ x: d.x, y: d[g.key] })), { color: color[g.key], width: 2, dash: g.dash });
        data.forEach((d, i) => {
          if (isNum(d[g.key]) && !isNum(data[i - 1]?.[g.key]) && !isNum(data[i + 1]?.[g.key])) p.dot(p.x(d.x), p.y(d[g.key]), { r: 2.4, fill: color[g.key] });
        });
      }
    },
    readout(r) {
      const d = at.get(r);
      if (!d) return [];
      return ANSWER_GROUPS.filter((g) => isNum(d[g.key])).map((g) => ({ label: g.label, text: unit === "percent" ? fmt(d[g.key]) : `${fmt(d[g.key])} questions`, color: color[g.key], kind: g.dash ? "dash" : "line" }));
    },
    table: {
      label: "Sizes",
      caption: "The size of the groups picked out by the answers, and of the model’s disagreements with the key, newest round first",
      note: unit === "percent" ? "Shares of the round’s scored questions. No points: see How it is measured." : "Scored questions in each group. No points: see How it is measured.",
      columns: [
        { key: "n", label: "Scored", num: true, get: (x) => x.n, format: (v) => fmtInt(v) },
        ...[...ANSWER_GROUPS, ...KEY_GROUPS].map((g) => ({ key: `a_${g.key}`, label: g.label, num: true, get: (x) => valueOf(x, g.key), format: (v) => (isNum(v) ? fmt(v) : "") })),
      ],
    },
  };
}

/* ---- 6. Easy-check questions: the challenger against the defending model's two answers */

function easyOf(x) {
  const e = x && x.easy;
  const n = num(e?.n);
  if (!e || !(n > 0)) return null;
  const c = num(e.challenger);
  const d = arr(e.defender).filter(isNum);
  if (c === null && !d.length) return null;
  return { n, c, d, winner: x.winner };
}

function easyRow(D) {
  const { P, unit } = D;
  const pts = D.rounds.map((r) => ({ x: r, e: easyOf(D.R.get(r)) })).filter((p) => p.e);
  const rate = (k, n) => (isNum(k) && n > 0 ? k / n : null);
  const vals = pts.flatMap((p) => [rate(p.e.c, p.e.n), ...p.e.d.map((k) => rate(k, p.e.n))]).filter(isNum);
  const lo = vals.length ? Math.max(0, Math.floor((Math.min(...vals) - 0.01) * 50) / 50) : 0;
  const hi = vals.length ? Math.min(1, Math.ceil((Math.max(...vals) + 0.01) * 50) / 50) : 1;
  const dom = [lo, Math.max(hi, lo + 0.04)];
  const both = (e) => (unit === "percent" ? e.d.map((k) => pct(k / e.n)) : e.d.map((k) => fmtInt(k))).join(" and ");
  const one = (k, n) => (unit === "percent" ? pct(k / n) : `${fmtInt(k)} of ${fmtInt(n)}`);
  const at = new Map(pts.map((p) => [p.x, p.e]));
  const headAt = (r) => {
    const e = at.get(r);
    if (!e) return { reading: roundNone(r, "no easy check") };
    const parts = [isNum(e.c) ? ["challenger", unit === "percent" ? pct(e.c / e.n) : fmtInt(e.c)] : null, e.d.length ? ["defending model", both(e)] : null];
    return { reading: roundReading(r, parts, unit === "percent" ? "passed" : `of ${fmtInt(e.n)} passed`) };
  };
  const head = headAt(D.sel);
  return {
    id: "easy",
    group: "entries",
    name: "Easy-check questions",
    reading: head.reading,
    context: "Not part of the gain.",
    headAt,
    how: [
      "The easy-check questions run beside the test and are not part of the gain: an entry that does much worse than the defending model on them fails the easy check.",
      "The dot is the challenger’s pass rate; the grey range joins the pass rates of the defending model’s two answers.",
    ],
    key: [
      { label: "challenger", color: P.accent, kind: "dot" },
      { label: "challenger, no crown", color: P.accent, kind: "dot-o" },
      { label: "defending model, its two tries", color: P.grey, kind: "line" },
    ],
    height: 96,
    y: { domain: dom },
    ticks: ticksFor(dom[0], dom[1], 3),
    format: pctTick,
    draw(p) {
      if (!pts.length) return p.note(NO_DATA);
      const r0 = D.phone ? 2.8 : 3.4;
      for (const { x, e } of pts) {
        const cx = p.x(x);
        const ds = e.d.map((k) => rate(k, e.n)).filter(isNum);
        if (ds.length) {
          const a = Math.min(...ds);
          const b = Math.max(...ds);
          if (p.y(a) - p.y(b) > 0.5) p.layer("line").append(svgEl("line", { x1: cx, x2: cx, y1: p.y(b), y2: p.y(a), stroke: P.grey, "stroke-width": 1.5, "stroke-linecap": "round" }));
          for (const v of ds) p.dot(cx, p.y(v), { r: 1.9, fill: P.grey, layer: "line" });
        }
        const c = rate(e.c, e.n);
        if (isNum(c)) {
          if (e.winner) p.dot(cx, p.y(c), { r: r0, fill: P.accent });
          else p.ring(cx, p.y(c), r0 - 0.3, P.accent, { width: 1.5 });
        }
      }
    },
    readout(r) {
      const e = at.get(r);
      if (!e) return [];
      const out = [];
      if (isNum(e.c)) out.push({ label: "Challenger", text: one(e.c, e.n), color: P.accent, kind: e.winner ? "dot" : "dot-o" });
      if (e.d.length) out.push({ label: "Defending model", text: both(e), color: P.grey, kind: "line" });
      return out;
    },
    table: {
      label: "Easy check",
      caption: "Easy-check questions passed, newest round first",
      note: unit === "percent" ? "Pass rates on the round’s easy-check questions." : "Easy-check questions passed, of those asked.",
      columns: [
        { key: "who", label: "Challenger", get: (x) => challengerName(x) },
        { key: "en", label: "Questions", num: true, get: (x) => easyOf(x)?.n ?? null, format: (v) => (isNum(v) ? fmtInt(v) : "") },
        { key: "ec", label: "Challenger passed", num: true, get: (x) => { const e = easyOf(x); return e && isNum(e.c) ? (unit === "percent" ? e.c / e.n : e.c) : null; }, format: (v) => (isNum(v) ? (unit === "percent" ? pct(v) : fmtInt(v)) : "") },
        ...[0, 1].map((i) => ({ key: `ed${i}`, label: `Defending model, ${i ? "second" : "first"}`, num: true, get: (x) => { const e = easyOf(x); const k = e ? num(e.d[i]) : null; return k === null ? null : unit === "percent" ? k / e.n : k; }, format: (v) => (isNum(v) ? (unit === "percent" ? pct(v) : fmtInt(v)) : "") })),
      ],
    },
  };
}

/* ---- 7. Every entry's gain */

function entriesRow(D) {
  const { P } = D;
  const items = [];
  for (const r of D.rounds) {
    const x = D.R.get(r);
    if (!x) continue;
    for (const e of x.entries) items.push({ x: r, v: e.gain * 100, uid: num(e.uid), won: e.won === true, bar: x.barGain });
  }
  const bars = D.win.filter((x) => x.barGain !== null).map((x) => ({ x: x.round, v: x.barGain * 100 }));
  const normal = [...items.map((i) => i.v), ...bars.map((b) => b.v)].filter((v) => Math.abs(v) < OUTLIER);
  const ax = sparseAxis(normal.map((v) => v * 1.04));
  const [lo, hi] = ax.domain;
  const inside = (v) => v >= lo && v <= hi;
  const byRound = new Map();
  for (const it of items) {
    if (!byRound.has(it.x)) byRound.set(it.x, []);
    byRound.get(it.x).push(it);
  }
  const winners = new Set(D.win.filter((x) => x.winner && x.uid !== null).map((x) => `${x.round}:${x.uid}`));
  // the round page compares its winner by default: other entries are named in the view
  const entryTarget = (round, uid) => (uid !== null && !winners.has(`${round}:${uid}`) ? { round, vs: uid } : { round });
  const headAt = (r) => {
    const x = D.R.get(r);
    const list = (byRound.get(r) || []).slice().sort((a, b) => b.v - a.v);
    if (!x || !list.length) return { reading: roundNone(r, "no scored entry") };
    const w = list.find((i) => i.won);
    return {
      reading: roundReading(r, [[list.length === 1 ? "the one entry" : `best of ${list.length} entries`, signed(list[0].v)], w && w !== list[0] ? [`winner uid ${w.uid}`, signed(w.v)] : null, x.barGain !== null ? ["crown bar", signed(x.barGain * 100)] : null], "points"),
    };
  };
  const head = headAt(D.sel);
  return {
    id: "entries",
    group: "entries",
    name: "Every entry’s gain",
    reading: head.reading,
    headAt,
    how: [
      "Each dot is one scored entry’s gain over the defending model, in points; the winner is filled. The tick is the gain the crown bar asked for in that round, the gain whose signal equals the bar, worked out from the challenger’s own standard error; another entry’s bar sits close to it.",
      "A value beyond the scale is a triangle at its edge. Click a dot to open its round with that entry compared.",
    ],
    key: [
      { label: "entry", color: P.grey, kind: "dot" },
      { label: "winner", color: P.accent, kind: "dot" },
      { label: "crown bar", color: P.ink3, kind: "step" },
    ],
    height: 160,
    y: { domain: ax.domain },
    ticks: ax.ticks,
    format: ptsTick,
    draw(p) {
      p.rule(0, { color: P.axis });
      if (!items.length) return p.note(NO_DATA);
      barStep(p, D.win, lo, hi, P.ink3);
      const small = D.phone ? 2.3 : 2.7;
      for (const it of items) it.r = it.won ? 3.6 : small;
      const off = items.filter((i) => !inside(i.v));
      const biggest = off.filter((i) => i.v > 0).reduce((m, i) => (m === null || i.v > m.v ? i : m), null);
      for (const it of off) {
        const cx = p.x(it.x);
        const href = D.known.has(it.x) ? D.ctx.href(entryTarget(it.x, it.uid)) : null;
        if (it.v > 0) p.offTop(cx, { color: it.won ? P.accent : P.grey, text: it === biggest ? `${signed(it.v, 0)} points` : null, href: it === biggest ? href : null });
        else offBottom(p, cx, it.won ? P.accent : P.grey);
        p.points.push({ px: cx, py: it.v > 0 ? p.top + 1 : p.bottom - 1, r: 5, info: { label: `uid ${it.uid}${it.won ? ", winner" : ""}`, text: `${signed(it.v)} points, off the scale`, color: it.won ? P.accent : P.grey, kind: "triangle" }, open: D.known.has(it.x) ? () => D.ctx.go(entryTarget(it.x, it.uid)) : null, hint: `${D.phone ? "Tap" : "Click"} to open round ${it.x} with uid ${it.uid}` });
      }
      p.swarm(items.filter((i) => inside(i.v)));
      const shown = items.filter((i) => i.px !== undefined && inside(i.v)).sort((a, b) => Number(a.won) - Number(b.won));
      for (const it of shown) {
        if (it.won) p.dot(it.px, it.py, { r: it.r, fill: P.accent });
        else p.dot(it.px, it.py, { r: it.r, fill: P.grey, opacity: 0.85 });
        p.points.push({ px: it.px, py: it.py, r: it.r, info: { label: `uid ${it.uid}${it.won ? ", winner" : ""}`, text: `${signed(it.v)} points`, color: it.won ? P.accent : P.grey, kind: "dot" }, open: D.known.has(it.x) ? () => D.ctx.go(entryTarget(it.x, it.uid)) : null, hint: `${D.phone ? "Tap" : "Click"} to open round ${it.x} with uid ${it.uid}` });
      }
    },
    readout(r) {
      const list = (byRound.get(r) || []).slice().sort((a, b) => b.v - a.v);
      if (!list.length) return [];
      const out = [{ label: list.length === 1 ? "The one entry" : `Best of ${list.length}`, text: `${signed(list[0].v)} points, uid ${list[0].uid}`, color: list[0].won ? P.accent : P.grey, kind: "dot" }];
      const w = list.find((i) => i.won);
      if (w && w !== list[0]) out.push({ label: "Winner", text: `${signed(w.v)} points, uid ${w.uid}`, color: P.accent, kind: "dot" });
      const x = D.R.get(r);
      if (x && x.barGain !== null) out.push({ label: "Crown bar", text: `${signed(x.barGain * 100)} points`, color: P.ink3, kind: "line" });
      return out;
    },
    table: {
      label: "Every entry",
      caption: "Every scored entry’s gain, newest round first",
      note: "Points of gain over the defending model. A row opens its round with that entry compared.",
      rows: () => [...items].sort((a, b) => b.x - a.x || b.v - a.v).map((it) => ({ ...it, round: it.x })),
      target: (it) => entryTarget(it.round, it.uid),
      columns: [
        { key: "uid", label: "Entry", get: (it) => (it.uid !== null ? `uid ${it.uid}` : "") },
        { key: "v", label: "Gain", num: true, format: (v) => signed(v) },
        { key: "bar", label: "Crown bar", num: true, get: (it) => (it.bar !== null ? it.bar * 100 : null), format: (v) => (isNum(v) ? signed(v) : "") },
        { key: "won", label: "Result", get: (it) => (it.won ? "crowned" : ""), sortable: true },
      ],
    },
  };
}

/* ================================================================ the section */

/** the reader's choice of topics (topics.js), kept for this page when storage is blocked */
let topicsMemo = null;
const topicsChoice = () => (topicsMemo !== null ? topicsMemo : topicsAll());

/** the "Main topics | All topics" switch over the topic panels; the choice is stored only on the reader's click */
function topicSwitch(D) {
  const all = topicsChoice();
  return seg(TOPIC_SWITCH.map((o) => ({ value: o.id, label: o.label })), all ? "all" : "short", (v) => {
    topicsMemo = v === "all";
    rememberTopics(topicsMemo);
    D.ctx.rerender();
  }, { label: "Which topics" });
}

/** the key of every small panel: the points made in a round, filled where the round was crowned */
const panelKey = (D) => [
  { label: "points made, crowned round", color: D.P.accent, kind: "dot" },
  { label: "no crown", color: D.P.accent, kind: "dot-o" },
];

const GROUPS = [
  { id: "kind", title: "Against the defending model" },
  { id: "group", title: "Where the points were made", how: familyHow.group, tab: "Points made", key: panelKey },
  { id: "source", title: "By source", how: familyHow.source, tab: "By source", key: panelKey },
  { id: "topic", title: "By topic", how: familyHow.topic, tab: "By topic", aside: topicSwitch, key: panelKey },
  { id: "answers", title: "Sizes only" },
  { id: "entries", title: "Easy check and every entry" },
];

const ABOUT = [
  "Every head below reads one round, named in the line above the rows: the newest crown, or the round you point at, or the one you click to keep. In each round the challenger is its winner or, with no crown, its best entry by signal (an open dot). Every row shares one round axis; the shaded column is the latest round, the marked one the round the heads read.",
  "Gains are in points: the challenger’s pass rate minus the defending model’s, as the validator weighs its questions, compared with chance, which is what a model no better than the defending one would score.",
  "Sure: the defending model got both of its tries at a question right, or both wrong. Unsure: it got 1 of 2. Won: the challenger passed where the defending model failed both tries; lost: the other way round; same: the challenger did as the defending model did on a question it was sure of.",
];

/** what a block of rows keeps between its draws: its stack (destroyed before the next draw), whether it waits for the web
 *  font, the table view's tab and the panel picked in each family, and the ?<hover>=N parameter it answers (screenshots) */
export function rowsState(hover = "hover") {
  return { stack: null, fonts: false, tv: { tab: null, panel: new Map() }, hover };
}

const gainState = rowsState("hover");
const tokens = new WeakMap(); // mount -> the latest render call, so a late file only draws the latest one
const waiting = new WeakMap(); // mount -> { fold, on }: a draw put off until the closed fold-out around the mount opens
const bound = new WeakMap(); // mount -> the ctx whose onSelect already draws it again

/** Whether `mount` can be drawn now: false when it sits in a closed fold-out (<details>), where a block would measure itself
 *  at no width; `later` then runs once that fold-out opens (and is asked again there, for a fold-out inside another closed
 *  one). A later call for the same mount replaces a put-off one. */
export function shownOrLater(mount, later) {
  const w = waiting.get(mount);
  if (w) {
    w.fold.removeEventListener("toggle", w.on);
    waiting.delete(mount);
  }
  const fold = mount.isConnected ? mount.closest("details:not([open])") : null;
  if (!fold) return true;
  const on = () => {
    if (!fold.open) return;
    fold.removeEventListener("toggle", on);
    waiting.delete(mount);
    later();
  };
  fold.addEventListener("toggle", on);
  waiting.set(mount, { fold, on });
  return false;
}

/** Draw `mount` again on every change of the page's selected round, once per mount and page render: a second render call
 *  with the same ctx adds no second listener (main.js clears a section's listeners before it renders the section again). */
export function followSelection(mount, ctx, redraw) {
  if (!ctx || typeof ctx.onSelect !== "function" || bound.get(mount) === ctx) return;
  bound.set(mount, ctx);
  ctx.onSelect(() => redraw());
}

/** the tabs of the table view: a row on its own, or a family of panels with one sub-tab per panel */
function tableTabs(specs, groups) {
  const tabs = [];
  for (const s of specs) {
    if (!s.table) continue;
    if (!s.family) {
      tabs.push({ value: s.id, label: s.table.label, spec: s });
      continue;
    }
    let t = tabs.find((x) => x.value === s.family);
    if (!t) {
      t = { value: s.family, label: groups.find((g) => g.id === s.family)?.tab || s.family, panels: [] };
      tabs.push(t);
    }
    t.panels.push(s);
  }
  return tabs;
}

/** the table view: one tab per row (per family of panels, with a sub-tab per panel), every value of the rounds shown, newest
 *  round first. Built when first opened. */
function tableView(D, specs, groups, tv) {
  const tabs = tableTabs(specs, groups);
  const d = el("details", { class: "gr-tv" }, el("summary", {}, "Table view"));
  const body = el("div", { class: "gr-tv-body" });
  d.append(body);
  const holder = el("div", { class: "gr-tv-table" });
  const subHost = el("div", { class: "gr-tv-tabs gr-tv-sub" });
  const paint = () => {
    const t = tabs.find((x) => x.value === tv.tab);
    if (!t) return holder.replaceChildren();
    let spec = t.spec;
    subHost.replaceChildren();
    subHost.hidden = !t.panels;
    if (t.panels) {
      if (!t.panels.some((s) => s.id === tv.panel.get(t.value))) tv.panel.set(t.value, t.panels[0].id);
      spec = t.panels.find((s) => s.id === tv.panel.get(t.value));
      subHost.append(seg(t.panels.map((s) => ({ value: s.id, label: s.table.label })), spec.id, (v) => {
        tv.panel.set(t.value, v);
        paint();
      }, { label: "Which panel" }));
    }
    const tb = spec.table;
    holder.replaceChildren(
      tb.note ? el("p", { class: "gr-tv-note" }, tb.note) : "",
      table({
        id: `gr-${spec.id}`,
        caption: tb.caption,
        columns: [{ key: "round", label: "Round", num: true, format: (v) => String(v) }, ...tb.columns],
        rows: typeof tb.rows === "function" ? tb.rows() : [...D.win].reverse(),
        href: (x) => (D.known.has(x.round) ? D.ctx.href(tb.target ? tb.target(x) : { round: x.round }) : null),
        empty: "No round shown has these numbers.",
      })
    );
  };
  const draw = () => {
    if (!tabs.some((t) => t.value === tv.tab)) tv.tab = tabs[0]?.value ?? null;
    const tabsEl = seg(tabs.map((t) => ({ value: t.value, label: t.label })), tv.tab, (v) => {
      tv.tab = v;
      paint();
    }, { label: "Which row" });
    body.replaceChildren(el("div", { class: "gr-tv-tabs" }, tabsEl), subHost, holder);
    paint();
  };
  let built = false;
  d.addEventListener("toggle", () => {
    if (!d.open || built) return;
    built = true;
    draw();
  });
  return {
    el: d,
    /** open the table view on a row's tab (a family's, with one of its panels) and bring it into view */
    show(tab, panelId = null) {
      tv.tab = tab;
      if (panelId) tv.panel.set(tab, panelId);
      if (d.open) draw();
      else d.open = true; // the toggle event builds it
      requestAnimationFrame(() => d.scrollIntoView({ behavior: window.matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth", block: "start" }));
    },
  };
}

/** the page's one selected round (ctx.select: #round=N); null goes back to the default, the newest crown */
function select(ctx, r) {
  if (typeof ctx.select === "function") ctx.select(r === undefined ? null : r);
}

/** The line above the rows, the block's header for its round: "Round 183 · winner uid 702", with the round's outcome, a link
 *  to its record and, for a round kept by a click, the way back to the newest crown. `pointed`: the round under the pointer,
 *  shown while the pointer is there. data-round and data-uid name the round and the challenger every head reads. */
function selectionLine(D, ctx, r, pointed = false) {
  const x = D.R.get(r);
  const who = x ? (x.uid === null ? (x.winner ? "winner" : "best entry") : x.winner ? `winner uid ${x.uid}` : `entry uid ${x.uid}, no crown`) : "no result";
  const words = r !== null && D.known.has(r) ? outcomeWords(D, r) : null;
  const link = r !== null && D.known.has(r) ? goLink(`Open round ${r}`, D.ctx.href({ round: r })) : null;
  // one run of text with real spaces, so copied text and screen readers get "Round 183 · winner uid 702 · …"
  const out = [
    el("span", { class: "gr-sel", "data-round": r ?? "", "data-uid": x && x.uid !== null ? x.uid : "" }, el("strong", {}, `Round ${r}`), ` · ${who}`, words ? [" · ", el("span", { class: "gr-sel-out" }, words)] : null, link ? [" · ", link] : null),
  ];
  if (pointed) out.push(el("span", { class: "bd-pin-hint" }, D.phone ? "Tap to keep it" : "Click to keep it"));
  else if (D.selUser) {
    const back = el("button", { type: "button", class: "bd-clear" }, "Back to the newest crown");
    back.addEventListener("click", () => select(ctx, null));
    out.push(back);
  } else out.push(el("span", { class: "bd-pin-hint" }, D.phone ? "Tap a round to read every row at it" : "Point at a round to read every row at it; click to keep it"));
  return [el("span", { class: "gr-key" }, glyph("dot", D.P.accent, 12), " crowned round"), ...out];
}

/** every head reads round r: its reading and the line under it, and data-round / data-uid on the head */
function headsAt(stack, D, r) {
  const x = D.R.get(r);
  for (const row of stack.rows) {
    const hd = row.el.querySelector(".bd-hd");
    if (!hd) continue;
    hd.dataset.round = r ?? "";
    hd.dataset.uid = x && x.uid !== null ? x.uid : "";
    const f = row.spec.headAt;
    if (!f) continue;
    const h = guard(`head ${row.spec.id}`, () => f(r)) || {};
    const val = hd.querySelector(".bd-val");
    const line = hd.querySelector(".bd-ctx");
    if (val && h.reading !== undefined) val.replaceChildren(...[h.reading].flat(Infinity).filter((k) => k !== null && k !== undefined && k !== false));
    if (line && h.context !== undefined) line.replaceChildren(...[h.context].flat(Infinity).filter((k) => k !== null && k !== undefined && k !== false));
  }
}

/** a mark above each crowned round's number in the lane */
function crownMarks(stack, D) {
  const p = stack.laneP;
  if (!p) return;
  for (const x of D.win) if (x.winner) p.dot(p.x(x.round), 10, { r: 3.2, fill: D.P.accent, layer: "dots" });
}

function tvButton(onClick) {
  const b = el("button", { type: "button", class: "gr-tvlink" }, "Table view");
  b.addEventListener("click", onClick);
  return b;
}

/** "Table view" under "How it is measured" in the head of each row of its own that has a table */
function tableLinks(stack, view) {
  for (const row of stack.rows) {
    const tab = row.spec.table ? row.spec.id : row.spec.tvTab;
    if (!tab || row.spec.family) continue;
    const hd = row.el.querySelector(".bd-hd");
    if (hd) hd.append(tvButton(() => view.show(tab)));
  }
}

/** "How it is measured" of a row as paragraphs: the stack writes its text as one paragraph */
function howParagraphs(stack) {
  for (const row of stack.rows) {
    const paras = row.spec.howParas;
    const box = Array.isArray(paras) && paras.length > 1 ? row.el.querySelector(".bd-hd .ui-how-t") : null;
    if (box) box.replaceChildren(...paras.map((t) => el("p", {}, t)));
  }
}

/** a row's "How it is measured": one string for the stack, its paragraphs kept for howParagraphs */
function withHow(spec) {
  if (spec && Array.isArray(spec.how)) {
    spec.howParas = spec.how.filter(Boolean);
    spec.how = spec.howParas.join(" ");
  }
  return spec;
}

/** a family of panels says once how its panels are measured, under its heading; at the heading's right its own control, if
 *  any, and its table view */
function familyHeads(stack, D, view, groups) {
  for (const g of groups) {
    if (!g.how) continue;
    const sec = stack.root.querySelector(`.bd-group[data-group="${g.id}"]`);
    const head = sec && sec.querySelector(":scope > .bd-ghead");
    if (!head) continue;
    const aside = g.aside ? guard(`aside ${g.id}`, () => g.aside(D)) : null;
    head.append(el("div", { class: "gr-ghead-aside" }, aside, tvButton(() => view.show(g.id))));
    const how = guard(`how ${g.id}`, () => g.how(D), []);
    const howEl = el("details", { class: "ui-how gr-famhow" }, el("summary", {}, "How it is measured"), el("div", { class: "ui-how-t" }, ...how.map((t) => el("p", {}, t))));
    head.after(howEl);
    // one key for the family's small panels, which all draw the same marks
    const key = g.key ? guard(`key ${g.id}`, () => g.key(D)) : null;
    if (Array.isArray(key) && key.length) howEl.after(keyAbove(key));
  }
}

/** The rows of a block on the shared round axis (stack.js): the lane with its crown marks, every row and panel family in its
 *  group, the readout at a round, a click (or two taps) to open it, "How it is measured" and the table view. `specs` are row
 *  specs of stack.js plus `table` / `family` / `tvTab` / `tableOnly` (in the table view, not drawn); `groups` [{ id, title,
 *  how?, tab?, aside? }]; `st` from rowsState. Returns { stack, view }. */
export function rowsOnAxis(host, D, ctx, specs, groups, st) {
  const ready = specs.map(withHow);
  const drawn = ready.filter((s) => !s.tableOnly);
  let shown = D.sel; // the round the heads read now: the selected one, or the one under the pointer
  let follow = () => {};
  const stack = (st.stack = new Stack(host, {
    domain: [D.first, D.last],
    markers: [],
    phone: D.phone,
    endLabels: false, // the house rule: no names or values at the line ends, so no margin for them
    groups: groups.filter((g) => drawn.some((s) => s.group === g.id)),
    pinned: D.sel, // the selected round's column is marked in every row
    pinText: (r) => selectionLine(D, ctx, r),
    // a click (a tap, Enter) keeps a round; on the kept one it goes back to the newest crown
    onPin: (r) => (r === null || D.R.has(r) ? select(ctx, r === null || r === D.sel ? null : r) : null),
    head: (r) => {
      follow(r);
      const x = D.R.get(r);
      const row = D.known.get(r);
      const bits = [outcomeWords(D, r), x ? `challenger: ${challengerName(x)}` : null, row && isNum(row.closed_at) ? `closed ${fmtRel(row.closed_at)}` : null].filter(Boolean);
      return { title: `Round ${r}`, sub: x || row ? bits.join(" · ") : "No data for this round" };
    },
    hint: (r, pinned, via) => {
      const verb = via === "key" ? "Enter" : D.phone ? "Tap" : "Click";
      if (r === D.sel) return D.selUser ? `${verb} to go back to the newest crown` : "Every head reads this round";
      return D.R.has(r) ? `${verb} to keep round ${r} in every head` : "No result for this round";
    },
  }));
  for (const s of drawn) stack.add(s);
  stack.build();
  // the key above each chart (the house rule): its series in the order they are drawn, never their names on the plot
  for (const row of stack.rows) {
    const items = row.spec.key;
    const cell = row.el.querySelector(":scope > .bd-cell");
    if (Array.isArray(items) && items.length && cell) cell.prepend(keyAbove(items));
  }
  // the heads follow the pointer and come back to the selected round when it leaves
  follow = (r) => {
    if (r === shown) return;
    shown = r;
    headsAt(stack, D, r);
    if (stack.pinEl) stack.pinEl.replaceChildren(...selectionLine(D, ctx, r, r !== D.sel));
  };
  const leave = stack.leave.bind(stack);
  stack.leave = () => {
    leave();
    follow(D.sel);
  };
  headsAt(stack, D, D.sel);
  crownMarks(stack, D);
  const view = tableView(D, ready, groups, st.tv);
  howParagraphs(stack);
  tableLinks(stack, view);
  familyHeads(stack, D, view, groups);
  host.append(view.el);

  // ?hover=<round> shows the crosshair and the readouts at load (screenshots); each block answers its own parameter
  const hv = Number(new URLSearchParams(location.search).get(st.hover));
  if (hv && hv >= D.first && hv <= D.last && stack.rows.length) {
    const box = stack.rows[0].plot.svg.getBoundingClientRect();
    stack.showRound(hv, box.left + stack.rows[0].plot.x(hv), Math.min(window.innerHeight * 0.35, box.top + 40));
  }
  return { stack, view };
}

/** the "Last 30 rounds | All" switch: the board's window (ctx.win), shared by every block on the round axis; none on a page
 *  with the range picker (Progress), whose range every block follows */
export function windowSwitch(D, ctx) {
  if (hasRange(ctx) || D.axis.length <= WINDOW) return null;
  return seg([{ value: "30", label: `Last ${WINDOW} rounds` }, { value: "all", label: `All ${D.axis.length}` }], D.winAll ? "all" : "30", (v) => {
    ctx.setWin(v);
    ctx.rerender();
  }, { label: "Rounds shown" });
}

function header(D, ctx) {
  const aside = []; // the rounds shown are the page's range (range.js): no switch of the block's own
  aside.push(seg([{ value: "count", label: "Counts" }, { value: "percent", label: "Percent" }], D.unit, (v) => {
    writeUnit(v);
    ctx.rerender();
  }, { label: "Show questions as counts or as shares" }));
  const b = block({ title: "Where the gain came from", aside });
  // with the range picker the finding is over the rounds of the range, decided against chance for its crowns
  const text = D.range.spec !== null ? (D.win.length ? rangeFinding(D.win.map((x) => x.raw)).text : null) : findingOf(D.file);
  if (text) b.body.append(el("p", { class: "gr-find" }, text));
  b.body.append(el("details", { class: "ui-how gr-howto" }, el("summary", {}, "About these rows"), el("div", { class: "ui-how-t" }, ...ABOUT.map((t) => el("p", {}, t)))));
  return b;
}

/** The finding over the rounds of a range (the file's rounds as it has them), decided against chance for the number of
 *  crowns in it: readings.gainOverTime's words when the split of the crowns between most gain beyond chance on sure questions
 *  and on unsure ones is beyond what chance gives 19 times in 20 (range.js signTestP: two-sided sign test), else "too few
 *  crowns in this range to tell" with the tally. { text, short }: the line under the title and the closed fold-out's line. */
function rangeFinding(rows) {
  const ex = rows
    .filter((r) => r && r.role === "winner")
    .map((r) => guard("gainExcess", () => (typeof readings.gainExcess === "function" ? readings.gainExcess(r.points, r.identical) : null)))
    .filter(Boolean);
  const n = ex.length;
  const k = ex.filter((x) => x.clear > x.split).length;
  const text = findingOf(rows);
  if (text && n && signTestP(k, n) < 0.05) return { text, short: shortFinding(text) };
  if (!n) return { text: "No crown in this range has a chance estimate, so where its gain came from cannot be told.", short: "no crown with a chance estimate in this range" };
  return {
    text: `Too few crowns in this range to tell whether most of the gain beyond chance is on sure or on unsure questions: on sure questions in ${fmtInt(k)} of ${fmtInt(n)} crowns with a chance estimate.`,
    short: `too few crowns in this range to tell: sure in ${fmtInt(k)} of ${fmtInt(n)}`,
  };
}

/** the block's finding (readings.gainOverTime) over the rounds given (the file, or a list of its rounds): the line under the
 *  title, and the closed fold-out's line in short (summary) */
function findingOf(file) {
  const find = file && typeof readings.gainOverTime === "function" ? guard("gainOverTime", () => readings.gainOverTime(file)) : null;
  const text = typeof find === "string" ? find : find && typeof find.text === "string" ? find.text : "";
  return text.trim();
}

/** the finding in short: "17 of 21 crowns: most gain beyond chance on sure questions"; a wording this does not know keeps its
 *  first clause */
function shortFinding(text) {
  if (!text) return null;
  let m = /^In (\d+) of (\d+) crowns most of the gain beyond chance is on (sure|unsure) questions/.exec(text);
  if (m) return `${m[1]} of ${m[2]} crowns: most gain beyond chance on ${m[3]} questions`;
  m = /^Sure and unsure questions each carry more of the gain beyond chance in (\d+) of (\d+) crowns/.exec(text);
  if (m) return `sure and unsure each carry more of the gain beyond chance in ${m[1]} of ${m[2]} crowns`;
  const first = text.split(":")[0].replace(/\.$/, "").trim();
  return first ? first.charAt(0).toLowerCase() + first.slice(1) : null;
}

/** The one line of the section's closed fold-out: its finding in short, from the same code as the line under the block's
 *  title, so the two cannot disagree; null while the file loads (`file` null) or when the file gives no finding (fewer crowns
 *  with a yardstick than readings asks for). With the ctx of a page that has the range picker, over the rounds of the range
 *  (and a line saying so when they hold too few crowns, or none of the file's rounds); without, over the whole file. Pure: no
 *  DOM, no storage. */
export function summary(core, file, ctx) {
  return guard(
    "summary",
    () => {
      if (!file || !hasRange(ctx)) return shortFinding(findingOf(file));
      const rows = arr(file.rounds).filter((r) => r && isNum(r.round));
      const W = shownRounds(core, ctx, [...arr(core?.rounds).map((r) => r && r.round), ...rows.map((r) => r.round)]);
      const inRange = rows.filter((r) => W.has(r.round));
      if (!inRange.length) return noneIn(W, "no gain data").replace(/\.$/, "");
      return rangeFinding(inRange).short;
    },
    null
  );
}

function rowSpecs(D) {
  const builders = [gainRow, classesRow, groupPanels, sourcePanels, topicPanels, keyRow, answersRow, easyRow, entriesRow];
  const out = [];
  for (const f of builders) {
    const s = guard(`row ${f.name}`, () => f(D));
    if (Array.isArray(s)) out.push(...s.filter(Boolean));
    else if (s) out.push(s);
  }
  return out;
}

function draw(mount, core, ctx, file) {
  const D = windowData(core, ctx, file, pal(), isPhone());
  if (!D) return;
  const root = el("div", { class: "gr" });
  mount.append(root);
  const head = header(D, ctx);
  root.append(head.el);
  // a range with no round of the file: one line, no empty rows
  if (!D.win.length) head.body.append(el("p", { class: "ui-note gr-none" }, noneIn(D.range, "No gain data")));
  else rowsOnAxis(head.body, D, ctx, rowSpecs(D), GROUPS, gainState);
}

/** draw once the file is known: an error there is caught like main.js catches a section's, so the page goes on */
function drawLate(mount, core, ctx, file, drawFn) {
  try {
    drawFn(mount, core, ctx, file);
  } catch (err) {
    console.error("a block on data/gain_rounds.json failed", err);
    mount.replaceChildren(el("div", { class: "sec-error", role: "alert" }, el("strong", {}, "This part of the page failed to draw. "), el("code", {}, String(err && err.message ? err.message : err))));
  }
}

/** the open disclosures of a block, by their summary's words and place, to keep them open through a late redraw */
function openDetails(mount) {
  const seen = new Map();
  const out = new Set();
  for (const d of mount.querySelectorAll("details")) {
    const t = (d.querySelector(":scope > summary")?.textContent || "").trim();
    const n = seen.get(t) || 0;
    seen.set(t, n + 1);
    if (d.open) out.add(`${t}\u0000${n}`);
  }
  return out;
}

function reopen(mount, want) {
  const seen = new Map();
  for (const d of mount.querySelectorAll("details")) {
    const t = (d.querySelector(":scope > summary")?.textContent || "").trim();
    const n = seen.get(t) || 0;
    seen.set(t, n + 1);
    if (want.has(`${t}\u0000${n}`) && !d.open) {
      d.open = true;
      d.dispatchEvent(new Event("toggle")); // the table view is built when opened
    }
  }
}

function clear(mount, st) {
  mount.replaceChildren();
  if (st.stack) {
    st.stack.destroy();
    st.stack = null;
  }
}

/** The render of a block drawn from data/gain_rounds.json, with a section's contract: it clears `mount`, draws with
 *  drawFn(mount, core, ctx, file) once the build's file is known (one fetch per build, shared by every block), draws nothing
 *  without it, and while a new build's file loads keeps the last file's rows in place (open disclosures kept). */
export function drawWithFile(mount, core, ctx, st, drawFn) {
  // inside a closed fold-out the last drawing stays as it is until the fold-out opens, then the block is drawn at its width
  if (!shownOrLater(mount, () => drawWithFile(mount, core, ctx, st, drawFn))) return;
  clear(mount, st);
  const token = {};
  tokens.set(mount, token);
  // the margins and labels are measured, so draw again once the web font has loaded
  if (!st.fonts && document.fonts && document.fonts.status !== "loaded") {
    st.fonts = true;
    document.fonts.ready.then(() => ctx.rerender());
  }
  const f = fileFor(buildKey(core));
  if (f.status === "ok") return drawFn(mount, core, ctx, f.data);
  if (f.status !== "loading") return; // no file: nothing to draw
  // a new build: the rows of the last file stay in place until its own file has come, so a reader keeps their place
  const shown = cache.prev;
  if (shown) drawFn(mount, core, ctx, shown);
  f.promise.then(() => {
    if (tokens.get(mount) !== token || !mount.isConnected) return;
    const g = fileFor(buildKey(core));
    if (g.status === "ok" && g.data === shown) return;
    if (!shownOrLater(mount, () => drawWithFile(mount, core, ctx, st, drawFn))) return;
    const keep = openDetails(mount);
    clear(mount, st);
    if (g.status !== "ok") return; // the new build has no file: the block goes
    drawLate(mount, core, ctx, g.data, drawFn);
    reopen(mount, keep);
  });
}

export function render(mount, core, ctx) {
  // the page's selected round moves every head of the block: draw it again when it changes
  followSelection(mount, ctx, () => drawWithFile(mount, core, ctx, gainState, draw));
  drawWithFile(mount, core, ctx, gainState, draw);
}
