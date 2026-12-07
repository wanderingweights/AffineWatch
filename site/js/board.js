// board.js - "Over time" on the Monitor: every per-round reading on one round axis, grouped under the four questions.
// Contract: render(mount, core, ctx), idempotent, clears mount itself. ctx.win / ctx.setWin hold the window (#win=all);
// ctx.selected / ctx.select / ctx.onSelect the pinned round (#round=N). ?hover=N shows the crosshair at round N (screenshots).
//
// Each row's head (name, reading, context, state and how it is measured) comes from readings.js boardRows(core), the group
// headings from BOARD_GROUPS; this module draws the marks of every row on the shared-axis stack of stack.js, and keeps the
// header (window, marker kinds), the pinned round's line, the "more rows" switch and the table view.
// Rows that wait behind "Show 6 more rows" are remembered per viewer in localStorage (aw-board-more).
//
// Nothing is labelled on a plot: no end labels, leader lines, arrows or values printed on marks. A row with more than one series, or
// with a threshold or reference line, names them in a key in its head (the glyph is the mark or line itself); values are in the
// head's reading and in the hover. The one mark that carries a number is the small triangle of a value off the scale.

import { el, svgEl, fmtInt, fmtNum, fmtPct, fmtDur, fmtRel, median, quantile, relSpan, pctTick, MINUS } from "./util.js";
import { pal, groupColors, symbolPath } from "./charts.js";
import { seg, goLink, table } from "./ui.js";
import { boardRows, BOARD_GROUPS, fateWords, luck, roundOutcome, stateLabel } from "./readings.js";
import { LIMITS } from "./titles.js";
import { Stack, isPhone } from "./stack.js";

const d3 = window.d3;

const WINDOW = 30;
const MORE_KEY = "aw-board-more";
const PAGE_NAME = { progress: "Progress", exploits: "Exploits", test: "Test and pool", rounds: "Rounds" };
const TAB_NAME = { model: "Model", gaming: "Gaming", test: "Test", running: "Running" };
const NOT_MEASURED = "Not measured in these rounds.";

/* ---------------------------------------------------------------- small helpers */

const isNum = (v) => typeof v === "number" && Number.isFinite(v);
const num = (v) => (isNum(v) ? v : null);
const arr = (v) => (Array.isArray(v) ? v.filter((x) => x && typeof x === "object") : []);
const lastOf = (xs) => (xs.length ? xs[xs.length - 1] : null);
const p1 = (v) => fmtPct(v, 1);
const p0 = (v) => fmtPct(v, 0);
const sgn = (v, d = 1) => (v > 0 && Number(v.toFixed(d)) !== 0 ? "+" : "") + fmtNum(v, d); // v in points already
const pts = (frac, d = 1) => `${sgn(frac * 100, d)} points`;
const logTick = (v) => (v >= 1 ? fmtInt(v) : String(Number(v.toPrecision(1))));
const drift3 = (v) => fmtNum(v, v < 0.1 ? 3 : 2);
const stepFmt = (v) => fmtNum(v, v < 10 ? 2 : 0);

/** tick values in [lo, hi], at most n of them, at a step of 1, 2 or 5 times a power of ten */
function ticksFor(lo, hi, n) {
  for (let c = n; c >= 1; c--) {
    const t = d3.ticks(lo, hi, c);
    if (t.length <= n) return t;
  }
  return [lo];
}

/** The ticks of a padded domain, with one step more on top when the highest value sits above the last tick (the domain then
 *  grows to that tick), so no line runs past the labelled scale: { dom, ticks }. */
function ticksOver(dom, vals, n) {
  let ticks = ticksFor(dom[0], dom[1], n);
  const top = Math.max(...vals.filter(isNum));
  if (ticks.length > 1 && top > ticks[ticks.length - 1] + 1e-9) {
    const up = Number((ticks[ticks.length - 1] + (ticks[1] - ticks[0])).toPrecision(12));
    ticks = [...ticks, up];
    dom = [dom[0], Math.max(dom[1], up)];
  }
  return { dom, ticks };
}

/** powers of ten inside a log domain */
function logTicks(lo, hi) {
  const out = [];
  for (let e = Math.ceil(Math.log10(lo) - 1e-9); 10 ** e <= hi * 1.0001; e++) out.push(Number((10 ** e).toPrecision(1)));
  return out;
}

/** a domain around values: padded, held inside [floor, ceil], at least minSpan wide; null without values */
function fit(vals, { pad = 0.08, floor = -Infinity, ceil = Infinity, minSpan = 0 } = {}) {
  const v = vals.filter(isNum);
  if (!v.length) return null;
  let lo = Math.min(...v);
  let hi = Math.max(...v);
  if (hi - lo < minSpan) {
    const c = (lo + hi) / 2;
    lo = c - minSpan / 2;
    hi = c + minSpan / 2;
  }
  const span = hi - lo || Math.abs(hi) || 1;
  return [Math.max(floor, lo - span * pad), Math.min(ceil, hi + span * pad)];
}

/** the top of a scale from zero: the largest value with room, rounded up to a clean step */
function topOf(vals, { least = 0, room = 1.12 } = {}) {
  const m = Math.max(least, ...vals.filter(isNum));
  if (!(m > 0)) return least || 1;
  return d3.scaleLinear().domain([0, m * room]).nice(3).domain()[1];
}

const store = {
  get(k) {
    try {
      return localStorage.getItem(k);
    } catch {
      return null;
    }
  },
  set(k, v) {
    try {
      localStorage.setItem(k, v);
    } catch {
      /* blocked storage: the choice lasts for this visit */
    }
  },
};

/* ---------------------------------------------------------------- module state that survives redraws */

let lastStack = null;
let moreMemo = null; // the "more rows" choice when localStorage is blocked
let tableTab = "model";
let fontsHooked = false;

function moreOn() {
  const v = store.get(MORE_KEY);
  if (v === "1" || v === "0") return v === "1";
  return moreMemo ?? false;
}

function setMoreOn(on) {
  moreMemo = on;
  store.set(MORE_KEY, on ? "1" : "0");
}

/* ---------------------------------------------------------------- words */

/** a context sentence with every "round N" of a round in the data as a link to that round's record */
function linkRounds(text, D) {
  if (typeof text !== "string" || !text) return text || null;
  const out = [];
  let at = 0;
  for (const m of text.matchAll(/\bround (\d+)/gi)) {
    const r = Number(m[1]);
    if (!D.R.has(r) && !D.allRounds.has(r)) continue;
    if (m.index > at) out.push(text.slice(at, m.index));
    out.push(el("a", { class: "bd-rl", href: D.ctx.href({ round: r }) }, m[0]));
    at = m.index + m[0].length;
  }
  if (at < text.length) out.push(text.slice(at));
  return out;
}

/* ---------------------------------------------------------------- the data of the window */

function windowData(core, ctx, P, phone) {
  const all = arr(core.rounds).filter((r) => isNum(r.round)).sort((a, b) => a.round - b.round);
  const winAll = ctx.win === "all" || all.length <= WINDOW;
  const rounds = winAll ? all : all.slice(-WINDOW);
  const first = rounds[0].round;
  const last = lastOf(rounds).round;
  const inWin = (r) => isNum(r) && r >= first && r <= last;
  const entries = arr(core.entries).filter((e) => inWin(e.round));
  const byRound = new Map();
  for (const e of entries) {
    if (!byRound.has(e.round)) byRound.set(e.round, []);
    byRound.get(e.round).push(e);
  }
  const batches = arr(core.batches).filter((b) => inWin(b.round)).sort((a, b) => a.round - b.round);
  const answered = new Set(arr(core.flagged_entries).filter((f) => f.shard !== null).map((f) => `${f.round}:${f.uid}`));
  const meta = core.meta || {};
  return {
    core,
    ctx,
    P,
    phone,
    all,
    allRounds: new Set(all.map((r) => r.round)),
    winAll,
    rounds,
    first,
    last,
    inWin,
    R: new Map(rounds.map((r) => [r.round, r])),
    entries,
    byRound,
    batches,
    B: new Map(batches.map((b) => [b.round, b])),
    answered,
    outcomeLine: new Map(),
    cap: num(meta.drift_cap) ?? LIMITS.driftCap,
    watch: num(meta.drift_watch) ?? LIMITS.driftWatch,
    seatCap: num(core.live?.seat_cap) ?? 6,
    /** where a dot of an entry leads: its record when it has stored answers, else its round */
    entryTarget: (round, uid) => (answered.has(`${round}:${uid}`) ? { entry: [round, uid] } : { round }),
  };
}

const scored = (row) => (num(row?.n_scored) ?? 0) > 0; // a round with no scored entry has no test result to compare

const act = (D) => (D.phone ? "Tap" : "Click");

/** a round's outcome in the words of readings.roundOutcome, as every page words it: "Defending model held", "Crowned uid 702:
 *  failed retest" (null for a round it cannot word); worked out once per draw, as the readout asks for it on every pointer move */
function outcomeWords(D, r) {
  if (!D.outcomeLine.has(r)) D.outcomeLine.set(r, roundOutcome(D.core, r)?.line ?? null);
  return D.outcomeLine.get(r);
}

/** open a target, or a new tab with a modifier key */
function opener(D, target) {
  return (e) => {
    if (e && (e.metaKey || e.ctrlKey)) window.open(D.ctx.href(target), "_blank", "noopener");
    else D.ctx.go(target);
  };
}

/** an entry as a dot of an every-entry row: its tooltip line, its click and its hint */
function entryDot(D, it, info) {
  const target = D.entryTarget(it.x, it.uid);
  return { px: it.px, py: it.py, r: it.r, info, open: opener(D, target), hint: target.entry ? `${act(D)} to open the record of uid ${it.uid}` : `${act(D)} to open round ${it.x}` };
}

/* ================================================================ the rows */

/* ---- Is the model improving? */

/* A round's pass rate and a model's benchmark score are what happened, so they are plain lines and dots: no band, no whisker, no
   "±" in the chart or its readout. Their 95% range and their error are columns of the table view. */

/** the 95% range of an observed rate as words for the table view, "54.1% to 56.1%"; null without both ends */
const rangeText = (x) => (isNum(x?.lo) && isNum(x?.hi) ? `${p1(x.lo)} to ${p1(x.hi)}` : null);

function passRate(D, head) {
  const { P } = D;
  const data = D.rounds.map((r) => ({ x: r.round, all: num(r.headline_pass), same: num(r.core_pass?.value), never: num(r.core_untrained_pass?.value) }));
  const vals = data.flatMap((d) => [d.all, d.same, d.never]);
  // the scale is at least 8 points tall, as it was with the band, so movements of a point or two do not look large
  const fitted = fit(vals, { pad: 0.07, floor: 0, ceil: 1, minSpan: 0.08 });
  const { dom, ticks } = fitted ? ticksOver(fitted, vals, 3) : { dom: null, ticks: [] };
  const series = [
    { key: "all", label: "All questions", color: P.grey, width: 1.5, kind: "line" },
    { key: "same", label: "Same questions", color: P.accent, width: 2, kind: "line" },
    { key: "never", label: "Never trained on", color: P.accent, width: 1.3, dash: "5 3", kind: "dash" },
  ];
  const latest = (k) => [...data].reverse().find((d) => isNum(d[k])) || null;
  return {
    ...head,
    height: 230,
    y: { domain: dom || [0, 1] },
    ticks,
    format: pctTick,
    legend: series.map((s) => ({ label: s.label, color: s.color, kind: s.kind })),
    draw(p) {
      if (!dom) return p.note(NOT_MEASURED);
      for (const s of series) p.line(data.map((d) => ({ x: d.x, y: d[s.key] })), { color: s.color, width: s.width, dash: s.dash });
      const ls = latest("same");
      if (ls) p.dot(p.x(ls.x), p.y(ls.same), { r: 4, fill: P.accent });
    },
    readout(r) {
      const x = D.R.get(r);
      if (!x) return [];
      const out = [];
      if (isNum(x.headline_pass)) out.push({ label: "All questions", text: p1(x.headline_pass), color: P.grey, kind: "line" });
      if (isNum(x.core_pass?.value)) out.push({ label: "Same questions", text: p1(x.core_pass.value), color: P.accent, kind: "line" });
      if (isNum(x.core_untrained_pass?.value)) out.push({ label: "Never trained on", text: p1(x.core_untrained_pass.value), color: P.accent, kind: "dash" });
      return out;
    },
    cols: [
      { key: "all", label: "All questions", get: (r) => num(D.R.get(r)?.headline_pass), fmt: p1 },
      { key: "same", label: "Same questions", get: (r) => num(D.R.get(r)?.core_pass?.value), fmt: p1 },
      { key: "sameRange", label: "Same questions, 95% range", text: true, sortable: false, get: (r) => rangeText(D.R.get(r)?.core_pass), fmt: (v) => v },
      { key: "never", label: "Never trained on", get: (r) => num(D.R.get(r)?.core_untrained_pass?.value), fmt: p1 },
    ],
  };
}

function bench(D, head) {
  const bm = D.core.benchmarks;
  if (!bm || typeof bm !== "object") return null; // no benchmark file in this build: the row is left out
  const { P } = D;
  const latestRound = num(D.core.meta?.latest_round) ?? D.last;
  const merged = (m) => m.kind === "merged" || m.kind === undefined || m.kind === null;
  const data = arr(bm.models)
    .filter((m) => merged(m) && isNum(m.round) && isNum(m.score) && D.inWin(m.round) && m.round <= latestRound)
    .map((m) => ({ x: m.round, v: m.score, se: num(m.se), uid: m.uid }))
    .sort((a, b) => a.x - b.x);
  const at = new Map(data.map((d) => [d.x, d]));
  const vals = data.map((d) => d.v);
  // the scale is at least 8 points tall, as it was with the error whiskers, so scores a point or two apart do not look far apart
  const fitted = fit(vals, { pad: 0.3, floor: 0, ceil: 1, minSpan: 0.08 });
  const { dom, ticks } = fitted ? ticksOver(fitted, vals, 3) : { dom: null, ticks: [] };
  return {
    ...head,
    height: 120,
    y: { domain: dom || [0, 1] },
    ticks,
    format: pctTick,
    draw(p) {
      if (!data.length) return p.note("No model was merged in these rounds.");
      for (const d of data) p.dot(p.x(d.x), p.y(d.v), { r: 4, fill: P.accent });
    },
    readout(r) {
      const d = at.get(r);
      return d ? [{ label: "Outside benchmarks", text: p1(d.v), color: P.accent, kind: "dot" }] : [];
    },
    cols: [
      { key: "bench", label: "Outside benchmarks", get: (r) => at.get(r)?.v ?? null, fmt: p1 },
      { key: "benchError", label: "Benchmark error, points", title: "One standard error of the average, in points", sortable: false, get: (r) => (isNum(at.get(r)?.se) ? at.get(r).se * 100 : null), fmt: (v) => fmtNum(v, 1) },
    ],
  };
}

function crowns(D, head) {
  const { P } = D;
  const crowned = D.rounds.filter((r) => isNum(r.crown?.delta));
  const spread = num(luck(D.core).noiseSd); // the spread between two runs of the same model: what luck alone gives, an expectation
  const passed = (r) => r.crown_fate === "passed_merged" || (!r.crown_fate && r.crown_status === "paid");
  const vals = crowned.flatMap((r) => [r.crown.delta * 100, isNum(r.crown_retest?.delta) ? r.crown_retest.delta * 100 : null]).filter(isNum);
  const normal = vals.filter((v) => Math.abs(v) < 8); // a jump like round 163's +27 is drawn off the scale
  const C = Math.max(3.4, (spread ?? 0) * 100 * 1.6, ...normal.map((v) => Math.abs(v) * 1.15));
  const step = C <= 4.5 ? 3 : C <= 9 ? 4 : 5;
  const reach = Math.floor(C / step) * step;
  const ticks = [-reach, 0, reach];
  return {
    ...head,
    height: 180,
    y: { domain: [-C, C] },
    ticks,
    format: (v) => (v > 0 ? "+" : v < 0 ? MINUS : "") + Math.abs(v),
    legend: [
      { label: "When crowned", color: P.ink2, kind: "dot" },
      { label: "Retest, passed", color: P.accent, kind: "dot-o" },
      { label: "Retest, failed", color: P.grey, kind: "dot-o" },
      ...(spread !== null ? [{ label: `Same-model spread ±${fmtNum(spread * 100, 1)} points`, color: P.grey, kind: "band" }] : []),
    ],
    draw(p) {
      if (spread !== null) {
        const n = Math.min(spread * 100, C);
        const a = p.y(n);
        const b = p.y(-n);
        p.layer("band").append(svgEl("rect", { x: p.left, y: a, width: p.iw, height: b - a, fill: P.noise }));
      }
      p.rule(0, { color: P.axis });
      if (!crowned.length) return p.note("No crown in these rounds.");
      for (const r of crowned) {
        const x = p.x(r.round);
        const g = r.crown.delta * 100;
        const rt = isNum(r.crown_retest?.delta) ? r.crown_retest.delta * 100 : null;
        const ok = passed(r);
        if (Math.abs(g) > C) {
          p.offTop(x, { color: P.ink2, text: `${sgn(g, 0)} points`, href: D.ctx.href({ round: r.round }) }); // what became of the crown is in the readout
          continue;
        }
        if (rt !== null) {
          const yr = p.y(Math.max(-C, Math.min(C, rt)));
          p.layer("line").append(svgEl("line", { x1: x, x2: x, y1: p.y(g), y2: yr, stroke: P.axis, "stroke-width": 1 }));
          p.ring(x, yr, 4.5, ok ? P.accent : P.grey);
        }
        p.dot(x, p.y(g), { r: 4, fill: P.ink2 });
      }
    },
    readout(r) {
      const x = D.R.get(r);
      if (!x || !isNum(x.crown?.delta)) return [];
      const out = [{ label: "Crown gain", text: pts(x.crown.delta), color: P.ink2, kind: "dot" }];
      const f = fateWords(x);
      if (isNum(x.crown_retest?.delta)) out.push({ label: "Retest gain", text: `${pts(x.crown_retest.delta)}${f ? `, ${f}` : ""}`, color: passed(x) ? P.accent : P.grey, kind: "dot-o" });
      else if (f) out.push({ label: "Retest", text: f, color: P.grey, kind: "dot-o" });
      return out;
    },
    cols: [
      { key: "gain", label: "Crown gain", get: (r) => (isNum(D.R.get(r)?.crown?.delta) ? D.R.get(r).crown.delta * 100 : null), fmt: (v) => sgn(v) },
      { key: "retest", label: "Retest gain", get: (r) => (isNum(D.R.get(r)?.crown_retest?.delta) ? D.R.get(r).crown_retest.delta * 100 : null), fmt: (v) => sgn(v) },
      { key: "fate", label: "Crown result", text: true, get: (r) => (D.R.get(r)?.crown ? fateWords(D.R.get(r)) || null : null), fmt: (v) => v },
    ],
  };
}

function easyCheck(D, head) {
  return lineRow(D, head, {
    height: 76,
    get: (r) => num(r.anchor_head_pass),
    fmt: p1,
    label: "Easy-check pass rate",
    // whole steps of 5 points around the values, both ends labelled
    domain: (vals) => {
      const lo = Math.max(0, Math.floor((Math.min(...vals) - 0.01) * 20) / 20);
      const hi = Math.min(1, Math.ceil((Math.max(...vals) + 0.01) * 20) / 20);
      return [lo, Math.max(hi, lo + 0.05)];
    },
    ticks: ([lo, hi]) => [lo, hi],
    col: "Easy check",
  });
}

/* ---- Is anyone gaming the test? */

/** every entry of every round as a dot: drift, weight change and training time share this */
function entryRow(D, head, o) {
  const { P } = D;
  const items = [];
  for (const r of D.rounds) {
    for (const e of D.byRound.get(r.round) || []) {
      const v = o.get(e, r);
      if (!isNum(v) || (o.log && !(v > 0))) continue;
      const crowned = isNum(r.winner_uid) && r.winner_uid === e.uid && (r.outcome === "applied" || !!r.crown);
      items.push({ x: r.round, v, uid: e.uid, e, crowned, level: o.level(e, v) });
    }
  }
  const typical = new Map(D.rounds.map((r) => [r.round, o.typical ? o.typical(r) : null]));
  const vals = items.map((i) => i.v);
  let domain;
  let ticks;
  if (o.log) {
    const lo = Math.min(...vals, ...[...typical.values()].filter(isNum));
    const decade = 10 ** Math.floor(Math.log10(lo)); // start at the power of ten below when it is near, so a grid line sits under the dots
    domain = vals.length ? [Math.max(1e-6, lo / decade <= 4 ? decade : lo * 0.6), Math.max(o.least ?? 0, Math.max(...vals) * 1.6)] : [0.001, 1];
    ticks = logTicks(domain[0], domain[1]);
  } else {
    const top = vals.length ? Math.max(o.least ?? 0, (quantile(vals, 0.98) ?? 0) * 1.25) : 1;
    domain = [0, d3.scaleLinear().domain([0, top]).nice(3).domain()[1]];
    ticks = ticksFor(0, domain[1], 3);
  }
  // the key names the kinds of mark this window has, then the reference lines (thresholds, the round's typical)
  const has = (lvl) => items.some((i) => i.level === lvl);
  const legend = [{ label: o.unit ? `Entry, ${o.unit}` : "Entry", color: P.grey, kind: "dot" }];
  if (items.some((i) => i.crowned)) legend.push({ label: "Crowned", color: P.accent, kind: "dot" });
  if (has("watch")) legend.push({ label: o.watchName, color: P.watch, kind: "dot-o" });
  if (o.overName && has("over")) legend.push({ label: o.overName, color: P.alarm, kind: "diamond" });
  for (const l of o.lines || []) legend.push({ label: l.label, color: l.style.color, kind: l.kind });
  if (o.typical && D.rounds.some((r) => items.filter((i) => i.x === r.round).length >= 2)) legend.push({ label: "Typical of the round", color: P.grey, kind: "line" });
  return {
    ...head,
    height: o.height,
    y: { domain, scale: o.log ? "log" : "linear" },
    ticks,
    format: o.log ? logTick : (v) => fmtInt(v),
    legend,
    draw(p) {
      for (const l of o.lines || []) p.rule(l.v, l.style);
      if (o.typical) {
        // the round's typical value as a thin line; a round with one entry has no typical apart from that entry, so the line
        // breaks there instead of running to it
        const line = D.rounds.map((r) => ({ x: r.round, y: items.filter((i) => i.x === r.round).length >= 2 ? num(typical.get(r.round)) : null }));
        p.line(line, { color: P.grey, width: 1.25 });
        line.forEach((d, i) => {
          if (isNum(d.y) && !isNum(line[i - 1]?.y) && !isNum(line[i + 1]?.y)) {
            const x = p.x(d.x);
            const half = Math.min(8, p.unit * 0.35);
            p.layer("line").append(svgEl("line", { x1: x - half, x2: x + half, y1: p.y(d.y), y2: p.y(d.y), stroke: P.grey, "stroke-width": 1.25, "stroke-linecap": "round" }));
          }
        });
      }
      if (!items.length) return p.note(NOT_MEASURED);
      const small = D.phone ? 2.3 : 2.8;
      for (const it of items) it.r = it.level === "over" ? 5 : it.level === "watch" ? 4.6 : it.crowned ? 3.6 : small;
      // a value above a linear scale: a small triangle at the top edge, the largest one with its value
      const off = items.filter((i) => i.v > domain[1]);
      const biggest = off.reduce((m, i) => (m === null || i.v > m.v ? i : m), null);
      for (const it of off) {
        const x = p.x(it.x) + (off.filter((q) => q.x === it.x).indexOf(it) - (off.filter((q) => q.x === it.x).length - 1) / 2) * 8;
        p.offTop(x, { color: it.level === "watch" ? P.watch : it.crowned ? P.accent : P.grey, text: it === biggest ? o.fmt(it.v) : null, href: it === biggest ? D.ctx.href(D.entryTarget(it.x, it.uid)) : null });
        p.points.push(entryDot(D, { ...it, px: x, py: p.top + 1, r: 5 }, { label: `uid ${it.uid}${it.crowned ? ", crowned" : ""}`, text: `${o.fmt(it.v)}, off the scale`, color: P.grey, kind: "triangle" }));
      }
      p.swarm(items.filter((i) => !(i.v > domain[1])));
      const order = { ok: 0, watch: 2, over: 3 };
      const sorted = [...items].filter((i) => i.px !== undefined && !(i.v > domain[1])).sort((a, b) => order[a.level] + (a.crowned ? 1 : 0) - (order[b.level] + (b.crowned ? 1 : 0)));
      for (const it of sorted) {
        if (it.level === "over") p.shape("diamond", it.px, it.py, 5.2, P.alarm);
        else if (it.level === "watch") {
          p.ring(it.px, it.py, 4.6, P.watch, { fill: it.crowned ? P.accent : null });
        } else if (it.crowned) p.dot(it.px, it.py, { r: 3.6, fill: P.accent });
        else p.dot(it.px, it.py, { r: small, fill: P.grey, opacity: 0.85 });
        const state = it.level === "over" ? o.overWords : it.level === "watch" ? o.watchWords : "";
        p.points.push(entryDot(D, it, { label: `uid ${it.uid}${it.crowned ? ", crowned" : ""}`, text: `${o.fmt(it.v)}${state ? `, ${state}` : ""}`, color: it.level === "over" ? P.alarm : it.level === "watch" ? P.watch : it.crowned ? P.accent : P.grey, kind: it.level === "over" ? "diamond" : it.level === "watch" ? "dot-o" : "dot" }));
      }
    },
    readout(r) {
      const list = items.filter((i) => i.x === r).sort((a, b) => b.v - a.v);
      const out = [];
      const t = typical.get(r);
      if (isNum(t)) out.push({ label: o.typicalLabel, text: o.fmt(t), color: P.grey, kind: "line" });
      if (!list.length) return out;
      const top = list[0];
      out.push({ label: o.topLabel, text: `${o.fmt(top.v)}, uid ${top.uid}`, color: top.level === "over" ? P.alarm : top.level === "watch" ? P.watch : top.crowned ? P.accent : P.grey, kind: top.level === "over" ? "diamond" : top.level === "watch" ? "dot-o" : "dot" });
      const cr = list.find((i) => i.crowned);
      if (cr && cr !== top) out.push({ label: "Crowned entry", text: `${o.fmt(cr.v)}, uid ${cr.uid}`, color: P.accent, kind: "dot" });
      for (const [lvl, name, color, kind] of [["over", o.overName, P.alarm, "diamond"], ["watch", o.watchName, P.watch, "dot-o"]]) {
        const fl = list.filter((i) => i.level === lvl && i !== top);
        if (fl.length && name) out.push({ label: name, text: fl.map((i) => `uid ${i.uid}`).join(", "), color, kind });
      }
      return out;
    },
    cols: o.cols(items, typical),
  };
}

function drift(D, head) {
  const { P, cap, watch } = D;
  return entryRow(D, head, {
    height: 150,
    log: true,
    least: cap * 1.6,
    get: (e, r) => {
      // the round's top drift stands in for its entry when the entry's own reading is missing or lower (as in readings.js)
      const own = num(e.drift);
      const top = num(r.top_drift);
      return top !== null && num(r.top_drift_uid) === e.uid && (own === null || top > own) ? top : own;
    },
    level: (e, v) => (v > cap ? "over" : v > watch ? "watch" : "ok"),
    fmt: drift3,
    watchName: "Above the watch line",
    overName: "Over the cap",
    watchWords: "above the watch line",
    overWords: "over the cap",
    topLabel: "Largest drift",
    lines: [
      { v: watch, label: `Watch line ${fmtNum(watch, 2)}`, kind: "dash", style: { color: P.watch, dash: "3 3", opacity: 0.85 } },
      { v: cap, label: `Cap ${fmtNum(cap, 2)}`, kind: "line", style: { color: P.alarm, opacity: 0.7 } },
    ],
    cols: (items) => {
      const top = (r) => items.filter((i) => i.x === r).sort((a, b) => b.v - a.v)[0] || null;
      return [
        { key: "drift", label: "Largest drift", get: (r) => top(r)?.v ?? null, fmt: drift3 },
        { key: "driftUid", label: "Its entry", text: true, get: (r) => (top(r) ? `uid ${top(r).uid}` : null), fmt: (v) => v },
        { key: "watchN", label: "Above the watch line", get: (r) => (D.R.has(r) ? items.filter((i) => i.x === r && i.level !== "ok").length : null), fmt: (v) => fmtInt(v) },
      ];
    },
  });
}

function weight(D, head) {
  const { P } = D;
  return entryRow(D, head, {
    height: 120,
    log: true,
    least: 2,
    get: (e) => num(e.step_size),
    level: (e) => ((e.flags || []).includes("step_size_3x") ? "watch" : "ok"),
    typical: (r) => num(r.step_size_median) ?? median((D.byRound.get(r.round) || []).map((e) => num(e.step_size)).filter((v) => v > 0)),
    typicalLabel: "Typical weight change",
    fmt: stepFmt,
    watchName: "Three times the typical",
    watchWords: "three times the round's typical",
    topLabel: "Largest",
    cols: (items, typical) => [
      { key: "step", label: "Typical weight change", get: (r) => num(typical.get(r)), fmt: stepFmt },
      { key: "stepMax", label: "Largest", get: (r) => (items.some((i) => i.x === r) ? Math.max(...items.filter((i) => i.x === r).map((i) => i.v)) : null), fmt: stepFmt },
    ],
  });
}

function trainTime(D, head) {
  const { P } = D;
  const minutes = (s) => (isNum(s) ? s / 60 : null);
  const fmtMin = (v) => `${fmtNum(v, v < 10 ? 1 : 0)} min`;
  return entryRow(D, head, {
    height: 110,
    log: false,
    least: 10,
    get: (e) => minutes(num(e.train_wall_s)),
    level: (e) => ((e.flags || []).includes("train_time_3x") ? "watch" : "ok"),
    typical: (r) => minutes(num(r.train_time_median) ?? median((D.byRound.get(r.round) || []).map((e) => num(e.train_wall_s)))),
    typicalLabel: "Typical training time",
    unit: "minutes",
    fmt: fmtMin,
    watchName: "Three times the typical",
    watchWords: "three times the round's typical",
    topLabel: "Longest",
    cols: (items, typical) => [{ key: "train", label: "Typical training", get: (r) => num(typical.get(r)), fmt: fmtMin }],
  });
}

/** per crowned file, a share against its limit: the answer keys (its test and its retest) and the copied pool text */
function fileRow(D, head, o) {
  const { P } = D;
  const files = D.batches.map((b) => ({ x: b.round, a: num(b[o.a]), b: o.b ? num(b[o.b]) : null })).filter((f) => f.a !== null || f.b !== null);
  const normal = files.flatMap((f) => [f.a, f.b]).filter((v) => isNum(v) && v < 0.5);
  const top = Math.max(o.least, Math.ceil((Math.max(0, ...normal) * 1.25) / o.step - 1e-9) * o.step);
  // grid lines at multiples of the limit's step (0, 3%, 6%), or at round numbers when a taller scale would crowd them
  const ticks = [];
  if (top / o.step <= 3) for (let t = 0; t <= top + 1e-9; t += o.step) ticks.push(Number(t.toFixed(4)));
  else ticks.push(...ticksFor(0, top, 3));
  const at = new Map(files.map((f) => [f.x, f]));
  const legend = [
    { label: o.aName, color: P.accent, kind: "dot" },
    ...(o.b ? [{ label: o.bName, color: P.accent, kind: "dot-o" }] : []),
    { label: `Limit ${p0(o.limit)}`, color: P.alarm, kind: "line" },
  ];
  return {
    ...head,
    height: o.height,
    y: { domain: [0, top] },
    ticks,
    format: pctTick,
    legend,
    draw(p) {
      p.rule(o.limit, { color: P.alarm, opacity: 0.7 });
      if (!files.length) return p.note("No crowned file in these rounds.");
      const off = o.b ? Math.min(4, p.unit * 0.24) : 0;
      const r = D.phone ? 3.2 : 4;
      for (const f of files) {
        const x = p.x(f.x);
        for (const [v, dx, hollow] of [[f.b, off, true], [f.a, -off, false]]) {
          if (v === null) continue;
          if (v > top) {
            p.offTop(x + dx, { color: v > o.limit ? P.alarm : P.accent, text: p0(v), href: D.ctx.href({ round: f.x }) });
            continue;
          }
          const y = p.y(v);
          if (hollow) p.ring(x + dx, y, r, P.accent);
          else p.dot(x + dx, y, { r, fill: P.accent });
        }
      }
    },
    readout(r) {
      const f = at.get(r);
      if (!f) return [];
      const out = [];
      if (f.a !== null) out.push({ label: o.aName, text: p1(f.a), color: P.accent, kind: "dot" });
      if (f.b !== null) out.push({ label: o.bName, text: p1(f.b), color: P.accent, kind: "dot-o" });
      return out;
    },
    cols: [
      { key: o.a, label: o.aCol, get: (r) => at.get(r)?.a ?? null, fmt: p1 },
      ...(o.b ? [{ key: o.b, label: o.bCol, get: (r) => at.get(r)?.b ?? null, fmt: p1 }] : []),
    ],
  };
}

function keys(D, head) {
  return fileRow(D, head, { height: 120, a: "key_exposure_test", b: "key_exposure_retest", limit: LIMITS.keys, least: 0.06, step: 0.03, aName: "Its own test", bName: "Its retest", aCol: "Answers in its test", bCol: "In its retest" });
}

function copied(D, head) {
  return fileRow(D, head, { height: 100, a: "recite_share", b: null, limit: LIMITS.copied, least: 0.1, step: 0.05, aName: "Copied pool text", aCol: "Copied pool text" });
}

/* ---- Can the test be trusted? */

/** one line of a per-round reading: the reading's head names it, so it has no end label */
function lineRow(D, head, o) {
  const { P } = D;
  const data = D.rounds.map((r) => ({ x: r.round, y: o.scoredOnly && !scored(r) ? null : num(o.get(r)) }));
  const vals = data.map((d) => d.y).filter(isNum);
  const compact = o.height < 90;
  // a row read for its level gets a labelled tick above its highest value; a compact row keeps its two ticks
  const { dom, ticks } = !vals.length ? { dom: null, ticks: [] } : o.ticks ? { dom: o.domain(vals), ticks: o.ticks(o.domain(vals)) } : compact ? { dom: o.domain(vals), ticks: ticksFor(...o.domain(vals), 2) } : ticksOver(o.domain(vals), vals, 3);
  const at = new Map(data.map((d) => [d.x, d.y]));
  return {
    ...head,
    height: o.height,
    margin: o.margin,
    y: { domain: dom || [0, 1] },
    ticks,
    format: o.axis || pctTick,
    draw(p) {
      if (!dom) return p.note(o.empty || NOT_MEASURED);
      p.line(data, { color: P.accent, width: compact ? 1.5 : 2 });
      if (o.dots) for (const d of data) if (isNum(d.y)) p.dot(p.x(d.x), p.y(d.y), { r: 2.2, fill: P.accent });
      const l = [...data].reverse().find((d) => isNum(d.y));
      if (l && !o.dots) p.dot(p.x(l.x), p.y(l.y), { r: compact ? 3 : 4, fill: P.accent });
      // a lone value between gaps would draw no line: give it a dot
      data.forEach((d, i) => {
        if (!isNum(d.y) || o.dots || d === l) return;
        if (!isNum(data[i - 1]?.y) && !isNum(data[i + 1]?.y)) p.dot(p.x(d.x), p.y(d.y), { r: 2.5, fill: P.accent });
      });
    },
    readout(r) {
      const v = at.get(r);
      return isNum(v) ? [{ label: o.label, text: o.text ? o.text(v, r) : o.fmt(v), color: P.accent, kind: o.dots ? "dot" : "line" }] : [];
    },
    cols: [{ key: o.col, label: o.col, get: (r) => at.get(r) ?? null, fmt: o.fmt }],
  };
}

function trained(D, head) {
  return lineRow(D, head, {
    height: 120,
    scoredOnly: true,
    get: (r) => r.trained_share_of_test,
    fmt: p1,
    label: "Test already trained on",
    domain: (vals) => [0, Math.max(0.1, Math.max(...vals) * 1.15)],
    col: "Already trained on",
  });
}

function middle(D, head) {
  return lineRow(D, head, {
    height: 76,
    scoredOnly: true,
    get: (r) => r.pool?.middle_share_test,
    fmt: p1,
    label: "Mid-difficulty share",
    domain: (vals) => {
      const lo = Math.max(0, Math.floor((Math.min(...vals) - 0.03) * 10) / 10);
      const hi = Math.min(1, Math.ceil((Math.max(...vals) + 0.03) * 10) / 10);
      return [lo, Math.max(hi, lo + 0.1)];
    },
    ticks: ([lo, hi]) => [lo, hi], // both ends are whole tens of percent, so the labels hold the whole line
    col: "Mid-difficulty",
  });
}

/** the wrong passes of a round: { wrong, passes } from the test answers read, or null */
function graderOf(row) {
  const ro = row?.rollout;
  if (!ro || typeof ro !== "object" || !isNum(ro.clear_false_pass_rate)) return null;
  const roles = ["head", "winner"].map((k) => ro.roles?.[k]).filter((x) => x && typeof x === "object");
  return { rate: ro.clear_false_pass_rate, wrong: roles.reduce((s, x) => s + (num(x.clear_false_pass) ?? 0), 0), passes: roles.reduce((s, x) => s + (num(x.passes) ?? 0), 0) };
}

function grader(D, head) {
  const row = lineRow(D, head, {
    height: 64,
    get: (r) => graderOf(r)?.rate ?? null,
    fmt: (v) => fmtPct(v, 2),
    text: (v, r) => {
      const g = graderOf(D.R.get(r));
      return g && g.passes ? `${fmtInt(g.wrong)} of ${fmtInt(g.passes)} (${fmtPct(v, 2)})` : fmtPct(v, 2);
    },
    dots: true,
    label: "Wrong answers that passed",
    domain: (vals) => [0, Math.max(0.005, Math.max(...vals) * 1.25)],
    ticks: ([, hi]) => (hi <= 0.0051 ? [0, 0.005] : ticksFor(0, hi, 2)),
    axis: (v) => fmtPct(v, 1),
    empty: "No test answers were read in these rounds.",
    col: "Wrong passes",
  });
  row.cols = [
    { key: "wrong", label: "Wrong passes", get: (r) => graderOf(D.R.get(r))?.wrong ?? null, fmt: (v) => fmtInt(v) },
    { key: "passes", label: "Passes read", get: (r) => graderOf(D.R.get(r))?.passes ?? null, fmt: (v) => fmtInt(v) },
  ];
  return row;
}

function formDiff(D, head) {
  return lineRow(D, head, {
    height: 76,
    get: (r) => r.rollout?.false_pass_rate,
    fmt: p1,
    label: "Differ from the key in form",
    domain: (vals) => [0, topOf(vals, { least: 0.02, room: 1.2 })],
    ticks: ([lo, hi]) => [lo, hi], // topOf rounds the top to a clean step, so the two labels hold the whole line
    empty: "No test answers were read in these rounds.",
    col: "Differ in form",
  });
}

function swapped(D, head) {
  const { P } = D;
  const ROUTINE = { high: "too easy", low: "too hard", displaced: "replaced" };
  const data = D.rounds
    .filter((r) => r.pool && typeof r.pool === "object")
    .map((r) => {
      const by = r.pool.retired_by_reason || {};
      const broken = num(by.withdrawn) ?? 0;
      const parts = Object.entries(by).filter(([k, n]) => k !== "withdrawn" && num(n) > 0);
      return { x: r.round, broken, routine: parts.reduce((s, [, n]) => s + n, 0), parts };
    });
  const at = new Map(data.map((d) => [d.x, d]));
  const top = topOf(data.map((d) => d.broken + d.routine), { least: 10, room: 1 });
  return {
    ...head,
    height: 120,
    y: { domain: [0, top] },
    ticks: ticksFor(0, top, 3),
    format: (v) => fmtInt(v),
    legend: [
      { label: "Broken", color: P.accent, kind: "bar" },
      { label: "Too easy, too hard or replaced", color: P.grey, kind: "bar" },
    ],
    draw(p) {
      if (!data.length) return p.note(NOT_MEASURED);
      p.columns(data.map((d) => ({ x: d.x, parts: [{ v: d.broken, color: P.accent }, { v: d.routine, color: P.grey }] })));
    },
    readout(r) {
      const d = at.get(r);
      if (!d) return [];
      const why = d.parts.sort((a, b) => b[1] - a[1]).map(([k, n]) => `${fmtInt(n)} ${ROUTINE[k] || k.replace(/_/g, " ")}`).join(", ");
      return [
        { label: "Broken", text: fmtInt(d.broken), color: P.accent, kind: "bar" },
        { label: "Too easy, too hard or replaced", text: d.routine ? `${fmtInt(d.routine)} (${why})` : "0", color: P.grey, kind: "bar" },
      ];
    },
    cols: [
      { key: "broken", label: "Broken out", get: (r) => at.get(r)?.broken ?? null, fmt: (v) => fmtInt(v) },
      { key: "routine", label: "Other reasons out", get: (r) => at.get(r)?.routine ?? null, fmt: (v) => fmtInt(v) },
    ],
  };
}

function poolMix(D, head) {
  const { P } = D;
  const C = groupColors(P);
  const labels = D.core.meta?.group_labels || {};
  const KEYS = ["miner", "original", "screened"];
  const name = { miner: labels.miner || "Miner-submitted", original: labels.original || "Original pool", screened: labels.screened || "Screened imports" };
  const share = (r, k) => {
    const mix = r?.pool?.mix;
    if (!mix || typeof mix !== "object") return null;
    const tot = KEYS.reduce((s, kk) => s + (num(mix[kk]) ?? 0), 0);
    return tot > 0 ? (num(mix[k]) ?? 0) / tot : null;
  };
  const data = D.rounds.map((r) => ({ x: r.round, ...Object.fromEntries(KEYS.map((k) => [k, share(r, k)])) }));
  const vals = data.flatMap((d) => KEYS.map((k) => d[k])).filter(isNum);
  const top = vals.length ? Math.min(1, Math.ceil((Math.max(...vals) + 0.06) * 5) / 5) : 1;
  const { dom, ticks } = vals.length ? ticksOver([0, top], vals, 3) : { dom: [0, 1], ticks: [] };
  return {
    ...head,
    height: 110,
    y: { domain: dom },
    ticks,
    format: pctTick,
    legend: KEYS.map((k) => ({ label: name[k], color: C[k], kind: "line" })),
    draw(p) {
      if (!vals.length) return p.note(NOT_MEASURED);
      for (const k of KEYS) p.line(data.map((d) => ({ x: d.x, y: d[k] })), { color: C[k], width: 2 });
    },
    readout(r) {
      const d = data.find((x) => x.x === r);
      return d ? KEYS.filter((k) => isNum(d[k])).map((k) => ({ label: name[k], text: p1(d[k]), color: C[k], kind: "line" })) : [];
    },
    cols: KEYS.map((k) => ({ key: `mix_${k}`, label: name[k], get: (r) => data.find((x) => x.x === r)?.[k] ?? null, fmt: p0 })),
  };
}

/* ---- Is it running? */

function seats(D, head) {
  const { P } = D;
  const cap = Math.max(D.seatCap, ...D.rounds.map((r) => num(r.seats) ?? 0));
  return {
    ...head,
    height: 84,
    margin: { t: 16, b: 8 },
    y: { domain: [0, cap] },
    ticks: cap % 2 === 0 ? [0, cap / 2, cap] : [0, cap],
    format: (v) => fmtInt(v),
    legend: D.rounds.some((r) => r.outcome === "no_decision") ? [{ label: "Seats used", color: P.grey, kind: "bar" }, { label: "No decision", color: P.grey, kind: "bar-o" }] : null,
    draw(p) {
      const rows = D.rounds.filter((r) => num(r.seats) !== null);
      if (!rows.length) return p.note(NOT_MEASURED);
      const nd = (r) => r.outcome === "no_decision";
      const { tops, bw } = p.columns(rows.map((r) => ({ x: r.round, parts: [{ v: r.seats, color: P.grey, hollow: nd(r) }] })));
      for (const r of rows) {
        const x = p.x(r.round);
        const y = tops.get(r.round);
        if (nd(r)) {
          const s = Math.min(3.5, bw / 2 + 0.5);
          const cy = y - 7;
          p.layer("dots").append(svgEl("path", { d: `M${x - s},${cy - s}L${x + s},${cy + s}M${x + s},${cy - s}L${x - s},${cy + s}`, stroke: P.ink2, "stroke-width": 1.5, "stroke-linecap": "round", fill: "none" }));
        }
      }
    },
    readout(r) {
      const x = D.R.get(r);
      if (!x || num(x.seats) === null) return [];
      return [{ label: "Seats used", text: `${fmtInt(x.seats)} of ${fmtInt(D.seatCap)}${x.outcome === "no_decision" ? ", no decision" : ""}`, color: P.grey, kind: x.outcome === "no_decision" ? "bar-o" : "bar" }];
    },
    cols: [
      { key: "seats", label: "Seats used", get: (r) => num(D.R.get(r)?.seats), fmt: (v) => fmtInt(v) },
      { key: "outcome", label: "Outcome", text: true, get: (r) => (D.R.has(r) ? outcomeWords(D, r) : null), fmt: (v) => v },
    ],
  };
}

function roundLength(D, head) {
  const wall = (r) => num(r.wall_total_s) ?? (isNum(r.closed_at) && isNum(r.opened_at) ? r.closed_at - r.opened_at : null);
  return lineRow(D, head, {
    height: 76,
    get: (r) => (isNum(wall(r)) ? wall(r) / 60 : null),
    fmt: (v) => fmtDur(v * 60),
    label: "Round length",
    domain: (vals) => [0, Math.max(60, Math.ceil((Math.max(...vals) * 1.1) / 60) * 60)],
    ticks: ([, hi]) => {
      const hours = hi / 60;
      const stepH = hours <= 2 ? 1 : hours <= 4 ? 2 : Math.ceil(hours / 2);
      const out = [];
      for (let m = 0; m <= hi + 1e-9; m += 60 * stepH) out.push(m);
      return out;
    },
    axis: (m) => (m === 0 ? "0" : `${fmtInt(m / 60)} h`),
    col: "Round length",
  });
}

/* ---------------------------------------------------------------- the board's rows, in their groups */

const ROWS = {
  passRate,
  bench,
  crowns,
  easyCheck,
  drift,
  weight,
  keys,
  trainTime,
  copied,
  trained,
  swapped,
  middle,
  grader,
  poolMix,
  formDiff,
  seats,
  roundLength,
};
// the order inside each group: the rows of BOARD_GROUPS' readings first, the "more" rows after them
const ORDER = ["passRate", "bench", "crowns", "easyCheck", "drift", "weight", "keys", "trainTime", "copied", "trained", "swapped", "middle", "grader", "poolMix", "formDiff", "seats", "roundLength"];

/* ---------------------------------------------------------------- the pieces around the rows */

function incidentsLine(D, markers) {
  if (!markers.length) return null;
  const { P } = D;
  const sorted = [...markers].sort((a, b) => a.round - b.round);
  const lower = (s) => (s.length > 1 && s[1] === s[1].toLowerCase() ? s[0].toLowerCase() + s.slice(1) : s);
  const parts = [];
  sorted.forEach((m, i) => {
    if (i) parts.push(el("span", { class: "bd-sep", "aria-hidden": "true" }, " · "));
    parts.push(el("a", { class: "bd-rl", href: D.ctx.href({ round: m.round }) }, `Round ${m.round}`), `: ${lower(m.label)}`);
  });
  const g = svgEl("svg", { class: "bd-inc-g", width: 12, height: 12, viewBox: "-6 -6 12 12", "aria-hidden": "true" });
  g.append(svgEl("path", { d: symbolPath("triangle", 4.1), fill: P.alarm }));
  return [g, el("span", { class: "bd-inc-t" }, ...parts)];
}

function pinText(D, core, ctx, r) {
  if (r === null || r === undefined) return [el("span", { class: "bd-pin-hint" }, `${act(D)} a round in any row to pin it.`)];
  const row = ctx.ix?.rounds?.get(r) || arr(core.rounds).find((x) => x.round === r);
  const clear = el("button", { type: "button", class: "bd-clear" }, "Clear");
  clear.addEventListener("click", () => ctx.select(null));
  return [
    el("span", { class: "bd-pin-t" }, el("strong", {}, `Round ${r}`), outcomeWords(D, r) ? [" · ", outcomeWords(D, r)] : null, row && isNum(row.closed_at) ? [" · ", relSpan(row.closed_at, "closed ")] : null),
    row ? goLink(`Open round ${r}`, ctx.href({ round: r })) : null,
    clear,
  ];
}

const HOWTO = [
  "Every row shares one round axis: a round sits in the same column in every row, and the shaded column is the latest round.",
  "Point at any row, or focus the board and use the arrow keys, to read every row at that round; click to pin a round, and again to let it go.",
  "A red line marks an incident. Point at a marker above the rows to see its line through every row; click it for the detail.",
  "In the rows of every entry, each dot is one entry; click it to open that entry. A small triangle at the top of a row is a value off the scale.",
];

/** the table view: one table per question (and one for the markers), every value of the rows, newest round first */
function tableView(D, specs, ctx, getMore) {
  const d = el("details", { class: "bd-tv" }, el("summary", {}, "Table view of the board"));
  const body = el("div", { class: "bd-tv-body" });
  d.append(body);
  const draw = () => {
    const more = getMore();
    const tabs = [];
    for (const g of BOARD_GROUPS) {
      const cols = specs.filter((s) => s.group === g.id && !s.more).flatMap((s) => s.cols || []);
      if (cols.length) tabs.push({ value: g.id, label: TAB_NAME[g.id] || g.question, caption: g.question, cols });
    }
    if (more) {
      const cols = specs.filter((s) => s.more).flatMap((s) => s.cols || []);
      if (cols.length) tabs.push({ value: "more", label: "More rows", cols });
    }
    if (D.core.markers && arr(D.core.markers).some((m) => D.inWin(m.round))) tabs.push({ value: "markers", label: "Markers" });
    if (!tabs.some((t) => t.value === tableTab)) tableTab = tabs[0]?.value || "model";
    const holder = el("div", { class: "bd-tv-table" });
    const paint = () => {
      const t = tabs.find((x) => x.value === tableTab);
      if (!t) return holder.replaceChildren();
      if (t.value === "markers") {
        const rows = arr(D.core.markers).filter((m) => D.inWin(m.round)).sort((a, b) => b.round - a.round || a.kind.localeCompare(b.kind));
        holder.replaceChildren(
          table({
            id: "board-markers",
            caption: "Markers in view",
            columns: [
              { key: "round", label: "Round", num: true, format: (v) => String(v) },
              { key: "kind", label: "Kind", get: (m) => ({ incident: "Incident", rule: "Rule change", cleanup: "Cleanup", code: "Code change" })[m.kind] || m.kind },
              { key: "label", label: "Marker" },
              { key: "detail", label: "Detail", wrap: true },
            ],
            rows,
            href: (m) => ctx.href({ round: m.round }),
          })
        );
        return;
      }
      const rows = [...D.rounds].reverse().map((r) => ({ round: r.round }));
      holder.replaceChildren(
        table({
          id: `board-${t.value}`,
          caption: t.caption || t.label,
          columns: [
            { key: "round", label: "Round", num: true, format: (v) => String(v) },
            ...t.cols.map((c) => ({ key: c.key, label: c.label, title: c.title, num: !c.text, sortable: c.sortable !== false, get: (row) => c.get(row.round), format: (v) => (v === null || v === undefined || (typeof v === "number" && !Number.isFinite(v)) ? "" : c.fmt(v)) })),
          ],
          rows,
          href: (row) => ctx.href({ round: row.round }),
        })
      );
    };
    const tabsEl = seg(tabs.map((t) => ({ value: t.value, label: t.label })), tableTab, (v) => {
      tableTab = v;
      paint();
    }, { label: "Which rows" });
    body.replaceChildren(el("div", { class: "bd-tv-tabs" }, tabsEl), holder);
    paint();
  };
  let built = false;
  d.addEventListener("toggle", () => {
    if (!d.open || built) return;
    built = true;
    draw();
  });
  return { el: d, redraw: () => built && draw() };
}

/* ================================================================ render */

export function render(mount, core, ctx) {
  mount.replaceChildren();
  if (lastStack) {
    lastStack.destroy();
    lastStack = null;
  }
  if (!arr(core?.rounds).some((r) => isNum(r.round))) {
    mount.append(el("p", { class: "ui-empty" }, "No rounds in the data."));
    return;
  }
  // the first draw may run before the web font has loaded; the margins and labels are measured, so draw again once it has
  if (!fontsHooked && document.fonts && document.fonts.status !== "loaded") {
    fontsHooked = true;
    document.fonts.ready.then(() => ctx.rerender());
  }
  const P = pal();
  const phone = isPhone();
  const D = windowData(core, ctx, P, phone);
  const readings = boardRows(core) || {};

  const root = el("div", { class: "bd" });
  mount.append(root);

  // header: the name, the window, the marker kinds, how to read the board
  const kinds = el("div", { class: "bd-kinds", role: "group", "aria-label": "Marker kinds shown in the lane" });
  const head = el("header", { class: "bd-head" }, el("h2", { class: "bd-title" }, "Over time"));
  if (D.all.length > WINDOW) {
    head.append(seg([{ value: "30", label: `Last ${WINDOW} rounds` }, { value: "all", label: `All ${D.all.length}` }], D.winAll ? "all" : "30", (v) => ctx.setWin(v), { label: "Rounds shown" }));
  }
  head.append(kinds, el("details", { class: "ui-how bd-howto" }, el("summary", {}, "How to read the board"), el("div", { class: "ui-how-t" }, ...HOWTO.map((t) => el("p", {}, t)))));
  root.append(head);

  // the rows: their heads from readings.js, their marks from the builders above
  const specs = [];
  for (const id of ORDER) {
    const r = readings[id];
    if (!r) continue;
    const headOf = { id, group: r.group, name: r.name, reading: r.reading, context: linkRounds(r.context, D), tone: r.tone, stateLabel: stateLabel(r.tone), how: r.how, more: r.more };
    let spec = null;
    try {
      spec = ROWS[id](D, headOf);
    } catch (err) {
      console.error(`board row ${id} failed`, err);
      spec = { ...headOf, height: 76, y: { domain: [0, 1] }, ticks: [], draw: (p) => p.note("This row failed to draw.") };
    }
    if (spec) specs.push(spec);
  }

  const groups = BOARD_GROUPS.map((g) => ({ id: g.id, title: g.question, link: PAGE_NAME[g.page] ? { text: PAGE_NAME[g.page], href: ctx.href({ page: g.page }) } : null }));
  const more = moreOn();
  const stack = (lastStack = new Stack(root, {
    domain: [D.first, D.last],
    markers: arr(core.markers).filter((m) => D.inWin(m.round)),
    phone,
    endLabels: false, // every row's key is in its head; nothing is printed past the last round
    groups,
    kindsHost: kinds,
    more,
    pinned: ctx.selected,
    incidents: (ms) => incidentsLine(D, ms),
    pinText: (r) => pinText(D, core, ctx, r),
    onPin: (r) => ctx.select(r),
    head: (r) => {
      const row = D.R.get(r);
      return { title: `Round ${r}`, sub: row ? [outcomeWords(D, r), `closed ${fmtRel(row.closed_at)}`].filter(Boolean).join(" · ") : "No data for this round" };
    },
    hint: (r, pinned, via) => {
      const act = via === "key" ? "Enter" : phone ? "Tap" : "Click";
      return pinned ? `${act} lets this round go` : `${act} pins round ${r}`;
    },
  }));
  for (const s of specs) stack.add(s);
  stack.build();

  // more rows, then the table view
  const nMore = specs.filter((s) => s.more).length;
  const tv = tableView(D, specs, ctx, () => moreOn());
  if (nMore) {
    const btn = el("button", { type: "button", class: "bd-morebtn", "aria-expanded": String(more) }, more ? "Show fewer rows" : `Show ${nMore} more rows`);
    btn.addEventListener("click", () => {
      const on = btn.getAttribute("aria-expanded") !== "true";
      setMoreOn(on);
      btn.setAttribute("aria-expanded", String(on));
      btn.textContent = on ? "Show fewer rows" : `Show ${nMore} more rows`;
      stack.setMore(on);
      tv.redraw();
    });
    root.append(el("div", { class: "bd-foot" }, btn));
  }
  root.append(tv.el);

  // the pinned round follows the page's selection
  ctx.onSelect((r) => stack.setPinned(r));

  // ?hover=<round> shows the crosshair and the readouts at load (screenshots)
  const hv = Number(new URLSearchParams(location.search).get("hover"));
  if (hv && hv >= D.first && hv <= D.last) {
    const row = stack.rows.find((x) => !x.el.hidden && x.spec.id === "drift") || stack.rows.find((x) => !x.el.hidden);
    if (row) {
      const box = row.plot.svg.getBoundingClientRect();
      stack.showRound(hv, box.left + row.plot.x(hv), Math.min(window.innerHeight * 0.35, box.top + 40));
    }
  }
}
