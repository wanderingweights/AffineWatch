// bandhelp.js - "Does training on a difficulty band help that band?" in the Training difficulty fold-out on Progress, under
// the block trainbands.js draws. A band is a range of "correct before": the defending model's record on a question before
// the round, in five bands of 20 points ("too early to tell", no earlier record, is in none). For each band a small panel;
// in it each crown is a dot: the share of its training rows in the band, out of all its rows (the heatmap's share, so the
// two read the same), against what it gained on that band's test questions, the file's own questions left out. One answer
// from a fit within crowns.
//
//   render(mount, core, ctx)   a page section's contract: clears mount, idempotent, never throws. Sized from its mount when
//                              it is called (the fold-out draws it when it first opens, and again on every draw of the page);
//                              a mount with no width yet is drawn once it gets one. Without band_gain in core.file_mix it
//                              draws nothing, so the mount takes no room.
//   summary(core, ctx?)        -> null | text   the answer's first clause for the fold-out's closed row ("no sign that
//                              training in a band helps it"), always on the retest, over the rounds the figure reads
//   bandSlope(points)          -> null | { slope, lo, hi, se, n, crowns }   the within-crown fit (pure; below)
//   bandRank(points)           -> null | { rho, lo, hi, crowns }            the same comparison by ranks (pure)
//   shownRounds(core, ctx)     -> { axis, winAll, first, last, ... }   which rounds are read: range.js shownRounds over the
//                              block's rounds (the reader's range on Progress, whose picker every block follows; the board's
//                              window, ctx.win, on a page without one), with winAll for the callers that read it
//   bandModel(core, ctx, view) -> null | the model (pure, for tests)
//
// Data: core.file_mix[] (one row per crowned file): bands.rows { b0..b80, none } (training rows by band), band_gain and
// band_gain_retest { b0..b80, none: { n, gain, se, defender, challenger } } (gain a fraction: the crowned model's pass rate
// minus the defending model's, in its crowning round; at the retest, the new model against the old one on the retest
// round's test), retest_round. The crown's fate and the crowns reverted by hand come from readings.js.
//
// Two views, "Crowning round | Retest" (localStorage aw-bandhelp-view = "crowning" | "retest", default the retest: a crown
// is the entry that scored highest, so its gain in its own round is inflated). The dots are plain (what happened); each
// gain's standard error is in the table view. Points with fewer than MIN_N test questions in the band, crowns reverted by
// hand, and crowns with no other band to compare with are faint and left out of the fit; crowns reverted by hand do not
// set the scale.

import { el, svgEl, fmtInt, fmtNum, fmtPct, mean, sd, spearman, plural, MINUS } from "./util.js";
import { figure, seg, table } from "./ui.js";
import { pal, tip } from "./charts.js";
import { frame, line, text, tableView, follow, at, RING, NEAR } from "./panels.js";
import { shownRounds as rangeRounds } from "./range.js";
import * as readings from "./readings.js"; // fateWords, luck().leftOut: read through the namespace

const d3 = window.d3;

const BANDS = [
  { id: "b0", label: "0–20%" },
  { id: "b20", label: "20–40%" },
  { id: "b40", label: "40–60%" },
  { id: "b60", label: "60–80%" },
  { id: "b80", label: "80–100%" },
];
const VIEWS = {
  crowning: { field: "band_gain", label: "Crowning round" },
  retest: { field: "band_gain_retest", label: "Retest" },
};
const VIEW_KEY = "aw-bandhelp-view";
const DEFAULT_VIEW = "retest";
const MIN_N = 30; // test questions a band needs for its point to count in the fit
const MIN_CROWNS = 5; // crowns the fit needs before it gives an answer
const PER = 0.1; // the slope is given per 10% more training
const FAINT = 0.35; // the opacity of a dot that is not in the fit
const NAME = "Does training on a difficulty band help that band?";
const INFLATED = "A crown is the entry that scored highest, so its gain in its own round is inflated; the retest is the fair view.";
const WAITING = new WeakMap(); // mount -> ResizeObserver waiting for the mount to get a width
let viewHeld = null; // the view picked in this visit when storage is blocked

/* ---------------------------------------------------------------- small helpers */

const isNum = (v) => typeof v === "number" && Number.isFinite(v);
const num = (v) => (isNum(v) ? v : null);
const obj = (v) => (v && typeof v === "object" && !Array.isArray(v) ? v : {});
const arr = (v) => (Array.isArray(v) ? v : []);
const pct = (p) => fmtPct(p, 0);
const LABEL = Object.fromEntries(BANDS.map((b) => [b.id, b.label]));
const isView = (v) => typeof v === "string" && Object.hasOwn(VIEWS, v);

/** a signed number: "+0.3", "−0.4", "0.0" */
function sgn(v, digits = 1) {
  if (!isNum(v)) return "n/a";
  const s = Math.abs(v).toFixed(digits);
  if (Number(s) === 0) return (0).toFixed(digits);
  return (v > 0 ? "+" : MINUS) + s;
}

/** "round 163", "rounds 132 and 163", "rounds 132, 140 and 163" */
function roundsWords(rs) {
  const s = [...rs].sort((a, b) => a - b).map(String);
  if (s.length === 1) return `round ${s[0]}`;
  return `rounds ${s.slice(0, -1).join(", ")} and ${s[s.length - 1]}`;
}

/** the 97.5% point of Student's t with df degrees of freedom (exact for df 1 to 4, the Cornish-Fisher expansion of
 *  Abramowitz and Stegun 26.7.5 beyond: within 3e-4 at df 5, closer above) */
const T975 = [NaN, 12.7062, 4.3027, 3.1824, 2.7764];
function t975(df) {
  if (!(df >= 1)) return NaN;
  if (Number.isInteger(df) && df < T975.length) return T975[df];
  const z = 1.959963985;
  const z3 = z ** 3;
  const z5 = z ** 5;
  const z7 = z ** 7;
  const z9 = z ** 9;
  const g1 = (z3 + z) / 4;
  const g2 = (5 * z5 + 16 * z3 + 3 * z) / 96;
  const g3 = (3 * z7 + 19 * z5 + 17 * z3 - 15 * z) / 384;
  const g4 = (79 * z9 + 776 * z7 + 1482 * z5 - 1920 * z3 - 945 * z) / 92160;
  return z + g1 / df + g2 / df ** 2 + g3 / df ** 3 + g4 / df ** 4;
}

const X_STEPS = [0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1]; // the end of the share scale
const Y_STEPS = [2, 3, 5, 8, 10, 15, 20, 30, 50, 80, 100]; // the ends of the gain scale, in points

/** the next round step at or above v */
function stepUp(v, steps) {
  return steps.find((s) => s >= v) ?? steps[steps.length - 1];
}

/* ---------------------------------------------------------------- the fit */

/** points by crown, those that count: a share and a gain, and MIN_N test questions or more when n is given */
function byCrown(points) {
  const by = new Map();
  for (const p of arr(points)) {
    if (!p || p.crown === null || p.crown === undefined || !isNum(p.share) || !isNum(p.gain)) continue;
    if (isNum(p.n) && p.n < MIN_N) continue;
    if (!by.has(p.crown)) by.set(p.crown, []);
    by.get(p.crown).push(p);
  }
  return [...by.values()];
}

/** each crown's points that count, centred on the crown's own mean share and mean gain: [{ crown, g: [[x, y]] }]; a crown
 *  with fewer than two points, or whose shares do not vary, carries nothing and is dropped */
function within(points) {
  const out = [];
  for (const ps of byCrown(points)) {
    if (ps.length < 2) continue;
    const mx = ps.reduce((s, p) => s + p.share, 0) / ps.length;
    const my = ps.reduce((s, p) => s + p.gain, 0) / ps.length;
    const g = ps.map((p) => [p.share - mx, p.gain - my]);
    if (g.reduce((s, [x]) => s + x * x, 0) > 0) out.push({ crown: ps[0].crown, g });
  }
  return out;
}

/**
 * The pooled within-crown slope. points [{ crown, share, gain, n? }]: share a fraction of the file's training, gain in
 * points. From each crown's points its own mean share and mean gain are taken away (over the points that count, so a
 * crown with a band left out is still compared with itself only), and one least-squares slope through the origin is
 * fitted over every crown's points; a crown with fewer than two points, or whose shares do not vary, carries nothing and
 * is not counted. The standard error is clustered by crown (CR1: the crowns' summed scores, times G / (G − 1)); the range
 * is 95%, with Student's t on G − 1 degrees of freedom. slope, lo, hi and se in points per 10% more training; n the
 * points, crowns the crowns. Null with fewer than two crowns.
 */
export function bandSlope(points) {
  const groups = within(points).map((w) => w.g);
  const G = groups.length;
  if (G < 2) return null;
  let sxx = 0;
  let sxy = 0;
  let n = 0;
  for (const g of groups) {
    for (const [x, y] of g) {
      sxx += x * x;
      sxy += x * y;
      n += 1;
    }
  }
  const b = sxy / sxx;
  let meat = 0;
  for (const g of groups) {
    const s = g.reduce((t, [x, y]) => t + x * (y - b * x), 0);
    meat += s * s;
  }
  const se = Math.sqrt((G / (G - 1)) * meat) / sxx;
  const t = t975(G - 1);
  return { slope: b * PER, lo: (b - t * se) * PER, hi: (b + t * se) * PER, se: se * PER, n, crowns: G };
}

/** The same comparison by ranks: within each crown with four points or more that count, the rank correlation of its
 *  shares and its gains (ties share the mean rank); the mean over those crowns, with a 95% range from their spread (each
 *  crown one observation, Student's t on k − 1). Null with fewer than two such crowns. */
export function bandRank(points) {
  const rs = [];
  for (const ps of byCrown(points)) {
    const r = spearman(ps.map((p) => p.share), ps.map((p) => p.gain));
    if (isNum(r)) rs.push(r);
  }
  if (rs.length < 2) return null;
  const m = mean(rs);
  const h = (t975(rs.length - 1) * sd(rs)) / Math.sqrt(rs.length);
  return { rho: m, lo: m - h, hi: m + h, crowns: rs.length };
}

/** The answer in words: the first clause and the whole line. crowns: those with a point in the fit, for "too few" */
function answerOf(fit, crowns, view) {
  if (!fit || fit.crowns < MIN_CROWNS) {
    const k = fit ? fit.crowns : crowns;
    const line = k > 0 ? `Too few crowns to tell yet: ${plural(k, "crown")} in these rounds` : `Too few crowns to tell yet: no crown in these rounds has a gain by band ${view === "retest" ? "at its retest" : "in its round"}`;
    return { kind: "few", first: "Too few crowns to tell yet", line };
  }
  const nums = `${sgn(fit.slope)} points per 10% more training (range ${sgn(fit.lo)} to ${sgn(fit.hi)})`;
  if (fit.lo <= 0 && fit.hi >= 0) return { kind: "none", first: "No sign that training in a band helps it", line: `No sign that training in a band helps it: ${nums}` };
  const more = fit.lo > 0;
  const first = `Training more in a band goes with ${more ? "more" : "less"} gain there`;
  return { kind: more ? "more" : "less", first, line: `${first}: ${nums}` };
}

/* ---------------------------------------------------------------- the model */

/** The rounds the figure reads: range.js shownRounds over the block's rounds (the reader's range on a page with the picker,
 *  else the board's window, ctx.win: the last 30 rounds or all); summary() without a ctx reads the default window. */
export function shownRounds(core, ctx) {
  const axis = [...new Set([...arr(core?.rounds).map((r) => r && r.round), ...arr(core?.file_mix).map((r) => r && r.round)].filter(isNum))].sort((a, b) => a - b);
  const R = rangeRounds(core, ctx, axis);
  return { ...R, winAll: R.all };
}

const gainOf = (x) => {
  const g = obj(x);
  return isNum(g.n) && isNum(g.gain) ? { n: g.n, gain: g.gain, se: num(g.se), defender: num(g.defender), challenger: num(g.challenger) } : null;
};
const hasGain = (g) => BANDS.some((b) => gainOf(obj(g)[b.id]));

function attempt(fn, fallback) {
  try {
    return fn();
  } catch {
    return fallback;
  }
}

export function bandModel(core, ctx, view = DEFAULT_VIEW) {
  if (!core || typeof core !== "object" || !isView(view)) return null;
  const files = arr(core.file_mix).filter((r) => r && isNum(r.round) && r.bands && typeof r.bands.rows === "object" && r.bands.rows);
  if (!files.some((r) => hasGain(r.band_gain) || hasGain(r.band_gain_retest))) return null;
  const W = shownRounds(core, ctx);
  const left = new Set(arr(attempt(() => readings.luck(core).leftOut, [])).filter(isNum)); // crowns reverted by hand
  const rowOf = new Map(arr(core.rounds).filter((r) => r && isNum(r.round)).map((r) => [r.round, r]));
  const field = VIEWS[view].field;
  const crowns = files
    .filter((r) => r.round >= W.first && r.round <= W.last)
    .map((r) => {
      const rows = Object.fromEntries(BANDS.map((b) => [b.id, Math.max(0, num(r.bands.rows[b.id]) ?? 0)]));
      const g = obj(r[field]);
      const row = rowOf.get(r.round);
      const hist = BANDS.reduce((s, b) => s + rows[b.id], 0); // the rows with a record
      return {
        round: r.round,
        uid: num(r.uid),
        retest: num(r.retest_round),
        rows,
        hist,
        total: num(r.bands.n_rows) ?? hist + Math.max(0, num(r.bands.rows.none) ?? 0), // every row, as the heatmap counts them
        left: left.has(r.round),
        fate: row ? attempt(() => readings.fateWords(row), "") : "",
        gains: Object.fromEntries(BANDS.map((b) => [b.id, gainOf(g[b.id])])),
      };
    })
    .sort((a, b) => a.round - b.round);
  const points = [];
  for (const c of crowns) {
    if (!(c.total > 0)) continue;
    for (const b of BANDS) {
      const g = c.gains[b.id];
      if (!g) continue;
      const few = g.n < MIN_N;
      points.push({ crown: c.round, uid: c.uid, band: b.id, share: c.rows[b.id] / c.total, k: c.rows[b.id], of: c.total, gain: g.gain * 100, se: g.se === null ? null : g.se * 100, n: g.n, left: c.left, few, c });
    }
  }
  const counted = points.filter((p) => !p.left);
  const fit = bandSlope(counted);
  const rank = bandRank(counted);
  const inFit = within(counted).map((w) => w.crown);
  // why a point is not in the fit: its crown reverted by hand, too few questions, or no other band of its crown to compare
  // with (a crown whose rows were all too early to tell has the same share, none, in every band)
  const fitSet = new Set(inFit);
  for (const p of points) {
    p.why = p.left ? "left" : p.few ? "few" : fitSet.has(p.crown) ? null : p.c.hist > 0 ? "alone" : "early";
    p.faint = p.why !== null;
  }
  const withPoints = new Set(points.map((p) => p.crown));
  // the scales, the same in every panel: the share from 0, the gain symmetric about 0; crowns left out do not set them
  const scaled = counted.length ? counted : points;
  const xMax = stepUp(Math.max(0.1, ...points.map((p) => p.share)) * 1.05, X_STEPS);
  const yMax = stepUp(Math.max(1, ...scaled.map((p) => Math.abs(p.gain))) * 1.08, Y_STEPS);
  for (const p of points) p.off = Math.abs(p.gain) > yMax;
  return {
    view,
    W,
    crowns,
    points,
    fit,
    rank,
    answer: answerOf(fit, new Set(counted.filter((p) => !p.few).map((p) => p.crown)).size, view),
    fitRounds: inFit.length ? [Math.min(...inFit), Math.max(...inFit)] : null,
    xMax,
    yMax,
    noShare: crowns.filter((c) => !(c.total > 0)).map((c) => c.round),
    noData: crowns.filter((c) => c.total > 0 && !withPoints.has(c.round)).map((c) => c.round),
    leftShown: [...new Set(points.filter((p) => p.left).map((p) => p.crown))],
  };
}

/** the fold-out's closed row: the answer's first clause, on the retest */
export function summary(core, ctx) {
  const m = attempt(() => bandModel(core, ctx, "retest"), null);
  if (!m) return null;
  const s = m.answer.first;
  return s.charAt(0).toLowerCase() + s.slice(1);
}

/* ---------------------------------------------------------------- the view switch */

function readView() {
  try {
    const v = localStorage.getItem(VIEW_KEY);
    if (isView(v)) return v;
  } catch {
    /* storage blocked: the visit's choice */
  }
  return viewHeld || DEFAULT_VIEW;
}

function writeView(v) {
  viewHeld = v;
  try {
    localStorage.setItem(VIEW_KEY, v);
  } catch {
    /* storage blocked: the choice holds for this visit */
  }
}

/* ---------------------------------------------------------------- words */

function contextOf(m) {
  const k = m.fit ? m.fit.crowns : 0;
  const what = m.view === "retest" ? "what the new model gained there over the old one at the retest" : "what it gained there in the round it was crowned";
  const span = m.fitRounds ? (m.fitRounds[0] === m.fitRounds[1] ? `, round ${m.fitRounds[0]}` : `, rounds ${m.fitRounds[0]} to ${m.fitRounds[1]}`) : "";
  const left = m.leftShown.length ? `, leaving out ${roundsWords(m.leftShown)}, reverted by hand` : "";
  return `Each dot is a crown: its share of training in the band, against ${what}; ${plural(k, "crown")} in the fit${span}${left}.`;
}

/** what is not drawn, and why: a crown with no rows that have a record, one with no gain by band in this view */
function missingWords(m) {
  const out = [];
  if (m.noShare.length) out.push(`${roundsWords(m.noShare)}, with no training rows`);
  if (m.noData.length) out.push(`${roundsWords(m.noData)}, with no gain by band ${m.view === "retest" ? "at the retest" : "in its round"}`);
  return out.length ? `Not shown: ${out.join("; ")}.` : "";
}

function howNodes(m) {
  const r = m.rank;
  const rankWords = r
    ? `By ranks instead: within each crown with four bands or more in the fit, the rank correlation between its shares and its gains (1 would mean the band it trained on most always gained most), averaged over ${plural(r.crowns, "crown")}, is ${sgn(r.rho, 2)} (range ${sgn(r.lo, 2)} to ${sgn(r.hi, 2)}).`
    : "By ranks instead: too few crowns have four bands or more in the fit for a rank correlation.";
  return [
    el("p", {}, "“Correct before” is the defending model’s record on a question before the round: the share of its earlier answers to the question that were right. Its five bands are 0–20%, 20–40%, 40–60%, 60–80% and 80–100%; a question it had no earlier record of (too early to tell) is in none of them. The record comes from earlier rounds only, so this round’s answers cannot tilt a question’s band."),
    el("p", {}, "A dot’s share is the part of the crowned file’s training rows in the band, out of all its rows (a row trained twice counts twice): the share the heatmap above shows. Rows too early to tell are in no band, so a file that has some has five shares that add up to less than 100%. Its gain is the crowned model’s pass rate minus the defending model’s on the test questions in the band, in points. The questions the file trained on are left out, so the gain is what carried over to other questions of the band, not what was learnt by heart."),
    el("p", {}, "Crowning round: the gain in the round the file was crowned. A crown is the entry that scored highest that round, so luck that favoured it is part of its gain there, and that gain is inflated. Retest: the new model against the old one on the retest round’s test, which played no part in choosing it, so it is the fair view; a crown whose retest has no answers by band has no dot there."),
    el("p", {}, `The answer compares each crown’s bands only with its own other bands: each crown’s average share and average gain are taken off its points, and one least-squares slope is fitted through every crown’s points, so a crown that gained more everywhere cannot make the slope. Its standard error is worked out crown by crown (a crown’s five bands are not independent) and its range is 95%. A dot with fewer than ${MIN_N} test questions in its band is faint and left out, as are the crowns reverted by hand and a crown with no other band to compare with (one whose rows were all too early to tell has the same share, none, in every band).`),
    el("p", {}, rankWords),
    el("p", {}, "Only crowned files are public, so only crowns are shown."),
  ];
}

/* ---------------------------------------------------------------- the key */

function keyMark(draw) {
  const s = svgEl("svg", { width: 16, height: 14, viewBox: "0 0 16 14", "aria-hidden": "true" });
  draw(s);
  return s;
}

// why a dot is faint: in the key, in the hover and in the table view
const KEY_WHY = { few: `fewer than ${MIN_N} questions`, left: "a crown reverted by hand", early: "a file trained only on questions too early to tell", alone: "no other band of its crown to compare with" };
const TIP_WHY = { few: `Fewer than ${MIN_N} questions`, left: "Its crown was reverted by hand", early: "All its training rows were too early to tell", alone: "No other band of its crown to compare with" };
const ROW_WHY = { few: `fewer than ${MIN_N} questions`, left: "reverted by hand", early: "all rows too early to tell", alone: "no other band to compare with" };

/** the key above the chart (figure()'s legend row): the marks as drawn, in the order they are drawn over each other */
function keyNode(m, P) {
  const box = document.createDocumentFragment();
  const add = (mark, words) => box.append(el("span", { class: "ui-key" }, mark, words));
  add(keyMark((s) => s.append(svgEl("circle", { cx: 8, cy: 7, r: 4.5, fill: P.accent }))), `a crown, with ${MIN_N} or more test questions in the band`);
  const whys = ["few", "left", "early", "alone"].filter((w) => m.points.some((p) => p.why === w)).map((w) => KEY_WHY[w]);
  if (whys.length) add(keyMark((s) => s.append(svgEl("circle", { cx: 8, cy: 7, r: 4, fill: P.accent, "fill-opacity": FAINT }))), `${whys.length > 1 ? `${whys.slice(0, -1).join(", ")} or ${whys[whys.length - 1]}` : whys[0]}: not in the fit`);
  if (m.points.some((p) => p.off)) add(keyMark((s) => s.append(svgEl("path", { d: d3.symbol().type(d3.symbolTriangle).size(48)(), transform: "translate(8 8)", fill: P.accent, "fill-opacity": m.points.some((p) => p.off && !p.faint) ? null : FAINT }))), "beyond the scale (its gain is in the hover)");
  return box;
}

/* ---------------------------------------------------------------- the panels */

function triangle(x, y, up, fill, P) {
  return svgEl("path", { d: d3.symbol().type(d3.symbolTriangle).size(48)(), transform: `translate(${x} ${y}) rotate(${up ? 0 : 180})`, fill, stroke: P.surface, "stroke-width": RING, "paint-order": "stroke" });
}

function tipOf(p, m) {
  const c = p.c;
  const gainLabel = m.view === "retest" ? (c.retest !== null ? `Gain at the retest, round ${c.retest}` : "Gain at the retest") : `Gain in round ${c.round}`;
  const rows = [
    { label: `Its training at ${LABEL[p.band]}`, text: `${pct(p.share)} (${fmtInt(p.k)} of ${fmtInt(p.of)} rows)` },
    { label: gainLabel, text: `${sgn(p.gain)} points` },
    { label: "Test questions in the band", text: fmtInt(p.n) },
  ];
  const detail = p.why ? `${TIP_WHY[p.why]}: not in the fit.` : null;
  return { title: `Round ${c.round} · uid ${c.uid ?? "n/a"}`, sub: c.fate || null, groups: [{ rows }], detail };
}

function drawPanels(host, m, ctx, P) {
  const W = Math.max(280, Math.floor(host.getBoundingClientRect().width) || 600);
  const cols = W >= 840 ? 5 : W >= 520 ? 3 : 2;
  const L = 30; // the scale's labels, at the left of each row
  const gap = 18;
  const R = 4;
  const pw = Math.floor((W - L - R - gap * (cols - 1)) / cols);
  const titleH = 20;
  const ph = W < 560 ? 112 : 132;
  const tickH = 22;
  const rowGap = 14;
  const nRows = Math.ceil(BANDS.length / cols);
  const H = nRows * (titleH + ph + tickH) + (nRows - 1) * rowGap;
  const { svg, g } = frame(host, W, H, `${NAME} One panel per band of correct before; each dot a crown: its share of training in the band against its gain there, in points. ${m.answer.line}.`);

  const { xMax, yMax: C } = m;
  const inset = 6;
  const sx = d3.scaleLinear([0, xMax], [inset, pw - inset]);
  const sy = d3.scaleLinear([-C, C], [ph, 0]);

  const panels = BANDS.map((b, i) => {
    const col = i % cols;
    const row = Math.floor(i / cols);
    const x0 = L + col * (pw + gap);
    const top = row * (titleH + ph + tickH + rowGap);
    return { band: b, x0, y0: top + titleH, top, col };
  });
  const items = [];
  for (const pn of panels) {
    const { x0, y0, top } = pn;
    text(g.labels, x0, top + 13, `${pn.band.label} correct before`, { cls: "t2" });
    // the gain scale: its two ends and zero; zero is the axis
    for (const v of [C, 0, -C]) {
      line(g.grid, x0, y0 + sy(v), x0 + pw, y0 + sy(v), v === 0 ? P.axis : P.grid);
      if (pn.col === 0) text(g.labels, x0 - 6, y0 + sy(v) + 4, v === 0 ? "0" : sgn(v, 0), { anchor: "end" });
    }
    // the share scale: 0, the middle, the end
    [0, xMax / 2, xMax].forEach((v, k) => {
      line(g.grid, x0 + sx(v), y0 + ph, x0 + sx(v), y0 + ph + 4, P.axis);
      text(g.labels, x0 + sx(v), y0 + ph + 17, pct(v), { anchor: k === 0 ? "start" : k === 2 ? "end" : "middle" });
    });
    const pts = m.points.filter((p) => p.band === pn.band.id).sort((a, b) => Number(b.faint) - Number(a.faint)); // the faint ones first, under
    for (const p of pts) {
      const px = x0 + sx(p.share);
      const off = p.off;
      const py = off ? y0 + (p.gain > 0 ? 5 : ph - 5) : y0 + sy(p.gain);
      const fill = P.accent;
      const opacity = p.faint ? FAINT : null;
      const attrs = { "data-crown": String(p.crown), "data-band": p.band, "data-faint": p.faint ? "1" : null, "data-off": off ? "1" : null };
      if (off) {
        const t = triangle(px, py, p.gain > 0, fill, P);
        if (opacity !== null) t.setAttribute("fill-opacity", opacity);
        for (const [k, v] of Object.entries(attrs)) if (v !== null) t.setAttribute(k, v);
        g.marks.append(t);
      } else {
        const r = p.faint ? 3.5 : 4;
        g.marks.append(svgEl("circle", { cx: px, cy: py, r: r + RING, fill: P.surface }));
        g.marks.append(svgEl("circle", { cx: px, cy: py, r, fill, "fill-opacity": opacity, class: "bh-dot", ...attrs }));
      }
      items.push({ p, px, py });
    }
  }

  // hover: the dot nearest the pointer, and the same crown's dots in the other bands; a click opens the round
  const rings = [];
  const ring = (r, stroke, w) => {
    const c = svgEl("circle", { r, fill: "none", stroke, "stroke-width": w, visibility: "hidden", "pointer-events": "none" });
    g.hover.append(c);
    return c;
  };
  const main = ring(8, P.ink, 1.5);
  const pad = svgEl("rect", { x: 0, y: 0, width: W, height: H, fill: "transparent", style: { touchAction: "pan-y" } });
  g.hit.append(pad);
  if (!items.length) return svg;
  const del = d3.Delaunay.from(items, (d) => d.px, (d) => d.py);
  const find = (e) => {
    const [mx, my] = at(svg, W, e);
    const it = items[del.find(mx, my)];
    return it && Math.hypot(it.px - mx, it.py - my) <= NEAR ? it : null;
  };
  const leave = () => {
    main.setAttribute("visibility", "hidden");
    for (const r of rings) r.setAttribute("visibility", "hidden");
    pad.style.cursor = "default";
    tip.hide();
  };
  pad.addEventListener("pointermove", (e) => {
    const it = find(e);
    if (!it) return leave();
    main.setAttribute("cx", it.px);
    main.setAttribute("cy", it.py);
    main.setAttribute("visibility", "visible");
    const same = items.filter((o) => o !== it && o.p.crown === it.p.crown);
    while (rings.length < same.length) rings.push(ring(7, P.ink2, 1));
    rings.forEach((r, k) => {
      const o = same[k];
      if (!o) return r.setAttribute("visibility", "hidden");
      r.setAttribute("cx", o.px);
      r.setAttribute("cy", o.py);
      r.setAttribute("visibility", "visible");
    });
    pad.style.cursor = ctx && ctx.go ? "pointer" : "default";
    tip.show(tipOf(it.p, m), e.clientX, e.clientY);
  });
  pad.addEventListener("pointerleave", leave);
  const open = (e) => {
    const it = find(e);
    if (it && ctx && ctx.go) follow(ctx, { round: it.p.crown }, e);
  };
  pad.addEventListener("click", open);
  pad.addEventListener("auxclick", (e) => e.button === 1 && open(e));
  return svg;
}

/* ---------------------------------------------------------------- the table view */

function pointsTable(m, ctx) {
  const retest = m.view === "retest";
  const groups = BANDS.map((b) => ({ label: `${b.label} correct before`, rows: m.points.filter((p) => p.band === b.id).sort((x, y) => y.crown - x.crown) })).filter((gr) => gr.rows.length);
  return table({
    columns: [
      { key: "crown", label: "Round", num: true, sortable: false, format: (v) => String(v) },
      { key: "uid", label: "uid", num: true, sortable: false, format: (v) => (v === null ? "n/a" : String(v)) },
      { key: "share", label: "Its training in the band", num: true, sortable: false, format: (v, p) => `${pct(v)} (${fmtInt(p.k)} of ${fmtInt(p.of)} rows)` },
      { key: "gain", label: retest ? "Gain at the retest, points" : "Gain in its round, points", num: true, sortable: false, format: (v) => sgn(v) },
      { key: "se", label: "Standard error, points", num: true, sortable: false, format: (v) => (v === null ? "n/a" : fmtNum(v, 1)) },
      { key: "n", label: "Test questions", num: true, sortable: false, format: (v) => fmtInt(v) },
      { key: "why", label: "In the fit", get: (p) => (p.why ? `no: ${ROW_WHY[p.why]}` : "yes") },
    ],
    groups,
    href: (p) => (ctx && ctx.href ? ctx.href({ round: p.crown }) : null),
    caption: `Each crown in each band of correct before: its share of training there, and its gain ${retest ? "at the retest" : "in its crowning round"} on the band’s test questions with its standard error`,
  });
}

/* ---------------------------------------------------------------- the figure */

function draw(mount, core, ctx, m) {
  const P = pal();
  const view = m.view;
  const fig = figure({ name: NAME, reading: m.answer.line, context: contextOf(m), legend: keyNode(m, P), how: howNodes(m), width: "full" });
  fig.el.classList.add("bh");
  Object.assign(fig.el.dataset, { view, answer: m.answer.kind });
  if (m.fit) Object.assign(fig.el.dataset, { slope: String(m.fit.slope), lo: String(m.fit.lo), hi: String(m.fit.hi), se: String(m.fit.se), n: String(m.fit.n), crowns: String(m.fit.crowns) });
  if (m.rank) Object.assign(fig.el.dataset, { rho: String(m.rank.rho), rhoLo: String(m.rank.lo), rhoHi: String(m.rank.hi), rhoCrowns: String(m.rank.crowns) });
  mount.append(fig.el);

  const ctl = el("div", { class: "bh-ctl" }); // the rounds are the page's (range.js): no window switch of the block's own
  ctl.append(seg(Object.entries(VIEWS).map(([value, v]) => ({ value, label: v.label })), view, (v) => {
    writeView(v);
    render(mount, core, ctx);
  }, { label: "Which gain" }));
  const plot = el("div", { class: "bh-plot" });
  const missing = missingWords(m);
  const parts = [
    ctl,
    view === "crowning" ? el("p", { class: "bh-quiet" }, INFLATED) : null,
    el("p", { class: "bh-axis" }, `Gain on the band’s test questions ${view === "retest" ? "at the retest" : "in its crowning round"}, in points (the file’s own questions left out)`),
    plot,
    el("p", { class: "bh-axis bh-x" }, "Share of all the file’s training rows that are in the band"),
    el("p", { class: "bh-note" }, `No line is drawn: the slope compares each crown’s bands with its own other bands, so it has no one starting point in a panel.${missing ? ` ${missing}` : ""}`),
    tableView(() => pointsTable(m, ctx)),
  ];
  fig.plot.append(...parts.filter(Boolean));
  drawPanels(plot, m, ctx, P);
}

export function render(mount, core, ctx) {
  if (!mount) return;
  const waiting = WAITING.get(mount);
  if (waiting) {
    waiting.disconnect();
    WAITING.delete(mount);
  }
  mount.replaceChildren();
  let m = null;
  try {
    m = bandModel(core, ctx, readView());
  } catch (err) {
    console.error("training and gain by band: the data could not be read", err);
    return;
  }
  if (!m) return; // no gain by band in this build: the section takes no room
  const go = () => {
    try {
      mount.replaceChildren();
      draw(mount, core, ctx, m);
    } catch (err) {
      console.error("training and gain by band failed to draw", err);
      mount.replaceChildren();
    }
  };
  // a placeholder first, so the section is in the page (an empty one takes no room: styles.css .sec) and the mount has the
  // width it will draw at; a mount that still has none (a closed fold-out) is drawn once it gets one
  mount.append(el("div", { class: "bh-wait" }));
  if (mount.getBoundingClientRect().width > 0 || typeof ResizeObserver !== "function") return go();
  const ro = new ResizeObserver(() => {
    if (!(mount.getBoundingClientRect().width > 0)) return;
    ro.disconnect();
    WAITING.delete(mount);
    go();
  });
  WAITING.set(mount, ro);
  ro.observe(mount);
}
