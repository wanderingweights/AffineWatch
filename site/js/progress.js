// progress.js - the Progress page: is the model improving, or are crowns luck?
// Contract: render(mount, core, ctx), idempotent, clears mount itself, never throws on missing data.
//
// Always open at the top: the lead (readings.pageLead); two square charts side by side, each crown's signal when crowned
// against its signal on retest, and the retests passed so far against what luck alone passes. Everything else is behind
// fold-outs (foldset.js, the round page's control), closed by default, each with its block's key reading on its closed line
// and drawn only when opened (PROGRESS_FOLDS, in this order): where the gain came from (gainrounds.js); does training stick
// (trainedtime.js); first-time passes (firstpass.js); outside benchmarks; the entries of the current crown-bar era against
// the bar (histogram with the curve luck alone gives; earlier eras behind a disclosure) beside what luck alone means; strong
// and weak topics; what crowned files train on (filemix.js); training difficulty (trainbands.js); why the model fails; blind
// spots; every crown as a table. The reader's choice per fold is kept as "aw-fold-progress-<id>" (the files fold-out keeps
// "aw-fold-filemix"); #<id>, and #round=N for the gain, open their fold. The three blocks drawn from data/gain_rounds.json get
// their closed lines once gainrounds.js's one fetch of it is in. Every chart draws its yardstick.
// Numbers: readings.luck(core) for the counts and shares; the rest from core.rounds (crown, crown_retest, crown_status,
// retest, z_values, n_scored) and core.z_eras. The crowns leave out titles.outlierRounds, as readings' retest counts do; the
// entries of an era leave out the rounds luck(core).leftOut names, as the era counts do, so a bar and its reading agree.
//
// Outside benchmarks, one by one (core.benchmarks.series; none without it): a small panel per
// public benchmark, the six of the published average first, every panel on one round axis with its own scale; its reading is
// the finding from the average (core.benchmarks.models), "no measurable change" when the first and the latest merged model of these rounds are
// within twice their combined standard error.
// From the judging job (each only when its data is there; core.judge may be missing in part or whole):
//   Strong and weak topics   core.judge.topics.rounds: the model's pass rate by topic, last 10 rounds against the first 10,
//                            on the same questions (head_core) where a round has them, else its whole test (head)
//   Why the model fails questions still in use
//                            core.judge.failures: the causes of the questions the model keeps failing that are in use. With
//                            failures.jev (a text classifier read every one of them, corrected on the judges' sample), its
//                            adjusted shares are the bars and its agreement with the judges' sample one line under them; the
//                            sampled estimate (failures.in_use) is then a table of the table view. Without jev, the in-use
//                            estimate; without that, the judged sample's questions in use (readings.questionState), as
//                            observed. A switch shows the whole population, removed questions included (the estimate at the
//                            top of failures; the classifier read questions in use only). The classifier's flags on the
//                            wording are never a cause: one line under the chart.
//   Blind spots              readings.keyChecks(core).blind: questions with a right key that the model confidently gets wrong

import { el, svgEl, fmtInt, fmtNum, fmtPct, normCdf, normPdf, median, mean, sd, list, plural, wilson, MINUS } from "./util.js";
import { pal, tip } from "./charts.js";
import { lead, block, figure, pair, table, note, goLink, mono, seg } from "./ui.js";
import { luck, pageLead, fateWords, keyChecks, questionState } from "./readings.js";
import { outlierRounds } from "./titles.js";
import { RING, RANGE_OPACITY, widthOf, frame, line, text, textW, dotMark, edgeMark, whisker, cellFill, legendOf, follow, at, tableView, hoverDots, drawPanel } from "./panels.js";
import { fileMixSummary, fileMixBody } from "./filemix.js";
import { foldSet } from "./foldset.js";
import { shownRounds, rangeControl, corrBeyondChance, MIN_CORR, noneIn } from "./range.js";
// the blocks with modules of their own, read through their namespaces: render, and summary(core[, file]) where they give one
import * as gainMod from "./gainrounds.js";
import * as firstMod from "./firstpass.js";
import * as bandsMod from "./trainbands.js";
import * as trainedMod from "./trainedtime.js";
import * as bandHelpMod from "./bandhelp.js";
import * as trainHardMod from "./trainhard.js";
import * as habitsMod from "./habits.js";

const d3 = window.d3;

const SQUARE = 520; // the two square charts, px
const HIST = 560; // the histogram, px
const BIN = 0.5; // histogram bin width, in signal
const SPAN = 6; // the histogram runs from -6 to +6, its edges anchored on the crown bar
const LUCK_RANGE = [0.05, 0.95]; // where luck alone lands 9 times in 10

/* ---------------------------------------------------------------- words and numbers */

const isNum = (v) => typeof v === "number" && Number.isFinite(v);

/** a signed number: 0.96 -> "+0.96", -1.2 -> "−1.2", -0.01 at one decimal -> "0.0" */
function signed(v, d) {
  if (!isNum(v)) return "n/a";
  const t = Math.abs(v).toFixed(d);
  return `${Number(t) === 0 ? "" : v > 0 ? "+" : MINUS}${t}`;
}
const pts = (f) => signed(f * 100, 1); // a gain in points
const sig = (z) => signed(z, 2); // a signal
const one = (x) => fmtNum(x, 1); // an expected count
const share = (p) => fmtPct(p, p < 0.1 ? 1 : 0); // 6.7%, 31%
const barText = (b) => String(Math.round(b * 100) / 100).replace("-", MINUS);
const tick = (v) => (v < 0 ? MINUS : "") + Math.abs(v);
const edge = (v) => fmtNum(Math.abs(v) < 1e-9 ? 0 : v, 1); // a bin edge: "1.5", "−2.0"
const cap1 = (s) => s.charAt(0).toUpperCase() + s.slice(1);

/** how often in ten rounds: 0.34 -> "about 3 rounds of 10" */
function inTen(p) {
  const n = Math.round(p * 10);
  if (n <= 0) return "fewer than 1 round in 10";
  if (n >= 10) return "almost every round";
  return n === 1 ? "about 1 round in 10" : `about ${n} rounds of 10`;
}

/** Pearson correlation; null with fewer than 3 pairs or no spread */
function pearson(xs, ys) {
  const n = xs.length;
  if (n < 3) return null;
  const mx = xs.reduce((s, x) => s + x, 0) / n;
  const my = ys.reduce((s, y) => s + y, 0) / n;
  let sxy = 0;
  let sxx = 0;
  let syy = 0;
  for (let i = 0; i < n; i++) {
    sxy += (xs[i] - mx) * (ys[i] - my);
    sxx += (xs[i] - mx) ** 2;
    syy += (ys[i] - my) ** 2;
  }
  return sxx > 0 && syy > 0 ? sxy / Math.sqrt(sxx * syy) : null;
}

/** where a binomial count of n tries at chance p lands with probability `range` (5th and 95th percentiles) */
function binomRange(n, p, [lo, hi] = LUCK_RANGE) {
  if (!(n > 0) || !(p > 0) || !(p < 1)) return [0, n > 0 && p >= 1 ? n : 0];
  let pk = (1 - p) ** n;
  let cdf = pk;
  let a = cdf >= lo ? 0 : null;
  let b = cdf >= hi ? 0 : null;
  for (let k = 1; k <= n && b === null; k++) {
    pk *= ((n - k + 1) / k) * (p / (1 - p));
    cdf += pk;
    if (a === null && cdf >= lo) a = k;
    if (b === null && cdf >= hi) b = k;
  }
  return [a ?? 0, b ?? n];
}

/* ---------------------------------------------------------------- the data of the page */

function safeOutliers(core) {
  try {
    return outlierRounds(core);
  } catch {
    return new Set();
  }
}

/** one crown: its two signals and gains, what became of its retest, and the round that ran the retest */
function crownOf(r, outs, retestIn) {
  const st = ["paid", "unpaid", "no_decision"].includes(r.crown_status) ? r.crown_status : "pending";
  const rt = r.crown_retest && isNum(r.crown_retest.z) ? r.crown_retest : null;
  return {
    round: r.round,
    uid: isNum(r.winner_uid) ? r.winner_uid : null,
    row: r,
    gain: isNum(r.crown.delta) ? r.crown.delta : null,
    z: r.crown.z,
    rgain: rt && isNum(rt.delta) ? rt.delta : null,
    rz: rt ? rt.z : null,
    kind: st === "paid" ? "passed" : st === "unpaid" ? "failed" : st === "no_decision" ? "none" : "pending",
    outlier: outs.has(r.round),
    decided: (st === "paid" || st === "unpaid") && !outs.has(r.round),
    retestRound: retestIn.get(r.round) ?? null,
  };
}

/** the words of the rounds a part reads: "rounds 157 to 186" (the reader's range), else "this window" */
const spanWords = (D) => (D.range && D.range.text ? D.range.text : "this window");

/** The page's data cut to the reader's range (range.js shownRounds: R): the rounds and the crowns crowned in it, the crown-bar
 *  eras that overlap it, and the retest counts over those crowns, as readings.luck counts them over every round (a decided
 *  crown: passed or failed its retest, not left out as reverted by hand). */
function inRange(D, L, R) {
  const rounds = D.rounds.filter((r) => R.has(r.round));
  const crowns = D.crowns.filter((c) => R.has(c.round));
  const cut = { ...D, rounds, crowns, first: R.first, last: R.last, range: R };
  // the crown-bar eras the range meets, each cut to it, its entries counted over the range's rounds as the pipeline counts
  // an era's (every scored signal of its rounds but those left out, above the bar when greater); whole: the era uncut
  cut.eras = D.eras
    .filter((e) => R.first !== null && e.first_round <= R.last && (isNum(e.last_round) ? e.last_round : Infinity) >= R.first)
    .map((e) => {
      const c = { ...e, first_round: Math.max(e.first_round, R.first), last_round: Math.min(isNum(e.last_round) ? e.last_round : R.build.last ?? R.last, R.last), whole: e };
      const zs = eraSignals(cut, c);
      return { ...c, entries: zs.length, share_above_bar: zs.length ? zs.filter((z) => z > e.bar).length / zs.length : null };
    });
  const era = cut.eras.length ? cut.eras[cut.eras.length - 1] : null;
  const luckShare = era ? (isNum(era.luck_share) ? era.luck_share : 1 - normCdf(era.bar)) : null;
  const n = era ? era.entries : null;
  const decided = crowns.filter((c) => c.decided);
  const passed = decided.filter((c) => c.kind === "passed").length;
  const gaps = rounds.map((r) => num(r.same_model_gap?.delta)).filter(isNum);
  return {
    D: cut,
    L: {
      ...L,
      decided: decided.length,
      passed,
      expectedPassed: decided.length * L.retestLuck,
      // the crown bar of the range's latest era, and its entries in the range
      bar: era ? era.bar : null,
      eraFirstRound: era ? era.first_round : null,
      luckShare,
      entriesInEra: n,
      entriesAboveBar: n !== null && era.share_above_bar !== null ? Math.round(era.share_above_bar * n) : n === 0 ? 0 : null,
      expectedAboveBar: n !== null && luckShare !== null ? n * luckShare : null,
      // the average gains of the crowns of the range with a retest result; how much two runs of the same model differ in its
      // rounds, when it has enough of them to tell
      meanCrownGain: mean(decided.map((c) => num(c.row.crown?.delta))),
      meanRetestGain: mean(decided.map((c) => num(c.row.crown_retest?.delta))),
      noiseSd: gaps.length >= MIN_GAP_ROUNDS ? sd(gaps) : null,
      gapRounds: gaps.length,
    },
  };
}

const MIN_GAP_ROUNDS = 5; // rounds with a same-model gap a range needs before it says how much two runs differ

function prep(core, L) {
  const rounds = (Array.isArray(core?.rounds) ? core.rounds : []).filter((r) => r && isNum(r.round)).sort((a, b) => a.round - b.round);
  const outs = safeOutliers(core);
  const retestIn = new Map(); // crown round -> the round that ran its retest
  for (const r of rounds) if (r.retest && isNum(r.retest.crown_round)) retestIn.set(r.retest.crown_round, r.round);
  const crowns = rounds.filter((r) => r.crown && isNum(r.crown.z)).map((r) => crownOf(r, outs, retestIn));
  const eras = (Array.isArray(core?.z_eras) ? core.z_eras : []).filter((e) => e && isNum(e.bar) && isNum(e.first_round)).sort((a, b) => a.first_round - b.first_round);
  return {
    core,
    rounds,
    outs,
    leftOut: new Set(Array.isArray(L?.leftOut) ? L.leftOut : []),
    crowns,
    eras,
    first: rounds.length ? rounds[0].round : null,
    last: rounds.length ? rounds[rounds.length - 1].round : null,
  };
}

/** the rounds of an era whose entries its counts include (luck(core).leftOut left out) */
function eraRounds(D, era) {
  const last = isNum(era.last_round) ? era.last_round : Infinity;
  return D.rounds.filter((r) => r.round >= era.first_round && r.round <= last && !D.leftOut.has(r.round));
}

/** the scored signals of an era's rounds */
function eraSignals(D, era) {
  return eraRounds(D, era).flatMap((r) => (Array.isArray(r.z_values) ? r.z_values.filter(isNum) : []));
}

/** does the reader's range cut this era (inRange: an era cut to the range keeps the uncut one as `whole`)? */
function eraCut(D, era) {
  const w = era && era.whole;
  if (!w) return false;
  const wholeLast = isNum(w.last_round) ? w.last_round : D.range?.build?.last ?? era.last_round;
  return era.first_round !== w.first_round || era.last_round !== wholeLast;
}

/** the median number of scored entries in the era's rounds that scored any */
function entriesPerRound(D, era) {
  if (!era) return null;
  const ns = eraRounds(D, era).map((r) => (isNum(r.n_scored) ? r.n_scored : Array.isArray(r.z_values) ? r.z_values.length : 0)).filter((n) => n > 0);
  const m = median(ns);
  return m === null ? null : Math.round(m);
}

/** "Round 163 (reverted by hand) is left out of the counts." for the outlier rounds that hold a crown */
function outlierLine(D) {
  const cs = D.crowns.filter((c) => c.outlier);
  if (!cs.length) return "";
  const names = cs.map((c) => {
    const f = fateWords(c.row);
    return `round ${c.round}${f ? ` (${f})` : ""}`;
  });
  return `${cap1(list(names))} ${cs.length === 1 ? "is" : "are"} left out of the counts.`;
}

/* ---------------------------------------------------------------- svg helpers */

/** The box of a label of width w set at x (by anchor), baselines y .. y + (lines - 1) * 15 (12 px text). */
function labelBox(x, y, w, anchor, lines = 1) {
  const x0 = anchor === "end" ? x - w : anchor === "middle" ? x - w / 2 : x;
  return [x0, y - 10, x0 + w, y + 3 + (lines - 1) * 15];
}

/** Labels are placed where they hit no mark, no line and no other label: the first free candidate wins; when none is
 *  free, the one that overlaps least. */
class Placer {
  constructor(bounds) {
    this.bounds = bounds; // [x0, y0, x1, y1]
    this.obs = [];
  }
  add(box) {
    this.obs.push(box);
  }
  /** the area a box shares with what is already there (2 px apart counts as touching); leaving the bounds costs most */
  cost([a, b, c, d], pad = 2) {
    const [X0, Y0, X1, Y1] = this.bounds;
    if (a < X0 || b < Y0 || c > X1 || d > Y1) return 1e9;
    let s = 0;
    for (const [x0, y0, x1, y1] of this.obs) {
      const w = Math.min(c, x1 + pad) - Math.max(a, x0 - pad);
      const h = Math.min(d, y1 + pad) - Math.max(b, y0 - pad);
      if (w > 0 && h > 0) s += w * h;
    }
    return s;
  }
  /** cands: [{ x, y, anchor, w, lines? }] (y is the first baseline); returns the chosen one and keeps its place */
  take(cands) {
    let best = null;
    let least = Infinity;
    for (const c of cands) {
      const k = this.cost(labelBox(c.x, c.y, c.w, c.anchor, c.lines || 1));
      if (k < least) {
        least = k;
        best = c;
      }
      if (k === 0) break;
    }
    if (best) this.add(labelBox(best.x, best.y, best.w, best.anchor, best.lines || 1));
    return best;
  }
}

/** obstacles along a polyline, so labels keep clear of it: pts are pixel [x, y] pairs */
function addPath(place, pts, half = 1.5) {
  for (let i = 1; i < pts.length; i++) {
    const [x0, y0] = pts[i - 1];
    const [x1, y1] = pts[i];
    place.add([Math.min(x0, x1) - half, Math.min(y0, y1) - half, Math.max(x0, x1) + half, Math.max(y0, y1) + half]);
  }
}

/** a short tick standing on the x axis: hollow for a crown not retested yet, filled grey for one with no retest signal */
function tickMark(g, x, y, P, hollow) {
  g.append(svgEl("rect", { x: x - 4, y: y - 17, width: 8, height: 17, fill: P.surface }));
  g.append(svgEl("rect", { x: x - 1.8, y: y - 15, width: 3.6, height: 15, rx: 0.8, fill: hollow ? P.surface : P.grey, stroke: hollow ? P.ink2 : "none", "stroke-width": hollow ? 1.3 : 0 }));
}

/* ================================================================ 1. signal when crowned, and on retest */

const MARK_OF = (c) => (c.kind === "pending" ? "tick-o" : !isNum(c.rz) ? "tick" : c.kind === "passed" ? "dot" : c.kind === "failed" ? "ring" : "tick");

function scatterModel(D, L) {
  const inScale = D.crowns.filter((c) => !c.outlier);
  const bars = [...new Set(D.eras.map((e) => e.bar))].sort((a, b) => a - b);
  const xs = [...inScale.map((c) => c.z), ...bars];
  const lo = xs.length ? Math.min(...xs) : 0;
  const hi = xs.length ? Math.max(...xs) : 2.5;
  const xlo = lo >= 0.3 ? 0 : Math.floor(lo - 0.3);
  const xhi = Math.min(8, Math.max(3, Math.ceil(hi + 0.3)));
  const ys = inScale.map((c) => c.rz).filter(isNum);
  const ylo = Math.min(-1, Math.floor((Math.min(0, ...ys) - 0.3) * 2) / 2);
  const yhi = Math.max(1, L.retestBar + 0.5, Math.ceil((Math.max(0, ...ys) + 0.3) * 2) / 2);
  const off = (c) => c.z > xhi || c.z < xlo;
  const decided = D.crowns.filter((c) => c.decided && isNum(c.rz));
  const r = pearson(decided.map((c) => c.z), decided.map((c) => c.rz));
  const kinds = new Set(D.crowns.filter((c) => !off(c)).map(MARK_OF));
  return { xlo, xhi, ylo, yhi, bars, off, r, rn: decided.length, kinds, pending: D.crowns.filter((c) => c.kind === "pending").length };
}

function crownLegend(S, P) {
  const items = [
    { kind: "dot", label: "Passed the retest" },
    { kind: "ring", label: "Failed the retest" },
    { kind: "tick-o", label: "Not retested yet" },
    { kind: "tick", label: "No retest signal" },
  ].filter((it) => S.kinds.has(it.kind));
  // the reference lines are series of the key, not labels on the plot
  const refs = [S.bars.length ? { kind: "vline", label: S.bars.length > 1 ? "Crown bars" : "Crown bar", color: P.grey } : null, { kind: "line", label: "Retest bar", color: P.ink3 }].filter(Boolean);
  return legendOf([...items, ...refs], P);
}

/** whole-number ticks from lo to hi, at most four: every 1, 2, 5 or 10 */
function sparseTicks(lo, hi) {
  const step = [1, 2, 5, 10, 20, 50].find((st) => Math.floor(hi / st) - Math.ceil(lo / st) + 1 <= 4) || 100;
  const out = [];
  for (let v = Math.ceil(lo / step) * step; v <= hi + 1e-9; v += step) out.push(v);
  return out;
}

/** the sentence on how the two signals relate, over the n crowns of the range with both: decided against chance for that n
 *  (range.js corrBeyondChance: two-sided, Student's t on n − 2 degrees of freedom), and nothing but "too few" under MIN_CORR */
function relation(r, n) {
  if (r === null) return "";
  if (!(n >= MIN_CORR)) return "Too few crowns in this range to tell whether a stronger crown retests better.";
  const rt = `r = ${fmtNum(r, 2)} over ${fmtInt(n)} crowns`; // "r = 0.68" kept on one line
  if (!corrBeyondChance(r, n).beyond) return `A stronger crown does not measurably retest better (${rt}).`;
  if (r >= 0.5) return `A stronger crown retests better: the two signals are related (${rt}).`;
  if (r <= -0.5) return `A stronger crown retests worse: the two signals are related (${rt}).`;
  return `A stronger crown retests only a little ${r > 0 ? "better" : "worse"}: the two signals are weakly related (${rt}).`;
}

function crownFigure(D, L, ctx, P) {
  const S = scatterModel(D, L);
  const luckTxt = share(L.retestLuck);
  const pend = S.pending ? ` ${S.pending === 1 ? "1 crown is" : `${fmtInt(S.pending)} crowns are`} not retested yet.` : "";
  const fig = figure({
    name: "Signal when crowned, and on retest",
    reading: L.decided ? `${fmtInt(L.passed)} of ${fmtInt(L.decided)}` : D.crowns.length ? "None yet" : "None",
    context: L.decided
      ? `crowns passed the retest, a signal of ${barText(L.retestBar)} or more. Luck alone passes ${luckTxt}.${pend}`
      : D.crowns.length
        ? `No crown of ${spanWords(D)} has been retested yet. Luck alone passes ${luckTxt}.${pend}`
        : `No crown in ${spanWords(D)}.`,
    legend: crownLegend(S, P),
    how: [
      el("p", {}, "Signal is a gain over the defending model divided by its uncertainty. A crown is retested in a later round, on that round’s questions, and passes when its signal there clears the retest bar."),
      el("p", {}, `A crown with no real gain gets a retest signal from the standard normal, so it clears the bar of ${barText(L.retestBar)} by luck ${fmtPct(L.retestLuck, 1)} of the time. r is the Pearson correlation of the two signals over the ${fmtInt(L.decided)} crowns with a retest result. ${outlierLine(D)}`),
    ],
    width: SQUARE,
  });
  const foot = [];
  if (D.crowns.length) {
    foot.push(note(`A crown with no real gain lands above the retest bar ${luckTxt} of the time. ${relation(S.r, S.rn)}`.trim()));
    foot.push(tableView(() => crownPointsTable(D, ctx)));
  }
  for (const f of foot) fig.el.append(f);
  const draw = (dims) => {
    if (!D.crowns.length) {
      fig.plot.append(note(`No crown in ${spanWords(D)}.`));
      return;
    }
    drawCrowns(fig.plot, D, S, L, dims, ctx, P);
  };
  return { el: fig.el, plot: fig.plot, draw };
}

function crownPointsTable(D, ctx) {
  const rows = [...D.crowns].sort((a, b) => b.round - a.round);
  return table({
    id: "progress-crown-points",
    columns: [
      { key: "round", label: "Round", sortable: true },
      { key: "uid", label: "Entry", format: (v) => (v === null ? "n/a" : `uid ${v}`) },
      { key: "z", label: "When crowned", title: "Signal when crowned", num: true, format: (v) => sig(v) },
      { key: "rz", label: "On retest", title: "Signal on retest", num: true, format: (v, c) => (isNum(v) ? sig(v) : c.kind === "pending" ? "not yet" : "n/a") },
      { key: "fate", label: "Result", get: (c) => fateWords(c.row) },
    ],
    rows,
    href: (c) => ctx.href({ round: c.round }),
  });
}

function drawCrowns(host, D, S, L, dims, ctx, P) {
  const { W, H, t, l, ih } = dims;
  const iw = ih;
  const R = l + iw;
  const B = t + ih;
  const sx = d3.scaleLinear([S.xlo, S.xhi], [l, R]);
  const sy = d3.scaleLinear([S.ylo, S.yhi], [B, t]);
  const { svg, g } = frame(host, W, H, "Each crown’s signal when crowned against its signal on retest");
  const place = new Placer([0, 0, W, H]);

  // grid, ticks (at most four a side), the faint zero line, the axis
  for (const v of sparseTicks(S.xlo, S.xhi)) {
    line(g.grid, sx(v), t, sx(v), B, P.grid);
    text(g.labels, sx(v), B + 16, tick(v), { anchor: "middle" });
    place.add(labelBox(sx(v), B + 16, 14, "middle"));
  }
  if (S.ylo < 0 && S.yhi > 0) line(g.grid, l, sy(0), R, sy(0), P.axis); // the zero line, ticked or not
  for (const v of sparseTicks(S.ylo, S.yhi)) {
    line(g.grid, l, sy(v), R, sy(v), v === 0 ? P.axis : P.grid);
    text(g.labels, l - 8, sy(v) + 4, tick(v), { anchor: "end" });
    place.add(labelBox(l - 8, sy(v) + 4, 16, "end"));
  }
  line(g.grid, l, B, R, B, P.axis);
  text(g.labels, 0, 12, "Signal on retest");
  place.add(labelBox(0, 12, textW(svg, "Signal on retest"), "start"));
  text(g.labels, R, B + 36, "Signal when crowned", { anchor: "end" });
  place.add(labelBox(R, B + 36, textW(svg, "Signal when crowned"), "end"));

  // the reference lines: the crown bar of each era, the retest bar
  for (const bar of S.bars) if (bar >= S.xlo && bar <= S.xhi) line(g.refs, sx(bar), t, sx(bar), B, P.grey);
  const yb = sy(L.retestBar);
  const showBar = L.retestBar >= S.ylo && L.retestBar <= S.yhi;
  if (showBar) line(g.refs, l, yb, R, yb, P.ink3);

  // the marks: ticks on the axis, then failed rings, then passed dots on top; off-scale crowns at the edge
  const items = [];
  const order = { "tick-o": 0, tick: 0, ring: 1, dot: 2 };
  const onScale = D.crowns.filter((c) => !S.off(c)).sort((a, b) => order[MARK_OF(a)] - order[MARK_OF(b)]);
  const markG = (c) => g.marks.appendChild(svgEl("g", { "data-round": c.round }));
  for (const c of onScale) {
    const mk = MARK_OF(c);
    const px = sx(c.z);
    if (mk === "tick" || mk === "tick-o") {
      tickMark(markG(c), px, B, P, mk === "tick-o");
      place.add([px - 4, B - 17, px + 4, B]);
      items.push({ c, px, py: B - 7 });
    } else {
      const py = sy(Math.max(S.ylo, Math.min(S.yhi, c.rz)));
      const rr = dotMark(markG(c), px, py, P, mk === "ring");
      place.add([px - rr, py - rr, px + rr, py + rr]);
      items.push({ c, px, py });
    }
  }
  const edges = [];
  for (const c of D.crowns.filter(S.off)) {
    const px = c.z > S.xhi ? R - 6 : l + 6;
    const py = isNum(c.rz) ? sy(Math.max(S.ylo, Math.min(S.yhi, c.rz))) : B - 7;
    const fill = c.kind === "passed" && isNum(c.rz) ? P.accent : c.kind === "failed" && isNum(c.rz) ? P.grey : P.ink3;
    edgeMark(markG(c), px, py, P, fill, c.z > S.xhi ? "right" : "left");
    place.add([px - 7, py - 7, px + 7, py + 7]);
    items.push({ c, px, py });
    edges.push({ c, px, py, right: c.z > S.xhi });
  }

  // the reference lines carry no label on the plot: the key names them, the context and the hover give their values
  for (const e of edges) {
    const s = `round ${e.c.round}: ${fmtNum(e.c.z, 1)}`;
    const w = textW(svg, s, "t2");
    const a = e.right ? "end" : "start";
    const near = e.right ? e.px + 6 : e.px - 6;
    const pick = place.take([
      { x: e.right ? e.px - 10 : e.px + 10, y: e.py + 4, anchor: a, w },
      { x: near, y: e.py - 11, anchor: a, w },
      { x: near, y: e.py + 19, anchor: a, w },
    ]);
    text(g.labels, pick.x, pick.y, s, { anchor: pick.anchor, cls: "t2 halo" });
  }

  const barOf = (r) => (D.eras.filter((e) => e.first_round <= r).pop() || D.eras[0] || {}).bar;
  hoverDots(svg, g, W, items, { box: [l - 8, t - 8, R + 8, B + 10], show: (it) => crownTip(it.c, barOf(it.c.round), L.retestBar), open: (it, e) => follow(ctx, { round: it.c.round }, e), P });
}

function crownTip(c, bar = null, retestBar = null) {
  const later = c.kind === "pending" ? "not yet" : "no result";
  return {
    title: `Round ${c.round}${c.uid !== null ? `, uid ${c.uid}` : ""}`,
    sub: fateWords(c.row) || null,
    groups: [
      {
        rows: [
          { label: "Gain when crowned", text: c.gain === null ? "n/a" : `${pts(c.gain)} points` },
          { label: "Signal when crowned", text: sig(c.z) },
          { label: "Gain on retest", text: c.rgain === null ? later : `${pts(c.rgain)} points` },
          { label: "Signal on retest", text: isNum(c.rz) ? sig(c.rz) : later },
          ...(isNum(bar) ? [{ label: "Crown bar", text: barText(bar) }] : []),
          ...(isNum(retestBar) ? [{ label: "Retest bar", text: barText(retestBar) }] : []),
        ],
      },
    ],
    detail: `${retestWhen(c)}${c.outlier ? "Left out of the counts. " : ""}Click to open round ${c.round}.`,
  };
}

function retestWhen(c) {
  if (c.kind === "pending") return "Not retested yet. ";
  if (c.retestRound === null) return "";
  return c.kind === "none" ? `Its retest in round ${c.retestRound} gave no decision. ` : `Retested in round ${c.retestRound}. `;
}

/* ================================================================ 2. passed retests so far, against luck */

/** every crown with a retest result, in the order of the rounds that ran the retests, with running counts */
function retestRuns(D, L) {
  const evs = D.crowns
    .filter((c) => c.decided)
    .map((c) => ({ c, round: Math.min(c.retestRound ?? c.round + 1, D.last ?? Infinity), passed: c.kind === "passed" }))
    .sort((a, b) => a.round - b.round || a.c.round - b.c.round);
  let k = 0;
  let n = 0;
  for (const e of evs) {
    n += 1;
    k += e.passed ? 1 : 0;
    e.n = n;
    e.k = k;
    e.luck = n * L.retestLuck;
    [e.lo, e.hi] = binomRange(n, L.retestLuck);
  }
  return evs;
}

function passesFigure(D, L, ctx, P) {
  const evs = retestRuns(D, L);
  const last = evs[evs.length - 1] || null;
  const fig = figure({
    name: "Passed retests so far, against luck",
    reading: L.decided ? `${fmtInt(L.passed)} against ${one(L.expectedPassed)}` : D.crowns.length ? "None yet" : "None",
    context: L.decided
      ? `crowns passed their retest; luck alone would have passed ${one(L.expectedPassed)} of the ${fmtInt(L.decided)}.`
      : D.crowns.length
        ? `No crown of ${spanWords(D)} has a retest result yet.`
        : `No crown in ${spanWords(D)}.`,
    legend: last
      ? legendOf(
          [
            { kind: "step", label: "Passed so far", color: P.accent },
            { kind: "dash", label: "Luck alone, on average", color: P.grey },
            { kind: "band", label: "Luck alone, 9 times in 10" },
          ],
          P
        )
      : null,
    how: [
      el("p", {}, `Each retest with a result adds one to the blue line when the crown passed, and adds ${fmtPct(L.retestLuck, 1)} to the luck line: how often a crown with no real gain clears the retest bar of ${barText(L.retestBar)}.`),
      el("p", {}, `The band is where luck alone lands 9 times in 10: from the 5th to the 95th percentile of a binomial count at that rate. Retests that gave no decision are left out. ${outlierLine(D)}`),
    ],
    width: SQUARE,
  });
  if (last) fig.el.append(tableView(() => runsTable(evs, ctx)));
  const draw = (dims) => {
    if (!last || D.first === null) {
      fig.plot.append(note(D.crowns.length ? `No crown of ${spanWords(D)} has a retest result yet.` : `No crown in ${spanWords(D)}.`));
      return;
    }
    drawPasses(fig.plot, D, evs, dims, ctx, P);
  };
  return { el: fig.el, plot: fig.plot, draw };
}

function runsTable(evs, ctx) {
  return table({
    id: "progress-runs",
    columns: [
      { key: "round", label: "Retest round", sortable: true },
      { key: "crown", label: "Crowned in", get: (e) => e.c.round, format: (v) => `round ${v}` },
      { key: "passed", label: "Result", get: (e) => (e.passed ? "passed" : "failed") },
      { key: "k", label: "Passed so far", num: true, format: (v) => fmtInt(v) },
      { key: "luck", label: "Luck alone", num: true, format: (v) => one(v) },
      { key: "range", label: "9 times in 10", get: (e) => `${e.lo} to ${e.hi}` },
    ],
    rows: [...evs].reverse(),
    href: (e) => ctx.href({ round: e.round }),
  });
}

function drawPasses(host, D, evs, dims, ctx, P) {
  const { W, H, t, l, ih } = dims;
  const { svg, g } = frame(host, W, H, "Crowns that passed their retest so far, against the passes luck alone would give");
  const last = evs[evs.length - 1];
  const R = W - 12; // no labels at the line ends: the key above names the lines, the reading gives their values
  const B = t + ih;
  const x0 = D.first - 0.5;
  const x1 = D.last + 0.5;
  const sx = d3.scaleLinear([x0, x1], [l, R]);
  const top = Math.max(last.k, last.hi, 1);
  const step = [1, 2, 5, 10, 20, 50].find((st) => Math.ceil((top + 0.5) / st) <= 3) || 100; // at most four ticks
  const ytop = Math.ceil((top + 0.5) / step) * step;
  const sy = d3.scaleLinear([0, ytop], [B, t]);

  for (let v = 0; v <= ytop; v += step) {
    line(g.grid, l, sy(v), R, sy(v), v === 0 ? P.axis : P.grid);
    text(g.labels, l - 8, sy(v) + 4, String(v), { anchor: "end" });
  }
  const span = D.last - D.first;
  const every = [5, 10, 20, 50].find((st) => Math.floor(D.last / st) - Math.ceil(D.first / st) + 1 <= 4) || 100;
  for (let v = Math.ceil(D.first / every) * every; v <= D.last; v += every) {
    line(g.grid, sx(v), B, sx(v), B + 4, P.axis);
    text(g.labels, sx(v), B + 18, String(v), { anchor: "middle" });
  }
  text(g.labels, 0, 12, "Crowns");
  text(g.labels, R, B + 36, "Round", { anchor: "end" });

  // luck's range, its average, and the passes, as steps from the first round to the latest
  const pts0 = [{ x: x0, k: 0, luck: 0, lo: 0, hi: 0 }, ...evs.map((e) => ({ x: e.round, k: e.k, luck: e.luck, lo: e.lo, hi: e.hi }))];
  pts0.push({ ...pts0[pts0.length - 1], x: x1 });
  const area = d3.area().x((d) => sx(d.x)).y0((d) => sy(d.lo)).y1((d) => sy(d.hi)).curve(d3.curveStepAfter);
  g.area.append(svgEl("path", { d: area(pts0), fill: P.noise }));
  const ln = (f) => d3.line().x((d) => sx(d.x)).y((d) => sy(f(d))).curve(d3.curveStepAfter)(pts0);
  g.marks.append(svgEl("path", { d: ln((d) => d.luck), fill: "none", stroke: P.grey, "stroke-width": 1.5, "stroke-dasharray": "4 3" }));
  g.marks.append(svgEl("path", { d: ln((d) => d.k), fill: "none", stroke: P.accent, "stroke-width": 2, "stroke-linejoin": "round" }));

  hoverRounds(svg, g, W, { box: [l, t, R, B], sx, first: D.first, last: D.last }, (r) => {
    let s = null;
    for (const e of evs) if (e.round <= r) s = e;
    const here = evs.filter((e) => e.round === r);
    return {
      tip: {
        title: `Round ${r}`,
        groups: [
          {
            rows: [
              { label: "Passed so far", text: fmtInt(s ? s.k : 0), color: P.accent, kind: "step" },
              { label: "Luck alone, on average", text: one(s ? s.luck : 0), color: P.grey, kind: "dash" },
              { label: "Luck alone, 9 times in 10", text: s ? `${s.lo} to ${s.hi}` : "0", color: P.grey, kind: "band" },
            ],
          },
        ],
        detail: here.length
          ? here.map((e) => `Retest of round ${e.c.round}’s crown${e.c.uid !== null ? ` (uid ${e.c.uid})` : ""}: ${e.passed ? "passed" : "failed"}. Click to open round ${r}.`).join(" ")
          : "No retest with a result in this round.",
      },
      marks: [
        { y: sy(s ? s.k : 0), color: P.accent, hollow: false },
        { y: sy(s ? s.luck : 0), color: P.grey, hollow: true },
      ],
      link: here.length > 0,
    };
  }, (r, e) => follow(ctx, { round: r }, e), P);
}

/** a crosshair that snaps to rounds: read(r) -> { tip, marks: [{ y, color, hollow }], link } */
function hoverRounds(svg, g, W, { box, sx, first, last }, read, open, P) {
  const cross = svgEl("line", { y1: box[1], y2: box[3], stroke: P.ink, "stroke-width": 1, visibility: "hidden", "pointer-events": "none" });
  const dots = svgEl("g", { "pointer-events": "none" });
  g.hover.append(cross, dots);
  const rect = svgEl("rect", { x: box[0], y: box[1], width: box[2] - box[0], height: box[3] - box[1], fill: "transparent", style: { touchAction: "pan-y" } });
  g.hit.append(rect);
  const roundAt = (e) => {
    const r = Math.round(sx.invert(at(svg, W, e)[0]));
    return Math.max(first, Math.min(last, r));
  };
  const leave = () => {
    cross.setAttribute("visibility", "hidden");
    dots.replaceChildren();
    tip.hide();
  };
  rect.addEventListener("pointermove", (e) => {
    const r = roundAt(e);
    const x = read(r);
    cross.setAttribute("x1", sx(r));
    cross.setAttribute("x2", sx(r));
    cross.setAttribute("visibility", "visible");
    dots.replaceChildren(...x.marks.map((m) => svgEl("circle", { cx: sx(r), cy: m.y, r: 4, fill: m.hollow ? P.surface : m.color, stroke: m.hollow ? m.color : P.surface, "stroke-width": m.hollow ? 1.6 : RING })));
    rect.style.cursor = x.link ? "pointer" : "crosshair";
    tip.show(x.tip, e.clientX, e.clientY);
  });
  rect.addEventListener("pointerleave", leave);
  rect.addEventListener("click", (e) => {
    const r = roundAt(e);
    if (read(r).link) open(r, e);
  });
}

/* ================================================================ 3. entries against the crown bar */

/** histogram of signals in bins of BIN, right-closed (an entry exactly at the bar is not above it), edges on the bar */
function binsOf(zs, bar) {
  const start = bar - BIN * Math.ceil((bar + SPAN) / BIN - 1e-9);
  const end = bar + BIN * Math.ceil((SPAN - bar) / BIN - 1e-9);
  const n = Math.round((end - start) / BIN);
  const bins = Array.from({ length: n }, (_, i) => ({ lo: start + i * BIN, hi: start + (i + 1) * BIN, count: 0 }));
  const below = [];
  const above = [];
  for (const z of zs) {
    if (z <= start) below.push(z);
    else if (z > end) above.push(z);
    else bins[Math.max(0, Math.min(n - 1, Math.ceil((z - start) / BIN - 1e-9) - 1))].count++;
  }
  const N = zs.length;
  for (const b of bins) {
    b.luck = N * (normCdf(b.hi) - normCdf(b.lo));
    b.over = b.lo >= bar - 1e-9;
  }
  return { start, end, bins, below, above, N };
}

/** the reading of an era: entries above its bar, out of how many, and what luck alone gives (as readings.luck does) */
function eraReading(era) {
  const n = isNum(era.entries) ? era.entries : null;
  const shareAbove = isNum(era.share_above_bar) ? era.share_above_bar : null;
  const ls = isNum(era.luck_share) ? era.luck_share : 1 - normCdf(era.bar);
  return { n, above: n !== null && shareAbove !== null ? Math.round(shareAbove * n) : null, luck: n !== null ? n * ls : null, luckShare: ls };
}

const HIST_LEGEND = (P) =>
  legendOf(
    [
      { kind: "bar", label: "Above the bar", color: P.accent },
      { kind: "bar", label: "At or below the bar", color: P.grey },
      { kind: "line", label: "Luck alone", color: P.ink2 },
      { kind: "vline", label: "Crown bar", color: P.ink3 },
    ],
    P
  );

function entriesFigure(D, L, ctx, P) {
  const era = D.eras.find((e) => e.first_round === L.eraFirstRound) || D.eras[D.eras.length - 1] || null;
  const zs = era ? eraSignals(D, era) : [];
  const roundLink = (r) => el("a", { href: ctx.href({ round: r }) }, `round ${r}`);
  const fig = figure({
    name: "Entries against the crown bar",
    reading: isNum(L.entriesAboveBar) && isNum(L.entriesInEra) ? `${fmtInt(L.entriesAboveBar)} of ${fmtInt(L.entriesInEra)}` : "Not measured",
    context: era && isNum(L.bar)
      ? [...(eraCut(D, era) ? [`entries of rounds ${era.first_round} to ${era.last_round}`] : ["entries since ", roundLink(L.eraFirstRound)]), ` scored above the bar of ${barText(L.bar)}. Luck alone: ${isNum(L.expectedAboveBar) ? one(L.expectedAboveBar) : "n/a"}.`]
      : `No crown bar is known for ${spanWords(D)}.`,
    legend: zs.length ? HIST_LEGEND(P) : null,
    how: era ? histHow(era, zs) : null,
    width: HIST,
  });
  if (zs.length) fig.el.append(tableView(() => binsTable(binsOf(zs, era.bar))));
  const earlier = era ? earlierEras(D, era, ctx, P) : null;
  if (earlier) fig.el.append(earlier);
  const draw = () => {
    if (!zs.length) {
      if (era) fig.plot.append(note(eraCut(D, era) ? `No scored entry in rounds ${era.first_round} to ${era.last_round}.` : "No scored entry in this era yet."));
      return;
    }
    drawHist(fig.plot, binsOf(zs, era.bar), era.bar, P);
  };
  return { el: fig.el, plot: fig.plot, draw };
}

function histHow(era, zs) {
  const { bins, below, above, N } = binsOf(zs, era.bar);
  const out = [...below, ...above];
  const outTxt = out.length === 1 ? `1 entry, at ${fmtNum(out[0], 1)}, is off the chart.` : out.length ? `${fmtInt(out.length)} entries are off the chart, beyond ${MINUS}${SPAN} or +${SPAN}.` : "";
  return [
    el("p", {}, `The signal of every scored entry of rounds ${era.first_round} to ${era.last_round}, in bins of ${BIN}. An entry with no real gain scores a signal from the standard normal: the curve is that normal, scaled to the ${fmtInt(N)} entries and the bin width.`),
    el("p", {}, [era.note || "", outTxt].filter(Boolean).join(" ") || `The bars hold ${fmtInt(bins.reduce((s, b) => s + b.count, 0))} entries.`),
  ];
}

function binsTable(H) {
  const used = H.bins.map((b, i) => (b.count > 0 || b.luck >= 0.05 ? i : -1)).filter((i) => i >= 0);
  const rows = used.length ? H.bins.slice(used[0], used[used.length - 1] + 1) : [];
  const range = (b) => `${edge(b.lo)} to ${edge(b.hi)}`;
  const extra = [];
  if (H.below.length) extra.push({ name: `${MINUS}${Math.abs(H.start)} or lower`, count: H.below.length, luck: H.N * normCdf(H.start), over: false });
  if (H.above.length) extra.push({ name: `above ${H.end}`, count: H.above.length, luck: H.N * (1 - normCdf(H.end)), over: true });
  return table({
    id: null,
    columns: [
      { key: "name", label: "Signal", get: (b) => b.name || range(b) },
      { key: "over", label: "Against the bar", get: (b) => (b.over ? "above" : "at or below") },
      { key: "count", label: "Entries", num: true, sortable: false, format: (v) => fmtInt(v) },
      { key: "luck", label: "Luck alone", num: true, sortable: false, format: (v) => one(v) },
    ],
    rows: [...(H.below.length ? [extra[0]] : []), ...rows, ...(H.above.length ? [extra[extra.length - 1]] : [])],
  });
}

function drawHist(host, Hs, bar, P) {
  const W = widthOf(host, HIST);
  const H = Math.max(240, Math.round(W * 0.56));
  const m = { t: 40, r: 12, b: 46, l: 34 };
  const R = W - m.r;
  const B = H - m.b;
  const { svg, g } = frame(host, W, H, "Histogram of the signal of every scored entry, with the curve luck alone would give");
  const place = new Placer([0, 0, W, H]);
  const sx = d3.scaleLinear([Hs.start, Hs.end], [m.l, R]);
  const curve = (z) => Hs.N * BIN * normPdf(z);
  const ymax = Math.max(1, ...Hs.bins.map((b) => b.count), curve(0));
  const sy = d3.scaleLinear([0, ymax * 1.06], [B, m.t]).nice(4);
  const ticks = sy.ticks(4).filter(Number.isInteger);

  for (const v of ticks) {
    line(g.grid, m.l, sy(v), R, sy(v), v === 0 ? P.axis : P.grid);
    text(g.labels, m.l - 8, sy(v) + 4, String(v), { anchor: "end" });
  }
  for (const v of sparseTicks(Hs.start, Hs.end)) {
    line(g.grid, sx(v), B, sx(v), B + 4, P.axis);
    text(g.labels, sx(v), B + 18, tick(v), { anchor: "middle" });
    place.add(labelBox(sx(v), B + 18, 16, "middle"));
  }
  text(g.labels, 0, 12, "Entries");
  place.add(labelBox(0, 12, textW(svg, "Entries"), "start"));
  text(g.labels, R, B + 36, "Signal", { anchor: "end" });

  // bars, 2 px apart, rounded at the data end
  const bw = sx(Hs.start + BIN) - sx(Hs.start);
  for (const b of Hs.bins) {
    if (!b.count) continue;
    const x0 = sx(b.lo) + 1;
    const x1 = sx(b.hi) - 1;
    const y1 = sy(b.count);
    const r = Math.min(3, (x1 - x0) / 4, B - y1);
    g.marks.append(svgEl("path", { d: `M${x0},${B}V${y1 + r}Q${x0},${y1} ${x0 + r},${y1}H${x1 - r}Q${x1},${y1} ${x1},${y1 + r}V${B}Z`, fill: b.over ? P.accent : P.grey }));
    place.add([x0, y1, x1, B]);
  }

  // the crown bar, and the curve luck alone gives
  const xb = sx(bar);
  line(g.refs, xb, m.t, xb, B, P.ink3);
  place.add([xb - 1, m.t, xb + 1, B]);
  const cps = d3.range(Hs.start, Hs.end + 1e-9, 0.05).map((z) => [sx(z), sy(curve(z))]);
  g.marks.append(svgEl("path", { d: d3.line()(cps), fill: "none", stroke: P.ink2, "stroke-width": 1.5, "stroke-linejoin": "round" }));
  addPath(place, cps.filter(([, y]) => y < B - 2)); // its flat tails lie on the axis and block nothing

  // the crown bar and the curve are named in the key; their values are in the reading and the hover
  // entries beyond the chart, at its edge
  for (const [side, zs] of [["left", Hs.below], ["right", Hs.above]]) {
    if (!zs.length) continue;
    const s = zs.length === 1 ? `1 entry at ${fmtNum(zs[0], 1)}` : `${fmtInt(zs.length)} entries beyond ${side === "left" ? MINUS : "+"}${SPAN}`;
    const x = side === "left" ? m.l + 6 : R - 6;
    const a = side === "left" ? "start" : "end";
    g.marks.append(svgEl("path", { d: d3.symbol().type(d3.symbolTriangle).size(46)(), transform: `translate(${x} ${B - 7}) rotate(${side === "left" ? 270 : 90})`, fill: P.ink3 }));
    place.add([x - 5, B - 12, x + 5, B - 2]);
    const w = textW(svg, s, "t2");
    const pick = place.take([
      { x: side === "left" ? x + 8 : x - 8, y: B - 3, anchor: a, w },
      { x: side === "left" ? x - 3 : x + 3, y: B - 18, anchor: a, w },
    ]);
    text(g.labels, pick.x, pick.y, s, { anchor: pick.anchor, cls: "t2 halo" });
  }

  // hover: a column per bin, wider than its bar
  const hl = svgEl("rect", { y: m.t, height: B - m.t, width: bw, fill: P.ink, opacity: 0.05, visibility: "hidden", "pointer-events": "none" });
  g.grid.append(hl);
  for (const b of Hs.bins) {
    const hit = svgEl("rect", { x: sx(b.lo), y: m.t, width: bw, height: B - m.t, fill: "transparent" });
    hit.addEventListener("pointermove", (e) => {
      hl.setAttribute("x", sx(b.lo));
      hl.setAttribute("visibility", "visible");
      tip.show(
        {
          title: `Signal ${edge(b.lo)} to ${edge(b.hi)}`,
          sub: b.over ? "above the crown bar" : "at or below the crown bar",
          groups: [{ rows: [{ label: "Entries", text: fmtInt(b.count), color: b.over ? P.accent : P.grey, kind: "bar" }, { label: "Luck alone", text: one(b.luck), color: P.ink2, kind: "line" }] }],
        },
        e.clientX,
        e.clientY
      );
    });
    hit.addEventListener("pointerleave", () => {
      hl.setAttribute("visibility", "hidden");
      tip.hide();
    });
    g.hit.append(hit);
  }
}

/** the same chart for each earlier crown bar, drawn when the disclosure first opens */
function earlierEras(D, cur, ctx, P) {
  const eras = D.eras.filter((e) => e.first_round < cur.first_round).reverse();
  if (!eras.length) return null;
  const span = (e) => (isNum(e.last_round) ? `rounds ${e.first_round} to ${e.last_round}` : `rounds from ${e.first_round}`);
  const name = (e) => `${barText(e.bar)}, ${span(e)}`;
  const summary = eras.length === 1 ? `The earlier bar (${name(eras[0])})` : `The earlier bars (${eras.map(name).join("; ")})`;
  const det = el("details", { class: "pg-earlier" }, el("summary", {}, summary));
  let built = false;
  det.addEventListener("toggle", () => {
    if (!det.open || built) return;
    built = true;
    for (const e of eras) {
      const zs = eraSignals(D, e);
      const rd = eraReading(e);
      const f = figure({
        name: eras.length > 1 ? `Crown bar ${barText(e.bar)}` : null,
        reading: rd.above !== null ? `${fmtInt(rd.above)} of ${fmtInt(rd.n)}` : null,
        context: rd.n !== null ? `entries in ${span(e)} scored above the bar of ${barText(e.bar)}. Luck alone: ${one(rd.luck)}.` : null,
        width: HIST,
      });
      det.append(f.el);
      if (!zs.length) {
        f.plot.append(note("No scored entry in this era."));
        continue;
      }
      const Hs = binsOf(zs, e.bar);
      drawHist(f.plot, Hs, e.bar, P);
      f.el.append(tableView(() => binsTable(Hs)));
    }
  });
  return det;
}

/* ================================================================ what luck alone means */

function luckSentences(D, L) {
  const s = [];
  const part = Boolean(D.range && D.range.spec !== null && !D.range.all); // a range that is not every round
  if (isNum(L.noiseSd)) s.push(`Two runs of the same model on the same test typically differ by ${fmtNum(L.noiseSd * 100, 1)} points.`);
  else if (part) s.push("Too few rounds in this range to tell how much two runs of the same model differ.");
  if (isNum(L.luckShare)) {
    const era = D.eras.find((e) => e.first_round === L.eraFirstRound) || null;
    const k = entriesPerRound(D, era);
    const base = `An entry with no real gain still scores above the crown bar ${share(L.luckShare)} of the time`;
    s.push(k ? `${base}, so with ${fmtInt(k)} ${k === 1 ? "entry" : "entries"} a round a crown by luck comes up in ${inTen(1 - (1 - L.luckShare) ** k)}.` : `${base}.`);
  }
  s.push(`A crown with no real gain still passes its retest ${share(L.retestLuck)} of the time.`);
  if (isNum(L.meanCrownGain) && isNum(L.meanRetestGain)) {
    const c = Number((L.meanCrownGain * 100).toFixed(1));
    const r = Number((L.meanRetestGain * 100).toFixed(1));
    const onRetest = r > 0 ? `${r.toFixed(1)} on retest` : r < 0 ? `lost ${Math.abs(r).toFixed(1)} on retest` : "nothing on retest";
    // over a range: its crowns with a retest result (one crown is not an average)
    const who = !part ? "So far the average crown" : L.decided === 1 ? "The one crown of this range with a retest result" : "In this range the average crown";
    s.push(`${who} gained ${c.toFixed(1)} points when crowned and ${onRetest}.`);
  }
  return s;
}

function luckBlock(D, L) {
  const b = block({ title: "What luck alone means" });
  b.body.append(el("div", { class: "pg-luck" }, ...luckSentences(D, L).map((t) => el("p", {}, t))));
  b.el.classList.add("pg-luck-block");
  return b;
}

/* ================================================================ every crown */

function crownsBlock(D, core, ctx) {
  const url = core?.meta?.links?.confirmations;
  const go = typeof url === "string" && /^https?:\/\//.test(url) ? goLink("Retest record on affine.io", url) : null;
  if (go) {
    go.target = "_blank";
    go.rel = "noopener";
  }
  const b = block({ title: "Every crown", sub: D.crowns.length ? "Newest first. Gains in points; a row opens its round." : null, aside: go });
  const flagged = new Set((Array.isArray(core?.flagged_entries) ? core.flagged_entries : []).map((f) => `${f.round}:${f.uid}`));
  const later = (c) => (c.kind === "pending" ? "not yet" : "n/a");
  b.body.append(
    table({
      id: "progress-crowns",
      columns: [
        { key: "round", label: "Round", sortable: true },
        { key: "uid", label: "Entry", format: (v, c) => (v === null ? "n/a" : flagged.has(`${c.round}:${v}`) ? el("a", { href: ctx.href({ entry: [c.round, v] }) }, `uid ${v}`) : `uid ${v}`) },
        { key: "gain", label: "Gain", num: true, format: (v) => (v === null ? "n/a" : pts(v)) },
        { key: "z", label: "Signal", num: true, format: (v) => sig(v) },
        { key: "rgain", label: "Retest gain", num: true, format: (v, c) => (v === null ? later(c) : pts(v)) },
        { key: "rz", label: "Retest signal", num: true, format: (v, c) => (isNum(v) ? sig(v) : later(c)) },
        { key: "fate", label: "Result", get: (c) => fateWords(c.row) },
      ],
      rows: [...D.crowns].sort((a, b2) => b2.round - a.round),
      href: (c) => ctx.href({ round: c.round }),
      limit: 10,
      empty: noneIn(D.range, "No crown"),
    })
  );
  return b;
}

/* ================================================================ shared by the figures below (benchmarks, topics, causes) */

const NARROW = 480; // px: below this, a row of the two figures below takes two lines

const obj = (v) => (v && typeof v === "object" && !Array.isArray(v) ? v : {});
const arr = (v) => (Array.isArray(v) ? v : []);
const num = (v) => (isNum(v) ? v : null);
const pct1 = (f) => fmtPct(f, 1);
const rangeText = (lo, hi) => `${fmtNum(lo * 100, 1)} to ${fmtNum(hi * 100, 1)}`;

/** keep a disclosure open across an in-place redraw */
function keepOpen(fresh, old) {
  if (old && old.open) fresh.open = true;
  return fresh;
}

/* ================================================================ outside benchmarks, one by one */

const BM_NEAR = 0.05; // since round N, a line within this of the models stays on the scale; further off it is marked at the edge
const BM_SPAN_KEY = "aw-bench-span"; // the reader's choice of span, kept in this browser: "since" | "all"
let bmSpanMem = null; // the same choice when the browser keeps nothing

/** a merged model of the benchmark file: kind "merged" (or none given) */
const mergedModel = (m) => m && (m.kind === "merged" || m.kind === undefined || m.kind === null) && isNum(m.round) && isNum(m.score);
const whole = (f) => fmtPct(f, 0);

/** The finding from the average (core.benchmarks.models, as the board's row reads it): the first merged model of these
 *  rounds against the latest; "no measurable change" when they are within twice their combined standard error. null without a model. */
function benchFinding(core, R = null) {
  const bm = obj(core?.benchmarks);
  const first = arr(core?.rounds).filter((r) => r && isNum(r.round)).reduce((m, r) => Math.min(m, r.round), Infinity);
  const latest = num(core?.meta?.latest_round) ?? Infinity;
  // over the reader's range (R: range.js shownRounds): the merged models crowned in it, from the first to the latest
  const models = arr(bm.models).filter((m) => mergedModel(m) && m.round <= latest && (!R || R.has(m.round))).sort((a, b) => a.round - b.round);
  if (!models.length) return null;
  const a = R ? models[0] : models.find((m) => m.round >= first) || models[0];
  const b = models[models.length - 1];
  const n = arr(bm.benchmarks).length;
  const avg = n ? `the average of ${n === 6 ? "six" : fmtInt(n)} published benchmarks` : "the average of the published benchmarks";
  if (a === b) return { a, b, reading: `${pct1(b.score)} after round ${b.round}`, summary: `${pct1(b.score)} after round ${b.round}`, context: `${cap1(avg)}, for the only merged model of these rounds.` };
  const d = b.score - a.score;
  const se = Math.sqrt((num(a.se) ?? 0) ** 2 + (num(b.se) ?? 0) ** 2);
  const flat = Math.abs(d) <= 2 * se;
  // "no measurable change", not "flat": two models can be 2 points apart and still within twice the standard error
  const move = flat ? "No measurable change" : `${d > 0 ? "Up" : "Down"} ${fmtNum(Math.abs(d) * 100, 1)} points`;
  const within = se > 0 ? (flat ? "; the change is within twice its standard error" : "; the change is more than twice its standard error") : "";
  return {
    a,
    b,
    reading: `${move} since round ${a.round}: ${pct1(a.score)} then ${pct1(b.score)}`,
    summary: `${move.charAt(0).toLowerCase()}${move.slice(1)} since round ${a.round}: ${pct1(a.score)} → ${pct1(b.score)}`,
    context: `${cap1(avg)}, for the first merged model of these rounds and the latest (round ${b.round})${within}.`,
  };
}

/** the benchmark series the figure draws: those with a merged point or a line, the six of the average first */
function benchSeries(core) {
  const xs = arr(core?.benchmarks?.series).filter((s) => s && typeof s.label === "string");
  const clean = xs.map((s) => ({
    id: String(s.id ?? s.label),
    label: s.label,
    inAvg: s.in_avg === true,
    questions: num(s.questions),
    launch: isNum(s.launch?.score) ? { label: s.launch.label || "Launch model", score: s.launch.score, se: num(s.launch.se) } : null,
    reference: isNum(s.reference?.score) ? { label: s.reference.label || "Reference model", score: s.reference.score, se: num(s.reference.se) } : null,
    points: arr(s.points).filter((p) => p && isNum(p.round) && isNum(p.score)).sort((a, b) => a.round - b.round),
  }));
  const shown = clean.filter((s) => s.points.length || s.launch || s.reference);
  return [...shown.filter((s) => s.inAvg), ...shown.filter((s) => !s.inAvg)];
}

function benchLink(core) {
  const links = obj(core?.meta?.links);
  const url = [links.benchmarks, links.benchmark, links.home].find((u) => typeof u === "string" && /^https?:\/\//.test(u));
  if (!url) return null;
  const a = goLink("The benchmark table on affine.io", url);
  a.target = "_blank";
  a.rel = "noopener";
  return a;
}

function benchTable(series) {
  const rows = [];
  for (const s of series) {
    if (s.launch) rows.push({ s, who: "Launch model", ...s.launch, round: null });
    if (s.reference) rows.push({ s, who: s.reference.label, ...s.reference, round: null });
    for (const p of [...s.points].reverse()) rows.push({ s, who: `Merged after round ${p.round}${isNum(p.uid) ? `, uid ${p.uid}` : ""}`, score: p.score, se: num(p.se), round: p.round });
  }
  return table({
    id: null,
    columns: [
      { key: "bench", label: "Benchmark", get: (r) => r.s.label },
      { key: "who", label: "Model" },
      { key: "score", label: "Score, %", num: true, sortable: false, format: (v) => fmtNum(v * 100, 1) },
      { key: "se", label: "Standard error, points", num: true, sortable: false, format: (v) => (v === null ? "n/a" : fmtNum(v * 100, 1)) },
    ],
    rows,
    limit: 40,
  });
}

/** the span of the panels: "since" (from the first merged model of these rounds, the one the reading names) or "all" */
function benchSpan() {
  if (bmSpanMem) return bmSpanMem;
  try {
    const v = localStorage.getItem(BM_SPAN_KEY);
    if (v === "since" || v === "all") return v;
  } catch {
    // no storage in this browser: the default
  }
  return "since";
}

function keepSpan(v) {
  bmSpanMem = v;
  try {
    localStorage.setItem(BM_SPAN_KEY, v);
  } catch {
    // kept for this page only
  }
}

/** a series has something to show since round n: at least two merged models from that round on */
const runSince = (s, n) => s.points.filter((p) => p.round >= n).length >= 2;

/** the line that stands for the benchmarks with nothing to show since round N, and the way to see them */
/** with the range picker: the benchmarks outside the average that no model crowned in the range ran, in one line */
function benchNotIn(rest, R) {
  const p = note(`Not run on a model crowned in ${R.text}: ${list(rest.map((s) => s.label))}.`);
  p.classList.add("pg-bm-rest");
  return p;
}

function restNote(rest, showAll) {
  const b = el("button", { type: "button", class: "pg-linkbtn" }, "Show all merged models");
  b.addEventListener("click", showAll);
  const p = note([restLine(rest), " ", b]);
  p.classList.add("pg-bm-rest");
  return p;
}

/** "12 other benchmarks were last run on the model merged after round 133 or an earlier one." */
function restLine(rest) {
  const last = rest.map((s) => (s.points.length ? s.points[s.points.length - 1].round : null)).filter(isNum);
  const top = last.length ? Math.max(...last) : null;
  const n = rest.length;
  const what = `${fmtInt(n)} other ${n === 1 ? "benchmark was" : "benchmarks were"}`;
  if (top === null) return `${what} not run on a merged model.`;
  const all = last.length === n && last.every((r) => r === top);
  return `${what} last run on the model merged after round ${top}${all ? "" : " or an earlier one"}.`;
}

function benchFigure(core, ctx, P, R = null) {
  const every = benchSeries(core);
  if (!every.length) return null;
  // over the reader's range: the merged models crowned in it; the launch model and the reference stay as the lines to read
  // them against. Benchmarks outside the average with no model in the range are named in one line, with no panel
  const series = R ? every.map((s) => ({ ...s, points: s.points.filter((q) => R.has(q.round)) })) : every;
  const F = benchFinding(core, R);
  const fig = figure({
    name: "Outside benchmarks, one by one",
    reading: F ? F.reading : null,
    context: F ? F.context : null,
    legend: legendOf(
      [
        { kind: "dot", label: "A merged model" },
        { kind: "dash", label: "Launch model", color: P.ink3 },
        { kind: "line", label: refName(series), color: P.grey },
      ],
      P
    ),
    how: [
      el("p", {}, "The operator runs public maths tests on the launch model and on every merged model. They play no part in crowns. Each panel is one test: a dot per merged model at the round it was merged in, its score as run. The standard error the published file gives for each score is in the table view."),
      el("p", {}, "Every panel has the same rounds across and its own scale up the side, labelled at its ends: the tests differ a lot in level, so compare shapes, not heights. The finding above uses the published average, as the board does. The change beside a panel’s latest score is that test alone: the latest merged model against the one the finding starts from, called a real change only when it is more than twice the standard error of the difference."),
    ],
    width: "full",
  });
  fig.el.classList.add("pg-bm");
  const link = benchLink(core);
  if (link) fig.el.querySelector(".ui-fig-head").append(el("div", { class: "pg-bm-link" }, link));
  // "Since round N" starts at the first merged model the reading names; offered when the average's panels have models since
  // (not with the range picker: the range says which rounds the panels cover)
  const N = F && F.a !== F.b ? F.a.round : null;
  const since = !R && N !== null && series.some((s) => s.inAvg && runSince(s, N));
  const paint = () => {
    if (R && !series.some((s) => s.points.length)) {
      fig.plot.replaceChildren(note(noneIn(R, "No merged model")));
      return;
    }
    const span = since ? benchSpan() : "all";
    const from = R ? R.first : span === "since" ? N : null;
    const shown = R ? series.filter((s) => s.inAvg || s.points.length) : from === null ? series : series.filter((s) => s.inAvg || runSince(s, from));
    const rest = R ? series.filter((s) => !shown.includes(s)) : from === null ? [] : series.filter((s) => !shown.includes(s));
    const parts = [];
    if (since) {
      const sw = seg([{ value: "since", label: `Since round ${N}` }, { value: "all", label: "All merged models" }], span, (v) => {
        keepSpan(v);
        paint();
      }, { label: "Rounds the panels cover" });
      parts.push(el("div", { class: "pg-bm-span" }, sw));
    }
    const panels = [];
    for (const [inAvg, title] of [[true, "In the published average"], [false, "Other benchmarks"]]) {
      const group = shown.filter((s) => s.inAvg === inAvg);
      const summary = !inAvg && rest.length ? (R ? benchNotIn(rest, R) : restNote(rest, () => {
        keepSpan("all");
        paint();
      })) : null;
      if (!group.length && !summary) continue;
      parts.push(el("div", { class: "pg-bm-sub ui-kicker" }, title));
      if (summary) parts.push(summary);
      if (!group.length) continue;
      const grid = el("div", { class: "pg-bm-grid" });
      for (const s of group) {
        const p = benchPanel(s, N);
        grid.append(p.el);
        panels.push({ ...p, s });
      }
      parts.push(grid);
    }
    fig.plot.replaceChildren(...parts);
    if (!panels.length) return;
    const rounds = shown.flatMap((s) => s.points.map((q) => q.round)).filter((r) => from === null || r >= from);
    const x = R ? [R.first, R.last] : rounds.length ? [from ?? Math.min(...rounds), Math.max(...rounds)] : null;
    for (const p of panels) drawBenchPanel(p.plot, p.s, x, 8, from, ctx, P); // no labels at the right edge: one margin for all
  };
  fig.el.append(tableView(() => benchTable(series)));
  return { el: fig.el, draw: paint };
}

/** the key's name of the reference line: "Reference model, Qwen3.5-9B" when every benchmark has the same one */
function refName(series) {
  const names = [...new Set(series.map((s) => s.reference && s.reference.label).filter(Boolean))];
  return names.length === 1 ? `Reference model, ${names[0]}` : "Reference model";
}

/** the launch model's and the reference model's lines of a benchmark, with their labels */
function benchLines(s) {
  return [s.launch && { ...s.launch, kind: "launch", text: `launch ${whole(s.launch.score)}` }, s.reference && { ...s.reference, kind: "ref", text: `${s.reference.label} ${whole(s.reference.score)}` }].filter(Boolean);
}

/** "−5.8 points since round 133: no real change": the latest merged model against the round-N one, on this benchmark alone;
 *  a real change when the difference is more than twice its standard error (no verdict without one) */
function benchChange(s, n) {
  if (!s.inAvg || n === null) return null;
  const a = s.points.find((p) => p.round === n);
  const b = s.points[s.points.length - 1];
  if (!a || !b || b.round <= n) return null;
  const d = b.score - a.score;
  const se = Math.sqrt((num(a.se) ?? 0) ** 2 + (num(b.se) ?? 0) ** 2);
  const verdict = se > 0 ? (Math.abs(d) <= 2 * se ? ": no real change" : ": a real change") : "";
  return `${signed(d * 100, 1)} points since round ${n}${verdict}`;
}

/** one panel: the benchmark's name and its latest merged score as the reading; under it, quietly, its change since round N
 *  and its number of questions; then its plot */
function benchPanel(s, n) {
  const last = s.points[s.points.length - 1] || null;
  const plot = el("div", { class: "pg-bm-plot" });
  const change = benchChange(s, n);
  const head = el(
    "div",
    { class: "pg-bm-head" },
    el("div", { class: "pg-bm-l1" }, el("span", { class: "pg-bm-name" }, s.label), last ? el("span", { class: "pg-bm-dot" }, " · ") : null, last ? el("span", { class: "pg-bm-val" }, pct1(last.score)) : null),
    el("div", { class: "pg-bm-l2" }, change ? el("span", { class: "pg-bm-chg" }, change) : null, s.questions !== null ? el("span", { class: "pg-bm-q" }, plural(s.questions, "question")) : null)
  );
  return { el: el("div", { class: "pg-bm-panel", "data-bench": s.id }, head, plot), plot };
}

function drawBenchPanel(host, s, xdom, labW, from, ctx, P) {
  const lines = benchLines(s);
  const points = from === null ? s.points : s.points.filter((p) => p.round >= from);
  const spread = points.map((p) => p.score);
  // since round N the scale fits the models, so their movement can be read; a line far off them is marked at the edge
  const near = (v) => from === null || !spread.length || (v >= Math.min(...spread) - BM_NEAR && v <= Math.max(...spread) + BM_NEAR);
  const vals = [...spread, ...lines.filter((x) => near(x.score)).map((x) => x.score)];
  let lo = Math.max(0, Math.floor(Math.min(...vals) * 20) / 20);
  let hi = Math.min(1, Math.ceil(Math.max(...vals) * 20) / 20);
  if (hi - lo < 0.1) [lo, hi] = [Math.max(0, hi - 0.1), Math.max(hi, Math.min(1, lo + 0.1))];
  drawPanel(host, {
    x: xdom,
    right: labW,
    y: { lo, hi },
    yLabel: whole,
    dots: points.map((p) => ({ x: p.round, v: p.score, data: p })), // a score as run: no range on an observed value
    join: true,
    refs: lines.map((x) => ({ v: x.score, dash: x.kind === "launch", color: x.kind === "launch" ? P.ink3 : P.grey })),
    label: `${s.label}: the score of each merged model, with the launch model and the reference model`,
    empty: "No merged model has a result yet.",
    tip: (d) => ({
      title: `Round ${d.data.round}${isNum(d.data.uid) ? `, uid ${d.data.uid}` : ""}`,
      sub: s.label,
      groups: [{ rows: [{ label: "Score", text: pct1(d.data.score), color: P.accent, kind: "dot" }, ...lines.map((x) => ({ label: x.kind === "launch" ? "Launch model" : x.label, text: pct1(x.score) }))] }],
      detail: `The model merged after round ${d.data.round}. Click to open round ${d.data.round}.`,
    }),
    open: (d, e) => follow(ctx, { round: d.data.round }, e),
  }, P);
}

/* ================================================================ 4. strong and weak topics */

const TOPIC_ROUNDS = 10; // rounds pooled at each end of the window
const TOPIC_ROW = 28; // px a topic's row takes
const TOPIC_ROW_NARROW = 46; // on a narrow screen: the name and its numbers, then the dots

const answered = (by) => Object.values(obj(by)).some((p) => p && isNum(p.rollouts) && p.rollouts > 0);

/** one topic over some rounds: its passes and answers added up, its questions counted once per round, the Wilson range */
function pooledTopic(rounds, id) {
  let passes = 0;
  let answers = 0;
  let questions = 0;
  for (const r of rounds) {
    const p = r.by[id];
    if (!p || !isNum(p.rollouts) || p.rollouts <= 0) continue;
    passes += isNum(p.passes) ? p.passes : 0;
    answers += p.rollouts;
    questions += isNum(p.questions) ? p.questions : 0;
  }
  const w = wilson(passes, answers);
  return w ? { ...w, passes, answers, questions } : null;
}

/** the model's pass rate by topic in the first and the last rounds of the window, weakest first; null without two rounds */
/** "1 round", "10 rounds" */
const kRounds = (k) => (k === 1 ? "1 round" : `${fmtInt(k)} rounds`);

/** the topics over the judged rounds, or with R (range.js shownRounds) over those of the reader's range: the last k rounds
 *  with results against the first k, k at most TOPIC_ROUNDS and half of them; null with fewer than two */
function topicModel(core, R = null) {
  const t = obj(core?.judge?.topics);
  const rounds = arr(t.rounds).filter((r) => r && isNum(r.round) && (!R || R.has(r.round))).sort((a, b) => a.round - b.round);
  // a round's results by topic: on the same questions where the round has them, else on its whole test
  const used = rounds.map((r) => (answered(r.head_core) ? { round: r.round, same: true, by: obj(r.head_core) } : { round: r.round, same: false, by: obj(r.head) })).filter((r) => answered(r.by));
  if (used.length < 2) return null;
  const k = Math.min(TOPIC_ROUNDS, Math.floor(used.length / 2));
  const first = used.slice(0, k);
  const last = used.slice(-k);
  const ids = arr(t.order).length ? arr(t.order) : [...new Set(used.flatMap((r) => Object.keys(r.by)))];
  const name = (id) => (typeof obj(t.labels)[id] === "string" ? t.labels[id] : cap1(String(id).replace(/_/g, " ")));
  const rows = ids.map((id) => ({ id, name: name(id), last: pooledTopic(last, id), first: pooledTopic(first, id) })).filter((r) => r.last);
  rows.sort((a, b) => a.last.value - b.last.value || a.name.localeCompare(b.name));
  const both = [...first, ...last];
  return { rows, k, first, last, same: both.filter((r) => r.same).length, total: both.length, coreSize: num(t.core_size), tagged: num(t.tagged), catalog: num(t.catalog) };
}

const spanOf = (rs) => (rs.length === 1 ? `round ${rs[0].round}` : `rounds ${rs[0].round} to ${rs[rs.length - 1].round}`);

/** what "the same questions" means here, in one sentence */
function sameWords(T) {
  const set = T.coreSize ? `the ${fmtInt(T.coreSize)} in the pool in every round of the window` : "those in the pool in every round of the window";
  if (T.same === T.total) return `On the same questions: ${set}, so a change of pool does not move a rate.`;
  if (T.same === 0) return "On each round’s whole test: these rounds have no results on the same questions, so a change of pool can move a rate.";
  return `On the same questions (${set}) in ${fmtInt(T.same)} of these ${fmtInt(T.total)} rounds, and on the whole test in the others.`;
}

function topicHow(T) {
  const tagged = T.tagged !== null && T.catalog !== null ? ` (${fmtInt(T.tagged)} of ${fmtInt(T.catalog)} questions are tagged)` : "";
  return [
    el("p", {}, `A classifier tags each question with one topic${tagged}. For each topic, the defending model’s passes and answers are added up over the last ${kRounds(T.k)} with results (${spanOf(T.last)}) and over the first ${T.k} (${spanOf(T.first)}); the dot is the share of those answers that passed.`),
    el("p", {}, `${sameWords(T)} A question drawn in several rounds counts once in each. The rate pools the answers of these rounds to speak of the model in general, so it carries a range: a 95% Wilson interval on the pooled answers, which treats every answer as independent, so the true range is somewhat wider.`),
  ];
}

function topicsFigure(core, P, R = null) {
  const T = topicModel(core, R);
  if ((!T || !T.rows.length) && R) return { el: note(`Too few rounds with topic results in ${R.text} to compare: it takes two.`) };
  if (!T || !T.rows.length) return null;
  const weak = T.rows[0];
  const fig = figure({
    name: "Strong and weak topics",
    reading: `${weak.name} ${pct1(weak.last.value)}`,
    context: sameWords(T),
    legend: legendOf([{ kind: "dot-range", label: `Last ${kRounds(T.k)}, with its 95% range` }, { kind: "dot-first", label: `First ${kRounds(T.k)}` }], P),
    how: topicHow(T),
    width: HIST,
  });
  fig.el.classList.add("pg-topics");
  fig.el.append(tableView(() => topicTable(T)));
  return { el: fig.el, draw: () => drawTopics(fig.plot, T, P) };
}

function topicTable(T) {
  const k = T.k;
  return table({
    id: "progress-topics",
    columns: [
      { key: "name", label: "Topic" },
      { key: "last", label: `Last ${kRounds(k)}, %`, num: true, get: (r) => r.last.value, format: (v) => fmtNum(v * 100, 1) },
      { key: "range", label: "95% range", get: (r) => rangeText(r.last.lo, r.last.hi) },
      { key: "first", label: `First ${kRounds(k)}, %`, num: true, get: (r) => r.first?.value ?? null, format: (v) => (v === null ? "n/a" : fmtNum(v * 100, 1)) },
      { key: "change", label: "Change, points", num: true, get: (r) => (r.first ? r.last.value - r.first.value : null), format: (v) => (v === null ? "n/a" : pts(v)) },
      { key: "questions", label: "Questions", num: true, title: `In the last ${kRounds(k)}, counted once in each round they were drawn in`, get: (r) => r.last.questions, format: (v) => fmtInt(v) },
      { key: "answers", label: "Answers", num: true, get: (r) => r.last.answers, format: (v) => fmtInt(v) },
    ],
    rows: T.rows,
  });
}

function topicTip(r, T, P) {
  const k = T.k;
  const rows = [{ label: `Last ${kRounds(k)}`, text: `${pct1(r.last.value)} (${rangeText(r.last.lo, r.last.hi)})`, color: P.accent, kind: "dot" }];
  if (r.first) {
    rows.push({ label: `First ${kRounds(k)}`, text: `${pct1(r.first.value)} (${rangeText(r.first.lo, r.first.hi)})`, color: P.grey, kind: "dot" });
    rows.push({ label: "Change", text: `${pts(r.last.value - r.first.value)} points` });
  }
  rows.push({ label: "Questions", text: `${fmtInt(r.last.questions)}, ${fmtInt(r.last.answers)} answers` });
  return { title: r.name, sub: `${spanOf(T.last)}, against ${spanOf(T.first)}`, groups: [{ rows }] };
}

/** the shared axis: whole 5 points around every range and first dot, at least 10 points wide */
function topicScale(T) {
  const xs = T.rows.flatMap((r) => [r.last.lo, r.last.hi, ...(r.first ? [r.first.value] : [])]);
  let lo = Math.floor(Math.min(...xs) * 20) / 20;
  let hi = Math.ceil(Math.max(...xs) * 20) / 20;
  if (hi - lo < 0.1) {
    const mid = (lo + hi) / 2;
    lo = Math.max(0, Math.floor((mid - 0.05) * 20) / 20);
    hi = Math.min(1, lo + 0.1);
  }
  const step = hi - lo > 0.3 ? 0.1 : 0.05;
  return { lo, hi, step };
}

function drawTopics(host, T, P) {
  const W = widthOf(host, HIST);
  const narrow = W < NARROW;
  const rowH = narrow ? TOPIC_ROW_NARROW : TOPIC_ROW;
  const top = 4;
  const B = top + T.rows.length * rowH;
  const H = B + 46;
  const { svg, g } = frame(host, W, H, "The model’s pass rate by topic in the last rounds, with its 95% range, against the first rounds");
  const qText = (r) => `${fmtInt(r.last.questions)} questions`;
  const labW = narrow ? 0 : Math.max(...T.rows.map((r) => textW(svg, r.name, "t2"))) + 16;
  const rateW = Math.max(...T.rows.map((r) => textW(svg, pct1(r.last.value), "tv")));
  const qW = Math.max(...T.rows.map((r) => textW(svg, qText(r))));
  const R = narrow ? W - 6 : W - (12 + rateW + 8 + qW);
  const L = narrow ? 6 : labW;
  const S = topicScale(T);
  const sx = d3.scaleLinear([S.lo, S.hi], [L, R]);

  for (let v = S.lo; v <= S.hi + 1e-9; v += S.step) {
    line(g.grid, sx(v), top, sx(v), B, P.grid);
    line(g.grid, sx(v), B, sx(v), B + 4, P.axis);
    text(g.labels, sx(v), B + 18, `${Math.round(v * 100)}%`, { anchor: "middle" });
  }
  line(g.grid, L, B, R, B, P.axis);
  text(g.labels, R, B + 36, "Pass rate", { anchor: "end" });

  const hl = svgEl("rect", { x: 0, width: W, height: rowH, fill: P.ink, opacity: 0.04, visibility: "hidden", "pointer-events": "none" });
  g.grid.prepend(hl);
  T.rows.forEach((r, i) => {
    const y0 = top + i * rowH;
    const yc = narrow ? y0 + 31 : y0 + rowH / 2;
    const yt = narrow ? y0 + 14 : yc + 4; // the baseline of the row's words
    const mg = g.marks.appendChild(svgEl("g", { "data-topic": r.id }));
    mg.append(svgEl("rect", { x: sx(r.last.lo), y: yc - 4, width: Math.max(2, sx(r.last.hi) - sx(r.last.lo)), height: 8, rx: 4, fill: P.accent, "fill-opacity": RANGE_OPACITY }));
    if (r.first) {
      mg.append(svgEl("line", { x1: sx(r.first.value), x2: sx(r.last.value), y1: yc, y2: yc, stroke: P.grey, "stroke-width": 1.5 }));
      mg.append(svgEl("circle", { cx: sx(r.first.value), cy: yc, r: 3 + RING, fill: P.surface }), svgEl("circle", { cx: sx(r.first.value), cy: yc, r: 3, fill: P.grey }));
    }
    dotMark(mg, sx(r.last.value), yc, P, false);
    text(g.labels, narrow ? 0 : 0, yt, r.name, { cls: "t2" });
    const nums = text(g.labels, narrow ? W : R + 12, yt, "", { anchor: narrow ? "end" : "start" });
    nums.append(svgEl("tspan", { class: "tv" }, pct1(r.last.value)), svgEl("tspan", { dx: 8 }, qText(r)));
    const hit = svgEl("rect", { x: 0, y: y0, width: W, height: rowH, fill: "transparent" });
    hit.addEventListener("pointermove", (e) => {
      hl.setAttribute("y", y0);
      hl.setAttribute("visibility", "visible");
      tip.show(topicTip(r, T, P), e.clientX, e.clientY);
    });
    hit.addEventListener("pointerleave", () => {
      hl.setAttribute("visibility", "hidden");
      tip.hide();
    });
    g.hit.append(hit);
  });
  return svg;
}

/* ================================================================ 5. why the model fails questions still in use: the data */

const NOT_EXPLAINED = "unexplained";
const CAUSE_ORDER = ["key_wrong", "ambiguous", "needs_figure", "ran_out_of_length", "no_answer", "format_mismatch", "slip", "misread", "wrong_method", "gave_up", "model_wrong", "too_hard", NOT_EXPLAINED];
const CAUSE_GROUPS = [["question", "The question"], ["model", "The model"], ["neither", "Neither"]];
const SOURCES = [["miner", "Miner-submitted"], ["original", "Original pool"], ["screened", "Screened imports"]];
const SHORT_TOPIC = { probability_statistics: "Probability", calculus_analysis: "Calculus", logic_other: "Logic, other" }; // column heads
const LIST_MAX = 20; // questions a cause opens
const FAIL = { removed: false, by: "topic", open: null }; // the reader's choices; module state, so a redraw keeps them

/** how the data names, groups and finds each cause (failures.cause_label, cause_group, cause_method) */
function causeInfo(F) {
  const g = obj(F.cause_group);
  const m = obj(F.cause_method);
  const l = obj(F.cause_label);
  return {
    group: (c) => (c === NOT_EXPLAINED ? "unknown" : typeof g[c] === "string" ? g[c] : "model"),
    method: (c) => (c === NOT_EXPLAINED ? "none" : typeof m[c] === "string" ? m[c] : "judged"),
    label: (c) => (typeof l[c] === "string" && l[c] ? l[c] : cap1(String(c).replace(/_/g, " "))),
  };
}

/** The parts of an estimate the figure reads, the same at the top of core.judge.failures (the whole population) and in
 *  failures.in_use (the questions in use): n, population (the questions a judge reads a sample of), sampled, sample_note,
 *  estimate (cause -> { value, lo, hi }: a share of n with its 95% range; lo = hi for a cause counted on every question),
 *  estimate_count, by_topic_est and by_group_est (topic or source -> cause -> estimated count); in_use also as_of_round and
 *  text_flags ({ ambiguous, needs_figure }: the classifier's flags, which are not causes there). null when it has no estimate. */
function estimateOf(x) {
  const e = obj(x);
  const est = obj(e.estimate);
  if (!isNum(e.n) || e.n <= 0 || !Object.keys(est).length) return null;
  return {
    n: e.n,
    population: num(e.population),
    sampled: num(e.sampled),
    note: typeof e.sample_note === "string" ? e.sample_note : "",
    estimate: est,
    count: obj(e.estimate_count),
    byTopic: obj(e.by_topic_est),
    byGroup: obj(e.by_group_est),
    asOfRound: num(e.as_of_round),
    textFlags: e.text_flags && typeof e.text_flags === "object" ? obj(e.text_flags) : null,
  };
}

const judgedRow = (q) => q && (q.cause_source === "judge" || q.cause_source === "judges");

/** How a cause is known, as a quiet word after its label. A judged cause says "both judges" only when every row of it the
 *  data lists rests on both judges' agreement (the key check); one judge's reading is never presented as settled. */
function howKnown(F, info, cause) {
  const m = info.method(cause);
  if (m === "mechanical") return "counted";
  if (m === "none") return "";
  const rows = arr(F.questions).filter((q) => judgedRow(q) && q.cause === cause);
  const both = rows.length
    ? rows.every((q) => q.cause_source === "judges" && (!q.key_check || q.key_check.status === "agreed"))
    : m === "classifier" || cause === "key_wrong"; // with no row listed: the causes the pipeline counts only when both agree
  return both ? "sampled, both judges" : "sampled, one judge";
}

/** a judged cause that shares its id with a classifier flag gets a label that cannot be taken for the flag */
function rowLabel(info, cause) {
  if (info.method(cause) === "classifier" && cause === "ambiguous") return "Question is unclear";
  return info.label(cause);
}

const ranged = (lo, hi) => lo !== null && hi !== null && hi > lo;

/** the rows of the chart in their order: grouped (the question, the model, neither, any other), the not explained last */
function orderRows(rows) {
  const at = (c) => (CAUSE_ORDER.includes(c) ? CAUSE_ORDER.indexOf(c) : CAUSE_ORDER.length);
  const known = (g) => CAUSE_GROUPS.findIndex(([id]) => id === g);
  const gi = (r) => (r.cause === NOT_EXPLAINED ? CAUSE_GROUPS.length + 1 : known(r.group) < 0 ? CAUSE_GROUPS.length : known(r.group));
  return rows.filter((r) => r.count > 0 || r.value > 0).sort((a, b) => gi(a) - gi(b) || at(a.cause) - at(b.cause) || a.cause.localeCompare(b.cause));
}

/** one table of shaded cells: for each column (a topic or a source), each cause's share of its questions */
function cellTable(by, ids, fold) {
  const cols = [];
  for (const id of ids) {
    const m = { ...obj(by[id]) };
    fold(m);
    const total = Object.values(m).reduce((s, v) => s + (isNum(v) ? v : 0), 0);
    if (total > 0) cols.push({ id, m, total });
  }
  return cols.length ? { cols, at: (cause, col) => ({ count: isNum(col.m[cause]) ? col.m[cause] : 0, share: (isNum(col.m[cause]) ? col.m[cause] : 0) / col.total }) } : null;
}

/** the column ids of the cells: the topics in the data's order (questions with no topic are not a column), or the sources */
function cellIds(core, by, kind) {
  if (kind === "source") return SOURCES.map(([id]) => id).filter((id) => id in by);
  const order = arr(core?.judge?.topics?.order);
  return [...order.filter((id) => id in by), ...Object.keys(by).filter((id) => !order.includes(id) && id !== "untagged").sort()];
}

/** An estimate drawn as the chart: every cause with its share of n and its range. Over the whole population (scope "all")
 *  the classifier's two flags are causes in the data; here they join the not explained, as in the estimate for the questions
 *  in use, so the two views read alike, and their counts go to the line under the chart. */
function estimateView(core, F, info, E, scope) {
  const flags = {};
  const fold = (m) => {
    for (const c of Object.keys(m)) {
      if (scope === "all" && info.method(c) === "classifier") {
        m[NOT_EXPLAINED] = (isNum(m[NOT_EXPLAINED]) ? m[NOT_EXPLAINED] : 0) + (isNum(m[c]) ? m[c] : 0);
        delete m[c];
      }
    }
  };
  const rows = [];
  let lump = null;
  for (const [cause, iv] of Object.entries(E.estimate)) {
    if (!iv || !isNum(iv.value)) continue;
    const count = isNum(E.count[cause]) ? E.count[cause] : iv.value * E.n;
    const lo = num(iv.lo);
    const hi = num(iv.hi);
    if (scope === "all" && info.method(cause) === "classifier") {
      flags[cause] = { count, ranged: ranged(lo, hi) };
      lump = lump || { value: 0, lo: 0, hi: 0, count: 0 };
      lump.value += iv.value;
      lump.lo += lo ?? iv.value;
      lump.hi += hi ?? iv.value;
      lump.count += count;
      continue;
    }
    rows.push({ cause, value: iv.value, lo, hi, count, exact: !ranged(lo, hi) });
  }
  if (lump) {
    let u = rows.find((r) => r.cause === NOT_EXPLAINED);
    if (!u) rows.push((u = { cause: NOT_EXPLAINED, value: 0, lo: 0, hi: 0, count: 0, exact: false }));
    u.lo = (u.lo ?? u.value) + lump.lo;
    u.hi = (u.hi ?? u.value) + lump.hi;
    u.value += lump.value;
    u.count += lump.count;
    u.exact = false;
  }
  for (const r of rows) Object.assign(r, { label: rowLabel(info, r.cause), group: info.group(r.cause), how: howKnown(F, info, r.cause) });
  const cells = {
    topic: cellTable(E.byTopic, cellIds(core, E.byTopic, "topic"), fold),
    source: cellTable(E.byGroup, cellIds(core, E.byGroup, "source"), fold),
  };
  return { kind: "estimate", scope, E, n: E.n, rows: orderRows(rows), cells, flags };
}

const countBy = (xs, key) => xs.reduce((m, x) => ((m[key(x)] = (m[key(x)] || 0) + 1), m), {});

/** Without an estimate for the questions in use: the judged sample's questions that are in use now (readings.questionState),
 *  counted as they are, not scaled up. A question whose state is not known is left out and counted. */
function observedView(core, F, info) {
  const sample = arr(F.questions).filter((q) => q && typeof q.qid === "string" && q.in_sample === true && (judgedRow(q) || q.cause_source === "none"));
  if (!sample.length) return null;
  const states = sample.map((q) => questionState(core, q.qid));
  const inUse = sample.filter((q, i) => states[i] === "in use");
  const D = inUse.length;
  const counts = countBy(inUse, (q) => q.cause);
  const rows = Object.entries(counts).map(([cause, c]) => ({ cause, value: c / D, lo: null, hi: null, count: c, exact: true, label: rowLabel(info, cause), group: info.group(cause), how: howKnown(F, info, cause) }));
  const tally = (key) => {
    const by = {};
    for (const q of inUse) {
      const k = key(q);
      by[k] = by[k] || {};
      by[k][q.cause] = (by[k][q.cause] || 0) + 1;
    }
    return by;
  };
  const byTopic = tally((q) => q.topic || "untagged");
  const byGroup = tally((q) => q.group || "screened");
  const cells = { topic: cellTable(byTopic, cellIds(core, byTopic, "topic"), () => {}), source: cellTable(byGroup, cellIds(core, byGroup, "source"), () => {}) };
  return { kind: "observed", scope: "use", n: D, sample: sample.length, unknown: states.filter((s) => !s).length, rows: orderRows(rows), cells, flags: {} };
}

/** Old data with no estimate at all: the counts as published (a judged cause where a judge read an answer), not scaled up. */
function countsView(core, F, info) {
  const by = obj(F.by_cause);
  if (!Object.keys(by).length) return null;
  return estimateView(core, F, info, { n: F.n, population: null, sampled: null, note: "", estimate: Object.fromEntries(Object.entries(by).filter(([, v]) => isNum(v)).map(([c, v]) => [c, { value: v / F.n, lo: null, hi: null }])), count: by, byTopic: Object.fromEntries(Object.entries(obj(F.by_topic)).map(([k, g]) => [k, obj(g?.by_cause)])), byGroup: Object.fromEntries(Object.entries(obj(F.by_group)).map(([k, g]) => [k, obj(g?.by_cause)])), asOfRound: null, textFlags: null }, "all");
}

/* ---- the classifier's reading of every question in use (failures.jev), corrected on the judges' sample */

const CLASSIFIER_NONE = "none"; // the classifier's class for an answer it named no cause for

/** a cause of the classifier's data as the figure names it: its "none" is the not explained */
const jevCause = (c) => (c === CLASSIFIER_NONE ? NOT_EXPLAINED : c);

/** The correction of failures.jev applied to any counts of the classifier's own causes (a topic's, a source's): each cause's
 *  count spread over the judge's causes in the proportions of calibration.confusion (the classifier's cause -> the judge's ->
 *  questions); a cause with no calibration question keeps its own, as affinewatch/judge/jevscan.py adjusted does for all. */
function corrected(counts, confusion) {
  const out = {};
  const add = (c, v) => (out[jevCause(c)] = (out[jevCause(c)] || 0) + v);
  for (const [j, N] of Object.entries(obj(counts))) {
    if (!isNum(N) || N <= 0) continue;
    const row = obj(confusion[j]);
    const n = Object.values(row).reduce((t, v) => t + (isNum(v) ? v : 0), 0);
    if (!(n > 0)) {
      add(j, N);
      continue;
    }
    for (const [c, k] of Object.entries(row)) if (isNum(k) && k > 0) add(c, (N * k) / n);
  }
  return out;
}

/** failures.jev (affinewatch/judge/schema.py JevCauses): { model, as_of_round, n (questions in use the model keeps failing),
 *  classified (those the classifier read), by_topic, by_group (its own causes), calibration { n, agreement { value, lo, hi },
 *  confusion, per_cause { precision, recall } }, adjusted (cause -> share of classified with its 95% range), adjusted_count }.
 *  The bars are its adjusted shares; null without it, or without an adjusted cause: the figure is then as without it. */
function jevView(core, F, info) {
  const J = F.jev && typeof F.jev === "object" ? F.jev : null;
  const classified = num(J?.classified);
  if (!J || !(classified > 0)) return null;
  const counts = obj(J.adjusted_count);
  const by = new Map();
  for (const [c, iv] of Object.entries(obj(J.adjusted))) {
    if (!iv || !isNum(iv.value)) continue;
    const cause = jevCause(c);
    const lo = num(iv.lo);
    const hi = num(iv.hi);
    const r = by.get(cause) || { cause, value: 0, lo: 0, hi: 0, count: 0, exact: false };
    r.value += iv.value;
    r.lo += lo ?? iv.value;
    r.hi += hi ?? iv.value;
    r.count += isNum(counts[c]) ? counts[c] : iv.value * classified;
    by.set(cause, r);
  }
  const rows = [...by.values()].map((r) => ({ ...r, label: rowLabel(info, r.cause), group: info.group(r.cause), how: "" }));
  if (!rows.some((r) => r.value > 0 || r.count > 0)) return null;
  const confusion = obj(J.calibration?.confusion);
  const fix = (x) => Object.fromEntries(Object.entries(obj(x)).map(([k, m]) => [k, corrected(m, confusion)]));
  const byTopic = fix(J.by_topic);
  const byGroup = fix(J.by_group);
  const cells = { topic: cellTable(byTopic, cellIds(core, byTopic, "topic"), () => {}), source: cellTable(byGroup, cellIds(core, byGroup, "source"), () => {}) };
  return { kind: "jev", scope: "use", J, n: classified, inUse: num(J.n), asOfRound: num(J.as_of_round), rows: orderRows(rows), cells, flags: {} };
}

function failModel(core) {
  const F = obj(core?.judge?.failures);
  if (!isNum(F.n) || F.n <= 0) return null;
  const info = causeInfo(F);
  const inUse = estimateOf(F.in_use);
  const top = estimateOf(F);
  const use = inUse ? estimateView(core, F, info, inUse, "use") : observedView(core, F, info);
  const all = top ? estimateView(core, F, info, top, "all") : countsView(core, F, info);
  if (all && !top) all.kind = "counts";
  const jev = jevView(core, F, info);
  return use || all || jev ? { core, F, info, use, all, jev } : null;
}

/* ================================================================ 5. why the model fails questions still in use: the figure */

const FAIL_NAME = "Why the model fails questions still in use";
const FAIL_W = 720; // px: a table-figure, a bar and a row of squares per cause, so wider than a plain chart
const CELLS_MIN = 600; // px: narrower than this, the squares are left to the table view
const FAIL_ROW = 36; // px: a cause, its name and under it how it is known
const FAIL_ROW_NARROW = 42; // narrow: the name and the numbers, then the bar and how it is known
const FAIL_HEAD = 30; // a group's heading
const FAIL_GAP = 10; // before the not explained
const CELL = 16; // a shaded square
const CELL_PITCH = 22;

const lcFirst = (s) => s.charAt(0).toLowerCase() + s.slice(1);
const groupName = (g) => (CAUSE_GROUPS.find(([id]) => id === g) || [null, g && g !== "unknown" ? cap1(String(g)) : ""])[1];
const STATE_WORD = { "in use": "In use", withdrawn: "Removed", retired: "Retired" };

/** an extrapolated view: the sampled estimate, or the classifier's corrected shares */
const estimated = (V) => V.kind === "estimate" || V.kind === "jev";

/** the number of questions behind a row: exact for a count, "about" for an extrapolation */
const failCount = (V, r) => `${estimated(V) && !r.exact ? "about " : ""}${fmtInt(Math.round(r.count))}`;

/** the reading: the largest explained cause and its share (the not explained is never the reading) */
function failReading(V) {
  const ex = V.rows.filter((r) => r.cause !== NOT_EXPLAINED && r.value > 0);
  if (!ex.length) return null;
  const best = Math.max(...ex.map((r) => r.value));
  const top = ex.filter((r) => best - r.value < 1e-9);
  if (top.length === 1) return `${top[0].label} ${share(best)}`;
  if (top.length === 2) return `${top[0].label} and ${lcFirst(top[1].label)}, ${share(best)} each`;
  return `${fmtInt(top.length)} causes at ${share(best)} each`;
}

/** the context: what the population is and how its causes are known, the sample first */
function failContext(M, V) {
  if (V.kind === "observed") {
    if (V.n > 0) return `Observed in the judged sample: ${plural(V.n, "question")} still in use. Not extrapolated.`;
    return V.unknown ? `The pool state of the ${plural(V.sample, "sampled question")} is not known in this build, so the ones still in use cannot be told apart.` : "No question of the judged sample is still in use.";
  }
  // the whole population has no classifier counterpart: the classifier read questions in use only
  const only = M.jev && V.scope === "all" ? " The text classifier read questions in use only, so this is the judges’ sample alone." : "";
  if (V.kind === "counts") return `Counts as published for all ${fmtInt(V.n)} questions the model keeps failing, removed ones included: a judged cause only where a judge read an answer. Not extrapolated.${only}`;
  if (V.kind === "jev") {
    const pool = `questions the model keeps failing that are in the pool${V.asOfRound !== null ? ` as of round ${V.asOfRound}` : ""}`;
    const read =
      V.inUse !== null && V.n < V.inUse
        ? `${fmtInt(V.n)} of the ${fmtInt(V.inUse)} ${pool} were read by a text classifier; the rest have no stored failing answer.`
        : `Every one of the ${fmtInt(V.n)} ${pool} was read by a text classifier.`;
    return `${read} Its causes are corrected on the judges’ sample.`;
  }
  const E = V.E;
  const sampled = E.sampled !== null && E.population !== null ? `Sampled ${fmtInt(E.sampled)} of ${fmtInt(E.population)} and extrapolated` : "Extrapolated from a sample";
  if (V.scope === "use") return `${sampled} to the ${fmtInt(E.n)} questions the model keeps failing that are in the pool${E.asOfRound !== null ? ` as of round ${E.asOfRound}` : ""}.`;
  const never = isNum(M.F.never_passed) ? `; ${fmtInt(M.F.never_passed)} it has never passed` : "";
  return `${sampled} to all ${fmtInt(E.n)} questions the model keeps failing, removed ones included${never}.${only}`;
}

/** the classifier's flags on the wording, in one line: never a cause, never a bar */
function flagsLine(M, V) {
  const src = V.kind === "jev" ? M.use : V; // the classifier's view takes the flags of the sampled estimate for the questions in use
  const own = src && src.kind === "estimate" && src.scope === "use" && src.E.textFlags;
  let a = 0;
  let f = 0;
  let ra = false;
  let rf = false;
  if (own) {
    a = num(src.E.textFlags.ambiguous) ?? 0;
    f = num(src.E.textFlags.needs_figure) ?? 0;
  } else {
    const fl = V.scope === "all" ? V.flags : obj(M.all?.flags); // known for the whole population only
    a = num(fl.ambiguous?.count) ?? 0;
    f = num(fl.needs_figure?.count) ?? 0;
    ra = !!fl.ambiguous?.ranged;
    rf = !!fl.needs_figure?.ranged;
  }
  if (!(a > 0) && !(f > 0)) return null;
  const n = (x, about) => `${about ? "about " : ""}${fmtInt(Math.round(x))}`;
  const removed = own ? "" : ", removed questions included";
  const who = ra || rf ? "by the classifier or, in the sample, by both judges" : "by the classifier";
  const s = a > 0 ? `Wording flagged as unclear ${who}${removed}: ${n(a, ra)} questions${f > 0 ? `; ${n(f, rf)} more need a figure` : ""}.` : `Questions flagged as needing a figure ${who}${removed}: ${n(f, rf)}.`;
  const tail = V.kind === "jev" ? " The flag is not a cause: those questions are in the bars like any other." : V.kind === "observed" ? " The classifier’s flag is not a cause." : " They are among the not-explained ones: the classifier’s flag is not a cause.";
  return `${s}${tail}`;
}

/** the counted causes for the whole population, when the bars cannot hold them (no estimate for the questions in use) */
function countedLine(M) {
  const rows = arr(M.all?.rows).filter((r) => M.info.method(r.cause) === "mechanical" && r.count > 0);
  if (!rows.length) return null;
  return `Counted on all ${fmtInt(M.F.n)}, removed questions included: ${list(rows.map((r) => `${lcFirst(r.label)} ${fmtInt(Math.round(r.count))}`))}.`;
}

/** the classifier against the judges' sample, in one line: how often the two give the same cause */
function jevCheck(V) {
  const c = obj(V.J?.calibration);
  const a = obj(c.agreement);
  if (!isNum(c.n) || c.n <= 0 || !isNum(a.value)) return null;
  const range = isNum(a.lo) && isNum(a.hi) ? ` (${share(a.lo)} to ${share(a.hi)})` : "";
  return `Checked against the judges’ sample: they give the same cause on ${share(a.value)} of ${plural(c.n, "question")}${range}.`;
}

/** the lines under the chart; the classifier's line opens its examples */
function failNotes(M, V, open) {
  const out = [];
  if (V.kind === "jev") {
    const c = jevCheck(V);
    if (c) out.push(el("p", { class: "ui-note pg-fail-check" }, c));
  }
  if (V.kind === "observed") {
    const c = countedLine(M);
    if (c) out.push(note(c));
  }
  const fl = flagsLine(M, V);
  if (fl) {
    const b = el("button", { type: "button", class: "pg-linkbtn", "aria-expanded": String(FAIL.open === "flags") }, FAIL.open === "flags" ? "Hide them" : "List them");
    b.addEventListener("click", () => open("flags"));
    out.push(note([fl, " ", b]));
  }
  if (V.kind === "observed" && V.n > 0 && V.unknown > 0) out.push(note(`The pool state of ${plural(V.unknown, "sampled question")} is not known; ${V.unknown === 1 ? "it is" : "they are"} left out.`));
  return out;
}

/** the causes of the confusion table in the order of the bars, the classifier's "none" last */
function causeOrder(ids) {
  const at = (c) => (c === CLASSIFIER_NONE ? CAUSE_ORDER.length + 1 : CAUSE_ORDER.includes(c) ? CAUSE_ORDER.indexOf(c) : CAUSE_ORDER.length);
  return [...ids].sort((a, b) => at(a) - at(b) || a.localeCompare(b));
}

/** The classifier against the judge on the questions both read: its cause by rows, the judge's by columns, counts (the
 *  diagonal, where they agree, in normal ink, the rest dimmed), and per cause how often the judge agrees (precision) and how
 *  many of the judge's the classifier finds (recall). null without a calibration. */
function confusionTable(M, J) {
  const conf = obj(J.calibration?.confusion);
  const per = obj(J.calibration?.per_cause);
  const judge = causeOrder(new Set(Object.values(conf).flatMap((r) => Object.keys(obj(r)))));
  const ids = causeOrder(new Set([...Object.keys(conf), ...judge]));
  if (!ids.length || !judge.length) return null;
  const name = (c) => (c === CLASSIFIER_NONE ? "No cause" : rowLabel(M.info, c));
  const ratio = (c, k) => {
    const v = num(obj(per[c])[k]);
    return v === null ? "n/a" : fmtPct(v, 0);
  };
  const cell = (c, j) => {
    const k = num(obj(conf[c])[j]) ?? 0;
    return el("span", { class: c === j ? "pg-cf-on" : "pg-cf-off" }, fmtInt(k));
  };
  return el(
    "div",
    { class: "pg-cf" },
    table({
      id: null,
      caption: "The classifier’s cause against the judge’s, on the questions both read",
      columns: [
        { key: "c", label: "Classifier’s cause", get: (c) => name(c) },
        ...judge.map((j) => ({ key: `j_${j}`, label: name(j), title: `The judge’s cause: ${name(j)}`, num: true, sortable: false, get: (c) => c, format: (c) => cell(c, j) })),
        { key: "precision", label: "Judge agrees", num: true, sortable: false, get: (c) => c, format: (c) => ratio(c, "precision") },
        { key: "recall", label: "Classifier finds", num: true, sortable: false, get: (c) => c, format: (c) => ratio(c, "recall") },
      ],
      rows: ids,
    })
  );
}

/** "How it is measured" of the classifier's view: what read the answers, how the judges' sample corrects it, the table */
function jevHow(M, V, first) {
  const J = V.J;
  const model = typeof J.model === "string" && J.model ? ` (${J.model})` : "";
  const out = [
    first,
    `A text classifier${model} read one failing answer of every such question that is in use, its start and its last part, and named the main reason it failed.`,
    "One judge read a failing answer of each question in a random sample, stratified by topic and source. For each cause the classifier gives, the judge’s causes on the sampled questions it gave that cause set the proportions in which its count is spread over the judge’s causes; a cause of the classifier with no sampled question keeps its own name. The 95% range comes from the size of the sample.",
    "So the bars estimate what that judge would say of every question. “Key is wrong” here rests on one judge; in the judges’ sample alone, the last table of the table view, a wrong key counts only when both judges agree after a second check of the key.",
    "The table below sets the classifier against the judge on the questions both read: the classifier’s cause by rows, the judge’s by columns, so the two agree on the diagonal. “Judge agrees”: of the questions the classifier gives a cause, the share the judge gives it too. “Classifier finds”: of the questions the judge gives a cause, the share the classifier gives it too.",
  ].map((t) => el("p", {}, t));
  const t = confusionTable(M, J);
  if (t) out.push(t);
  out.push(el("p", {}, "Each small square is a cause’s share of the questions of one topic, or of one source, corrected the same way. Questions with no topic are not in the topic squares."));
  return out;
}

function failHow(M, V) {
  const F = M.F;
  const rs = arr(F.rounds).filter(isNum);
  const rounds = rs.length ? ` in rounds ${Math.min(...rs)} to ${Math.max(...rs)}` : "";
  const first = `A question counts when the model answered it at least ${fmtInt(num(F.min_attempts) ?? 4)} times${rounds} and passed at most ${fmtPct(num(F.max_pass_rate) ?? 0.25, 0)} of those answers.`;
  if (V.kind === "jev") return jevHow(M, V, first);
  const out = [
    first,
    "Running out of length, a missing boxed answer and a wrong format are counted on every question from its answers. The other causes come from one judge reading one failing answer, on a random sample stratified by topic and source and scaled up to each part’s size, with a 95% range. “Key is wrong” and “Question is unclear” count only questions both judges agree on, after a second check of the key.",
  ];
  if (V.kind === "observed") out.push("There is no estimate for the questions in use yet, so the bars count the sampled questions that are in use now, as they are: not scaled up, and without the counted causes, which are known for all the questions only.");
  else if (V.scope === "use") out.push(`Questions in use are those in the pool${V.E.asOfRound !== null ? ` as of round ${V.E.asOfRound}` : ""}. A classifier also flags wording it finds unclear and questions that need a figure. No one judged that to be why the model fails, so those questions are among the not explained.`);
  else out.push("A classifier also flags wording it finds unclear and questions that need a figure. No one judged that to be why the model fails, so here, as for the questions in use, those questions are among the not explained.");
  out.push("Each small square is a cause’s share of the questions of one topic, or of one source, on the same footing as the bars. Questions with no topic are not in the topic squares.");
  return out.map((t) => el("p", {}, t));
}

function failLegend(V, C, vmax, P) {
  const est = estimated(V);
  const items = [est ? { kind: "bar-range", label: "Share of the questions, with its 95% range" } : { kind: "bar", label: "Share of the questions", color: P.accent }];
  if (C) items.push({ kind: "cells", label: `Share of each ${FAIL.by === "source" ? "source’s" : "topic’s"} questions, 0 to ${share(vmax)}` });
  return legendOf(items, P);
}

/** the two switches: the whole population, and squares by topic or by source */
function failControls(M, V, repaint, cells) {
  const box = el("div", { class: "pg-fail-ctl" });
  if ((M.jev || M.use) && M.all) {
    const input = el("input", { type: "checkbox", checked: FAIL.removed });
    input.addEventListener("change", () => {
      FAIL.removed = input.checked;
      repaint();
    });
    box.append(el("label", { class: "pg-check" }, input, "Include removed questions"));
  }
  if (cells && V.cells.topic && V.cells.source) {
    box.append(seg([{ value: "topic", label: "By topic" }, { value: "source", label: "By source" }], FAIL.by, (v) => {
      FAIL.by = v;
      repaint();
    }, { label: "Squares by topic or by source" }));
  }
  return box.childNodes.length ? box : null;
}

const colName = (core, kind, id) => (kind === "source" ? (SOURCES.find(([s]) => s === id) || [id, cap1(id)])[1] : SHORT_TOPIC[id] || obj(core?.judge?.topics?.labels)[id] || cap1(String(id).replace(/_/g, " ")));

/** the largest share of a square, over the explained causes: the top of the squares' scale */
function cellMax(V, C) {
  let m = 0;
  for (const r of V.rows) if (r.cause !== NOT_EXPLAINED) for (const col of C.cols) m = Math.max(m, C.at(r.cause, col).share);
  return m > 0 ? m : 1;
}

function failTip(V, r, P) {
  const hue = r.cause === NOT_EXPLAINED ? P.grey : P.accent;
  const s = ranged(r.lo, r.hi) ? `${share(r.value)} (${rangeText(r.lo, r.hi)})` : share(r.value);
  return { title: r.label, sub: r.how || null, groups: [{ rows: [{ label: "Share", text: s, color: hue, kind: "bar" }, { label: "Questions", text: failCount(V, r) }] }], detail: FAIL.open === r.cause ? "Click to close its list." : "Click to list its questions below." };
}

function drawFailChart(host, M, V, C, kind, vmax, P, open) {
  const W = widthOf(host, FAIL_W);
  const narrow = W < NARROW;
  const items = [];
  let group = null;
  for (const r of V.rows) {
    if (r.cause === NOT_EXPLAINED) items.push({ kind: "gap" });
    else if (r.group !== group) items.push({ kind: "head", text: groupName(r.group).toUpperCase() });
    group = r.group;
    items.push({ kind: "row", r });
  }
  const rowH = narrow ? FAIL_ROW_NARROW : FAIL_ROW;
  const { svg, g } = frame(host, W, 10, `${FAIL_NAME}: each cause’s share of the questions`); // its height is set once laid out
  const numA = (r) => share(r.value);
  const numW = Math.max(...V.rows.map((r) => textW(svg, numA(r), "tv") + textW(svg, ` · ${failCount(V, r)}`))) + 4;
  const howW = Math.max(0, ...V.rows.map((r) => (r.how ? textW(svg, r.how) : 0)));
  const labW = narrow ? 0 : Math.max(howW, ...V.rows.map((r) => textW(svg, r.label, "t2"))) + 16;
  // the squares' column names rise to the right from the top of their column; the squares move in so the last name ends
  // inside the chart
  const heads = C ? C.cols.map((col) => ({ col, text: colName(M.core, kind, col.id) })) : [];
  for (const h of heads) h.w = textW(svg, h.text) * Math.SQRT1_2;
  const cellsW = C ? C.cols.length * CELL_PITCH + 14 : 0;
  const reach = Math.max(0, ...heads.map((h, j) => j * CELL_PITCH + CELL / 2 - 3 + h.w + 2 - (cellsW - 14)));
  const cx0 = W - cellsW + 14 - reach;
  const top = C ? Math.ceil(Math.max(...heads.map((h) => h.w))) + 12 : 0;
  const x0 = labW;
  const x1 = narrow ? W - howW - 12 : cx0 - 14 - numW - 12;
  let y = top;
  for (const it of items) {
    it.y = y;
    y += it.kind === "head" ? FAIL_HEAD : it.kind === "gap" ? FAIL_GAP : rowH;
  }
  const B = y + 4;
  svg.setAttribute("height", B + 26);
  svg.setAttribute("viewBox", `0 0 ${W} ${B + 26}`);
  const dom = Math.max(0.1, Math.ceil(Math.max(...V.rows.map((r) => Math.max(r.value, r.hi ?? 0))) * 10) / 10);
  const sx = d3.scaleLinear([0, dom], [x0, x1]);
  const step = sx(0.1) - sx(0) >= 36 ? 0.1 : sx(0.2) - sx(0) >= 36 ? 0.2 : 0.5; // tick labels at least 36 px apart
  for (let v = 0; v <= dom + 1e-9; v += step) {
    line(g.grid, sx(v), top, sx(v), B, v === 0 ? P.axis : P.grid);
    text(g.labels, sx(v), B + 16, v === 0 ? "0" : whole(v), { anchor: "middle" });
  }
  heads.forEach((h, j) => {
    const x = cx0 + j * CELL_PITCH + CELL / 2 - 3;
    const t = text(g.labels, x, top - 6, h.text);
    t.setAttribute("transform", `rotate(-45 ${x} ${top - 6})`);
  });
  const hl = svgEl("rect", { x: 0, width: W, height: rowH, fill: P.ink, opacity: 0.04, visibility: "hidden", "pointer-events": "none" });
  g.grid.prepend(hl);
  for (const it of items) {
    if (it.kind === "head") text(g.labels, 0, it.y + 21, it.text, { cls: "pg-grp" });
    if (it.kind !== "row") continue;
    const r = it.r;
    const y0 = it.y;
    const quiet = r.cause === NOT_EXPLAINED;
    const hue = quiet ? P.grey : P.accent;
    const by = narrow ? y0 + 21 : y0 + 5; // the bar's top
    const bh = narrow ? 10 : 12;
    const w = Math.max(0, sx(r.value) - x0);
    const rr = Math.min(2.5, w / 2, bh / 2);
    if (w > 0) g.marks.append(svgEl("path", { d: `M${x0},${by}H${x0 + w - rr}Q${x0 + w},${by} ${x0 + w},${by + rr}V${by + bh - rr}Q${x0 + w},${by + bh} ${x0 + w - rr},${by + bh}H${x0}Z`, fill: hue }));
    if (ranged(r.lo, r.hi)) g.marks.append(...whisker(sx(r.lo), sx(Math.min(dom, r.hi)), by + bh / 2, P.ink, 4));
    text(g.labels, 0, y0 + 14, r.label, { cls: quiet ? "" : "t2" });
    const nums = text(g.labels, narrow ? W : x1 + 12, y0 + (narrow ? 14 : 15), "", { anchor: narrow ? "end" : "start" });
    nums.append(svgEl("tspan", { class: quiet ? "t2" : "tv" }, numA(r)), svgEl("tspan", {}, ` · ${failCount(V, r)}`));
    if (r.how) text(g.labels, narrow ? W : 0, narrow ? y0 + 31 : y0 + 29, r.how, { anchor: narrow ? "end" : "start" });
    const hit = svgEl("rect", { x: 0, y: y0, width: W, height: rowH, fill: "transparent", tabindex: 0, role: "button", "aria-label": `${r.label}: ${numA(r)}, ${failCount(V, r)} questions. List them.`, style: { cursor: "pointer", outline: "none" } });
    hit.addEventListener("pointermove", (e) => {
      hl.setAttribute("y", y0);
      hl.setAttribute("visibility", "visible");
      tip.show(failTip(V, r, P), e.clientX, e.clientY);
    });
    hit.addEventListener("pointerleave", () => {
      hl.setAttribute("visibility", "hidden");
      tip.hide();
    });
    hit.addEventListener("click", () => open(r.cause));
    hit.addEventListener("keydown", (e) => {
      if (e.key !== "Enter" && e.key !== " ") return;
      e.preventDefault();
      open(r.cause);
    });
    g.hit.append(hit);
    if (!C) continue;
    C.cols.forEach((col, j) => {
      const v = C.at(r.cause, col);
      const x = cx0 + j * CELL_PITCH;
      const cy = by + bh / 2 - CELL / 2; // on the bar's centre line
      const cell = svgEl("rect", { x, y: cy, width: CELL, height: CELL, rx: 2, fill: v.share > 0 ? cellFill(Math.sqrt(Math.min(1, v.share / vmax)), hue, P) : "none", stroke: v.share > 0 ? "none" : P.grid, "stroke-width": 1 });
      g.marks.append(cell);
      const cHit = svgEl("rect", { x: x - 1, y: cy - 1, width: CELL_PITCH, height: CELL + 2, fill: "transparent" });
      cHit.addEventListener("pointermove", (e) => {
        hl.setAttribute("y", y0);
        hl.setAttribute("visibility", "visible");
        tip.show({ title: `${r.label}, ${colName(M.core, kind, col.id)}`, groups: [{ rows: [{ label: `Share of its questions`, text: share(v.share), color: hue, kind: "square" }, { label: "Questions", text: `${estimated(V) ? "about " : ""}${fmtInt(Math.round(v.count))} of ${fmtInt(Math.round(col.total))}` }] }] }, e.clientX, e.clientY);
      });
      cHit.addEventListener("pointerleave", () => {
        hl.setAttribute("visibility", "hidden");
        tip.hide();
      });
      cHit.addEventListener("click", () => open(r.cause));
      g.hit.append(cHit);
    });
  }
}

/** the questions a cause opens: the listed ones of that cause (in use only, in the view of the questions in use), the
 *  sampled first; else the data's examples. "flags": the classifier's flagged questions. */
function failListRows(M, V, cause) {
  const F = M.F;
  if (V.kind === "jev" && cause !== "flags") {
    // the classifier's own reading of each question is on its page; here the judged questions of the sample that are in use
    if (cause === NOT_EXPLAINED) return { rows: [], examples: false };
    const rows = arr(F.questions)
      .filter((q) => q && typeof q.qid === "string" && judgedRow(q) && q.cause === cause && questionState(M.core, q.qid) === "in use")
      .sort((a, b) => Number(b.in_sample === true) - Number(a.in_sample === true));
    return { rows, examples: false };
  }
  const keep = (qid) => V.scope !== "use" || questionState(M.core, qid) === "in use";
  const flags = cause === "flags";
  const causes = flags ? CAUSE_ORDER.filter((c) => M.info.method(c) === "classifier") : [cause];
  const judgedOnly = !flags && M.info.method(cause) === "classifier"; // "Question is unclear": the judges' finding, not the flag
  const fits = (q) => q && typeof q.qid === "string" && causes.includes(q.cause) && (flags ? q.cause_source === "text" : !judgedOnly || judgedRow(q)) && keep(q.qid);
  const listed = arr(F.questions).filter(fits).sort((a, b) => Number(b.in_sample === true) - Number(a.in_sample === true));
  if (listed.length || judgedOnly) return { rows: listed, examples: false };
  const ex = [...new Set(causes.flatMap((c) => arr(obj(F.examples)[c])))].filter((q) => typeof q === "string" && keep(q));
  return { rows: ex.map((qid) => ({ qid })), examples: true };
}

function failList(M, V, ctx, open) {
  const cause = FAIL.open;
  if (!cause) return null;
  const r = V.rows.find((x) => x.cause === cause);
  if (cause !== "flags" && !r) return null;
  const { rows, examples } = failListRows(M, V, cause);
  const label = cause === "flags" ? "Wording flagged by the classifier" : r.label;
  const shown = rows.slice(0, LIST_MAX);
  const many = (n) => (examples ? plural(n, "example") : plural(n, "question"));
  const counted = rows.length > LIST_MAX ? `the first ${LIST_MAX} of ${many(rows.length)}` : many(rows.length);
  const head = V.kind === "jev" && cause !== "flags" ? `${counted} of the judges’ sample, still in use` : `${counted}${V.scope === "use" ? ", still in use" : ""}${examples ? "" : ", the sampled first"}`;
  const close = el("button", { type: "button", class: "pg-linkbtn" }, "Close");
  close.addEventListener("click", () => open(cause));
  const labels = obj(M.core?.judge?.topics?.labels);
  const stateCol = V.scope !== "use" ? [{ key: "state", label: "State", get: (q) => STATE_WORD[questionState(M.core, q.qid)] || "Not known" }] : [];
  const columns = examples
    ? [{ key: "qid", label: "Question", format: (v) => mono(v) }, ...stateCol]
    : [
        { key: "qid", label: "Question", format: (v) => mono(v) },
        { key: "topic", label: "Topic", get: (q) => (q.topic ? labels[q.topic] || cap1(String(q.topic).replace(/_/g, " ")) : "No topic") },
        { key: "group", label: "Source", get: (q) => (SOURCES.find(([s]) => s === q.group) || [null, "n/a"])[1] },
        { key: "passed", label: "Answers passed", num: true, sortable: false, get: (q) => q.attempts, format: (v, q) => (isNum(q.attempts) ? `${fmtInt(q.passes ?? 0)} of ${fmtInt(q.attempts)}` : "n/a") },
        ...stateCol,
        { key: "reason", label: "The judge’s reading", wrap: true, get: (q) => q.reason || "", format: (v) => v || "" },
      ];
  const body = rows.length
    ? table({ id: null, caption: `${label}: its questions`, columns, rows: shown, href: (q) => ctx.href({ question: q.qid }) })
    : el("p", { class: "ui-empty" }, "No question of this cause is listed in the data.");
  return el("div", { class: "pg-fail-list", "data-cause": cause }, el("div", { class: "pg-fail-list-h" }, el("b", {}, label), el("span", {}, `: ${head}`), close), body);
}

/** a view's causes as a table: its rows with their questions, share and range (how each is known where it differs) */
function causeTable(V) {
  return table({
    id: null,
    columns: [
      { key: "label", label: "Cause" },
      { key: "group", label: "Whose", get: (r) => (r.cause === NOT_EXPLAINED ? "" : groupName(r.group)) },
      ...(V.kind === "jev" ? [] : [{ key: "how", label: "How it is known", get: (r) => r.how || "" }]),
      { key: "count", label: "Questions", num: true, sortable: false, format: (v, r) => failCount(V, r) },
      { key: "value", label: "Share, %", num: true, sortable: false, format: (v) => fmtNum(v * 100, 1) },
      { key: "range", label: "95% range", get: (r) => (ranged(r.lo, r.hi) ? rangeText(r.lo, r.hi) : "") },
    ],
    rows: V.rows,
  });
}

function failTable(M, V) {
  const main = causeTable(V);
  // the classifier's view: the sampled estimate of the same questions, to compare
  const alone = V.kind === "jev" && M.use && M.use.rows.length ? [el("p", { class: "pg-tv-cap" }, `From the judges’ sample alone. ${failContext(M, M.use)}`), causeTable(M.use)] : [];
  const kind = V.cells[FAIL.by] ? FAIL.by : V.cells.topic ? "topic" : "source";
  const C = V.cells[kind];
  if (!C) return alone.length ? el("div", {}, main, ...alone) : main;
  const cells = table({
    id: null,
    columns: [{ key: "label", label: "Cause" }, ...C.cols.map((col) => ({ key: `c_${col.id}`, label: colName(M.core, kind, col.id), num: true, sortable: false, get: (r) => C.at(r.cause, col).share, format: (v) => fmtNum(v * 100, 0) }))],
    rows: V.rows,
  });
  return el("div", {}, main, el("p", { class: "pg-tv-cap" }, `Share of each ${kind === "source" ? "source’s" : "topic’s"} questions, %`), cells, ...alone);
}

/** draw the figure (again, in place, when a switch changes or a cause opens) */
function paintFailures(host, M, ctx, P) {
  const V = FAIL.removed && M.all ? M.all : M.jev || M.use || M.all;
  const W = widthOf(host, FAIL_W);
  const kind = W >= CELLS_MIN ? (V.cells[FAIL.by] ? FAIL.by : V.cells.topic ? "topic" : V.cells.source ? "source" : null) : null;
  const C = kind ? V.cells[kind] : null;
  const vmax = C ? cellMax(V, C) : 0;
  const old = { how: host.querySelector(".ui-how"), tv: host.querySelector(".pg-tv") };
  const repaint = () => paintFailures(host, M, ctx, P);
  const open = (cause) => {
    FAIL.open = FAIL.open === cause ? null : cause;
    repaint();
  };
  const fig = figure({ name: FAIL_NAME, reading: failReading(V), context: failContext(M, V), legend: V.rows.length ? failLegend(V, C, vmax, P) : null, how: failHow(M, V), width: FAIL_W });
  fig.el.classList.add("pg-fail-fig");
  fig.el.dataset.view = V === M.jev ? "jev" : V === M.use ? "use" : "all";
  keepOpen(fig.el.querySelector(".ui-how"), old.how);
  const ctl = failControls(M, V, repaint, !!C);
  if (ctl) fig.plot.before(ctl);
  for (const n of failNotes(M, V, open)) fig.el.append(n);
  if (V.rows.length) fig.el.append(keepOpen(tableView(() => failTable(M, V)), old.tv));
  host.replaceChildren(fig.el, ...[failList(M, V, ctx, open)].filter(Boolean));
  if (V.rows.length) drawFailChart(fig.plot, M, V, C, kind, vmax, P, open);
}

function failuresFigure(core, ctx, P) {
  const M = failModel(core);
  if (!M) return null;
  const host = el("div", { class: "pg-fail" });
  return { el: host, draw: () => paintFailures(host, M, ctx, P) };
}

/* ================================================================ 6. blind spots */

const BLIND_SHOWN = 8;
const RAW_MAX = 24; // characters of a raw key or answer shown in a cell; the full text stays in its title

function rawCell(v) {
  const s = String(v ?? "");
  const long = s.length > RAW_MAX;
  const m = mono(long ? `${s.slice(0, RAW_MAX - 1)}…` : s);
  if (long) m.title = s;
  return m;
}

/** A finding about the model, not a fault of the pool: a good question the model gets wrong. No state, no colour. */
function blindBlock(core, ctx) {
  const kc = keyChecks(core);
  const rows = arr(kc?.blind);
  if (!rows.length) return null;
  const n = num(kc.counts?.blind) ?? rows.filter((r) => r.inUse).length;
  const b = block({ title: "Blind spots", sub: `${plural(n, "question")} with a right key that the model confidently gets wrong.`, aside: goLink("The full list on Test and pool", ctx.href({ page: "test" })) });
  b.el.classList.add("pg-blind");
  b.body.append(
    table({
      id: null,
      caption: "Questions with a right key that the model confidently gets wrong, the surest first",
      columns: [
        { key: "qid", label: "Question", format: (v) => mono(v) },
        { key: "key", label: "Key", format: (v) => rawCell(v) },
        { key: "consensus_answer", label: "The model’s answer", format: (v) => rawCell(v) },
        { key: "share", label: "Agreement", num: true, sortable: false, title: "Share of the model’s answers that gave this same answer", format: (v, r) => (isNum(v) ? `${fmtPct(v, 0)}${isNum(r.n_rollouts) ? ` of ${fmtInt(r.n_rollouts)}` : ""}` : "n/a") },
      ],
      rows: rows.slice(0, BLIND_SHOWN),
      href: (r) => ctx.href({ question: r.qid }),
    })
  );
  return b;
}

/* ================================================================ page */

/** the two square charts share one size: the plot area of the scatter is square, the other matches its height */
function squareDims(host) {
  const W = widthOf(host, SQUARE);
  const t = 40;
  const l = 34;
  const ih = W - l - 14;
  return { W, H: t + ih + 46, t, l, ih };
}

/** side by side, the two figure heads take the same height, so the two plots start on one line */
function alignHeads(a, b) {
  const ha = a.querySelector(".ui-fig-head");
  const hb = b.querySelector(".ui-fig-head");
  if (!ha || !hb) return;
  ha.style.minHeight = "";
  hb.style.minHeight = "";
  if (Math.abs(a.getBoundingClientRect().top - b.getBoundingClientRect().top) > 1) return; // stacked
  const h = Math.max(ha.getBoundingClientRect().height, hb.getBoundingClientRect().height);
  ha.style.minHeight = hb.style.minHeight = `${Math.ceil(h)}px`;
}

let fontsWatched = false;
/** labels are measured to be placed; draw once more when the web font has arrived, if it was still loading */
function redrawOnFonts(ctx) {
  if (fontsWatched || !document.fonts || document.fonts.status === "loaded") return;
  fontsWatched = true;
  document.fonts.ready.then(() => ctx.rerender());
}

/** a part another module draws: an error there stays in its own mount, as main.js keeps a section's in its own */
function drawPart(mount, draw) {
  try {
    draw();
  } catch (err) {
    console.error("a part of the Progress page failed", err);
    mount.replaceChildren(el("div", { class: "sec-error", role: "alert" }, el("strong", {}, "This part of the page failed to draw. "), el("code", {}, String(err && err.message ? err.message : err))));
  }
}

/* ================================================================ the fold-outs: everything under the first pair */

const GAIN_FILE = "data/gain_rounds.json"; // gainrounds.js loads it, once per build; here only whether the build has it
const gainHead = { key: null, there: null };
const PROGRESS_FOLDS = ["gainrounds", "trainedtime", "habits", "firstpass", "benchmarks", "entries", "topics", "filemix", "trainbands", "trainhard", "failures", "blindspots", "crowns"];

/** a summary from a module of its own: an error there leaves the line without one, never the page */
function guarded(what, fn) {
  try {
    return fn();
  } catch (err) {
    console.error(`the summary of ${what} failed`, err);
    return null;
  }
}

/** whether the build has its gain file, without loading it (one HEAD request per build): the fold-outs of the blocks that
 *  draw from it are dropped when it is not there */
function gainFileThere(core) {
  const key = String(core?.meta?.build_id ?? core?.meta?.built_at ?? "");
  if (gainHead.key !== key) {
    gainHead.key = key;
    gainHead.there = fetch(GAIN_FILE, { method: "HEAD", cache: "no-cache" }).then((r) => r.ok).catch(() => false);
  }
  return gainHead.there;
}

/** the three blocks drawn from the gain file: whether a file gives each something to draw, and its closed line (over the
 *  reader's range: the module reads it from ctx through range.js) */
const summaryOf = (mod) => (core, f, ctx) => (typeof mod.summary === "function" ? mod.summary(core, f, ctx) : null);
const FILE_FOLDS = [
  { id: "gainrounds", has: (f) => arr(f?.rounds).some((r) => r && isNum(r.round)), summary: summaryOf(gainMod) },
  { id: "trainedtime", has: (f) => arr(f?.trained_times).some((c) => c && (num(c.n) ?? 0) > 0) || arr(f?.rounds).some((r) => r && r.trained), summary: summaryOf(trainedMod) },
  { id: "firstpass", has: (f) => firstMod.summary(null, f) !== null, summary: summaryOf(firstMod) },
];

/** the closed lines of the three blocks on the gain file, once gainrounds.js's one fetch of it is in (through drawWithFile,
 *  into a hidden mount that draws nothing); their fold-outs go when the file gives them nothing, or the build has none */
function fileSummaries(S, page, core, ctx) {
  const probe = el("div", { class: "pg-probe", hidden: true });
  page.append(probe);
  gainMod.drawWithFile(probe, core, ctx, { fonts: true }, (m, c, x, file) => {
    for (const f of FILE_FOLDS) {
      if (!S.has(f.id)) continue;
      if (!guarded(f.id, () => f.has(file))) S.drop(f.id);
      else S.set(f.id, { summary: guarded(f.id, () => f.summary(core, file, ctx)) ?? null });
    }
  });
  gainFileThere(core).then((there) => {
    if (!there && probe.isConnected) for (const f of FILE_FOLDS) S.drop(f.id);
  });
  // habits.js reads a file of its own (data/habits.json, one request per build): its closed line once the file is in,
  // and no fold-out when the build has none or it holds no round
  Promise.resolve(guarded("habits", () => habitsMod.load(core)))
    .then((file) => {
      if (!S.has("habits")) return;
      if (!file || !arr(file.rounds).length) S.drop("habits");
      else S.set("habits", { summary: guarded("habits", () => habitsMod.summary(core, file, ctx)) ?? null });
    })
    .catch(() => S.drop("habits"));
}

/** the address a fold-out opens for: #<id>, and a selected round (#round=N) for the gain, which follows it */
function progressLink(hash) {
  const m = /^#([a-z][a-z-]*)(?:[&?]|$)/.exec(hash || "");
  if (m && PROGRESS_FOLDS.includes(m[1])) return m[1];
  return /(?:^#|[&?])round=\d+(?:&|$)/.test(hash || "") ? "gainrounds" : null;
}

/** The fold-outs of the page, in order: { id, name, summary, draw(body) }; a block with nothing to show has none. A summary
 *  left undefined is still loading (the three on the gain file, and training difficulty until trainbands.js gives one). */
function progressFolds(core, ctx, P, D, L, R = null) {
  const mountIn = (body, id) => body.appendChild(el("div", { class: "sec-body", id: `${id}-mount` }));
  const own = (id, mod) => (body) => {
    const m = mountIn(body, id);
    drawPart(m, () => mod.render(m, core, ctx));
  };
  const figureIn = (make) => (body) => {
    const f = make();
    if (!f) return;
    body.append(f.el);
    if (f.draw) f.draw();
  };
  const T = topicModel(core, R); // over the range; the fold-out is there when the judged rounds have topics at all
  const Tany = R ? topicModel(core) : T;
  const F = failModel(core);
  const V = F ? F.jev || F.use || F.all : null;
  const kc = keyChecks(core);
  const blind = arr(kc?.blind);
  const blindN = num(kc?.counts?.blind) ?? blind.filter((r) => r.inUse).length;
  const bench = benchSeries(core).length ? benchFinding(core, R) : null;
  const mixAll = fileMixSummary(core); // whether the build has crowned files at all: the fold-out is there
  const mix = R ? fileMixSummary(core, R) : mixAll; // its line over the reader's range
  // training difficulty draws from the bands of core.file_mix and nothing without them (trainbands.js)
  const bands = arr(core?.file_mix).some((r) => r && r.bands && typeof r.bands === "object" && r.bands.rows);
  // its fold-out holds two blocks: how hard the crowned files are (trainbands.js) and, under it, whether training in a
  // band helps that band (bandhelp.js); the closed line gives the answer of each
  // how hard entries train draws from the scored entries (trainhard.js) and nothing without one
  const hard = arr(core?.entries).some((e) => e && isNum(e.z) && isNum(e.step_size));
  const bandsLine = () => {
    const hard = typeof bandsMod.summary === "function" ? guarded("training difficulty", () => bandsMod.summary(core, ctx)) : null;
    const helps = guarded("training by band", () => bandHelpMod.summary(core, ctx));
    return [hard, helps].filter(Boolean).join(" · ") || null;
  };
  const bandsDraw = (body) => {
    own("trainbands", bandsMod)(body);
    own("bandhelp", bandHelpMod)(body);
  };
  const latest = D.crowns.length ? D.crowns.reduce((a, c) => (c.round > a.round ? c : a)) : null;
  const fail = V ? failReading(V) : null;
  return [
    { id: "gainrounds", name: "Where the gain came from", summary: undefined, draw: own("gainrounds", gainMod) },
    { id: "trainedtime", name: "Does training stick?", summary: undefined, draw: own("trainedtime", trainedMod) },
    { id: "habits", name: "Habits", summary: undefined, draw: own("habits", habitsMod) },
    { id: "firstpass", name: "First-time passes", summary: undefined, draw: own("firstpass", firstMod) },
    benchSeries(core).length
      ? { id: "benchmarks", name: "Outside benchmarks", summary: bench ? bench.summary : R ? noneIn(R, "no merged model").replace(/\.$/, "") : null, draw: figureIn(() => benchFigure(core, ctx, P, R)) }
      : null,
    {
      id: "entries",
      name: "Entries against the crown bar",
      summary: isNum(L.entriesAboveBar) && isNum(L.entriesInEra) ? `${fmtInt(L.entriesAboveBar)} of ${fmtInt(L.entriesInEra)} above the bar${isNum(L.expectedAboveBar) ? ` · luck alone ${one(L.expectedAboveBar)}` : ""}` : null,
      draw: (body) => {
        const e = entriesFigure(D, L, ctx, P);
        const mid = pair(e.el, luckBlock(D, L).el);
        mid.classList.add("pg-pair");
        body.append(mid);
        e.draw();
      },
    },
    Tany && Tany.rows.length
      ? { id: "topics", name: "Strong and weak topics", summary: T && T.rows.length ? `weakest: ${T.rows[0].name.toLowerCase()} ${pct1(T.rows[0].last.value)}` : `too few rounds with topic results in ${R.text}`, draw: figureIn(() => topicsFigure(core, P, R)) }
      : null,
    mixAll !== null ? { id: "filemix", key: "aw-fold-filemix", cls: "pg-fm", name: "What crowned files train on", summary: mix, draw: figureIn(() => fileMixBody(core, ctx, P, R)) } : null,
    bands ? { id: "trainbands", name: "Training difficulty", summary: bandsLine(), draw: bandsDraw } : null,
    hard ? { id: "trainhard", name: "How hard do entries train?", summary: guarded("how hard entries train", () => trainHardMod.summary(core, ctx)), draw: own("trainhard", trainHardMod) } : null,
    F ? { id: "failures", name: "Why the model fails now", summary: fail ? lcFirst(fail) : null, draw: figureIn(() => failuresFigure(core, ctx, P)) } : null,
    blind.length ? { id: "blindspots", name: "Blind spots now", summary: plural(blindN, "question"), draw: figureIn(() => blindBlock(core, ctx)) } : null,
    { id: "crowns", name: "Every crown", summary: latest ? `${plural(D.crowns.length, "crown")} · latest: round ${latest.round}, ${fateWords(latest.row)}` : R ? noneIn(R, "no crown").replace(/\.$/, "") : "no crown yet", draw: figureIn(() => crownsBlock(D, core, ctx)) },
  ].filter(Boolean);
}

export function render(mount, core, ctx) {
  mount.replaceChildren();
  const P = pal();
  const L = luck(core);
  const D = prep(core, L);
  const page = el("div", { class: "pg" });
  mount.append(page);

  // always open: the answer (over every round), the range picker, then the first pair over the range
  const head = pageLead(core, "progress");
  if (head) page.append(lead(head));
  const R = shownRounds(core, ctx);
  const picker = ctx.range !== undefined ? rangeControl(core, ctx) : null;
  if (picker) page.append(picker.el);
  const inR = inRange(D, L, R);
  const crown = crownFigure(inR.D, inR.L, ctx, P);
  const passes = passesFigure(inR.D, inR.L, ctx, P);
  const top = pair(crown.el, passes.el);
  top.classList.add("pg-pair");
  page.append(top);

  // the rest behind fold-outs, closed by default, each with its block's key reading
  const host = el("div", { class: "rv-folds pg-folds" });
  page.append(host);
  const S = foldSet({ page: "progress", host, folds: progressFolds(core, ctx, P, inR.D, inR.L, picker ? R : null), linked: progressLink });

  // the charts are drawn once their hosts are in the page, at the width they got: the first pair, then the open fold-outs
  if (picker) picker.draw();
  const dims = squareDims(crown.plot);
  crown.draw(dims);
  passes.draw(dims);
  alignHeads(crown.el, passes.el);
  S.drawOpen();
  fileSummaries(S, page, core, ctx);
  redrawOnFonts(ctx);
}
