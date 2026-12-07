// trainbands.js - "How hard is what winners train on?" on Progress: each crowned file described by the defending model's
// earlier record on its training rows ("correct before": the share of its earlier answers to the row's question that were
// right), against the same measure on that round's test, and whether the crowns that held up trained on easier questions.
//
//   render(mount, core, ctx)   a page section's contract: clears mount, idempotent, never throws. Sized from its mount when it
//                              is called (and again whenever the page draws it again), never from the window; a mount with no
//                              width yet (inside a closed fold-out) is drawn once it gets one. Without the bands in
//                              core.file_mix it draws nothing, so the mount takes no room (styles.css .sec)
//   summary(core, ctx?)        -> null | text   the one line for a closed fold-out ("average 52% right before, against 54% in
//                              their tests · no measurable link to holding up"), from the same numbers as the answer
//   difficultyModel(core, R?)  -> null | the model (pure, for tests)
//
// The range: on a page with the range picker (range.js hasRange) the block reads the crowned files of the reader's range
// (shownRounds); elsewhere every crowned file. Held up against failed is decided by Welch's t test (range.js
// welchBeyondChance), so a difference between two small groups is not called one.
//
// One figure: the question as its name and the answer under it (two sentences built from the data), then
//   - "Each winner's training questions, by how easy they were", always shown: per crown, a dot at the file's average
//     "correct before" with its spread behind it (one standard deviation each way, a soft band: a description of the file,
//     not an uncertainty), green filled if the crown held up (passed its retest), red open if it failed, grey if pending or
//     reverted by hand; beside it in grey the round's test, its average and its own spread. Over rounds where each round
//     gets ROOMY px; narrower (a phone), on its side: one row a crown, newest first, so no crown hides another;
//   - "Held up against failed": the files' averages in two rows, each group's average marked;
//   - "More detail", closed until the reader opens it (the reader's choice is kept): every file's rows by band of "correct
//     before" with "Rows | Questions", its label column pinned while the bands scroll sideways when they do not fit.
// Each chart has its key above it; values are in the answer, the sentences and the hover, never printed on the marks (the
// heatmap's cells are a table and keep theirs).

import { el, svgEl, fmtInt, fmtPct, plural } from "./util.js";
import { figure, seg, table } from "./ui.js";
import { pal, tip } from "./charts.js";
import { frame, line, text, textW, tableView, hoverDots, follow, at } from "./panels.js";
import { foldOut } from "./roundfile.js";
import * as readings from "./readings.js"; // roundOutcome: read through the namespace
import { shownRounds, hasRange, noneIn, welchBeyondChance } from "./range.js";

const d3 = window.d3;

export const BANDS = [
  { id: "b0", label: "0–20%", short: "0–20", lo: 0, hi: 0.2 },
  { id: "b20", label: "20–40%", short: "20–40", lo: 0.2, hi: 0.4 },
  { id: "b40", label: "40–60%", short: "40–60", lo: 0.4, hi: 0.6 },
  { id: "b60", label: "60–80%", short: "60–80", lo: 0.6, hi: 0.8 },
  { id: "b80", label: "80–100%", short: "80–100", lo: 0.8, hi: 1 },
  { id: "none", label: "Too early to tell", short: "too early", lo: null, hi: null },
];
const EARLY_SHARE = 0.5; // a file whose rows are at least half "too early to tell" is left out of the charts and the answer
const TOP_SHARE = 0.5; // the heatmap's deepest step: half a file's rows or more
const ROOMY = 22; // px a round needs on the chart over rounds: a dot, its spread, and its test's mark beside it
const ROW_H = 24; // the heatmap's rows
const LINE_H = 22; // the dot chart's rows, on its side
const MIN_CELL = 46; // px: the narrowest a band column gets; narrower and the columns scroll beside the pinned labels
const COMPACT_BELOW = 560; // px of the block's width under which the heatmap's labels go compact
const FOLD_KEY = "aw-fold-trainbands-detail"; // "open" | "closed": kept only when the reader clicks
const STATE = { count: "rows", fold: null }; // the heatmap's switch and the reader's fold choice, kept while the page is open
const WAITING = new WeakMap(); // mount -> ResizeObserver waiting for the mount to get a width

// the fate of a crown, from the kind readings.roundOutcome gives its round
const FATE_OF_KIND = { passed_merged: "passed", failed_retest: "failed", merged_failed_retest: "failed", retest_pending: "pending", retest_no_decision: "pending", reverted: "reverted" };
const FATE_WORDS = { passed: "held up (passed its retest)", failed: "failed its retest", pending: "retest pending", reverted: "reverted by hand" };
const MARK = { passed: "✓", failed: "✗", pending: "–", reverted: "↺" };

/* ---------------------------------------------------------------- small helpers */

const isNum = (v) => typeof v === "number" && Number.isFinite(v);
const num = (v) => (isNum(v) ? v : null);
const obj = (v) => (v && typeof v === "object" && !Array.isArray(v) ? v : {});
const arr = (v) => (Array.isArray(v) ? v : []);
const pct = (p) => fmtPct(p, 0);
const sharePrint = (p) => (p > 0 && p < 0.005 ? "<1%" : pct(p));
const clamp01 = (v) => Math.max(0, Math.min(1, v));

function counts(o) {
  const x = obj(o);
  return Object.fromEntries(BANDS.map((b) => [b.id, Math.max(0, num(x[b.id]) ?? 0)]));
}
const totalOf = (c) => BANDS.reduce((s, b) => s + c[b.id], 0);
const mean = (xs) => (xs.length ? xs.reduce((s, x) => s + x, 0) / xs.length : null);
function median(xs) {
  const v = xs.filter(isNum).sort((a, b) => a - b);
  if (!v.length) return null;
  const h = Math.floor(v.length / 2);
  return v.length % 2 ? v[h] : (v[h - 1] + v[h]) / 2;
}
function variance(xs) {
  const m = mean(xs);
  return xs.length > 1 ? xs.reduce((s, x) => s + (x - m) ** 2, 0) / (xs.length - 1) : null;
}
/** "132", "132 and 133", "132, 133 and 134" */
function joined(xs) {
  const s = xs.map(String);
  return s.length < 2 ? s.join("") : `${s.slice(0, -1).join(", ")} and ${s[s.length - 1]}`;
}
/** a difference of two shares in points: "3 points", "1 point", "under 1 point"; dp decimals */
function points(v, dp = 0) {
  const k = Math.abs(v) * 100;
  const s = k.toFixed(dp);
  if (Number(s) === 0) return dp ? `under ${(0.1 ** dp).toFixed(dp)} points` : "under 1 point";
  return `${s} ${Number(s) === 1 ? "point" : "points"}`;
}

/* ---------------------------------------------------------------- the model */

function fateOf(core, round) {
  let kind = null;
  try {
    const o = readings.roundOutcome(core, round);
    kind = o && o.kind;
  } catch {
    kind = null;
  }
  return FATE_OF_KIND[kind] || "pending";
}

export function difficultyModel(core, R = null) {
  if (!core || typeof core !== "object") return null;
  // the crowned files of the reader's range (R: range.js shownRounds), else every one
  const raw = arr(core.file_mix).filter((r) => r && isNum(r.round) && (!R || R.has(r.round)) && r.bands && typeof r.bands === "object" && r.bands.rows && typeof r.bands.rows === "object");
  if (!raw.length) return null;
  const files = raw.map((r) => {
    const b = obj(r.bands);
    const rows = counts(b.rows);
    const questions = counts(b.questions);
    const test = counts(r.test_bands);
    const n = totalOf(rows);
    return {
      round: r.round,
      uid: num(r.uid),
      fate: fateOf(core, r.round),
      rows,
      questions,
      nRows: num(b.n_rows) ?? n,
      nQuestions: num(b.n_questions) ?? totalOf(questions),
      mean: num(b.mean_rows), // over the rows with a record
      sd: num(b.sd_rows),
      early: n > 0 ? rows.none / n : 1, // the share of its rows the defending model had no earlier record of
      test,
      nTest: totalOf(test),
      testMean: num(r.test_mean),
      testSd: num(r.test_sd),
    };
  });
  files.sort((a, b) => b.round - a.round);
  const crowns = files;
  if (!crowns.length) return null;
  const counted = crowns.filter((f) => isNum(f.mean) && f.early < EARLY_SHARE);
  const early = crowns.filter((f) => !counted.includes(f));
  const tally = { passed: 0, failed: 0, pending: 0, reverted: 0 };
  for (const f of counted) tally[f.fate] += 1;
  const withTests = counted.filter((f) => isNum(f.testMean));
  const avg = {
    file: mean(counted.map((f) => f.mean)),
    test: mean(withTests.map((f) => f.testMean)),
    fileSd: median(counted.map((f) => f.sd)),
    testSd: median(withTests.map((f) => f.testSd)),
  };
  // held up against failed: the difference of the two groups' mean difficulty, decided by Welch's t test (two-sided, 5%), so
  // the rule accounts for how few crowns a group has
  const held = counted.filter((f) => f.fate === "passed").map((f) => f.mean);
  const failed = counted.filter((f) => f.fate === "failed").map((f) => f.mean);
  let groups = null;
  if (held.length >= 2 && failed.length >= 2) {
    const diff = mean(held) - mean(failed);
    const se = Math.sqrt(variance(held) / held.length + variance(failed) / failed.length);
    const w = welchBeyondChance(held, failed);
    groups = { held: mean(held), failed: mean(failed), nHeld: held.length, nFailed: failed.length, diff, se, p: w ? w.p : null, tell: Boolean(w && w.beyond) };
  }
  const rs = counted.map((f) => f.round);
  const part = Boolean(R && R.spec !== null && !R.all); // a range that is not every round
  return { files, crowns, counted, early, tally: { ...tally, decided: tally.passed + tally.failed }, avg, groups, span: rs.length ? [Math.min(...rs), Math.max(...rs)] : null, part };
}

/* ---------------------------------------------------------------- words */

function answer(m) {
  if (!m.counted.length) return "Too early to tell: the defending model had no earlier record of most of what these winners trained on.";
  const a = m.avg;
  const test = isNum(a.test) ? `, against ${pct(a.test)}${isNum(a.testSd) ? ` (±${pct(a.testSd)})` : ""} in their tests` : "";
  const first = `Winners train on questions the model gets right ${pct(a.file)} of the time on average${isNum(a.fileSd) ? ` (spread ±${pct(a.fileSd)})` : ""}${test}.`;
  const g = m.groups;
  let second;
  if (!g) second = m.part ? "Too few crowns in this range have a retest result to tell whether difficulty decides it." : "Too few crowns have a retest result yet to tell whether difficulty decides it.";
  else if (!g.tell) second = "Difficulty does not measurably change whether a crown holds up.";
  else second = `Crowns that held up trained on ${g.diff > 0 ? "easier" : "harder"} questions: ${pct(g.held)} right before on average, against ${pct(g.failed)} for those that failed.`;
  return `${first} ${second}`;
}

export function summary(core, ctx) {
  try {
    const R = hasRange(ctx) ? shownRounds(core, ctx) : null;
    const m = difficultyModel(core, R);
    if (!m) return R && difficultyModel(core) ? noneIn(R, "no crowned file").replace(/\.$/, "") : null;
    if (!m.counted.length) return "too early to tell";
    // the verdict in words, not a count of crowns: the block leaves out the files that are too early to tell and the crowns
    // reverted by hand, so its count would not be the page's "9 of 26 crowns passed the retest"
    const g = m.groups;
    const tail = !g ? "too few retests to compare" : !g.tell ? "no measurable link to holding up" : `crowns that held up trained on ${g.diff > 0 ? "easier" : "harder"} questions`;
    return `average ${pct(m.avg.file)} right before${isNum(m.avg.test) ? `, against ${pct(m.avg.test)} in their tests` : ""} · ${tail}`;
  } catch {
    return null;
  }
}

/** the sentence under "Held up against failed": the two means, their difference and whether it is beyond chance for groups
 *  of this size (Welch's t test) */
function groupsSentence(m) {
  const g = m.groups;
  if (!g) return "Fewer than two crowns in a group have a retest result, so the two groups cannot be compared yet.";
  const head = `The ${plural(g.nHeld, "crown")} that held up trained on questions the model got right ${pct(g.held)} of the time on average; the ${plural(g.nFailed, "crown")} that failed, ${pct(g.failed)}.`;
  const p = isNum(g.p) ? (g.p < 0.001 ? "p < 0.001" : `p = ${g.p < 0.01 ? g.p.toFixed(3) : g.p.toFixed(2)}`) : null;
  const sum = `The difference, ${points(g.diff)}, is ${g.tell ? "more" : "no more"} than chance gives 19 times in 20 for groups of this size${p ? ` (Welch’s t test, ${p})` : ""}`;
  return `${head} ${sum}, so ${g.tell ? `the crowns that held up trained on ${g.diff > 0 ? "easier" : "harder"} questions` : "difficulty does not measurably tell them apart"}.`;
}

/* ---------------------------------------------------------------- colour */

function lum(hex) {
  const c = d3.rgb(hex);
  const f = (v) => {
    const s = v / 255;
    return s <= 0.03928 ? s / 12.92 : ((s + 0.055) / 1.055) ** 2.4;
  };
  return 0.2126 * f(c.r) + 0.7152 * f(c.g) + 0.0722 * f(c.b);
}
const contrast = (a, b) => {
  const x = lum(a);
  const y = lum(b);
  return (Math.max(x, y) + 0.05) / (Math.min(x, y) + 0.05);
};

/* OKLab (Ottosson), the space the colour checks measure in: blues keep their hue in it, where CIELAB bends them violet */
const lin = (c) => (c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4);
const gam = (c) => (c <= 0.0031308 ? 12.92 * c : 1.055 * c ** (1 / 2.4) - 0.055);

function oklch(hex) {
  const c = d3.rgb(hex);
  const [r, g, b] = [c.r, c.g, c.b].map((v) => lin(v / 255));
  const l = Math.cbrt(0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b);
  const m = Math.cbrt(0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b);
  const s = Math.cbrt(0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b);
  const A = 1.9779984951 * l - 2.428592205 * m + 0.4505937099 * s;
  const B = 0.0259040371 * l + 0.7827717662 * m - 0.808675766 * s;
  return { L: 0.2104542553 * l + 0.793617785 * m - 0.0040720468 * s, C: Math.hypot(A, B), h: Math.atan2(B, A) };
}

/** an OKLCH colour as hex, its chroma lowered until it fits in sRGB */
function hexOf(L, C, h) {
  for (let c = C; c >= 0; c -= 0.002) {
    const a = c * Math.cos(h);
    const b = c * Math.sin(h);
    const l = (L + 0.3963377774 * a + 0.2158037573 * b) ** 3;
    const m = (L - 0.1055613458 * a - 0.0638541728 * b) ** 3;
    const s = (L - 0.0894841775 * a - 1.291485548 * b) ** 3;
    const rgb = [4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s, -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s, -0.0041960863 * l - 0.7034186147 * m + 1.707614701 * s];
    if (rgb.every((v) => v >= -1e-4 && v <= 1 + 1e-4)) return d3.rgb(...rgb.map((v) => Math.round(Math.max(0, Math.min(1, gam(v))) * 255))).formatHex();
  }
  return "#808080";
}

/** The heatmap's fills: one hue (the accent's), lightness and chroma rising together from a faint tint near the page to a
 *  deep step (light theme) or a bright one (dark theme); "too early to tell" the same in grey, kept to a mid grey. A share of
 *  TOP_SHARE or more takes the deepest step. Checked with the dataviz ramp checks (monotone lightness, steps at least 0.06
 *  apart, one hue) in both themes. */
export function ramps(P) {
  const dark = lum(P.surface) < 0.2;
  const h = oklch(P.accent).h;
  const make = (L0, C0, L1, C1) => (t) => {
    const u = Math.max(0, Math.min(1, t / TOP_SHARE));
    return hexOf(L0 + (L1 - L0) * u, C0 + (C1 - C0) * u, h);
  };
  return dark
    ? { dark, scale: make(0.29, 0.035, 0.84, 0.105), grey: make(0.3, 0.004, 0.56, 0.008), empty: P.grid }
    : { dark, scale: make(0.965, 0.018, 0.43, 0.135), grey: make(0.95, 0.004, 0.7, 0.008), empty: P.grid };
}

/** the label inside a fill: white or near-black (the same two in both themes), whichever reads better on it */
const inkOn = (fill) => (contrast(fill, "#ffffff") >= contrast(fill, "#16191c") ? "#ffffff" : "#16191c");

/** The fates' colours, read when the block draws. Held up: --good (trainbands.css). Failed: --alarm, used here as an outcome
 *  and never as a warning (no state mark, no "Alarm"). Pending or reverted by hand: --grey on the light page and --ink-3 on
 *  the dark one, where --grey sits too close to the red for readers with protanopia. Shape is the second cue: filled, open
 *  ring, small. */
function fateColours(P, root) {
  const dark = lum(P.surface) < 0.2;
  const good = root && root.isConnected ? getComputedStyle(root).getPropertyValue("--good").trim() : "";
  return { passed: good || P.ink2, failed: P.alarm, other: dark ? P.ink3 : P.grey, test: P.grey, testMean: P.ink3, dark, wash: dark ? 0.4 : 0.22 };
}
const fateColour = (C, fate) => (fate === "passed" ? C.passed : fate === "failed" ? C.failed : C.other);

/** a crown's dot: filled for held up, an open ring for failed, a small filled grey dot otherwise, with a ring of the page's
 *  colour around it where it sits on its spread */
function dot(g, P, C, f, x, y) {
  g.append(svgEl("circle", { cx: x, cy: y, r: 6.5, fill: P.surface }));
  let d;
  if (f.fate === "passed") d = svgEl("circle", { cx: x, cy: y, r: 4.5, fill: C.passed });
  else if (f.fate === "failed") d = svgEl("circle", { cx: x, cy: y, r: 4, fill: P.surface, stroke: C.failed, "stroke-width": 1.8 });
  else d = svgEl("circle", { cx: x, cy: y, r: 3.5, fill: C.other });
  d.setAttribute("data-fate", f.fate);
  d.setAttribute("data-round", String(f.round));
  g.append(d);
  return d;
}

function crownTip(f) {
  const rows = [{ label: "Training rows, correct before", text: `${pct(f.mean)} on average${isNum(f.sd) ? ` · spread ±${pct(f.sd)}` : ""}` }];
  if (isNum(f.testMean)) rows.push({ label: "Its test, correct before", text: `${pct(f.testMean)} on average${isNum(f.testSd) ? ` · spread ±${pct(f.testSd)}` : ""}` });
  rows.push({ label: "Training rows", text: `${fmtInt(f.nRows)}${f.early > 0 ? ` · ${sharePrint(f.early)} too early to tell` : ""}` });
  return { title: `Round ${f.round} · uid ${f.uid}`, sub: FATE_WORDS[f.fate], groups: [{ rows }] };
}

/* ---------------------------------------------------------------- the main chart: each winner's training, by how easy */

/** Draws into host at its width: over rounds when each round gets ROOMY px, else on its side. Returns "rounds" | "rows". */
function drawMain(host, m, ctx, P, C) {
  host.replaceChildren();
  const W = Math.floor(host.getBoundingClientRect().width);
  if (!(W > 0) || !m.span) return null;
  const [r0, r1] = m.span;
  const step = (W - 44 - 12) / (r1 - r0 + 2);
  if (step >= ROOMY) mainByRound(host, m, ctx, P, C, W);
  else mainByRow(host, m, ctx, P, C, W);
  return step >= ROOMY ? "rounds" : "rows";
}

function mainByRound(host, m, ctx, P, C, W) {
  const H = 292;
  const t = 10;
  const B = H - 30;
  const l = 44;
  const r = 12;
  const [r0, r1] = m.span;
  const { svg, g } = frame(host, W, H, "Each crowned file’s average “correct before” and its spread, by round, with its test’s beside it");
  svg.setAttribute("data-layout", "rounds");
  const sx = d3.scaleLinear([r0 - 1, r1 + 1], [l, W - r]);
  const sy = d3.scaleLinear([0, 1], [B, t]);
  for (const v of [0, 0.5, 1]) {
    line(g.grid, l, sy(v), W - r, sy(v), v === 0 ? P.axis : P.grid);
    text(g.labels, l - 8, sy(v) + 4, pct(v), { anchor: "end" });
  }
  for (const v of sx.ticks(3)) {
    if (!Number.isInteger(v)) continue;
    line(g.grid, sx(v), B, sx(v), B + 4, P.axis);
    text(g.labels, sx(v), B + 21, String(v), { anchor: "middle" });
  }
  text(g.labels, l - 8, B + 21, "round", { anchor: "end" });
  const step = sx(r0) - sx(r0 - 1);
  const bw = Math.min(10, Math.max(6, step * 0.4)); // the file's spread, behind its dot
  const off = 10.5; // the test's mark, right of the dot and clear of its ring
  const items = [];
  for (const f of m.counted) {
    const x = sx(f.round);
    const col = fateColour(C, f.fate);
    if (isNum(f.testMean)) {
      if (isNum(f.testSd)) g.area.append(svgEl("rect", { x: x + off - 1.5, y: sy(clamp01(f.testMean + f.testSd)), width: 3, height: Math.max(1, sy(clamp01(f.testMean - f.testSd)) - sy(clamp01(f.testMean + f.testSd))), rx: 1.5, fill: C.test, "fill-opacity": 0.45, "data-test": String(f.round) }));
      g.marks.append(svgEl("line", { x1: x + off - 4, x2: x + off + 4, y1: sy(f.testMean), y2: sy(f.testMean), stroke: C.testMean, "stroke-width": 2, "stroke-linecap": "round", "data-test-mean": String(f.round) }));
    }
    // the file's spread: a soft band behind the dot, no caps (a description of the file, not an uncertainty)
    if (isNum(f.sd)) g.area.append(svgEl("rect", { x: x - bw / 2, y: sy(clamp01(f.mean + f.sd)), width: bw, height: Math.max(1, sy(clamp01(f.mean - f.sd)) - sy(clamp01(f.mean + f.sd))), rx: bw / 2, fill: col, "fill-opacity": C.wash, "data-spread": String(f.round) }));
    dot(g.marks, P, C, f, x, sy(f.mean));
    items.push({ f, px: x, py: sy(f.mean) });
  }
  hoverDots(svg, g, W, items, { box: [l, t, W - r, B], P, show: (it) => crownTip(it.f), open: (it, e) => ctx && follow(ctx, { round: it.f.round }, e) });
}

/** on its side, for a narrow block: one row a crown, newest first; the file's line with its test's just under it */
function mainByRow(host, m, ctx, P, C, W) {
  const rows = m.counted;
  const name = (f) => `${f.round} · ${f.uid}`;
  const probe = frame(host, 10, 10, "");
  const labW = Math.ceil(Math.max(textW(probe.svg, "round · uid"), ...rows.map((f) => textW(probe.svg, name(f)))));
  probe.svg.remove();
  const l = labW + 16;
  const r = 14;
  const top = 26;
  const H = top + rows.length * LINE_H + 6;
  const { svg, g } = frame(host, W, H, "Each crowned file’s average “correct before” and its spread, newest first, with its test’s under it");
  svg.setAttribute("data-layout", "rows");
  const sx = d3.scaleLinear([0, 1], [l, W - r]);
  text(g.labels, 0, 14, "round · uid");
  for (const [v, anchor] of [[0, "start"], [0.5, "middle"], [1, "end"]]) {
    line(g.grid, sx(v), top - 4, sx(v), H - 4, v === 0 ? P.axis : P.grid);
    text(g.labels, sx(v), 14, pct(v), { anchor });
  }
  const items = [];
  rows.forEach((f, i) => {
    const cy = top + i * LINE_H + 8;
    const col = fateColour(C, f.fate);
    text(g.labels, 0, cy + 4, name(f), { cls: "t2" });
    if (isNum(f.testMean)) {
      if (isNum(f.testSd)) g.area.append(svgEl("rect", { x: sx(clamp01(f.testMean - f.testSd)), y: cy + 7.5, width: Math.max(1, sx(clamp01(f.testMean + f.testSd)) - sx(clamp01(f.testMean - f.testSd))), height: 3, rx: 1.5, fill: C.test, "fill-opacity": 0.45, "data-test": String(f.round) }));
      g.marks.append(svgEl("line", { x1: sx(f.testMean), x2: sx(f.testMean), y1: cy + 5, y2: cy + 13, stroke: C.testMean, "stroke-width": 2, "stroke-linecap": "round", "data-test-mean": String(f.round) }));
    }
    if (isNum(f.sd)) g.area.append(svgEl("rect", { x: sx(clamp01(f.mean - f.sd)), y: cy - 4, width: Math.max(1, sx(clamp01(f.mean + f.sd)) - sx(clamp01(f.mean - f.sd))), height: 8, rx: 4, fill: col, "fill-opacity": C.wash, "data-spread": String(f.round) }));
    dot(g.marks, P, C, f, sx(f.mean), cy);
    items.push({ f, px: sx(f.mean), py: cy });
  });
  hoverDots(svg, g, W, items, { box: [l - 8, top - 4, W, H], P, show: (it) => crownTip(it.f), open: (it, e) => ctx && follow(ctx, { round: it.f.round }, e) });
}

/** the main chart's key, in the order its marks are named, with the same shapes; the two bands lie as the layout draws them */
function mainKey(P, C, m, layout) {
  const up = layout !== "rows";
  const key = (draw, label) => {
    const s = svgEl("svg", { width: 18, height: 14, viewBox: "0 0 18 14", "aria-hidden": "true" });
    draw(s);
    return el("span", { class: "ui-key" }, s, label);
  };
  const out = [
    key((s) => s.append(svgEl("circle", { cx: 9, cy: 7, r: 4.5, fill: C.passed })), "held up"),
    key((s) => s.append(svgEl("circle", { cx: 9, cy: 7, r: 4, fill: P.surface, stroke: C.failed, "stroke-width": 1.8 })), "failed its retest"),
  ];
  if (m.counted.some((f) => f.fate === "pending" || f.fate === "reverted")) out.push(key((s) => s.append(svgEl("circle", { cx: 9, cy: 7, r: 3.5, fill: C.other })), "pending or reverted by hand"));
  out.push(key((s) => s.append(up ? svgEl("rect", { x: 5, y: 0, width: 8, height: 14, rx: 4, fill: P.ink3, "fill-opacity": 0.4 }) : svgEl("rect", { x: 0, y: 3, width: 18, height: 8, rx: 4, fill: P.ink3, "fill-opacity": 0.4 })), "spread of the file’s questions"));
  out.push(
    key((s) => {
      if (up) {
        s.append(svgEl("rect", { x: 7.5, y: 0, width: 3, height: 14, rx: 1.5, fill: C.test, "fill-opacity": 0.45 }));
        s.append(svgEl("line", { x1: 5, x2: 13, y1: 7, y2: 7, stroke: C.testMean, "stroke-width": 2, "stroke-linecap": "round" }));
      } else {
        s.append(svgEl("rect", { x: 0, y: 5.5, width: 18, height: 3, rx: 1.5, fill: C.test, "fill-opacity": 0.45 }));
        s.append(svgEl("line", { x1: 9, x2: 9, y1: 3, y2: 11, stroke: C.testMean, "stroke-width": 2, "stroke-linecap": "round" }));
      }
    }, "its test")
  );
  return out;
}

/* ---------------------------------------------------------------- held up against failed */

function drawGroups(host, m, ctx, P, C) {
  host.replaceChildren();
  const W = Math.floor(host.getBoundingClientRect().width);
  if (!(W > 0) || !m.groups) return;
  const sets = [
    { key: "passed", name: `held up (${m.groups.nHeld})`, list: m.counted.filter((f) => f.fate === "passed"), mean: m.groups.held, words: "Held up" },
    { key: "failed", name: `failed its retest (${m.groups.nFailed})`, list: m.counted.filter((f) => f.fate === "failed"), mean: m.groups.failed, words: "Failed its retest" },
  ];
  const probe = frame(host, 10, 10, "");
  const labW = Math.ceil(Math.max(...sets.map((s) => textW(probe.svg, s.name)))) + 14;
  probe.svg.remove();
  const vals = sets.flatMap((s) => s.list.map((f) => f.mean));
  const lo = Math.max(0, Math.floor((Math.min(...vals) - 0.03) * 20) / 20);
  const hi = Math.min(1, Math.ceil((Math.max(...vals) + 0.03) * 20) / 20);
  const r = 14;
  const sx = d3.scaleLinear([lo, hi], [labW, W - r]);
  // dots side by side: one that would touch another moves up or down from its row's line, as far as it needs; the rows then
  // take the height their stacks need
  const GAP = 10; // px between two dots' centres
  const stacks = sets.map((s) => {
    const placed = [];
    for (const f of s.list.slice().sort((a, b) => a.mean - b.mean)) {
      const x = sx(f.mean);
      let k = 0;
      for (let i = 1; placed.some((p) => Math.hypot(p.x - x, p.k - k) < GAP); i++) k = (i % 2 ? -1 : 1) * Math.ceil(i / 2) * (GAP - 1);
      placed.push({ f, x, k });
    }
    return placed;
  });
  const reach = Math.max(0, ...stacks.flat().map((p) => Math.abs(p.k)));
  const rowH = Math.max(50, 2 * reach + 32);
  const H = sets.length * rowH + 24;
  const { svg, g } = frame(host, W, H, "The average difficulty of the files whose crowns held up and of those that failed, with each group’s average");
  let ticks = sx.ticks(4).filter((t) => t >= lo && t <= hi);
  if (ticks.length > 4) ticks = sx.ticks(2).filter((t) => t >= lo && t <= hi); // three or four ticks, no more
  for (const v of ticks) {
    line(g.grid, sx(v), 4, sx(v), sets.length * rowH, P.grid);
    text(g.labels, sx(v), sets.length * rowH + 16, pct(v), { anchor: "middle" });
  }
  const items = [];
  sets.forEach((s, i) => {
    const mid = i * rowH + rowH / 2;
    text(g.labels, 0, mid + 4, s.name, { cls: "t2" });
    for (const p of stacks[i]) {
      dot(g.marks, P, C, p.f, p.x, mid + p.k).setAttribute("data-group", s.key);
      items.push({ f: p.f, px: p.x, py: mid + p.k });
    }
    // the group's average: a short upright line across the row, named in the key
    const half = rowH / 2 - 3;
    g.labels.append(svgEl("line", { x1: sx(s.mean), x2: sx(s.mean), y1: mid - half, y2: mid + half, stroke: P.ink2, "stroke-width": 2, "stroke-linecap": "round", "data-mean": s.key }));
    items.push({ group: s, px: sx(s.mean), py: mid - half });
  });
  hoverDots(svg, g, W, items, {
    box: [labW - 10, 0, W, sets.length * rowH],
    P,
    show: (it) =>
      it.group
        ? { title: it.group.words, sub: `the average of ${plural(it.group.list.length, "crown")}`, groups: [{ rows: [{ label: "Training rows, correct before", text: `${pct(it.group.mean)} on average` }] }] }
        : crownTip(it.f),
    open: (it, e) => it.f && ctx && follow(ctx, { round: it.f.round }, e),
  });
}

function groupsKey(P) {
  const s = svgEl("svg", { width: 18, height: 14, viewBox: "0 0 18 14", "aria-hidden": "true" });
  s.append(svgEl("line", { x1: 9, x2: 9, y1: 1, y2: 13, stroke: P.ink2, "stroke-width": 2, "stroke-linecap": "round" }));
  return [el("span", { class: "ui-key" }, s, "the group’s average")];
}

/* ---------------------------------------------------------------- More detail: the heatmap by band */

/** a row's name: "round 183 · uid 702"; compact (a narrow block) "183 · 702" under a head that names the two numbers */
function rowLabel(f, compact) {
  return compact ? `${f.round} · ${f.uid}` : `round ${f.round} · uid ${f.uid}`;
}

/** two svgs side by side: the left one (the labels) stays put, the right one scrolls sideways in its own box when wider */
function pinned(host, LW, CW, H, names) {
  host.classList.add("tb-pin");
  const left = el("div", { class: "tb-pin-l" });
  const right = el("div", { class: "tb-pin-r" });
  host.append(left, right);
  return { L: frame(left, LW, H, names[0]), R: frame(right, CW, H, names[1]) };
}

/** The heatmap: its labels in a column of their own on the left, pinned; the six band columns share the rest of the width
 *  and scroll sideways inside their own box when a column would be narrower than MIN_CELL. Sized from its host. */
function drawHeatmap(host, m, ctx, P) {
  host.replaceChildren();
  const hostW = Math.floor(host.getBoundingClientRect().width);
  if (!(hostW > 0)) return;
  const F = ramps(P);
  const count = STATE.count;
  const compact = hostW < COMPACT_BELOW;
  const refName = compact ? "The test" : "The test, on average";
  const head = compact ? "round · uid" : "";
  const probe = frame(host, 10, 10, "");
  const labW = Math.ceil(Math.max(...[...m.files.map((f) => rowLabel(f, compact)), refName, head].map((s) => textW(probe.svg, s)))) + 8;
  const fits = (w) => w >= Math.ceil(textW(probe.svg, "100%", "tb-in")) + 10; // a share is printed wherever it fits
  const printed = fits(Math.max(hostW - labW - 18, BANDS.length * MIN_CELL) / BANDS.length);
  probe.svg.remove();
  const markW = 18;
  const LW = labW + markW;
  const CW = Math.max(hostW - LW, BANDS.length * MIN_CELL);
  const cellW = CW / BANDS.length;
  const headH = 40; // two lines of 12 px text take 17 px each
  const refY = headH;
  const firstY = refY + ROW_H + 14;
  const H = firstY + m.files.length * ROW_H + 2;
  const { L, R } = pinned(host, LW, CW, H, ["Crowned files, newest first, with their retest", "The share of each crowned file’s training in each band of “correct before”"]);
  const cx = (i) => i * cellW;
  text(R.g.labels, 0, 13, "Correct before, %", { cls: "t2" });
  if (head) text(L.g.labels, 0, 31, head);
  BANDS.forEach((b, i) => {
    if (b.id === "none") {
      text(R.g.labels, cx(i) + cellW / 2, 13, "too early", { anchor: "middle" });
      text(R.g.labels, cx(i) + cellW / 2, 31, "to tell", { anchor: "middle" });
    } else text(R.g.labels, cx(i) + cellW / 2, 31, b.short, { anchor: "middle" });
  });
  const hits = [];
  const cell = (i, yy, share, n, k, tipFn, row) => {
    const b = BANDS[i];
    const fill = k === 0 ? F.empty : b.id === "none" ? F.grey(share) : F.scale(share);
    R.g.marks.append(svgEl("rect", { x: cx(i) + 1, y: yy + 1, width: cellW - 2, height: ROW_H - 2, rx: 2, fill, "data-band": b.id, "data-k": String(k), "data-n": String(n ?? "") }));
    // an inline style: the page's chart text rule (.pg-svg text) would win over a fill attribute
    if (k > 0 && printed) R.g.labels.append(svgEl("text", { x: cx(i) + cellW / 2, y: yy + ROW_H / 2 + 4, "text-anchor": "middle", class: "tb-in", style: { fill: inkOn(fill) } }, sharePrint(share)));
    hits.push({ x: cx(i), y: yy, w: cellW, h: ROW_H, tip: tipFn, row });
  };
  // the reference row: each round's test, on average over the crowned rounds shown, each question once
  const tests = m.crowns.filter((f) => f.nTest > 0);
  const ref = Object.fromEntries(BANDS.map((b) => [b.id, tests.length ? tests.reduce((s, f) => s + f.test[b.id] / f.nTest, 0) / tests.length : 0]));
  text(L.g.labels, 0, refY + ROW_H / 2 + 4, refName, { cls: "t2" });
  BANDS.forEach((b, i) => cell(i, refY, ref[b.id], null, ref[b.id] > 0 ? 1 : 0, () => ({ title: "The test, on average", sub: `over ${plural(tests.length, "crowned round")}, each question once`, groups: [{ rows: [{ label: b.label, text: `${sharePrint(ref[b.id])} of its questions` }] }] }), null));
  line(R.g.grid, 0, firstY - 7, CW, firstY - 7, P.hair);
  line(L.g.grid, 0, firstY - 7, LW, firstY - 7, P.hair);
  m.files.forEach((f, j) => {
    const y = firstY + j * ROW_H;
    const c = count === "questions" ? f.questions : f.rows;
    const n = count === "questions" ? f.nQuestions || totalOf(c) : f.nRows || totalOf(c);
    const lab = text(L.g.labels, 0, y + ROW_H / 2 + 4, rowLabel(f, compact), { cls: "t2" });
    lab.setAttribute("data-row", String(f.round));
    const mk = f.fate;
    const mt = text(L.g.labels, labW + markW / 2 - 2, y + ROW_H / 2 + 4, MARK[mk], { anchor: "middle", cls: mk === "passed" || mk === "failed" ? "tb-mark t2" : "tb-mark" });
    mt.setAttribute("aria-label", FATE_WORDS[mk]);
    mt.append(svgEl("title", {}, FATE_WORDS[mk])); // the retest in words, on hover over its mark
    BANDS.forEach((b, i) => {
      const k = c[b.id];
      const s = n > 0 ? k / n : 0;
      cell(i, y, s, n, k, () => {
        const unit = count === "questions" ? "questions" : "rows";
        const rows = [{ label: `${b.label}, ${unit}`, text: `${fmtInt(k)} of ${fmtInt(n)} · ${sharePrint(s)}` }];
        if (f.nTest > 0) rows.push({ label: "Its test, questions", text: `${fmtInt(f.test[b.id])} of ${fmtInt(f.nTest)} · ${sharePrint(f.test[b.id] / f.nTest)}` });
        return { title: `Round ${f.round} · uid ${f.uid}`, sub: FATE_WORDS[f.fate], groups: [{ rows }] };
      }, f);
    });
  });
  // hover: the cell under the pointer, outlined, with its count and the same band of the file's own test
  const ring = svgEl("rect", { width: cellW - 1, height: ROW_H - 1, rx: 2.5, fill: "none", stroke: P.ink, "stroke-width": 1.5, visibility: "hidden", "pointer-events": "none" });
  R.g.hover.append(ring);
  const pad = svgEl("rect", { x: 0, y: refY, width: CW, height: H - refY, fill: "transparent", style: { touchAction: "pan-x pan-y" } });
  R.g.hit.append(pad);
  const find = (e) => {
    const [mx, my] = at(R.svg, CW, e);
    return hits.find((h) => mx >= h.x && mx < h.x + h.w && my >= h.y && my < h.y + h.h) || null;
  };
  pad.addEventListener("pointermove", (e) => {
    const h = find(e);
    if (!h) {
      ring.setAttribute("visibility", "hidden");
      tip.hide();
      return;
    }
    ring.setAttribute("x", h.x + 0.5);
    ring.setAttribute("y", h.y + 0.5);
    ring.setAttribute("visibility", "visible");
    pad.style.cursor = h.row ? "pointer" : "default";
    tip.show(h.tip(), e.clientX, e.clientY);
  });
  pad.addEventListener("pointerleave", () => {
    ring.setAttribute("visibility", "hidden");
    tip.hide();
  });
  pad.addEventListener("click", (e) => {
    const h = find(e);
    if (h && h.row && ctx) follow(ctx, { round: h.row.round }, e);
  });
}

function heatKey(P) {
  const F = ramps(P);
  const scale = el("span", { class: "ui-key" });
  const sw = svgEl("svg", { width: 70, height: 12, viewBox: "0 0 70 12", "aria-hidden": "true" });
  [0.02, 0.14, 0.26, 0.38, 0.5].forEach((v, i) => sw.append(svgEl("rect", { x: i * 14, y: 0, width: 12, height: 12, rx: 2, fill: F.scale(v) })));
  scale.append("0%", sw, `${pct(TOP_SHARE)} or more of the file`);
  const nh = el("span", { class: "ui-key" });
  const sg = svgEl("svg", { width: 26, height: 12, viewBox: "0 0 26 12", "aria-hidden": "true" });
  [0.12, 0.5].forEach((v, i) => sg.append(svgEl("rect", { x: i * 14, y: 0, width: 12, height: 12, rx: 2, fill: F.grey(v) })));
  nh.append(sg, "too early to tell, off the scale");
  const box = el("div", { class: "ui-legend tb-legend" }, scale, nh);
  for (const k of ["passed", "failed", "pending", "reverted"]) box.append(el("span", { class: "ui-key" }, el("span", { class: "tb-mk", "aria-hidden": "true" }, MARK[k]), FATE_WORDS[k]));
  return box;
}

function heatTable(m, ctx) {
  const count = STATE.count;
  const rows = [];
  for (const f of m.files) {
    const c = count === "questions" ? f.questions : f.rows;
    const n = count === "questions" ? f.nQuestions || totalOf(c) : f.nRows || totalOf(c);
    rows.push({ f, label: rowLabel(f, false), fate: FATE_WORDS[f.fate], c, n });
    if (f.nTest > 0) rows.push({ test: true, f, label: "its test", fate: "", c: f.test, n: f.nTest });
  }
  const columns = [
    { key: "label", label: count === "questions" ? "File, each question once" : "File, each training row", get: (r) => r.label, format: (v, r) => (r.test ? el("span", { class: "tb-quiet" }, v) : v) },
    { key: "fate", label: "Retest", get: (r) => r.fate, format: (v, r) => (r.test ? "" : v) },
    ...BANDS.map((b) => ({ key: b.id, label: b.label, num: true, sortable: false, get: (r) => (r.n > 0 ? `${sharePrint(r.c[b.id] / r.n)} (${fmtInt(r.c[b.id])})` : "n/a"), format: (v, r) => (r.test ? el("span", { class: "tb-quiet" }, v) : v) })),
    { key: "n", label: count === "questions" ? "Questions" : "Rows", num: true, sortable: false, get: (r) => fmtInt(r.n) },
  ];
  return table({ columns, rows, href: (r) => (r.f && !r.test && ctx && ctx.href ? ctx.href({ round: r.f.round }) : null), caption: "Each crowned file's training by band of correct before, with its test" });
}

/* ---------------------------------------------------------------- the table view, per crown */

function crownTable(m, ctx) {
  const pc = (v) => (isNum(v) ? pct(v) : "n/a");
  const sdOf = (v) => (isNum(v) ? `±${pct(v)}` : "n/a");
  return table({
    columns: [
      { key: "round", label: "Round", num: true, sortable: false, format: (v) => String(v) },
      { key: "uid", label: "uid", num: true, sortable: false, format: (v) => String(v) },
      { key: "mean", label: "Average", num: true, sortable: false, format: pc },
      { key: "sd", label: "Spread (standard deviation)", num: true, sortable: false, format: sdOf },
      { key: "nRows", label: "Training rows", num: true, sortable: false, format: (v) => fmtInt(v) },
      { key: "early", label: "Too early to tell", num: true, sortable: false, format: (v) => sharePrint(v) },
      { key: "testMean", label: "Its test’s average", num: true, sortable: false, format: pc },
      { key: "testSd", label: "Its test’s spread", num: true, sortable: false, format: sdOf },
      { key: "fate", label: "Retest", get: (f) => FATE_WORDS[f.fate] },
    ],
    rows: m.crowns,
    href: (f) => (ctx && ctx.href ? ctx.href({ round: f.round }) : null),
    caption: "Each crowned file: the average and spread of correct before over its training rows, and its test's",
  });
}

/* ---------------------------------------------------------------- the figure */

function howNode() {
  return [
    el("p", {}, "“Correct before” is the defending model’s record on a question before the round: the share of its earlier answers to that question that were right (as on the round page). A file’s average is over its training rows that have a record (a question trained twice counts twice); its spread is the standard deviation over those rows, drawn one each way: how mixed the file’s difficulty is, not an uncertainty. Its test is measured the same way over the test’s questions, each once."),
    el("p", {}, "“Too early to tell”: questions the defending model had no earlier record of. Most are in the first rounds of the window, before the record had built up. They are left out of a file’s average and spread, and a file whose rows are half or more of them is left out of the charts and the answer."),
    el("p", {}, "The answer: the averages are the mean over the crowned files of each file’s average, and of its test’s, each file counting once; the spreads are the median file’s and the median test’s. Whether difficulty changes if a crown holds up compares the average difficulty of the files whose crown held up with those whose crown failed: the difference of the two means against two standard errors of it, each crown one observation. Crowns still pending or reverted by hand are not in that comparison."),
    el("p", {}, "Only crowned files are public, so only they are shown. In More detail the bands are 20 points of “correct before” wide; Rows counts every training row of a file and Questions each question once."),
  ];
}

function readFold() {
  if (STATE.fold !== null) return STATE.fold;
  try {
    return localStorage.getItem(FOLD_KEY) === "open";
  } catch {
    return false;
  }
}

function writeFold(open) {
  STATE.fold = open;
  try {
    localStorage.setItem(FOLD_KEY, open ? "open" : "closed");
  } catch {
    /* storage blocked: the choice holds for this visit */
  }
}

function draw(mount, core, ctx, m) {
  const P = pal();
  const fig = figure({ name: "How hard is what winners train on?", reading: answer(m), how: howNode(), width: "full" });
  fig.el.classList.add("tb");
  mount.append(fig.el);
  const C = fateColours(P, fig.el);
  const parts = [];
  let main = null;
  let comp = null;
  if (m.counted.length) {
    // the main chart, always shown: its name, its key, what its scale measures, the plot, then what is left out
    main = { key: el("div", { class: "ui-legend tb-legend" }), plot: el("div", { class: "tb-plot tb-main" }) };
    const left = m.early.length ? el("p", { class: "tb-note" }, `${m.early.length === 1 ? `Round ${m.early[0].round} is` : `Rounds ${joined(m.early.map((f) => f.round).sort((a, b) => a - b))} are`} left out: the defending model had no earlier record of most of ${m.early.length === 1 ? "its" : "their"} training (too early to tell).`) : null;
    parts.push(el("div", { class: "tb-part" }, el("div", { class: "tb-name" }, "Each winner’s training questions, by how easy they were"), main.key, el("p", { class: "tb-axis" }, "How often the model already got these right"), main.plot, left, tableView(() => crownTable(m, ctx))));
    // held up against failed
    comp = { plot: el("div", { class: "tb-plot tb-groups" }) };
    parts.push(el("div", { class: "tb-part" }, el("div", { class: "tb-name" }, "Held up against failed: how easy their training was"), m.groups ? el("div", { class: "ui-legend tb-legend" }, ...groupsKey(P)) : null, comp.plot, el("p", { class: "tb-verdict" }, groupsSentence(m))));
  }

  // More detail: the heatmap, drawn when it is first opened (it needs its width)
  const ctl = el("div", { class: "tb-ctl" });
  const heat = el("div", { class: "tb-heat" });
  const heatTv = el("div", { class: "tb-tv-slot" });
  const redrawHeat = () => {
    drawHeatmap(heat, m, ctx, P);
    heatTv.replaceChildren(tableView(() => heatTable(m, ctx)));
  };
  ctl.append(seg([{ value: "rows", label: "Rows" }, { value: "questions", label: "Questions" }], STATE.count, (v) => {
    STATE.count = v;
    redrawHeat();
  }, { label: "What is counted" }));
  const open = readFold();
  const fold = foldOut({
    name: "More detail",
    reading: "every file’s training by band of correct before",
    open,
    body: [el("p", { class: "tb-ctx" }, "Each crowned file’s training rows by band of “correct before”, newest first, under the test on average."), heatKey(P), ctl, heat, heatTv],
    cls: "tb-fold",
    onToggle: (isOpen, byReader) => {
      if (byReader) writeFold(isOpen);
      if (isOpen && !heat.firstChild) redrawHeat();
    },
  });
  fig.plot.append(...parts, fold);

  if (main) main.key.append(...mainKey(P, C, m, drawMain(main.plot, m, ctx, P, C)));
  if (comp) drawGroups(comp.plot, m, ctx, P, C);
  if (open) redrawHeat();
}

/** whether the build has any crowned file to read at all (the range left aside) */
function guardModel(core) {
  try {
    return Boolean(difficultyModel(core));
  } catch {
    return false;
  }
}

export function render(mount, core, ctx) {
  if (!mount) return;
  const waiting = WAITING.get(mount);
  if (waiting) {
    waiting.disconnect();
    WAITING.delete(mount);
  }
  let m = null;
  const R = hasRange(ctx) ? shownRounds(core, ctx) : null; // the reader's range, on a page with the picker
  try {
    m = difficultyModel(core, R);
  } catch (err) {
    console.error("training difficulty: the data could not be read", err);
    mount.replaceChildren();
    return;
  }
  if (!m) {
    // a range with no crowned file of its own says so in one line; no bands in this build: the section takes no room
    if (R && guardModel(core)) mount.replaceChildren(el("p", { class: "ui-note tb-none" }, noneIn(R, "No crowned file")));
    else mount.replaceChildren();
    return;
  }
  // a placeholder before measuring: an empty mount hides its section (styles.css .sec), and a hidden one has no width
  mount.replaceChildren(el("div", { class: "tb-wait" }));
  const go = () => {
    try {
      mount.replaceChildren();
      draw(mount, core, ctx, m);
    } catch (err) {
      console.error("training difficulty failed to draw", err);
      mount.replaceChildren();
    }
  };
  if (mount.getBoundingClientRect().width > 0 || typeof ResizeObserver !== "function") return go();
  // not laid out yet (inside a closed fold-out): the placeholder keeps the section in the page; the block draws once it has a width
  const ro = new ResizeObserver(() => {
    if (!(mount.getBoundingClientRect().width > 0)) return;
    ro.disconnect();
    WAITING.delete(mount);
    go();
  });
  WAITING.set(mount, ro);
  ro.observe(mount);
}
