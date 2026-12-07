// trainhard.js - "How hard do entries train?" on Progress: how far each scored entry moved the weights, whether moving them
// further pays, how many updates the winners' recipes ran, and the limits the validator sets. Nothing in it is fetched.
//
//   render(mount, core, ctx)   a page section's contract: clears mount, idempotent, never throws. Sized from its mount when it
//                              is called (and again on every draw of the page); a mount with no width yet (inside a closed
//                              fold-out) is drawn once it gets one. Without scored entries or crowned files it draws nothing,
//                              so the mount takes no room (styles.css .sec)
//   summary(core, ctx)         -> null | text   the closed fold-out's line, from the same numbers as the readings:
//                              "11 of 12 winners ran one update · heavy training scores no better (median signal −0.7 against −0.1)"
//   hardModel(core, ctx)       -> null | the model (pure, for tests)
//   updatesOf(batch)           -> { stages, imitation, reinforcement, mixed }   a crowned file's updates by kind: the build's
//                              totals when it has them, else the sum over its stages of passes × updates per pass (a missing
//                              value is the default, 1)
//
// Data: core.entries (one row per entry; scored when z is a number), core.batches (one row per crowned file, its recipe's
// stages), core.z_eras (the crown bar on signal), core.limits (the validator's limits, any of them may be missing). The rounds
// read come from range.js shownRounds(); the words of an entry's result and of a crown's fate from readings.js.
//
// Three figures, each with its key above it and its values in its reading and its hover (nothing is printed on a plot but
// the axis numbers and the value beside an off-scale marker), then the limits:
//   1. every scored entry's weight change by round (log), with the band where most entries sit and the heavy line at 5, and
//      under it, on the same rounds, each entry's training time against the training window;
//   2. weight change against signal, the crown bars, and a table by group (normal, heavy): the answer compares the group
//      means by Welch's t test (range.js welchBeyondChance: "no better" unless beyond chance) and gives the medians;
//   3. each crowned file's updates by kind, by round (log).
// Crowns reverted by hand do not set a scale and are left out of the means and counts of figure 2.

import { el, svgEl, fmtInt, quantile, MINUS } from "./util.js";
import { figure, table } from "./ui.js";
import { pal, tip, symbolPath } from "./charts.js";
import { frame, line, text, tableView, hoverDots, follow, RING } from "./panels.js";
import { shownRounds, welchBeyondChance } from "./range.js";
import * as readings from "./readings.js"; // resultWords, fateWords, roundOutcome, luck().leftOut: read through the namespace

const d3 = window.d3;

const HEAVY_TIMES = 4; // an entry trained heavily when its weight change is this many times a single update's typical one
const KINDS = ["imitation", "reinforcement", "mixed"];
const NAMES = {
  steps: "Every scored entry’s weight change, round by round",
  pays: "Does training harder pay?",
  updates: "How many updates the winners ran",
  limits: "Limits the validator sets",
};
const RESULT = { crowned: "crowned", lost: "lost", easy: "failed the easy check" };
const VERDICT = { nobetter: "no better", lower: "lower", higher: "higher" };
// a crown's retest in a clause, by readings.roundOutcome's kind
const FATE_CLAUSE = { passed_merged: "which passed its retest", failed_retest: "which failed its retest", merged_failed_retest: "which failed its retest", retest_pending: "whose retest is still to come", retest_no_decision: "whose retest gave no decision" };
const WAITING = new WeakMap(); // mount -> ResizeObserver waiting for the mount to get a width

/* ---------------------------------------------------------------- small helpers */

const isNum = (v) => typeof v === "number" && Number.isFinite(v);
const num = (v) => (isNum(v) ? v : null);
const obj = (v) => (v && typeof v === "object" && !Array.isArray(v) ? v : {});
const arr = (v) => (Array.isArray(v) ? v : []);
const cap1 = (s) => (s ? s.charAt(0).toUpperCase() + s.slice(1) : s);

function attempt(fn, fallback) {
  try {
    return fn();
  } catch {
    return fallback;
  }
}

function mean(xs) {
  return xs.length ? xs.reduce((s, x) => s + x, 0) / xs.length : null;
}

/** the standard error of a mean: the sample standard deviation over the square root of n; null under two values */
function seOf(xs) {
  if (xs.length < 2) return null;
  const m = mean(xs);
  return Math.sqrt(xs.reduce((s, x) => s + (x - m) ** 2, 0) / (xs.length - 1)) / Math.sqrt(xs.length);
}

/** a weight change: "0.75", "1.1", "16", "330" */
function fmtW(v) {
  if (!isNum(v)) return "n/a";
  if (v >= 10) return fmtInt(Math.round(v));
  if (v >= 1) return v.toFixed(1);
  if (v >= 0.1) return v.toFixed(2);
  return v.toFixed(3);
}

/** a value to two significant figures: "0.75", "3.0", "12", "1,200" */
function sig2(v) {
  if (!isNum(v)) return "n/a";
  if (v >= 100) {
    const p = 10 ** (Math.floor(Math.log10(v)) - 1);
    return fmtInt(Math.round(v / p) * p);
  }
  return Number(v.toPrecision(2)).toFixed(v >= 10 ? 0 : v >= 1 ? 1 : Math.max(0, 1 - Math.floor(Math.log10(v))));
}

/** the heavy threshold in words: "3.0 or more" */
const heavyWords = (m) => (isNum(m.heavyAt) ? `${sig2(m.heavyAt)} or more` : "a threshold that cannot be set");
/** how it is set: "4× a single update's typical 0.75" */
const heavyHow = (m) => (isNum(m.ref) ? `${HEAVY_TIMES}× ${m.refKind === "single" ? "a single update’s typical" : "the typical of all entries’"} ${sig2(m.ref)}` : "");

/** a signal: "−0.7", "1.5", "0.0" */
function sig(v, d = 1) {
  if (!isNum(v)) return "n/a";
  const s = Math.abs(v).toFixed(d);
  return Number(s) === 0 ? (0).toFixed(d) : (v < 0 ? MINUS : "") + s;
}

/** training time in minutes, from seconds: "34", "4.5" */
function mins(s) {
  if (!isNum(s)) return "n/a";
  const v = s / 60;
  return v >= 10 ? fmtInt(Math.round(v)) : v.toFixed(1);
}

/** behaviour drift, to two significant figures */
function fmtDrift(v) {
  if (!isNum(v)) return "n/a";
  const s = v.toPrecision(2);
  return /e/.test(s) ? v.toFixed(4) : s;
}

/** a p value in words: "p = 0.21", "p = 0.004", "p < 0.001"; never a rounded 0.05 that hides which side of 1 in 20 it is */
function pWords(p) {
  if (!isNum(p)) return "p n/a";
  if (p < 0.001) return "p < 0.001";
  let s = p.toFixed(p < 0.01 ? 3 : 2);
  if (Number(s) === 0.05 && p !== 0.05) s = p.toFixed(4);
  return `p = ${s}`;
}

const entriesWord = (n, what = "") => `${fmtInt(n)} ${what ? `${what} ` : ""}${n === 1 ? "entry" : "entries"}`;

/* ---------------------------------------------------------------- scales */

/** a round step at or below v, and at or above it: 1, 2, 3, 5 times a power of ten */
function stepDown(v) {
  const p = 10 ** Math.floor(Math.log10(v));
  for (const s of [5, 3, 2, 1]) if (s * p <= v * (1 + 1e-9)) return s * p;
  return p;
}
function stepUp(v) {
  const p = 10 ** Math.floor(Math.log10(v));
  for (const s of [1, 2, 3, 5, 10]) if (s * p >= v * (1 - 1e-9)) return s * p;
  return 10 * p;
}

/** a log scale's domain around values, with room at both ends; it always reaches `reach` */
function logDomain(vals, reach = null) {
  const v = vals.filter((x) => isNum(x) && x > 0);
  if (!v.length) return [0.1, 10];
  const lo = Math.min(...v);
  const hi = Math.max(...v, isNum(reach) ? reach * 1.5 : 0);
  return [stepDown(lo / 1.15), stepUp(hi * 1.15)];
}

/** the ticks of a log scale: its powers of ten, and its two ends when there are fewer than three */
function logTicks([lo, hi]) {
  const out = [];
  for (let e = Math.ceil(Math.log10(lo) - 1e-9); 10 ** e <= hi * (1 + 1e-9); e++) out.push(10 ** e);
  if (out.length < 3) return [...new Set([lo, ...out, hi])].sort((a, b) => a - b);
  return out.length > 4 ? out.filter((_, i) => i % 2 === (out.length % 2 ? 0 : 1)) : out;
}

/** the ticks of a linear scale: the smallest round step that gives at most four inside it */
function linTicks(lo, hi) {
  for (const s of [0.5, 1, 2, 2.5, 4, 5, 10, 20, 25, 50, 100]) {
    const out = [];
    for (let v = Math.ceil(lo / s - 1e-9) * s; v <= hi + 1e-9; v += s) out.push(Math.round(v * 1000) / 1000 + 0); // + 0: no "−0"
    if (out.length <= 4) return out;
  }
  return [lo, hi];
}

/** a tick's words: 0.1, 1, 10, 1,000 */
function tickWords(v) {
  if (v >= 1) return fmtInt(Math.round(v));
  return String(Number(v.toPrecision(2)));
}

/* ---------------------------------------------------------------- updates */

/** A crowned file's updates by kind: the build's totals (recipe.updates_*) when it has them, else the sum over its stages
 *  of passes × updates per pass, a missing value counted as the default, 1; a stage's own `updates` when it has one. */
export function updatesOf(batch) {
  const rec = obj(batch && batch.recipe);
  const stages = arr(rec.stages)
    .filter((s) => s && typeof s === "object")
    .map((s) => {
      const passes = num(s.passes);
      const perPass = num(s.updates_per_pass);
      return { kind: KINDS.includes(s.kind) ? s.kind : "other", passes, perPass, updates: num(s.updates) ?? (passes ?? 1) * (perPass ?? 1), rows: num(s.sft_rows), prompts: num(s.prompts) };
    });
  const sum = (k) => stages.filter((s) => s.kind === k).reduce((t, s) => t + s.updates, 0);
  return {
    stages,
    imitation: num(rec.updates_imitation) ?? sum("imitation"),
    reinforcement: num(rec.updates_reinforcement) ?? sum("reinforcement"),
    mixed: num(rec.updates_mixed) ?? sum("mixed"),
  };
}

/* ---------------------------------------------------------------- the model */

function groupOf(list) {
  const zs = list.map((s) => s.z);
  return {
    n: list.length,
    mean: mean(zs),
    se: seOf(zs),
    median: quantile(zs, 0.5),
    crowns: list.filter((s) => s.kind === "crowned").length,
    passed: list.filter((s) => s.kind === "crowned" && s.outcome === "passed_merged").length,
    crowned: list.filter((s) => s.kind === "crowned"),
  };
}

export function hardModel(core, ctx) {
  if (!core || typeof core !== "object") return null;
  const allScored = arr(core.entries).filter((e) => e && isNum(e.round) && isNum(e.z));
  const allFiles = arr(core.batches).filter((b) => b && isNum(b.round) && b.recipe && typeof b.recipe === "object");
  if (!allScored.length && !allFiles.length) return null;
  const R = shownRounds(core, ctx);
  const rowOf = new Map(arr(core.rounds).filter((r) => r && isNum(r.round)).map((r) => [r.round, r]));
  const left = new Set(arr(attempt(() => readings.luck(core).leftOut, [])).filter(isNum)); // crowns reverted by hand
  const outcome = (round) => attempt(() => readings.roundOutcome(core, round)?.kind ?? null, null);
  const fate = (round) => attempt(() => readings.fateWords(rowOf.get(round) || null), "");

  // the reference weight change: the median of the winners that ran a single update, over all rounds in the data (else the
  // median of all scored entries).
  const winnerOf = new Map(arr(core.entries).filter((e) => e && e.status === "winner" && isNum(e.round)).map((e) => [`${e.round}:${e.uid}`, e]));
  const isSingle = (u) => u.reinforcement === 1 && u.imitation === 0 && u.mixed === 0;
  const singles = allFiles.filter((b) => isSingle(updatesOf(b))).map((b) => num((winnerOf.get(`${b.round}:${b.uid}`) || {}).step_size)).filter(isNum);
  const everyStep = allScored.map((e) => num(e.step_size)).filter(isNum);
  const ref = singles.length ? quantile(singles, 0.5) : everyStep.length ? quantile(everyStep, 0.5) : null;
  const refKind = singles.length ? "single" : ref === null ? null : "all";
  const heavyAt = isNum(ref) ? HEAVY_TIMES * ref : null;

  // every scored entry of the rounds shown
  const scored = allScored
    .filter((e) => R.has(e.round))
    .map((e) => {
      const crowned = e.status === "winner";
      return {
        round: e.round,
        uid: num(e.uid),
        kind: crowned ? "crowned" : e.anchor_check === "vetoed" ? "easy" : "lost",
        words: attempt(() => readings.resultWords(e, rowOf.get(e.round) || null), ""),
        left: crowned && left.has(e.round),
        outcome: crowned ? outcome(e.round) : null,
        fate: crowned ? fate(e.round) : "",
        step: num(e.step_size),
        time: num(e.train_wall_s),
        drift: num(e.drift),
        z: e.z,
      };
    })
    .sort((a, b) => a.round - b.round || (a.step ?? 0) - (b.step ?? 0));
  for (const s of scored) s.heavy = isNum(s.step) && isNum(heavyAt) && s.step >= heavyAt;
  const withStep = scored.filter((s) => isNum(s.step));

  // 1. the weight change: where most entries sit (10th to 90th percentile), the typical one (median), the heavy ones
  const steps = withStep.map((s) => s.step);
  const heavyAll = withStep.filter((s) => s.heavy);
  const heavyTimes = heavyAll.map((s) => s.time).filter(isNum);
  const limits = core.limits && typeof core.limits === "object" ? core.limits : null;
  const windowS = limits ? num(limits.train_time_s) : null;
  const f1 = {
    scored: scored.length,
    heavy: heavyAll.length,
    typical: quantile(steps, 0.5),
    p10: quantile(steps, 0.1),
    p90: quantile(steps, 0.9),
    tmin: heavyTimes.length ? Math.min(...heavyTimes) : null,
    tmax: heavyTimes.length ? Math.max(...heavyTimes) : null,
    domain: logDomain(withStep.filter((s) => !s.left).map((s) => s.step), heavyAt), // crowns reverted by hand do not set it
    timeTop: Math.max(windowS ?? 0, ...scored.map((s) => s.time).filter(isNum)) / 60,
    windowS,
  };

  // 2. does training harder pay: normal and heavy entries, crowns reverted by hand left out of the means and counts
  const counted = withStep.filter((s) => !s.left);
  const heavy = groupOf(counted.filter((s) => s.heavy));
  const other = groupOf(counted.filter((s) => !s.heavy));
  // the verdict: Welch's t test of the two means, two-sided at 1 in 20 (null with fewer than two in a group, or no spread)
  let verdict = "empty";
  let diff = null;
  let test = null;
  if (counted.length) {
    if (!heavy.n) verdict = "none";
    else {
      test = welchBeyondChance(counted.filter((s) => s.heavy).map((s) => s.z), counted.filter((s) => !s.heavy).map((s) => s.z));
      if (!test) verdict = "few";
      else {
        diff = heavy.mean - other.mean;
        verdict = !test.beyond ? "nobetter" : diff < 0 ? "lower" : "higher";
      }
    }
  }
  // the crown bar on signal, one line per value that applies in the rounds shown
  const bars = [];
  for (const z of arr(core.z_eras)) {
    if (!z || !isNum(z.bar) || !isNum(z.first_round)) continue;
    const first = Math.max(z.first_round, R.first ?? z.first_round);
    const last = Math.min(isNum(z.last_round) ? z.last_round : Infinity, R.last ?? Infinity);
    if (R.first === null || first > last) continue;
    const had = bars.find((b) => b.bar === z.bar);
    if (had) had.spans.push([first, last]);
    else bars.push({ bar: z.bar, spans: [[first, last]] });
  }
  bars.sort((a, b) => a.spans[0][0] - b.spans[0][0]);
  const zs = counted.map((s) => s.z);
  const zLo = Math.min(0, ...zs, ...bars.map((b) => b.bar));
  const zHi = Math.max(0, ...zs, ...bars.map((b) => b.bar));
  const pad = Math.max(0.3, (zHi - zLo) * 0.08);
  const f2 = { heavy, other, verdict, diff, test, bars, yDomain: [zLo - pad, zHi + pad], leftOut: withStep.filter((s) => s.left) };

  // 3. the winners' updates
  const files = allFiles
    .filter((b) => R.has(b.round))
    .map((b) => {
      const u = updatesOf(b);
      const w = winnerOf.get(`${b.round}:${b.uid}`) || null;
      return { round: b.round, uid: num(b.uid), ...u, single: isSingle(u), left: left.has(b.round), fate: fate(b.round), step: w ? num(w.step_size) : null, time: w ? num(w.train_wall_s) : null };
    })
    .sort((a, b) => a.round - b.round);
  const tops = files.flatMap((f) => [f.imitation, f.reinforcement, f.mixed]).filter((v) => v > 0);
  const f3 = {
    files,
    single: files.filter((f) => f.single).length,
    maxR: files.length ? Math.max(...files.map((f) => f.reinforcement)) : null,
    others: files.filter((f) => !f.single),
    mixed: files.some((f) => f.mixed > 0),
    domain: [0.7, Math.max(100, stepUp(Math.max(1, ...tops) * 1.3))],
  };

  return { R, scored, heavyAt, ref, refKind, f1, f2, f3, limits: limitLines(limits) };
}

/* ---------------------------------------------------------------- words */

function stepsReading(m) {
  const f = m.f1;
  if (!f.scored) return "No scored entry in these rounds.";
  const typ = isNum(f.typical) ? fmtW(f.typical) : null;
  if (!f.heavy) return `None of the ${entriesWord(f.scored, "scored")} trained heavily (weight change ${heavyWords(m)})${typ ? `; the typical weight change is ${typ}` : ""}.`;
  let time = "";
  if (isNum(f.tmin)) {
    const a = mins(f.tmin);
    const b = mins(f.tmax);
    time = a === b ? `: ${a} minutes of training${f.heavy > 1 ? " each" : ""}` : `: ${a} to ${b} minutes of training each`;
  }
  return `${fmtInt(f.heavy)} of ${entriesWord(f.scored, "scored")} trained heavily (weight change ${heavyWords(m)}${typ ? `, against a typical ${typ}` : ""})${time}.`;
}

/** the crowns among the heavy entries, in one sentence */
function crownsSentence(g) {
  if (!g.n) return "";
  if (!g.crowns) return g.n === 1 ? "The heavy entry was not crowned." : `None of the ${entriesWord(g.n, "heavy")} was crowned.`;
  const of = g.n === 1 ? "The heavy entry" : `Of the ${entriesWord(g.n, "heavy")},`;
  if (g.crowns === 1) {
    const c = g.crowned[0];
    const clause = FATE_CLAUSE[c.outcome];
    return g.n === 1 ? `The heavy entry was crowned: round ${c.round}${clause ? `, ${clause}` : ""}.` : `${of} 1 was crowned: round ${c.round}${clause ? `, ${clause}` : ""}.`;
  }
  return `${of} ${fmtInt(g.crowns)} were crowned and ${g.passed === 0 ? "none" : fmtInt(g.passed)} passed ${g.passed === 1 ? "its" : "their"} retest.`;
}

function paysReading(m) {
  const f = m.f2;
  if (f.verdict === "empty") return "No scored entry in these rounds.";
  if (f.verdict === "none") return `No entry trained heavily in these rounds (weight change ${heavyWords(m)}), so there is nothing to compare.`;
  const nums = `median signal ${sig(f.heavy.median)} over ${entriesWord(f.heavy.n, "heavy")} against ${sig(f.other.median)} over ${fmtInt(f.other.n)} ${f.other.n === 1 ? "other" : "others"}`;
  const head = f.verdict === "few" ? `Too few heavy entries to compare: ${nums}` : `Heavy training scores ${VERDICT[f.verdict]}: ${nums}`;
  return `${head}. ${crownsSentence(f.heavy)}`.trim();
}

function updatesReading(m) {
  const f = m.f3;
  const n = f.files.length;
  if (!n) return "No crowned file in these rounds.";
  const k = f.single;
  const first = k === n ? `${n === 1 ? "The winner" : `All ${fmtInt(n)} winners`} ran a single update: one reinforcement (GRPO) update.` : k === 0 ? `None of the ${fmtInt(n)} winners ran a single update.` : `${fmtInt(k)} of ${fmtInt(n)} winners ran a single update: one reinforcement (GRPO) update.`;
  const most = k < n && isNum(f.maxR) ? ` No winner ran more than ${f.maxR === 1 ? "one reinforcement update" : `${fmtInt(f.maxR)} reinforcement updates`}.` : "";
  return first + most;
}

/** a crowned file's updates in words: "256 imitation", "32 imitation + 1 reinforcement" */
function updatesWords(f) {
  const parts = [];
  if (f.imitation > 0) parts.push(`${fmtInt(f.imitation)} imitation`);
  if (f.reinforcement > 0) parts.push(`${fmtInt(f.reinforcement)} reinforcement`);
  if (f.mixed > 0) parts.push(`${fmtInt(f.mixed)} mixed`);
  return parts.length ? parts.join(" + ") : "no stage recorded";
}

/** the winners that did not run a single update, in one line; more than four: their count */
function othersLine(m) {
  const o = m.f3.others;
  if (!o.length) return "";
  const head = o.every((f) => f.imitation + f.reinforcement + f.mixed > 1) ? "More than one update" : "The others";
  if (o.length > 4) return `${head}: ${fmtInt(o.length)} winners, listed in the table view.`;
  return `${head}: ${o.map((f) => `round ${f.round}: ${updatesWords(f)}${f.left ? " (reverted by hand)" : ""}`).join(" · ")}.`;
}

export function summary(core, ctx) {
  const m = attempt(() => hardModel(core, ctx), null);
  if (!m) return null;
  const parts = [];
  const f3 = m.f3;
  if (f3.files.length) parts.push(f3.single === f3.files.length ? `${f3.files.length === 1 ? "the winner" : `all ${fmtInt(f3.files.length)} winners`} ran one update` : f3.single === 0 ? "no winner ran one update" : `${fmtInt(f3.single)} of ${fmtInt(f3.files.length)} winners ran one update`);
  const f = m.f2;
  if (f.verdict === "none") parts.push("no heavy training");
  else if (f.verdict === "few") parts.push("too few heavy entries to compare");
  else if (f.verdict !== "empty") parts.push(`heavy training scores ${VERDICT[f.verdict]} (median signal ${sig(f.heavy.median)} against ${sig(f.other.median)})`);
  return parts.length ? parts.join(" · ") : null;
}

/* ---------------------------------------------------------------- the limits */

function limitLines(L) {
  if (!L) return null;
  const v = (k) => num(L[k]);
  const out = [];
  if (v("drift_cap") !== null) out.push({ key: "drift", text: `Behaviour drift cap: ${String(Number(v("drift_cap").toPrecision(3)))}` });
  if (v("train_time_s") !== null) {
    const mn = v("train_time_s") / 60;
    out.push({ key: "time", text: `Training window: ${Number.isInteger(mn) ? fmtInt(mn) : mn.toFixed(1)} minutes` });
  }
  if (v("stages_max") !== null) out.push({ key: "stages", text: `At most ${fmtInt(v("stages_max"))} stages` });
  const pm = v("passes_max");
  const um = v("updates_per_pass_max");
  if (pm !== null || um !== null) out.push({ key: "passes", text: `At most ${[pm !== null ? `${fmtInt(pm)} passes` : null, um !== null ? `${fmtInt(um)} updates per pass` : null].filter(Boolean).join(" and ")} in a stage` });
  const cap = v("token_steps_cap");
  if (cap !== null) {
    const millions = String(Number((cap / 1e6).toFixed(2)));
    const q = v("cost_questions");
    let about = "";
    if (q !== null) {
      const n = fmtInt(Math.round(q / 10) * 10);
      const answers = v("cost_answers");
      const tok = v("cost_answer_tokens");
      about = `, about ${n} questions${answers !== null ? ` at ${fmtInt(answers)} ${answers === 1 ? "answer" : "answers"} each` : ""} at today’s median answer length${tok !== null ? ` (${fmtInt(tok)} tokens)` : ""} and 1 pass; about ${n}/k at k passes`;
    }
    out.push({ key: "cost", text: `Cost cap: ${millions} million token-steps${about}` });
  }
  const round = v("round");
  return out.length ? { lines: out, round } : null;
}

/* ---------------------------------------------------------------- marks */

const colours = (P) => ({ crowned: P.accent, lost: P.grey, easy: P.ink2, reinforcement: P.accent, imitation: P.ink2, mixed: P.ink2 });

/** an entry's mark, with a ring of the page colour around it: crowned a dot, lost a small grey dot, failed the easy check a
 *  cross */
function entryMark(g, P, C, kind, x, y, attrs = {}) {
  if (kind === "easy") {
    // d3's cross is a stroke symbol: a wide stroke in the page colour under it, then the cross itself
    const d = symbolPath("cross", 4.2);
    g.append(svgEl("path", { d, transform: `translate(${x} ${y})`, fill: "none", stroke: P.surface, "stroke-width": 2 + 2 * RING, "stroke-linecap": "round" }));
    const p = svgEl("path", { d, transform: `translate(${x} ${y})`, fill: "none", stroke: C.easy, "stroke-width": 2, "stroke-linecap": "round", ...attrs });
    g.append(p);
    return p;
  }
  const r = kind === "crowned" ? 4.5 : 3;
  g.append(svgEl("circle", { cx: x, cy: y, r: r + RING, fill: P.surface }));
  const c = svgEl("circle", { cx: x, cy: y, r, fill: C[kind], ...attrs });
  g.append(c);
  return c;
}

/** the off-scale marker: a small triangle at the edge pointing out, its value beside it */
function capMark(g, P, fill, x, y, rot, value, side, attrs = {}) {
  const t = svgEl("path", { d: d3.symbol().type(d3.symbolTriangle).size(58)(), transform: `translate(${x} ${y}) rotate(${rot})`, fill, stroke: P.surface, "stroke-width": RING, "paint-order": "stroke", ...attrs });
  g.append(t);
  const v = text(g, side === "left" ? x - 9 : x + 9, y + 4, value, { anchor: side === "left" ? "end" : "start", cls: "t2" });
  v.setAttribute("data-cap", "1");
  return t;
}

function entryTip(s) {
  const rows = [
    { label: "Weight change", text: fmtW(s.step) },
    { label: "Training time", text: isNum(s.time) ? `${mins(s.time)} minutes` : "n/a" },
    { label: "Behaviour drift", text: fmtDrift(s.drift) },
    { label: "Signal", text: sig(s.z, 2) },
  ];
  return { title: `Round ${s.round} · uid ${s.uid ?? "n/a"}`, sub: s.kind === "crowned" && s.fate ? `${s.words} · ${s.fate}` : s.words || RESULT[s.kind], groups: [{ rows }] };
}

const open = (ctx) => (it, e) => {
  const r = it.s ? it.s.round : it.f ? it.f.round : null;
  if (r !== null && ctx && ctx.go) follow(ctx, { round: r }, e);
};

/** dots side by side in a round's column: each moves left or right, as far as the column allows, off the ones placed before */
function dodge(items, half, gap) {
  const placed = [];
  for (const it of items.slice().sort((a, b) => a.cy - b.cy)) {
    let best = 0;
    let bestD = -1;
    for (let i = 0; i < 24; i++) {
      const dx = (i % 2 ? -1 : 1) * Math.ceil(i / 2) * gap;
      if (Math.abs(dx) > half) break;
      const d = placed.reduce((m, p) => Math.min(m, Math.hypot(p.x - (it.cx + dx), p.y - it.cy)), Infinity);
      if (d >= gap) {
        best = dx;
        break;
      }
      if (d > bestD) {
        best = dx;
        bestD = d;
      }
    }
    it.dx = best;
    placed.push({ x: it.cx + best, y: it.cy });
  }
}

const roundScale = (m, x0, x1) => d3.scaleLinear([m.R.first - 0.6, m.R.last + 0.6], [x0, x1]);
const roundTicks = (m) => d3.ticks(m.R.first, m.R.last, 3).filter((v) => Number.isInteger(v));

/* ---------------------------------------------------------------- 1. weight change by round, and training time */

function drawSteps(host, timeHost, m, ctx, P, C) {
  host.replaceChildren();
  if (timeHost) timeHost.replaceChildren();
  const W = Math.floor(host.getBoundingClientRect().width);
  if (!(W > 0)) return;
  const f = m.f1;
  const narrow = W < 560;
  const l = 40;
  const r = 34;
  const H = narrow ? 210 : 240;
  const t = 12;
  const b = H - 8;
  const withTime = timeHost && m.scored.some((s) => isNum(s.time));
  const { svg, g } = frame(host, W, H, `${NAMES.steps}: each scored entry’s weight change on a log scale, by round`);
  const sx = roundScale(m, l, W - r);
  const sy = d3.scaleLog(f.domain, [b, t]);
  const [lo, hi] = f.domain;
  const inY = (v) => sy(Math.max(lo, Math.min(hi, v)));
  if (isNum(f.p10) && isNum(f.p90)) g.refs.append(svgEl("rect", { x: l, width: W - r - l, y: inY(f.p90), height: Math.max(1, inY(f.p10) - inY(f.p90)), fill: P.noise, "data-ref": "most" }));
  for (const v of logTicks(f.domain)) {
    line(g.grid, l, sy(v), W - r, sy(v), P.grid);
    text(g.labels, l - 6, sy(v) + 4, tickWords(v), { anchor: "end" });
  }
  for (const v of roundTicks(m)) line(g.grid, sx(v), b, sx(v), b + 4, P.axis);
  line(g.grid, l, b, W - r, b, P.axis);
  if (isNum(m.heavyAt)) line(g.refs, l, sy(m.heavyAt), W - r, sy(m.heavyAt), P.ink3, { "stroke-dasharray": "4 3", "data-ref": "heavy" });
  const colW = Math.max(6, sx(1) - sx(0));
  const items = m.scored.filter((s) => isNum(s.step)).map((s) => ({ s, cx: sx(s.round), cy: s.step > hi ? t : s.step < lo ? b : sy(s.step) }));
  const byRound = d3.group(items, (it) => it.s.round);
  for (const list of byRound.values()) dodge(list, Math.max(0, colW / 2 - 3), 7);
  // the lost first, then the easy check, then the crowns on top
  const order = { lost: 0, easy: 1, crowned: 2 };
  for (const it of items.slice().sort((a, b) => order[a.s.kind] - order[b.s.kind])) {
    const s = it.s;
    const x = it.cx + it.dx;
    it.px = x;
    it.py = it.cy;
    const attrs = { "data-round": String(s.round), "data-uid": String(s.uid), "data-kind": s.kind };
    if (s.step > hi) capMark(g.marks, P, C[s.kind], x, t + 1, 0, fmtW(s.step), x > W - r - 30 ? "left" : "right", { ...attrs, "data-off": "1" });
    else entryMark(g.marks, P, C, s.kind, x, it.cy, attrs);
  }
  hoverDots(svg, g, W, items, { box: [l, 0, W - r + 10, H], P, show: (it) => entryTip(it.s), open: open(ctx) });
  if (withTime) drawTimes(timeHost, m, ctx, P, C, items, W, l, r);
}

function drawTimes(host, m, ctx, P, C, stepItems, W, l, r) {
  const f = m.f1;
  const H = 96;
  const t = 8;
  const b = H - 26;
  const { svg, g } = frame(host, W, H, "Each scored entry’s training time in minutes, by round");
  const sx = roundScale(m, l, W - r);
  const top = Math.max(1, f.timeTop) * 1.08;
  const sy = d3.scaleLinear([0, top], [b, t]);
  for (const v of linTicks(0, top)) {
    line(g.grid, l, sy(v), W - r, sy(v), v === 0 ? P.axis : P.grid);
    text(g.labels, l - 6, sy(v) + 4, fmtInt(v), { anchor: "end" });
  }
  for (const v of roundTicks(m)) {
    line(g.grid, sx(v), b, sx(v), b + 4, P.axis);
    text(g.labels, sx(v), b + 18, String(v), { anchor: "middle" });
  }
  if (isNum(f.windowS)) line(g.refs, l, sy(f.windowS / 60), W - r, sy(f.windowS / 60), P.ink3, { "data-ref": "window" });
  const dxOf = new Map(stepItems.map((it) => [it.s, it.dx]));
  const items = m.scored.filter((s) => isNum(s.time)).map((s) => ({ s, px: sx(s.round) + (dxOf.get(s) ?? 0), py: sy(s.time / 60) }));
  const order = { lost: 0, easy: 1, crowned: 2 };
  for (const it of items.slice().sort((a, b) => order[a.s.kind] - order[b.s.kind])) entryMark(g.marks, P, C, it.s.kind, it.px, it.py, { "data-round": String(it.s.round), "data-uid": String(it.s.uid), "data-kind": it.s.kind });
  hoverDots(svg, g, W, items, { box: [l, 0, W - r + 10, b + 4], P, show: (it) => entryTip(it.s), open: open(ctx) });
}

/** a key item: a small svg drawn by `draw`, then the words */
function keyItem(draw, words, w = 18) {
  const s = svgEl("svg", { width: w, height: 14, viewBox: `0 0 ${w} 14`, "aria-hidden": "true" });
  draw(s);
  return el("span", { class: "ui-key" }, s, words);
}

/** the result marks' key items, as the plots draw them */
function resultKeys(m, P, C, list) {
  const kinds = new Set(list.map((s) => s.kind));
  const out = [];
  if (kinds.has("crowned")) out.push(keyItem((s) => s.append(svgEl("circle", { cx: 9, cy: 7, r: 4.5, fill: C.crowned })), "crowned"));
  if (kinds.has("lost")) out.push(keyItem((s) => s.append(svgEl("circle", { cx: 9, cy: 7, r: 3, fill: C.lost })), "lost"));
  if (kinds.has("easy")) out.push(keyItem((s) => s.append(svgEl("path", { d: symbolPath("cross", 4.2), transform: "translate(9 7)", fill: "none", stroke: C.easy, "stroke-width": 2, "stroke-linecap": "round" })), "failed the easy check"));
  return out;
}

function stepsKey(m, P, C) {
  const f = m.f1;
  const box = document.createDocumentFragment();
  box.append(...resultKeys(m, P, C, m.scored));
  if (m.scored.some((s) => isNum(s.step) && (s.step > f.domain[1] || s.step < f.domain[0]))) box.append(keyItem((s) => s.append(svgEl("path", { d: d3.symbol().type(d3.symbolTriangle).size(58)(), transform: "translate(9 8)", fill: C.crowned })), "beyond the scale, its value beside it"));
  if (isNum(f.p10)) box.append(keyItem((s) => s.append(svgEl("rect", { x: 1, y: 2, width: 16, height: 10, rx: 1.5, fill: P.noise })), "where most entries sit"));
  box.append(keyItem((s) => s.append(svgEl("line", { x1: 1, x2: 17, y1: 7, y2: 7, stroke: P.ink3, "stroke-width": 1, "stroke-dasharray": "4 3" })), `heavy training: ${heavyWords(m)}${heavyHow(m) ? ` (${heavyHow(m)})` : ""}`));
  if (isNum(f.windowS)) box.append(keyItem((s) => s.append(svgEl("line", { x1: 1, x2: 17, y1: 7, y2: 7, stroke: P.ink3, "stroke-width": 1 })), `training window, ${mins(f.windowS)} minutes (lower row)`));
  return box;
}

function entriesTable(m, ctx) {
  const rows = m.scored.slice().sort((a, b) => b.round - a.round || (b.step ?? 0) - (a.step ?? 0));
  return table({
    columns: [
      { key: "round", label: "Round", num: true, sortable: false, format: (v) => String(v) },
      { key: "uid", label: "uid", num: true, sortable: false, format: (v) => (v === null ? "n/a" : String(v)) },
      { key: "words", label: "Result", get: (s) => (s.kind === "crowned" && s.fate ? `${s.words} · ${s.fate}` : s.words || RESULT[s.kind]) },
      { key: "step", label: "Weight change", num: true, sortable: false, format: (v) => fmtW(v) },
      { key: "time", label: "Training time, minutes", num: true, sortable: false, format: (v) => mins(v) },
      { key: "drift", label: "Behaviour drift", num: true, sortable: false, format: (v) => fmtDrift(v) },
      { key: "z", label: "Signal", num: true, sortable: false, format: (v) => sig(v, 2) },
    ],
    rows,
    href: (s) => (ctx && ctx.href ? ctx.href({ round: s.round }) : null),
    caption: "Every scored entry of the rounds shown: its result, weight change, training time, behaviour drift and signal",
  });
}

/* ---------------------------------------------------------------- 2. does training harder pay */

const BAR_DASH = ["2 3", "7 4", "1 2", "10 3"];

function drawPays(host, m, ctx, P, C) {
  host.replaceChildren();
  const W = Math.floor(host.getBoundingClientRect().width);
  if (!(W > 0)) return;
  const f = m.f2;
  const narrow = W < 560;
  const H = narrow ? 250 : 290;
  const l = 40;
  const r = 14;
  const t = 12;
  const b = H - 26;
  const { svg, g } = frame(host, W, H, `${NAMES.pays}: each scored entry’s weight change (log) against its signal`);
  const sx = d3.scaleLog(m.f1.domain, [l, W - r]);
  const sy = d3.scaleLinear(f.yDomain, [b, t]);
  const [x0, x1] = m.f1.domain;
  const [y0, y1] = f.yDomain;
  for (const v of linTicks(y0, y1)) {
    line(g.grid, l, sy(v), W - r, sy(v), v === 0 ? P.axis : P.grid);
    text(g.labels, l - 6, sy(v) + 4, sig(v, Number.isInteger(v) ? 0 : 1), { anchor: "end" });
  }
  if (!linTicks(y0, y1).includes(0)) line(g.grid, l, sy(0), W - r, sy(0), P.axis);
  for (const v of logTicks(m.f1.domain)) {
    line(g.grid, sx(v), t, sx(v), b, P.grid);
    text(g.labels, sx(v), b + 18, tickWords(v), { anchor: "middle" });
  }
  line(g.grid, l, b, W - r, b, P.axis);
  f.bars.forEach((bar, i) => line(g.refs, l, sy(bar.bar), W - r, sy(bar.bar), P.ink2, { "stroke-dasharray": BAR_DASH[i % BAR_DASH.length], "data-bar": String(bar.bar) }));
  if (isNum(m.heavyAt)) line(g.refs, sx(m.heavyAt), t, sx(m.heavyAt), b, P.ink3, { "stroke-dasharray": "4 3", "data-ref": "heavy" });
  const items = [];
  const order = { lost: 0, easy: 1, crowned: 2 };
  for (const s of m.scored.filter((x) => isNum(x.step)).sort((a, b) => order[a.kind] - order[b.kind])) {
    const offX = s.step > x1 ? 1 : s.step < x0 ? -1 : 0;
    const offY = s.z > y1 ? 1 : s.z < y0 ? -1 : 0;
    const px = offX > 0 ? W - r - 2 : offX < 0 ? l + 2 : sx(s.step);
    const py = offY > 0 ? t + 2 : offY < 0 ? b - 2 : sy(s.z);
    const attrs = { "data-round": String(s.round), "data-uid": String(s.uid), "data-kind": s.kind };
    if (offX || offY) {
      const rot = offX && offY ? (offY > 0 ? (offX > 0 ? 45 : -45) : offX > 0 ? 135 : -135) : offX ? (offX > 0 ? 90 : -90) : offY > 0 ? 0 : 180;
      const value = [offX ? fmtW(s.step) : null, offY ? `signal ${sig(s.z)}` : null].filter(Boolean).join(" · ");
      capMark(g.marks, P, C[s.kind], px, py, rot, value, px > W / 2 ? "left" : "right", { ...attrs, "data-off": "1" });
    } else entryMark(g.marks, P, C, s.kind, px, py, attrs);
    items.push({ s, px, py });
  }
  hoverDots(svg, g, W, items, { box: [l, 0, W, b + 4], P, show: (it) => entryTip(it.s), open: open(ctx) });
}

function paysKey(m, P, C) {
  const f = m.f2;
  const box = document.createDocumentFragment();
  const list = m.scored.filter((s) => isNum(s.step));
  box.append(...resultKeys(m, P, C, list));
  const [x0, x1] = m.f1.domain;
  const [y0, y1] = f.yDomain;
  if (list.some((s) => s.step > x1 || s.step < x0 || s.z > y1 || s.z < y0)) box.append(keyItem((s) => s.append(svgEl("path", { d: d3.symbol().type(d3.symbolTriangle).size(58)(), transform: "translate(9 8)", fill: C.crowned })), "beyond the scale, its values beside it"));
  f.bars.forEach((bar, i) => {
    const spans = bar.spans.map(([a, z]) => (a === z ? `round ${a}` : `rounds ${a} to ${z}`)).join(" and ");
    box.append(keyItem((s) => s.append(svgEl("line", { x1: 1, x2: 17, y1: 7, y2: 7, stroke: P.ink2, "stroke-width": 1, "stroke-dasharray": BAR_DASH[i % BAR_DASH.length] })), `crown bar ${bar.bar} (${spans})`));
  });
  box.append(keyItem((s) => s.append(svgEl("line", { x1: 9, x2: 9, y1: 0, y2: 14, stroke: P.ink3, "stroke-width": 1, "stroke-dasharray": "4 3" })), `heavy training: ${heavyWords(m)}${heavyHow(m) ? ` (${heavyHow(m)})` : ""}`));
  return box;
}

function groupTable(m) {
  const f = m.f2;
  const meanWords = (g) => (isNum(g.mean) ? `${sig(g.mean, 2)}${isNum(g.se) ? ` ± ${g.se.toFixed(2)}` : ""}` : "n/a");
  return table({
    columns: [
      { key: "name", label: "Group" },
      { key: "n", label: "Entries", num: true, sortable: false, get: (r) => fmtInt(r.g.n) },
      { key: "mean", label: "Mean signal ± standard error", num: true, sortable: false, get: (r) => meanWords(r.g) },
      { key: "median", label: "Median signal", num: true, sortable: false, get: (r) => sig(r.g.median, 2) },
      { key: "crowns", label: "Crowns", num: true, sortable: false, get: (r) => fmtInt(r.g.crowns) },
      { key: "passed", label: "Passed their retest", num: true, sortable: false, get: (r) => fmtInt(r.g.passed) },
    ],
    rows: [
      { name: `normal (under ${isNum(m.heavyAt) ? sig2(m.heavyAt) : "n/a"})`, g: f.other },
      { name: `heavy (${heavyWords(m)})`, g: f.heavy },
    ],
    caption: "Scored entries by weight change: how many, their mean signal with its standard error, their median signal, their crowns and the crowns that passed their retest",
  });
}

function groupNote(m) {
  const f = m.f2;
  const out = [];
  if (f.test && isNum(f.diff)) out.push(`The two group means differ by ${sig(f.diff, 2)}; for groups of ${fmtInt(f.heavy.n)} and ${fmtInt(f.other.n)} entries that is ${f.test.beyond ? "more than" : "within what"} chance gives (Welch’s t test, ${pWords(f.test.p)}).`);
  if (f.leftOut.length) {
    const who = f.leftOut.map((s) => `round ${s.round}’s crown (weight change ${fmtW(s.step)})`);
    out.push(`Left out of the means and the counts: ${who.length > 1 ? `${who.slice(0, -1).join(", ")} and ${who[who.length - 1]}` : who[0]}, reverted by hand.`);
  }
  return out.join(" ");
}

/* ---------------------------------------------------------------- 3. the winners' updates */

function drawUpdates(host, m, ctx, P, C) {
  host.replaceChildren();
  const W = Math.floor(host.getBoundingClientRect().width);
  if (!(W > 0)) return;
  const f = m.f3;
  const H = W < 560 ? 190 : 210;
  const l = 48;
  const r = 14;
  const t = 12;
  const b = H - 26;
  const { svg, g } = frame(host, W, H, `${NAMES.updates}: each crowned file’s updates by kind, on a log scale, by round`);
  const sx = roundScale(m, l, W - r);
  const sy = d3.scaleLog(f.domain, [b, t]);
  for (const v of logTicks([1, f.domain[1]])) {
    line(g.grid, l, sy(v), W - r, sy(v), P.grid);
    text(g.labels, l - 6, sy(v) + 4, tickWords(v), { anchor: "end" });
  }
  line(g.grid, l, b, W - r, b, P.axis);
  for (const v of roundTicks(m)) {
    line(g.grid, sx(v), b, sx(v), b + 4, P.axis);
    text(g.labels, sx(v), b + 18, String(v), { anchor: "middle" });
  }
  const items = [];
  for (const file of f.files) {
    const marks = KINDS.filter((k) => file[k] > 0).map((k) => ({ k, v: file[k] }));
    marks.forEach((mk, i) => {
      const same = marks.filter((o) => Math.abs(sy(o.v) - sy(mk.v)) < 9);
      const dx = same.length > 1 ? (same.indexOf(mk) - (same.length - 1) / 2) * 9 : 0;
      const x = sx(file.round) + dx;
      const y = sy(mk.v);
      const attrs = { "data-round": String(file.round), "data-update": mk.k, "data-n": String(mk.v) };
      if (mk.k === "reinforcement") {
        g.marks.append(svgEl("circle", { cx: x, cy: y, r: 4.5 + RING, fill: P.surface }));
        g.marks.append(svgEl("circle", { cx: x, cy: y, r: 4.5, fill: C.reinforcement, ...attrs }));
      } else if (mk.k === "imitation") g.marks.append(svgEl("path", { d: symbolPath("square", 4.5), transform: `translate(${x} ${y})`, fill: C.imitation, stroke: P.surface, "stroke-width": RING, "paint-order": "stroke", ...attrs }));
      else g.marks.append(svgEl("path", { d: symbolPath("diamond", 4.5), transform: `translate(${x} ${y})`, fill: P.surface, stroke: C.mixed, "stroke-width": 1.6, ...attrs }));
      items.push({ f: file, px: x, py: y });
      void i;
    });
  }
  hoverDots(svg, g, W, items, { box: [l, 0, W, b + 4], P, show: (it) => fileTip(it.f), open: open(ctx) });
}

function stagesWords(f) {
  if (!f.stages.length) return "none recorded";
  const n = new Map();
  for (const s of f.stages) n.set(s.kind, (n.get(s.kind) || 0) + 1);
  return [...n.entries()].map(([k, c]) => `${fmtInt(c)} ${k === "other" ? "other" : k}`).join(", ");
}

/** per stage values in one cell: one value when every stage has it, else each stage's in order; a missing value is 1 */
function perStage(f, key) {
  if (!f.stages.length) return "n/a";
  const vs = f.stages.map((s) => fmtInt(s[key] ?? 1));
  return vs.every((v) => v === vs[0]) ? vs[0] : vs.join(" · ");
}

function fileTip(f) {
  const rows = [
    { label: "Reinforcement (GRPO) updates", text: fmtInt(f.reinforcement) },
    { label: "Imitation (SFT) updates", text: fmtInt(f.imitation) },
  ];
  if (f.mixed > 0) rows.push({ label: "Mixed-stage updates", text: fmtInt(f.mixed) });
  rows.push({ label: "Stages", text: stagesWords(f) });
  return { title: `Round ${f.round} · uid ${f.uid ?? "n/a"}`, sub: f.fate || null, groups: [{ rows }] };
}

function updatesKey(m, P, C) {
  const box = document.createDocumentFragment();
  const f = m.f3;
  if (f.files.some((x) => x.reinforcement > 0)) box.append(keyItem((s) => s.append(svgEl("circle", { cx: 9, cy: 7, r: 4.5, fill: C.reinforcement })), "reinforcement (GRPO) updates"));
  if (f.files.some((x) => x.imitation > 0)) box.append(keyItem((s) => s.append(svgEl("path", { d: symbolPath("square", 4.5), transform: "translate(9 7)", fill: C.imitation })), "imitation (SFT) updates"));
  if (f.mixed) box.append(keyItem((s) => s.append(svgEl("path", { d: symbolPath("diamond", 4.5), transform: "translate(9 7)", fill: P.surface, stroke: C.mixed, "stroke-width": 1.6 })), "mixed-stage updates"));
  return box;
}

function filesTable(m, ctx) {
  return table({
    columns: [
      { key: "round", label: "Round", num: true, sortable: false, format: (v) => String(v) },
      { key: "uid", label: "uid", num: true, sortable: false, format: (v) => (v === null ? "n/a" : String(v)) },
      { key: "stages", label: "Stages", get: (f) => stagesWords(f) },
      { key: "passes", label: "Passes", num: true, sortable: false, get: (f) => perStage(f, "passes") },
      { key: "perPass", label: "Updates per pass", num: true, sortable: false, get: (f) => perStage(f, "perPass") },
      { key: "imitation", label: "Imitation (SFT) updates", num: true, sortable: false, format: (v) => fmtInt(v) },
      { key: "reinforcement", label: "Reinforcement (GRPO) updates", num: true, sortable: false, format: (v) => fmtInt(v) },
      { key: "step", label: "Weight change", num: true, sortable: false, format: (v) => fmtW(v) },
      { key: "time", label: "Training time, minutes", num: true, sortable: false, format: (v) => mins(v) },
      { key: "fate", label: "Fate", get: (f) => f.fate || "n/a" },
    ],
    rows: m.f3.files.slice().reverse(),
    href: (f) => (ctx && ctx.href ? ctx.href({ round: f.round }) : null),
    caption: "Each crowned file of the rounds shown: its stages, passes and updates per pass, its updates by kind, its weight change, training time and fate",
  });
}

/* ---------------------------------------------------------------- the block */

function howNodes(m) {
  return [
    el("p", {}, "Every figure reads the rounds named at the top. A scored entry is one with a signal; duplicates, entries that were not trained and updates too small to count have none and are not shown."),
    el("p", {}, `Weight change: how far training moved an entry’s weights from the defending model. Entries trained with the same recipe have similar weight changes. The typical weight change is the median over the scored entries shown; “where most entries sit” is the band from their 10th to their 90th percentile. An entry trained heavily has a weight change of ${heavyWords(m)}: ${HEAVY_TIMES} times the typical weight change of a winner that ran a single update, over all rounds${m.refKind === "all" ? " (no such winner exists, so the typical weight change of all scored entries stands in)" : ""}.`),
    el("p", {}, "Signal: an entry’s gain over the defending model divided by its uncertainty. A crown needs a signal above the crown bar, which was 0.5 up to round 162 and 1.5 from round 163. Behaviour drift: how far an entry’s answers moved from the defending model’s answers. Training time: how long the entry’s training ran. Failed the easy check: the entry did badly on the easy check questions, a fixed set of easy questions mixed into each test to check that an entry has not broken."),
    el("p", {}, "Does training harder pay: the scored entries are split at that heavy-training weight change. A group’s mean signal is an estimate, so the table gives it with its standard error. The two means are compared by Welch’s t test, two-sided, at 1 in 20 (each group with its own spread, so a handful of heavy entries needs a large difference): a difference that chance gives more often than that reads as no better; beyond it, heavy training scores lower or higher. The answer gives each group’s median signal and its count. Crowns reverted by hand are left out of the means and the counts, and do not set the scales; an entry beyond a scale is a small triangle at its edge with its value beside it."),
    el("p", {}, "Updates: a recipe trains in stages. An imitation (SFT, supervised fine-tuning) stage trains the model to reproduce the answers written in the file; a reinforcement (GRPO, group relative policy optimisation) stage samples several answers to each prompt and moves the model towards the ones that scored better. A stage’s updates are its passes times its updates per pass, a missing value counting as the default, 1. A mixed stage has both kinds of rows and counts in neither kind."),
    el("p", {}, "Limits: from the validator’s rules. Token-steps are the tokens trained on times the passes."),
  ];
}

function draw(mount, core, ctx, m) {
  const P = pal();
  const C = colours(P);
  const root = el("div", { class: "th" });
  root.dataset.first = String(m.R.first ?? "");
  root.dataset.last = String(m.R.last ?? "");
  mount.append(root);

  // the head: the rounds read (range.js shownRounds: the page's range, whose picker every block follows; named once) and how
  // it is measured
  const range = m.R.text ? `${cap1(m.R.text)}: ${entriesWord(m.f1.scored, "scored")} and ${fmtInt(m.f3.files.length)} crowned ${m.f3.files.length === 1 ? "file" : "files"}` : "";
  root.append(el("div", { class: "th-head" }, el("p", { class: "th-range" }, range)), el("details", { class: "ui-how th-how" }, el("summary", {}, "How it is measured"), el("div", { class: "ui-how-t" }, ...howNodes(m))));

  // 1. weight change by round, and training time under it
  let stepsHost = null;
  let timeHost = null;
  if (m.f1.scored) {
    const f1 = figure({ name: NAMES.steps, reading: stepsReading(m), legend: stepsKey(m, P, C), width: "full" });
    f1.el.classList.add("th-fig", "th-steps");
    Object.assign(f1.el.dataset, { scored: String(m.f1.scored), heavy: String(m.f1.heavy), typical: String(m.f1.typical ?? ""), p10: String(m.f1.p10 ?? ""), p90: String(m.f1.p90 ?? ""), tmin: String(m.f1.tmin ?? ""), tmax: String(m.f1.tmax ?? "") });
    stepsHost = el("div", { class: "th-plot" });
    timeHost = m.scored.some((s) => isNum(s.time)) ? el("div", { class: "th-plot th-time" }) : null;
    f1.plot.append(el("p", { class: "th-axis" }, "Weight change (log scale)"), stepsHost, timeHost ? el("p", { class: "th-axis" }, "Training time, minutes") : null, timeHost, tableView(() => entriesTable(m, ctx)));
    root.append(f1.el);
  }

  // 2. does training harder pay
  let paysHost = null;
  if (m.f2.verdict !== "empty") {
    const f = m.f2;
    const f2 = figure({ name: NAMES.pays, reading: paysReading(m), legend: paysKey(m, P, C), width: "full" });
    f2.el.classList.add("th-fig", "th-pays");
    const ds = { verdict: f.verdict, nHeavy: f.heavy.n, nOther: f.other.n, meanHeavy: f.heavy.mean, meanOther: f.other.mean, seHeavy: f.heavy.se, seOther: f.other.se, medianHeavy: f.heavy.median, medianOther: f.other.median, diff: f.diff, t: f.test?.t, df: f.test?.df, p: f.test?.p, crownsHeavy: f.heavy.crowns, passedHeavy: f.heavy.passed };
    for (const [k, v] of Object.entries(ds)) f2.el.dataset[k] = v === null || v === undefined ? "" : String(v);
    paysHost = el("div", { class: "th-plot" });
    const note = groupNote(m);
    f2.plot.append(el("p", { class: "th-axis" }, "Signal"), paysHost, el("p", { class: "th-axis th-x" }, "Weight change (log scale)"), el("div", { class: "th-groups" }, groupTable(m)), note ? el("p", { class: "th-note" }, note) : null);
    root.append(f2.el);
  }

  // 3. the winners' updates
  let updHost = null;
  if (m.f3.files.length) {
    const f3 = figure({ name: NAMES.updates, reading: updatesReading(m), context: othersLine(m) || null, legend: updatesKey(m, P, C), width: "full" });
    f3.el.classList.add("th-fig", "th-updates");
    Object.assign(f3.el.dataset, { files: String(m.f3.files.length), single: String(m.f3.single), maxR: String(m.f3.maxR ?? "") });
    updHost = el("div", { class: "th-plot" });
    f3.plot.append(el("p", { class: "th-axis" }, "Updates (log scale)"), updHost, tableView(() => filesTable(m, ctx)));
    root.append(f3.el);
  }

  // 4. the limits
  if (m.limits) {
    const lim = el("section", { class: "th-limits" }, el("div", { class: "th-name" }, NAMES.limits), el("ul", { class: "th-list" }, ...m.limits.lines.map((x) => el("li", { "data-limit": x.key }, x.text))));
    if (isNum(m.limits.round)) lim.append(el("p", { class: "th-note" }, `These are the rules of round ${m.limits.round}.`));
    root.append(lim);
  }

  if (stepsHost) drawSteps(stepsHost, timeHost, m, ctx, P, C);
  if (paysHost) drawPays(paysHost, m, ctx, P, C);
  if (updHost) drawUpdates(updHost, m, ctx, P, C);
}

export function render(mount, core, ctx) {
  if (!mount) return;
  const waiting = WAITING.get(mount);
  if (waiting) {
    waiting.disconnect();
    WAITING.delete(mount);
  }
  let m = null;
  try {
    m = hardModel(core, ctx);
  } catch (err) {
    console.error("how hard entries train: the data could not be read", err);
    mount.replaceChildren();
    return;
  }
  if (!m || (!m.f1.scored && !m.f3.files.length && !m.limits)) return void mount.replaceChildren(); // nothing to show
  // a placeholder before measuring: an empty mount hides its section (styles.css .sec), and a hidden one has no width
  mount.replaceChildren(el("div", { class: "th-wait" }));
  const go = () => {
    try {
      mount.replaceChildren();
      draw(mount, core, ctx, m);
    } catch (err) {
      console.error("how hard entries train failed to draw", err);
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
