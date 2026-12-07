// habits.js - "Habits" on Progress: how the defending model answers, round by round, and whether a merged crown changes it
// on questions its file did not train on. A habit (does it loop, does it keep going after it has its answer, does it change
// its mind, does it stop without an answer, does it check itself) is measured on every answer of a round, thousands of
// them, so it moves long before the pass rate can show anything.
//
//   render(mount, core, ctx)   a page section's contract: clears mount, idempotent, never throws. It fetches data/habits.json
//                              itself (load) and draws when the file has come and the mount has a width (a zero-height
//                              placeholder meanwhile; a mount in a closed fold-out is drawn once it gets one). Without the
//                              file it draws nothing, so the mount takes no room.
//   load(core)                 -> Promise<file | null>   the build's file, one request per build (keyed by core.meta.build_id)
//   summary(core, file, ctx?)  -> null | text   the closed fold-out's line, from the same code as the readings: "Looping is
//                              down 30% since round 168 · merged crowns cut looping on untrained questions by 0.4 points"
//   habitModel(file, core, ctx, view?) -> null | the model (pure, for tests)
//
// Three figures, each with its key above it; values are in the reading lines and the hover, never on a plot (nothing is
// printed on a plot but the axis numbers):
//   (a) the defending model's habits, round by round: one small panel per habit on one round axis, the round's value with
//       its 95% range, a thin mark at each round whose defending model is a newly merged crown; length in tokens as one
//       panel with passed and failed answers (medians). Each panel's line: its latest value, its first, and whether it moved
//       (the change against two standard errors of the difference; within it "no measurable change").
//   (b) does a merged crown change habits on questions its file did not train on? The pooled effect per habit with its 95%
//       range, a zero line, one scale per kind (points for rates and shares, the count's unit, tokens); "Crowning round |
//       Retest" when the file has the retest (default the retest: a crown is the entry that scored highest in its own round).
//   (c) one round at a time: each entry of the round against the defending model, the paired difference per habit with its
//       range. The round is the page's selected one when it has habits, else the latest round shown with entries; a click on
//       a round in (a) selects it.
//
// Data: data/habits.json { habits: [{ id, name, kind: rate | share | count | tokens, unit, lower_is_better }], rounds:
// [{ round, merged, defender: { answers, questions, values: { id: { v, se, n } }, tokens_passed, tokens_failed: { median,
// n } }, entries: [{ uid, role, file_known, questions, diffs: { id: { d, se, n } } }] }], pooled, pooled_retest: { id: { d,
// lo, hi, crowns } }, first_round, last_round }. Rates and shares are fractions (shown in % and their differences in
// points), counts and tokens in their own units. Any field may be missing. Names, kinds and units come from habits[].
// The rounds read come from range.js shownRounds().

import { el, svgEl, fmtInt, fmtNum, fmtPct, plural, MINUS } from "./util.js";
import { figure, seg, table } from "./ui.js";
import { pal, tip } from "./charts.js";
import { frame, line, tableView, hoverDots, RING } from "./panels.js";
import { shownRounds } from "./range.js";

const FILE = "data/habits.json";
const Z = 1.96; // a 95% range: ± 1.96 standard errors
const KINDS = new Set(["rate", "share", "count", "tokens"]);
const FAMILY = { rate: "points", share: "points", count: "count", tokens: "tokens" };
const VIEWS = { crowning: { field: "pooled", label: "Crowning round" }, retest: { field: "pooled_retest", label: "Retest" } };
const VIEW_KEY = "aw-habits-view";
const DEFAULT_VIEW = "retest";
const TILTED = "Measured in the crowning round: a crown is the entry that scored highest that round, so a habit that goes with passing is tilted there.";
const FEW_CROWNS = 5; // under this many crowns the pooled answer says it can rule little out
const MIN_K = 5; // a rate counted fewer times than this in a round is too rare to call a move
const FAINT = 0.35; // an untrusted entry's marks
const NAMES = {
  rounds: "The defending model’s habits, round by round",
  pooled: "Does a crown change habits on questions it did not train on?",
  round: "Each entry against the defending model, one round",
};

const isNum = (v) => typeof v === "number" && Number.isFinite(v);
const num = (v) => (isNum(v) ? v : null);
const obj = (v) => (v && typeof v === "object" && !Array.isArray(v) ? v : {});
const arr = (v) => (Array.isArray(v) ? v : []);
const lowerFirst = (s) => (s ? s.charAt(0).toLowerCase() + s.slice(1) : s);
const upperFirst = (s) => (s ? s.charAt(0).toUpperCase() + s.slice(1) : s);

function attempt(fn, fallback) {
  try {
    return fn();
  } catch {
    return fallback;
  }
}

/** a signed number: "+0.4", "−0.4", "0.0"; whole numbers grouped ("+1,403") */
function sgn(v, digits = 1) {
  if (!isNum(v)) return "n/a";
  const s = digits === 0 ? fmtInt(Math.abs(v)) : Math.abs(v).toFixed(digits);
  if (Number(s.replace(/,/g, "")) === 0) return (0).toFixed(digits);
  return (v > 0 ? "+" : MINUS) + s;
}

/* ---------------------------------------------------------------- the file, once per build */

const cache = { key: null, promise: null, data: undefined }; // data: undefined while it loads, null when the build has none
const buildKey = (core) => String(core?.meta?.build_id ?? core?.meta?.built_at ?? "");

/** a usable file: an object with a habit or a round */
function valid(d) {
  return Boolean(d && typeof d === "object" && (arr(d.habits).length || arr(d.rounds).length));
}

/** The build's file: a promise of it, or of null when the build has none. One request per build, however often it is
 *  called; a new build fetches past any cached copy. */
export function load(core) {
  const key = buildKey(core);
  if (cache.key === key && cache.promise) return cache.promise;
  const fresh = cache.key !== null;
  cache.key = key;
  cache.data = undefined;
  const p = (async () => {
    let d = null;
    try {
      const res = await fetch(fresh ? `${FILE}?t=${Date.now()}` : FILE, { cache: fresh ? "no-store" : "no-cache" });
      d = res.ok ? await res.json() : null;
    } catch {
      d = null; // no file, or not JSON: an older build
    }
    const v = valid(d) ? d : null;
    if (cache.key === key) cache.data = v;
    return v;
  })();
  cache.promise = p;
  return p;
}

/* ---------------------------------------------------------------- reading the file */

/** the words after a number: "of answers that hit the length limit" from "share of answers that hit the length limit" (the
 *  number's own % is the page's), "self-checks per answer" as it is */
const unitWords = (u) => (typeof u === "string" ? u.trim().replace(/^%\s*/, "").replace(/^share of\s+/i, "of ") : "");

function habitsOf(file) {
  const seen = new Set();
  const out = [];
  for (const h of arr(file?.habits)) {
    if (!h || typeof h.id !== "string" || !h.id || seen.has(h.id)) continue;
    seen.add(h.id);
    const kind = KINDS.has(h.kind) ? h.kind : "rate";
    out.push({ id: h.id, name: typeof h.name === "string" && h.name.trim() ? h.name.trim() : h.id, kind, family: FAMILY[kind], unit: unitWords(h.unit), lower: typeof h.lower_is_better === "boolean" ? h.lower_is_better : null });
  }
  return out;
}

function roundsOf(file) {
  return arr(file?.rounds)
    .filter((r) => r && isNum(r.round))
    .sort((a, b) => a.round - b.round);
}

/** a round's value of a habit: { v, se, n } (a rate, a mean share, a mean count), or null; on all the round's questions
 *  (values) or on the questions in the pool in every round (values_same) */
function valueAt(r, h, field = "values") {
  const x = obj(obj(obj(r.defender)[field])[h.id]);
  if (!isNum(x.v)) return null;
  // the file's own 95% range when it gives one (for a rate never narrower than the Wilson interval), else ± 1.96 se
  const se = num(x.se);
  const lo = isNum(x.lo) ? x.lo : se !== null ? Math.max(0, x.v - Z * se) : null;
  const hi = isNum(x.hi) ? x.hi : se !== null ? x.v + Z * se : null;
  return { v: x.v, se, n: num(x.n), k: num(x.k), lo, hi };
}

/** a round's median length of passed or failed answers: { v, n }, or null */
function tokensAt(r, which) {
  const x = obj(obj(r.defender)[which]);
  return isNum(x.median) ? { v: x.median, n: num(x.n) } : null;
}

/** an entry's paired difference from the defending model on a habit: { d, se, n }, or null */
function diffAt(e, h) {
  const x = obj(obj(e.diffs)[h.id]);
  if (!isNum(x.d)) return null;
  const se = num(x.se);
  const lo = isNum(x.lo) ? x.lo : se !== null ? x.d - Z * se : null;
  const hi = isNum(x.hi) ? x.hi : se !== null ? x.d + Z * se : null;
  return { d: x.d, se, n: num(x.n), lo, hi, k: num(x.k), kd: num(x.k_defender), nd: num(x.n_defender) };
}

/** what a rate's count is of: "answers", or "questions" when the file's unit says so */
const countNoun = (h) => (/^of\s+questions\b/i.test(h.unit) ? "questions" : "answers");

/** a rate's count: "3 of 4,012 answers" */
const countWords = (h, k, n) => (isNum(k) && isNum(n) ? `${fmtInt(k)} of ${fmtInt(n)} ${countNoun(h)}` : null);

/** a habit's pooled effect of a merged crown in a view: { d, lo, hi, crowns }, or null */
function pooledAt(file, view, h) {
  const x = obj(obj(file?.[VIEWS[view].field])[h.id]);
  return isNum(x.d) ? { d: x.d, lo: num(x.lo), hi: num(x.hi), crowns: num(x.crowns) } : null;
}

/* ---------------------------------------------------------------- numbers in words */

/** points from a rate or a share (a fraction); the count's and the tokens' own units otherwise */
const scaleOf = (h) => (h.family === "points" ? 100 : 1);
const digitsOf = (h, v) => (h.family === "tokens" ? 0 : h.family === "count" ? 2 : Math.abs(v) < 1 ? 2 : 1);

/** the words after a value: the file's for rates and shares ("of answers that hit the length limit"), "per answer" for a
 *  count (a mean per answer; its description is in About), the file's for tokens ("output tokens") */
const unitOf = (h) => (h.family === "count" ? "per answer" : h.family === "tokens" ? h.unit || "tokens" : h.unit);

/** a value with its unit: "3.1% of answers", "0.59 per answer", "19,970 output tokens" */
function valueWords(h, v, unit = true) {
  const u = unit && unitOf(h) ? ` ${unitOf(h)}` : "";
  if (h.family === "points") return `${fmtPct(v, Math.abs(v) < 0.01 ? 2 : 1)}${u}`; // a rare rate keeps two decimals: 0.11%
  if (h.family === "count") return `${fmtNum(v, 2)}${u}`;
  return `${fmtInt(v)}${u}`;
}

/** a difference's unit: points for rates and shares, the habit's own otherwise */
const diffUnit = (h) => (h.family === "points" ? "points" : unitOf(h));

/** a difference with its sign and unit: "−0.4 points", "+0.05 per answer", "+120 tokens" */
function diffWords(h, d, unit = true) {
  const v = d * scaleOf(h);
  const digits = h.family === "points" ? 1 : h.family === "count" ? 2 : 0;
  const u = unit ? diffUnit(h) : "";
  return `${sgn(v, digits)}${u ? ` ${u}` : ""}`;
}

/** a difference's size, no sign: "0.4 points" */
function sizeWords(h, d, unit = true) {
  const v = Math.abs(d * scaleOf(h));
  const digits = h.family === "points" ? 1 : h.family === "count" ? 2 : 0;
  const u = unit ? diffUnit(h) : "";
  return `${digits ? v.toFixed(digits) : fmtInt(v)}${u ? ` ${u}` : ""}`;
}

/** the axis number of a value on a habit's scale: "4%", "0.30", "800" */
function tickWords(h, v, step) {
  if (h.family === "points") return fmtPct(v, step * 100 >= 1 ? 0 : 1);
  if (h.family === "count") return fmtNum(v, step >= 1 ? 0 : step >= 0.1 ? 1 : 2);
  return fmtInt(v);
}

/** the axis number of a difference: "+0.5", "0", "−200" */
function diffTick(h, v, step) {
  if (Math.abs(v) < 1e-12) return "0";
  const s = v * scaleOf(h);
  const st = step * scaleOf(h);
  return sgn(s, st >= 1 ? 0 : st >= 0.1 ? 1 : 2);
}

/* ---------------------------------------------------------------- the model */

/** The change of a habit from the first to the last round shown that has it. A move only when the two ranges do not overlap
 *  or the difference is beyond two standard errors, and never for a rate counted fewer than MIN_K times in either round
 *  (few: too few to tell). judged: there is a range or a standard error to judge by. */
function changeOf(pts) {
  if (pts.length < 2) return null;
  const a = pts[0];
  const b = pts[pts.length - 1];
  const d = b.v - a.v;
  const se = isNum(a.se) && isNum(b.se) ? Math.sqrt(a.se ** 2 + b.se ** 2) : null;
  const ranged = isNum(a.lo) && isNum(a.hi) && isNum(b.lo) && isNum(b.hi);
  const apart = ranged && (a.hi < b.lo || b.hi < a.lo);
  const beyond = se !== null && se > 0 && Math.abs(d) > 2 * se;
  const few = (isNum(a.k) && a.k < MIN_K) || (isNum(b.k) && b.k < MIN_K);
  const judged = se !== null || ranged;
  return { a, b, d, se, few, judged, measurable: judged && !few && (apart || beyond), z: se ? d / se : null };
}

/** The line of a habit's panel in (a), words first: "Flip-flops: 0.59 per answer in round 186 on the same questions, no
 *  measurable change since round 168 (on all questions 0.85 to 0.48: the test's mix changed)". A move is called only on the
 *  same questions; on all questions alone the line gives the two values. Length's passed and failed answers: their medians. */
function panelReading(h, s) {
  if (s.split) {
    const at = [...s.passed, ...s.failed].reduce((m, p) => Math.max(m, p.round), -Infinity);
    const p = s.passed.find((x) => x.round === at);
    const f = s.failed.find((x) => x.round === at);
    const parts = [p ? `passed ${fmtInt(p.v)}` : null, f ? `failed ${fmtInt(f.v)}` : null].filter(Boolean);
    return parts.length ? `${s.name}: ${parts.join(" · ")} ${unitOf(h)} in round ${at} on all questions (medians)` : `${s.name}: no answers in the rounds shown`;
  }
  const pts = s.points;
  if (!pts.length) return `${h.name}: no value in the rounds shown`;
  const b = pts[pts.length - 1];
  const med = h.kind === "tokens" ? " (median)" : "";
  const head = `${h.name}: ${valueWords(h, b.v)}${med} in round ${b.round} on ${s.basis === "same" ? "the same questions" : "all questions"}`;
  if (pts.length < 2) return head;
  const a = pts[0];
  if (s.basis !== "same") return `${head} (${valueWords(h, a.v, false)} in round ${a.round})`;
  const c = s.change;
  const verdict = !c || !c.judged
    ? `${valueWords(h, a.v, false)} in round ${a.round}`
    : c.few
      ? `too few to tell since round ${a.round} (${fmtInt(a.k ?? 0)} and ${fmtInt(b.k ?? 0)} ${countNoun(h)})`
      : c.measurable
        ? `${c.d < 0 ? "down" : "up"} ${sizeWords(h, c.d)} since round ${a.round}`
        : `no measurable change since round ${a.round}`;
  // the all-questions line moved while the same questions did not: the test's mix, not the model
  const o = s.otherChange;
  const note = c && c.judged && !c.few && !c.measurable && o && o.measurable ? ` (on all questions ${valueWords(h, o.a.v, false)} to ${valueWords(h, o.b.v, false)}: the test’s mix changed)` : "";
  return `${head}, ${verdict}${note}`;
}

/** the habit that moved most (the largest change against its standard error), when any moved measurably */
function movedMost(series) {
  const moved = series.filter((s) => s.change && s.change.measurable && isNum(s.change.z));
  if (!moved.length) return null;
  return moved.reduce((m, s) => (Math.abs(s.change.z) > Math.abs(m.change.z) ? s : m));
}

/** "Looping is down 30% on the same questions since round 168": the habit that moved most, as a share of where it started */
function movedWords(s) {
  const { a, d } = s.change;
  const rel = a.v !== 0 ? Math.abs(d / a.v) : null;
  const size = rel !== null ? fmtPct(rel, 0) : sizeWords(s.h, d);
  return `${s.h.name} is ${d < 0 ? "down" : "up"} ${size} on the same questions since round ${a.round}`;
}

const ALL_ONLY = "No habit is called moved yet (all questions only)";
const ALL_WHY = "the pool changed between rounds, so a change on all questions can come from the test rather than the model";

/** the pooled answer, words first; with fewer than FEW_CROWNS crowns it says it can rule little out */
function pooledReading(rows, crowns) {
  const sig = rows.filter((x) => x.sig);
  const few = crowns < FEW_CROWNS ? ` (${plural(crowns, "crown")}: too few to rule much out)` : "";
  if (!sig.length) return `No habit moves measurably on untrained questions after a merged crown${few || ` (${plural(crowns, "crown")})`}`;
  const parts = sig.map((x) => {
    const lo = Math.abs(x.lo * scaleOf(x.h));
    const hi = Math.abs(x.hi * scaleOf(x.h));
    const digits = x.h.family === "points" ? 1 : x.h.family === "count" ? 2 : 0;
    const f = (v) => (digits ? v.toFixed(digits) : fmtInt(v));
    return `${x.d < 0 ? "cut" : "raise"} ${lowerFirst(x.h.name)} by ${sizeWords(x.h, x.d)} (${f(Math.min(lo, hi))} to ${f(Math.max(lo, hi))})`;
  });
  return `Merged crowns ${parts.join(", ")} on untrained questions${few}`;
}

/** the pooled finding for the closed line: the strongest habit whose range leaves out zero, or that none does */
function pooledShort(rows, crowns) {
  const sig = rows.filter((x) => x.sig);
  const few = crowns < FEW_CROWNS ? ` (${plural(crowns, "crown")})` : "";
  if (!sig.length) return `no measurable effect of merged crowns on untrained questions${few}`;
  const z = (x) => Math.abs(x.d) / Math.max(1e-12, (x.hi - x.lo) / 2);
  const best = sig.reduce((m, x) => (z(x) > z(m) ? x : m));
  return `merged crowns ${best.d < 0 ? "cut" : "raise"} ${lowerFirst(best.h.name)} on untrained questions by ${sizeWords(best.h, best.d)}${few}`;
}

/** the view of the pooled figure: the reader's, else the retest when the file has it */
function viewOf(file, want) {
  const has = (v) => Object.keys(obj(file?.[VIEWS[v].field])).length > 0;
  if (want && has(want)) return want;
  if (has(DEFAULT_VIEW)) return DEFAULT_VIEW;
  return has("crowning") ? "crowning" : null;
}

/**
 * The model of the section, pure: null without a usable file.
 *   habits     [{ id, name, kind, family, unit, lower, measured }] in the file's order
 *   R          shownRounds over the file's rounds
 *   rounds     the file's rounds in the range
 *   series     [{ h, points: [{ round, v, se, lo, hi, n }], passed, failed, change, reading }] for the habits measured
 *   reading    the first figure's line: the habit that moved most, or that none moved measurably
 *   pooled     { view, views, rows: [{ h, d, lo, hi, crowns, sig }], crowns, reading } | null
 *   round      { r, why: "selected" | "latest" | null, row, entries: [{ uid, role, known, questions, diffs }], panels } | null
 */
export function habitModel(file, core, ctx, view = null) {
  if (!valid(file)) return null;
  const habits = habitsOf(file);
  const all = roundsOf(file);
  const R = shownRounds(core, ctx, all.map((r) => r.round));
  const rounds = all.filter((r) => R.has(r.round));
  for (const h of habits) {
    h.measured =
      all.some((r) => (h.kind === "tokens" ? tokensAt(r, "tokens_passed") || tokensAt(r, "tokens_failed") || valueAt(r, h) : valueAt(r, h))) ||
      all.some((r) => arr(r.entries).some((e) => e && diffAt(e, h))) ||
      Boolean(pooledAt(file, "crowning", h) || pooledAt(file, "retest", h));
  }
  const pointsOf = (h, field) => rounds.map((r) => ({ r, x: valueAt(r, h, field) })).filter((p) => p.x).map(({ r, x }) => ({ round: r.round, ...x, merged: r.merged === true }));
  const tokensOf = (which) => rounds.map((r) => ({ r, x: tokensAt(r, which) })).filter((p) => p.x).map(({ r, x }) => ({ round: r.round, v: x.v, n: x.n }));
  const series = [];
  for (const h of habits.filter((x) => x.measured)) {
    // the questions in the pool in every round lead when the rounds have them (the pool changed between rounds, so a change
    // on all questions can be the test's); all questions are then the quieter second series
    const same = pointsOf(h, "values_same");
    const allq = pointsOf(h, "values");
    const basis = same.length ? "same" : "all";
    const points = same.length ? same : allq;
    const other = same.length ? allq : [];
    const s = { id: h.id, h, points, other, basis, passed: [], failed: [], change: changeOf(points), otherChange: changeOf(other) };
    s.reading = panelReading(h, s);
    if (points.length) series.push(s);
    // length: its passed and failed answers apart, as medians on all questions, in a panel of their own
    if (h.kind === "tokens") {
      const t = { id: `${h.id}-split`, h, split: true, name: `${h.name} of passed and failed answers`, points: [], other: [], basis: "all", passed: tokensOf("tokens_passed"), failed: tokensOf("tokens_failed"), change: null, otherChange: null };
      t.reading = panelReading(h, t);
      if (t.passed.length || t.failed.length) series.push(t);
    }
  }
  const drawn = series;
  // only a change on the same questions is called a move
  const sameSeries = drawn.filter((s) => s.basis === "same" && !s.split);
  const top = movedMost(sameSeries);
  const since = rounds.length ? rounds[0].round : R.first;
  let reading;
  let short;
  if (!rounds.length) reading = short = `No habit numbers in ${R.text || "these rounds"}`;
  else if (top) reading = short = movedWords(top);
  else if (sameSeries.length) reading = short = `No habit moved measurably on the same questions since round ${since}`;
  else {
    short = ALL_ONLY;
    reading = `${ALL_ONLY}: ${ALL_WHY}`;
  }

  // (b) the pooled effect of a merged crown on untrained questions
  const v = viewOf(file, view);
  let pooled = null;
  if (v) {
    const rows = habits
      .map((h) => {
        const p = pooledAt(file, v, h);
        if (!p) return null;
        const sig = isNum(p.lo) && isNum(p.hi) && (p.lo > 0 || p.hi < 0);
        return { h, ...p, sig };
      })
      .filter(Boolean);
    if (rows.length) {
      const crowns = Math.max(0, ...rows.map((x) => x.crowns ?? 0));
      pooled = { view: v, views: Object.keys(VIEWS).filter((k) => Object.keys(obj(file[VIEWS[k].field])).length), rows, crowns, reading: pooledReading(rows, crowns), short: pooledShort(rows, crowns) };
    }
  }

  // (c) one round: the selected one when it has habits, else the latest round shown with entries
  const sel = ctx && isNum(ctx.selected) ? all.find((r) => r.round === ctx.selected) : null;
  let row = sel || null;
  let why = sel ? "selected" : null;
  if (!row) {
    row = [...rounds].reverse().find((r) => arr(r.entries).some((e) => e && habits.some((h) => diffAt(e, h)))) || null;
    why = row ? "latest" : null;
  }
  let round = null;
  if (row) {
    const entries = arr(row.entries)
      .filter((e) => e && typeof e === "object")
      .map((e) => ({ uid: num(e.uid), role: e.role === "winner" ? "winner" : "entry", known: e.file_known !== false, trusted: e.trusted !== false, questions: num(e.questions), e }))
      .filter((x) => habits.some((h) => diffAt(x.e, h)))
      .sort((a, b) => (a.role === b.role ? (a.uid ?? 0) - (b.uid ?? 0) : a.role === "winner" ? -1 : 1));
    const panels = habits
      .map((h) => {
        const rows2 = entries.map((x) => ({ x, d: diffAt(x.e, h) })).filter((p) => p.d);
        if (!rows2.length) return null;
        const marks = rows2.map(({ x, d }) => ({ x, ...d }));
        for (const m of marks) m.sig = isNum(m.lo) && isNum(m.hi) && (m.lo > 0 || m.hi < 0);
        return { h, marks, reading: roundPanelReading(h, marks) };
      })
      .filter(Boolean);
    round = { r: row.round, why, row, entries, panels, head: roundHead(row.round, why, entries) };
  }
  const span = rounds.length ? [rounds[0].round, rounds[rounds.length - 1].round] : [R.first ?? 0, R.last ?? 1];
  return { habits, R, rounds, span, series: drawn, unmeasured: habits.filter((h) => !h.measured), reading, short, top, pooled, round, guessJudged: file.guess_judged === true };
}

/** a panel's line in the round: each entry when there are two or fewer, else the winner and how many others differ; an
 *  untrusted entry is drawn faint and left out of the line */
function roundPanelReading(h, marks) {
  const used = marks.filter((m) => m.x.trusted);
  const one = (m) => `${m.x.role === "winner" ? "winner" : "entry"} uid ${m.x.uid ?? "n/a"} ${diffWords(h, m.d)}${isNum(m.lo) ? ` (${diffWords(h, m.lo, false)} to ${diffWords(h, m.hi, false)})` : ""}`;
  if (!used.length) return `${h.name}: no trusted entry`;
  if (used.length <= 2) return `${h.name}: ${used.map(one).join(" · ")}`;
  const w = used.find((m) => m.x.role === "winner");
  const others = used.filter((m) => m !== w);
  const k = others.filter((m) => m.sig).length;
  const parts = [];
  if (w) parts.push(one(w));
  parts.push(`${k} of ${others.length} ${w ? "other " : ""}entries ${k === 1 ? "differs" : "differ"} measurably`);
  return `${h.name}: ${parts.join(" · ")}`;
}

function roundHead(r, why, entries) {
  const n = entries.length;
  const which = why === "selected" ? "the round selected on the page" : "the latest round shown with entries";
  if (!n) return `Round ${r}: no entry to compare with the defending model (${which})`;
  return `Round ${r}: ${plural(n, "entry", "entries")} against the defending model (${which})`;
}

/** The closed fold-out's line: the habit that moved most over the rounds shown (or that none did), then the pooled finding,
 *  in the default view. From the same code as the readings; null without a file. */
export function summary(core, file, ctx) {
  const m = attempt(() => habitModel(file, core, ctx, null), null);
  if (!m) return null;
  return [m.short, m.pooled ? m.pooled.short : null].filter(Boolean).join(" · ");
}

/* ---------------------------------------------------------------- the view switch */

let viewHeld = null; // the view picked in this visit when storage is blocked

function readView() {
  try {
    const v = localStorage.getItem(VIEW_KEY);
    if (v && Object.hasOwn(VIEWS, v)) return v;
  } catch {
    /* storage blocked: the visit's choice */
  }
  return viewHeld;
}

function writeView(v) {
  viewHeld = v;
  try {
    localStorage.setItem(VIEW_KEY, v);
  } catch {
    /* storage blocked: the choice holds for this visit */
  }
}

/* ---------------------------------------------------------------- the keys */

function keyMark(draw) {
  const s = svgEl("svg", { width: 16, height: 14, viewBox: "0 0 16 14", "aria-hidden": "true" });
  draw(s);
  return s;
}

/** the key above a chart: [{ mark, label }] */
function keyRow(items) {
  return el("div", { class: "ui-legend hb-key" }, ...items.map((it) => el("span", { class: "ui-key" }, it.mark, it.label)));
}

const markDot = (fill, hollow, P) => keyMark((s) => s.append(svgEl("circle", { cx: 8, cy: 7, r: hollow ? 3.8 : 4.5, fill: hollow ? P.surface : fill, stroke: hollow ? fill : "none", "stroke-width": hollow ? 1.6 : 0 })));
const markDiamond = (fill, hollow, P) => keyMark((s) => s.append(svgEl("path", { d: "M8 1.8 L13.2 7 L8 12.2 L2.8 7 Z", fill: hollow ? P.surface : fill, stroke: hollow ? fill : "none", "stroke-width": hollow ? 1.6 : 0 })));
const markRange = (color) => keyMark((s) => s.append(svgEl("line", { x1: 1, x2: 15, y1: 7, y2: 7, stroke: color, "stroke-width": 2, "stroke-linecap": "round" })));
const markVRange = (P) => keyMark((s) => s.append(svgEl("line", { x1: 8, x2: 8, y1: 1, y2: 13, stroke: P.accentLt, "stroke-width": 2, "stroke-linecap": "round" }), svgEl("circle", { cx: 8, cy: 7, r: 3, fill: P.accent })));
const markMerged = (P) => keyMark((s) => s.append(svgEl("line", { x1: 8, x2: 8, y1: 0.5, y2: 13.5, stroke: P.ink3, "stroke-width": 1.2, "stroke-dasharray": "2 2" })));

/* ---------------------------------------------------------------- small helpers for the plots */

const d3 = () => window.d3;

/** three or four round ticks of a linear scale, and the step between them */
function ticksOf(lo, hi, count = 3) {
  const s = d3().scaleLinear().domain([lo, hi]).nice(count);
  const t = s.ticks(count);
  return { domain: s.domain(), ticks: t, step: t.length > 1 ? t[1] - t[0] : Math.abs(hi - lo) || 1 };
}

/** the width a plot gets in its host */
const widthIn = (host, min = 240, max = 2000) => Math.max(min, Math.min(max, Math.floor(host.getBoundingClientRect().width) || min));

/** hover a group of marks: the whole group is the target; tip(e) gives the content */
function hoverOn(node, content) {
  const show = (e) => {
    const b = node.getBoundingClientRect();
    tip.show(content(), e && e.clientX !== undefined ? e.clientX : b.right, e && e.clientY !== undefined ? e.clientY : b.top + b.height / 2);
  };
  node.addEventListener("pointerenter", show);
  node.addEventListener("pointermove", show);
  node.addEventListener("pointerleave", () => tip.hide());
  node.addEventListener("focus", () => show(null));
  node.addEventListener("blur", () => tip.hide());
}

/* ---------------------------------------------------------------- (a) the habits, round by round */

/** one habit's panel on the shared round axis [x0, x1]: the dots with their ranges joined by a thin line (or, for length,
 *  passed and failed answers), the merged rounds as thin marks, the selected round as a faint column */
function roundsPanel(host, s, m, ctx, P) {
  const h = s.h;
  const W = widthIn(host, 240);
  const H = 132;
  const l = 46;
  const r = 8;
  const t = 8;
  const B = H - 22;
  const { svg, g } = frame(host, W, H, s.reading);
  svg.classList.add("hb-svg");
  const [x0, x1] = m.span;
  const sx = d3().scaleLinear([x0 - 0.6, x1 + 0.6], [l, W - r]);
  const vals = s.split ? [...s.passed, ...s.failed].map((p) => p.v) : [...s.points.flatMap((p) => [p.v, p.lo, p.hi]), ...s.other.map((p) => p.v)].filter(isNum);
  const lo0 = Math.min(0, ...vals);
  const hi0 = Math.max(...vals, h.family === "points" ? 0.01 : h.family === "count" ? 0.1 : 10);
  const { domain, ticks, step } = ticksOf(lo0, hi0, 3);
  const sy = d3().scaleLinear(domain, [B, t]);
  for (const v of ticks) {
    line(g.grid, l, sy(v), W - r, sy(v), v === 0 ? P.axis : P.grid);
    g.labels.append(svgEl("text", { x: l - 6, y: sy(v) + 4, "text-anchor": "end" }, tickWords(h, v, step)));
  }
  const xt = sx.ticks(Math.max(2, Math.min(4, Math.floor((W - l - r) / 90)))).filter(Number.isInteger);
  for (const v of xt) {
    line(g.grid, sx(v), B, sx(v), B + 4, P.axis);
    g.labels.append(svgEl("text", { x: sx(v), y: B + 17, "text-anchor": "middle" }, String(v)));
  }
  // the selected round, a faint column; the merged rounds, thin marks named in the key
  if (m.round && m.round.r >= x0 && m.round.r <= x1) g.grid.append(svgEl("rect", { x: sx(m.round.r) - 5, y: t, width: 10, height: B - t, fill: P.band, class: "hb-sel" }));
  for (const rr of m.rounds) if (rr.merged === true) g.refs.append(svgEl("line", { x1: sx(rr.round), x2: sx(rr.round), y1: t, y2: B, stroke: P.ink3, "stroke-width": 1, "stroke-dasharray": "2 2", class: "hb-merged", "data-round": rr.round }));
  const items = [];
  const series = s.split
    ? [{ pts: s.passed, color: P.accent, name: "passed" }, { pts: s.failed, color: P.ink2, name: "failed" }]
    : [s.other.length ? { pts: s.other, color: P.grey, name: "all", quiet: true } : null, { pts: s.points, color: P.accent, name: s.basis }].filter(Boolean);
  for (const ser of series) {
    const xy = ser.pts.map((p) => [sx(p.round), sy(p.v)]);
    // a thin line joins the rounds next to each other; a round without a value breaks it
    let d = "";
    ser.pts.forEach((p, i) => {
      const prev = ser.pts[i - 1];
      const near = prev && m.rounds.findIndex((x) => x.round === p.round) - m.rounds.findIndex((x) => x.round === prev.round) === 1;
      d += `${near ? "L" : "M"}${xy[i][0]},${xy[i][1]}`;
    });
    if (ser.pts.length > 1) g.area.append(svgEl("path", { d, fill: "none", stroke: ser.color, "stroke-width": 1.25, "stroke-opacity": 0.6 }));
    for (const p of ser.pts) {
      const px = sx(p.round);
      // the range only on the leading series; the quieter one is small grey dots
      if (!ser.quiet && isNum(p.lo) && isNum(p.hi) && p.hi > p.lo) g.area.append(svgEl("line", { x1: px, x2: px, y1: sy(p.lo), y2: sy(p.hi), stroke: P.accentLt, "stroke-width": 1.5, "stroke-linecap": "round", class: "hb-range", "data-round": p.round, "data-k": p.k ?? "" }));
      const r0 = ser.quiet ? 2 : 3;
      g.marks.append(svgEl("circle", { cx: px, cy: sy(p.v), r: r0 + RING, fill: P.surface }), svgEl("circle", { cx: px, cy: sy(p.v), r: r0, fill: ser.color, class: "hb-dot", "data-round": p.round, "data-v": p.v, "data-series": ser.name || "value" }));
      if (!ser.quiet) items.push({ px, py: sy(p.v), p, ser });
    }
  }
  hoverDots(svg, g, W, items, {
    box: [l - 6, t - 6, W - r + 6, B + 6],
    P,
    show: (it) => {
      const p = it.p;
      const rows = s.split
        ? [{ label: `${upperFirst(it.ser.name)} answers, median`, text: `${fmtInt(p.v)} ${unitOf(h)}`, color: it.ser.color, kind: "dot" }, isNum(p.n) ? { label: "Answers", text: fmtInt(p.n) } : null]
        : [
            { label: s.basis === "same" ? "Same questions" : "All questions", text: valueWords(h, p.v), color: P.accent, kind: "dot" },
            isNum(p.lo) ? { label: "95% range", text: `${valueWords(h, p.lo, false)} to ${valueWords(h, p.hi, false)}` } : null,
            isNum(p.k) && isNum(p.n) ? { label: "Count", text: countWords(h, p.k, p.n) } : isNum(p.n) ? { label: "Measured on", text: plural(p.n, "answer") } : null,
            ...s.other.filter((o) => o.round === p.round).map((o) => ({ label: "All questions", text: valueWords(h, o.v), color: P.grey, kind: "dot" })),
          ];
      const merged = m.rounds.find((x) => x.round === p.round)?.merged === true;
      return { title: `Round ${p.round}`, sub: merged ? "A crown was merged before this round" : null, groups: [{ rows: rows.filter(Boolean) }], detail: ctx && typeof ctx.select === "function" ? "Click to see the round’s entries below" : null };
    },
    open: (it) => {
      if (ctx && typeof ctx.select === "function") ctx.select(it.p.round);
    },
  });
  return svg;
}

function roundsFigure(m, ctx, P) {
  const [a, b] = m.span;
  const fig = figure({ name: NAMES.rounds, reading: m.reading, context: `The defending model, ${a === b ? `round ${a}` : `rounds ${a} to ${b}`}: the rounds shown that have habit numbers.`, width: "full" });
  fig.el.classList.add("hb-fig", "hb-rounds");
  const same = m.series.some((s) => s.basis === "same");
  const key = [
    { mark: markVRange(P), label: same ? "same questions: the round’s value, with its 95% range" : "all questions: the round’s value, with its 95% range" },
    same && m.series.some((s) => s.other.length) ? { mark: markDot(P.grey, false, P), label: "all questions" } : null,
    m.rounds.some((r) => r.merged === true) ? { mark: markMerged(P), label: "a crown was merged before this round" } : null,
  ].filter(Boolean);
  const grid = el("div", { class: "hb-grid" });
  const panels = m.series.map((s) => {
    const host = el("div", { class: "hb-plot" });
    const name = s.split ? s.name : s.h.name;
    // the length panel draws passed and failed answers, not same and all questions, so it carries its own key
    const ownKey = s.split
      ? keyRow([
          { mark: markDot(P.accent, false, P), label: "passed answers" },
          { mark: markDot(P.ink2, false, P), label: "failed answers" },
        ])
      : null;
    const cell = el("div", { class: "hb-panel", "data-habit": s.id }, el("p", { class: "hb-read" }, el("b", {}, name), s.reading.slice(name.length)), ownKey, host);
    grid.append(cell);
    return { s, host };
  });
  fig.plot.append(keyRow(key), grid, tableView(() => roundsTable(m)));
  return { el: fig.el, draw: () => panels.forEach(({ s, host }) => attempt(() => roundsPanel(host, s, m, ctx, P), null)) };
}

/** a value and its standard error for a table, and a rate's count: "6.1% ± 0.52 · 167 of 2,735 answers", "0.59 ± 0.020" */
function seWords(h, x) {
  if (!x) return "";
  const se = !isNum(x.se) ? "" : h.family === "points" ? ` ± ${fmtNum(x.se * 100, 2)}` : h.family === "count" ? ` ± ${fmtNum(x.se, 3)}` : ` ± ${fmtInt(x.se)}`;
  const k = countWords(h, x.k, x.n);
  return `${valueWords(h, x.v, false)}${se}${k ? ` · ${k}` : ""}`;
}

function roundsTable(m) {
  const cols = [
    { key: "round", label: "Round", num: true, sortable: false, format: (v) => String(v) },
    { key: "merged", label: "Merged crown", get: (r) => (r.merged === true ? "yes" : ""), sortable: false },
    { key: "answers", label: "Answers", num: true, sortable: false, get: (r) => num(obj(r.defender).answers), format: (v) => (isNum(v) ? fmtInt(v) : "") },
    ...m.series.flatMap((s) =>
      s.split
        ? [
            { key: `${s.h.id}-p`, label: `${s.h.name}, passed (median)`, num: true, sortable: false, get: (r) => tokensAt(r, "tokens_passed")?.v ?? null, format: (v) => (isNum(v) ? fmtInt(v) : "") },
            { key: `${s.h.id}-f`, label: `${s.h.name}, failed (median)`, num: true, sortable: false, get: (r) => tokensAt(r, "tokens_failed")?.v ?? null, format: (v) => (isNum(v) ? fmtInt(v) : "") },
          ]
        : [
            { key: `${s.id}-s`, label: `${s.h.name}, same questions ± standard error`, num: true, sortable: false, get: (r) => valueAt(r, s.h, "values_same")?.v ?? null, format: (v, r) => seWords(s.h, valueAt(r, s.h, "values_same")) },
            { key: `${s.id}-a`, label: `${s.h.name}, all questions ± standard error`, num: true, sortable: false, get: (r) => valueAt(r, s.h)?.v ?? null, format: (v, r) => seWords(s.h, valueAt(r, s.h)) },
          ]
    ),
  ];
  return table({ columns: cols, rows: [...m.rounds].reverse(), caption: "Each round’s value of each habit, newest round first; standard errors in points for rates and shares" });
}

/* ---------------------------------------------------------------- (b) the pooled effect of a merged crown */

function pooledFigure(m, mount, core, ctx, P) {
  const p = m.pooled;
  const fig = figure({ name: NAMES.pooled, reading: p.reading, context: `Pooled over ${plural(p.crowns, "merged crown")}: the new model against the old one, on the questions its file did not train on${p.view === "retest" ? ", in the retest round" : ""}.`, width: "full" });
  fig.el.classList.add("hb-fig", "hb-pooled");
  fig.el.dataset.view = p.view;
  const ctl = p.views.length > 1 ? seg(p.views.map((v) => ({ value: v, label: VIEWS[v].label })), p.view, (v) => {
    writeView(v);
    render(mount, core, ctx);
  }, { label: "Which round" }) : null;
  if (ctl) ctl.classList.add("hb-switch");
  const key = keyRow([
    { mark: markDot(P.accent, false, P), label: "the effect, its range leaves out zero" },
    { mark: markDot(P.accent, true, P), label: "its range takes in zero" },
    { mark: markRange(P.accentLt), label: "95% range" },
  ]);
  const body = el("div", { class: "hb-forest" });
  const families = ["points", "count", "tokens"].map((f) => ({ f, rows: p.rows.filter((x) => x.h.family === f) })).filter((x) => x.rows.length);
  const draws = [];
  for (const fam of families) {
    const block = el("div", { class: "hb-fam", "data-family": fam.f });
    const vals = fam.rows.flatMap((x) => [x.d, x.lo, x.hi]).filter(isNum).map((v) => v * scaleOf(fam.rows[0].h));
    const span = Math.max(Math.abs(Math.min(0, ...vals)), Math.abs(Math.max(0, ...vals))) || 1;
    const ax = ticksOf(Math.min(0, ...vals, -span * 0.15), Math.max(0, ...vals, span * 0.15), 4);
    for (const x of fam.rows) {
      const host = el("div", { class: "hb-strip" });
      block.append(el("div", { class: "hb-frow", "data-habit": x.h.id, "data-d": x.d, "data-lo": x.lo ?? "", "data-hi": x.hi ?? "", "data-sig": x.sig ? "1" : "0" }, el("span", { class: "hb-fname" }, x.h.name), host));
      draws.push(() => forestStrip(host, x, ax, P));
    }
    const axHost = el("div", { class: "hb-strip hb-axis" });
    const unit = fam.f === "points" ? "points" : fam.f === "count" ? "per answer" : diffUnit(fam.rows[0].h);
    block.append(el("div", { class: "hb-frow hb-arow" }, el("span", { class: "hb-fname hb-unit" }, unit), axHost));
    draws.push(() => forestAxis(axHost, ax, fam.rows[0].h, P));
    body.append(block);
  }
  fig.plot.append(...[ctl, p.view === "crowning" ? el("p", { class: "hb-quiet" }, TILTED) : null, key, body, tableView(() => pooledTable(m))].filter(Boolean));
  return { el: fig.el, draw: () => draws.forEach((d) => attempt(d, null)) };
}

function forestStrip(host, x, ax, P) {
  const W = widthIn(host, 160);
  const H = 26;
  const pad = 10;
  const sx = d3().scaleLinear(ax.domain, [pad, W - pad]);
  const k = scaleOf(x.h);
  const { svg, g } = frame(host, W, H, `${x.h.name}: ${diffWords(x.h, x.d)}${isNum(x.lo) ? `, 95% range ${diffWords(x.h, x.lo, false)} to ${diffWords(x.h, x.hi, false)}` : ""}`);
  svg.classList.add("hb-svg");
  for (const v of ax.ticks) line(g.grid, sx(v), 0, sx(v), H, Math.abs(v) < 1e-12 ? P.axis : P.grid);
  const y = H / 2;
  if (isNum(x.lo) && isNum(x.hi)) {
    const a = { stroke: P.accentLt, "stroke-width": 2, "stroke-linecap": "round" };
    g.area.append(svgEl("line", { x1: sx(x.lo * k), x2: sx(x.hi * k), y1: y, y2: y, ...a }));
  }
  const cx = sx(x.d * k);
  g.marks.append(svgEl("circle", { cx, cy: y, r: 4.5 + RING, fill: P.surface }));
  g.marks.append(svgEl("circle", { cx, cy: y, r: x.sig ? 4.5 : 3.8, fill: x.sig ? P.accent : P.surface, stroke: x.sig ? "none" : P.accent, "stroke-width": x.sig ? 0 : 1.6, class: "hb-dot" }));
  const hit = svgEl("rect", { x: 0, y: 0, width: W, height: H, fill: "transparent", tabindex: "0" });
  g.hit.append(hit);
  hoverOn(hit, () => ({ title: x.h.name, sub: "Merged crowns, on questions their files did not train on", groups: [{ rows: [{ label: "Effect", text: diffWords(x.h, x.d), color: P.accent, kind: x.sig ? "dot" : "dot-o" }, isNum(x.lo) ? { label: "95% range", text: `${diffWords(x.h, x.lo, false)} to ${diffWords(x.h, x.hi, false)}` } : null, isNum(x.crowns) ? { label: "Crowns pooled", text: fmtInt(x.crowns) } : null].filter(Boolean) }] }));
}

function forestAxis(host, ax, h, P) {
  const W = widthIn(host, 160);
  const H = 18;
  const pad = 10;
  const sx = d3().scaleLinear(ax.domain, [pad, W - pad]);
  const { svg, g } = frame(host, W, H, "");
  svg.classList.add("hb-svg");
  svg.setAttribute("aria-hidden", "true");
  for (const v of ax.ticks) g.labels.append(svgEl("text", { x: sx(v), y: 13, "text-anchor": "middle" }, diffTick(h, v / scaleOf(h), ax.step / scaleOf(h))));
}

function pooledTable(m) {
  return table({
    columns: [
      { key: "h", label: "Habit", get: (x) => x.h.name, sortable: false },
      { key: "d", label: "Effect", num: true, sortable: false, format: (v, x) => diffWords(x.h, v) },
      { key: "lo", label: "95% range", sortable: false, get: (x) => (isNum(x.lo) ? `${diffWords(x.h, x.lo, false)} to ${diffWords(x.h, x.hi, false)}` : "") },
      { key: "crowns", label: "Crowns", num: true, sortable: false, format: (v) => (isNum(v) ? fmtInt(v) : "") },
    ],
    rows: m.pooled.rows,
    caption: `The effect of a merged crown on each habit, on the questions its file did not train on (${VIEWS[m.pooled.view].label.toLowerCase()})`,
  });
}

/* ---------------------------------------------------------------- (c) one round at a time */

function roundFigure(m, ctx, P) {
  const c = m.round;
  const fig = figure({ name: NAMES.round, reading: c.head, context: c.entries.length ? "The paired difference from the defending model on each habit, with its 95% range: a winner’s on the questions its file did not train on, another entry’s on all the round’s questions when its file is not public." : null, width: "full" });
  fig.el.classList.add("hb-fig", "hb-round");
  fig.el.dataset.round = String(c.r);
  if (!c.panels.length) return { el: fig.el, draw: () => {} };
  const has = (f) => c.entries.some(f);
  const key = keyRow(
    [
      has((x) => x.role === "winner" && x.known) ? { mark: markDiamond(P.accent, false, P), label: "winner" } : null,
      has((x) => x.role === "winner" && !x.known) ? { mark: markDiamond(P.accent, true, P), label: "winner, file not public" } : null,
      has((x) => x.role !== "winner" && x.known) ? { mark: markDot(P.grey, false, P), label: "other entry" } : null,
      has((x) => x.role !== "winner" && !x.known) ? { mark: markDot(P.grey, true, P), label: "entry whose file is not public: compared on all its questions" } : null,
      has((x) => !x.trusted) ? { mark: keyMark((s) => s.append(svgEl("circle", { cx: 8, cy: 7, r: 4, fill: P.grey, "fill-opacity": FAINT }))), label: "untrusted entry: faint, left out of the pooled effect" } : null,
      { mark: markRange(P.accentLt), label: "95% range" },
    ].filter(Boolean)
  );
  const grid = el("div", { class: "hb-grid hb-grid-round" });
  const panels = c.panels.map((pn) => {
    const host = el("div", { class: "hb-plot" });
    grid.append(el("div", { class: "hb-panel", "data-habit": pn.h.id }, el("p", { class: "hb-read" }, el("b", {}, pn.h.name), pn.reading.slice(pn.h.name.length)), host));
    return { pn, host };
  });
  fig.plot.append(key, grid, tableView(() => entriesTable(m)));
  return { el: fig.el, draw: () => panels.forEach(({ pn, host }) => attempt(() => entryPanel(host, pn, m, P), null)) };
}

function entryPanel(host, pn, m, P) {
  const h = pn.h;
  const k = scaleOf(h);
  const W = widthIn(host, 240);
  const rowH = 18;
  const t = 6;
  const B = t + pn.marks.length * rowH;
  const H = B + 20;
  const pad = 12;
  const { svg, g } = frame(host, W, H, pn.reading);
  svg.classList.add("hb-svg");
  const vals = pn.marks.flatMap((x) => [x.d, x.lo, x.hi]).filter(isNum).map((v) => v * k);
  const span = Math.max(Math.abs(Math.min(0, ...vals)), Math.abs(Math.max(0, ...vals))) || 1;
  const ax = ticksOf(Math.min(0, ...vals, -span * 0.15), Math.max(0, ...vals, span * 0.15), 3);
  const sx = d3().scaleLinear(ax.domain, [pad, W - pad]);
  for (const v of ax.ticks) {
    line(g.grid, sx(v), t - 2, sx(v), B, Math.abs(v) < 1e-12 ? P.axis : P.grid);
    g.labels.append(svgEl("text", { x: sx(v), y: B + 15, "text-anchor": "middle" }, diffTick(h, v / k, ax.step / k)));
  }
  pn.marks.forEach((x, i) => {
    const y = t + i * rowH + rowH / 2;
    const win = x.x.role === "winner";
    const color = win ? P.accent : P.grey;
    if (isNum(x.lo) && isNum(x.hi)) g.area.append(svgEl("line", { x1: sx(x.lo * k), x2: sx(x.hi * k), y1: y, y2: y, stroke: win ? P.accentLt : P.grey, "stroke-width": 1.5, "stroke-linecap": "round", "stroke-opacity": win ? 1 : 0.6 }));
    const cx = sx(x.d * k);
    const hollow = !x.x.known;
    const attrs = { class: "hb-mark", "data-uid": x.x.uid ?? "", "data-role": x.x.role, "data-known": x.x.known ? "1" : "0", "data-trusted": x.x.trusted ? "1" : "0", "data-d": x.d, opacity: x.x.trusted ? null : FAINT };
    if (win) g.marks.append(svgEl("path", { d: `M${cx} ${y - 6} L${cx + 6} ${y} L${cx} ${y + 6} L${cx - 6} ${y} Z`, fill: hollow ? P.surface : color, stroke: hollow ? color : P.surface, "stroke-width": hollow ? 1.6 : RING, "paint-order": "stroke", ...attrs }));
    else g.marks.append(svgEl("circle", { cx, cy: y, r: hollow ? 3.4 : 3.8, fill: hollow ? P.surface : color, stroke: hollow ? color : P.surface, "stroke-width": hollow ? 1.5 : RING, "paint-order": "stroke", ...attrs }));
    const hit = svgEl("rect", { x: 0, y: y - rowH / 2, width: W, height: rowH, fill: "transparent", tabindex: "0" });
    g.hit.append(hit);
    hoverOn(hit, () => ({
      title: `uid ${x.x.uid ?? "n/a"}${win ? ", winner" : ""}`,
      sub: [x.x.known ? (win ? "On the questions its file did not train on" : null) : "Its file is not public: compared on all the round’s questions", x.x.trusted ? null : "Untrusted: left out of the pooled effect"].filter(Boolean).join(". ") || null,
      groups: [{ rows: [
        { label: h.name, text: diffWords(h, x.d), color, kind: "dot" },
        isNum(x.lo) ? { label: "95% range", text: `${diffWords(h, x.lo, false)} to ${diffWords(h, x.hi, false)}` } : null,
        countWords(h, x.k, x.n) ? { label: "This entry", text: countWords(h, x.k, x.n) } : null,
        countWords(h, x.kd, x.nd) ? { label: "The defending model", text: countWords(h, x.kd, x.nd) } : null,
        isNum(x.x.questions) ? { label: "Questions", text: fmtInt(x.x.questions) } : null,
      ].filter(Boolean) }],
    }));
  });
  return svg;
}

function entriesTable(m) {
  const c = m.round;
  const rows = c.entries.flatMap((x) => c.panels.map((pn) => ({ x, h: pn.h, mk: pn.marks.find((q) => q.x === x) })).filter((r) => r.mk));
  return table({
    columns: [
      { key: "uid", label: "Entry", get: (r) => `uid ${r.x.uid ?? "n/a"}${r.x.role === "winner" ? ", winner" : ""}`, sortable: false },
      { key: "file", label: "Compared on", get: (r) => (r.x.known ? (r.x.role === "winner" ? "questions its file did not train on" : "the round’s questions") : "all questions (file not public)"), sortable: false },
      { key: "h", label: "Habit", get: (r) => r.h.name, sortable: false },
      { key: "d", label: "Difference", sortable: false, get: (r) => diffWords(r.h, r.mk.d) },
      { key: "range", label: "95% range", sortable: false, get: (r) => (isNum(r.mk.lo) ? `${diffWords(r.h, r.mk.lo, false)} to ${diffWords(r.h, r.mk.hi, false)}` : "") },
    ],
    rows,
    caption: `Round ${c.r}: each entry’s difference from the defending model on each habit`,
  });
}

/* ---------------------------------------------------------------- about */

/** what each habit is, as the pipeline measures it (affinewatch/habit_facts.py, affinewatch/habits.py); a habit the
 *  pipeline adds later falls back to the file's own words (its unit) and its kind */
const DEFINITIONS = {
  cut_off: "the share of answers that reached the length limit before they ended.",
  looping: "the share of answers whose ending loops: at least half of the 8-word runs in the last fifth of the answer already occurred earlier in that last fifth. Restating a formula repeats words too, so only an answer whose ending is mostly repetition counts.",
  overthinking: "how much of an answer comes after the first place where it states its final answer (in a box, or as “the answer is”, “answer:” or “the answer should be”), as a share of its characters, averaged over answers. An answer with no final answer has no value.",
  flip_flops: "how many other values an answer states as its answer (in a box or as “the answer is …”) besides its final one, once formatting is set aside; a condition (“if the answer is 4”) or a question does not count. A mean per answer; two ways of writing the same answer can still count as two.",
  no_final: "the share of answers where the model stopped by itself with no box and no answer the grader could read.",
  guessing: (m) => `rough: the share of answers that guess their final answer because the question cannot be solved as given (“my best guess is”, “I must give an answer”, “without the diagram … guess”); a trial step such as “let’s guess the form, then check” is not counted. ${m.guessJudged
    ? "A phrase counts unless the judges’ yes/no check, validated against hand-labelled answers, says it is not a guess."
    : "For now the phrases alone decide: the judges’ yes/no check is not yet validated against hand-labelled answers, so its verdicts do not count."}`,
  checking: "how many times an answer announces that it checks itself (“let me verify”, “let’s double-check”, “I should recheck”, “let me just make sure”, “sanity check”); a bare “Check:” or “Confirmed.” is not counted. A mean per answer.",
  consistency: "the share of questions on which the defending model’s two answers give the same final answer; a question where either answer has no final answer counts as not the same.",
  length: "output tokens: for the defending model the median over its answers (passed and failed apart in the chart), for an entry the mean difference per question.",
};

/** a habit in the About text */
function aboutHabit(h, m) {
  const d = DEFINITIONS[h.id];
  if (d) return typeof d === "function" ? d(m) : d;
  const u = h.unit;
  if (h.kind === "tokens") return `${u || "output tokens"}: for the defending model the median over its answers (passed and failed apart in the chart), for an entry the mean difference per question.`;
  if (h.kind === "count") return `${u ? `${u}, ` : ""}a mean per answer.`;
  if (h.kind === "share") return `the share ${u ? u.replace(/^of\s+/i, "of ") : "of each answer"}, averaged over answers.`;
  return `the share ${u ? u.replace(/^of\s+/i, "of ") : "of answers"}.`;
}

function aboutNodes(m) {
  const lines = m.habits.filter((h) => h.measured).map((h) => el("li", {}, el("b", {}, h.name), `: ${aboutHabit(h, m)}`));
  const not = m.unmeasured.length ? el("p", {}, `Not measured yet: ${m.unmeasured.map((h) => lowerFirst(h.name)).join(", ")}.`) : null;
  const same = m.series.some((s) => s.basis === "same");
  return [
    el("p", {}, "Each habit is measured on every answer the defending model gives in a round, thousands of them, so it moves well before a pass rate can show a change. Easy-check questions and answers that ended in an error are left out."),
    el("ul", { class: "hb-list" }, ...lines),
    not,
    el("p", {}, same
      ? "The pool changed between rounds (broken questions were swapped out), so a habit can move on all questions because the test changed. Each panel leads with the questions that were in the pool in every round (same questions), and draws all questions as the quieter line; only a change on the same questions is called a move."
      : "The pool changed between rounds (broken questions were swapped out), so a habit can move on all questions because the test changed; until the questions in the pool in every round are measured, no change is called a move."),
    el("p", {}, "A round’s test is a sample of the pool, so each value is an estimate: its range is 95%, the value ± 1.96 standard errors, and for a rate never narrower than the Wilson interval on its count, so a rate seen no times still has a range. A habit is called moved only when its first and last rounds shown have ranges that do not overlap or differ by more than two standard errors; otherwise it says “no measurable change”. A rate counted fewer than 5 times in either of the two rounds is “too few to tell” (its two counts follow, first round first)."),
    el("p", {}, "Untrained questions are the round’s test questions that are not in the crowned file. Only crowned files are public, so an entry that was not crowned is compared on all the round’s questions. The pooled effect averages the merged crowns, each the winner against the defending model in its crowning round on the questions outside its file, with a 95% range from the spread between crowns (for a rate, never narrower than the range of the counts); an untrusted entry is left out of it. A crown is the entry that scored highest on that very test, so a habit tied to passing leans its way there."),
  ].filter(Boolean);
}

/* ---------------------------------------------------------------- the block */

function draw(mount, core, ctx, file) {
  const P = pal();
  const m = habitModel(file, core, ctx, readView());
  if (!m || (!m.series.length && !m.pooled && !(m.round && m.round.panels.length))) return false;
  const root = el("section", { class: "ui-block hb" }, el("header", { class: "ui-block-head" }, el("div", { class: "ui-block-titles" }, el("h2", { class: "ui-block-title" }, "Habits"))));
  const body = el("div", { class: "ui-block-body" });
  root.append(body);
  body.append(el("details", { class: "ui-how hb-about" }, el("summary", {}, "How it is measured"), el("div", { class: "ui-how-t" }, ...aboutNodes(m))));
  const figs = [m.series.length ? roundsFigure(m, ctx, P) : null, m.pooled ? pooledFigure(m, mount, core, ctx, P) : null, m.round ? roundFigure(m, ctx, P) : null].filter(Boolean);
  for (const f of figs) body.append(f.el);
  mount.replaceChildren(root);
  for (const f of figs) attempt(() => f.draw(), null);
  return true;
}

const tokens = new WeakMap(); // mount -> the latest render call
const waiting = new WeakMap(); // mount -> the ResizeObserver waiting for a width
const bound = new WeakMap(); // mount -> the ctx whose selection already redraws it

/** run fn once the mount has a width (a closed fold-out gives it none) */
function whenWide(mount, fn) {
  const w = waiting.get(mount);
  if (w) {
    w.disconnect();
    waiting.delete(mount);
  }
  if (mount.getBoundingClientRect().width > 0 || typeof ResizeObserver !== "function") return fn();
  const ro = new ResizeObserver(() => {
    if (!(mount.getBoundingClientRect().width > 0)) return;
    ro.disconnect();
    waiting.delete(mount);
    fn();
  });
  waiting.set(mount, ro);
  ro.observe(mount);
}

export function render(mount, core, ctx) {
  if (!mount) return;
  // the page's selected round moves the third figure and the mark in the first: draw again when it changes (once per mount)
  if (ctx && typeof ctx.onSelect === "function" && bound.get(mount) !== ctx) {
    bound.set(mount, ctx);
    ctx.onSelect(() => render(mount, core, ctx));
  }
  const token = {};
  tokens.set(mount, token);
  const go = (file) => {
    if (tokens.get(mount) !== token) return;
    if (!file) {
      mount.replaceChildren();
      return;
    }
    whenWide(mount, () => {
      if (tokens.get(mount) !== token) return;
      try {
        if (!draw(mount, core, ctx, file)) mount.replaceChildren();
      } catch (err) {
        console.error("habits failed to draw", err);
        mount.replaceChildren();
      }
    });
  };
  // a zero-height placeholder while the file comes, so the mount has the width it will draw at
  if (!(cache.key === buildKey(core) && cache.data !== undefined)) mount.replaceChildren(el("div", { class: "hb-wait" }));
  if (cache.key === buildKey(core) && cache.data !== undefined) return go(cache.data);
  load(core).then(go, () => go(null));
}
