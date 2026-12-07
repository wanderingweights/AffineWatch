// firstpass.js - "First-time passes" on the Progress page: test questions that models had failed in many earlier attempts
// (never solved), solved for the first time; whether those solves held; and what luck alone gives.
//
//   render(mount, core, ctx)   a page section's contract: idempotent, clears mount itself, never throws on missing data. With
//                              no data/gain_rounds.json, or no round with `first` in it, the mount stays empty
//   summary(core, file, ctx)   -> null | text   the closed fold-out's line: "71 first-time passes against about 76 by luck: no
//                              more than luck", at the default threshold: over the reader's range with the ctx of a page that
//                              has the picker, else as of the file's latest round (pure)
//
// Never solved: models answered the question at least N times in earlier rounds and every answer failed. N is in the data
// (each side's min_attempts: 16 by default, then 4 and 1), and the switch "16 or more attempts | 4 or more | any" picks it
// (localStorage aw-first-min = "16" | "4" | "any"). A first-time pass: a pass of such a question in this round, by any
// trusted model. It held when the defending model passed the question again the next time it answered it; it did not hold
// when it failed it then; it is undecided until the question comes back.
//
// Luck: the running count of first-time passes (and of those that held) that models no better than the defending one would
// make by chance (cum_expected, cum_expected_held, each with its standard error). The finding under the title, as of the
// latest round of the range: "71 first-time passes so far against about 76 by luck (± 6) · 17 held against about 15 (± 4):
// no more than luck." In the words, ± is one standard error of luck's count; on the chart the band is two standard errors
// each way (luck is an estimate, so it has a range); a count inside the band is no more than luck. Luck's count under
// MIN_EXPECTED is too small for that rule: too few to tell.
//
// The range (range.js shownRounds: the reader's range on Progress): the running counts restart at its first round. Each is
// the file's cumulative field less its value before the range (at the latest earlier round that has it); luck's standard
// error over the range is the square root of the difference of the squared ones, because the variances add. "Seen never
// solved" is left out then: questions that became never solved before the range can be first passed in it.
//
// Rows on the gain section's round axis (gainrounds.js rowsOnAxis, stack.js), keys above the charts, nothing named on them:
//   Held so far                  the running count of first-time passes that held, against luck's line and band
//   First-time passes so far     the same for every first-time pass
//   This round                   each round's first-time passes (held, did not hold, not answered again yet) in front of the
//                                round's never-solved set; a set under TOO_FEW questions is too few to read
// and one table view with every number, newest round first. Every head reads the block's one round (the page's
// selection, else the newest crown), and follows the pointer. ?fhover=N: the readout at round N (screenshots).
//
// Data: rounds[].first = { min16, min4, any } of data/gain_rounds.json, through the gain section's one fetch
// (gainrounds.js drawWithFile). Each side: { never, min_attempts, any_model, first_held, first_once, first_unseen,
// challenger, challenger_attempts, defender, defender_answers, defender_attempts, expected_challenger, expected_defender
// (+ expected_se_*), cum_first, cum_never, cum_held, cum_expected, cum_expected_se, cum_expected_held,
// cum_expected_held_se, left_out }. A round without it is a gap.

import { el, svgEl, fmtInt, fmtNum } from "./util.js";
import { pal } from "./charts.js";
import { block, seg } from "./ui.js";
import { isPhone } from "./stack.js";
import { drawWithFile, rowsState, rowsOnAxis, windowData, roundLink, challengerName, roundReading, roundNone, guard, sparseAxis } from "./gainrounds.js";
import { hasRange, shownRounds, noneIn } from "./range.js";

const MIN_KEY = "aw-first-min";
const THRESHOLDS = ["min16", "min4", "any"]; // the sides of `first`, strictest first; the first one present is the default
const STORED = { min16: "16", min4: "4", any: "any" }; // what aw-first-min holds for each
const FALLBACK_MIN = { min16: 16, min4: 4, any: 1 }; // earlier attempts each side asks for, when the file does not say
const TOO_FEW = 10; // a round's never-solved set under this says too little to read
const MIN_EXPECTED = 5; // luck's count under this is too small for the two-standard-error rule: too few to tell
const CUM = ["cumFirst", "cumNever", "cumHeld", "cumE", "cumEH"]; // the running counts, restarted at a range's first round
const CUM_SE = ["cumESe", "cumEHSe"]; // their standard errors: the variances add
const BAND_OPACITY = 0.35; // luck's range on the chart: the key's band glyph draws at this opacity
const NO_DATA = "Not measured in these rounds.";

const state = rowsState("fhover");

/* ---------------------------------------------------------------- small helpers */

const isNum = (v) => typeof v === "number" && Number.isFinite(v);
const num = (v) => (isNum(v) ? v : null);
const obj = (v) => (v && typeof v === "object" && !Array.isArray(v) ? v : {});
const arr = (v) => (Array.isArray(v) ? v : []);
const plural = (n, one, many = `${one}s`) => `${fmtInt(n)} ${n === 1 ? one : many}`;

/** an expectation in words: "about 0.5", "about 76" (one decimal under ten) */
const about = (v) => `about ${fmtNum(v, v < 10 ? 1 : 0)}`;

/** a standard error in words: "± 6", "± 0.4" */
const pm = (se) => `± ${fmtNum(se, se < 1 ? 1 : 0)}`;

/* ---------------------------------------------------------------- the threshold the reader picked */

let minMemo = null; // the choice when localStorage is blocked

function readMin() {
  try {
    const v = localStorage.getItem(MIN_KEY);
    const k = Object.keys(STORED).find((key) => STORED[key] === v) || (v === "min4" ? "min4" : null); // "min4": an older choice
    if (k) return k;
  } catch {
    /* storage blocked (a private window): the choice of this visit */
  }
  return minMemo;
}

function writeMin(key) {
  minMemo = key;
  try {
    localStorage.setItem(MIN_KEY, STORED[key]);
  } catch {
    /* the switch still works for this visit */
  }
}

/* ---------------------------------------------------------------- one round's side of the file */

/** one threshold of a round's `first`, in the page's terms; null when the round has none (a gap) */
function sideOf(raw, key) {
  const s = obj(obj(raw && raw.first)[key]);
  const never = num(s.never);
  if (never === null || never < 0) return null;
  const n = (k) => num(s[k]);
  const once = n("first_once");
  const unseen = n("first_unseen");
  return {
    never,
    min: n("min_attempts") ?? FALLBACK_MIN[key],
    solved: n("any_model"),
    held: n("first_held"),
    notHeld: isNum(once) ? Math.max(0, once - (unseen ?? 0)) : null,
    unseen,
    challenger: n("challenger"),
    chAttempts: n("challenger_attempts"),
    defender: n("defender"),
    eCh: n("expected_challenger"),
    seCh: n("expected_se_challenger"),
    eDef: n("expected_defender"),
    seDef: n("expected_se_defender"),
    cumFirst: n("cum_first"),
    cumNever: n("cum_never"),
    cumHeld: n("cum_held"),
    cumE: n("cum_expected"),
    cumESe: n("cum_expected_se"),
    cumEH: n("cum_expected_held"),
    cumEHSe: n("cum_expected_held_se"),
    leftOut: arr(s.left_out).filter((u) => isNum(u) || (typeof u === "string" && /^\d+$/.test(u))).map(Number),
  };
}

/** a count against luck by the two-standard-error rule: "more" | "fewer" | "luck", or "few" when luck's count is under
 *  MIN_EXPECTED (the rule needs more than that); null without an estimate */
function verdict(k, e, se) {
  if (!isNum(k) || !isNum(e) || !isNum(se)) return null;
  if (e < MIN_EXPECTED) return "few";
  if (k > e + 2 * se) return "more";
  if (k < e - 2 * se) return "fewer";
  return "luck";
}
const VERDICT = { luck: "no more than luck", more: "more than luck", fewer: "fewer than luck gives", few: "too few in this range to tell" };

/** the running counts before a range (its first round `first`): each field at the latest earlier round that has it, 0 without
 *  one; zero: no round of the file before the range */
function baseBefore(fall, first) {
  const before = fall.filter((x) => x.round < first);
  const b = { zero: !before.length };
  for (const k of [...CUM, ...CUM_SE]) {
    const last = [...before].reverse().find((x) => isNum(x.side[k]));
    b[k] = last ? last.side[k] : 0;
  }
  return b;
}

/** a round's side with its running counts restarted at the range's first round (base: baseBefore) */
function rebase(s, b) {
  const out = { ...s };
  for (const k of CUM) out[k] = isNum(s[k]) ? s[k] - b[k] : null;
  for (const k of CUM_SE) out[k] = isNum(s[k]) ? Math.sqrt(Math.max(0, s[k] ** 2 - b[k] ** 2)) : null;
  return out;
}

/** the latest round of a list (sides on, in order) with the running counts: { round, side } | null */
function latestOf(xs) {
  const x = [...xs].reverse().find((y) => isNum(y.side.cumFirst) && isNum(y.side.cumE));
  return x ? { round: x.round, side: x.side } : null;
}

/** the running counts against luck, as of one round's side: the finding's words and the summary's. when: "so far", or "in
 *  this range" for counts restarted at a range's first round */
function soFarWords(s, when = "so far") {
  const vs = verdict(s.cumFirst, s.cumE, s.cumESe);
  const vh = verdict(s.cumHeld, s.cumEH, s.cumEHSe);
  if (!vs) return null;
  const solves = `${plural(s.cumFirst, "first-time pass", "first-time passes")} ${when} against ${about(s.cumE)} by luck (${pm(s.cumESe)})`;
  const held = vh ? `${fmtInt(s.cumHeld)} held against ${about(s.cumEH)} (${pm(s.cumEHSe)})` : null;
  if (!held) return { text: `${solves}: ${VERDICT[vs]}.`, vs, vh };
  return { text: vs === vh ? `${solves} · ${held}: ${VERDICT[vs]}.` : `${solves}: ${VERDICT[vs]} · ${held}: ${VERDICT[vh]}.`, vs, vh };
}

/** the side of the file's latest round that has the running counts, for a threshold */
function latestSide(file, key) {
  const rounds = arr(file && file.rounds).filter((r) => r && isNum(r.round)).sort((a, b) => b.round - a.round);
  for (const r of rounds) {
    const s = sideOf(r, key);
    if (s && isNum(s.cumFirst) && isNum(s.cumE)) return { round: r.round, side: s };
  }
  return null;
}

/** The closed fold-out's line: "71 first-time passes against about 76 by luck: no more than luck", at the default threshold
 *  (the strictest in the file): with the ctx of a page that has the range picker over the reader's range (the running counts
 *  restarted at its first round, as of its latest round with them), else as of the file's latest round; null without the
 *  file or without `first`. Pure. */
export function summary(core, file, ctx) {
  return guard("first-time passes summary", () => {
    const key = THRESHOLDS.find((k) => latestSide(file, k));
    if (!key) return null;
    let s = latestSide(file, key).side;
    if (hasRange(ctx)) {
      const rows = arr(file.rounds).filter((r) => r && isNum(r.round)).sort((a, b) => a.round - b.round);
      const R = shownRounds(core, ctx, [...arr(core?.rounds).map((r) => r && r.round), ...rows.map((r) => r.round)]);
      const fall = rows.map((r) => ({ round: r.round, side: sideOf(r, key) })).filter((x) => x.side);
      const base = baseBefore(fall, R.first);
      const l = latestOf(fall.filter((x) => R.has(x.round)).map((x) => ({ ...x, side: rebase(x.side, base) })));
      if (!l) return noneIn(R, "no first-time pass counts").replace(/\.$/, "");
      s = l.side;
    }
    return `${plural(s.cumFirst, "first-time pass", "first-time passes")} against ${about(s.cumE)} by luck: ${VERDICT[verdict(s.cumFirst, s.cumE, s.cumESe)]}`;
  }, null);
}

/* ---------------------------------------------------------------- the data of the window */

/** the gain section's window, with this block's threshold and each round's side; null when no round has `first` */
function dataOf(core, ctx, file) {
  const D = windowData(core, ctx, file, pal(), isPhone());
  if (!D) return null;
  const have = THRESHOLDS.filter((k) => D.all.some((x) => sideOf(x.raw, k)));
  if (!have.length) return null;
  const wanted = readMin();
  const min = have.includes(wanted) ? wanted : have[0];
  const pick = (xs) => xs.map((x) => ({ ...x, side: sideOf(x.raw, min) })).filter((x) => x.side);
  const fall = pick(D.all);
  // on a page with the range picker the running counts restart at the range's first round (none to take off when the range
  // starts at or before the file's first round), as of the range's latest round
  const ranged = D.range.spec !== null;
  const base = ranged ? baseBefore(fall, D.first) : null;
  const rebased = Boolean(base && !base.zero);
  const fwin = pick(D.win).map((x) => (rebased ? { ...x, side: rebase(x.side, base) } : x));
  const latest = ranged ? latestOf(fwin) : latestSide(file, min);
  const minAttempts = fall.length ? fall[fall.length - 1].side.min : FALLBACK_MIN[min];
  const since = rebased ? (fwin.length ? fwin[0].round : D.first) : fall.length ? fall[0].round : null;
  return { ...D, min, have, fall, fwin, latest, minAttempts, F: new Map(fwin.map((x) => [x.round, x])), since, rebased, when: rebased ? "in this range" : "so far" };
}

/* ---------------------------------------------------------------- words */

/** the threshold in words: "in 16 or more earlier answers" | "in any earlier answer" */
const attemptsWords = (D) => (D.minAttempts > 1 ? `in ${fmtInt(D.minAttempts)} or more earlier answers` : "in any earlier answer");

/** what the luck rule expected of the defending model over every round with an expectation, against what happened */
function luckCheck(D) {
  const xs = D.fall.filter((x) => isNum(x.side.eDef) && isNum(x.side.defender));
  if (!xs.length) return null;
  const rs = xs.map((x) => x.round);
  return { from: Math.min(...rs), to: Math.max(...rs), expected: xs.reduce((t, x) => t + x.side.eDef, 0), happened: xs.reduce((t, x) => t + x.side.defender, 0) };
}

/** the earlier answers each reading asks for, from the data: { min16: 16, min4: 4, any: 1 } */
function minsOf(D) {
  const out = {};
  for (const k of THRESHOLDS) {
    const x = D.all.map((y) => sideOf(y.raw, k)).filter(Boolean).pop();
    out[k] = x ? x.min : FALLBACK_MIN[k];
  }
  return out;
}

function howWords(D) {
  const c = luckCheck(D);
  const m = minsOf(D);
  // the readings whose running count of first-time passes is below luck's band today, in words ("4 attempts")
  const below = THRESHOLDS.filter((k) => {
    const l = latestSide(D.file, k);
    return l && verdict(l.side.cumFirst, l.side.cumE, l.side.cumESe) === "fewer";
  }).map((k) => (m[k] > 1 ? `${fmtInt(m[k])} attempts` : "any attempt"));
  return [
    `A question counts as never solved when models answered it at least ${fmtInt(m.min16)} times in earlier rounds and every answer failed; the looser readings ask for ${fmtInt(m.min4)} answers, or ${fmtInt(m.any)}.`,
    "Every answer any model gave to the question in an earlier round counts: the defending model’s two answers, the retest model’s two and each entry’s. A pass or a fail counts, and so does an answer cut off at the length limit (as a fail); an error or a missing answer does not. An entry that could have learnt the answer keys (its behaviour drifted beyond the cap, or its crowned training file held too many of its test’s keys or copied too much pool text) is not counted at all, and a round whose challenger is such an entry has no challenger count.",
    "A first-time pass held when the defending model passed the question again the next time it answered it; it did not hold when the defending model failed it then, and it is undecided until the question comes back.",
    `Luck is what models no better than the defending one would solve by chance. Each question gets the chance of a pass that its difficulty and its failures so far give it, learnt from the defending model’s own answers in earlier rounds, and the line adds those chances over every answer the question received while it was never solved.${c ? ` Checked on the defending model’s own answers: over rounds ${c.from} to ${c.to} luck expected ${fmtInt(Math.round(c.expected))} first-time passes of the defending model where ${fmtInt(c.happened)} happened.` : ""}`,
    `In the readings, ± is one standard error of luck’s count; the band on the chart is two standard errors each way, and a count inside it is no more than luck. Luck takes every answer as one from a model exactly as good as the defending one, so a count above the band would mean the models answering these questions (mostly entries) solve them more often than the defending model would by luck, and a count below it${below.length ? `, as at ${below.join(" and at ")},` : ""} that they solve these hardest questions less often than the defending model would by luck: not that they were unlucky.`,
    `Each round’s set is small at the strictest reading (most rounds have fewer than ${TOO_FEW} such questions), so one round says little: a round with fewer than ${TOO_FEW} never-solved questions is too few to read, and the running lines carry the block.`,
  ];
}

/* ================================================================ the rows */

/** a running count against luck: { id, name, k (the count), e, se (luck), noun, keyName, context(r, s) } */
function soFarRow(D, o) {
  const { P } = D;
  const data = D.rounds.map((r) => {
    const x = D.F.get(r);
    const s = x ? x.side : null;
    const k = s ? s[o.k] : null;
    const e = s ? s[o.e] : null;
    const se = s ? s[o.se] : null;
    return { x: r, s, k: num(k), e: num(e), lo: isNum(e) && isNum(se) ? Math.max(0, e - 2 * se) : null, hi: isNum(e) && isNum(se) ? e + 2 * se : null, se: num(se) };
  });
  const vals = data.flatMap((d) => [d.k, d.hi]).filter(isNum);
  const axis = sparseAxis(vals, 4);
  const at = new Map(data.map((d) => [d.x, d]));
  const headAt = (r) => {
    const d = at.get(r);
    if (!d || !isNum(d.k)) return { reading: roundNone(r, "not measured"), context: [] };
    const v = verdict(d.k, d.e, d.se);
    return {
      reading: roundReading(r, [[o.word, fmtInt(d.k)], isNum(d.e) ? ["by luck", `${about(d.e)} (${isNum(d.se) ? pm(d.se) : "no range"})`] : null]),
      context: [...o.context(r, d.s), v ? ` ${VERDICT[v].charAt(0).toUpperCase()}${VERDICT[v].slice(1)}.` : ""],
    };
  };
  const head = headAt(D.sel);
  return {
    id: o.id,
    group: "sofar",
    name: o.name,
    reading: head.reading,
    context: head.context,
    headAt,
    how: howWords(D),
    key: [
      { label: o.keyName, color: P.accent, kind: "line" },
      { label: "luck", color: P.grey, kind: "dash" },
      { label: "luck’s range, two standard errors each way", color: P.grey, kind: "band" },
    ],
    height: 150,
    margin: { t: 12, b: 10 },
    y: { domain: axis.domain },
    ticks: axis.ticks,
    format: (t) => fmtInt(t),
    draw(p) {
      if (!vals.length) return p.note(NO_DATA);
      // luck: an estimate, so its range is drawn, as a band, under its dashed line
      p.band(data.filter((d) => isNum(d.lo)), { color: P.grey, opacity: BAND_OPACITY });
      p.line(data.map((d) => ({ x: d.x, y: d.e })), { color: P.grey, width: 1.5, dash: "4 3" });
      // what happened: a plain line
      p.line(data.map((d) => ({ x: d.x, y: d.k })), { color: P.accent, width: 2 });
      data.forEach((d, i) => {
        if (isNum(d.k) && !isNum(data[i - 1]?.k) && !isNum(data[i + 1]?.k)) p.dot(p.x(d.x), p.y(d.k), { r: 2.4, fill: P.accent });
      });
      const l = [...data].reverse().find((d) => isNum(d.k));
      if (l) {
        const m = p.dot(p.x(l.x), p.y(l.k), { r: 3.6, fill: P.accent });
        m.setAttribute("data-round", l.x);
        m.setAttribute("data-v", l.k);
      }
    },
    readout(r) {
      const d = at.get(r);
      if (!d || !isNum(d.k)) return [];
      const out = [{ label: o.readName, text: o.readText(d), color: P.accent, kind: "line" }];
      if (isNum(d.e)) out.push({ label: "By luck", text: `${about(d.e)}${isNum(d.se) ? ` (${pm(d.se)})` : ""}`, color: P.grey, kind: "dash" });
      return out;
    },
  };
}

function heldRow(D) {
  return soFarRow(D, {
    id: "held",
    name: "Held so far",
    word: "held",
    k: "cumHeld",
    e: "cumEH",
    se: "cumEHSe",
    keyName: "held",
    readName: "Held",
    readText: (d) => fmtInt(d.k),
    context: (r) => ["First-time passes the defending model passed again the next time it answered them, as of ", roundLink(D, r), "."],
  });
}

function solvesRow(D) {
  return soFarRow(D, {
    id: "solves",
    name: "First-time passes so far",
    word: "solved",
    k: "cumFirst",
    e: "cumE",
    se: "cumESe",
    keyName: "first-time passes",
    readName: "First-time passes",
    // "seen never solved" only over the whole history: a range's first-time passes can be of questions that became never
    // solved before it
    readText: (d) => (isNum(d.s?.cumNever) && !D.rebased ? `${fmtInt(d.k)} of ${fmtInt(d.s.cumNever)} seen never solved` : fmtInt(d.k)),
    context: (r, s) => [
      `Questions solved for the first time${D.since !== null ? " since " : ""}`,
      D.since !== null ? roundLink(D, D.since) : "",
      isNum(s?.cumNever) && !D.rebased ? `, of ${fmtInt(s.cumNever)} seen never solved ${attemptsWords(D)}` : D.rebased ? `, never solved ${attemptsWords(D)}` : "",
      ", as of ",
      roundLink(D, r),
      ".",
    ],
  });
}

/** why a round's challenger has no count: it is one of the entries left out */
const leftOutWords = (x) => (x.uid !== null && x.side.leftOut.includes(x.uid) ? "left out (it could have learnt the answer keys)" : "not counted");

function roundRow(D) {
  const { P } = D;
  const data = D.rounds.map((r) => {
    const x = D.F.get(r);
    return { x: r, item: x || null, s: x ? x.side : null };
  });
  const vals = data.flatMap((d) => (d.s ? [d.s.never, d.s.solved] : [])).filter(isNum);
  const axis = sparseAxis(vals, 4);
  const at = new Map(data.map((d) => [d.x, d]));
  const headAt = (r) => {
    const d = at.get(r);
    const s = d && d.s;
    if (!s) return { reading: roundNone(r, "not measured"), context: [] };
    if (s.never === 0) return { reading: roundNone(r, `no question never solved ${attemptsWords(D)}`), context: [] };
    const parts = [["never solved", fmtInt(s.never)], ["solved now", fmtInt(s.solved ?? 0)], isNum(s.held) ? ["held", fmtInt(s.held)] : null];
    const detail = [isNum(s.notHeld) && s.notHeld ? `${fmtInt(s.notHeld)} did not hold` : null, isNum(s.unseen) && s.unseen ? `${fmtInt(s.unseen)} not answered again yet` : null].filter(Boolean);
    const few = s.never < TOO_FEW;
    const who = isNum(s.challenger)
      ? `The challenger, ${challengerName(d.item)}, solved ${fmtInt(s.challenger)} against ${about(s.eCh ?? 0)} by luck${isNum(s.seCh) ? ` (${pm(s.seCh)})` : ""}; the defending model ${fmtInt(s.defender ?? 0)} against ${about(s.eDef ?? 0)}${isNum(s.seDef) ? ` (${pm(s.seDef)})` : ""}.`
      : `The challenger, ${challengerName(d.item)}, is ${leftOutWords(d.item)}.`;
    return {
      reading: roundReading(r, parts),
      context: [few ? `Too few to read: one round needs about ${TOO_FEW} never-solved questions to say anything, and the running lines above carry the block.` : who, detail.length ? ` Of the solves, ${detail.join(" and ")}.` : ""],
    };
  };
  const head = headAt(D.sel);
  return {
    id: "round",
    group: "round",
    name: "This round",
    reading: head.reading,
    context: head.context,
    headAt,
    key: [
      { label: "never-solved questions", color: P.grey, kind: "band" },
      { label: "solved, held", color: P.accent, kind: "bar" },
      { label: "solved, did not hold", color: P.grey, kind: "bar" },
      { label: "solved, not answered again yet", color: P.grey, kind: "bar-o" },
    ],
    height: 110,
    margin: { t: 10, b: 8 },
    y: { domain: axis.domain },
    ticks: axis.ticks,
    format: (t) => fmtInt(t),
    draw(p) {
      if (!vals.length) return p.note(NO_DATA);
      // the set, behind: a light column as high as the round's never-solved questions; the solves in front of it
      const bw = Math.max(3, Math.min(14, p.unit * 0.56));
      for (const d of data) {
        if (!d.s || !(d.s.never > 0)) continue;
        const y0 = p.y(0);
        const y1 = p.y(d.s.never);
        p.layer("area").append(svgEl("rect", { x: p.x(d.x) - bw / 2, y: y1, width: bw, height: Math.max(0.5, y0 - y1), rx: 1.5, fill: P.grey, opacity: BAND_OPACITY, "data-round": d.x, "data-never": d.s.never }));
      }
      p.columns(
        data
          .filter((d) => d.s && d.s.solved > 0)
          .map((d) => ({ x: d.x, parts: [{ v: d.s.held ?? 0, color: P.accent }, { v: d.s.notHeld ?? 0, color: P.grey }, { v: d.s.unseen ?? 0, color: P.grey, hollow: true }] })),
        { frac: 0.56, max: 14 }
      );
    },
    readout(r) {
      const d = at.get(r);
      if (!d || !d.s) return [];
      const s = d.s;
      const out = [
        { label: "Never-solved questions", text: fmtInt(s.never), color: P.grey, kind: "band" },
        { label: "Solved for the first time", text: fmtInt(s.solved ?? 0), color: null },
      ];
      if (isNum(s.held)) out.push({ label: "Held", text: fmtInt(s.held), color: P.accent, kind: "bar" });
      if (isNum(s.notHeld)) out.push({ label: "Did not hold", text: fmtInt(s.notHeld), color: P.grey, kind: "bar" });
      if (isNum(s.unseen)) out.push({ label: "Not answered again yet", text: fmtInt(s.unseen), color: P.grey, kind: "bar-o" });
      if (isNum(s.challenger)) out.push({ label: `Challenger, ${challengerName(d.item)}`, text: `${fmtInt(s.challenger)}${isNum(s.eCh) ? `, luck ${about(s.eCh)}` : ""}`, color: null });
      else out.push({ label: `Challenger, ${challengerName(d.item)}`, text: leftOutWords(d.item), color: null });
      if (isNum(s.defender)) out.push({ label: "Defending model", text: `${fmtInt(s.defender)}${isNum(s.eDef) ? `, luck ${about(s.eDef)}` : ""}`, color: null });
      return out;
    },
    table: tableSpec(D),
  };
}

/* ---- the table view: every number of the rounds shown, newest round first */

function tableSpec(D) {
  const luck = (e, se) => (isNum(e) ? `${about(e)}${isNum(se) ? ` (${pm(se)})` : ""}` : "");
  const n = (v) => (isNum(v) ? fmtInt(v) : "");
  return {
    label: "First-time passes",
    caption: "First-time passes, newest round first",
    note: `Never solved: the round’s scored questions models had failed ${attemptsWords(D)}, every time. Luck: what models no better than the defending one would give by chance, ± one standard error. A challenger left out could have learnt the answer keys.`,
    rows: () => [...D.fwin].reverse(),
    columns: [
      { key: "never", label: "Never solved", num: true, get: (x) => x.side.never, format: n },
      { key: "solved", label: "Solved", num: true, get: (x) => x.side.solved, format: n },
      { key: "held", label: "Held", num: true, get: (x) => x.side.held, format: n },
      { key: "notHeld", label: "Did not hold", num: true, get: (x) => x.side.notHeld, format: n },
      { key: "unseen", label: "Not answered again yet", num: true, get: (x) => x.side.unseen, format: n },
      { key: "ch", label: "Challenger", num: true, get: (x) => x.side.challenger, format: (v, x) => (isNum(v) ? fmtInt(v) : "left out") },
      { key: "chLuck", label: "Challenger, luck", num: true, get: (x) => x.side.eCh, format: (v, x) => luck(v, x.side.seCh) },
      { key: "de", label: "Defending model", num: true, get: (x) => x.side.defender, format: n },
      { key: "deLuck", label: "Defending model, luck", num: true, get: (x) => x.side.eDef, format: (v, x) => luck(v, x.side.seDef) },
      { key: "cum", label: "Solved so far", num: true, get: (x) => x.side.cumFirst, format: n },
      { key: "cumLuck", label: "Solved so far, luck", num: true, get: (x) => x.side.cumE, format: (v, x) => luck(v, x.side.cumESe) },
      { key: "cumHeld", label: "Held so far", num: true, get: (x) => x.side.cumHeld, format: n },
      { key: "cumHeldLuck", label: "Held so far, luck", num: true, get: (x) => x.side.cumEH, format: (v, x) => luck(v, x.side.cumEHSe) },
    ],
  };
}

/* ================================================================ the block */

const GROUPS = [
  { id: "sofar", title: "So far" },
  { id: "round", title: "Round by round" },
];

/** the switch's words, from the data: "16 or more attempts", "4 or more", "any" */
function minLabel(D, key, first) {
  const m = minsOf(D)[key];
  return m > 1 ? `${fmtInt(m)} or more${first ? " attempts" : ""}` : "any";
}

function header(D, ctx) {
  const aside = []; // the rounds shown are the page's range (range.js): no window switch of the block's own
  if (D.have.length > 1) {
    aside.push(seg(D.have.map((k, i) => ({ value: k, label: minLabel(D, k, i === 0) })), D.min, (v) => {
      writeMin(v);
      ctx.rerender();
    }, { label: "Earlier answers, every one failed, that make a question never solved" }));
  }
  const b = block({ title: "First-time passes", aside });
  const f = D.latest ? soFarWords(D.latest.side, D.when) : null;
  if (f) b.body.append(el("p", { class: "gr-find fp-find", "data-verdict": f.vs, "data-held": f.vh || "" }, f.text));
  return b;
}

function draw(mount, core, ctx, file) {
  const D = dataOf(core, ctx, file);
  if (!D) return; // no round with first-time passes: nothing to draw
  const specs = [heldRow, solvesRow, roundRow].map((f) => guard(`first-time passes ${f.name}`, () => f(D))).filter(Boolean);
  if (!specs.length) return;
  const root = el("div", { class: "gr fp", "data-min": D.min, "data-min-attempts": String(D.minAttempts) });
  mount.append(root);
  const b = header(D, ctx);
  root.append(b.el);
  // a range with no round of first-time passes: one line, no empty rows
  if (!D.fwin.length) b.body.append(el("p", { class: "ui-note fp-none" }, noneIn(D.range, "No first-time pass counts")));
  else rowsOnAxis(b.body, D, ctx, specs, GROUPS, state);
}

export function render(mount, core, ctx) {
  drawWithFile(mount, core, ctx, state, draw);
}
