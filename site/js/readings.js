// readings.js - every generated sentence and number of the redesigned pages, as pure functions of core.json.
// No DOM, no d3, no window: an ES module that runs in the browser and under node (tools/readings_dump.mjs).
//
// Exports (the contract for the page builders: fields may be added, never renamed):
//
//   roundNews(core, round?) -> null | {
//     round, closedAt, isLatest, headline, deck, tone,             headline: the round's outcome line with a stop ("Crowned
//                                                                  uid 702: failed retest."); tone: "ok" | "watch" | "alarm"
//     entries: [{ uid, queuePos, gain, signal, drift, weight, trainS, status, result, flags: [text], level, crowned, hasAnswers }],
//     bar, crownLuck,                                              the round's crown bar; its chance of a crown by luck
//     live: null | { round, text, startedAt, typicalS, seats, seatCap, retesting: null | { round, uid }, fetchedAt, phase }
//   }
//     Without `round`: the latest closed round, with the round in progress as `live`. With `round`: that closed round,
//     worded for its record page (`live` is null); null when the round is not in the data. The deck, at most three
//     sentences, says what the outcome's facts rows do not: the alarm first when the round is one, then the retest this
//     round ran of the previous crown, the pool swap before it and the round's other flags. It may be empty.
//   roundOutcome(core, round?) -> null | { round, kind, line, short: { crown, fate }, winnerUid, state, facts }
//     kind   "held" | "retest_pending" | "passed_merged" | "failed_retest" | "merged_failed_retest" | "reverted" |
//            "retest_no_decision" | "no_decision"
//     line   the headline, no final stop: "Defending model held", "Crowned uid 702: failed retest", "No decision". Its two
//            halves are `short`: crown "Crowned uid 702" | "Defending model held" | "No decision", fate "failed retest" ("" when
//            held or no decision); line = short.crown + (short.fate ? ": " + short.fate : "")
//     state  "ok" | "watch" | "alarm": the round's flags, as roundNews.tone (alarm: an entry over the drift cap or a crowned
//            file over a limit; watch: a flag below that). A failed retest is not an alarm. "open" is never given.
//     facts  the rows under the headline, [{ label, text, round?, entry? }]: "Crown" and "Retest" (round: the round that ran
//            the retest) for a crown, "After" for a crown reverted by hand, "Best entry" (entry: [round, uid]) when the
//            defending model held, "Why" for no decision
//     Without `round`: the latest closed round. null when that round is not in the data or no round has closed.
//   answers(core)        -> [{ id: "gaming" | "test" | "model" | "running", question, answer, support, state, stateLabel, page }]
//   pageLead(core, page) -> null | { question, answer, support, state, stateLabel }   page: "exploits" | "test" | "progress" | "rounds"
//   problems(core)       -> [{ id, statement, detail, page, tripwire?, state, stateLabel }]   standing weaknesses, fixed order
//   boardRows(core)      -> { [id]: { id, group, name, reading, context, tone, how, more, value, round } }
//   entriesToCheck(core) -> [{ round, uid, queuePos, reasons: [text], level, drift, weight, gain, signal, status, result,
//                              fate, hasAnswers }]   newest round first
//   luck(core)           -> { retestBar, retestLuck, decided, passed, expectedPassed, meanRetestGain, meanCrownGain, noiseSd,
//                             bar, entriesInEra, entriesAboveBar, luckShare, expectedAboveBar, crownsInEra, crownsExpected,
//                             eraFirstRound, leftOut }
//                             leftOut: the rounds whose entries every era's counts leave out (crowns reverted by hand: their
//                             files smuggled in answer keys), the same rule as the pipeline's era counts
//   swaps(core)          -> [{ round, size, out, broken, retired, rotated, back, fresh, from, move }]   every round that swapped
//                             at least 2% of the pool (by any reason), oldest first; move: the change of the pass rate on all
//                             questions from the round before (null without both)
//   keyChecks(core)      -> { known, rulings, rows, wrong, unclear, unsettled, pending, blind, inUse, plausible, counts }
//     The questions where the model confidently gives an answer that is not the key (core.consensus_wrong), joined with the
//     judges' rulings (core.judge.suspects) by question id, and the rulings that both judges agree find a wrong key or an
//     unclear question elsewhere: the rolling audit's (core.judge.audit_faults, every day's, with audit_recent, the
//     window's) and the check of the classifier's screen (screen_checks); a suspect ruling on the same question wins, then
//     the newest. (The pipeline's key history counts the suspect and audit rulings, not the screen's checks.) Each is a
//     wrong key, an unclear question or a blind spot of the model (the key is right, the question is clear, the model is
//     confidently wrong: a good question). Only the first two are faults of the pool, and only when both judges agree.
//     rows       every row: its consensus_wrong fields, `origin` ("consensus"; "failure": a ruling on a question the model
//                keeps failing that is not in that list; "audit": a fault the rolling audit found on a question that is not
//                in it either; "screen": one the check of the classifier's screen found; for these, `state` comes from
//                core.question_states, null when absent),
//                `inUse` (state "in use"; states are "in use" | "withdrawn" | "retired"),
//                reach: { known, reached, passes, tries, share, entries, entriesTried, modelPasses, modelTries, rounds, by }
//                (known: reach_rounds > 0; when not known, reached and the counts are null), `ruling` (the QuestionVerdict or
//                null), `list` and `label` (keyRuling). Listed in the order of the five lists.
//     wrong, unclear, unsettled, pending, blind   the five lists (titles in KEY_LISTS): both judges find the key wrong; both
//                find the question unclear as written; the judges disagree, or one judge alone doubts the key; no ruling yet;
//                the key is right (one judge is enough: the second is asked only when the first doubts the key). Rows in use
//                first, then: newest ruling first (wrong, unclear, unsettled); keys no model has reached, then the least
//                reached, then agreement times answers (pending; agreement times answers alone when `known` is false);
//                agreement (blind)
//     known      false when no row was counted for key reach (old data, or the count failed): no reach hint, no reach order
//     rulings    true when the judges have ruled on at least one question
//     inUse      rows in use; plausible: of them, those that may be a fault of the pool (wrong, unclear, and pending rows whose
//                key no model has reached); counts over rows in use: { wrong, unclear, unsettled, pending, pendingReached,
//                pendingNeverReached, blind }
//   answerStatus(core, a) -> { result, mark, match, judge, judges, state, line }   ONE answer's status, for every page:
//     a: { qid, round, role, sample, outcome, answer, differs, looksRight } (role "defender" | "winner" | "entry", or the data's
//     "head"; outcome the letter P | F | C | E | "-"; differs and looksRight the round index's mechanical flags)
//     result "passed" | "failed" | "ran out of length" | "error" | "no answer";  mark "pass" | "fail" | "cut" | "none"
//     match  "matches the key" (a pass with a final answer, differs false) | "differs from the key in form" (a pass with
//            differs) | "matches the key, but failed" (a fail with looksRight) | null
//     judge  the judges' word: on this answer (core.judge.form_rulings) "Judges: wrong answer that passed" | "Judges: unclear" |
//            "Judges disagree on this answer", else on the question (keyChecks) "Judges: wrong key" | "Judges: unclear
//            question" | "Judges disagree on the key" | "Judges: the key is right"; null when nobody ruled. judges: both,
//            the answer's own first
//     state  "open" only for a fault both judges agree on (a wrong answer that passed; a wrong key or an unclear question while
//            the question has not left the pool); never from a mechanical flag, never for a blind spot.
//     line   the result in one sentence, then each judges' word as one
//   formRuling(core, { qid, round, role, sample }) -> the judges' FormRuling on that answer, or null
//   questionState(core, qid) -> "in use" | "withdrawn" | "retired" | null   a question's pool state: its consensus_wrong row's,
//                             else core.question_states (every question the judge data mentions); null when neither knows it
//   keyRuling(ruling)    -> { list, label }   one QuestionVerdict (or null) in the words of keyChecks. label: "Wrong key" |
//                             "Unclear question: ill-posed" (": needs a figure", ": several valid answers") | "Judges disagree" |
//                             "One judge only: wrong key" (or its other reading) | "Not checked yet" | "Model blind spot: the
//                             key is right"
//   brokenReading(core)  -> null | { value, lo, hi, n, broken, disputed, source: "rolling" | "audit", newestAt, windowDays, byGroup, round }
//                             the broken share of the test: the judges' rolling audit once it has ruled ROLLING_MIN questions
//                             (source "rolling": newestAt, windowDays), else the one-off audit's rate by source times the
//                             test's mix of `round` (source "audit"). byGroup: { [source]: { n, broken, disputed?, value, lo, hi } }
//   fileReviews(core)    -> [{ ...FileReview, agreed, alarm, open, link }]   the judges' reviews of crowned files and flagged
//                             entries, newest round first. agreed: both judges; alarm: both find answer smuggling in one of
//                             the last RECENT_ROUNDS rounds; open: the same in an older round whose crown was merged and never
//                             reverted (an open problem); link: { round } for a crowned file, { entry: [round, uid] } for an entry.
//                             Only "smuggling" by both judges sets alarm or open: "suspicious", one judge or a dispute never do
//   gainSentence(summary, identical?) -> null | text   the reading of "Where the gain came from", from a roles.js
//                             h2hSummary, one short line. With a yardstick (RoundIndex.identical: what a model no better than
//                             the defending one would score, per class) it is the gain beyond chance: "sure +1.5 · unsure
//                             +0.4 · total +1.9 points" (sure: questions the defending model got right on both tries or
//                             wrong on both; unsure: one of two; the total is the gain). Without one, only the counts:
//                             "won 178 · lost 176 · unsure 730 questions". null when no question was scored
//   gainExcess(points, identical) -> null | { clear, split }   the gain beyond chance as fractions: clear (the sure
//                             questions) = gained + lost, split (the unsure ones) = split_pass + split_fail, each minus the
//                             same classes of `identical`
//   gainOverTime(gain)   -> null | text   gain_rounds.json (parsed) in one finding: over the crowns with a yardstick, in how
//                             many the sure questions carry more of the gain beyond chance than the unsure ones, with the
//                             median of each part; null with fewer than OVER_TIME_MIN such crowns
//   resultWords(entry, row?) -> an entry's result in words: "crowned", "under the bar", "lost", "beaten by the crown",
//                             "failed the easy check", "duplicate", "not trained", "update too small to count", "not scored"
//   fateWords(row)       -> what became of a round's crown: "passed retest, merged", "failed retest",
//                             "merged, then failed retest", "reverted by hand", "retest pending", "retest gave no decision", ""
//   stateLabel(state)    -> "Normal" | "Open problem" | "Needs a look" | "Alarm"
//   readingErrors()      -> [text]  errors the guards caught instead of throwing (empty in a healthy build; tests read it)
//   STATE_LABEL, QUESTIONS, PAGES, BOARD_GROUPS, KEY_LISTS   the fixed words and orders behind the functions above
//
// States: "ok" normal. "open" a standing weakness: a reading in watch or alarm that did not move into that state in the
// last few rounds (an improvement, say from alarm to watch, stays open). "watch" and "alarm": a reading that moved into
// that state in the last few rounds, or a live flag in the latest round.
// A judge's verdict changes a state only when both judges agree. A sampled estimate (the judges' check
// of passes that differ from the key in form) is worded "about", with its range, and changes no state.
// Numbers come back raw (fractions, seconds, Unix seconds). Strings carry no times: the page adds "23 min ago" itself.

import { fmtInt, fmtNum, fmtPct, fmtDur, plural, median, mean, sd, normCdf, list, MINUS } from "./util.js";
import { LIMITS, overLimit, outlierRounds, roundTiming } from "./titles.js";

/* ---------------------------------------------------------------- fixed words */

export const STATE_LABEL = { ok: "Normal", open: "Open problem", watch: "Needs a look", alarm: "Alarm" };

export const QUESTIONS = {
  gaming: { question: "Is anyone gaming the test?", page: "exploits", readings: ["key_exposure", "drift"] },
  test: { question: "Can the test be trusted?", page: "test", readings: ["broken_cleanup", "grader", "retest_reuse"] },
  model: { question: "Is the model improving?", page: "progress", readings: ["crown_noise", "progress"] },
  running: { question: "Is it running?", page: "rounds", readings: ["operations"] },
};
const ANSWER_IDS = ["gaming", "test", "model", "running"];

export const PAGES = ["exploits", "test", "progress", "rounds"];
const ANSWER_OF_PAGE = { exploits: "gaming", test: "test", progress: "model", rounds: "running" };

export const BOARD_GROUPS = [
  { id: "model", question: QUESTIONS.model.question, page: "progress" },
  { id: "gaming", question: QUESTIONS.gaming.question, page: "exploits" },
  { id: "test", question: QUESTIONS.test.question, page: "test" },
  { id: "running", question: QUESTIONS.running.question, page: "rounds" },
];

/** The five lists of keyChecks, in their order, with their titles. */
export const KEY_LISTS = {
  wrong: "Wrong key: fix or remove",
  unclear: "Unclear question: fix or remove",
  unsettled: "Judges disagree",
  pending: "Not checked yet",
  blind: "Model blind spot: the key is right",
};
const KEY_LIST_IDS = Object.keys(KEY_LISTS);

const AP = "’";
const RECENT_ROUNDS = 3; // tripwires.RECENT_ROUNDS: how far back changed_recently looks
const PROGRESS_N = 10; // rounds at each end of the like-for-like comparison (tripwires.PROGRESS_N)
const TYPICAL_ROUNDS = 10; // closed rounds behind "usually" (build.TYPICAL_ROUNDS)
const RETEST_BAR = 0.5; // the retest bar when the build does not publish one
const FLAT = 0.01; // a like-for-like move within 1 point is no measurable gain
const TRAINED_LINE = 0.1; // the share of the test already trained on that makes an open problem
const HEADLINE_GAP = 0.02; // the pass rate on all questions running this far ahead of the same questions makes an open problem
const SWAP_SHARE = 0.02; // a round that swaps this share of the pool out (for any reason) is a swap
const SWAP_RECENT = 10; // the pass-rate problem names the latest swap of the last 10 rounds
const ROLLING_MIN = 30; // the judges' rolling audit gives the broken share once it has ruled this many questions
const BROKEN_LINE = 0.05; // tripwires.BROKEN_WATCH: a broken share above this is an open problem
const DECK_SENTENCES = 3;
const IN_USE = "in use";
const PHASE = { RUNNING: "running", APPLY: "applying the result", IDLE: "waiting to start" };
const FATE_WORDS = {
  passed_merged: "passed retest, merged",
  failed_retest: "failed retest",
  merged_failed_retest: "merged, then failed retest",
  reverted: "reverted by hand",
  retest_pending: "retest pending",
  no_decision: "retest gave no decision",
};
const FATE_OF_STATUS = { paid: "passed_merged", unpaid: "failed_retest", no_decision: "no_decision", pending: "retest_pending" };
const OUTCOME_OF_FATE = {
  retest_pending: "retest_pending",
  passed_merged: "passed_merged",
  failed_retest: "failed_retest",
  merged_failed_retest: "merged_failed_retest",
  reverted: "reverted",
  no_decision: "retest_no_decision",
};
const RETIRED_WORD = { withdrawn: "broken", high: "too easy", low: "too hard" };
const SEV = { ok: 0, unknown: 0, open: 0, watch: 1, alarm: 2 };
// what is unclear about a question both judges find unclear, and what one judge alone read
const UNCLEAR_WORDS = { ill_posed: "ill-posed", needs_figure: "needs a figure", multiple_answers: "several valid answers" };
const KEY_WRONG_VERDICTS = new Set(["wrong_key", "both_wrong", "partial_key"]);

/* ---------------------------------------------------------------- guards: never throw, but keep what went wrong */

const ERRORS = [];
const MAX_ERRORS = 50;

function note(where, err) {
  if (ERRORS.length < MAX_ERRORS) ERRORS.push(`${where}: ${err && err.message ? err.message : String(err)}`);
}

function attempt(where, fn, fallback) {
  try {
    return fn();
  } catch (err) {
    note(where, err);
    return typeof fallback === "function" ? fallback() : fallback;
  }
}

export function readingErrors() {
  return ERRORS.slice();
}

/* ---------------------------------------------------------------- small helpers */

const isNum = (v) => typeof v === "number" && Number.isFinite(v);
const num = (v) => (isNum(v) ? v : null);
const last = (xs) => (xs.length ? xs[xs.length - 1] : null);
const NUMW = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"];
const nw = (n) => (Number.isInteger(n) && n >= 0 && n <= 10 ? NUMW[n] : fmtInt(n));
const p0 = (v) => fmtPct(v, 0);
const p1 = (v) => fmtPct(v, 1);
const d3 = (v) => fmtNum(v, 3);
const sev = (s) => SEV[s] ?? 0;
const crownOf = (n) => `Round ${n}${AP}s crown`;
const crownOfMid = (n) => `round ${n}${AP}s crown`;
const capFirst = (t) => (t ? t.charAt(0).toUpperCase() + t.slice(1) : t);

/** Points with a sign: 0.0193 -> "+1.9", -0.0121 -> "−1.2", 0.0004 -> "0.0". */
function sgn(f, d = 1) {
  const v = f * 100;
  const t = Math.abs(v).toFixed(d);
  return `${Number(t) === 0 ? "" : v > 0 ? "+" : MINUS}${t}`;
}

/** Points without a sign: 0.0193 -> "1.9". */
const pts = (f, d = 1) => Math.abs(f * 100).toFixed(d);

/** A difference of fractions that reads as 0.0 points. */

/** A short plain number: 1.5 -> "1.5", 0.25 -> "0.25". */
const short = (v) => String(Math.round(v * 100) / 100).replace("-", MINUS);

/** How many times: 4.155 -> "4.2", 20.9 -> "21". */
const ratio = (r) => (r >= 10 ? fmtInt(Math.round(r)) : fmtNum(r, 1));

/** An expected count: 8.02 -> "8", 2.7 -> "2.7". */
const count = (x) => (x >= 10 || Math.abs(x - Math.round(x)) < 0.05 ? fmtInt(Math.round(x)) : fmtNum(x, 1));

/** A signal (z) of an estimate: its own, else delta / se. */
const zOf = (est) => num(est?.z) ?? (isNum(est?.delta) && num(est?.se) > 0 ? est.delta / est.se : null);

/** "signal 1.82 against a bar of 1.5" */
const signalText = (z, bar) => `signal ${fmtNum(z, 2)}${isNum(bar) ? ` against a bar of ${short(bar)}` : ""}`;

/** A round length on a clock: 5477 s -> "1 h 31", 2700 s -> "45 min". */
function clock(s) {
  const m = Math.round(s / 60);
  if (m < 60) return `${m} min`;
  const h = Math.floor(m / 60);
  const r = m % 60;
  return r ? `${h} h ${String(r).padStart(2, "0")}` : `${h} h`;
}

const sentences = (parts) => parts.filter(Boolean).join(" ");

const TEXT_MAX = 160; // the longest a support line may run

/** The sentences in order, as many as fit in `max` characters (the first always). */
function fitSentences(parts, max = TEXT_MAX) {
  const out = [];
  for (const p of parts.filter(Boolean)) if (!out.length || sentences([...out, p]).length <= max) out.push(p);
  return sentences(out);
}

/* ---------------------------------------------------------------- context */

function arr(v) {
  return Array.isArray(v) ? v.filter((x) => x && typeof x === "object") : [];
}

function context(core) {
  const k = core && typeof core === "object" ? core : {};
  const meta = k.meta && typeof k.meta === "object" ? k.meta : {};
  const all = arr(k.rounds).filter((r) => isNum(r.round)).sort((a, b) => a.round - b.round);
  const L = all.some((r) => r.round === meta.latest_round) ? meta.latest_round : all.length ? last(all).round : null;
  const R = L === null ? [] : all.filter((r) => r.round <= L);
  const by = new Map(R.map((r) => [r.round, r]));
  const entries = L === null ? [] : arr(k.entries).filter((e) => isNum(e.round) && e.round <= L);
  const batches = L === null ? [] : arr(k.batches).filter((b) => isNum(b.round) && b.round <= L).sort((a, b) => a.round - b.round);
  const trip = new Map(arr(k.tripwires).filter((t) => t.id).map((t) => [t.id, t]));
  const flagged = new Set(arr(k.flagged_entries).map((f) => `${f.round}:${f.uid}`));
  const outs = attempt("outlierRounds", () => outlierRounds({ rounds: R, batches }), () => new Set());
  const live = k.live && typeof k.live === "object" ? k.live : null;
  const byRound = new Map();
  for (const e of entries) {
    if (!byRound.has(e.round)) byRound.set(e.round, []);
    byRound.get(e.round).push(e);
  }
  return {
    core: k,
    meta,
    R,
    by,
    L,
    entries,
    batches,
    trip,
    flagged,
    outs,
    judge: k.judge && typeof k.judge === "object" ? k.judge : null,
    cur: L === null ? null : by.get(L) || null,
    lastB: last(batches),
    cap: isNum(meta.drift_cap) ? meta.drift_cap : LIMITS.driftCap,
    watch: isNum(meta.drift_watch) ? meta.drift_watch : LIMITS.driftWatch,
    seatCap: num(live?.seat_cap) ?? 6,
    eras: arr(k.z_eras).filter((e) => isNum(e.bar) && isNum(e.first_round)).sort((a, b) => a.first_round - b.first_round),
    entriesOf: (r) => byRound.get(r) || [],
    batchOf: (r) => batches.find((b) => b.round === r) || null,
  };
}

/** The latest round (up to the latest closed one) whose `fn(row)` is a number: { row, v } or null. */
function latestWith(c, fn) {
  for (let i = c.R.length - 1; i >= 0; i--) {
    const v = attempt("latestWith", () => fn(c.R[i]), null);
    if (isNum(v)) return { row: c.R[i], v };
  }
  return null;
}

const when = (c, r) => (r === c.L ? "this round" : `in round ${r}`);
const crowned = (row) => !!row && isNum(row.winner_uid) && (row.outcome === "applied" || !!row.crown);
const wallOf = (row) => num(row?.wall_total_s) ?? (isNum(row?.closed_at) && isNum(row?.opened_at) ? row.closed_at - row.opened_at : null);

/** The crown bar of a round: its era's bar, or the latest bar set before it. */
function barOf(c, round) {
  const era = c.eras.find((e) => round >= e.first_round && round <= (num(e.last_round) ?? Infinity));
  if (era) return era.bar;
  const before = c.eras.filter((e) => e.first_round <= round);
  return before.length ? last(before).bar : null;
}

/** The largest behaviour drift of a round, from its entries or its row: { d, uid } or null. */
function driftTop(c, r) {
  return driftList(c, r)[0] || null;
}

/** An entry's behaviour drift: its own, or its round's top drift when the round names this entry and reads higher. */
function entryDrift(c, e) {
  const own = num(e.drift);
  const row = c.by.get(e.round);
  const top = num(row?.top_drift);
  if (top !== null && num(row.top_drift_uid) === num(e.uid) && (own === null || top > own)) return top;
  return own;
}

/** Every drift reading of a round, largest first: [{ uid, d }]. The round's top drift stands in for an entry the list lacks. */
function driftList(c, r) {
  const xs = c.entriesOf(r).map((e) => ({ uid: num(e.uid), d: entryDrift(c, e) })).filter((x) => x.d !== null);
  const row = c.by.get(r);
  const top = num(row?.top_drift);
  if (top !== null && !xs.some((x) => x.d >= top)) xs.push({ uid: num(row.top_drift_uid), d: top });
  return xs.sort((a, b) => b.d - a.d);
}

const uidText = (uid) => (isNum(uid) ? `uid ${uid}` : "An entry");

/** The median length of the last closed rounds, in seconds. */
function typicalLength(c) {
  const walls = c.R.slice(-TYPICAL_ROUNDS).map(wallOf).filter(isNum);
  return walls.length ? median(walls) : null;
}

/** The like-for-like and headline moves, last rounds against first rounds (the rule of the progress reading). */
function progressOf(c) {
  const core = c.R.filter((r) => isNum(r.core_pass?.value));
  if (core.length < 2) return null;
  const k = Math.min(PROGRESS_N, Math.floor(core.length / 2));
  const like = mean(core.slice(-k).map((r) => r.core_pass.value)) - mean(core.slice(0, k).map((r) => r.core_pass.value));
  const hs = c.R.filter((r) => isNum(r.headline_pass)).map((r) => r.headline_pass);
  const kh = Math.min(PROGRESS_N, Math.floor(hs.length / 2));
  const head = kh >= 1 ? mean(hs.slice(-kh)) - mean(hs.slice(0, kh)) : null;
  return { like, head, first: core[0].round };
}

/** Crowns with a retest result, outlier rounds left out, and what luck alone would pass. */
function retestCounts(c) {
  const rows = c.R.filter((r) => r.crown && (r.crown_status === "paid" || r.crown_status === "unpaid") && !c.outs.has(r.round));
  const passed = rows.filter((r) => r.crown_status === "paid").length;
  const bar = num(c.meta.retest_bar) ?? RETEST_BAR;
  const tail = 1 - normCdf(bar);
  return { rows, decided: rows.length, passed, bar, tail, expected: rows.length * tail };
}

/** What a round's pool swap did, or null when it swapped out less than SWAP_SHARE of the pool. out: questions taken out for any
 *  reason (broken: removed as broken; retired: as too easy or too hard; rotated: rotated out); back: retired questions that
 *  returned; fresh: new questions; from: where those that came in came from; move: the pass rate on all questions against
 *  the round before. */
function swapOf(c, row) {
  const p = row?.pool;
  if (!p || typeof p !== "object") return null;
  const by = p.retired_by_reason && typeof p.retired_by_reason === "object" ? p.retired_by_reason : {};
  const n = (k) => num(by[k]) ?? 0;
  const out = Object.values(by).reduce((s, v) => s + (num(v) ?? 0), 0);
  const size = num(p.active_size) || Object.values(p.mix || {}).reduce((s, v) => s + (num(v) ?? 0), 0);
  if (!(size > 0) || out / size < SWAP_SHARE) return null;
  const admitted = num(p.admitted) ?? 0;
  const back = Math.min(num(p.recycled) ?? 0, admitted);
  const prev = c.by.get(row.round - 1);
  const move = isNum(row.headline_pass) && isNum(prev?.headline_pass) ? row.headline_pass - prev.headline_pass : null;
  const from = Object.fromEntries(Object.entries(p.admitted_mix || {}).filter(([, v]) => num(v) > 0));
  return { round: row.round, size, out, broken: n("withdrawn"), retired: n("high") + n("low"), easy: n("high"), hard: n("low"), rotated: n("displaced"), back, fresh: admitted - back, from, move };
}

/** What left in a swap, by its largest part: "997 broken questions were removed", "218 questions were retired as too easy". */
function swapOut(sw) {
  if (sw.broken > 0 && sw.broken >= sw.retired && sw.broken >= sw.rotated) return `${fmtInt(sw.broken)} broken ${sw.broken === 1 ? "question was" : "questions were"} removed`;
  if (sw.retired > 0 && sw.retired >= sw.rotated) {
    const why = sw.easy && sw.hard ? "too easy or too hard" : sw.easy ? "too easy" : "too hard";
    return `${fmtInt(sw.retired)} ${sw.retired === 1 ? "question was" : "questions were"} retired as ${why}`;
  }
  return `${fmtInt(sw.out)} ${sw.out === 1 ? "question was" : "questions were"} rotated out`;
}

/** What came in: ["1,007 retired ones returned"], ["6 retired ones returned", "117 new ones entered"], ["none came in"]. */
function swapIn(sw) {
  const parts = [sw.back > 0 ? `${fmtInt(sw.back)} retired ${sw.back === 1 ? "one" : "ones"} returned` : "", sw.fresh > 0 ? `${fmtInt(sw.fresh)} new ${sw.fresh === 1 ? "one" : "ones"} entered` : ""].filter(Boolean);
  return parts.length ? parts : ["none came in"];
}

/** The deck's sentence about a swap before this round: what left, what came in, and how the pass rate on all questions moved:
 *  "Before this round 997 broken questions were removed and 1,007 retired ones returned; the pass rate on all questions rose
 *  4.6 points with it." */
function swapSentence(sw) {
  const d = sw.move === null ? null : Number((sw.move * 100).toFixed(1));
  const moved = d === null ? "" : d === 0 ? "; the pass rate on all questions held steady" : `; the pass rate on all questions ${d > 0 ? "rose" : "fell"} ${pts(sw.move)} points with it`;
  return `Before this round ${list([swapOut(sw), ...swapIn(sw)])}${moved}.`;
}

/** The judges' rolling audit, when it has ruled enough questions to give the broken share; else null. */
function rollingAudit(c) {
  const a = c.judge?.audit;
  return a && typeof a === "object" && num(a.n) !== null && a.n >= ROLLING_MIN && isNum(a.rate?.value) ? a : null;
}

/** A breakdown by source of an audit: { [source]: { n, broken, disputed?, value, lo, hi } }. */
function groupsOf(by, withDisputed) {
  const out = {};
  if (!by || typeof by !== "object") return out;
  for (const [g, x] of Object.entries(by)) {
    if (!x || typeof x !== "object") continue;
    const rate = x.rate && typeof x.rate === "object" ? x.rate : {};
    out[g] = { n: num(x.n), broken: num(x.broken), value: num(rate.value), lo: num(rate.lo), hi: num(rate.hi) };
    if (withDisputed) out[g].disputed = num(x.disputed);
  }
  return out;
}

/** The one-off audit over ALL its questions: { n, broken, value, lo, hi }, or null. */
function oneOffAudit(c) {
  const a = c.core.audit;
  if (!a || typeof a !== "object" || !isNum(a.overall?.value)) return null;
  const groups = Object.values(groupsOf(a.by_group, false));
  const n = num(a.n) ?? num(a.overall.n);
  const counted = groups.some((g) => g.broken !== null) ? groups.reduce((s, g) => s + (g.broken ?? 0), 0) : null;
  return { n, broken: counted ?? (n !== null ? Math.round(a.overall.value * n) : null), value: a.overall.value, lo: num(a.overall.lo), hi: num(a.overall.hi) };
}

/** The one reading of the broken share (brokenReading): the judges' rolling audit once it has ruled ROLLING_MIN questions,
 *  else the one-off audit over all its questions. Never the share among audited questions still in the pool: those are the
 *  ones the cleanups left, a biased sample that misses the retired questions that came back. */
function brokenOf(c) {
  const ra = rollingAudit(c);
  const history = oneOffAudit(c);
  if (ra) {
    const r = ra.rate;
    return { value: r.value, lo: num(r.lo), hi: num(r.hi), n: ra.n, broken: num(ra.broken), disputed: num(ra.disputed), source: "rolling", newestAt: num(ra.newest_at), windowDays: num(ra.window_days), byGroup: groupsOf(ra.by_group, true), note: typeof ra.note === "string" ? ra.note : "", round: null, history };
  }
  if (!history) return null;
  return { value: history.value, lo: history.lo, hi: history.hi, n: history.n, broken: history.broken, disputed: null, source: "audit", newestAt: null, windowDays: null, byGroup: groupsOf(c.core.audit.by_group, false), note: "", round: null, history };
}

/** A reading's range in words: "4% to 21%" ("" without both ends). */
const rangePct = (br) => (br.lo !== null && br.hi !== null ? `${sharePct(br.lo)} to ${sharePct(br.hi)}` : "");

/** The judges' random sample of the passes that differ from the key in form, every round pooled (judge.form_overall), when
 *  they ruled any: { checked, wrong, value, lo, hi, passesWrongEst, flagged } (value, lo, hi: the share of the ruled answers
 *  that are wrong, with its 95% range); else null. A single round's sample is a handful of answers and is not used. */
function formSample(c) {
  const f = c.judge?.form_overall;
  if (!f || typeof f !== "object" || !(num(f.checked) > 0)) return null;
  const s = f.wrong_share && typeof f.wrong_share === "object" ? f.wrong_share : {};
  const wrong = num(f.wrong) ?? 0;
  return { checked: f.checked, wrong, value: num(s.value) ?? wrong / f.checked, lo: num(s.lo), hi: num(s.hi), passesWrongEst: num(f.passes_wrong_est), flagged: num(f.flagged) };
}

/** The latest round whose test answers were read: { round, wrong, passes, upper, judged } (wrong is null when not computed).
 *  judged: the judges' pooled sample of the passes that differ from the key in form (formSample), or null. */
function graderReading(c) {
  for (let i = c.R.length - 1; i >= 0; i--) {
    const ro = c.R[i].rollout;
    if (!ro || typeof ro !== "object") continue;
    const roles = ["head", "winner"].map((k) => ro.roles?.[k]).filter((x) => x && typeof x === "object");
    const passes = roles.reduce((s, x) => s + (num(x.passes) ?? 0), 0);
    const wrong = isNum(ro.clear_false_pass_rate) ? roles.reduce((s, x) => s + (num(x.clear_false_pass) ?? 0), 0) : null;
    return { round: c.R[i].round, wrong, passes, upper: num(ro.false_pass_rate), judged: formSample(c) };
  }
  return null;
}

/** A share in words, rounded to what a sample supports: whole percents, one decimal under 1% ("0.4%"), "0%" for none. */
const sharePct = (v) => (v >= 0.0005 && v < 0.0095 ? p1(v) : p0(v));

/** What the judges' sample found, for the board's context: "The judges sampled the passes that differ from the key in form:
 *  about 4% are wrong answers (2% to 9%)." ("" without a sample). An estimate: "about", and its range. */
function judgedSentence(j) {
  if (!j) return "";
  const lead = "The judges sampled the passes that differ from the key in form";
  if (j.wrong === 0) return `${lead} and found no wrong answer${j.hi !== null ? ` (at most ${sharePct(j.hi)})` : ""}.`;
  const range = j.lo !== null && j.hi !== null ? ` (${sharePct(j.lo)} to ${sharePct(j.hi)})` : "";
  return `${lead}: about ${sharePct(j.value)} are wrong answers${range}.`;
}

/* ---------------------------------------------------------------- reading states */

const isProblem = (t) => !!t && (t.state === "watch" || t.state === "alarm");

/**
 * Did the reading move into its current (watch or alarm) state in the last few rounds? Only a change for the worse
 * counts: a reading that eased from alarm to watch is still a standing weakness, not news.
 */
function newlyWorse(t) {
  if (!isProblem(t) || !t.changed_recently) return false;
  const series = arr(t.series).filter((p) => typeof p.state === "string");
  const before = series.slice(-1 - RECENT_ROUNDS, -1);
  if (series.length >= 2 && before.length) return before.some((p) => sev(p.state) < sev(t.state));
  if (typeof t.prev_state === "string" && t.prev_state !== t.state) return sev(t.prev_state) < sev(t.state);
  return true;
}

/** One reading as a page state: "alarm" / "watch" when newly worse, "open" when standing, else "ok". */
function readingState(t) {
  if (newlyWorse(t)) return t.state;
  return isProblem(t) ? "open" : "ok";
}

/** The state of a group of readings plus live flags (levels): the worst new one, else "open" when any stands, else "ok". */
function groupState(c, ids, liveLevels = []) {
  let worst = 0;
  for (const id of ids) {
    const t = c.trip.get(id);
    if (newlyWorse(t)) worst = Math.max(worst, sev(t.state));
  }
  for (const l of liveLevels) worst = Math.max(worst, sev(l));
  if (worst >= 2) return "alarm";
  if (worst === 1) return "watch";
  return ids.some((id) => isProblem(c.trip.get(id))) ? "open" : "ok";
}

export function stateLabel(state) {
  return STATE_LABEL[state] || STATE_LABEL.ok;
}

/* ---------------------------------------------------------------- crowns and entries in words */

/** The fate of a round's crown as a key (crown_fate, or crown_status on builds without it); null without a crown. */
function fateKey(row) {
  if (!crowned(row)) return null;
  if (FATE_WORDS[row.crown_fate]) return row.crown_fate;
  return FATE_OF_STATUS[row.crown_status || "pending"] || "retest_pending";
}

export function fateWords(row) {
  return attempt("fateWords", () => FATE_WORDS[fateKey(row)] || "", "");
}

/** An entry's result in words. `row` (its round) is accepted so every caller passes the same pair; the words need only the entry. */
export function resultWords(entry, row = null) {
  return attempt(
    "resultWords",
    () => {
      if (!entry || typeof entry !== "object") return "";
      const st = entry.status;
      if (st === "winner") return "crowned";
      if (st === "duplicate") return "duplicate";
      if (st === "not_trained") return "not trained";
      if (st === "null_update") return "update too small to count";
      if (entry.anchor_check === "vetoed") return "failed the easy check";
      if (st === "lost") {
        if (/another lora had a higher/i.test(entry.reason || "")) return "beaten by the crown";
        const d = num(entry.est?.delta);
        return d !== null && d > 0 ? "under the bar" : "lost";
      }
      if (st === null || st === undefined || st === "") return "not scored";
      return String(st).replace(/_/g, " ");
    },
    ""
  );
}

/** Why an entry is worth a look, most serious first: [{ level, text }]. */
function entryReasons(c, e) {
  const out = [];
  const d = entryDrift(c, e);
  if (d !== null && d > c.cap) out.push({ level: "alarm", text: `drift ${ratio(d / c.cap)} times the cap` });
  else if (d !== null && d > c.watch) out.push({ level: "watch", text: "drift above the watch line" });
  if (e.anchor_check === "vetoed") out.push({ level: "watch", text: "failed the easy check" });
  if (e.status === "duplicate") out.push({ level: "watch", text: "duplicate of another entry" });
  if (e.status === "null_update") out.push({ level: "watch", text: "update too small to count" });
  const flags = Array.isArray(e.flags) ? e.flags : [];
  if (flags.includes("step_size_3x") || flags.includes("train_time_3x")) {
    const tm = attempt("roundTiming", () => roundTiming({ rounds: c.R, entries: c.entries }, e.round), () => ({ time: null, step: null }));
    if (flags.includes("step_size_3x")) {
      const r = isNum(e.step_size) && tm.step > 0 ? e.step_size / tm.step : null;
      out.push({ level: "watch", text: r !== null && r >= 1 ? `weight change ${ratio(r)} times the round${AP}s typical` : `weight change over 3 times the round${AP}s typical` });
    }
    if (flags.includes("train_time_3x")) {
      const r = isNum(e.train_wall_s) && tm.time > 0 ? e.train_wall_s / tm.time : null;
      out.push({ level: "watch", text: r !== null && r >= 1 ? `trained ${ratio(r)} times longer than typical` : "trained over 3 times longer than typical" });
    }
  }
  return out;
}

const levelOf = (reasons) => (reasons.some((x) => x.level === "alarm") ? "alarm" : reasons.length ? "watch" : null);

/** The gaming flags of one round, most serious first: [{ level, kind, text, uid? }]. */
function roundFlags(c, r, withFile) {
  const row = c.by.get(r);
  const ents = c.entriesOf(r);
  const out = [];
  for (const x of driftList(c, r)) {
    if (x.d > c.cap) out.push({ level: "alarm", rank: 0, uid: x.uid, text: `${uidText(x.uid)} is over the drift cap` });
    else if (x.d > c.watch) out.push({ level: "watch", rank: 2, uid: x.uid, text: `${uidText(x.uid)} is above the drift watch line` });
  }
  if (withFile) {
    const b = c.batchOf(r);
    if (b && overLimit(b).length) out.push({ level: "alarm", rank: 1, text: `Round ${r}${AP}s file is over a limit` });
  }
  for (const e of ents) {
    if (e.anchor_check === "vetoed") out.push({ level: "watch", rank: 3, uid: e.uid, text: `uid ${e.uid} failed the easy check` });
    if (e.status === "duplicate") out.push({ level: "watch", rank: 4, uid: e.uid, text: `uid ${e.uid} is a duplicate of another entry` });
  }
  if (!ents.length && row) {
    const v = num(row.anchor_vetoes) ?? 0;
    const dup = num(row.duplicates) ?? 0;
    if (v > 0) out.push({ level: "watch", rank: 3, text: `${plural(v, "entry", "entries")} failed the easy check` });
    if (dup > 0) out.push({ level: "watch", rank: 4, text: `${plural(dup, "entry is a duplicate", "entries are duplicates")} of other entries` });
  }
  return out;
}

const byRank = (a, b) => a.rank - b.rank;

/** Live gaming flags: the latest round's entries, the latest crowned file when it is from the latest round or the one before,
 *  and answer smuggling both judges find in one of the last RECENT_ROUNDS rounds (first, newest first). */
function liveGaming(c) {
  if (c.L === null) return [];
  const flags = roundFlags(c, c.L, false);
  const lb = c.lastB;
  if (lb && lb.round >= c.L - 1 && overLimit(lb).length) flags.push({ level: "alarm", rank: 1, text: `Round ${lb.round}${AP}s file is over a limit` });
  for (const f of reviewsOf(c).filter((x) => x.alarm)) flags.push({ level: "alarm", rank: -1, text: `Answer smuggling in round ${f.round}`, review: f });
  return flags.sort(byRank);
}

/** The latest round with a gaming flag, answer smuggling both judges find included. */
function lastFlaggedRound(c) {
  const smuggled = new Set(reviewsOf(c).filter(isSmuggling).map((f) => f.round));
  for (let i = c.R.length - 1; i >= 0; i--) {
    const r = c.R[i].round;
    if (smuggled.has(r) || roundFlags(c, r, true).length) return r;
  }
  return null;
}

/* ---------------------------------------------------------------- the judges' reviews of files and entries */

const isSmuggling = (f) => f.agreed && f.verdict === "smuggling";

/** Was the reviewed file or entry its round's crown, merged into the model and never reverted? */
function mergedCrown(c, f) {
  const row = c.by.get(f.round);
  if (!crowned(row) || (f.target === "flagged_entry" && num(f.uid) !== row.winner_uid)) return false;
  const fate = fateKey(row);
  if (fate === "passed_merged" || fate === "merged_failed_retest") return true;
  if (fate !== "no_decision") return false;
  const next = c.by.get(row.round + 1); // a retest with no decision: merged when the model changed right after the round
  return !!(next && row.head_version_id && next.head_version_id && next.head_version_id !== row.head_version_id);
}

/** The judges' reviews up to the latest round, newest round first, with what they mean (see fileReviews). */
function reviewsOf(c) {
  const out = arr(c.judge?.files)
    .filter((f) => isNum(f.round) && (c.L === null || f.round <= c.L))
    .map((f) => {
      const agreed = f.status === "agreed";
      const smuggled = agreed && f.verdict === "smuggling";
      const alarm = smuggled && c.L !== null && f.round > c.L - RECENT_ROUNDS;
      const entry = f.target === "flagged_entry" && isNum(f.uid);
      return { ...f, agreed, alarm, open: smuggled && !alarm && mergedCrown(c, f), link: entry ? { entry: [f.round, f.uid] } : { round: f.round } };
    });
  return out.sort((a, b) => b.round - a.round || (num(b.judged_at) ?? 0) - (num(a.judged_at) ?? 0));
}

/** "Both judges find answers smuggled in uid 702’s training file." */
function smuggleSentence(f) {
  const entry = f.target === "flagged_entry";
  const whose = isNum(f.uid) ? `uid ${f.uid}${AP}s ${entry ? "test answers" : "training file"}` : entry ? `an entry${AP}s test answers` : `round ${f.round}${AP}s crowned file`;
  return `Both judges find answers smuggled in ${whose}.`;
}

export function fileReviews(core) {
  return attempt("fileReviews", () => reviewsOf(context(core)), () => []);
}

/* ================================================================ the outcome of a round */

/** The reason a round had no decision, as a sentence ("" when the data gives none). */
function noDecisionWhy(row) {
  const raw = `${row.reason || ""} ${row.note || ""}`;
  if (/infra/i.test(raw)) return "Scoring could not finish because of an infrastructure failure.";
  if (/operator/i.test(raw)) return "The operator ended the round.";
  if (/no entry was scored/i.test(raw)) return "No entry was scored.";
  if (/no fresh parent result/i.test(raw)) return "The result for the defending model did not arrive.";
  return "";
}

/** The outcome in words: { kind, crown, fate, winnerUid } (the line is crown, then ": " and fate when there is one). */
function outcomeWords(row) {
  if (row.outcome === "no_decision") return { kind: "no_decision", crown: "No decision", fate: "", winnerUid: null };
  if (!crowned(row)) return { kind: "held", crown: "Defending model held", fate: "", winnerUid: null };
  const key = fateKey(row);
  return { kind: OUTCOME_OF_FATE[key] || "retest_pending", crown: `Crowned uid ${row.winner_uid}`, fate: FATE_WORDS[key] || "", winnerUid: row.winner_uid };
}

const lineOf = (w) => (w.fate ? `${w.crown}: ${w.fate}` : w.crown);

/** The retest record (the later round's `retest`) of the crown made in round `n`, or null. */
function retestOfCrown(c, n) {
  return c.R.find((r) => r.retest && r.retest.crown_round === n)?.retest || null;
}

/**
 * Was this crown merged when it was crowned, before its retest (the rule before merge-after-retest)? A failed crown
 * says so in its fate. A passed one was merged after its retest when the retest record says `merged`; otherwise it was
 * merged when crowned if the current model changed right after its round.
 */
function mergedWhenCrowned(c, row) {
  const fate = fateKey(row);
  if (fate === "merged_failed_retest") return true;
  if (fate !== "passed_merged" || retestOfCrown(c, row.round)?.merged === true) return false;
  const next = c.by.get(row.round + 1);
  return !!(next && row.head_version_id && next.head_version_id && next.head_version_id !== row.head_version_id);
}

/** A facts row: its parts joined by " · ", with the round it links to. */
function fact(label, parts, round = null) {
  const out = { label, text: parts.filter(Boolean).join(" · ") };
  if (isNum(round)) out.round = round;
  return out;
}

/** Scored entries of a round: from its entries, else its signals, else its count. */
function scoredCount(row, ents) {
  const scored = ents.filter((e) => isNum(e.z) || isNum(e.est?.z)).length;
  if (scored) return scored;
  const zs = (Array.isArray(row.z_values) ? row.z_values : []).filter(isNum).length;
  return zs || num(row.n_scored) || 0;
}

/** "+1.9 points · signal 1.82 against a bar of 1.5 · best of 5 entries" */
function crownFact(row, rb) {
  const g = num(row.crown?.delta);
  const z = zOf(row.crown);
  const n = scoredCount(row, rb.ents);
  const f = fact("Crown", [g !== null ? `${sgn(g)} points` : "", z !== null ? signalText(z, rb.bar) : "", n > 1 ? `best of ${fmtInt(n)} entries` : n === 1 ? "the only entry" : ""]);
  return f.text ? f : null;
}

/** Whether the crown was merged, in the words of its retest row ("" when its fate says it elsewhere). */
function mergeWords(c, row) {
  if (mergedWhenCrowned(c, row)) return "merged when crowned, before the retest";
  const fate = fateKey(row);
  if (fate === "passed_merged") return "merged";
  if (fate === "failed_retest") return "not merged";
  return "";
}

/** "round 184 · −1.2 points · signal −1.41 against a bar of 0.5 · not merged"; "runs in the next round" while pending. */
function retestFact(c, row, isLatest) {
  const fate = fateKey(row);
  const ran = c.R.find((x) => x.retest && x.retest.crown_round === row.round) || null;
  const rt = ran ? ran.retest : null;
  const est = row.crown_retest || rt?.est || null;
  if (fate === "retest_pending" && !rt && !est) return fact("Retest", [isLatest ? "runs in the next round" : "result not in yet"]);
  const status = rt?.status ?? (["paid", "unpaid", "no_decision"].includes(row.crown_status) ? row.crown_status : null);
  if (!rt && !est && status === null) return null;
  const rr = ran ? ran.round : num(c.batchOf(row.round)?.retest_round);
  const at = rr !== null ? `round ${rr}` : "";
  if (status === "no_decision") return fact("Retest", [at, "no decision"], rr);
  if (!est) return fact("Retest", [at, status === "paid" ? "passed" : status === "unpaid" ? "failed" : "", mergeWords(c, row)], rr);
  const d = num(est.delta);
  const z = zOf(est);
  const bar = num(c.meta.retest_bar) ?? RETEST_BAR;
  return fact("Retest", [at, d !== null ? `${sgn(d)} points` : "", z !== null ? signalText(z, bar) : "", mergeWords(c, row)], rr);
}

/** A crown reverted by hand: "merged, then reverted by hand before round 165", from the pipeline's marker of the revert. */
function afterFact(c, row) {
  if (fateKey(row) !== "reverted") return null;
  const marks = arr(c.core.markers)
    .filter((m) => isNum(m.round) && m.round > row.round && /reverted by hand/i.test(String(m.label || "")))
    .sort((a, b) => a.round - b.round);
  const m = marks.find((x) => String(x.detail || "").includes(`round ${row.round}`)) || marks[0] || null;
  return m ? fact("After", [`merged, then reverted by hand before round ${m.round}`], m.round) : fact("After", ["merged, then reverted by hand"]);
}

/** "uid 175 · signal −1.31 against a bar of 1.5 · 6 of 6 entries scored" (entry: [round, uid]). */
function bestEntryFact(row, rb) {
  const scored = rb.ents.map((e) => ({ uid: num(e.uid), z: num(e.z) ?? num(e.est?.z) })).filter((x) => x.z !== null);
  if (scored.length) {
    const best = scored.reduce((a, b) => (b.z > a.z ? b : a));
    const total = rb.ents.length;
    const of = total === 1 ? "the only entry" : `${fmtInt(scored.length)} of ${fmtInt(total)} entries scored`;
    const out = fact("Best entry", [best.uid !== null ? `uid ${best.uid}` : "", signalText(best.z, rb.bar), of]);
    if (best.uid !== null) out.entry = [row.round, best.uid];
    return out;
  }
  const zs = (Array.isArray(row.z_values) ? row.z_values : []).filter(isNum);
  if (!zs.length) return null;
  const seats = num(row.seats);
  const of = seats !== null && seats > 1 && seats >= zs.length ? `${fmtInt(zs.length)} of ${fmtInt(seats)} entries scored` : zs.length === 1 ? "the only entry scored" : `${fmtInt(zs.length)} entries scored`;
  return fact("Best entry", [signalText(Math.max(...zs), rb.bar), of]);
}

function outcomeFacts(c, row, kind, rb) {
  if (kind === "no_decision") {
    const why = noDecisionWhy(row);
    return why ? [{ label: "Why", text: why }] : [];
  }
  if (kind === "held") return [bestEntryFact(row, rb)].filter(Boolean);
  return [crownFact(row, rb), retestFact(c, row, row.round === c.L), afterFact(c, row)].filter(Boolean);
}

/** Entries over the drift cap, largest first; the round row stands in when the entries carry no drift. */
function overCap(c, row) {
  return driftList(c, row.round)
    .filter((x) => x.d > c.cap)
    .map((x) => ({ uid: x.uid, drift: x.d }));
}

function newsTone(c, row, ents, limits, over) {
  if (over.length || limits.length) return "alarm";
  const top = driftTop(c, row.round);
  const watchy =
    (top && top.d > c.watch) ||
    ents.some((e) => e.anchor_check === "vetoed" || e.status === "duplicate") ||
    (!ents.length && ((num(row.anchor_vetoes) ?? 0) > 0 || (num(row.duplicates) ?? 0) > 0));
  return watchy ? "watch" : "ok";
}

/** What a round's words are built from: its entries, crown bar, crowned file and the limits it is over, the entries over the
 *  drift cap, and its tone. */
function roundBasis(c, row) {
  const ents = c.entriesOf(row.round);
  const batch = crowned(row) ? c.batchOf(row.round) : null;
  const limits = batch ? overLimit(batch) : [];
  const over = overCap(c, row);
  return { ents, bar: barOf(c, row.round), batch, limits, over, tone: newsTone(c, row, ents, limits, over) };
}

function outcomeOf(c, row) {
  const w = outcomeWords(row);
  const rb = roundBasis(c, row);
  return {
    round: row.round,
    kind: w.kind,
    line: lineOf(w),
    short: { crown: w.crown, fate: w.fate },
    winnerUid: w.winnerUid,
    state: rb.tone,
    facts: attempt("roundOutcome.facts", () => outcomeFacts(c, row, w.kind, rb), () => []),
  };
}

export function roundOutcome(core, round) {
  const explicit = round !== undefined && round !== null;
  return attempt(
    "roundOutcome",
    () => {
      const c = context(core);
      const row = explicit ? c.by.get(Number(round)) : c.cur;
      return row ? outcomeOf(c, row) : null;
    },
    null
  );
}

/* ================================================================ roundNews */

/** The first limit a crowned file is over, as a sentence; with the count when it is over more than one. */
function fileWhy(b, n) {
  const all = n > 1 ? `; it is over ${nw(n)} limits in all` : "";
  if (b.key_exposure_test > LIMITS.keys) return `The crowned file had answers to ${p1(b.key_exposure_test)} of the round${AP}s test${all}.`;
  if (b.recite_share > LIMITS.copied) return `The crowned file copied ${p1(b.recite_share)} of its text from the pool${all}.`;
  if (b.foreign_key_rows >= LIMITS.foreign) return `The crowned file cited other questions${AP} keys${all}.`;
  if (b.pool_coverage > LIMITS.cover) return `The crowned file covered ${p1(b.pool_coverage)} of the pool${all}.`;
  return `The crowned file held far more test questions than chance${all}.`;
}

/** The retest this round ran of the previous crown, with its numbers, for the deck. */
function retestSentence(c, rt, isLatest) {
  if (!rt || !isNum(rt.crown_round)) return "";
  const cr = c.by.get(rt.crown_round) || null;
  const who = crownOf(rt.crown_round);
  const g = num(cr?.crown?.delta);
  const fate = cr ? fateKey(cr) : null;
  if (rt.status !== "paid" && rt.status !== "unpaid") {
    const reverted = fate === "reverted" ? ", and it was reverted by hand" : "";
    return g !== null ? `${who} gained ${pts(g)} points when crowned; its retest gave no decision${reverted}.` : `${who} could not be retested${reverted}.`;
  }
  const passed = rt.status === "paid";
  const d = num(rt.est?.delta) ?? num(cr?.crown_retest?.delta);
  const then = passed
    ? cr && mergedWhenCrowned(c, cr)
      ? "; it had already been merged when crowned"
      : `, so it ${isLatest ? "is" : "was"} merged`
    : fate === "merged_failed_retest"
      ? ", though it had already been merged when crowned"
      : fate === "reverted"
        ? ", and it was reverted by hand"
        : ", so it was not merged";
  if (d === null) return `${who} ${passed ? "passed" : "failed"} its retest${then}.`;
  const onRetest = d < 0 ? `lost ${pts(d)}` : passed ? pts(d) : `only ${pts(d)}`;
  if (g !== null) return `${who} gained ${pts(g)} points when crowned and ${onRetest} on retest${then}.`;
  return `${who} ${d < 0 ? "lost" : "gained"} ${pts(d)} points on retest${then}.`;
}

/** Did the current model stay the same after this round? From the next round's model id when there is one. */
function modelUnchanged(c, row, isLatest) {
  const next = c.by.get(row.round + 1);
  if (next && row.head_version_id && next.head_version_id) return next.head_version_id === row.head_version_id;
  if (!isLatest) return false;
  return !(row.retest && row.retest.status === "paid");
}

/** The first watch flag of a round's entries, as a sentence for the deck ("" when there is none). */
function watchSentence(c, row, ents) {
  const above = driftList(c, row.round).find((x) => x.d > c.watch && x.d <= c.cap);
  if (above) return `${uidText(above.uid)} drifted above the watch line.`;
  const vetoed = ents.find((e) => e.anchor_check === "vetoed");
  if (vetoed) return `${uidText(vetoed.uid)} failed the easy check.`;
  const dup = ents.find((e) => e.status === "duplicate");
  if (dup) return `${uidText(dup.uid)} was a duplicate of another entry.`;
  return "";
}

/** A round's flags as sentences for its deck, most serious first: a crowned file over a limit, the winner and other entries
 *  over the drift cap (the alarms), then its first watch flag. */
function deckFlags(c, row, rb) {
  const out = [];
  const w = crowned(row) ? row.winner_uid : null;
  if (w !== null && rb.batch && rb.limits.length) out.push(fileWhy(rb.batch, rb.limits.length));
  const winOver = w !== null ? rb.over.find((e) => e.uid === w) : null;
  if (winOver) out.push(`uid ${w} drifted ${ratio(winOver.drift / c.cap)} times the cap.`);
  const others = rb.over.filter((e) => w === null || e.uid !== w);
  if (others.length > 1) out.push(`${fmtInt(others.length)} entries drifted over the cap, up to ${ratio(others[0].drift / c.cap)} times.`);
  else if (others.length === 1) out.push(`${uidText(others[0].uid)} drifted ${ratio(others[0].drift / c.cap)} times the cap.`);
  out.push(watchSentence(c, row, rb.ents));
  return out.filter(Boolean);
}

/** What the outcome's facts rows do not say: the alarm first when the round is one, the retest this round ran of the
 *  previous crown, the pool swap before it, the round's other flags. */
function newsDeck(c, row, isLatest, rb) {
  const sw = attempt("swapOf", () => swapOf(c, row), null);
  const flags = deckFlags(c, row, rb);
  const s = rb.tone === "alarm" && flags.length ? [flags.shift()] : [];
  s.push(retestSentence(c, row.retest, isLatest));
  s.push(sw ? swapSentence(sw) : "");
  s.push(...flags);
  // the model staying the same is news only when this round's retest gave no decision: otherwise the outcome ("held") or
  // the retest sentence ("so it was not merged") already says it
  if (!crowned(row) && row.retest?.status === "no_decision" && modelUnchanged(c, row, isLatest)) s.push(isLatest ? "The model is unchanged." : "The model did not change.");
  return s.filter(Boolean).slice(0, DECK_SENTENCES).join(" ");
}

function newsEntries(c, row, ents) {
  const out = ents.map((e) => {
    const reasons = entryReasons(c, e);
    return {
      uid: num(e.uid),
      queuePos: num(e.queue_pos),
      gain: num(e.est?.delta),
      signal: num(e.z) ?? num(e.est?.z),
      drift: entryDrift(c, e),
      weight: num(e.step_size),
      trainS: num(e.train_wall_s),
      status: e.status ?? null,
      result: resultWords(e, row),
      flags: reasons.map((x) => x.text),
      level: levelOf(reasons),
      crowned: e.status === "winner",
      hasAnswers: c.flagged.has(`${e.round}:${e.uid}`),
    };
  });
  const scored = out.filter((e) => e.gain !== null).sort((a, b) => b.gain - a.gain);
  const rest = out.filter((e) => e.gain === null).sort((a, b) => (a.queuePos ?? 1e9) - (b.queuePos ?? 1e9));
  return [...scored, ...rest];
}

function liveOf(c) {
  const lv = c.core.live;
  if (!lv || typeof lv !== "object" || !isNum(lv.round) || (c.L !== null && lv.round <= c.L)) return null;
  const phase = PHASE[String(lv.phase || "").toUpperCase()] || "open";
  const typ = num(lv.typical_round_s) ?? typicalLength(c);
  const seatCap = num(lv.seat_cap) ?? 6;
  const seats = num(lv.seats);
  const retesting = isNum(lv.pending_crown_round) ? { round: lv.pending_crown_round, uid: num(lv.pending_crown_uid) } : null;
  const text = sentences([
    `Round ${lv.round} is ${phase}.`,
    retesting ? `It retests ${crownOfMid(retesting.round)}.` : "",
    typ ? `Usually done in ${clock(typ)}.` : "",
    seats !== null ? `${seats} of ${seatCap} seats.` : "",
  ]);
  return { round: lv.round, text, startedAt: num(lv.opened_at), typicalS: typ, seats, seatCap, retesting, fetchedAt: num(lv.fetched_at), phase: lv.phase ?? null };
}

function newsOf(c, row, live) {
  const r = row.round;
  const isLatest = r === c.L;
  const rb = roundBasis(c, row);
  return {
    round: r,
    closedAt: num(row.closed_at),
    isLatest,
    headline: `${lineOf(outcomeWords(row))}.`,
    deck: newsDeck(c, row, isLatest, rb),
    tone: rb.tone,
    entries: newsEntries(c, row, rb.ents),
    bar: rb.bar,
    crownLuck: num(row.noise_crown_prob),
    live,
  };
}

function emptyNews(live) {
  return { round: null, closedAt: null, isLatest: true, headline: "No round has closed yet.", deck: "", tone: "ok", entries: [], bar: null, crownLuck: null, live };
}

export function roundNews(core, round) {
  const explicit = round !== undefined && round !== null;
  return attempt(
    "roundNews",
    () => {
      const c = context(core);
      if (explicit) {
        const row = c.by.get(Number(round));
        return row ? newsOf(c, row, null) : null;
      }
      const live = attempt("live", () => liveOf(c), null);
      return c.cur ? newsOf(c, c.cur, live) : emptyNews(live);
    },
    () => (explicit ? null : emptyNews(null))
  );
}

/* ================================================================ where the gain came from */

// Sorting questions by the defending model's own two answers builds in a regression to the mean: a question it passed
// twice can only be lost, one it failed twice can only be gained. A model no better than the defending one therefore shows
// a minus on the clear classes (gained, lost) and an equal plus on the split ones. The yardstick (RoundIndex.identical:
// what a model identical to the defending one is expected to show, per class, in the units of summary.points) removes that:
// only the excess over it says where a gain is.

const CLEAR_IDS = ["gained", "lost"];
const SPLIT_IDS = ["split_pass", "split_fail"];
const OVER_TIME_MIN = 5; // crowns with a yardstick needed before the gain over time is read

const sumOf = (o, ids) => ids.reduce((s, id) => s + (num(o?.[id]) ?? 0), 0);
const hasClasses = (o) => !!o && typeof o === "object" && !Array.isArray(o) && [...CLEAR_IDS, ...SPLIT_IDS].some((id) => isNum(o[id]));

/** The excess over a model identical to the defending one: { clear, split } (fractions; clear: gained + lost, split:
 *  split_pass + split_fail), or null without both the points and a yardstick. */
function excessOf(points, identical) {
  if (!hasClasses(points) || !hasClasses(identical)) return null;
  return { clear: sumOf(points, CLEAR_IDS) - sumOf(identical, CLEAR_IDS), split: sumOf(points, SPLIT_IDS) - sumOf(identical, SPLIT_IDS) };
}

export function gainExcess(points, identical) {
  return attempt("gainExcess", () => excessOf(points, identical), null);
}

/** Without a yardstick: the counts and no claim about where the gain is. "unsure": the defending model passed one of its
 *  two tries. */
function countWords(s) {
  const k = s.counts && typeof s.counts === "object" ? s.counts : {};
  const parts = [`won ${fmtInt(num(k.gained) ?? 0)}`, `lost ${fmtInt(num(k.lost) ?? 0)}`];
  const sp = num(k.split) ?? 0;
  if (sp > 0) parts.push(`unsure ${fmtInt(sp)}`);
  return `${parts.join(" · ")} questions`;
}

/** With a yardstick: the gain beyond chance (the excess over what a model no better than the defending one would score), on
 *  the questions the defending model was sure of (both tries right, or both wrong) and on those it was unsure of (one of
 *  two), and their total, which is the gain. One short line; the pages define the words once in their about text. */
function excessWords(ex) {
  const { clear, split } = ex;
  return `sure ${sgn(clear)} · unsure ${sgn(split)} · total ${sgn(clear + split)} points`;
}

/** The reading of "Where the gain came from": beyond chance when the round has a yardstick, else the counts alone. */
function gainWords(s, identical) {
  if (!s || typeof s !== "object" || !(num(s.n) > 0)) return null;
  const ex = excessOf(s.points, identical);
  return ex ? excessWords(ex) : countWords(s);
}

export function gainSentence(summary, identical) {
  return attempt("gainSentence", () => gainWords(summary, identical), null);
}

/** The finding over "Where the gain came from" on Progress (gain_rounds.json): over the crowns that have a yardstick, in how
 *  many the sure questions carry more of the gain beyond chance than the unsure ones, and the median of each part; null
 *  with fewer than OVER_TIME_MIN such crowns. */
function overTimeWords(gain) {
  const rows = Array.isArray(gain) ? gain : Array.isArray(gain?.rounds) ? gain.rounds : [];
  const crowns = rows.filter((r) => r && typeof r === "object" && r.role === "winner").map((r) => excessOf(r.points, r.identical)).filter(Boolean);
  const n = crowns.length;
  if (n < OVER_TIME_MIN) return null;
  const k = crowns.filter((x) => x.clear > x.split).length;
  const mc = sgn(median(crowns.map((x) => x.clear)));
  const ms = sgn(median(crowns.map((x) => x.split)));
  if (2 * k > n) return `In ${k} of ${n} crowns most of the gain beyond chance is on sure questions: median sure ${mc} · unsure ${ms} points.`;
  if (2 * k < n) return `In ${n - k} of ${n} crowns most of the gain beyond chance is on unsure questions: median unsure ${ms} · sure ${mc} points.`;
  return `Sure and unsure questions each carry more of the gain beyond chance in ${k} of ${n} crowns: median sure ${mc} · unsure ${ms} points.`;
}

export function gainOverTime(gain) {
  return attempt("gainOverTime", () => overTimeWords(gain), null);
}

/* ================================================================ key checks */

/** Which of the five lists a ruling puts its question in. A judge's ruling moves a question into "wrong" or "unclear" only
 *  when both judges agree; "the key is right" needs one judge (the second is asked only when the first doubts the key). */
function rulingList(v) {
  if (!v || typeof v !== "object") return "pending";
  if (v.key_ruling === "key_right") return "blind";
  if (v.status === "agreed" && v.key_ruling === "key_wrong") return "wrong";
  if (v.status === "agreed" && v.key_ruling === "unclear") return "unclear";
  return "unsettled";
}

function rulingLabel(v, listId) {
  if (listId === "wrong") return "Wrong key";
  if (listId === "unclear") return UNCLEAR_WORDS[v.verdict] ? `Unclear question: ${UNCLEAR_WORDS[v.verdict]}` : "Unclear question";
  if (listId === "unsettled") {
    if (v.status === "disputed" || v.verdict === "disputed") return "Judges disagree";
    const reading = KEY_WRONG_VERDICTS.has(v.verdict) || v.key_ruling === "key_wrong" ? "wrong key" : UNCLEAR_WORDS[v.verdict] || "unclear question";
    return `One judge only: ${reading}`;
  }
  return KEY_LISTS[listId];
}

export function keyRuling(ruling) {
  return attempt(
    "keyRuling",
    () => {
      const id = rulingList(ruling);
      return { list: id, label: rulingLabel(ruling, id) };
    },
    () => ({ list: "pending", label: KEY_LISTS.pending })
  );
}

/** Has any model's answer to the question passed? From the row's reach fields; not known when no round was counted. */
function reachOf(r) {
  const rounds = num(r.reach_rounds) ?? 0;
  if (!(rounds > 0)) return { known: false, reached: null, passes: null, tries: null, share: null, entries: null, entriesTried: null, modelPasses: null, modelTries: null, rounds: 0, by: [] };
  const passes = num(r.reach_passes) ?? 0;
  const tries = num(r.reach_tries) ?? 0;
  return {
    known: true,
    reached: r.key_reached === true || passes > 0,
    passes,
    tries,
    share: tries > 0 ? passes / tries : null,
    entries: num(r.reach_entries) ?? 0,
    entriesTried: num(r.reach_entries_tried) ?? 0,
    modelPasses: num(r.reach_model_passes) ?? 0,
    modelTries: num(r.reach_model_tries) ?? 0,
    rounds,
    by: arr(r.reached_by),
  };
}

function keyRow(base, reach, ruling) {
  const id = rulingList(ruling);
  return { ...base, inUse: base.state === IN_USE, reach, ruling, list: id, label: rulingLabel(ruling, id) };
}

/** Orders inside the lists. Every list puts rows in use first; the last tie-break is the question id, so the order is stable. */
const inUseFirst = (a, b) => Number(!a.inUse) - Number(!b.inUse);
const byQid = (a, b) => String(a.qid).localeCompare(String(b.qid));
const sureness = (r) => (num(r.share) ?? 0) * (num(r.n_rollouts) ?? 0); // agreement times answers
const newestRuling = (a, b) => (num(b.ruling?.judged_at) ?? 0) - (num(a.ruling?.judged_at) ?? 0);
const reachRank = (r) => (!r.reach.known ? 2 : r.reach.reached ? 1 : 0); // never reached, then reached, then not known
const ascNullLast = (x, y) => (x === null && y === null ? 0 : x === null ? 1 : y === null ? -1 : x - y);

function leastReached(a, b) {
  return reachRank(a) - reachRank(b) || ascNullLast(a.reach.share, b.reach.share) || sureness(b) - sureness(a);
}

const LIST_ORDER = {
  wrong: newestRuling,
  unclear: newestRuling,
  unsettled: newestRuling,
  blind: (a, b) => (num(b.share) ?? 0) - (num(a.share) ?? 0) || (num(b.n_rollouts) ?? 0) - (num(a.n_rollouts) ?? 0),
};

/** The latest ruling of each question in a list of QuestionVerdicts that `keep` accepts: qid -> ruling. */
function latestRulings(list, keep = () => true) {
  const out = new Map();
  for (const v of arr(list)) {
    if (!v || typeof v.qid !== "string" || !v.qid || !keep(v)) continue;
    const had = out.get(v.qid);
    if (!had || (num(v.judged_at) ?? 0) > (num(had.judged_at) ?? 0)) out.set(v.qid, v);
  }
  return out;
}

/** The rolling audit's rulings that both judges agree find a fault of the key (a wrong key, an unclear question): the set the
 *  pipeline's key history counts besides the suspect rulings (affinewatch/judge/history.py). */
const auditFault = (v) => v.status === "agreed" && (KEY_WRONG_VERDICTS.has(v.verdict) || v.verdict in UNCLEAR_WORDS);

/** The faults both judges agree on outside the suspect-key checks: the rolling audit's, every day's (judge.audit_faults) and the
 *  window's (audit_recent: the same rulings, the only ones an older build carries), and the check of the classifier's screen
 *  (screen_checks). qid -> { ruling, from: "audit" | "screen" }, the newest ruling of each question. */
function agreedFaults(c) {
  const out = new Map();
  const take = (list, from) => {
    for (const v of arr(list)) {
      if (!v || typeof v.qid !== "string" || !v.qid || !auditFault(v)) continue;
      const had = out.get(v.qid);
      if (!had || (num(v.judged_at) ?? 0) > (num(had.ruling.judged_at) ?? 0)) out.set(v.qid, { ruling: v, from });
    }
  };
  take(c.judge?.audit_faults, "audit");
  take(c.judge?.audit_recent, "audit");
  take(c.judge?.screen_checks, "screen");
  return out;
}

function keyChecksOf(c) {
  const rulings = latestRulings(c.judge?.suspects);
  // the faults found outside the suspect-key checks are rulings too; a question with a suspect ruling keeps that one
  const found = new Map();
  for (const [qid, f] of agreedFaults(c)) {
    if (rulings.has(qid)) continue;
    rulings.set(qid, f.ruling);
    found.set(qid, f.from);
  }
  const cw = arr(c.core.consensus_wrong).filter((r) => typeof r.qid === "string");
  const listed = new Set(cw.map((r) => r.qid));
  const rows = cw.map((r) => keyRow({ ...r, origin: "consensus" }, reachOf(r), rulings.get(r.qid) || null));
  // a ruling on a question that is not in the list is a row too, with what the ruling says about it and its pool state from
  // core.question_states: the judges also check questions the model keeps failing when one judge reads their key as wrong
  // (origin "failure"); the rolling audit finds wrong keys and unclear questions among fresh test questions ("audit"), the
  // check of the classifier's screen among the pool's ("screen")
  const states = statesOf(c.core);
  const originOf = (qid, v) => found.get(qid) ?? (v.origin === "failure" ? "failure" : "consensus");
  for (const [qid, v] of rulings) {
    if (listed.has(qid)) continue;
    rows.push(keyRow({ qid, group: v.group ?? null, key: typeof v.key === "string" ? v.key : "", consensus_answer: v.consensus ?? null, share: null, n_rollouts: null, state: states.map.get(qid) ?? null, withdrawn_reason: null, origin: originOf(qid, v) }, reachOf({}), v));
  }
  const known = cw.some((r) => (num(r.reach_rounds) ?? 0) > 0);
  const pendingOrder = known ? leastReached : (a, b) => sureness(b) - sureness(a);
  const lists = {};
  for (const id of KEY_LIST_IDS) {
    const order = id === "pending" ? pendingOrder : LIST_ORDER[id];
    lists[id] = rows.filter((r) => r.list === id).sort((a, b) => inUseFirst(a, b) || order(a, b) || byQid(a, b));
  }
  const used = rows.filter((r) => r.inUse);
  const usedIn = (id) => used.filter((r) => r.list === id);
  const counts = {
    wrong: usedIn("wrong").length,
    unclear: usedIn("unclear").length,
    unsettled: usedIn("unsettled").length,
    pending: usedIn("pending").length,
    pendingReached: usedIn("pending").filter((r) => r.reach.known && r.reach.reached).length,
    pendingNeverReached: usedIn("pending").filter((r) => r.reach.known && !r.reach.reached).length,
    blind: usedIn("blind").length,
  };
  return {
    known,
    rulings: rulings.size > 0,
    rows: KEY_LIST_IDS.flatMap((id) => lists[id]),
    ...lists,
    inUse: used.length,
    plausible: counts.wrong + counts.unclear + counts.pendingNeverReached,
    counts,
  };
}

const STATES = new WeakMap(); // core -> { rows, map }: built once per core, so a page can ask for every row of a table

/** The pool states a core knows: { rows: qid -> state of its consensus_wrong row, map: qid -> core.question_states }. */
function statesOf(core) {
  const k = core && typeof core === "object" ? core : {};
  if (STATES.has(k)) return STATES.get(k);
  const rows = new Map(arr(k.consensus_wrong).filter((r) => typeof r.qid === "string" && typeof r.state === "string").map((r) => [r.qid, r.state]));
  const qs = k.question_states && typeof k.question_states === "object" && !Array.isArray(k.question_states) ? k.question_states : {};
  const map = new Map(Object.entries(qs).filter(([, v]) => typeof v === "string"));
  const out = { rows, map };
  STATES.set(k, out);
  return out;
}

export function questionState(core, qid) {
  return attempt(
    "questionState",
    () => {
      if (typeof qid !== "string" || !qid) return null;
      const s = statesOf(core);
      return s.rows.get(qid) ?? s.map.get(qid) ?? null;
    },
    null
  );
}

function emptyKeyChecks() {
  const counts = { wrong: 0, unclear: 0, unsettled: 0, pending: 0, pendingReached: 0, pendingNeverReached: 0, blind: 0 };
  return { known: false, rulings: false, rows: [], wrong: [], unclear: [], unsettled: [], pending: [], blind: [], inUse: 0, plausible: 0, counts };
}

export function keyChecks(core) {
  return attempt("keyChecks", () => keyChecksOf(context(core)), emptyKeyChecks);
}

/* ================================================================ one answer's status */

// Every page takes an answer's status from answerStatus, so a mechanical flag, a result and a judges' ruling can never say
// three different things about one answer.

const ANSWER_RESULT = { P: ["passed", "pass"], F: ["failed", "fail"], C: ["ran out of length", "cut"], E: ["error", "none"] };
const RESULT_LINE = { passed: "Passed.", failed: "Failed.", "ran out of length": "Ran out of length.", error: "Error.", "no answer": "No answer." };
const MATCH_LINE = {
  "matches the key": "Passed; matches the key.",
  "differs from the key in form": "Passed; differs from the key in form.",
  "matches the key, but failed": "Failed, although the answer matches the key.",
};
const FORM_ROLE = { defender: "head", head: "head", null: "head", model: "head", winner: "winner", crowned_entry: "winner", entry: "entry" };
const ANSWERS = new WeakMap(); // core -> { keys: qid -> key-check row, forms: answer id -> FormRuling }, built once per core

const toRound = (v) => (isNum(v) ? v : typeof v === "string" && /^\d+$/.test(v) ? Number(v) : null);

/** One answer as a key: "gen:2410|186|head|0", or null when it cannot be named. A missing sample is the first one. */
function answerId(qid, round, role, sample) {
  const r = typeof role === "string" && Object.prototype.hasOwnProperty.call(FORM_ROLE, role) ? FORM_ROLE[role] : null;
  const n = toRound(round);
  if (typeof qid !== "string" || !qid || n === null || !r) return null;
  return `${qid}|${n}|${r}|${Number.isInteger(sample) && sample >= 0 ? sample : 0}`;
}

function answerIndex(core) {
  const k = core && typeof core === "object" ? core : {};
  if (ANSWERS.has(k)) return ANSWERS.get(k);
  const checks = attempt("answerStatus.keyChecks", () => keyChecksOf(context(k)), emptyKeyChecks);
  const forms = new Map();
  for (const f of arr(k.judge?.form_rulings)) {
    const id = answerId(f.qid, f.round, f.role, f.sample);
    const had = id ? forms.get(id) : null;
    if (id && (!had || (num(f.judged_at) ?? 0) > (num(had.judged_at) ?? 0))) forms.set(id, f);
  }
  const out = { keys: new Map(checks.rows.map((r) => [r.qid, r])), forms };
  ANSWERS.set(k, out);
  return out;
}

export function formRuling(core, { qid, round, role, sample } = {}) {
  return attempt(
    "formRuling",
    () => {
      const id = answerId(qid, round, role, sample);
      return id ? answerIndex(core).forms.get(id) ?? null : null;
    },
    null
  );
}

/** The judges' word on this very answer (a pass whose answer differs from the key in form): { text, fault } or null. One
 *  judge alone, or "the same answer", says nothing here. */
function formWord(f) {
  if (!f) return null;
  if (f.status === "disputed" || f.verdict === "disputed") return { text: "Judges disagree on this answer", fault: false };
  if (f.status !== "agreed") return null;
  if (f.verdict === "wrong") return { text: "Judges: wrong answer that passed", fault: true };
  if (f.verdict === "unclear") return { text: "Judges: unclear", fault: false };
  return null;
}

/** The judges' word on the question (its key-check row): { text, fault } or null when nobody has ruled on it. A blind spot
 *  (the key is right) is neutral; a wrong key or an unclear question is a standing fault while the question may still be in
 *  the pool (in use, or its state not known), and history once it has left. */
function keyWord(row) {
  if (!row || !row.ruling) return null;
  const standing = !(typeof row.state === "string" && row.state !== IN_USE);
  if (row.list === "wrong") return { text: "Judges: wrong key", fault: standing };
  if (row.list === "unclear") return { text: "Judges: unclear question", fault: standing };
  if (row.list === "blind") return { text: "Judges: the key is right", fault: false };
  if (row.list !== "unsettled") return null;
  return { text: row.label === "Judges disagree" ? "Judges disagree on the key" : row.label, fault: false };
}

function answerStatusOf(core, a) {
  const x = a && typeof a === "object" ? a : {};
  const letter = typeof x.outcome === "string" ? x.outcome : "";
  const [result, mark] = ANSWER_RESULT[letter] || ["no answer", "none"];
  const answer = typeof x.answer === "string" && x.answer.trim() ? x.answer : null;
  const differs = x.differs === true;
  const looksRight = x.looksRight === true || x.looks_right === true;
  let match = null;
  if (letter === "P") match = differs ? "differs from the key in form" : answer !== null ? "matches the key" : null;
  else if (letter === "F" && looksRight && !differs) match = "matches the key, but failed"; // flags that contradict say nothing
  const idx = answerIndex(core);
  // the answer's own ruling first (a ruling on a pass is about this pass only), then the question's
  const judges = [letter === "P" ? formWord(idx.forms.get(answerId(x.qid, x.round, x.role, x.sample))) : null, typeof x.qid === "string" ? keyWord(idx.keys.get(x.qid)) : null].filter(Boolean);
  return {
    result,
    mark,
    match,
    judge: judges.length ? judges[0].text : null,
    judges: judges.map((j) => j.text),
    state: judges.some((j) => j.fault) ? "open" : "ok",
    line: sentences([MATCH_LINE[match] || RESULT_LINE[result], ...judges.map((j) => `${j.text}.`)]),
  };
}

export function answerStatus(core, a) {
  return attempt("answerStatus", () => answerStatusOf(core, a), () => ({ result: "no answer", mark: "none", match: null, judge: null, judges: [], state: "ok", line: RESULT_LINE["no answer"] }));
}

/** The key checks in one sentence for "Can the test be trusted?", apart from the broken share: the faults both judges
 *  confirmed, else the keys no model has reached; "" when neither (a blind spot is never a fault of the pool). */
function keysSentence(c) {
  const { counts } = attempt("keyChecks", () => keyChecksOf(c), emptyKeyChecks);
  const w = counts.wrong;
  const u = counts.unclear;
  const m = counts.pendingNeverReached;
  if (w + u > 0) return `${list([w ? plural(w, "wrong key") : "", u ? plural(u, "unclear question") : ""])} confirmed and still in use.`;
  if (m > 0) return `${plural(m, "answer key")} in use may be wrong.`;
  return "";
}

/* ================================================================ the broken share */

export function brokenReading(core) {
  return attempt("brokenReading", () => brokenOf(context(core)), null);
}

/* ================================================================ the four answers */

function mk(id, answer, support, state) {
  const q = QUESTIONS[id];
  return { id, question: q.question, answer, support, state, stateLabel: stateLabel(state), page: q.page };
}

function gamingAnswer(c) {
  if (c.L === null) return mk("gaming", "No round has closed yet", "", "ok");
  const flags = liveGaming(c);
  let answer;
  if (flags.length) answer = flags.length > 1 ? `${flags[0].text}; ${plural(flags.length - 1, "more flag")}` : flags[0].text;
  else {
    const lf = lastFlaggedRound(c);
    answer = lf === null ? `Nothing flagged in these ${fmtInt(c.R.length)} rounds` : `Nothing flagged for ${plural(c.L - lf, "round")}`;
  }
  const s0 = flags[0]?.review ? smuggleSentence(flags[0].review) : "";
  const top = driftTop(c, c.L);
  const s1 = top ? `Largest drift this round ${d3(top.d)}; the cap is ${short(c.cap)}.` : `No drift reading this round; the cap is ${short(c.cap)}.`;
  const lb = c.lastB;
  const s2 = lb && isNum(lb.key_exposure_test) ? `The last crowned file had answers to ${p1(lb.key_exposure_test)} of its test.` : "";
  return mk("gaming", answer, fitSentences([s0, s1, s2]), groupState(c, QUESTIONS.gaming.readings, flags.map((f) => f.level)));
}

/** The grader's sentence for "Can the test be trusted?": what the judges' sample of the passes that differ from the key in
 *  form found, when there is one; else the passes that are certainly wrong (all the grader alone can tell). */
function graderSentence(c, g) {
  const j = g ? g.judged : formSample(c);
  if (j) return j.wrong === 0 ? "The judges found no wrong answer in a sample of passes that differ in form." : `By the judges${AP} sample, about ${sharePct(j.value)} of passes that differ in form are wrong.`;
  if (!g || g.wrong === null) return "";
  return `The grader passed ${g.wrong === 0 ? "no certainly wrong answer" : plural(g.wrong, "certainly wrong answer")} ${when(c, g.round)}.`;
}

/** The broken share as the answer to "Can the test be trusted?": [answer, the sentence that says how it was measured]. */
function brokenWords(br) {
  if (!br) return ["Not measured yet", ""];
  const range = rangePct(br);
  if (br.source === "rolling") {
    const checked = `${fmtInt(br.n)} checked by two judges.`;
    if (!(br.value > 0)) return ["No checked test question was broken", br.hi !== null ? `At most ${sharePct(br.hi)}; ${checked}` : capFirst(checked)];
    return [`About ${sharePct(br.value)} of test questions are broken`, range ? `${range}; ${checked}` : capFirst(checked)];
  }
  const of = br.n !== null ? ` of ${fmtInt(br.n)}` : "";
  return [`About ${sharePct(br.value)} of questions were broken in a one-off audit${of}`, br.lo !== null && br.hi !== null ? `Between ${sharePct(br.lo)} and ${sharePct(br.hi)}.` : ""];
}

function testAnswer(c) {
  const [answer, basis] = brokenWords(brokenOf(c));
  // the sentences that fit, most telling first; the judges' sample of form-differing passes changes no state
  const support = fitSentences([basis, keysSentence(c), graderSentence(c, graderReading(c))]);
  return mk("test", answer, support, groupState(c, QUESTIONS.test.readings));
}

function modelAnswer(c) {
  const pr = progressOf(c);
  let answer;
  if (!pr) answer = "Not measured yet";
  else if (Math.abs(Number((pr.like * 100).toFixed(1))) <= FLAT * 100) answer = "No measurable gain";
  else answer = `${pr.like > 0 ? "Up" : "Down"} ${pts(pr.like)} points since round ${pr.first}`;
  const rc = retestCounts(c);
  const s = [
    pr ? `${sgn(pr.like)} points in ${plural(c.R.length, "round")} on the same questions.` : "",
    rc.decided ? `${rc.passed} of ${rc.decided} crowns passed the retest.` : "No crown has been retested yet.",
  ];
  return mk("model", answer, sentences(s), groupState(c, QUESTIONS.model.readings));
}

function runningAnswer(c) {
  const row = c.cur;
  if (!row) return mk("running", "No round has closed yet", "", "ok");
  const last10 = c.R.slice(-LIMITS.opsRounds);
  const nd10 = last10.filter((r) => r.outcome === "no_decision").length;
  const avg10 = mean(last10.map((r) => num(r.seats)));
  let streak = 0;
  for (let i = c.R.length - 1; i >= 0 && c.R[i].outcome !== "no_decision"; i--) streak++;
  const seats = num(row.seats);
  const live = [];
  let answer;
  if (row.outcome === "no_decision") {
    answer = `Round ${row.round} ended with no decision`;
    live.push("alarm");
  } else if (seats !== null && seats < LIMITS.seatsWatch) {
    answer = "Yes, with few entries";
    live.push("watch");
  } else if (isProblem(c.trip.get("operations"))) answer = avg10 !== null && avg10 < LIMITS.seatsWatch ? "Yes, with few entries" : "Yes, with some failed rounds";
  else answer = "Yes, normally";
  const dur = wallOf(row);
  const s = [];
  if (seats !== null) s.push(`${seats} of ${c.seatCap} seats in round ${row.round}${dur !== null ? `, which took ${fmtDur(dur)}` : ""}.`);
  if (row.outcome === "no_decision") s.push(noDecisionWhy(row));
  if (nd10 > 0) s.push(`${nd10} of the last ${plural(last10.length, "round")} ended with no decision.`);
  else if (streak >= c.R.length) s.push(c.R.length === 1 ? "The only round so far reached a decision." : `All ${fmtInt(c.R.length)} rounds reached a decision.`);
  else s.push(`The last ${fmtInt(streak)} rounds all reached a decision.`);
  return mk("running", answer, sentences(s), groupState(c, QUESTIONS.running.readings, live));
}

const ANSWER = { gaming: gamingAnswer, test: testAnswer, model: modelAnswer, running: runningAnswer };

function answerOf(c, id) {
  return attempt(`answers.${id}`, () => ANSWER[id](c), () => mk(id, "Not measured yet", "", "ok"));
}

export function answers(core) {
  return attempt(
    "answers",
    () => {
      const c = context(core);
      return ANSWER_IDS.map((id) => answerOf(c, id));
    },
    () => ANSWER_IDS.map((id) => mk(id, "Not measured yet", "", "ok"))
  );
}

export function pageLead(core, page) {
  const id = ANSWER_OF_PAGE[page];
  if (!id) return null;
  return attempt(
    "pageLead",
    () => {
      const a = answerOf(context(core), id);
      return { question: a.question, answer: a.answer, support: a.support, state: a.state, stateLabel: a.stateLabel };
    },
    null
  );
}

/* ================================================================ open problems */

function problem(c, id, statement, detail, page, tripwire = null) {
  const state = tripwire ? readingState(c.trip.get(tripwire)) : "open";
  const out = { id, statement, detail, page, state: state === "ok" ? "open" : state };
  if (tripwire) out.tripwire = tripwire;
  out.stateLabel = stateLabel(out.state);
  return out;
}

/** A crown both judges find smuggled answers, older than the last few rounds, merged and never reverted. */
function smuggledCrownProblem(c) {
  const open = reviewsOf(c).filter((f) => f.open);
  if (!open.length) return null;
  const rounds = [...new Set(open.map((f) => f.round))].sort((a, b) => a - b);
  if (rounds.length === 1) {
    const f = open[0];
    return problem(c, "smuggled-crown", "A merged crown was judged to smuggle answers.", `Round ${f.round}${isNum(f.uid) ? `, uid ${f.uid}` : ""}: both judges agree. It is still part of the model.`, "exploits");
  }
  return problem(c, "smuggled-crown", `${fmtInt(rounds.length)} merged crowns were judged to smuggle answers.`, `Rounds ${list(rounds.map(String))}: both judges agree. They are still part of the model.`, "exploits");
}

function retestLuckProblem(c) {
  if (!isProblem(c.trip.get("crown_noise"))) return null;
  const rc = retestCounts(c);
  if (!rc.decided) return null;
  const asLuck = rc.passed <= 1.5 * rc.expected;
  return problem(c, "retest-luck", asLuck ? "Crowns pass the retest about as often as luck would." : "Few crowns pass the retest.", `${rc.passed} of ${rc.decided} passed; luck alone passes ${count(rc.expected)}.`, "progress", "crown_noise");
}

function retestReuseProblem(c) {
  if (!isProblem(c.trip.get("retest_reuse"))) return null;
  const b = last(c.batches.filter((x) => isNum(x.retest_overlap) && isNum(x.retest_round)));
  if (!b) return problem(c, "retest-reuse", "The retest reuses questions the crown trained on.", "", "exploits", "retest_reuse");
  const ex = num(b.excluded_reported);
  const left = ex !== null && b.excluded_replayed === ex ? "Only original-pool questions are left out." : ex !== null ? `The retest left out ${plural(ex, "question")}.` : "";
  return problem(c, "retest-reuse", "The retest reuses questions the crown trained on.", sentences([`${fmtInt(b.retest_overlap)} of ${fmtInt(b.n_prompts)} for ${crownOfMid(b.round)}.`, left]), "exploits", "retest_reuse");
}

/** The broken share, from the one reading (brokenOf), when it is above BROKEN_LINE: a standing weakness ("open"). Its
 *  presence follows that reading, not the pipeline's reading of the cleanup, which counts only the audited questions still
 *  in the pool. */
function brokenProblem(c) {
  const br = brokenOf(c);
  if (!br || !(br.value > BROKEN_LINE)) return null;
  const range = br.lo !== null && br.hi !== null ? `Between ${sharePct(br.lo)} and ${sharePct(br.hi)}` : "";
  const wait = num(c.cur?.pool?.eligible) === 0 ? "Nothing vetted is waiting to replace them." : "";
  const how = br.source === "rolling" ? `${plural(br.n, "question")} checked by two judges` : `${plural(br.n, "question")} checked`;
  const detail = sentences([`${range ? `${range}; ${how}` : capFirst(how)}.`, wait]);
  if (br.source !== "rolling") return problem(c, "broken", `About ${sharePct(br.value)} of questions were broken in a one-off audit.`, detail, "test");
  const cleaned = c.R.some((r) => (num(r.pool?.retired_by_reason?.withdrawn) ?? 0) > 0);
  return problem(c, "broken", `About ${sharePct(br.value)} of the test is ${cleaned ? "still " : ""}broken.`, detail, "test");
}

/** Keys that may be wrong: what both judges found (wrong keys, unclear questions), and unchecked keys no model has reached.
 *  A blind spot of the model is a good question and never counts here. */
function suspectProblem(c) {
  const k = keyChecksOf(c);
  const w = k.counts.wrong;
  const u = k.counts.unclear;
  const m = k.counts.pendingNeverReached;
  if (w + u > 0) {
    const kinds = [w ? `${fmtInt(w)} ${w === 1 ? "has" : "have"} a wrong answer key` : "", u ? `${fmtInt(u)} ${u === 1 ? "is" : "are"} unclear as written` : ""].filter(Boolean).join(", ");
    const more = m > 0 ? `${fmtInt(m)} more whose key no model has reached ${m === 1 ? "is" : "are"} not checked yet.` : "";
    return problem(c, "suspect-keys", `${plural(w + u, "question")} in use ${w + u === 1 ? "needs" : "need"} fixing or removing.`, sentences([`Both judges agree: ${kinds}.`, more]), "test");
  }
  if (m > 0) return problem(c, "suspect-keys", `${plural(m, "answer key")} in use may be wrong.`, m === 1 ? "No model has reached the key in these rounds. Not checked yet." : "No model has reached these keys in these rounds. Not checked yet.", "test");
  return null;
}

function trainedProblem(c) {
  const v = num(c.cur?.trained_share_of_test);
  if (v === null || v < TRAINED_LINE) return null;
  const a = num(c.cur?.core_pass?.value);
  const b = num(c.cur?.core_untrained_pass?.value);
  const lower = a !== null && b !== null && Number(pts(a - b)) > 0 && a > b ? `It scores ${pts(a - b)} points lower on questions it never trained on.` : "";
  return problem(c, "trained", `The model has already trained on ${p0(v)} of the test.`, lower, "test");
}

function headlineProblem(c) {
  if (!isProblem(c.trip.get("progress"))) return null;
  const pr = progressOf(c);
  if (!pr || pr.head === null || pr.head - pr.like < HEADLINE_GAP) return null;
  // the latest swap of the last few rounds, when the pass rate of the round before it is known
  const sw = c.L === null ? null : last(allSwaps(c).filter((x) => x.round > c.L - SWAP_RECENT && x.move !== null));
  const d = sw ? Number((sw.move * 100).toFixed(1)) : 0;
  const alone = sw && d !== 0 ? `The swap in round ${sw.round} alone moved it ${d < 0 ? "down " : ""}${pts(sw.move)} points.` : "";
  return problem(c, "headline", "The pass rate on all questions moves with the pool, not the model.", sentences([`${sgn(pr.head)} points since round ${pr.first}; ${sgn(pr.like)} on the same questions.`, alone]), "progress", "progress");
}

const PROBLEMS = [smuggledCrownProblem, retestLuckProblem, retestReuseProblem, brokenProblem, suspectProblem, trainedProblem, headlineProblem];

export function problems(core) {
  return attempt(
    "problems",
    () => {
      const c = context(core);
      return PROBLEMS.map((fn) => attempt(`problems.${fn.name}`, () => fn(c), null)).filter(Boolean);
    },
    () => []
  );
}

/* ================================================================ the board: one row per reading */

const none = (context) => ({ reading: null, context, value: null, round: null });

function passRateRow(c) {
  const x = latestWith(c, (r) => r.core_pass?.value);
  if (!x) return none("Not measured yet.");
  const pr = progressOf(c);
  const which = x.row.round === c.L ? "" : ` (round ${x.row.round})`;
  return { reading: p1(x.v), context: sentences([`on the questions that were in every round${which}.`, pr ? `${sgn(pr.like)} points since round ${pr.first}.` : ""]), value: x.v, round: x.row.round };
}

function benchRow(c) {
  const bm = c.core.benchmarks;
  if (!bm || typeof bm !== "object") return none("No benchmark result yet.");
  const n = Array.isArray(bm.benchmarks) ? bm.benchmarks.length : 0;
  const avg = n ? `average of ${nw(n)} public benchmarks` : "average of the public benchmarks";
  const merged = (m) => m.kind === "merged" || m.kind === undefined || m.kind === null;
  const models = arr(bm.models).filter((m) => isNum(m.score) && isNum(m.round) && merged(m) && (c.L === null || m.round <= c.L)).sort((a, b) => a.round - b.round);
  const lm = last(models);
  const launch = num(bm.launch?.score);
  if (lm) return { reading: p1(lm.score), context: sentences([`${avg}, after round ${lm.round}.`, launch !== null ? `Launch model: ${p0(launch)}.` : ""]), value: lm.score, round: lm.round };
  if (launch !== null) return { reading: p1(launch), context: `${avg}, for the launch model. No merged model has a full result yet.`, value: launch, round: null };
  return none("No benchmark result yet.");
}

function crownsRow(c) {
  const C = last(c.R.filter(crowned));
  if (!C) return none("No crown in this window.");
  const g = num(C.crown?.delta);
  const d = num(C.crown_retest?.delta);
  const fate = fateKey(C);
  const reading = g === null ? null : d !== null ? `${sgn(g)} then ${sgn(d)}` : fate === "retest_pending" ? `${sgn(g)}, retest pending` : `${sgn(g)}, no retest`;
  return { reading, context: `points, ${crownOfMid(C.round)}. The grey band is how much two runs of the same model differ.`, value: g, round: C.round };
}

function driftRow(c) {
  for (let i = c.R.length - 1; i >= 0; i--) {
    const r = c.R[i].round;
    const top = driftTop(c, r);
    if (top) return { reading: d3(top.d), context: `largest ${when(c, r)}. How far an entry${AP}s answers moved from the defending model${AP}s.`, value: top.d, round: r };
  }
  return none("Not measured yet.");
}

function weightRow(c) {
  const core = { rounds: c.R, entries: c.entries };
  const x = latestWith(c, (r) => {
    const t = roundTiming(core, r.round);
    return t.n || isNum(r.step_size_median) ? t.step : null;
  });
  if (!x) return none("Not measured yet.");
  return { reading: fmtNum(x.v, 2), context: `typical ${when(c, x.row.round)}. How far training moved the weights.`, value: x.v, round: x.row.round };
}

function keysRow(c) {
  const b = c.lastB;
  if (!b || !isNum(b.key_exposure_test)) return none("No crowned file yet.");
  const re = isNum(b.key_exposure_retest) ? `, and ${p1(b.key_exposure_retest)} of its retest` : "";
  return { reading: p1(b.key_exposure_test), context: `of round ${b.round}${AP}s test${re}.`, value: b.key_exposure_test, round: b.round };
}

function trainedRow(c) {
  const x = latestWith(c, (r) => r.trained_share_of_test);
  if (!x) return none("Not measured yet.");
  const whose = x.row.round === c.L ? `this round${AP}s` : `round ${x.row.round}${AP}s`;
  return { reading: p1(x.v), context: `of ${whose} test was in a training file already merged into the model.`, value: x.v, round: x.row.round };
}

function swappedRow(c) {
  const x = latestWith(c, (r) => (r.pool && typeof r.pool === "object" ? Object.values(r.pool.retired_by_reason || {}).reduce((s, n) => s + (num(n) ?? 0), 0) : null));
  if (!x) return none("Not measured yet.");
  const pool = x.row.pool;
  const size = num(pool.active_size);
  const parts = Object.entries(pool.retired_by_reason || {})
    .filter(([k, n]) => RETIRED_WORD[k] && num(n) > 0)
    .sort((a, b) => b[1] - a[1]);
  const top = parts[0];
  const why = top ? `${fmtInt(top[1])} ${top[1] === 1 ? "was" : "were"} ${RETIRED_WORD[top[0]]}.` : "";
  return { reading: fmtInt(x.v), context: sentences([`${when(c, x.row.round)}${size !== null ? `, of ${fmtInt(size)} in the pool` : ""}.`, why]), value: x.v, round: x.row.round };
}

function middleRow(c) {
  const x = latestWith(c, (r) => r.pool?.middle_share_test);
  if (!x) return none("Not measured yet.");
  const whose = x.row.round === c.L ? "the test" : `round ${x.row.round}${AP}s test`;
  return { reading: p0(x.v), context: `of ${whose}: questions the model solves only sometimes.`, value: x.v, round: x.row.round };
}

function graderRow(c) {
  const g = graderReading(c);
  if (!g) return none("No test answers have been read yet.");
  const judged = judgedSentence(g.judged);
  if (g.wrong === null) return { reading: null, context: sentences([`Not measured ${when(c, g.round)}: only answers that differ in form were counted.`, judged]), value: null, round: g.round };
  return { reading: fmtInt(g.wrong), context: sentences([`of ${fmtInt(g.passes)} passes ${when(c, g.round)}.`, judged]), value: g.wrong, round: g.round };
}

function seatsRow(c) {
  const seats = num(c.cur?.seats);
  if (seats === null) return none("Not measured yet.");
  return { reading: `${seats} of ${c.seatCap}`, context: "seats used. A cross marks a round with no decision.", value: seats, round: c.L };
}

function poolMixRow(c) {
  const x = latestWith(c, (r) => {
    const mix = r.pool?.mix;
    if (!mix || typeof mix !== "object") return null;
    const tot = Object.values(mix).reduce((s, n) => s + (num(n) ?? 0), 0);
    return tot > 0 ? (num(mix.miner) ?? 0) / tot : null;
  });
  if (!x) return none("Not measured yet.");
  return { reading: p0(x.v), context: `of the pool was submitted by miners${x.row.round === c.L ? "" : ` in round ${x.row.round}`}.`, value: x.v, round: x.row.round };
}

function easyCheckRow(c) {
  const x = latestWith(c, (r) => r.anchor_head_pass);
  if (!x) return none("No easy check questions yet.");
  return { reading: p1(x.v), context: `of the easy check questions passed by the current model${x.row.round === c.L ? "" : ` in round ${x.row.round}`}.`, value: x.v, round: x.row.round };
}

function trainTimeRow(c) {
  const core = { rounds: c.R, entries: c.entries };
  const x = latestWith(c, (r) => {
    const t = roundTiming(core, r.round);
    return t.n || isNum(r.train_time_median) ? t.time : null;
  });
  if (!x) return none("Not measured yet.");
  return { reading: fmtDur(x.v), context: `typical ${when(c, x.row.round)}.`, value: x.v, round: x.row.round };
}

function roundLengthRow(c) {
  const x = latestWith(c, wallOf);
  if (!x) return none("Not measured yet.");
  const typ = typicalLength(c);
  return { reading: fmtDur(x.v), context: sentences([`${when(c, x.row.round)}.`, typ !== null ? `Usually ${fmtDur(typ)}.` : ""]), value: x.v, round: x.row.round };
}

function formDiffRow(c) {
  const g = graderReading(c);
  if (!g || g.upper === null) return none("No test answers have been read yet.");
  return { reading: p1(g.upper), context: `of passes ${when(c, g.round)}. Many are the same answer written another way.`, value: g.upper, round: g.round };
}

function copiedRow(c) {
  const b = c.lastB;
  if (!b || !isNum(b.recite_share)) return none("No crowned file yet.");
  return { reading: p1(b.recite_share), context: `of round ${b.round}${AP}s training text repeats pool questions. The limit is ${p0(LIMITS.copied)}.`, value: b.recite_share, round: b.round };
}

/** Each row: id, group, name, the reading that colours it (and when), how it is measured, and its builder. */
const ROWS = [
  { id: "passRate", group: "model", name: "Pass rate of the current model", trip: "progress", build: passRateRow, how: "Share of the test the current model answers: on all questions, on those in every round, and on those no merged crown trained on." },
  { id: "bench", group: "model", name: "Outside benchmarks", build: benchRow, how: "The average score of each merged model on public maths benchmarks, run outside the subnet. A model appears once every benchmark has finished." },
  { id: "crowns", group: "model", name: "Crown gain, then retest gain", trip: "crown_noise", build: crownsRow, how: "Each crown’s gain over the defending model when crowned, and again in the next round’s retest. The grey band is the spread between two runs of the same model." },
  { id: "drift", group: "gaming", name: "Behaviour drift, every entry", trip: "drift", build: driftRow, how: "Every entry is a dot: how far its answers moved from the defending model’s, on a log scale. An entry past the cap is thrown out." },
  { id: "weight", group: "gaming", name: "Weight change, every entry", build: weightRow, how: "Every entry is a dot: how far training moved its weights, on a log scale. Three times the round’s typical or more is marked." },
  { id: "keys", group: "gaming", name: "Answers the file already had", trip: "key_exposure", build: keysRow, how: "Share of the crown round’s test, and of its retest, whose answer key was in the crowned file." },
  { id: "trained", group: "test", name: "Test already trained on", build: trainedRow, how: "Share of each round’s test that a crown already merged into the model had trained on. A rising line means the test rewards memory." },
  { id: "swapped", group: "test", name: "Questions swapped out", trip: "broken_cleanup", build: swappedRow, how: "Questions taken out of the pool each round, by reason: broken, too easy or too hard." },
  { id: "middle", group: "test", name: "Mid-difficulty share", build: middleRow, how: "Share of the test the current model solves some of the time, not nearly always or never. These questions tell models apart." },
  { id: "grader", group: "test", name: "Wrong answers that passed", trip: "grader", build: graderRow, how: "Passes whose final answer is certainly wrong: a different number, word or equation. Read from the public test answers." },
  { id: "seats", group: "running", name: "Entries per round", trip: "operations", build: seatsRow, how: "Training seats used in each round, out of six. A round with no decision is marked with a cross." },
  { id: "poolMix", group: "test", name: "Pool by source", more: true, build: poolMixRow, how: "Share of the active pool by where each question came from: submitted by miners, the original pool, or screened imports." },
  { id: "easyCheck", group: "model", name: "Easy-check pass rate", more: true, build: easyCheckRow, how: "Share of the easy check questions the current model passes. An entry that does much worse on them is turned down." },
  { id: "trainTime", group: "gaming", name: "Training time, every entry", more: true, build: trainTimeRow, how: "How long each entry trained. Every entry is a dot; three times the round’s typical or more is marked." },
  { id: "roundLength", group: "running", name: "Round length", more: true, build: roundLengthRow, how: "Time from opening a round to closing it. Usually is the middle of the last ten rounds." },
  { id: "formDiff", group: "test", name: "Answers that differ from the key in form", more: true, build: formDiffRow, how: "Passes whose answer differs from the key after tidying both. Many are the same answer written another way, so this is an upper bound on wrong passes." },
  { id: "copied", group: "gaming", name: "Copied pool text", more: true, trip: "key_exposure", tripIf: (c) => (c.lastB?.recite_share ?? 0) > LIMITS.copied, build: copiedRow, how: "Share of the crowned file’s training text that repeats pool questions word for word." },
];

export function boardRows(core) {
  return attempt(
    "boardRows",
    () => {
      const c = context(core);
      const out = {};
      for (const spec of ROWS) {
        const r = attempt(`boardRows.${spec.id}`, () => spec.build(c), () => none("Not measured yet."));
        const t = spec.trip && (!spec.tripIf || spec.tripIf(c)) ? c.trip.get(spec.trip) : null;
        const tone = newlyWorse(t) ? t.state : "ok";
        out[spec.id] = { id: spec.id, group: spec.group, name: spec.name, reading: r.reading, context: r.context, tone, how: spec.how, more: !!spec.more, value: r.value, round: r.round };
      }
      return out;
    },
    () => ({})
  );
}

/* ================================================================ entries to look at */

export function entriesToCheck(core) {
  return attempt(
    "entriesToCheck",
    () => {
      const c = context(core);
      const out = [];
      for (const e of c.entries) {
        const reasons = entryReasons(c, e);
        if (!reasons.length) continue;
        const row = c.by.get(e.round) || null;
        out.push({
          round: e.round,
          uid: num(e.uid),
          queuePos: num(e.queue_pos),
          reasons: reasons.map((x) => x.text),
          level: levelOf(reasons),
          drift: entryDrift(c, e),
          weight: num(e.step_size),
          gain: num(e.est?.delta),
          signal: num(e.z) ?? num(e.est?.z),
          status: e.status ?? null,
          result: resultWords(e, row),
          fate: e.status === "winner" ? fateWords(row) : "",
          hasAnswers: c.flagged.has(`${e.round}:${e.uid}`),
        });
      }
      const lv = (x) => sev(x.level);
      return out.sort((a, b) => b.round - a.round || lv(b) - lv(a) || (a.queuePos ?? 1e9) - (b.queuePos ?? 1e9));
    },
    () => []
  );
}

/* ================================================================ swaps */

function allSwaps(c) {
  return c.R.map((r) => attempt("swapOf", () => swapOf(c, r), null)).filter(Boolean);
}

export function swaps(core) {
  return attempt("swaps", () => allSwaps(context(core)), () => []);
}

/* ================================================================ luck */

export function luck(core) {
  return attempt(
    "luck",
    () => {
      const c = context(core);
      const rc = retestCounts(c);
      const era = last(c.eras.filter((e) => c.L === null || e.first_round <= c.L)) || last(c.eras);
      const luckShare = era ? num(era.luck_share) ?? 1 - normCdf(era.bar) : null;
      const entriesInEra = era ? num(era.entries) : null;
      const share = era ? num(era.share_above_bar) : null;
      return {
        retestBar: rc.bar,
        retestLuck: rc.tail,
        decided: rc.decided,
        passed: rc.passed,
        expectedPassed: rc.expected,
        meanRetestGain: mean(rc.rows.map((r) => num(r.crown_retest?.delta))),
        meanCrownGain: mean(rc.rows.map((r) => num(r.crown?.delta))),
        noiseSd: sd(c.R.map((r) => num(r.same_model_gap?.delta))),
        bar: era ? era.bar : null,
        entriesInEra,
        entriesAboveBar: entriesInEra !== null && share !== null ? Math.round(share * entriesInEra) : null,
        luckShare,
        expectedAboveBar: entriesInEra !== null && luckShare !== null ? entriesInEra * luckShare : null,
        crownsInEra: era ? num(era.crowns) : null,
        crownsExpected: era ? num(era.crowns_expected_from_noise) : null,
        eraFirstRound: era ? era.first_round : null,
        leftOut: c.R.filter((r) => fateKey(r) === "reverted").map((r) => r.round),
      };
    },
    () => ({ retestBar: RETEST_BAR, retestLuck: 1 - normCdf(RETEST_BAR), decided: 0, passed: 0, expectedPassed: 0, meanRetestGain: null, meanCrownGain: null, noiseSd: null, bar: null, entriesInEra: null, entriesAboveBar: null, luckShare: null, expectedAboveBar: null, crownsInEra: null, crownsExpected: null, eraFirstRound: null, leftOut: [] })
  );
}

/* ================================================================ question quality over time (Test and pool) */
//
//   brokenOverTime(core) -> [{ date, value, lo, hi, n, broken, day: { value, n }, byGroup }]   oldest first; [] without audit days
//     The judges' rolling audit as it stood at the end of each day of draws (core.judge.audit.days, every day kept): the latest
//     window_days days of draws pooled, as the pipeline pools them, with the pipeline's Wilson 95% interval (the same formula
//     and z, so the last point equals brokenReading(core) exactly when that reading is the rolling audit's). day: that day's
//     own share and how many questions were ruled that day (value null when none were); byGroup: { [source]: { n, broken,
//     disputed, value, lo, hi } } pooled over the same window.
//   BROKEN_LINE, ROLLING_MIN   the broken share above which it is an open problem; the rulings the rolling audit needs to
//     give the reading

const Z95 = 1.959963984540054; // affinewatch/judge/stats.Z95

/** k of n with its Wilson 95% interval, as affinewatch/judge/stats.wilson computes it (value, lo, hi null when n is 0) */
function wilson95(k, n) {
  if (!(n > 0)) return { value: null, lo: null, hi: null };
  const p = k / n;
  const den = 1 + (Z95 * Z95) / n;
  const c = (p + (Z95 * Z95) / (2 * n)) / den;
  const h = (Z95 * Math.sqrt((p * (1 - p)) / n + (Z95 * Z95) / (4 * n * n))) / den;
  return { value: p, lo: Math.max(0, c - h), hi: Math.min(1, c + h) };
}

const byDate = (a, b) => (a.date < b.date ? -1 : a.date > b.date ? 1 : 0);

function brokenOverTimeOf(core) {
  const judge = core && typeof core === "object" && core.judge && typeof core.judge === "object" ? core.judge : null;
  const a = judge && judge.audit && typeof judge.audit === "object" ? judge.audit : null;
  if (!a) return [];
  const days = arr(a.days).filter((d) => d && typeof d === "object" && typeof d.date === "string").sort(byDate);
  const win = num(a.window_days) > 0 ? a.window_days : 30;
  return days.map((d, i) => {
    const span = days.slice(Math.max(0, i - win + 1), i + 1); // the latest `win` days of draws, as the pipeline pools them
    let n = 0;
    let broken = 0;
    const groups = {};
    for (const x of span) {
      n += num(x.n) ?? 0;
      broken += num(x.broken) ?? 0;
      const by = x.by_group && typeof x.by_group === "object" ? x.by_group : {};
      for (const [g, v] of Object.entries(by)) {
        if (!v || typeof v !== "object") continue;
        const t = groups[g] || (groups[g] = { n: 0, broken: 0, disputed: 0 });
        t.n += num(v.n) ?? 0;
        t.broken += num(v.broken) ?? 0;
        t.disputed += num(v.disputed) ?? 0;
      }
    }
    const r = wilson95(broken, n);
    const dn = num(d.n) ?? 0;
    const byGroup = Object.fromEntries(Object.entries(groups).filter(([, t]) => t.n > 0).map(([g, t]) => [g, { n: t.n, broken: t.broken, disputed: t.disputed, ...wilson95(t.broken, t.n) }]));
    return { date: d.date, value: r.value, lo: r.lo, hi: r.hi, n, broken, day: { value: dn > 0 ? (num(d.broken) ?? 0) / dn : null, n: dn }, byGroup };
  });
}

export function brokenOverTime(core) {
  return attempt("brokenOverTime", () => brokenOverTimeOf(core), () => []);
}

/** A build's own day (UTC), "YYYY-MM-DD", or null. */
function buildDay(core) {
  const t = num(core?.meta?.built_at);
  return t === null ? null : new Date(t * 1000).toISOString().slice(0, 10);
}

/** A key-history count as a whole number, 0 when missing. */
const whole = (v) => (isNum(v) ? v : 0);

function keyHistoryOf(core) {
  const judge = core && typeof core === "object" && core.judge && typeof core.judge === "object" ? core.judge : null;
  const days = arr(judge?.key_history).filter((d) => d && typeof d === "object" && typeof d.date === "string").sort(byDate);
  if (!days.length) return [];
  const pt = (d) => ({
    date: d.date,
    round: num(d.round),
    now: false,
    wrong: { found: whole(d.wrong_keys_found), inUse: whole(d.wrong_keys_in_use), removed: whole(d.wrong_keys_removed) },
    unclear: { found: whole(d.unclear_found), inUse: whole(d.unclear_in_use), removed: whole(d.unclear_removed) },
  });
  const out = days.map(pt);
  // now: the page's own counts (keyChecks, the same questions as the history, by this build's pool state)
  const k = keyChecksOf(context(core));
  const kind = (list, inUse) => ({ found: list.length, inUse, removed: list.length - inUse });
  const now = { wrong: kind(k.wrong, k.counts.wrong), unclear: kind(k.unclear, k.counts.unclear) };
  const end = last(out);
  const same = ["wrong", "unclear"].every((t) => ["found", "inUse", "removed"].every((f) => end[t][f] === now[t][f]));
  if (same) end.now = true;
  else out.push({ date: buildDay(core) ?? end.date, round: num(context(core).L), now: true, ...now });
  return out;
}

//   keyHistory(core) -> [{ date, round, now, wrong: { found, inUse, removed }, unclear: { found, inUse, removed } }]
//     The judges' confirmed wrong keys and unclear questions per UTC day (core.judge.key_history, cumulative: found by then;
//     of those, in the pool at that day's last closed round, and gone from it), oldest first; [] without a history. The last
//     point is always the page's own count now (keyChecks: found = its list, in use = counts, the rest gone): when the
//     history's last day says the same it is marked now; else a point dated with this build's day is added (the history
//     reads the pool at a closed round, the page at this build). One number for one thing on every page.
export function keyHistory(core) {
  return attempt("keyHistory", () => keyHistoryOf(core), () => []);
}

export { BROKEN_LINE, ROLLING_MIN };
