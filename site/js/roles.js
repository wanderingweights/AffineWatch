// roles.js - who answered, and head to head. Pure functions (no DOM, no d3): they run in the browser and under node.
//
// Names: "Defending model" (the model a round's entries are scored against and have to beat),
// "Winner uid 702" (the entry crowned in that round), "Entry uid 243" (any other entry), "Retest model" (the other model
// run in a round that retests a crown). "The current model" means the model as it stands now; it is not a role here.
//
//   NO_CROWN_NOTE                            the key line of a round with no crown
//   roleOf(raw)                              the data's role words -> "defender" | "winner" | "entry" | "retest" | null:
//                                            head, null, model -> defender; winner, crowned_entry -> winner; entry -> entry;
//                                            retest_model -> retest (the four names themselves are accepted as they are)
//   roleTag(role, uid?)                      "Defending model" | "Winner uid 702" | "Entry uid 243" | "Retest model";
//                                            without a uid "Winner" | "Entry"; "" for anything else
//   roleFull(role, { round?, uid? })         "Defending model: the model going into round 183" | "Round 183 winner: uid 702, the
//                                            crowned challenger" | "Entry uid 243"; without a round "Defending model: the
//                                            model the entries are scored against"
//   roleSample(role, { uid?, sample?, samples? })  "Defending model, sample 1 of 2" (sample is 0-based); no suffix for one sample
//   roleKind(role)                           "defender" | "challenger" (winner, entry, retest model): which marker (ui.roleTag)
//   roleKey({ round?, winnerUid?, challengerUid?, samples? })
//                                            the key line above a list of answers: [{ kind, text }], the defending model first,
//                                            then the challenger: the winner, or `challengerUid` when another entry is compared;
//                                            only the first when there is neither
//
// Head to head: the challenger's letter against every sample of the defending model, in the terms of the validator's own
// gain (per question: challenger pass - mean pass over the defending model's samples). affinewatch/headtohead.py is the
// pipeline's copy; both are tested against tests/data/headtohead_cases.json. Letters: P pass; F, C (ran out of length) and E
// are not a pass; "-" and "" mean no answer.
//
//   h2hKind(challenger, defender)            "gained" | "lost" | "both_pass" | "both_fail" | "split" | null (headtohead.kind)
//   h2hClass(challenger, defender)           the six display classes: a split question by what the challenger did
//                                            ("split_pass" | "split_fail"), the other four as h2hKind; null without a kind
//   h2hScored(challenger, defender)          the validator scores the question: every letter is there (no "-", none missing)
//   H2H, H2H_PAIR                            the six classes in display order ({ id, label, pair, term }; term: its value in
//                                            the gain) and the heading over each pair of columns, in the short words the pages
//                                            share: Won, Lost (sure), Challenger passed, Challenger failed (unsure), Both passed,
//                                            Both failed (same)
//   h2hDots(id)                              [first sample, second sample, challenger] as booleans (true = passed), or null
//   h2hSummary(questions, letters)           over the scored questions (not easy, every letter there) of a round index
//                                            (questions: [{ pos, w, easy, d }]; letters: the challenger's string, by `pos`):
//                                            { n, counts: { gained, lost, both_pass, both_fail, split, split_pass, split_fail },
//                                              points: { gained, lost, split_pass, split_fail, both_pass, both_fail }, gain }
//                                            points = sum(w * term) / sum(w), fractions (0.0193 is 1.93 points) that sum to the
//                                            gain; a question without a weight counts with weight 1. n 0: points and gain null

import { fmtInt } from "./util.js";

const AP = "’";
const PASS = "P";
const NO_ANSWER = "-";
const NUMW = ["no", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"];

export const NO_CROWN_NOTE = `No crown this round: only the defending model${AP}s answers`;

/* ---------------------------------------------------------------- names */

const RAW = { head: "defender", null: "defender", model: "defender", winner: "winner", crowned_entry: "winner", entry: "entry", retest_model: "retest" };
const ROLES = new Set(["defender", "winner", "entry", "retest"]);

const isNum = (v) => typeof v === "number" && Number.isFinite(v);
/** a uid as the data gives it: a number, or the digits of one (the round index keys its answers by uid strings) */
const uidOf = (uid) => (isNum(uid) ? uid : typeof uid === "string" && /^\d+$/.test(uid) ? Number(uid) : null);
const roundOf = (round) => (isNum(round) ? round : typeof round === "string" && /^\d+$/.test(round) ? Number(round) : null);

export function roleOf(raw) {
  if (typeof raw !== "string") return null;
  if (ROLES.has(raw)) return raw;
  return Object.prototype.hasOwnProperty.call(RAW, raw) ? RAW[raw] : null;
}

export function roleTag(role, uid) {
  const u = uidOf(uid);
  switch (roleOf(role)) {
    case "defender":
      return "Defending model";
    case "winner":
      return u === null ? "Winner" : `Winner uid ${u}`;
    case "entry":
      return u === null ? "Entry" : `Entry uid ${u}`;
    case "retest":
      return "Retest model";
    default:
      return "";
  }
}

export function roleFull(role, { round, uid } = {}) {
  const r = roundOf(round);
  const u = uidOf(uid);
  switch (roleOf(role)) {
    case "defender":
      return r === null ? "Defending model: the model the entries are scored against" : `Defending model: the model going into round ${r}`;
    case "winner": {
      const who = u === null ? "the crowned challenger" : `uid ${u}, the crowned challenger`;
      return r === null ? `Winner: ${who}` : `Round ${r} winner: ${who}`;
    }
    case "entry":
      return roleTag("entry", u);
    case "retest":
      return r === null ? "Retest model: the other model run in a retest" : `Retest model: the other model run in round ${r}${AP}s retest`;
    default:
      return "";
  }
}

export function roleSample(role, { uid, sample, samples } = {}) {
  const base = roleTag(role, uid);
  if (!base) return "";
  return Number.isInteger(sample) && sample >= 0 && isNum(samples) && samples > 1 ? `${base}, sample ${sample + 1} of ${fmtInt(samples)}` : base;
}

export function roleKind(role) {
  const r = roleOf(role);
  if (r === "defender") return "defender";
  return r === null ? null : "challenger";
}

export function roleKey({ round, winnerUid, challengerUid, samples = 2 } = {}) {
  const n = Number.isInteger(samples) && samples > 0 ? samples : 2;
  const each = `${n < NUMW.length ? NUMW[n] : fmtInt(n)} ${n === 1 ? "sample" : "samples"} a question`;
  const out = [{ kind: "defender", text: `${roleFull("defender", { round })}, ${each}` }];
  const w = uidOf(winnerUid);
  const ch = uidOf(challengerUid);
  if (ch !== null && ch !== w) out.push({ kind: "challenger", text: `Entry uid ${ch}: the challenger compared here` });
  else if (w !== null) out.push({ kind: "challenger", text: `Winner uid ${w}: the crowned challenger` });
  return out;
}

/* ---------------------------------------------------------------- head to head */

export const H2H = [
  { id: "gained", label: "Won", pair: "differ", term: 1 },
  { id: "lost", label: "Lost", pair: "differ", term: -1 },
  { id: "split_pass", label: "Challenger passed", pair: "split", term: 0.5 },
  { id: "split_fail", label: "Challenger failed", pair: "split", term: -0.5 },
  { id: "both_pass", label: "Both passed", pair: "same", term: 0 },
  { id: "both_fail", label: "Both failed", pair: "same", term: 0 },
];

// sure: the defending model got both of its tries right, or both wrong; unsure: it got 1 of 2 (the pages say so once, in their
// about text); same: the challenger did as the defending model did on a question it was sure of
export const H2H_PAIR = {
  differ: "Sure",
  split: "Unsure",
  same: "Same",
};

const TERM = Object.fromEntries(H2H.map((c) => [c.id, c.term]));
const DOTS = {
  gained: [false, false, true],
  lost: [true, true, false],
  split_pass: [true, false, true],
  split_fail: [true, false, false],
  both_pass: [true, true, true],
  both_fail: [false, false, false],
};

/** the defending model's letters as one string: a string as it is, an array joined; anything else is no sample */
const lettersOf = (d) => (typeof d === "string" ? d : Array.isArray(d) ? d.filter((x) => typeof x === "string").join("") : "");

export function h2hKind(challenger, defender) {
  if (typeof challenger !== "string" || challenger === "" || challenger === NO_ANSWER) return null;
  const answered = lettersOf(defender).split(NO_ANSWER).join(""); // a sample with no answer is left out; the answered ones decide
  if (!answered) return null;
  const passed = answered.split("").filter((x) => x === PASS).length;
  if (passed > 0 && passed < answered.length) return "split";
  if (challenger === PASS) return passed ? "both_pass" : "gained";
  return passed ? "lost" : "both_fail";
}

export function h2hClass(challenger, defender) {
  const k = h2hKind(challenger, defender);
  if (k !== "split") return k;
  return challenger === PASS ? "split_pass" : "split_fail";
}

export function h2hScored(challenger, defender) {
  const d = lettersOf(defender);
  return typeof challenger === "string" && challenger !== "" && challenger !== NO_ANSWER && d.length > 0 && !d.includes(NO_ANSWER);
}

export function h2hDots(id) {
  return DOTS[id] ? DOTS[id].slice() : null;
}

export function h2hSummary(questions, letters) {
  const counts = { gained: 0, lost: 0, both_pass: 0, both_fail: 0, split: 0, split_pass: 0, split_fail: 0 };
  const sums = { gained: 0, lost: 0, split_pass: 0, split_fail: 0, both_pass: 0, both_fail: 0 };
  const s = typeof letters === "string" ? letters : "";
  let n = 0;
  let total = 0;
  for (const q of Array.isArray(questions) ? questions : []) {
    if (!q || typeof q !== "object" || q.easy || !Number.isInteger(q.pos) || q.pos < 0) continue;
    const c = s[q.pos];
    if (!h2hScored(c, q.d)) continue;
    const cls = h2hClass(c, q.d);
    if (!cls) continue;
    const w = isNum(q.w) ? q.w : 1;
    n += 1;
    total += w;
    if (cls === "split_pass" || cls === "split_fail") counts.split += 1;
    counts[cls] += 1;
    sums[cls] += w * TERM[cls];
  }
  const points = Object.fromEntries(Object.entries(sums).map(([k, v]) => [k, total > 0 ? v / total : null]));
  const gain = total > 0 ? Object.values(points).reduce((a, b) => a + b, 0) : null;
  return { n, counts, points, gain };
}
