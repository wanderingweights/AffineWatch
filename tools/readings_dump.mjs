// Prints the JSON of every readings.js and roles.js export for a core.json, using the same pure modules the page uses.
// Usage: node tools/readings_dump.mjs <path/to/core.json> [round ...] [--rv round ...]
//   rounds named after the path also get roundNews(core, round) under "rounds" (null for a round not in the data);
//   every round of the data gets roundOutcome(core, round) under "outcomes";
//   rounds named after --rv get, from the round index beside the core (<dir>/rv/r000NNN.json, skipped when absent), the
//   pipeline's head-to-head summary of each challenger next to roles.h2hSummary of its letters, the round's yardstick
//   (`identical`), the excess over it and the gain sentence;
//   "gainOverTime" is readings.gainOverTime of <dir>/gain_rounds.json (null when the file is absent).
// "roles" is the same for any core: every name, the six classes and their marks, and h2hKind / h2hClass / h2hScored on
// every case of tests/data/headtohead_cases.json (the truth table shared with affinewatch/headtohead.py).
// "answerStatus" is [{ input, status, ruling }]: answerStatus and formRuling on every outcome and flag, every ruled pass, one
// question of each key-check list and round 186's gen:2410 (both answers of the defending model, when the index has them).
import { existsSync, readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import * as R from "../site/js/readings.js";
import * as Roles from "../site/js/roles.js";

const CASES = new URL("../tests/data/headtohead_cases.json", import.meta.url);
const RAW_ROLES = ["head", "null", "model", "winner", "crowned_entry", "entry", "retest_model", "defender", "retest", "king", "", null];
const ROLE_NAMES = ["defender", "winner", "entry", "retest"];

const path = process.argv[2];
if (!path) {
  console.error("usage: node tools/readings_dump.mjs <path/to/core.json> [round ...] [--rv round ...]");
  process.exit(2);
}
const rest = process.argv.slice(3);
const cut = rest.indexOf("--rv");
const toRounds = (xs) => xs.map(Number).filter(Number.isFinite);
const rounds = toRounds(cut < 0 ? rest : rest.slice(0, cut));
const rvRounds = cut < 0 ? [] : toRounds(rest.slice(cut + 1));
const core = JSON.parse(readFileSync(path, "utf8"));
const coreRounds = (Array.isArray(core.rounds) ? core.rounds : []).filter((r) => r && Number.isFinite(r.round));

function rolesTable() {
  const cases = JSON.parse(readFileSync(CASES, "utf8"));
  return {
    NO_CROWN_NOTE: Roles.NO_CROWN_NOTE,
    roleOf: RAW_ROLES.map((raw) => [raw, Roles.roleOf(raw)]),
    names: ROLE_NAMES.map((role) => ({
      role,
      kind: Roles.roleKind(role),
      tag: Roles.roleTag(role, 702),
      tagNoUid: Roles.roleTag(role),
      full: Roles.roleFull(role, { round: 183, uid: 702 }),
      fullNoRound: Roles.roleFull(role, { uid: 702 }),
      fullNothing: Roles.roleFull(role),
      sample: Roles.roleSample(role, { uid: 702, sample: 1, samples: 2 }),
      sampleOfOne: Roles.roleSample(role, { uid: 702, sample: 0, samples: 1 }),
      sampleNoCount: Roles.roleSample(role, { uid: 702, sample: 0 }),
    })),
    unknown: { tag: Roles.roleTag("king", 1), full: Roles.roleFull("king", { round: 1 }), kind: Roles.roleKind("king"), sample: Roles.roleSample("king", { sample: 0, samples: 2 }) },
    keys: {
      crowned: Roles.roleKey({ round: 183, winnerUid: 702 }),
      held: Roles.roleKey({ round: 185 }),
      compared: Roles.roleKey({ round: 185, challengerUid: 175 }),
      winnerCompared: Roles.roleKey({ round: 183, winnerUid: 702, challengerUid: 702 }),
      noRound: Roles.roleKey({ winnerUid: 702 }),
      nothing: Roles.roleKey(),
    },
    H2H: Roles.H2H,
    H2H_PAIR: Roles.H2H_PAIR,
    dots: Object.fromEntries([...Roles.H2H.map((c) => c.id), "split", "x"].map((id) => [id, Roles.h2hDots(id)])),
    cases: cases.map((c) => ({ ...c, got: Roles.h2hKind(c.challenger, c.defender), cls: Roles.h2hClass(c.challenger, c.defender), scored: Roles.h2hScored(c.challenger, c.defender) })),
  };
}

/** gain_rounds.json beside the core (the gain of every round, crowned or not, with its yardstick), or null. */
function gainRounds() {
  const file = join(dirname(path), "gain_rounds.json");
  return existsSync(file) ? JSON.parse(readFileSync(file, "utf8")) : null;
}

/** The round index of round n beside the core, or null. */
function roundIndex(n) {
  const file = join(dirname(path), "rv", `r${String(n).padStart(6, "0")}.json`);
  return existsSync(file) ? JSON.parse(readFileSync(file, "utf8")) : null;
}

function rvSummaries() {
  const out = {};
  for (const n of rvRounds) {
    const ix = roundIndex(n);
    if (!ix) continue;
    out[String(n)] = (Array.isArray(ix.challengers) ? ix.challengers : []).map((ch) => {
      const mine = Roles.h2hSummary(ix.questions, ch.letters);
      const who = ch.role === "winner" ? "the winner" : "the entry"; // kept in the dump for readers; the sentence no longer names it
      return { uid: ch.uid, role: ch.role, summary: ch.summary ?? null, mine, identical: ix.identical ?? null, excess: R.gainExcess(mine.points, ix.identical), sentence: R.gainSentence(mine, ix.identical), who };
    });
  }
  return out;
}

/** answerStatus on a fixed set of answers, so page tests can reuse the words: every outcome and flag, every ruled pass of
 *  core.judge.form_rulings, one question of each key-check list, and the owner's case (round 186, gen:2410, both answers
 *  of the defending model, from the round index beside the core when it has that row). */
function answerCases(checks) {
  const latest = Number.isFinite(core?.meta?.latest_round) ? core.meta.latest_round : 0;
  const base = { qid: "gen:0", round: latest, role: "defender", sample: 0 };
  const inputs = [
    { ...base, outcome: "P", answer: "7", differs: false },
    { ...base, outcome: "P", answer: "7", differs: true },
    { ...base, outcome: "P", answer: null, differs: false },
    { ...base, outcome: "F", answer: "8", looksRight: false },
    { ...base, outcome: "F", answer: "7", looksRight: true },
    { ...base, outcome: "C", answer: null },
    { ...base, outcome: "C", answer: "7", looksRight: true },
    { ...base, outcome: "E", answer: null },
    { ...base, outcome: "-", answer: null },
    { ...base, answer: null },
  ];
  const rulings = Array.isArray(core?.judge?.form_rulings) ? core.judge.form_rulings : [];
  for (const f of rulings) inputs.push({ qid: f.qid, round: f.round, role: f.role, sample: f.sample, outcome: "P", answer: f.answer, differs: true });
  for (const id of Object.keys(R.KEY_LISTS)) {
    const row = checks[id].find((r) => r.ruling);
    if (row) inputs.push({ qid: row.qid, round: latest, role: "head", sample: 0, outcome: "F", answer: row.consensus_answer ?? null });
  }
  const q = (roundIndex(186)?.questions || []).find((x) => x.qid === "gen:2410");
  for (const [s, a] of (q?.da || []).entries()) inputs.push({ qid: q.qid, round: 186, role: "head", sample: s, outcome: q.d[s], answer: a.a ?? null, differs: a.differs === true, looksRight: a.looks_right === true });
  return inputs.map((input) => ({ input, status: R.answerStatus(core, input), ruling: R.formRuling(core, input) }));
}

/** questionState of every question the key checks list (the consensus rows and every ruled question). */
function questionStates(rows) {
  return Object.fromEntries(rows.filter((r) => typeof r.qid === "string").map((r) => [r.qid, R.questionState(core, r.qid)]));
}

const keyChecks = R.keyChecks(core);
const out = {
  roundNews: R.roundNews(core),
  outcome: R.roundOutcome(core),
  answers: R.answers(core),
  problems: R.problems(core),
  boardRows: R.boardRows(core),
  entriesToCheck: R.entriesToCheck(core),
  pageLeads: Object.fromEntries(R.PAGES.map((p) => [p, R.pageLead(core, p)])),
  luck: R.luck(core),
  swaps: R.swaps(core),
  keyChecks,
  KEY_LISTS: R.KEY_LISTS,
  questionStates: questionStates(keyChecks.rows),
  answerStatus: answerCases(keyChecks),
  brokenReading: R.brokenReading(core),
  brokenOverTime: R.brokenOverTime(core),
  keyHistory: R.keyHistory(core),
  fileReviews: R.fileReviews(core),
  rounds: Object.fromEntries(rounds.map((n) => [String(n), R.roundNews(core, n)])),
  outcomes: Object.fromEntries(coreRounds.map((r) => [String(r.round), R.roundOutcome(core, r.round)])),
  fates: Object.fromEntries(coreRounds.map((r) => [String(r.round), R.fateWords(r)])),
  roles: rolesTable(),
  rv: rvSummaries(),
  gainOverTime: R.gainOverTime(gainRounds()),
};
out.errors = R.readingErrors();
process.stdout.write(JSON.stringify(out, null, 2) + "\n");
