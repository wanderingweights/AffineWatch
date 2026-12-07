// rvdata.js - the data of the round page: one round's question index and what changed since it closed, loaded once and
// cached; the view of one challenger as a pure function; the filters of its two lists; the page's address (#rv?...) and the
// old record addresses it replaces. No DOM here except fetch.
//
//   loadRound(round, buildId?) -> Promise<{ index, now }>   index: data/rv/r000NNN.json as loaded (a RoundIndex; fields at
//                                 their default value may be left out); now: data/questions_now.json or null. Rejects with
//                                 err.missing = true when the round has no index. The index is cached by round; `now` by build.
//   roundData(round)  -> null | { status: "loading" | "ok" | "missing" | "error", index?, now? }   what is known right now
//   viewOf(index, now, core, uid) -> {
//     challenger, uid, winner,             the RvChallenger compared (uid, else the index's default), whether it is the
//     file,                                winner, and the compared challenger's own training file: the winner's (the
//                                          index's); null for any other entry
//     items,                               every question of the test in draw order: { id, q, cls, letter, easy, inTest, groups,
//                                          dm ("2" | "1" | "0": the defending model's answers that passed), cv ("1" | "0": the
//                                          challenger passed), topic, verdict (keyChecks list), before (a BEFORE_RANGES id) }
//     others,                              the file's questions that are not in this test (inTest false, group "file")
//     summary, computed, differs           head to head as shown (the file's when the page's own count differs), the page's
//                                          count (roles.h2hSummary) and whether the two differ
//     groups,                              the group rows that apply, in order: { id, label, fold: null | "source" | "topic" }
//     counts,                              group id -> { gained, lost, split_pass, split_fail, both_pass, both_fail, n }
//     easy,                                { n, challenger, defender: [passes of each sample] }: the easy-check questions
//     pass,                                { defender: [share per sample], challenger: share } on the scored questions
//     answersRead, labels                  final answers were read; the names of the sources and topics
//     trained                              times trained before: { has (some question was), counts (the page's count of each
//                                          bucket 0, 1, 2, 3+ over the scored questions), buckets, file, any (trainedOf),
//                                          differs }
//   }
//                                        an item also carries tbn (its trained_before), tb (0..3, its bucket; null for a
//                                        question of the winner's own file when the winner is compared: that is shown apart, and
//                                        its bucket is tbFile) and tlast (the crown round of the last merged file that trained
//                                        on it, or null)
//   FIRST_MIN, isNever(x, firstMin), firstOf(rv, firstMin)   first-time passes (index version 7): a scored question with at
//                                        least 16 earlier recorded attempts by any model ("16"; "4"; "any": at least one) and no
//                                        pass among them is never solved; a first-time pass is one passed in this round, by
//                                        the challenger, or by the defending model (either answer). firstOf -> null without the
//                                        data | { never, ch, chTried, dm, dmPassed, dmTried, luck }: the counts and what they are
//                                        of; luck: the sum of the questions' p_first, when the index gives it for all of them
//                                        an item also carries tried and passedBefore (every earlier answer by any model)
//   trainedOf(challenger) -> null | { buckets: [{ times, n, def, ch, ctl, gain, se, lift, liftSe, paired }] for times 0..3,
//                                        file, any }   the pass rates by times trained before as the index gives them (def, ch,
//                                        ctl: { value, lo, hi, n } or null; ctl is the defending model before the questions'
//                                        first training, over other questions than def; paired: { n, before, now, challenger,
//                                        challengerN }: the defending model before and now, and the challenger, over the
//                                        questions with a record before, with now - before = lift; firstMet: questions the
//                                        defending model met for the first time); a bucket the index leaves out has n 0;
//                                        file: the winner's own questions (times -1); any: every question trained on at least
//                                        once, its own file left out (times -3); each null when the index has none
//   TB_VALUES                            the "Trained on before" filter: never | once | twice | three times or more
//   GROUP_LABEL, groupLabel(id, rv?)     the names of the count's group rows
//   beforeOf(q), BEFORE_RANGES           "Model correct before": the defending model's record on a question in earlier rounds
//   qGroups(rv), rGroups(rv)             the chip groups of the questions list and of the training records list: [{ id, label,
//                                        and?, values: [{ id, label }], get(x) | has(x, value) }]; inside a group the chips
//                                        combine with OR (AND for the group marked `and`), across groups with AND
//   passes(x, sel, groups, skip?)        whether an item passes every group's selection (but those in `skip`)
//   chipCounts(xs, sel, groups)          group id -> value id -> how many items it would show under the other active filters
//   CLASS_ANSWERS, classOfView(view)     the six classes as answer filters ({ dm, ch }), and the class a view's filters name
//   parseView(hash) -> view              #rv?vs=702&dm=0&ch=1&is=file&tb=1&also=1&q=dapo:12788&s=2&row=85&think=1&find=x&sort=weight
//                                        &f.reward=1; the old g=<group> and c=<class> are read as the filters they name
//   viewHash(view) -> "#rv?..." | ""     defaults left out; "" for the default view; a view given with g or c is written in the
//                                        filters they name
//   legacyView(hash) -> null | { round, view }   #entry?round=R&uid=U&kind=K&q=Q and #examples?round=R&kind=train&q=Q&row=N
//                                        in the terms of the round page (other old filters are dropped)
//
// The view: { vs: uid | null, q, s (0-based sample), row (a row number of the winner's file), think, find, sort, also, easy,
// and the filters of the questions dm, ch, src, topic, is, verdict, before, tb, fp, and of the training records f: { reward, kind,
// test, dm, ch, src, topic, before } (each a list of value ids) }. `row` in the address is the row's own number in the file
// (the number its lane shows), so an old training-row link maps to it without the data.

import { h2hClass, h2hScored, h2hSummary, H2H } from "./roles.js";
import { keyChecks } from "./readings.js";

export const CLASS_IDS = H2H.map((c) => c.id);
export const SORTS = ["result", "weight", "order", "easiest", "hardest"];
export const SOURCES = ["miner", "original", "screened"];

export const GROUP_LABEL = {
  file: "Own training questions",
  keyin: "Key in own training file",
  disagree: "Model disagrees with the key",
  broken: "Later removed as broken",
  cut: "Ran out of length",
  form: "Passed in another form",
  answer_guess: "Guessed the answer",
  judged: "Wrong key or unclear, both judges",
  easy: "Easy-check questions",
};
const SOURCE_LABEL = { miner: "Miner-submitted", original: "Original pool", screened: "Screened imports" };
const ROW_GROUPS = ["file", "keyin", "disagree", "broken", "cut", "form", "answer_guess", "judged"];

const isNum = (v) => typeof v === "number" && Number.isFinite(v);
const arr = (v) => (Array.isArray(v) ? v : []);
const obj = (v) => (v && typeof v === "object" && !Array.isArray(v) ? v : {});
const pad6 = (r) => String(r).padStart(6, "0");

/* ---------------------------------------------------------------- loading */

const indexes = new Map(); // round -> { status, index?, promise }
let nowCache = { key: null, value: null, promise: null };

function fetchJson(path) {
  return fetch(path, { cache: "no-cache" }).then((res) => {
    if (res.status === 404) {
      const err = new Error(`${path} is not in the data`);
      err.missing = true;
      throw err;
    }
    if (!res.ok) throw new Error(`${path} returned ${res.status}`);
    return res.json();
  });
}

/** questions_now.json of this build; a newer build fetches it again and keeps the old one until the new one is in */
function loadNow(buildId) {
  const key = buildId || "";
  if (nowCache.key === key && (nowCache.value || nowCache.promise)) return nowCache.promise || Promise.resolve(nowCache.value);
  const keep = nowCache.value;
  const p = fetchJson("data/questions_now.json")
    .then((v) => (v && typeof v === "object" ? v : null))
    .catch(() => keep);
  nowCache = { key, value: keep, promise: p };
  p.then((v) => {
    if (nowCache.promise === p) nowCache = { key, value: v, promise: null };
  });
  return p;
}

export function loadRound(round, buildId = "") {
  let rec = indexes.get(round);
  if (!rec || rec.status === "error") {
    rec = { status: "loading", index: null, promise: null };
    rec.promise = fetchJson(`data/rv/r${pad6(round)}.json`).then(
      (index) => {
        rec.status = "ok";
        rec.index = index && typeof index === "object" ? index : {};
        return rec.index;
      },
      (err) => {
        rec.status = err && err.missing ? "missing" : "error";
        throw err;
      }
    );
    indexes.set(round, rec);
  }
  return Promise.all([rec.promise, loadNow(buildId)]).then(([index, now]) => ({ index, now }));
}

export function roundData(round) {
  const rec = indexes.get(round);
  if (!rec) return null;
  return { status: rec.status, index: rec.index, now: nowCache.value };
}

/* ---------------------------------------------------------------- the view of one challenger */

const judgedCache = new WeakMap(); // core -> { judged: Set | null, verdict: Map<qid, list id> } from readings.keyChecks

function judgesOf(core) {
  if (!core || typeof core !== "object") return { judged: null, verdict: new Map() };
  if (!judgedCache.has(core)) {
    const kc = keyChecks(core);
    const verdict = new Map();
    for (const id of VERDICTS) for (const r of arr(kc[id])) if (r && typeof r.qid === "string" && !verdict.has(r.qid)) verdict.set(r.qid, id);
    judgedCache.set(core, { judged: kc.rulings ? new Set([...arr(kc.wrong), ...arr(kc.unclear)].map((r) => r.qid)) : null, verdict });
  }
  return judgedCache.get(core);
}

const VERDICTS = ["wrong", "unclear", "unsettled", "blind", "pending"];

/** the rows of the winner's file on a question: its own rows (a prompt of the file), else none */
export const fileRows = (q) => arr(q && q.file && q.file.rows);
export const keyRows = (q) => arr(q && q.file && q.file.key_in_rows);

/** "Model correct before": the defending model's record on a question in earlier rounds of the window, from `before`
 *  ([passes, answers]; a question of the winner's file that is not in this test may not carry it yet): { passes, answers,
 *  share, range } with range "low" (under 20%) | "mid" | "high" (80% and over), or null when there is no history */
export function beforeOf(q) {
  const b = arr(q && q.before);
  const [passes, answers] = [b[0], b[1]];
  if (!isNum(passes) || !isNum(answers) || answers <= 0) return null;
  const share = passes / answers;
  return { passes, answers, share, range: share < 0.2 ? "low" : share < 0.8 ? "mid" : "high" };
}

export const BEFORE_RANGES = [
  { id: "low", label: "0 to 20%" },
  { id: "mid", label: "20 to 80%" },
  { id: "high", label: "80 to 100%" },
  { id: "none", label: "no history" },
];

/** the answers read for a question: the defending model's samples, then the challenger's */
function answersOf(q, uid) {
  const out = arr(q.da).filter((a) => a && typeof a === "object");
  const c = uid !== null ? obj(q.ca)[uid] : null;
  if (c && typeof c === "object") out.push(c);
  return out;
}

/** whether the round's answers were read for guesses (index.guess_read): the defending model's, and the challenger's
 *  when it has answers of its own; else no question is in "guessed the answer" and the group is absent */
function guessedIn(ix, c) {
  const read = arr(ix.guess_read);
  if (!read.includes("head")) return false;
  if (!c || !arr(ix.questions).some((q) => q && obj(q.ca)[String(c.uid)])) return true;
  return read.includes(c.role === "winner" ? "winner" : `entry-u${c.uid}`);
}

function groupsOf(q, letter, uid, s) {
  const g = [];
  if (s.file) {
    if (fileRows(q).length) g.push("file");
    else if (keyRows(q).length) g.push("keyin");
  }
  if (s.disagree.has(q.qid)) g.push("disagree");
  if (Object.prototype.hasOwnProperty.call(s.broken, q.qid)) g.push("broken");
  if (String(q.d || "").includes("C") || letter === "C") g.push("cut");
  const ans = answersOf(q, uid);
  if (ans.some((a) => a.differs === true)) g.push("form");
  if (s.guessed && ans.some((a) => a.guess_answer === true)) g.push("answer_guess");
  if (s.judged && s.judged.has(q.qid)) g.push("judged");
  if (SOURCES.includes(q.group)) g.push(`src-${q.group}`);
  const t = s.topic(q.qid);
  if (t) g.push(`topic-${t}`);
  if (q.easy) g.push("easy");
  return g;
}

const emptyCounts = () => ({ gained: 0, lost: 0, split_pass: 0, split_fail: 0, both_pass: 0, both_fail: 0, n: 0 });

/** the page's count against the file's: the same counts, and points within a rounding error */
function sameSummary(a, b) {
  if (!a || !b || a.n !== b.n) return false;
  const ka = obj(a.counts);
  const kb = obj(b.counts);
  for (const k of ["gained", "lost", "both_pass", "both_fail", "split", "split_pass", "split_fail"]) if ((ka[k] ?? 0) !== (kb[k] ?? 0)) return false;
  const pa = obj(a.points);
  const pb = obj(b.points);
  for (const k of CLASS_IDS) if (Math.abs((pa[k] ?? 0) - (pb[k] ?? 0)) > 1e-9) return false;
  return Math.abs((a.gain ?? 0) - (b.gain ?? 0)) <= 1e-9;
}

/** a summary as the file gives it, with every field present */
function fileSummary(s) {
  if (!s || typeof s !== "object") return null;
  const k = obj(s.counts);
  const p = obj(s.points);
  const counts = { gained: 0, lost: 0, both_pass: 0, both_fail: 0, split: 0, split_pass: 0, split_fail: 0 };
  for (const key of Object.keys(counts)) if (isNum(k[key])) counts[key] = k[key];
  const n = isNum(s.n) ? s.n : 0;
  const points = Object.fromEntries(CLASS_IDS.map((c) => [c, n > 0 ? (isNum(p[c]) ? p[c] : 0) : null]));
  return { n, counts, points, gain: n > 0 ? (isNum(s.gain) ? s.gain : 0) : null };
}

export function viewOf(index, now, core, uid) {
  const ix = obj(index);
  const chs = arr(ix.challengers).filter((c) => c && isNum(c.uid));
  const challenger = chs.find((c) => c.uid === uid) || chs.find((c) => c.uid === ix.default_uid) || null;
  const cuid = challenger ? String(challenger.uid) : null;
  const letters = challenger && typeof challenger.letters === "string" ? challenger.letters : "";
  const winner = Boolean(challenger && challenger.role === "winner");
  const file = winner && ix.file && typeof ix.file === "object" ? ix.file : null;
  const qs = arr(ix.questions).filter((q) => q && typeof q === "object" && typeof q.qid === "string");
  const n = obj(now);
  const topics = n.topics && typeof n.topics === "object" ? n.topics : null;
  const order = arr(topics && topics.order);
  const tq = obj(topics && topics.q);
  const sets = {
    file: Boolean(file),
    disagree: new Set(arr(core && core.consensus_wrong).map((r) => r && r.qid)),
    broken: obj(n.broken),
    judged: judgesOf(core).judged,
    topic: (id) => (isNum(tq[id]) && order[tq[id]] ? order[tq[id]] : null),
    verdict: judgesOf(core).verdict,
    guessed: guessedIn(ix, challenger),
  };

  const counts = {};
  const own = Boolean(file); // compared with the winner, its own file's questions are its fresh training: shown apart, in no bucket
  const bump = (g, cls) => {
    const c = counts[g] || (counts[g] = emptyCounts());
    c[cls] += 1;
    c.n += 1;
  };
  let read = false;
  const easy = { n: 0, challenger: 0, defender: [] };
  const items = qs.map((q) => {
    const letter = isNum(q.pos) && q.pos >= 0 && q.pos < letters.length ? letters[q.pos] : "";
    const d = typeof q.d === "string" ? q.d : "";
    const isEasy = q.easy === true;
    const cls = !isEasy && challenger && h2hScored(letter, d) ? h2hClass(letter, d) : null;
    const groups = groupsOf(q, letter, cuid, sets);
    if (cls) for (const g of groups) bump(g, cls);
    if (arr(q.da).length || (cuid !== null && obj(q.ca)[cuid])) read = true;
    if (isEasy) {
      easy.n += 1;
      if (letter === "P") easy.challenger += 1;
      [...d].forEach((x, i) => (easy.defender[i] = (easy.defender[i] || 0) + (x === "P" ? 1 : 0)));
    }
    const tbn = timesTrained(q);
    const mine = own && fileRows(q).length > 0;
    const tlast = isNum(q.trained_last) ? q.trained_last : null;
    return { id: q.qid, q, cls, letter, easy: isEasy, inTest: true, groups, tbn, tb: mine ? null : Math.min(tbn, 3), tbFile: mine ? Math.min(tbn, 3) : null, tlast, tried: count(q.tried_before), passedBefore: count(q.passed_before), ...answersOfItem(d, letter), ...aboutQuestion(q.qid, q, sets) };
  });
  const others = file
    ? arr(file.others)
        .filter((o) => o && typeof o === "object")
        .map((o, i) => ({ id: o.qid || `row:${arr(o.rows)[0]?.row ?? i}`, q: { ...o, inTest: false }, cls: null, letter: "", easy: false, inTest: false, groups: ["file"], dm: null, cv: null, tbn: 0, tb: null, tbFile: null, tlast: null, tried: 0, passedBefore: 0, ...aboutQuestion(o.qid, o, sets) }))
    : [];

  const computed = challenger ? h2hSummary(qs, letters) : null;
  const given = challenger ? fileSummary(challenger.summary) : null;
  const differs = Boolean(computed && given && !sameSummary(computed, given));
  const has = (id) => counts[id] && counts[id].n > 0;
  const groups = ROW_GROUPS.filter((id) => {
    if (!has(id)) return false;
    if (id === "form" || id === "answer_guess") return read;
    return true;
  }).map((id) => ({ id, label: GROUP_LABEL[id], fold: null }));
  const labels = { ...SOURCE_LABEL, ...obj(core && core.meta && core.meta.group_labels) };
  for (const s of SOURCES) if (has(`src-${s}`)) groups.push({ id: `src-${s}`, label: labels[s], fold: "source" });
  const names = obj(topics && topics.labels);
  for (const t of order) if (has(`topic-${t}`)) groups.push({ id: `topic-${t}`, label: names[t] || String(t).replace(/_/g, " "), fold: "topic" });

  const scored = items.filter((x) => !x.easy);
  const share = (pass, of) => (of > 0 ? pass / of : null);
  const tbCounts = [0, 0, 0, 0];
  for (const x of scored) if (x.tb !== null) tbCounts[x.tb] += 1;
  const tr = trainedOf(challenger);
  const cPass = scored.filter((x) => x.letter === "P").length;
  const cTried = scored.filter((x) => x.letter && x.letter !== "-").length;
  return {
    challenger,
    uid: challenger ? challenger.uid : null,
    winner,
    file,
    items,
    others,
    summary: differs ? given : computed,
    computed,
    differs,
    groups,
    counts,
    easy,
    pass: { defender: arr(ix.defender_pass).filter(isNum), challenger: share(cPass, cTried) },
    answersRead: read,
    labels: { sources: labels, topics: names, order },
    first: { has: items.some((x) => x.tried > 0) },
    trained: {
      has: items.some((x) => x.tbn > 0),
      counts: tbCounts,
      buckets: tr ? tr.buckets : null,
      file: tr ? tr.file : null,
      any: tr ? tr.any : null,
      differs: Boolean(tr && tr.buckets.some((b, i) => b.n !== tbCounts[i])),
    },
  };
}

/** a count the index leaves out when it is 0 */
const count = (v) => (isNum(v) && v > 0 ? Math.floor(v) : 0);

/* ---- first-time passes ---- */

/** the switch of first-time passes: "16" (the default: fewer attempts leave too much room for luck), "4" or "any", as
 *  the least number of earlier attempts, none passed, that make a question never solved */
export const FIRST_MIN = { 16: 16, 4: 4, any: 1 };

/** never solved before this round: at least FIRST_MIN[firstMin] earlier attempts by any model, none of them a pass */
export function isNever(x, firstMin = "16") {
  return Boolean(x && x.inTest && !x.easy && x.tried >= (FIRST_MIN[firstMin] || 16) && x.passedBefore === 0);
}

const attempts = (letters) => [...String(letters || "")].filter((l) => l === "P" || l === "F" || l === "C").length; // an error or no answer is no attempt

export function firstOf(rv, firstMin = "16") {
  if (!rv || !rv.first || !rv.first.has) return null;
  const never = rv.items.filter((x) => isNever(x, firstMin));
  const d = (x) => String(x.q.d || "");
  // luck for this challenger: each never-solved question it answered has a chance of a first pass per answer (p_first,
  // when the index gives it); their sum is what a model no better than the defending one passes by luck
  const answered = never.filter((x) => attempts(x.letter));
  const chance = answered.filter((x) => isNum(x.q.p_first));
  return {
    luck: answered.length && chance.length === answered.length ? chance.reduce((a, x) => a + x.q.p_first, 0) : null,
    never: never.length,
    ch: never.filter((x) => x.letter === "P").length,
    chTried: never.filter((x) => attempts(x.letter)).length,
    dm: never.filter((x) => d(x).includes("P")).length,
    dmPassed: never.reduce((a, x) => a + [...d(x)].filter((l) => l === "P").length, 0),
    dmTried: never.reduce((a, x) => a + attempts(d(x)), 0),
  };
}

/** how many crowned files merged into the defending model before this round trained on a question (0 when not given) */
const timesTrained = (q) => (isNum(q.trained_before) && q.trained_before > 0 ? Math.floor(q.trained_before) : 0);

const rateOf = (r) => (r && typeof r === "object" && isNum(r.value) ? { value: r.value, lo: isNum(r.lo) ? r.lo : r.value, hi: isNum(r.hi) ? r.hi : r.value, n: isNum(r.n) ? r.n : 0 } : null);

/** the defending model's mean pass share before the questions' first training and now, over exactly the questions that have
 *  both (index version 6), or null */
function pairedOf(p) {
  const o = obj(p);
  if (!(isNum(o.n) && o.n > 0 && isNum(o.before) && isNum(o.now))) return null;
  return { n: o.n, before: o.before, now: o.now, challenger: isNum(o.challenger) ? o.challenger : null, challengerN: isNum(o.challenger_n) ? o.challenger_n : o.n };
}

function bucketOf(b, times) {
  const o = obj(b);
  return {
    times,
    n: isNum(o.n) ? o.n : 0,
    def: rateOf(o.defender_rate),
    ch: rateOf(o.challenger_rate),
    ctl: rateOf(o.before_rate),
    gain: isNum(o.gain) ? o.gain : null,
    se: isNum(o.gain_se) ? o.gain_se : null,
    lift: isNum(o.lift) ? o.lift : null,
    liftSe: isNum(o.lift_se) ? o.lift_se : null,
    paired: pairedOf(o.paired),
    firstMet: isNum(o.first_met) ? o.first_met : null,
  };
}

export function trainedOf(challenger) {
  const raw = arr(challenger && challenger.trained).filter((b) => b && typeof b === "object" && isNum(b.times));
  if (!raw.length) return null;
  const buckets = [0, 1, 2, 3].map((t) => bucketOf(raw.find((b) => b.times === t), t));
  const tf = challenger.trained_file && typeof challenger.trained_file === "object" ? bucketOf(challenger.trained_file, -1) : null;
  const ta = challenger.trained_any && typeof challenger.trained_any === "object" ? bucketOf(challenger.trained_any, -3) : null;
  return { buckets, file: tf && tf.n > 0 ? tf : null, any: ta && ta.n > 0 ? ta : null };
}

/** the defending model's answers that passed ("2" | "1" | "0") and whether the challenger's did ("1" | "0"); null without them */
function answersOfItem(d, letter) {
  const answered = [...d].filter((l) => l !== "-");
  return { dm: answered.length ? String(answered.filter((l) => l === "P").length) : null, cv: letter && letter !== "-" ? (letter === "P" ? "1" : "0") : null };
}

function aboutQuestion(qid, q, sets) {
  const b = beforeOf(q);
  return { topic: typeof qid === "string" ? sets.topic(qid) : null, verdict: (typeof qid === "string" && sets.verdict.get(qid)) || null, before: b ? b.range : "none" };
}

export function groupLabel(id, view = null) {
  if (GROUP_LABEL[id]) return GROUP_LABEL[id];
  const g = view && view.groups.find((x) => x.id === id);
  return g ? g.label : String(id);
}

/* ---------------------------------------------------------------- the filters of the two lists */

const DM_VALUES = [
  { id: "2", label: "both right" },
  { id: "1", label: "one right" },
  { id: "0", label: "both wrong" },
];
const CH_VALUES = [
  { id: "1", label: "right" },
  { id: "0", label: "wrong" },
];
const IS_VALUES = [
  { id: "file", label: "own training questions" },
  { id: "keyin", label: "key in own training file" },
  { id: "disagree", label: "model disagrees with the key" },
  { id: "broken", label: "later removed as broken" },
  { id: "cut", label: "ran out of length" },
  { id: "form", label: "passed in another form" },
  { id: "answer_guess", label: "guessed the answer" },
];
export const TB_VALUES = [
  { id: "0", label: "never" },
  { id: "1", label: "once" },
  { id: "2", label: "twice" },
  { id: "3", label: "three times or more" },
];
const VERDICT_VALUES = [
  { id: "wrong", label: "wrong key" },
  { id: "unclear", label: "unclear question" },
  { id: "unsettled", label: "judges disagree" },
  { id: "blind", label: "key is right" },
  { id: "pending", label: "not checked" },
];

/** the six classes of the count as the answer filters they are */
export const CLASS_ANSWERS = {
  gained: { dm: "0", ch: "1" },
  lost: { dm: "2", ch: "0" },
  split_pass: { dm: "1", ch: "1" },
  split_fail: { dm: "1", ch: "0" },
  both_pass: { dm: "2", ch: "1" },
  both_fail: { dm: "0", ch: "0" },
};

/** "Head to head": four presets of the two answer groups (they set those two groups: one state) */
export const PRESETS = [
  { id: "gained", label: "won" },
  { id: "lost", label: "lost" },
  { id: "both_pass", label: "same, both passed" },
  { id: "both_fail", label: "same, both failed" },
];

function sourceValues(rv) {
  const names = { ...SOURCE_LABEL, ...obj(rv && rv.labels && rv.labels.sources) };
  return SOURCES.map((id) => ({ id, label: names[id] }));
}

function topicValues(rv) {
  const order = arr(rv && rv.labels && rv.labels.order);
  const names = obj(rv && rv.labels && rv.labels.topics);
  return order.map((id) => ({ id, label: names[id] || String(id).replace(/_/g, " ") }));
}

/** the chip group "Solved before": never solved (by the switch's rule), and a first-time pass by either model */
function fpValues(firstMin) {
  return [
    { id: "never", label: firstMin === "any" ? "never solved (any attempts)" : `never solved (${FIRST_MIN[firstMin] || 16} or more attempts)` },
    { id: "ch", label: "first-time pass by the challenger" },
    { id: "dm", label: "first-time pass by the defending model" },
  ];
}

function fpHas(x, v, firstMin) {
  if (!isNever(x, firstMin)) return false;
  if (v === "ch") return x.letter === "P";
  if (v === "dm") return String(x.q.d || "").includes("P");
  return v === "never";
}

/** the chip groups of the questions list (opts.firstMin: the switch of first-time passes, "16" | "4" | "any") */
export function qGroups(rv, opts = {}) {
  const firstMin = FIRST_MIN[opts.firstMin] ? String(opts.firstMin) : "16";
  return [
    { id: "dm", label: "Defending model", values: DM_VALUES, get: (x) => x.dm },
    { id: "ch", label: "Challenger", values: CH_VALUES, get: (x) => x.cv },
    { id: "src", label: "Source", values: sourceValues(rv), get: (x) => x.q.group },
    { id: "topic", label: "Topic", values: topicValues(rv), get: (x) => x.topic },
    { id: "is", label: "Question", and: true, values: IS_VALUES, has: (x, v) => x.groups.includes(v) },
    { id: "verdict", label: "Judges’ verdict", values: VERDICT_VALUES, get: (x) => x.verdict },
    { id: "before", label: "Model correct before", values: BEFORE_RANGES, get: (x) => x.before },
    // the winner's own file's questions are in no count of "Trained on before" but their own, which they join when the
    // filter "in the winner's training file" is on (a cell of the own file is that filter and its count)
    ...(rv && rv.trained && rv.trained.has ? [{ id: "tb", label: "Trained on before", values: TB_VALUES, get: (x, sel) => (isNum(x.tb) ? String(x.tb) : isNum(x.tbFile) && sel && arr(sel.is).includes("file") ? String(x.tbFile) : null) }] : []),
    ...(rv && rv.first && rv.first.has ? [{ id: "fp", label: "Solved before", and: true, values: fpValues(firstMin), has: (x, v) => fpHas(x, v, firstMin) }] : []),
  ];
}

/** the chip groups of the training records list (a record: { x, reward, kind, inTest }) */
export function rGroups(rv) {
  return [
    { id: "reward", label: "Reward", values: [{ id: "1", label: "rewarded" }, { id: "0", label: "penalised" }], get: (r) => r.reward },
    { id: "kind", label: "Row kind", values: [{ id: "paired", label: "sampled and scored" }, { id: "copy", label: "an answer to copy" }], get: (r) => r.kind },
    { id: "test", label: "In this test", values: [{ id: "1", label: "yes" }, { id: "0", label: "no" }], get: (r) => (r.inTest ? "1" : "0") },
    { id: "dm", label: "Defending model, this round", values: DM_VALUES, get: (r) => r.x.dm },
    { id: "ch", label: "Challenger", values: CH_VALUES, get: (r) => r.x.cv },
    { id: "src", label: "Source", values: sourceValues(rv), get: (r) => r.x.q.group },
    { id: "topic", label: "Topic", values: topicValues(rv), get: (r) => r.x.topic },
    { id: "before", label: "Model correct before", values: BEFORE_RANGES, get: (r) => r.x.before },
  ];
}

function passesGroup(x, g, picked, sel) {
  if (!picked || !picked.length) return true;
  return g.and ? picked.every((v) => g.has(x, v)) : picked.includes(g.get(x, sel));
}

export function passes(x, sel, groups, skip = []) {
  for (const g of groups) if (!skip.includes(g.id) && !passesGroup(x, g, sel[g.id], sel)) return false;
  return true;
}

export function chipCounts(xs, sel, groups) {
  const out = {};
  for (const g of groups) {
    const c = (out[g.id] = {});
    for (const v of g.values) c[v.id] = 0;
    for (const x of xs) {
      if (!passes(x, sel, groups, [g.id])) continue;
      if (g.and) {
        if (!passesGroup(x, g, sel[g.id], sel)) continue;
        for (const v of g.values) if (g.has(x, v.id)) c[v.id] += 1;
      } else {
        const v = g.get(x, sel);
        if (v !== null && v !== undefined && v in c) c[v] += 1;
      }
    }
  }
  return out;
}

/** the class a view's answer filters name (exactly one value in each of the two groups), or null */
export function classOfView(v) {
  if (!v || arr(v.dm).length !== 1 || arr(v.ch).length !== 1) return null;
  return Object.keys(CLASS_ANSWERS).find((c) => CLASS_ANSWERS[c].dm === v.dm[0] && CLASS_ANSWERS[c].ch === v.ch[0]) || null;
}

/* ---------------------------------------------------------------- the address */

const Q_KEYS = ["dm", "ch", "src", "topic", "is", "verdict", "before", "tb", "fp"];
const R_KEYS = ["reward", "kind", "test", "dm", "ch", "src", "topic", "before"];
const ALLOWED = {
  dm: /^[012]$/,
  ch: /^[01]$/,
  src: /^(miner|original|screened)$/,
  topic: /^[a-z0-9_]+$/,
  is: /^(file|keyin|disagree|broken|cut|form|answer_guess)$/,
  verdict: /^(wrong|unclear|unsettled|blind|pending)$/,
  before: /^(low|mid|high|none)$/,
  tb: /^[0-3]$/,
  fp: /^(never|ch|dm)$/,
  reward: /^[01]$/,
  kind: /^(paired|copy)$/,
  test: /^[01]$/,
};

export function defaultView() {
  const v = { vs: null, q: null, s: 0, row: null, think: false, find: "", sort: "result", also: false, easy: false, f: {} };
  for (const k of Q_KEYS) v[k] = [];
  for (const k of R_KEYS) v.f[k] = [];
  return v;
}

const listOf = (raw, re) => [...new Set(String(raw || "").split(",").map((t) => t.trim()).filter((t) => re.test(t)))];

/** the filters an old group (g=) or class (c=) names, put into a view */
function applyOld(v, g, c) {
  if (g === "easy") v.easy = true;
  else if (g === "judged") v.verdict = [...new Set([...v.verdict, "wrong", "unclear"])];
  else if (g && g.startsWith("src-") && ALLOWED.src.test(g.slice(4))) v.src = [...new Set([...v.src, g.slice(4)])];
  else if (g && g.startsWith("topic-") && ALLOWED.topic.test(g.slice(6))) v.topic = [...new Set([...v.topic, g.slice(6)])];
  else if (g && ALLOWED.is.test(g)) v.is = [...new Set([...v.is, g])];
  const a = c && CLASS_ANSWERS[c];
  if (a) {
    v.dm = [a.dm];
    v.ch = [a.ch];
  }
  return v;
}

/** a #rv?... hash as a view; anything it does not name, or names wrongly, keeps its default */
export function parseView(hash) {
  const v = defaultView();
  const m = /^#rv(?:\?(.*))?$/.exec(hash || "");
  if (!m) return v;
  const p = new URLSearchParams(m[1] || "");
  const int = (k) => (/^\d+$/.test(p.get(k) || "") ? Number(p.get(k)) : null);
  v.vs = int("vs");
  for (const k of Q_KEYS) v[k] = listOf(p.get(k), ALLOWED[k]);
  for (const k of R_KEYS) v.f[k] = listOf(p.get(`f.${k}`), ALLOWED[k]);
  applyOld(v, p.get("g"), p.get("c"));
  v.easy = v.easy || p.get("easy") === "1";
  v.also = p.get("also") === "1";
  v.q = (p.get("q") || "").trim() || null;
  const s = int("s");
  v.s = s !== null && s >= 1 ? s - 1 : 0;
  v.row = int("row");
  v.think = p.get("think") === "1";
  v.find = p.get("find") || "";
  v.sort = SORTS.includes(p.get("sort")) ? p.get("sort") : "result";
  return v;
}

const enc = (v) => encodeURIComponent(String(v)).replace(/%3A/gi, ":").replace(/%2F/gi, "/").replace(/%2C/gi, ",");

/** a view (or a link target that names a group g and a class c) with every filter as a list */
function fullView(view) {
  const v = { ...defaultView(), ...(view || {}) };
  for (const k of Q_KEYS) v[k] = arr(v[k]).map(String);
  v.f = { ...defaultView().f, ...obj(v.f) };
  for (const k of R_KEYS) v.f[k] = arr(v.f[k]).map(String);
  return applyOld(v, view && view.g, view && view.c);
}

/** the hash of a view, defaults left out: "" for the default view */
export function viewHash(view) {
  const v = fullView(view);
  const parts = [];
  if (v.vs !== null && v.vs !== undefined && v.vs !== "") parts.push(`vs=${enc(v.vs)}`);
  for (const k of Q_KEYS) if (v[k].length) parts.push(`${k}=${v[k].map(enc).join(",")}`);
  if (v.easy) parts.push("easy=1");
  if (v.also && v.is.includes("file")) parts.push("also=1");
  if (v.q) parts.push(`q=${enc(v.q)}`);
  if (Number.isInteger(v.s) && v.s > 0) parts.push(`s=${v.s + 1}`);
  if (Number.isInteger(v.row) && v.row >= 0) parts.push(`row=${v.row}`);
  if (v.think) parts.push("think=1");
  if (v.find) parts.push(`find=${enc(v.find)}`);
  if (v.sort && v.sort !== "result") parts.push(`sort=${enc(v.sort)}`);
  for (const k of R_KEYS) if (v.f[k].length) parts.push(`f.${k}=${v.f[k].map(enc).join(",")}`);
  return parts.length ? `#rv?${parts.join("&")}` : "";
}

/** any filter of the questions list is set */
export const filtersOn = (v) => Q_KEYS.some((k) => arr(v[k]).length > 0) || Boolean(v.easy);

const OLD_KIND = { gained: "gained", lost: "lost", both_pass: "both_pass", both_fail: "both_fail" };

/** an old record hash in the terms of the round page: { round, view }, or null when the hash is not one */
export function legacyView(hash) {
  const m = /^#(entry|examples)\?(.*)$/.exec(hash || "");
  if (!m) return null;
  const p = new URLSearchParams(m[2]);
  const r = Number(p.get("round"));
  const round = p.has("round") && Number.isInteger(r) && r > 0 ? r : null;
  const view = defaultView();
  const q = (p.get("q") || "").trim();
  if (m[1] === "entry") {
    const u = p.get("uid");
    if (/^\d+$/.test(u || "")) view.vs = Number(u);
    applyOld(view, null, OLD_KIND[p.get("kind")] || null);
    view.q = q || null;
  } else {
    view.q = q || null;
    if (p.get("kind") === "train") {
      view.is = ["file"];
      const row = p.get("row");
      if (/^\d+$/.test(row || "")) view.row = Number(row);
    }
  }
  return { round, view };
}
