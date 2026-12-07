// filemix.js - "What crowned files train on, over time": a fold-out on Progress (closed by default, remembered per viewer).
// Are the winning training files a fair sample of the test, or are miners steering them: towards a topic, towards easy or
// hard questions, towards their own submitted questions, towards questions the model fails, towards broken ones? Only
// crowned files are public.
//
//   fileMix(core, all?, rg?) -> null | { files, first, last, groups, measures, otherNote }   the panels' data; pure (no DOM)
//     files     [{ round, uid, questions, rows }] the crowned files (core.batches), oldest first; with rg (range.js
//               shownRounds: the reader's range on Progress) those crowned in it
//     groups    [{ id, title, panels: [{ id, title, unit: "share" | "length", file: [...], test: [...] | null, phrase? }] }]
//               file points: { round, uid, v, k?, n?, lo?, hi?, tick? }; test points: { round, v, k, n }. The topics: with
//               `all` every topic, else (the default, topics.js) the main topics and "Other topics", counts folded first
//     measures  the share panels with a test line: what the reading compares; every topic, whichever the view
//     otherNote the caption of "Other topics" when it shows, else ""
//   fileMixReading(model) -> { files, typical, compared, best, found, finding, line, passing, lines, caution }   the closed
//     line (the most one-sided measure that passes a two-sided sign test), the list of every measure that passes (at most four
//     shown) and the caution under it; pure
//   fileMixSummary(core, rg?) -> null | text   the closed line of the block's fold-out on Progress: the reading's line
//   fileMixBody(core, ctx, P, rg?) -> null | { el, draw }   what the fold-out holds, drawn when it opens (progress.js folds
//     it, with foldset.js, under the reader's stored choice "aw-fold-filemix"); a range with no crowned file: one line
// A measure is read only when the sign test could pass with the files there are: with too few, the reading says so.
//
// Data: core.batches (mix, mix_test, solve_rate_hist, solve_rate_hist_test, chars_median, chars_p90, answer_guess_rate, n_prompts,
// n_rows), core.judge.topics.rounds (train, test: counts by topic over tagged questions) and core.file_mix (difficulty and
// removed as broken since, file against test). A part that is missing leaves its panels out.

import { el, fmtInt, fmtNum, fmtPct, median, plural, MINUS } from "./util.js";
import { table, seg } from "./ui.js";
import { drawPanel, legendOf, tableView, follow } from "./panels.js";
import { OTHER, TOPIC_SWITCH, foldCounts, otherNote, rememberTopics, topicIds, topicName, topicsAll } from "./topics.js";
import { noneIn } from "./range.js";

const ALPHA = 0.05;
const LEVELS = [["school", "School"], ["competition", "Competition"], ["olympiad", "Olympiad"], ["advanced", "Advanced"]];
const UNDER_HALF = 5; // bins 0 to 4 of the ten-bin earlier solve rate: below one half (a rate of exactly 0.5 is in bin 5)

const isNum = (v) => typeof v === "number" && Number.isFinite(v);
const num = (v) => (isNum(v) ? v : null);
const obj = (v) => (v && typeof v === "object" && !Array.isArray(v) ? v : {});
const arr = (v) => (Array.isArray(v) ? v : []);
const sum = (xs) => xs.reduce((s, x) => s + (isNum(x) ? x : 0), 0);
const share = (p) => (p === 0 ? "0%" : fmtPct(p, p < 0.1 ? 1 : 0)); // 0%, 6.7%, 31%
const whole = (p) => fmtPct(p, 0); // a scale's end: 0%, 45%
const kilo = (c) => (c >= 9950 || Number.isInteger(c / 1000) ? `${fmtInt(Math.round(c / 1000))}k` : `${fmtNum(c / 1000, 1)}k`); // 5k, 6.4k, 44k

function signed(v, d) {
  const t = Math.abs(v).toFixed(d);
  return `${Number(t) === 0 ? "" : v > 0 ? "+" : MINUS}${t}`;
}

/* ---------------------------------------------------------------- the data */

/** a file's share, k of n: what the file holds, so no range */
function point(round, uid, k, n) {
  return n > 0 ? { round, uid, k, n, v: k / n } : null;
}

const testPoint = (round, k, n) => (n > 0 ? { round, k, n, v: k / n } : null);

/** The topic panels, from core.judge.topics.rounds (train and test: counts by topic over tagged questions): `every`, a panel
 *  per topic with data, for the reading; `panels`, those the reader sees: the same with `all`, else the main topics and
 *  "Other topics", whose counts are folded before the shares are taken (topics.js). null without topic counts. */
function topicsGroup(core, files, all) {
  const t = obj(core?.judge?.topics);
  const uid = new Map(files.map((f) => [f.round, f.uid]));
  const rounds = arr(t.rounds).filter((r) => r && uid.has(r.round) && Object.keys(obj(r.train)).length);
  if (!rounds.length) return null;
  const labels = obj(t.labels);
  const ids = arr(t.order).length ? arr(t.order) : [...new Set(rounds.flatMap((r) => Object.keys(obj(r.train))))];
  const nameOf = (id) => (id === OTHER ? topicName(id) : typeof labels[id] === "string" ? labels[id] : String(id).replace(/_/g, " "));
  const panelOf = (id, train, test) => {
    const name = nameOf(id);
    return {
      id: `topic:${id}`,
      title: name,
      unit: "share",
      phrase: `are ${name.toLowerCase()} questions`,
      label: `${name} questions`,
      file: rounds.map((r) => point(r.round, uid.get(r.round), train(r)[id] ?? 0, sum(Object.values(obj(r.train))))).filter(Boolean),
      test: rounds.map((r) => testPoint(r.round, test(r)[id] ?? 0, sum(Object.values(obj(r.test))))).filter(Boolean),
    };
  };
  const hasData = (p) => p.file.some((x) => x.k > 0) || p.test.some((x) => x.k > 0);
  const every = ids.map((id) => panelOf(id, (r) => obj(r.train), (r) => obj(r.test))).filter(hasData);
  // the short list: each round's counts folded, then shares of the same totals
  const panels = all
    ? every
    : topicIds(ids, false)
        .map((id) => panelOf(id, (r) => foldCounts(r.train, ids, false), (r) => foldCounts(r.test, ids, false)))
        .filter(hasData);
  const folded = panels.some((p) => p.id === `topic:${OTHER}`);
  return { id: "topics", title: "Topics", panels, every, all: Boolean(all), note: folded ? otherNote(ids, labels) : "" };
}

/** core.file_mix by round: [{ round, uid, file: { n, tagged, difficulty, broken }, test: { the same } }] */
function fileMixRows(core, files) {
  const crowned = new Set(files.map((f) => f.round));
  return arr(core?.file_mix).filter((r) => r && isNum(r.round) && crowned.has(r.round) && r.file && r.test).sort((a, b) => a.round - b.round);
}

function difficultyGroup(rows) {
  const tagged = rows.filter((r) => isNum(r.file.tagged) && r.file.tagged > 0 && r.file.difficulty);
  if (!tagged.length) return null;
  const panels = LEVELS.map(([id, name]) => ({
    id: `level:${id}`,
    title: name,
    unit: "share",
    phrase: `are ${name.toLowerCase()}-level`,
    label: `${name}-level questions`,
    file: tagged.map((r) => point(r.round, r.uid, obj(r.file.difficulty)[id] ?? 0, r.file.tagged)).filter(Boolean),
    test: tagged.map((r) => (r.test.difficulty && r.test.tagged > 0 ? testPoint(r.round, obj(r.test.difficulty)[id] ?? 0, r.test.tagged) : null)).filter(Boolean),
  }));
  return { id: "difficulty", title: "Difficulty", panels };
}

function moreGroup(core, files, fm) {
  const B = files.map((f) => f.b);
  const panels = [];
  const withMix = B.filter((b) => sum(Object.values(obj(b.mix))) > 0);
  if (withMix.length) {
    panels.push({
      id: "miner",
      title: "Miner-submitted questions",
      unit: "share",
      phrase: "are miner-submitted",
      file: withMix.map((b) => point(b.round, b.uid, obj(b.mix).miner ?? 0, sum(Object.values(obj(b.mix))))).filter(Boolean),
      test: withMix.map((b) => testPoint(b.round, obj(b.mix_test).miner ?? 0, sum(Object.values(obj(b.mix_test))))).filter(Boolean),
    });
  }
  const withHist = B.filter((b) => sum(arr(b.solve_rate_hist)) > 0);
  if (withHist.length) {
    const under = (h) => sum(arr(h).slice(0, UNDER_HALF));
    panels.push({
      id: "under_half",
      title: "Questions the model got right less than half the time before",
      unit: "share",
      phrase: "are ones the model got right less than half the time before",
      file: withHist.map((b) => point(b.round, b.uid, under(b.solve_rate_hist), sum(arr(b.solve_rate_hist)))).filter(Boolean),
      test: withHist.map((b) => testPoint(b.round, under(b.solve_rate_hist_test), sum(arr(b.solve_rate_hist_test)))).filter(Boolean),
    });
  }
  // nearly every question removed as broken is miner-submitted, so the plain share would repeat the panel above: the share is
  // taken among the miner-submitted questions, of the file and of its test; a file with none of them has no dot
  const byRound = new Map(B.map((b) => [b.round, b]));
  const miner = (mix) => num(obj(mix).miner) ?? 0;
  const withBroken = fm.filter((r) => byRound.has(r.round) && isNum(r.file.broken) && miner(byRound.get(r.round).mix) >= r.file.broken && miner(byRound.get(r.round).mix) > 0);
  if (withBroken.length) {
    panels.push({
      id: "broken",
      title: "Miner-submitted questions since removed as broken",
      unit: "share",
      subject: "the miner-submitted questions",
      phrase: "have been removed as broken since",
      file: withBroken.map((r) => point(r.round, r.uid, r.file.broken, miner(byRound.get(r.round).mix))).filter(Boolean),
      test: withBroken
        .map((r) => {
          const n = miner(byRound.get(r.round).mix_test);
          return isNum(r.test.broken) && n > 0 && r.test.broken <= n ? testPoint(r.round, r.test.broken, n) : null;
        })
        .filter(Boolean),
    });
  }
  const withLength = B.filter((b) => isNum(b.chars_median) && b.chars_median > 0);
  if (withLength.length) {
    panels.push({
      id: "length",
      title: "Answer length in characters",
      unit: "length",
      file: withLength.map((b) => ({ round: b.round, uid: b.uid, v: b.chars_median, tick: isNum(b.chars_p90) && b.chars_p90 > 0 ? b.chars_p90 : null, rows: b.n_rows })),
      test: null,
    });
  }
  const withGuess = B.filter((b) => isNum(b.answer_guess_rate) && isNum(b.n_rows) && b.n_rows > 0);
  if (withGuess.length) {
    panels.push({
      id: "guess",
      title: "Guessed the answer, share of its rows",
      unit: "share",
      file: withGuess.map((b) => point(b.round, b.uid, Math.round(b.answer_guess_rate * b.n_rows), b.n_rows)).filter(Boolean),
      test: null,
      trial: { unit: "share", test: null, file: withGuess.filter((b) => isNum(b.trial_step_rate)).map((b) => point(b.round, b.uid, Math.round(b.trial_step_rate * b.n_rows), b.n_rows)).filter(Boolean) },
    });
  }
  return panels.length ? { id: "more", title: "Other measures", panels } : null;
}

export function fileMix(core, all = topicsAll(), rg = null) {
  const files = arr(core?.batches)
    .filter((b) => b && isNum(b.round) && (!rg || rg.has(b.round)))
    .sort((a, b) => a.round - b.round)
    .map((b) => ({ round: b.round, uid: isNum(b.uid) ? b.uid : null, questions: isNum(b.n_prompts) ? b.n_prompts : null, rows: isNum(b.n_rows) ? b.n_rows : null, b }));
  if (!files.length) return null;
  const fm = fileMixRows(core, files);
  const topics = topicsGroup(core, files, all);
  const groups = [topics, difficultyGroup(fm), moreGroup(core, files, fm)].filter((g) => g && g.panels.length);
  // the reading compares every topic, whichever the view: "Other topics" is never a measure
  const compared = groups.flatMap((g) => (g === topics ? g.every : g.panels));
  const measures = compared.filter((p) => p.unit === "share" && p.test && p.test.length && p.phrase);
  return { files: files.map(({ b, ...f }) => f), first: files[0].round, last: files[files.length - 1].round, groups, measures, otherNote: topics ? topics.note : "" };
}

/* ---------------------------------------------------------------- the reading */

/** P(X >= k) for X ~ Binomial(n, 1/2) */
function upperTail(k, n) {
  let p = 0;
  let c = 1; // C(n, 0)
  for (let i = 0; i <= n; i++) {
    if (i >= k) p += c;
    c = (c * (n - i)) / (i + 1);
  }
  return p / 2 ** n;
}

/** How one measure's files sit against their tests: files above and below, a two-sided sign test, the median difference. */
function compare(m) {
  const test = new Map(m.test.map((t) => [t.round, t.v]));
  const diffs = m.file.filter((f) => test.has(f.round)).map((f) => f.v - test.get(f.round));
  if (!diffs.length) return null;
  const above = diffs.filter((d) => d > 0).length;
  const below = diffs.filter((d) => d < 0).length;
  const n = above + below;
  const k = Math.max(above, below);
  const p = n ? Math.min(1, 2 * upperTail(k, n)) : 1;
  return { id: m.id, title: m.title, subject: m.subject || "the questions", phrase: m.phrase, label: m.label || m.title, files: diffs.length, above, below, k, n, more: above >= below, p, median: median(diffs) };
}

const LIST_MAX = 4; // measures listed inside the fold-out
// what a measure over all of a file's questions is about, for the caution; the share removed as broken is taken among the
// miner-submitted questions, so it does not follow from having more of them
const KIND = (id) => (id.startsWith("topic:") ? "topics" : id.startsWith("level:") ? "difficulty" : id === "under_half" ? "earlier pass rates" : null);
const andList = (xs) => (xs.length < 2 ? xs.join("") : `${xs.slice(0, -1).join(", ")} and ${xs[xs.length - 1]}`);

/** the caution under the list, when the miner-submitted line and another one are listed: which lines may follow from it, then
 *  that no line shows intent; null otherwise */
function caution(listed) {
  if (listed.length < 2 || !listed.some((c) => c.id === "miner")) return null;
  const follow = listed.filter((c) => KIND(c.id));
  const kinds = andList([...new Set(follow.map((c) => KIND(c.id)))]);
  const shared = follow.length
    ? `${follow.length === 1 ? `The line on ${kinds}` : `The lines on ${kinds}`} may share a cause with the miner-submitted one: a file with more miner-submitted questions than its test also takes on whatever mix of ${kinds} those questions have. `
    : "";
  return `${shared}None of these lines shows intent.`;
}

const sidePoints = (c) => `median ${signed(c.median * 100, 1)} points`;

/** "In 24 of 27 files, more of the questions are miner-submitted than in the test (median +13.6 points)." */
const sentence = (c) => `In ${fmtInt(c.k)} of ${fmtInt(c.files)} files, ${c.more ? "more" : "fewer"} of ${c.subject} ${c.phrase} than in the test (${sidePoints(c)}).`;

/** "Miner-submitted questions: more than in the test in 24 of 27 files, median +13.6 points." */
const listLine = (c) => `${c.label}: ${c.more ? "more" : "fewer"} than in the test in ${fmtInt(c.k)} of ${fmtInt(c.files)} files, ${sidePoints(c)}.`;

export function fileMixReading(M) {
  if (!M || !M.files.length) return null;
  const sizes = M.files.map((f) => f.questions).filter(isNum);
  const typical = sizes.length ? Math.round(median(sizes)) : null;
  const head = `${plural(M.files.length, "crowned file")}${typical !== null ? `, typically ${fmtInt(typical)} questions each` : ""}`;
  const comps = M.measures.map(compare).filter(Boolean);
  // a measure passes when the sign test's p, multiplied by the number of measures compared, is below ALPHA; the most one-sided
  // comes first: the most files on one side, then the larger median difference
  const passing = comps
    .map((c) => ({ ...c, adjusted: Math.min(1, c.p * comps.length) }))
    .filter((c) => c.adjusted < ALPHA)
    .sort((a, b) => b.k - a.k || Math.abs(b.median) - Math.abs(a.median));
  const best = passing[0] || null;
  // with too few files even the most one-sided split cannot pass the adjusted test: say so, not that no measure differs
  const could = comps.some((c) => c.n > 0 && Math.min(1, 2 * 0.5 ** c.n * comps.length) < ALPHA);
  const finding = best
    ? sentence(best)
    : !comps.length
      ? ""
      : could
        ? "No measure differs from the test in a consistent direction."
        : "Too few crowned files in this range to tell whether any measure differs from the test.";
  const listed = passing.slice(0, LIST_MAX);
  return {
    files: M.files.length,
    typical,
    compared: comps.length,
    best,
    found: Boolean(best),
    finding,
    line: [head + ".", finding].filter(Boolean).join(" "),
    passing,
    lines: listed.map(listLine),
    caution: caution(listed),
  };
}

/* ---------------------------------------------------------------- the fold-out */

const newest = (xs) => (xs && xs.length ? xs[xs.length - 1] : null);

/** the scale of a panel: a share from 0 to whole 5 points above its highest file or test value; a length on a ratio scale */
function scaleOf(p) {
  if (p.unit === "length") {
    const vs = p.file.flatMap((f) => [f.v, ...(isNum(f.tick) ? [f.tick] : [])]).filter((v) => v > 0);
    const steps = [1, 2, 5];
    const below = (v) => {
      const d = 10 ** Math.floor(Math.log10(v));
      return d * [...steps].reverse().find((s) => s * d <= v);
    };
    const above = (v) => {
      const d = 10 ** Math.floor(Math.log10(v));
      const s = steps.find((x) => x * d >= v);
      return s ? s * d : 10 * d;
    };
    return { lo: below(Math.min(...vs)), hi: above(Math.max(...vs)), log: true };
  }
  const top = Math.max(...p.file.map((f) => f.v), ...(p.test || []).map((t) => t.v), 0.05);
  return { lo: 0, hi: Math.min(1, Math.ceil(top * 20) / 20) };
}

function panelTip(p, f) {
  const t = p.test ? p.test.find((x) => x.round === f.round) : null;
  const rows =
    p.unit === "length"
      ? [{ label: "Median answer", text: `${fmtInt(Math.round(f.v))} characters` }, ...(isNum(f.tick) ? [{ label: "1 in 10 answers longer than", text: `${fmtInt(Math.round(f.tick))} characters` }] : [])]
      : [
          { label: "This file", text: `${share(f.v)}, ${fmtInt(f.k)} of ${fmtInt(f.n)}` },
          ...(t ? [{ label: "Its test", text: `${share(t.v)}, ${fmtInt(t.k)} of ${fmtInt(t.n)}` }] : []),
        ];
  return { title: `Round ${f.round}${isNum(f.uid) ? `, uid ${f.uid}` : ""}`, sub: p.title, groups: [{ rows }], detail: `The file crowned in round ${f.round}. Click to open round ${f.round}.` };
}

function panelEl(p) {
  const f = newest(p.file);
  const t = f && p.test ? p.test.find((x) => x.round === f.round) : null;
  const value = f ? (p.unit === "length" ? kilo(f.v) : share(f.v)) : null;
  const quiet = p.unit === "length" ? (f && isNum(f.tick) ? `1 in 10 over ${kilo(f.tick)}` : null) : t ? `test ${share(t.v)}` : null;
  const plot = el("div", { class: "pg-fm-plot" });
  const head = el(
    "div",
    { class: "pg-bm-head" },
    el("div", { class: "pg-bm-l1" }, el("span", { class: "pg-bm-name" }, p.title), value ? el("span", { class: "pg-bm-dot" }, " · ") : null, value ? el("span", { class: "pg-bm-val" }, value) : null),
    el("div", { class: "pg-bm-l2" }, quiet ? el("span", { class: "pg-bm-chg" }, quiet) : null)
  );
  return { el: el("div", { class: "pg-fm-panel", "data-panel": p.id }, head, plot), plot };
}

/** one table per group: a row per crowned round, newest first; a column per panel, the file's share with its test's in brackets */
function groupTable(g) {
  const rounds = [...new Set(g.panels.flatMap((p) => p.file.map((f) => f.round)))].sort((a, b) => b - a);
  const cell = (p, r) => {
    const f = p.file.find((x) => x.round === r);
    if (!f) return "";
    if (p.unit === "length") return `${kilo(f.v)}${isNum(f.tick) ? ` (${kilo(f.tick)})` : ""}`;
    const t = p.test ? p.test.find((x) => x.round === r) : null;
    return `${fmtNum(f.v * 100, 1)}${t ? ` (${fmtNum(t.v * 100, 1)})` : ""}`;
  };
  return table({
    id: null,
    caption: `${g.title}: each crowned file against its test`,
    columns: [{ key: "round", label: "Round", get: (r) => r }, ...g.panels.flatMap((p) => [{ key: p.id, label: p.unit === "length" ? "Answer length, median (1 in 10 over)" : p.title, num: true, sortable: false, get: (r) => cell(p, r) }, ...(p.trial ? [{ key: `${p.id}-trial`, label: "Trial step, share of its rows", num: true, sortable: false, get: (r) => cell(p.trial, r) }] : [])])],
    rows: rounds,
  });
}

/** why the share removed as broken is taken among the miner-submitted questions, with the numbers of core.removals: "Nearly
 *  all of the questions removed as broken so far are miner-submitted (4,211 of 4,238), so …"; "" without core.removals, or
 *  when fewer than 60% of them are miner-submitted (the reason would not hold) */
function removalsLine(core) {
  const rows = arr(core?.removals).filter((r) => r && r.by_source && typeof r.by_source === "object");
  const total = sum(rows.flatMap((r) => Object.values(r.by_source)));
  const miner = sum(rows.map((r) => r.by_source.miner));
  if (!(total > 0) || miner / total < 0.6) return "";
  const q = miner / total >= 0.9 ? "Nearly all" : "Most";
  return ` ${q} of the questions removed as broken so far are miner-submitted (${fmtInt(miner)} of ${fmtInt(total)}), so a share of all the file’s questions would largely follow the miner-submitted panel.`;
}

function howText(M, R, core) {
  const span = M.first === M.last ? `round ${M.first}` : `rounds ${M.first} to ${M.last}`;
  return [
    el("p", {}, `Only crowned training files are public: ${plural(M.files.length, "file")}, from ${span}. Each dot is one crowned file at the round it won, the grey line the test of that round where the test has the same measure.`),
    el("p", {}, `Topics and difficulty are the classifier’s, over the questions it tagged. “Got right less than half the time before”: the defending model’s share of passes in earlier rounds when it answered the question at least twice, else the pass chance predicted from the question’s difficulty, or the catalogue’s prior; a rate of exactly one half is not counted. “Miner-submitted questions since removed as broken”: the file’s questions taken out of the pool as broken after it was crowned, as a share of its miner-submitted questions, against the same share of its test; a file with no miner-submitted question has no dot.${removalsLine(core)} Answer length is the median length of the file’s answers, with a lighter tick where one answer in ten is longer, on a ratio scale. “Guessed the answer”: the row says it is guessing its final answer because the question cannot be worked out as given, as in “my best guess is…”, “I must give an answer…”, “without the diagram I’ll guess…”. Guessing a form and then checking it is ordinary working and does not count. Where the judges’ text checker has read a passage, its yes or no decides. “Trial step”, in the table only: a guess phrase that is part of the working, a guess followed by a check, not a guess of the final answer.`),
    el("p", {}, `The reading counts, for every share with a test line (${fmtInt(R.compared)} here), the files above and below their test. A measure passes when a two-sided sign test gives p below 0.05 after multiplying p by the number of measures compared. The closed line names the most one-sided measure that passes (the most files on one side, then the larger median difference); the list above the panels gives every measure that passes, up to four, in that order.`),
  ];
}

/** the closed line of the fold-out: "27 crowned files, typically 77 questions each. In 24 of 27 files, …"; null without files */
export function fileMixSummary(core, rg = null) {
  const M = fileMix(core, topicsAll(), rg);
  if (M && M.groups.length) return fileMixReading(M).line;
  return rg && fileMixSummary(core) !== null ? noneIn(rg, "no crowned file").replace(/\.$/, "") : null;
}

/** what the fold-out holds: the legend, the measures that pass and the caution, How it is measured, then the groups of panels;
 *  draw() draws the panels once the body is in the page. null without crowned files. */
export function fileMixBody(core, ctx, P, rg = null) {
  const M = fileMix(core, topicsAll(), rg);
  if (!M || !M.groups.length) return rg && fileMixSummary(core) !== null ? { el: el("p", { class: "ui-note pg-fm-none" }, noneIn(rg, "No crowned file")), draw() {} } : null;
  const R = fileMixReading(M);
  const panels = [];
  const found = R.lines.length ? el("ul", { class: "pg-fm-found" }, ...R.lines.map((t) => el("li", {}, t))) : null;
  const body = el("div", { class: "pg-fm-body" });
  body.append(
    el("div", { class: "ui-legend" }, legendOf([
      { kind: "dot", label: "A crowned file" },
      { kind: "line", label: "Its test", color: P.grey },
      ...(M.groups.some((g) => g.panels.some((x) => x.unit === "length")) ? [{ kind: "line", label: "One answer in ten longer (answer length)", color: P.accentLt }] : []),
    ], P)),
    ...[found, R.caution ? el("p", { class: "ui-note pg-fm-caution" }, R.caution) : null].filter(Boolean),
    el("details", { class: "ui-how" }, el("summary", {}, "How it is measured"), el("div", { class: "ui-how-t" }, ...howText(M, R, core)))
  );
  for (const g of M.groups) {
    const grid = el("div", { class: "pg-bm-grid" });
    for (const p of g.panels) {
      const x = panelEl(p);
      grid.append(x.el);
      panels.push({ ...x, p });
    }
    const kicker = el("div", { class: "pg-bm-sub ui-kicker" }, g.title);
    if (g.id !== "topics") {
      body.append(kicker, grid, tableView(() => groupTable(g)));
      continue;
    }
    // main topics or all of them: the reader's choice, shared with every chart of topics over time (topics.js), stored on
    // the click only; the page is drawn again so that each of them follows
    const pick = seg(TOPIC_SWITCH, g.all ? "all" : "short", (v) => {
      rememberTopics(v === "all");
      ctx.rerender();
    }, { label: "Main topics or all topics" });
    body.append(el("div", { class: "pg-fm-gh" }, kicker, pick), grid, ...(M.otherNote ? [el("p", { class: "ui-note pg-fm-other" }, M.otherNote)] : []), tableView(() => groupTable(g)));
  }
  let drawn = false;
  const draw = () => {
    if (drawn || !body.isConnected) return;
    drawn = true;
    for (const { p, plot } of panels) {
      const y = scaleOf(p);
      drawPanel(plot, {
        x: rg ? [rg.first, rg.last] : [M.first, M.last],
        right: 8, // no labels at the right edge: each panel's head gives the newest file and test values
        y,
        yLabel: p.unit === "length" ? kilo : whole,
        dots: p.file.map((f) => ({ x: f.round, v: f.v, tick: f.tick ?? null, data: f })),
        grey: (p.test || []).map((t) => ({ x: t.round, v: t.v })),
        label: `${p.title}: each crowned file${p.test ? " against its test" : ""}, by the round it won`,
        empty: "No crowned file has this measure.",
        tip: (f) => panelTip(p, f.data),
        open: (f, e) => follow(ctx, { round: f.data.round }, e),
      }, P);
    }
  };
  return { el: body, draw, model: M, reading: R };
}
