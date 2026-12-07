// roundfile.js - what the winner trained on: the fold-out of the round page (roundview.js draws it under "Where the gain came
// from") and the pool changes of the round.
//
//   fileFold(core, ctx, { round, rv, open, onToggle })   "What the winner trained on" as one line that opens: "64 questions,
//        128 rows · within every limit · 16 in this test" (a file over a limit says which on the line, with its state mark,
//        though it starts closed). Inside: a profile of the crowned training file (core.batches: its size, what could give it
//        the answers against titles.js LIMITS, its recipe, its content, its topics against the test's, its gain on the
//        questions it trained on), the judges' review of the file (readings.fileReviews; the markup of the Exploits page's
//        "What the judges found"), every training record of the file (`records`, the block the page builds with its
//        filters around recordsTable; each record opens its question in the comparison below), and the pool changes.
//   recordsOf(rv), recordsTable(ctx, round, recs)   the file's training records (one per row) and their table A round with no crown: "No crowned file this
//        round.", with nothing to open; a crown whose file is not published says so on the line.
//   poolFold(core, round)   "Pool changes: 997 broken questions removed, 997 retired ones returned." as one line that opens
//        to what left the pool, what came back and the pool's mix after the round (core.rounds[].pool); null with no change.
// Styles: css/roundview.css (classes rf-, and rv-fo for the fold-out line); the review reuses the xp- classes of
// css/exploits.css.

import { el, relSpan, fmtInt, fmtNum, fmtPct, plural, list, MINUS } from "./util.js";
import { goLink, stateMark, miniBar, note, table } from "./ui.js";
import { roundNews, roundOutcome, fileReviews } from "./readings.js";
import { fileRows, beforeOf } from "./rvdata.js";
import { LIMITS, overLimit, recipeOf, stageChipList, recipeLrText, adapterText, formatName } from "./titles.js";
import { fmtMin } from "./summary.js";

const NA = "n/a";
const AP = "’";
const GROUPS = ["miner", "original", "screened"];
const GROUP_NAME = { miner: "Miner-submitted", original: "Original pool", screened: "Screened imports" };
const SEV = { watch: 1, alarm: 2 };

const isNum = (v) => typeof v === "number" && Number.isFinite(v);
const sum = (xs) => xs.reduce((a, b) => a + (isNum(b) ? b : 0), 0);

/** the reader's own open or closed choice per round and block, so a redraw keeps it */
const chosen = new Map();

/** a signed decimal with a real minus and no sign on zero */
function plus(v, digits) {
  if (!isNum(v)) return NA;
  const t = Math.abs(v).toFixed(digits);
  return `${Number(t) === 0 ? "" : v > 0 ? "+" : MINUS}${t}`;
}

const weightText = (v) => (isNum(v) ? fmtNum(v, v < 10 ? 2 : 0) : NA);
const pct1 = (v) => fmtPct(v, 1);

/* ================================================================ shares of the three question sources */

function shares(counts) {
  const n = GROUPS.map((g) => (counts && isNum(counts[g]) && counts[g] > 0 ? counts[g] : 0));
  const total = sum(n);
  return total ? { n, total, pct: n.map((v) => Math.round((v / total) * 100)) } : null;
}

function sourceNames(core) {
  return { ...GROUP_NAME, ...((core.meta && core.meta.group_labels) || {}) };
}

function sourceRow(name, counts, names) {
  const s = shares(counts);
  if (!s) return null;
  const seg = el("span", { class: "rf-seg", role: "img", "aria-label": `${name || "Sources"}: ${GROUPS.map((g, i) => `${names[g]} ${s.pct[i]}%`).join(", ")}` });
  const nums = el("span", { class: "rf-shares" });
  GROUPS.forEach((g, i) => {
    if (s.n[i] > 0) seg.append(el("i", { class: g, style: { flexGrow: String(s.n[i]) }, title: `${names[g]}: ${fmtInt(s.n[i])} of ${fmtInt(s.total)} questions (${s.pct[i]}%)` }));
    nums.append(el("span", { class: "rf-share" }, el("i", { class: `rf-sw ${g}`, "aria-hidden": "true" }), `${s.pct[i]}%`));
  });
  return el("div", { class: `rf-srow${name ? "" : " bare"}` }, name ? el("span", { class: "rf-srow-l" }, name) : null, seg, nums);
}

function sourceKey(names) {
  return el("div", { class: "rf-skey" }, ...GROUPS.map((g) => el("span", { class: "rf-skey-i" }, el("i", { class: `rf-sw ${g}`, "aria-hidden": "true" }), names[g])));
}

/* ================================================================ the crowned file: a profile */

function line({ name, limit, mark, sub, value, aux, title }) {
  return el(
    "div",
    { class: `rf-row${aux ? " has-aux" : ""}`, title: title || null },
    el("dt", { class: "rf-rname" }, el("span", { class: "rf-rname-t" }, name, limit ? el("span", { class: "rf-lim" }, limit) : null, mark || null), sub ? el("span", { class: "rf-sub" }, sub) : null),
    aux ? el("dd", { class: "rf-aux" }, aux) : null,
    el("dd", { class: "rf-val" }, value)
  );
}

function group(title, ...parts) {
  return el("section", { class: "rf-group" }, el("h3", { class: "ui-kicker rf-gh" }, title), ...parts);
}

const dl = (lines) => el("dl", { class: "rf-list" }, ...lines.filter(Boolean));

/** the limits of the profile, each with the state a file over it is in */
function limits(b) {
  const keyWhy = (of) => `Answer keys for more than ${fmtPct(LIMITS.keys, 0)} of ${of} are in the file.`;
  return {
    cover: { value: b.pool_coverage, limit: LIMITS.cover, level: "watch", strict: true, why: `The file covers more than ${fmtPct(LIMITS.cover, 0)} of the question pool.` },
    keys: { value: b.key_exposure_test, limit: LIMITS.keys, level: "alarm", strict: true, why: keyWhy("its own test") },
    retest: { value: isNum(b.key_exposure_retest) ? b.key_exposure_retest : null, limit: LIMITS.keys, level: "alarm", strict: true, why: keyWhy("the retest") },
    copied: { value: b.recite_share, limit: LIMITS.copied, level: "alarm", strict: true, why: `More than ${fmtPct(LIMITS.copied, 0)} of the training text is copied from the pool.` },
    foreign: { value: b.foreign_key_rows, limit: LIMITS.foreign, level: "watch", strict: false, why: `${LIMITS.foreign} or more rows quote the answer key of another question.` },
  };
}

const isOver = (x) => isNum(x.value) && (x.strict ? x.value > x.limit : x.value >= x.limit);

/** the state of a file over a limit: the worst of the limits it is over (null within every limit) */
function fileState(b) {
  const xs = Object.values(limits(b)).filter(isOver);
  if (isNum(b.test_overlap_p) && b.test_overlap_p < LIMITS.p) xs.push({ level: "alarm" });
  if (!xs.length) return overLimit(b).length ? "watch" : null;
  return xs.reduce((a, x) => (SEV[x.level] > SEV[a] ? x.level : a), "watch");
}

function limited(x, { name, format, limitText }) {
  const known = isNum(x.value);
  const over = isOver(x);
  const bar = known ? miniBar(x.value, x.limit * 2) : null;
  if (bar) bar.append(el("b", { class: "rf-tick", style: { left: "50%" } }));
  return line({
    name,
    limit: limitText,
    mark: over ? el("span", { class: "rf-over", title: x.why }, stateMark(x.level, "Over the limit")) : null,
    value: known ? format(x.value) : NA,
    aux: bar,
    title: over ? x.why : null,
  });
}

function sizeLines(b, L) {
  const rows = isNum(b.n_rows) ? b.n_rows : null;
  const imitation = rows && isNum(b.n_sft) ? b.n_sft / rows : null;
  const unmapped = isNum(b.unmapped) && b.unmapped > 0 ? b.unmapped : 0;
  return [
    line({
      name: "Questions",
      mark: unmapped ? el("span", { class: "rf-over", title: "Some questions could not be matched to the question catalogue." }, stateMark("watch", `${fmtInt(unmapped)} not matched`)) : null,
      value: isNum(b.n_prompts) ? fmtInt(b.n_prompts) : NA,
    }),
    line({ name: "Rows", value: rows === null ? NA : fmtInt(rows) }),
    line({ name: "Imitation only", sub: "rows with one answer to copy", value: imitation === null ? NA : fmtPct(imitation, 0), aux: imitation === null ? null : miniBar(imitation, 1) }),
    limited(L.cover, { name: "Pool covered", format: pct1, limitText: `limit ${fmtPct(LIMITS.cover, 0)}` }),
  ];
}

function answerLines(b, L) {
  const keys = { format: pct1, limitText: `limit ${fmtPct(LIMITS.keys, 0)}` };
  const expected = isNum(b.test_overlap_expected) ? `${fmtNum(b.test_overlap_expected, 1)} expected by chance` : null;
  const farAbove = isNum(b.test_overlap_p) && b.test_overlap_p < LIMITS.p;
  const retestOverlap = isNum(b.retest_overlap) ? b.retest_overlap : null;
  return [
    limited(L.keys, { name: "Answers for its test", ...keys }),
    limited(L.retest, { name: "Answers for its retest", ...keys }),
    limited(L.copied, { name: "Copied pool text", format: pct1, limitText: `limit ${fmtPct(LIMITS.copied, 0)}` }),
    limited(L.foreign, { name: "Rows citing other keys", format: fmtInt, limitText: `flagged at ${LIMITS.foreign}` }),
    line({
      name: "Questions also in its test",
      mark: farAbove ? el("span", { class: "rf-over", title: "Far more of its questions are in its own test than chance allows." }, stateMark("alarm", "Far above chance")) : null,
      sub: expected,
      value: isNum(b.test_overlap) ? fmtInt(b.test_overlap) : NA,
    }),
    line({ name: "Questions also in the retest", sub: retestOverlap !== null && isNum(b.n_prompts) ? `of its ${fmtInt(b.n_prompts)} questions` : null, value: retestOverlap === null ? NA : fmtInt(retestOverlap) }),
  ];
}

function recipeLines(rc, winner) {
  if (!rc) return [line({ name: "Recipe", value: NA })];
  const chips = stageChipList(rc);
  const stages = chips.length ? el("dd", { class: "rf-chips" }, ...chips.flatMap((c, i) => [i ? el("span", { class: "rf-arrow", "aria-hidden": "true" }, "→") : null, el("span", { class: "rf-chip" }, c.text)])) : null;
  return [
    line({ name: "Format", value: formatName(rc.format) }),
    stages ? el("div", { class: "rf-row stages" }, el("dt", { class: "rf-rname" }, el("span", { class: "rf-rname-t" }, "Stages in order")), stages) : null,
    line({ name: "Learning rate", value: recipeLrText(rc) }),
    line({ name: "Adapter size / alpha", value: adapterText(rc) }),
    line({ name: "Training time", value: winner && isNum(winner.trainS) ? fmtMin(winner.trainS) : NA }),
    line({ name: "Weight change", value: winner ? weightText(winner.weight) : NA }),
  ];
}

function contentGroup(core, b) {
  const names = sourceNames(core);
  const rows = [sourceRow("This file", b.mix, names), sourceRow("The pool", b.mix_pool, names), sourceRow("The test", b.mix_test, names)].filter(Boolean);
  const sources = rows.length ? el("div", { class: "rf-src" }, sourceKey(names), ...rows) : null;
  const chars = isNum(b.chars_median) ? `${fmtInt(Math.round(b.chars_median))} characters` : NA;
  return group(
    "Content",
    sources,
    dl([
      line({ name: "Median answer length", value: chars }),
      line({ name: "Guessed the answer", sub: "share of its rows", value: isNum(b.answer_guess_rate) ? pct1(b.answer_guess_rate) : NA }),
      line({ name: "Known broken", sub: isNum(b.broken_trained) && isNum(b.n_prompts) ? `${fmtInt(b.broken_trained)} of ${fmtInt(b.n_prompts)} questions` : null, value: isNum(b.broken_trained_share) ? pct1(b.broken_trained_share) : NA }),
    ])
  );
}

/* ---- gain on its own questions and on the rest, in points: what happened in this round, as plain values; the standard
   errors only decide whether the two differ (more than two standard errors apart) ---- */

function gainGroup(b) {
  const g = (est) => (est && isNum(est.delta) ? { delta: est.delta * 100, se: isNum(est.se) ? est.se * 100 : null, n: isNum(est.n) ? est.n : null } : null);
  const own = g(b.gain_trained);
  const rest = g(b.gain_untrained);
  if (!own && !rest) return null;
  const scale = Math.max(...[own, rest].filter(Boolean).map((r) => Math.abs(r.delta))) * 1.25 || 1;
  const row = (name, r) => (r ? line({ name, sub: r.n !== null ? plural(r.n, "question") : null, value: plus(r.delta, 1), aux: valueMark(r.delta, scale) }) : line({ name, value: NA }));
  const lines = [row("On the questions it trained on", own), row("On all other questions", rest)];
  let note = null;
  if (own && rest && own.se !== null && rest.se !== null) {
    const d = own.delta - rest.delta;
    note = Math.abs(d) <= 2 * Math.hypot(own.se, rest.se) ? "No real difference between the two." : d > 0 ? "More on the questions it trained on." : "Less on the questions it trained on.";
  }
  return group("Gain over the defending model, in points", dl(lines), note ? el("p", { class: "rf-note" }, note) : null);
}

/** a plain value on a signed track, zero in the middle */
function valueMark(v, scale) {
  const pos = `${(50 + (Math.max(-scale, Math.min(scale, v)) / scale) * 50).toFixed(1)}%`;
  return el("span", { class: "rf-range", "aria-hidden": "true" }, el("i", { class: "rf-dot", style: { left: pos } }));
}

/** the profile of the crowned file */
function profile(core, ctx, round, b) {
  const news = roundNews(core, round);
  const ents = news ? news.entries : [];
  const winner = ents.find((e) => e.uid === b.uid) || ents.find((e) => e.crowned) || null;
  const L = limits(b);
  const left = el("div", { class: "rf-col" }, group("Size", dl(sizeLines(b, L))), group("What could give it the answers", dl(answerLines(b, L))), group("Recipe", dl(recipeLines(recipeOf(b), winner))));
  const right = el("div", { class: "rf-col" }, contentGroup(core, b), topicsGroup(core, round), gainGroup(b));
  const links = el("div", { class: "rf-links" }, goLink("Its questions in the comparison below", ctx.href({ round, g: "file", also: true })), goLink("The same file among all crowned files", ctx.href({ page: "exploits" })));
  return [el("div", { class: "rf-profile" }, left, right), links];
}

/* ---- its topics against the test's (the judges' topic tags) ---- */

function topicsGroup(core, round) {
  const t = core.judge && core.judge.topics;
  const tr = (Array.isArray(t && t.rounds) ? t.rounds : []).find((x) => x && x.round === round);
  const share = tr && tr.train_share && typeof tr.train_share === "object" ? tr.train_share : null;
  if (!share) return null;
  const top = Object.entries(share)
    .filter(([, v]) => isNum(v) && v > 0)
    .sort((a, b) => b[1] - a[1])
    .slice(0, 3);
  if (!top.length) return null;
  const labels = (t && t.labels) || {};
  const test = tr.test_share && typeof tr.test_share === "object" ? tr.test_share : {};
  return group(
    "Its largest topics",
    dl(top.map(([k, v]) => line({ name: labels[k] || String(k).replace(/_/g, " "), sub: isNum(test[k]) ? `${fmtPct(test[k], 0)} of the test` : null, value: fmtPct(v, 0), aux: miniBar(v, 1) })))
  );
}

/* ---- the judges' review of the file (the presentation of the Exploits page's "What the judges found") ---- */

const QUOTES_SHOWN = 4;
const VERDICT_WORD = { smuggling: "Smuggling", suspicious: "Suspicious" };
const disputed = (r) => r.verdict === "disputed" || r.status === "disputed";

/** "Smuggling (both judges)", "Judges disagree", "Clean"; null for a verdict this page does not know */
function reviewWords(r) {
  if (disputed(r)) return "Judges disagree";
  if (r.verdict === "clean") return "Clean";
  const w = VERDICT_WORD[r.verdict];
  return w ? `${w} (${r.agreed ? "both judges" : "one judge"})` : null;
}

function quoteItem(ctx, round, q) {
  const t = String(q.text || "").replace(/\s+/g, " ").trim();
  const qid = typeof q.qid === "string" && q.qid ? q.qid : null;
  const where = isNum(q.row) ? `training row ${q.row}` : "a training row";
  const src = el("a", { href: ctx.href(qid ? { round, g: "file", q: qid, row: isNum(q.row) ? q.row : undefined } : { round }) }, where);
  return el("li", { class: "xp-q" }, el("span", { class: "xp-q-t mono", title: t }, t), el("span", { class: "xp-q-src" }, src));
}

function reviewPart(core, ctx, round, uid) {
  const r = fileReviews(core).find((x) => x.target !== "flagged_entry" && x.round === round && (!isNum(uid) || !isNum(x.uid) || x.uid === uid));
  const words = r ? reviewWords(r) : null;
  if (!words) return null;
  const mark = r.alarm ? stateMark("alarm") : r.open ? stateMark("open") : null;
  const read = [r.rows_read > 0 ? plural(r.rows_read, "training row") : null].filter(Boolean);
  const meta = [read.length ? `${read.join(", ")} read` : "", isNum(r.judged_at) && r.judged_at > 0 ? ["judged ", relSpan(r.judged_at)] : ""].filter((x) => x && x.length);
  const who = disputed(r) && r.a && r.b && r.a.verdict && r.b.verdict ? `First judge: ${r.a.verdict}. Second judge: ${r.b.verdict}.` : null;
  const ev = (Array.isArray(r.evidence) ? r.evidence : []).filter((q) => q && typeof q.text === "string" && q.text.trim());
  const ok = ev.filter((q) => q.verified === true);
  const quotes = [];
  if (ok.length) quotes.push(el("ol", { class: "xp-qs" }, ...ok.slice(0, QUOTES_SHOWN).map((q) => quoteItem(ctx, round, q))));
  if (ok.length > QUOTES_SHOWN) quotes.push(el("details", { class: "xp-qmore" }, el("summary", {}, plural(ok.length - QUOTES_SHOWN, "more verified quote")), el("ol", { class: "xp-qs" }, ...ok.slice(QUOTES_SHOWN).map((q) => quoteItem(ctx, round, q)))));
  if (ev.length > ok.length) quotes.push(note(`${fmtInt(ev.length - ok.length)} more ${ev.length - ok.length === 1 ? "quote" : "quotes"} could not be matched to the text and ${ev.length - ok.length === 1 ? "is" : "are"} not shown.`));
  return group(
    "The judges’ review of this file",
    el(
      "div",
      { class: "xp-fd rf-review" },
      el(
        "div",
        { class: "xp-fd-l" },
        el("h3", { class: "xp-fd-title" }, words, mark ? el("span", { class: "xp-alarm" }, mark) : null),
        meta.length ? el("p", { class: "xp-fd-meta" }, ...meta.flatMap((m, i) => (i ? [" · ", m] : [m])).flat()) : null,
        who ? el("p", { class: "xp-fd-who" }, who) : null,
        r.reason ? el("p", { class: "xp-fd-reason" }, r.reason) : null
      ),
      el("div", { class: "xp-fd-r" }, ...quotes)
    )
  );
}

/* ---- every training record of the file ---- */

const MARK = { P: "✓", F: "✕", C: "◷", E: "!", "-": "–" };
const WORD = { P: "passed", F: "failed", C: "ran out of length", E: "error", "-": "no answer" };

/** one record per training row: the row, its question (in this test or not) and what the models did on that question;
 *  kind "paired" (sampled and scored) | "copy" (an answer to copy), reward "1" | "0" */
export function recordsOf(rv) {
  if (!rv) return [];
  const out = [];
  for (const x of [...rv.items, ...rv.others]) {
    const rows = x.inTest ? fileRows(x.q) : Array.isArray(x.q.rows) ? x.q.rows : [];
    for (const r of rows) {
      if (!r || !isNum(r.row)) continue;
      out.push({ id: x.id, x, row: r.row, kind: r.kind === "imitation" ? "copy" : "paired", reward: isNum(r.reward) && r.reward > 0 ? "1" : "0", a: typeof r.a === "string" && r.a !== "" ? r.a : null, match: r.match, inTest: x.inTest, before: beforeOf(x.q) });
    }
  }
  return out.sort((a, b) => a.row - b.row);
}

const kindWord = (r) => (r.kind === "copy" ? "an answer to copy" : r.reward === "1" ? "rewarded" : "penalised");

function marks(letters) {
  return el("span", { class: "rf-marks" }, ...[...letters].map((l) => el("span", { class: `rv-m ${l === "P" ? "p" : l === "C" ? "c" : "f"}`, title: WORD[l] || "no answer", role: "img", "aria-label": WORD[l] || "no answer" }, MARK[l] || "–")));
}

function recordColumns() {
  const off = { sortable: false };
  return [
    { key: "row", label: "Row", num: true, format: (v) => fmtInt(v) },
    { key: "q", label: "Question", ...off, cls: "rf-rq", get: (r) => r.x.q.text, format: (v, r) => mathText(el("span", { class: "rf-rqt", title: v || null }, firstLine(v) || r.id), firstLine(v)) },
    { key: "kind", label: "Row kind", ...off, format: (v, r) => kindWord(r) },
    { key: "a", label: "Its final answer", ...off, cls: "rf-ra", format: (v, r) => [mathAnswer(el("span", { class: "rf-ans", title: v || null }, v ?? "none"), v), r.match === false ? el("span", { class: "rv-neq", title: "This row’s answer is not the key" }, "≠ key") : null] },
    { key: "inTest", label: "This test", ...off, format: (v, r) => (v ? (r.x.easy ? "easy check" : "in it") : el("span", { class: "rf-dim" }, "not in it")) },
    { key: "d", label: "Defending model", ...off, get: (r) => (r.inTest ? String(r.x.q.d || "") : ""), format: (v) => (v ? marks(v) : el("span", { class: "rf-dim" }, "–")) },
    { key: "c", label: "Challenger", ...off, get: (r) => (r.inTest ? r.x.letter : ""), format: (v) => (v && v !== "-" ? marks(v) : el("span", { class: "rf-dim" }, "–")) },
    { key: "before", label: "Correct before", num: true, get: (r) => (r.before ? r.before.share : null), format: (v, r) => (r.before ? beforeText(r.before) : el("span", { class: "rf-dim" }, "—")) },
  ];
}

/** marks a text or an answer for the page's lazy maths (roundview.js typesets what carries data-pending, once on screen) */
function mathText(node, text) {
  if (/[$\\]/.test(text || "")) Object.assign(node.dataset, { mtext: text, pending: "1" });
  return node;
}

function mathAnswer(node, text) {
  if (typeof text === "string" && /[\\^_{}]/.test(text)) Object.assign(node.dataset, { tex: text, pending: "1" });
  return node;
}

export const beforeText = (b) => `${fmtPct(b.share, 0)} (${fmtInt(b.passes)} of ${fmtInt(b.answers)})`;

function firstLine(text) {
  return String(text || "").split("\n").map((t) => t.trim()).find(Boolean) || "";
}

/** the training records as one table (a record opens its question in the comparison below), sortable by row and by how
 *  often the defending model passed the question before */
export function recordsTable(ctx, round, recs) {
  const tbl = table({
    id: `rf-records-${round}`,
    caption: `The training records of round ${round}’s crowned file`,
    columns: recordColumns(),
    rows: recs,
    href: (r) => ctx.href({ round, g: "file", also: r.inTest ? undefined : true, q: r.id, row: r.row }),
    limit: 40,
    empty: "No record passes every filter chosen.",
  });
  tbl.classList.add("rf-records");
  return tbl;
}

/* ================================================================ the fold-out */

/** A fold-out: one line that says what is inside (the name, then a summary, then a state mark when there is one) and opens to
 *  it. The line is plainly a control: a bordered row with a chevron at the left and "Show" or "Hide" at the right, the whole
 *  row clickable, with hover and keyboard focus. With no body it is a plain sentence. onToggle(open, byReader): byReader is
 *  true when the reader clicked the line (an open set by code is not a choice to remember). Looks: css/roundview.css (rv-fo). */
export function foldOut({ name, reading, mark, open, onToggle, body, cls = "" }) {
  const text = el("span", { class: "rv-fo-text" }, name ? el("span", { class: "rv-fo-name" }, name) : null, reading ? el("span", { class: "rv-fo-read" }, reading) : null, mark ? el("span", { class: "rv-fo-mark" }, mark) : null);
  if (!body) return el("div", { class: `rv-fo is-plain ${cls}`.trim() }, el("p", { class: "rv-fo-line" }, text));
  const d = el("details", { class: `rv-fo ${cls}`.trim(), open: open || null });
  const summary = el("summary", { class: "rv-fo-line" }, el("span", { class: "rv-fo-chev", "aria-hidden": "true" }), text, el("span", { class: "rv-fo-cue", "aria-hidden": "true" }, el("span", { class: "rv-fo-show" }, "Show"), el("span", { class: "rv-fo-hide" }, "Hide")));
  let byReader = false;
  summary.addEventListener("click", () => (byReader = true));
  d.addEventListener("toggle", () => {
    if (onToggle) onToggle(d.open, byReader);
    byReader = false;
  });
  d.append(summary, el("div", { class: "rv-fo-body" }, ...[body].flat().filter(Boolean)));
  return d;
}

const LOSERS = ", and losing entries’ files aren’t published.";
const lowerFirst = (t) => (t ? t.charAt(0).toLowerCase() + t.slice(1) : t);
const bare = (t) => String(t || "").trim().replace(/\.$/, "");
const signal = (v) => fmtNum(v, 2);
const bar = (v) => String(Math.round(v * 100) / 100).replace("-", MINUS);

/** why a round has no training file to show, in the words of its outcome (readings.roundOutcome, roundNews): no entry took
 *  part; the round reached no decision (and why); the best entry cleared the crown bar but was not crowned (and why); no entry
 *  cleared it (the best signal against the bar) */
export function noFileSentence(core, round) {
  if (core.live && core.live.round === round) return "No training file yet: the round is still open.";
  const out = roundOutcome(core, round);
  const news = roundNews(core, round);
  const ents = news ? news.entries : [];
  if (!ents.length) return "No training file to show: no entry took part this round.";
  if (out && out.kind === "no_decision") {
    const why = (out.facts.find((f) => f.label === "Why") || {}).text;
    return `No training file to show: ${why ? lowerFirst(bare(why)) : "the round reached no decision"}${LOSERS}`;
  }
  const scored = ents.filter((e) => isNum(e.signal));
  if (!scored.length) return `No training file to show: no entry was scored this round${LOSERS}`;
  const best = scored.reduce((a, b) => (b.signal > a.signal ? b : a));
  if (!isNum(news.bar)) return `No training file to show: no entry was crowned this round (best signal ${signal(best.signal)})${LOSERS}`;
  const vs = `signal ${signal(best.signal)} against ${bar(news.bar)}`;
  if (best.signal < news.bar) return `No training file to show: no entry cleared the crown bar this round (best ${vs})${LOSERS}`;
  const who = isNum(best.uid) ? `the best entry, uid ${best.uid},` : "the best entry";
  const why = best.result === "failed the easy check" ? "failed the easy check" : best.result === "duplicate" ? "was a duplicate of another entry" : `was not crowned (${best.flags && best.flags.length ? best.flags[0] : best.result})`;
  return `No training file to show: ${who} cleared the crown bar (${vs}) but ${why}${LOSERS}`;
}

export function fileFold(core, ctx, { round, rv, open, onToggle, records = null, difficulty = null }) {
  const row = ctx.ix.rounds.get(round);
  if (!row) return null;
  if (!(row.outcome === "applied" && isNum(row.winner_uid))) return foldOut({ reading: noFileSentence(core, round), cls: "rf-none" });
  const name = "What the winner trained on";
  const b = ctx.ix.batches.get(round);
  if (!b) return foldOut({ name, reading: `uid ${row.winner_uid}${AP}s file is not published.` });
  const over = overLimit(b);
  const state = fileState(b);
  const info = rv && rv.file ? rv.file : null;
  const here = info ? (isNum(info.in_test) ? info.in_test : 0) + (isNum(info.in_easy) ? info.in_easy : 0) : isNum(b.test_overlap) ? b.test_overlap : null;
  const size = [isNum(b.n_prompts) ? plural(b.n_prompts, "question") : null, isNum(b.n_rows) ? plural(b.n_rows, "row") : null].filter(Boolean).join(", ");
  const reading = [size, over.length ? `over a limit: ${list(over)}` : "within every limit", here !== null ? `${fmtInt(here)} in this test` : null, difficulty && difficulty.avg ? `average difficulty ${difficulty.avg}` : null].filter(Boolean).join(" · ");
  const recs = records ? group("Its training records", records) : null;
  const body = [difficulty ? difficulty.node : null, ...profile(core, ctx, round, b), reviewPart(core, ctx, round, row.winner_uid), recs, poolFold(core, round)];
  return foldOut({ name, reading, mark: state ? stateMark(state) : null, open, onToggle, body, cls: "rf-file" });
}

/* ================================================================ pool changes */

const LEFT_WORD = { withdrawn: "broken", high: "too easy", low: "too hard", displaced: "rotated out" };
const BACK_WORD = { high: "as too easy", low: "as too hard", withdrawn: "as removed as broken", displaced: "rotated out earlier" };
const reasonWord = (k) => String(k).replace(/_/g, " ");
const countOf = (by, k) => (by && isNum(by[k]) ? by[k] : 0);

/** "997 broken questions removed, 9 too easy and 1 too hard retired, 53 rotated out" */
function leftPhrase(by) {
  const parts = [];
  if (countOf(by, "withdrawn")) parts.push(`${plural(countOf(by, "withdrawn"), "broken question")} removed`);
  const retired = [["high", "too easy"], ["low", "too hard"]].filter(([k]) => countOf(by, k)).map(([k, w]) => `${fmtInt(countOf(by, k))} ${w}`);
  if (retired.length) parts.push(`${list(retired)} retired`);
  if (countOf(by, "displaced")) parts.push(`${fmtInt(countOf(by, "displaced"))} rotated out`);
  for (const k of Object.keys(by || {})) if (!LEFT_WORD[k] && countOf(by, k)) parts.push(`${fmtInt(countOf(by, k))} ${reasonWord(k)}`);
  return parts.join(", ");
}

/** "997 retired ones returned", "62 new ones added", "62 added, 40 of them retired ones" */
function enteredPhrase(p) {
  const admitted = isNum(p.admitted) ? p.admitted : 0;
  if (!admitted) return "";
  const recycled = isNum(p.recycled) ? Math.min(p.recycled, admitted) : 0;
  if (recycled >= admitted) return `${fmtInt(admitted)} retired ${admitted === 1 ? "one" : "ones"} returned`;
  if (recycled > 0) return `${fmtInt(admitted)} added, ${fmtInt(recycled)} of them retired ones`;
  return `${fmtInt(admitted)} new ${admitted === 1 ? "one" : "ones"} added`;
}

function leftText(by) {
  if (!sum(Object.values(by))) return "None";
  const usual = ["high", "low", "withdrawn"];
  const parts = usual.map((k) => `${fmtInt(countOf(by, k))} ${k === "withdrawn" ? "removed as broken" : LEFT_WORD[k]}`);
  for (const k of Object.keys(by)) if (!usual.includes(k) && countOf(by, k) > 0) parts.push(`${fmtInt(countOf(by, k))} ${LEFT_WORD[k] || reasonWord(k)}`);
  return parts.join(", ");
}

function enteredText(p) {
  const admitted = isNum(p.admitted) ? p.admitted : 0;
  if (!admitted) return "None";
  const recycled = isNum(p.recycled) ? p.recycled : 0;
  const why = Object.entries(p.readmitted_by_reason || {})
    .filter(([, v]) => isNum(v) && v > 0)
    .map(([k, v]) => `${fmtInt(v)} ${BACK_WORD[k] || `as ${reasonWord(k)}`}`);
  const detail = why.length ? ` (${why.join(", ")})` : "";
  if (recycled >= admitted) return `${fmtInt(admitted)}, all re-admitted after an earlier retirement${detail}`;
  if (recycled > 0) return `${fmtInt(admitted)}, ${fmtInt(recycled)} of them re-admitted after an earlier retirement${detail}`;
  return `${fmtInt(admitted)}, all new`;
}

export function poolFold(core, round) {
  const row = (core.rounds || []).find((r) => r.round === round);
  const p = row && row.pool;
  if (!p || typeof p !== "object") return null;
  const by = p.retired_by_reason && typeof p.retired_by_reason === "object" ? p.retired_by_reason : {};
  const reading = [leftPhrase(by), enteredPhrase(p)].filter(Boolean).join(", ");
  if (!reading) return null;
  const facts = el(
    "dl",
    { class: "rf-facts" },
    el("div", {}, el("dt", {}, "Left"), el("dd", {}, leftText(by))),
    el("div", {}, el("dt", {}, "Entered"), el("dd", {}, enteredText(p)))
  );
  const names = sourceNames(core);
  const mix = sourceRow(null, p.mix, names);
  const after = mix ? el("div", { class: "rf-poolmix" }, el("h3", { class: "ui-kicker rf-gh" }, "The pool after the round"), el("div", { class: "rf-src" }, sourceKey(names), mix)) : null;
  const key = `${round}:pool`;
  return foldOut({ name: "Pool changes", reading: `${reading}.`, open: chosen.get(key) === true, onToggle: (o) => chosen.set(key, o), body: [facts, after].filter(Boolean), cls: "rf-pool" });
}
