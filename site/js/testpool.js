// testpool.js - the Test and pool page: can the test be trusted?
// Contract: render(mount, core, ctx), idempotent, clears mount itself; it never throws on missing data.
//
// Always open, top to bottom (DESIGN section 4, items 23 to 28; section 11.4 for the key checks; section 10.7 for the judges'
// results), the two things the owner acts on:
//   the lead                  readings.pageLead(core, "test")
//   Broken questions, by source   readings.brokenReading(core), the one share every page shows: the judges' rolling audit once it
//                             has enough rulings (bars from its byGroup, the one-off audit as history behind "How it is
//                             measured"), else the one-off audit over all its questions                          } side by side
//   Classifier screen of the pool   beside it: core.judge.screen, a text classifier's flags on every pool question and the
//                             judges' check of samples of flagged and unflagged ones; an estimate, never a state
//   Where the model disagrees with the key   readings.keyChecks(core): one group per list of KEY_LISTS that has rows, in its
//                             order, each its own table (10 rows, then "Show all"; ?expand=1 lists every row); a blind spot of
//                             the model is a good question: neutral, behind its own fold-out, never counted as a fault of the
//                             pool; a ruling a later re-check came out differently on carries a quiet "re-check differed" tag
// Then the rest behind fold-outs (foldset.js, the round page's control), closed by default, each with its block's key reading on
// its closed line (and the Open problem mark when its block carries one); a block with nothing to show has none. The address
// #<id> opens one and scrolls to it (#pool and #grader, the old section ids, lead to theirs):
//   quality      Question quality over time: the measured broken share, the confirmed wrong keys and unclear questions, the
//                guard's removals and judge stability, on one day axis (stored as aw-fold-quality, as before)
//   reasons      What is wrong with them: one table of reasons: core.audit.by_verdict, core.generator.withdrawn_by_reason and
//                .sidelined_by_category, named alike (core.generator is optional: the audit column stays)
//   grader       Grader check: core.rounds[].rollout: a clearly different value / differs in form, by source, this round and
//                pooled; the judges' sample of the passes that differ in form (core.judge.form_overall), the passes they did
//                not accept (form_rulings); folded, the per-round table with the judges' columns (form_rounds)
//   difficulty   Difficulty of the pool now: core.difficulty_now, three small histograms, one per source, shared scales
//   pool         Pool by source: core.rounds[].pool.mix now and 30 rounds earlier, with the swaps in between in a sentence (a
//                swap: a round that took at least 2% of the pool out, readings.swaps, the rule of the round's deck)
//   topics       What the pool covers: core.judge.topics, a row per topic, largest first: its pool share now (bar), the latest
//                test's (tick), its pool share over the window (a small line, one scale)
//   supply       Question supply: core.generator.epochs, newest 8, with the reserve and the miner questions in the pool
//   blind        (inside the key checks) the model's blind spots
// Charts follow the house rule: series names and colours in a key above the chart, values in the reading line and the hover,
// nothing printed on the marks (a bar list's value at its row's end is a table cell), no end labels or leader lines, three or
// four ticks an axis, and threshold and reference lines as series of the key.
// A part with no data says so (or is left out) instead of throwing; a judges' part with no data is left out entirely. Question
// ids link with qcard.questionLink, which writes href="#question?id=<id>" and goes through the router; round numbers link with
// ctx.href({ round }). Figures draw at the width their box gives them (at most 520 to 560 px) and switch to a compact
// one-column layout below NARROW.

import { el, svgEl, fmtInt, fmtNum, fmtPct, list as andList, mean, plural, pctTick, poolCounts, reasonLabel, relSpan, wilson } from "./util.js";
import { block, figure, goLink, lead, miniBar, mono, note, pair, seg, stateMark, table } from "./ui.js";
import { Plot, barRows, bodyWidth, glyph, groupColors, pal, tip } from "./charts.js";
import { BROKEN_LINE, KEY_LISTS, brokenOverTime, brokenReading, keyChecks, keyHistory, pageLead, problems, questionState, swaps } from "./readings.js";
import { roleOf, roleTag } from "./roles.js";
import { cardPath, questionLink } from "./qcard.js";
import { foldSet } from "./foldset.js";
import { isPhone } from "./stack.js";
import { OTHER, TOPIC_SWITCH, foldCounts, otherNote, rememberTopics, topicIds, topicName, topicsAll } from "./topics.js";

const GROUPS = ["miner", "original", "screened"]; // the order of the sources everywhere on this page
const NARROW = 440; // below this width a figure draws its compact, one-column layout
const POOL_BACK = 30; // "Pool by source" compares now with this many rounds earlier
const BAND = [0.2, 0.8]; // predicted pass rates that tell models apart
const CONSENSUS_SHARE = 0.8; // the pipeline's rule for "the model agrees with itself" (rollouts.rebuild_consensus)
const KEY_SHOWN = 10; // rows of each key-check group before "Show all"
const CROWNS_BACK = 10; // "What the pool covers" averages the crowned files of this many latest crowns
const EPOCHS_SHOWN = 8;
const TEST_FOLDS = ["quality", "reasons", "grader", "difficulty", "pool", "topics", "supply", "blind"]; // the fold-outs, in page order
const RAW_CHARS = 21; // keys and answers are raw LaTeX: cut here (their columns hold 21 monospace characters), the full text stays in the title

const num = (v) => (typeof v === "number" && Number.isFinite(v) ? v : null);
const arr = (v) => (Array.isArray(v) ? v : []);
const sum = (xs) => xs.reduce((s, x) => s + (num(x) ?? 0), 0);
const last = (xs) => (xs.length ? xs[xs.length - 1] : null);
const upper = (s) => (s ? s[0].toUpperCase() + s.slice(1) : s);
const byRound = (a, b) => a.round - b.round;
const isObj = (v) => !!v && typeof v === "object" && !Array.isArray(v);

function groupLabels(core) {
  return { miner: "Miner-submitted", original: "Original pool", screened: "Screened imports", ...(core.meta?.group_labels || {}) };
}

/** "rounds 176 to 181", "rounds 170, 172 and 181", "round 176" */
function roundsText(rs) {
  const a = [...rs].sort((x, y) => x - y);
  if (a.length === 1) return `round ${a[0]}`;
  const run = a.every((r, i) => i === 0 || r === a[i - 1] + 1);
  return run ? `rounds ${a[0]} to ${a[a.length - 1]}` : `rounds ${andList(a.map(String))}`;
}

/** a round's number as a link to its record */
const roundLink = (ctx, r, text = `round ${r}`) => el("a", { href: ctx.href({ round: r }) }, text);

/** a round as the page names it: "this round" for the latest, else a link "round 182" */
const roundWord = (core, ctx, r) => (r === core.meta?.latest_round ? "this round" : roundLink(ctx, r));

/* ================================================================ drawing helpers */

function svgRoot(w, h, label) {
  return svgEl("svg", { class: "tp-svg", width: w, height: h, viewBox: `0 0 ${w} ${h}`, role: "img", "aria-label": label });
}

const line = (x1, y1, x2, y2, cls) => svgEl("line", { x1, y1, x2, y2, class: cls });
const text = (x, y, str, cls = null, anchor = null) => svgEl("text", { x, y, class: cls, "text-anchor": anchor }, str);

/** a pixel-sharp coordinate for a one-pixel line */
const crisp = (v) => Math.round(v) + 0.5;

function hoverTip(node, content) {
  node.addEventListener("pointermove", (e) => tip.show(content, e.clientX, e.clientY));
  node.addEventListener("pointerleave", () => tip.hide());
}

const hitRect = (x, y, w, h) => svgEl("rect", { class: "tp-hit", x, y, width: w, height: h });

/** the step of a round axis: 1, 2 or 5 times a power of ten */
function niceStep(raw) {
  const p = 10 ** Math.floor(Math.log10(raw));
  const m = raw / p;
  return (m <= 1 ? 1 : m <= 2 ? 2 : m <= 5 ? 5 : 10) * p;
}

/** tick values 0, step, 2 step ... up to and including `top` */
function ticksTo(top, step) {
  const out = [];
  for (let i = 0; i * step <= top + step * 1e-6; i++) out.push(i * step);
  return out;
}

/** a top-rounded bar standing on a baseline */
function barPath(x0, x1, yTop, yBase) {
  const r = Math.min(2, (x1 - x0) / 2, yBase - yTop);
  return `M${x0},${yBase}V${yTop + r}Q${x0},${yTop} ${x0 + r},${yTop}H${x1 - r}Q${x1},${yTop} ${x1},${yTop + r}V${yBase}Z`;
}

/* ================================================================ chart keys */

// A chart's series names and colours go in a key above it, in the order the series are drawn, with the mark and colour the plot
// uses; a threshold or reference line or area is a series of the key. keyItems makes the entries from charts.js glyph kinds, or
// from the page's own marks for what glyph has no kind for. keyRow puts them on their own line above a chart; keyNode hands
// them to a figure's legend slot, which sits right above its plot.

const OWN_MARKS = new Set(["whisker", "dotrange", "tick", "spark", "zone"]);

/** the page's own key marks: a bar's 95% range ("whisker"), a dot with its range ("dotrange"), a topic's tick for the latest
 *  test ("tick"), a small line ("spark"), a shaded area ("zone") */
function keyMark(kind, color) {
  const s = svgEl("svg", { width: 16, height: 14, viewBox: "0 0 16 14", "aria-hidden": "true" });
  const stroke = { fill: "none", stroke: color, "stroke-width": 1.5, "stroke-linecap": "round" };
  if (kind === "whisker") s.append(svgEl("path", { d: "M2,4V10M2,7H14M14,4V10", ...stroke }));
  else if (kind === "dotrange") s.append(svgEl("path", { d: "M5,1H11M8,1V13M5,13H11", ...stroke }), svgEl("circle", { cx: 8, cy: 7, r: 3.5, fill: color }));
  else if (kind === "tick") s.append(svgEl("line", { x1: 8, x2: 8, y1: 1, y2: 13, stroke: color, "stroke-width": 2 }));
  else if (kind === "spark") s.append(svgEl("path", { d: "M1,10L5,6L9,8L15,3", ...stroke, "stroke-linejoin": "round" }));
  else if (kind === "zone") s.append(svgEl("rect", { x: 1.5, y: 1.5, width: 13, height: 11, rx: 1, fill: color, stroke: pal().axis, "stroke-width": 1 }));
  return s;
}

/** the entries of a key: [{ kind, color, label } | { node, label }] -> <span.ui-key> nodes */
function keyItems(items) {
  return items.map((it) => el("span", { class: "ui-key" }, it.node || (OWN_MARKS.has(it.kind) ? keyMark(it.kind, it.color) : glyph(it.kind, it.color)), it.label));
}

/** a key on its own line above a chart */
function keyRow(items) {
  return el("div", { class: "ui-legend tp-chartkey" }, ...keyItems(items));
}

/** a key for a figure's legend slot (right above its plot) */
function keyNode(items) {
  const f = document.createDocumentFragment();
  f.append(...keyItems(items));
  return f;
}

/** ticks for a 0-based share axis with three or four ticks: { top, step } with `top` at least `peak` */
function shareTicks(peak) {
  const step = [0.05, 0.1, 0.2, 0.25, 0.5].find((st) => Math.ceil(peak / st - 1e-9) <= 3) ?? 0.5;
  return { top: Math.min(1, Math.max(step, Math.ceil(peak / step - 1e-9) * step)), step };
}

/* ================================================================ Broken questions, by source */

// One rule, one function: readings.brokenReading(core) gives the share every page shows. Its source is the judges' rolling audit
// once that has enough rulings ("rolling"), else the one-off audit over all its questions ("audit"). The reading, its range
// and the bars all come from it, so the figure cannot differ from the page's lead; the one-off audit, once superseded, is
// history and lives behind "How it is measured".

const BROKEN_NAME = "Broken questions, by source";
const ROLLING_MIN = 30; // readings.js ROLLING_MIN (not exported): the rolling audit gives the share from this many rulings

const rangeText = (r) => (r.lo !== null && r.hi !== null ? `${fmtNum(r.lo * 100, 1)} to ${fmtPct(r.hi, 1)}` : "");
const capFirst = (s) => (s ? s.charAt(0).toUpperCase() + s.slice(1) : "");
const sentence = (s) => (s ? capFirst(String(s).trim().replace(/[.;,\s]+$/, "")) + "." : "");
const sentences = (v) => arr(Array.isArray(v) ? v : [v]).filter((s) => typeof s === "string" && s.trim()).map(sentence).join(" ");

/** the one-off audit in one sentence: "200 test questions from rounds 176 to 181, audited by two independent model passes." */
function oneOffText(audit) {
  const from = audit.rounds?.length ? ` from ${roundsText(audit.rounds)}` : "";
  return `${fmtInt(audit.n)} test questions${from}, ${audit.method || "audited by two independent model passes"}.`;
}

/** the reading's bars: one per source of its byGroup (the order of GROUPS first), then all of them */
function brokenRows(core, br, totalLabel) {
  const gl = groupLabels(core);
  const by = isObj(br.byGroup) ? br.byGroup : {};
  const keys = [...GROUPS.filter((k) => isObj(by[k])), ...Object.keys(by).filter((k) => !GROUPS.includes(k) && isObj(by[k]))];
  const rows = keys.map((k) => {
    const g = by[k];
    const n = num(g.n) ?? 0;
    const broken = num(g.broken) ?? 0;
    return { label: gl[k] || k, n, broken, value: num(g.value) ?? (n > 0 ? broken / n : 0), lo: num(g.lo), hi: num(g.hi) };
  });
  const n = num(br.n) ?? 0;
  rows.push({ label: totalLabel, n, broken: num(br.broken) ?? Math.round(br.value * n), value: br.value, lo: num(br.lo), hi: num(br.hi), total: true });
  return rows;
}

/** What the rolling audit has found while it has fewer than ROLLING_MIN rulings (""): "A rolling audit by two judges has ruled
 *  12 questions so far: 8% broken (1% to 35%). It takes over at 30." */
function rollingSoFar(core) {
  const ra = core.judge?.audit;
  if (!isObj(ra) || !(num(ra.n) > 0)) return "";
  const r = isObj(ra.rate) ? ra.rate : {};
  const range = num(r.lo) !== null && num(r.hi) !== null ? ` (${fmtPct(r.lo, 0)} to ${fmtPct(r.hi, 0)})` : "";
  const found = num(r.value) !== null ? `: ${fmtPct(r.value, 0)} broken${range}` : "";
  return `A rolling audit by two judges has ruled ${plural(ra.n, "question")} so far${found}.${ra.n < ROLLING_MIN ? ` It takes over at ${fmtInt(ROLLING_MIN)}.` : ""}`;
}

/** brokenReading's `history` (the one-off audit the rolling audit replaced) in words: its own sentences, or from its counts
 *  { n, broken, value }: "A one-off audit of 200 questions before the rolling audit found 13% broken (26 of 200)." */
function historyText(h) {
  if (typeof h === "string" || Array.isArray(h)) return sentences(h);
  if (!isObj(h) || !(num(h.n) > 0) || num(h.value) === null) return "";
  const counts = num(h.broken) !== null ? ` (${fmtInt(h.broken)} of ${fmtInt(h.n)})` : "";
  return `A one-off audit of ${plural(h.n, "question")} before the rolling audit found ${fmtPct(h.value, 0)} broken${counts}.`;
}

/** "How it is measured": the rolling audit's sample and rule, then the one-off audit as history; or the one-off audit alone */
function brokenHow(core, br) {
  const whisker = (noun) => `The line on each bar is the 95% range (Wilson interval); it is wide where few questions were ${noun}.`;
  if (br.source !== "rolling") {
    const audit = isObj(core.audit) ? core.audit : null;
    return [audit ? oneOffText(audit) : "", "A question counts as broken when its verdict is anything other than sound.", whisker("audited")].filter(Boolean).join(" ");
  }
  const ra = isObj(core.judge?.audit) ? core.judge.audit : {};
  const disputed = num(br.disputed) ?? num(ra.disputed) ?? 0;
  const rule = `A question counts as broken only when both judges agree; ${disputed === 1 ? "1 the judges disputed is" : `${fmtInt(disputed)} the judges disputed are`} not counted.`;
  const sample = sentences(br.note ?? ra.note);
  const method = core.judge?.method ? sentence(core.judge.method) : "";
  const history = historyText(br.history) || (isObj(core.audit) && num(core.audit.n) > 0 ? `Before it, a one-off audit: ${oneOffText(core.audit)}` : "");
  return [el("p", {}, [sample, method, rule].filter(Boolean).join(" ")), el("p", {}, whisker("checked")), history ? el("p", {}, history) : null].filter(Boolean);
}

function brokenFigure(core) {
  const br = brokenReading(core);
  if (!br || num(br.value) === null || !(num(br.n) > 0)) return { el: figure({ name: BROKEN_NAME, context: "No audit yet.", width: 520 }).el };
  const rolling = br.source === "rolling";
  const range = num(br.lo) !== null && num(br.hi) !== null ? ` (${fmtPct(br.lo, 0)} to ${fmtPct(br.hi, 0)})` : "";
  const context = rolling
    ? [`of ${fmtInt(br.n)} test questions checked by two judges were broken${range}`, ...(num(br.newestAt) !== null ? ["; newest ruling ", relSpan(br.newestAt)] : []), "."]
    : [`of ${fmtInt(br.n)} questions in a one-off audit were broken${range}.`, rollingSoFar(core)].filter(Boolean).join(" ");
  const P = pal();
  const legend = keyNode([{ kind: "bar", color: P.accent, label: "Share broken" }, { kind: "whisker", color: P.ink, label: "Its 95% range" }]);
  const fig = figure({ name: BROKEN_NAME, reading: fmtPct(br.value, 0), context, legend, how: brokenHow(core, br), width: 520 });
  const rows = brokenRows(core, br, rolling ? "All checked questions" : "All audited questions");
  const noun = rolling ? "checked" : "audited";
  return {
    el: fig.el,
    draw: () => {
      drawBroken(fig.plot, rows, noun);
      fig.plot.append(tableView(() => brokenTable(rows, noun)));
    },
  };
}

/** the bars' numbers, each share with its 95% range */
function brokenTable(rows, noun) {
  const columns = [
    { key: "label", label: "Source", sortable: false },
    { key: "n", label: upper(noun), num: true, sortable: false, format: (v) => fmtInt(v) },
    { key: "broken", label: "Broken", num: true, sortable: false, format: (v) => fmtInt(v) },
    { key: "value", label: "Share broken", num: true, sortable: false, format: (v) => fmtPct(v, 1) },
    { key: "range", label: "95% range", num: true, sortable: false, get: (r) => r, format: (r) => (r.lo !== null && r.hi !== null ? `${fmtPct(r.lo, 1)} to ${fmtPct(r.hi, 1)}` : null) },
  ];
  return table({ columns, rows, caption: `Share of ${noun} questions found broken, by source` });
}

/** `noun` names what was counted: "audited" (the one-off audit) or "checked" (the judges' rolling audit) */
function drawBroken(host, rows, noun) {
  const W = bodyWidth(host, 280);
  const wide = W >= NARROW;
  const { top, step } = shareTicks(Math.max(0.05, ...rows.map((r) => r.hi ?? r.value)));
  const ticks = ticksTo(top, step);
  const x0 = wide ? 164 : 0;
  const x1 = wide ? W - 64 : W;
  const x = (v) => x0 + (Math.min(v, top) / top) * (x1 - x0);
  const pitch = wide ? 48 : 68;
  const gap = 16; // before the row that sums up the others
  const rowTop = (i) => 2 + i * pitch + (rows[i].total ? gap : 0);
  const mid = (i) => rowTop(i) + (wide ? pitch / 2 : 46); // the centre of row i's bar
  const bottom = rowTop(rows.length - 1) + pitch;
  const svg = svgRoot(W, bottom + 26, `Share of ${noun} questions found broken, by source: ${rows.map((r) => `${r.label} ${fmtPct(r.value, 1)}`).join(", ")}`);
  const accent = pal().accent;
  const grid = svgEl("g", {});
  const marks = svgEl("g", {});
  const labels = svgEl("g", {});
  const hits = svgEl("g", {});
  svg.append(grid, marks, labels, hits);

  for (const t of ticks) {
    const gx = crisp(x(t));
    const cls = t === 0 ? "tp-axis" : "tp-grid";
    if (wide) grid.append(line(gx, 0, gx, bottom, cls));
    else rows.forEach((_, i) => grid.append(line(gx, mid(i) - 10, gx, mid(i) + 10, cls)));
    labels.append(text(x(t), bottom + 17, pctTick(t), null, !wide && t === 0 ? "start" : !wide && t === top ? "end" : "middle"));
  }
  const sepY = crisp(rowTop(rows.length - 1) - gap / 2);
  grid.append(line(0, sepY, W, sepY, "tp-hair"));

  rows.forEach((r, i) => {
    const cy = mid(i);
    if (x(r.value) - x(0) > 0) marks.append(svgEl("rect", { class: "tp-bar", x: x(0), y: cy - 6, width: Math.max(2, x(r.value) - x(0)), height: 12, rx: 2 }));
    if (r.lo !== null && r.hi !== null) {
      const d = `M${x(r.lo)},${cy - 4}V${cy + 4}M${x(r.lo)},${cy}H${x(r.hi)}M${x(r.hi)},${cy - 4}V${cy + 4}`;
      marks.append(svgEl("path", { class: "tp-whisk", d }));
    }
    const counts = `${fmtInt(r.broken)} of ${fmtInt(r.n)}`;
    // the row's name and counts, and its value at the row's end: a table's cells; the range is the whisker, its numbers in the
    // hover and the table view
    if (wide) {
      labels.append(text(0, cy - 3, r.label, "tp-name"), text(0, cy + 13, counts, "tp-sub"));
      labels.append(text(W, cy + 5, fmtPct(r.value, 1), "tp-val", "end"));
    } else {
      const y = rowTop(i);
      labels.append(text(0, y + 14, r.label, "tp-name"), text(W, y + 14, fmtPct(r.value, 1), "tp-val", "end"));
      labels.append(text(0, y + 31, counts, "tp-sub"));
    }
    const hit = hitRect(0, rowTop(i), W, pitch);
    hoverTip(hit, {
      title: r.label,
      sub: `${counts} ${noun} questions were broken`,
      groups: [{ rows: [{ label: "Share broken", text: fmtPct(r.value, 1), color: accent, kind: "bar" }, ...(rangeText(r) ? [{ label: "95% range", text: `${fmtPct(r.lo, 1)} to ${fmtPct(r.hi, 1)}` }] : [])] }],
    });
    hits.append(hit);
  });
  host.append(svg);
}

/* ================================================================ Classifier screen of the pool */

// core.judge.screen: a text classifier's five yes-or-no flags on every question in the pool, and the two judges' check of a
// random sample of flagged questions (how many of the flags are right) and of unflagged ones (how many broken questions the
// flags miss). An estimate beside the measured broken share, never a second headline: it drives no state mark. When its
// estimate and the rolling audit's share differ by more than their ranges allow, one quiet sentence says so.

// the flags in plain words (affinewatch/judge/jevscan.SCREEN_QUESTIONS: what the classifier is asked for each)
const FLAG_WORDS = {
  unclear: "unclear as written",
  needs_figure: "needs a figure",
  multiple_answers: "several valid answers",
  partial_key: "key covers part of the answer",
  proof_style: "asks for a proof",
};
const SCREEN_FETCH = 8; // question cards fetched at a time for the table view's flags

/** a share as a sample supports it: whole percents, one decimal under 1% */
const samplePct = (v) => (v >= 0.0005 && v < 0.0095 ? fmtPct(v, 1) : fmtPct(v, 0));
const sampleRange = (r) => (num(r?.lo) !== null && num(r?.hi) !== null ? ` (${samplePct(r.lo)} to ${samplePct(r.hi)})` : "");

/** the screen when it has screened any question, else null */
function screenOf(core) {
  const s = core.judge?.screen;
  return isObj(s) && num(s.screened) > 0 ? s : null;
}

/** The screen's sentence: what the judges' check found and the estimate it gives, or that the checks have not run */
function screenContext(s) {
  const pool = `of ${fmtInt(s.screened)} pool questions`;
  const conf = isObj(s.confirmed_rate) ? s.confirmed_rate : {};
  const miss = isObj(s.miss_rate) ? s.miss_rate : {};
  if (!(num(s.flagged_checked) > 0) || num(conf.value) === null) return `${pool}. Checks tonight.`;
  let text = `${pool}; both judges confirmed ${samplePct(conf.value)} of a sample of ${fmtInt(s.flagged_checked)}${sampleRange(conf)}`;
  if (num(s.unflagged_checked) > 0 && num(miss.value) !== null) {
    const missed = num(s.est_missed) !== null ? `, about ${fmtInt(Math.round(s.est_missed))} missed` : "";
    text += `, and found ${samplePct(miss.value)} broken among ${fmtInt(s.unflagged_checked)} unflagged ones${sampleRange(miss)}${missed}`;
  }
  text += ".";
  if (num(s.est_broken) !== null) text += ` That puts the pool at about ${plural(Math.round(s.est_broken), "broken question")}.`;
  return text;
}

/** The screen's estimate as a share of the pool, with a range from the two sampled rates' ranges: { value, lo, hi } or null */
function screenShare(s) {
  const conf = isObj(s.confirmed_rate) ? s.confirmed_rate : {};
  const miss = isObj(s.miss_rate) ? s.miss_rate : {};
  const n = num(s.screened);
  const f = num(s.flagged);
  if (!(n > 0) || f === null || num(s.est_broken) === null) return null;
  const u = n - f;
  const at = (k) => (num(conf[k]) !== null && num(miss[k]) !== null ? (conf[k] * f + miss[k] * u) / n : null);
  return { value: s.est_broken / n, lo: at("lo"), hi: at("hi") };
}

/** One quiet sentence when the screen's estimate and the rolling audit's share, both as shares of the pool, differ by more
 *  than their ranges allow ("" when they agree, or either is missing) */
function screenAgainstAudit(s, br) {
  const e = screenShare(s);
  if (!e || e.lo === null || e.hi === null || !br || br.source !== "rolling" || num(br.lo) === null || num(br.hi) === null) return "";
  const side = e.lo > br.hi ? "higher" : e.hi < br.lo ? "lower" : null;
  if (!side) return "";
  return `The screen's estimate, about ${samplePct(e.value)} of the pool${sampleRange(e)}, is ${side} than the rolling audit's ${samplePct(br.value)}${sampleRange(br)} by more than their ranges allow.`;
}

function screenHow(s) {
  const thr = num(s.threshold) ?? 0.8;
  return [
    el("p", {}, "A text classifier (", mono(String(s.model || "unnamed")), `) reads the text and the answer key of every question in the pool and answers five yes-or-no questions about it, each with a probability: is the wording unclear, does it depend on a missing figure, has it several valid answers while the key gives one, does the key cover only part of what is asked, is it a proof rather than a question with one final answer. A flag counts at ${fmtPct(thr, 0)} or more; a question can carry several. A flag is not a ruling.`),
    el("p", {}, "The two judges then check random samples: flagged questions, for the share whose flag is right (both judges find the question broken), and unflagged ones, for the share of broken questions the flags miss. The estimate of broken questions in the pool is the first share times the flagged questions plus the second times the unflagged ones, each share with its 95% range."),
  ];
}

/** what the judges ruled on a checked question, in the page's words (an audit ruling: the first judge alone passes a question;
 *  anything it flags goes to the second) */
function screenRuling(v) {
  if (v.verdict === "disputed" || v.status === "disputed") return "Judges disagree";
  const words = AUDIT_WORDS[v.verdict] || upper(reasonLabel(v.verdict));
  if (v.broken === true) return `${words} (both judges)`;
  if (v.verdict === "ok") return "Sound (one judge)";
  return words;
}

// an audit ruling's verdict in the words of the key checks' labels
const AUDIT_WORDS = { wrong_key: "Wrong key", partial_key: "Key covers part of the answer", ill_posed: "Ill-posed", needs_figure: "Needs a figure", multiple_answers: "Several valid answers" };

const RULING_RANK = (v) => (v.broken === true ? 0 : v.verdict === "disputed" || v.status === "disputed" ? 1 : 2);

/** The checked questions with their flags (from each question's card: the classifier's probabilities), the judges' ruling and
 *  where the question is now. The flags arrive as the cards load. */
function screenTable(core, ctx, s) {
  const thr = num(s.threshold) ?? 0.8;
  const rows = arr(core.judge?.screen_checks)
    .filter((v) => isObj(v) && typeof v.qid === "string" && v.qid)
    .map((v) => ({ qid: v.qid, v, state: questionState(core, v.qid), flags: undefined }))
    .sort((a, b) => RULING_RANK(a.v) - RULING_RANK(b.v) || Number(a.state !== "in use") - Number(b.state !== "in use") || byQidAsc(a, b));
  const flagText = (r) => (r.flags === undefined ? "…" : r.flags === null ? "not known" : r.flags.length ? r.flags.join(", ") : "none");
  const columns = [
    { key: "qid", label: "Question", format: (v) => qidLink(ctx, v) },
    { key: "ruling", label: "The judges", wrap: true, get: (r) => screenRuling(r.v) },
    { key: "state", label: "Now", get: (r) => r.state, format: (v) => stateCell(v) },
    { key: "flags", label: "Flags", wrap: true, format: (_, r) => el("span", { class: "tp-flags", "data-qid": r.qid }, flagText(r)) },
  ];
  const t = table({ columns, rows, limit: KEY_SHOWN, caption: "The questions of the screen's samples, with the judges' rulings", empty: "No checked question yet." });
  t.classList.add("tp-screen-table");
  openRowLink(t);
  loadFlags(rows, thr, (r) => {
    for (const span of t.querySelectorAll(`span.tp-flags[data-qid="${CSS.escape(r.qid)}"]`)) span.textContent = flagText(r);
  });
  return t;
}

const byQidAsc = (a, b) => (a.qid < b.qid ? -1 : a.qid > b.qid ? 1 : 0);

/** fetch the rows' cards a few at a time and keep each question's flags (null when its card has none or fails to load) */
function loadFlags(rows, thr, done) {
  const queue = [...rows];
  const next = () => {
    const r = queue.shift();
    if (!r) return;
    fetch(cardPath(r.qid))
      .then((res) => (res.ok ? res.json() : null))
      .catch(() => null)
      .then((card) => {
        const probs = isObj(card?.llm_screen) ? card.llm_screen : null;
        r.flags = probs ? Object.entries(probs).filter(([, p]) => num(p) !== null && p >= thr).map(([k]) => FLAG_WORDS[k] || k) : null;
        done(r);
        next();
      });
  };
  for (let i = 0; i < SCREEN_FETCH; i++) next();
}

/** "Classifier screen of the pool": the flagged questions, what the judges' check found, the flags as a short bar list, and the
 *  checked questions in a table view. Nothing without a screen. */
function screenBlock(core, ctx) {
  const s = screenOf(core);
  if (!s) return null;
  const P = pal();
  const flags = Object.entries(isObj(s.by_flag) ? s.by_flag : {})
    .filter(([, n]) => num(n) > 0)
    .sort((a, b) => b[1] - a[1]);
  const fig = figure({ name: "Classifier screen of the pool", reading: `${fmtInt(num(s.flagged) ?? 0)} flagged`, context: screenContext(s), how: screenHow(s), width: 520 });
  fig.el.classList.add("tp-screen");
  if (flags.length) {
    const max = Math.max(...flags.map(([, n]) => n));
    fig.plot.append(barRows(flags.map(([k, n]) => ({ label: upper(FLAG_WORDS[k] || String(k).replace(/_/g, " ")), value: n, color: P.accent, text: fmtInt(n) })), { max, cls: "tp-flagbars" }));
  }
  const against = screenAgainstAudit(s, brokenReading(core));
  if (against) fig.plot.append(note(against));
  if (arr(core.judge?.screen_checks).length) fig.plot.append(tableView(() => screenTable(core, ctx, s)));
  return { el: fig.el };
}

/* ================================================================ What is wrong with them */

// the audit, the removed list and the refused submissions name one reason three ways
const REASON_CODE = { multiple_answers: "multi_answer", wrong_key: "bad_key" };

const reasonCode = (k) => {
  const c = String(k).toLowerCase().replace(/[\s-]+/g, "_");
  return REASON_CODE[c] || c;
};
const reasonName = (code) => upper(reasonLabel(code));

/** the counts of each record that the core carries: { key, head, sub, counts: { code: n } } */
function reasonSources(core) {
  const audit = core.audit;
  const gen = core.generator;
  const tally = (obj, skipOk = false) => {
    const out = {};
    for (const [k, n] of Object.entries(obj || {})) if (num(n) !== null && n > 0 && !(skipOk && String(k).toLowerCase() === "ok")) out[reasonCode(k)] = (out[reasonCode(k)] || 0) + n;
    return out;
  };
  const found = tally(audit?.by_verdict, true);
  const removed = tally(gen?.withdrawn_by_reason);
  const refused = tally(gen?.sidelined_by_category);
  return [
    { key: "audit", head: "Found by the audit", sub: audit && num(audit.n) !== null ? `of ${fmtInt(audit.n)}` : "", counts: found },
    { key: "removed", head: "Removed from the pool", sub: `${fmtInt(sum(Object.values(removed)))} in all`, counts: removed },
    { key: "refused", head: "Refused when submitted", sub: `${fmtInt(sum(Object.values(refused)))} in all`, counts: refused },
  ].filter((s) => Object.keys(s.counts).length);
}

/** one line that says what each column counts, for the columns the core carries */
function reasonsSub(sources) {
  const has = (key) => sources.some((s) => s.key === key);
  if (sources.length === 1 && has("audit")) return "The reasons the audit gave for the questions it found broken.";
  return [
    sources.length > 1 ? `The same reasons, counted ${sources.length === 3 ? "three" : "two"} ways.` : "",
    has("removed") ? "Removed is miner-submitted questions taken out of the pool as broken." : "",
    has("refused") ? "Refused is submissions the generator's checks turned away." : "",
  ]
    .filter(Boolean)
    .join(" ");
}

function reasonsBlock(core) {
  const sources = reasonSources(core);
  if (!sources.length) {
    const b = block({ title: "What is wrong with them" });
    b.body.append(el("p", { class: "ui-empty" }, "No reasons recorded yet."));
    return { el: b.el };
  }
  const b = block({ title: "What is wrong with them", sub: reasonsSub(sources) });
  const codes = new Set(sources.flatMap((s) => Object.keys(s.counts)));
  const rows = [...codes].map((code) => ({ code, label: reasonName(code), ...Object.fromEntries(sources.map((s) => [s.key, s.counts[code] ?? null])) }));
  const by = (key) => (a, c) => (c[key] ?? -1) - (a[key] ?? -1); // largest first, missing last
  rows.sort((a, c) => by("removed")(a, c) || by("refused")(a, c) || by("audit")(a, c) || a.label.localeCompare(c.label));
  const columns = [{ key: "label", label: "Reason", sortable: true }];
  for (const s of sources) {
    const max = Math.max(...Object.values(s.counts));
    columns.push({
      key: s.key,
      label: el("span", {}, s.head, s.sub ? el("span", { class: "tp-hsub" }, s.sub) : null),
      num: true,
      format: (v) => (v === null ? null : el("span", { class: "tp-cell" }, el("span", { class: "tp-n" }, fmtInt(v)), miniBar(v, max))),
    });
  }
  const first = sources.find((s) => s.key === "removed") || sources.find((s) => s.key === "refused") || sources[0];
  const t = table({ columns, rows, sort: { key: first.key, dir: "desc" }, id: "tp-reasons", caption: "Reasons questions were found broken, removed or refused" });
  t.classList.add("tp-reasons");
  b.body.append(t);
  return { el: b.el };
}

/* ================================================================ Where the model disagrees with the key */

// Every list, count and label comes from readings.keyChecks; the titles from readings.KEY_LISTS. A blind spot of the model (the
// key is right, the model confidently wrong) is a good question: its group is neutral and folded, with no state mark, and no
// word here calls it, or a question nobody has checked, a fault. Only the two lists of faults both judges agree on carry the
// "Open problem" mark, once, in their title line, and only while one of their questions is in use.

const KEY_TITLE = "Where the model disagrees with the key";
const KEY_SUB = `Questions where at least ${fmtPct(CONSENSUS_SHARE, 0)} of the model’s answers agree with each other and not with the key. Each is a wrong key, an unclear question or a blind spot of the model; only the first two are faults of the pool.`;
const PENDING_SUB = "Least-reached first: where no model has reached the key, the key may be wrong.";
const BLIND_SUB = "Good questions the model gets wrong. They count under Why the model fails on Progress, not as faults of the pool.";
const FAULTS = new Set(["wrong", "unclear"]);

// a row's pool state as keyChecks gives it: in the State column, and in the counts of a group's title line (in this order)
const STATE_WORD = { "in use": "In use", withdrawn: "Removed as broken", retired: "Left the pool" };
const STATE_COUNT = [["withdrawn", "removed as broken"], ["retired", "left the pool"]];
const UNKNOWN = "Not known";
const UNKNOWN_TITLE = "The pool’s records on this page do not say whether this question is still in use.";

const AGREEMENT_TITLE = "Share of the model’s answers that gave this same answer";
const REACH_TITLE = "Answers by any model (the defending model, a winner or another entry) that passed, of all its answers read. Entries whose training file held the answer keys do not count.";

// one judge's ruling on a key, in plain words
const VERDICT_WORDS = {
  model_wrong: "Key is right",
  key_ok: "Key is right",
  ok: "Key is right",
  wrong_key: "Key is wrong",
  both_wrong: "Key and model both wrong",
  partial_key: "Key is incomplete",
  ill_posed: "Ill-posed",
  needs_figure: "Needs a figure",
  multiple_answers: "Several valid answers",
};

/** a raw LaTeX key or answer in the monospace, cut when long; the whole text is in the title */
function rawText(value) {
  const s = String(value ?? "");
  const long = s.length > RAW_CHARS;
  const m = mono(long ? `${s.slice(0, RAW_CHARS - 1)}…` : s);
  m.classList.add("tp-raw");
  if (long) m.title = s;
  return m;
}

/** a question id linked to its record; an id longer than its column (13 characters) is whole on hover */
const qidLink = (ctx, id) => questionLink(ctx, id, mono(id), { class: "tp-qlink", title: String(id).length > 13 ? id : null });

/** a row's pool state: "in use", "withdrawn", "retired" (or another word the data uses), null when not known */
const stateOf = (r) => (r.inUse ? "in use" : (typeof r.state === "string" && r.state) || null);

function stateCell(s) {
  if (!s) return el("span", { class: "tp-na", title: UNKNOWN_TITLE }, UNKNOWN);
  return STATE_WORD[s] || upper(String(s).replace(/_/g, " "));
}

/** The State column of a list in one line, in use first (the number keyChecks counts): "27 in use · 15 removed as broken" */
function tallyText(rows, inUse) {
  const n = new Map();
  for (const r of rows) {
    const s = stateOf(r);
    if (s !== "in use") n.set(s, (n.get(s) || 0) + 1);
  }
  const words = [...STATE_COUNT, ...[...n.keys()].filter((s) => s && !STATE_COUNT.some(([k]) => k === s)).map((s) => [s, String(s).replace(/_/g, " ")]), [null, "not known"]];
  return [`${fmtInt(inUse)} in use`, ...words.filter(([s]) => n.get(s) > 0).map(([s, w]) => `${fmtInt(n.get(s))} ${w}`)].join(" · ");
}

/** the second half of an unclear question's label: "Unclear question: needs a figure" -> "Needs a figure" */
function unclearWhat(label) {
  const i = String(label || "").indexOf(": ");
  return i >= 0 ? upper(label.slice(i + 2)) : null;
}

/** The judges' own answers to a question whose key both find wrong: judge A's, and judge B's when it differs; both on hover */
function judgesAnswer(v) {
  const a = String(v?.a?.answer ?? "").trim();
  const b = String(v?.b?.answer ?? "").trim();
  const same = a.replace(/\s+/g, "").toLowerCase() === b.replace(/\s+/g, "").toLowerCase();
  const parts = [a, same ? "" : b].filter(Boolean);
  if (!parts.length) return null;
  const title = a && b && !same ? `Judge A: ${a}\nJudge B: ${b}` : parts[0];
  return el("span", { class: "mono tp-raw", title }, ...parts.flatMap((p, i) => (i ? [el("span", { class: "tp-sep" }, " · "), p] : [p])));
}

/** One judge's ruling in plain words, its own answer and reason on hover; "No ruling" when that judge did not rule */
function judgeCell(op, who) {
  if (!isObj(op) || !op.verdict) return el("span", { class: "tp-na" }, "No ruling");
  const words = VERDICT_WORDS[op.verdict] || upper(reasonLabel(op.verdict));
  const title = [op.answer ? `Judge ${who}${"’"}s answer: ${op.answer}` : "", op.reason || ""].filter(Boolean).join("\n");
  return el("span", { title: title || null }, words);
}

/** "30 of 122" with a bar of the share (0 to 100% of the answers), "never, in 26 answers", or nothing when not counted */
function reachCell(reach) {
  if (!isObj(reach) || !reach.known) return null;
  if (!reach.reached) return el("span", { class: "tp-reach" }, miniBar(0, 1), el("span", {}, `never, in ${plural(num(reach.tries) ?? 0, "answer")}`));
  return el("span", { class: "tp-reach" }, miniBar(num(reach.share) ?? 0, 1), el("span", {}, `${fmtInt(reach.passes)} of ${fmtInt(reach.tries)}`));
}

const checkedBy = (r) => (r.ruling && (r.ruling.status === "agreed" || isObj(r.ruling.b)) ? "Both judges" : "One judge");

// a re-check's verdict in the page's own words: a key check's (VERDICT_WORDS), a form check's, or a dispute
const RECHECK_WORDS = { ...VERDICT_WORDS, equivalent: "The same answer as the key", wrong: "A wrong answer", unclear: "Unclear", disputed: "The judges disagree" };
const RECHECK_BY = { agreed: " (both judges)", single: " (one judge)" };

/** The quiet tag of a ruling that a later re-check (same models, same prompt) came out differently: grey, no state mark; the
 *  date and the re-check's verdict on hover. The ruling itself stands. null for any other ruling. */
function recheckTag(ruling) {
  if (!isObj(ruling) || ruling.unstable !== true) return null;
  const rc = isObj(ruling.recheck) ? ruling.recheck : {};
  const day = dayOf(rc.date);
  const words = RECHECK_WORDS[rc.verdict] || (rc.verdict ? upper(reasonLabel(rc.verdict)) : "");
  const title = `${day !== null ? `Re-checked on ${dayText(day)}` : "Re-checked"}${words ? `: ${words.charAt(0).toLowerCase()}${words.slice(1)}${RECHECK_BY[rc.status] || ""}` : ""}. The ruling shown stands.`;
  return el("span", { class: "tp-recheck", title }, "re-check differed");
}

/** a cell's content followed by the row ruling's re-check tag, when it has one */
const withTag = (content, ruling) => {
  const tag = recheckTag(ruling);
  return tag ? [tag, content] : content;
};

/** The model's answer of a row; a question the rolling audit or the check of the classifier's screen found has none, and says
 *  where it came from instead */
function modelAnswerCell(v, r) {
  if (r.origin === "audit") return el("span", { class: "tp-origin" }, "found by the rolling audit");
  if (r.origin === "screen") return el("span", { class: "tp-origin" }, "found by the check of the classifier's screen");
  return v === null || v === undefined || v === "" ? null : rawText(v);
}

/** The columns of one group: the same four first in every group, so they line up from group to group */
function keyColumns(id, core, ctx) {
  const gl = groupLabels(core);
  const base = [
    { key: "group", label: "Source", width: 128, format: (v) => (v ? gl[v] || v : null) },
    { key: "qid", label: "Question", width: 128, format: (v) => qidLink(ctx, v) },
    { key: "key", label: "Key", width: 184, format: (v) => rawText(v) },
    { key: "consensus_answer", label: "The model’s answer", width: 184, format: modelAnswerCell },
  ];
  const state = (width) => ({ key: "state", label: "State", width, get: stateOf, format: stateCell });
  const why = { key: "why", label: "Why", get: (r) => (typeof r.ruling?.reason === "string" ? r.ruling.reason.trim() : ""), format: (v, r) => withTag(v ? el("span", { class: "tp-quote", title: v }, v) : null, r.ruling) };
  const agreement = { key: "share", label: "Agreement", num: true, sortable: false, width: 104, title: AGREEMENT_TITLE, format: (v) => (num(v) === null ? null : fmtPct(v, 0)) };
  const reach = { key: "reach", label: "Key reached by a model", width: 232, title: REACH_TITLE, format: reachCell };
  if (id === "wrong") return [...base, { key: "judges", label: "The judges’ answer", width: 184, get: (r) => r.ruling, format: judgesAnswer }, why, state(152)];
  if (id === "unclear") return [...base, { key: "what", label: "What is unclear", width: 184, get: (r) => unclearWhat(r.label) }, why, state(152)];
  if (id === "unsettled") return [...base, { key: "a", label: "Judge A", width: 208, get: (r) => r.ruling?.a, format: (v) => judgeCell(v, "A") }, { key: "b", label: "Judge B", width: 208, get: (r) => r.ruling?.b, format: (v, r) => withTag(judgeCell(v, "B"), r.ruling) }, state()];
  if (id === "pending") return [...base, agreement, reach, state()];
  return [...base, agreement, reach, { key: "checked", label: "Checked by", get: (r) => r, format: (r) => withTag(checkedBy(r), r.ruling) }];
}

/** A group's title line: its title, the count of its rows by state, and for a fault of the pool in use one "Open problem" mark */
function keyHead(id, rows, kc) {
  const inUse = num(kc.counts?.[id]) ?? 0;
  return el(
    "div",
    { class: "tp-khead" },
    el("h3", { class: "tp-ktitle" }, KEY_LISTS[id]),
    el("span", { class: "tp-kcount" }, tallyText(rows, inUse)),
    FAULTS.has(id) && inUse > 0 ? stateMark("open") : null
  );
}

function keyTable(id, rows, core, ctx, expand) {
  const t = table({ columns: keyColumns(id, core, ctx), rows, limit: expand ? 0 : KEY_SHOWN, rowClass: (r) => (r.inUse ? null : "tp-gone"), caption: KEY_LISTS[id] });
  t.classList.add("tp-keys");
  openRowLink(t);
  return t;
}

function keyGroup(id, rows, kc, core, ctx, expand) {
  const sub = id === "pending" && kc.known ? el("p", { class: "tp-ksub" }, PENDING_SUB) : null;
  return el("div", { class: "tp-kg", "data-list": id }, keyHead(id, rows, kc), sub, keyTable(id, rows, core, ctx, expand));
}

/** The model's blind spots as a fold-out (foldset.js) under the other groups: closed by default, its line the group's count by
 *  state; no state mark, ever. Stored as aw-fold-test-blind; the address #blind opens it. */
function blindFold(rows, kc, core, ctx, expand) {
  return {
    id: "blind",
    key: "aw-fold-test-blind",
    name: KEY_LISTS.blind,
    summary: tallyText(rows, num(kc.counts?.blind) ?? 0),
    cls: "tp-kblind",
    draw: (body) => {
      const line = el("p", { class: "tp-ksub" }, BLIND_SUB, " ", goLink("Progress", ctx.href({ page: "progress" })));
      body.append(el("div", { class: "tp-kbody", "data-list": "blind" }, line, keyTable("blind", rows, core, ctx, expand)));
    },
  };
}

/** "Where the model disagrees with the key": one group per list that has rows, in the order of KEY_LISTS, the blind spots
 *  behind a fold-out (`blind`, drawn into `blindHost` once the block is in the page). With no ruling at all only "Not checked
 *  yet" has rows. Nothing at all when there is no row. */
function keyBlock(core, ctx) {
  const kc = keyChecks(core);
  if (!kc || !arr(kc.rows).length) return null;
  const expand = new URLSearchParams(location.search).get("expand") === "1"; // lists every question (tools/check_question.py)
  const aside = el("span", { class: "tp-aside" }, tallyText(kc.rows, num(kc.inUse) ?? 0));
  const b = block({ title: KEY_TITLE, sub: KEY_SUB, aside });
  b.el.classList.add("tp-key");
  let blind = null;
  for (const id of Object.keys(KEY_LISTS)) {
    const rows = arr(kc[id]);
    if (!rows.length) continue;
    if (id === "blind") blind = blindFold(rows, kc, core, ctx, expand);
    else b.body.append(keyGroup(id, rows, kc, core, ctx, expand));
  }
  const blindHost = blind ? el("div", { class: "rv-folds tp-kfolds" }) : null;
  if (blindHost) b.body.append(blindHost);
  return { el: b.el, blind, blindHost };
}

/** a click on a row opens its question, as a click on the link in it would; a selection or a control is left alone */
function openRowLink(wrap) {
  wrap.addEventListener("click", (e) => {
    if (e.defaultPrevented || e.button !== 0 || e.target.closest("a, button, summary")) return;
    const sel = window.getSelection && window.getSelection();
    if (sel && !sel.isCollapsed) return;
    const a = e.target.closest("tbody tr")?.querySelector("a.tp-qlink");
    if (!a) return;
    if (e.metaKey || e.ctrlKey) window.open(a.href, "_blank", "noopener");
    else a.click();
  });
}

/* ================================================================ Question quality over time */

// A fold-out of the page's set (foldset.js), closed until the reader opens it and remembered per viewer as aw-fold-quality. Its
// line: the broken share now (readings.brokenReading, with the page head's Open problem mark from readings.problems), how it
// moved over a week of the rolling audit itself (never against the one-off audit, a different measurement), and the wrong keys
// still in use (the same count as "Where the model disagrees with the key"). Inside, panels on one day axis (the dates under
// the lowest chart only), each with its key above its chart and its newest values in its head:
//   Measured broken share       readings.brokenOverTime: the rolling share (line, its range as a band), each day's own share
//                               (light dots), the open-problem line; three small lines by source under it
//   Confirmed wrong keys and unclear questions   readings.keyHistory: found, still in use and removed, the last point now
//   Removed by the subnet's guard               core.removals (left out until it exists): bars per day, the part both our
//                               judges had already confirmed on an earlier day in the strong tone
//   Judge stability             core.judge.stability: re-checked rulings that still agree; one quiet line until the first night
// Each panel: a name, a reading, one line of context, "How it is measured", a key and a table view. Drawn when the fold opens.

const QUALITY_KEY = "aw-fold-quality"; // localStorage: "open" | "closed" (foldset.js writes it only when the reader toggles the fold)
const DAY_MS = 86400000;
const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
const MIN_DAYS = 7; // the axis spans at least a week, so a first day of checks reads as a start, not as a gap
const QP = { l: 46, r: 16, rPhone: 12, main: 156, mini: 46, keys: 156, bars: 120, stab: 120, axis: 24 }; // sizes, px

/** "2026-11-29" -> a day number (UTC days since 1970), or null */
function dayOf(s) {
  const m = /^(\d{4})-(\d{2})-(\d{2})$/.exec(String(s ?? ""));
  return m ? Date.UTC(Number(m[1]), Number(m[2]) - 1, Number(m[3])) / DAY_MS : null;
}

/** a day number as the page writes a date: "29 Nov" */
function dayText(d) {
  const t = new Date(d * DAY_MS);
  return `${t.getUTCDate()} ${MONTHS[t.getUTCMonth()]}`;
}

/** a share's range in the compact form of a summary: " (4–21%)" ("" without both ends) */
const shortRange = (lo, hi) => (num(lo) !== null && num(hi) !== null ? ` (${fmtNum(lo * 100, 0)}–${fmtPct(hi, 0)})` : "");

/** The rolling audit's share at least a week before its latest point: { value, days } (days back), or null */
function weekBefore(series) {
  const pts = series.filter((p) => num(p.value) !== null && dayOf(p.date) !== null);
  const end = last(pts);
  if (!end) return null;
  const d1 = dayOf(end.date);
  const back = last(pts.filter((p) => d1 - dayOf(p.date) >= 7));
  return back ? { value: back.value, days: d1 - dayOf(back.date) } : null;
}

/** The fold's line: "Broken share 10% (4–21%), down from 13% a week ago · 21 wrong keys still in use" */
function qualityLine(br, series, kc) {
  const parts = [];
  if (br && num(br.value) !== null) {
    let s = `Broken share ${fmtPct(br.value, 0)}${shortRange(br.lo, br.hi)}`;
    const back = br.source === "rolling" ? weekBefore(series) : null; // the rolling audit against itself only
    if (back) {
      const now = fmtPct(br.value, 0);
      const then = fmtPct(back.value, 0);
      const when = back.days === 7 ? "a week ago" : `${back.days} days ago`;
      s += now === then ? `, the same as ${when}` : `, ${br.value < back.value ? "down" : "up"} from ${then} ${when}`;
    }
    parts.push(s);
  }
  if (kc && kc.rulings) {
    const w = num(kc.counts?.wrong) ?? 0;
    parts.push(w === 0 ? "no wrong key in use" : `${plural(w, "wrong key")} still in use`);
  }
  return parts.join(" · ");
}

/** The one day axis of the panels: { d0, d1, domain, ticks } (at least MIN_DAYS long, ending on the latest day), or null */
function dayAxis(dates) {
  const ds = dates.map(dayOf).filter((d) => d !== null);
  if (!ds.length) return null;
  const d1 = Math.max(...ds);
  const d0 = Math.min(Math.min(...ds), d1 - (MIN_DAYS - 1));
  const span = d1 - d0 + 1;
  const step = [1, 2, 3, 7, 14, 28, 56, 91].find((st) => Math.floor((span - 1) / st) + 1 <= 4) ?? 182; // three or four dates
  const ticks = [];
  for (let d = d1; d >= d0; d -= step) ticks.unshift(d); // counted back from the latest day, so it always has its date
  return { d0, d1, domain: [d0 - 0.5, d1 + 0.5], ticks };
}

/** a 0-based share scale with room above `peak`: { top, step }, three or four ticks */
function shareScale(peak) {
  return shareTicks(peak * 1.08);
}

/** a count scale: { top, step } with three or four ticks (whole numbers) */
function countScale(peak) {
  const want = Math.max(1, peak) * 1.05;
  let step = Math.max(1, niceStep(want / 3));
  while (Math.ceil(want / step - 1e-9) > 3) step = niceStep(step * 1.5); // the next nice step: 1, 2, 5, 10, 20, 50, ...
  return { top: Math.max(step, Math.ceil(want / step - 1e-9) * step), step };
}

/** One chart on the day axis: a charts.js Plot of the panel's width, its latest day as a faint column (as the board marks its
 *  latest round) */
function dayPlot(host, ax, geo, height, y, label) {
  const plot = new Plot(host, { width: geo.W, height, margin: { t: 10, r: geo.r, b: 6, l: QP.l }, x: { domain: ax.domain }, y: { domain: y }, label });
  plot.svg.classList.add("tp-svg", "tp-qplot");
  const x0 = plot.x(ax.d1 - 0.5);
  plot.layer("grid").append(svgEl("rect", { x: x0, y: plot.top, width: plot.x(ax.d1 + 0.5) - x0, height: plot.bottom - plot.top, fill: plot.P.nowBand }));
  return plot;
}

/** the dates right under the lowest chart (before any sentence under it): the same x scale as every plot */
function dayTicks(host, ax, geo) {
  const iw = geo.W - QP.l - geo.r;
  const x = (d) => QP.l + ((d - ax.domain[0]) / (ax.domain[1] - ax.domain[0])) * iw;
  const svg = svgEl("svg", { class: "tp-svg tp-qaxis", width: geo.W, height: QP.axis, viewBox: `0 0 ${geo.W} ${QP.axis}`, "aria-hidden": "true" });
  for (const d of ax.ticks) svg.append(text(x(d), 15, dayText(d), d === ax.d1 ? "tp-qnow" : null, "middle"));
  const plots = host.querySelectorAll(":scope > svg.tp-qplot");
  const after = plots[plots.length - 1];
  if (after) after.after(svg);
  else host.append(svg);
}

/** one column per day that answers the pointer with the day's numbers */
function dayHover(plot, ax, rows) {
  for (const r of rows) {
    const d = dayOf(r.date);
    if (d === null) continue;
    const x0 = plot.x(d - 0.5);
    const hit = svgEl("rect", { class: "tp-hit", x: x0, y: plot.top, width: plot.x(d + 0.5) - x0, height: plot.bottom - plot.top });
    hoverTip(hit, r.tip);
    plot.layer("hit").append(hit);
  }
}

/** a lone point with its range: a vertical whisker with caps, and the dot */
function whisker(plot, x, v, lo, hi, color) {
  const px = plot.x(x);
  if (num(lo) !== null && num(hi) !== null) {
    const d = `M${px - 4},${plot.y(lo)}H${px + 4}M${px},${plot.y(lo)}V${plot.y(hi)}M${px - 4},${plot.y(hi)}H${px + 4}`;
    plot.layer("line").append(svgEl("path", { d, fill: "none", stroke: color, "stroke-width": 1.5 }));
  }
  plot.dot(px, plot.y(v), { r: 4, fill: color });
}

/** a share over time: its range as a band and the line, or one point with its range when there is one day */
function shareLine(plot, pts, color, { band = true, width = 2 } = {}) {
  if (pts.length === 1) return whisker(plot, pts[0].x, pts[0].y, pts[0].lo, pts[0].hi, color);
  if (band) plot.band(pts, { color, opacity: 0.14 });
  plot.line(pts, { color, width });
}

/** A panel: a figure whose head (name, reading, context, "How it is measured") sits left of its charts, its key above them, as the board's
 *  rows do (above them on a phone). draw(ax, geo) fills its charts; table() builds its table view on first opening. */
function panel({ id, name, reading, context, key, how, draw, rows, columns, caption }) {
  const f = figure({ name, reading, context, how, width: "full" });
  f.el.classList.add("tp-qp");
  if (!draw) f.el.classList.add("tp-qp-line"); // one quiet line, no chart
  f.el.dataset.panel = id;
  return {
    el: f.el,
    plot: f.plot,
    draw: draw
      ? (ax, geo) => {
          const charts = el("div", { class: "tp-qcharts" });
          if (key) charts.append(keyRow(key(pal()))); // the series of the chart, above it
          f.plot.append(charts);
          draw(charts, ax, geo);
          if (rows && rows.length) f.plot.append(tableView(() => table({ columns, rows, caption })));
          return charts;
        }
      : null,
  };
}

/* ---------- 1. measured broken share */

const GROUP_WORD = { miner: "Miner-submitted", original: "Original pool", screened: "Screened imports" };

function brokenPanel(core, br, series) {
  const lastP = last(series.filter((p) => num(p.value) !== null));
  if (!lastP) return null;
  const P = () => pal();
  const win = num(core.judge?.audit?.window_days) ?? 30;
  const rolling = !!br && br.source === "rolling";
  const range = shortRange(lastP.lo, lastP.hi).trim();
  const oneDay = series.length === 1 ? " 1 day of checks so far." : "";
  const context = rolling
    ? `of ${fmtInt(lastP.n)} test questions checked by two judges in the last ${plural(win, "day")} were broken ${range}.${oneDay}`
    : `of ${fmtInt(lastP.n)} test questions checked by two judges so far ${range}; the page's share comes from the one-off audit until the judges have checked more.${oneDay}`;
  const how = [
    `Every day the judges check a fresh sample of test questions (${fmtInt(lastP.day.n)} on the latest day). The line is the share found broken over the last ${plural(win, "day")} of checks, ${fmtInt(lastP.n)} questions now; the shaded band is its 95% range, the span that holds the true share 95 times in 100 for a sample this size. A dot is one day's own share, from that day's questions alone, so it swings more.`,
    `A question counts as broken only when both judges agree. Above the dashed line at ${fmtPct(BROKEN_LINE, 0)} the broken share is an open problem. The three small lines are the same share by source, each with its range, its newest value over it.`,
  ].join(" ");
  const pointsN = series.filter((p) => num(p.value) !== null).length;
  const key = (C) => [
    ...(pointsN > 1
      ? [{ kind: "line", color: C.accent, label: `Last ${plural(win, "day")}` }, { kind: "band", color: C.accent, label: "Its 95% range" }]
      : [{ kind: "dotrange", color: C.accent, label: `Last ${plural(win, "day")}, with its 95% range` }]),
    ...(series.length > 1 ? [{ kind: "dot", color: C.grey, label: "That day alone" }] : []),
    { kind: "dash", color: C.ink3, label: `Open problem above ${fmtPct(BROKEN_LINE, 0)}` },
  ];
  const gl = { ...GROUP_WORD, ...(core.meta?.group_labels || {}) };
  const groups = GROUPS.filter((g) => series.some((p) => isObj(p.byGroup?.[g])));
  const pct = (v) => (num(v) === null ? null : fmtPct(v, 1));
  const tipOf = (p) => ({
    title: dayText(dayOf(p.date)),
    groups: [
      { rows: [{ label: `Last ${plural(win, "day")}`, text: `${pct(p.value)} of ${fmtInt(p.n)}${shortRange(p.lo, p.hi)}`, color: P().accent, kind: "line" }, { label: "That day", text: p.day.value === null ? "none checked" : `${pct(p.day.value)} of ${fmtInt(p.day.n)}`, color: P().grey, kind: "dot" }] },
      { name: "By source, last days pooled", rows: groups.filter((g) => p.byGroup?.[g]).map((g) => ({ label: gl[g], text: `${pct(p.byGroup[g].value)} of ${fmtInt(p.byGroup[g].n)}` })) },
    ],
  });
  const draw = (host, ax, geo) => {
    const C = P();
    const pts = series.filter((p) => num(p.value) !== null).map((p) => ({ x: dayOf(p.date), y: p.value, lo: p.lo, hi: p.hi }));
    const peak = Math.max(BROKEN_LINE * 1.5, ...pts.map((q) => q.hi ?? q.y), ...series.map((p) => p.day.value ?? 0));
    const sc = shareScale(peak);
    const plot = dayPlot(host, ax, geo, QP.main, [0, sc.top], `Measured broken share by day, latest ${fmtPct(lastP.value, 1)}`);
    plot.axisY({ ticks: ticksTo(sc.top, sc.step), format: pctTick });
    plot.rule(BROKEN_LINE, { color: C.ink3, dash: "4 3" });
    if (series.length > 1) for (const p of series) if (p.day.value !== null) plot.dot(plot.x(dayOf(p.date)), plot.y(p.day.value), { r: 2.5, fill: C.grey });
    shareLine(plot, pts, C.accent);
    if (pts.length > 1) plot.dot(plot.x(last(pts).x), plot.y(last(pts).y), { r: 3.5, fill: C.accent });
    dayHover(plot, ax, series.map((p) => ({ date: p.date, tip: tipOf(p) })));
    // the same share by source: three small charts on one scale, each named over it with its newest value (its reading line)
    const gpeak = Math.max(0.05, ...series.flatMap((p) => groups.map((g) => p.byGroup?.[g]?.hi ?? 0)));
    const gs = shareScale(gpeak);
    for (const g of groups) {
      const gp = series.filter((p) => isObj(p.byGroup?.[g]) && num(p.byGroup[g].value) !== null).map((p) => ({ x: dayOf(p.date), y: p.byGroup[g].value, lo: p.byGroup[g].lo, hi: p.byGroup[g].hi, n: p.byGroup[g].n }));
      if (!gp.length) continue;
      const end = last(gp);
      host.append(el("div", { class: "tp-qmini-head" }, el("span", { class: "tp-qmini-name" }, gl[g]), el("span", { class: "tp-qmini-val" }, `${fmtPct(end.y, 1)}${shortRange(end.lo, end.hi)}`)));
      const mp = dayPlot(host, ax, geo, QP.mini, [0, gs.top], `${gl[g]}: broken share by day, ${fmtPct(end.y, 1)} in the last ${plural(win, "day")}`);
      mp.svg.classList.add("tp-qmini");
      mp.axisY({ ticks: [0, gs.top], format: pctTick, grid: false });
      mp.rule(0, { color: C.axis });
      shareLine(mp, gp, C.accent, { width: 1.5 });
    }
  };
  const columns = [
    { key: "date", label: "Day", format: (v) => dayText(dayOf(v)) },
    { key: "dayN", label: "Checked that day", num: true, get: (p) => p.day.n },
    { key: "dayV", label: "Broken that day", num: true, get: (p) => p.day.value, format: (v) => (v === null ? "none checked" : fmtPct(v, 1)) },
    { key: "n", label: `Checked, last ${win} days`, num: true },
    { key: "value", label: `Broken, last ${win} days`, num: true, format: (v, p) => [el("span", { class: "tp-pv" }, fmtPct(v, 1)), el("span", { class: "tp-pr" }, shortRange(p.lo, p.hi).trim())] },
    ...groups.map((g) => ({ key: g, label: gl[g], num: true, get: (p) => p.byGroup?.[g]?.value ?? null, format: (v) => (v === null ? null : fmtPct(v, 1)) })),
  ];
  return panel({ id: "broken", name: "Measured broken share", reading: fmtPct(lastP.value, 0), context, key, how, draw, rows: [...series].reverse(), columns, caption: "The measured broken share by day" });
}

/* ---------- 2. confirmed wrong keys and unclear questions */

const KEY_SERIES = [
  { kind: "wrong", field: "inUse", name: "wrong keys in use", width: 2.2, dash: null },
  { kind: "wrong", field: "found", name: "wrong keys found", width: 1.5, dash: "5 3" },
  { kind: "wrong", field: "removed", name: "wrong keys removed", width: 1.5, dash: "1.5 3" },
  { kind: "unclear", field: "inUse", name: "unclear in use", width: 2.2, dash: null },
  { kind: "unclear", field: "found", name: "unclear found", width: 1.5, dash: "5 3" },
  { kind: "unclear", field: "removed", name: "unclear removed", width: 1.5, dash: "1.5 3" },
];

/** the key of panel 2: the two kinds by colour, the three counts by line */
function keysKey(C, color) {
  const sample = (stroke, width, dash) => {
    const s = svgEl("svg", { width: 22, height: 10, viewBox: "0 0 22 10", "aria-hidden": "true" });
    s.append(svgEl("line", { x1: 1, x2: 21, y1: 5, y2: 5, stroke, "stroke-width": width, "stroke-dasharray": dash, "stroke-linecap": "round" }));
    return s;
  };
  return [
    { node: sample(color("wrong", C), 2.2, null), label: "Wrong keys" },
    { node: sample(color("unclear", C), 2.2, null), label: "Unclear questions" },
    { node: sample(C.ink2, 2, null), label: "In use" },
    { node: sample(C.ink2, 1.5, "5 3"), label: "Found" },
    { node: sample(C.ink2, 1.5, "1.5 3"), label: "Removed" },
  ];
}

function keysPanel(core, hist) {
  if (!hist.length) return null;
  const now = last(hist);
  const P = () => pal();
  const color = (kind, C) => (kind === "wrong" ? C.accent : C.accentLt);
  const w = now.wrong;
  const u = now.unclear;
  const oneDay = hist.length === 1 ? " 1 day so far." : "";
  const context = `wrong keys still in use, of ${fmtInt(w.found)} both judges have confirmed (${fmtInt(w.removed)} removed); ${fmtInt(u.inUse)} of ${fmtInt(u.found)} unclear questions ${u.inUse === 1 ? "is" : "are"} still in use (${fmtInt(u.removed)} removed).${oneDay}`;
  const key = (C) => keysKey(C, color);
  const how = [
    "Questions both judges agree have a wrong key, or are unclear as written (ill-posed, several valid answers, a figure missing), from the checks of the questions the model disagrees with and from the rolling audit, counted from the day they were first confirmed.",
    "In use: still in the pool at that day's last round; removed: gone from it since. The last point is now, the same count as above on this page.",
  ].join(" ");
  const tipOf = (p) => ({
    title: p.now ? `${dayText(dayOf(p.date))}, now` : `${dayText(dayOf(p.date))}${p.round !== null ? `, round ${p.round}` : ""}`,
    groups: [
      { name: "Wrong keys", rows: [{ label: "In use", text: fmtInt(p.wrong.inUse) }, { label: "Found", text: fmtInt(p.wrong.found) }, { label: "Removed", text: fmtInt(p.wrong.removed) }] },
      { name: "Unclear questions", rows: [{ label: "In use", text: fmtInt(p.unclear.inUse) }, { label: "Found", text: fmtInt(p.unclear.found) }, { label: "Removed", text: fmtInt(p.unclear.removed) }] },
    ],
  });
  const draw = (host, ax, geo) => {
    const C = P();
    const sc = countScale(Math.max(...hist.flatMap((p) => [p.wrong.found, p.unclear.found])));
    const plot = dayPlot(host, ax, geo, QP.keys, [0, sc.top], `Confirmed wrong keys and unclear questions by day: ${fmtInt(now.wrong.inUse)} wrong keys in use now`);
    plot.axisY({ ticks: ticksTo(sc.top, sc.step), format: fmtInt });
    for (const s of KEY_SERIES) {
      const pts = hist.map((p) => ({ x: dayOf(p.date), y: p[s.kind][s.field] })).filter((q) => q.x !== null);
      const c = color(s.kind, C);
      if (pts.length > 1) plot.line(pts, { color: c, width: s.width, dash: s.dash });
      const end = last(pts);
      if (s.field === "inUse" || pts.length === 1) plot.dot(plot.x(end.x), plot.y(end.y), { r: s.field === "inUse" ? 3.5 : 2.5, fill: c });
    }
    dayHover(plot, ax, hist.map((p) => ({ date: p.date, tip: tipOf(p) })));
  };
  const columns = [
    { key: "date", label: "Day", format: (v, p) => `${dayText(dayOf(v))}${p.now ? ", now" : ""}` },
    { key: "round", label: "Round", num: true, format: (v) => (v === null ? null : String(v)) },
    { key: "wIn", label: headCell("Wrong keys", "in use"), num: true, get: (p) => p.wrong.inUse },
    { key: "wFound", label: headCell("Wrong keys", "found"), num: true, get: (p) => p.wrong.found },
    { key: "wGone", label: headCell("Wrong keys", "removed"), num: true, get: (p) => p.wrong.removed },
    { key: "uIn", label: headCell("Unclear", "in use"), num: true, get: (p) => p.unclear.inUse },
    { key: "uFound", label: headCell("Unclear", "found"), num: true, get: (p) => p.unclear.found },
    { key: "uGone", label: headCell("Unclear", "removed"), num: true, get: (p) => p.unclear.removed },
  ];
  return panel({ id: "keys", name: "Confirmed wrong keys and unclear questions", reading: fmtInt(now.wrong.inUse), context, key, how, draw, rows: [...hist].reverse(), columns, caption: "Confirmed wrong keys and unclear questions by day" });
}

/* ---------- 3. removed by the subnet's guard */

/** core.removals as rows, oldest first: { date, removed, flagged, flaggedOne, sameDay, ruledFine, byReason }, or null without it */
function removalsOf(core) {
  if (!Array.isArray(core.removals)) return null;
  const rows = core.removals
    .filter((r) => isObj(r) && dayOf(r.date) !== null && num(r.removed) !== null)
    .map((r) => ({ date: r.date, removed: r.removed, flagged: num(r.flagged) ?? 0, flaggedOne: num(r.flagged_one) ?? 0, sameDay: num(r.flagged_same_day) ?? 0, ruledFine: num(r.ruled_fine) ?? 0, byReason: isObj(r.by_reason) ? r.by_reason : {} }))
    .sort(byDateAsc);
  return rows.length ? rows : null;
}

const byDateAsc = (a, b) => (a.date < b.date ? -1 : a.date > b.date ? 1 : 0);

/** What the bars say, in words, for the newest day and for the last 7 days; and, when it happened, the questions the guard
 *  removed that our judges had passed (the first judge's pass: the second is asked only about a flag; a quiet fact, not a problem) */
function removalWords(rows) {
  const newest = last(rows);
  const d1 = dayOf(newest.date);
  const week = rows.filter((r) => d1 - dayOf(r.date) < 7);
  const sum7 = (k) => week.reduce((s, r) => s + r[k], 0);
  const out = [`Of ${fmtInt(newest.removed)} removed on ${dayText(d1)}, our judges had already confirmed ${fmtInt(newest.flagged)}.`];
  if (week.length > 1) out.push(`In the last 7 days: ${fmtInt(sum7("flagged"))} of ${fmtInt(sum7("removed"))}.`);
  if (sum7("sameDay") > 0) out.push(`Our judges ruled another ${fmtInt(sum7("sameDay"))} a wrong key or unclear on the day ${sum7("sameDay") === 1 ? "it was" : "they were"} removed.`);
  if (sum7("ruledFine") > 0) out.push(`The guard also removed ${plural(sum7("ruledFine"), "question")} that our judges had passed.`);
  return out.join(" ");
}

function removalsPanel(core) {
  const rows = removalsOf(core);
  if (!rows) return null;
  const newest = last(rows);
  const P = () => pal();
  const key = (C) => [
    { kind: "bar", color: C.accent, label: "Already confirmed by both judges" },
    { kind: "bar", color: C.grey, label: "Not confirmed before" },
  ];
  const how = "Each day the subnet's own guard takes questions it finds broken out of the pool. The strong part of a bar is the questions both our judges had already confirmed as a wrong key or an unclear question on an earlier day; the rest the judges had not confirmed, mostly because they never checked them. The table view adds the questions one judge flagged, those ruled on the day they were removed, and those our judges had passed (a pass is the first judge's alone: the second is asked only about a flag).";
  const tipOf = (r) => ({
    title: dayText(dayOf(r.date)),
    groups: [{ rows: [{ label: "Removed", text: fmtInt(r.removed) }, { label: "Already confirmed", text: fmtInt(r.flagged), color: P().accent, kind: "bar" }, { label: "Ruled the same day", text: fmtInt(r.sameDay) }, { label: "Our judges had passed", text: fmtInt(r.ruledFine) }] }],
  });
  const draw = (host, ax, geo) => {
    const C = P();
    const sc = countScale(Math.max(...rows.map((r) => r.removed)));
    const plot = dayPlot(host, ax, geo, QP.bars, [0, sc.top], `Questions removed by the subnet's guard by day; ${fmtInt(newest.removed)} on ${dayText(dayOf(newest.date))}`);
    plot.axisY({ ticks: ticksTo(sc.top, sc.step), format: fmtInt });
    plot.columns(rows.map((r) => ({ x: dayOf(r.date), parts: [{ v: r.flagged, color: C.accent }, { v: Math.max(0, r.removed - r.flagged), color: C.grey }] })), { frac: 0.6, max: 22 });
    dayHover(plot, ax, rows.map((r) => ({ date: r.date, tip: tipOf(r) })));
    host.append(note(removalWords(rows)));
  };
  const reasons = (r) =>
    Object.entries(r.byReason)
      .filter(([, n]) => num(n) > 0)
      .sort((a, b) => b[1] - a[1])
      .slice(0, 3)
      .map(([w, n]) => `${w} ${fmtInt(n)}`)
      .join(", ");
  const columns = [
    { key: "date", label: "Day", format: (v) => dayText(dayOf(v)) },
    { key: "removed", label: "Removed", num: true },
    { key: "flagged", label: headCell("Already confirmed", "both judges"), num: true },
    { key: "flaggedOne", label: headCell("Flagged", "one judge"), num: true },
    { key: "sameDay", label: headCell("Ruled", "the same day"), num: true },
    { key: "ruledFine", label: headCell("Our judges", "had passed"), num: true },
    { key: "reasons", label: "Main reasons", get: reasons, wrap: true },
  ];
  return panel({ id: "removals", name: "Removed by the subnet's guard", reading: fmtInt(newest.removed), context: `questions removed on ${dayText(dayOf(newest.date))}.`, key, how, draw, rows: [...rows].reverse(), columns, caption: "Questions removed by the subnet's guard by day" });
}

/* ---------- 4. judge stability */

function stabilityPanel(core) {
  const s = core.judge?.stability;
  if (!isObj(s)) return panel({ id: "stability", name: "Judge stability", context: "First re-check tonight." });
  const days = arr(s.days)
    .filter((d) => isObj(d) && dayOf(d.date) !== null && num(d.rechecked) > 0)
    .map((d) => ({ date: d.date, rechecked: d.rechecked, agreed: num(d.agreed) ?? 0, changed: isObj(d.changed_by_task) ? d.changed_by_task : {} }))
    .sort(byDateAsc);
  const ov = isObj(s.overall) ? s.overall : {};
  const rate = num(ov.agree_rate);
  if (!days.length || rate === null) return panel({ id: "stability", name: "Judge stability", context: "First re-check tonight." });
  const P = () => pal();
  const share = (d) => ({ ...wilsonShare(d.agreed, d.rechecked) });
  const how = `Every night about ten past rulings are judged again, by the same models with the same prompt, at the level the two judges must agree on; none twice within 30 days. The dot is the share of that night's re-checks that came out the same, its line the 95% range; the dashed line is every re-check so far, ${fmtInt(num(ov.n) ?? 0)} of them. A ruling that changed stays as it was and is marked "re-check differed" on this page.`;
  const changedText = (d) => Object.entries(d.changed).filter(([, n]) => num(n) > 0).map(([t, n]) => `${TASK_WORD[t] || t} ${fmtInt(n)}`).join(", ");
  const tipOf = (d) => ({ title: dayText(dayOf(d.date)), groups: [{ rows: [{ label: "Re-checked", text: fmtInt(d.rechecked) }, { label: "Came out the same", text: `${fmtInt(d.agreed)} (${fmtPct(d.agreed / d.rechecked, 0)})`, color: P().accent, kind: "dot" }, ...(changedText(d) ? [{ label: "Changed", text: changedText(d) }] : [])] }] });
  const draw = (host, ax, geo) => {
    const C = P();
    const lows = days.map((d) => share(d).lo ?? 1);
    const bottom = Math.min(0.5, Math.floor(Math.min(num(ov.lo) ?? 1, ...lows) * 4) / 4); // 0, 25% or 50%: round ticks
    const plot = dayPlot(host, ax, geo, QP.stab, [bottom, 1], `Re-checked rulings that still agree, by night; ${fmtPct(rate, 0)} in all`);
    plot.axisY({ ticks: bottom === 0 ? [0, 0.5, 1] : [0.25, 0.5, 0.75, 1].filter((t) => t >= bottom - 1e-9), format: pctTick }); // three or four
    plot.rule(rate, { color: C.ink3, dash: "4 3" });
    for (const d of days) {
      const w = share(d);
      whisker(plot, dayOf(d.date), w.value, w.lo, w.hi, C.accent);
    }
    dayHover(plot, ax, days.map((d) => ({ date: d.date, tip: tipOf(d) })));
  };
  const columns = [
    { key: "date", label: "Night of", format: (v) => dayText(dayOf(v)) },
    { key: "rechecked", label: "Re-checked", num: true },
    { key: "agreed", label: "The same", num: true },
    { key: "share", label: "Share the same", num: true, get: (d) => d.agreed / d.rechecked, format: (v, d) => [el("span", { class: "tp-pv" }, fmtPct(v, 0)), el("span", { class: "tp-pr" }, shortRange(share(d).lo, share(d).hi).trim())] },
    { key: "changed", label: "Changed, by check", get: changedText, wrap: true },
  ];
  const context = `of ${fmtInt(num(ov.n) ?? 0)} past rulings judged again came out the same${shortRange(ov.lo, ov.hi)}.`;
  const key = (C) => [
    { kind: "dotrange", color: C.accent, label: "That night, with its 95% range" },
    { kind: "dash", color: C.ink3, label: "Every re-check so far" },
  ];
  return panel({ id: "stability", name: "Judge stability", reading: fmtPct(rate, 0), context, key, how, draw, rows: [...days].reverse(), columns, caption: "Re-checks of past rulings by night" });
}

const TASK_WORD = { suspect: "key checks", audit: "audit", form: "form checks", file: "file reviews", failure: "failure causes" };

/** k of n with its Wilson 95% range (the util.js helper), as { value, lo, hi } */
function wilsonShare(k, n) {
  const w = wilson(k, n);
  return { value: n > 0 ? k / n : null, lo: w ? num(w.lo) : null, hi: w ? num(w.hi) : null };
}

/* ================================================================ Difficulty of the pool now */

/** the histogram of predicted pass rates: { bins, step, panels: [{ key, label, counts, total }], useful, easy, hard } or null */
function difficultyOf(core) {
  const d = core.difficulty_now;
  if (!d || !Array.isArray(d.bins) || !d.bins.length || !d.by_group) return null;
  const gl = groupLabels(core);
  const panels = GROUPS.filter((k) => Array.isArray(d.by_group[k]))
    .map((k) => ({ key: k, label: gl[k] || k, counts: d.bins.map((_, i) => num(d.by_group[k][i]) ?? 0) }))
    .map((p) => ({ ...p, total: sum(p.counts) }))
    .filter((p) => p.total > 0);
  const all = sum(panels.map((p) => p.total));
  if (!all) return null;
  const share = (keep) => sum(d.bins.map((lo, i) => (keep(lo) ? sum(panels.map((p) => p.counts[i])) : 0))) / all;
  const eps = 1e-9;
  return {
    bins: d.bins,
    step: d.bins.length > 1 ? d.bins[1] - d.bins[0] : 0.1,
    panels,
    all,
    useful: share((lo) => lo >= BAND[0] - eps && lo < BAND[1] - eps),
    easy: share((lo) => lo >= BAND[1] - eps),
    hard: share((lo) => lo < BAND[0] - eps),
  };
}

const DIFFICULTY_HOW = `Predicted chance that the current model answers each pool question correctly, in bins of 10 points, one panel per source, all on the same scales. The shaded band, ${fmtPct(BAND[0], 0)} to ${fmtPct(BAND[1], 0)}, is where a question helps tell models apart: easier ones are nearly always solved, harder ones nearly never.`;

function difficultyFigure(core) {
  const name = "Difficulty of the pool now";
  const dd = difficultyOf(core);
  if (!dd) return { el: figure({ name, context: "Not measured yet.", width: 560 }).el };
  const context = `of pool questions are ones the current model solves between ${fmtPct(BAND[0], 0)} and ${fmtPct(BAND[1], 0)} of the time. ${fmtPct(dd.easy, 0)} are too easy, ${fmtPct(dd.hard, 0)} too hard.`;
  const legend = keyNode([{ kind: "zone", color: pal().noise, label: `Solved ${fmtPct(BAND[0], 0)} to ${fmtPct(BAND[1], 0)} of the time: the questions that tell models apart` }]);
  const fig = figure({ name, reading: fmtPct(dd.useful, 0), context, legend, how: DIFFICULTY_HOW, width: 560 });
  return {
    el: fig.el,
    draw: () => {
      drawDifficulty(fig.plot, dd);
      fig.plot.append(binTable(dd));
    },
  };
}

function drawDifficulty(host, dd) {
  const W = bodyWidth(host, 280);
  const wide = W >= NARROW;
  const n = dd.panels.length;
  const peak = Math.max(...dd.panels.flatMap((p) => p.counts));
  const step = niceStep(peak / 3);
  const ymax = Math.ceil(peak / step - 1e-9) * step;
  const ticks = ticksTo(ymax, step);
  const yl = wide ? 40 : 36;
  const gap = 20;
  const titleH = 26;
  const pw = Math.floor((W - yl - gap * (n - 1)) / n);
  const ph = wide ? 148 : 84;
  const panels = dd.panels.map((p, i) => (wide ? { ...p, x: yl + i * (pw + gap), y: titleH, w: pw, h: ph } : { ...p, x: yl, y: titleH + i * (titleH + ph + 16), w: W - yl, h: ph }));
  const bottom = Math.max(...panels.map((p) => p.y + p.h));
  const svg = svgRoot(W, bottom + 40, `Pool questions by predicted pass rate of the current model, per source: ${dd.panels.map((p) => `${p.label} ${fmtInt(p.total)}`).join(", ")}`);
  const accent = pal().accent;
  const frame = svgEl("g", {});
  const marks = svgEl("g", {});
  const labels = svgEl("g", {});
  const hits = svgEl("g", {});
  svg.append(frame, marks, labels, hits);

  panels.forEach((p, pi) => {
    const px = (v) => p.x + v * p.w;
    const py = (c) => p.y + p.h - (c / ymax) * p.h;
    frame.append(svgEl("rect", { class: "tp-band", x: px(BAND[0]), y: p.y, width: px(BAND[1]) - px(BAND[0]), height: p.h }));
    for (const t of ticks) {
      frame.append(line(p.x, crisp(py(t)), p.x + p.w, crisp(py(t)), t === 0 ? "tp-axis" : "tp-grid"));
      if (!wide || pi === 0) labels.append(text(p.x - 8, py(t) + 4, fmtInt(t), null, "end"));
    }
    const title = svgEl("text", { x: wide ? p.x : yl, y: p.y - 10 });
    title.append(svgEl("tspan", { class: "tp-pname" }, p.label), svgEl("tspan", { class: "tp-pcount", dx: 6 }, fmtInt(p.total)));
    labels.append(title);
    dd.bins.forEach((lo, i) => {
      const c = p.counts[i];
      const xa = px(lo) + 1;
      const xb = px(lo + dd.step) - 1;
      if (c > 0) marks.append(svgEl("path", { class: "tp-bar", d: barPath(xa, xb, py(c), py(0)) }));
      const hit = hitRect(px(lo), p.y, px(lo + dd.step) - px(lo), p.h);
      hoverTip(hit, {
        title: `Predicted pass rate ${fmtPct(lo, 0)} to ${fmtPct(lo + dd.step, 0)}`,
        sub: p.label,
        groups: [{ rows: [{ label: "Questions", text: fmtInt(c), color: accent, kind: "bar" }, { label: "Share of this source", text: fmtPct(c / p.total, 1) }] }],
      });
      hits.append(hit);
    });
    if (wide || pi === panels.length - 1) {
      for (const t of [0, 0.5, 1]) {
        labels.append(line(crisp(px(t)), p.y + p.h, crisp(px(t)), p.y + p.h + 4, "tp-axis"), text(px(t), p.y + p.h + 17, pctTick(t), null, t === 0 ? "start" : t === 1 ? "end" : "middle"));
      }
    }
  });
  labels.append(text(yl, bottom + 36, "Predicted pass rate of the current model"));
  host.append(svg);
}

/** the counts behind the histograms, folded under them */
function binTable(dd) {
  const rows = dd.bins.map((lo, i) => ({ band: `${fmtPct(lo, 0)} to ${fmtPct(lo + dd.step, 0)}`, total: sum(dd.panels.map((p) => p.counts[i])), ...Object.fromEntries(dd.panels.map((p) => [p.key, p.counts[i]])) }));
  const columns = [{ key: "band", label: "Predicted pass rate", sortable: false }, ...dd.panels.map((p) => ({ key: p.key, label: p.label, num: true, sortable: false })), { key: "total", label: "All", num: true, sortable: false }];
  return el("details", { class: "tp-fold tp-bins" }, el("summary", {}, "Counts in each bin"), el("div", { class: "tp-fold-body" }, table({ columns, rows, id: "tp-bins", caption: "Pool questions by predicted pass rate and source" })));
}

/* ================================================================ Pool by source */

const TOO = { high: "too easy", low: "too hard" }; // why a question was retired by its pass rate
const FROM_WORD = { miner: "miner-submitted questions", original: "the original pool", screened: "screened imports" };

/** why the readmitted questions had left: "852 had been retired as too easy", "250 had been retired as too easy and 20 as too hard" */
function readmittedWhy(by) {
  const n = (k) => num(by?.[k]) ?? 0;
  const retired = ["high", "low"].filter((k) => n(k) > 0).sort((a, b) => n(b) - n(a));
  const parts = [];
  if (retired.length) parts.push(`${fmtInt(n(retired[0]))} had been retired as ${TOO[retired[0]]}${retired.slice(1).map((k) => ` and ${fmtInt(n(k))} as ${TOO[k]}`).join("")}`);
  if (n("withdrawn") > 0) parts.push(`${fmtInt(n("withdrawn"))} had been removed as broken`);
  return andList(parts);
}

/** where the questions that came in came from: ", all from the original pool", ", 2,958 of them from the original pool" */
function fromText(from, total) {
  const parts = Object.entries(from).filter(([, n]) => n > 0).sort((a, b) => b[1] - a[1]);
  if (!parts.length) return "";
  const [k, n] = parts[0];
  return parts.length === 1 ? `, all from ${FROM_WORD[k] || k}` : `, ${fmtInt(n)} of ${fmtInt(total)} from ${FROM_WORD[k] || k}`;
}

/** what one swap took out, as a verb phrase: "replaced 997 broken questions", "retired 218 questions as too easy or too hard" */
function tookOut(sw) {
  if (sw.broken > 0 && sw.broken >= sw.retired && sw.broken >= sw.rotated) return `${fmtInt(sw.broken)} broken questions`;
  if (sw.retired > 0 && sw.retired >= sw.rotated) return `${fmtInt(sw.retired)} questions retired as ${sw.easy && sw.hard ? "too easy or too hard" : sw.easy ? "too easy" : "too hard"}`;
  return `${fmtInt(sw.out)} questions rotated out`;
}

/** one swap, after the round's name: "replaced 997 broken questions with 997 retired ones (852 had been retired as too easy), all from the original pool." */
function swapSentence(sw, row) {
  const p = row.pool;
  if (sw.back + sw.fresh === 0) return `took out ${tookOut(sw)} and admitted none.`;
  const into = andList([sw.back > 0 ? `${fmtInt(sw.back)} retired ones` : null, sw.fresh > 0 ? `${fmtInt(sw.fresh)} new ones` : null].filter(Boolean));
  const why = sw.back > 0 ? readmittedWhy(p.readmitted_by_reason) : "";
  return `replaced ${tookOut(sw)} with ${into}${why ? ` (${why})` : ""}${fromText(sw.from, sw.back + sw.fresh)}.`;
}

/** several swaps together: "7 swaps since then removed 3,184 broken questions and returned 3,479 retired ones, 2,958 of 3,479 from the original pool." */
function swapsSentence(list) {
  const tot = (k) => list.reduce((s, x) => s + x[k], 0);
  const from = {};
  for (const x of list) for (const [k, n] of Object.entries(x.from)) from[k] = (from[k] || 0) + n;
  const broken = tot("broken");
  const back = tot("back");
  const fresh = tot("fresh");
  const took = broken > 0 ? `removed ${fmtInt(broken)} broken questions` : `took out ${fmtInt(tot("out"))} questions`;
  const gave = andList([back > 0 ? `returned ${fmtInt(back)} retired ones` : null, fresh > 0 ? `admitted ${fmtInt(fresh)} new ones` : null].filter(Boolean)) || "admitted none";
  return `${fmtInt(list.length)} swaps since then ${took} and ${gave}${fromText(from, back + fresh)}.`;
}

/** the pool's rounds with a mix, oldest first; now, the round POOL_BACK rounds earlier (or the first), and the swaps after it */
function poolOf(core) {
  const rows = (Array.isArray(core.rounds) ? core.rounds : []).filter((r) => r.pool && r.pool.mix && sum(Object.values(r.pool.mix)) > 0).sort(byRound);
  if (!rows.length) return null;
  const now = last(rows);
  const back = last(rows.filter((r) => r.round <= now.round - POOL_BACK)) || rows[0];
  const between = back.round < now.round ? swaps(core).filter((x) => x.round > back.round && x.round <= now.round) : [];
  return { now, back: back.round < now.round ? back : null, between, rows: new Map(rows.map((r) => [r.round, r])) };
}

function poolFigure(core, ctx) {
  const name = "Pool by source";
  const pool = poolOf(core);
  if (!pool) return { el: figure({ name, context: "Not measured yet.", width: 520 }).el };
  const gl = groupLabels(core);
  const colors = groupColors();
  const total = sum(Object.values(pool.now.pool.mix));
  const when = pool.now.round === core.meta?.latest_round ? [] : [" in ", roundLink(ctx, pool.now.round)];
  const others = GROUPS.filter((k) => k !== "miner" && num(pool.now.pool.mix[k]) > 0).map((k) => `${lowerFirst(gl[k] || k)} ${fmtPct(pool.now.pool.mix[k] / total, 0)}`);
  const fig = figure({
    name,
    reading: fmtPct((pool.now.pool.mix.miner ?? 0) / total, 0),
    context: [`of the ${fmtInt(total)} questions in the pool were submitted by miners`, ...when, others.length ? ` (${others.join(", ")})` : "", "."],
    legend: GROUPS.map((k) => ({ label: gl[k] || k, color: colors[k], kind: "bar" })),
    how: `The mix of the pool's active questions now and ${POOL_BACK} rounds earlier, from each round's pool record. A swap is a round that took at least ${fmtPct(0.02, 0)} of the pool out, for any reason: broken, too easy, too hard or rotated out.`,
    width: 520,
  });
  const rowOf = (name, r) => ({ name, sub: `round ${r.round}`, href: ctx.href({ round: r.round }), mix: r.pool.mix });
  const ago = pool.back ? pool.now.round - pool.back.round : 0;
  const rows = [rowOf("Now", pool.now), ...(pool.back ? [rowOf(`${fmtInt(ago)} ${ago === 1 ? "round" : "rounds"} ago`, pool.back)] : [])];
  let swapNote = null;
  if (pool.between.length === 1) {
    const sw = pool.between[0];
    swapNote = [roundLink(ctx, sw.round, `Round ${sw.round}`), ` ${swapSentence(sw, pool.rows.get(sw.round))}`];
  } else if (pool.between.length > 1) swapNote = swapsSentence(pool.between);
  return {
    el: fig.el,
    draw: () => {
      drawPoolMix(fig.plot, rows, gl, colors);
      if (swapNote) fig.plot.append(note(swapNote));
      fig.plot.append(tableView(() => poolTable(rows, gl)));
    },
  };
}

/** the bars' numbers: each source's questions and share, now and earlier */
function poolTable(rows, gl) {
  const keys = [...GROUPS, ...[...new Set(rows.flatMap((r) => Object.keys(r.mix)))].filter((k) => !GROUPS.includes(k))].filter((k) => rows.some((r) => num(r.mix[k]) > 0));
  const shareOf = (r, k) => (num(r.mix[k]) ?? 0) / Math.max(1, sum(Object.values(r.mix)));
  const columns = [
    { key: "label", label: "Source", sortable: false },
    ...rows.flatMap((r, i) => [
      { key: `n${i}`, label: headCell(r.name, r.sub), num: true, sortable: false, get: (x) => num(r.mix[x.key]) ?? 0, format: (v) => fmtInt(v) },
      { key: `s${i}`, label: headCell("Share", r.sub), num: true, sortable: false, get: (x) => shareOf(r, x.key), format: (v) => fmtPct(v, 1) },
    ]),
  ];
  return table({ columns, rows: keys.map((k) => ({ key: k, label: gl[k] || k })), caption: "The pool's questions by source, now and earlier" });
}

function drawPoolMix(host, rows, gl, colors) {
  const W = bodyWidth(host, 280);
  const wide = W >= NARROW;
  const x0 = wide ? 162 : 0;
  const bw = W - x0;
  const pitch = wide ? 52 : 52;
  const top = (i) => i * pitch;
  const barY = (i) => top(i) + (wide ? 10 : 24);
  const svg = svgRoot(W, top(rows.length - 1) + (wide ? 40 : 40), `Pool by source: ${rows.map((r) => `${r.name}, ${r.sub}: ${GROUPS.filter((k) => num(r.mix[k]) > 0).map((k) => `${gl[k] || k} ${fmtPct(r.mix[k] / sum(Object.values(r.mix)), 0)}`).join(", ")}`).join("; ")}`);
  const hits = svgEl("g", {});
  rows.forEach((r, i) => {
    const total = sum(Object.values(r.mix));
    const parts = GROUPS.map((k) => ({ key: k, n: num(r.mix[k]) ?? 0 })).filter((s) => s.n > 0);
    let acc = 0;
    const placed = parts.map((s, j) => {
      const a = x0 + (acc / total) * bw;
      acc += s.n;
      const b = x0 + (acc / total) * bw;
      return { ...s, a: a + (j > 0 ? 1 : 0), b: b - (j < parts.length - 1 ? 1 : 0), share: s.n / total }; // 2 px between segments
    });
    if (wide) svg.append(text(0, top(i) + 14, r.name, "tp-name"), svgEl("a", { href: r.href }, text(0, top(i) + 32, r.sub, "tp-sub")));
    else {
      const label = text(0, top(i) + 14, `${r.name}, `, "tp-name");
      label.append(svgEl("a", { href: r.href }, svgEl("tspan", {}, r.sub)));
      svg.append(label);
    }
    for (const s of placed) svg.append(svgEl("rect", { x: s.a, y: barY(i), width: Math.max(1, s.b - s.a), height: 12, rx: 2, fill: colors[s.key] }));
    placed.forEach((s) => {
      const hit = hitRect(s.a, barY(i) - 6, Math.max(s.b - s.a, 1), 24); // the bar, not the label
      hoverTip(hit, { title: `${gl[s.key] || s.key}, ${r.sub}`, groups: [{ rows: [{ label: "Questions", text: fmtInt(s.n), color: colors[s.key], kind: "bar" }, { label: "Share of the pool", text: fmtPct(s.share, 1) }] }] });
      hits.append(hit);
    });
  });
  svg.append(hits);
  host.append(svg);
}

/* ================================================================ What the pool covers */

/** One round's topic counts folded to the topics shown (topics.js foldCounts), then as shares of their total: { id: share }.
 *  Without counts the shares themselves are folded, which comes to the same. {} when the round has neither. */
function foldedShares(counts, shares, order, all) {
  const src = isObj(counts) && Object.keys(counts).length ? counts : isObj(shares) ? shares : {};
  const folded = foldCounts(src, order, all);
  const total = Object.values(folded).reduce((s, v) => s + v, 0);
  return total > 0 ? Object.fromEntries(Object.entries(folded).map(([k, v]) => [k, v / total])) : {};
}

/** The topic tags (core.judge.topics) as rows, the main topics largest pool share first and "Other topics" last (or every
 *  topic, `all`): { rows, top, order, labels, now, testRound, crowned, first, peak, tagged, catalog }, or null when no round
 *  has a pool. Each row: { key, label, other, share, count, test, files, series: [{ round, v }] }: its pool share now, its
 *  share of the latest test, its share of the crowned files averaged over the last CROWNS_BACK crowns whose files were tagged,
 *  and its pool share in every round of the window, each from counts folded before the shares are taken. top: the largest
 *  single topic now, whichever topics are shown. */
function topicsOf(core, all) {
  const t = core.judge?.topics;
  if (!isObj(t)) return null;
  const has = (o) => isObj(o) && Object.keys(o).length > 0;
  const rounds = arr(t.rounds).filter((r) => isObj(r) && num(r.round) !== null && (has(r.pool_share) || has(r.pool))).sort(byRound);
  if (!rounds.length) return null;
  const now = last(rounds);
  const order = arr(t.order).length ? arr(t.order) : Object.keys(has(now.pool) ? now.pool : now.pool_share);
  const labels = isObj(t.labels) ? t.labels : {};
  const testRound = last(rounds.filter((r) => has(r.test_share) || has(r.test)));
  const crowned = rounds.filter((r) => has(r.train_share) || has(r.train)).slice(-CROWNS_BACK);
  const fold = (r, counts, shares) => foldedShares(r[counts], r[shares], order, all);
  const poolNow = fold(now, "pool", "pool_share");
  const countsNow = has(now.pool) ? foldCounts(now.pool, order, all) : null;
  const testNow = testRound ? fold(testRound, "test", "test_share") : null;
  const files = crowned.map((r) => fold(r, "train", "train_share"));
  const series = rounds.map((r) => ({ round: r.round, s: fold(r, "pool", "pool_share") }));
  const rows = topicIds(order, all)
    .map((k, i) => ({
      key: k,
      i,
      other: k === OTHER,
      label: topicName(k, labels),
      share: poolNow[k] ?? 0,
      count: countsNow ? countsNow[k] : null,
      test: testNow ? testNow[k] ?? 0 : null,
      files: files.length ? mean(files.map((f) => f[k] ?? 0)) : null,
      series: series.map((p) => ({ round: p.round, v: p.s[k] ?? 0 })),
    }))
    .sort((a, b) => Number(a.other) - Number(b.other) || b.share - a.share || a.i - b.i);
  const single = foldedShares(now.pool, now.pool_share, order, true);
  const topKey = order.reduce((best, k) => ((single[k] ?? 0) > (single[best] ?? 0) ? k : best), order[0]);
  const peak = Math.max(1e-9, ...rows.flatMap((r) => r.series.map((p) => p.v)));
  return { rows, top: { label: topicName(topKey, labels), share: single[topKey] ?? 0 }, order, labels, now, testRound, crowned, first: rounds[0], peak, tagged: num(t.tagged), catalog: num(t.catalog) };
}

function topicsHow(tp) {
  const files = tp.crowned.length ? ` The hover and the table view add its average share of the crowned files of the last ${plural(tp.crowned.length, "crown")}.` : "";
  return [
    "A classifier reads the text of every question and gives it one of eight topics; every share counts tagged questions only.",
    `The bar is a topic${"’"}s share of the pool now${tp.testRound ? " and the tick its share of the latest test" : ""}, and the small line its pool share in every round from ${tp.first.round} to ${tp.now.round}, on one scale for all topics.${files}`,
  ].join(" ");
}

/** the key of "What the pool covers": the bar, the tick and the small line */
function topicsKey(tp) {
  const P = pal();
  return keyNode([
    { kind: "bar", color: P.accent, label: "Pool now" },
    ...(tp.testRound ? [{ kind: "tick", color: P.ink, label: `Latest test, round ${tp.testRound.round}` }] : []),
    { kind: "spark", color: P.accent, label: `Pool share, rounds ${tp.first.round} to ${tp.now.round}` },
  ]);
}

function topicsFigure(core) {
  const base = topicsOf(core, true);
  if (!base) return null;
  const tagged =
    base.tagged !== null && base.catalog !== null
      ? base.tagged === base.catalog
        ? `All ${fmtInt(base.catalog)} questions tagged by a classifier.`
        : `${fmtInt(base.tagged)} of ${fmtInt(base.catalog)} questions tagged by a classifier.`
      : "";
  const fig = figure({ name: "What the pool covers", reading: `${base.top.label} ${fmtPct(base.top.share, 0)}`, context: ["of the pool now.", tagged].filter(Boolean).join(" "), legend: topicsKey(base), how: topicsHow(base), width: 560 });
  // the main topics and "Other topics", or every topic: the reader's choice, shared by every chart of topics (topics.js)
  const draw = () => {
    const all = topicsAll();
    const tp = topicsOf(core, all);
    const pick = (v) => {
      rememberTopics(v === "all");
      fig.plot.replaceChildren();
      draw();
    };
    fig.plot.append(el("div", { class: "tp-topic-switch" }, seg(TOPIC_SWITCH.map((o) => ({ value: o.id, label: o.label })), all ? "all" : "short", pick, { label: "Topics shown" })));
    drawTopics(fig.plot, tp);
    if (tp.rows.some((r) => r.other)) fig.plot.append(note(otherNote(tp.order, tp.labels)));
    fig.plot.append(tableView(() => topicsTable(tp)));
  };
  return { el: fig.el, draw };
}

/** a small line of one topic's pool share over the window, on the shared scale; its zero line faint under it */
function spark(series, x0, x1, yBase, h, peak) {
  const n = series.length;
  const sx = (i) => (n > 1 ? x0 + (i / (n - 1)) * (x1 - x0) : (x0 + x1) / 2);
  const sy = (v) => yBase - (v / peak) * h;
  const d = series.map((p, i) => `${i ? "L" : "M"}${sx(i).toFixed(1)},${sy(p.v).toFixed(1)}`).join("");
  return [line(x0, crisp(yBase), x1, crisp(yBase), "tp-grid"), svgEl("path", { class: "tp-spark", d })];
}

function drawTopics(host, tp) {
  const W = bodyWidth(host, 280);
  const wide = W >= NARROW;
  const rows = tp.rows;
  const svg = svgRoot(W, 10, `Share of the pool by topic now: ${rows.map((r) => `${r.label} ${fmtPct(r.share, 1)}`).join(", ")}`);
  host.append(svg); // in the document first, so the labels can be measured
  const measure = (str, cls) => {
    const t = text(0, 0, str, cls);
    svg.append(t);
    const w = t.getComputedTextLength();
    t.remove();
    return w;
  };
  const accent = pal().accent;
  const { top, step } = shareTicks(Math.max(0.05, ...rows.map((r) => Math.max(r.share, r.test ?? 0))));
  const ticks = ticksTo(top, step);
  const sparkW = wide ? 88 : 72;
  const filesN = tp.crowned.length;
  const grid = svgEl("g", {});
  const marks = svgEl("g", {});
  const labels = svgEl("g", {});
  const hits = svgEl("g", {});
  svg.append(grid, marks, labels, hits);

  // the layout: wide, a row a line (label | bar and tick | value | small line); narrow, a row in two lines (label and value,
  // then the bar and tick with the small line at its right). What each mark is: the key above the chart.
  let headH, pitch, x0, x1, xv, cyOf;
  if (wide) {
    const labelW = Math.min(W * 0.4, Math.max(...rows.map((r) => measure(r.label, "tp-name"))));
    headH = 4;
    pitch = 30;
    xv = W - sparkW - 24;
    x0 = Math.ceil(labelW) + 16;
    x1 = xv - 56;
    cyOf = (i) => headH + i * pitch + pitch / 2;
  } else {
    headH = 4;
    pitch = 52;
    x0 = 0;
    x1 = W - sparkW - 16;
    cyOf = (i) => headH + i * pitch + 32;
  }
  const x = (v) => x0 + (Math.min(v, top) / top) * (x1 - x0);
  const bottom = headH + rows.length * pitch;
  const tick = (tx, y1, y2) => line(crisp(tx) - 0.5, y1, crisp(tx) - 0.5, y2, "tp-tick");

  for (const t of ticks) {
    const gx = crisp(x(t));
    const cls = t === 0 ? "tp-axis" : "tp-grid";
    if (wide) grid.append(line(gx, headH, gx, bottom, cls));
    else rows.forEach((_, i) => grid.append(line(gx, cyOf(i) - 9, gx, cyOf(i) + 9, cls)));
    labels.append(text(x(t), bottom + 17, pctTick(t), null, !wide && t === 0 ? "start" : "middle"));
  }

  rows.forEach((r, i) => {
    const cy = cyOf(i);
    if (r.share > 0) marks.append(svgEl("rect", { class: "tp-bar", x: x(0), y: cy - 6, width: Math.max(2, x(r.share) - x(0)), height: 12, rx: 2 }));
    if (r.test !== null) marks.append(tick(x(r.test), cy - 9, cy + 9));
    if (wide) {
      labels.append(text(0, cy + 5, r.label, "tp-name"), text(xv, cy + 5, fmtPct(r.share, 1), "tp-val", "end"));
      marks.append(...spark(r.series, W - sparkW, W, cy + 10, 20, tp.peak));
    } else {
      labels.append(text(0, cy - 16, r.label, "tp-name"), text(W, cy - 16, fmtPct(r.share, 1), "tp-val", "end"));
      marks.append(...spark(r.series, W - sparkW, W, cy + 7, 14, tp.peak));
    }
    const hit = hitRect(0, wide ? cy - pitch / 2 : cy - 32, W, pitch);
    hoverTip(hit, {
      title: r.label,
      groups: [
        {
          rows: [
            { label: "Pool now", text: `${fmtPct(r.share, 1)}${r.count !== null ? `, ${plural(r.count, "question")}` : ""}`, color: accent, kind: "bar" },
            ...(r.test !== null ? [{ label: `Latest test, round ${tp.testRound.round}`, text: fmtPct(r.test, 1) }] : []),
            ...(r.files !== null ? [{ label: `Crowned files, last ${plural(filesN, "crown")}`, text: fmtPct(r.files, 1) }] : []),
            { label: `Pool in round ${tp.first.round}`, text: fmtPct(r.series[0].v, 1) },
          ],
        },
      ],
    });
    hits.append(hit);
  });
  const h = bottom + 26;
  svg.setAttribute("height", h);
  svg.setAttribute("viewBox", `0 0 ${W} ${h}`);
}

/** A table view behind a chart: a quiet disclosure that builds its table the first time it opens. */
function tableView(build, label = "Table view") {
  const d = el("details", { class: "tp-fold tp-bins tp-tv" }, el("summary", {}, label));
  let built = false;
  d.addEventListener("toggle", () => {
    if (!d.open || built) return;
    built = true;
    d.append(el("div", { class: "tp-fold-body" }, build()));
  });
  return d;
}

function topicsTable(tp) {
  const columns = [
    { key: "label", label: "Topic", sortable: false },
    { key: "share", label: "Pool now", num: true, sortable: false, format: (v) => fmtPct(v, 1) },
    { key: "count", label: "Questions", num: true, sortable: false, format: (v) => (v === null ? null : fmtInt(v)) },
    ...(tp.testRound ? [{ key: "test", label: `Test, round ${tp.testRound.round}`, num: true, sortable: false, format: (v) => fmtPct(v, 1) }] : []),
    ...(tp.crowned.length ? [{ key: "files", label: "Crowned files", num: true, sortable: false, format: (v) => fmtPct(v, 1) }] : []),
    { key: "first", label: `Pool, round ${tp.first.round}`, num: true, sortable: false, get: (r) => r.series[0].v, format: (v) => fmtPct(v, 1) },
  ];
  return table({ columns, rows: tp.rows, caption: "The pool, the latest test and the crowned files by topic" });
}

/* ================================================================ Grader check */

/** the rounds whose test answers were read, with the two measures by source: { rounds, keys, measures } or null */
function graderOf(core) {
  const rounds = (Array.isArray(core.rounds) ? core.rounds : []).filter((r) => r.rollout && num(r.rollout.false_pass_rate) !== null).sort(byRound);
  if (!rounds.length) return null;
  const keys = GROUPS.filter((k) => rounds.some((r) => r.rollout.false_pass_by_group?.[k] || r.rollout.clear_false_pass_by_group?.[k]));
  const measure = (field, digits, name) => {
    const have = rounds.filter((r) => r.rollout[field] && Object.keys(r.rollout[field]).length);
    if (!have.length) return null;
    const now = last(have);
    return { name, digits, round: now.round, read: have.length, current: (k) => now.rollout[field][k] || null, pooled: (k) => poolCounts(have.map((r) => r.rollout[field][k])) };
  };
  return { rounds, keys, measures: [measure("clear_false_pass_by_group", 2, "A clearly different value from the key"), measure("false_pass_by_group", 1, "Differs from the key in form")].filter(Boolean) };
}

/** a rate with its 95% range: for an estimate (a sample, or several rounds pooled to claim a general effect) */
const rateCell = (rate, digits) =>
  rate ? [el("span", { class: "tp-pv" }, fmtPct(rate.value, digits)), el("span", { class: "tp-pr" }, `${fmtNum(rate.lo * 100, digits)} to ${fmtPct(rate.hi, digits)}`)] : el("span", { class: "tp-na" }, "not measured");

/** an observed rate (every answer of one round counted): what happened, a plain value with no range */
const valueCell = (rate, digits) => (rate ? el("span", { class: "tp-pv" }, fmtPct(rate.value, digits)) : el("span", { class: "tp-na" }, "not measured"));

const headCell = (main, sub) => el("span", {}, main, el("span", { class: "tp-hsub" }, sub));

/** who a row of the per-round table is: "Defending model", or "Winner uid 702" for the round's crowned entry */
const roleName = (role, round) => roleTag(roleOf(role), role === "winner" ? round.winner_uid : undefined) || role;

/** The judges' check of the passes that differ from the key in form (core.judge): { overall, rounds, rulings, any }, or null when
 *  there is no judged round. overall: form_overall once they ruled any pair; rounds: round -> form_rounds row; rulings: the
 *  passes they did not accept as the same answer; any: some round has a ruled pair. */
function formJudged(core) {
  const j = core.judge;
  const rounds = arr(j?.form_rounds).filter((r) => isObj(r) && num(r.round) !== null);
  if (!rounds.length) return null;
  const ov = isObj(j.form_overall) && num(j.form_overall.checked) > 0 ? j.form_overall : null;
  const rulings = arr(j.form_rulings).filter((r) => isObj(r) && typeof r.qid === "string" && r.qid && r.verdict !== "equivalent");
  return { overall: ov, rounds: new Map(rounds.map((r) => [r.round, r])), rulings, any: rounds.some((r) => num(r.checked) > 0) };
}

/** The judges' pooled sample in two sentences: the share of wrong answers with its range, the estimate it gives (worded "about"),
 *  then the pipeline's own note on the sample. */
function formSentence(ov) {
  const ws = isObj(ov.wrong_share) ? ov.wrong_share : {};
  const checked = num(ov.checked) ?? 0;
  const wrong = num(ov.wrong) ?? 0;
  const lo = num(ws.lo);
  const hi = num(ws.hi);
  const sample = ov.note ? sentence(ov.note) : `Sampled ${fmtInt(checked)} of ${fmtInt(num(ov.pairs) ?? 0)} answer pairs${num(ov.rounds) ? ` over ${plural(ov.rounds, "round")}` : ""}, extrapolated.`;
  const lead = "The judges checked a sample of the passes that differ from the key in form";
  if (wrong === 0) return `${lead} and found no wrong answer${hi !== null ? `; at most ${fmtPct(hi, 1)} are wrong (the 95% range)` : ""}. ${sample}`;
  const range = lo !== null && hi !== null ? ` (${fmtPct(lo, 1)} to ${fmtPct(hi, 1)})` : "";
  const est = num(ov.passes_wrong_est) !== null && num(ov.flagged) > 0 ? `, about ${fmtInt(Math.round(ov.passes_wrong_est))} of ${fmtInt(ov.flagged)} such passes` : "";
  return `${lead}: ${fmtPct(num(ws.value) ?? wrong / checked, 1)} are wrong answers${range}${est}. ${sample}`;
}

/** a ruling on one pass in words; only a wrong answer both judges agree on carries a state mark */
function formRulingCell(r) {
  if (r.verdict === "wrong" && r.status === "agreed") return stateMark("open", "Wrong answer (both judges)");
  if (r.verdict === "wrong") return "One judge only: wrong";
  if (r.verdict === "unclear") return "Unclear";
  return "Judges disagree";
}

/** "Passes the judges did not accept": the passes ruled anything but the same answer as the key, newest round first */
function rejectedPart(rulings, ctx) {
  const rows = [...rulings].sort((a, b) => (num(b.round) ?? 0) - (num(a.round) ?? 0) || String(a.qid).localeCompare(String(b.qid)));
  const columns = [
    { key: "qid", label: "Question", width: 128, format: (v) => qidLink(ctx, v) },
    { key: "key", label: "Key", width: 184, format: (v) => rawText(v) },
    { key: "answer", label: "The answer that passed", width: 184, format: (v) => rawText(v) },
    { key: "ruling", label: "Ruling", get: (r) => r, format: (r) => withTag(formRulingCell(r), r) },
    { key: "round", label: "Round", num: true, sortable: false, format: (v) => (num(v) !== null ? roundLink(ctx, v, String(v)) : null) },
  ];
  const t = table({ columns, rows, limit: KEY_SHOWN, caption: "Passes that differ from the key in form and that the judges did not accept as the same answer" });
  t.classList.add("tp-reject");
  openRowLink(t);
  return el("div", { class: "tp-rejected" }, el("h3", { class: "tp-ktitle" }, "Passes the judges did not accept"), t);
}

function graderBlock(core, ctx) {
  const g = graderOf(core);
  if (!g || !g.keys.length) {
    const b = block({ title: "Grader check" });
    b.body.append(el("p", { class: "ui-empty" }, "No round's test answers have been read yet."));
    return { el: b.el };
  }
  const gl = groupLabels(core);
  const sub = `Read from the public test answers of ${plural(g.rounds.length, "round")}. A clearly different value from the key: the final answer is a different number, word or equation from the key; either the grader was lenient or the key is wrong. Differs in form: the answer is written differently from the key; many are the same answer.`;
  const b = block({ title: "Grader check", sub });
  const columns = [{ key: "label", label: "Source", sortable: false }];
  for (const m of g.measures) {
    columns.push({ key: `${m.name}-now`, label: headCell(m.name, roundWord(core, ctx, m.round)), num: true, sortable: false, cls: columns.length > 1 ? "tp-split" : "", get: (r) => m.current(r.key), format: (v) => valueCell(v, m.digits) });
    columns.push({ key: `${m.name}-all`, label: headCell(m.name, `all ${plural(m.read, "round")} read`), num: true, sortable: false, get: (r) => m.pooled(r.key), format: (v) => rateCell(v, m.digits) });
  }
  const rows = g.keys.map((k) => ({ key: k, label: gl[k] || k }));
  const t = table({ columns, rows, id: "tp-grader", caption: "Passes whose final answer is a clearly different value from the key, or differs from it in form, by source" });
  t.classList.add("tp-grader");
  b.body.append(t);
  const judged = formJudged(core);
  if (judged?.overall) {
    const p = note(formSentence(judged.overall));
    p.classList.add("tp-judged");
    b.body.append(p);
  }
  if (judged?.rulings.length) b.body.append(rejectedPart(judged.rulings, ctx));
  b.body.append(perRoundFold(g, ctx, judged));
  return { el: b.el };
}

/** The judges' columns of the per-round table, on the first row of each round (they rule the round's passes of both models).
 *  The wrong share of a round is an estimate, with its range, when they ruled a sample of its pairs; when they ruled every
 *  pair it is what happened, a plain value. */
function judgedColumns(judged) {
  const of = (r) => (r.first ? judged.rounds.get(r.round) || null : null);
  const ruled = (f) => !!f && num(f.checked) > 0;
  const share = (f) => {
    const s = isObj(f.wrong_share) ? f.wrong_share : null;
    if (!s || num(s.value) === null) return null;
    if (num(f.pairs) !== null && num(f.checked) >= num(f.pairs)) return valueCell(s, 1);
    return num(s.lo) !== null && num(s.hi) !== null ? rateCell(s, 1) : null;
  };
  return [
    { key: "jChecked", label: headCell("Checked", "answer pairs"), num: true, sortable: false, cls: "tp-split", get: of, format: (f) => (f ? [el("span", { class: "tp-pv" }, fmtInt(num(f.checked) ?? 0)), num(f.pairs) !== null ? el("span", { class: "tp-pr" }, `of ${fmtInt(f.pairs)}`) : null] : null) },
    { key: "jSame", label: "Same", num: true, sortable: false, get: of, format: (f) => (ruled(f) ? fmtInt(num(f.same) ?? 0) : null) },
    { key: "jWrong", label: "Wrong", num: true, sortable: false, get: of, format: (f) => (ruled(f) ? fmtInt(num(f.wrong) ?? 0) : null) },
    { key: "jShare", label: headCell("Wrong share", "95% range"), num: true, sortable: false, get: of, format: (f) => (ruled(f) ? share(f) : null) },
    { key: "jEst", label: "Estimated wrong passes", num: true, sortable: false, get: of, format: (f) => (ruled(f) && num(f.passes_wrong_est) !== null ? `about ${fmtInt(Math.round(f.passes_wrong_est))}` : null) },
  ];
}

/** the per-round table of the read answers: a row for the defending model and one for the round's winner; the judges' columns
 *  when they ruled any pair */
function perRoundFold(g, ctx, judged) {
  const rows = [];
  for (const r of [...g.rounds].sort((a, c) => c.round - a.round)) {
    const roles = r.rollout.roles || {};
    const clear = num(r.rollout.clear_false_pass_rate) !== null;
    let first = true;
    for (const role of ["head", "winner"]) {
      if (!roles[role]) continue;
      rows.push({ round: r.round, role, row: r, x: roles[role], clear, first });
      first = false;
    }
  }
  const anyClear = rows.some((r) => r.clear);
  const pct = (n, of, digits) => (of > 0 ? fmtPct(n / of, digits) : "n/a");
  const count = (n, of, digits) => [el("span", { class: "tp-pv" }, fmtInt(n)), el("span", { class: "tp-pr" }, pct(n, of, digits))];
  const columns = [
    { key: "round", label: "Round", sortable: false },
    { key: "role", label: "Model", sortable: false, format: (v, r) => roleName(v, r.row) },
    { key: "rows", label: "Answers", num: true, sortable: false, get: (r) => r.x.rows },
    { key: "passes", label: "Passes", num: true, sortable: false, get: (r) => r.x.passes },
    ...(anyClear ? [{ key: "clear", label: "A clearly different value from the key", num: true, sortable: false, get: (r) => r, format: (r) => (r.clear ? count(r.x.clear_false_pass ?? 0, r.x.passes, 2) : el("span", { class: "tp-na" }, "not measured")) }] : []),
    { key: "review", label: "Differ from the key in form", num: true, sortable: false, get: (r) => r.x, format: (x) => count(x.pass_needs_review, x.passes, 1) },
    ...(judged?.any ? judgedColumns(judged) : []),
    { key: "looks", label: "Fails that look right", num: true, sortable: false, cls: judged?.any ? "tp-split" : "", get: (r) => r.x.fail_looks_right },
    { key: "cap", label: "Hit the token cap", num: true, sortable: false, get: (r) => r.x, format: (x) => count(x.cap_hits, x.rows, 1) },
    { key: "guess", label: "Guessed the answer", num: true, sortable: false, get: (r) => r.x.answer_guess_rate, format: (v) => (num(v) === null ? "" : fmtPct(v, 1)) },
    { key: "guessPass", label: "Guessed the answer among passes", num: true, sortable: false, get: (r) => r.x.answer_guess_rate_on_pass, format: (v) => (num(v) === null ? "" : fmtPct(v, 1)) },
    { key: "trial", label: "Trial step", num: true, sortable: false, get: (r) => r.x.trial_step_rate, format: (v) => (num(v) === null ? "" : fmtPct(v, 1)) },
    { key: "tokens", label: "Median tokens", num: true, sortable: false, get: (r) => r.x.tokens_p50 },
    { key: "open", label: "", sortable: false, get: (r) => r, format: (r) => (r.first ? el("a", { href: ctx.href({ examples: [r.round, { flag: "pass_needs_review" }] }) }, "open examples") : null) },
  ];
  const t = table({ columns, rows, limit: 10, href: (r) => ctx.href({ round: r.round }), id: "tp-rounds", caption: "The read answers of each round, for the defending model and the round's winner", empty: "No round has per-model counts." });
  t.classList.add("tp-rounds");
  const key = judged?.any ? note("Checked to Estimated wrong passes: the judges’ sample of the round’s passes that differ from the key in form, both models together.") : null;
  return el("details", { class: "tp-fold" }, el("summary", {}, "Per-round table"), el("div", { class: "tp-fold-body" }, key, t));
}

/* ================================================================ Question supply */

const reported = (v) => (num(v) === null ? el("span", { class: "tp-na" }, "not reported") : fmtInt(v));

function supplyBlock(core) {
  const g = core.generator;
  if (!g) return null;
  const epochs = [...(Array.isArray(g.epochs) ? g.epochs : [])].sort((a, b) => b.closed_at - a.closed_at).slice(0, EPOCHS_SHOWN);
  const facts = [];
  if (num(g.reserve_size) !== null) facts.push("Vetted questions waiting to enter: ", el("span", { class: "tp-fact" }, fmtInt(g.reserve_size)), ". ");
  if (num(g.pool_miner_questions) !== null) facts.push("Miner-submitted questions in the pool: ", el("span", { class: "tp-fact" }, fmtInt(g.pool_miner_questions)), ".");
  let aside = null;
  const url = core.meta?.links?.pool;
  if (url) {
    aside = goLink("The public pool page", url);
    aside.target = "_blank";
    aside.rel = "noopener";
    aside.title = "Opens in a new tab";
  }
  const b = block({ title: "Question supply", sub: facts.length ? facts : null, aside });
  const columns = [
    { key: "closed_at", label: "Closed", sortable: false, format: (v) => relSpan(v) },
    { key: "tasks", label: "Submitted", num: true, format: reported },
    { key: "accepted", label: "Accepted", num: true, format: reported },
    { key: "broken", label: "Judged broken", num: true, format: reported },
    { key: "admitted", label: "Admitted to the pool", num: true, format: reported },
    { key: "hotkeys", label: "Submitters", num: true, format: reported },
  ];
  const t = table({ columns, rows: epochs, id: "tp-supply", caption: "The newest generator epochs, newest first", empty: "No epochs yet." });
  b.el.classList.add("tp-supply");
  b.body.append(t);
  return { el: b.el };
}

/* ================================================================ the fold-outs */

// Each block under the two open items is a fold-out of the page's set (foldset.js): { id, name, summary, mark?, key?, cls?,
// draw(body) }. Its summary is the block's key reading from the data, one line; a block with nothing to show has no fold-out.

const lowerFirst = (t) => (t ? t.charAt(0).toLowerCase() + t.slice(1) : t);

/** a figure part ({ el, draw? }) drawn into a fold-out's body */
const figureIn = (make) => (body) => {
  const f = make();
  if (!f) return;
  body.append(f.el);
  if (f.draw) f.draw();
};

/** "4,211 removed from the pool, most often several valid answers (1,139) and ill-posed (762)" */
function reasonsLine(sources) {
  const s = sources.find((x) => x.key === "removed") || sources.find((x) => x.key === "refused") || sources[0];
  const total = sum(Object.values(s.counts));
  const top = Object.entries(s.counts)
    .sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0]))
    .slice(0, 2)
    .map(([code, n]) => `${reasonLabel(code)} (${fmtInt(n)})`);
  const what = s.key === "removed" ? `${fmtInt(total)} removed from the pool` : s.key === "refused" ? `${fmtInt(total)} refused when submitted` : `${fmtInt(total)} ${s.sub ? `${s.sub} ` : ""}found broken by the audit`;
  return `${what}, most often ${andList(top)}`;
}

/** "round 186: 0.08% of passes a clearly different value from the key · 5.4% differ from it in form" (every pass of that round) */
function graderLine(g) {
  const r = last(g.rounds);
  const clear = num(r.rollout.clear_false_pass_rate);
  const form = num(r.rollout.false_pass_rate);
  const parts = [clear !== null ? `${fmtPct(clear, 2)} of passes a clearly different value from the key` : null, form !== null ? `${fmtPct(form, 1)} ${clear !== null ? "differ from it" : "of passes differ from the key"} in form` : null].filter(Boolean);
  return `round ${r.round}: ${parts.join(" · ")}`;
}

/** "10,000 questions: miner-submitted 33% · original pool 53% · screened imports 14%" */
function poolLine(core, pool) {
  const gl = groupLabels(core);
  const mix = pool.now.pool.mix;
  const total = sum(Object.values(mix));
  const parts = [...GROUPS, ...Object.keys(mix).filter((k) => !GROUPS.includes(k))].filter((k) => num(mix[k]) > 0).map((k) => `${lowerFirst(gl[k] || k)} ${fmtPct(mix[k] / total, 0)}`);
  return `${plural(total, "question")}: ${parts.join(" · ")}`;
}

/** "0 vetted questions waiting · newest epoch: 1,784 submitted, 207 accepted, 62 admitted to the pool", or "" with nothing */
function supplyLine(g) {
  const parts = [];
  if (num(g.reserve_size) !== null) parts.push(`${plural(g.reserve_size, "vetted question")} waiting`);
  const e = arr(g.epochs).filter((x) => isObj(x) && num(x.closed_at) !== null).sort((a, b) => b.closed_at - a.closed_at)[0];
  if (e && num(e.tasks) !== null) {
    const more = [num(e.accepted) !== null ? `${fmtInt(e.accepted)} accepted` : null, num(e.admitted) !== null ? `${fmtInt(e.admitted)} admitted to the pool` : null].filter(Boolean);
    parts.push(`newest epoch: ${[`${fmtInt(e.tasks)} submitted`, ...more].join(", ")}`);
  }
  if (!parts.length && num(g.pool_miner_questions) !== null) parts.push(`${plural(g.pool_miner_questions, "miner-submitted question")} in the pool`);
  return parts.join(" · ");
}

/** "Question quality over time", or null when none of its panels has a chart (no judges' summary, or no day of any data) */
function qualityItem(core) {
  if (!isObj(core.judge)) return null; // every panel but the guard's is the judges', and that one counts what they confirmed
  const br = brokenReading(core);
  const series = brokenOverTime(core);
  const hist = keyHistory(core);
  const kc = keyChecks(core);
  const panels = [brokenPanel(core, br, series), keysPanel(core, hist), removalsPanel(core), stabilityPanel(core)].filter(Boolean);
  if (!panels.some((p) => p.draw)) return null;
  const removals = removalsOf(core);
  const ax = dayAxis([...series.map((p) => p.date), ...hist.map((p) => p.date), ...(removals || []).map((r) => r.date), ...arr(core.judge?.stability?.days).map((d) => d?.date)]);
  if (!ax) return null;
  const problem = arr(problems(core)).find((p) => p.id === "broken");
  const newest = removals ? last(removals) : null;
  const summary = qualityLine(br, series, kc) || (newest ? `${fmtInt(newest.removed)} removed by the guard on ${dayText(dayOf(newest.date))}` : "judge stability by night");
  return {
    id: "quality",
    key: QUALITY_KEY,
    name: "Question quality over time",
    summary,
    mark: problem ? stateMark(problem.state, problem.stateLabel) : null,
    cls: "tp-qfold",
    draw: (body) => {
      body.append(el("div", { class: "tp-quality" }, ...panels.map((p) => p.el)));
      const phone = isPhone();
      const first = panels.find((p) => p.draw);
      const geo = { W: bodyWidth(first.plot, 280), r: phone ? QP.rPhone : QP.r, phone };
      let lowest = null;
      for (const p of panels) if (p.draw) lowest = p.draw(ax, geo);
      if (lowest) dayTicks(lowest, ax, geo);
    },
  };
}

/** the fold-outs under the open items, in page order (TEST_FOLDS) */
function testFolds(core, ctx) {
  const sources = reasonSources(core);
  const g = graderOf(core);
  const dd = difficultyOf(core);
  const pool = poolOf(core);
  const topics = topicsOf(core, true);
  const supply = core.generator ? supplyLine(core.generator) : "";
  return [
    qualityItem(core),
    sources.length ? { id: "reasons", name: "What is wrong with them", summary: reasonsLine(sources), draw: (body) => body.append(reasonsBlock(core).el) } : null,
    g && g.keys.length ? { id: "grader", name: "Grader check", summary: graderLine(g), draw: (body) => body.append(graderBlock(core, ctx).el) } : null,
    dd
      ? {
          id: "difficulty",
          name: "Difficulty of the pool now",
          summary: `${fmtPct(dd.useful, 0)} of pool questions solved ${fmtPct(BAND[0], 0)} to ${fmtPct(BAND[1], 0)} of the time · ${fmtPct(dd.easy, 0)} too easy · ${fmtPct(dd.hard, 0)} too hard`,
          draw: figureIn(() => difficultyFigure(core)),
        }
      : null,
    pool ? { id: "pool", name: "Pool by source", summary: poolLine(core, pool), draw: figureIn(() => poolFigure(core, ctx)) } : null,
    topics ? { id: "topics", name: "What the pool covers", summary: `largest topic: ${topics.top.label}, ${fmtPct(topics.top.share, 0)} of the pool`, draw: figureIn(() => topicsFigure(core)) } : null,
    supply ? { id: "supply", name: "Question supply", summary: supply, draw: (body) => body.append(supplyBlock(core).el) } : null,
  ].filter(Boolean);
}

/* ================================================================ section */

export function render(mount, core, ctx) {
  const pending = [];
  const add = (part) => {
    if (!part) return null;
    if (part.draw) pending.push(part.draw);
    return part.el;
  };
  // always open: the answer, the measured broken share with the classifier's screen beside it, and the questions where the
  // model disagrees with the key (its wrong keys and unclear questions are what the owner acts on)
  const head = pageLead(core, "test");
  const broken = add(brokenFigure(core));
  const screen = add(screenBlock(core, ctx));
  const top = screen ? pair(broken, screen) : broken;
  if (screen) top.classList.add("tp-broken");
  const keys = keyBlock(core, ctx);
  // the rest behind fold-outs, closed by default, each with its block's key reading on its closed line
  const host = el("div", { class: "rv-folds tp-folds" });
  const root = el("div", { class: "tp" }, head ? lead(head) : null, top, keys ? keys.el : null, host);
  mount.replaceChildren(root);
  for (const draw of pending) draw();
  const S = foldSet({ page: "test", host, folds: testFolds(core, ctx), linked: testLink });
  if (keys && keys.blind) foldSet({ page: "test-blind", host: keys.blindHost, folds: [keys.blind], linked: testLink }).drawOpen();
  S.drawOpen();
}

/** the fold-out an address opens: #quality, #reasons, #grader, #difficulty, #pool, #topics, #supply, #blind */
function testLink(hash) {
  const m = /^#([a-z][a-z-]*)(?:[&?]|$)/.exec(hash || "");
  return m && TEST_FOLDS.includes(m[1]) ? m[1] : null;
}
