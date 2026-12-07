// roundview.js - sections "roundtop" and "roundview" of the round page (?page=round&round=N): what a round decided, where the
// challenger's gain came from, and every question of its test side by side. roundfile.js draws the section between the two.
//
//   renderTop   "roundtop"   the outcome: kicker with the neighbouring rounds, the headline (readings.roundOutcome().line) with
//                            its state, its facts rows and the deck (readings.roundNews().deck); beside it the round's entries.
//                            Any entry with an outcome string can be compared: "compare" makes it the challenger of the page.
//   renderView  "roundview"  "Where the gain came from": the gain beyond chance and the questions by class (gainbars.js), then the count of the six
//                            classes (roles.H2H) for every scored question and every group of questions; every number is a
//                            filter. Then the questions: chips, Sort and Find over one table whose rows are drawn near the
//                            viewport only. One row is open at a time; lanes.js draws its inside (renderOpen / disposeOpen).
//
// The data: rvdata.js loads data/rv/r000NNN.json and data/questions_now.json, and viewOf() classes every question for the
// challenger. The view (challenger, filter, open question, the open row's switches, Find, Sort) lives in the address as
// #rv?... (rvdata.js parseView / viewHash), written with history.replaceState; a same-page link that pushes a new #rv hash
// (and Back or Forward to it) is followed in place.
//
// Keys (ignored while a text field has the focus): j k and the arrow keys close the open row and open the next or previous one
// (a row is selected but not open: they move the selection); Enter opens the selected row; Esc closes; / Find; t thinking;
// s the other answer of the defending model; r the next training row; g then w l p f b n jumps to the first question won,
// lost, unsure and the challenger passed or failed, both passed, both failed. Styles: css/roundview.css (classes rv-).

import { el, svgEl, relSpan, fmtInt, fmtNum, fmtPct, plural, list, MINUS } from "./util.js";
import { kicker, table, stateMark, roleTag as roleMark, seg, figure, pair } from "./ui.js";
import { Plot, pal, tip, textWidth, glyph } from "./charts.js";
import { drawWithFile, rowsState } from "./gainrounds.js";
import { gainBars, classBar } from "./gainbars.js";
import { BANDS, ramps } from "./trainbands.js";
import { roundOutcome, roundNews } from "./readings.js";
import * as readings from "./readings.js"; // answerStatus, read through the namespace: a build without it still loads
import { H2H, H2H_PAIR, h2hDots, roleTag } from "./roles.js";
import { loadRound, roundData, viewOf, parseView, viewHash, defaultView, fileRows, keyRows, CLASS_IDS, CLASS_ANSWERS, PRESETS, beforeOf, qGroups, rGroups, passes, chipCounts, classOfView, filtersOn, firstOf, FIRST_MIN } from "./rvdata.js";
import { fileFold, foldOut, poolFold, recordsOf, recordsTable, beforeText } from "./roundfile.js";

/* ---- lanes.js draws the inside of an open row (renderOpen / disposeOpen). It is imported when a row first opens, behind a
   guard: while the module cannot be loaded the row says so in one line, and the page keeps working. ---- */
let lanes = null;
let lanesLoad = null;

function loadLanes() {
  if (!lanesLoad) {
    lanesLoad = import("./lanes.js").then(
      (m) => (lanes = m && typeof m.renderOpen === "function" ? m : null),
      () => null
    );
  }
  return lanesLoad;
}

function renderOpen(host, o) {
  if (lanes) {
    try {
      lanes.renderOpen(host, o);
    } catch (err) {
      console.error("the open row failed to draw", err);
    }
    return;
  }
  if (!host.firstChild) host.append(el("p", { class: "rv-pending" }, "The answers open here; this part is being built."));
  loadLanes().then((m) => {
    if (!m || !host.isConnected || !S.open || S.open.detail !== host) return;
    host.replaceChildren();
    drawLanes();
  });
}

function disposeOpen(host) {
  if (lanes && typeof lanes.disposeOpen === "function") lanes.disposeOpen(host);
}

const NA = "n/a";
const AP = "’";
const KATEX_SRC = "vendor/katex.min.js";
const NARROW = "(max-width: 759px)";
const ROW_H = 40;
const ROW_H_NARROW = 64;
const OVERSCAN = 600; // px drawn above and below the viewport
const CLASS = Object.fromEntries(H2H.map((c) => [c.id, c]));
const RANK = Object.fromEntries(CLASS_IDS.map((c, i) => [c, i]));
const INITIAL = { w: "gained", l: "lost", p: "split_pass", f: "split_fail", b: "both_pass", n: "both_fail" };
const MARK = { P: "✓", F: "✕", C: "◷", E: "!", "-": "–" };
const WORD = { P: "passed", F: "failed", C: "ran out of length", E: "error", "-": "no answer" };
const MARK_CLASS = { P: "p", F: "f", C: "c", E: "e", "-": "n" };
const PAIRS = ["differ", "split", "same"];

const isNum = (v) => typeof v === "number" && Number.isFinite(v);
const arr = (v) => (Array.isArray(v) ? v : []);
const obj = (v) => (v && typeof v === "object" && !Array.isArray(v) ? v : {});

/* ================================================================ state */

const S = {
  round: null, // the round the state belongs to
  v: defaultView(), // the view, as in the address
  lastHash: null, // the hash this module last wrote
  data: null, // { index, now, build } of S.round
  loading: null, // the round being loaded
  rv: null, // viewOf() for the challenger
  byId: new Map(), // question id -> item, test and file
  list: [], // the questions shown, in order
  resolved: false, // the address has been checked against the data
  rowIdx: 0, // the open row's training row, as an index into its rows (state.row of lanes.js)
  sel: null, // id of the selected row
  open: null, // { id, detail } the open row and the host lanes.js draws into; kept across redraws
  openIdx: -1,
  topSec: null, // { mount, core, ctx } of the last draw of each section
  viewSec: null,
  dom: null, // the parts of the roundview section that change in place
  narrow: false,
  scrollToOpen: false,
  scrollToList: false,
  sheets: new Set(), // the filter sheets open at phone width ("questions", "records")
  subFolds: new Set(), // the count's folds the reader opened (By source, By topic, Split by)
  recs: null, // the training records of the winner's file
  questionsOpen: false, // the fold-out "Every test question, side by side" is open
  fileOpen: false, // the fold-out of the compared challenger's own file is open: "What the winner trained on"
  gKey: 0, // time of a "g" press waiting for its class initial
  warned: new Set(),
};

function resetFor(round) {
  dropOpen();
  S.round = round;
  S.v = readAddress();
  S.lastHash = null;
  S.data = null;
  S.rv = null;
  S.byId = new Map();
  S.list = [];
  S.resolved = false;
  S.rowIdx = 0;
  S.sel = null;
  S.scrollToOpen = Boolean(S.v.q || S.v.row !== null);
  S.scrollToList = false;
  S.questionsOpen = wantsQuestions(S.v) || foldMemory("questions", true); // the test answers are open unless the viewer closed them
  S.fileOpen = wantsRecords(S.v) || foldMemory("file");
}

/** which file a challenger's filters and training rows are about: the winner's, or none */
const fileKey = (ch) => (ch && ch.role === "winner" ? "winner" : null);

/* ---- the two fold-outs: "Every test question, side by side" is open and "What the winner trained on" closed for a fresh
   viewer; each remembers the reader's own choice (a click on its line, per viewer, across rounds), never an open set by a
   link or a count; an address that names questions (an open question, a filter, Find, a training row) opens the questions,
   and one with training-record filters opens the file, whatever was remembered ---- */

const FOLD_KEY = { file: "aw-fold-file", questions: "aw-fold-questions" };

function foldMemory(which, dflt = false) {
  try {
    const v = localStorage.getItem(FOLD_KEY[which]);
    return v === null ? dflt : v === "open";
  } catch {
    return dflt; // storage can be blocked (a private window): the default
  }
}

function rememberFold(which, open) {
  try {
    localStorage.setItem(FOLD_KEY[which], open ? "open" : "closed");
  } catch {
    /* this visit only */
  }
}

const wantsQuestions = (v) => Boolean(v.q || v.find || v.row !== null || filtersOn(v));
const wantsRecords = (v) => Object.values(v.f || {}).some((xs) => xs.length > 0);

const readAddress = () => (/^#rv(\?|$)/.test(location.hash) ? parseView(location.hash) : defaultView());

function ensureRound(round) {
  if (S.round !== round) resetFor(round);
}

/** draw both sections again (the shell keeps the reader's place) */
function redraw() {
  if (S.topSec && S.topSec.mount.isConnected) S.topSec.ctx.rerender();
  if (S.viewSec && S.viewSec.mount.isConnected) S.viewSec.ctx.rerender();
}

function load(round, core) {
  const build = (core.meta && core.meta.build_id) || "";
  if (S.loading === `${round}:${build}`) return;
  S.loading = `${round}:${build}`;
  loadRound(round, build).then(
    (d) => {
      S.loading = null;
      if (S.round !== round) return;
      S.data = { index: d.index, now: d.now, build };
      S.resolved = false;
      redraw();
    },
    () => {
      S.loading = null;
      if (S.round === round) redraw();
    }
  );
}

/* ================================================================ the address */

/** the rows of the winner's file that belong to a question: its own rows, or the rows that hold its key */
function rowNumbers(x) {
  if (!x) return [];
  if (!x.inTest) return arr(x.q.rows).map((r) => r && r.row).filter(isNum);
  const own = fileRows(x.q);
  return own.length ? own.map((r) => r && r.row).filter(isNum) : keyRows(x.q).filter(isNum);
}

function writeAddress() {
  const x = S.open ? S.byId.get(S.open.id) : null;
  const nums = rowNumbers(x);
  S.v.q = x ? x.id : null;
  S.v.row = x && S.rowIdx > 0 && S.rowIdx < nums.length ? nums[S.rowIdx] : null;
  const h = viewHash(S.v);
  S.lastHash = h;
  if (h !== location.hash && !(h === "" && (location.hash === "" || location.hash === "#"))) history.replaceState(history.state, "", location.pathname + location.search + h);
}

/** a view in another challenger's terms: the winner's file is the winner's, so its filters go with another entry */
function viewFor(uid) {
  const index = S.data ? S.data.index : {};
  const ch = arr(index.challengers).find((c) => c.uid === uid);
  const v = { ...S.v, vs: uid === index.default_uid ? null : uid };
  const keep = fileKey(ch) === "winner";
  if (!keep) {
    v.is = v.is.filter((k) => k !== "file" && k !== "keyin");
    v.also = false;
  }
  const x = v.q ? S.byId.get(v.q) : null;
  if (x && !x.inTest && !keep) v.q = null;
  return v;
}

function compare(uid) {
  S.v = viewFor(uid);
  S.resolved = false;
  S.lastHash = viewHash(S.v);
  history.replaceState(history.state, "", location.pathname + location.search + S.lastHash);
  redraw();
}

/** a click on a link to another challenger of this round changes it in place; a click with a modifier opens the link */
function compareLink(href, uid, text) {
  const a = el("a", { href, class: "rv-cmp" }, text);
  a.addEventListener("click", (e) => {
    if (e.defaultPrevented || e.button !== 0 || e.metaKey || e.ctrlKey || e.shiftKey || e.altKey) return;
    e.preventDefault();
    compare(uid);
  });
  return a;
}

function onHashChange() {
  if (!S.viewSec || !S.viewSec.mount.isConnected) return;
  const h = location.hash;
  if (h && h !== "#" && !/^#rv(\?|$)/.test(h)) return;
  const v = h && h !== "#" ? parseView(h) : defaultView();
  if (viewHash(v) === S.lastHash) return;
  S.v = v;
  S.lastHash = viewHash(v);
  S.resolved = false;
  S.scrollToOpen = Boolean(v.q || v.row !== null);
  S.scrollToList = !S.scrollToOpen; // a link that changed the filter: show the questions it chose
  if (wantsQuestions(v)) S.questionsOpen = true;
  if (wantsRecords(v)) S.fileOpen = true;
  redraw();
}

/* ================================================================ numbers */

/** a signed decimal with a real minus and no sign on zero */
function signed(v, digits) {
  if (!isNum(v)) return NA;
  const t = Math.abs(v).toFixed(digits);
  return `${Number(t) === 0 ? "" : v > 0 ? "+" : MINUS}${t}`;
}

const pts = (frac) => signed(frac * 100, 1);

/** the six points of gain to one decimal, rounded so that they add up to the rounded total (largest remainder) */
function pointsShown(points, total) {
  const tenths = CLASS_IDS.map((id) => (isNum(points[id]) ? points[id] : 0) * 1000);
  const floors = tenths.map((v) => Math.floor(v + 1e-9));
  let k = Math.round(total * 1000) - floors.reduce((a, b) => a + b, 0);
  const order = tenths.map((v, i) => [v - floors[i], i]).sort((a, b) => b[0] - a[0]);
  const out = floors.slice();
  for (let j = 0; j < order.length && k > 0; j++, k--) out[order[j][1]] += 1;
  return Object.fromEntries(CLASS_IDS.map((id, i) => [id, out[i] / 10]));
}

const pct1 = (v) => fmtPct(v, 1);

/* ================================================================ maths in the cells: KaTeX, loaded once, for rows on screen */

let katexPromise = null;
let katexFailed = false;
const texCache = new Map(); // tex -> rendered node to clone, or null when it does not parse
const mathQueue = new Set();
let mathFrame = 0;

function loadKatex() {
  if (window.katex) return Promise.resolve(window.katex);
  if (!katexPromise) {
    katexPromise = new Promise((resolve, reject) => {
      const s = document.createElement("script");
      s.src = KATEX_SRC;
      s.onload = () => (window.katex ? resolve(window.katex) : reject(new Error("katex missing")));
      s.onerror = () => reject(new Error("katex failed to load"));
      document.head.append(s);
    }).catch((err) => {
      katexFailed = true;
      throw err;
    });
  }
  return katexPromise;
}

function texNode(tex) {
  if (!texCache.has(tex)) {
    let node = null;
    try {
      const span = document.createElement("span");
      window.katex.render(tex, span, { output: "mathml", throwOnError: true, displayMode: false, trust: false, strict: "ignore" });
      node = span.firstChild ? span : null;
    } catch {
      node = null;
    }
    if (texCache.size > 4000) texCache.clear();
    texCache.set(tex, node);
  }
  const n = texCache.get(tex);
  return n ? n.cloneNode(true) : null;
}

const WRAPPED = /^\s*(?:\$\$([\s\S]+)\$\$|\$([\s\S]+)\$|\\\(([\s\S]+)\\\)|\\\[([\s\S]+)\\\])\s*$/;
const INLINE = /\$\$([\s\S]+?)\$\$|\\\[([\s\S]+?)\\\]|\\\(([\s\S]+?)\\\)|\$(?!\s)([^$\n]+?)(?<!\s)\$/g;
const TEXLIKE = /[\\^_{}]/;

const CUT_AT = 118; // the round index cuts keys and final answers to 120 characters

/** a TeX string the index cut short, made whole enough to typeset: an opening delimiter with no end, a command cut in the
 *  middle and a dangling ^ _ { dropped, \left and \right let go, open braces closed; null when that changes nothing */
function repairTex(t) {
  let s = t.replace(/^\s*(\\\(|\\\[|\$\$?)/, "").replace(/\\(left|right)(?![a-zA-Z])/g, "");
  s = s.replace(/\\[a-zA-Z]*$/, "").replace(/[\\^_{\s]+$/, "");
  const open = (s.match(/(?<!\\)\{/g) || []).length - (s.match(/(?<!\\)\}/g) || []).length;
  if (open > 0) s += "}".repeat(open);
  return s && s !== t ? s : null;
}

/** an answer or a key: the whole string is TeX when it looks like it (with or without $...$ around it); one the index cut
 *  short is typeset up to the cut, with an ellipsis */
function typesetAnswer(n) {
  const raw = n.dataset.tex;
  const m = WRAPPED.exec(raw);
  let node = texNode(m ? m[1] ?? m[2] ?? m[3] ?? m[4] : raw);
  let cut = false;
  if (!node && raw.length >= CUT_AT) {
    const fixed = repairTex(raw);
    node = fixed ? texNode(fixed) : null;
    cut = Boolean(node);
  }
  if (node) n.replaceChildren(node, ...(cut ? ["…"] : []));
  n.classList.toggle("raw", !node);
}

/** a line of question text: the maths between its delimiters */
function typesetText(n) {
  const text = n.dataset.mtext;
  const out = [];
  let last = 0;
  INLINE.lastIndex = 0;
  let m;
  while ((m = INLINE.exec(text))) {
    const node = texNode(m[1] ?? m[2] ?? m[3] ?? m[4]);
    if (!node) continue;
    if (m.index > last) out.push(text.slice(last, m.index));
    out.push(node);
    last = m.index + m[0].length;
  }
  if (!out.length) return;
  if (last < text.length) out.push(text.slice(last));
  n.replaceChildren(...out);
}

/** run fn on the next frame, or after 50 ms when frames are held back (a hidden tab, a headless run) */
function nextFrame(fn) {
  let done = false;
  const run = () => {
    if (done) return;
    done = true;
    fn();
  };
  requestAnimationFrame(run);
  setTimeout(run, 50);
}

function scheduleMath() {
  if (mathFrame) return;
  mathFrame = 1;
  nextFrame(runMath);
}

function runMath() {
  mathFrame = 0;
  const t0 = performance.now();
  for (const n of mathQueue) {
    mathQueue.delete(n);
    if (!n.isConnected) continue;
    if (n.dataset.tex !== undefined) typesetAnswer(n);
    else typesetText(n);
    delete n.dataset.pending;
    if (performance.now() - t0 > 8) break;
  }
  if (mathQueue.size) scheduleMath();
}

function queueMath(root) {
  for (const n of root.querySelectorAll("[data-pending]")) mathQueue.add(n);
  if (!mathQueue.size) return;
  if (window.katex) scheduleMath();
  else if (!katexFailed) loadKatex().then(scheduleMath, () => mathQueue.clear());
}

/** an answer, a key: text now, maths once KaTeX has it (only when it looks like TeX) */
function answerSpan(text, cls = "rv-a") {
  const t = String(text ?? "");
  const n = el("span", { class: cls, title: t.length > 24 ? t : null }, t);
  if (TEXLIKE.test(t)) {
    n.dataset.tex = t;
    n.dataset.pending = "1";
  }
  return n;
}

function textSpan(text) {
  const t = String(text ?? "");
  const n = el("span", { class: "rv-t" }, t);
  if (/[$\\]/.test(t)) {
    n.dataset.mtext = t;
    n.dataset.pending = "1";
  }
  return n;
}

/* ================================================================ the three-dot mark */

function dotsOf(x) {
  if (x.cls) return h2hDots(x.cls);
  if (!x.inTest) return null;
  const d = String(x.q.d || "");
  return [...[...d].map((l) => l === "P"), x.letter === "P"];
}

function dots(flags, label) {
  if (!flags) return el("span", { class: "rv-dots none", "aria-hidden": "true" });
  const box = el("span", { class: "rv-dots", role: "img", "aria-label": label });
  flags.forEach((on, i) => {
    const last = i === flags.length - 1;
    if (last) box.append(el("i", { class: "gap" }));
    box.append(el("i", { class: `${last ? "c" : "d"}${on ? " p" : ""}` }));
  });
  return box;
}

function dotsLabel(x) {
  if (x.cls) return longLabel(x.cls);
  if (!x.inTest) return "Not in this test";
  return x.easy ? "Easy-check question, not scored" : "Not scored";
}

/* ================================================================ section: roundtop */

function neighbours(ctx, round) {
  const rs = [...ctx.ix.rounds.keys()].sort((a, b) => a - b);
  return { prev: [...rs].reverse().find((r) => r < round) ?? null, next: rs.find((r) => r > round) ?? null };
}

/** the text of a fact with the piece that names a round or an entry made a link */
function factText(ctx, round, f) {
  if (isNum(f.round)) return linkIn(f.text, `round ${f.round}`, (t) => el("a", { href: ctx.href({ round: f.round }) }, t));
  if (Array.isArray(f.entry) && f.entry[0] === round && isNum(f.entry[1])) {
    const uid = f.entry[1];
    return linkIn(f.text, `uid ${uid}`, (t) => compareLink(ctx.href({ round, ...viewFor(uid) }), uid, t));
  }
  if (Array.isArray(f.entry)) return linkIn(f.text, `uid ${f.entry[1]}`, (t) => el("a", { href: ctx.href({ round: f.entry[0], vs: f.entry[1] }) }, t));
  return [f.text];
}

function linkIn(text, needle, make) {
  const i = text.indexOf(needle);
  if (i < 0) return [make(text)];
  return [text.slice(0, i), make(needle), text.slice(i + needle.length)];
}

function outcomeColumn(core, ctx, round, out, news) {
  const { prev, next } = neighbours(ctx, round);
  const nav = el(
    "nav",
    { class: "rv-nav", "aria-label": "Neighbouring rounds" },
    prev !== null ? el("a", { href: ctx.href({ round: prev }), rel: "prev" }, `‹ Round ${prev}`) : null,
    next !== null ? el("a", { href: ctx.href({ round: next }), rel: "next" }, `Round ${next} ›`) : null
  );
  const closed = news && isNum(news.closedAt) ? [" · closed ", relSpan(news.closedAt)] : "";
  const facts = out ? out.facts : [];
  return el(
    "div",
    { class: "rv-outcome" },
    el("div", { class: "rv-kick" }, kicker([`Round ${round}`, closed]), nav),
    el("h1", { class: "rv-headline", "data-headline": "1" }, out ? out.line : `Round ${round}`),
    out && out.state !== "ok" ? el("div", { class: "rv-state" }, stateMark(out.state)) : null,
    facts.length ? el("dl", { class: "rv-facts" }, ...facts.map((f) => el("div", {}, el("dt", {}, f.label), el("dd", {}, ...factText(ctx, round, f))))) : null,
    news && news.deck ? el("p", { class: "rv-deck" }, news.deck) : null
  );
}

function resultCell(e) {
  const level = e.level === "watch" || e.level === "alarm" ? e.level : null;
  return el("span", { class: `rv-res${e.crowned ? " crowned" : ""}`, title: e.flags && e.flags.length ? e.flags.join("; ") : null }, e.result || NA, level ? [" ", stateMark(level)] : null);
}

/** the last cell of an entry's row: "compared below" or "compare", and "pass or fail only" when its answers are not kept */
function compareCell(ctx, round, e, chs, current, core) {
  const ch = chs.get(e.uid);
  if (!ch) return "";
  const only = ch.text !== "full" && ch.text !== "final" ? el("span", { class: "rv-only" }, "pass or fail only") : null;
  const pick = current === e.uid ? el("span", { class: "rv-cmp is-on", "aria-current": "true" }, "compared below") : compareLink(ctx.href({ round, ...viewFor(e.uid) }), e.uid, "compare");
  return el("span", { class: "rv-cmpcell" }, pick, only);
}

function entriesColumn(core, ctx, round, news) {
  const index = S.data && S.round === round ? S.data.index : null;
  const chs = new Map(arr(index && index.challengers).map((c) => [c.uid, c]));
  const current = index ? (S.rv && S.rv.challenger ? S.rv.uid : S.v.vs ?? index.default_uid) : null;
  const num = (fmt) => (v) => (isNum(v) ? fmt(v) : el("span", { class: "rv-na" }, NA));
  const off = { sortable: false };
  const tbl = table({
    caption: `The entries of round ${round}`,
    columns: [
      { key: "uid", label: "Entry", ...off, format: (v) => (isNum(v) ? `uid ${v}` : NA) },
      { key: "gain", label: "Gain, points", num: true, ...off, format: num(pts) },
      { key: "signal", label: "Signal", num: true, ...off, format: num((v) => signed(v, 2)) },
      { key: "drift", label: "Drift", num: true, ...off, cls: "rv-wide", format: num((v) => fmtNum(v, 3)) },
      { key: "weight", label: "Weight change", num: true, ...off, cls: "rv-wide", format: num((v) => fmtNum(v, v < 10 ? 2 : 0)) },
      { key: "result", label: "Result", ...off, format: (v, e) => resultCell(e) },
      { key: "pick", label: el("span", { class: "sr-only" }, "Compare"), ...off, cls: "rv-pickcol", get: (e) => e.uid, format: (v, e) => compareCell(ctx, round, e, chs, current, core) },
    ],
    rows: news ? news.entries : [],
    rowClass: (e) => (current !== null && e.uid === current ? "rv-is-ch" : null),
    empty: `No entries of round ${round} are in the data.`,
  });
  tbl.classList.add("rv-entries");
  return el("div", { class: "rv-side" }, tbl);
}

export function renderTop(mount, core, ctx) {
  S.topSec = { mount, core, ctx };
  bindGlobals();
  mount.replaceChildren();
  const r = ctx.selected;
  if (!isNum(r) || !ctx.ix.rounds.has(r)) {
    const rs = core.rounds.map((x) => x.round);
    const span = rs.length ? ` (rounds ${Math.min(...rs)} to ${Math.max(...rs)})` : "";
    mount.append(el("h1", { class: "rv-headline", "data-headline": "1" }, isNum(r) ? `Round ${r} is not in the data${span}.` : "No round is selected."));
    return;
  }
  ensureRound(r);
  if (!S.data && hasIndex(core, r)) load(r, core);
  const out = roundOutcome(core, r);
  const news = roundNews(core, r);
  mount.append(el("div", { class: "rv-top" }, outcomeColumn(core, ctx, r, out, news), entriesColumn(core, ctx, r, news)));
}

/* ================================================================ section: roundview */

/** false when the build lists the rounds that have an index and this one is not among them; null when it does not say */
function hasIndex(core, round) {
  const views = core.meta && core.meta.round_views;
  return Array.isArray(views) ? views.includes(round) : null;
}

function nothingToCompare(core, round) {
  const out = roundOutcome(core, round);
  if (out && out.kind === "no_decision") return `Round ${round} reached no decision, so there is nothing to compare.`;
  return `No entry of round ${round} has its questions in the data, so there is nothing to compare.`;
}

function plain(text) {
  return el("p", { class: "rv-plain" }, text);
}

function warnOnce(round, rv) {
  const key = `${round}:${rv.uid}`;
  if (!rv.differs || S.warned.has(key)) return;
  S.warned.add(key);
  console.warn(`round ${round}, uid ${rv.uid}: the head-to-head count of the page differs from the round index; the page shows the index's`);
}

/* ---------------------------------------------------------------- which questions are shown */

function hay(x) {
  if (x.hay === undefined) {
    const q = x.q;
    const answers = Object.values(obj(q.ca)).map((a) => a && a.a);
    const parts = [x.id, q.text, q.key, ...arr(q.da).map((a) => a && a.a), ...answers, ...fileRows(q).map((r) => r && r.a), ...arr(q.rows).map((r) => r && r.a)];
    x.hay = parts.filter((p) => typeof p === "string" && p).join("\n").toLowerCase();
  }
  return x.hay;
}

/** the chip groups of the questions list for the challenger compared, and the values any question has */
function qGroupsNow() {
  const firstMin = readFirstMin();
  if (!S.qg || S.qg.rv !== S.rv || S.qg.firstMin !== firstMin) {
    const groups = qGroups(S.rv, { firstMin });
    const all = chipCounts([...S.rv.items, ...S.rv.others], defaultView(), groups);
    const avail = Object.fromEntries(groups.map((g) => [g.id, new Set(g.values.filter((x) => all[g.id][x.id] > 0).map((x) => x.id))]));
    S.qg = { rv: S.rv, groups, avail, firstMin };
  }
  return S.qg.groups;
}

/** the questions the filters start from: the scored ones (with the file's easy-check questions when the file is chosen, and
 *  its questions that are not in this test with "also"), or the easy-check questions */
function baseOf() {
  const v = S.v;
  const rv = S.rv;
  if (v.easy) return rv.items.filter((x) => x.easy);
  const xs = rv.items.filter((x) => !x.easy || v.is.some((k) => (k === "file" || k === "keyin") && x.groups.includes(k)));
  return v.also && v.is.includes("file") ? xs.concat(rv.others) : xs;
}

const findOk = (x, f) => !f || hay(x).includes(f);

function listOf() {
  const v = S.v;
  const groups = qGroupsNow();
  const f = v.find.trim().toLowerCase();
  return sortList(baseOf().filter((x) => passes(x, v, groups) && findOk(x, f)), v.sort);
}

function sortList(xs, sort) {
  const pos = (x) => (x.inTest && isNum(x.q.pos) ? x.q.pos : 1e9);
  const w = (x) => (isNum(x.q.w) ? x.q.w : -1);
  const rank = (x) => (x.cls ? RANK[x.cls] : x.inTest ? 6 : 7);
  if (sort === "order") return xs.slice().sort((a, b) => pos(a) - pos(b));
  if (sort === "weight") return xs.slice().sort((a, b) => w(b) - w(a) || pos(a) - pos(b));
  if (sort === "easiest" || sort === "hardest") {
    const sgn = sort === "easiest" ? -1 : 1;
    const share = new Map(xs.map((x) => [x, beforeOf(x.q)?.share ?? null]));
    return xs.slice().sort((a, b) => {
      const sa = share.get(a);
      const sb = share.get(b);
      if (sa === null || sb === null) return (sa === null) - (sb === null) || pos(a) - pos(b);
      return sgn * (sa - sb) || pos(a) - pos(b);
    });
  }
  return xs.slice().sort((a, b) => rank(a) - rank(b) || pos(a) - pos(b));
}

/** the address against the data: filter values no question has are dropped; the open question is made visible */
function resolveView() {
  const v = S.v;
  const rv = S.rv;
  const groups = qGroupsNow();
  for (const g of groups) if (g.id !== "dm" && g.id !== "ch") v[g.id] = v[g.id].filter((id) => S.qg.avail[g.id].has(id));
  if (!groups.some((g) => g.id === "tb")) v.tb = []; // an index without times trained before
  if (!groups.some((g) => g.id === "fp")) v.fp = []; // or without the earlier answers of every model
  if (!v.is.includes("file")) v.also = false;
  if (v.easy && !rv.easy.n) v.easy = false;
  if (!v.q && v.row !== null) {
    const holder = [...rv.items, ...rv.others].find((x) => (x.inTest ? fileRows(x.q).map((r) => r && r.row) : rowNumbers(x)).includes(v.row));
    if (holder) v.q = holder.id;
  }
  const x = v.q ? S.byId.get(v.q) : null;
  if (!x) {
    v.q = null;
    S.rowIdx = 0;
    return;
  }
  const shown = () => listOf().some((y) => y.id === x.id);
  if (!x.inTest) {
    if (!v.is.includes("file")) v.is = [...v.is, "file"];
    v.also = true;
  } else if (x.easy && !v.easy && !shown()) Object.assign(v, rowFilters("easy"));
  if (!shown()) Object.assign(v, { dm: [], ch: [] });
  if (!shown()) v.find = "";
  if (!shown()) Object.assign(v, rowFilters(x.inTest ? (x.easy ? "easy" : "") : "file"), x.inTest ? {} : { also: true });
  const nums = rowNumbers(x);
  S.rowIdx = v.row !== null && nums.includes(v.row) ? nums.indexOf(v.row) : 0;
}

/* ---------------------------------------------------------------- where the gain came from */

function classHead(id, narrow = false) {
  const c = CLASS[id];
  return [dots(h2hDots(id), longLabel(id)), el("span", { class: "rv-cl-name" }, narrow ? longLabel(id) : c.label)];
}

/** a class with its pair's word where the pair's heading is not in view (a phone, a tooltip): "Unsure, challenger passed",
 *  "Same, both failed"; Won and Lost as they are */
const longLabel = (id) => (CLASS[id].pair === "differ" ? CLASS[id].label : `${H2H_PAIR[CLASS[id].pair]}, ${CLASS[id].label.toLowerCase()}`);

function countBtn(act, g, c, content, cls = "") {
  const b = el("button", { type: "button", class: `rv-btn ${cls}`.trim(), "data-act": act, "aria-pressed": "false" }, ...[content].flat());
  if (g !== null) b.dataset.g = g;
  if (c !== null) b.dataset.c = c;
  return b;
}

const UNIT_KEY = "aw-gain-unit"; // "count" | "percent": the table's unit, shared with the Progress page
const MOVING = ["gained", "lost", "split_pass", "split_fail"]; // the classes whose questions move the gain

function readUnit() {
  try {
    return localStorage.getItem(UNIT_KEY) === "percent" ? "percent" : "count";
  } catch {
    return "count"; // storage can be blocked (a private window): counts
  }
}

function writeUnit(unit) {
  try {
    localStorage.setItem(UNIT_KEY, unit);
  } catch {
    /* the switch still works for this visit */
  }
}

/** what a model no better than the defending one would show, by class (index.identical, in the units of summary.points),
 *  or null when the round does not carry it */
function yardstickOf(index) {
  const y = index && index.identical;
  if (!y || typeof y !== "object") return null;
  const out = Object.fromEntries(CLASS_IDS.map((c) => [c, isNum(y[c]) ? y[c] : MOVING.includes(c) ? null : 0]));
  return MOVING.every((c) => out[c] !== null) ? out : null;
}

/** a count of the table, or its share of `of` */
const cellText = (n, of, unit) => (unit === "percent" ? fmtPct(share(n, of), 1) : fmtInt(n));

function cellBtn(g, c, n, of, unit) {
  return countBtn("cell", g, c, cellText(n, of, unit), `rv-cell${n === 0 ? " zero" : ""}`);
}

function groupRow(rv, gr, unit) {
  const k = rv.counts[gr.id];
  return el(
    "div",
    { class: "rv-gr", role: "row" },
    countBtn("row", gr.id, null, gr.label, "rv-rowname"),
    ...CLASS_IDS.map((c) => cellBtn(gr.id, c, k[c], k.n, unit)),
    countBtn("row", gr.id, null, fmtInt(k.n), "rv-cell rv-total")
  );
}

function share(n, total) {
  return total > 0 ? n / total : 0;
}

function gainBar(counts, n) {
  const bar = el("div", { class: "rv-bar", role: "img", "aria-label": `Questions by class: ${H2H.map((c) => `${c.label} ${fmtInt(counts[c.id] || 0)}`).join(", ")}` });
  for (const c of H2H) {
    const k = counts[c.id] || 0;
    if (k > 0) bar.append(el("i", { class: `rv-bar-${c.term > 0 ? "up" : c.term < 0 ? "down" : "same"}`, style: { flexGrow: String(k), flexBasis: "0" }, title: `${c.label}: ${fmtInt(k)} (${fmtPct(share(k, n), 1)})` }));
  }
  return bar;
}

const POINTS_NOTE = "Points use the validator’s question weights, so they add up to the published gain.";
const PERCENT_NOTE = "Percent of each row’s questions.";

function noteText(yard, unit) {
  return [POINTS_NOTE, unit === "percent" ? PERCENT_NOTE : ""].filter(Boolean).join(" ");
}

/** the words of the block, each defined once (Progress's own definitions, word for word where they say the same) */
function gainAbout(rv, yard) {
  const how = [
    "Gains are in points: the challenger’s pass rate minus the defending model’s, as the validator weighs its questions, compared with chance, which is what a model no better than the defending one would score.",
    "Sure: the defending model got both of its tries at a question right, or both wrong. Unsure: it got 1 of 2. Won: the challenger passed where the defending model failed both tries; lost: the other way round; same: the challenger did as the defending model did on a question it was sure of.",
    "The validator scores the challenger against both tries of the defending model: +1 for a question the defending model failed twice and the challenger passed (won), −1 the other way round (lost), and ±½ where the defending model got 1 of 2 (unsure).",
    yard ? "Sorting questions by the defending model’s own tries builds in a pull: a question it got right twice can only be lost, one it got wrong twice can only be won, so chance alone shows a minus on sure questions and as large a plus on unsure ones. The row “by chance” gives it under each kind of question; “beyond chance” is the challenger’s points minus chance, on sure and on unsure questions; they add up to its total gain." : "",
    rv.file ? `Own training questions: the questions of the round’s test that the crowned file trained on. Later removed as broken: on today’s removed-as-broken list.` : "Later removed as broken: on today’s removed-as-broken list.",
    "The counts are questions; in percent, each count is a share of its row’s questions.",
  ].filter(Boolean);
  return el("details", { class: "ui-how rv-about" }, el("summary", {}, "About these rows"), el("div", { class: "ui-how-t" }, ...how.map((t) => el("p", {}, t))));
}

/** the yardstick per class, and the excess over it of the two pairs that move the gain (readings.gainExcess: clear = gained
 *  + lost, split = split_pass + split_fail), each rounded so that its parts add up to its own total; in points */
function yardstickPoints(s, y, index) {
  const idTotal = CLASS_IDS.reduce((a, c) => a + y[c], 0);
  let ex = null;
  if (typeof readings.gainExcess === "function") {
    try {
      ex = readings.gainExcess(s.points, index.identical);
    } catch {
      ex = null;
    }
  }
  const pt = (c) => (isNum(s.points[c]) ? s.points[c] : 0);
  if (!ex || !isNum(ex.clear) || !isNum(ex.split)) ex = { clear: pt("gained") + pt("lost") - y.gained - y.lost, split: pt("split_pass") + pt("split_fail") - y.split_pass - y.split_fail };
  const aboveTotal = ex.clear + ex.split;
  const two = pointsShown({ gained: ex.clear, split_pass: ex.split }, aboveTotal);
  return { ident: { ...pointsShown(y, idTotal), total: idTotal * 100 }, above: { clear: two.gained, split: two.split_pass, total: aboveTotal * 100 } };
}

/** "by chance": what a model no better than the defending one would score under each class that moves the gain (quiet) */
function identRow(values) {
  return el(
    "div",
    { class: "rv-ct-y is-ident", role: "row" },
    el("div", { class: "rv-ylabel" }, "by chance, points"),
    ...CLASS_IDS.map((c) => el("div", { class: "rv-yval" }, MOVING.includes(c) ? signed(values[c], 1) : "")),
    el("div", { class: "rv-yval rv-ysum" }, `= ${signed(values.total, 1)}`)
  );
}

/** "beyond chance": the points of each pair over chance, under the pair it belongs to (sure, unsure) */
function aboveRow(values) {
  return el(
    "div",
    { class: "rv-ct-y is-above", role: "row" },
    el("div", { class: "rv-ylabel" }, "beyond chance, points"),
    el("div", { class: "rv-yval rv-ypair" }, signed(values.clear, 1)),
    el("div", { class: "rv-yval rv-ypair" }, signed(values.split, 1)),
    el("div", { class: "rv-yval rv-ypair" }, ""),
    el("div", { class: "rv-yval rv-ysum" }, `= ${signed(values.total, 1)}`)
  );
}

/** the row of the count's column heads (the six classes with their marks, and Questions): sticky while the table scrolls,
 *  and repeated at the top of an opened fold so its numbers keep their heads */
function classHeads(unit = readUnit()) {
  return el("div", { class: "rv-ct-heads", role: "row" }, el("div", { class: "rv-ct-unit" }, unit === "percent" ? "share of the row’s questions" : "questions"), ...CLASS_IDS.map((c) => countBtn("col", null, c, classHead(c), "rv-colhead")), el("div", { class: "rv-colhead rv-qhead-total" }, "Questions"));
}

function countTable(rv, unit, yard) {
  const s = rv.summary;
  const shown = pointsShown(s.points, s.gain);
  const head1 = el(
    "div",
    { class: "rv-ct-pairs", role: "row" },
    el("div", { class: "rv-ct-corner" }),
    ...PAIRS.map((p) => el("div", { class: "rv-pair" }, H2H_PAIR[p])),
    el("div", {})
  );
  const head2 = classHeads();
  const all = el(
    "div",
    { class: "rv-ct-all", role: "row" },
    countBtn("row", "", null, [el("span", { class: "rv-all-name" }, "All scored questions"), el("span", { class: "rv-all-sub" }, "points of gain")], "rv-rowname rv-allname"),
    ...CLASS_IDS.map((c) => countBtn("cell", "", c, [el("span", { class: "rv-big" }, cellText(s.counts[c], s.n, unit)), el("span", { class: `rv-points${shown[c] === 0 ? " zero" : ""}` }, signed(shown[c], 1))], "rv-cell rv-allcell")),
    countBtn("row", "", null, [el("span", { class: "rv-big total" }, fmtInt(s.n)), el("span", { class: "rv-points sum" }, `= ${pts(s.gain)}`)], "rv-cell rv-allcell rv-total")
  );
  const yp = yard ? yardstickPoints(s, yard, S.data.index) : null;
  const yrows = yp ? [identRow(yp.ident), aboveRow(yp.above)] : [];
  const bar = el("div", { class: "rv-ct-bar" }, el("div", {}), gainBar(s.counts, s.n), el("div", {}));
  const noteRow = el("div", { class: "rv-ct-note" }, el("div", {}), el("p", { class: "rv-note" }, noteText(yard, unit)));
  const rows = rv.groups.filter((g) => !g.fold).map((g) => groupRow(rv, g, unit));
  const folds = ["source", "topic"]
    .map((f) => {
      const gs = rv.groups.filter((g) => g.fold === f);
      if (!gs.length) return null;
      const key = `count:${f}`;
      return foldOut({ name: f === "source" ? "By source" : "By topic", reading: plural(gs.length, f === "source" ? "source" : "topic"), open: S.subFolds.has(key), onToggle: (o) => (o ? S.subFolds.add(key) : S.subFolds.delete(key)), body: el("div", { class: "rv-ct rv-ct-sub" }, classHeads(), ...gs.map((g) => groupRow(rv, g, unit))), cls: "rv-sub" });
    })
    .filter(Boolean);
  return el("div", { class: "rv-count-wrap" }, el("div", { class: "rv-ct", role: "table", "aria-label": "Questions by result, in every group" }, head1, head2, all, ...yrows, bar, noteRow, ...rows), ...folds);
}

/** the count at phone width: one line per class, the total, the bar; the groups fold under "By group" */
function countList(rv, unit, yard) {
  const s = rv.summary;
  const shown = pointsShown(s.points, s.gain);
  const yp = yard ? yardstickPoints(s, yard, S.data.index) : null;
  const ycell = (c) => (yp ? [el("span", { class: "rv-cl-y" }, MOVING.includes(c) ? signed(yp.ident[c], 1) : "")] : []);
  const lines = CLASS_IDS.map((c) =>
    countBtn("col", null, c, [...classHead(c, true), el("span", { class: "rv-cl-n" }, cellText(s.counts[c], s.n, unit)), el("span", { class: `rv-cl-p${shown[c] === 0 ? " zero" : ""}` }, signed(shown[c], 1)), ...ycell(c)], `rv-cl-line${yp ? " has-y" : ""}`)
  );
  const all = countBtn("row", "", null, [el("span", { class: "rv-cl-name" }, "All scored questions"), el("span", { class: "rv-cl-n" }, fmtInt(s.n)), el("span", { class: "rv-cl-p" }, `= ${pts(s.gain)}`), ...(yp ? [el("span", { class: "rv-cl-y" }, `= ${signed(yp.ident.total, 1)}`)] : [])], `rv-cl-line rv-cl-all${yp ? " has-y" : ""}`);
  const groups = rv.groups.map((g) => countBtn("row", g.id, null, [el("span", { class: "rv-cl-name" }, g.label), el("span", { class: "rv-cl-n" }, fmtInt(rv.counts[g.id].n))], "rv-cl-line rv-cl-group"));
  const split = groups.length ? foldOut({ name: "By group", reading: plural(groups.length, "group"), open: S.subFolds.has("count:split"), onToggle: (o) => (o ? S.subFolds.add("count:split") : S.subFolds.delete("count:split")), body: el("div", { class: "rv-cl-groups" }, ...groups), cls: "rv-sub rv-split" }) : null;
  const head = el("div", { class: `rv-cl-head${yp ? " has-y" : ""}` }, el("span", {}, "Class"), el("span", {}, unit === "percent" ? "Share" : "Questions"), el("span", {}, "Points"), yp ? el("span", {}, "By chance") : null);
  return el("div", { class: "rv-cl" }, head, ...lines, all, gainBar(s.counts, s.n), el("p", { class: "rv-note" }, noteText(yard, unit)), split);
}

function easyLine(rv) {
  const e = rv.easy;
  if (!e.n) return null;
  const who = rv.winner ? "the winner" : `entry uid ${rv.uid}`;
  const def = e.defender.length ? `, the defending model ${list(e.defender.map(fmtInt))}` : "";
  return el("p", { class: "rv-easy" }, countBtn("row", "easy", null, plural(e.n, "easy-check question"), "rv-link"), ` ${e.n === 1 ? "is" : "are"} not counted: ${who} passed ${fmtInt(e.challenger)}${def}.`);
}

/* ---- the gain block's two charts (gainbars.js): the gain beyond chance as three rows, and the round's questions by class as
   one 100% bar, each with its reading line above it, words first; the count table under them is their table view ---- */

/** the gain the crown bar asked for of this challenger: the round's bar (signal) times its standard error, as a fraction */
function barGainOf(core, round, uid) {
  const news = roundNews(core, round);
  const e = arr(core && core.entries).find((x) => x && x.round === round && x.uid === uid);
  const se = e && e.est && isNum(e.est.se) ? e.est.se : null;
  return news && isNum(news.bar) && se !== null ? news.bar * se : null;
}

/** the challenger's name in the middle of a sentence: "winner uid 702", "entry uid 411" */
const nameMid = (rv) => {
  const t = chName(rv);
  return t ? `${t[0].toLowerCase()}${t.slice(1)}` : "";
};

function gainCharts(rv, yard, index) {
  const s = rv.summary;
  const core = S.viewSec && S.viewSec.core;
  const parts = [];
  let ex = null;
  if (yard && typeof readings.gainExcess === "function") {
    try {
      ex = readings.gainExcess(s.points, index.identical);
    } catch {
      ex = null;
    }
  }
  S.dom.gb = null;
  if (ex && isNum(ex.clear) && isNum(ex.split)) {
    const bar = core ? barGainOf(core, S.round, rv.uid) : null;
    const v = { sure: ex.clear, unsure: ex.split, total: ex.clear + ex.split, bar, who: chName(rv) };
    const host = el("div", { class: "rv-gb-plot" });
    S.dom.gb = { host, v };
    parts.push(
      el(
        "div",
        { class: "rv-gb" },
        el("div", { class: "rv-gb-name" }, "Gain beyond chance"),
        el("p", { class: "rv-gb-read" }, `Round ${S.round}, ${nameMid(rv)}: sure ${pts(v.sure)} · unsure ${pts(v.unsure)} · total ${pts(v.total)}${isNum(bar) ? ` · crown bar ${pts(bar)}` : ""} points`),
        host
      )
    );
  }
  const k = s.counts;
  const same = (k.both_pass || 0) + (k.both_fail || 0);
  const cb = { won: k.gained || 0, lost: k.lost || 0, unsure: k.split || 0, same, unit: readUnit() === "percent" ? "percent" : "count" };
  const host2 = el("div", { class: "rv-gb-plot" });
  S.dom.cb = { host: host2, v: cb };
  parts.push(
    el(
      "div",
      { class: "rv-gb" },
      el("div", { class: "rv-gb-name" }, "Question by question"),
      el("p", { class: "rv-gb-read" }, `Round ${S.round}: won ${fmtInt(cb.won)} · lost ${fmtInt(cb.lost)} · unsure ${fmtInt(cb.unsure)} · same ${fmtInt(cb.same)} of ${fmtInt(s.n)} questions`),
      host2
    )
  );
  return parts;
}

/** draw the two charts once their hosts are on the page (they take their width from them) */
function drawGainCharts() {
  const D = S.dom;
  if (!D) return;
  if (D.gb && D.gb.host.isConnected) gainBars(D.gb.host, D.gb.v);
  if (D.cb && D.cb.host.isConnected) classBar(D.cb.host, D.cb.v);
}

/* ---- first-time passes: the questions no model had solved in many earlier attempts, and who solved them now ---- */

const FIRST_KEY = "aw-first-min"; // "16" | "4" | "any", shared with the Progress page
const FIRST_SIDE = { 16: "min16", 4: "min4", any: "any" }; // their sides in gain_rounds.json's rounds[].first
let firstMemo = null; // the choice of this visit when storage is blocked
const luckState = rowsState("fpluck"); // the loader of data/gain_rounds.json that Progress uses

function readFirstMin() {
  let v = null;
  try {
    v = localStorage.getItem(FIRST_KEY);
  } catch {
    /* storage blocked (a private window) */
  }
  if (v === "min4") return "4"; // the two-way switch of before: "at least 4"
  if (v === "16" || v === "4" || v === "any") return v;
  return firstMemo || "16";
}

function setFirstMin(v) {
  firstMemo = v;
  try {
    localStorage.setItem(FIRST_KEY, v);
  } catch {
    /* storage blocked: this visit only */
  }
  if (!S.dom || !S.dom.gain || !S.rv) return;
  const fresh = gainPart(S.rv);
  S.dom.gain.replaceWith(fresh);
  S.dom.gain = fresh;
  drawTrained();
  setFilter({});
}

const about = (v) => `about ${fmtNum(v, v < 10 ? 1 : 0)}`;

/** what luck alone gives the default challenger and the defending model, from gain_rounds.json (Progress's file): filled
 *  in when the file has come; nothing for another challenger unless the index gives each question's chance */
function luckOf(rv, firstMin, f, chSpan, dmSpan) {
  if (isNum(f.luck)) chSpan.replaceChildren(`, against ${about(f.luck)} by luck alone`);
  const ctx = S.viewSec && S.viewSec.ctx;
  const core = S.viewSec && S.viewSec.core;
  if (!ctx || !core || rv.uid !== (S.data && S.data.index ? S.data.index.default_uid : null)) return;
  const round = S.round;
  drawWithFile(dmSpan, core, ctx, luckState, (mount, c, x, file) => {
    const r = arr(file && file.rounds).find((y) => y && y.round === round);
    const side = r && r.first && typeof r.first === "object" ? r.first[FIRST_SIDE[firstMin]] : null;
    if (!side || side.never !== f.never) return; // the file's set is not the page's: say nothing rather than mix them
    if (isNum(side.expected_challenger) && !isNum(f.luck)) chSpan.replaceChildren(`, against ${about(side.expected_challenger)} by luck alone`);
    if (isNum(side.expected_defender)) mount.replaceChildren(`, against ${about(side.expected_defender)}`);
  });
}

/** "First-time passes (0 of 16 or more earlier attempts): challenger 1 of 3 never-solved questions in this test, against
 *  about 0.3 by luck alone · defending model 0 of 3 (both answers: 0 of 6)", each count and the 3 a button that filters
 *  the questions; the rule's switch beside it; what it counts, under it. Shown for whichever challenger is compared. */
function firstPassLine(rv) {
  const firstMin = readFirstMin();
  const f = firstOf(rv, firstMin);
  if (!f) return null;
  const least = FIRST_MIN[firstMin] || 16;
  const b = (key, n, title) => el("button", { type: "button", class: "rv-btn rv-link rv-fp-n", "data-act": "fp", "data-fp": key, "aria-pressed": "false", title }, fmtInt(n));
  const sw = seg([{ value: "16", label: "16 or more attempts" }, { value: "4", label: "4 or more" }, { value: "any", label: "any" }], firstMin, setFirstMin, { label: "How many earlier attempts, none passed, make a question never solved" });
  const chLuck = el("span", { class: "rv-fp-luck" });
  const dmLuck = el("span", { class: "rv-fp-luck" });
  const text = f.never
    ? [
        `First-time passes (0 of ${least} or more earlier attempts): challenger `,
        b("ch", f.ch, `Never-solved questions ${chName(rv)} passed in this round: show them`),
        " of ",
        b("never", f.never, `Questions of this test no model had passed in ${least} or more earlier attempts: show them`),
        ` never-solved ${f.never === 1 ? "question" : "questions"} in this test`,
        chLuck,
        " · defending model ",
        b("dm", f.dm, "Never-solved questions the defending model passed with either answer: show them"),
        ` of ${fmtInt(f.never)} (both answers: ${fmtInt(f.dmPassed)} of ${fmtInt(f.dmTried)})`,
        dmLuck,
      ]
    : [least > 1 ? `No question in this test had failed ${least} or more times with no pass.` : "No question in this test had only failed before."];
  if (f.never) luckOf(rv, firstMin, f, chLuck, dmLuck);
  const how = el(
    "details",
    { class: "ui-how rv-fp-how" },
    el("summary", {}, "How it is measured"),
    el(
      "div",
      { class: "ui-how-t" },
      el("p", {}, "A first-time pass is a question of this round’s scored test that had at least 16 earlier recorded attempts by any model, in the earlier rounds of these data, and no pass among them, and that is passed in this round: by the challenger, or by the defending model with either of its two answers. Sixteen, because fewer attempts leave too much room for luck: a question failed 4 times out of 4 can still have a real chance of 10 to 20%; the switch loosens the rule to 4 attempts or to any."),
      el("p", {}, "An attempt is a recorded answer by any model (the defending model’s two, the retest model’s, every entry’s): an answer cut off by its length is a failed attempt, an error or a missing answer is none, and entries that could have learnt the keys are left out. What luck alone would give comes from the questions’ earlier records (Progress, First-time passes), for the round’s own challenger.")
    )
  );
  return el("div", { class: "rv-fp" }, el("div", { class: "rv-fp-line" }, el("p", { class: "rv-fp-t" }, ...text), el("div", { class: "rv-fp-sw" }, sw)), how);
}

function unitSwitch(unit) {
  return el("div", { class: "rv-unit" }, seg([{ value: "count", label: "Counts" }, { value: "percent", label: "Percent" }], unit, setUnit, { label: "Show the table in counts or in percent" }));
}

function setUnit(unit) {
  writeUnit(unit);
  if (!S.dom || !S.dom.gain || !S.rv) return;
  const fresh = gainPart(S.rv);
  S.dom.gain.replaceWith(fresh);
  S.dom.gain = fresh;
  drawTrained();
  paintSelection();
}

function gainPart(rv) {
  const unit = readUnit();
  const index = S.data ? S.data.index : null;
  const yard = yardstickOf(index);
  const part = el(
    "div",
    { class: "rv-gain" },
    kicker("Where the gain came from"),
    ...gainCharts(rv, yard, index),
    el("div", { class: "rv-ct-tools" }, unitSwitch(unit)),
    S.narrow ? countList(rv, unit, yard) : countTable(rv, unit, yard),
    easyLine(rv),
    gainAbout(rv, yard),
    firstPassLine(rv),
    // under the whole count, its folds and the easy-check line: nothing sits beside or between the table and its folds
    trainedFigs(rv)
  );
  part.addEventListener("click", onCountClick);
  return part;
}

/* ---------------------------------------------------------------- by times trained before */

/* Two figures over each question's count of times trained before, by the crowned files merged into the defending model
   (rvdata.js trainedOf), side by side at desktop width and stacked on a phone:
   1. "Does training stick?": the defending model on the questions trained on once, twice (three times or more with enough
      of them), before their first training and now, over exactly the questions that have both (the index's `paired`), as
      dumbbells; its rate now on the questions never trained on is a faint line, for scale only.
   2. "Challenger on trained vs untrained": the defending model's and the challenger's pass rates on each count, the same
      questions for both, as two lines; the winner's own file apart at the right. Its reading is the challenger's gain on the
      questions never trained on against those trained on, with a verdict from the standard errors.
   What happened in a round is drawn as plain values: no ranges on the page; the standard errors decide the verdicts and are
   columns of each figure's table (in "How it is measured"). A count with fewer than TB_MIN questions is faint. The buttons
   under each figure are the filter "Trained on before" (tb= in the address), the own file "in the winner's training file"
   (is=file). */

const TB_MIN = 20; // a count with fewer questions is drawn faint
const TB_TICK = ["0", "1", "2", "3+"];
const TB_WORD = ["never", "once", "twice", "three times or more"];
const TB_NAME = ["Never", "Once", "Twice", "3 or more"];
const Z95 = 1.96;

/** " since round 132": only the crowned files since the window's first round are kept */
function sinceText() {
  const c = S.viewSec && S.viewSec.core;
  const w = c && c.meta ? c.meta.window_start : null;
  return isNum(w) ? ` since round ${w}` : "";
}

/** the rates by times trained before, when the index has them for this challenger and some question was trained on */
function tbModel(rv) {
  const m = rv && rv.trained;
  return m && m.has && m.buckets && m.buckets.some((b) => b.times > 0 && b.n > 0) ? m : null;
}

const tbOk = (b) => Boolean(b && b.n >= TB_MIN && b.def);
const ptsRange = (g, se) => `${signed((g - Z95 * se) * 100, 1)} to ${signed((g + Z95 * se) * 100, 1)}`;
const pctRange = (r) => (r ? `${fmtNum(r.lo * 100, 1)} to ${fmtNum(r.hi * 100, 1)}` : "");
const seText = (se) => (isNum(se) ? fmtNum(se * 100, 1) : "");
/** the compared challenger's role for its name: the winner or another entry */
const roleOfView = (rv) => (rv.winner ? "winner" : "entry");
const chName = (rv) => roleTag(roleOfView(rv), rv.uid);

/** two gains (or changes) differ when they are more than two standard errors apart, the standard error of the difference
 *  being the root of the summed squares of theirs: "no real difference" | "more" | "less" | null without the errors */
function verdict(a, aSe, b, bSe) {
  if (![a, aSe, b, bSe].every(isNum)) return null;
  const d = a - b;
  return Math.abs(d) <= 2 * Math.hypot(aSe, bSe) ? "same" : d > 0 ? "more" : "less";
}

/* ---- figure 1: does training stick? ---- */

/** once, twice (and three times or more with TB_MIN or more paired questions) that have questions with a record before */
function stickModel(rv) {
  const m = tbModel(rv);
  if (!m) return null;
  const bs = m.buckets.filter((b) => b.times > 0 && b.paired && b.paired.n > 0 && (b.times < 3 || b.paired.n >= TB_MIN));
  return bs.length ? { buckets: bs, never: m.buckets[0] } : null;
}

const change = (b) => (isNum(b.lift) ? b.lift : b.paired.now - b.paired.before);

/** "Trained once: 59.9% → 60.1% (+0.3) · twice: 53.7% → 61.1% (+7.4) · never trained: 61.4%", over once and twice with
 *  enough questions with a record, and the never-trained questions with a record, now */
function stickReading(sm) {
  const ok = sm.buckets.filter((b) => b.times < 3 && b.paired.n >= TB_MIN);
  const parts = ok.map((b) => `trained ${TB_WORD[b.times]} ${pct1(b.paired.before)} → ${pct1(b.paired.now)} (${pts(change(b))} points)`);
  if (parts.length && sm.never && sm.never.paired) parts.push(`never trained ${pct1(sm.never.paired.now)}`);
  return parts.length ? `Round ${S.round}, pass rates: ${parts.join(" · ")}` : null;
}

/** the never-trained questions with a record before, now: figure 1's line for scale */
const neverNow = (sm) => (sm.never && sm.never.paired ? sm.never.paired.now : null);

function stickTable(sm) {
  const rows = [
    ...(sm.never && sm.never.paired ? [{ name: "Never", n: sm.never.n, paired: sm.never.paired.n, before: sm.never.paired.before, now: sm.never.paired.now, lift: change(sm.never), se: sm.never.liftSe }] : []),
    ...sm.buckets.map((b) => ({ name: TB_NAME[b.times], n: b.n, paired: b.paired.n, before: b.paired.before, now: b.paired.now, lift: change(b), se: b.liftSe })),
  ];
  const t = table({
    caption: "Does training stick? The numbers",
    columns: [
      { key: "name", label: "Trained before", sortable: false },
      { key: "n", label: "Questions", num: true, sortable: false, format: (v) => fmtInt(v) },
      { key: "paired", label: "With a record before", num: true, sortable: false, format: (v) => (isNum(v) ? fmtInt(v) : "") },
      { key: "before", label: "Before", num: true, sortable: false, format: (v) => (isNum(v) ? pct1(v) : "") },
      { key: "now", label: "Now", num: true, sortable: false, format: (v) => (isNum(v) ? pct1(v) : "") },
      { key: "lift", label: "Change, points", num: true, sortable: false, format: (v) => (isNum(v) ? pts(v) : "") },
      { key: "se", label: "Standard error", num: true, sortable: false, format: (v) => seText(v) },
      { key: "range", label: "95% range", sortable: false, get: (r) => r.lift, format: (v, r) => (isNum(r.lift) && isNum(r.se) ? ptsRange(r.lift, r.se) : "") },
    ],
    rows,
  });
  t.classList.add("rv-tbt");
  return t;
}

function stickHow(sm) {
  const since = sinceText();
  return [
    el("p", {}, `For the questions that crowned files merged into the defending model before this round trained on once or twice (three times or more when ${TB_MIN} or more of them have a record): its pass rate on them before their first training and now, over exactly the questions that have both. A question with no record before its first training is left out. Comparing each count with its own record sets aside that miners choose which questions to train on.`),
    el("p", {}, `The faint line is the defending model now on the questions never trained on that have a record, for scale only: they are other questions. Only the files of crowns${since} are kept, so ${"“"}never${"”"} means that no crowned file${since} trained on it.`),
    el("p", {}, WITH_RECORD),
    el("p", {}, `A pass rate is the questions${AP} mean share of passed answers (an error or a missing answer left out). The change is now minus before, in points; its standard error and 95% range are in the table. A count with fewer than ${TB_MIN} questions with a record is drawn faint.`),
    stickTable(sm),
  ];
}

/** what "with a record" means, said once in each figure's explanation */
const WITH_RECORD = "A question with a record is one the defending model had answered in an earlier round, before any training on it. The questions it meets for the first time in this round have none: they pass far more often, so they would make the never-trained questions look better than the trained ones, and both charts leave them out.";

/** "246 questions the model had not met before are left out of both charts." under the figures, when there are any */
function firstMetLine(m) {
  const n = m.buckets[0] && isNum(m.buckets[0].firstMet) ? m.buckets[0].firstMet : 0;
  return n > 0 && m.buckets.some((b) => b.paired) ? el("p", { class: "rv-tb-first" }, `${plural(n, "question")} the model had not met before ${n === 1 ? "is" : "are"} left out of both charts.`) : null;
}

/* ---- figure 2: challenger on trained vs untrained ---- */

/** figure 2's two values of a count: on the questions with a record when the index has them (the challenger only when its
 *  own rate over those questions is there: never one rate over other questions), else on all of the count's questions */
function vsValues(b, paired) {
  if (paired) return { def: b.paired ? b.paired.now : null, ch: b.paired && isNum(b.paired.challenger) ? b.paired.challenger : null, n: b.paired ? b.paired.n : 0 };
  return { def: b.def ? b.def.value : null, ch: b.ch ? b.ch.value : null, n: b.n };
}

/** "Winner uid 702: +1.4 untrained · +3.0 trained; no real difference": the gain on the questions never trained on against
 *  those trained on at least once (its own file left out; the index's trained_any), else against those trained on once */
function vsReading(rv, m) {
  const never = m.buckets[0];
  if (!never || !never.n || !isNum(never.gain)) return null;
  const other = m.any && isNum(m.any.gain) ? { b: m.any, word: "trained" } : m.buckets[1].n && isNum(m.buckets[1].gain) ? { b: m.buckets[1], word: "trained once" } : null;
  const head = `Round ${S.round}, ${chName(rv)}: ${pts(never.gain)} points untrained`;
  if (!other) return head;
  const v = verdict(other.b.gain, other.b.se, never.gain, never.se);
  const words = { same: "; no real difference", more: "; more on trained questions", less: "; less on trained questions" };
  return `${head} · ${pts(other.b.gain)} points ${other.word}${v ? words[v] : ""}`;
}

function vsTable(rv, m) {
  const name = chName(rv);
  const paired = m.buckets.some((b) => b.paired);
  const rows = [...m.buckets.filter((b) => b.n > 0).map((b) => ({ ...b, name: TB_NAME[b.times] })), ...(m.any && m.any.n ? [{ ...m.any, name: "Trained, any count" }] : []), ...(m.file ? [{ ...m.file, name: "In its own file" }] : [])].map((b) => ({ ...b, v: vsValues(b, paired) }));
  const t = table({
    caption: "Challenger on trained vs untrained: the numbers",
    columns: [
      { key: "name", label: "Trained before", sortable: false },
      { key: "n", label: "Questions", num: true, sortable: false, format: (v) => fmtInt(v) },
      ...(paired ? [{ key: "pn", label: "With a record", num: true, sortable: false, get: (r) => r.v.n, format: (v) => (isNum(v) ? fmtInt(v) : "") }] : []),
      { key: "dv", label: "Defending model", num: true, sortable: false, get: (r) => r.v.def, format: (v) => (isNum(v) ? pct1(v) : "") },
      { key: "cv", label: name, num: true, sortable: false, get: (r) => r.v.ch, format: (v) => (isNum(v) ? pct1(v) : "") },
      { key: "gain", label: "Gain, points (all its questions)", num: true, sortable: false, format: (v) => (isNum(v) ? pts(v) : "") },
      { key: "se", label: "Standard error", num: true, sortable: false, format: (v) => seText(v) },
      { key: "gr", label: "95% range", sortable: false, get: (r) => r.gain, format: (v, r) => (isNum(r.gain) && isNum(r.se) ? ptsRange(r.gain, r.se) : "") },
    ],
    rows,
  });
  t.classList.add("rv-tbt");
  return t;
}

function vsHow(rv, m) {
  const name = chName(rv);
  const since = sinceText();
  return [
    el("p", {}, `For each count of times a question was trained on before this round, by crowned files merged into the defending model: the defending model${AP}s and ${name}${AP}s pass rates on the same questions, those with a record. The questions never trained on are the clean test of general learning; trained questions can differ from them before any training.`),
    el("p", {}, WITH_RECORD),
    m.file ? el("p", {}, `The winner${AP}s own file is shown apart, at the right: that is its own fresh training, so its questions are in no count.`) : null,
    el("p", {}, `The reading gives ${name}${AP}s gain, the validator${AP}s, in points, on the questions never trained on and on those trained on at least once (its own file left out). The two differ when they are more than two standard errors apart, the standard error of the difference being the root of the summed squares of theirs; the standard errors and 95% ranges are in the table.`),
    el("p", {}, `Only the files of crowns${since} are kept, so ${"“"}never${"”"} means that no crowned file${since} trained on it. A pass rate is the questions${AP} mean share of passed answers (an error or a missing answer left out). A count with fewer than ${TB_MIN} questions is drawn faint.`),
    vsTable(rv, m),
  ];
}

/** what both figures are about, under their names: this round's test questions, not training data */
const TB_SUBTITLE = () => el("span", { class: "rv-tb-sub" }, el("b", {}, "Test questions in this round"), ", grouped by how many times earlier winners had trained on them");

/** the two figures, each with an empty plot that drawTrained() fills once it is on the page (it needs its width) */
function trainedFigs(rv) {
  const m = tbModel(rv);
  if (!m) return null;
  const sm = stickModel(rv);
  const host = (key) => {
    const h = el("div", { class: "rv-tb-plot" });
    if (S.dom) S.dom[key] = h;
    return h;
  };
  if (S.dom) S.dom.stick = null;
  let f1 = null;
  if (sm) {
    const P = pal();
    const f = figure({ name: ["Does training stick?", TB_SUBTITLE()], reading: stickReading(sm), how: stickHow(sm), width: 560, legend: [{ kind: "dot-o", color: P.grey, label: "before the first training" }, { kind: "dot", color: P.ink, label: "now" }, ...(neverNow(sm) !== null ? [{ kind: "dash", color: P.ink3, label: "never trained, now" }] : [])] });
    f.el.classList.add("rv-tb", "rv-stick");
    f.plot.append(host("stick"));
    f1 = f.el;
  }
  const P = pal();
  const paired = m.buckets.some((b) => b.paired);
  const hasCh = [...m.buckets, ...(m.file ? [m.file] : [])].some((b) => isNum(vsValues(b, paired).ch)); // the key names only what is drawn
  const f = figure({ name: ["Challenger on trained vs untrained", TB_SUBTITLE()], reading: vsReading(rv, m), how: vsHow(rv, m), width: 560, legend: [{ kind: "dot", color: P.grey, label: "Defending model" }, ...(hasCh ? [{ kind: "dot", color: P.accent, label: chName(rv) }] : [])] });
  f.el.classList.add("rv-tb", "rv-vs");
  f.plot.append(host("vs"));
  return el("div", { class: "rv-tb2" }, f1 ? pair(f1, f.el) : f.el, firstMetLine(m));
}

/** a count of the figures, or their own-file point, is the one filter on */
function tickOn(key) {
  const v = S.v;
  if (key === "file") return v.is.includes("file") && !v.tb.length;
  return v.tb.length === 1 && v.tb[0] === key && !v.is.includes("file");
}

/* ---- drawing the two figures (they need their width, so they are drawn once on the page) ---- */

/** a pass-rate scale around the values: whole steps of 5 points, at least 20 points tall */
function rateScale(values) {
  const p = values.filter(isNum).map((v) => v * 100);
  if (!p.length) return { lo: 0, hi: 1, ticks: [0, 0.25, 0.5, 0.75, 1] };
  let lo = Math.max(0, Math.floor((Math.min(...p) - 2) / 5) * 5);
  let hi = Math.min(100, Math.ceil((Math.max(...p) + 2) / 5) * 5);
  if (hi - lo < 20) {
    const mid = (lo + hi) / 2;
    lo = Math.max(0, Math.floor((mid - 10) / 5) * 5);
    hi = Math.min(100, lo + 20);
    lo = Math.max(0, hi - 20);
  }
  // three or four ticks, the scale's ends on two of them
  const step = [5, 10, 20, 25, 50].find((st) => Math.ceil(hi / st) - Math.floor(lo / st) + 1 <= 4) || 50;
  lo = Math.max(0, Math.floor(lo / step) * step);
  hi = Math.min(100, Math.ceil(hi / step) * step);
  const ticks = [];
  for (let t = lo; t <= hi; t += step) ticks.push(t / 100);
  return { lo: lo / 100, hi: hi / 100, ticks };
}

/** the buttons under a figure, one per count (and the own file): the filter, each with "n = 380 questions" under it ("n =
 *  380" where the counts stand too close for the word, as on a phone), and a note under them that says what n counts.
 *  cols: [{ key, x, label, n, thin, tip, aria }]; room: the space between two counts, in pixels */
function tickRow(cols, W, L, note, room) {
  const ticks = el("div", { class: "rv-tb-ticks", style: { width: `${W}px` } });
  const btns = new Map();
  const long = (n) => `n = ${fmtInt(n)} ${n === 1 ? "question" : "questions"}`;
  // the full words only where every pair of neighbours has room for them (the own file can stand closer than a count's step)
  const xs = cols.map((c) => c.x).sort((a, b) => a - b);
  const gap = Math.min(room, ...xs.slice(1).map((x, i) => x - xs[i]));
  const fits = cols.every((c) => textWidth(long(c.n), "svgtxt") + 14 <= gap);
  for (const c of cols) {
    const b = el(
      "button",
      { type: "button", class: `rv-tb-tick${c.key === "file" ? " is-file" : ""}${c.thin ? " is-thin" : ""}`, "data-act": "tb", "data-tb": c.key, "aria-pressed": "false", "aria-label": c.aria, disabled: c.n ? null : true, style: { left: `${c.x}px` } },
      el("span", { class: "rv-tb-t" }, c.label),
      el("span", { class: "rv-tb-n" }, fits ? long(c.n) : `n = ${fmtInt(c.n)}`)
    );
    if (c.tip) {
      b.addEventListener("focus", () => {
        const r = b.getBoundingClientRect();
        tip.show(c.tip, r.right, r.top);
      });
      b.addEventListener("blur", () => tip.hide());
      b.addEventListener("pointerenter", (e) => tip.show(c.tip, e.clientX, e.clientY));
      b.addEventListener("pointerleave", () => tip.hide());
    }
    btns.set(c.key, b);
    ticks.append(b);
  }
  return { ticks: el("div", { class: "rv-tb-axis", style: { maxWidth: `${W}px` } }, ticks, el("p", { class: "rv-tb-cap", style: { marginLeft: `${L}px` } }, note)), btns };
}

/** keep the buttons inside the figure, then make each column of the plot answer hover and click like its button */
function settleTicks(plot, cols, btns, W, width) {
  for (const b of btns.values()) {
    const w = b.offsetWidth;
    const left = Number.parseFloat(b.style.left);
    if (left + w / 2 > W) b.style.left = `${W - w / 2}px`;
    if (left - w / 2 < 0) b.style.left = `${w / 2}px`;
  }
  const hit = plot.layer("hit");
  for (const c of cols) {
    if (!c.n) continue;
    const w = width(c);
    const r = svgEl("rect", { x: c.x - w / 2, y: plot.top, width: w, height: plot.bottom - plot.top, fill: "transparent", style: { cursor: "pointer" } });
    if (c.tip) {
      r.addEventListener("pointermove", (e) => tip.show(c.tip, e.clientX, e.clientY));
      r.addEventListener("pointerleave", () => tip.hide());
    }
    r.addEventListener("click", () => btns.get(c.key).click());
    hit.append(r);
  }
}

const ariaOf = (t) => `${t.title}: ${[t.sub, ...t.groups[0].rows.map((r) => `${r.label} ${r.text}`)].filter(Boolean).join("; ")}. Show these questions below.`;

/** figure 1: a dumbbell per count, from before the questions' first training (a ring) to now (a filled dot, with an
 *  arrowhead on the way), plain values beside the ends; the never-trained rate now as a faint line for scale */
function drawStick() {
  const host = S.dom && S.dom.stick;
  const sm = stickModel(S.rv);
  if (!host || !host.isConnected || !sm) return;
  host.replaceChildren();
  const P = pal();
  const W = Math.round(Math.max(260, Math.min(560, host.clientWidth || 560)));
  const narrow = W < 460;
  const L = 40;
  const ref = neverNow(sm);
  const sc = rateScale([...sm.buckets.flatMap((b) => [b.paired.before, b.paired.now]), ref]);
  const plot = new Plot(host, { width: W, height: narrow ? 200 : 230, margin: { t: 10, r: 0, b: 6, l: L }, x: { domain: [L, W] }, y: { domain: [sc.lo, sc.hi] }, label: `Does training stick? The defending model before the questions${AP} first training and now, round ${S.round}` });
  plot.axisY({ ticks: sc.ticks, format: (v) => `${Math.round(v * 100)}%` });
  const refY = isNum(ref) ? plot.rule(ref, { color: P.ink3, width: 1, dash: "3 3" }) : null;
  if (refY !== null && sm.never.paired) {
    // the line has no label: its numbers are in the reading and in the hover of a thin band along it
    const tipNever = { title: "Never trained on", sub: `${plural(sm.never.n, "question")}, ${fmtInt(sm.never.paired.n)} with a record before`, groups: [{ rows: [{ label: "In earlier rounds", text: pct1(sm.never.paired.before) }, { label: "Now", text: pct1(sm.never.paired.now) }, { label: "Change", text: `${pts(change(sm.never))} points${isNum(sm.never.liftSe) ? `, standard error ${seText(sm.never.liftSe)}` : ""}` }] }] };
    const band = svgEl("rect", { x: L, y: refY - 5, width: W - L, height: 10, fill: "transparent", style: { cursor: "help" } });
    band.addEventListener("pointermove", (e) => tip.show(tipNever, e.clientX, e.clientY));
    band.addEventListener("pointerleave", () => tip.hide());
    plot.layer("top").append(band);
  }
  const slots = [1, 2, 3].filter((t) => t < 3 || sm.buckets.some((b) => b.times === 3));
  const u = (W - L) / slots.length;
  const xOf = (t) => L + u * (slots.indexOf(t) + 0.5);
  const cols = [];
  for (const b of sm.buckets) {
    const x = xOf(b.times);
    const thin = b.paired.n < TB_MIN;
    const g = svgEl("g", { opacity: thin ? 0.4 : null });
    const y0 = plot.y(b.paired.before);
    const y1 = plot.y(b.paired.now);
    g.append(svgEl("line", { x1: x, x2: x, y1: y0, y2: y1, stroke: P.grey, "stroke-width": 2, "stroke-linecap": "round" }));
    g.append(svgEl("circle", { cx: x, cy: y0, r: 4.5, fill: P.surface, stroke: P.grey, "stroke-width": 2 }));
    g.append(svgEl("circle", { cx: x, cy: y1, r: 5.5, fill: P.ink, stroke: P.surface, "stroke-width": 2, "paint-order": "stroke" }));
    plot.layer("dots").append(g);
    const t = stickTip(b);
    cols.push({ key: String(b.times), x, label: TB_NAME[b.times], n: b.paired.n, thin, tip: t, aria: ariaOf(t) });
  }
  const { ticks, btns } = tickRow(cols, W, L, "number of test questions in each group with a record before their first training", u);
  host.append(ticks);
  settleTicks(plot, cols, btns, W, () => u);
}

function stickTip(b) {
  const thin = b.paired.n < TB_MIN;
  return {
    title: `Trained on ${TB_WORD[b.times]}`,
    sub: [`${plural(b.n, "question")}, ${fmtInt(b.paired.n)} with a record before`, thin ? `fewer than ${TB_MIN}: faint` : ""].filter(Boolean).join(" · "),
    groups: [{ rows: [{ label: "Before their first training", text: pct1(b.paired.before) }, { label: "Now", text: pct1(b.paired.now) }, { label: "Change", text: `${pts(change(b))} points${isNum(b.liftSe) ? `, standard error ${seText(b.liftSe)}` : ""}` }] }],
  };
}

/** figure 2: the defending model and the challenger on each count, as two lines of plain dots, names at the line ends; the
 *  own file apart at the right */
function drawVs() {
  const host = S.dom && S.dom.vs;
  const rv = S.rv;
  const m = tbModel(rv);
  if (!host || !host.isConnected || !m) return;
  host.replaceChildren();
  const P = pal();
  const W = Math.round(Math.max(260, Math.min(560, host.clientWidth || 560)));
  const narrow = W < 460;
  const name = chName(rv);
  const paired = m.buckets.some((b) => b.paired);
  const val = (b, k) => {
    const v = vsValues(b, paired)[k];
    return isNum(v) ? { value: v } : null;
  };
  const series = [
    { id: "def", name: "Defending model", color: P.grey, get: (b) => val(b, "def"), dx: -4 },
    { id: "ch", name, color: P.accent, get: (b) => val(b, "ch"), dx: 4 },
  ];
  const file = m.file;
  const L = 40;
  const labelW = 0; // the names are in the key above the plot, never on it
  const FW = file ? (narrow ? 76 : 96) : 0; // the own file's column, at the right edge, wide enough for its button
  const u = Math.max(30, (W - L - 18 - labelW - (file ? 12 + FW : 4)) / 3.5);
  const xb = (t) => L + u * (0.5 + t);
  const xf = file ? W - FW / 2 : null;
  const nOf = (b) => vsValues(b, paired).n;
  const thinOf = (b) => nOf(b) < TB_MIN;
  const B = m.buckets.filter((b) => nOf(b) > 0);
  const sc = rateScale([...B, ...(file ? [file] : [])].flatMap((b) => [val(b, "def") && val(b, "def").value, val(b, "ch") && val(b, "ch").value]));
  const plot = new Plot(host, { width: W, height: narrow ? 200 : 230, margin: { t: 8, r: 0, b: 6, l: L }, x: { domain: [L, W] }, y: { domain: [sc.lo, sc.hi] }, label: `Pass rates by times trained before, round ${S.round}: the defending model and ${name}` });
  plot.axisY({ ticks: sc.ticks, format: (v) => `${Math.round(v * 100)}%` });
  const mark = (x, r, color, thin) => {
    const d = plot.dot(x, plot.y(r.value), { r: 4, fill: color });
    if (thin) d.setAttribute("opacity", "0.4");
  };
  for (const s of series) {
    const pp = B.filter((b) => s.get(b)).map((b) => ({ x: xb(b.times) + s.dx, y: s.get(b).value, b }));
    if (!pp.length) continue;
    for (let i = 1; i < pp.length; i++) {
      plot.line([pp[i - 1], pp[i]], { color: s.color, width: 2 });
      if (thinOf(pp[i - 1].b) || thinOf(pp[i].b)) plot.layer("line").lastChild.setAttribute("opacity", "0.4");
    }
    for (const p of pp) mark(p.x, s.get(p.b), s.color, thinOf(p.b));
  }
  if (file) for (const s of series) if (s.get(file)) mark(xf + s.dx, s.get(file), s.color, thinOf(file));
  const cols = [...m.buckets.map((b) => ({ b, key: String(b.times), x: xb(b.times), label: TB_TICK[b.times] })), ...(file ? [{ b: file, key: "file", x: xf, label: narrow ? "Own file" : "In its own file" }] : [])].map((c) => {
    const t = c.b.n ? vsTip(rv, c.b, P, paired) : null;
    return { ...c, n: nOf(c.b), thin: nOf(c.b) > 0 && thinOf(c.b), tip: t, aria: t ? ariaOf(t) : `${c.label}: no question` };
  });
  const { ticks, btns } = tickRow(cols, W, L, paired ? "number of test questions in each group with a record" : "number of test questions in each group", u);
  host.append(ticks);
  settleTicks(plot, cols, btns, W, (c) => (c.key === "file" ? FW + 8 : u));
}

/** what a column of figure 2 holds, for its tooltip and its button's label: the counts and the plain values */
function vsTip(rv, b, P, paired) {
  const v = vsValues(b, paired);
  const thin = v.n < TB_MIN;
  const title = b.times < 0 ? `In the winner${AP}s own file` : b.times === 0 ? "Never trained on" : `Trained on ${TB_WORD[b.times]}`;
  const sub = [paired ? `${plural(b.n, "question")}, ${fmtInt(v.n)} with a record` : plural(b.n, "question"), b.times === 0 ? `no crowned file${sinceText()} trained on them` : b.times < 0 ? "its own fresh training" : "", thin ? `fewer than ${TB_MIN}: faint` : ""].filter(Boolean).join(" · ");
  const kind = thin ? "dot-o" : "dot";
  const rows = [
    isNum(v.def) ? { label: "Defending model", text: pct1(v.def), color: P.grey, kind } : null,
    isNum(v.ch) ? { label: chName(rv), text: pct1(v.ch), color: P.accent, kind } : null,
    isNum(b.gain) ? { label: "Gain, all its questions", text: `${pts(b.gain)} points` } : null,
  ].filter(Boolean);
  return { title, sub, groups: [{ rows }] };
}

/** draw both figures, and the gain block's two charts */
function drawTrained() {
  drawGainCharts();
  drawStick();
  drawVs();
}

const ATTR_KEYS = ["src", "topic", "is", "verdict", "before", "tb", "fp"];

/** the filters that are one count row (its group), every other attribute filter cleared; "" is the row of every question */
function rowFilters(g) {
  const out = { src: [], topic: [], is: [], verdict: [], before: [], tb: [], fp: [], easy: false, also: false };
  if (!g) return out;
  if (g === "easy") out.easy = true;
  else if (g === "judged") out.verdict = ["wrong", "unclear"];
  else if (g.startsWith("src-")) out.src = [g.slice(4)];
  else if (g.startsWith("topic-")) out.topic = [g.slice(6)];
  else out.is = [g];
  return out;
}

/** the count row the view's attribute filters are, exactly: "" for none, null when they are not one row */
function rowOfView(v) {
  const on = ATTR_KEYS.filter((k) => v[k].length);
  if (v.easy) return on.length ? null : "easy";
  if (!on.length) return "";
  if (on.length > 1) return null;
  const k = on[0];
  if (k === "is") return v.is.length === 1 ? v.is[0] : null;
  if (k === "verdict") return v.verdict.length === 2 && v.verdict.includes("wrong") && v.verdict.includes("unclear") ? "judged" : null;
  if (k === "src") return v.src.length === 1 ? `src-${v.src[0]}` : null;
  if (k === "topic") return v.topic.length === 1 ? `topic-${v.topic[0]}` : null;
  return null;
}

/** the answer filters of a class */
function answersOf(c) {
  const a = CLASS_ANSWERS[c];
  return a ? { dm: [a.dm], ch: [a.ch] } : { dm: [], ch: [] };
}

/** a count sets the filters it counts: a row its group, a column its class, a cell both; the same count again clears them */
function onCountClick(e) {
  const b = e.target.closest("button[data-act]");
  if (!b) return;
  const act = b.dataset.act;
  const g = b.dataset.g;
  const c = b.dataset.c || null;
  const row = rowOfView(S.v);
  const cls = classOfView(S.v);
  if (act === "col") setFilter(cls === c ? { dm: [], ch: [] } : answersOf(c));
  else if (act === "row") setFilter(g && row === g ? rowFilters("") : rowFilters(g));
  else if (act === "cell") setFilter(row === g && cls === c ? { ...rowFilters(""), dm: [], ch: [] } : { ...rowFilters(g), ...answersOf(c) });
  else if (act === "tb") {
    // a count of "By times trained before" sets the filter "Trained on before"; the own-file point is "in the winner's
    // training file" (its questions are in no count, so the two never stand together)
    const t = b.dataset.tb;
    const v = S.v;
    const is = v.is.filter((k) => k !== "file");
    if (t === "file") setFilter(tickOn("file") ? { is } : { is: [...is, "file"], tb: [] });
    else setFilter(tickOn(t) ? { tb: [] } : { tb: [t], is });
  } else if (act === "fp") {
    // a count of the first-time passes line: exactly its questions in the list
    const k = b.dataset.fp;
    setFilter(S.v.fp.length === 1 && S.v.fp[0] === k ? { fp: [] } : { fp: [k] });
  } else return;
  openQuestions();
  showFold();
}

/** open "Every test question, side by side" (a count was chosen, a key pressed) */
function openQuestions() {
  const f = S.dom && S.dom.fold;
  S.questionsOpen = true;
  if (!f || f.open) return;
  f.open = true;
  afterQuestionsOpen();
}

function afterQuestionsOpen() {
  if (!S.dom || !S.dom.qt) return;
  paintBody(true);
  S.dom.qt.style.setProperty("--lx-sticky-top", `${headHeight()}px`);
  if (S.open) drawLanes();
}

function onQuestionsToggle(open, byReader) {
  S.questionsOpen = open;
  if (byReader) rememberFold("questions", open);
  if (open) afterQuestionsOpen();
}

function onFileToggle(open, byReader) {
  S.fileOpen = open;
  if (byReader) rememberFold("file", open);
}

/** bring the questions' fold-out near the top of the screen, unless its line is already in the upper part of it */
function showFold() {
  const f = S.dom && S.dom.fold;
  const t = f && f.isConnected ? f.getBoundingClientRect().top : null;
  if (t !== null && (t < 0 || t > window.innerHeight * 0.5)) scrollByNow(t - 8);
}

/** the count shows the filters when they are one of its rows, columns or cells */
function paintSelection() {
  const D = S.dom;
  if (!D || !D.gain) return;
  const row = rowOfView(S.v);
  const cls = classOfView(S.v);
  for (const b of D.gain.querySelectorAll("button[data-act]")) {
    const g = b.dataset.g;
    const c = b.dataset.c || null;
    const act = b.dataset.act;
    if (act === "fp") {
      b.setAttribute("aria-pressed", String(S.v.fp.length === 1 && S.v.fp[0] === b.dataset.fp));
      continue;
    }
    if (act === "tb") {
      b.setAttribute("aria-pressed", String(tickOn(b.dataset.tb)));
      continue;
    }
    const on = act === "col" ? cls === c : act === "row" ? Boolean(g) && row === g : row === g && cls === c;
    b.setAttribute("aria-pressed", String(on));
    b.classList.toggle("in-row", Boolean(g) && row === g);
    b.classList.toggle("in-col", c !== null && cls === c);
  }
}

/* ---------------------------------------------------------------- the line above the table */

/** one filter chip: its words and how many questions it would show under the other filters */
function chip(label, n, pressed, onClick) {
  const b = el("button", { type: "button", class: `rv-ch${n === 0 && !pressed ? " is-zero" : ""}`, "aria-pressed": String(pressed) }, label, el("span", { class: "rv-cn" }, fmtInt(n)));
  b.addEventListener("click", onClick);
  return b;
}

function countLine() {
  const v = S.v;
  const rv = S.rv;
  const shown = S.list;
  if (v.easy) return shown.length === rv.easy.n ? plural(rv.easy.n, "easy-check question") : `${fmtInt(shown.length)} of ${plural(rv.easy.n, "easy-check question")}`;
  const scored = rv.items.filter((x) => !x.easy).length;
  const a = shown.filter((x) => x.inTest && !x.easy).length;
  const easy = shown.filter((x) => x.easy).length;
  const out = shown.length - a - easy;
  const head = a === scored && !filtersOn(v) && !v.find.trim() ? plural(scored, "question") : `${fmtInt(a)} of ${plural(scored, "question")}`;
  return list([head, easy ? plural(easy, "easy-check question") : "", out ? `${fmtInt(out)} not in this test` : ""]);
}

/** the chosen filters in words: "Defending model: both wrong" */
function chosenLabels(v) {
  const out = [];
  for (const g of qGroupsNow()) for (const id of v[g.id]) out.push(`${g.label}: ${(g.values.find((x) => x.id === id) || { label: id }).label}`);
  if (v.easy) out.push("easy-check questions");
  return out;
}

const filterCount = (v) => chosenLabels(v).length;

function toggleChip(gid, vid) {
  const cur = S.v[gid];
  setFilter({ [gid]: cur.includes(vid) ? cur.filter((x) => x !== vid) : [...cur, vid] });
}

function clearAll() {
  if (S.dom && S.dom.find) S.dom.find.value = "";
  setFilter({ ...rowFilters(""), dm: [], ch: [], find: "" });
}

/** a block of chip groups with "Remove all"; on a phone one "Filters (n)" control opens the groups in a sheet, and what is
 *  chosen stays in view as chips that remove themselves */
function filterBlock(key, rows, chosen, onClear, repaint) {
  const n = chosen.length;
  const clear = n ? el("button", { type: "button", class: "rv-clear" }, "Remove all") : null;
  if (clear) clear.addEventListener("click", onClear);
  if (!S.narrow) return [el("div", { class: "rv-cgs" }, ...rows), clear];
  const open = S.sheets.has(key);
  const toggle = el("button", { type: "button", class: "rv-sheet-btn", "aria-expanded": String(open) }, n ? `Filters (${n})` : "Filters");
  toggle.addEventListener("click", () => {
    if (open) S.sheets.delete(key);
    else S.sheets.add(key);
    repaint();
  });
  return [el("div", { class: "rv-sheet-row" }, toggle, ...chosen.map(([label, off]) => chipOff(label, off)), clear), open ? el("div", { class: "rv-sheet" }, el("div", { class: "rv-cgs" }, ...rows)) : null];
}

const groupEl = (label, chips) => (chips.length ? el("div", { class: "rv-cg", role: "group", "aria-label": label }, el("span", { class: "rv-cg-l" }, label), el("span", { class: "rv-cg-c" }, ...chips)) : null);

/** the chip groups of the questions, each chip with its live count under the other active filters */
function paintChips() {
  const D = S.dom;
  if (!D || !D.filters) return;
  const v = S.v;
  const rv = S.rv;
  const groups = qGroupsNow();
  const f = v.find.trim().toLowerCase();
  const base = baseOf().filter((x) => findOk(x, f));
  const counts = chipCounts(base, v, groups);
  const cls = classOfView(v);
  const presetN = (id) => base.filter((x) => x.dm === CLASS_ANSWERS[id].dm && x.cv === CLASS_ANSWERS[id].ch && passes(x, v, groups, ["dm", "ch"])).length;
  const show = (g, x) => g.id === "dm" || g.id === "ch" || S.qg.avail[g.id].has(x.id) || v[g.id].includes(x.id);
  const rows = [];
  const chosen = [];
  for (const g of groups) {
    const chips = g.values.filter((x) => show(g, x)).map((x) => chip(x.label, counts[g.id][x.id], v[g.id].includes(x.id), () => toggleChip(g.id, x.id)));
    for (const id of v[g.id]) chosen.push([`${g.label}: ${(g.values.find((x) => x.id === id) || { label: id }).label}`, () => toggleChip(g.id, id)]);
    if (g.id === "is") {
      if (v.is.includes("file") && rv.others.length) {
        const also = chip(`also the ${fmtInt(rv.others.length)} not in this test`, rv.others.filter((x) => passes(x, v, groups) && findOk(x, f)).length, v.also, () => setFilter({ also: !v.also }));
        also.classList.add("is-also");
        chips.splice(1, 0, also);
      }
      if (rv.easy.n) chips.push(chip("easy-check questions", v.easy ? S.list.length : rv.items.filter((x) => x.easy && passes(x, v, groups) && findOk(x, f)).length, v.easy, () => setFilter({ easy: !v.easy })));
    }
    rows.push(groupEl(g.label, chips));
    if (g.id === "ch") rows.push(groupEl("Head to head", PRESETS.map((p) => chip(p.label, presetN(p.id), cls === p.id, () => setFilter(cls === p.id ? { dm: [], ch: [] } : answersOf(p.id))))));
  }
  if (v.easy) chosen.push(["easy-check questions", () => setFilter({ easy: false })]);
  if (v.find.trim()) chosen.push([`Find: ${v.find.trim()}`, () => {
    if (D.find) D.find.value = "";
    setFilter({ find: "" });
  }]);
  D.filters.replaceChildren(...filterBlock("questions", rows.filter(Boolean), chosen, clearAll, paintChips).filter(Boolean));
}

/** a chosen filter as a chip that removes it */
function chipOff(label, onClick) {
  const b = el("button", { type: "button", class: "rv-chip", "aria-label": `${label}: remove this filter` }, label, el("span", { class: "rv-x", "aria-hidden": "true" }, "✕"));
  b.addEventListener("click", onClick);
  return b;
}

/* ---- the training records of the winner's file, with their own filters (f. in the address) ---- */

function recordsBlock() {
  const recs = recordsOf(S.rv);
  if (!recs.length) return null;
  S.recs = recs;
  S.dom.records = el("div", { class: "rf-recs" });
  // the table draws more rows when it is sorted or shown in full: their maths follow
  S.dom.records.addEventListener("click", () => setTimeout(() => S.dom && S.dom.records && queueMath(S.dom.records), 0));
  paintRecords();
  return S.dom.records;
}

function rGroupsNow() {
  if (!S.rg || S.rg.rv !== S.rv) {
    const groups = rGroups(S.rv);
    const none = Object.fromEntries(groups.map((g) => [g.id, []]));
    const all = chipCounts(S.recs, none, groups);
    S.rg = { rv: S.rv, groups, avail: Object.fromEntries(groups.map((g) => [g.id, new Set(g.values.filter((x) => all[g.id][x.id] > 0).map((x) => x.id))])) };
  }
  return S.rg.groups;
}

function paintRecords() {
  const box = S.dom && S.dom.records;
  if (!box || !S.recs) return;
  const groups = rGroupsNow();
  const sel = S.v.f;
  const shown = S.recs.filter((r) => passes(r, sel, groups));
  const counts = chipCounts(S.recs, sel, groups);
  const rows = [];
  const chosen = [];
  for (const g of groups) {
    const vals = g.values.filter((x) => S.rg.avail[g.id].has(x.id) || sel[g.id].includes(x.id));
    if (vals.length > 1 || sel[g.id].length) rows.push(groupEl(g.label, vals.map((x) => chip(x.label, counts[g.id][x.id], sel[g.id].includes(x.id), () => toggleRecord(g.id, x.id)))));
    for (const id of sel[g.id]) chosen.push([`${g.label}: ${(g.values.find((x) => x.id === id) || { label: id }).label}`, () => toggleRecord(g.id, id)]);
  }
  const none = Object.fromEntries(groups.map((g) => [g.id, []]));
  const line = shown.length === S.recs.length ? plural(S.recs.length, "record") : `${fmtInt(shown.length)} of ${plural(S.recs.length, "record")}`;
  const inTest = new Set(S.recs.filter((r) => r.inTest).map((r) => r.id)).size;
  const qs = new Set(S.recs.map((r) => r.id)).size;
  box.replaceChildren(
    el("p", { class: "rf-gsub" }, `${plural(S.recs.length, "record")} on ${plural(qs, "question")}, ${fmtInt(inTest)} of them in this test. A record opens its question in the comparison below.`),
    el("div", { class: "rv-filters rf-filters" }, ...filterBlock("records", rows.filter(Boolean), chosen, () => setRecords(none), paintRecords).filter(Boolean)),
    el("p", { class: "rv-count" }, line),
    recordsTable(S.viewSec.ctx, S.round, shown)
  );
  queueMath(box);
}

function toggleRecord(gid, vid) {
  const cur = S.v.f[gid];
  setRecords({ [gid]: cur.includes(vid) ? cur.filter((x) => x !== vid) : [...cur, vid] });
}

function setRecords(patch) {
  S.v.f = { ...S.v.f, ...patch };
  paintRecords();
  writeAddress();
}

function paintTools() {
  const D = S.dom;
  if (!D) return;
  paintChips();
  D.count.textContent = countLine();
}

let findTimer = 0;

function toolsPart() {
  const filters = el("div", { class: "rv-filters" });
  const count = el("p", { class: "rv-count", "aria-live": "polite" });
  const sorts = [
    { value: "result", label: "result" },
    { value: "weight", label: "largest weight" },
    { value: "order", label: "draw order", title: "The order the validator drew these questions in for this round (its seeded draw list)" },
    { value: "easiest", label: "easiest before", title: "The defending model’s pass rate on the question in earlier rounds, highest first" },
    { value: "hardest", label: "hardest before", title: "The defending model’s pass rate on the question in earlier rounds, lowest first" },
  ];
  const sort = el("div", { class: "rv-sort" }, el("span", { class: "rv-sort-l" }, "Sort"), seg(sorts, S.v.sort, (val) => setFilter({ sort: val }), { label: "Sort the questions" }));
  const find = el("input", { type: "search", class: "rv-find-in", placeholder: "Find an id, text, key or answer", "aria-label": "Find a question by its id, its text, its key or a final answer", spellcheck: "false", autocomplete: "off", "aria-keyshortcuts": "/" });
  find.value = S.v.find;
  find.addEventListener("input", () => {
    clearTimeout(findTimer);
    findTimer = setTimeout(() => setFilter({ find: find.value }), 140);
  });
  find.addEventListener("keydown", (e) => {
    if (e.key === "Escape") {
      e.preventDefault();
      if (find.value) {
        find.value = "";
        setFilter({ find: "" });
      } else find.blur();
    } else if (e.key === "Enter") {
      e.preventDefault();
      clearTimeout(findTimer);
      setFilter({ find: find.value });
      if (S.list.length) {
        find.blur();
        openRow(S.list[0].id, { scroll: true });
      }
    }
  });
  const findBox = el("label", { class: "rv-find" }, find, el("kbd", { "aria-hidden": "true" }, "/"));
  S.dom.filters = filters;
  S.dom.count = count;
  S.dom.find = find;
  S.dom.tools = el("div", { class: "rv-tools" }, filters, el("div", { class: "rv-tools-line" }, count, el("div", { class: "rv-tools-r" }, sort, findBox)));
  return S.dom.tools;
}

function setFilter(patch) {
  Object.assign(S.v, patch);
  if (!S.v.is.includes("file")) S.v.also = false;
  S.list = listOf();
  S.openIdx = S.open ? S.list.findIndex((x) => x.id === S.open.id) : -1;
  if (S.open && S.openIdx < 0) dropOpen();
  if (S.sel && !S.list.some((x) => x.id === S.sel)) S.sel = null;
  paintSelection();
  paintTools();
  paintBody(true);
  if (S.open && "find" in patch) drawLanes();
  writeAddress();
}

/* ---------------------------------------------------------------- the table: head and rows */

const showTraining = (rv) => Boolean(rv.file); // the winner's own file
const hasTb = (rv) => Boolean(rv && rv.trained && rv.trained.has); // the index says how often each question was trained on before
const hasAnyone = (rv) => Boolean(rv && rv.first && rv.first.has); // the index says how every model did on each question before

/** the columns of the questions table at desktop width, from the ones this round and challenger have */
function colsOf(rv) {
  const tr = showTraining(rv);
  const cols = ["56px", `minmax(0, ${tr ? 1.75 : 2.1}fr)`, "minmax(0, 0.8fr)", "minmax(0, 1.45fr)", "minmax(0, 0.95fr)"];
  if (tr) cols.push("minmax(0, 0.95fr)");
  if (hasTb(rv)) cols.push("116px");
  cols.push("116px");
  if (hasAnyone(rv)) cols.push("108px");
  return cols.join(" ");
}

/** "2×, last in round 172 (11 rounds before): trained on by 2 crowned files merged into the defending model before this round" */
function tbTitle(x) {
  const ago = x.tlast !== null && isNum(S.round) ? S.round - x.tlast : null;
  const when = ago !== null ? `, last in round ${x.tlast} (${plural(ago, "round")} before)` : "";
  return `${x.tbn}×${when}: trained on by ${plural(x.tbn, "crowned file")} merged into the defending model before this round`;
}

function passText(xs) {
  return xs.length ? `passed ${list(xs.map(pct1))}` : "";
}

function headPart(rv) {
  const ch = rv.challenger;
  const name = chName(rv);
  const only = ch.text !== "full" && ch.text !== "final";
  const chSub = [isNum(rv.pass.challenger) ? `passed ${pct1(rv.pass.challenger)}` : "", only ? "pass or fail only" : ""].filter(Boolean);
  const cells = [
    el("div", { class: "rv-h rv-h-mark", role: "columnheader" }, el("span", { class: "sr-only" }, "Result")),
    el("div", { class: "rv-h", role: "columnheader" }, el("span", { class: "rv-h-name" }, "Question")),
    el("div", { class: "rv-h", role: "columnheader" }, el("span", { class: "rv-h-name" }, "Key")),
    el("div", { class: "rv-h rv-h-def", role: "columnheader" }, roleMark("defender", "Defending model"), el("span", { class: "rv-h-sub" }, passText(rv.pass.defender))),
    el("div", { class: "rv-h rv-h-ch", role: "columnheader" }, roleMark("challenger", name), el("span", { class: "rv-h-sub" }, ...chSub.flatMap((t, i) => (i ? [" · ", el("span", { class: "rv-only" }, t)] : [t])))),
  ];
  if (showTraining(rv)) {
    const f = rv.file;
    const here = (isNum(f.in_test) ? f.in_test : 0) + (isNum(f.in_easy) ? f.in_easy : 0);
    cells.push(el("div", { class: "rv-h rv-h-tr", role: "columnheader" }, el("span", { class: "rv-h-name" }, "Its training file"), el("span", { class: "rv-h-sub" }, `${plural(isNum(f.questions) ? f.questions : 0, "question")}, ${fmtInt(here)} here`)));
  }
  if (hasTb(rv)) cells.push(el("div", { class: "rv-h rv-h-tb", role: "columnheader", title: `How many crowned files merged into the defending model before this round trained on the question (files${sinceText()})` }, el("span", { class: "rv-h-name" }, "Trained before"), el("span", { class: "rv-h-sub" }, "crowned files")));
  // with every model's record beside it, the two say plainly whose record each is
  const both = hasAnyone(rv);
  cells.push(el("div", { class: "rv-h rv-h-before", role: "columnheader", title: `${both ? "Model before: " : ""}the defending model’s pass rate on the question in earlier rounds of the window` }, el("span", { class: "rv-h-name" }, both ? "Model before" : "Correct before"), el("span", { class: "rv-h-sub" }, both ? "defending model" : "earlier rounds")));
  if (hasAnyone(rv)) cells.push(el("div", { class: "rv-h rv-h-any", role: "columnheader", title: "Anyone before: of the earlier answers to the question by any model, in earlier rounds of the window, how many passed" }, el("span", { class: "rv-h-name" }, "Anyone before"), el("span", { class: "rv-h-sub" }, "any model")));
  return el("div", { class: "rv-qhead", role: "row" }, ...cells);
}

/** the head at phone width: who is who, with their pass rates */
function headNarrow(rv) {
  const ch = rv.challenger;
  const name = chName(rv);
  const only = ch.text !== "full" && ch.text !== "final" ? " · pass or fail only" : "";
  return el(
    "div",
    { class: "rv-qhead narrow" },
    el("span", {}, roleMark("defender", "D: Defending model"), " ", passText(rv.pass.defender)),
    el("span", {}, roleMark("challenger", `C: ${name}`), " ", isNum(rv.pass.challenger) ? `passed ${pct1(rv.pass.challenger)}` : "", only)
  );
}

function markOf(letter) {
  const l = MARK[letter] ? letter : "-";
  return el("span", { class: `rv-m ${MARK_CLASS[l]}`, title: WORD[l], "aria-label": WORD[l], role: "img" }, MARK[l]);
}

const FORM = "differs from the key in form";

/** the flag of a pass whose final answer differs from the key in form, in the words of readings.answerStatus (one function
 *  words an answer's status on every page); a closed row shows this flag only */
function formFlag(x, letter, ans, who) {
  if (!ans || ans.differs !== true || letter !== "P") return null;
  let st = null;
  if (typeof readings.answerStatus === "function") {
    try {
      st = readings.answerStatus(S.viewSec.core, { qid: x.id, round: S.round, role: who.role, sample: who.sample, uid: who.uid, outcome: letter, answer: typeof ans.a === "string" ? ans.a : null, differs: true, looksRight: ans.looks_right === true });
    } catch {
      st = null;
    }
  }
  const words = st && typeof st.match === "string" ? st.match : FORM;
  if (words !== FORM) return null;
  return el("span", { class: "rv-flag", title: (st && st.line) || `Passed; ${FORM}.`, "aria-label": words }, "≈ key");
}

/** one answer: its result mark and its final answer (or the word for its result when no answer was kept), then its flag */
function answerBits(x, letter, ans, kept, who) {
  const l = MARK[letter] ? letter : "-";
  const a = ans && typeof ans === "object" && typeof ans.a === "string" && ans.a !== "" ? ans.a : null;
  if (a !== null) return el("span", { class: "rv-ans" }, markOf(l), answerSpan(a), formFlag(x, l, ans, who));
  if (!kept) return el("span", { class: "rv-ans" }, markOf(l));
  return el("span", { class: "rv-ans" }, markOf(l), el("span", { class: "rv-word" }, WORD[l]));
}

function defenderCell(x) {
  if (!x.inTest) return el("span", { class: "rv-word" }, "not in this test");
  const d = String(x.q.d || "");
  const da = arr(x.q.da);
  return el("span", { class: "rv-pairans" }, ...[...d].map((l, i) => answerBits(x, l, da[i], da.length > 0, { role: "defender", sample: i, uid: null })));
}

function challengerCell(x) {
  if (!x.inTest) return el("span", { class: "rv-word" }, "not in this test");
  if (!x.letter || x.letter === "-") return el("span", { class: "rv-word" }, "no answer");
  const ans = obj(x.q.ca)[String(S.rv.uid)] || null;
  return answerBits(x, x.letter, ans, true, { role: S.rv.winner ? "winner" : "entry", sample: 0, uid: S.rv.uid });
}

/** what the marks of the closed rows mean */
function marksLegend(rv) {
  const seen = new Set();
  for (const x of rv.items) {
    for (const c of String(x.q.d || "")) seen.add(c);
    if (x.letter) seen.add(x.letter);
  }
  const bits = [[MARK.P, WORD.P], [MARK.F, WORD.F], [MARK.C, WORD.C]];
  for (const c of ["E", "-"]) if (seen.has(c)) bits.push([MARK[c], WORD[c]]); // only when the round has one
  bits.push(["≈ key", "passed, but differs from the key in form"]);
  if (showTraining(rv)) bits.push(["≠ key", "the training row’s answer is not the key"]);
  return el("p", { class: "rv-legend" }, ...bits.map(([m, w]) => el("span", {}, el("b", { "aria-hidden": "true" }, m), " ", w)));
}

/** the rewarded row's answer ("≠ key" when it is not the key), or how many rows hold the question's key */
function trainingCell(x) {
  const rows = x.inTest ? fileRows(x.q) : arr(x.q.rows);
  if (rows.length) {
    const best = rows.reduce((a, r) => (isNum(r.reward) && r.reward > (isNum(a.reward) ? a.reward : -1) ? r : a), rows[0]);
    const kind = best.kind === "imitation" ? "to copy" : isNum(best.reward) && best.reward > 0 ? "rewarded" : "penalised";
    const a = typeof best.a === "string" && best.a !== "" ? best.a : null;
    return el("span", { class: "rv-trn" }, el("span", { class: "rv-word" }, kind), a !== null ? answerSpan(a) : el("span", { class: "rv-word" }, "no final answer"), best.match === false ? el("span", { class: "rv-neq", title: "This row’s answer differs from the key" }, "≠ key") : null);
  }
  const k = x.inTest ? keyRows(x.q).length : 0;
  if (k) return el("span", { class: "rv-word" }, `its key is in ${plural(k, "row")}`);
  return "";
}

function firstLine(text) {
  return String(text || "").split("\n").map((s) => s.trim()).find(Boolean) || "";
}

/** the second line of a row at phone width: "key 7 · D ✓✕ · C ✓ · trained 7" */
function phoneLine(x, training) {
  const bits = [el("span", {}, "key ", answerSpan(x.q.key || "", "rv-a key"))];
  if (x.inTest) {
    bits.push(el("span", {}, "D ", ...[...String(x.q.d || "")].map(markOf)));
    if (x.letter && x.letter !== "-") bits.push(el("span", {}, "C ", markOf(x.letter)));
  } else bits.push(el("span", {}, "not in this test"));
  if (training) {
    const rows = x.inTest ? fileRows(x.q) : arr(x.q.rows);
    const best = rows.find((r) => r && isNum(r.reward) && r.reward > 0) || rows[0];
    if (best) bits.push(el("span", {}, "trained ", typeof best.a === "string" && best.a ? answerSpan(best.a) : "–"));
    else if (x.inTest && keyRows(x.q).length) bits.push(el("span", {}, `key in ${plural(keyRows(x.q).length, "row")}`));
  }
  const before = beforeOf(x.q);
  if (before) bits.push(el("span", {}, `before ${fmtPct(before.share, 0)}`));
  return el("span", { class: "rv-pline" }, ...bits.flatMap((b, i) => (i ? [el("span", { class: "rv-sep", "aria-hidden": "true" }, " · "), b] : [b])));
}

function rowEl(x) {
  const open = Boolean(S.open && S.open.id === x.id);
  const cls = ["rv-r", x.cls ? `k-${x.cls}` : "k-none", open ? "is-open" : "", S.sel === x.id ? "is-sel" : "", x.inTest ? "" : "is-out", x.easy ? "is-easy" : ""].filter(Boolean).join(" ");
  const r = el("div", { class: cls, role: "row", "data-id": x.id, "aria-expanded": String(open), tabindex: "-1" });
  const mark = el("div", { class: "rv-c rv-c-mark", role: "cell" }, dots(dotsOf(x), dotsLabel(x)));
  const training = showTraining(S.rv);
  if (S.narrow) {
    r.append(mark, el("div", { class: "rv-c rv-c-both", role: "cell" }, textSpan(firstLine(x.q.text)), phoneLine(x, training)));
    return r;
  }
  r.append(
    mark,
    el("div", { class: "rv-c rv-c-q", role: "cell", title: x.q.text || null }, textSpan(firstLine(x.q.text))),
    el("div", { class: "rv-c rv-c-key", role: "cell" }, answerSpan(x.q.key || "", "rv-a key")),
    el("div", { class: "rv-c rv-c-def", role: "cell" }, defenderCell(x)),
    el("div", { class: "rv-c rv-c-ch", role: "cell" }, challengerCell(x))
  );
  if (training) r.append(el("div", { class: "rv-c rv-c-tr", role: "cell" }, trainingCell(x)));
  if (hasTb(S.rv)) r.append(el("div", { class: "rv-c rv-c-tb", role: "cell", title: x.tbn ? tbTitle(x) : null }, x.tbn ? `${x.tbn}×` : ""));
  const before = beforeOf(x.q);
  r.append(el("div", { class: "rv-c rv-c-before", role: "cell" }, before ? beforeText(before) : el("span", { class: "rv-word" }, "—")));
  if (hasAnyone(S.rv)) r.append(el("div", { class: "rv-c rv-c-any", role: "cell", title: x.tried ? `${fmtInt(x.passedBefore)} of ${fmtInt(x.tried)} earlier answers by any model passed` : null }, x.tried ? `${fmtInt(x.passedBefore)}/${fmtInt(x.tried)}` : ""));
  return r;
}

/* ---------------------------------------------------------------- rows near the viewport */

function gapEl(rows, h) {
  return rows > 0 ? el("div", { class: "rv-gap", style: { height: `${rows * h}px` }, "aria-hidden": "true" }) : null;
}

/** draw the rows near the viewport (and the open row wherever it is); `force` redraws even when the range is unchanged */
function paintBody(force = false) {
  const D = S.dom;
  if (!D || !D.body || !D.body.isConnected || (D.fold && !D.fold.open)) return;
  const xs = S.list;
  const n = xs.length;
  const H = D.rowH;
  if (force) {
    D.empty.hidden = n > 0;
    if (!n) D.empty.textContent = emptySentence();
  }
  const oi = S.open ? S.openIdx : -1;
  const dh = oi >= 0 && D.openWrap.firstChild ? Math.max(0, D.openWrap.offsetHeight - H) : 0;
  const top = -D.body.getBoundingClientRect().top;
  const at = (y) => (oi < 0 || y < (oi + 1) * H ? Math.floor(y / H) : y < (oi + 1) * H + dh ? oi : Math.floor((y - dh) / H));
  let a = Math.max(0, at(top - OVERSCAN));
  let b = Math.min(n - 1, at(top + window.innerHeight + OVERSCAN));
  if (b < a) {
    a = 0;
    b = -1;
  }
  if (!force && a === D.a && b === D.b && oi === D.oi && xs === D.xs) return;
  D.a = a;
  D.b = b;
  D.oi = oi;
  D.xs = xs;
  const keep = new Map();
  const fresh = [];
  const rowFor = (i) => {
    const x = xs[i];
    let e = !force ? D.rows.get(x.id) : null;
    if (!e) {
      e = rowEl(x);
      fresh.push(e);
    }
    keep.set(x.id, e);
    return e;
  };
  const span = (from, to) => {
    const lo = Math.max(a, from);
    const hi = Math.min(b, to - 1);
    if (lo > hi) return [gapEl(to - from, H)];
    const out = [gapEl(lo - from, H)];
    for (let i = lo; i <= hi; i++) out.push(rowFor(i));
    out.push(gapEl(to - 1 - hi, H));
    return out;
  };
  if (oi < 0) {
    D.before.replaceChildren(...span(0, n).filter(Boolean));
    if (D.openWrap.firstChild) D.openWrap.replaceChildren();
    D.after.replaceChildren();
  } else {
    D.before.replaceChildren(...span(0, oi).filter(Boolean));
    const head = rowFor(oi);
    if (D.openWrap.firstChild !== head || D.openWrap.lastChild !== S.open.detail) D.openWrap.replaceChildren(head, S.open.detail);
    D.after.replaceChildren(...span(oi + 1, n).filter(Boolean));
  }
  D.rows = keep;
  for (const e of fresh) queueMath(e);
}

let scrollFrame = 0;
function onScroll() {
  if (scrollFrame || !S.dom) return;
  scrollFrame = 1;
  nextFrame(() => {
    scrollFrame = 0;
    paintBody();
  });
}

function emptySentence() {
  const v = S.v;
  const f = v.find.trim();
  const chosen = chosenLabels(v);
  if (!chosen.length) return f ? `No question matches “${f}”.` : "No question is in this round.";
  return `No question passes every filter chosen (${chosen.join(" · ")})${f ? ` and matches “${f}”` : ""}.`;
}

/* ---------------------------------------------------------------- the open row */

function itemAt(id) {
  return id ? S.byId.get(id) || null : null;
}

function laneState() {
  return { sample: S.v.s, row: S.rowIdx, think: S.v.think, find: S.v.find.trim() };
}

function drawLanes() {
  if (!S.open || !S.viewSec) return;
  const x = itemAt(S.open.id);
  if (!x) return;
  const { core, ctx } = S.viewSec;
  renderOpen(S.open.detail, {
    core,
    ctx,
    round: S.round,
    index: S.data.index,
    now: S.data.now,
    q: x.q,
    cls: x.cls,
    challenger: S.rv.challenger,
    state: laneState(),
    onState: setLaneState,
  });
}

function setLaneState(patch) {
  if (!patch || typeof patch !== "object") return;
  const x = S.open ? itemAt(S.open.id) : null;
  if ("sample" in patch) S.v.s = patch.sample ? 1 : 0;
  if ("row" in patch && x) {
    const n = rowNumbers(x).length;
    const r = Number(patch.row);
    S.rowIdx = Number.isInteger(r) && r >= 0 && r < n ? r : 0;
  }
  if ("think" in patch) S.v.think = Boolean(patch.think);
  writeAddress();
  drawLanes();
}

function dropOpen() {
  if (!S.open) return;
  try {
    disposeOpen(S.open.detail);
  } catch (err) {
    console.error(err);
  }
  S.open.detail.remove();
  S.open = null;
  S.openIdx = -1;
}

function newDetail(id) {
  return el("div", { class: "rv-detail", role: "region", "aria-label": `Question ${id}` });
}

/** where a row's head is on screen, or null when it is not drawn */
function rowTop(id) {
  const e = S.dom && S.dom.rows.get(id);
  return e && e.isConnected ? e.getBoundingClientRect().top : null;
}

function headHeight() {
  const h = S.dom && S.dom.head;
  return h && !S.narrow ? h.offsetHeight : 0;
}

/** scroll so that a row's head sits where it was (`top`), or under the table head when `top` is null */
function placeRow(id, top) {
  const now = rowTop(id);
  if (now === null) return;
  const want = top === null ? headHeight() + 8 : top;
  if (Math.abs(now - want) > 1) scrollByNow(now - want);
}

/** scroll, then draw the rows of the new place at once (the scroll event would draw them a frame later) */
function scrollByNow(dy) {
  window.scrollBy({ top: dy, left: 0, behavior: "instant" });
  paintBody();
}

function openRow(id, { anchor = null, scroll = false } = {}) {
  const i = S.list.findIndex((x) => x.id === id);
  if (i < 0) return;
  if (!(S.open && S.open.id === id)) {
    dropOpen();
    S.open = { id, detail: newDetail(id) };
    const n = rowNumbers(S.list[i]).length;
    if (S.rowIdx >= n) S.rowIdx = 0;
  }
  S.openIdx = i;
  S.sel = id;
  paintBody(true);
  drawLanes();
  writeAddress();
  if (anchor !== null || scroll) placeRow(id, anchor);
  else ensureShown(id);
}

function closeRow() {
  if (!S.open) return;
  const id = S.open.id;
  dropOpen();
  paintBody(true);
  writeAddress();
  const t = rowTop(id);
  if (t !== null && t < headHeight()) placeRow(id, null);
}

function select(id) {
  S.sel = id;
  if (S.dom) for (const [rid, e] of S.dom.rows) e.classList.toggle("is-sel", rid === id);
  ensureShown(id);
}

/** scroll as little as needed for a row's head to be on screen below the table head */
function ensureShown(id) {
  const t = rowTop(id);
  if (t === null) return;
  const h = S.dom.rowH;
  const min = headHeight() + 8;
  if (t < min) scrollByNow(t - min);
  else if (t + h > window.innerHeight - 8) scrollByNow(t + h - window.innerHeight + 8);
}

/** the first row whose head is on screen */
function firstShown() {
  const min = headHeight();
  const i = S.list.findIndex((x) => {
    const t = rowTop(x.id);
    return t !== null && t >= min && t < window.innerHeight;
  });
  return i < 0 ? 0 : i;
}

function step(delta) {
  const xs = S.list;
  if (!xs.length) return false;
  paintBody(); // the rows of where the reader is now, before the next frame draws them
  const cur = S.open ? S.openIdx : S.sel ? xs.findIndex((x) => x.id === S.sel) : -1;
  const j = cur < 0 ? firstShown() : Math.max(0, Math.min(xs.length - 1, cur + delta));
  if (j === cur) return true;
  const anchor = cur >= 0 ? rowTop(xs[cur].id) : null;
  if (S.open) openRow(xs[j].id, { anchor });
  else select(xs[j].id);
  return true;
}

function jumpTo(cls) {
  paintBody();
  const x = S.list.find((y) => y.cls === cls);
  if (!x) return;
  if (S.open) openRow(x.id, { scroll: true });
  else {
    select(x.id);
    placeRow(x.id, null);
  }
}

/* ---------------------------------------------------------------- keys */

function onKey(e) {
  if (!S.dom || !S.viewSec || !S.viewSec.mount.isConnected) return;
  if (e.defaultPrevented || e.ctrlKey || e.metaKey || e.altKey) return;
  const t = e.target;
  if (t && (t.isContentEditable || /^(INPUT|TEXTAREA|SELECT)$/.test(t.tagName))) return;
  if (t && t.closest && t.closest("[data-own-keys]")) return; // a part of the open row that handles its own keys
  const k = e.key;
  if (S.dom.fold && !S.dom.fold.open) {
    if (k !== "/") return; // the keys work on the questions while they are open; "/" opens them
    e.preventDefault();
    openQuestions();
    S.dom.find.focus({ preventScroll: true });
    showFold();
    return;
  }
  if (S.gKey && Date.now() - S.gKey < 1500) {
    S.gKey = 0;
    if (INITIAL[k]) {
      e.preventDefault();
      jumpTo(INITIAL[k]);
      return;
    }
  }
  S.gKey = 0;
  const x = S.open ? itemAt(S.open.id) : null;
  const active = Boolean(S.open || S.sel);
  switch (k) {
    case "j":
    case "k":
      if (step(k === "j" ? 1 : -1)) e.preventDefault();
      break;
    case "ArrowDown":
    case "ArrowUp":
      if (active && step(k === "ArrowDown" ? 1 : -1)) e.preventDefault();
      break;
    case "Enter":
      if (!S.open && S.sel && !(t && t.closest && t.closest("a, button, summary"))) {
        e.preventDefault();
        openRow(S.sel);
      }
      break;
    case "Escape":
      if (S.open) {
        e.preventDefault();
        closeRow();
      } else if (S.sel) select(null);
      break;
    case "/":
      e.preventDefault();
      S.dom.find.focus({ preventScroll: true });
      S.dom.find.select();
      if (S.dom.find.getBoundingClientRect().top < 0 || S.dom.find.getBoundingClientRect().bottom > window.innerHeight) S.dom.find.scrollIntoView({ block: "center" });
      break;
    case "t":
      if (x) setLaneState({ think: !S.v.think });
      break;
    case "s":
      if (x && x.inTest && String(x.q.d || "").length > 1) setLaneState({ sample: S.v.s ? 0 : 1 });
      break;
    case "r": {
      const n = rowNumbers(x).length;
      if (n > 1) setLaneState({ row: (S.rowIdx + 1) % n });
      break;
    }
    case "g":
      S.gKey = Date.now();
      break;
    default:
  }
}

let bound = false;
let resizeObs = null;

function bindGlobals() {
  if (bound) return;
  bound = true;
  window.addEventListener("hashchange", onHashChange);
  window.addEventListener("scroll", onScroll, { passive: true });
  document.addEventListener("keydown", onKey);
  if (typeof ResizeObserver === "function") resizeObs = new ResizeObserver(() => onScroll());
}

function keysNote() {
  const k = (t) => el("kbd", {}, t);
  return el(
    "p",
    { class: "rv-keys" },
    el("span", { class: "rv-keys-l" }, "Keys"),
    el("span", {}, k("j"), " ", k("k"), " next and previous question"),
    el("span", {}, k("Enter"), " open"),
    el("span", {}, k("Esc"), " close"),
    el("span", {}, k("/"), " find"),
    el("span", {}, k("t"), " thinking"),
    el("span", {}, k("s"), " the other answer of the defending model"),
    el("span", {}, k("r"), " the next training row"),
    el("span", {}, k("g"), " then ", k("w"), " ", k("l"), " ", k("p"), " ", k("f"), " ", k("b"), " ", k("n"), ": the first won, lost, unsure and passed, unsure and failed, both passed, both failed")
  );
}

function tablePart(rv) {
  const H = S.narrow ? ROW_H_NARROW : ROW_H;
  const head = S.narrow ? headNarrow(rv) : headPart(rv);
  const before = el("div", { class: "rv-run" });
  const openWrap = el("div", { class: "rv-openwrap" });
  const after = el("div", { class: "rv-run" });
  const body = el("div", { class: "rv-qbody", role: "rowgroup" }, before, openWrap, after);
  const empty = el("p", { class: "rv-empty", hidden: true });
  const qt = el("div", { class: `rv-qt${showTraining(rv) ? " has-tr" : ""}${hasTb(rv) && !S.narrow ? " has-tb" : ""}${S.narrow ? " narrow" : ""}`, role: "table", "aria-label": `The questions of round ${S.round}` }, head, body, empty);
  qt.style.setProperty("--rv-row-h", `${H}px`);
  if (!S.narrow) qt.style.setProperty("--rv-cols", colsOf(rv));
  body.addEventListener("click", onRowClick);
  Object.assign(S.dom, { qt, head, body, before, openWrap, after, empty, rowH: H, rows: new Map(), a: -1, b: -1, oi: -2, xs: null });
  if (resizeObs) {
    resizeObs.disconnect();
    resizeObs.observe(openWrap);
  }
  return qt;
}

function onRowClick(e) {
  const r = e.target.closest(".rv-r");
  if (!r || e.target.closest("a, button, input, summary")) return;
  const sel = window.getSelection && window.getSelection();
  if (sel && !sel.isCollapsed && r.contains(sel.anchorNode)) return;
  const id = r.dataset.id;
  if (S.open && S.open.id === id) closeRow();
  else openRow(id, { anchor: r.getBoundingClientRect().top });
}

/** "2,000 questions · defending model against Winner uid 702 · 16 trained on" */
function questionsReading(rv) {
  const scored = rv.items.filter((x) => !x.easy).length;
  const trained = rv.file ? rv.items.filter((x) => x.groups.includes("file")).length : 0;
  return [plural(scored, "question"), `defending model against ${chName(rv)}`, trained ? `${fmtInt(trained)} trained on` : null].filter(Boolean).join(" · ");
}

/* ---- the difficulty of what the winner trained on: its training rows (or questions, each once) by band of "correct
   before", the defending model's record on the question before the round, against this round's test; from core.file_mix,
   the row of this round and this file's uid. The bands and their single-hue ramp are Progress's heatmap's (trainbands.js). ---- */

let diffCount = "rows"; // "rows" | "questions" (Progress's heatmap keeps its own: trainbands.js does not export its choice)
const DIFF_WORD = { b0: "hard", b20: "hard", b40: "medium", b60: "easy", b80: "easy" };

/** shares of a band count, rounded so that they add up to 100 (largest remainder); null for an empty count */
function bandShares(counts, ids) {
  const n = ids.reduce((a, id) => a + (isNum(counts[id]) ? counts[id] : 0), 0);
  if (!n) return null;
  const raw = ids.map((id) => ((isNum(counts[id]) ? counts[id] : 0) / n) * 100);
  const floor = raw.map(Math.floor);
  let left = 100 - floor.reduce((a, v) => a + v, 0);
  raw.map((v, i) => [v - floor[i], i]).sort((a, b) => b[0] - a[0]).forEach(([, i]) => {
    if (left > 0) {
      floor[i] += 1;
      left -= 1;
    }
  });
  return { n, share: Object.fromEntries(ids.map((id, i) => [id, (isNum(counts[id]) ? counts[id] : 0) / n])), shown: Object.fromEntries(ids.map((id, i) => [id, floor[i]])) };
}

/** "Its training: average 48% (spread ±18%) vs the test 57% (±25%) · more medium questions (44% vs 27% at 40–60%)", as the
 *  paragraph's parts: the band's range is kept on one line */
function difficultyReading(mean, sd, testMean, testSd, file, test) {
  const pc = (v) => fmtPct(v, 0);
  const out = [`Its training: average ${pc(mean)}${isNum(sd) ? ` (spread ±${pc(sd)})` : ""} vs the test ${pc(testMean)}${isNum(testSd) ? ` (±${pc(testSd)})` : ""}`];
  const ids = Object.keys(DIFF_WORD);
  const far = ids.map((id) => ({ id, d: file.share[id] - test.share[id] })).sort((a, b) => Math.abs(b.d) - Math.abs(a.d))[0];
  if (far && Math.abs(far.d) >= 0.05) {
    const band = BANDS.find((x) => x.id === far.id);
    out.push(` · ${far.d > 0 ? "more" : "fewer"} ${DIFF_WORD[far.id]} questions (${fmtInt(file.shown[far.id])}% vs ${fmtInt(test.shown[far.id])}% at `, el("span", { class: "rf-nw" }, band ? band.label : far.id), ")");
  }
  return out;
}

/** the block, and the average for the fold-out's line; null without the file's bands (core.file_mix) */
function difficultyPart(core, round, uid) {
  const row = arr(core && core.file_mix).find((x) => x && x.round === round && x.uid === uid);
  const bands = row && row.bands && typeof row.bands === "object" ? row.bands : null;
  if (!bands || !isNum(row.test_mean)) return null;
  const ids = BANDS.map((b) => b.id);
  const count = diffCount === "questions" ? obj(bands.questions) : obj(bands.rows);
  const file = bandShares(count, ids);
  const test = bandShares(obj(row.test_bands), ids);
  const mean = diffCount === "questions" ? bands.mean_questions : bands.mean_rows;
  if (!file || !test || !isNum(mean)) return null;
  const sd = diffCount === "questions" ? bands.sd_questions : bands.sd_rows;
  const P = pal();
  const R = ramps(P);
  const fill = (id, i) => (id === "none" ? R.grey(0.25) : R.scale(0.1 * (i + 1)));
  const unit = diffCount === "questions" ? "training questions" : "training rows";
  const bar = (name, s, of) =>
    el(
      "div",
      { class: "rf-dbar" },
      el("span", { class: "rf-dbar-l" }, name),
      el("span", { class: "rf-dbar-seg", role: "img", "aria-label": `${name}: ${BANDS.map((b) => `${b.label} ${s.shown[b.id]}%`).join(", ")}` }, ...BANDS.map((b, i) => (s.share[b.id] > 0 ? el("i", { style: { flexGrow: String(s.share[b.id]), background: fill(b.id, i) }, title: `${b.label}: ${fmtInt(Math.round(s.share[b.id] * s.n))} of ${fmtInt(s.n)} ${of}` }) : null))),
      el("span", { class: "rf-dbar-n" }, ...BANDS.map((b) => el("span", {}, `${s.shown[b.id]}%`)))
    );
  // the key's bands stand in the same six columns as the numbers under each bar, so each number sits under its band's name
  const key = el("div", { class: "rf-dgrid" }, el("span", {}), el("div", { class: "rf-dkey" }, ...BANDS.map((b, i) => el("span", { class: "rf-dkey-i" }, el("i", { class: "rf-dsw", style: { background: fill(b.id, i) }, "aria-hidden": "true" }), b.label))));
  const sw = seg([{ value: "rows", label: "Rows" }, { value: "questions", label: "Questions" }], diffCount, (v) => {
    diffCount = v;
    if (S.viewSec) renderView(S.viewSec.mount, S.viewSec.core, S.viewSec.ctx);
  }, { label: "Count every training row, or each question once" });
  const how = el("details", { class: "ui-how" }, el("summary", {}, "How it is measured"), el("div", { class: "ui-how-t" }, el("p", {}, "A training row’s difficulty is the defending model’s record on its question before this round, “correct before”: the share of its earlier answers to the question that were right; the bands are 20 points of it wide, and the test’s scored questions are counted the same way, each once. “Too early to tell”: the model had not answered the question before.")));
  const node = el(
    "section",
    { class: "rf-group rf-diff" },
    el("div", { class: "rf-diff-head" }, el("h3", { class: "ui-kicker rf-gh" }, "How hard its training was"), el("div", { class: "rf-diff-sw" }, sw)),
    el("p", { class: "rf-diff-read" }, ...difficultyReading(mean, sd, row.test_mean, row.test_sd, file, test)),
    key,
    bar(diffCount === "questions" ? "Its training questions" : "Its training rows", file, unit),
    bar("This round’s test", test, "scored test questions"),
    // on a phone the six numbers under each bar would wrap away from their bands: a small table there instead
    el(
      "table",
      { class: "rf-dtable" },
      el("thead", {}, el("tr", {}, el("th", { scope: "col" }, "Correct before"), el("th", { scope: "col" }, "Its training"), el("th", { scope: "col" }, "This test"))),
      el("tbody", {}, ...BANDS.map((b, i) => el("tr", {}, el("th", { scope: "row" }, el("i", { class: "rf-dsw", style: { background: fill(b.id, i) }, "aria-hidden": "true" }), b.label), el("td", {}, `${file.shown[b.id]}%`), el("td", {}, `${test.shown[b.id]}%`))))
    ),
    how
  );
  return { node, avg: fmtPct(bands.mean_rows, 0) };
}

/** the file's fold-out, and the pool changes after it when the file has nothing to open (no crown, an unpublished file) */
function fileFolds(core, ctx, round, rv) {
  const row = ctx.ix.rounds.get(round);
  const difficulty = row && row.outcome === "applied" && isNum(row.winner_uid) ? difficultyPart(core, round, row.winner_uid) : null;
  const f = fileFold(core, ctx, { round, rv, open: S.fileOpen, onToggle: onFileToggle, records: rv && S.dom ? recordsBlock() : null, difficulty });
  return [f, f && f.tagName === "DETAILS" ? null : poolFold(core, round)].filter(Boolean);
}

export function renderView(mount, core, ctx) {
  S.viewSec = { mount, core, ctx };
  bindGlobals();
  mount.replaceChildren();
  S.dom = null;
  const r = ctx.selected;
  if (!isNum(r) || !ctx.ix.rounds.has(r)) return;
  ensureRound(r);
  const alone = (text) => mount.append(el("div", { class: "rv-view" }, text, el("div", { class: "rv-folds" }, ...fileFolds(core, ctx, r, null))));
  if (hasIndex(core, r) === false) return alone(plain(nothingToCompare(core, r)));
  if (!S.data || S.data.build !== ((core.meta && core.meta.build_id) || "")) load(r, core);
  if (!S.data) {
    const d = roundData(r);
    if (d && d.status === "missing") return alone(plain(nothingToCompare(core, r)));
    if (d && d.status === "error") return alone(plain(`The questions of round ${r} could not be loaded.`));
    return alone(el("p", { class: "rv-wait" }, `Loading the questions of round ${r}.`));
  }
  const index = S.data.index;
  const uid = S.v.vs ?? (isNum(index.default_uid) ? index.default_uid : null);
  const rv = viewOf(index, S.data.now, core, uid);
  if (!rv.challenger || !rv.summary) return alone(plain(nothingToCompare(core, r)));
  S.rv = rv;
  S.v.vs = rv.uid === index.default_uid ? null : rv.uid;
  S.byId = new Map([...rv.items, ...rv.others].map((x) => [x.id, x]));
  warnOnce(r, rv);
  if (!S.resolved) {
    resolveView();
    S.resolved = true;
  }
  S.narrow = window.matchMedia(NARROW).matches;
  S.dom = {};
  const gain = gainPart(rv);
  S.dom.gain = gain;
  const tools = toolsPart();
  const qt = tablePart(rv);
  const fold = foldOut({ name: "Every test question, side by side", reading: questionsReading(rv), open: S.questionsOpen, onToggle: onQuestionsToggle, body: [el("div", { class: "rv-questions" }, tools, marksLegend(rv), qt, S.narrow ? null : keysNote())], cls: "rv-qfold" });
  S.dom.fold = fold;
  mount.append(el("div", { class: "rv-view" }, gain, el("div", { class: "rv-folds" }, ...fileFolds(core, ctx, r, rv), fold)));
  drawTrained();
  S.list = listOf();
  const want = S.v.q && S.list.some((x) => x.id === S.v.q) ? S.v.q : null;
  if (!want) dropOpen();
  else if (!S.open || S.open.id !== want) {
    dropOpen();
    S.open = { id: want, detail: newDetail(want) };
  }
  S.openIdx = S.open ? S.list.findIndex((x) => x.id === S.open.id) : -1;
  if (S.open) S.sel = S.open.id;
  paintSelection();
  paintTools();
  paintBody(true);
  // what sticks to the top of the screen above the open row: the table head (lanes.js keeps its own sticky parts below it)
  qt.style.setProperty("--lx-sticky-top", `${headHeight()}px`);
  if (S.open) drawLanes();
  writeAddress();
  // after the shell has put the reader's place back: the open question, or the questions a link chose
  if (S.scrollToOpen && S.open) {
    const id = S.open.id;
    setTimeout(() => {
      paintBody(true);
      placeRow(id, null);
    }, 60);
  } else if (S.scrollToList) setTimeout(showList, 60);
  S.scrollToOpen = false;
  S.scrollToList = false;
}

/** bring the line above the questions near the top of the screen, unless it is already in the upper part of it */
function showList() {
  const t = S.dom && S.dom.tools && S.dom.tools.isConnected ? S.dom.tools.getBoundingClientRect().top : null;
  if (t !== null && (t < 0 || t > window.innerHeight * 0.5)) scrollByNow(t - 16);
}
