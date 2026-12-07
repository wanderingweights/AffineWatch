// lanes.js - what an open question shows on the round page: the question with a short list of facts, then one lane of
// text per actor side by side (the defending model's answers in one lane with a switch, the challenger, the winner's
// training rows). The round page (roundview.js) owns which row is open and all state; this module draws the inside.
//
//   renderOpen(host, { core, ctx, round, index, now, q, cls, challenger, state: { sample, row, think, find }, onState })
//     index       the RoundIndex as loaded (data/rv/r000NNN.json); now: data/questions_now.json as loaded, or null
//     q           the RvQuestion; or an RvFileQuestion of the winner's file that is not in this test, with inTest: false
//     cls         its six-class id for this challenger (roles.H2H ids), or null; challenger: the RvChallenger, or null
//     state       sample: 0 | 1, the defending model's answer shown; row: index into the question's training rows (or into
//                 the rows that hold its key); think: the thinking is open in every lane; find: text to mark in every lane
//     onState(patch)  called when the reader uses a switch here: { sample }, { row } or { think }; the page updates the
//                 address and calls renderOpen again
//   Idempotent: called again it changes only what differs and keeps every text it has loaded (the items are cached by
//   path in fulltext.js, the drawn thinking per lane here). It never throws; a text that cannot be loaded is one plain line.
//   disposeOpen(host)  the page is about to remove the row: loads, slice jobs and listeners stop.
//
// Lanes, top to bottom, in six bands that line up across the lanes (CSS subgrid), so the written solutions start level:
// the head (who, with the switch), the final answer in large type with its result, one quiet line of length and flags,
// a note (the copy check; the other questions' keys a training row holds), a one-line fold for the thinking, and the
// written solution: everything after </think>, with maths. What a lane can show follows what is kept: index.defender_text,
// challenger.text, index.file.full ("full" everything, "final" the final answer, "none" the result alone).
// Below 760 px of width the lanes stack: an answer strip that stays in view picks the lane shown under it.
//
// Marks: the key and each lane's final answer wherever they occur in any lane (a calm fill: the key amber-pale, any other
// answer grey), the Find text outlined; in a training row the key of every other test question it holds is a link to that
// question; for a question whose key sits in other rows, the passage (its text and key) is marked in each.

import { el, fmtInt, fmtNum, plural } from "./util.js";
import { roleTag as roleName } from "./roles.js";
import { roleTag, seg, stateMark } from "./ui.js";
import * as readings from "./readings.js";
import { cardPath } from "./qcard.js";
import { loadFullIndex, hasHead, hasWinner, hasEntry, hasTrain, headPath, winnerPath, entryPath, trainPath, fetchItem, cachedItem } from "./fulltext.js";
import { loadMaths, mathsReady, answerNode, cleanAnswer, sameAnswer, splitThink, rich, progressive, mark, countIn, findPassage, cpLength, fitWide } from "./rich.js";

const TAIL = 1500; // characters shown of an answer that ran out of length
const LONG_SOLUTION = 12000; // a written solution longer than this is drawn a slice at a time
const HOLDS_SHOWN = 6; // other questions' keys named in a training row's note
const EXCERPT = 600; // characters of context around a passage
const AP = "’";
const BANDS = ["head", "ans", "meta", "note", "fold", "sol"];

const RESULT = {
  P: { word: "passed", mark: "✓", cls: "pass" },
  F: { word: "failed", mark: "✕", cls: "fail" },
  C: { word: "ran out of length", mark: "◷", cls: "cut" },
  E: { word: "error", mark: "!", cls: "fail" },
};
const ROW_FLAG = {
  in_retest: "in the retest",
  known_broken: "removed as broken",
  answer_guess: "guessed the answer",
  trial_step: "trial step",
  figure_remark: "mentions a missing figure",
  cites_other_keys: `cites other questions${AP} keys`,
};

const VIEWS = new WeakMap(); // host -> View
const CARDS = new Map(); // question id -> Promise<card | null>
const CHECKS = new WeakMap(); // core -> Map(question id -> keyChecks row)
const FILE_ROWS = new WeakMap(); // index -> Map(row number -> { tr, qid })
let lastFocus = null; // the lane the answer strip shows, kept from question to question

/* ================================================================ small helpers */

const arr = (x) => (Array.isArray(x) ? x : []);
const num = (x) => (typeof x === "number" && Number.isFinite(x) ? x : null);
const str = (x) => (typeof x === "string" ? x : "");
const chars = (n) => (num(n) && n > 0 ? `${fmtInt(n)} characters` : "");
const joinDots = (xs) => xs.filter(Boolean).join(" · ");
const nth = (i) => `answer ${i + 1}`;

function hrefOf(ctx, target, fallback) {
  try {
    if (ctx && typeof ctx.href === "function") {
      const h = ctx.href(target);
      if (typeof h === "string" && h && h !== "#") return h;
    }
  } catch (err) {
    /* the fallback below */
  }
  return fallback;
}
const questionHref = (ctx, id) => hrefOf(ctx, { question: id }, `?page=question#question?id=${encodeURIComponent(id)}`);
/** another question of the round, open */
const roundQHref = (ctx, round, id) => hrefOf(ctx, { round, q: id }, `?page=round&round=${round}#rv?q=${encodeURIComponent(id)}`);
const roundHref = (ctx, round) => hrefOf(ctx, { round }, `?page=round&round=${round}`);

function resultEl(letter, { big = false, status = null } = {}) {
  const r = RESULT[letter];
  const word = status && typeof status.result === "string" && status.result ? status.result : r ? r.word : letter === "-" ? "no answer" : "";
  if (!word) return null;
  const mk = status && typeof status.mark === "string" && status.mark ? status.mark : r ? r.mark : "";
  return el("span", { class: `lx-res lx-res-${r ? r.cls : "none"}${big ? " big" : ""}` }, mk ? el("span", { class: "lx-res-m", "aria-hidden": "true" }, mk) : null, word);
}
const resultWord = (letter) => (RESULT[letter] ? RESULT[letter].word : letter === "-" ? "no answer" : "");

/** redraw `box` with draw(); a control inside it that had the keyboard focus gets it back (matched by its data-key) */
function keepFocus(box, draw) {
  const a = typeof document !== "undefined" ? document.activeElement : null;
  const key = a && box.contains(a) && a !== box ? a.getAttribute("data-key") || a.getAttribute("data-value") : null;
  draw();
  if (key === null) return;
  const b = box.querySelector(`[data-key="${CSS.escape(key)}"], [data-value="${CSS.escape(key)}"]`);
  if (b && typeof b.focus === "function") b.focus({ preventScroll: true });
}

function line(cls, ...kids) {
  return el("p", { class: `lx-line ${cls || ""}`.trim() }, ...kids);
}

function loadCard(qid) {
  if (!qid) return Promise.resolve(null);
  if (!CARDS.has(qid)) {
    const p = fetch(cardPath(qid))
      .then((r) => (r.ok ? r.json() : null))
      .catch(() => null)
      .then((c) => (c && typeof c === "object" ? c : null));
    CARDS.set(qid, p);
    if (CARDS.size > 400) CARDS.delete(CARDS.keys().next().value);
  }
  return CARDS.get(qid);
}

function checkOf(core, qid) {
  if (!core || !qid) return null;
  let m = CHECKS.get(core);
  if (!m) {
    m = new Map();
    try {
      for (const r of arr(readings.keyChecks(core).rows)) if (r && typeof r.qid === "string" && !m.has(r.qid)) m.set(r.qid, r);
    } catch (err) {
      /* no rulings: the status is "in use" */
    }
    CHECKS.set(core, m);
  }
  return m.get(qid) || null;
}

/** every training row of the winner's file shown by its number (index.file, each question's q.file): the row's facts and
 *  the question it trains on */
function fileRows(index) {
  let m = FILE_ROWS.get(index);
  if (m) return m;
  m = new Map();
  for (const q of arr(index.questions)) {
    const f = q.file;
    for (const tr of arr(f && f.rows)) if (num(tr.row) !== null) m.set(tr.row, { tr, qid: q.qid, inTest: true });
  }
  for (const fq of arr(index.file && index.file.others)) for (const tr of arr(fq.rows)) if (num(tr.row) !== null) m.set(tr.row, { tr, qid: fq.qid ?? null, inTest: false });
  FILE_ROWS.set(index, m);
  return m;
}

function rewardWord(tr) {
  if (tr.kind === "imitation") return "an answer to copy";
  const r = num(tr.reward) ?? 0;
  if (r >= 1) return "rewarded";
  if (r <= 0) return "penalised";
  return `reward ${fmtNum(r, 2)}`;
}

function matchWord(tr) {
  if (tr.match === true) return "matches the key";
  if (tr.match === false) return str(tr.a) ? "differs from the key" : "no final answer";
  return "";
}

/** the switch labels of a question's rows: "rewarded | penalised" for one of each, else "row 1 of 4" */
function rowLabels(rows) {
  const words = rows.map(rewardWord);
  const one = (w) => words.filter((x) => x === w).length === 1;
  if (rows.length === 2 && one("rewarded") && one("penalised")) return words;
  return rows.map((_, i) => `row ${i + 1} of ${rows.length}`);
}

function rowFlags(tr, inTest) {
  const out = [];
  const copied = num(tr.copied) ?? 0;
  for (const f of arr(tr.flags)) {
    if (f === "in_own_test" && inTest) continue;
    if (f === "in_own_test") out.push("in this round" + AP + "s test");
    else if (f === "recite_over_5pct") out.push(`${Math.round(copied * 100)}% copied pool text`);
    else if (ROW_FLAG[f]) out.push(ROW_FLAG[f]);
  }
  return out;
}

function answerFlags(a, letter) {
  const out = [];
  if (!a) return out;
  if (a.guess_answer) out.push("guessed the answer");
  if (a.differs && letter === "P") out.push("differs from the key in form");
  if (a.looks_right && letter !== "P") out.push("failed, but looks right");
  return out;
}

/** the quiet flags of a test answer: a guessed answer, then how it stands against the key in the status's own words */
function flagsOf(a, letter, status) {
  if (!status) return answerFlags(a, letter);
  const out = a && a.guess_answer ? ["guessed the answer"] : [];
  if (typeof status.match === "string" && status.match) out.push(status.match);
  return out;
}

const STATE_TITLE = { "guessed the answer": "The text says it is guessing its final answer: the question cannot be worked out as given" };

/** The status words of one test answer from readings.answerStatus (one function writes them for every page), or null when
 *  this build has no such function; then the lane shows the result of the letter and the grader's mechanical flags. */
function statusOf(core, args) {
  const fn = readings.answerStatus;
  if (typeof fn !== "function") return null;
  try {
    const s = fn(core, args);
    return s && typeof s === "object" ? s : null;
  } catch (err) {
    return null;
  }
}

/* ================================================================ what the open row shows: the plan */

function planOf(a) {
  const index = a.index && typeof a.index === "object" ? a.index : {};
  const q = a.q && typeof a.q === "object" ? a.q : {};
  const inTest = q.inTest !== false;
  const qid = typeof q.qid === "string" && q.qid ? q.qid : null;
  const round = num(a.round) ?? num(index.round);
  const ch = a.challenger && typeof a.challenger === "object" ? a.challenger : null;
  const info = index.file && typeof index.file === "object" ? index.file : null;
  const file = inTest ? (q.file && typeof q.file === "object" ? q.file : null) : { rows: arr(q.rows) };
  const rows = arr(file && file.rows);
  const keyRows = rows.length ? [] : arr(file && file.key_in_rows).filter((r) => num(r) !== null);
  const owner = Boolean(ch && (ch.role === "winner" || (info && ch.uid === info.uid)));
  const showFile = (rows.length > 0 || keyRows.length > 0) && (!inTest || owner);
  const d = str(q.d);
  const samples = Math.max(1, num(index.samples) || d.length || 2);
  const lanes = [{ id: "def" }];
  if (inTest && ch) lanes.push({ id: "ch" });
  if (showFile) lanes.push({ id: "file" });
  return { round, qid, inTest, q, index, ch, info, file, rows, keyRows, d, samples, lanes, key: str(q.key) };
}

const viewKey = (a, p) => [p.round, p.qid ?? `text:${str(p.q.text).slice(0, 80)}`, p.inTest, p.ch ? p.ch.uid : "-"].join("|");

function normState(s, p) {
  const st = s && typeof s === "object" ? s : {};
  const sample = Math.min(p.samples - 1, Math.max(0, Math.floor(num(st.sample) ?? 0)));
  const n = p.rows.length || p.keyRows.length;
  const row = n ? Math.min(n - 1, Math.max(0, Math.floor(num(st.row) ?? 0))) : 0;
  return { sample, row, think: Boolean(st.think), find: str(st.find).trim() };
}

/* ================================================================ the view of one open row */

class View {
  constructor(host, a) {
    this.host = host;
    this.ctl = typeof AbortController === "function" ? new AbortController() : null;
    this.dead = false;
    this.card = undefined; // undefined: loading; null: none
    this.focus = null;
    this.items = new Map(); // lane id -> { key, status, item, path, error }
    this.thinks = new Map(); // lane id -> { key, job, box, marks }: the open thinking, drawn once per text
    this.sols = new Map(); // lane id -> { key, node, job }: the written solution, drawn once per text
    this.set(a);
    this.build();
  }

  set(a) {
    this.a = a;
    this.p = planOf(a);
    this.st = normState(a.state, this.p);
    this.onState = typeof a.onState === "function" ? a.onState : () => {};
    this.vkey = viewKey(a, this.p);
  }

  same(a) {
    const p = planOf(a);
    return viewKey(a, p) === this.vkey && a.index === this.a.index && a.core === this.a.core && a.now === this.a.now;
  }

  ask(patch) {
    if (this.dead) return;
    try {
      this.onState(patch);
    } catch (err) {
      console.error(err);
    }
  }

  /* ---------------------------------------------------------------- the skeleton */

  build() {
    const p = this.p;
    const n = p.lanes.length;
    this.root = el("div", { class: "lx", "data-lanes": String(n) });
    this.root.style.setProperty("--lx-n", String(Math.max(2, n)));
    this.headEl = el("div", { class: "lx-head" });
    this.stripEl = el("div", { class: "lx-strip", role: "group", "aria-label": "Answers" });
    this.lanesEl = el("div", { class: "lx-lanes" });
    this.lanes = p.lanes.map((l) => this.laneSkeleton(l.id));
    this.lanesEl.append(...this.lanes.map((l) => l.el));
    this.root.append(this.headEl, this.stripEl, this.lanesEl);
    this.host.replaceChildren(this.root);
    if (!this.focus) this.focus = lastFocus && p.lanes.some((l) => l.id === lastFocus) ? lastFocus : p.lanes.some((l) => l.id === "ch") ? "ch" : "def";
    this.drawHead();
    for (const l of this.lanes) this.drawLane(l);
    this.drawStrip();
    this.applyFocus();
    this.remark();
    this.loadAll();
    if (typeof ResizeObserver === "function") {
      let w = 0;
      this.ro = new ResizeObserver((es) => {
        const nw = Math.round(es[0].contentRect.width);
        if (nw === w) return;
        w = nw;
        this.fitSoon();
      });
      this.ro.observe(this.lanesEl);
    }
    if (!mathsReady()) loadMaths().then((ok) => ok && !this.dead && this.upgradeMaths());
    if (p.qid) {
      loadCard(p.qid).then((c) => {
        if (this.dead) return;
        this.card = c;
        this.drawHead();
        if (!p.inTest) this.drawLane(this.lane("def"));
        this.drawStrip();
        this.remark();
      });
    } else this.card = null;
  }

  laneSkeleton(id) {
    const bands = {};
    const box = el("section", { class: `lx-lane lx-lane-${id}`, "data-lane": id, "aria-label": id === "def" ? "Defending model" : id === "ch" ? "Challenger" : "Training file" });
    for (const b of BANDS) {
      bands[b] = el("div", { class: `lx-b lx-b-${b}` });
      box.append(bands[b]);
    }
    return { id, el: box, bands };
  }

  lane(id) {
    return this.lanes.find((l) => l.id === id) || null;
  }

  /** after KaTeX arrives (once per page): every part that holds maths is drawn again */
  upgradeMaths() {
    this.drawHead();
    this.sols.clear();
    for (const t of this.thinks.values()) if (t.job) t.job.cancel();
    this.thinks.clear();
    for (const l of this.lanes) this.drawLane(l);
    this.drawStrip();
    this.remark();
  }

  /* ---------------------------------------------------------------- updates */

  update(a) {
    const before = this.st;
    this.set(a);
    const st = this.st;
    if (st.sample !== before.sample) {
      this.drawLane(this.lane("def"));
      this.loadLane(this.lane("def"));
    }
    if (st.row !== before.row && this.lane("file")) {
      this.drawLane(this.lane("file"));
      this.loadLane(this.lane("file"));
    }
    if (st.think !== before.think) for (const l of this.lanes) keepFocus(l.bands.fold, () => this.drawFold(l));
    if (st.find !== before.find) for (const l of this.lanes) this.drawFold(l, { countOnly: true });
    if (st.sample !== before.sample || st.row !== before.row) keepFocus(this.stripEl, () => this.drawStrip());
    if (st.sample !== before.sample || st.row !== before.row || st.find !== before.find) this.remark();
  }

  /** once the frame is laid out: every inline formula wider than its line scrolls on a line of its own */
  fitSoon() {
    if (this.fitting || this.dead) return;
    this.fitting = true;
    requestAnimationFrame(() => {
      this.fitting = false;
      if (this.dead) return;
      fitWide(this.qtextEl);
      for (const s of this.sols.values()) if (s.node) fitWide(s.node);
    });
  }

  dispose() {
    this.dead = true;
    if (this.ro) this.ro.disconnect();
    if (this.ctl) this.ctl.abort();
    for (const t of this.thinks.values()) if (t.job) t.job.cancel();
    for (const s of this.sols.values()) if (s.job) s.job.cancel();
    this.thinks.clear();
    this.sols.clear();
  }

  /* ---------------------------------------------------------------- the head: the question and its facts */

  drawHead() {
    const p = this.p;
    const ctx = this.a.ctx;
    const card = this.card || null;
    const core = this.a.core || {};
    const labels = (core.meta && core.meta.group_labels) || {};
    const group = p.q.group || (card && card.group) || null;
    const idLine = el(
      "div",
      { class: "lx-qid" },
      p.qid ? el("a", { class: "mono", href: questionHref(ctx, p.qid) }, p.qid) : el("span", {}, "a prompt that is not a pool question"),
      group ? el("span", {}, labels[group] || String(group).replace(/[_-]+/g, " ")) : null
    );
    const full = card && typeof card.text === "string" && card.text ? card.text : null;
    const text = full || str(p.q.text);
    const cut = !full && text.length >= 160;
    const qtext = rich(text);
    qtext.classList.add("lx-qtext");
    if (cut) qtext.append(el("p", { class: "lx-cut" }, this.card === undefined ? "Loading the rest of the question" : "The rest of the question is not stored here."));
    this.qtextEl = qtext;
    const left = el("div", { class: "lx-q" }, idLine, qtext, this.legend());
    this.headEl.replaceChildren(left, this.facts());
    this.fitSoon();
  }

  legend() {
    this.legendEl = el("p", { class: "lx-legend" });
    this.fillLegend();
    return this.legendEl;
  }

  fillLegend() {
    if (!this.legendEl) return;
    const ns = this.needles();
    const key = ns.find((x) => x.kind === "key");
    const others = ns.filter((x, i) => x.kind === "answer" && !ns.slice(0, i).some((y) => y.kind === "answer" && sameAnswer(y.text, x.text)));
    const find = ns.find((x) => x.kind === "find");
    const items = [];
    const sw = (kind, text) => {
      const t = kind === "find" ? text : cleanAnswer(text);
      const plain = t.length <= 14 && (kind === "find" || !/[\\^_{}$]/.test(t));
      return el("mark", { class: `rx-n rx-n-${kind} lx-sw${plain ? "" : " lx-sw-blank"}`, "aria-hidden": plain ? null : "true" }, plain ? t : "\u00a0");
    };
    const texts = this.lanes.some((l) => this.now(l.id).keep === "full"); // marks in the lanes need a text to sit in
    if (key && texts) items.push(el("span", {}, sw("key", key.text), " the key"));
    if (others.length && texts) items.push(el("span", {}, sw("answer", others[0].text), others.length > 1 ? " the other final answers" : " another final answer"));
    if (find) items.push(el("span", {}, sw("find", find.text), " Find"));
    this.legendEl.replaceChildren(...(items.length ? [el("span", { class: "lx-legend-l" }, "Marked in the text"), ...items] : []));
    this.legendEl.hidden = !items.length;
  }

  facts() {
    const p = this.p;
    const ctx = this.a.ctx;
    const now = this.a.now && typeof this.a.now === "object" ? this.a.now : {};
    const card = this.card || null;
    const rows = [];
    const fact = (label, ...value) => rows.push(el("div", { class: "lx-fact" }, el("dt", {}, label), el("dd", {}, ...value)));
    const key = (card && str(card.key)) || p.key;
    fact("Key", key ? answerNode(key) : el("span", { class: "lx-quiet" }, "none"));
    // key status: removed as broken, else the judges' ruling (or "not checked yet"), else in use. A question removed as
    // broken that the judges also ruled on gets the ruling on a row of its own, so two sources never read as one label.
    const broken = p.qid && now.broken && typeof now.broken === "object" ? now.broken[p.qid] : null;
    const chk = checkOf(this.a.core, p.qid);
    // a wrong key or an unclear question is an open problem only while the question is still in use: once it has been
    // removed as broken, the judges' ruling is a plain fact beside the removal
    const fault = chk && (chk.list === "wrong" || chk.list === "unclear");
    const ruling = chk && chk.label ? (fault && !broken ? stateMark("open", chk.label) : el("span", {}, chk.label)) : null;
    if (broken) {
      fact("Key status", `removed as broken: ${broken}`);
      if (ruling) fact("Judges", ruling);
    } else fact("Key status", ruling || "in use");
    // the defending model's record on the question before this round
    const before = arr(p.q.before);
    if (p.inTest && before.length === 2 && num(before[1]) > 0) fact("Defending model before this round", `passed ${fmtInt(before[0])} of ${fmtInt(before[1])}`);
    else if (p.inTest) fact("Defending model before this round", "not drawn before");
    if (p.inTest && num(p.q.tried_before) > 0) fact("Any model before", ((cl, dp, dn) => `${num(p.q.passed_before) ?? 0} of ${p.q.tried_before} before → ${cl === "P" || dp > 0 ? "passed" : "not passed"} now (${p.ch ? `challenger ${cl === "P" ? 1 : 0} of ${cl && "PFC".includes(cl) ? 1 : 0}, ` : ""}defending model ${dp} of ${dn})`)(p.ch && typeof p.ch.letters === "string" && num(p.q.pos) !== null ? p.ch.letters[p.q.pos] || "" : "", [...p.d].filter((l) => l === "P").length, [...p.d].filter((l) => "PFC".includes(l)).length));
    if (p.inTest && num(p.q.trained_before) > 0) fact("Trained on before", `${["", "once", "twice", "three times", "four times", "five times", "six times", "seven times", "eight times", "nine times"][p.q.trained_before] || `${p.q.trained_before} times`}, ${num(p.q.trained_last) !== null && num(p.round) !== null ? `last in round ${p.q.trained_last} (${p.round - p.q.trained_last} ${p.round - p.q.trained_last === 1 ? "round" : "rounds"} before)` : `by ${p.q.trained_before === 1 ? "a file" : "files"} merged before this round`}`);
    // the rounds whose crowned file trained on it
    const by = card ? arr(card.trained_by).filter((r) => num(r) !== null) : null;
    const meta = (this.a.core && this.a.core.meta) || {};
    const span = num(meta.window_start) !== null && num(meta.latest_round) !== null ? ` (rounds ${meta.window_start}–${meta.latest_round})` : "";
    if (by && by.length) fact("In crowned training files", ...by.flatMap((r, i) => [i ? (i === by.length - 1 ? " and " : ", ") : "", el("a", { href: roundHref(ctx, r) }, `round ${r}`)]));
    else if (by) fact("In crowned training files", el("span", { class: "lx-quiet" }, `Not in any crowned training file${span}. Losing entries’ files aren’t public.`));
    else if (this.card === undefined && p.qid) fact("In crowned training files", el("span", { class: "lx-quiet" }, p.rows.length ? `round ${p.round}, and loading` : "Loading"));
    const topic = this.topic();
    if (topic) fact("Topic", topic);
    return el("dl", { class: "lx-facts" }, ...rows);
  }

  topic() {
    const t = this.a.now && this.a.now.topics;
    if (!t || !this.p.qid || !t.q || typeof t.q !== "object") return null;
    const i = t.q[this.p.qid];
    const id = num(i) !== null ? arr(t.order)[i] : null;
    return id ? (t.labels && t.labels[id]) || String(id).replace(/_/g, " ") : null;
  }

  /** [passes, answers] of the defending model on the question in rounds before this one, from the question's card */
  cardBefore() {
    const card = this.card;
    if (!card) return null;
    let p = 0;
    let n = 0;
    for (const r of arr(card.rounds)) {
      if (!(num(r.round) < this.p.round)) continue;
      for (const c of str(r.head)) {
        if (c === "-") continue;
        n++;
        if (c === "P") p++;
      }
    }
    return n ? [p, n] : [];
  }

  /* ---------------------------------------------------------------- what each lane shows now */

  /** the facts of a lane in the current state: who, what is kept, the result, the final answer, length, flags, paths */
  now(id) {
    const p = this.p;
    const st = this.st;
    const idx = p.index;
    const round = p.round;
    if (id === "def") {
      const s = st.sample;
      const keep = p.inTest ? idx.defender_text || "none" : "none";
      const da = arr(p.q.da)[s] || null;
      const paths = keep === "full" && p.qid && hasHead(round) !== false ? [headPath(round, p.qid, s)] : [];
      const letter = p.d[s] || "";
      const status = statusOf(this.a.core, { qid: p.qid, round, role: "defender", sample: s, outcome: letter, answer: da ? da.a ?? null : null, differs: Boolean(da && da.differs), looksRight: Boolean(da && da.looks_right) });
      return { id, keep, letter, status, answer: da ? da.a : null, chars: da ? da.chars : 0, flags: flagsOf(da, letter, status), paths, who: "the defending model", label: `Defending model, ${nth(s)}` };
    }
    if (id === "ch") {
      const ch = p.ch;
      const keep = ch.text || "none";
      const ca = (p.q.ca && (p.q.ca[String(ch.uid)] || p.q.ca[ch.uid])) || null;
      const letter = num(p.q.pos) !== null ? str(ch.letters)[p.q.pos] || "" : "";
      const paths = [];
      if (keep === "full" && p.qid) {
        if (ch.role === "winner" && hasWinner(round) !== false) paths.push(winnerPath(round, p.qid));
        if (hasEntry(round, ch.uid) !== false) paths.push(entryPath(round, ch.uid, p.qid));
      }
      const status = statusOf(this.a.core, { qid: p.qid, round, role: ch.role === "winner" ? "winner" : "entry", uid: ch.uid, outcome: letter, answer: ca ? ca.a ?? null : null, differs: Boolean(ca && ca.differs), looksRight: Boolean(ca && ca.looks_right) });
      return { id, keep, letter, status, answer: ca ? ca.a : null, chars: ca ? ca.chars : 0, flags: flagsOf(ca, letter, status), paths, who: roleName(ch.role, ch.uid), label: roleName(ch.role, ch.uid) };
    }
    // the training file: one of the question's rows, or one of the rows that hold its key
    const keep = p.info && p.info.full ? "full" : "final";
    if (p.rows.length) {
      const tr = p.rows[st.row] || p.rows[0];
      const paths = keep === "full" && num(tr.row) !== null ? this.rowPaths(tr.row) : [];
      return { id, keep, tr, answer: tr.a ?? null, chars: tr.chars, flags: rowFlags(tr, p.inTest), paths, who: "the training row", label: rowLabels(p.rows)[st.row] || "row" };
    }
    const row = p.keyRows[st.row] ?? p.keyRows[0];
    const info = fileRows(idx).get(row) || null;
    const paths = keep === "full" ? this.rowPaths(row) : [];
    return { id, keep, passage: true, rowNo: row, info, answer: null, chars: info ? info.tr.chars : 0, flags: [], paths, who: "the training row", label: `Key in ${plural(p.keyRows.length, "row")}` };
  }

  /** where a training row's full text is: the winner's file's in data/full (when the full-text index does not rule it out) */
  rowPaths(row) {
    const p = this.p;
    return hasTrain(p.round) !== false ? [trainPath(p.round, row)] : [];
  }

  /* ---------------------------------------------------------------- loading */

  loadAll() {
    loadFullIndex().then(() => {
      if (this.dead) return;
      for (const l of this.lanes) this.loadLane(l);
      this.prefetch();
    });
  }

  /** load the text the lane shows now (cached items come back at once) */
  loadLane(l) {
    if (!l || this.dead) return;
    const nw = this.now(l.id);
    const key = nw.paths.join("|");
    const had = this.items.get(l.id);
    if (had && had.key === key && had.status !== "idle") return;
    if (!nw.paths.length) {
      this.items.set(l.id, { key, status: nw.keep === "full" ? "missing" : "none" });
      this.drawLane(l);
      return;
    }
    for (const path of nw.paths) {
      const hit = cachedItem(path);
      if (hit) {
        this.items.set(l.id, { key, status: "ok", item: hit, path });
        this.drawLane(l);
        this.remark();
        return;
      }
    }
    const rec = { key, status: "loading" };
    this.items.set(l.id, rec);
    this.drawLane(l);
    const signal = this.ctl ? this.ctl.signal : undefined;
    const tryPath = (i) => {
      if (i >= nw.paths.length) return Promise.reject(Object.assign(new Error("missing"), { code: "missing" }));
      return fetchItem(nw.paths[i], { signal }).then(
        (item) => ({ item, path: nw.paths[i] }),
        (err) => (err && err.code === "missing" ? tryPath(i + 1) : Promise.reject(err))
      );
    };
    tryPath(0).then(
      ({ item, path }) => {
        if (this.dead || this.items.get(l.id) !== rec) return;
        Object.assign(rec, { status: "ok", item, path });
        this.drawLane(l);
        this.drawStrip();
        this.remark();
      },
      (err) => {
        if (this.dead || this.items.get(l.id) !== rec || (err && err.code === "aborted")) return;
        Object.assign(rec, { status: err && err.code === "missing" ? "missing" : "error", error: err });
        this.drawLane(l);
      }
    );
  }

  /** the defending model's other answer and the other training row, so a switch shows them at once */
  prefetch() {
    const p = this.p;
    const signal = this.ctl ? this.ctl.signal : undefined;
    const later = [];
    if (p.inTest && p.qid && (p.index.defender_text || "none") === "full" && hasHead(p.round) !== false) for (let s = 0; s < p.samples; s++) if (s !== this.st.sample) later.push(headPath(p.round, p.qid, s));
    if (this.lane("file") && p.info && p.info.full) {
      const all = p.rows.length ? p.rows.map((r) => r.row) : p.keyRows;
      all.slice(0, 3).forEach((r, i) => i !== this.st.row && num(r) !== null && later.push(...this.rowPaths(r)));
    }
    for (const path of later) fetchItem(path, { signal }).catch(() => {});
  }

  /** the loaded text of what the lane shows now (null while another answer's text is still the one in hand) */
  item(id, nw = this.now(id)) {
    const r = this.items.get(id);
    return r && r.status === "ok" && r.key === nw.paths.join("|") ? r.item : null;
  }

  /* ---------------------------------------------------------------- drawing a lane */

  drawLane(l) {
    if (!l) return;
    try {
      const nw = this.now(l.id);
      const rec = this.items.get(l.id) || { status: nw.paths.length ? "idle" : nw.keep === "full" ? "missing" : "none" };
      keepFocus(l.bands.head, () => this.drawLaneHead(l, nw));
      this.drawAnswer(l, nw, rec);
      this.drawMeta(l, nw, rec);
      keepFocus(l.bands.note, () => this.drawNote(l, nw, rec));
      keepFocus(l.bands.fold, () => this.drawFold(l));
      this.drawSolution(l, nw, rec);
    } catch (err) {
      console.error(err);
      l.bands.sol.replaceChildren(line("lx-quiet", "This lane could not be drawn."));
    }
  }

  drawLaneHead(l, nw) {
    const p = this.p;
    const b = l.bands.head;
    if (l.id === "def") {
      const top = el("div", { class: "lx-ht" }, roleTag("defender", "Defending model"));
      if (p.inTest && p.samples > 1 && (p.index.defender_text || "none") !== "none") {
        top.append(seg(Array.from({ length: p.samples }, (_, i) => ({ value: i, label: nth(i) })), this.st.sample, (v) => this.ask({ sample: Number(v) }), { label: "Answer of the defending model" }));
      }
      const both = p.inTest && p.d ? joinDots([...p.d].map((c, i) => `${nth(i)} ${resultWord(c) || "not known"}`)) : "";
      b.replaceChildren(top, line("lx-sub", p.inTest ? both : "not in this test"));
      return;
    }
    if (l.id === "ch") {
      const ch = p.ch;
      const what = ch.role === "winner" ? "crowned in this round" : ch.best ? "the best entry of this round" : ch.flagged ? "flagged for its drift" : "an entry of this round";
      b.replaceChildren(el("div", { class: "lx-ht" }, roleTag("challenger", roleName(ch.role, ch.uid))), line("lx-sub", what));
      return;
    }
    const top = el("div", { class: "lx-ht" }, el("span", { class: "lx-ttl" }, p.ch && p.ch.role !== "winner" ? "The winner" + AP + "s training file" : "Its training file"));
    let sub = "";
    if (p.rows.length) {
      const labels = rowLabels(p.rows);
      if (p.rows.length === 2 && labels[0] !== "row 1 of 2") top.append(seg(labels.map((x, i) => ({ value: i, label: x })), this.st.row, (v) => this.ask({ row: Number(v) }), { label: "Training row" }));
      else if (p.rows.length > 1) top.append(this.stepper(p.rows.length));
      sub = p.rows.length === 1 ? "one row on this question" : `${fmtInt(p.rows.length)} rows on this question`;
    } else sub = `Its key is in ${plural(p.keyRows.length, "row")} of the file`;
    b.replaceChildren(top, line("lx-sub", sub));
  }

  stepper(n) {
    const i = this.st.row;
    const prev = el("button", { type: "button", class: "lx-step", "data-key": "prev", "aria-label": "Previous row", disabled: i <= 0 }, "‹");
    const next = el("button", { type: "button", class: "lx-step", "data-key": "next", "aria-label": "Next row", disabled: i >= n - 1 }, "›");
    prev.addEventListener("click", () => this.ask({ row: Math.max(0, i - 1) }));
    next.addEventListener("click", () => this.ask({ row: Math.min(n - 1, i + 1) }));
    return el("span", { class: "lx-stepper" }, prev, el("span", { class: "lx-step-t" }, `row ${i + 1} of ${n}`), next);
  }

  /** the final answer: the index's, else the loaded item's */
  finalOf(nw) {
    if (str(nw.answer)) return nw.answer;
    const it = this.item(nw.id, nw);
    if (it && str(it.extracted)) return cleanAnswer(it.extracted);
    return null;
  }

  drawAnswer(l, nw, rec) {
    const p = this.p;
    const b = l.bands.ans;
    if (l.id === "def" && !p.inTest) {
      const bf = this.cardBefore();
      const t = bf && bf.length === 2 ? `Defending model before this round: passed ${fmtInt(bf[0])} of ${fmtInt(bf[1])}` : this.card === undefined ? "" : "Not drawn before this round";
      b.replaceChildren(...(t ? [line("lx-before", t)] : []));
      return;
    }
    if (nw.passage) {
      b.replaceChildren(el("div", { class: "lx-big" }, p.key ? answerNode(p.key) : null, el("span", { class: "lx-res" }, `its key, in ${plural(p.keyRows.length, "row")}`)));
      return;
    }
    if (l.id === "file") {
      const tr = nw.tr;
      const a = str(tr.a);
      b.replaceChildren(el("div", { class: "lx-big" }, a ? answerNode(a) : el("span", { class: "lx-noans" }, "no final answer"), el("span", { class: "lx-res" }, joinDots([rewardWord(tr), matchWord(tr)]))));
      return;
    }
    const final = nw.keep === "none" ? null : this.finalOf(nw);
    const res = resultEl(nw.letter, { big: !final, status: nw.status });
    const kids = [];
    if (final) kids.push(answerNode(final));
    if (res) kids.push(res);
    if (!final && nw.keep !== "none" && nw.letter !== "C" && rec.status === "ok") kids.push(el("span", { class: "lx-noans" }, "no final answer"));
    const st = nw.status;
    const judge = st && typeof st.judge === "string" && st.judge ? st.judge : "";
    const out = [el("div", { class: "lx-big" }, ...kids)];
    if (judge) out.push(el("p", { class: "lx-judge" }, st.state === "open" ? stateMark("open", judge) : judge));
    b.replaceChildren(...out);
  }

  drawMeta(l, nw, rec) {
    const b = l.bands.meta;
    const it = rec.status === "ok" ? rec.item : null;
    if (l.id === "def" && !this.p.inTest) {
      b.replaceChildren();
      return;
    }
    if (nw.passage) {
      const info = nw.info;
      const own = info && info.qid ? `trains on ${info.qid}` : "";
      b.replaceChildren(line("lx-meta", joinDots([`row ${fmtInt(nw.rowNo)}`, own, info ? rewardWord(info.tr) : "", chars(info ? info.tr.chars : it ? cpLength(it.text) : 0)])));
      return;
    }
    let n = num(nw.chars) || 0;
    if (!n && it) n = num(it.chars) || cpLength(it.text);
    const parts = [l.id === "file" ? `row ${fmtInt(nw.tr.row)}` : "", nw.keep === "none" ? "" : chars(n), ...nw.flags];
    const meta = line("lx-meta");
    parts.filter(Boolean).forEach((x, i) => {
      if (i) meta.append(" · ");
      meta.append(STATE_TITLE[x] ? el("span", { title: STATE_TITLE[x] }, x) : x);
    });
    b.replaceChildren(meta);
  }

  drawNote(l, nw) {
    const p = this.p;
    const b = l.bands.note;
    if (nw.passage && p.keyRows.length > 1) {
      const box = el("div", { class: "lx-rows", role: "group", "aria-label": "Rows that hold its key" });
      p.keyRows.forEach((row, i) => {
        const btn = el("button", { type: "button", class: "lx-chip", "data-key": `row${i}`, "aria-pressed": String(i === this.st.row) }, `row ${fmtInt(row)}`);
        btn.addEventListener("click", () => i !== this.st.row && this.ask({ row: i }));
        box.append(btn);
      });
      b.replaceChildren(box);
      return;
    }
    if (l.id === "ch" && p.file && p.rows.length && this.lane("file")) {
      const sc = num(p.file.share_challenger);
      const sd = num(p.file.share_defender);
      if (sc !== null) {
        const t = `Longest passage shared with its training rows: ${fmtInt(sc)} characters.` + (sd !== null ? ` The defending model${AP}s answers share ${fmtInt(sd)}.` : "");
        b.replaceChildren(el("p", { class: "lx-note", title: "The defending model never trained on these rows, so its figure is what sampling from the same model shares by itself; a challenger figure well above it means passages were copied." }, t));
        return;
      }
    }
    if (l.id === "file" && !nw.passage) {
      const held = arr(p.info && p.info.holds && p.info.holds[String(nw.tr.row)]).filter((x) => x !== p.qid);
      if (held.length) {
        const ctx = this.a.ctx;
        const shown = held.slice(0, HOLDS_SHOWN);
        const note = el("p", { class: "lx-note" }, `Holds the keys of ${plural(held.length, "other test question")}: `);
        shown.forEach((id, i) => {
          if (i) note.append(", ");
          note.append(el("a", { class: "mono", href: roundQHref(ctx, p.round, id) }, id));
        });
        if (held.length > shown.length) note.append(` and ${fmtInt(held.length - shown.length)} more`);
        note.append(".");
        b.replaceChildren(note);
        return;
      }
    }
    b.replaceChildren();
  }

  /* ---------------------------------------------------------------- the thinking */

  parts(item) {
    if (!item) return null;
    if (!item.__lxParts) Object.defineProperty(item, "__lxParts", { value: splitThink(item.text), enumerable: false });
    return item.__lxParts;
  }

  drawFold(l, { countOnly = false } = {}) {
    if (!l) return;
    const b = l.bands.fold;
    const nw = this.now(l.id);
    const rec = this.items.get(l.id);
    if (nw.keep !== "full" || (l.id === "def" && !this.p.inTest)) {
      this.closeThink(l);
      b.replaceChildren();
      return;
    }
    if (!rec || rec.status === "loading" || rec.status === "idle") {
      b.replaceChildren(el("div", { class: "lx-fold" }, el("span", { class: "lx-fold-t lx-quiet" }, "Thinking"), el("span", { class: "lx-quiet" }, "Loading")));
      return;
    }
    const it = rec.status === "ok" ? rec.item : null;
    const pr = this.parts(it);
    if (!pr || !pr.think) {
      this.closeThink(l);
      b.replaceChildren();
      return;
    }
    const [s, e] = pr.think;
    const label = el("span", { class: "lx-fold-t" }, `Thinking, ${fmtInt(cpLength(it.text.slice(s, e)))} characters`, pr.closed ? "" : ", never closed");
    const find = this.st.find;
    if (find.length >= 2) {
      const n = countIn(it.text, s, e, { text: find, kind: "find" });
      label.append(el("span", { class: "lx-quiet" }, n ? ` · ${find} ${n === 1 ? "once" : `${fmtInt(n)} times`}` : ` · ${find}: not found`));
    }
    const open = this.st.think;
    const btn = el("button", { type: "button", class: "lx-fold-b", "data-key": "fold", "aria-expanded": String(open) }, open ? "close" : "open");
    btn.addEventListener("click", () => this.ask({ think: !open }));
    const head = el("div", { class: "lx-fold" }, label, btn);
    if (countOnly && b.firstChild) {
      b.firstChild.replaceWith(head);
      return;
    }
    if (!open) {
      this.closeThink(l);
      b.replaceChildren(head);
      return;
    }
    const tk = `${rec.path}`;
    let t = this.thinks.get(l.id);
    if (!t || t.key !== tk) {
      if (t && t.job) t.job.cancel();
      const job = progressive(it.text, { from: s, to: e, ranges: this.rangesFor(l.id, it), needles: this.needles(), skippable: true });
      const box = el("div", { class: "lx-think", tabindex: "0", role: "region", "aria-label": `Thinking of ${nw.label}`, "data-own-keys": "1" }, job.node);
      box.addEventListener("scroll", () => this.onThinkScroll(box), { passive: true });
      box.addEventListener("keydown", (ev) => {
        if (["ArrowUp", "ArrowDown", "PageUp", "PageDown", "Home", "End", " "].includes(ev.key) && ev.target === box) ev.stopPropagation();
      });
      t = { key: tk, job, box, marks: this.needlesKey() };
      this.thinks.set(l.id, t);
    }
    b.replaceChildren(head, t.box);
  }

  closeThink(l) {
    const t = this.thinks.get(l.id);
    if (t && t.box) t.box.remove();
  }

  /** scrolling one thinking moves the others by the same share of their length */
  onThinkScroll(box) {
    if (box.__lxTarget !== undefined && Math.abs(box.scrollTop - box.__lxTarget) <= 1) return; // a move this module made
    box.__lxTarget = undefined;
    const span = box.scrollHeight - box.clientHeight;
    const share = span > 0 ? box.scrollTop / span : 0;
    for (const t of this.thinks.values()) {
      const o = t.box;
      if (!o || o === box || !o.isConnected) continue;
      const target = Math.round(share * Math.max(0, o.scrollHeight - o.clientHeight));
      if (Math.abs(o.scrollTop - target) > 1) {
        o.__lxTarget = target;
        o.scrollTop = target;
      }
    }
  }

  /* ---------------------------------------------------------------- the written solution */

  drawSolution(l, nw, rec) {
    const b = l.bands.sol;
    const p = this.p;
    if (l.id === "def" && !p.inTest) {
      b.replaceChildren();
      return;
    }
    if (nw.keep === "none") {
      b.replaceChildren(line("lx-kept", l.id === "ch" ? "Only pass or fail is kept for this entry." : l.id === "def" ? `Only pass or fail is kept for the defending model${AP}s answers in this round.` : "Only the facts of this row are kept."));
      return;
    }
    if (nw.keep === "final") {
      b.replaceChildren(line("lx-kept", l.id === "file" ? "The text of this row was not kept." : "The text of this answer was not kept."));
      return;
    }
    const what = l.id === "file" ? "row" : "answer";
    if (rec.status === "missing" || rec.status === "none") {
      b.replaceChildren(line("lx-kept", `The text of this ${what} is not stored.`));
      return;
    }
    if (rec.status === "error") {
      const code = rec.error && rec.error.code;
      b.replaceChildren(line("lx-kept", code === "nodecompress" ? "This browser cannot open the stored text." : code === "parse" || code === "decompress" ? `The stored text of this ${what} could not be read.` : `The text of this ${what} could not be loaded.`));
      return;
    }
    if (rec.status !== "ok") {
      b.replaceChildren(line("lx-quiet lx-loading", "Loading"));
      return;
    }
    const it = rec.item;
    const key = `${rec.path}|${nw.passage ? "passage" : "sol"}`;
    const had = this.sols.get(l.id);
    if (had && had.key === key && had.node) {
      if (b.firstChild !== had.node || b.childNodes.length !== 1) b.replaceChildren(had.node);
      return;
    }
    if (had && had.job) had.job.cancel();
    const node = nw.passage ? this.passageNode(it, nw) : this.solutionNode(l, it, nw);
    this.sols.set(l.id, { key, node: node.node, job: node.job || null });
    b.replaceChildren(node.node);
    this.fitSoon();
    if (node.job) node.job.done.then(() => this.fitSoon());
  }

  solutionNode(l, it, nw) {
    const pr = this.parts(it);
    const text = it.text;
    const ranges = this.rangesFor(l.id, it);
    const letter = nw.letter || str(it.outcome);
    if (pr.sol) {
      const [s, e] = pr.sol;
      const box = el("div", { class: "lx-sol" });
      let job = null;
      if (e - s > LONG_SOLUTION) {
        job = progressive(text, { from: s, to: e, ranges, needles: this.needles() });
        box.append(job.node);
      } else box.append(rich(text, { from: s, to: e, ranges }));
      if (letter === "C") box.append(line("lx-kept", "Ran out of length here."));
      return { node: box, job };
    }
    // no written solution: the thinking never closed (it ran out of length); its last lines
    const [ts, te] = pr.think || [0, text.length];
    let from = Math.max(ts, te - TAIL);
    if (from > ts) {
      const nl = text.indexOf("\n", from);
      if (nl > 0 && nl < from + 300 && nl < te) from = nl + 1;
      else {
        const sp = text.indexOf(" ", from);
        if (sp > 0 && sp < from + 60) from = sp + 1;
      }
    }
    const box = el("div", { class: "lx-sol lx-tail" }, line("lx-kept", letter === "C" ? "Ran out of length. Its last lines." : "The thinking never closed. Its last lines."));
    const body = rich(text, { from, to: te, ranges });
    if (from > ts) body.prepend(el("p", { class: "rx-p lx-quiet" }, "…"));
    box.append(body);
    return { node: box };
  }

  /** a row that holds this question's key: the passage with some context, the question's text and key marked */
  passageNode(it, nw) {
    const p = this.p;
    const text = it.text;
    const hit = findPassage(text, p.q.text, p.key);
    const label = line("lx-kept", `Row ${fmtInt(nw.rowNo)}, where its text and key sit`);
    if (!hit) return { node: el("div", { class: "lx-sol" }, label, line("lx-quiet", "The passage could not be found in this row.")) };
    const end = hit.ke > 0 ? hit.ke : hit.qe;
    let from = Math.max(0, hit.qs - EXCERPT / 3);
    const nl = text.lastIndexOf("\n", hit.qs);
    if (nl >= 0 && nl >= hit.qs - EXCERPT) from = nl + 1;
    let to = Math.min(text.length, end + EXCERPT / 3);
    const nl2 = text.indexOf("\n", end);
    if (nl2 > 0 && nl2 <= end + EXCERPT) to = nl2;
    const ranges = [{ s: hit.qs, e: hit.qe, kind: "passage", title: "This question" + AP + "s text in the row" }];
    if (hit.ks >= 0) ranges.push({ s: hit.ks, e: hit.ke, kind: "pkey", title: "Its key, in the row" });
    const body = rich(text, { from, to, ranges });
    if (from > 0) body.prepend(el("p", { class: "rx-p lx-quiet" }, "…"));
    if (to < text.length) body.append(el("p", { class: "rx-p lx-quiet" }, "…"));
    return { node: el("div", { class: "lx-sol lx-passage" }, label, body) };
  }

  /** marks by offset in a text: the other test questions' keys a training row holds, as links; the passage in a key row */
  rangesFor(id, it) {
    if (id !== "file" || !it) return [];
    const p = this.p;
    const nw = this.now("file");
    const out = [];
    if (nw.passage) {
      const hit = findPassage(it.text, p.q.text, p.key);
      if (hit) {
        out.push({ s: hit.qs, e: hit.qe, kind: "passage", title: "This question" + AP + "s text in the row" });
        if (hit.ks >= 0) out.push({ s: hit.ks, e: hit.ke, kind: "pkey", title: "Its key, in the row" });
      }
      return out.sort((a, b) => a.s - b.s);
    }
    const held = arr(p.info && p.info.holds && p.info.holds[String(nw.tr.row)]).filter((x) => x !== p.qid);
    if (!held.length) return out;
    const byId = new Map(arr(p.index.questions).map((q) => [q.qid, q]));
    for (const qid of held) {
      const q = byId.get(qid);
      if (!q) continue;
      const hit = findPassage(it.text, q.text, q.key);
      if (hit && hit.ks >= 0) out.push({ s: hit.ks, e: hit.ke, kind: "hold", href: roundQHref(this.a.ctx, p.round, qid), title: `The key of ${qid}, another question of this test` });
    }
    out.sort((a, b) => a.s - b.s);
    return out.filter((r, i) => i === 0 || r.s >= out[i - 1].e);
  }

  /* ---------------------------------------------------------------- marks */

  needles() {
    const p = this.p;
    const out = [];
    const key = (this.card && str(this.card.key)) || p.key;
    if (key) out.push({ kind: "key", text: key, title: "The key" });
    for (const l of this.lanes) {
      const nw = this.now(l.id);
      if (nw.passage || (l.id === "def" && !p.inTest)) continue;
      const a = nw.keep === "none" ? null : this.finalOf(nw);
      if (a && !(key && sameAnswer(a, key))) out.push({ kind: "answer", text: a, title: `Final answer: ${nw.label}` });
    }
    if (this.st.find.length >= 2) out.push({ kind: "find", text: this.st.find, title: "Find" });
    return out;
  }

  needlesKey() {
    return this.needles()
      .map((n) => `${n.kind}:${n.text}`)
      .join("\u0001");
  }

  /** mark the key, the final answers and Find in the question and in every lane's text */
  remark() {
    if (this.dead) return;
    const ns = this.needles();
    const k = this.needlesKey();
    this.fillLegend();
    if (this.qtextEl) mark(this.qtextEl, ns.filter((n) => n.kind === "find"));
    for (const [id, s] of this.sols) {
      if (s.job) s.job.setNeedles(ns);
      else if (s.node) mark(s.node, ns);
      if (!this.lane(id)) this.sols.delete(id);
    }
    for (const t of this.thinks.values()) {
      if (t.marks === k) continue;
      t.marks = k;
      t.job.setNeedles(ns);
    }
  }

  /* ---------------------------------------------------------------- the answer strip (narrow widths) */

  drawStrip() {
    const p = this.p;
    const lines = [];
    const add = ({ label, answer, result, lane, patch, on, kind }) => {
      const k = `s${lines.length}`;
      const kids = [el("span", { class: "lx-sl" }, kind ? roleTag(kind, label) : label), el("span", { class: "lx-sa" }, answer ? answerNode(answer) : ""), el("span", { class: "lx-sr" }, result || "")];
      if (!lane) {
        lines.push(el("div", { class: "lx-sline lx-skey" }, ...kids));
        return;
      }
      const btn = el("button", { type: "button", class: "lx-sline", "data-key": k, "aria-pressed": String(Boolean(on)) }, ...kids);
      btn.addEventListener("click", () => {
        this.focus = lastFocus = lane;
        this.applyFocus();
        if (patch) this.ask(patch);
        keepFocus(this.stripEl, () => this.drawStrip());
      });
      lines.push(btn);
    };
    const key = (this.card && str(this.card.key)) || p.key;
    add({ label: "Key", answer: key || null });
    const def = this.lane("def");
    if (def && p.inTest) {
      for (let s = 0; s < p.samples; s++) {
        const da = arr(p.q.da)[s] || null;
        let ans = da && str(da.a) ? da.a : null;
        if (!ans && s === this.st.sample) ans = this.finalOf(this.now("def"));
        add({ label: `Defending, ${nth(s)}`, kind: "defender", answer: (p.index.defender_text || "none") === "none" ? null : ans, result: resultWord(p.d[s]), lane: "def", patch: s !== this.st.sample ? { sample: s } : null, on: this.focus === "def" && s === this.st.sample });
      }
    } else if (def) add({ label: "Defending model", kind: "defender", answer: null, result: "not in this test", lane: "def", on: this.focus === "def" });
    if (this.lane("ch")) {
      const nw = this.now("ch");
      add({ label: nw.label, kind: "challenger", answer: nw.keep === "none" ? null : this.finalOf(nw), result: resultWord(nw.letter), lane: "ch", on: this.focus === "ch" });
    }
    if (this.lane("file")) {
      if (p.rows.length) {
        const labels = rowLabels(p.rows);
        const show = p.rows.length <= 3 ? p.rows.map((_, i) => i) : [this.st.row];
        for (const i of show) {
          const tr = p.rows[i];
          const lab = p.rows.length <= 3 ? (labels[i].startsWith("row") ? `Training ${labels[i]}` : `Training, ${labels[i]}`) : `Training row ${i + 1} of ${p.rows.length}`;
          add({ label: lab, answer: str(tr.a) || null, result: matchWord(tr) === "matches the key" ? "matches" : matchWord(tr) === "differs from the key" ? "differs" : "", lane: "file", patch: i !== this.st.row ? { row: i } : null, on: this.focus === "file" && i === this.st.row });
        }
      } else add({ label: `Key in ${plural(p.keyRows.length, "row")}`, answer: null, result: "", lane: "file", on: this.focus === "file" });
    }
    this.stripEl.replaceChildren(...lines);
  }

  applyFocus() {
    if (!this.lanes.some((l) => l.id === this.focus)) this.focus = this.lanes[0] ? this.lanes[0].id : null;
    this.root.dataset.focus = this.focus || "";
    for (const l of this.lanes) l.el.classList.toggle("lx-on", l.id === this.focus);
  }
}

/* ================================================================ the contract */

export function renderOpen(host, args) {
  if (!host) return;
  try {
    const a = args && typeof args === "object" ? args : {};
    if (!a.q || typeof a.q !== "object" || !a.index || typeof a.index !== "object") {
      const had = VIEWS.get(host);
      if (had) had.dispose();
      VIEWS.delete(host);
      host.replaceChildren(el("p", { class: "lx-line lx-quiet" }, "This question is not in the round" + AP + "s index."));
      return;
    }
    const v = VIEWS.get(host);
    if (v && !v.dead && v.root && v.root.parentNode === host && v.same(a)) {
      v.update(a);
      return;
    }
    if (v) v.dispose();
    VIEWS.set(host, new View(host, a));
  } catch (err) {
    console.error(err);
    try {
      host.replaceChildren(el("p", { class: "lx-line lx-quiet" }, "This question could not be drawn."));
    } catch (e) {
      /* nothing more to do */
    }
  }
}

export function disposeOpen(host) {
  if (!host) return;
  const v = VIEWS.get(host);
  if (v) v.dispose();
  VIEWS.delete(host);
}

