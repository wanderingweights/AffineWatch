// qcard.js - the question card: everything the page knows about one question id, and the stored answers to it.
// Shared by the Question section (question.js) and the Examples browser (its fallback when a question has no sampled rows).
//
//   renderQuestionCard(mount, core, id, opts)   fetch data/q/<prefix>/<number>.json (cached) and draw the card into `mount`
//     opts.ctx        the section context (round selection, scrolling, ctx.href for the links to a round's page)
//     opts.onChange   called when the card changes something the hash records (open full text, a round click)
//     opts.note       a line shown above the card
//     opts.round      scroll that round's answers into view (once per opts.token)
//     opts.full       open the newest answer's full text (once per opts.token)
//     opts.token      changes whenever a link asks for opts.round / opts.full anew
//   questionHash(id, extra) / openQuestion(ctx, id, extra)   "#question?id=..." and the click that goes there
//   cardState.math  the shared "render maths" switch
//
// What the card says, top to bottom: the text and the key; the facts (source, topic, state, audit, how often the defending
// model solved it, the crowned files that trained on it); where the model disagrees with the key (the model's common answer,
// whether any model has reached the key, the judges' ruling in the words of readings.keyRuling; or the rolling audit's ruling
// on a question the model agrees with the key on); the rounds it was drawn in; the stored answers, each named by who gave it
// (roles.js: "Defending model, sample 1 of 2", "Winner uid 702", "Entry uid 243") with the marker of ui.roleTag.
// An answer's status words (its result, how a pass stands against the key, the judges' word on that very answer) are
// readings.answerStatus's: one function writes them for every page. A blind spot (the key is right, the model confidently
// wrong) is a good question: it is never marked as a state.
// A link to a round's page is ctx.href({ round, q: id, vs? }): the round with this question open, `vs` the entry compared.
// Two quiet lines among the facts, beside the topic, come from a text classifier and are never a ruling: its screen of the
// question's wording (card.llm_screen) and its reading of one failing answer (card.llm_cause). No state mark, no colour: a judges'
// ruling on the same card is the stronger statement and stays in its own section. A card without them reads as before.
// One more quiet fact row is about every model, not the defending one: how many recorded answers by any model passed, who passed
// first and what became of that pass, in Progress's words: it held (the defending model passed the question again the next time
// it answered it), it did not hold (it failed it then), or it has not been answered again yet (card.tried_all, passed_all,
// first_pass).
//
// Every question id on the page links to #question?id=<id>, so every id opens a card. All text goes in through textContent.

import { el, svgEl, fmtInt, fmtNum, fmtPct, plural } from "./util.js";
import { fullBlock, setFullOpen, isFullOpen } from "./fulltext.js";
import * as roles from "./roles.js";
import { roleTag as roleMark, roleKey as roleKeyLine, stateMark } from "./ui.js";
import * as readings from "./readings.js";

const KATEX_SRC = "vendor/katex.min.js";

export const cardState = { math: false };

const GROUP_SHAPE = { miner: "circle", original: "square", screened: "diamond" };
const OUTCOME_WORD = { P: "Passed", F: "Failed", C: "Ran out of tokens", E: "Error", "-": "Not run" };
const OUTCOME_MARK = { P: "pass", F: "fail", C: "cap", E: "error", "-": "none" };
// the judges' verdict classes in plain words (the audit's, then the ones only a ruling on a suspect key uses)
const AUDIT = {
  ok: "sound",
  ill_posed: "ill-posed",
  multiple_answers: "several valid answers",
  partial_key: "key covers part of the answer",
  wrong_key: "wrong key",
  needs_figure: "needs a figure",
};
const VERDICT_WORD = { ...AUDIT, model_wrong: "key right, model wrong", both_wrong: "key and model both wrong", key_ok: "key right, same answer in another form", disputed: "judges disagree" };
const QUALITY_WORD = { needs_figure: "needs a figure", ambiguous: "ambiguous wording" }; // the classifier's text-quality tags that say something
const JUDGES_NOTE = "Two LLM judges rule independently; a ruling counts when both agree.";

const cards = new Map(); // id -> { status: "loading" | "ok" | "missing" | "error", card?, error? }
const done = new Map(); // id -> last token whose round / full request was carried out
let katexPromise = null;
let katexFailed = false;

/* ------------------------------------------------------------------ links */

export function questionHash(id, extra = {}) {
  const parts = [`id=${encodeURIComponent(id).replace(/%3A/gi, ":").replace(/%2F/gi, "/")}`];
  for (const [k, v] of Object.entries(extra)) if (v !== null && v !== undefined && v !== "") parts.push(`${k}=${encodeURIComponent(String(v))}`);
  return `#question?${parts.join("&")}`;
}

/** An <a href="#question?id=..."> that opens a question's card through the router: this page's Question section, or the
 *  question page. A click with a modifier key is left to the browser (a new tab lands on the question page). */
export function questionLink(ctx, id, text, attrs = {}, extra = {}) {
  const a = el("a", { href: questionHash(id, extra), ...attrs }, text ?? id);
  a.addEventListener("click", (e) => {
    if (!ctx || !ctx.go || e.defaultPrevented || e.button !== 0 || e.metaKey || e.ctrlKey || e.shiftKey || e.altKey) return;
    e.preventDefault();
    ctx.go({ question: id, extra });
  });
  return a;
}

export function openQuestion(ctx, id, extra = {}) {
  if (ctx && ctx.go) ctx.go({ question: id, extra });
  else location.hash = questionHash(id, extra);
}

export function cardPath(id) {
  const i = id.indexOf(":");
  const prefix = i < 0 ? "_" : id.slice(0, i);
  const rest = (i < 0 ? id : id.slice(i + 1)).replace(/\//g, "_");
  return `data/q/${prefix}/${rest}.json`;
}

/* ------------------------------------------------------------------ small helpers */

const lower = (s) => String(s ?? "").toLowerCase();
const num = (x) => (typeof x === "number" && !Number.isNaN(x) ? x : null);
const prettify = (s) => String(s || "").replace(/[_-]+/g, " ").trim();
const capFirst = (s) => (s ? s[0].toUpperCase() + s.slice(1) : s);

function norm(s) {
  if (s === null || s === undefined) return null;
  let t = String(s);
  t = t.replace(/\\boxed\{([\s\S]*)\}/, "$1");
  t = t.replace(/\\left|\\right|\\!|\\,|\\;|\\ /g, "");
  t = t.replace(/\\[dt]frac/g, "\\frac");
  t = t.replace(/\\text\{([^}]*)\}/g, "$1");
  t = t.replace(/\\\(|\\\)|\$/g, "");
  t = t.replace(/\^\\circ|°/g, "");
  t = t.replace(/\s+/g, "").replace(/\.$/, "");
  return t.toLowerCase();
}

function mk(kind) {
  const s = svgEl("svg", { viewBox: "0 0 16 16", class: `qc-mk ${kind}`, "aria-hidden": "true" });
  const st = { fill: "none", stroke: "currentColor", "stroke-width": 1.6, "stroke-linecap": "round", "stroke-linejoin": "round" };
  if (kind === "error") {
    s.append(svgEl("path", { d: "M8 2L14.2 13H1.8Z", ...st }), svgEl("path", { d: "M8 6.4v3", ...st }), svgEl("circle", { cx: 8, cy: 11.4, r: 0.5, fill: "currentColor", stroke: "currentColor" }));
    return s;
  }
  s.append(svgEl("circle", { cx: 8, cy: 8, r: 6.3, ...st }));
  if (kind === "pass" || kind === "match") s.append(svgEl("path", { d: "M5 8.3l2.2 2.2L11 6", ...st }));
  else if (kind === "fail") s.append(svgEl("path", { d: "M5.7 5.7l4.6 4.6M10.3 5.7l-4.6 4.6", ...st }));
  else if (kind === "cap") s.append(svgEl("path", { d: "M5 8h6", ...st }));
  else if (kind === "differs") s.append(svgEl("path", { d: "M5.2 6.3h5.6M5.2 9.7h5.6M9.6 4.6L6.4 11.4", ...st }));
  else s.append(svgEl("path", { d: "M5.5 8h5", ...st, opacity: 0.55 }));
  return s;
}

function groupMark(g) {
  const s = svgEl("svg", { viewBox: "0 0 12 12", class: `qc-gm ${g}`, "aria-hidden": "true" });
  const shape = GROUP_SHAPE[g];
  if (shape === "circle") s.append(svgEl("circle", { cx: 6, cy: 6, r: 4.6, fill: "currentColor" }));
  else if (shape === "square") s.append(svgEl("rect", { x: 1.6, y: 1.6, width: 8.8, height: 8.8, rx: 1.2, fill: "currentColor" }));
  else s.append(svgEl("path", { d: "M6 0.8L11.2 6L6 11.2L0.8 6Z", fill: "currentColor" }));
  return s;
}

/* ------------------------------------------------------------------ KaTeX and text */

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
      katexPromise = null;
      throw err;
    });
  }
  return katexPromise;
}

const MATH_RE = /\$\$([\s\S]+?)\$\$|\\\[([\s\S]+?)\\\]|\\\(([\s\S]+?)\\\)|\$(?!\s)([^$\n]+?)(?<!\s)\$/g;

function mathNode(tex, display, raw) {
  const span = el("span", { class: display ? "qc-math display" : "qc-math", title: raw });
  try {
    window.katex.render(tex, span, { output: "mathml", throwOnError: false, displayMode: display, trust: false, strict: "ignore" });
    if (!span.firstChild) span.textContent = raw;
  } catch (err) {
    span.textContent = raw;
  }
  return span;
}

function inlineNodes(text, math) {
  if (!math || !window.katex) return [document.createTextNode(text)];
  const out = [];
  let last = 0;
  MATH_RE.lastIndex = 0;
  let m;
  while ((m = MATH_RE.exec(text))) {
    if (m.index > last) out.push(document.createTextNode(text.slice(last, m.index)));
    out.push(mathNode(m[1] ?? m[2] ?? m[3] ?? m[4], m[1] !== undefined || m[2] !== undefined, m[0]));
    last = m.index + m[0].length;
  }
  if (last < text.length) out.push(document.createTextNode(text.slice(last)));
  return out;
}

const typeset = (t) => (cardState.math && window.katex && t !== null && t !== undefined && /[\\^_{}]/.test(String(t)) ? el("div", { class: "qc-typeset" }, mathNode(String(t), false, String(t))) : null);

/* ------------------------------------------------------------------ fetching */

function ensureCard(id, done_) {
  const known = cards.get(id);
  if (known) {
    if (known.status === "loading" && done_) known.waiters.push(done_);
    return known;
  }
  const rec = { status: "loading", waiters: done_ ? [done_] : [] };
  cards.set(id, rec);
  fetch(cardPath(id))
    .then(async (res) => {
      if (res.status === 404) rec.status = "missing";
      else if (!res.ok) {
        rec.status = "error";
        rec.error = `${cardPath(id)} returned ${res.status}`;
      } else {
        const data = await res.json();
        if (!data || typeof data.text !== "string") throw new Error("the card file is not in the expected shape");
        rec.card = data;
        rec.status = "ok";
      }
    })
    .catch((err) => {
      rec.status = "error";
      rec.error = String(err && err.message ? err.message : err);
    })
    .finally(() => rec.waiters.forEach((f) => f()));
  return rec;
}

/* ------------------------------------------------------------------ the card */

export function renderQuestionCard(mount, core, id, opts = {}) {
  const c = { mount, core, id, opts };
  mount.__qc = c;
  draw(c);
}

function draw(c) {
  const { mount, id } = c;
  if (mount.__qc !== c) return;
  const rec = ensureCard(id, () => {
    if (mount.__qc === c && mount.isConnected) draw(c);
  });
  if (cardState.math && !window.katex && !katexFailed) {
    const redraw = () => {
      if (mount.__qc === c && mount.isConnected) draw(c);
    };
    loadKatex().then(redraw, redraw);
  }
  const wrap = el("div", { class: "qc", "data-id": id });
  if (c.opts.note) wrap.append(el("p", { class: "qc-note" }, c.opts.note));
  if (rec.status === "loading") {
    wrap.append(el("div", { class: "qc-empty", role: "status" }, el("div", { class: "qc-skel" }, el("i"), el("i"), el("i")), el("div", { class: "qc-empty-t" }, `Loading ${id}`)));
  } else if (rec.status === "missing") {
    wrap.append(el("div", { class: "qc-empty" }, el("div", { class: "qc-empty-t" }, `No card stored for ${id}`), el("p", { class: "qc-empty-p" }, "This id is not in the question files of this build, so there is no text, key or answer to show for it.")));
  } else if (rec.status === "error") {
    const retry = el("button", { class: "qc-btn", type: "button" }, "Try again");
    retry.addEventListener("click", () => {
      cards.delete(id);
      draw(c);
    });
    wrap.append(el("div", { class: "qc-empty" }, el("div", { class: "qc-empty-t" }, `The card for ${id} could not be loaded`), el("p", { class: "qc-empty-p" }, rec.error || ""), retry));
  } else {
    wrap.append(...cardNodes(c, rec.card));
  }
  mount.replaceChildren(wrap);
  if (rec.status === "ok") afterDraw(c, rec.card);
}

function stateWords(card) {
  if (card.state === "in use") return "In use";
  if (card.state === "retired") return "Retired from the pool";
  if (card.state === "withdrawn") {
    const why = card.withdrawn_reason ? `: ${prettify(card.withdrawn_reason)}` : "";
    return `Removed as broken${why}${card.withdrawn_at ? ` (${card.withdrawn_at})` : ""}`;
  }
  if (card.state === "never in the pool") return "Never in the pool";
  return prettify(card.state) || "State not recorded";
}

function auditWords(card) {
  const v = lower(card.audit_verdict);
  if (!v || v === "none") return ["Not audited", ""];
  return [`Audited (two model passes): ${AUDIT[v] || prettify(v)}`, card.audit_reason || ""];
}

function mathToggle(c) {
  const b = el("button", { class: "qc-toggle", type: "button", role: "switch", "aria-checked": String(cardState.math), title: "Show the LaTeX in the question and answers as typeset maths" }, el("span", { class: "qc-sw", "aria-hidden": "true" }), "Render maths");
  b.addEventListener("click", () => {
    cardState.math = !cardState.math;
    const redraw = () => {
      if (c.mount.__qc === c && c.mount.isConnected) draw(c);
    };
    if (cardState.math && !window.katex) loadKatex().then(redraw, redraw);
    if (c.opts.onChange) c.opts.onChange();
    redraw();
  });
  return b;
}

function row(label, ...value) {
  return [el("dt", {}, label), el("dd", {}, ...value)];
}

/* ------------------------------------------------------------------ rounds, topic */

/** The round's row: from the page's round index, else from the build; undefined when the round is not in the data. */
function roundRow(c, round) {
  const ix = c.opts.ctx && c.opts.ctx.ix;
  return ix && ix.rounds ? ix.rounds.get(round) : (c.core.rounds || []).find((x) => x.round === round);
}

/** The uid of the entry a round crowned, or null. */
function winnerOf(c, round) {
  const r = roundRow(c, round);
  return r && num(r.winner_uid) !== null ? r.winner_uid : null;
}

/** A link to a round's page with this question open: ctx.href({ round, q, vs? }), `vs` the entry compared there. Plain text
 *  when the section has no router to ask. */
function roundLink(c, text, round, vs, attrs = {}) {
  const ctx = c.opts.ctx;
  const href = ctx && ctx.href ? ctx.href(num(vs) === null ? { round, q: c.id } : { round, q: c.id, vs }) : null;
  return href ? el("a", { href, ...attrs }, text) : el("span", { class: attrs.class ?? null }, text);
}

/** The topic row's value: "Combinatorics · school level · ambiguous wording (classifier)"; null when the question is untagged. */
function topicNodes(core, t) {
  if (!t || !t.topic) return null;
  const labels = (core.judge && core.judge.topics && core.judge.topics.labels) || {};
  const bits = [labels[t.topic] || capFirst(prettify(t.topic))];
  if (t.difficulty) bits.push(`${t.difficulty} level`);
  if (QUALITY_WORD[t.quality]) bits.push(QUALITY_WORD[t.quality]);
  const sure = num(t.topic_p) !== null ? `${fmtPct(t.topic_p, 0)} sure of the topic` : "";
  return [el("span", { title: [sure, t.model].filter(Boolean).join("; ") || null }, bits.join(" · ")), el("span", { class: "qc-dim" }, " (classifier)")];
}

/* ------------------------------------------------------------------ the text classifier's two lines */

const SCREEN_TITLE = "A text classifier's screen of the question's wording. A flag is not a ruling.";
const CAUSE_TITLE = "A text classifier's reading of one answer the model failed. It is not a ruling.";
const SCREEN_THRESHOLD = 0.8; // a flag counts at this probability when the build does not say (core.judge.screen.threshold)
// the screen's five yes-or-no flags in plain words (what the classifier is asked for each, affinewatch/judge/jevscan.py);
// three of them are the audit's own words
const SCREEN_WORD = { unclear: "unclear as written", needs_figure: AUDIT.needs_figure, multiple_answers: AUDIT.multiple_answers, partial_key: AUDIT.partial_key, proof_style: "asks for a proof" };

/** A probability to two decimals; one under the flag threshold never reads as the threshold itself (0.799 is 0.79, not 0.80). */
function probText(p, cut) {
  const r = Math.round(p * 100) / 100;
  return (p < cut && r >= cut ? Math.floor(p * 100) / 100 : r).toFixed(2);
}

/** The screen line's value: the flags at or above the threshold first, in ink, each with its probability, then the others
 *  dimmed; "no flag" when none reaches it. null when the card has no screen. */
function screenNodes(core, screen) {
  if (!screen || typeof screen !== "object" || Array.isArray(screen)) return null;
  const flags = Object.entries(screen).filter(([, p]) => num(p) !== null);
  if (!flags.length) return null;
  const cut = num(core.judge && core.judge.screen && core.judge.screen.threshold) ?? SCREEN_THRESHOLD;
  const fixed = Object.keys(SCREEN_WORD);
  const place = (f) => (fixed.includes(f) ? fixed.indexOf(f) : fixed.length);
  flags.sort((a, b) => b[1] - a[1] || place(a[0]) - place(b[0]));
  const item = ([f, p], cls) => el("span", { class: cls }, `${SCREEN_WORD[f] || prettify(f)} ${probText(p, cut)}`);
  const raised = flags.filter(([, p]) => p >= cut);
  if (!raised.length) return [el("span", { class: "qc-flag none qc-dim", title: flags.map((f) => item(f).textContent).join(", ") }, "no flag")]; // the normal reading: quiet
  const items = [...raised.map((f) => item(f, "qc-flag raised")), ...flags.filter(([, p]) => p < cut).map((f) => item(f, "qc-flag qc-dim"))];
  return items.flatMap((it, i) => (i ? [" · ", it] : [it]));
}

/** The cause line's value: the cause in the words Progress gives it (core.judge.failures.cause_label), its probability, and the
 *  answer read as a link to its round with this question open ("round 177, answer 2": the round's sample, counted from one).
 *  null when the card has no cause. */
function causeNodes(c, k) {
  if (!k || typeof k !== "object" || typeof k.cause !== "string" || !k.cause) return null;
  const labels = (c.core.judge && c.core.judge.failures && c.core.judge.failures.cause_label) || {};
  const name = typeof labels[k.cause] === "string" && labels[k.cause] ? labels[k.cause] : capFirst(prettify(k.cause));
  const p = num(k.probabilities && k.probabilities[k.cause]);
  const out = [el("span", { class: "qc-cause" }, p === null ? name : `${name} ${fmtNum(p, 2)}`)];
  if (num(k.round) !== null && k.round > 0) out.push(" · ", roundLink(c, `round ${k.round}, answer ${(num(k.sample) ?? 0) + 1}`, k.round, null, { title: `Open round ${k.round} with this question open` }));
  return out;
}

/* ------------------------------------------------------------------ attempts by every model */

/** The window the attempts were counted over, for the row's title: ", in rounds 132 to 186" ("" when the build does not say). */
function windowWords(core) {
  const m = (core && core.meta) || {};
  return num(m.window_start) !== null && num(m.latest_round) !== null ? `, in rounds ${m.window_start} to ${m.latest_round}` : "";
}

/** What became of the first pass (first_pass.held, the defending model's next answer to the question, in first_pass.next_round),
 *  in Progress's words: " · held: the defending model passed it again in round 174", " · did not hold: the defending model failed
 *  it in round 174" or " · not answered again yet" (held is null); nothing when the card does not say (held is absent). The round
 *  links like every round here. */
function againNodes(c, f) {
  const next = num(f.next_round) !== null && f.next_round > 0 ? roundLink(c, `round ${f.next_round}`, f.next_round, null, { title: `Open round ${f.next_round} with this question open` }) : null;
  const at = next ? [" in ", next] : [];
  if (f.held === true) return [" · held: the defending model passed it again", ...at];
  if (f.held === false) return [" · did not hold: the defending model failed it", ...at];
  return f.held === null ? [" · not answered again yet"] : [];
}

/** The "Attempts by any model" value: "3 of 22 passed · first passed in round 171 by Entry uid 243 · held: the defending model
 *  passed it again in round 174" (the
 *  rounds link to their pages with this question open, an entry's with that entry compared; the role is named by roles.js). null
 *  when the card has no counts. */
function attemptsNodes(c, card) {
  const tried = num(card.tried_all);
  const passed = num(card.passed_all);
  if (tried === null || passed === null) return null;
  if (tried <= 0) return [el("span", { class: "qc-dim" }, "no recorded answers")];
  const out = [`${fmtInt(passed)} of ${fmtInt(tried)} passed`];
  const f = card.first_pass;
  const role = f && typeof f === "object" ? roles.roleOf(f.by) : null;
  if (role && num(f.round) !== null && passed > 0) {
    out.push(" · first passed in ", roundLink(c, `round ${f.round}`, f.round, role === "entry" ? f.uid : null, { title: `Open round ${f.round} with this question open` }), ` by ${roles.roleTag(role, f.uid)}`, ...againNodes(c, f));
  }
  return out;
}

/* ------------------------------------------------------------------ where the model disagrees with the key */

const FAILURE_WHY = "The judges checked this key because the model keeps failing the question.";
const REACH_WHO = {
  winner: (r) => `the winner of round ${r}`,
  entry: (r) => `an entry of round ${r}`,
  defender: (r) => `the defending model in round ${r}`,
  retest: (r) => `the retest model in round ${r}`,
};

/** Has any model passed the question? From the reach fields of its consensus row (the rule of readings.js reachOf); null when
 *  no round was counted. */
function reachOf(k) {
  if (!((num(k.reach_rounds) ?? 0) > 0)) return null;
  const passes = num(k.reach_passes) ?? 0;
  return { reached: k.key_reached === true || passes > 0, passes, tries: num(k.reach_tries) ?? 0 };
}

function reachLine(k) {
  const r = reachOf(k);
  if (!r) return null;
  if (!r.reached) return `No model has reached the key in ${plural(r.tries, "answer")}.`;
  const bits = [];
  if ((num(k.reach_entries_tried) ?? 0) > 0) bits.push(`${fmtInt(num(k.reach_entries) ?? 0)} of ${plural(k.reach_entries_tried, "entry", "entries")}`);
  if ((num(k.reach_model_tries) ?? 0) > 0) bits.push(`the defending model itself ${fmtInt(num(k.reach_model_passes) ?? 0)} of ${fmtInt(k.reach_model_tries)}`);
  return `Key reached by a model: ${fmtInt(r.passes)} of ${plural(r.tries, "answer")} passed${bits.length ? ` (${bits.join("; ")})` : ""}.`;
}

/** Up to three of the models that passed, each a link to its round with this question open. Several entries of one round are
 *  one phrase ("an entry of round 185"), so the three say different things. */
function reachedBy(c, k) {
  const out = [];
  const seen = new Set();
  for (const by of Array.isArray(k.reached_by) ? k.reached_by : []) {
    if (out.length === 3) break;
    const role = roles.roleOf(by.role);
    if (!REACH_WHO[role] || num(by.round) === null || seen.has(`${role}|${by.round}`)) continue;
    seen.add(`${role}|${by.round}`);
    out.push(roundLink(c, REACH_WHO[role](by.round), by.round, role === "entry" ? by.uid : null, { title: roles.roleFull(role, { round: by.round, uid: by.uid }) }));
  }
  return out;
}

const joined = (items) => items.flatMap((it, i) => (i === 0 ? [it] : [i === items.length - 1 ? " and " : ", ", it]));

/** The sentence about the model's common answer, then what is known about the key's reach (neutral: no state colour). */
function disagreement(c, card, k) {
  const n = k.n_rollouts ?? 0;
  const cnt = n ? Math.round((k.share ?? 0) * n) : 0;
  const out = [el("p", { class: "qc-consensus" }, mk("differs"), `The model gave the same answer, ${k.consensus_answer}, in ${fmtInt(cnt)} of ${fmtInt(n)} answers; the key is ${card.key}.`)];
  const line = reachLine(k);
  if (line) {
    const by = reachedBy(c, k);
    out.push(el("p", { class: "qc-reach", "data-reach": reachOf(k).reached ? "reached" : "never" }, line, by.length ? [" Passed, for example, by ", ...joined(by), "."] : null));
  }
  return out;
}

/** The judges' ruling on this question: the newest ruling on a suspect key, else the newest from the rolling audit (a ruling on a
 *  suspect key wins, as in the card files). The card carries one verdict; the build's lists (core.judge.suspects and
 *  audit_recent) are read too, so a card written before the latest judging run still shows what the Test page shows. */
function rulingsOf(core, card) {
  const own = card.llm_verdict && typeof card.llm_verdict === "object" ? card.llm_verdict : null;
  const task = own ? own.task || "audit" : null;
  const judge = core.judge || {};
  const newest = (list, kind) => [...list.filter((v) => v && v.qid === card.id), ...(task === kind ? [own] : [])].sort((a, b) => (num(b.judged_at) ?? 0) - (num(a.judged_at) ?? 0))[0] || null;
  const suspect = newest(Array.isArray(judge.suspects) ? judge.suspects : [], "suspect");
  return { suspect, audit: suspect ? null : newest(Array.isArray(judge.audit_recent) ? judge.audit_recent : [], "audit") };
}

/** The judges that ruled: [{ name, model, answer, verdict, reason }], judge A first (judge C: the third judge, asked when A and B
 *  read the key wrong on a question the model often solves). */
function judgesOf(v) {
  return [["Judge A", v.a], ["Judge B", v.b], ["Judge C", v.c]]
    .filter(([, o]) => o && typeof o === "object")
    .map(([name, o]) => ({ name, model: o.model || "", answer: String(o.answer ?? "").trim(), verdict: o.verdict || "", reason: o.reason || "" }));
}

const SHORT_ANSWER = 40; // characters: up to this a judge's answer is a value (monospace), beyond it a sentence

/** A judge's own answer: monospace when it is a value, in the page's type when it is a sentence. */
const judgeAnswer = (text) => el("span", { class: text.length <= SHORT_ANSWER ? "qc-jans" : "qc-jans long" }, text);

/** Each judge's own answer: "Judge A: 8 · Judge B: 8" when they are short, else one under the other. */
function judgesLine(judges) {
  const given = judges.filter((j) => j.answer);
  if (!given.length) return null;
  const one = (j) => [el("span", { class: "qc-jname", title: j.model || null }, `${j.name}: `), judgeAnswer(j.answer)];
  if (given.every((j) => j.answer.length <= SHORT_ANSWER && !j.answer.includes("\n"))) return el("p", { class: "qc-judges" }, ...given.flatMap((j, i) => (i ? [" · ", ...one(j)] : one(j))));
  return el("div", { class: "qc-judgelist" }, ...given.map((j) => el("p", { class: "qc-judges" }, ...one(j))));
}

/** Both judges' verdicts, answers and reasons, one under the other: for a ruling they did not agree on. */
function judgesRows(judges) {
  return el(
    "div",
    { class: "qc-judgelist" },
    ...judges.map((j) =>
      el(
        "div",
        { class: "qc-judgerow" },
        el("p", { class: "qc-judges" }, el("span", { class: "qc-jname", title: j.model || null }, `${j.name}: `), VERDICT_WORD[j.verdict] || prettify(j.verdict) || "no verdict", j.answer ? [", answer ", judgeAnswer(j.answer)] : null),
        j.reason ? el("p", { class: "qc-reason" }, ...inlineNodes(j.reason, cardState.math)) : null
      )
    )
  );
}

/** The headline of a ruling: its label, who ruled, and the "Open problem" mark when it is a fault of a question still in use. */
function rulingHead(label, who, mark) {
  const dim = who ? el("span", { class: "qc-dim" }, who) : null;
  return el("p", { class: "qc-ruling-h" }, mark ? stateMark("open") : null, dim && who.startsWith("(") ? el("span", {}, el("strong", {}, label), " ", dim) : [el("strong", {}, label), dim]);
}

/** A ruling on the key (the words are readings.keyRuling's). A wrong key and an unclear question, both judges agreeing, are
 *  faults of the pool: the "Open problem" mark, while the question is in use. A blind spot (the key is right, the model
 *  confidently wrong) is a good question: no mark, ever. */
function suspectBlock(card, v) {
  const { list, label } = readings.keyRuling(v);
  if (list === "pending") return null;
  const fault = list === "wrong" || list === "unclear";
  const inUse = card.state === "in use";
  // a "key right" ruling whose verdict says the model's answer is the same answer in another form is not a mistake of the model: say so
  const checked = v.status === "overruled" ? "a third judge (the other two read the key wrong)" : v.status === "agreed" ? "both judges" : "one judge";
  const blind = `Checked by ${checked}${v.verdict === "key_ok" ? ` · ${VERDICT_WORD.key_ok}` : ""}`;
  const who = fault ? `(${v.c ? "three judges" : "both judges"})${inUse ? "" : " · not in the pool now"}` : list === "blind" ? blind : "";
  const judges = judgesOf(v);
  const apart = list === "unsettled" && judges.length > 1;
  return el(
    "div",
    { class: "qc-ruling", "data-ruling": list },
    rulingHead(label, who, fault && inUse),
    apart ? judgesRows(judges) : [v.reason ? el("p", { class: "qc-reason" }, ...inlineNodes(v.reason, cardState.math)) : null, judgesLine(judges)]
  );
}

/** A ruling from the rolling audit, on a question the model does not disagree with the key on. */
function auditBlock(card, v) {
  const word = VERDICT_WORD[v.verdict] || prettify(v.verdict);
  let label = `Audit: ${word}`;
  let who = "";
  let fault = false;
  if (v.status === "disputed" || v.verdict === "disputed") label = "Audit: judges disagree";
  else if (v.verdict === "ok") {
    label = "Audit: sound";
    if (v.status === "overruled") who = "(a third judge confirmed the key)";
  } else if (v.broken === true || v.status === "agreed") {
    label = `Audit: broken (${v.c ? "three judges" : "both judges"}): ${word}`;
    fault = true;
  } else who = "(one judge)";
  const judges = judgesOf(v);
  const apart = label === "Audit: judges disagree" && judges.length > 1;
  const inUse = card.state === "in use";
  return el(
    "div",
    { class: "qc-ruling", "data-ruling": "audit" },
    rulingHead(label, fault && !inUse ? "not in the pool now" : who, fault && inUse),
    apart ? judgesRows(judges) : [v.reason ? el("p", { class: "qc-reason" }, ...inlineNodes(v.reason, cardState.math)) : null, judgesLine(judges)]
  );
}

/** Where the model disagrees with the key (the sentence, whether any model has reached the key, the judges' ruling), or the
 *  judges' ruling alone: a check made because the model keeps failing the question, or the rolling audit's. */
function keySection(c, card) {
  const { suspect, audit } = rulingsOf(c.core, card);
  // the card's own row; the build's list when the card was written before the question joined it (as for the rulings above)
  const k = card.consensus || (Array.isArray(c.core.consensus_wrong) ? c.core.consensus_wrong.find((r) => r && r.qid === card.id) : null) || null;
  const out = [];
  if (k) out.push(...disagreement(c, card, k));
  else if (suspect && suspect.origin === "failure") out.push(el("p", { class: "qc-consensus qc-why" }, FAILURE_WHY));
  const block = suspect ? suspectBlock(card, suspect) : null;
  if (block) out.push(block);
  else if (k) out.push(el("p", { class: "qc-ruling qc-none", "data-ruling": "pending" }, `${readings.KEY_LISTS.pending}.`));
  if (audit) out.push(auditBlock(card, audit));
  if (!out.length) return null;
  if (block || audit) out.push(el("p", { class: "qc-judge-note" }, JUDGES_NOTE));
  return el("section", { class: "qc-sec qc-keycheck" }, el("h4", {}, k ? "The model against the key" : "The judges' ruling"), ...out);
}

function cardNodes(c, card) {
  const { core, opts } = c;
  const ctx = opts.ctx;
  const out = [];
  const gl = (core.meta.group_labels && core.meta.group_labels[card.group]) || prettify(card.group);
  out.push(
    el(
      "header",
      { class: "qc-head" },
      el("div", {}, el("h3", {}, "Question"), el("div", { class: "qc-sub" }, el("span", { class: "qc-src" }, groupMark(card.group), gl), " · ", el("span", { class: "mono qc-nowrap" }, card.id))),
      mathToggle(c)
    )
  );
  if (cardState.math && katexFailed) out.push(el("p", { class: "qc-warn" }, "The maths renderer could not be loaded, so the text is shown as typed."));
  out.push(el("section", { class: "qc-sec" }, el("h4", {}, "The question"), el("div", { class: "qc-text" }, ...(card.text ? inlineNodes(card.text, cardState.math) : [el("span", { class: "qc-dim" }, "The text of this question is not stored.")]))));
  out.push(el("section", { class: "qc-sec" }, el("h4", {}, "Answer key"), el("div", { class: "qc-key" }, el("div", { class: "qc-ans mono" }, card.key ?? "n/a"), typeset(card.key))));

  // facts
  const dl = el("dl", { class: "qc-facts" });
  const add = (...a) => dl.append(...row(...a));
  add("Source", el("span", { class: "qc-src" }, groupMark(card.group), gl));
  const topic = topicNodes(core, card.llm_topic);
  if (topic) add("Topic", ...topic);
  const screen = screenNodes(core, card.llm_screen);
  if (screen) add(el("span", { title: SCREEN_TITLE }, "Classifier screen"), ...screen);
  const cause = causeNodes(c, card.llm_cause);
  if (cause) add(el("span", { title: CAUSE_TITLE }, "Classifier's reading of one failing answer"), ...cause);
  if (card.origin_dataset) add("Original dataset", el("span", { class: "mono qc-small" }, card.origin_dataset));
  if (card.submitter_family) add("Submitted by", card.submitter_family);
  add("State", stateWords(card));
  const [aw, ar] = auditWords(card);
  add("Audit", aw, ar ? el("span", { class: "qc-dim" }, ` – ${ar}`) : "");
  // the window holds many rounds, each with its own defending model: these are those models' answers
  if (card.head_rollouts > 0) add("Solved by the defending model", `${fmtInt(card.head_passes)} of ${fmtInt(card.head_rollouts)} answers over the window (${fmtPct(card.head_passes / card.head_rollouts, 0)})`);
  else add("Solved by the defending model", el("span", { class: "qc-dim" }, "no answers in the window"));
  const attempts = attemptsNodes(c, card);
  if (attempts) add(el("span", { title: `Every recorded answer to this question by the defending model, the retest model and the entries${windowWords(core)}.` }, "Attempts by any model"), ...attempts);
  add("Predicted pass rate", card.predicted_pass === null || card.predicted_pass === undefined ? el("span", { class: "qc-dim" }, "not available") : fmtPct(card.predicted_pass, 0));
  const trained = Array.isArray(card.trained_by) ? card.trained_by : [];
  if (trained.length) {
    const box = el("span", { class: "qc-trained" });
    for (const r of trained) {
      // the round page of that round, its questions narrowed to the winner's file, with this question open
      const href = ctx && ctx.href ? ctx.href({ round: r, g: "file", q: card.id }) : null;
      box.append(href ? el("a", { href, title: `Open round ${r} with this question and its training rows` }, `round ${r}`) : el("span", {}, `round ${r}`));
    }
    add("In crowned training files", box);
  } else {
    const meta = (core && core.meta) || {};
    const span = Number.isFinite(meta.window_start) && Number.isFinite(meta.latest_round) ? ` (rounds ${meta.window_start}–${meta.latest_round})` : "";
    add("In crowned training files", el("span", { class: "qc-dim" }, `Not in any crowned training file${span}. Losing entries’ files aren’t public.`));
  }
  out.push(dl);

  const keys = keySection(c, card);
  if (keys) out.push(keys);

  out.push(roundsStrip(c, card));
  out.push(answersBlock(c, card));
  return out;
}

/* ------------------------------------------------------------------ rounds it was drawn in */

function roundsStrip(c, card) {
  const rounds = Array.isArray(card.rounds) ? card.rounds : [];
  const sec = el("section", { class: "qc-sec" }, el("h4", {}, "Rounds it was drawn in"));
  if (!rounds.length) {
    sec.append(el("p", { class: "qc-dim qc-small" }, "It was not drawn into any round of this window."));
    return sec;
  }
  const strip = el("div", { class: "qc-rounds" });
  for (const r of rounds) {
    const winner = roles.roleTag("winner", winnerOf(c, r.round));
    const said = (ch) => lower(OUTCOME_WORD[ch] || ch);
    const marks = el("span", { class: "qc-rd-m" });
    for (const ch of [...(r.head || "")]) marks.append(el("span", { title: `${roles.roleTag("defender")}: ${said(ch)}` }, mk(OUTCOME_MARK[ch] || "none")));
    if (r.winner) marks.append(el("span", { class: "qc-rd-w", title: `${winner}: ${said(r.winner)}` }, mk(OUTCOME_MARK[r.winner] || "none")));
    const say = [`Round ${r.round}`, `${roles.roleTag("defender")}: ${[...(r.head || "")].map(said).join(", ") || "no samples"}`];
    if (r.winner) say.push(`${winner}: ${said(r.winner)}`);
    if (r.anchor) say.push("an easy check question that round");
    const b = el(
      "button",
      { class: "qc-rd", type: "button", title: say.join(". ") },
      el("span", { class: "qc-rd-n mono" }, String(r.round)),
      marks,
      r.anchor ? el("span", { class: "qc-chip" }, "easy check") : null
    );
    b.addEventListener("click", () => {
      if (c.opts.ctx && c.opts.ctx.select) c.opts.ctx.select(r.round);
      if (c.opts.onChange) c.opts.onChange();
      const g = c.mount.querySelector(`[data-round="${r.round}"]`);
      if (g) g.scrollIntoView({ block: "nearest", behavior: "smooth" });
    });
    strip.append(b);
  }
  sec.append(strip, el("p", { class: "qc-key-line" }, "Each mark is one answer of the defending model of that round; the last, set apart, is that round's winner. Click a round to go to its answers."));
  return sec;
}

/* ------------------------------------------------------------------ the stored answers */

/** Who gave an answer: its name from roles.js with the marker of ui.roleTag (grey rule for the defending model, blue for a
 *  challenger). A winner's uid is the round's when the answer does not carry it; an entry's name links to its round with this
 *  question open and that entry compared. */
function whoNode(c, card, a, samples) {
  const role = roles.roleOf(a.role);
  const uid = role === "winner" ? (num(a.uid) ?? winnerOf(c, a.round)) : num(a.uid);
  const text = roles.roleSample(role, { uid, sample: a.sample ?? 0, samples: role === "defender" ? samples : null }); // only the defending model answers more than once
  const name = role === "entry" && uid !== null ? roundLink(c, text, a.round, uid, { title: `Open round ${a.round} with this question open and ${roles.roleTag(role, uid)} compared` }) : text;
  const tag = roleMark(roles.roleKind(role), name);
  tag.title = roles.roleFull(role, { round: a.round, uid });
  return el("div", { class: "qc-who" }, tag);
}

function answerSummary(card, answers) {
  const key = card.key;
  const head = answers.filter((a) => a.role === "head");
  const bits = [];
  if (head.length) {
    const counts = new Map();
    let matches = 0;
    let none = 0;
    for (const a of head) {
      if (a.extracted === null || a.extracted === undefined || a.extracted === "") none++;
      else counts.set(a.extracted, (counts.get(a.extracted) || 0) + 1);
      if (a.key_match === true || (a.key_match === null && a.extracted != null && norm(a.extracted) === norm(key))) matches++;
    }
    const top = [...counts.entries()].sort((x, y) => y[1] - x[1])[0];
    const say = top ? `${fmtInt(top[1])} say ${top[0]}` : "none gave an answer";
    bits.push(`${plural(head.length, "stored answer")} from the defending model: ${say}, ${matches === 0 ? "none" : fmtInt(matches)} match${matches === 1 ? "es" : ""} the key ${key}${none && top ? `; ${fmtInt(none)} gave no answer` : ""}.`);
  }
  const others = answers.length - head.length;
  if (others > 0) bits.push(`${plural(others, "more answer")} from winners and entries.`);
  return bits.join(" ");
}

/** The one-line key above the list: grey rule the defending model, blue rule a challenger (winner or entry). */
function answersKey(samples) {
  const challenger = `${roles.roleTag("winner")} or ${lower(roles.roleTag("entry"))}: a challenger, scored against the defending model`;
  return roleKeyLine([...roles.roleKey({ samples }), { kind: "challenger", text: challenger }]);
}

function answersBlock(c, card) {
  const sec = el("section", { class: "qc-sec qc-answers" }, el("h4", {}, "Stored answers"));
  const answers = Array.isArray(card.answers) ? card.answers.slice() : [];
  if (!answers.length) {
    const tr = Array.isArray(card.transcript_rounds) ? card.transcript_rounds : [];
    sec.append(el("p", { class: "qc-dim qc-small" }, tr.length ? `No stored answer: this question was not in the ${plural(tr.length, "round")} whose transcripts were read.` : "No answers are stored for this question: no round whose transcripts were read drew it."));
    return sec;
  }
  answers.sort((a, b) => b.round - a.round || ["head", "winner", "entry"].indexOf(a.role) - ["head", "winner", "entry"].indexOf(b.role) || (a.sample ?? 0) - (b.sample ?? 0));
  const byRound = new Map();
  for (const a of answers) {
    if (!byRound.has(a.round)) byRound.set(a.round, []);
    byRound.get(a.round).push(a);
  }
  // the defending model's samples in a round: its letters in the strip, or the stored answers when the strip has none
  const drawn = new Map((Array.isArray(card.rounds) ? card.rounds : []).map((r) => [r.round, (r.head || "").length]));
  const samplesIn = (r) => Math.max(drawn.get(r) || 0, byRound.get(r).filter((a) => a.role === "head").length);
  sec.append(el("p", { class: "qc-summary" }, answerSummary(card, answers)), answersKey(Math.max(...[...byRound.keys()].map(samplesIn))));
  for (const [r, list] of byRound) {
    const noCrown = roundRow(c, r) && winnerOf(c, r) === null && list.every((a) => roles.roleOf(a.role) === "defender");
    const head = el("div", { class: "qc-group-h" }, el("strong", {}, roundLink(c, `Round ${r}`, r, null, { title: `Open round ${r} with this question open` })), el("span", { class: "qc-dim" }, ` · ${plural(list.length, "stored answer")}`), noCrown ? el("span", { class: "qc-dim" }, ` · ${roles.NO_CROWN_NOTE}`) : null);
    const g = el("div", { class: "qc-group", "data-round": String(r) }, head);
    for (const a of list) g.append(answerRow(c, card, a, samplesIn(r)));
    sec.append(g);
  }
  return sec;
}

export function answerKey(id, a) {
  return `q|${id}|${a.round}|${a.role}|${a.uid ?? ""}|${a.sample ?? 0}`;
}

const PASS_FLAGS = new Set(["pass_needs_review", "clear_false_pass"]); // a pass whose answer differs from the key: the round index's `differs`
const MARK_OF = { pass: "pass", fail: "fail", cut: "cap", cap: "cap", error: "error", none: "none" }; // answerStatus's marks -> what mk() draws
const words = (x) => (typeof x === "string" ? x.trim() : "");
const markFor = (text) => (/differ/i.test(text) ? "differs" : /match/i.test(text) ? "match" : "none");

/** The words about one stored answer: its result (word and mark), how a pass stands against the key and, when the judges ruled on
 *  this very answer, what they found. One function writes them for every page, readings.answerStatus, so a result, a mechanical
 *  flag and a ruling cannot say three things about one answer; a build without it gets the outcome's word and the same match
 *  words by the same rules. The pipeline's own flag words are never shown. A pass that differs from the key says so and never
 *  "matches the key" beside it. */
function answerWords(c, card, a, hasAns) {
  const differs = PASS_FLAGS.has(a.review_flag);
  const looksRight = a.review_flag === "fail_looks_right";
  let g = null;
  let q = null;
  if (typeof readings.answerStatus === "function") {
    const ask = (outcome, answer) => readings.answerStatus(c.core, { qid: card.id, round: a.round, role: roles.roleOf(a.role), sample: a.sample ?? 0, outcome, answer, differs, looksRight });
    try {
      g = ask(a.outcome, hasAns ? a.extracted : null);
      q = ask("F", null); // a failure has no ruling of its own: its judges' word is the question's, which the key check above already says
    } catch (err) {
      g = null;
    }
  }
  if (!g || typeof g !== "object") {
    const pass = a.outcome === "P";
    g = {
      result: OUTCOME_WORD[a.outcome]?.toLowerCase(),
      mark: OUTCOME_MARK[a.outcome],
      match: pass ? (differs ? "differs from the key in form" : hasAns ? "matches the key" : null) : a.outcome === "F" && looksRight ? "matches the key, but failed" : null,
    };
  }
  const own = words(g.judge) && words(g.judge) !== words(q && q.judge) ? capFirst(words(g.judge)) : ""; // the judges' word about this answer, not the question
  const match = capFirst(words(g.match));
  return {
    result: capFirst(words(g.result)) || OUTCOME_WORD[a.outcome] || a.outcome,
    mark: MARK_OF[g.mark] || OUTCOME_MARK[a.outcome] || "none",
    match,
    matchMark: markFor(match),
    judge: own,
    fault: Boolean(own) && g.state === "open" && !(q && q.state === "open") && card.state === "in use", // an agreed fault of this answer, in a question still in use
    line: words(g.line),
  };
}

function answerRow(c, card, a, samples) {
  const hasAns = a.extracted !== null && a.extracted !== undefined && a.extracted !== "";
  const st = answerWords(c, card, a, hasAns);
  const full = fullBlock({
    key: answerKey(card.id, a),
    chars: a.chars || null,
    path: a.full ? `data/${a.full}` : null,
    available: a.full ? true : false,
    unavailable: "Full text not kept for this round",
    excerpt: () => null,
    math: Boolean(cardState.math && window.katex),
    inline: (t) => inlineNodes(t, true),
    onChange: c.opts.onChange,
  });
  return el(
    "div",
    { class: "qc-ansrow", "data-role": roles.roleOf(a.role), "data-flag": PASS_FLAGS.has(a.review_flag) ? "differs" : a.review_flag === "fail_looks_right" ? "looks-right" : null },
    el(
      "div",
      { class: "qc-ansline" },
      whoNode(c, card, a, samples),
      el("div", { class: "qc-oc" }, mk(st.mark), st.result),
      el(
        "div",
        { class: "qc-ext", title: st.line || null },
        el("span", { class: "qc-ans mono" }, hasAns ? a.extracted : "none"),
        st.match ? el("span", { class: `qc-ext-s ${st.matchMark}` }, mk(st.matchMark), st.match) : null,
        st.judge ? el("span", { class: "qc-ext-j" }, st.fault ? stateMark("open") : null, st.judge) : null
      ),
      el("div", { class: "qc-len" }, el("span", {}, el("strong", {}, fmtInt(a.tokens)), " tokens"), el("span", {}, el("strong", {}, a.chars ? fmtInt(a.chars) : "n/a"), " characters"))
    ),
    full
  );
}

/* ------------------------------------------------------------------ deep-link requests after a draw */

function afterDraw(c, card) {
  const { opts, id } = c;
  if (opts.token === undefined || done.get(id) === opts.token) return;
  done.set(id, opts.token);
  const sorted = (card.answers || []).slice().sort((x, y) => y.round - x.round);
  if (opts.full) {
    const target = sorted.find((a) => a.full) || sorted[0];
    if (target) {
      setFullOpen(answerKey(id, target), true);
      if (c.mount.__qc === c) draw(c);
    }
  }
  if (opts.round !== null && opts.round !== undefined) {
    const g = c.mount.querySelector(`[data-round="${opts.round}"]`);
    if (g) g.scrollIntoView({ block: "nearest" });
  }
}

export { isFullOpen };
