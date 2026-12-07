// monitor.js - the top of the Monitor page: the round and its entries, the four answers, what changed, the open problems.
// Three sections (pages.js); each render(mount, core, ctx) is idempotent and clears its mount.
//
//   renderRound    "round"    kicker, headline (the page's <h1 data-headline>: the round's outcome), the facts under it, deck,
//                             the round in progress; beside them the latest closed round's entries (ui.table) and a link to the
//                             round's record
//   renderAnswers  "answers"  four equal columns, each a link to its page: question, answer, support, state
//   renderNews     "news"     What changed (core.events, the new ones dotted) beside Open problems (readings.problems)
//
// Every sentence and number comes from readings.js (roundNews, roundOutcome, answers, problems) or core.events; the look is
// css/monitor.css. A change that carries a `detail` (a merged pull request: its full title) shows it as the row's hover text and, to
// keyboard and touch readers, as a second line when the row has focus or is tapped.
//
// "New since your last visit": localStorage key aw-last-seen holds the build time of the newest build this viewer has seen. It
// is written only after the page has been visible for 10 s, or when "Mark as seen" is pressed. The marks shown during a visit
// are fixed by the value read when the page loaded (or by "Mark as seen"), so they do not vanish under the reader's eyes;
// builds that arrive while the page is open add their events as new. A first visit counts as new what the latest build added.

import { el, relSpan, fmtNum, fmtInt, MINUS } from "./util.js";
import { kicker, block, table, list, note, goLink, miniBar, stateMark } from "./ui.js";
import { roundNews, roundOutcome, answers, problems } from "./readings.js";
import { durSpan, runBar } from "./live.js";

const GAIN_FULL = 0.03; // a gain of 3 points fills half of the mini bar
const LOG_CAP = 8; // changes shown before "Show all"
const SEEN_KEY = "aw-last-seen";
const SEEN_AFTER_MS = 10000;
const PAGE_NAME = { exploits: "Exploits", test: "Test and pool", progress: "Progress", rounds: "Rounds" };
// the page that shows each reading (the readings of core.tripwires)
const TRIPWIRE_PAGE = {
  key_exposure: "exploits",
  drift: "exploits",
  retest_reuse: "exploits",
  crown_noise: "progress",
  progress: "progress",
  broken_cleanup: "test",
  grader: "test",
  operations: "rounds",
};

const isNum = (v) => typeof v === "number" && Number.isFinite(v);
const isState = (s) => s === "watch" || s === "alarm"; // the two states that get a mark; "ok" and "open" are the quiet ones

/* ------------------------------------------------------------------ numbers */

/** A sign, a real minus, no sign on zero: (0.0101 * 100, 1) -> "+1.0", (-0.36, 2) -> "−0.36". */
function signed(v, digits) {
  const t = Math.abs(v).toFixed(digits);
  return `${Number(t) === 0 ? "" : v > 0 ? "+" : MINUS}${t}`;
}

const na = () => el("span", { class: "mn-na" }, "n/a");
const cell = (v, fmt) => (isNum(v) ? fmt(v) : na());

/* ------------------------------------------------------------------ section: round */

function liveLine(live) {
  if (!live) return el("p", { class: "mn-live" }, el("i", { class: "mn-dot" }), el("span", {}, "No round is open right now."));
  const text = el("span", {}, live.text);
  if (isNum(live.startedAt)) {
    // one unit that wraps whole, so the separator never ends a line
    text.append(" ", el("span", { class: "mn-run" }, "· ", durSpan(live.startedAt), " in", live.typicalS ? runBar(live.startedAt, live.typicalS) : null));
  }
  return el("p", { class: "mn-live is-on" }, el("i", { class: "mn-dot" }), text);
}

/** a fact's words with the part that names its round, or its entry, as a link; the words are readings.js's, untouched */
function factWords(f, news, ctx) {
  const entry = Array.isArray(f.entry) && news.entries.some((e) => e.uid === f.entry[1] && e.hasAnswers) ? f.entry : null;
  const [href, name] = isNum(f.round) ? [ctx.href({ round: f.round }), `round ${f.round}`] : entry ? [ctx.href({ entry }), `uid ${entry[1]}`] : [null, ""];
  if (!href) return f.text;
  const at = f.text.indexOf(name);
  if (at < 0) return el("a", { class: "mn-fact-link", href }, f.text);
  return [f.text.slice(0, at), el("a", { class: "mn-fact-link", href }, name), f.text.slice(at + name.length)];
}

/** the facts under the headline, quiet rows of a label and its words: the crown, the retest, what a held round's best entry did */
function factRows(outcome, news, ctx) {
  const facts = outcome && Array.isArray(outcome.facts) ? outcome.facts.filter((f) => f && f.label && f.text) : [];
  if (!facts.length) return null;
  return el("dl", { class: "mn-facts" }, ...facts.map((f) => el("div", { class: "mn-fact" }, el("dt", {}, f.label), el("dd", {}, factWords(f, news, ctx)))));
}

function nowColumn(news, outcome, ctx) {
  const kick = el("div", { class: "mn-kick" });
  if (news.round !== null) {
    const parts = [el("a", { class: "mn-kick-link", href: ctx.href({ round: news.round }) }, `Round ${news.round}`)];
    if (isNum(news.closedAt)) parts.push(" · closed ", relSpan(news.closedAt));
    kick.append(kicker(parts));
  }
  if (isState(news.tone)) kick.append(stateMark(news.tone));
  return el(
    "div",
    { class: "mn-now" },
    kick.childNodes.length ? kick : null,
    el("h1", { class: "mn-headline", "data-headline": "1" }, news.headline),
    factRows(outcome, news, ctx),
    news.deck ? el("p", { class: "mn-deck" }, news.deck) : null,
    liveLine(news.live)
  );
}

/** the Result cell: the words, muted, and for a flagged entry its state mark; the reasons are its title */
function resultCell(r) {
  return el(
    "span",
    { class: `mn-res${r.crowned ? " is-crowned" : ""}`, title: r.flags.length ? r.flags.join("; ") : null },
    r.result || "n/a",
    isState(r.level) ? [" ", stateMark(r.level)] : null // the space is for text readers; the flex layout ignores it
  );
}

function entryColumns() {
  return [
    { key: "uid", label: "Entry", sortable: false, cls: "mn-c-id", format: (v) => (isNum(v) ? `uid ${v}` : "n/a") },
    { key: "gain", label: "Gain, points", num: true, sortable: false, cls: "mn-c-gain", format: (v) => cell(v, (x) => signed(x * 100, 1)) },
    { key: "gainBar", label: el("span", { class: "sr-only" }, "Gain as a bar"), sortable: false, cls: "mn-c-bar", get: (r) => r.gain, format: (v) => (isNum(v) ? miniBar(v, GAIN_FULL, { signed: true }) : "") },
    { key: "signal", label: "Signal", num: true, sortable: false, format: (v) => cell(v, (x) => signed(x, 2)) },
    { key: "drift", label: "Drift", num: true, sortable: false, format: (v) => cell(v, (x) => fmtNum(x, 3)) },
    { key: "weight", label: "Weight change", num: true, sortable: false, cls: "mn-c-weight", format: (v) => cell(v, (x) => fmtNum(x, 2)) },
    { key: "result", label: "Result", sortable: false, cls: "mn-c-res", format: (_, r) => resultCell(r) },
  ];
}

function entriesColumn(news, ctx) {
  const n = news.entries.length;
  const title = n === 0 ? `Entries of round ${news.round}` : n === 1 ? `The entry of round ${news.round}` : `The ${fmtInt(n)} entries of round ${news.round}`;
  const tbl = table({
    columns: entryColumns(),
    rows: news.entries,
    href: (r) => (r.hasAnswers && isNum(r.uid) ? ctx.href({ entry: [news.round, r.uid] }) : null),
    empty: `No entries in the data for round ${news.round}.`,
    caption: title,
  });
  tbl.classList.add("mn-entries");
  // the link to the round's record sits at the right end of the kicker row, so the table starts as high as the headline
  const head = el("div", { class: "mn-side-head" }, kicker(title), goLink(`Round ${news.round} in full`, ctx.href({ round: news.round })));
  return el("div", { class: "mn-side" }, head, tbl);
}

export function renderRound(mount, core, ctx) {
  mount.replaceChildren();
  const news = roundNews(core);
  if (!news) return;
  const outcome = news.round === null ? null : roundOutcome(core, news.round);
  mount.append(el("div", { class: "mn-round" }, nowColumn(news, outcome, ctx), news.round === null ? null : entriesColumn(news, ctx)));
}

/* ------------------------------------------------------------------ section: answers */

export function renderAnswers(mount, core, ctx) {
  mount.replaceChildren();
  const cols = answers(core).map((a) =>
    el(
      "a",
      { class: "mn-ans", href: ctx.href({ page: a.page }), "data-answer": a.id, "data-state": a.state },
      kicker(a.question),
      el("span", { class: "mn-ans-a" }, a.answer),
      a.support ? el("span", { class: "mn-ans-s" }, a.support) : null,
      stateMark(a.state, a.stateLabel)
    )
  );
  mount.append(el("div", { class: "mn-answers" }, ...cols));
}

/* ------------------------------------------------------------------ section: news */

// the reader's last visit: events seen after this time are new. Module state, so a redraw keeps it.
let since;
let seenTimer = null;
let armed = false;
let builtAt = 0;
let showAll = false;

function readSeen() {
  try {
    const v = localStorage.getItem(SEEN_KEY);
    return v === null ? null : Number(v);
  } catch {
    return null;
  }
}

function writeSeen(v) {
  try {
    localStorage.setItem(SEEN_KEY, String(v));
  } catch {
    /* storage may be blocked; the list still works for this visit */
  }
}

function armSeenTimer() {
  if (armed) return;
  armed = true;
  const arm = () => {
    clearTimeout(seenTimer);
    seenTimer = document.visibilityState !== "hidden" ? setTimeout(() => writeSeen(builtAt), SEEN_AFTER_MS) : null;
  };
  arm();
  document.addEventListener("visibilitychange", arm);
}

const safeUrl = (u) => (/^https?:\/\//i.test(String(u || "")) ? String(u) : null);

/** the address of the pull request a change is about, when a marker of the board carries it; null otherwise */
function prUrl(e, core) {
  const id = /^pr:(\d+)$/.exec(e.id || "");
  if (!id) return null;
  for (const m of Array.isArray(core.markers) ? core.markers : []) {
    const pr = (Array.isArray(m.prs) ? m.prs : []).find((p) => p && p.number === Number(id[1]));
    if (pr) return safeUrl(pr.url);
  }
  return null;
}

/** where a change leads: its reading's page, its entry or round, or the Monitor with its round pinned; null when nowhere */
function eventHref(e, ctx) {
  const hasRound = Number.isInteger(e.round);
  if (e.kind === "tripwire") {
    const page = TRIPWIRE_PAGE[String(e.id || "").split(":")[1]];
    if (page) return ctx.href({ page });
  }
  if (e.kind === "code" || e.kind === "marker") return hasRound ? `${ctx.href({ page: "monitor" })}#round=${e.round}` : null;
  const flag = /^flag:(\d+):(\d+)$/.exec(e.id || "");
  if (flag) return ctx.href({ entry: [Number(flag[1]), Number(flag[2])] });
  return hasRound ? ctx.href({ round: e.round }) : null;
}

/** a change's link: its pull request on GitHub (a new tab), else the page or record it is about; null when nowhere */
function eventLink(e, core, ctx) {
  const pr = prUrl(e, core);
  if (pr) return { href: pr, external: true };
  const href = eventHref(e, ctx);
  return href ? { href, external: false } : null;
}

function changeItem(e, fresh, core, ctx) {
  const link = eventLink(e, core, ctx);
  const text = link ? el("a", { class: "mn-evt", href: link.href, target: link.external ? "_blank" : null, rel: link.external ? "noopener noreferrer" : null }, e.text) : e.text;
  const more = e.detail ? el("span", { class: "mn-evt-detail" }, e.detail) : null;
  return { aside: relSpan(e.at), text: more ? [text, more] : text, isNew: fresh };
}

/** a change with a detail: it is the row's hover text, and a second line while the row has focus or has been tapped */
function showDetailOn(li, detail) {
  li.classList.add("has-detail");
  li.title = detail;
  if (!li.querySelector("a")) li.tabIndex = 0; // a row with a link is reached through the link, which focuses the row too
  li.addEventListener("click", (ev) => {
    if (!ev.target.closest("a")) li.classList.toggle("is-open");
  });
}

function changedBlock(core, ctx) {
  const m = core.meta;
  const events = Array.isArray(core.events) ? core.events : [];
  builtAt = m.built_at;
  if (since === undefined) {
    const stored = readSeen();
    since = stored === null || !Number.isFinite(stored) ? (m.prev_built_at ?? m.built_at - 1) : stored;
  }
  armSeenTimer();
  const isNew = (e) => (e.seen_at ?? e.at) > since;

  let mark = null;
  if (events.some(isNew)) {
    mark = el("button", { type: "button", class: "mn-mark" }, "Mark as seen");
    mark.addEventListener("click", () => {
      writeSeen(m.built_at);
      since = m.built_at;
      ctx.rerender();
    });
  }
  const blk = block({ title: "What changed", sub: "Newest first. A dot marks what is new since your last visit.", aside: mark });
  if (!events.length) {
    blk.body.append(note("Nothing has changed yet."));
    return blk.el;
  }
  const host = el("div", {});
  const more = events.length > LOG_CAP ? el("button", { type: "button", class: "ui-more", "aria-expanded": String(showAll) }) : null;
  const paint = () => {
    const shown = showAll ? events : events.slice(0, LOG_CAP);
    const ol = list(shown.map((e) => changeItem(e, isNew(e), core, ctx)));
    ol.classList.add("mn-log");
    shown.forEach((e, i) => {
      // the tone of a new event: a mark at the right of its row, so the text keeps its left edge
      if (isNew(e) && isState(e.tone)) ol.children[i].append(stateMark(e.tone));
      if (e.detail) showDetailOn(ol.children[i], e.detail);
    });
    host.replaceChildren(ol);
    if (more) {
      more.setAttribute("aria-expanded", String(showAll));
      more.textContent = showAll ? `Show the newest ${LOG_CAP}` : `Show all ${fmtInt(events.length)}`;
    }
  };
  if (more) {
    more.addEventListener("click", () => {
      showAll = !showAll;
      paint();
    });
  }
  paint();
  blk.body.append(host);
  if (more) blk.body.append(more);
  return blk.el;
}

function problemItem(p, i, ctx) {
  const name = PAGE_NAME[p.page];
  return {
    aside: String(i + 1),
    text: [el("b", {}, p.statement), p.detail ? ` ${p.detail}` : null],
    go: name ? { text: name, href: ctx.href({ page: p.page }) } : null,
  };
}

function problemsBlock(core, ctx) {
  const blk = block({ title: "Open problems", sub: "Standing weaknesses, not new alarms. Each links to its evidence." });
  const items = problems(core);
  if (!items.length) {
    blk.body.append(note("No open problems."));
    return blk.el;
  }
  const ol = list(items.map((p, i) => problemItem(p, i, ctx)));
  ol.classList.add("mn-problems");
  // a problem whose reading got worse lately also carries its state, before the link
  items.forEach((p, i) => {
    if (isState(p.state)) ol.children[i].insertBefore(stateMark(p.state, p.stateLabel), ol.children[i].querySelector(".ui-go"));
  });
  blk.body.append(ol);
  return blk.el;
}

export function renderNews(mount, core, ctx) {
  mount.replaceChildren();
  mount.append(el("div", { class: "mn-lists" }, changedBlock(core, ctx), problemsBlock(core, ctx)));
}
