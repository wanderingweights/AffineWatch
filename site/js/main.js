// main.js - boot, the page router, round selection, the top bar and footer, theme and resize redraws, the self-update.
//
// PAGES (pages.js). ?page=monitor (default) | exploits | test | progress | rounds | round&round=N | question; an unknown value
// draws the Monitor; the old ?page=entry and ?page=examples lead to the round page. ?only=<section id> draws that one section
// with no navigation (old ids are aliases: now and status -> round, over-time -> board, integrity and training -> exploits,
// pool and grader -> testpool, crowns and findings -> progress, roundrec -> roundtop, examples and entry -> roundview).
// ?theme=light|dark and ?nopoll=1 are carried on every link the shell makes.
//
// ROUTER RULES
//   * Moving between pages is a plain link (a full load).
//   * The hash is a record page's own state: #rv?... on the round page (its view: the challenger, the filter, the open
//     question; roundview.js, rvdata.js viewHash) and #question?... on the question page. The shell does not rewrite it,
//     except to put an old address in its new form (below) and to drop the view when the round page changes its round.
//     #round=N and #win=all are the Monitor board's selection and window, as before.
//   * A record link whose page is this page works in place: the hash changes (one history entry) and the page follows it.
//     On the round page that is a link to a view of the same round (a bare #rv?... hash); a view of another round, and a
//     view asked for on another page, opens ?page=round&round=R#rv?....
//   * Old record addresses lead to the round page: #entry?round=R&uid=U&kind=K&q=Q -> ?page=round&round=R#rv?vs=U&c=K&q=Q;
//     #examples?round=R&kind=train&q=Q&row=N -> ?page=round&round=R#rv?g=file&q=Q&row=N (other kinds keep q, other filters
//     are dropped; rvdata.js legacyView); ?page=entry and ?page=examples -> the round page. A page loaded with such an address
//     goes there with location.replace; the round page of the same round, and ?only=, put the address in its new form in place
//     (history.replaceState; ?only= takes the round of the old hash). The
//     link targets { entry: [round, uid] } and { examples: [round, filters] } give the new form directly. A capture-phase click
//     handler sends every <a href="#examples?|#entry?|#question?..."> through these rules, so links drawn by any section work
//     unchanged; clicks with a modifier key are left to the browser.
//   * A page loaded with a hash that belongs to another page goes there with location.replace (old addresses without ?page=,
//     #integrity, #crowns, ..., and record links opened in a new tab), so Back still works.
//   * The round page's round is the selection: ctx.select(r) there rewrites ?round= with history.replaceState, drops the view
//     hash and draws the page's sections again. On every other page ctx.select pins a round as before (#round=N).
//   * One history entry per move: a record link on the same page pushes its hash, a move to another page pushes the new URL,
//     selections and the record pages' own state replace the current entry. Back and Forward to a pushed #rv hash bring that
//     view back (roundview.js follows hashchange).
//
// Section contract: render(mount, core, ctx), idempotent; it clears `mount` itself.
// ctx = {
//   core, ix: { rounds: Map<round, RoundRow>, batches: Map<round, BatchSummary> },
//   page                              the current page id (with ?only=, the page that holds the section)
//   has(sectionId)                    true when that section (or an old id of it) is drawn on this page
//   href(target)                      the URL of a target: a bare hash when its record page is this page, else ?page=...
//   go(target)                        open a target: on this page set the hash and follow it, else load its page
//                                     target: { page } | { round } | { round, vs?, q?, g?, c?, also?, s?, row?, think?,
//                                             find?, sort? } (a view of the round page, rvdata.js) | { question: id, extra? } |
//                                             { entry: [round, uid] } and { examples: [round, filters?] } (old forms, now views
//                                             of the round page) | a record hash "#question?id=dapo:8337", "#entry?round=..."
//   scrollTo(sectionId)               scroll to a section of this page, or load the page that holds it (with the current hash
//                                     when the hash belongs to that section)
//   win: "30" | "all"                 the board's window (also in the hash as win=all); setWin(mode) changes it
//   range: spec | undefined           Progress only: the reader's range of rounds (range.js: "last30" (the default), "last10",
//                                     "all", "A-B", "A-"); setRange(spec) keeps it (localStorage "aw-range", the address
//                                     ?r=..., no r= for the default) and draws every section of the page again. On load the
//                                     address wins over the stored choice; a spec outside the build is clamped, an unreadable
//                                     one is the default. Blocks read it through range.js shownRounds(), never directly.
//   rerender()                        draw this section again, keeping its open disclosures and scroll positions
//   selected: number | null           (getter) the selected round; on the round page, the page's round
//   select(round | null)              select a round; fires window `aw:select-round` (detail = round or null)
//   onSelect(cb)                      cb(round | null) on every selection change; cleared before each redraw of this section
// }
//
// The page updates itself (live.js): when data/version.json names a new build, core.json is fetched and every section of the
// page is drawn again IN PLACE (applyCore). Selection, window and the record pages' state live in module state or the URL, so
// they survive; open disclosures, expanded lists, inner scroll positions and the page scroll are captured before each section
// is drawn and put back after (captureUi / restoreUi / captureScroll / restoreScroll). The top bar's "Latest round · N" follows.

import { initTheme, currentTheme } from "./theme.js";
import { PAGES, NAV, DEFAULT_PAGE, RECORD_SECTIONS, resolveSection, pageOfSection, findSection, allSectionIds } from "./pages.js";
import { el, svgEl, relSpan, refreshRel, fmtRel, nowSec, examplesHash } from "./util.js";
import { indexCore } from "./summary.js";
import { tip } from "./charts.js";
import { startLive, tickNodes } from "./live.js";
import { crumbs, mono } from "./ui.js";
import { questionHash } from "./qcard.js";
import { viewHash, legacyView } from "./rvdata.js";
import { readSpec, clampSpec, roundAxis, DEFAULT_RANGE, RANGE_KEY } from "./range.js";

const PUBLIC = [
  ["home", "Home", "https://affine.io/"],
  ["pool", "Pool", "https://affine.io/pool.html"],
  ["confirmations", "Retests", "https://affine.io/confirmations.html"],
  ["round", "Round", "https://affine.io/round.html"],
  ["supply", "Supply", "https://affine.io/supply.html"],
];
const KEEP = ["theme", "nopoll"]; // query parameters that travel with every link
const STALE_AFTER_S = 90 * 60;
const VIEW_KEYS = ["vs", "g", "c", "also", "q", "s", "row", "think", "find", "sort"]; // the parts of a round page's view

const params = new URLSearchParams(location.search);
const onlyRaw = params.get("only");
const only = onlyRaw ? resolveSection(onlyRaw) : null;

// The record pages write their state with history.replaceState, which fires no event; the shell keeps its own writes on the
// native function and wraps the global one, so a rewritten address can move the breadcrumb (and the round page's round) along.
const nativeReplace = history.replaceState.bind(history);
let lastUrl = location.href; // the address as the shell last saw it, to tell what a Back or Forward changed

/** the shell's own rewrite of the current history entry */
function replaceUrl(url) {
  nativeReplace(history.state, "", url);
  lastUrl = location.href;
}

const route = { page: DEFAULT_PAGE, leaving: false };
const app = { core: null, ix: null, list: [], ids: new Set(), mounts: new Map() };
let selected = null;
let win = "30"; // the board's window: "30" (last 30 rounds) or "all"
let range = DEFAULT_RANGE; // Progress: the reader's range of rounds (range.js spec)
const rangePage = () => route.page === "progress"; // the page with the range picker
const listeners = new Map(); // section id -> callbacks

/* ---------- URLs ---------- */

/** a URL of the app: ?page=<page>&...extra, with the kept parameters, then the hash */
function pageUrl(page, extra = {}, hash = "") {
  const q = new URLSearchParams();
  q.set("page", page);
  for (const [k, v] of Object.entries(extra)) if (v !== null && v !== undefined) q.set(k, String(v));
  for (const [k, v] of new URLSearchParams(location.search)) if (KEEP.includes(k)) q.set(k, v);
  return `?${q.toString()}${hash}`;
}

/** the section a hash belongs to: a record hash (#rv?..., #question?...) or an old section link (#crowns), else null (#round=N,
 *  #win=all, and the old #entry?... and #examples?... record hashes, which legacyView reads) */
function hashSection(hash) {
  const m = /^#([a-z][a-z-]*)(?:\?|$)/.exec(hash || "");
  if (!m || legacyView(hash)) return null;
  const sid = resolveSection(m[1]);
  return findSection(sid) ? sid : null;
}

function hashParams(hash) {
  const i = (hash || "").indexOf("?");
  return new URLSearchParams(i < 0 ? "" : hash.slice(i + 1));
}

const isView = (hash) => /^#rv(?:\?|$)/.test(hash || "");

/** the view parts of a link target, or null when it names none */
function viewOfTarget(t) {
  const v = {};
  for (const k of VIEW_KEYS) if (t[k] !== undefined && t[k] !== null && t[k] !== "" && t[k] !== false) v[k] = t[k];
  return Object.keys(v).length ? v : null;
}

/** the round page of `round` (null: the latest) showing `view` */
function roundTarget(round, view) {
  return { page: "round", query: { round }, hash: viewHash(view || {}), section: "roundview", round };
}

/** true when the record page that owns a target is this page: the question page, or the round page of the target's round */
function holds(t) {
  if (!t || !t.section || !app.ids.has(t.section)) return false;
  if (t.section === "roundview") return route.page === "round" && (t.round === null || t.round === undefined || t.round === selected);
  return true;
}

/** { page, query, hash, section, round? } of a link target, or null */
function resolveTarget(t) {
  if (typeof t === "string") {
    const old = legacyView(t);
    if (old) return roundTarget(old.round, old.view);
    if (isView(t)) return { page: "round", query: { round: route.page === "round" ? selected : null }, hash: t, section: "roundview", round: route.page === "round" ? selected : null };
    const sid = hashSection(t);
    if (!sid) return null;
    const record = RECORD_SECTIONS.includes(sid);
    return { page: pageOfSection(sid), query: {}, hash: record ? t : "", section: sid };
  }
  if (!t || typeof t !== "object") return null;
  if (t.entry) {
    const [r, u] = t.entry;
    return roundTarget(r, u !== null && u !== undefined ? { vs: u } : {});
  }
  if (t.question) return resolveTarget(questionHash(t.question, t.extra || {}));
  if (t.examples) {
    const [r, f] = t.examples;
    const old = legacyView(examplesHash(r, f || {}));
    return roundTarget(r, old ? old.view : {});
  }
  if (t.round !== undefined && t.round !== null && !t.page) {
    const view = viewOfTarget(t);
    return view ? roundTarget(t.round, view) : { page: "round", query: { round: t.round }, hash: "", section: null };
  }
  if (t.page) return { page: PAGES[t.page] ? t.page : DEFAULT_PAGE, query: t.page === "round" ? { round: t.round } : {}, hash: "", section: null };
  return null;
}

/** the hash a target sets on its own page: a view with nothing in it resets the round page's view */
const ownHash = (t) => t.hash || (t.section === "roundview" ? "#rv" : "");

function href(target) {
  const t = resolveTarget(target);
  if (!t) return "#";
  if (holds(t) && ownHash(t)) return ownHash(t);
  return pageUrl(t.page, t.query, t.hash);
}

/** load another page (one history entry). Every later move is ignored until the page is gone. */
function leave(url, replace = false) {
  if (route.leaving) return;
  route.leaving = true;
  tip.hide();
  if (replace) location.replace(url);
  else location.assign(url);
}

function go(target) {
  if (route.leaving) return;
  const t = resolveTarget(target);
  if (!t) return;
  if (holds(t) && ownHash(t)) {
    const h = ownHash(t);
    if (location.hash !== h) location.hash = h; // one history entry, as the link itself would make; the page follows hashchange
    if (t.section !== "roundview") scrollToSection(t.section);
    return;
  }
  if (t.section && !t.hash && app.ids.has(t.section)) {
    scrollToSection(t.section);
    return;
  }
  leave(pageUrl(t.page, t.query, t.hash));
}

let drawing = 0; // > 0 while sections are being drawn
let pendingScroll = null; // a section to scroll to once the current draw has settled

function scrollToSection(id, { smooth = true } = {}) {
  if (drawing) {
    pendingScroll = id; // asked for during a draw (a browser opening on its hash): scroll after the reader's place is restored
    return;
  }
  const t = document.getElementById(id);
  if (!t) return;
  const top = t.getBoundingClientRect().top;
  if (top >= 0 && top < window.innerHeight * 0.4) return; // already in view near the top: leave the reader where they are
  const reduce = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  t.scrollIntoView({ behavior: smooth && !reduce ? "smooth" : "auto", block: "start" });
}

function scrollTo(id) {
  if (route.leaving) return;
  const sid = resolveSection(id);
  if (app.ids.has(sid) && (sid !== "roundview" || route.page === "round")) {
    scrollToSection(sid);
    return;
  }
  const page = pageOfSection(sid);
  if (!page) return;
  const owns = hashSection(location.hash) === sid && RECORD_SECTIONS.includes(sid);
  const first = PAGES[page].sections[0].id === sid;
  const hash = owns ? location.hash : first ? "" : `#${sid}`;
  leave(pageUrl(page, {}, hash));
}

/** where a page loaded with this address should go instead, or null (old addresses, a record hash of another page). An old
 *  record hash on the round page of its own round, or with ?only=, is put in its new form here, in place. */
function redirectTarget() {
  const hash = location.hash;
  const old = legacyView(hash);
  if (onlyRaw) {
    if (old) {
      const q = new URLSearchParams(location.search);
      if (old.round !== null && !q.has("round")) q.set("round", String(old.round));
      replaceUrl(`${location.pathname}?${q.toString()}${viewHash(old.view)}`);
    }
    return null;
  }
  const page = params.get("page");
  const current = PAGES[page] ? page : DEFAULT_PAGE;
  if (page === "entry" || page === "examples" || old) {
    const q = Number(params.get("round"));
    const here = page === "round" && params.has("round") && Number.isInteger(q) ? q : null;
    const r = old && old.round !== null ? old.round : here;
    const h = viewHash(old ? old.view : {});
    if (page === "round" && (old === null || old.round === null || old.round === here)) {
      replaceUrl(`${location.pathname}${location.search}${h}`);
      return null;
    }
    return pageUrl("round", { round: r }, h);
  }
  const sid = hashSection(hash);
  if (!sid) return null;
  const target = pageOfSection(sid);
  if (!target || target === current) return null;
  if (RECORD_SECTIONS.includes(sid)) return pageUrl(target, {}, hash);
  return pageUrl(target, {}, PAGES[target].sections[0].id === sid ? "" : `#${sid}`);
}

/** clicks on record links whose page is not this page (and on old record links) go through the router */
function onLinkClick(e) {
  if (e.defaultPrevented || e.button !== 0 || e.metaKey || e.ctrlKey || e.shiftKey || e.altKey) return;
  const a = e.target instanceof Element ? e.target.closest("a[href]") : null;
  if (!a || (a.target && a.target !== "_self")) return;
  const raw = a.getAttribute("href");
  if (!/^#(examples|entry|question)\?/.test(raw)) return;
  const t = resolveTarget(raw);
  if (!t) return;
  if (!legacyView(raw) && holds(t)) return; // its record page is this one: the link works as it always did
  e.preventDefault();
  e.stopPropagation(); // the link's own handler would only scroll to a section that is not on this page
  go(raw);
}

/* ---------- selection and window ---------- */

function parseHash() {
  const m = /round=(\d+)/.exec(location.hash);
  return m ? Number(m[1]) : null;
}

function parseWin() {
  return /(?:^#|[&?])win=all(?:&|$)/.test(location.hash) ? "all" : "30";
}

const recordHash = () => /^#(question|rv)(?:\?|$)/.test(location.hash);

/** the board's selection and window in the hash (#round=N&win=all); a record hash only gets win=all added or removed */
function writeHash() {
  let hash;
  if (recordHash()) {
    hash = location.hash.replace(/&?win=all/, "");
    if (win === "all") hash += "&win=all";
  } else {
    const bits = [];
    if (selected !== null) bits.push(`round=${selected}`);
    if (win === "all") bits.push("win=all");
    hash = bits.length ? `#${bits.join("&")}` : "";
  }
  replaceUrl(location.pathname + location.search + hash);
}

/** the round page's round in the query (?round=N), keeping every other parameter and the hash */
function writeRoundQuery() {
  const q = new URLSearchParams(location.search);
  if (q.get("round") === String(selected)) return;
  q.set("round", String(selected));
  replaceUrl(`${location.pathname}?${q.toString()}${location.hash}`);
}

function notify(r) {
  window.dispatchEvent(new CustomEvent("aw:select-round", { detail: r }));
  for (const cb of [...listeners.values()].flat()) cb(r);
}

function setSelected(r, fromHash = false) {
  if (route.leaving) return;
  if (route.page === "round") {
    // the round page always shows one round: a new selection makes it that round's page, with the default view
    if (r === null || r === undefined || r === selected || !app.ix.rounds.has(r)) return;
    selected = r;
    writeRoundQuery();
    if (isView(location.hash)) replaceUrl(location.pathname + location.search);
    notify(r);
    renderAll();
    paintCrumbs();
    paintNav();
    return;
  }
  selected = r;
  if (!fromHash && !recordHash()) writeHash();
  notify(r);
}

/** the range a Progress page opens on: the address's (?r=), else the stored choice, else the default; clamped to the build */
function initialRange(core) {
  let stored = null;
  try {
    stored = localStorage.getItem(RANGE_KEY);
  } catch {
    stored = null; // no storage in this browser
  }
  const fromAddress = new URLSearchParams(location.search).get("r");
  return clampSpec((fromAddress !== null ? readSpec(fromAddress) : readSpec(stored)) || DEFAULT_RANGE, roundAxis(core));
}

/** the range in the address: ?r=<spec>, none for the default; the rest of the address is kept */
function writeRange() {
  const q = new URLSearchParams(location.search);
  if (range === DEFAULT_RANGE) q.delete("r");
  else q.set("r", range);
  const s = q.toString();
  const url = `${location.pathname}${s ? `?${s}` : ""}${location.hash}`;
  if (url !== `${location.pathname}${location.search}${location.hash}`) replaceUrl(url);
}

function setRange(spec) {
  if (!rangePage() || route.leaving) return;
  const s = clampSpec(readSpec(String(spec ?? "")) || DEFAULT_RANGE, roundAxis(app.core));
  if (s === range) return;
  range = s;
  try {
    localStorage.setItem(RANGE_KEY, s);
  } catch {
    // the choice then lasts while the address keeps it
  }
  writeRange();
  renderAll();
}

function setWin(mode, fromHash = false) {
  win = mode === "all" ? "all" : "30";
  if (!fromHash) writeHash();
  const sec = app.list.find((s) => s.id === "board");
  if (sec) renderSection(sec);
}

/** The round page follows its address: the ?round= of a history entry the reader went Back to. */
function followUrlRound() {
  if (route.page !== "round") return;
  const q = Number(new URLSearchParams(location.search).get("round"));
  const r = Number.isInteger(q) && q > 0 && app.ix.rounds.has(q) ? q : null;
  if (r === null || r === selected) return;
  selected = r;
  notify(r);
  renderAll();
  paintNav();
}

let urlTimer = null;
function onUrlRewritten() {
  clearTimeout(urlTimer);
  urlTimer = setTimeout(() => {
    if (route.leaving || !app.core) return;
    followUrlRound();
    paintCrumbs();
  }, 0);
}

/** Back or Forward between two entries that differ in more than the hash (the round page rewrites ?round=, the theme switch
 *  ?theme=) fires popstate but no hashchange: send the hashchange the record pages and the shell listen for. */
function onPopState() {
  const before = lastUrl;
  lastUrl = location.href;
  const base = (u) => u.split("#")[0];
  const frag = (u) => (u.includes("#") ? u.slice(u.indexOf("#")) : "");
  if (base(before) === base(location.href)) return; // only the hash moved: the browser fires hashchange itself
  if (frag(before) !== frag(location.href)) window.dispatchEvent(new HashChangeEvent("hashchange", { oldURL: before, newURL: location.href }));
  else if (!route.leaving && app.core) {
    followUrlRound();
    paintCrumbs();
  }
}

function onHashChange() {
  lastUrl = location.href;
  if (route.leaving) return;
  const old = legacyView(location.hash);
  if (old) {
    // an old record hash set by code, or brought back by Back: the round page's view of that round, in place when it is this one
    const t = roundTarget(old.round !== null ? old.round : route.page === "round" ? selected : null, old.view);
    if (holds(t)) {
      replaceUrl(location.pathname + location.search + t.hash);
      window.dispatchEvent(new HashChangeEvent("hashchange", { newURL: location.href }));
    } else leave(pageUrl(t.page, t.query, t.hash), true);
    return;
  }
  const sid = hashSection(location.hash);
  // a record hash set by code for a record page that is not this one: open that page in place of the entry that hash made
  if (sid && RECORD_SECTIONS.includes(sid) && !app.ids.has(sid)) {
    const t = resolveTarget(location.hash);
    if (t) leave(pageUrl(t.page, t.query, t.hash), true);
    return;
  }
  if (route.page === "round") followUrlRound();
  else {
    const r = parseHash();
    if (r !== selected) setSelected(r, true);
    const w = parseWin();
    if (w !== win) setWin(w, true);
  }
  if (sid && !RECORD_SECTIONS.includes(sid)) scrollTo(sid); // an old section link such as #crowns
  paintCrumbs();
}

/* ---------- rendering ---------- */

function makeCtx(id) {
  return {
    core: app.core,
    ix: app.ix,
    page: route.page,
    has: (sid) => app.ids.has(resolveSection(sid)),
    href,
    go,
    scrollTo,
    get selected() {
      return selected;
    },
    get win() {
      return win;
    },
    setWin: (m) => setWin(m),
    get range() {
      return rangePage() ? range : undefined;
    },
    setRange: (spec) => setRange(spec),
    rerender: () => {
      const sec = app.list.find((s) => s.id === id);
      if (sec) renderSection(sec);
    },
    select: (r) => setSelected(r),
    onSelect: (cb) => {
      if (!listeners.has(id)) listeners.set(id, []);
      listeners.get(id).push(cb);
    },
  };
}

function renderOne(sec, mount) {
  listeners.delete(sec.id);
  try {
    sec.render(mount, app.core, makeCtx(sec.id));
  } catch (err) {
    console.error(`section ${sec.id} failed`, err);
    mount.replaceChildren(el("div", { class: "sec-error", role: "alert" }, el("strong", {}, "This part of the page failed to draw. "), el("code", {}, String(err && err.message ? err.message : err))));
  }
}

/* ---- keeping the reader's place while sections are drawn again ---- */

const SCROLLERS = '[class*="scroll"]'; // inner scrollers whose class names it: ui-table-scroll, ft-scroll, en-pick-list.scroll

function captureUi(root) {
  const seen = new Map();
  const details = [];
  for (const d of root.querySelectorAll("details")) {
    const t = (d.querySelector(":scope > summary")?.textContent || "").trim();
    const n = seen.get(t) || 0;
    seen.set(t, n + 1);
    if (d.open) details.push(`${t}\u0000${n}`);
  }
  const expanded = [...root.querySelectorAll("button[aria-expanded]")].map((b, i) => (b.getAttribute("aria-expanded") === "true" ? i : -1)).filter((i) => i >= 0);
  const scrollers = [...root.querySelectorAll(SCROLLERS)].map((e) => [e.scrollLeft, e.scrollTop]);
  return { details, expanded, scrollers };
}

function restoreUi(root, snap) {
  const seen = new Map();
  const want = new Set(snap.details);
  for (const d of root.querySelectorAll("details")) {
    const t = (d.querySelector(":scope > summary")?.textContent || "").trim();
    const n = seen.get(t) || 0;
    seen.set(t, n + 1);
    if (want.has(`${t}\u0000${n}`)) {
      d.open = true;
      d.dispatchEvent(new Event("toggle")); // lazily built tables (table views) are built now, so the page height is final before the scroll is restored
    }
  }
  const buttons = [...root.querySelectorAll("button[aria-expanded]")];
  for (const i of snap.expanded) if (buttons[i] && buttons[i].getAttribute("aria-expanded") === "false") buttons[i].click();
  const sc = [...root.querySelectorAll(SCROLLERS)];
  if (sc.length === snap.scrollers.length) sc.forEach((e, i) => ((e.scrollLeft = snap.scrollers[i][0]), (e.scrollTop = snap.scrollers[i][1])));
}

/** the section at the top of the viewport and where its top edge is, so the same content stays under the reader's eye */
function captureScroll() {
  let anchor = null;
  for (const sec of app.list) {
    const e = document.getElementById(sec.id);
    if (!e) continue;
    const r = e.getBoundingClientRect();
    if (r.top <= 4 && r.bottom > 0) anchor = { id: sec.id, off: r.top };
  }
  return { y: window.scrollY, anchor };
}

function restoreScroll(s) {
  const e = s.anchor && document.getElementById(s.anchor.id);
  if (e) window.scrollBy({ top: e.getBoundingClientRect().top - s.anchor.off, left: 0, behavior: "instant" });
  else window.scrollTo({ top: s.y, left: 0, behavior: "instant" });
}

/** after a draw: put the reader back where they were, again once anything that settles a task later has settled, then carry
 *  out a scroll a section asked for during the draw */
function settle(scroll) {
  refreshRel();
  tickNodes();
  restoreScroll(scroll);
  setTimeout(() => {
    restoreScroll(scroll);
    if (pendingScroll) {
      const id = pendingScroll;
      pendingScroll = null;
      scrollToSection(id, { smooth: false });
    }
  }, 0);
}

function renderSection(sec) {
  const mount = app.mounts.get(sec.id);
  if (!mount) return;
  const scroll = captureScroll();
  const snap = captureUi(mount);
  tip.hide();
  drawing++;
  try {
    renderOne(sec, mount);
    restoreUi(mount, snap);
  } finally {
    drawing--;
  }
  settle(scroll);
}

/** draw every section of the page again (or those `which` keeps), keeping the reader's place */
function renderAll(which = () => true) {
  const scroll = captureScroll();
  tip.hide();
  drawing++;
  try {
    for (const sec of app.list) {
      if (!which(sec)) continue;
      const mount = app.mounts.get(sec.id);
      const snap = captureUi(mount);
      renderOne(sec, mount);
      restoreUi(mount, snap);
    }
  } finally {
    drawing--;
  }
  settle(scroll);
}

/* ---------- the top bar: page links, the latest round, the age of the data ---------- */

/** "Latest round · 185": the record of the newest closed round, with a dot when a round is open now */
function latestLink() {
  const m = app.core && app.core.meta;
  const r = m ? m.latest_round : null;
  if (!Number.isInteger(r)) return null;
  const lv = app.core.live;
  const open = lv && Number.isInteger(lv.round) && lv.round > r ? lv.round : null;
  return el(
    "a",
    { href: pageUrl("round", { round: r }), class: "nav-latest", "aria-current": route.page === "round" && selected === r ? "page" : null },
    "Latest round · ",
    open !== null ? el("span", { class: "nav-live", role: "img", title: `Round ${open} is open`, "aria-label": `Round ${open} is open` }) : null,
    String(r)
  );
}

function paintNav() {
  const nav = document.getElementById("pages");
  const brand = document.getElementById("brand");
  brand.setAttribute("href", pageUrl(DEFAULT_PAGE));
  if (only) {
    nav.hidden = true;
    return;
  }
  const cur = route.page;
  const parent = PAGES[cur].parent || null;
  const latest = latestLink();
  const onLatest = Boolean(latest && latest.getAttribute("aria-current"));
  nav.replaceChildren(
    ...NAV.flatMap((p) => {
      const a = el("a", { href: pageUrl(p), "aria-current": p === cur ? "page" : p === parent && !onLatest ? "true" : null }, PAGES[p].label);
      return p === "rounds" && latest ? [a, latest] : [a];
    })
  );
}

function banner(msg, detail) {
  const b = document.getElementById("error-banner");
  b.hidden = false;
  b.replaceChildren(el("strong", {}, msg), " ", detail ? el("code", {}, detail) : "");
}

let freshState = null;
const upd = { at: null, failing: false };

function warnIcon() {
  const warn = svgEl("svg", { viewBox: "0 0 16 16", "aria-hidden": "true" });
  warn.append(svgEl("path", { d: "M8 2L14.2 13H1.8Z", fill: "none", stroke: "currentColor", "stroke-width": 1.6, "stroke-linejoin": "round" }), svgEl("path", { d: "M8 6.4v3.2", stroke: "currentColor", "stroke-width": 1.6, "stroke-linecap": "round" }));
  return warn;
}

function buildFreshness(core) {
  const slot = document.getElementById("fresh");
  const m = core.meta;
  const at = m.last_refresh_at ?? m.built_at;
  const warn = warnIcon();
  warn.style.display = "none";
  const main = el("span", { class: "fresh-main" }, warn, el("span", {}, "Data from ", el("b", {}, relSpan(at))));
  slot.replaceChildren(main, el("span", { class: "fresh-upd", id: "upd-note", "aria-live": "polite" }));
  freshState = { main, warn, at, ok: m.last_refresh_ok };
  tickFreshness();
  paintUpdated();
}

/** the quiet note after a self-update ("updated 3 min ago"), or the watch-toned failure note */
function paintUpdated() {
  const n = document.getElementById("upd-note");
  if (!n) return;
  n.className = "fresh-upd";
  n.replaceChildren();
  if (upd.failing) {
    n.classList.add("bad");
    n.append(warnIcon(), "could not reach the data, retrying");
  } else if (upd.at !== null) {
    n.append(relSpan(upd.at, "updated "));
  }
}

/** Recomputes the stale mark from the clock. Touches only the top bar; no chart is drawn again. */
function tickFreshness() {
  if (!freshState) return;
  const { main, warn, at, ok } = freshState;
  const age = nowSec() - at;
  const stale = ok === false || age > STALE_AFTER_S;
  warn.style.display = stale ? "" : "none";
  const why = ok === false ? "The last refresh of the public data failed, so these numbers are older than they look." : `The public data was last refreshed ${fmtRel(at)}, more than 90 minutes ago.`;
  main.title = stale ? why : "";
  main.classList.toggle("stale", stale);
}

/* ---------- breadcrumb and title of the record pages ---------- */

function crumbParts() {
  const rounds = { text: "Rounds", href: pageUrl("rounds") };
  if (route.page === "round") return [rounds, { text: `Round ${selected}` }];
  if (route.page === "question") {
    const id = hashSection(location.hash) === "question" ? (hashParams(location.hash).get("id") || "").trim() : "";
    return [{ text: id ? ["Question ", mono(id)] : "Question" }];
  }
  return null;
}

function plainText(parts) {
  return parts.map((p) => (Array.isArray(p.text) ? p.text.map((x) => (x instanceof Node ? x.textContent : x)).join("") : p.text)).join(" › ");
}

function paintCrumbs() {
  const slot = document.getElementById("crumbs");
  const parts = only ? null : crumbParts();
  if (slot) slot.replaceChildren(...(parts ? [crumbs(parts)] : []));
  const name = parts ? plainText(parts.slice(-2)) : route.page === DEFAULT_PAGE || only ? "" : PAGES[route.page].label;
  document.title = name ? `${name} · Affine Watch` : "Affine Watch";
}

/* ---------- footer ---------- */

function buildFooter(core) {
  const foot = document.getElementById("foot");
  const openNotes = foot.querySelector("details.notes")?.open;
  const openGloss = foot.querySelector("details.gloss-d")?.open;
  const m = core.meta;
  const inner = el("div", { class: "wrap foot-in" });
  inner.append(el("p", {}, `Rounds ${m.window_start} to ${m.latest_round}. Times are relative to now.`));
  if (m.notes.length) inner.append(el("details", { class: "notes", open: openNotes || null }, el("summary", {}, "Method notes"), el("div", { class: "notes-l" }, ...m.notes.map((n) => el("p", {}, n)))));
  const g = Object.entries(m.glossary || {});
  if (g.length) {
    const dl = el("dl", { class: "gloss" });
    for (const [k, v] of g) dl.append(el("div", {}, el("dt", {}, k), el("dd", {}, v)));
    inner.append(el("details", { class: "gloss-d", open: openGloss || null }, el("summary", {}, "Glossary of terms used on this page"), dl));
  }
  const links = PUBLIC.map(([key, label, url]) => el("a", { href: (m.links && m.links[key]) || url, target: "_blank", rel: "noopener" }, label));
  inner.append(el("p", { class: "foot-links" }, "On affine.io: ", ...links.flatMap((a, i) => (i ? [", ", a] : [a]))));
  foot.replaceChildren(inner);
}

/* ---------- data ---------- */

function validate(core) {
  if (!core || typeof core !== "object") throw new Error("core.json is not an object");
  const need = ["meta", "tripwires", "markers", "rounds", "entries", "batches", "z_eras"];
  const missing = need.filter((k) => !(k in core));
  if (missing.length) throw new Error(`core.json is missing: ${missing.join(", ")}`);
  if (!Array.isArray(core.rounds) || !core.rounds.length) throw new Error("core.json has no rounds");
  for (const k of ["built_at", "window_start", "latest_round", "latest_closed_at", "glossary", "group_labels", "links"]) {
    if (!(k in core.meta)) throw new Error(`core.meta.${k} is missing`);
  }
  core.meta.notes = core.meta.notes || [];
  core.consensus_wrong = core.consensus_wrong || [];
  core.events = core.events || [];
  core.flagged_entries = core.flagged_entries || [];
  for (const t of core.tripwires) t.series = t.series || [];
  return core;
}

async function loadCore(bust = false) {
  const res = await fetch(bust ? `data/core.json?t=${Date.now()}` : "data/core.json", { cache: bust ? "no-store" : "no-cache" });
  if (!res.ok) throw new Error(`data/core.json returned ${res.status}`);
  return validate(await res.json());
}

/** a new build arrived: take it in and draw every section again in place */
function applyCore(core) {
  app.core = core;
  app.ix = indexCore(core);
  if (rangePage()) {
    range = clampSpec(range, roundAxis(core)); // the build's rounds may have moved under a typed range
    writeRange();
  }
  buildFreshness(core);
  buildFooter(core);
  paintNav();
  renderAll();
  paintCrumbs();
}

/** the round the round page shows: ?round=N (as the address reads now: ?only= may have taken it from an old hash), else the
 *  latest closed round */
function pageRound(core, ix) {
  const p = new URLSearchParams(location.search);
  const q = Number(p.get("round"));
  if (p.has("round") && Number.isInteger(q) && ix.rounds.has(q)) return q;
  return ix.rounds.has(core.meta.latest_round) ? core.meta.latest_round : core.rounds[core.rounds.length - 1].round;
}

/** when the theme switch moves and the address forces a theme, the address follows the switch */
function syncThemeParam() {
  const q = new URLSearchParams(location.search);
  if (!q.has("theme")) return;
  const m = currentTheme();
  if (m === "system") q.delete("theme");
  else q.set("theme", m);
  const s = q.toString();
  replaceUrl(`${location.pathname}${s ? `?${s}` : ""}${location.hash}`);
  paintNav();
  paintCrumbs();
}

async function boot() {
  const to = redirectTarget();
  if (to) {
    location.replace(to);
    return;
  }
  route.page = only ? pageOfSection(only) || DEFAULT_PAGE : PAGES[params.get("page")] ? params.get("page") : DEFAULT_PAGE;
  document.body.dataset.page = route.page;
  initTheme(document.getElementById("theme-slot"));
  paintNav();
  refreshTimer();
  let core;
  try {
    core = await loadCore();
  } catch (err) {
    console.error(err);
    banner("The data could not be loaded.", String(err && err.message ? err.message : err));
    document.getElementById("main").replaceChildren();
    return;
  }
  if ((core.meta.notes || []).some((n) => String(n).startsWith("FIXTURE:"))) {
    document.body.prepend(el("div", { class: "banner", role: "alert", style: { margin: "0", borderRadius: "0", fontWeight: "600", textAlign: "center" } }, "Illustrative fixture data: do not read numbers from this page"));
  }
  buildFreshness(core);
  const ix = indexCore(core);
  app.core = core;
  app.ix = ix;
  if (rangePage()) {
    range = initialRange(core);
    writeRange();
  }

  const main = document.getElementById("main");
  main.replaceChildren();
  const list = only ? [findSection(only)].filter(Boolean) : PAGES[route.page].sections;
  if (!list.length) {
    banner(`No section called "${onlyRaw}".`, allSectionIds().join(", "));
    return;
  }
  app.list = list;
  app.ids = new Set(list.map((s) => s.id));
  main.classList.toggle("is-record", !only && Boolean(PAGES[route.page].record));
  if (!only && PAGES[route.page].record) main.append(el("div", { id: "crumbs", class: "crumbs-slot" }));
  for (const sec of list) {
    const mount = el("div", { class: "sec-body", id: `${sec.id}-mount` });
    app.mounts.set(sec.id, mount);
    main.append(el("section", { class: "sec", id: sec.id, "aria-labelledby": sec.title ? `${sec.id}-h` : null }, sec.title ? el("div", { class: "sec-head" }, el("h2", { id: `${sec.id}-h` }, sec.title)) : null, mount));
  }
  buildFooter(core);

  if (route.page === "round") {
    selected = pageRound(core, ix);
    if (!only) writeRoundQuery();
  } else {
    const startSel = parseHash();
    if (startSel !== null && ix.rounds.has(startSel)) selected = startSel;
  }
  win = parseWin();
  paintNav();
  paintCrumbs();
  history.replaceState = function replaceState(state, unused, url) {
    nativeReplace(state, unused, url);
    lastUrl = location.href;
    onUrlRewritten();
  };
  document.addEventListener("click", onLinkClick, true);
  renderAll();

  // redraw on theme change and width change
  let timer = null;
  const later = () => {
    clearTimeout(timer);
    timer = setTimeout(() => renderAll(), 120);
  };
  window.addEventListener("aw:theme", () => {
    syncThemeParam();
    later();
  });
  let lastW = window.innerWidth;
  window.addEventListener("resize", () => {
    if (window.innerWidth !== lastW) {
      lastW = window.innerWidth;
      later();
    }
  });
  window.addEventListener("hashchange", onHashChange);
  window.addEventListener("popstate", onPopState);
  window.addEventListener("pageshow", (e) => {
    if (e.persisted) route.leaving = false; // back from the page cache: this page is live again
  });

  // an old section link (#over-time on the Monitor) scrolls to that section once the first draw has settled
  const sid = hashSection(location.hash);
  if (sid && !RECORD_SECTIONS.includes(sid) && app.ids.has(sid)) pendingScroll = sid;

  // the page keeps itself current: poll data/version.json (off with ?nopoll=1; window.__awForceUpdate() still works)
  startLive({
    loaded: () => ({ id: app.core.meta.build_id || "", builtAt: app.core.meta.built_at }),
    fetchCore: () => loadCore(true),
    apply: (c) => {
      try {
        applyCore(c);
      } catch (err) {
        console.error("applying the new build failed", err);
      }
    },
    onStatus: (st) => {
      if ("failing" in st) upd.failing = st.failing;
      if (st.updatedAt !== undefined) {
        upd.at = st.updatedAt;
        upd.failing = false;
      }
      paintUpdated();
    },
    enabled: params.get("nopoll") !== "1",
  });
}

/** every 30 s: relative times and running durations move on; no chart is drawn again */
function refreshTimer() {
  const tick = () => {
    refreshRel();
    tickNodes();
    tickFreshness();
  };
  setInterval(tick, 30000);
  document.addEventListener("visibilitychange", () => document.visibilityState === "visible" && tick());
}

boot().catch((err) => {
  console.error(err);
  banner("The page failed to start.", String(err && err.message ? err.message : err));
});
