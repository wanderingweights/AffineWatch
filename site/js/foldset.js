// foldset.js - a page's blocks behind fold-outs, as Progress and Exploits show them: each block is the round page's fold-out
// (roundfile.js foldOut: a bordered row with a chevron, the block's name and a one-line summary of its key reading, Show /
// Hide). Looks: css/roundview.css (rv-folds, rv-fo).
//
//   foldSet({ page, host, folds, linked }) -> { drawOpen(), set(id, { summary, mark }), drop(id), has(id) }
//     folds   [{ id, name, summary, mark?, key?, cls?, draw?(body) }] in page order. summary: the text (or nodes) of the closed
//             line; null: none; undefined: still loading (the line shows the name alone). mark: a state mark shown next to
//             the summary (a block that carries one keeps it when folded). No draw: a plain line with nothing to open.
//     linked  (hash) -> the id of the fold an address opens, or null
//   The body of a closed fold is not drawn at all: it is drawn the first time the fold opens (charts measure their width
//   then), and again on every draw of the page while it is open; drawOpen() draws the open ones once the page is in place.
//   Open or closed: what the reader did in this visit, else their stored choice (localStorage `key`, by default
//   "aw-fold-<page>-<id>" = "open" | "closed", written only on the reader's own click), else closed. An address that names
//   a fold (linked) opens it and scrolls to it, storing nothing, once per address: on the first draw and on hashchange.
//   A heading at the top of a body that repeats the fold's name is kept for screen readers only.

import { el } from "./util.js";
import { foldOut } from "./roundfile.js";

const visits = new Map(); // page -> { state: Map id -> open (this visit), hash: the address last followed, current: the latest set }
let hooked = false;

function visit(page) {
  if (!visits.has(page)) visits.set(page, { state: new Map(), hash: null, current: null });
  return visits.get(page);
}

function stored(key) {
  try {
    const v = localStorage.getItem(key);
    return v === "open" ? true : v === "closed" ? false : null;
  } catch {
    return null; // no storage in this browser: the default
  }
}

function store(key, open) {
  try {
    localStorage.setItem(key, open ? "open" : "closed");
  } catch {
    // the choice then lasts for this visit only
  }
}

const words = (s) => String(s || "").replace(/\s+/g, " ").trim().toLowerCase();

/** the first heading of a body, when it repeats the fold's name: read by screen readers, not shown twice */
function trimHead(body, name) {
  const h = body.querySelector(".ui-fig-name, .ui-block-title");
  if (h && !h.classList.contains("sr-only") && words(h.textContent).startsWith(words(name))) h.classList.add("sr-only");
}

/** scroll a fold into view once the page has settled: main.js puts the reader back where they were after every draw (on a
 *  timer), and a page opening draws more than once in its first moments (the data, the web font), each draw restoring the
 *  place it found; by id, as a draw in between replaces the element */
const SETTLE_MS = 150;
function scrollLater(id) {
  setTimeout(() => document.getElementById(id)?.scrollIntoView({ block: "start", behavior: "auto" }), SETTLE_MS);
}

/** the summary line's text part: the reading after the name, then the mark */
function setLine(d, summary, mark) {
  const text = d.querySelector(":scope > summary .rv-fo-text, :scope > .rv-fo-line .rv-fo-text");
  if (!text) return;
  if (summary !== undefined) {
    let r = text.querySelector(":scope > .rv-fo-read");
    if (summary === null || summary === "") r?.remove();
    else {
      if (!r) {
        r = el("span", { class: "rv-fo-read" });
        text.querySelector(":scope > .rv-fo-name")?.after(r);
      }
      r.replaceChildren(...[summary].flat().filter((x) => x !== null && x !== undefined));
    }
  }
  if (mark !== undefined) {
    text.querySelector(":scope > .rv-fo-mark")?.remove();
    if (mark) text.append(el("span", { class: "rv-fo-mark" }, mark));
  }
}

export function foldSet({ page, host, folds, linked = () => null }) {
  const V = visit(page);
  const items = new Map();
  for (const f of folds) {
    const key = f.key || `aw-fold-${page}-${f.id}`;
    const body = f.draw ? el("div", { class: "fs-body" }) : null;
    const open = Boolean(f.draw) && (V.state.get(f.id) ?? stored(key) ?? false);
    const it = { f, key, body, drawn: false, el: null };
    it.el = foldOut({
      name: f.name,
      reading: f.summary === undefined ? null : f.summary,
      mark: f.mark || null,
      open,
      body,
      cls: ["fs-fold", f.cls].filter(Boolean).join(" "),
      onToggle: (now, byReader) => {
        V.state.set(f.id, now);
        if (byReader) store(key, now);
        if (now) drawBody(it);
      },
    });
    it.el.id = f.id;
    it.el.dataset.fold = f.id;
    items.set(f.id, it);
    host.append(it.el);
  }

  function drawBody(it) {
    if (it.drawn || !it.body || !it.el.isConnected) return;
    it.drawn = true;
    try {
      it.f.draw(it.body);
    } catch (err) {
      console.error(`the fold-out ${it.f.id} failed`, err);
      it.body.replaceChildren(el("div", { class: "sec-error", role: "alert" }, el("strong", {}, "This part of the page failed to draw. "), el("code", {}, String(err && err.message ? err.message : err))));
    }
    trimHead(it.body, it.f.name);
    // a body drawn later (its data still loading) or again in place (a switch inside it) gets the same treatment
    new MutationObserver(() => trimHead(it.body, it.f.name)).observe(it.body, { childList: true, subtree: true });
  }

  /** open the fold an address names, scroll to it; nothing is stored */
  function follow() {
    if (location.hash === V.hash) return;
    V.hash = location.hash;
    const id = linked(location.hash);
    const it = id ? items.get(id) : null;
    if (!it || !it.body) return;
    V.state.set(id, true);
    if (!it.el.open) it.el.open = true;
    drawBody(it);
    scrollLater(id);
  }

  const S = {
    /** draw the bodies of the open folds, then, on the page's first draw of this visit, follow its address (later ones come
     *  through hashchange: an address the page rewrites itself, such as the selected round, is not followed again) */
    drawOpen() {
      for (const it of items.values()) if (it.el.open) drawBody(it);
      if (V.hash === null) follow();
    },
    set(id, { summary, mark } = {}) {
      const it = items.get(id);
      if (it) setLine(it.el, summary, mark);
    },
    drop(id) {
      const it = items.get(id);
      if (!it) return;
      it.el.remove();
      items.delete(id);
    },
    has: (id) => items.has(id),
    follow,
  };
  V.current = S;
  if (!hooked) {
    hooked = true;
    window.addEventListener("hashchange", () => {
      for (const v of visits.values()) if (v.current) v.current.follow();
    });
  }
  return S;
}
