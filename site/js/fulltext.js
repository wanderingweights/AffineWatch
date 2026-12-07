// fulltext.js - the "Show full output" control shared by the Examples browser and the flagged-entry view.
//
// Long answers are stored as an excerpt (head, a gap, tail) in the page's data. The complete text lives in lazily loaded gzip
// files under data/full/ (see the path helpers below). A block made by fullBlock() shows the excerpt with a control in place of
// the gap; the control fetches the file, decompresses it in the browser and swaps the excerpt for a scrollable panel with
//   - a find box (raw-text search, match count, next / previous, Enter and Shift+Enter, matches highlighted),
//   - a monospace / reading-face toggle, a shorter / taller control and a drag grip for the height,
//   - a collapse control that returns to the excerpt.
// The text is built from text nodes (never innerHTML). When the caller's "render maths" toggle is on the panel typesets the
// maths through the caller's `inline` function; matches are then counted and scrolled to but not highlighted.
//
// UI state (open, query, face, height, scroll) lives in the module-level map STATE under the block's key, so a re-render of
// the section (theme, resize, live update, maths toggle) restores it.
//
// Whole items, for the lanes of the round page (lanes.js):
//   fetchItem(path, { signal }) -> Promise<item>   the stored item decompressed and parsed: { text, ...its fields } (an answer
//                                                  has outcome, chars, tokens, extracted; a training row has prompt, reward,
//                                                  chars). Cached by path. Several callers share one download, which is
//                                                  cancelled only when every caller's signal has aborted. Rejects with a
//                                                  FullError: missing, network, http, nodecompress, decompress, parse, aborted
//   cachedItem(path) -> item | null                the item when it is already cached

import { el, fmtInt } from "./util.js";

const ROOT = "data/full";
const CACHE_LIMIT = 20 * 1024 * 1024; // bytes of cached text (two bytes per character)
const ITEM_LIMIT = 40 * 1024 * 1024; // bytes of cached whole items
const MAX_MATCHES = 5000;
const DEFAULT_H = 0; // 0: the CSS default (60vh)

/* ------------------------------------------------------------------ paths and the index of what exists */

export const pad6 = (r) => String(r).padStart(6, "0");
export const qFile = (qid) => String(qid).replace(/[:/]/g, "_");

export const trainPath = (round, row) => `${ROOT}/r${pad6(round)}/train/${row}.json.gz`;
export const headPath = (round, qid, sample) => `${ROOT}/r${pad6(round)}/head/${qFile(qid)}-${sample}.json.gz`;
export const winnerPath = (round, qid) => `${ROOT}/r${pad6(round)}/winner/${qFile(qid)}-0.json.gz`;
export const entryPath = (round, uid, qid) => `${ROOT}/r${pad6(round)}/entry-u${uid}/${qFile(qid)}.json.gz`;

const IDX = { status: "idle", data: null, at: 0, promise: null };

/** Fetch data/full/index.json (at most once per `maxAge` ms). Resolves to the index, or null when it is not published. */
export function loadFullIndex(maxAge = 60000) {
  if (IDX.promise) return IDX.promise;
  if (IDX.status !== "idle" && Date.now() - IDX.at < maxAge) return Promise.resolve(IDX.data);
  IDX.promise = fetch(`${ROOT}/index.json`, { cache: "no-cache" })
    .then(async (res) => {
      if (!res.ok) {
        IDX.status = res.status === 404 ? "missing" : "error";
        IDX.data = null;
      } else {
        IDX.data = await res.json();
        IDX.status = "ok";
      }
    })
    .catch(() => {
      IDX.status = "error";
      IDX.data = null;
    })
    .then(() => {
      IDX.at = Date.now();
      IDX.promise = null;
      return IDX.data;
    });
  return IDX.promise;
}

export const fullIndexStatus = () => IDX.status;

function roundInfo(round) {
  return IDX.status === "ok" && IDX.data && IDX.data.rounds ? IDX.data.rounds[String(round)] || null : undefined;
}

/** true / false when the index says whether the file exists, null while that is not known (then the fetch is simply tried). */
function known(round, pick) {
  const info = roundInfo(round);
  if (info === undefined) return null;
  return info ? pick(info) : false;
}
export const hasTrain = (round) => known(round, (i) => Number(i.train) > 0);
export const hasHead = (round) => known(round, (i) => Boolean(i.head));
export const hasWinner = (round) => known(round, (i) => Boolean(i.winner));
export const hasEntry = (round, uid) => known(round, (i) => Array.isArray(i.entries) && i.entries.includes(uid));

/* ------------------------------------------------------------------ fetching and the text cache */

export class FullError extends Error {
  constructor(code, message) {
    super(message);
    this.code = code;
  }
}

const cache = new Map(); // path -> { text, lower, bytes }
const inflight = new Map();
let cacheBytes = 0;

function remember(path, text) {
  const rec = { text, lower: null, bytes: text.length * 2 };
  cache.set(path, rec);
  cacheBytes += rec.bytes;
  for (const [k, v] of cache) {
    if (cacheBytes <= CACHE_LIMIT || k === path) break;
    cache.delete(k);
    cacheBytes -= v.bytes;
  }
  return rec;
}

function cached(path) {
  const rec = cache.get(path);
  if (rec) {
    cache.delete(path); // most recently used goes last
    cache.set(path, rec);
  }
  return rec || null;
}

async function gunzip(buf) {
  if (typeof DecompressionStream === "undefined") throw new FullError("nodecompress", "This browser cannot decompress the stored text");
  const stream = new Blob([buf]).stream().pipeThrough(new DecompressionStream("gzip"));
  return new Response(stream).text();
}

const aborted = () => new FullError("aborted", "The load was stopped");

/** One stored item: fetched, decompressed when gzip, parsed and checked to carry a text. */
async function download(path, signal) {
  let res;
  try {
    res = await fetch(path, signal ? { signal } : undefined);
  } catch (err) {
    if (signal && signal.aborted) throw aborted();
    throw new FullError("network", "The full text could not be fetched");
  }
  if (res.status === 404) throw new FullError("missing", "The full text of this item is not stored");
  if (!res.ok) throw new FullError("http", `The full text could not be fetched (HTTP ${res.status})`);
  let buf;
  try {
    buf = await res.arrayBuffer();
  } catch (err) {
    if (signal && signal.aborted) throw aborted();
    throw new FullError("network", "The full text could not be fetched");
  }
  const b = new Uint8Array(buf, 0, Math.min(2, buf.byteLength));
  const gz = b.length === 2 && b[0] === 0x1f && b[1] === 0x8b;
  let json;
  try {
    json = gz ? await gunzip(buf) : new TextDecoder().decode(buf);
  } catch (err) {
    if (err instanceof FullError) throw err;
    throw new FullError("decompress", "The stored text could not be decompressed");
  }
  let obj;
  try {
    obj = JSON.parse(json);
  } catch (err) {
    throw new FullError("parse", "The stored text is not valid");
  }
  if (!obj || typeof obj.text !== "string") throw new FullError("parse", "The stored text is not valid");
  return obj;
}

function fetchText(path) {
  const hit = cached(path);
  if (hit) return Promise.resolve(hit);
  if (inflight.has(path)) return inflight.get(path);
  const p = download(path)
    .then((obj) => remember(path, obj.text))
    .finally(() => inflight.delete(path));
  inflight.set(path, p);
  return p;
}

/* ------------------------------------------------------------------ whole items */

const items = new Map(); // path -> { item, bytes }, least recently used first
const itemFlight = new Map(); // path -> { promise, ctl, waiters }
let itemBytes = 0;

function keepItem(path, item) {
  const bytes = item.text.length * 2 + 512;
  const had = items.get(path);
  if (had) itemBytes -= had.bytes;
  items.delete(path);
  items.set(path, { item, bytes });
  itemBytes += bytes;
  for (const [k, v] of items) {
    if (itemBytes <= ITEM_LIMIT || k === path) break;
    items.delete(k);
    itemBytes -= v.bytes;
  }
}

export function cachedItem(path) {
  const hit = items.get(path);
  if (!hit) return null;
  items.delete(path); // most recently used goes last
  items.set(path, hit);
  return hit.item;
}

export function fetchItem(path, { signal } = {}) {
  const hit = cachedItem(path);
  if (hit) return Promise.resolve(hit);
  if (signal && signal.aborted) return Promise.reject(aborted());
  let f = itemFlight.get(path);
  if (!f) {
    const ctl = typeof AbortController === "function" ? new AbortController() : null;
    f = { ctl, waiters: 0, promise: null };
    f.promise = download(path, ctl ? ctl.signal : undefined)
      .then((obj) => {
        keepItem(path, obj);
        return obj;
      })
      .finally(() => {
        if (itemFlight.get(path) === f) itemFlight.delete(path);
      });
    f.promise.catch(() => {}); // a download every caller left must not surface as an unhandled rejection
    itemFlight.set(path, f);
  }
  f.waiters += 1;
  if (!signal) return f.promise;
  return new Promise((resolve, reject) => {
    let done = false;
    const leave = () => {
      if (done) return;
      done = true;
      f.waiters -= 1;
      if (f.waiters <= 0 && f.ctl && itemFlight.get(path) === f) {
        itemFlight.delete(path);
        f.ctl.abort();
      }
      reject(aborted());
    };
    signal.addEventListener("abort", leave, { once: true });
    f.promise.then(
      (v) => {
        if (done) return;
        done = true;
        signal.removeEventListener("abort", leave);
        resolve(v);
      },
      (e) => {
        if (done) return;
        done = true;
        signal.removeEventListener("abort", leave);
        reject(e);
      }
    );
  });
}

/* ------------------------------------------------------------------ state per block key */

const STATE = new Map();

function st(key) {
  let s = STATE.get(key);
  if (!s) {
    s = { open: false, status: "idle", error: "", q: "", mono: false, h: DEFAULT_H, scroll: 0, idx: 0, rebuild: null };
    STATE.set(key, s);
  }
  return s;
}

export const isFullOpen = (key) => Boolean(STATE.get(key) && STATE.get(key).open);

export const getFullQuery = (key) => (STATE.get(key) ? STATE.get(key).q : "");
export function setFullQuery(key, q) {
  st(key).q = q || "";
}

/** Open or close a block by key (used by deep links). The block fetches its text when it next draws. */
export function setFullOpen(key, on) {
  const s = st(key);
  s.open = Boolean(on);
  s.fresh = s.open;
  if (s.rebuild) s.rebuild();
}

/* ------------------------------------------------------------------ text helpers */

const TAG_RE = /<\/?think>/gi;

function codePoints(text) {
  let n = 0;
  for (const _ of text) n++; // eslint-disable-line no-unused-vars
  return n;
}

/** FNV-1a over UTF-16 code units of the first and last 200 characters; tools/check_full.py computes the same value. */
export function edgeSum(text) {
  const s = text.slice(0, 200) + "|" + text.slice(-200);
  let h = 0x811c9dc5;
  for (let i = 0; i < s.length; i++) {
    h ^= s.charCodeAt(i);
    h = Math.imul(h, 0x01000193) >>> 0;
  }
  return h.toString(16).padStart(8, "0");
}

function findAll(rec, q) {
  const out = [];
  const needle = q.toLowerCase();
  if (!needle) return out;
  if (rec.lower === null) rec.lower = rec.text.toLowerCase();
  const hay = rec.lower;
  // matches overlapping a <think> tag are dropped: the tag is drawn as a divider, not as text
  const tags = [];
  TAG_RE.lastIndex = 0;
  let m;
  while ((m = TAG_RE.exec(rec.text))) tags.push([m.index, m.index + m[0].length]);
  let ti = 0;
  let i = hay.indexOf(needle);
  while (i !== -1 && out.length < MAX_MATCHES) {
    const e = i + needle.length;
    while (ti < tags.length && tags[ti][1] <= i) ti++;
    if (!(ti < tags.length && tags[ti][0] < e)) out.push(i);
    i = hay.indexOf(needle, i + Math.max(1, needle.length));
  }
  return out;
}

function think(label) {
  return el("div", { class: "ft-think", role: "separator" }, el("span", {}, label));
}

/** The whole text as nodes: <think> tags become dividers, matches are wrapped in <mark>, maths goes through `inline` when given. */
function buildText(text, matches, len, cur, inline) {
  const frag = document.createDocumentFragment();
  const marks = [];
  let mi = 0;
  const parts = [];
  let last = 0;
  TAG_RE.lastIndex = 0;
  let m;
  while ((m = TAG_RE.exec(text))) {
    if (m.index > last) parts.push({ s: last, e: m.index, t: text.slice(last, m.index) });
    parts.push({ tag: /^<think>$/i.test(m[0]) ? "reasoning" : "end of reasoning", s: m.index });
    last = m.index + m[0].length;
  }
  if (last < text.length) parts.push({ s: last, e: text.length, t: text.slice(last) });
  parts.forEach((p, i) => {
    if (p.tag) {
      frag.append(think(p.tag));
      return;
    }
    let s = p.s;
    let t = p.t;
    if (i > 0 && parts[i - 1].tag) {
      const k = t.length - t.replace(/^\n+/, "").length;
      t = t.slice(k);
      s += k;
    }
    if (i < parts.length - 1 && parts[i + 1].tag) t = t.replace(/\n+$/, "");
    if (!t) return;
    if (inline) {
      frag.append(...inline(t));
      return;
    }
    const e = s + t.length;
    let pos = s;
    while (mi < matches.length && matches[mi] < e) {
      const a = matches[mi];
      if (a < pos) {
        mi++;
        continue;
      }
      if (a > pos) frag.append(document.createTextNode(text.slice(pos, a)));
      const mark = el("mark", { class: "ft-m" + (mi === cur ? " cur" : ""), "data-i": mi }, text.slice(a, Math.min(e, a + len)));
      marks.push(mark);
      frag.append(mark);
      pos = Math.min(e, a + len);
      mi++;
    }
    if (pos < e) frag.append(document.createTextNode(text.slice(pos, e)));
  });
  return { frag, marks };
}

/* ------------------------------------------------------------------ the block */

/**
 * fullBlock({ key, chars, path, text, available, unavailable, excerpt, math, inline, onChange })
 *   key          unique and stable for this item and side (state is kept under it)
 *   chars        full length in characters, or null when not known
 *   path         data/full/... file of the full text (ignored when `text` is given)
 *   text         the full text when it is already in memory
 *   available    false when the file is known not to exist (then `unavailable` is shown instead of the control); null/true otherwise
 *   complete     true when the excerpt already is the whole text (no control is offered)
 *   excerpt      (control) => Node|null: the excerpt, with `control` placed where the gap is; null when no excerpt is kept
 *   math, inline typeset maths in the panel: `inline(text)` returns nodes; used only when `math` is true
 *   onChange     called when the block opens or closes (to keep the hash in sync)
 */
export function fullBlock(o) {
  const s = st(o.key);
  const box = el("div", { class: "ft" });
  let panelRefs = null;

  const label = o.chars ? `Show full output (${fmtInt(o.chars)} characters)` : "Show full output";
  const record = () => (o.text !== undefined && o.text !== null ? { text: o.text, lower: null, bytes: 0 } : o.path ? cached(o.path) : null);
  let rec = record();

  function control(kind) {
    const wrap = el("div", { class: "ft-ctl", role: "separator" });
    if (kind === "off") {
      wrap.classList.add("off");
      wrap.append(el("span", { class: "ft-ctl-t" }, o.unavailable || "The full text is not kept for this item"));
    } else if (kind === "loading") {
      wrap.append(el("span", { class: "ft-ctl-t", role: "status" }, "Loading the full output…"));
    } else {
      const b = el("button", { class: "ft-open", type: "button" }, s.error ? "Try again" : label);
      b.addEventListener("click", () => {
        s.error = "";
        s.open = true;
        s.fresh = true;
        if (o.onChange) o.onChange();
        draw();
      });
      wrap.append(b);
      if (s.error) wrap.append(el("span", { class: "ft-err", role: "alert" }, s.error));
    }
    return wrap;
  }

  function closed(kind) {
    const ctl = control(kind);
    const ex = o.excerpt ? o.excerpt(ctl) : null;
    box.replaceChildren(ex || ctl);
    if (ex && !ex.contains(ctl)) ex.append(ctl);
  }

  function load() {
    if (s.status === "loading") return;
    s.status = "loading";
    fetchText(o.path).then(
      (r) => {
        s.status = "idle";
        s.error = "";
        rec = r;
        if (s.rebuild) s.rebuild();
      },
      (err) => {
        s.status = "idle";
        s.open = false;
        s.error = err && err.message ? err.message : "The full text could not be loaded";
        if (s.rebuild) s.rebuild();
      }
    );
  }

  function draw() {
    s.rebuild = () => {
      if (box.isConnected) draw();
    };
    if (o.complete && o.excerpt && !s.open) {
      box.replaceChildren(o.excerpt(null));
      return;
    }
    if (o.available === false) return closed("off");
    if (!s.open) return closed("button");
    rec = rec || record();
    if (!rec) {
      closed("loading");
      load();
      return;
    }
    panel(rec);
  }

  function panel(r) {
    const text = r.text;
    const useMaths = Boolean(o.math && o.inline);
    const wrap = el("div", { class: "ft-panel", "data-chars": codePoints(text), "data-head": text.slice(0, 200), "data-tail": text.slice(-200), "data-sum": edgeSum(text), "data-maths": useMaths ? "1" : "0" });
    const find = el("input", { class: "ft-find", type: "search", placeholder: "Find in this output", autocomplete: "off", spellcheck: "false", "aria-label": "Find in the full output" });
    find.value = s.q;
    const count = el("span", { class: "ft-count", "aria-live": "polite" });
    const prev = el("button", { class: "ft-btn", type: "button", title: "Previous match (Shift+Enter)", "aria-label": "Previous match" }, "↑");
    const next = el("button", { class: "ft-btn", type: "button", title: "Next match (Enter)", "aria-label": "Next match" }, "↓");
    const face = el("button", { class: "ft-btn", type: "button", "aria-pressed": String(s.mono), title: "Switch between the reading face and monospace" }, s.mono ? "Reading face" : "Monospace");
    const shorter = el("button", { class: "ft-btn", type: "button", title: "Make the panel shorter" }, "Shorter");
    const taller = el("button", { class: "ft-btn", type: "button", title: "Make the panel taller" }, "Taller");
    const collapse = el("button", { class: "ft-btn ft-collapse", type: "button" }, "Collapse");
    const bar = el(
      "div",
      { class: "ft-bar" },
      el("div", { class: "ft-search" }, find, count, prev, next),
      el("div", { class: "ft-tools" }, face, shorter, taller, collapse)
    );
    const body = el("div", { class: "ft-text" + (s.mono ? " mono" : "") });
    const scroll = el("div", { class: "ft-scroll", tabindex: "0", role: "region", "aria-label": "Full output" }, body);
    const grip = el("div", { class: "ft-grip", role: "separator", "aria-orientation": "horizontal", "aria-label": "Drag to resize the panel", tabindex: "0", title: "Drag to change the height" });
    wrap.append(bar, scroll, grip);
    box.replaceChildren(wrap);

    let matches = [];
    let marks = [];
    const applyH = () => {
      scroll.style.maxHeight = s.h ? `${s.h}px` : "";
    };
    const curH = () => scroll.getBoundingClientRect().height;

    const paint = (scrollTo) => {
      matches = findAll(r, s.q);
      if (s.idx >= matches.length) s.idx = 0;
      const built = buildText(text, matches, s.q.length, s.idx, useMaths ? o.inline : null);
      body.replaceChildren(built.frag);
      marks = built.marks;
      updateCount();
      if (scrollTo) go(0, true);
    };

    const updateCount = () => {
      if (!s.q) count.textContent = `${fmtInt(codePoints(text))} characters`;
      else if (!matches.length) count.textContent = "No matches";
      else count.textContent = `${s.idx + 1} of ${fmtInt(matches.length)}${matches.length >= MAX_MATCHES ? "+" : ""}${useMaths ? " (not highlighted while maths is rendered)" : ""}`;
      prev.disabled = next.disabled = matches.length < 2;
    };

    const centre = (node) => {
      const a = node.getBoundingClientRect();
      const b = scroll.getBoundingClientRect();
      scroll.scrollTop += a.top - b.top - b.height / 2 + a.height / 2;
    };

    const go = (delta, first = false) => {
      if (!matches.length) return;
      if (!first) s.idx = (s.idx + delta + matches.length) % matches.length;
      marks.forEach((m, i) => m.classList.toggle("cur", i === s.idx));
      if (marks[s.idx]) centre(marks[s.idx]);
      else if (useMaths) scroll.scrollTop = (matches[s.idx] / Math.max(1, text.length)) * scroll.scrollHeight - scroll.clientHeight / 2;
      updateCount();
    };

    let t = 0;
    find.addEventListener("input", () => {
      clearTimeout(t);
      t = setTimeout(() => {
        s.q = find.value;
        s.idx = 0;
        paint(true);
      }, 150);
    });
    find.addEventListener("keydown", (e) => {
      if (e.key === "Enter") {
        e.preventDefault();
        if (find.value !== s.q) {
          clearTimeout(t);
          s.q = find.value;
          s.idx = 0;
          paint(true);
        } else go(e.shiftKey ? -1 : 1);
      } else if (e.key === "Escape") find.blur();
      e.stopPropagation();
    });
    prev.addEventListener("click", () => go(-1));
    next.addEventListener("click", () => go(1));
    face.addEventListener("click", () => {
      s.mono = !s.mono;
      body.classList.toggle("mono", s.mono);
      face.textContent = s.mono ? "Reading face" : "Monospace";
      face.setAttribute("aria-pressed", String(s.mono));
    });
    const resize = (h) => {
      s.h = Math.max(120, Math.min(4000, Math.round(h)));
      applyH();
    };
    shorter.addEventListener("click", () => resize(curH() - 200));
    taller.addEventListener("click", () => resize(curH() + 240));
    grip.addEventListener("pointerdown", (e) => {
      e.preventDefault();
      const y0 = e.clientY;
      const h0 = curH();
      grip.setPointerCapture(e.pointerId);
      const move = (ev) => resize(h0 + ev.clientY - y0);
      const up = () => {
        grip.removeEventListener("pointermove", move);
        grip.removeEventListener("pointerup", up);
        grip.removeEventListener("pointercancel", up);
      };
      grip.addEventListener("pointermove", move);
      grip.addEventListener("pointerup", up);
      grip.addEventListener("pointercancel", up);
    });
    grip.addEventListener("keydown", (e) => {
      if (e.key === "ArrowDown" || e.key === "ArrowUp") {
        e.preventDefault();
        resize(curH() + (e.key === "ArrowDown" ? 80 : -80));
      }
      e.stopPropagation();
    });
    collapse.addEventListener("click", () => {
      s.open = false;
      s.scroll = 0;
      if (o.onChange) o.onChange();
      draw();
    });
    scroll.addEventListener("scroll", () => {
      s.scroll = scroll.scrollTop;
    });
    scroll.addEventListener("keydown", (e) => e.stopPropagation());

    applyH();
    paint(false);
    if (s.fresh) {
      s.fresh = false;
      setTimeout(() => wrap.scrollIntoView({ block: "nearest" }), 0);
    }
    if (s.q && matches.length && !s.scroll) go(0, true);
    else scroll.scrollTop = s.scroll;
  }

  draw();
  return box;
}
