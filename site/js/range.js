// range.js - which rounds a figure reads: decided in one place, so that every block of a page shows the same rounds and the
// page says so once. On Progress the reader picks a range of rounds (main.js keeps it: ctx.range, ctx.setRange, the address
// ?r=..., localStorage "aw-range"); on a page without the picker (no ctx.range) the choice is the board's window (ctx.win: the
// last WINDOW rounds, or all of them). A block asks shownRounds() and never reads ctx.win or ctx.range itself.
//
//   WINDOW                          how many rounds "the last rounds" is on a page without the picker
//   roundAxis(core)                 -> every round of the build, ascending
//   readSpec(s)                     -> a range spec in its one written form, or null when it cannot be read:
//                                      "last30" (the default) | "last10" | "all" | "A-B" (rounds A to B) | "A-" (A to the latest)
//   clampSpec(spec, axis)           -> the spec with its rounds inside the build's (an unreadable spec: the default)
//   resolveRange(spec, axis)        -> { first, last } the ends of the range on that axis (null on an empty axis)
//   specOf(a, b, axis)              -> the spec of rounds a to b: "all" for every round, "A-" when b is the latest round
//   presetsFor(axis)                -> [{ spec, label, title? }] the presets whose rounds the build has
//   shownRounds(core, ctx, axis?)   -> { axis, all, first, last, rounds, has(round), text, spec }
//       axis    the rounds the block could show (default: every round of the build)
//       all     true when no round of the axis is left out
//       first, last   the ends of the rounds shown (null on an empty axis); with the picker, the ends of the range
//       rounds  the rounds of the axis that are shown, ascending
//       has(r)  whether round r is shown
//       text    "rounds 157 to 186" ("round 186" for one, "" for none): for the one line that names the range
//       spec    the range's spec, or null on a page without the picker
//   rangeControl(core, ctx)         -> { el, draw() } the picker: the range in words, the presets, two typed rounds, and a bar to
//                                      drag over a mini timeline of every round (draw() once it is in the page, at its width)

import { el, svgEl, fmtInt } from "./util.js";
import { seg } from "./ui.js";

export const WINDOW = 30;
export const DEFAULT_RANGE = "last30";
export const RANGE_KEY = "aw-range"; // localStorage: the reader's range on Progress
const PRESETS = [
  { spec: "last10", label: "Last 10" },
  { spec: "last30", label: "Last 30" },
  { spec: "163-", label: "Since 163", title: "The crown bar rose to 1.5 at round 163", from: 163 },
  { spec: "175-", label: "Since 175", title: "From round 175 a crown is merged only after a passed retest", from: 175 },
  { spec: "all", label: "All" },
];
const STEP_PAGE = 5; // rounds a PageUp / PageDown moves a handle
const HANDLE_HIT = 40; // px: the width a handle takes to the pointer and the finger, whatever is drawn

const isNum = (v) => typeof v === "number" && Number.isFinite(v);
const arr = (v) => (Array.isArray(v) ? v : []);

export function roundAxis(core) {
  return [...new Set(arr(core?.rounds).map((r) => r && r.round).filter(isNum))].sort((a, b) => a - b);
}

/* ---------------------------------------------------------------- the spec */

export function readSpec(s) {
  if (typeof s !== "string") return null;
  const t = s.trim().toLowerCase();
  if (t === "last10" || t === "last30" || t === "all") return t;
  const m = /^(\d{1,6})-(\d{1,6})?$/.exec(t);
  if (!m) return null;
  const a = Number(m[1]);
  if (m[2] === undefined) return `${a}-`;
  const b = Number(m[2]);
  return `${Math.min(a, b)}-${Math.max(a, b)}`; // a start after the end: the two swap
}

const parts = (spec) => {
  const m = /^(\d+)-(\d+)?$/.exec(spec || "");
  return m ? { a: Number(m[1]), b: m[2] === undefined ? null : Number(m[2]) } : null;
};

export function clampSpec(spec, axis) {
  const s = readSpec(spec) || DEFAULT_RANGE;
  const ax = arr(axis);
  const p = parts(s);
  if (!p || !ax.length) return s;
  const lo = ax[0];
  const hi = ax[ax.length - 1];
  const c = (v) => Math.max(lo, Math.min(hi, v));
  return p.b === null ? `${c(p.a)}-` : `${c(p.a)}-${c(p.b)}`;
}

export function resolveRange(spec, axis) {
  const ax = arr(axis);
  if (!ax.length) return { first: null, last: null };
  const lo = ax[0];
  const hi = ax[ax.length - 1];
  const s = clampSpec(spec, ax);
  if (s === "all") return { first: lo, last: hi };
  if (s === "last10" || s === "last30") {
    const n = s === "last10" ? 10 : 30;
    return { first: ax[Math.max(0, ax.length - n)], last: hi };
  }
  const p = parts(s);
  return { first: p.a, last: p.b === null ? hi : p.b };
}

export function specOf(a, b, axis) {
  const ax = arr(axis);
  const lo = Math.min(a, b);
  const hi = Math.max(a, b);
  if (!ax.length) return `${lo}-${hi}`;
  if (lo <= ax[0] && hi >= ax[ax.length - 1]) return "all";
  return hi >= ax[ax.length - 1] ? `${lo}-` : `${lo}-${hi}`;
}

export function presetsFor(axis) {
  const ax = arr(axis);
  return PRESETS.filter((p) => !p.from || (ax.length && p.from > ax[0] && p.from <= ax[ax.length - 1]));
}

/* ---------------------------------------------------------------- the rounds a block shows */

const rangeText = (first, last) => (first === null ? "" : first === last ? `round ${first}` : `rounds ${first} to ${last}`);

/** The rounds a block shows: { axis, all, first, last, rounds, has(round), text, spec, build }.
 *  axis: the block's own rounds (the build's by default); rounds: those of them in the range; first, last: the range's ends;
 *  text: "rounds 175 to 186"; build: { first, last } of the build's rounds. On a page with the picker (ctx.range) spec is the
 *  range and all says whether it covers every round of the build; elsewhere spec is null and the window is the board's
 *  (ctx.win: the last WINDOW rounds or all, all true when it is every round of the block's axis). */
export function shownRounds(core, ctx, axis = roundAxis(core)) {
  const full = [...new Set(arr(axis).filter(isNum))].sort((a, b) => a - b);
  const B = roundAxis(core).length ? roundAxis(core) : full;
  const build = { first: B.length ? B[0] : null, last: B.length ? B[B.length - 1] : null };
  if (hasRange(ctx)) {
    // the page's range, on the build's rounds; a block's own axis is cut to it
    const { first, last } = resolveRange(ctx.range, B);
    const has = (r) => isNum(r) && first !== null && r >= first && r <= last;
    const rounds = full.filter(has);
    const all = first !== null && first <= build.first && last >= build.last;
    return { axis: full, all, first, last, rounds, has, text: rangeText(first, last), spec: clampSpec(ctx.range, B), build };
  }
  const all = (ctx && ctx.win) === "all" || full.length <= WINDOW;
  const rounds = all ? full : full.slice(-WINDOW);
  const first = rounds.length ? rounds[0] : null;
  const last = rounds.length ? rounds[rounds.length - 1] : null;
  return { axis: full, all, first, last, rounds, has: (r) => isNum(r) && first !== null && r >= first && r <= last, text: rangeText(first, last), spec: null, build };
}

/** Does the page have the range picker? A block's own "Last 30 rounds | All" switch stays off such a page. */
export function hasRange(ctx) {
  return Boolean(ctx && typeof ctx.range === "string");
}

/** The one quiet line of a figure that cannot follow the range (pooled by the pipeline over every round; span: the rounds it
 *  pools, the build's by default): null when the range is every round, or on a page without the picker. */
export function notFollowing(R, span = R && R.build) {
  if (!R || R.spec === null || R.all || !span || !isNum(span.first) || !isNum(span.last)) return null;
  return `Pooled over every round (${span.first} to ${span.last}); this figure does not follow the range.`;
}

/** Put that line in a figure's head (ui.figure), under its reading and context, once. */
export function markNotFollowing(figEl, line) {
  if (!figEl || !line || figEl.querySelector(".rg-pooled")) return;
  const head = figEl.querySelector(".ui-fig-head") || figEl;
  const after = head.querySelector(".ui-fig-ctx") || head.querySelector(".tt-sub") || head.querySelector(".ui-fig-name");
  const p = el("p", { class: "rg-pooled" }, line);
  if (after) after.after(p);
  else head.prepend(p);
}

/** "No crown in rounds 185 to 186.": a block's one line when the range holds nothing for it */
export function noneIn(R, what = "No crown") {
  return `${what} in ${R && R.text ? R.text : "these rounds"}.`;
}

/* ---------------------------------------------------------------- the picker */

/** a crowned round's mark on the timeline: passed its retest, failed it, or pending or reverted by hand */
function fateOf(row) {
  if (!row || !row.crown) return null;
  if (row.crown_fate === "reverted") return "other";
  return row.crown_status === "paid" ? "passed" : row.crown_status === "unpaid" ? "failed" : "other";
}

const FATE_WORDS = { passed: "passed its retest", failed: "failed its retest", other: "retest pending or reverted by hand" };

/** the key of the marks, one line: the three marks as the timeline draws them */
function keyLine() {
  const mark = (fate) => {
    const s = svgEl("svg", { width: 14, height: 14, viewBox: "0 0 14 14", "aria-hidden": "true", class: "rg-kmark" });
    s.append(svgEl("circle", { cx: 7, cy: 7, r: fate === "failed" ? 3.6 : 4, class: `rg-mk rg-${fate}` }));
    return s;
  };
  return el(
    "div",
    { class: "rg-key ui-legend" },
    el("span", { class: "ui-key" }, mark("passed"), "Crown, passed its retest"),
    el("span", { class: "ui-key" }, mark("failed"), "failed it"),
    el("span", { class: "ui-key" }, mark("other"), "pending or reverted by hand"),
    el("span", { class: "ui-key" }, el("span", { class: "rg-kspan", "aria-hidden": "true" }), "rounds shown")
  );
}

function aboutText(axis) {
  const dated = presetsFor(axis).filter((p) => p.title);
  return [
    "The range picks the rounds every figure and reading on this page reads: drag a handle or the shaded span, type a round, or pick a preset. The choice is kept in this browser and in the address.",
    dated.length ? `${dated.map((p) => `${p.label}: ${p.title.charAt(0).toLowerCase()}${p.title.slice(1)}.`).join(" ")}` : "",
    "Not every part follows it: the answer at the top stays over every round; Why the model fails and Blind spots are about the model and the pool as they are now; the three pooled training figures are pooled by the pipeline, over each preset’s rounds and over every round, so on a range of your own they show every round and say so. A measure that needs a question’s whole history, such as its record before a round, still uses all of it; only the rounds shown change.",
    "A reading that states a finding over the range decides it for the crowns or rounds in it: over a few crowns it says there are too few to tell, where over many the same split could be told from chance.",
  ].filter(Boolean);
}

let focusAfter = null; // the handle ("a" | "b") that had the keyboard focus when the range was set: it gets it back after the draw

export function rangeControl(core, ctx) {
  const axis = roundAxis(core);
  const rows = new Map(arr(core?.rounds).filter((r) => r && isNum(r.round)).map((r) => [r.round, r]));
  const now = resolveRange(ctx.range, axis);
  const state = { a: now.first, b: now.last };
  const words = el("p", { class: "rg-words", "aria-live": "polite" });
  const presets = presetsFor(axis);
  const current = clampSpec(ctx.range, axis);
  const marked = presets.find((p) => p.spec === current) || presets.find((p) => { const r = resolveRange(p.spec, axis); return r.first === now.first && r.last === now.last; });
  const pick = seg(presets.map((p) => ({ value: p.spec, label: p.label, title: p.title || null })), marked ? marked.spec : null, (v) => ctx.setRange(v), { label: "A preset range of rounds" });
  pick.classList.add("rg-presets");
  const input = (label, which) => {
    const i = el("input", { type: "number", class: "rg-in", inputmode: "numeric", min: axis[0] ?? null, max: axis[axis.length - 1] ?? null, step: 1, "aria-label": label });
    const apply = () => {
      const v = Math.round(Number(i.value));
      if (!Number.isFinite(v)) return show();
      const other = which === "a" ? state.b : state.a;
      ctx.setRange(specOf(which === "a" ? v : other, which === "a" ? other : v, axis)); // clamped, and swapped when after the end
    };
    i.addEventListener("change", apply);
    i.addEventListener("keydown", (e) => {
      if (e.key === "Enter") {
        e.preventDefault();
        apply();
      }
    });
    return i;
  };
  const from = input("From round", "a");
  const to = input("To round", "b");
  const typed = el("div", { class: "rg-typed" }, el("label", { class: "rg-lab" }, "From round ", from), el("label", { class: "rg-lab" }, "to round ", to));
  const track = el("div", { class: "rg-track" });
  const about = el("details", { class: "ui-how rg-about" }, el("summary", {}, "About"), el("div", { class: "ui-how-t" }, ...aboutText(axis).map((t) => el("p", {}, t))));
  const root = el("section", { class: "rg", "aria-label": "Rounds this page reads" }, el("div", { class: "rg-top" }, words, pick, typed), keyLine(), track, about);

  /** the words and the typed rounds: at once while a handle moves */
  function show() {
    const n = axis.filter((r) => r >= state.a && r <= state.b).length;
    words.replaceChildren(el("b", {}, state.a === state.b ? `Round ${state.a}` : `Rounds ${state.a} to ${state.b}`), ` · ${fmtInt(n)} ${n === 1 ? "round" : "rounds"}`);
    from.value = String(state.a);
    to.value = String(state.b);
  }
  if (axis.length) show();

  /** the timeline, the shaded span and the two handles, at the track's width */
  function draw() {
    if (!axis.length || !track.isConnected) return;
    const W = Math.max(240, Math.floor(track.getBoundingClientRect().width) || 600);
    const pad = HANDLE_HIT / 2;
    const lo = axis[0];
    const hi = axis[axis.length - 1];
    const x = (r) => pad + ((r - lo + 0.5) / (hi - lo + 1)) * (W - 2 * pad);
    const slot = (W - 2 * pad) / (hi - lo + 1);
    const H = 48;
    const svg = svgEl("svg", { class: "rg-svg", width: W, height: H, viewBox: `0 0 ${W} ${H}`, "aria-hidden": "true" });
    svg.append(svgEl("line", { x1: pad, x2: W - pad, y1: 30, y2: 30, class: "rg-axis" }));
    const mr = Math.max(1.8, Math.min(3.8, slot / 2 - 0.6)); // a mark never wider than its round's slot
    for (const r of axis) {
      const f = fateOf(rows.get(r));
      if (!f) continue;
      svg.append(svgEl("circle", { cx: x(r), cy: 16, r: f === "failed" ? mr - 0.4 : mr, class: `rg-mk rg-${f}` }, svgEl("title", {}, `Round ${r}: crown, ${FATE_WORDS[f]}`)));
    }
    svg.append(svgEl("text", { x: pad, y: 45, class: "rg-end" }, String(lo)), svgEl("text", { x: W - pad, y: 45, class: "rg-end", "text-anchor": "end" }, String(hi)));
    const span = el("div", { class: "rg-span", title: "Drag to move the range" });
    const handle = (which) =>
      el("div", { class: `rg-h rg-h-${which}`, role: "slider", tabindex: "0", "aria-label": which === "a" ? "From round" : "To round", "aria-valuemin": String(lo), "aria-valuemax": String(hi) }, el("span", { class: "rg-grip", "aria-hidden": "true" }));
    const ha = handle("a");
    const hb = handle("b");
    track.replaceChildren(svg, span, ha, hb);
    track.style.height = `${H}px`;

    const place = () => {
      const xa = x(state.a) - slot / 2;
      const xb = x(state.b) + slot / 2;
      span.style.left = `${xa}px`;
      span.style.width = `${Math.max(2, xb - xa)}px`;
      ha.style.left = `${xa - HANDLE_HIT / 2}px`;
      hb.style.left = `${xb - HANDLE_HIT / 2}px`;
      for (const [h, v, w] of [[ha, state.a, "from"], [hb, state.b, "to"]]) {
        h.setAttribute("aria-valuenow", String(v));
        h.setAttribute("aria-valuetext", `${w} round ${v}`);
      }
    };
    place();

    // the round under the pointer, snapped to the build's rounds
    const roundAt = (clientX) => {
      const px = clientX - track.getBoundingClientRect().left;
      const want = lo + ((px - pad) / (W - 2 * pad)) * (hi - lo + 1) - 0.5;
      let best = axis[0];
      for (const r of axis) if (Math.abs(r - want) < Math.abs(best - want)) best = r;
      return best;
    };
    const indexOf = (r) => axis.indexOf(r);
    const commit = () => {
      const spec = specOf(state.a, state.b, axis);
      if (spec !== clampSpec(ctx.range, axis)) ctx.setRange(spec);
    };
    const move = (target, step) => {
      const i = Math.max(0, Math.min(axis.length - 1, indexOf(target === "a" ? state.a : state.b) + step));
      if (target === "a") state.a = Math.min(axis[i], state.b);
      else state.b = Math.max(axis[i], state.a);
      place();
      show();
    };

    let drag = null; // { what: "a" | "b" | "span", start, a, b }
    const begin = (what) => (e) => {
      if (e.button !== undefined && e.button !== 0) return;
      e.preventDefault();
      try {
        e.currentTarget.setPointerCapture(e.pointerId); // the drag keeps the pointer when it leaves the handle
      } catch {
        // a pointer the browser no longer tracks: the drag still follows its events on the handle
      }
      drag = { what, start: roundAt(e.clientX), a: state.a, b: state.b, moved: false };
      root.classList.add("is-dragging");
    };
    const during = (e) => {
      if (!drag) return;
      const r = roundAt(e.clientX);
      if (drag.what === "a") state.a = Math.min(r, state.b);
      else if (drag.what === "b") state.b = Math.max(r, state.a);
      else {
        // the whole span moves by whole rounds of the axis, keeping its number of rounds where the axis allows
        const d = indexOf(r) - indexOf(drag.start);
        const ia = Math.max(0, Math.min(axis.length - 1 - (indexOf(drag.b) - indexOf(drag.a)), indexOf(drag.a) + d));
        state.a = axis[ia];
        state.b = axis[ia + (indexOf(drag.b) - indexOf(drag.a))];
      }
      drag.moved = true;
      place();
      show();
    };
    const end = () => {
      if (!drag) return;
      drag = null;
      root.classList.remove("is-dragging");
      commit();
    };
    for (const [node, what] of [[ha, "a"], [hb, "b"], [span, "span"]]) {
      node.addEventListener("pointerdown", begin(what));
      node.addEventListener("pointermove", during);
      node.addEventListener("pointerup", end);
      node.addEventListener("pointercancel", end);
    }
    // a press on the timeline outside the span moves the nearer end there
    svg.addEventListener("pointerdown", (e) => {
      const r = roundAt(e.clientX);
      if (Math.abs(r - state.a) <= Math.abs(r - state.b)) state.a = Math.min(r, state.b);
      else state.b = Math.max(r, state.a);
      place();
      show();
      commit();
    });
    let timer = null;
    for (const [h, which] of [[ha, "a"], [hb, "b"]]) {
      h.addEventListener("keydown", (e) => {
        const steps = { ArrowLeft: -1, ArrowDown: -1, ArrowRight: 1, ArrowUp: 1, PageDown: -STEP_PAGE, PageUp: STEP_PAGE };
        if (e.key in steps) move(which, steps[e.key]);
        else if (e.key === "Home") move(which, -axis.length);
        else if (e.key === "End") move(which, axis.length);
        else return;
        e.preventDefault();
        // the figures follow a moment after the last key, so a held key does not draw the page at every round (a full
        // draw of Progress with every fold-out open takes about 150 ms: they follow a drag on release, not live)
        clearTimeout(timer);
        timer = setTimeout(() => {
          focusAfter = which;
          commit();
        }, 250);
      });
    }
    if (focusAfter) {
      (focusAfter === "a" ? ha : hb).focus({ preventScroll: true });
      focusAfter = null;
    }
  }

  return { el: root, draw };
}

/* ---------------------------------------------------------------- whether a range holds enough to tell

   A finding that is safe over 26 crowns can be luck over 5: a reading that states one over the range decides it against
   chance for the number of crowns (or rounds) in the range, and says there are too few to tell when it cannot. */

export const MIN_CORR = 6; // points below which no relation is read from a correlation

/** log Γ(x) (Lanczos, g = 7) */
function lgamma(x) {
  const c = [0.99999999999980993, 676.5203681218851, -1259.1392167224028, 771.32342877765313, -176.61502916214059, 12.507343278686905, -0.13857109526572012, 9.9843695780195716e-6, 1.5056327351493116e-7];
  if (x < 0.5) return Math.log(Math.PI / Math.abs(Math.sin(Math.PI * x))) - lgamma(1 - x);
  const y = x - 1;
  let a = c[0];
  for (let i = 1; i < 9; i++) a += c[i] / (y + i);
  const t = y + 7.5;
  return 0.5 * Math.log(2 * Math.PI) + (y + 0.5) * Math.log(t) - t + Math.log(a);
}

/** the continued fraction of the incomplete beta function (modified Lentz) */
function betaFraction(x, a, b) {
  const TINY = 1e-300;
  const fix = (v) => (Math.abs(v) < TINY ? TINY : v);
  let c = 1;
  let d = 1 / fix(1 - ((a + b) * x) / (a + 1));
  let h = d;
  for (let m = 1; m <= 400; m++) {
    const m2 = 2 * m;
    let aa = (m * (b - m) * x) / ((a + m2 - 1) * (a + m2));
    d = 1 / fix(1 + aa * d);
    c = fix(1 + aa / c);
    h *= d * c;
    aa = (-(a + m) * (a + b + m) * x) / ((a + m2) * (a + m2 + 1));
    d = 1 / fix(1 + aa * d);
    c = fix(1 + aa / c);
    const step = d * c;
    h *= step;
    if (Math.abs(step - 1) < 1e-13) break;
  }
  return h;
}

/** the regularised incomplete beta function I_x(a, b) */
function incBeta(x, a, b) {
  if (!(x > 0)) return 0;
  if (!(x < 1)) return 1;
  const front = Math.exp(lgamma(a + b) - lgamma(a) - lgamma(b) + a * Math.log(x) + b * Math.log(1 - x));
  return x < (a + 1) / (a + b + 2) ? (front * betaFraction(x, a, b)) / a : 1 - (front * betaFraction(1 - x, b, a)) / b;
}

/** Is a correlation r over n points beyond what chance gives 19 times in 20? Two-sided, Student's t on n − 2 degrees of
 *  freedom: p = I_{1 − r²}((n − 2) / 2, 1 / 2). { n, enough: n >= MIN_CORR, beyond, p } */
export function corrBeyondChance(r, n) {
  if (!isNum(r) || !isNum(n) || n < 3) return { n, enough: false, beyond: false, p: null };
  const df = n - 2;
  const rr = Math.min(Math.abs(r), 1 - 1e-12);
  const p = incBeta(1 - rr * rr, df / 2, 0.5);
  return { n, enough: n >= MIN_CORR, beyond: n >= MIN_CORR && p < 0.05, p };
}

/** Two-sided sign test: how often chance alone, each way equally likely, splits n at least as unevenly as k to n − k */
export function signTestP(k, n) {
  if (!isNum(k) || !isNum(n) || !(n > 0)) return 1;
  const m = Math.max(k, n - k);
  let tail = 0;
  for (let i = m; i <= n; i++) tail += Math.exp(lgamma(n + 1) - lgamma(i + 1) - lgamma(n - i + 1) - n * Math.LN2);
  return Math.min(1, 2 * tail);
}

/** Two-sided p of Student's t with df degrees of freedom (df may be fractional, as Welch's is) */
export function tTwoSidedP(t, df) {
  if (!isNum(t) || !isNum(df) || !(df > 0)) return null;
  return incBeta(df / (df + t * t), df / 2, 0.5);
}

/** Do two groups' means differ beyond what chance gives 19 times in 20? Welch's t test: each group its own variance, the
 *  degrees of freedom by Welch–Satterthwaite, two-sided. { t, df, p, beyond }; null with fewer than two in a group or no spread */
export function welchBeyondChance(a, b) {
  const xs = arr(a).filter(isNum);
  const ys = arr(b).filter(isNum);
  if (xs.length < 2 || ys.length < 2) return null;
  const m = (v) => v.reduce((t, x) => t + x, 0) / v.length;
  const s2 = (v) => {
    const mv = m(v);
    return v.reduce((t, x) => t + (x - mv) ** 2, 0) / (v.length - 1);
  };
  const qa = s2(xs) / xs.length;
  const qb = s2(ys) / ys.length;
  const se = Math.sqrt(qa + qb);
  if (!(se > 0)) return null;
  const t = (m(xs) - m(ys)) / se;
  const df = (qa + qb) ** 2 / (qa ** 2 / (xs.length - 1) + qb ** 2 / (ys.length - 1));
  const p = tTwoSidedP(Math.abs(t), df);
  return { t, df, p, beyond: p < 0.05 };
}
