// rich.js - long model text on screen: maths through KaTeX (loaded lazily), a light reading of Markdown, and marks.
// All text goes in as text nodes, never innerHTML. The lanes of the round page (lanes.js) use it; any module that shows a
// question, a key or an answer may.
//
//   loadMaths() -> Promise<boolean>       load vendor/katex.min.js once; true when KaTeX is ready, false when it cannot be
//                                         loaded (never rejects). mathsReady(): it is loaded. mathsFailed(): it could not be
//   texNode(tex, { display, src })        one formula as MathML (.rx-math, its TeX in data-tex); its source text (`src`, else
//                                         the TeX) in .rx-math.rx-src when KaTeX is missing or the formula does not parse
//   answerNode(text)                      a final answer or a key: maths when it looks like TeX (an outer \boxed{}, $...$ or
//                                         \(...\) unwrapped), else plain text
//   cleanAnswer(text), sameAnswer(a, b)   the answer as shown; two answers are the same once spaces and wrappers are dropped
//   splitThink(text)                      -> { think: [s, e] | null, sol: [s, e] | null, closed }   offsets of the thinking
//                                         (inside <think>...</think>) and of the written solution (after the last </think>);
//                                         closed is false when a thinking was opened and never closed
//   rich(text, { from, to, ranges })      -> Element .rx   the text between offsets `from` and `to` as blocks: paragraphs,
//                                         list items, headings, rules, code, tables, display maths; inline maths, **bold**,
//                                         `code`. ranges: marks by source offset [{ s, e, kind, href?, title? }] (sorted by s)
//   progressive(text, opts)               -> { node, done, cancel, setNeedles }   the same, drawn one slice at a time in tasks
//                                         of at most a few milliseconds, so a 100,000-character text never blocks the page;
//                                         opts.needles are marked on every slice as it lands; opts.skippable lets the browser
//                                         skip laying out slices out of view (for a text in its own scroll box)
//   fitWide(root)                         an inline formula wider than its line becomes a line of its own that scrolls
//                                         sideways (MathML does not wrap); call it once the node is in the page
//   mark(root, needles)                   mark the needles wherever they occur under root, in the text and in the formulas;
//                                         drops the marks of an earlier call first. needles: [{ text, kind: "key" | "answer" |
//                                         "find", title? }]. Returns the number of marks
//   countIn(text, s, e, needle)           how often a needle occurs in text[s:e] (the rule of mark, on the source)
//   findPassage(text, qtext, key)         -> null | { qs, qe, ks, ke }   where a question's text and, after it, its key sit in a
//                                         training row: the pipeline's rule (key_after), on lower-cased text with spaces folded
//   cpLength(s)                           length in code points, which is what the pipeline counts as characters
//   mathSpans(t, from?, to?), blocksOf(t, from?, to?)   the parser behind rich(): formulas, then blocks, by source offset
//
// Marks: a key or an answer is matched as a whole token (7 is not found in 17 or 7.5). A lone character or symbol (7, n,
// \pi) is marked only where it is stated: after "is", "=", ":" or "answer" in the text; in a formula inside \boxed{}, as
// the whole formula, or right after a relation that ends it (k \le 7). In a formula a number marks its own digits (the
// MathML <mn>), never an index or a power (v_3, n^2); anything else marks the whole formula. Find is plain text,
// case-insensitive, at least two characters; in a formula it marks the whole formula when its TeX holds the text.

import { el } from "./util.js";

const KATEX_SRC = "vendor/katex.min.js";
const SLICE = 2400; // characters drawn per slice by progressive()
const BUDGET_MS = 6; // the longest task progressive() runs before it yields
const SPAN_MAX = { display: 8000, inline: 1200 }; // a formula longer than this is text with a stray delimiter

/* ================================================================ KaTeX */

let mathsPromise = null;
let failed = false;

export const mathsReady = () => typeof window !== "undefined" && Boolean(window.katex && window.katex.render);
export const mathsFailed = () => failed && !mathsReady();

export function loadMaths() {
  if (mathsReady()) return Promise.resolve(true);
  if (mathsPromise) return mathsPromise;
  if (typeof document === "undefined") return Promise.resolve(false);
  mathsPromise = new Promise((resolve) => {
    const done = (ok) => {
      failed = !ok;
      if (!ok) mathsPromise = null;
      resolve(ok);
    };
    // another module may have asked for the same file already: wait for its tag instead of loading the file twice
    const had = [...document.scripts].find((x) => x.src && x.src.endsWith(KATEX_SRC));
    if (had) {
      let waited = 0;
      const poll = setInterval(() => {
        waited += 100;
        if (mathsReady() || waited >= 8000) {
          clearInterval(poll);
          done(mathsReady());
        }
      }, 100);
      return;
    }
    const s = document.createElement("script");
    s.src = KATEX_SRC;
    s.async = true;
    s.onload = () => done(mathsReady());
    s.onerror = () => done(false);
    document.head.append(s);
  });
  return mathsPromise;
}

const KATEX_OPTS = { output: "mathml", throwOnError: true, trust: false, strict: "ignore", maxSize: 30, maxExpand: 400 };

export function texNode(tex, { display = false, src } = {}) {
  const span = document.createElement("span");
  span.className = display ? "rx-math rx-dm" : "rx-math";
  span.dataset.tex = tex;
  if (mathsReady()) {
    try {
      window.katex.render(tex, span, { ...KATEX_OPTS, displayMode: display });
      if (span.firstChild) return span;
    } catch (err) {
      span.replaceChildren();
    }
  }
  span.classList.add("rx-src");
  span.textContent = src ?? tex;
  return span;
}

/* ================================================================ answers and keys */

const TEXISH = /[\\^_{}]/;

/** the content of a balanced group that opens at t[i] === "{": the index of its "}", or -1 */
function closeBrace(t, i, to = t.length, max = 4000) {
  let depth = 0;
  const end = Math.min(to, i + max);
  for (let k = i; k < end; k++) {
    const c = t[k];
    if (c === "\\") {
      k++;
      continue;
    }
    if (c === "{") depth++;
    else if (c === "}" && --depth === 0) return k;
  }
  return -1;
}

/** An answer as shown: outer $...$, \(...\), \[...\] and \boxed{...} unwrapped, a doubled backslash before a command made
 *  single (the keys carry some as escaped), trailing full stop dropped. */
export function cleanAnswer(text) {
  let s = String(text ?? "").trim();
  for (let guard = 0; guard < 4; guard++) {
    const before = s;
    if (/^\$\$[\s\S]*\$\$$/.test(s) && s.length > 4) s = s.slice(2, -2).trim();
    else if (/^\$[\s\S]*\$$/.test(s) && s.length > 2) s = s.slice(1, -1).trim();
    else if (/^\\\([\s\S]*\\\)$/.test(s) || /^\\\[[\s\S]*\\\]$/.test(s)) s = s.slice(2, -2).trim();
    const m = /^\\(?:boxed|fbox)\s*\{/.exec(s);
    if (m && closeBrace(s, m[0].length - 1) === s.length - 1) s = s.slice(m[0].length, -1).trim();
    if (s === before) break;
  }
  s = s.replace(/\\\\(?=[A-Za-z])/g, "\\");
  return s.replace(/\s*[.。]$/, "");
}

export function answerNode(text) {
  const s = cleanAnswer(text);
  if (!s) return el("span", { class: "rx-ans" });
  if (TEXISH.test(s)) {
    const n = texNode(s, { src: s });
    n.classList.add("rx-ans");
    return n;
  }
  return el("span", { class: "rx-ans" }, s);
}

/** TeX folded for comparison: sizing commands and thin spaces dropped, \dfrac and \tfrac as \frac, spaces dropped except
 *  one after a command word (so "\le 7" keeps its 7 apart). */
function normTex(s) {
  return String(s ?? "")
    .replace(/\\(?:left|right|displaystyle|textstyle|bigl|bigr|Bigl|Bigr|bigg|Bigg|big|Big)(?![A-Za-z])/g, "")
    .replace(/\\[,;:! ]/g, " ")
    .replace(/\\[dt]frac/g, "\\frac")
    .replace(/\s+/g, " ")
    .replace(/(?<!\\[A-Za-z]+) /g, "")
    .trim()
    .toLowerCase();
}

export function sameAnswer(a, b) {
  const x = normTex(cleanAnswer(a));
  return x !== "" && x === normTex(cleanAnswer(b));
}

/* ================================================================ think tags */

export function splitThink(text) {
  const t = String(text ?? "");
  const low = t.length > 200000 ? null : t.toLowerCase();
  const close = low ? low.lastIndexOf("</think>") : t.lastIndexOf("</think>");
  const open = low ? low.indexOf("<think>") : t.indexOf("<think>");
  const skipWs = (i, e) => {
    while (i < e && /\s/.test(t[i])) i++;
    return i;
  };
  const backWs = (s, e) => {
    while (e > s && /\s/.test(t[e - 1])) e--;
    return e;
  };
  const range = (s, e) => {
    const a = skipWs(s, e);
    const b = backWs(a, e);
    return b > a ? [a, b] : null;
  };
  if (close >= 0) {
    const ts = open >= 0 && open < close ? open + 7 : 0;
    return { think: range(ts, close), sol: range(close + 8, t.length), closed: true };
  }
  if (open >= 0) return { think: range(open + 7, t.length), sol: null, closed: false };
  return { think: null, sol: range(0, t.length), closed: true };
}

export function cpLength(s) {
  const t = String(s ?? "");
  let n = t.length;
  for (let i = 0; i < t.length; i++) {
    const c = t.charCodeAt(i);
    if (c >= 0xd800 && c <= 0xdbff) n--;
  }
  return n;
}

/* ================================================================ parsing: maths spans, lines, blocks */

const MATH_OPEN = /\$\$|\\\[|\\\(|\\begin\{(align|equation|gather|multline|eqnarray|alignat|flalign)(\*?)\}|\\(?:boxed|fbox)\s*\{|\$/g;

/** Every formula in t[from:to]: [{ s, e, tex, display }], in order and not overlapping. */
export function mathSpans(t, from = 0, to = t.length) {
  const out = [];
  const re = new RegExp(MATH_OPEN.source, "g");
  re.lastIndex = from;
  let m;
  while ((m = re.exec(t)) && m.index < to) {
    const i = m.index;
    const tok = m[0];
    let end = -1;
    let tex = "";
    let display = false;
    if (tok[0] === "$" && i > 0 && t[i - 1] === "\\") {
      re.lastIndex = i + 1; // \$ is a dollar sign
      continue;
    }
    if (tok === "$$" || tok === "\\[") {
      const j = t.indexOf(tok === "$$" ? "$$" : "\\]", i + 2);
      if (j > i + 2 && j + 2 <= to && j - i <= SPAN_MAX.display) {
        end = j + 2;
        tex = t.slice(i + 2, j);
        display = true;
      }
    } else if (tok === "\\(") {
      const j = t.indexOf("\\)", i + 2);
      if (j > i + 2 && j + 2 <= to && j - i <= SPAN_MAX.inline) {
        end = j + 2;
        tex = t.slice(i + 2, j);
      }
    } else if (tok.startsWith("\\begin")) {
      const closeTag = `\\end{${m[1]}${m[2]}}`;
      const j = t.indexOf(closeTag, i + tok.length);
      if (j > 0 && j + closeTag.length <= to && j - i <= SPAN_MAX.display) {
        end = j + closeTag.length;
        tex = t.slice(i, end);
        display = true;
      }
    } else if (tok[0] === "\\") {
      const j = closeBrace(t, i + tok.length - 1, to, SPAN_MAX.inline);
      if (j > 0) {
        end = j + 1;
        tex = t.slice(i, end);
      }
    } else {
      // "$": no space after the opening $, none before the closing $, no digit right after it, no blank line inside
      if (i + 1 < to && !/\s/.test(t[i + 1])) {
        let j = i + 1;
        for (;;) {
          j = t.indexOf("$", j);
          if (j < 0 || j >= to || j - i > SPAN_MAX.inline) {
            j = -1;
            break;
          }
          if (t[j - 1] === "\\") {
            j++;
            continue;
          }
          break;
        }
        if (j > i + 1 && !/\s/.test(t[j - 1]) && !/[0-9]/.test(t[j + 1] || "") && t.slice(i, j).indexOf("\n\n") < 0) {
          end = j + 1;
          tex = t.slice(i + 1, j);
        }
      }
    }
    if (end > 0) {
      out.push({ s: i, e: end, tex, display });
      re.lastIndex = end;
    } else re.lastIndex = i + tok.length;
  }
  return out;
}

/** The lines of t[from:to] as [s, e) pairs; a newline inside a formula does not end a line. */
function linesOf(t, from, to, spans) {
  const out = [];
  let s = from;
  let i = from;
  let k = 0;
  while (s <= to) {
    let nl = t.indexOf("\n", i);
    if (nl < 0 || nl > to) nl = to;
    while (k < spans.length && spans[k].e <= nl) k++;
    if (nl < to && k < spans.length && spans[k].s < nl) {
      i = spans[k].e; // the newline sits inside a formula
      continue;
    }
    out.push([s, nl]);
    if (nl >= to) break;
    s = i = nl + 1;
  }
  return out;
}

const RE_FENCE = /^\s*(```|~~~)/;
const RE_HEAD = /^\s{0,3}(#{1,6})\s+/;
const RE_RULE = /^\s{0,3}([-*_])(?:\s*\1){2,}\s*$/;
const RE_ITEM = /^(\s*)([-*+•]|\d{1,3}[.)])\s+/;
const RE_TABLE = /^\s*\|.*\|\s*$/;
const RE_TSEP = /^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?\s*$/;

/** The blocks of t[from:to]: [{ type: "p" | "h" | "li" | "hr" | "code" | "table" | "dm", parts: [[s, e)], level, marker }] */
export function blocksOf(t, from = 0, to = t.length, spans = mathSpans(t, from, to)) {
  const out = [];
  let open = null; // the paragraph or list item that a following text line continues
  let code = null;
  let k = 0;
  for (const [s, e] of linesOf(t, from, to, spans)) {
    const line = t.slice(s, e);
    if (code) {
      if (RE_FENCE.test(line)) code = null;
      else code.parts.push([s, e]);
      continue;
    }
    if (RE_FENCE.test(line)) {
      code = { type: "code", parts: [] };
      out.push(code);
      open = null;
      continue;
    }
    if (!line.trim()) {
      open = null;
      continue;
    }
    while (k < spans.length && spans[k].e <= s) k++;
    const sp = k < spans.length ? spans[k] : null;
    // a line that is one display formula
    if (sp && sp.display && sp.s >= s && sp.e <= e && !t.slice(s, sp.s).trim() && !t.slice(sp.e, e).trim()) {
      out.push({ type: "dm", parts: [[sp.s, sp.e]], level: open && open.type === "li" ? open.level + 1 : 0 });
      open = null;
      continue;
    }
    if (RE_RULE.test(line)) {
      out.push({ type: "hr", parts: [] });
      open = null;
      continue;
    }
    let m = RE_HEAD.exec(line);
    if (m) {
      out.push({ type: "h", parts: [[s + m[0].length, e]] });
      open = null;
      continue;
    }
    if (RE_TABLE.test(line)) {
      const last = out[out.length - 1];
      if (last && last.type === "table" && open === last) last.parts.push([s, e]);
      else {
        open = { type: "table", parts: [[s, e]] };
        out.push(open);
      }
      continue;
    }
    m = RE_ITEM.exec(line);
    if (m) {
      open = { type: "li", parts: [[s + m[0].length, e]], level: Math.min(4, Math.floor(m[1].replace(/\t/g, "    ").length / 2)), marker: /\d/.test(m[2]) ? m[2] : "•" };
      out.push(open);
      continue;
    }
    if (open && (open.type === "p" || open.type === "li")) open.parts.push([s, e]);
    else {
      open = { type: "p", parts: [[s, e]] };
      out.push(open);
    }
  }
  return out;
}

/* ================================================================ drawing */

/** Draws inline content of one source range: text, formulas, **bold**, `code`, and the marks given by source offset. */
class Inline {
  constructor(t, spans, ranges) {
    this.t = t;
    this.spans = spans;
    this.ranges = ranges || [];
    this.k = 0; // first span that may still lie ahead
    this.r = 0; // first range that may still lie ahead
  }

  spanAt(s) {
    // spans are sorted; the drawing moves forward, so a cursor suffices (reset when it ran past)
    if (this.k > 0 && this.k <= this.spans.length && (this.spans[this.k - 1] || {}).e > s) this.k = 0;
    while (this.k < this.spans.length && this.spans[this.k].e <= s) this.k++;
    return this.k;
  }

  text(parent, a, b) {
    if (b <= a) return;
    const rs = this.ranges;
    if (this.r > 0 && rs[this.r - 1] && rs[this.r - 1].e > a) this.r = 0;
    while (this.r < rs.length && rs[this.r].e <= a) this.r++;
    let pos = a;
    for (let i = this.r; i < rs.length && rs[i].s < b; i++) {
      const r = rs[i];
      const x = Math.max(pos, r.s);
      const y = Math.min(b, r.e);
      if (y <= x) continue;
      if (x > pos) parent.append(this.t.slice(pos, x));
      parent.append(rangeEl(r, this.t.slice(x, y)));
      pos = y;
    }
    if (pos < b) parent.append(this.t.slice(pos, b));
  }

  formula(sp) {
    // a doubled backslash before a command word is an escape left in the text ("m \\neq n"); inline it can only be that
    const tex = sp.display ? sp.tex : sp.tex.replace(/\\\\(?=[A-Za-z])/g, "\\");
    const n = texNode(tex, { display: sp.display, src: this.t.slice(sp.s, sp.e) });
    let link = null;
    for (const r of this.ranges) {
      if (r.s >= sp.e) break;
      if (r.e > sp.s) {
        n.classList.add("rx-r", `rx-r-${r.kind}`);
        if (r.title) n.title = r.title;
        if (r.href && !link) link = r;
      }
    }
    // a formula that holds a mark with a link (another question's key in a training row) is that link
    return link ? el("a", { class: `rx-r rx-r-${link.kind} rx-rf`, href: link.href, title: link.title || null }, n) : n;
  }

  /** inline content of t[s:e] into parent */
  draw(parent, s, e) {
    const t = this.t;
    const sp = this.spans;
    let k = this.spanAt(s);
    // **bold** and `code` are read only outside formulas: find their markers first, then pair them
    const marks = [];
    let pos = s;
    const scan = (a, b) => {
      for (let i = a; i < b; i++) {
        const c = t[i];
        if (c === "*" && t[i + 1] === "*") {
          marks.push({ at: i, kind: "b" });
          i++;
        } else if (c === "`") {
          const j = t.indexOf("`", i + 1);
          if (j > i + 1 && j < b) {
            marks.push({ at: i, kind: "c", end: j + 1 });
            i = j;
          }
        }
      }
    };
    for (let i = k; i < sp.length && sp[i].s < e; i++) {
      scan(pos, Math.min(sp[i].s, e));
      pos = sp[i].e;
    }
    if (pos < e) scan(pos, e);
    const bolds = marks.filter((x) => x.kind === "b");
    if (bolds.length % 2) marks.splice(marks.indexOf(bolds[bolds.length - 1]), 1);

    const stack = [parent];
    const top = () => stack[stack.length - 1];
    pos = s;
    let mi = 0;
    let boldOpen = false;
    while (pos < e) {
      const nextSpan = k < sp.length && sp[k].s < e ? sp[k] : null;
      const nextMark = mi < marks.length ? marks[mi] : null;
      const nsAt = nextSpan ? Math.max(nextSpan.s, pos) : e;
      const nmAt = nextMark ? nextMark.at : e;
      if (!nextSpan && !nextMark) {
        this.text(top(), pos, e);
        break;
      }
      if (nextMark && nmAt <= nsAt) {
        this.text(top(), pos, nmAt);
        if (nextMark.kind === "b") {
          if (boldOpen) stack.pop();
          else {
            const b = document.createElement("strong");
            top().append(b);
            stack.push(b);
          }
          boldOpen = !boldOpen;
          pos = nmAt + 2;
        } else {
          const c = document.createElement("code");
          c.className = "rx-code";
          this.text(c, nmAt + 1, nextMark.end - 1);
          top().append(c);
          pos = nextMark.end;
        }
        mi++;
        continue;
      }
      this.text(top(), pos, nsAt);
      if (nextSpan.s >= pos) top().append(this.formula(nextSpan));
      else this.text(top(), pos, Math.min(nextSpan.e, e)); // a formula that started before this range: its text
      pos = Math.max(pos, nextSpan.e);
      k++;
    }
  }
}

function rangeEl(r, text) {
  const cls = `rx-r rx-r-${r.kind}`;
  if (r.href) return el("a", { class: cls, href: r.href, title: r.title || null }, text);
  return el("mark", { class: cls, title: r.title || null }, text);
}

function trimRange(t, s, e) {
  while (s < e && (t[s] === " " || t[s] === "\t" || t[s] === "\r")) s++;
  while (e > s && /\s/.test(t[e - 1])) e--;
  return [s, e];
}

function lineInto(ink, box, parts) {
  parts.forEach(([a, b], i) => {
    const [s, e] = trimRange(ink.t, a, b);
    if (i > 0) box.append(document.createElement("br"));
    ink.draw(box, s, e);
  });
}

function tableEl(ink, parts) {
  const t = ink.t;
  const rows = [];
  let head = false;
  for (const [s, e] of parts) {
    const line = t.slice(s, e);
    if (RE_TSEP.test(line)) {
      if (rows.length === 1) head = true;
      continue;
    }
    // cells: split on | outside formulas
    const cells = [];
    let a = s;
    const first = line.indexOf("|");
    a = s + first + 1;
    let k = ink.spanAt(a);
    for (let i = a; i < e; i++) {
      while (k < ink.spans.length && ink.spans[k].e <= i) k++;
      if (k < ink.spans.length && ink.spans[k].s <= i && i < ink.spans[k].e) {
        i = ink.spans[k].e - 1;
        continue;
      }
      if (t[i] === "|" && t[i - 1] !== "\\") {
        cells.push([a, i]);
        a = i + 1;
      }
    }
    if (a < e && t.slice(a, e).trim()) cells.push([a, e]);
    rows.push(cells);
  }
  const table = el("table", { class: "rx-tbl" });
  rows.forEach((cells, ri) => {
    const tr = el("tr", {});
    for (const [a, b] of cells) {
      const td = el(head && ri === 0 ? "th" : "td", {});
      const [s, e] = trimRange(t, a, b);
      ink.draw(td, s, e);
      tr.append(td);
    }
    table.append(tr);
  });
  return el("div", { class: "rx-tblwrap" }, table);
}

function blockEl(ink, b) {
  switch (b.type) {
    case "hr":
      return el("hr", { class: "rx-hr" });
    case "code": {
      const pre = el("pre", { class: "rx-pre" });
      b.parts.forEach(([s, e], i) => {
        if (i > 0) pre.append("\n");
        ink.text(pre, s, e);
      });
      return pre;
    }
    case "dm": {
      const [s, e] = b.parts[0];
      const k = ink.spanAt(s);
      const sp = ink.spans[k];
      const box = el("div", { class: "rx-dmb", style: b.level ? { marginLeft: `${b.level * 20}px` } : null });
      box.append(sp && sp.s === s ? ink.formula(sp) : ink.t.slice(s, e));
      return box;
    }
    case "table":
      return tableEl(ink, b.parts);
    case "h": {
      const p = el("p", { class: "rx-h" });
      lineInto(ink, p, b.parts);
      return p;
    }
    case "li": {
      const body = el("div", { class: "rx-lb" });
      lineInto(ink, body, b.parts);
      return el("div", { class: "rx-li", style: b.level ? { marginLeft: `${b.level * 20}px` } : null }, el("span", { class: "rx-lm", "aria-hidden": "true" }, b.marker), body);
    }
    default: {
      const p = el("p", { class: "rx-p" });
      lineInto(ink, p, b.parts);
      return p;
    }
  }
}

function drawRange(t, from, to, ranges, spans) {
  const sp = spans || mathSpans(t, from, to);
  const ink = new Inline(t, sp, ranges);
  return blocksOf(t, from, to, sp).map((b) => blockEl(ink, b));
}

export function rich(text, { from = 0, to, ranges = [] } = {}) {
  const t = String(text ?? "");
  const box = el("div", { class: "rx" });
  const end = to === undefined || to === null ? t.length : Math.min(to, t.length);
  try {
    box.append(...drawRange(t, Math.max(0, from), end, ranges));
  } catch (err) {
    box.replaceChildren(el("p", { class: "rx-p" }, t.slice(from, end)));
  }
  return box;
}

/* ================================================================ drawing a long text a slice at a time */

const jobs = new Set();
let timer = 0;

function tick() {
  timer = 0;
  const t0 = performance.now();
  while (jobs.size && performance.now() - t0 < BUDGET_MS) {
    for (const j of [...jobs]) {
      let done = true;
      try {
        done = j.step();
      } catch (err) {
        done = true;
      }
      if (done) {
        jobs.delete(j);
        j.finish();
      }
      if (performance.now() - t0 >= BUDGET_MS) break;
    }
  }
  if (jobs.size) timer = setTimeout(tick, 0);
}

function schedule(job) {
  jobs.add(job);
  if (!timer) timer = setTimeout(tick, 0);
}

/** cut t[from:to] at blank lines into slices of about SLICE characters (a formula never holds a blank line in practice) */
function slicesOf(t, from, to) {
  const out = [];
  const most = SLICE * 4;
  let a = from;
  while (a < to) {
    let b = a + SLICE;
    if (b >= to) b = to;
    else {
      const blank = t.indexOf("\n\n", b);
      if (blank >= 0 && blank + 2 <= to && blank - a <= most) b = blank + 2;
      else {
        const nl = t.indexOf("\n", b);
        b = nl >= 0 && nl + 1 <= to && nl - a <= most ? nl + 1 : Math.min(to, a + most);
      }
    }
    out.push([a, b]);
    a = b;
  }
  return out;
}

export function progressive(text, { from = 0, to, ranges = [], needles = [], skippable = false } = {}) {
  const t = String(text ?? "");
  const end = to === undefined || to === null ? t.length : Math.min(to, t.length);
  const node = el("div", { class: "rx" });
  const slices = slicesOf(t, Math.max(0, from), end);
  let i = 0;
  let cancelled = false;
  let marks = needles;
  let remark = null; // the job that marks the slices already drawn again, after a change of needles
  let resolve;
  const done = new Promise((r) => (resolve = r));
  const job = {
    step() {
      if (cancelled || i >= slices.length) return true;
      const [a, b] = slices[i++];
      const chunk = el("div", { class: skippable ? "rx-chunk rx-cv" : "rx-chunk" });
      try {
        chunk.append(...drawRange(t, a, b, ranges));
      } catch (err) {
        chunk.replaceChildren(el("p", { class: "rx-p" }, t.slice(a, b)));
      }
      if (marks.length) mark(chunk, marks);
      node.append(chunk);
      return i >= slices.length;
    },
    finish() {
      resolve(!cancelled);
    },
  };
  if (slices.length) schedule(job);
  else resolve(true);
  return {
    node,
    done,
    cancel() {
      cancelled = true;
      if (remark) jobs.delete(remark);
      if (jobs.delete(job)) resolve(false);
    },
    setNeedles(n) {
      marks = n || [];
      if (remark) jobs.delete(remark);
      const drawn = [...node.children];
      let k = 0;
      remark = {
        step() {
          if (cancelled || k >= drawn.length) return true;
          mark(drawn[k++], marks);
          return k >= drawn.length;
        },
        finish() {},
      };
      if (drawn.length) schedule(remark);
    },
  };
}

/** an inline formula wider than its line gets a line of its own that scrolls sideways */
export function fitWide(root) {
  if (!root || !root.isConnected) return;
  for (const m of root.querySelectorAll(".rx-math.rx-wide")) m.classList.remove("rx-wide");
  for (const m of root.querySelectorAll(".rx-math:not(.rx-dm)")) {
    const box = m.parentElement && m.parentElement.closest(".rx-p, .rx-lb, .rx-h, td, th, .rx");
    const w = box ? box.clientWidth : 0;
    if (w > 0 && m.getBoundingClientRect().width > w + 1) m.classList.add("rx-wide");
  }
}

/* ================================================================ marks */

const isAlnum = (c) => c !== undefined && /[A-Za-z0-9]/.test(c);
const isDigit = (c) => c !== undefined && c >= "0" && c <= "9";
const NUMERIC = /^-?\d+(?:\.\d+)?$/;
const STATED = /(?:\banswer\b[^.\n]{0,16}|\bis|=|:|\bequals|\bbe)\s*[*_]*\s*$/i;

function prep(needles) {
  const out = [];
  const seen = new Set();
  const order = { find: 0, key: 1, answer: 2 };
  for (const n of [...(needles || [])].sort((a, b) => (order[a.kind] ?? 3) - (order[b.kind] ?? 3))) {
    if (!n || typeof n.text !== "string") continue;
    const kind = n.kind === "find" || n.kind === "key" ? n.kind : "answer";
    const text = kind === "find" ? n.text.trim() : cleanAnswer(n.text);
    if (!text || (kind === "find" && text.length < 2) || text.length > 200) continue;
    const norm = normTex(text);
    const id = kind === "find" ? `f:${text.toLowerCase()}` : `a:${norm}`;
    if (seen.has(id)) continue; // an answer that is the key is marked as the key
    seen.add(id);
    // a lone character or symbol (7, n, \\pi) is everywhere in a solution: it is marked only where it is stated
    const weak = kind !== "find" && (text.length === 1 || /^\\[A-Za-z]+$/.test(text));
    out.push({ kind, text, lower: text.toLowerCase(), norm, numeric: kind !== "find" && NUMERIC.test(text), weak, title: n.title || null });
  }
  return out;
}

/** the next whole-token occurrence of needle n in s from `from`, or -1 */
function tokenAt(s, n, from) {
  const w = n.text;
  let i = s.indexOf(w, from);
  while (i >= 0) {
    const b = s[i - 1];
    const a = s[i + w.length];
    let ok = !(isAlnum(w[0]) && isAlnum(b)) && !(isAlnum(w[w.length - 1]) && isAlnum(a));
    if (ok && n.numeric) ok = !((b === "." || b === ",") && isDigit(s[i - 2])) && !((a === "." || a === ",") && isDigit(s[i + w.length + 1]));
    if (ok && n.weak) ok = STATED.test(s.slice(Math.max(0, i - 32), i));
    if (ok) return i;
    i = s.indexOf(w, i + 1);
  }
  return -1;
}

function hitsIn(s, ns) {
  const hits = [];
  let low = null;
  for (const n of ns) {
    if (n.kind === "find") {
      if (low === null) low = s.toLowerCase();
      for (let i = low.indexOf(n.lower); i >= 0; i = low.indexOf(n.lower, i + n.lower.length)) hits.push([i, i + n.lower.length, n]);
    } else {
      for (let i = tokenAt(s, n, 0); i >= 0; i = tokenAt(s, n, i + n.text.length)) hits.push([i, i + n.text.length, n]);
    }
  }
  if (hits.length < 2) return hits;
  hits.sort((x, y) => x[0] - y[0] || y[1] - x[1]);
  const keep = [];
  let end = -1;
  for (const h of hits) {
    if (h[0] >= end) {
      keep.push(h);
      end = h[1];
    }
  }
  return keep;
}

export function countIn(text, s, e, needle) {
  const ns = prep([needle]);
  if (!ns.length) return 0;
  return hitsIn(String(text ?? "").slice(s, e), ns).length;
}

function unmark(root) {
  const parents = new Set();
  for (const m of root.querySelectorAll("mark.rx-n")) {
    parents.add(m.parentNode);
    m.replaceWith(document.createTextNode(m.textContent));
  }
  for (const p of parents) if (p) p.normalize();
  for (const x of root.querySelectorAll(".rx-nm")) {
    x.classList.remove("rx-nm", "rx-nm-key", "rx-nm-answer", "rx-nm-find");
    if (x.dataset.rxTitle) {
      x.removeAttribute("title");
      delete x.dataset.rxTitle;
    }
  }
}

const SCRIPTS = new Set(["msub", "msup", "msubsup", "munder", "mover", "munderover", "mmultiscripts"]);
const RELATION = /^[=≤≥<>≈≡→⇒∴:≠]$/;
const STATED_TEX = /(?:=|<|>|\\leq?|\\geq?|\\approx|\\equiv|\\to|\\implies) ?$/;

/** a number written as an index or a power (v₃, n²) is never a stated answer */
function inScript(mn) {
  for (let n = mn; n && n.parentElement; n = n.parentElement) {
    const p = n.parentElement;
    if (SCRIPTS.has(p.localName)) return p.firstElementChild !== n;
    if (p.localName === "math") return false;
  }
  return false;
}

/** the number ends its formula right after a relation: "k ≥ 3", "t ≤ 7", "= 7." */
function statedLast(mn) {
  let next = mn.nextElementSibling;
  while (next && next.localName === "mo" && /^[.,;]$/.test(next.textContent.trim())) next = next.nextElementSibling;
  if (next) return false;
  const prev = mn.previousElementSibling;
  if (!prev) return mn.parentElement && mn.parentElement.childElementCount === 1;
  return prev.localName === "mo" && RELATION.test(prev.textContent.trim());
}

function markFormula(f, ns) {
  const tex = f.dataset.tex || "";
  const norm = normTex(tex);
  const inner = normTex(cleanAnswer(tex));
  let n = 0;
  const tag = (node, needle) => {
    if (node.classList.contains("rx-nm")) return;
    node.classList.add("rx-nm", `rx-nm-${needle.kind}`);
    if (needle.title && !node.title) {
      node.title = needle.title;
      node.dataset.rxTitle = "1";
    }
    n++;
  };
  for (const nd of ns) {
    if (nd.kind === "find") {
      if (tex.toLowerCase().includes(nd.lower)) tag(f, nd);
      continue;
    }
    if (inner === nd.norm) {
      tag(f, nd);
      continue;
    }
    if (nd.numeric && nd.text[0] !== "-") {
      for (const mn of f.querySelectorAll("mn")) {
        if (mn.textContent !== nd.text || inScript(mn)) continue;
        if (nd.weak && !mn.closest("menclose") && !statedLast(mn)) continue;
        tag(mn, nd);
      }
      continue;
    }
    if (nd.weak) {
      if (norm.endsWith(nd.norm) && STATED_TEX.test(norm.slice(0, norm.length - nd.norm.length))) tag(f, nd);
      continue;
    }
    const i = norm.indexOf(nd.norm);
    if (i >= 0 && !(isAlnum(nd.norm[0]) && isAlnum(norm[i - 1])) && !(isAlnum(nd.norm[nd.norm.length - 1]) && isAlnum(norm[i + nd.norm.length]))) tag(f, nd);
  }
  return n;
}

const SKIP_TEXT = ".rx-math:not(.rx-src), .rx-r, mark";

export function mark(root, needles) {
  if (!root) return 0;
  unmark(root);
  const ns = prep(needles);
  if (!ns.length) return 0;
  let count = 0;
  const texts = [];
  const walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT);
  for (let n = walker.nextNode(); n; n = walker.nextNode()) {
    if (!n.data || n.data.length < 1) continue;
    const p = n.parentElement;
    if (p && p.closest(SKIP_TEXT)) continue;
    texts.push(n);
  }
  for (const node of texts) {
    const s = node.data;
    const hits = hitsIn(s, ns);
    if (!hits.length) continue;
    const frag = document.createDocumentFragment();
    let pos = 0;
    for (const [a, b, nd] of hits) {
      if (a > pos) frag.append(s.slice(pos, a));
      frag.append(el("mark", { class: `rx-n rx-n-${nd.kind}`, title: nd.title }, s.slice(a, b)));
      pos = b;
      count++;
    }
    if (pos < s.length) frag.append(s.slice(pos));
    node.replaceWith(frag);
  }
  for (const f of root.querySelectorAll(".rx-math:not(.rx-src)")) count += markFormula(f, ns);
  return count;
}

/* ================================================================ passages in training rows */

const folded = new Map(); // text -> { s, map } for the last few texts searched

/** t lower-cased with every run of white space folded to one space, and the offset in t of each character */
function fold(t) {
  const hit = folded.get(t);
  if (hit) return hit;
  const low = t.toLowerCase();
  const same = low.length === t.length;
  const src = same ? low : t;
  const map = new Int32Array(src.length + 1);
  let out = "";
  const parts = [];
  let n = 0;
  let ws = false;
  let runStart = 0;
  for (let i = 0; i < src.length; i++) {
    const c = src[i];
    if (c === " " || c === "\n" || c === "\t" || c === "\r") {
      if (!ws) {
        map[n++] = i;
        parts.push(src.slice(runStart, i), " ");
        ws = true;
      }
      runStart = i + 1;
      continue;
    }
    ws = false;
    map[n++] = i;
  }
  parts.push(src.slice(runStart));
  out = parts.join("");
  if (!same) out = out.toLowerCase();
  map[n] = src.length;
  const rec = { s: out, map: map.subarray(0, n + 1) };
  folded.set(t, rec);
  if (folded.size > 6) folded.delete(folded.keys().next().value);
  return rec;
}

const foldText = (s) => String(s ?? "").toLowerCase().replace(/\s+/g, " ").trim();

export function findPassage(text, qtext, key) {
  const t = String(text ?? "");
  const q = foldText(qtext);
  if (!t || q.length < 12) return null;
  const F = fold(t);
  let head = q.slice(0, 60);
  let i = F.s.indexOf(head);
  if (i < 0 && q.length > 32) {
    head = q.slice(0, 32);
    i = F.s.indexOf(head);
  }
  if (i < 0) return null;
  const qLen = F.s.startsWith(q, i) ? q.length : head.length;
  const qe = i + qLen;
  const out = { qs: F.map[i], qe: F.map[qe - 1] + 1, ks: -1, ke: -1 };
  const k = foldText(cleanAnswer(key)) || foldText(key);
  if (!k) return out;
  // the key as a whole token within 400 characters after the question (more when the question text was cut at 160)
  const limit = qe + 400 + (String(qtext).length >= 160 ? 3000 : 0);
  let first = -1;
  let stated = -1;
  for (let j = F.s.indexOf(k, qe); j >= 0 && j <= limit; j = F.s.indexOf(k, j + 1)) {
    const b = F.s[j - 1];
    const a = F.s[j + k.length];
    if ((isAlnum(k[0]) && isAlnum(b)) || (isAlnum(k[k.length - 1]) && isAlnum(a))) continue;
    if (first < 0) first = j;
    if (/(answer|boxed\{|final)[^\n]{0,24}$/.test(F.s.slice(Math.max(qe, j - 40), j))) {
      stated = j;
      break;
    }
  }
  const at = stated >= 0 ? stated : first;
  if (at >= 0) {
    out.ks = F.map[at];
    out.ke = F.map[at + k.length - 1] + 1;
  }
  return out;
}
