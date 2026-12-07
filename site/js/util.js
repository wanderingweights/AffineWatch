// util.js - small DOM and formatting helpers shared by every section.
//
//   el(tag, attrs?, ...children)      HTML element; string children become text nodes (never innerHTML)
//   svgEl(tag, attrs?, ...children)   SVG element in the SVG namespace
//   fmtInt(n)                         1,234
//   fmtPct(frac, digits = 1)          0.5412 -> "54.1%"
//   fmtPts(frac, digits = 1, signed)  0.0213 -> "+2.1 points" (differences of fractions are shown as points)
//   fmtNum(x, digits = 2)             plain decimal with a real minus sign
//   fmtRel(unixSeconds, nowSeconds)   "3 h ago", "12 min ago", "2 d ago"
//   fmtDur(seconds)                   "1 h 22 min", "47 min"
//   relSpan(unixSeconds, prefix?)     <time> element that keeps its text current
//   nowSec()                          current time in seconds
//   median(xs), mean(xs), sd(xs), quantile(xs, q)   numeric helpers that ignore null/NaN

export const MINUS = "−";

export function el(tag, attrs, ...children) {
  const node = document.createElement(tag);
  apply(node, attrs, children);
  return node;
}

export function svgEl(tag, attrs, ...children) {
  const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
  apply(node, attrs, children);
  return node;
}

function apply(node, attrs, children) {
  if (attrs && typeof attrs === "object" && !(attrs instanceof Node) && !Array.isArray(attrs)) {
    for (const [k, v] of Object.entries(attrs)) {
      if (v === null || v === undefined || v === false) continue;
      if (k === "class") node.setAttribute("class", v);
      else if (k === "text") node.textContent = v;
      else if (k === "style" && typeof v === "object") Object.assign(node.style, v);
      else if (k.startsWith("on") && typeof v === "function") node.addEventListener(k.slice(2), v);
      else node.setAttribute(k, v === true ? "" : String(v));
    }
  } else if (attrs !== undefined && attrs !== null) {
    children = [attrs, ...children];
  }
  for (const c of children.flat()) {
    if (c === null || c === undefined || c === false) continue;
    node.append(c instanceof Node ? c : document.createTextNode(String(c)));
  }
}

const nf0 = new Intl.NumberFormat("en-US", { maximumFractionDigits: 0 });

function minus(s) {
  return s.replace("-", MINUS);
}

export function fmtInt(n) {
  if (n === null || n === undefined || Number.isNaN(n)) return "n/a";
  return minus(nf0.format(n));
}

export function fmtNum(x, digits = 2) {
  if (x === null || x === undefined || Number.isNaN(x)) return "n/a";
  return minus(x.toFixed(digits));
}

export function fmtPct(frac, digits = 1) {
  if (frac === null || frac === undefined || Number.isNaN(frac)) return "n/a";
  return minus((frac * 100).toFixed(digits)) + "%";
}

export function fmtPts(frac, digits = 1, signed = true) {
  if (frac === null || frac === undefined || Number.isNaN(frac)) return "n/a";
  const v = frac * 100;
  const s = v.toFixed(digits);
  const sign = signed && v > 0 && Number(s) !== 0 ? "+" : "";
  return minus(sign + s) + " points";
}

export function nowSec() {
  return Date.now() / 1000;
}

export function fmtRel(ts, now = nowSec()) {
  if (ts === null || ts === undefined) return "n/a";
  const d = now - ts;
  const ad = Math.abs(d);
  let t;
  if (ad < 45) t = "moments";
  else if (ad < 90 * 60) t = `${Math.max(1, Math.round(ad / 60))} min`;
  else if (ad < 36 * 3600) t = `${Math.round(ad / 3600)} h`;
  else if (ad < 14 * 86400) t = `${Math.round(ad / 86400)} d`;
  else t = `${Math.round(ad / (7 * 86400))} wk`;
  if (t === "moments") return d >= 0 ? "just now" : "in moments";
  return d >= 0 ? `${t} ago` : `in ${t}`;
}

export function fmtDur(s) {
  if (s === null || s === undefined) return "n/a";
  const m = Math.round(s / 60);
  if (m < 60) return `${m} min`;
  const h = Math.floor(m / 60);
  const r = m % 60;
  return r ? `${h} h ${r} min` : `${h} h`;
}

/** A <time> element whose text is refreshed by main.js every 30 s. */
export function relSpan(ts, prefix = "") {
  const t = el("time", { class: "rel", "data-ts": ts, "data-prefix": prefix });
  t.textContent = prefix + fmtRel(ts);
  return t;
}

export function refreshRel(root = document) {
  const now = nowSec();
  for (const t of root.querySelectorAll("time.rel[data-ts]")) {
    t.textContent = (t.dataset.prefix || "") + fmtRel(Number(t.dataset.ts), now);
  }
}

const clean = (xs) => xs.filter((x) => x !== null && x !== undefined && !Number.isNaN(x));

export function mean(xs) {
  const a = clean(xs);
  return a.length ? a.reduce((s, x) => s + x, 0) / a.length : null;
}

export function sd(xs) {
  const a = clean(xs);
  if (a.length < 2) return null;
  const m = mean(a);
  return Math.sqrt(a.reduce((s, x) => s + (x - m) ** 2, 0) / (a.length - 1));
}

export function quantile(xs, q) {
  const a = clean(xs).sort((x, y) => x - y);
  if (!a.length) return null;
  const pos = (a.length - 1) * q;
  const lo = Math.floor(pos);
  const hi = Math.ceil(pos);
  return a[lo] + (a[hi] - a[lo]) * (pos - lo);
}

export function median(xs) {
  return quantile(xs, 0.5);
}

export function plural(n, one, many = one + "s") {
  return `${fmtInt(n)} ${n === 1 ? one : many}`;
}

/* ---------------------------------------------------------------- helpers added for Crowns / Integrity / Pool / Grader / Training */
//   ranks(xs), spearman(xs, ys)     rank correlation (ties share the mean rank); null when fewer than 4 pairs
//   ivPool(ests)                    inverse-variance pooled { delta, se, n } of [{ delta, se }] (n = number pooled)
//   poolCounts(rates), wilson(k, n) pool rates by summing counts (k = round(value * n)) with a Wilson 95% interval
//   normCdf(z), normPdf(z)          standard normal
//   reasonLabel(code)               plain label for a retire / withdraw / audit reason code
//   fmtP(p)                         "p 0.02" or "p < 0.001"
//   list(items, last = "and")       "a, b and c"
//   examplesHash(round, filters)    "#examples?round=163&flag=..."
//   openExamples(ctx, round, filters)  open the example browser on that round (here, or on the round's page)
//   ptsTick(v)                      axis tick for a value already in points: "+2", "−2", "0"
//   pctTick(frac)                   axis tick for a fraction: "5%"
//   hashStr(s)                      small stable integer hash (for deterministic jitter)

export function ranks(xs) {
  const idx = xs.map((v, i) => [v, i]).sort((a, b) => a[0] - b[0]);
  const out = new Array(xs.length);
  for (let i = 0; i < idx.length; ) {
    let j = i;
    while (j + 1 < idx.length && idx[j + 1][0] === idx[i][0]) j++;
    const r = (i + j) / 2 + 1;
    for (let k = i; k <= j; k++) out[idx[k][1]] = r;
    i = j + 1;
  }
  return out;
}

export function spearman(xs, ys) {
  const pairs = xs.map((x, i) => [x, ys[i]]).filter(([x, y]) => x !== null && y !== null && x !== undefined && y !== undefined && Number.isFinite(x) && Number.isFinite(y));
  if (pairs.length < 4) return null;
  const rx = ranks(pairs.map((p) => p[0]));
  const ry = ranks(pairs.map((p) => p[1]));
  const mx = mean(rx);
  const my = mean(ry);
  let sxy = 0;
  let sxx = 0;
  let syy = 0;
  for (let i = 0; i < rx.length; i++) {
    sxy += (rx[i] - mx) * (ry[i] - my);
    sxx += (rx[i] - mx) ** 2;
    syy += (ry[i] - my) ** 2;
  }
  return sxx > 0 && syy > 0 ? sxy / Math.sqrt(sxx * syy) : null;
}

export function ivPool(ests) {
  const ok = ests.filter((e) => e && Number.isFinite(e.delta) && Number.isFinite(e.se) && e.se > 0);
  if (!ok.length) return null;
  let sw = 0;
  let swd = 0;
  for (const e of ok) {
    const w = 1 / (e.se * e.se);
    sw += w;
    swd += w * e.delta;
  }
  return { delta: swd / sw, se: 1 / Math.sqrt(sw), n: ok.length };
}

/** Wilson 95% interval for k successes in n trials. */
export function wilson(k, n, z = 1.96) {
  if (!(n > 0)) return null;
  const p = k / n;
  const z2 = z * z;
  const d = 1 + z2 / n;
  const c = (p + z2 / (2 * n)) / d;
  const h = (z * Math.sqrt((p * (1 - p)) / n + z2 / (4 * n * n))) / d;
  return { value: p, lo: Math.max(0, c - h), hi: Math.min(1, c + h) };
}

/** Pool rates across rounds by summing counts: k = round(value * n) per round, then sum k / sum n with a Wilson interval.
 *  Correct near zero, unlike pooling proportions by inverse variance. Rates without a count n are skipped. */
export function poolCounts(rates) {
  let k = 0;
  let n = 0;
  for (const r of rates) {
    if (!r || !Number.isFinite(r.value) || !(r.n > 0)) continue;
    k += Math.round(r.value * r.n);
    n += r.n;
  }
  const w = wilson(k, n);
  return w ? { ...w, n, k } : null;
}

export function normPdf(z) {
  return Math.exp(-0.5 * z * z) / Math.sqrt(2 * Math.PI);
}

export function normCdf(z) {
  // Abramowitz and Stegun 7.1.26
  const t = 1 / (1 + 0.3275911 * Math.abs(z) / Math.SQRT2);
  const y = 1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-(z * z) / 2);
  return z >= 0 ? 0.5 * (1 + y) : 0.5 * (1 - y);
}

const REASONS = {
  high: "too easy",
  low: "too hard",
  withdrawn: "removed as broken",
  ok: "fine",
  bad_key: "wrong key",
  wrong_key: "wrong key",
  multi_answer: "several valid answers",
  multiple_answers: "several valid answers",
  ill_posed: "ill-posed",
  partial_key: "key covers part of the answer",
  needs_figure: "needs a missing figure",
  format_mismatch: "answer format mismatch",
  mc_letter_key: "multiple-choice letter as key",
  ambiguous: "ambiguous",
  duplicate: "duplicate",
  proof: "asks for a proof",
  truncated: "cut off",
  trivial: "trivial",
};

export function reasonLabel(code) {
  if (code === null || code === undefined || code === "") return "unknown";
  const k = String(code).toLowerCase().replace(/[\s-]+/g, "_");
  return REASONS[k] || String(code).replace(/_/g, " ");
}

export function fmtP(p) {
  if (p === null || p === undefined || Number.isNaN(p)) return "n/a";
  if (p < 0.001) return "p < 0.001";
  return `p ${p < 0.1 ? p.toFixed(3) : p.toFixed(2)}`;
}

export function list(items, last = "and") {
  const a = items.filter((x) => x !== null && x !== undefined && x !== "");
  if (a.length <= 1) return a.join("");
  return `${a.slice(0, -1).join(", ")} ${last} ${a[a.length - 1]}`;
}

export function examplesHash(round, filters = {}) {
  const q = new URLSearchParams();
  q.set("round", String(round));
  for (const [k, v] of Object.entries(filters)) if (v !== null && v !== undefined) q.set(k, String(v));
  return `#examples?${q.toString()}`;
}

export function openExamples(ctx, round, filters = {}) {
  ctx.go({ examples: [round, filters] }); // the router: this page's browser, or the round page that holds it
}

export function ptsTick(v) {
  return (v > 0 ? "+" : v < 0 ? MINUS : "") + Math.abs(Math.round(v * 100) / 100);
}

export function pctTick(frac) {
  return `${Math.round(frac * 1000) / 10}%`;
}

export function hashStr(s) {
  let h = 2166136261;
  for (let i = 0; i < s.length; i++) h = Math.imul(h ^ s.charCodeAt(i), 16777619);
  return (h >>> 0) / 4294967296;
}
