// gainbars.js - two small single-round charts for the round page, drawn at the host's width (call again to redraw):
//
//   gainBars(host, { sure, unsure, total, bar, who })
//       The gain beyond chance of one round as three roomy horizontal bars, one per row: sure, unsure, total (fractions,
//       shown in points; null: "no estimate"), at most 720 px wide. The rows' names stand at their left (above their bars
//       below 480 px); each row's value stands in a column of
//       its own at the right, where it can overlap nothing. Zero is a line; a negative value runs left of it. The scale is
//       fixed at ±3 points, or the crown bar plus a point when that is larger, so rounds compare; a value beyond it is a bar
//       cut at the edge with a small triangle (its value is in the column). The crown bar (`bar`, the gain the bar asked
//       for, or null) is one thin vertical line across the three rows, named in the key above the chart. `who` names the
//       challenger in the chart's accessible name. Hovering a row shows its value.
//   classBar(host, { won, lost, unsure, same, unit })
//       The round's scored questions by class (counts) as one horizontal 100% bar: won and lost, the pair to compare, first
//       and in the contrasting colours, then unsure and same in greys; a key above, three ticks below (0%, 50%, 100%).
//       Hovering a part shows its count and share; `unit` ("count" | "percent") puts that unit first.
//   gainBarsLayout(width, values, measure?) / classBarLayout(width, values)
//       The pure layout behind each, no DOM: every box in px, so a test can check that nothing overlaps. `measure(text,
//       kind)` gives a text's width ("name" | "value" | "tick"); by default an estimate.
//
// The house rule (no labels on the plot): series names in a key above or as row names, values in the reading line, the
// value column and the hover, never printed on the marks; no leader lines or arrows but the small off-scale cap.

import { el, svgEl, fmtInt, fmtPct, MINUS } from "./util.js";
import { pal, tip } from "./charts.js";

const isNum = (v) => typeof v === "number" && Number.isFinite(v);
const signed = (v, d = 1) => {
  const t = Math.abs(v).toFixed(d);
  return `${Number(t) === 0 ? "" : v > 0 ? "+" : MINUS}${t}`;
};

const BAR_ROWS = [
  { key: "sure", name: "sure", what: "Sure questions, beyond chance" },
  { key: "unsure", name: "unsure", what: "Unsure questions, beyond chance" },
  { key: "total", name: "total", what: "Total gain" },
];
const CLASSES = [
  { key: "won", name: "won" },
  { key: "lost", name: "lost" },
  { key: "unsure", name: "unsure" },
  { key: "same", name: "same" },
];
const NARROW = 480; // below this width the row names stand above their bars
const MAX_W = 720; // wider, the values would stand far from their bars
const CLS = { name: "svgtxt gb-name", value: "svgtxt gb-val", tick: "svgtxt" };

/** a text's width without a DOM: about 0.6 em a character at 12-13 px */
const estimate = (text, kind) => String(text).length * (kind === "value" ? 7.4 : 7);

const valueText = (v) => (isNum(v) ? `${signed(v)} points` : "no estimate");
const tickText = (t, last) => `${t === 0 ? "0" : signed(t, Number.isInteger(t) ? 0 : 1)}${last ? " points" : ""}`;

/** the second blue of the gain charts (gainrounds.js splitTone): the accent a quarter of the way to the page */
function splitTone(P) {
  try {
    return window.d3.interpolateRgb(P.accent, P.surface)(0.27);
  } catch {
    return P.accentLt;
  }
}

/** the four shades of the classes: won the accent, lost the ink, unsure and same in greys (gainrounds.js classColors) */
function classColors(P) {
  let light = P.grey;
  try {
    light = window.d3.interpolateRgb(P.grey, P.surface)(0.45);
  } catch {
    /* the grey itself */
  }
  return { won: P.accent, lost: P.ink2, unsure: P.grey, same: light };
}

/* ---------------------------------------------------------------- the gain beyond chance of one round */

/** The layout of gainBars at `width` px for { sure, unsure, total, bar } (fractions). Returns { W, height, wide, S, x0, x1,
 *  zero, rows: [{ key, name, v, text, capped, bar: { x, y, w, h } | null, name: { x, y, anchor }, value: { x, y, anchor },
 *  cap: { x, y, dir } | null }], marker: { x, y0, y1, v } | null, ticks: [{ x, y, text, anchor }] }; values in points. */
export function gainBarsLayout(width, values, measure = estimate) {
  const W = Math.max(280, Math.min(MAX_W, Math.floor(width) || 560));
  const wide = W >= NARROW;
  const pts = (f) => (isNum(f) ? f * 100 : null);
  const vals = { sure: pts(values?.sure), unsure: pts(values?.unsure), total: pts(values?.total) };
  const bar = pts(values?.bar);
  // a fixed scale, so that rounds compare: ±3 points, or the crown bar plus a point, in half points
  const S = Math.max(3, isNum(bar) ? Math.ceil((Math.abs(bar) + 1) * 2) / 2 : 3);
  const texts = Object.fromEntries(BAR_ROWS.map((r) => [r.key, valueText(vals[r.key])]));
  const nameW = wide ? Math.ceil(Math.max(...BAR_ROWS.map((r) => measure(r.name, "name")))) : 0;
  const valW = Math.ceil(Math.max(...Object.values(texts).map((t) => measure(t, "value"))));
  const tickL = measure(tickText(-S), "tick");
  const tickR = measure(tickText(S, true), "tick");
  // the plot between the names and the value column, with room for its end ticks and the caps
  const x0 = Math.max(wide ? nameW + 22 : 10, Math.ceil(tickL / 2) + 2); // a left cap needs 9 px
  const x1 = Math.min(W - 1 - valW - 20, W - 1 - Math.ceil(tickR / 2) - 2); // a right cap, then 11 px, then the values
  const sx = (v) => x0 + ((Math.max(-S, Math.min(S, v)) + S) / (2 * S)) * (x1 - x0);
  const zero = sx(0);
  const barH = 14;
  const rowH = wide ? 36 : 46;
  const top = 6;
  const rows = BAR_ROWS.map((r, i) => {
    const yTop = top + i * rowH;
    const yBar = wide ? yTop + (rowH - barH) / 2 : yTop + 20;
    const mid = yBar + barH / 2;
    const v = vals[r.key];
    const capped = isNum(v) && Math.abs(v) > S;
    return {
      key: r.key,
      what: r.what,
      label: r.name,
      v,
      text: texts[r.key],
      capped,
      bar: isNum(v) ? { x: Math.min(zero, sx(v)), y: yBar, w: Math.abs(sx(v) - zero), h: barH } : null,
      name: wide ? { x: nameW, y: mid + 4, anchor: "end" } : { x: x0, y: yTop + 12, anchor: "start" },
      value: { x: W - 1, y: mid + 4, anchor: "end" },
      cap: capped ? { x: v > 0 ? x1 : x0, y: mid, dir: v > 0 ? 1 : -1 } : null,
      band: { y: yTop, h: rowH },
    };
  });
  const bottom = top + BAR_ROWS.length * rowH;
  const first = rows[0].bar ? rows[0].bar.y : top + 4;
  const last = rows[rows.length - 1];
  const marker = isNum(bar) ? { x: sx(bar), y0: first - 4, y1: last.band.y + (wide ? (rowH + barH) / 2 : 20 + barH) + 4, v: bar } : null;
  const ticks = [-S, 0, S].map((t, i) => ({ x: sx(t), y: bottom + 14, text: tickText(t, i === 2), anchor: "middle", v: t }));
  return { W, height: bottom + 22, wide, S, x0, x1, zero, rows, marker, ticks };
}

/** the key above gainBars: the crown bar's thin vertical line */
function markerGlyph(color) {
  const s = svgEl("svg", { width: 16, height: 14, viewBox: "0 0 16 14", "aria-hidden": "true" });
  s.append(svgEl("line", { x1: 8, x2: 8, y1: 1, y2: 13, stroke: color, "stroke-width": 2, "stroke-linecap": "round" }));
  return s;
}

function hover(g, content) {
  const show = (e) => {
    const b = g.getBoundingClientRect();
    tip.show(content(), e && e.clientX !== undefined ? e.clientX : b.right, e && e.clientY !== undefined ? e.clientY : b.top + b.height / 2);
  };
  g.addEventListener("mouseenter", show);
  g.addEventListener("mousemove", show);
  g.addEventListener("mouseleave", () => tip.hide());
  g.addEventListener("focus", () => show(null));
  g.addEventListener("blur", () => tip.hide());
}

export function gainBars(host, values = {}) {
  const P = pal();
  const color = { sure: P.accent, unsure: splitTone(P), total: P.ink2 };
  const L = gainBarsLayout(host.getBoundingClientRect().width, values, (t, kind) => measureText(t, CLS[kind]));
  const who = values.who ? ` of ${values.who}` : "";
  const label = `Gain beyond chance${who}: ${L.rows.map((r) => `${r.label} ${r.text}`).join(", ")}${L.marker ? `; crown bar ${signed(L.marker.v)} points` : ""}`;
  const svg = svgEl("svg", { class: "gb-svg", width: L.W, height: L.height, viewBox: `0 0 ${L.W} ${L.height}`, role: "img", "aria-label": label });
  // the zero line and the ticks below
  svg.append(svgEl("line", { x1: L.zero, x2: L.zero, y1: 2, y2: L.ticks[0].y - 11, stroke: P.axis, "stroke-width": 1 }));
  for (const t of L.ticks) svg.append(svgEl("text", { class: CLS.tick, x: t.x, y: t.y, "text-anchor": t.anchor, "data-tick": t.v }, t.text));
  for (const r of L.rows) {
    const g = svgEl("g", { class: "gb-row", tabindex: "0", role: "img", "data-row": r.key, "data-v": r.v ?? "", "data-capped": r.capped ? "1" : null, "aria-label": `${r.label}: ${r.text}` });
    g.append(svgEl("rect", { x: 0, y: r.band.y, width: L.W, height: r.band.h, fill: "transparent" }));
    g.append(svgEl("text", { class: CLS.name, x: r.name.x, y: r.name.y, "text-anchor": r.name.anchor }, r.label));
    if (r.bar && r.bar.w >= 0.5) g.append(svgEl("rect", { class: "gb-bar", x: r.bar.x, y: r.bar.y, width: r.bar.w, height: r.bar.h, rx: 2, fill: color[r.key] }));
    if (r.cap) {
      const { x, y, dir } = r.cap;
      g.append(svgEl("path", { class: "gb-cap", d: `M${x + dir * 2},${y - 6}L${x + dir * 9},${y}L${x + dir * 2},${y + 6}Z`, fill: color[r.key] }));
    }
    g.append(svgEl("text", { class: CLS.value, x: r.value.x, y: r.value.y, "text-anchor": r.value.anchor }, r.text));
    hover(g, () => ({ title: r.what, sub: values.who || null, groups: [{ rows: [{ label: r.label, text: r.text + (r.capped ? ", beyond the scale" : ""), color: color[r.key], kind: "bar" }].concat(L.marker ? [{ label: "crown bar", text: `${signed(L.marker.v)} points`, color: P.ink3, kind: "line" }] : []) }] }));
    svg.append(g);
  }
  if (L.marker) {
    const m = svgEl("g", { class: "gb-marker", "data-v": L.marker.v });
    m.append(svgEl("line", { x1: L.marker.x, x2: L.marker.x, y1: L.marker.y0, y2: L.marker.y1, stroke: P.ink3, "stroke-width": 1.5, "stroke-linecap": "round" }));
    m.append(svgEl("rect", { x: L.marker.x - 5, y: L.marker.y0, width: 10, height: L.marker.y1 - L.marker.y0, fill: "transparent" }));
    hover(m, () => ({ title: "Crown bar", sub: "The gain the crown bar asked for", groups: [{ rows: [{ label: "crown bar", text: `${signed(L.marker.v)} points`, color: P.ink3, kind: "line" }] }] }));
    svg.append(m);
  }
  const key = L.marker ? el("div", { class: "ui-legend gb-key" }, el("span", { class: "ui-key" }, markerGlyph(P.ink3), "crown bar")) : null;
  host.replaceChildren(...[key, svg].filter(Boolean));
  return L;
}

/* ---------------------------------------------------------------- the questions by class, one bar */

/** The layout of classBar at `width` px for { won, lost, unsure, same } (counts). Returns { W, height, n, bar: { y, h },
 *  parts: [{ key, name, count, share, x, w }], ticks: [{ x, y, text, anchor }] }. */
export function classBarLayout(width, values) {
  const W = Math.max(280, Math.min(MAX_W, Math.floor(width) || 560));
  const counts = CLASSES.map((c) => ({ ...c, count: isNum(values?.[c.key]) && values[c.key] > 0 ? values[c.key] : 0 }));
  const n = counts.reduce((s, c) => s + c.count, 0);
  const bar = { y: 4, h: 24 };
  const live = counts.filter((c) => c.count > 0);
  const gaps = Math.max(0, live.length - 1) * 2; // 2 px of page between the parts
  let x = 0;
  const parts = counts.map((c) => {
    const w = n > 0 ? (c.count / n) * (W - gaps) : 0;
    const part = { key: c.key, name: c.name, count: c.count, share: n > 0 ? c.count / n : null, x, w };
    if (w > 0) x += w + 2;
    return part;
  });
  const ty = bar.y + bar.h + 16;
  const ticks = [
    { x: 0, y: ty, text: "0%", anchor: "start" },
    { x: W / 2, y: ty, text: "50%", anchor: "middle" },
    { x: W, y: ty, text: "100% of questions", anchor: "end" },
  ];
  return { W, height: ty + 6, n, bar, parts, ticks };
}

function barGlyph(color) {
  const s = svgEl("svg", { width: 16, height: 14, viewBox: "0 0 16 14", "aria-hidden": "true" });
  s.append(svgEl("rect", { x: 3, y: 2.5, width: 10, height: 9, rx: 2, fill: color }));
  return s;
}

export function classBar(host, values = {}) {
  const P = pal();
  const color = classColors(P);
  const L = classBarLayout(host.getBoundingClientRect().width, values);
  const pct = (s) => (isNum(s) ? fmtPct(s, 1) : "n/a");
  const words = (p) => (values.unit === "percent" ? `${pct(p.share)} · ${fmtInt(p.count)} of ${fmtInt(L.n)} questions` : `${fmtInt(p.count)} of ${fmtInt(L.n)} questions · ${pct(p.share)}`);
  const svg = svgEl("svg", { class: "gb-svg", width: L.W, height: L.height, viewBox: `0 0 ${L.W} ${L.height}`, role: "img", "aria-label": `Questions by class: ${L.parts.map((p) => `${p.name} ${words(p)}`).join(", ")}` });
  for (const p of L.parts) {
    if (!(p.w > 0)) continue;
    const g = svgEl("g", { class: "gb-part", tabindex: "0", role: "img", "data-part": p.key, "data-count": p.count, "aria-label": `${p.name}: ${words(p)}` });
    g.append(svgEl("rect", { x: p.x, y: L.bar.y, width: Math.max(0.5, p.w), height: L.bar.h, rx: p.w > 4 ? 2 : 0, fill: color[p.key] }));
    hover(g, () => ({ title: `${p.name.charAt(0).toUpperCase()}${p.name.slice(1)}`, groups: [{ rows: [{ label: p.name, text: words(p), color: color[p.key], kind: "bar" }] }] }));
    svg.append(g);
  }
  for (const t of L.ticks) svg.append(svgEl("text", { class: CLS.tick, x: t.x, y: t.y, "text-anchor": t.anchor }, t.text));
  const key = el("div", { class: "ui-legend gb-key" }, ...CLASSES.map((c) => el("span", { class: "ui-key" }, barGlyph(color[c.key]), c.name)));
  host.replaceChildren(key, svg);
  return L;
}

/* ---------------------------------------------------------------- measuring */

let probe = null;

/** a text's width as drawn with class `cls` (in a hidden svg, so the class's CSS applies) */
function measureText(text, cls) {
  if (!probe || !probe.isConnected) {
    probe = svgEl("svg", { width: 0, height: 0, "aria-hidden": "true", style: { position: "absolute", left: "0", top: "0", visibility: "hidden", pointerEvents: "none" } });
    document.body.append(probe);
  }
  const t = svgEl("text", { class: cls }, String(text));
  probe.append(t);
  const w = t.getComputedTextLength();
  t.remove();
  return w;
}
