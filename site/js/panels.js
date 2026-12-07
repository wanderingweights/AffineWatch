// panels.js - the svg kit the Progress page draws with, and its small panels on one shared x axis (the small multiples of
// "Outside benchmarks, one by one" and of "What crowned files train on, over time"). Colours come from charts.js pal() at
// draw time; chart text is 12 px in the muted inks (.pg-svg in css/progress.css), never a series colour.
//
//   RING, NEAR                      the ring in the page colour around a dot; how close the pointer must come to a dot (px)
//   RANGE_OPACITY                   the fill of a 95% range drawn as a band behind its dot
//   widthOf(host, max)              the width a chart gets: its host's, between 260 px and `max`
//   frame(host, W, H, label)        an svg with its layers, back to front: grid, refs, area, marks, labels, hover, hit
//   line(g, ...), text(g, ...)      a one-pixel line; a label (12 px)
//   textW(svg, str, cls?)           the rendered width of a label
//   dotMark(g, x, y, P, hollow)     a dot or ring with the page-coloured ring around it
//   edgeMark(g, x, y, P, fill, dir) a triangle at the edge of a plot for a value beyond it ("up" | "down" | "left" | "right")
//   whisker(x0, x1, y, color, cap?) a horizontal range with end caps
//   cellFill(t, hue, P)             a shade from the faint grid colour (t = 0) to the full hue (t = 1)
//   key(kind, P, color?), legendOf(items, P)  the legend keys of the Progress figures (vline: a crown bar, in `color`)
//   follow(ctx, target, e)          open a record; a modifier or middle click opens it in a new tab
//   at(svg, W, e)                   pointer position in svg units
//   tableView(build, label?)        a quiet disclosure that builds its table the first time it opens
//   hoverDots(svg, g, W, items, { box, show, open, P })   nearest-dot hover and click

import { el, svgEl } from "./util.js";
import { tip, glyph } from "./charts.js";

const d3 = window.d3;

export const RING = 2; // the ring in the page colour around every dot
export const NEAR = 16; // px: how close the pointer must come to a dot
export const RANGE_OPACITY = 0.24; // the fill of a 95% range drawn as a band behind its dot

export function widthOf(host, max) {
  const w = Math.floor(host.getBoundingClientRect().width);
  return Math.max(260, Math.min(max, w > 0 ? w : max));
}

/** an svg with its layers, back to front */
export function frame(host, W, H, label) {
  const svg = svgEl("svg", { class: "pg-svg", width: W, height: H, viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": label });
  const g = {};
  for (const n of ["grid", "refs", "area", "marks", "labels", "hover", "hit"]) svg.append((g[n] = svgEl("g", {})));
  host.append(svg);
  return { svg, g, W, H };
}

export function line(g, x1, y1, x2, y2, stroke, extra = {}) {
  return g.appendChild(svgEl("line", { x1, y1, x2, y2, stroke, "stroke-width": 1, ...extra }));
}

export function text(g, x, y, str, { anchor = "start", cls = "" } = {}) {
  return g.appendChild(svgEl("text", { class: cls || null, x, y, "text-anchor": anchor }, str));
}

/** rendered width of a label in this svg (12 px chart text) */
export function textW(svg, str, cls = "") {
  const t = svgEl("text", { class: cls || null, x: -999, y: -999 }, str);
  svg.append(t);
  const w = t.getComputedTextLength();
  t.remove();
  return w;
}

/** a dot or ring with the ring in the page colour around it, so overlapping marks stay apart */
export function dotMark(g, x, y, P, hollow) {
  const r = hollow ? 4 : 4.5;
  const sw = hollow ? 1.6 : 0;
  g.append(svgEl("circle", { cx: x, cy: y, r: r + sw / 2 + RING, fill: P.surface }));
  g.append(svgEl("circle", { cx: x, cy: y, r, fill: hollow ? P.surface : P.accent, stroke: hollow ? P.grey : "none", "stroke-width": sw }));
  return r + sw / 2 + RING;
}

/** a triangle at the edge of a plot for a value beyond it; dir "right" | "left" | "up" | "down" */
export function edgeMark(g, x, y, P, fill, dir = "right") {
  const rot = { right: 90, left: 270, up: 0, down: 180 }[dir] ?? 90;
  g.append(svgEl("path", { d: d3.symbol().type(d3.symbolTriangle).size(62)(), transform: `translate(${x} ${y}) rotate(${rot})`, fill, stroke: P.surface, "stroke-width": RING, "paint-order": "stroke" }));
}

/** a horizontal range line with end caps: x0 to x1 at y */
export function whisker(x0, x1, y, color, cap = 4) {
  const at = { stroke: color, "stroke-width": 1.5, "stroke-linecap": "round" };
  return [svgEl("line", { x1: x0, x2: x1, y1: y, y2: y, ...at }), svgEl("line", { x1: x0, x2: x0, y1: y - cap, y2: y + cap, ...at }), svgEl("line", { x1: x1, x2: x1, y1: y - cap, y2: y + cap, ...at })];
}

/** the fill of a shaded cell: t from 0 (the faint grid colour) to 1 (the full hue) */
export function cellFill(t, hue, P) {
  return d3.interpolateRgb(P.grid, hue)(Math.max(0, Math.min(1, t)));
}

/** a legend key for the custom marks (the standard kinds come from charts.glyph) */
export function key(kind, P, color = null) {
  const s = svgEl("svg", { width: 16, height: 14, viewBox: "0 0 16 14", "aria-hidden": "true" });
  if (kind === "dot") s.append(svgEl("circle", { cx: 8, cy: 7, r: 4.5, fill: P.accent }));
  else if (kind === "ring") s.append(svgEl("circle", { cx: 8, cy: 7, r: 4, fill: P.surface, stroke: P.grey, "stroke-width": 1.6 }));
  else if (kind === "tick-o") s.append(svgEl("rect", { x: 6.2, y: 0.5, width: 3.6, height: 13, rx: 0.8, fill: P.surface, stroke: P.ink2, "stroke-width": 1.3 }));
  else if (kind === "tick") s.append(svgEl("rect", { x: 6.2, y: 0.5, width: 3.6, height: 13, rx: 0.8, fill: P.grey }));
  else if (kind === "band") s.append(svgEl("rect", { x: 1, y: 2, width: 14, height: 10, rx: 1.5, fill: P.noise, stroke: P.axis, "stroke-width": 0.75 }));
  else if (kind === "vline") s.append(svgEl("line", { x1: 8, x2: 8, y1: 0.5, y2: 13.5, stroke: color || P.grey, "stroke-width": 1.5 }));
  else if (kind === "dot-range") s.append(svgEl("rect", { x: 0, y: 3, width: 16, height: 8, rx: 4, fill: P.accent, "fill-opacity": RANGE_OPACITY }), svgEl("circle", { cx: 8, cy: 7, r: 4.5, fill: P.accent }));
  else if (kind === "dot-vrange") s.append(svgEl("line", { x1: 8, x2: 8, y1: 0.5, y2: 13.5, stroke: P.accentLt, "stroke-width": 1.5, "stroke-linecap": "round" }), svgEl("circle", { cx: 8, cy: 7, r: 3, fill: P.accent }));
  else if (kind === "dot-first") s.append(svgEl("circle", { cx: 8, cy: 7, r: 3, fill: P.grey }));
  else if (kind === "bar-range") s.append(svgEl("rect", { x: 0, y: 2, width: 10, height: 10, rx: 1.5, fill: P.accent }), ...whisker(5, 15, 7, P.ink, 3));
  else if (kind === "cells") {
    s.setAttribute("width", 40);
    s.setAttribute("viewBox", "0 0 40 14");
    [0.08, 0.35, 1].forEach((t, i) => s.append(svgEl("rect", { x: i * 13 + 1, y: 1, width: 12, height: 12, rx: 2, fill: cellFill(t, P.accent, P) })));
  } else return glyph(kind, kind === "dash" ? P.grey : kind === "line" ? P.ink2 : P.accent);
  return s;
}

/** legend items [{ kind, label, color? }] as the children of figure()'s legend row */
export function legendOf(items, P) {
  const f = document.createDocumentFragment();
  for (const it of items) f.append(el("span", { class: "ui-key" }, it.kind === "vline" ? key("vline", P, it.color) : it.color ? glyph(it.kind, it.color) : key(it.kind, P), it.label));
  return f;
}

/** follow a record link: a modifier or middle click opens it in a new tab */
export function follow(ctx, target, e) {
  if (e && (e.metaKey || e.ctrlKey || e.shiftKey || e.button === 1)) window.open(ctx.href(target), "_blank", "noopener");
  else ctx.go(target);
}

/** pointer position in svg units */
export function at(svg, W, e) {
  const b = svg.getBoundingClientRect();
  const k = W / (b.width || W);
  return [(e.clientX - b.left) * k, (e.clientY - b.top) * k];
}

/** A table view behind a chart: a quiet disclosure that builds its table the first time it opens. */
export function tableView(build, label = "Table view") {
  const d = el("details", { class: "pg-tv" }, el("summary", {}, label));
  let built = false;
  d.addEventListener("toggle", () => {
    if (!d.open || built) return;
    built = true;
    d.append(build());
  });
  return d;
}

/** Nearest-dot hover and click: the target is a circle of NEAR px around each mark, larger than the mark. */
export function hoverDots(svg, g, W, items, { box, show, open, P }) {
  const ring = svgEl("circle", { r: 9, fill: "none", stroke: P.ink, "stroke-width": 1.5, visibility: "hidden", "pointer-events": "none" });
  g.hover.append(ring);
  const rect = svgEl("rect", { x: box[0], y: box[1], width: box[2] - box[0], height: box[3] - box[1], fill: "transparent", style: { touchAction: "pan-y" } });
  g.hit.append(rect);
  if (!items.length) return;
  const del = d3.Delaunay.from(items, (d) => d.px, (d) => d.py);
  const find = (e) => {
    const [mx, my] = at(svg, W, e);
    const it = items[del.find(mx, my)];
    return it && Math.hypot(it.px - mx, it.py - my) <= NEAR ? it : null;
  };
  const leave = () => {
    ring.setAttribute("visibility", "hidden");
    rect.style.cursor = "default";
    tip.hide();
  };
  rect.addEventListener("pointermove", (e) => {
    const it = find(e);
    if (!it) return leave();
    ring.setAttribute("cx", it.px);
    ring.setAttribute("cy", it.py);
    ring.setAttribute("visibility", "visible");
    rect.style.cursor = "pointer";
    tip.show(show(it), e.clientX, e.clientY);
  });
  rect.addEventListener("pointerleave", leave);
  rect.addEventListener("click", (e) => {
    const it = find(e);
    if (it) open(it, e);
  });
  rect.addEventListener("auxclick", (e) => {
    const it = e.button === 1 ? find(e) : null;
    if (it) open(it, e);
  });
}

/* ---------------------------------------------------------------- one small panel on a shared x axis */

const PANEL_H = 150; // px: a panel's plot
const PANEL_L = 34; // px: room at the left for the scale's labels
const DASH = "4 3";

/**
 * One small panel of a figure's small multiples; every panel of a figure shares its x axis (rounds) and its right edge.
 * spec = {
 *   x       [x0, x1]: the shared axis, padded 3% at each end
 *   right   px kept at the right edge (default 8): the same in every panel of a figure, so the axes line up
 *   y       { lo, hi } a linear scale, or { lo, hi, log: true } a ratio scale; its two ends are labelled with yLabel(v),
 *           and a ratio scale also at its whole decades (10k, 100k) in between
 *   yLabel  (v) -> text
 *   dots    [{ x, v, lo?, hi?, tick?, data? }]: the subject, blue dots and an optional lighter tick at `tick` (a second value
 *           of the same item); lo..hi, a range in the lighter blue, only for an estimate (a sampled or extrapolated value),
 *           never for an observed one; a value off the scale is a triangle at that edge; joined by a thin line when `join`
 *   grey    [{ x, v }]: the context, a grey line with small grey dots
 *   refs    [{ v, dash?, color? }]: horizontal reference lines, named in the figure's key, their values in its hover and
 *           heads (nothing is printed on the plot); one off the scale is a small triangle at that edge
 *   label   the svg's accessible name;  tip(d) the hover's content for a dot;  open(d, e) its click;  empty: the sentence
 *           of a panel with no dot
 * }
 */
export function drawPanel(host, spec, P) {
  const W = Math.max(200, Math.floor(host.getBoundingClientRect().width) || 300);
  const H = spec.height || PANEL_H;
  const t = 10;
  const B = H - 24;
  const l = PANEL_L;
  const R = W - (spec.right ?? 8);
  const { svg, g } = frame(host, W, H, spec.label || "");
  const log = spec.y.log === true;
  const sy = (log ? d3.scaleLog() : d3.scaleLinear()).domain([spec.y.lo, spec.y.hi]).range([B, t]);
  const inside = (v) => v >= spec.y.lo - 1e-12 && v <= spec.y.hi + 1e-12;
  const clamp = (v) => Math.max(spec.y.lo, Math.min(spec.y.hi, v));
  const [x0, x1] = spec.x || [0, 1];
  const pad = Math.max(1, (x1 - x0) * 0.03);
  const sx = d3.scaleLinear([x0 - pad, x1 + pad], [l, R]);

  // the scale labelled at its two ends (and, on a ratio scale, at the whole decades between); the rounds below
  const marks = [spec.y.lo, spec.y.hi];
  if (log) for (let d = 10 ** Math.ceil(Math.log10(spec.y.lo)); d < spec.y.hi; d *= 10) if (sy(spec.y.lo) - sy(d) > 14 && sy(d) - sy(spec.y.hi) > 14) marks.push(d);
  for (const v of marks) {
    line(g.grid, l, sy(v), R, sy(v), v === spec.y.lo ? P.axis : P.grid);
    text(g.labels, l - 6, sy(v) + 4, spec.yLabel(v), { anchor: "end" });
  }
  for (const v of sx.ticks(Math.max(2, Math.min(4, Math.floor((R - l) / 80))))) {
    if (!Number.isInteger(v)) continue;
    line(g.grid, sx(v), B, sx(v), B + 4, P.axis);
    text(g.labels, sx(v), B + 17, String(v), { anchor: "middle" });
  }

  // the reference lines: no label on the plot (the figure's key names them); one off the scale is a small triangle at that edge
  const edgeY = (v) => (v > spec.y.hi ? t + 5 : B - 5);
  for (const r of spec.refs || []) {
    const stroke = r.color || (r.dash ? P.ink3 : P.grey);
    if (!inside(r.v)) edgeMark(g.refs, R - 5, edgeY(r.v), P, stroke, r.v > spec.y.hi ? "up" : "down");
    else g.refs.append(svgEl("line", { x1: l, x2: R, y1: sy(r.v), y2: sy(r.v), stroke, "stroke-width": 1, "stroke-dasharray": r.dash ? DASH : null }));
  }

  // the context: a grey line with small grey dots
  const grey = (spec.grey || []).filter((d) => inside(d.v)).map((d) => [sx(d.x), sy(d.v)]);
  if (grey.length > 1) g.area.append(svgEl("path", { d: d3.line()(grey), fill: "none", stroke: P.grey, "stroke-width": 1.25 }));
  for (const [x, y] of grey) g.area.append(svgEl("circle", { cx: x, cy: y, r: 2, fill: P.grey }));

  // the subject: ranges and lighter ticks, the thin line that joins the dots, the dots (a triangle at the edge when off)
  const dots = (spec.dots || []).map((d) => ({ d, px: sx(d.x), py: sy(clamp(d.v)), off: !inside(d.v) }));
  for (const { d, px } of dots) {
    if (Number.isFinite(d.lo) && Number.isFinite(d.hi) && d.hi > d.lo) g.area.append(svgEl("line", { x1: px, x2: px, y1: sy(clamp(d.lo)), y2: sy(clamp(d.hi)), stroke: P.accentLt, "stroke-width": 1.5, "stroke-linecap": "round" }));
    if (Number.isFinite(d.tick)) g.area.append(svgEl("line", { x1: px - 4, x2: px + 4, y1: sy(clamp(d.tick)), y2: sy(clamp(d.tick)), stroke: P.accentLt, "stroke-width": 2, "stroke-linecap": "round" }));
  }
  if (spec.join && dots.length > 1) g.marks.append(svgEl("path", { d: d3.line()(dots.map((x) => [x.px, x.py])), fill: "none", stroke: P.accent, "stroke-width": 1, "stroke-opacity": 0.5 }));
  for (const x of dots) {
    if (x.off) edgeMark(g.marks, x.px, x.py + (x.d.v > spec.y.hi ? 5 : -5), P, P.accent, x.d.v > spec.y.hi ? "up" : "down");
    else g.marks.append(svgEl("circle", { cx: x.px, cy: x.py, r: 3 + RING, fill: P.surface }), svgEl("circle", { cx: x.px, cy: x.py, r: 3, fill: P.accent }));
  }
  if (!dots.length && spec.empty) text(g.labels, (l + R) / 2, (t + B) / 2, spec.empty, { anchor: "middle" });
  if (spec.tip) hoverDots(svg, g, W, dots, { box: [l - 6, t - 6, R + 6, B + 6], show: (x) => spec.tip(x.d), open: (x, e) => spec.open && spec.open(x.d, e), P });
  return svg;
}
