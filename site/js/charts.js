// charts.js - the chart primitives every page shares (d3 v7 from vendor/d3.min.js, global `d3`).
//
// Everything is theme-token driven: colours are read from CSS custom properties at draw time (`pal`), so a theme switch
// only needs the section to render again (main.js does that on the `aw:theme` event). Text never takes a series colour;
// a coloured key (line, dot, swatch) sits beside it.
//
//   pal()                           { ink, ink2, ink3, grid, axis, hair, surface, accent, accentLt, grey, alarm, watch, band, noise,
//                                     nowBand, srcMiner, srcOriginal, srcScreened }
//                                   colour budget: neutral ink and greys; accent = the subject of a chart, accentLt its secondary
//                                   step, grey its context; alarm and watch are for state only. --grey-lt is furniture (tracks),
//                                   never data, so it is not in the palette.
//   groupColors(P)                  { miner, original, screened }: the three question sources (--src-* tokens: blue, grey, violet;
//                                   each >= 3:1 on the page and told apart under colour blindness), always direct-labelled
//   symbolPath(shape, r)            the d3 path of a circle, square, diamond, triangle or cross of radius r
//   glyph(kind, color, size?)       small inline <svg> key. kinds: line dash step band bar dot square diamond triangle cross,
//                                   add "-o" for hollow (dot-o, diamond-o, bar-o); "ring" = dot-o
//   tip                             the one floating tooltip. tip.show(content, clientX, clientY); tip.hide()
//                                   content = { title, sub?, groups?: [{ name?, rows: [{ label, text, color?, kind? }] }], detail?,
//                                   list?: [{ text, flag? }], evidence? }
//   textWidth(str, cls?)            the width of a string drawn as an svg text of that class
//   new Plot(host, opts)            one SVG plot; the board's rows (stack.js) are its only users. Pixel coordinates are absolute
//     opts = { width, height, margin?: {t,r,b,l}, x: { domain: [a,b] }, y: { domain: [lo,hi], scale?: "linear"|"log" }, label? }
//     plot.x(v) / plot.y(v)         data -> pixel (y is clamped to the plot area); left, right, top, bottom: the plot area;
//                                   unit: one step of x in pixels
//     plot.valid(v) / plot.offDir(v)  null-safe checks (offDir: 1 above the top, -1 below the bottom, 0 inside)
//     plot.axisY({ ticks, format, grid })                          labels left of the plot, crisp one-pixel grid lines
//     plot.line(pts, { color, width = 2, dash? })                  pts = [{ x, y }]; a null or off-scale y leaves a gap
//     plot.band(pts, { lo, hi, color?, opacity? })                 lo/hi accessors (d => number); gaps where null
//     plot.dot / ring / shape(kind, ...)                           marks with a ring in the page colour, so overlaps stay apart
//     plot.rule(v, { color, width, dash, opacity })                a threshold line across the plot; returns its y
//     plot.label(str, candidates, { cls, href, force, strong })    a label at the first candidate place clear of the others
//     plot.offTop(px, { color, text, href })                       a value off the top of the scale: an edge triangle, a label
//     plot.end(item) then plot.drawEnds()                          end labels in the right margin, nudged apart, tied by stubs
//     plot.swarm(items) / plot.columns(cols)                       dots spread inside a round's column; stacked columns
//     plot.text(x, y, str, { anchor?, cls?, dy? }), plot.note(text)  a label at PIXEL coordinates; a sentence in an empty plot
//     plot.layer(name)              the <g> for "grid" | "band" | "area" | "line" | "dots" | "labels" | "cross" | "hit" | "top"
//   MARKER_ORDER, markerStyle(kind) the marker kinds of the board's lane (incident, rule, cleanup, code): name, toggle label,
//                                   shape, hollow, colour (only incidents wear a colour, alarm)
//   bodyWidth(node, min?)           inner pixel width of a mounted node (call after the node is in the document)
//   barRows(items, opts?)           HTML bar list with optional whiskers: items [{ label, sub?, value, lo?, hi?, color?, text?, tip? }]

import { el, svgEl } from "./util.js";

const d3 = window.d3;

/* ---------------------------------------------------------------- tokens */

function tok(name) {
  return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
}

export function pal() {
  return {
    ink: tok("--ink"),
    ink2: tok("--ink-2"),
    ink3: tok("--ink-3"),
    grid: tok("--grid"),
    axis: tok("--axis"),
    hair: tok("--hair"),
    surface: tok("--surface"),
    accent: tok("--accent"),
    accentLt: tok("--accent-lt"),
    grey: tok("--grey"),
    alarm: tok("--alarm"),
    watch: tok("--watch"),
    band: tok("--band"),
    noise: tok("--noise"),
    nowBand: tok("--now-band"),
    srcMiner: tok("--src-miner"),
    srcOriginal: tok("--src-original"),
    srcScreened: tok("--src-screened"),
  };
}

/** The three question sources: blue for miner-submitted, grey for the original pool, violet for screened imports (the --src-*
 *  tokens; violet means nothing else). Each fill has at least 3:1 contrast with the page in both themes. Always direct-labelled. */
export function groupColors(P = pal()) {
  return { miner: P.srcMiner, original: P.srcOriginal, screened: P.srcScreened };
}

const SYMBOLS = {
  circle: d3.symbolCircle,
  square: d3.symbolSquare,
  diamond: d3.symbolDiamond,
  triangle: d3.symbolTriangle,
  cross: d3.symbolTimes,
};
const SYMBOL_SCALE = { circle: 1, square: 0.85, diamond: 1.15, triangle: 1.25, cross: 1.5 };

export function symbolPath(shape, r) {
  const t = SYMBOLS[shape] || d3.symbolCircle;
  return d3.symbol().type(t).size(Math.PI * r * r * (SYMBOL_SCALE[shape] || 1))();
}

/* ---------------------------------------------------------------- glyphs and legends */

export function glyph(kind, color, size = 14) {
  const w = 16;
  const h = size;
  const c = h / 2;
  const s = svgEl("svg", { width: w, height: h, viewBox: `0 0 ${w} ${h}`, "aria-hidden": "true" });
  const P = pal();
  const hollow = kind.endsWith("-o") || kind === "ring";
  if (kind === "ring") kind = "dot-o";
  const base = kind.endsWith("-o") ? kind.slice(0, -2) : kind;
  const stroke = { stroke: color, "stroke-width": 2, fill: "none", "stroke-linecap": "round" };
  switch (base) {
    case "line":
      s.append(svgEl("line", { x1: 1, x2: w - 1, y1: c, y2: c, ...stroke }));
      break;
    case "dash":
      s.append(svgEl("line", { x1: 1, x2: w - 1, y1: c, y2: c, ...stroke, "stroke-dasharray": "3 3" }));
      break;
    case "step":
      s.append(svgEl("path", { d: `M1 ${c + 3} H7 V${c - 3} H${w - 1}`, ...stroke, "stroke-linejoin": "round" }));
      break;
    case "band":
      s.append(svgEl("rect", { x: 1, y: c - 4, width: w - 2, height: 8, fill: color, opacity: 0.35, rx: 1 }));
      break;
    case "bar":
      s.append(
        svgEl("rect", { x: 3, y: c - 4, width: w - 6, height: 9, rx: 2, fill: hollow ? P.surface : color, stroke: hollow ? color : "none", "stroke-width": 1.5 })
      );
      break;
    case "cross":
      s.append(svgEl("path", { d: symbolPath("cross", 4.2), transform: `translate(${w / 2} ${c})`, ...stroke }));
      break;
    default: {
      const shape = base === "dot" ? "circle" : base;
      s.append(
        svgEl("path", {
          d: symbolPath(shape, 4.2),
          transform: `translate(${w / 2} ${c})`,
          fill: hollow ? P.surface : color,
          stroke: hollow ? color : P.surface,
          "stroke-width": hollow ? 2 : 1,
        })
      );
    }
  }
  return s;
}

/* ---------------------------------------------------------------- tooltip */

class Tip {
  constructor() {
    this.node = null;
  }
  ensure() {
    if (!this.node) {
      this.node = el("div", { class: "tip", role: "tooltip", hidden: true });
      document.body.append(this.node);
    }
    return this.node;
  }
  show(c, cx, cy) {
    const n = this.ensure();
    n.replaceChildren();
    n.classList.remove("two");
    n.append(el("h5", c.title || ""));
    if (c.sub) n.append(el("div", { class: "tsub" }, c.sub));
    const gs = el("div", { class: "tgs" });
    for (const g of c.groups || []) {
      if (!g.rows || !g.rows.length) continue;
      const box = el("div", { class: "tg" });
      if (g.name) box.append(el("div", { class: "tg-name" }, g.name));
      for (const r of g.rows) {
        box.append(
          el(
            "div",
            { class: "tr" },
            r.color ? glyph(r.kind || "line", r.color, 10) : el("span"),
            el("span", { class: "tl" }, r.label),
            el("span", { class: "tv" }, r.text)
          )
        );
      }
      gs.append(box);
    }
    n.append(gs);
    if (c.detail) n.append(el("div", { class: "tdetail" }, c.detail));
    if (c.list && c.list.length) {
      const ul = el("div", { class: "tlist" });
      for (const it of c.list) ul.append(el("div", { class: "tli" }, it.text, it.flag ? el("span", { class: "tflag" }, it.flag) : null));
      n.append(ul);
    }
    if (c.evidence) n.append(el("div", { class: "tev" }, "Source: " + c.evidence));
    n.hidden = false;
    n.style.left = "0px";
    n.style.top = "0px";
    let r = n.getBoundingClientRect();
    if (r.height > window.innerHeight - 24) {
      n.classList.add("two");
      r = n.getBoundingClientRect();
    }
    const vw = window.innerWidth;
    const vh = window.innerHeight;
    let x = cx + 16;
    if (x + r.width > vw - 8) x = cx - 16 - r.width;
    if (x < 8) x = Math.max(8, vw - r.width - 8);
    let y = cy - r.height / 2;
    y = Math.max(8, Math.min(y, vh - r.height - 8));
    n.style.left = `${x}px`;
    n.style.top = `${y}px`;
  }
  hide() {
    if (this.node) this.node.hidden = true;
  }
}
export const tip = new Tip();

/* ---------------------------------------------------------------- measuring text */

let measureSvg = null;

/** the width of a string drawn as an svg text of class `cls` (measured in a hidden svg, so the CSS of that class applies) */
export function textWidth(str, cls = "svgtxt") {
  if (!measureSvg || !measureSvg.isConnected) {
    measureSvg = svgEl("svg", { width: 0, height: 0, "aria-hidden": "true", style: { position: "absolute", left: "0", top: "0", visibility: "hidden", pointerEvents: "none" } });
    document.body.append(measureSvg);
  }
  const t = svgEl("text", { class: cls }, String(str));
  measureSvg.append(t);
  const w = t.getComputedTextLength();
  t.remove();
  return w;
}

const overlaps = (a, b) => a.x0 < b.x1 + 3 && a.x1 > b.x0 - 3 && a.y0 < b.y1 + 1 && a.y1 > b.y0 - 1;

/* ---------------------------------------------------------------- Plot */

const LAYERS = ["grid", "band", "area", "line", "dots", "labels", "cross", "hit"];

export class Plot {
  constructor(host, o) {
    this.o = o;
    this.W = o.width;
    this.H = o.height;
    this.m = { t: 6, r: 60, b: 6, l: 46, ...(o.margin || {}) };
    this.iw = this.W - this.m.l - this.m.r;
    this.ih = this.H - this.m.t - this.m.b;
    this.P = pal();
    this.svg = svgEl("svg", {
      width: this.W,
      height: this.H,
      viewBox: `0 0 ${this.W} ${this.H}`,
      role: "img",
      "aria-label": o.label || "",
    });
    this.layers = {};
    for (const n of LAYERS) {
      const g = svgEl("g", { class: `l-${n}` });
      this.layers[n] = g;
      this.svg.append(g);
    }
    this.sx = d3.scaleLinear(o.x.domain, [0, this.iw]);
    this.logy = o.y.scale === "log";
    this.sy = (this.logy ? d3.scaleLog() : d3.scaleLinear()).domain(o.y.domain).range([this.ih, 0]);
    host.append(this.svg);
    this.unit = Math.abs(this.x(1) - this.x(0)); // one round on the x axis, in pixels
    this.layers.top = this.svg.appendChild(svgEl("g", { class: "l-top" })); // above the hit area: links and glyphs
    this.boxes = []; // the labels placed so far, so the next one finds a free place
    this.ends = []; // labels for the right margin, placed together by drawEnds()
    this.points = []; // dots that answer hover and click: { px, py, r, info, open }
  }

  layer(n) {
    return this.layers[n];
  }
  x(v) {
    return this.m.l + this.sx(v);
  }
  y(v) {
    const [lo, hi] = this.o.y.domain;
    return this.m.t + this.sy(Math.min(hi, Math.max(lo, v)));
  }
  get left() {
    return this.m.l;
  }
  get right() {
    return this.m.l + this.iw;
  }
  get top() {
    return this.m.t;
  }
  get bottom() {
    return this.m.t + this.ih;
  }
  valid(v) {
    return v !== null && v !== undefined && Number.isFinite(v) && (!this.logy || v > 0);
  }
  offDir(v) {
    const [lo, hi] = this.o.y.domain;
    if (v > hi * (1 + 1e-9) + 1e-12) return 1;
    if (v < lo - 1e-12 && !(this.logy && v <= 0)) return -1;
    return 0;
  }
  inRange(v) {
    return this.valid(v) && this.offDir(v) === 0;
  }

  /* ---- series marks */
  line(pts, { color, width = 2, dash } = {}) {
    color = color || this.P.accent;
    const gen = d3
      .line()
      .x((d) => this.x(d.x))
      .y((d) => this.y(d.y))
      .defined((d) => this.inRange(d.y))
      .curve(d3.curveLinear);
    this.layers.line.append(
      svgEl("path", {
        d: gen(pts) || "",
        fill: "none",
        stroke: color,
        "stroke-width": width,
        "stroke-linejoin": "round",
        "stroke-linecap": "round",
        "stroke-dasharray": dash || null,
      })
    );
  }
  band(pts, { lo = (d) => d.lo, hi = (d) => d.hi, color, opacity = 0.16 } = {}) {
    color = color || this.P.accent;
    const gen = d3
      .area()
      .x((d) => this.x(d.x))
      .y0((d) => this.y(lo(d)))
      .y1((d) => this.y(hi(d)))
      .defined((d) => this.valid(lo(d)) && this.valid(hi(d)));
    this.layers.area.append(svgEl("path", { d: gen(pts) || "", fill: color, opacity }));
  }

  /* ---- labels */
  text(x, y, str, { anchor = "start", cls = "svgtxt", dy = 0 } = {}) {
    return this.layers.labels.appendChild(svgEl("text", { class: cls, x, y: y + dy, "text-anchor": anchor }, str));
  }

  /** Plot.axisY with each grid hairline on the pixel grid, so it draws one crisp pixel instead of two blurred ones */
  axisY({ ticks, format = String, grid = true } = {}) {
    for (const t of ticks || []) {
      const y = Math.round(this.y(t)) + 0.5;
      if (grid) this.layers.grid.append(svgEl("line", { x1: this.left, x2: this.right, y1: y, y2: y, stroke: this.P.grid, "stroke-width": 1 }));
      this.layers.labels.append(svgEl("text", { class: "svgtxt", x: this.left - 8, y: y + 3.5, "text-anchor": "end" }, format(t)));
    }
  }

  /** a filled dot with a ring in the page colour, so overlapping dots stay apart */
  dot(px, py, { r = 4, fill = this.P.accent, opacity = null, layer = "dots" } = {}) {
    return this.layers[layer].appendChild(svgEl("circle", { cx: px, cy: py, r, fill, stroke: this.P.surface, "stroke-width": 2, "paint-order": "stroke", opacity }));
  }

  /** a hollow ring in `color` around a page-coloured (or `fill`) centre */
  ring(px, py, r, color, { fill = null, width = 1.8, layer = "dots" } = {}) {
    return this.layers[layer].appendChild(svgEl("circle", { cx: px, cy: py, r, fill: fill || this.P.surface, stroke: color, "stroke-width": width }));
  }

  /** a filled symbol (charts.js shapes) with a ring in the page colour */
  shape(kind, px, py, r, fill, { layer = "dots", rotate = 0 } = {}) {
    return this.layers[layer].appendChild(
      svgEl("path", { d: symbolPath(kind, r), transform: `translate(${px} ${py})${rotate ? ` rotate(${rotate})` : ""}`, fill, stroke: this.P.surface, "stroke-width": 2, "paint-order": "stroke" })
    );
  }

  /** a horizontal line across the plot area at a value (thresholds, zero); returns its y, or null when off the scale */
  rule(v, { color = this.P.axis, width = 1, dash = null, opacity = null } = {}) {
    if (!this.valid(v) || this.offDir(v) !== 0) return null;
    const y = width === 1 ? Math.round(this.y(v)) + 0.5 : this.y(v);
    this.layers.band.append(svgEl("line", { x1: this.left, x2: this.right, y1: y, y2: y, stroke: color, "stroke-width": width, "stroke-dasharray": dash, opacity }));
    return y;
  }

  /** a short sentence in the middle of an empty plot */
  note(text) {
    this.text(this.left + this.iw / 2, this.top + this.ih / 2 + 4, text, { anchor: "middle", cls: "svgtxt" });
  }

  /** Place a label at the first candidate { x, y, anchor } that stays inside the svg and clear of the labels already placed;
   *  with href the label is a link (in the layer above the hit area). Returns the text element, or null when none fits. */
  label(str, cands, { cls = "svgtxt plot-lab", href = null, force = false, strong = null } = {}) {
    const w = textWidth(str, cls) + (strong ? textWidth(strong, `${cls} plot-num`) + 3 : 0);
    let pick = null;
    for (const c of cands) {
      const x0 = c.anchor === "end" ? c.x - w : c.anchor === "middle" ? c.x - w / 2 : c.x;
      const box = { x0, x1: x0 + w, y0: c.y - 10, y1: c.y + 3 };
      if (box.x0 < 1 || box.x1 > this.W - 1) continue;
      if (this.boxes.some((b) => overlaps(b, box))) continue;
      pick = { c, box };
      break;
    }
    if (!pick) {
      if (!force || !cands.length) return null;
      const c = cands[0];
      const x0 = c.anchor === "end" ? c.x - w : c.anchor === "middle" ? c.x - w / 2 : c.x;
      pick = { c, box: { x0, x1: x0 + w, y0: c.y - 10, y1: c.y + 3 } };
    }
    this.boxes.push(pick.box);
    const t = svgEl("text", { class: cls, x: pick.c.x, y: pick.c.y, "text-anchor": pick.c.anchor || "start", stroke: this.P.surface, "stroke-width": 3, "stroke-linejoin": "round", "paint-order": "stroke" }, str);
    if (strong) t.append(svgEl("tspan", { class: "plot-num", dx: 3 }, strong));
    if (href) {
      const a = svgEl("a", { href, class: "plot-link" }, t);
      this.layers.top.append(a);
    } else this.layers.labels.append(t);
    return t;
  }

  /** a value that is off the top of the scale: a small triangle at the top edge and, when given, its label beside it */
  offTop(px, { color = this.P.ink2, text = null, href = null } = {}) {
    this.shape("triangle", px, this.top + 1, 4.6, color);
    if (text) this.label(text, [{ x: px + 9, y: this.top + 5, anchor: "start" }, { x: px - 9, y: this.top + 5, anchor: "end" }, { x: px + 9, y: this.top + 18, anchor: "start" }], { href, force: true });
    this.boxes.push({ x0: px - 6, x1: px + 6, y0: this.top - 5, y1: this.top + 6 });
  }

  /** an end label in the right margin: { v, at?, name, value?, style?: { color, width, dash } }. Drawn by drawEnds(). */
  end(item) {
    this.ends.push(item);
  }

  /** The end labels, nudged apart so they never overlap. A series label is tied to its line by a short stub in the line's
   *  own style, from the series' last point to the label (a slanted leader when the label had to move). */
  drawEnds() {
    const items = this.ends.filter((i) => this.valid(i.v) && this.offDir(i.v) === 0).map((i) => ({ ...i, py: this.y(i.v) }));
    if (!items.length) return;
    items.sort((a, b) => a.py - b.py);
    const GAP = 15;
    const lo = this.top + 4;
    const hi = Math.max(lo, this.bottom - 2);
    const ty = items.map((i) => i.py);
    for (let pass = 0; pass < 60; pass++) {
      let moved = false;
      for (let i = 1; i < ty.length; i++) {
        const d = ty[i] - ty[i - 1];
        if (d < GAP - 0.01) {
          const m = (GAP - d) / 2;
          ty[i - 1] -= m;
          ty[i] += m;
          moved = true;
        }
      }
      const over = ty[ty.length - 1] - hi;
      if (over > 0) for (let i = 0; i < ty.length; i++) ty[i] -= over;
      const under = lo - ty[0];
      if (under > 0) for (let i = 0; i < ty.length; i++) ty[i] += under;
      if (!moved && over <= 0 && under <= 0) break;
    }
    const x0 = this.right + 10;
    items.forEach((it, i) => {
      const y = ty[i];
      if (it.style) {
        const xs = it.at !== undefined && it.at !== null ? this.x(it.at) + 6 : this.right;
        this.layers.labels.append(
          svgEl("path", { d: `M${xs},${it.py}L${this.right + 1},${it.py}L${x0 - 3},${y}`, fill: "none", stroke: it.style.color, "stroke-width": Math.min(1.5, it.style.width || 1.5), "stroke-dasharray": it.style.dash || null, "stroke-linecap": "round", "stroke-linejoin": "round" })
        );
      }
      const t = svgEl("text", { class: "svgtxt plot-end", x: x0, y: y + 4 }, it.name);
      if (it.value !== undefined && it.value !== null) t.append(svgEl("tspan", { class: "plot-num", dx: 4 }, it.value));
      this.layers.labels.append(t);
    });
  }

  /** Spread the dots of one round sideways where they would hide each other (a small beeswarm inside the round's column);
   *  items [{ x: round, v, r }] get px and py. A dot that has room stays on its round. */
  swarm(items) {
    const byX = new Map();
    for (const it of items) {
      if (!this.valid(it.v)) continue;
      it.py = this.y(it.v);
      if (!byX.has(it.x)) byX.set(it.x, []);
      byX.get(it.x).push(it);
    }
    const reach = this.unit * 0.42;
    for (const [x, list] of byX) {
      const cx = this.x(x);
      list.sort((a, b) => a.py - b.py);
      const placed = [];
      for (const it of list) {
        const step = Math.max(2, it.r * 1.25);
        let best = 0;
        let bestHit = Infinity;
        for (let k = 0; k < 13; k++) {
          const dx = k === 0 ? 0 : (k % 2 ? 1 : -1) * Math.ceil(k / 2) * step;
          if (Math.abs(dx) > reach) continue;
          const hit = placed.reduce((s, q) => s + Math.max(0, it.r + q.r + 0.5 - Math.hypot(dx - q.dx, it.py - q.py)), 0);
          if (hit < bestHit - 1e-6) {
            best = dx;
            bestHit = hit;
          }
          if (hit === 0) break;
        }
        it.dx = best;
        it.px = cx + best;
        placed.push(it);
      }
    }
    return items.filter((it) => it.px !== undefined);
  }

  /** columns of one round: [{ x, parts: [{ v, color, hollow? }] }] stacked from zero, a 1 px page gap between parts,
   *  rounded at the data end; returns each column's top y */
  columns(cols, { frac = 0.56, max = 14 } = {}) {
    const P = this.P;
    const bw = Math.max(3, Math.min(max, this.unit * frac));
    const tops = new Map();
    for (const c of cols) {
      let base = 0;
      const cx = this.x(c.x);
      const parts = c.parts.filter((p) => this.valid(p.v) && p.v > 0);
      parts.forEach((part, i) => {
        const yb = this.y(base) - (i ? 1 : 0);
        const yt = this.y(base + part.v);
        base += part.v;
        if (yb - yt < 0.5) return;
        const last = i === parts.length - 1;
        const r = last ? Math.min(2, bw / 3, yb - yt) : 0;
        const x0 = cx - bw / 2;
        const x1 = cx + bw / 2;
        const d = r ? `M${x0},${yb}V${yt + r}Q${x0},${yt} ${x0 + r},${yt}H${x1 - r}Q${x1},${yt} ${x1},${yt + r}V${yb}Z` : `M${x0},${yb}V${yt}H${x1}V${yb}Z`;
        if (part.hollow) this.layers.area.append(svgEl("path", { d, fill: P.surface, stroke: part.color, "stroke-width": 1.3 }));
        else this.layers.area.append(svgEl("path", { d, fill: part.color }));
      });
      tops.set(c.x, this.y(base));
    }
    return { tops, bw };
  }
}

/* ---------------------------------------------------------------- marker kinds (the board's lane) */

/* Shape carries the kind; only incidents wear a colour (alarm). Everything else is a quiet grey glyph. */
const MARKER_KIND = {
  incident: { name: "Incident", chip: "Incidents", shape: "triangle", hollow: false },
  rule: { name: "Rule change", chip: "Rule changes", shape: "square", hollow: false },
  cleanup: { name: "Cleanup", chip: "Cleanups", shape: "circle", hollow: true },
  code: { name: "Code change", chip: "Code changes", shape: "diamond", hollow: false },
};
export const MARKER_ORDER = ["incident", "rule", "cleanup", "code"];

export function markerStyle(kind) {
  const P = pal();
  const base = MARKER_KIND[kind] || MARKER_KIND.rule;
  return { ...base, color: kind === "incident" ? P.alarm : P.grey };
}

/* ---------------------------------------------------------------- bar list */

export function bodyWidth(node, min = 260) {
  const cs = getComputedStyle(node);
  const w = node.getBoundingClientRect().width - parseFloat(cs.paddingLeft || 0) - parseFloat(cs.paddingRight || 0);
  return Math.max(min, Math.floor(w));
}

/** HTML bar list. Bars are fractions of `max`; whiskers (lo..hi) are drawn when present. */
export function barRows(items, { max, format = (v) => String(v), cls = "" } = {}) {
  const top = max ?? Math.max(1e-9, ...items.map((i) => Math.max(i.hi ?? 0, i.value ?? 0)));
  const box = el("div", { class: `barrows ${cls}`.trim(), role: "list" });
  for (const it of items) {
    const pct = (v) => `${Math.min(100, Math.max(0, (v / top) * 100))}%`;
    const track = el("div", { class: "br-track" });
    if (it.value !== null && it.value !== undefined) {
      track.append(el("i", { class: "br-bar", style: { width: pct(it.value), background: it.color || "var(--grey)" } }));
    }
    if (it.lo !== null && it.lo !== undefined && it.hi !== null && it.hi !== undefined) {
      track.append(el("i", { class: "br-whisk", style: { left: pct(it.lo), width: `calc(${pct(it.hi)} - ${pct(it.lo)})` } }));
    }
    const row = el(
      "div",
      { class: "br-row", role: "listitem", title: it.tip || null },
      el("div", { class: "br-label" }, it.label, it.sub ? el("span", { class: "br-sub" }, it.sub) : null),
      track,
      el("div", { class: "br-val" }, it.text ?? format(it.value))
    );
    box.append(row);
  }
  return box;
}
