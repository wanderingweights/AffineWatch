// stack.js - the board's shared-axis stack ("Over time" on the Monitor): every row on one round axis, the marker lane, a
// crosshair with one readout per row, arrow keys, a click to pin a round, marker hover and pin, rows behind "more rows".
// Each row's chart is a charts.js Plot (dots, rings, rules, placed labels, end labels, off-scale marks, columns).
//
// new Stack(host, o)
//   o = { domain: [first, last]          the window; its last round is the latest (a faint column in every row)
//         markers                        the markers inside the window
//         phone                          below 760 px: heads above their charts, no end labels, a narrow right margin
//         groups: [{ id, title, link? }] in order: title is the 12 px upper-case heading, link = { text, href }
//         head(round) -> { title, sub }  the heading of the readout
//         pinText(round | null) -> nodes the line above the rows (a hint while nothing is pinned)
//         onPin(round | null)            a click on a row or Enter pins (or unpins) a round; pinned: the round pinned now
//         kindsHost                      where the marker kind toggles go
//         incidents(markers) -> nodes | null   the line that names the incidents in view
//         more                           true: the rows marked `more` are shown
//         endLabels                      false: no row draws a label past its last point (keys sit in the row heads), so the
//                                        plots run to the right edge at every width }
//   stack.add(spec)                      one row (see below); a null spec is skipped
//   stack.build()                        measures the margins, draws the lane, every row and the axis, wires the interaction
//   stack.setPinned(round | null)        the pinned round: its column in every row and the line above the rows
//   stack.setMore(on)                    show or hide the rows marked `more`
//   stack.showRound(round, cx, cy)       the crosshair and every row's readout at a round (keys, ?hover=)
//   stack.destroy()                      before the board is drawn again: removes the listeners on document and window
//
// A row spec: { id, group, name, reading, context, tone, stateLabel, how, legend, phoneKeys, more, height, margin: { t, b },
//               y: { domain, scale? }, ticks, format, draw(plot), readout(round) -> [{ label, text, color?, kind? }] }
//   legend: [{ label, color, kind }] (charts.js glyph kinds), shown when the row has two or more kinds of mark; phoneKeys are
//   added to it on a phone, where the end labels that name those series are dropped. draw(plot) gets a charts.js Plot on the shared x
//   scale, after its grid. Compact rows (height under 90) put the name and the reading on one line.
//
// Marker lines: one hairline per marker round in every svg (class "mk", data-round). Only incident lines show by default; a
// marker's line shows while its glyph is hovered, focused or pinned, or while its kind toggle is hovered.
//
// A marker's hover (the tooltip) and its pinned detail (a click, the popover) list each pull request of a code marker as the
// judges' plain label (else its title), then its full title in a quiet colour; in the popover the pair links to the pull request.
// The marker's own `detail` sentence is left out where that list is shown, as it says the same in fewer words. Where the marker's
// numbers come from (`evidence`, raw field names) is only in the popover, behind "Where this comes from".

import { Plot, textWidth, pal, tip, glyph, markerStyle, MARKER_ORDER, symbolPath } from "./charts.js";
import { el, svgEl, fmtRel } from "./util.js";
import { stateMark } from "./ui.js";

export const PHONE_QUERY = "(max-width: 759px)";
export const isPhone = () => window.matchMedia(PHONE_QUERY).matches;

const END_W = 142; // the right margin that holds the end labels
const COMPACT_H = 90;

const kids = (c) => (c === null || c === undefined || c === false ? [] : Array.isArray(c) ? c : [c]);

/* ---------------------------------------------------------------- the stack */

const kindsOn = new Set(MARKER_ORDER); // which marker kinds show; survives every redraw (theme, resize, new data)

const safeUrl = (u) => (/^https?:\/\//i.test(String(u || "")) ? u : null);

/** a pull request as the board names it: the judges' plain label (else its title) and, when that is not the title itself, the full title */
function prNames(p) {
  const title = String(p.title || "").trim();
  const label = String(p.label || "").trim() || title;
  return { label, title: label === title ? "" : title };
}

const GUARD_WORDS = "Touches the pool quality guard";

/** one pull request of the hover: its label and number, under them the full title and the guard note in the tooltip's quiet colour */
function prTipItem(p) {
  const n = prNames(p);
  const quiet = [n.title ? el("span", { class: "bd-tip-title" }, n.title) : null, p.guard ? el("span", { class: "bd-tip-guard" }, GUARD_WORDS) : null].filter(Boolean);
  return { text: el("span", { class: "bd-tip-label" }, n.label, " ", el("span", { class: "bd-prnum" }, `#${p.number}`)), flag: quiet.length ? quiet : null };
}

/** one pull request of the pinned detail: the label (the link to the pull request), its number, the full title under them, then the
 *  guard note and when it was merged */
function prRow(p) {
  const n = prNames(p);
  const url = safeUrl(p.url);
  const parts = [el("span", { class: "bd-pr-label" }, n.label), el("span", { class: "bd-pr-num" }, `#${p.number}`), n.title ? el("span", { class: "bd-pr-title" }, n.title) : null];
  const body = url ? el("a", { class: "bd-pr", href: url, target: "_blank", rel: "noopener noreferrer" }, ...parts) : el("span", { class: "bd-pr" }, ...parts);
  const meta = [p.guard ? el("span", { class: "bd-guard" }, GUARD_WORDS) : null, p.merged_at ? el("span", { class: "bd-pr-when" }, `merged ${fmtRel(p.merged_at)}`) : null].filter(Boolean);
  return el("li", {}, body, meta.length ? el("span", { class: "bd-pr-meta" }, ...meta) : null);
}

export class Stack {
  constructor(host, o) {
    this.o = { markers: [], groups: [], ...o };
    this.P = pal();
    this.phone = Boolean(o.phone);
    const [a, b] = o.domain;
    this.first = a;
    this.last = b;
    this.domain = [a - 0.5, b + 0.5];
    this.specs = [];
    this.rows = []; // { spec, plot, el }; each plot carries its crosshair, pin column and hover ring
    this.plots = []; // every svg on the axis: lane, rows, bottom axis
    this.mkLines = new Map(); // round -> [line] in every svg
    this.byRound = new Map();
    for (const kind of MARKER_ORDER) {
      for (const m of this.o.markers) {
        if (m.kind !== kind) continue;
        if (!this.byRound.has(m.round)) this.byRound.set(m.round, []);
        this.byRound.get(m.round).push(m);
      }
    }
    this.pinned = o.pinned ?? null;
    this.hoverRound = null;
    this.litRound = null;
    this.litKind = null;
    this.popRound = null;
    this.root = el("div", { class: `bd-stack${this.phone ? " phone" : ""}`, tabindex: "0", role: "group", "aria-label": "Every row on one round axis. Left and right arrow keys move through the rounds, Enter pins a round, Escape leaves." });
    host.append(this.root);
  }

  add(spec) {
    if (spec) this.specs.push(spec);
  }

  /* ---- layout */

  /** the width of a row's chart cell, measured from a probe row with the real CSS */
  cellWidth() {
    const probe = el("div", { class: "bd-row" }, el("div", { class: "bd-hd" }), el("div", { class: "bd-cell" }));
    this.root.append(probe);
    const w = Math.floor(probe.lastChild.getBoundingClientRect().width);
    probe.remove();
    return Math.max(this.phone ? 240 : 360, w || (this.phone ? 320 : 992)); // 992: the cell at the full 1,240 px column
  }

  /** the left margin: room for the widest tick label of any row, so every row shares one x scale */
  leftMargin() {
    let w = 0;
    for (const s of this.specs) for (const t of s.ticks || []) w = Math.max(w, textWidth((s.format || String)(t)));
    return Math.ceil(Math.max(this.phone ? 22 : 34, w) + 10);
  }

  plotOpts(height, spec) {
    return {
      width: this.W,
      height,
      margin: { l: this.ml, r: this.mr, t: spec?.margin?.t ?? 10, b: spec?.margin?.b ?? 10 },
      x: { domain: this.domain },
      y: spec?.y || { domain: [0, 1] },
      label: spec?.name || "",
    };
  }

  build() {
    this.W = this.cellWidth();
    this.ml = this.leftMargin();
    this.mr = this.phone || this.o.endLabels === false ? 12 : END_W;
    if (this.W - this.ml - this.mr < 120) this.mr = Math.max(12, this.W - this.ml - 120);

    this.pinEl = el("div", { class: "bd-pin", "aria-live": "polite" });
    this.root.append(this.pinEl);
    this.buildLane();

    const bodies = new Map();
    for (const g of this.o.groups) {
      const specs = this.specs.filter((s) => s.group === g.id);
      if (!specs.length) continue;
      const head = el("header", { class: "bd-ghead" }, el("h3", { class: "ui-kicker" }, g.title), g.link ? el("a", { class: "ui-go", href: g.link.href }, g.link.text) : null);
      const sec = el("section", { class: "bd-group", "data-group": g.id, "aria-label": g.title }, head);
      this.root.append(sec);
      bodies.set(g.id, sec);
    }
    for (const g of this.o.groups) {
      const sec = bodies.get(g.id);
      if (!sec) continue;
      for (const spec of this.specs.filter((s) => s.group === g.id)) this.buildRow(spec, sec);
    }
    this.buildAxis();
    this.pop = el("div", { class: "bd-pop", role: "dialog", "aria-label": "Marker detail", hidden: true });
    this.root.append(this.pop);

    this.buildKinds(this.o.kindsHost);
    this.layoutLane();
    this.styleLines();
    this.setMore(Boolean(this.o.more));
    this.setPinned(this.pinned);

    this.root.addEventListener("keydown", (e) => this.key(e));
    this.root.addEventListener("focusout", (e) => {
      if (!this.root.contains(e.relatedTarget)) this.leave();
    });
    document.addEventListener("keydown", (this.escHandler = (e) => e.key === "Escape" && this.pop && !this.pop.hidden && this.closePop(true)));
    document.addEventListener("pointerdown", (this.outHandler = (e) => this.pop && !this.pop.hidden && !this.pop.contains(e.target) && !e.target.closest?.(".bd-mkg") && this.closePop()));
    window.addEventListener("scroll", (this.scrollHandler = () => this.hoverRound !== null && this.leave()), { passive: true });
  }

  destroy() {
    document.removeEventListener("keydown", this.escHandler);
    document.removeEventListener("pointerdown", this.outHandler);
    window.removeEventListener("scroll", this.scrollHandler);
    tip.hide();
  }

  /** the furniture every svg on the axis shares: the latest round's column, the pinned round's column, the marker lines and
   *  the crosshair. y0 / y1: where the marker lines run. */
  furnish(p, { y0 = 0, y1 = p.H, marks = true } = {}) {
    const P = this.P;
    const u = p.unit;
    p.layer("grid").prepend(svgEl("rect", { class: "nowband", x: p.x(this.last) - u / 2, y: 0, width: u, height: p.H, fill: P.nowBand }));
    p.pinBand = p.layer("grid").appendChild(svgEl("rect", { class: "bd-pinband", x: 0, y: 0, width: u, height: p.H, fill: P.band, visibility: "hidden" }));
    p.mk = new Map();
    for (const round of marks ? this.byRound.keys() : []) {
      const ln = p.layer("band").appendChild(svgEl("line", { class: "mk", "data-round": round, x1: p.x(round), x2: p.x(round), y1: y0, y2: y1, stroke: P.alarm, "stroke-width": 1, visibility: "hidden" }));
      p.mk.set(round, ln);
      if (!this.mkLines.has(round)) this.mkLines.set(round, []);
      this.mkLines.get(round).push(ln);
    }
    p.cross = p.layer("cross").appendChild(svgEl("line", { x1: 0, x2: 0, y1: 0, y2: p.H, stroke: P.ink2, "stroke-width": 1, opacity: 0.55, visibility: "hidden", "pointer-events": "none" }));
    p.pinLine = p.layer("cross").appendChild(svgEl("line", { x1: 0, x2: 0, y1: 0, y2: p.H, stroke: P.accent, "stroke-width": 1, opacity: 0.6, visibility: "hidden", "pointer-events": "none" }));
    this.plots.push(p);
  }

  /** a transparent area over the plot that drives the crosshair, the dot hover and the click */
  wire(p) {
    const hit = svgEl("rect", { class: "bd-hit", x: p.left - Math.min(8, p.unit / 2), y: 0, width: p.iw + Math.min(16, p.unit), height: p.H, fill: "transparent" });
    hit.addEventListener("pointermove", (e) => this.pointer(e, p, hit));
    hit.addEventListener("pointerleave", () => this.leave());
    hit.addEventListener("click", (e) => this.click(e, p));
    p.layer("hit").append(hit);
  }

  /* ---- the head of a row */

  headOf(spec) {
    const hd = el("div", { class: "bd-hd" });
    const has = spec.reading !== null && spec.reading !== undefined && spec.reading !== "";
    const state = spec.tone === "watch" || spec.tone === "alarm" ? stateMark(spec.tone, spec.stateLabel) : null;
    hd.append(el("div", { class: "bd-nr" }, el("h4", { class: "bd-name" }, spec.name), has || state ? el("div", { class: "bd-read" }, has ? el("span", { class: "bd-val" }, spec.reading) : null, state) : null));
    if (spec.context) hd.append(el("p", { class: "bd-ctx" }, ...kids(spec.context)));
    const items = [...(spec.legend || []), ...(this.phone ? spec.phoneKeys || [] : [])];
    if (items.length >= 2) hd.append(el("div", { class: "ui-legend bd-legend" }, ...items.map((it) => el("span", { class: "ui-key" }, glyph(it.kind || "line", it.color), it.label))));
    if (spec.how) hd.append(el("details", { class: "ui-how" }, el("summary", {}, "How it is measured"), el("div", { class: "ui-how-t" }, el("p", {}, spec.how))));
    return hd;
  }

  buildRow(spec, host) {
    const height = spec.height || 76;
    const compact = height < COMPACT_H;
    const cell = el("div", { class: "bd-cell" });
    const rowEl = el("div", { class: `bd-row${compact ? " compact" : ""}${spec.more ? " more" : ""}`, "data-row": spec.id }, this.headOf(spec), cell);
    host.append(rowEl);
    const p = new Plot(cell, this.plotOpts(height, spec));
    p.axisY({ ticks: spec.ticks || [], format: spec.format || String });
    this.furnish(p);
    try {
      spec.draw?.(p, this);
    } catch (err) {
      console.error(`board row ${spec.id} failed to draw`, err);
      p.note("This row failed to draw.");
    }
    if (!this.phone) p.drawEnds();
    p.hot = p.layer("cross").appendChild(svgEl("circle", { r: 7, fill: "none", stroke: this.P.ink, "stroke-width": 1.5, visibility: "hidden", "pointer-events": "none" }));
    this.wire(p);
    this.rows.push({ spec, plot: p, el: rowEl });
  }

  /* ---- the marker lane: glyphs above the round numbers */

  buildLane() {
    const P = this.P;
    const cell = el("div", { class: "bd-cell" });
    const row = el("div", { class: "bd-row bd-lane" }, el("div", { class: "bd-hd" }), cell);
    this.root.append(row);
    const inc = this.o.incidents ? this.o.incidents(this.o.markers.filter((m) => m.kind === "incident")) : null;
    this.root.style.setProperty("--bd-ml", `${this.ml}px`); // the plot's left edge, for text that lines up with it
    this.incEl = inc ? cell.appendChild(el("p", { class: "bd-inc" }, ...kids(inc))) : null;
    const stackMax = Math.max(1, ...[...this.byRound.values()].map((v) => v.length));
    this.G0 = 10;
    this.GS = 12;
    const glyphEnd = this.G0 + (stackMax - 1) * this.GS + 6;
    const tickY = glyphEnd + 21;
    const H = tickY + 6;
    const p = new Plot(cell, { ...this.plotOpts(H, null), margin: { l: this.ml, r: this.mr, t: 0, b: 0 }, label: "Round numbers and markers" });
    p.svg.setAttribute("role", "group");
    // a marker's line runs from under its own glyphs to just above the round numbers (layoutLane sets where it starts)
    this.furnish(p, { y0: glyphEnd, y1: tickY - 14 });
    this.axisTicks(p, tickY);
    this.laneP = p;
    this.glyphs = [];
    for (const [round, ms] of this.byRound) {
      for (const m of ms) {
        const s = markerStyle(m.kind);
        const g = svgEl("g", { class: "bd-mkg", tabindex: "0", role: "button", "data-kind": m.kind, "aria-label": `${s.name}, round ${m.round}: ${m.label}` });
        g.append(svgEl("rect", { x: -10, y: -6, width: 20, height: 12, fill: "transparent" }));
        const r = { triangle: 4.1, square: 3.4, circle: 3.3, diamond: 3.6 }[s.shape] || 3.4;
        g.append(svgEl("path", { class: "bd-mkd", d: symbolPath(s.shape, r), fill: s.hollow ? P.surface : s.color, stroke: s.hollow ? s.color : P.surface, "stroke-width": s.hollow ? 1.4 : 1, "paint-order": s.hollow ? null : "stroke", opacity: m.kind === "incident" ? 1 : 0.85 }));
        g.addEventListener("pointerenter", (e) => this.hoverGlyph(m, g, e));
        g.addEventListener("pointermove", (e) => this.hoverGlyph(m, g, e));
        g.addEventListener("pointerleave", () => this.unhoverGlyph());
        g.addEventListener("focus", () => this.hoverGlyph(m, g, null));
        g.addEventListener("blur", () => this.unhoverGlyph());
        g.addEventListener("click", (e) => {
          e.stopPropagation();
          this.openPop(m, g);
        });
        g.addEventListener("keydown", (e) => {
          if (e.key === "Enter" || e.key === " ") {
            e.preventDefault();
            e.stopPropagation();
            this.openPop(m, g);
          } else if (e.key !== "Tab" && e.key !== "Escape") e.stopPropagation();
        });
        p.layer("top").append(g);
        this.glyphs.push({ m, g });
      }
    }
    this.wire(p);
  }

  /** round numbers at multiples of 5 (10 when they would crowd), the latest round in bold; data-round on each */
  axisTicks(p, y) {
    const step = p.unit * 5 >= 34 ? 5 : p.unit * 10 >= 34 ? 10 : 20;
    const lastW = textWidth(String(this.last), "svgtxt bd-tick now");
    const ticks = [];
    for (let t = Math.ceil(this.first / step) * step; t <= this.last; t += step) {
      if (t === this.last) continue;
      const gap = Math.abs(p.x(this.last) - p.x(t));
      if (gap < lastW / 2 + textWidth(String(t)) / 2 + 8) continue;
      ticks.push(t);
    }
    if (!ticks.length && this.first !== this.last && Math.abs(p.x(this.last) - p.x(this.first)) > lastW + 12) ticks.push(this.first);
    p.ticks = [];
    for (const t of [...ticks, this.last]) {
      const now = t === this.last;
      p.ticks.push(
        p.layer("labels").appendChild(
          svgEl("text", { class: `svgtxt bd-tick${now ? " now" : ""}`, "data-round": t, x: p.x(t), y, "text-anchor": "middle", stroke: this.P.surface, "stroke-width": 3, "stroke-linejoin": "round", "paint-order": "stroke" }, String(t))
        )
      );
    }
    // the round under the crosshair, written over the axis while it moves
    p.cursor = p.layer("cross").appendChild(svgEl("g", { visibility: "hidden", "pointer-events": "none" }));
    p.cursorBox = p.cursor.appendChild(svgEl("rect", { x: -14, y: y - 12, width: 28, height: 16, rx: 3, fill: this.P.ink }));
    p.cursorText = p.cursor.appendChild(svgEl("text", { class: "svgtxt bd-cursor", x: 0, y, "text-anchor": "middle" }, ""));
  }

  /** the round numbers again under the last row */
  buildAxis() {
    const cell = el("div", { class: "bd-cell" });
    const row = el("div", { class: "bd-row bd-axis", "aria-hidden": "true" }, el("div", { class: "bd-hd" }), cell);
    this.root.append(row);
    const H = 26;
    const p = new Plot(cell, { ...this.plotOpts(H, null), margin: { l: this.ml, r: this.mr, t: 0, b: 0 }, label: "Round numbers" });
    this.furnish(p, { marks: false });
    this.axisTicks(p, 17);
    this.axisP = p;
    this.wire(p);
  }

  /* ---- marker kinds: the toggles, the lines, the glyphs */

  buildKinds(host) {
    if (!host) return;
    host.replaceChildren();
    for (const kind of MARKER_ORDER) {
      const n = this.o.markers.filter((m) => m.kind === kind).length;
      if (!n) continue;
      const s = markerStyle(kind);
      const gl = svgEl("svg", { width: 12, height: 12, viewBox: "-6 -6 12 12", "aria-hidden": "true" });
      gl.append(svgEl("path", { d: symbolPath(s.shape, { triangle: 4.1, square: 3.4, circle: 3.3, diamond: 3.6 }[s.shape] || 3.4), fill: s.hollow ? "none" : s.color, stroke: s.hollow ? s.color : "none", "stroke-width": s.hollow ? 1.4 : 0, opacity: kind === "incident" ? 1 : 0.85 }));
      const b = el("button", { type: "button", class: "bd-kind", "aria-pressed": String(kindsOn.has(kind)), title: `Show or hide the ${s.chip.toLowerCase()} in the marker lane` }, gl, el("span", {}, s.chip), el("span", { class: "n" }, String(n)));
      b.addEventListener("click", () => {
        if (kindsOn.has(kind)) kindsOn.delete(kind);
        else kindsOn.add(kind);
        b.setAttribute("aria-pressed", String(kindsOn.has(kind)));
        this.closePop();
        this.layoutLane();
        this.styleLines();
      });
      const lit = (on) => {
        this.litKind = on && kindsOn.has(kind) ? kind : null;
        this.styleLines();
      };
      b.addEventListener("pointerenter", () => lit(true));
      b.addEventListener("pointerleave", () => lit(false));
      b.addEventListener("focus", () => lit(true));
      b.addEventListener("blur", () => lit(false));
      host.append(b);
    }
  }

  visibleAt(round) {
    return (this.byRound.get(round) || []).filter((m) => kindsOn.has(m.kind));
  }

  /** incident lines always show; any other marker's line while it is lit (hovered, focused, pinned, its kind hovered) */
  styleLines() {
    const P = this.P;
    for (const [round, lines] of this.mkLines) {
      const vis = this.visibleAt(round);
      const inc = vis.some((m) => m.kind === "incident");
      const lit = vis.length > 0 && (this.litRound === round || this.popRound === round || (this.litKind !== null && vis.some((m) => m.kind === this.litKind)));
      for (const ln of lines) {
        ln.setAttribute("visibility", inc || lit ? "visible" : "hidden");
        ln.setAttribute("stroke", lit && !inc ? P.ink2 : P.alarm);
        ln.setAttribute("stroke-width", lit ? 1.25 : 1);
        ln.setAttribute("opacity", lit ? (inc ? 0.75 : 0.6) : 0.35);
      }
    }
  }

  light(round) {
    this.litRound = round;
    this.styleLines();
  }

  /** place the shown glyphs of each round from the top of the lane; hide the rest */
  layoutLane() {
    const next = new Map();
    for (const { m, g } of this.glyphs || []) {
      const on = kindsOn.has(m.kind);
      g.style.display = on ? "" : "none";
      if (!on) continue;
      const i = next.get(m.round) || 0;
      next.set(m.round, i + 1);
      g.setAttribute("transform", `translate(${this.laneP.x(m.round)} ${this.G0 + i * this.GS})`);
    }
    for (const [round, ln] of this.laneP?.mk || []) ln.setAttribute("y1", this.G0 + Math.max(0, (next.get(round) || 1) - 1) * this.GS + 7);
    if (this.incEl) this.incEl.hidden = !kindsOn.has("incident");
  }

  hoverGlyph(m, g, e) {
    this.light(m.round);
    const s = markerStyle(m.kind);
    const bb = g.getBoundingClientRect();
    const prs = Array.isArray(m.prs) ? m.prs : [];
    tip.show(
      {
        title: m.label,
        sub: `${s.name}, round ${m.round}`,
        detail: prs.length ? null : m.detail,
        list: prs.map(prTipItem),
      },
      e && e.clientX !== undefined ? e.clientX : bb.right,
      e && e.clientY !== undefined ? e.clientY : bb.bottom
    );
  }

  unhoverGlyph() {
    this.light(null);
    tip.hide();
  }

  openPop(m, g) {
    const s = markerStyle(m.kind);
    tip.hide();
    const pop = this.pop;
    pop.replaceChildren();
    const close = el("button", { type: "button", class: "bd-pop-x", "aria-label": "Close" }, "×");
    close.addEventListener("click", () => this.closePop(true));
    pop.append(el("div", { class: "bd-pop-top" }, el("span", { class: "bd-pop-kind" }, `${s.name}, round ${m.round}`), close));
    pop.append(el("div", { class: "bd-pop-title" }, m.label));
    const prs = Array.isArray(m.prs) ? m.prs : [];
    if (m.detail && !prs.length) pop.append(el("p", { class: "bd-pop-detail" }, m.detail));
    if (prs.length) pop.append(el("div", { class: "bd-pop-h" }, prs.length === 1 ? "Pull request" : "Pull requests"), el("ul", { class: "bd-pop-prs" }, ...prs.map(prRow)));
    if (m.evidence) pop.append(el("details", { class: "bd-pop-src" }, el("summary", {}, "Where this comes from"), el("p", {}, m.evidence)));
    pop.hidden = false;
    this.popFor = g;
    this.popRound = m.round;
    this.styleLines();
    const ib = this.root.getBoundingClientRect();
    const gb = g.getBoundingClientRect();
    const w = Math.min(340, this.root.clientWidth - 16);
    pop.style.width = `${w}px`;
    const x = Math.max(8, Math.min(gb.left - ib.left - 14, this.root.clientWidth - w - 8));
    pop.style.left = `${x}px`;
    pop.style.top = `${gb.bottom - ib.top + 8}px`;
    close.focus({ preventScroll: true });
  }

  closePop(refocus = false) {
    if (!this.pop || this.pop.hidden) return;
    this.pop.hidden = true;
    this.popRound = null;
    this.styleLines();
    if (refocus && this.popFor) this.popFor.focus({ preventScroll: true });
    this.popFor = null;
  }

  /* ---- the crosshair, the readouts, the pinned round */

  roundAt(e, p) {
    const box = p.svg.getBoundingClientRect();
    const k = p.W / (box.width || p.W);
    const v = Math.round(p.sx.invert((e.clientX - box.left) * k - p.left));
    return v < this.first || v > this.last ? null : v;
  }

  /** the dot nearest the pointer, when it is close enough to mean that dot */
  dotAt(e, p) {
    if (!p.points.length) return null;
    const box = p.svg.getBoundingClientRect();
    const k = p.W / (box.width || p.W);
    const mx = (e.clientX - box.left) * k;
    const my = (e.clientY - box.top) * k;
    let best = null;
    let bd = Infinity;
    for (const d of p.points) {
      const dist = Math.hypot(d.px - mx, d.py - my);
      if (dist < bd) {
        bd = dist;
        best = d;
      }
    }
    return best && bd <= Math.max(9, best.r + 5) ? best : null;
  }

  pointer(e, p, hit) {
    const r = this.roundAt(e, p);
    if (r === null) return this.leave();
    const dot = this.dotAt(e, p);
    hit.style.cursor = dot && dot.open ? "pointer" : "crosshair";
    this.showRound(r, e.clientX, e.clientY, dot ? { p, dot } : null);
  }

  click(e, p) {
    this.closePop();
    const dot = this.dotAt(e, p);
    if (dot && dot.open) {
      dot.open(e);
      return;
    }
    const r = this.roundAt(e, p);
    if (r !== null) this.o.onPin?.(r === this.pinned ? null : r);
  }

  shown(row) {
    return !row.el.hidden;
  }

  showRound(r, cx, cy, hot = null, via = "pointer") {
    this.hoverRound = r;
    this.tipAt = { cx, cy, hot, via };
    for (const p of this.plots) {
      const x = p.x(r);
      p.cross.setAttribute("x1", x);
      p.cross.setAttribute("x2", x);
      p.cross.setAttribute("visibility", "visible");
      if (p.hot) p.hot.setAttribute("visibility", "hidden");
      if (p.cursor) {
        const w = textWidth(String(r), "svgtxt bd-cursor") + 10;
        p.cursorBox.setAttribute("x", -w / 2);
        p.cursorBox.setAttribute("width", w);
        p.cursorText.textContent = String(r);
        p.cursor.setAttribute("transform", `translate(${x} 0)`);
        p.cursor.setAttribute("visibility", "visible");
        // the round numbers the cursor would touch step aside while it is there
        for (const t of p.ticks || []) {
          const tw = textWidth(t.textContent, t.getAttribute("class"));
          t.style.opacity = Math.abs(p.x(Number(t.dataset.round)) - x) < w / 2 + tw / 2 + 4 ? "0" : "";
        }
      }
    }
    if (hot) {
      hot.p.hot.setAttribute("cx", hot.dot.px);
      hot.p.hot.setAttribute("cy", hot.dot.py);
      hot.p.hot.setAttribute("r", hot.dot.r + 3.5);
      hot.p.hot.setAttribute("visibility", "visible");
    }
    const groups = [];
    const byName = new Map();
    for (const row of this.rows) {
      if (!this.shown(row) || !row.spec.readout) continue;
      let items = [];
      try {
        items = row.spec.readout(r) || [];
      } catch (err) {
        console.error(`board row ${row.spec.id}: readout failed`, err);
      }
      if (!items.length) continue;
      const gname = this.o.groups.find((g) => g.id === row.spec.group)?.title || "";
      if (!byName.has(gname)) {
        const g = { name: gname, rows: [] };
        byName.set(gname, g);
        groups.push(g);
      }
      byName.get(gname).rows.push(...items);
    }
    const mk = this.visibleAt(r);
    if (mk.length) groups.unshift({ name: "Markers", rows: mk.map((m) => ({ label: m.label, text: markerStyle(m.kind).name, color: markerStyle(m.kind).color, kind: markerStyle(m.kind).shape === "circle" ? "dot-o" : markerStyle(m.kind).shape })) });
    let detail = null;
    if (hot) {
      groups.unshift({ name: "This dot", rows: [hot.dot.info] });
      detail = hot.dot.hint || null;
    } else if (this.o.hint) detail = this.o.hint(r, r === this.pinned, via);
    const head = this.o.head ? this.o.head(r) : { title: `Round ${r}` };
    tip.show({ ...head, groups, detail }, cx, cy);
  }

  leave() {
    this.hoverRound = null;
    for (const p of this.plots) {
      p.cross?.setAttribute("visibility", "hidden");
      p.hot?.setAttribute("visibility", "hidden");
      p.cursor?.setAttribute("visibility", "hidden");
      for (const t of p.ticks || []) t.style.opacity = "";
    }
    tip.hide();
  }

  key(e) {
    if (e.target !== this.root) return;
    const a = this.first;
    const b = this.last;
    let r = this.hoverRound ?? this.pinned ?? b;
    r = Math.min(b, Math.max(a, r));
    if (e.key === "ArrowLeft") r = Math.max(a, (this.hoverRound === null ? r + 1 : r) - 1);
    else if (e.key === "ArrowRight") r = Math.min(b, (this.hoverRound === null ? r - 1 : r) + 1);
    else if (e.key === "Home") r = a;
    else if (e.key === "End") r = b;
    else if ((e.key === "Enter" || e.key === " ") && this.hoverRound !== null) {
      e.preventDefault();
      this.o.onPin?.(this.hoverRound === this.pinned ? null : this.hoverRound);
      return;
    } else if (e.key === "Escape") return this.leave();
    else return;
    e.preventDefault();
    const box = this.laneP.svg.getBoundingClientRect();
    const cy = Math.min(Math.max(box.bottom + 24, 96), window.innerHeight - 96);
    this.showRound(r, box.left + this.laneP.x(r), cy, null, "key");
  }

  setPinned(r) {
    this.pinned = r ?? null;
    const inWin = this.pinned !== null && this.pinned >= this.first && this.pinned <= this.last;
    for (const p of this.plots) {
      if (!p.pinBand) continue;
      if (!inWin) {
        p.pinBand.setAttribute("visibility", "hidden");
        p.pinLine.setAttribute("visibility", "hidden");
        continue;
      }
      const x = p.x(this.pinned);
      p.pinBand.setAttribute("x", x - p.unit / 2);
      p.pinBand.setAttribute("visibility", "visible");
      p.pinLine.setAttribute("x1", x);
      p.pinLine.setAttribute("x2", x);
      p.pinLine.setAttribute("visibility", "visible");
    }
    for (const p of [this.laneP, this.axisP]) for (const t of p?.ticks || []) t.classList.toggle("pinned", Number(t.dataset.round) === this.pinned);
    if (this.pinEl) {
      this.pinEl.replaceChildren(...kids(this.o.pinText ? this.o.pinText(this.pinned) : null));
      this.pinEl.classList.toggle("on", this.pinned !== null);
    }
    // an open readout says what a click or Enter will do next
    if (this.hoverRound !== null && this.tipAt) this.showRound(this.hoverRound, this.tipAt.cx, this.tipAt.cy, this.tipAt.hot, this.tipAt.via);
  }

  setMore(on) {
    for (const row of this.rows) if (row.spec.more) row.el.hidden = !on;
    if (this.hoverRound !== null) this.leave();
  }
}
