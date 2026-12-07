// ui.js - the shared building blocks of every page. Their look lives in styles.css ("Components"); every class is ui-*.
// All text goes in as text nodes (never innerHTML). A `content` argument below is a string, a Node, or an array of them.
//
//   kicker(content)                                     12 px upper-case label                                 <div.ui-kicker>
//   lead({ question, answer, support, state, stateLabel })
//                                                       the opening of a question page: the question as a kicker, the answer
//                                                       at 22 px (the page's <h1>), one or two support sentences at 14 px
//                                                       (at most 70 characters wide), then stateMark(state, stateLabel)  <header.ui-lead>
//   block({ title, sub?, aside? }) -> { el, body }      a titled part of a page: 16 px title (<h2>), optional 13 px sub line,
//                                                       optional `aside` node at the right of the title (a seg, a goLink);
//                                                       append the content to `body`
//   figure({ name, reading?, context?, legend?, how?, width? }) -> { el, plot }
//                                                       a chart with its fixed name (15 px semibold), the current reading as a
//                                                       number (22 px), one line of context (13 px, muted), an optional legend
//                                                       ([{ label, color, kind }] with charts.js glyph kinds, or a Node) and
//                                                       "How it is measured" behind a small disclosure. Charts draw into `plot`.
//                                                       width caps the figure in px (default 560); 0 or "full" = the whole column
//   pair(a, b)                                          two things side by side; they stack below 900 px          <div.ui-pair>
//   table({ columns, rows, onRow?, href?, rowClass?, groups?, sort?, limit?, empty?, caption?, id? })  -> <div.ui-table>
//       columns  [{ key, label, get?(row), format?(value, row) -> content, num?, sortable?, wrap?, title?, cls?, width? }]
//                get defaults to row[key]; num right-aligns the column with tabular figures and makes it click-to-sort
//                (sortable: false opts out, sortable: true makes a text column sortable); null shows "n/a".
//                Cells stay on one line; wrap: true lets a column of sentences wrap (it keeps at least 14em)
//       rows     the rows, in the order to show them (ignored when `groups` is given)
//       groups   [{ label, rows, pinned? }] drawn in order, each under a group heading row; pinned groups are never cut by `limit`
//       href(row) -> URL: the whole row is a link (its first cell holds a real <a>, so Tab and Enter reach it);
//                a record hash ("#entry?...") goes through the router like every other record link
//       onRow(row, event)  click handler for the row when there is no href (the row is focusable; Enter and Space work)
//       rowClass(row) -> class names for the row's <tr> (a removed question muted, a repeated round greyed), or null
//       sort     { key, dir: "asc" | "desc" } the order to start from (rows are sorted within each group)
//       limit    show this many rows (of the unpinned groups), then a "Show all N" button
//       empty    the sentence shown instead of an empty table;  caption: a caption read by screen readers
//       id       a name that keeps the reader's sort order when the section is drawn again
//       The table scrolls sideways inside its own wrapper when it is wider than the page.
//   stateMark(state, label?)                            the words of readings.js STATE_LABEL: "ok" a 7 px grey dot, "Normal";
//                                                       "open" a 7 px amber diamond, "Open problem"; "watch" an amber triangle,
//                                                       "Needs a look"; "alarm" a red octagon, "Alarm". Red and amber mean state
//                                                       and nothing else; never colour alone.
//   list(items)                                         rows separated by hairlines (What changed, Open problems, incidents).
//                                                       An item is content, or { aside?, text, go?: { text, href }, isNew? }:
//                                                       aside = the short muted lead (a time, a number, a round), go = a link
//                                                       at the right, isNew = a small dot for "new since your last visit"
//   note(content)                                       13 px muted sentence, at most 70 characters wide           <p.ui-note>
//   goLink(text, href)                                  a link with an arrow: "Exploits →"                          <a.ui-go>
//   seg(options, value, onChange, { label? })           small segmented control. options: [{ value, label }] or strings;
//                                                       onChange(value) runs when the reader picks another option
//   crumbs(parts)                                       breadcrumb line. parts: [{ text, href?, mono? }] or strings; the last
//                                                       part is the page itself; mono sets an id in the monospace  <nav.ui-crumbs>
//   miniBar(value, max, { signed? })                    small inline bar for a table cell (72 px). signed: zero in the middle,
//                                                       positive to the right in blue, negative to the left in grey
//   mono(text)                                          an id, hotkey or raw model text in IBM Plex Mono           <span.mono>
//   roleTag(kind, text)                                 who answered, with its marker: a 3 px rule left of the name, grey
//                                                       for kind "defender", blue for "challenger" (roles.js roleKind gives
//                                                       the kind, roleTag the name)        <span.ui-role.ui-role-defender|challenger>
//   roleKey(items)                                      the one-line key above a list of answers: each { kind, text } of
//                                                       roles.js roleKey as a roleTag                              <p.ui-rolekey>

import { el, svgEl, fmtInt, fmtNum } from "./util.js";
import { glyph } from "./charts.js";
import { STATE_LABEL } from "./readings.js";

/** content as a flat list of nodes and strings: nested arrays flattened; null, undefined and false dropped (a table cell's
 *  format may return [text, cond ? node : null]) */
const kids = (c) => [c].flat(Infinity).filter((x) => x !== null && x !== undefined && x !== false);

export function mono(text) {
  return el("span", { class: "mono" }, String(text));
}

export function kicker(content) {
  return el("div", { class: "ui-kicker" }, ...kids(content));
}

export function note(content) {
  return el("p", { class: "ui-note" }, ...kids(content));
}

export function goLink(text, href) {
  return el("a", { class: "ui-go", href }, text);
}

/* ------------------------------------------------------------------ state marks */

/** the quiet states get a 7 px mark (a dot, a diamond) whose left edge is the text edge; watch and alarm get an icon */
function stateIcon(state) {
  if (state === "ok" || state === "open") return el("i", { class: "ui-state-i", "aria-hidden": "true" });
  const s = svgEl("svg", { viewBox: "0 0 16 16", width: 12, height: 12, "aria-hidden": "true", focusable: "false" });
  const line = { fill: "none", stroke: "currentColor", "stroke-width": 1.7, "stroke-linecap": "round", "stroke-linejoin": "round" };
  if (state === "watch") s.append(svgEl("path", { d: "M8 1.8L14.6 13.6H1.4Z", ...line }), svgEl("path", { d: "M8 6.2v3.4M8 11.6v.1", ...line }));
  else s.append(svgEl("path", { d: "M5.2 1.6h5.6l3.6 3.6v5.6l-3.6 3.6H5.2L1.6 10.8V5.2Z", ...line }), svgEl("path", { d: "M8 4.8v3.8M8 11v.1", ...line }));
  return s;
}

export function stateMark(state, label) {
  const st = STATE_LABEL[state] ? state : "ok";
  return el("span", { class: `ui-state ${st}`, "data-state": st }, stateIcon(st), el("span", { class: "ui-state-w" }, label || STATE_LABEL[st]));
}

/* ------------------------------------------------------------------ page structure */

export function lead({ question, answer, support, state, stateLabel } = {}) {
  return el(
    "header",
    { class: "ui-lead" },
    question ? kicker(question) : null,
    answer ? el("h1", { class: "ui-lead-answer" }, ...kids(answer)) : null,
    support ? el("p", { class: "ui-lead-support" }, ...kids(support)) : null,
    state ? stateMark(state, stateLabel) : null
  );
}

export function block({ title, sub, aside } = {}) {
  const body = el("div", { class: "ui-block-body" });
  const head = title || sub || aside ? el("header", { class: "ui-block-head" }, el("div", { class: "ui-block-titles" }, title ? el("h2", { class: "ui-block-title" }, ...kids(title)) : null, sub ? el("p", { class: "ui-block-sub" }, ...kids(sub)) : null), aside ? el("div", { class: "ui-block-aside" }, ...kids(aside)) : null) : null;
  return { el: el("section", { class: "ui-block" }, head, body), body };
}

export function figure({ name, reading, context, legend, how, width = 560 } = {}) {
  const plot = el("div", { class: "ui-fig-plot" });
  let leg = null;
  if (Array.isArray(legend) && legend.length) leg = el("div", { class: "ui-legend" }, ...legend.map((it) => el("span", { class: "ui-key" }, glyph(it.kind || "line", it.color), it.label)));
  else if (legend instanceof Node) leg = el("div", { class: "ui-legend" }, legend);
  const howBox = how ? el("details", { class: "ui-how" }, el("summary", {}, "How it is measured"), el("div", { class: "ui-how-t" }, ...kids(typeof how === "string" ? el("p", {}, how) : how))) : null;
  const capped = width && width !== "full";
  const fig = el(
    "figure",
    { class: `ui-fig${capped ? "" : " full"}`, style: capped ? { maxWidth: `${width}px` } : null },
    el(
      "figcaption",
      { class: "ui-fig-head" },
      name ? el("div", { class: "ui-fig-name" }, ...kids(name)) : null,
      reading !== null && reading !== undefined && reading !== "" ? el("div", { class: "ui-fig-reading" }, ...kids(reading)) : null,
      context ? el("div", { class: "ui-fig-ctx" }, ...kids(context)) : null,
      leg,
      howBox
    ),
    plot
  );
  return { el: fig, plot };
}

export function pair(a, b) {
  return el("div", { class: "ui-pair" }, el("div", { class: "ui-pair-a" }, a), el("div", { class: "ui-pair-b" }, b));
}

/* ------------------------------------------------------------------ lists, links, controls */

export function list(items) {
  const ol = el("ol", { class: "ui-list" });
  for (const it of items) {
    if (it && typeof it === "object" && !(it instanceof Node) && !Array.isArray(it) && "text" in it) {
      ol.append(
        el(
          "li",
          { class: `ui-li${it.isNew ? " is-new" : ""}` },
          it.aside !== undefined && it.aside !== null ? el("span", { class: "ui-li-aside" }, ...kids(it.aside)) : null,
          el("span", { class: "ui-li-text" }, ...kids(it.text)),
          it.go ? goLink(it.go.text, it.go.href) : null
        )
      );
    } else ol.append(el("li", { class: "ui-li" }, ...kids(it)));
  }
  return ol;
}

export function seg(options, value, onChange, { label } = {}) {
  const box = el("div", { class: "ui-seg", role: "group", "aria-label": label || null });
  const opts = options.map((o) => (typeof o === "object" ? o : { value: o, label: String(o) }));
  const paint = (v) => {
    for (const b of box.children) b.setAttribute("aria-pressed", String(b.dataset.value === String(v)));
  };
  for (const o of opts) {
    const b = el("button", { type: "button", "data-value": String(o.value), title: o.title || null }, o.label);
    b.addEventListener("click", () => {
      if (b.getAttribute("aria-pressed") === "true") return;
      paint(o.value);
      if (onChange) onChange(o.value);
    });
    box.append(b);
  }
  paint(value);
  return box;
}

export function crumbs(parts) {
  const ol = el("ol", {});
  parts.forEach((p, i) => {
    const part = typeof p === "object" && !(p instanceof Node) && !Array.isArray(p) ? p : { text: p };
    const body = part.mono ? [mono(part.text)] : kids(part.text);
    const last = i === parts.length - 1;
    ol.append(el("li", { "aria-current": last ? "page" : null }, part.href && !last ? el("a", { href: part.href }, ...body) : el("span", {}, ...body)));
  });
  return el("nav", { class: "ui-crumbs", "aria-label": "Breadcrumb" }, ol);
}

/* ------------------------------------------------------------------ who answered */

export function roleTag(kind, text) {
  const k = kind === "defender" || kind === "challenger" ? kind : null;
  return el("span", { class: k ? `ui-role ui-role-${k}` : "ui-role" }, ...kids(text));
}

export function roleKey(items) {
  const xs = Array.isArray(items) ? items.filter((it) => it && typeof it === "object" && it.text) : [];
  return el("p", { class: "ui-rolekey" }, ...xs.map((it) => roleTag(it.kind, it.text)));
}

export function miniBar(value, max, { signed = false } = {}) {
  const bar = el("span", { class: `ui-minibar${signed ? " signed" : ""}`, "aria-hidden": "true" });
  if (value === null || value === undefined || !Number.isFinite(value) || !(max > 0)) return bar;
  const frac = Math.min(1, Math.abs(value) / max);
  const share = signed ? 50 : 100; // percent of the track one full `max` takes
  const w = `${Math.max(frac > 0 ? 3 : 0, frac * share).toFixed(1)}%`;
  if (signed) bar.append(el("i", { class: value >= 0 ? "pos" : "neg", style: value >= 0 ? { left: "50%", width: w } : { right: "50%", width: w } }));
  else bar.append(el("i", { class: "pos", style: { left: "0", width: w } }));
  return bar;
}

/* ------------------------------------------------------------------ the one table */

const sortMemory = new Map(); // table id -> { key, dir }: the reader's order survives a redraw of the section

function cellClass(col) {
  return [col.num ? "n" : "", col.wrap ? "wrap" : "", col.cls || ""].join(" ").trim() || null;
}

function cellValue(col, row) {
  return col.get ? col.get(row) : row[col.key];
}

function cellContent(col, row) {
  const v = cellValue(col, row);
  if (col.format) return col.format(v, row);
  if (v === null || v === undefined || (typeof v === "number" && Number.isNaN(v))) return "n/a";
  if (typeof v === "number") return Number.isInteger(v) ? fmtInt(v) : fmtNum(v, 2);
  return v;
}

function compare(col, dir) {
  const sgn = dir === "asc" ? 1 : -1;
  return (a, b) => {
    const x = cellValue(col, a);
    const y = cellValue(col, b);
    const xn = x === null || x === undefined || (typeof x === "number" && Number.isNaN(x));
    const yn = y === null || y === undefined || (typeof y === "number" && Number.isNaN(y));
    if (xn || yn) return xn === yn ? 0 : xn ? 1 : -1; // missing values last, whichever the direction
    if (typeof x === "number" && typeof y === "number") return sgn * (x - y);
    return sgn * String(x).localeCompare(String(y), "en", { numeric: true });
  };
}

/** a click anywhere on a linked row follows its link, unless the reader clicked a control or is selecting text */
function rowClick(e, tr) {
  if (e.defaultPrevented || e.button !== 0) return;
  if (e.target.closest("a, button, input, select, textarea, summary, label")) return;
  const sel = window.getSelection && window.getSelection();
  if (sel && !sel.isCollapsed && tr.contains(sel.anchorNode)) return;
  const a = tr.querySelector("a.ui-rowlink");
  if (!a) return;
  if (e.metaKey || e.ctrlKey) window.open(a.href, "_blank", "noopener");
  else a.click();
}

export function table({ columns, rows = [], onRow, href, rowClass, groups, sort, limit, empty = "Nothing to show.", caption, id } = {}) {
  const wrap = el("div", { class: "ui-table" });
  const all = groups ? groups : [{ label: null, rows }];
  const total = all.reduce((n, g) => n + g.rows.length, 0);
  if (!total) {
    wrap.append(el("p", { class: "ui-empty" }, empty));
    return wrap;
  }
  let order = (id && sortMemory.get(id)) || sort || null;
  let expanded = false;
  const cut = limit && limit > 0 ? limit : Infinity;
  const unpinned = all.filter((g) => !g.pinned).reduce((n, g) => n + g.rows.length, 0);
  const scroller = el("div", { class: "ui-table-scroll" });
  const more = unpinned > cut ? el("button", { type: "button", class: "ui-more", "aria-expanded": "false" }) : null;
  wrap.append(scroller);
  if (more) wrap.append(more);

  const sortable = (c) => (c.sortable === undefined ? Boolean(c.num) : Boolean(c.sortable));

  function head() {
    const tr = el("tr", {});
    for (const c of columns) {
      const th = el("th", { scope: "col", class: cellClass(c), title: c.title || null, style: c.width ? { width: typeof c.width === "number" ? `${c.width}px` : c.width } : null });
      if (sortable(c)) {
        const on = order && order.key === c.key;
        th.setAttribute("aria-sort", on ? (order.dir === "asc" ? "ascending" : "descending") : "none");
        const b = el("button", { type: "button", class: "ui-sort" }, c.label, el("span", { class: "ui-sort-arr", "aria-hidden": "true" }, on ? (order.dir === "asc" ? "\u2191" : "\u2193") : ""));
        b.addEventListener("click", () => {
          order = on ? { key: c.key, dir: order.dir === "asc" ? "desc" : "asc" } : { key: c.key, dir: c.num ? "desc" : "asc" };
          if (id) sortMemory.set(id, order);
          draw();
        });
        th.append(b);
      } else th.append(c.label ?? "");
      tr.append(th);
    }
    return el("thead", {}, tr);
  }

  function bodyRow(r) {
    const link = href ? href(r) : null;
    const cls = [link ? "ui-link-row" : onRow ? "ui-click-row" : null, rowClass ? rowClass(r) : null].filter(Boolean).join(" ");
    const tr = el("tr", { class: cls || null, tabindex: !link && onRow ? "0" : null });
    columns.forEach((c, i) => {
      const content = kids(cellContent(c, r));
      const td = el("td", { class: cellClass(c) });
      if (i === 0 && link) td.append(el("a", { class: "ui-rowlink", href: link }, ...content));
      else td.append(...content);
      tr.append(td);
    });
    if (link) tr.addEventListener("click", (e) => rowClick(e, tr));
    else if (onRow) {
      tr.addEventListener("click", (e) => {
        if (e.target.closest("a, button, input, select, textarea, summary")) return;
        onRow(r, e);
      });
      tr.addEventListener("keydown", (e) => {
        if ((e.key === "Enter" || e.key === " ") && e.target === tr) {
          e.preventDefault();
          onRow(r, e);
        }
      });
    }
    return tr;
  }

  function draw() {
    const col = order && columns.find((c) => c.key === order.key);
    const t = el("table", { class: "ui-tbl" }, caption ? el("caption", { class: "sr-only" }, caption) : null, head());
    let left = expanded ? Infinity : cut;
    for (const g of all) {
      const tb = el("tbody", {});
      let rs = col ? [...g.rows].sort(compare(col, order.dir)) : g.rows;
      if (!g.pinned) {
        rs = rs.slice(0, Math.max(0, left));
        left -= rs.length;
      }
      if (!rs.length) continue;
      if (g.label) tb.append(el("tr", { class: "ui-grp" }, el("th", { scope: "colgroup", colspan: columns.length }, g.label)));
      for (const r of rs) tb.append(bodyRow(r));
      t.append(tb);
    }
    scroller.replaceChildren(t);
    if (more) {
      more.setAttribute("aria-expanded", String(expanded));
      more.textContent = expanded ? `Show the first ${fmtInt(cut)}` : `Show all ${fmtInt(total)}`;
    }
  }

  if (more) {
    more.addEventListener("click", () => {
      expanded = !expanded;
      draw();
    });
  }
  draw();
  return wrap;
}
