// theme.js - the header theme switch. Cycles system -> light -> dark, writes data-theme on <html>,
// honours ?theme=light|dark in the URL, and fires `aw:theme` on window after every change so charts redraw.

import { el, svgEl } from "./util.js";

const ORDER = ["system", "light", "dark"];
const KEY = "aw-theme";

function stored() {
  try {
    return localStorage.getItem(KEY);
  } catch {
    return null;
  }
}

function store(v) {
  try {
    if (v === "system") localStorage.removeItem(KEY);
    else localStorage.setItem(KEY, v);
  } catch {
    /* storage may be blocked; the switch still works for this visit */
  }
}

export function currentTheme() {
  const t = document.documentElement.dataset.theme;
  return t === "light" || t === "dark" ? t : "system";
}

function apply(mode, notify = true) {
  if (mode === "system") delete document.documentElement.dataset.theme;
  else document.documentElement.dataset.theme = mode;
  if (notify) window.dispatchEvent(new CustomEvent("aw:theme", { detail: mode }));
}

function icon(mode) {
  const s = svgEl("svg", { viewBox: "0 0 16 16", "aria-hidden": "true" });
  const st = { fill: "none", stroke: "currentColor", "stroke-width": 1.5, "stroke-linecap": "round", "stroke-linejoin": "round" };
  if (mode === "light") {
    s.append(svgEl("circle", { cx: 8, cy: 8, r: 3, ...st }));
    s.append(svgEl("path", { d: "M8 1.5v1.6M8 12.9v1.6M1.5 8h1.6M12.9 8h1.6M3.4 3.4l1.1 1.1M11.5 11.5l1.1 1.1M3.4 12.6l1.1-1.1M11.5 4.5l1.1-1.1", ...st }));
  } else if (mode === "dark") {
    s.append(svgEl("path", { d: "M13.2 9.6A5.6 5.6 0 0 1 6.4 2.8a5.6 5.6 0 1 0 6.8 6.8Z", ...st }));
  } else {
    s.append(svgEl("rect", { x: 1.8, y: 2.6, width: 12.4, height: 8.4, rx: 1.4, ...st }));
    s.append(svgEl("path", { d: "M5.6 13.6h4.8M8 11v2.6", ...st }));
  }
  return s;
}

export function initTheme(slot) {
  const q = new URLSearchParams(location.search).get("theme");
  if (q === "light" || q === "dark") apply(q, false);
  else {
    const s = stored();
    if (s === "light" || s === "dark") apply(s, false);
  }
  const btn = el("button", { class: "theme-btn", type: "button", id: "theme-btn" });
  const paint = () => {
    const m = currentTheme();
    btn.replaceChildren(icon(m), el("span", { class: "theme-l" }, `Theme: ${m}`)); // the words hide on a phone; the icon stays
    btn.title = "Switch between system, light and dark";
    btn.setAttribute("aria-label", `Theme: ${m}. Switch between system, light and dark`);
  };
  btn.addEventListener("click", () => {
    const next = ORDER[(ORDER.indexOf(currentTheme()) + 1) % ORDER.length];
    apply(next);
    store(next);
    paint();
  });
  paint();
  slot.append(btn);
  window.matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => {
    if (currentTheme() === "system") window.dispatchEvent(new CustomEvent("aw:theme", { detail: "system" }));
  });
}
