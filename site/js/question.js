// question.js - section "question": one question by id, its card (text, key, the judges' ruling, topic) and the stored answers to it.
// Contract: render(mount, core, ctx), idempotent. UI state lives in the module-level object S.
//
// Links: location.hash = "#question?id=dapo:8337&round=183&full=1&math=1"
//   id      the question id (every id the page shows links here)
//   round   scroll that round's answers into view
//   full    1 to open the newest answer's full text
//   math    1 to show maths typeset
// questionHash({...}) lives in qcard.js.

import { el } from "./util.js";
import { renderQuestionCard, questionHash, cardState } from "./qcard.js";

const S = { inited: false, id: null, round: null, full: false, token: 0 };
let live = null;
let globalsBound = false;

function readHash() {
  const h = location.hash;
  if (!/^#question(\?|$)/.test(h)) return null;
  const i = h.indexOf("?");
  return new URLSearchParams(i < 0 ? "" : h.slice(i + 1));
}

function applyParams(p) {
  S.id = (p.get("id") || "").trim() || null;
  const r = Number(p.get("round"));
  S.round = p.has("round") && Number.isInteger(r) ? r : null;
  S.full = p.get("full") === "1";
  if (p.has("math")) cardState.math = p.get("math") === "1";
  S.token++;
}

function writeHash() {
  if (!S.id) return;
  const h = questionHash(S.id, { math: cardState.math ? "1" : "" });
  history.replaceState(null, "", location.pathname + location.search + h);
}

function build() {
  const { mount, core, ctx } = live;
  const root = el("div", { class: "qs" });
  if (!S.id) {
    root.append(el("p", { class: "qs-idle" }, "Open a question from any list on the page, or type its id."));
    mount.replaceChildren(root);
    return;
  }
  const input = el("input", { id: "qs-id", class: "qs-input", type: "text", placeholder: "Another question id, e.g. dapo:8337", autocomplete: "off", spellcheck: "false", "aria-label": "Open another question by id" });
  const go = el("button", { class: "qs-go", type: "button" }, "Open");
  const open = () => {
    const v = input.value.trim();
    if (!v) return;
    S.id = v;
    S.round = null;
    S.full = false;
    S.token++;
    writeHash();
    build();
  };
  go.addEventListener("click", open);
  input.addEventListener("keydown", (e) => {
    if (e.key === "Enter") {
      e.preventDefault();
      open();
    }
    e.stopPropagation();
  });
  const holder = el("div", { class: "card qs-card" });
  root.append(el("div", { class: "qs-bar" }, el("label", { class: "qs-lab", for: "qs-id" }, "Open another"), input, go), holder);
  mount.replaceChildren(root);
  renderQuestionCard(holder, core, S.id, { ctx, onChange: writeHash, round: S.round, full: S.full, token: S.token });
}

function onHashChange() {
  const p = readHash();
  if (!p || !live || !live.mount.isConnected) return;
  applyParams(p);
  build();
}

export function render(mount, core, ctx) {
  live = { mount, core, ctx };
  if (!globalsBound) {
    globalsBound = true;
    window.addEventListener("hashchange", onHashChange);
  }
  const first = !S.inited;
  if (first) {
    S.inited = true;
    const p = readHash();
    if (p) applyParams(p);
  }
  build();
  if (first && readHash() && !new URLSearchParams(location.search).get("only")) ctx.scrollTo("question");
}
