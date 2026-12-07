// rounds.js - the Rounds page: the lead of "Is it running?" and one table of every round, newest first.
// Contract: render(mount, core, ctx), idempotent, clears mount itself, never throws on missing data.
//
//   renderRounds    section "rounds", page ?page=rounds. A row opens that round's page. Numbers come from core.rounds (seats,
//                   z_values, crown_retest, pool, wall_total_s); the Outcome column (what the round decided and what became of its
//                   crown) is readings.roundOutcome, and the entries to look at come from readings.js too. Every figure is an
//                   observed value of one round, so none carries a range.
//
// Styles are in css/rounds.css (classes rd-).

import { el, relSpan, fmtInt, fmtDur, plural, MINUS } from "./util.js";
import { lead, block, table, goLink, stateMark } from "./ui.js";
import { roundOutcome, pageLead, entriesToCheck } from "./readings.js";

const NA = "n/a";
const na = () => el("span", { class: "rd-na" }, NA);
const SEAT_CAP = 6;

const isNum = (v) => typeof v === "number" && Number.isFinite(v);
const sum = (xs) => xs.reduce((a, b) => a + (isNum(b) ? b : 0), 0);

/** a signed decimal with a real minus and no sign on zero: 0.96 -> "+0.96", -0.36 -> "−0.36", 0.004 (2 digits) -> "0.00" */
function plus(v, digits) {
  if (!isNum(v)) return NA;
  const t = Math.abs(v).toFixed(digits);
  return `${Number(t) === 0 ? "" : v > 0 ? "+" : MINUS}${t}`;
}

/** a gain given as a fraction, in points: 0.0193 -> "+1.9" */
const points = (frac, digits = 1) => (isNum(frac) ? plus(frac * 100, digits) : NA);

/* ================================================================ the Rounds page */

/** what each round decided, by round: readings.roundOutcome, once per draw (null for a round it cannot word) */
function outcomesOf(core, rows) {
  return new Map(rows.map((r) => [r.round, roundOutcome(core, r.round)]));
}

/** the gain of a crown's retest, "−1.2 points", or null while it has none */
function retestGain(row) {
  const d = row.crown_retest && row.crown_retest.delta;
  return isNum(d) ? `${points(d)} points` : null;
}

/**
 * The Outcome cell: what the round decided in the row's strong weight ("Crowned uid 702", "Defending model held", "No decision"),
 * after it what became of the crown ("failed retest") and the gain of its retest where there was one ("−1.2 points"), and a mark
 * when the round is a watch or an alarm. Each part is a unit that wraps whole, so a narrow table breaks between them.
 */
function outcomeCell(o, row) {
  if (!o) return na();
  const gain = o.winnerUid !== null && o.winnerUid !== undefined ? retestGain(row) : null;
  const state = o.state === "watch" || o.state === "alarm" ? stateMark(o.state) : null;
  return el(
    "span",
    { class: "rd-out" },
    el("span", { class: "rd-out-crown" }, o.short.crown),
    o.short.fate ? el("span", { class: "rd-out-fate" }, gain ? `${o.short.fate} ·` : o.short.fate) : null,
    gain ? el("span", { class: "rd-out-fate" }, gain) : null,
    state
  );
}

function bestSignal(row) {
  const zs = (Array.isArray(row.z_values) ? row.z_values : []).filter(isNum);
  return zs.length ? Math.max(...zs) : null;
}

/** how many questions the round swapped out of the pool, for any reason */
function swappedOf(row) {
  const by = row.pool && row.pool.retired_by_reason;
  return by && typeof by === "object" ? sum(Object.values(by)) : null;
}

const brokenOf = (row) => (row.pool && row.pool.retired_by_reason && isNum(row.pool.retired_by_reason.withdrawn) ? row.pool.retired_by_reason.withdrawn : 0);

/** per round: how many of its entries are on the list of entries to look at, and whether one of them is an alarm */
function toLookAt(core) {
  const out = new Map();
  for (const f of entriesToCheck(core)) {
    const c = out.get(f.round) || { n: 0, alarm: false };
    c.n += 1;
    if (f.level === "alarm") c.alarm = true;
    out.set(f.round, c);
  }
  return out;
}

/** a number and a word side by side; the numbers of a column line up, so do the words */
function pair(num, word, title, left = false) {
  return el("span", { class: "rd-pair", title: title || null }, el("span", { class: `rd-pair-n${left ? " left" : ""}` }, num), word);
}

function roundColumns(core, look, outcomes) {
  const cap = isNum(core.live && core.live.seat_cap) ? core.live.seat_cap : SEAT_CAP;
  return [
    { key: "round", label: "Round", sortable: true },
    { key: "closed_at", label: "Closed", sortable: false, format: (v) => (isNum(v) ? relSpan(v) : NA) },
    { key: "outcome", label: "Outcome", cls: "rd-outcome", sortable: false, get: (r) => outcomes.get(r.round) || null, format: outcomeCell },
    {
      key: "seats",
      label: "Entries",
      num: true,
      format: (v, r) => (isNum(v) ? el("span", { title: isNum(r.n_scored) ? `${plural(r.n_scored, "entry", "entries")} scored` : null }, `${v} of ${cap}`) : NA),
    },
    { key: "best", label: "Best signal", num: true, get: bestSignal, format: (v) => plus(v, 2) },
    {
      key: "swapped",
      label: "Questions swapped",
      cls: "rd-long",
      num: true,
      get: swappedOf,
      format: (v, r) => {
        if (!isNum(v)) return NA;
        const broken = brokenOf(r);
        return broken > 0 ? el("span", {}, fmtInt(v), el("span", { class: "rd-sub" }, `${fmtInt(broken)} broken`)) : fmtInt(v);
      },
    },
    {
      key: "look",
      label: "To look at",
      cls: "rd-left",
      num: true,
      get: (r) => (look.get(r.round) || { n: 0 }).n,
      format: (v, r) => {
        const c = look.get(r.round);
        return c ? pair(fmtInt(c.n), c.alarm ? stateMark("alarm") : null, `${plural(c.n, "entry", "entries")} to look at in round ${r.round}`, true) : "";
      },
    },
    { key: "wall_total_s", label: "Length", num: true, format: (v) => (isNum(v) ? fmtDur(v) : NA) },
  ];
}

export function renderRounds(mount, core, ctx) {
  const rows = [...core.rounds].sort((a, b) => b.round - a.round);
  const head = pageLead(core, "rounds");
  const live = goLink("Live round on affine.io", (core.meta && core.meta.links && core.meta.links.round) || "https://affine.io/round.html");
  live.target = "_blank";
  live.rel = "noopener";
  const part = block({ title: "Every round", aside: live });
  part.body.append(
    table({
      id: "rounds-table",
      caption: "Every round of the window, newest first",
      columns: roundColumns(core, toLookAt(core), outcomesOf(core, rows)),
      rows,
      href: (r) => ctx.href({ round: r.round }),
      limit: 20,
      empty: "No round has closed yet.",
    })
  );
  mount.replaceChildren(...[head ? lead(head) : null, part.el].filter(Boolean));
}
