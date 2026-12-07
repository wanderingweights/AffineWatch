// summary.js - small shared helpers over core.json.
//
//   indexCore(core)      { rounds: Map<round, RoundRow>, batches: Map<round, BatchSummary> }   (main.js: ctx.ix)
//   fmtMin(seconds)      a training time in minutes: 498 -> "8.3 min", 2040 -> "34 min"; "n/a" without a number

import { fmtNum } from "./util.js";

const numOk = (v) => v !== null && v !== undefined && Number.isFinite(v);

export function indexCore(core) {
  const rounds = new Map(core.rounds.map((r) => [r.round, r]));
  const batches = new Map(core.batches.map((b) => [b.round, b]));
  return { rounds, batches };
}

export const fmtMin = (s) => (numOk(s) ? `${fmtNum(s / 60, s < 600 ? 1 : 0)} min` : "n/a");
