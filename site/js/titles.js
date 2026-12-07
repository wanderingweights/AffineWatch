// titles.js - the limits of the crowned-file checks, the rounds whose numbers are not comparable, and the recipe and timing
// helpers of crowned files: pure functions of core.json (no DOM, no d3; runs under node, so readings.js can use it).
//
//   LIMITS                      the limits and watch lines the pages draw and test against (they mirror affinewatch/tripwires.py)
//   outlierRounds(core)         Set of rounds whose numbers are not comparable with the rest (a crown whose file held the answers)
//   overLimit(batch)            the limits a crowned file is over, in words
//   recipeOf(batch)             the file's recipe: BatchSummary.recipe, else read from its raw `train` and `stages`
//   formatName(fmt)             "affine-batch-v3" -> "version 3"
//   stageChipList(recipe)       the stages in order as [{ kind, text }], identical consecutive stages collapsed
//   recipeLrText(recipe)        the learning rate of each stage: "1.5e-4", "3e-4 → 1e-5", "default (1e-5)"
//   stageSetting(recipe, key)   a per-stage setting as text: "3", "3 → 1", "1 (default)"
//   adapterText(recipe)         adapter size and alpha: "16 / 32", "16 (default) / 32 (default)"
//   roundTiming(core, round)    { n, time, step, entries }: the round's typical training time and weight change

import { fmtInt, median } from "./util.js";

/** Limits and watch lines. They mirror the tripwires built in affinewatch/tripwires.py, so a page and the pipeline agree. */
export const LIMITS = {
  keys: 0.03, // answer keys for the crown round's own test: alarm above
  copied: 0.05, // copied pool text: alarm above
  foreign: 5, // rows citing other questions' keys: watch at or above
  cover: 0.05, // pool coverage: watch above
  p: 0.001, // chance of the test overlap
  driftCap: 0.25,
  driftWatch: 0.05,
  opsRounds: 10, // rounds counted for no-decision and seats
  seatsWatch: 4,
};

const isNum = (v) => typeof v === "number" && Number.isFinite(v);
const num = (v) => (isNum(v) ? v : null);
const sum = (xs) => xs.reduce((a, b) => a + (num(b) ?? 0), 0);
const last = (xs) => (xs.length ? xs[xs.length - 1] : null);

/** Rounds whose numbers are not comparable with the rest (for example a crown whose file smuggled in answer keys). Read from the data. */
export function outlierRounds(core) {
  const out = new Set();
  for (const r of core.rounds || []) if (r.crown && num(r.crown.z) !== null && r.crown.z >= 8) out.add(r.round);
  for (const b of core.batches || []) if (b.key_exposure_test >= 0.5 || b.recite_share >= 0.5) out.add(b.round);
  return out;
}

/** Which crown files are over a limit, with the reason words used in the tables. */
export function overLimit(b) {
  const out = [];
  if (b.key_exposure_test > LIMITS.keys) out.push("answer keys for its own test");
  if (b.recite_share > LIMITS.copied) out.push("copied pool text");
  if (b.foreign_key_rows >= LIMITS.foreign) out.push("rows citing other keys");
  if (b.pool_coverage > LIMITS.cover) out.push("pool coverage");
  if (num(b.test_overlap_p) !== null && b.test_overlap_p < LIMITS.p) out.push("test overlap far above chance");
  return out;
}

/* ---------------------------------------------------------------- recipe and time */

/** 1.5e-4 style; plain numbers from 0.01 up. */
function fmtLr(v) {
  if (!isNum(v)) return "n/a";
  if (v >= 0.01) return String(Number(v.toPrecision(3)));
  return v.toExponential(1).replace(/\.0e/, "e");
}

/** "affine-batch-v3" -> "version 3" */
export function formatName(fmt) {
  const m = /v(\d+)$/i.exec(String(fmt || ""));
  return m ? `version ${m[1]}` : String(fmt || "unknown");
}

/**
 * The recipe of one crowned file: BatchSummary.recipe when the pipeline has produced it, otherwise a reading of the raw
 * `train` and `stages` the file published (learning rate, adapter size and counts; passes over the data are then unknown).
 */
export function recipeOf(b) {
  if (!b) return null;
  if (b.recipe && Array.isArray(b.recipe.stages)) return b.recipe;
  const base = b.train || {};
  const stages = (b.stages || []).map((st) => {
    const t = { ...base, ...(st.train || {}) };
    const sft = num(st.sft) ?? 0;
    const prompts = num(st.groups) ?? 0;
    return { kind: sft > 0 && prompts > 0 ? "mixed" : sft > 0 ? "imitation" : "reinforcement", sft_rows: sft, prompts, rollouts: num(st.rollouts) ?? 0, learning_rate: num(t.lora_lr), passes: null, updates_per_pass: null };
  });
  const sft = sum(stages.map((x) => x.sft_rows));
  const rl = sum(stages.map((x) => x.prompts));
  const lrs = [...new Set(stages.map((x) => x.learning_rate).filter(isNum))];
  const flags = sft > 0 && rl === 0 && sft > 500 ? ["sft_only_over_500"] : [];
  return { format: b.version || "", adapter_size: num(base.rank), alpha: num(base.alpha), target_modules: base.target_modules || [], stages, sft_rows: sft, rl_prompts: rl, sft_share: sft + rl ? sft / (sft + rl) : 0, learning_rates: lrs, defaults: {}, bounds: {}, flags, derived: true };
}

function stageText(st) {
  const passes = isNum(st.passes) ? ` ×${st.passes}` : "";
  if (st.kind === "imitation") return `Imitation ${fmtInt(st.sft_rows)} rows${passes}`;
  if (st.kind === "reinforcement") return `Reinforcement ${fmtInt(st.prompts)} prompts${passes}`;
  return `Mixed ${fmtInt(st.sft_rows)} rows + ${fmtInt(st.prompts)} prompts${passes}`;
}

/** The stages in order as chips, identical consecutive stages collapsed: [{ kind, text }] */
export function stageChipList(recipe) {
  const out = [];
  for (const st of (recipe && recipe.stages) || []) {
    const text = stageText(st);
    const prev = last(out);
    if (prev && prev.text === text) prev.n += 1;
    else out.push({ kind: st.kind, text, n: 1 });
  }
  return out.map((x) => ({ kind: x.kind, text: x.n > 1 ? `${x.n} × ${x.text}` : x.text }));
}

/** The learning rate of each stage, defaults resolved: "1.5e-4", "3e-4 → 1e-5", "default (1e-5)". */
export function recipeLrText(recipe) {
  const def = recipe && recipe.defaults ? num(recipe.defaults.lora_lr) : null;
  const parts = [];
  for (const st of (recipe && recipe.stages) || []) {
    const t = isNum(st.learning_rate) ? fmtLr(st.learning_rate) : def !== null ? `default (${fmtLr(def)})` : "default";
    if (last(parts) !== t) parts.push(t);
  }
  return parts.length ? parts.join(" → ") : "n/a";
}

/**
 * A per-stage setting as text: one value when every stage shares it, else "3 → 1". A setting the file leaves unset shows
 * the published default as "1 (default)"; "n/a" only when no default is known (a recipe read from the raw file).
 */
export function stageSetting(recipe, key, defKey = null) {
  const dk = defKey || { passes: "steps", updates_per_pass: "minibatches" }[key] || key;
  const def = recipe && recipe.defaults ? num(recipe.defaults[dk]) : null;
  const vals = [];
  for (const st of (recipe && recipe.stages) || []) {
    const t = isNum(st[key]) ? fmtInt(st[key]) : def !== null ? `${fmtInt(def)} (default)` : "n/a";
    if (last(vals) !== t) vals.push(t);
  }
  return vals.length ? vals.join(" → ") : "n/a";
}

/** Adapter size and alpha as "16 / 32"; a value the file leaves unset shows the published default as "16 (default)". */
export function adapterText(recipe) {
  const one = (v, k) => (isNum(v) ? fmtInt(v) : recipe && recipe.defaults && isNum(recipe.defaults[k]) ? `${fmtInt(recipe.defaults[k])} (default)` : "n/a");
  return `${one(recipe && recipe.adapter_size, "rank")} / ${one(recipe && recipe.alpha, "alpha")}`;
}

/** The training time and weight change of the entries of one round: { n, time, step, entries }. */
export function roundTiming(core, round) {
  const row = (core.rounds || []).find((r) => r.round === round);
  const es = (core.entries || []).filter((e) => e.round === round && isNum(e.train_wall_s));
  const steps = es.map((e) => e.step_size).filter((x) => isNum(x) && x > 0);
  return { n: es.length, time: num(row?.train_time_median) ?? (es.length ? median(es.map((e) => e.train_wall_s)) : null), step: num(row?.step_size_median) ?? (steps.length ? median(steps) : null), entries: es };
}
