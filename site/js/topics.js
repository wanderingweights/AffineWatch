// topics.js - the short topic list of every chart that draws topics over time: the four large topics and one
// "Other topics" group, with the reader's choice to see all of them. Pure but for the stored choice; no DOM.
//
//   MAIN_TOPICS                 the topics always drawn on their own
//   OTHER, OTHER_LABEL          the id and name of the group that stands for every other topic
//   topicsAll()                 the reader's choice, kept in this browser: true = all topics; false (the default) = the short list
//   rememberTopics(all)         store it (call only from the reader's own click)
//   TOPIC_SWITCH                the two options of the switch every such chart shows, for ui.seg: [{ id, value, label }, ...]
//   topicIds(order, all)        the ids to draw, in the data's order: all of `order`, or its main topics and then OTHER
//   otherTopics(order)          the topics OTHER stands for
//   topicName(id, labels)       the name to show: labels[id], or OTHER_LABEL
//   foldCounts(map, order, all) { id: number } for topicIds(order, all): a main topic keeps its number, OTHER is the sum
//                               of the others; a topic missing from `map` counts as 0. Fold counts, then take shares.
//   foldNets(map, order, all)   the same for groups that carry { n, net, se }: n and net add up; se is the root of the
//                               summed squares (the groups share no question), null when any part has none
//   otherNote(order, labels)    "Other topics: probability and statistics, calculus and analysis, ..." for a caption

export const MAIN_TOPICS = ["combinatorics", "geometry", "algebra", "number_theory"];
export const OTHER = "other";
export const OTHER_LABEL = "Other topics";
export const TOPICS_KEY = "aw-topics-all"; // localStorage: "all" | "short"
export const TOPIC_SWITCH = [
  { id: "short", value: "short", label: "Main topics" }, // `value` is what ui.seg reads; `id` is the stored word
  { id: "all", value: "all", label: "All topics" },
];

const isNum = (v) => typeof v === "number" && Number.isFinite(v);
const arr = (v) => (Array.isArray(v) ? v : []);
const obj = (v) => (v && typeof v === "object" && !Array.isArray(v) ? v : {});

export function topicsAll() {
  try {
    return localStorage.getItem(TOPICS_KEY) === "all";
  } catch (e) {
    return false;
  }
}

export function rememberTopics(all) {
  try {
    localStorage.setItem(TOPICS_KEY, all ? "all" : "short");
  } catch (e) {
    /* the choice then lasts for this page only */
  }
}

export function otherTopics(order) {
  return arr(order).filter((t) => !MAIN_TOPICS.includes(t));
}

export function topicIds(order, all) {
  const ids = arr(order);
  if (all) return ids.slice();
  const main = ids.filter((t) => MAIN_TOPICS.includes(t));
  return otherTopics(ids).length ? [...main, OTHER] : main;
}

export function topicName(id, labels) {
  if (id === OTHER) return OTHER_LABEL;
  const name = obj(labels)[id];
  return typeof name === "string" && name ? name : String(id);
}

export function foldCounts(map, order, all) {
  const m = obj(map);
  const out = {};
  for (const id of topicIds(order, all)) {
    if (id === OTHER) out[id] = otherTopics(order).reduce((s, t) => s + (isNum(m[t]) ? m[t] : 0), 0);
    else out[id] = isNum(m[id]) ? m[id] : 0;
  }
  return out;
}

export function foldNets(map, order, all) {
  const m = obj(map);
  const out = {};
  for (const id of topicIds(order, all)) {
    if (id !== OTHER) {
      if (m[id]) out[id] = m[id];
      continue;
    }
    const parts = otherTopics(order).map((t) => m[t]).filter(Boolean);
    if (!parts.length) continue;
    const nets = parts.map((p) => p.net);
    const ses = parts.map((p) => p.se);
    out[id] = {
      n: parts.reduce((s, p) => s + (isNum(p.n) ? p.n : 0), 0),
      net: nets.every(isNum) ? nets.reduce((s, x) => s + x, 0) : null,
      se: ses.every(isNum) ? Math.sqrt(ses.reduce((s, x) => s + x * x, 0)) : null,
    };
  }
  return out;
}

export function otherNote(order, labels) {
  const names = otherTopics(order).map((t) => topicName(t, labels).toLowerCase());
  return names.length ? `${OTHER_LABEL}: ${names.join(", ")}.` : "";
}
