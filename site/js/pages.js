// pages.js - the pages of the app and the sections each one draws, in order. main.js routes between them.
//
// A page is chosen by ?page=<id> (default monitor). A section is { id, title?, render }: render(mount, core, ctx) is idempotent
// and clears `mount` itself (main.js calls it again on theme change, on resize and when new data arrives); with no `title` the
// shell draws no heading for it (the section draws its own). The section id is also the element id, the ?only= value and the
// target of ctx.scrollTo(). To change what a section draws, edit its module; this file only says where it lives.

import { renderRound, renderAnswers, renderNews } from "./monitor.js";
import { render as board } from "./board.js";
import { render as exploits } from "./exploits.js";
import { render as testpool } from "./testpool.js";
import { render as progress } from "./progress.js";
import { renderRounds } from "./rounds.js";
import { renderTop, renderView } from "./roundview.js";
import { render as question } from "./question.js";

// label: the page's name in the top bar; parent: the top-bar page marked while a record page is open
export const PAGES = {
  monitor: { label: "Monitor", sections: [{ id: "round", render: renderRound }, { id: "answers", render: renderAnswers }, { id: "news", render: renderNews }, { id: "board", render: board }] },
  exploits: { label: "Exploits", sections: [{ id: "exploits", render: exploits }] },
  test: { label: "Test and pool", sections: [{ id: "testpool", render: testpool }] },
  progress: { label: "Progress", sections: [{ id: "progress", render: progress }] },
  rounds: { label: "Rounds", sections: [{ id: "rounds", render: renderRounds }] },
  round: { label: "Round", parent: "rounds", record: true, sections: [{ id: "roundtop", render: renderTop }, { id: "roundview", render: renderView }] },
  question: { label: "Question", parent: "rounds", record: true, sections: [{ id: "question", render: question }] },
};

export const DEFAULT_PAGE = "monitor";

/** the pages in the top bar, in order */
export const NAV = ["monitor", "exploits", "test", "progress", "rounds"];

/** old section ids (older links, tools, tests) -> the section that now holds what they showed */
export const ALIASES = {
  now: "round",
  status: "round",
  "over-time": "board",
  integrity: "exploits",
  training: "exploits",
  pool: "testpool",
  grader: "testpool",
  crowns: "progress",
  findings: "progress",
  roundrec: "roundtop",
  roundfile: "roundview", // the crowned file and the pool changes are a fold-out of the round page now
  rv: "roundview",
  examples: "roundview", // the old Examples browser and Entry view: the round page's questions are what they showed
  entry: "roundview",
};

/** the record pages keep their state in the hash: #rv?... (the round page's view) and #question?.... Old #entry?... and
 *  #examples?... links lead to the round page's view (main.js, rvdata.js legacyView). */
export const RECORD_SECTIONS = ["roundview", "question"];

export function resolveSection(id) {
  return ALIASES[id] || id;
}

/** the page that draws a section (after aliases), or null */
export function pageOfSection(id) {
  const sid = resolveSection(id);
  for (const [pid, p] of Object.entries(PAGES)) if (p.sections.some((s) => s.id === sid)) return pid;
  return null;
}

export function findSection(id) {
  const sid = resolveSection(id);
  for (const p of Object.values(PAGES)) {
    const s = p.sections.find((x) => x.id === sid);
    if (s) return s;
  }
  return null;
}

export function allSectionIds() {
  return Object.values(PAGES).flatMap((p) => p.sections.map((s) => s.id));
}
