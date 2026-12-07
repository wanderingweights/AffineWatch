// live.js - the page keeps itself current.
//
//   durSpan(ts, prefix?)        <time> that shows how long ago `ts` was ("41 min"), kept current by tickNodes()
//   runBar(ts, typicalS)        thin progress bar: time since `ts` against a typical length; kept current by tickNodes()
//   tickNodes(root?)            refresh every durSpan and runBar; main.js calls it every 30 s (no chart is drawn again)
//   startLive(opts)             poll data/version.json; when build_id changes, fetch core.json and hand it to opts.apply
//
// startLive({ loaded: () => ({ id, builtAt }), fetchCore: () => Promise<core>, apply(core), onStatus({ failing?, updatedAt? }), enabled })
//   * at start, then every 60 s, only while the tab is visible; polls at once when the tab becomes visible again
//   * data/version.json is fetched with a cache-busting query and cache: "no-store"
//   * if version.json is missing (an older build), core.json is compared instead
//   * when its `code` is not this page's own (<meta name="aw-code">, written by the build), the page reloads, once per code
//     value (sessionStorage), so a page that stays old cannot loop; never with ?nopoll=1 (enabled: false) or without the meta
//   * two failures in a row report { failing: true }; the next success reports { failing: false }
//   * window.__awForceUpdate() runs one poll now and resolves when it has been applied (used by tools/check_live.py)

import { el, fmtDur, nowSec } from "./util.js";

const POLL_MS = 60000;
const RELOADED_FOR = "aw-reloaded-for"; // sessionStorage: the page code this tab last reloaded to get

function durText(ts, now) {
  const d = Math.max(0, now - ts);
  return d < 45 ? "under a minute" : fmtDur(d);
}

export function durSpan(ts, prefix = "") {
  const t = el("time", { class: "tk", "data-ts": ts, "data-prefix": prefix });
  t.textContent = prefix + durText(ts, nowSec());
  return t;
}

export function runBar(ts, typicalS) {
  const bar = el("span", { class: "run-bar", role: "img" }, el("i", { "data-ts": ts, "data-typ": typicalS }));
  paintBar(bar.firstChild, nowSec());
  return bar;
}

function paintBar(i, now) {
  const ts = Number(i.dataset.ts);
  const typ = Number(i.dataset.typ);
  const frac = typ > 0 ? (now - ts) / typ : 0;
  i.style.width = `${Math.max(2, Math.min(100, frac * 100)).toFixed(1)}%`;
  i.parentNode.setAttribute("aria-label", typ > 0 ? `Running for ${durText(ts, now)}; a typical round takes ${fmtDur(typ)}` : "");
  i.parentNode.classList.toggle("over", frac > 1);
}

export function tickNodes(root = document) {
  const now = nowSec();
  for (const t of root.querySelectorAll("time.tk[data-ts]")) t.textContent = (t.dataset.prefix || "") + durText(Number(t.dataset.ts), now);
  for (const i of root.querySelectorAll(".run-bar > i[data-ts]")) paintBar(i, now);
}

async function getJSON(url) {
  const res = await fetch(`${url}?t=${Date.now()}`, { cache: "no-store" });
  if (res.status === 404) {
    const e = new Error(`${url} returned 404`);
    e.status = 404;
    throw e;
  }
  if (!res.ok) throw new Error(`${url} returned ${res.status}`);
  return res.json();
}

/** reload when the build serves other page code than this page's; true when it does. Once per code value: if the page is
 * still old after that reload, it stays as it is. No meta tag (site/ served as it is) or no storage: no reload. */
function reloadForCode(code) {
  const meta = document.querySelector('meta[name="aw-code"]');
  if (!code || !meta || !meta.content || meta.content === code) return false;
  try {
    if (sessionStorage.getItem(RELOADED_FOR) === code) return false;
    sessionStorage.setItem(RELOADED_FOR, code);
  } catch (e) {
    return false;
  }
  location.reload();
  return true;
}

export function startLive(o) {
  let known = o.loaded().id || "";
  let fails = 0;
  let failing = false;
  let inflight = null;
  let timer = null;

  async function check() {
    let v = null;
    try {
      v = await getJSON("data/version.json");
    } catch (e) {
      if (e.status !== 404) throw e;
    }
    if (o.enabled !== false && v && reloadForCode(String(v.code || ""))) return false;
    const id = v && v.build_id ? String(v.build_id) : null;
    if (id !== null) {
      if (id === known) return false;
      // an older core.json without a build_id: the same build when built_at agrees
      if (known === "" && v.built_at && v.built_at === o.loaded().builtAt) {
        known = id;
        return false;
      }
    }
    const core = await o.fetchCore();
    const cid = core.meta.build_id ? String(core.meta.build_id) : String(core.meta.built_at);
    if (id === null && cid === (known || String(o.loaded().builtAt))) return false;
    if (cid === known) return false;
    o.apply(core);
    known = core.meta.build_id ? cid : id ?? cid;
    return true;
  }

  function poll() {
    if (inflight) return inflight;
    inflight = (async () => {
      try {
        const changed = await check();
        fails = 0;
        if (failing) {
          failing = false;
          o.onStatus({ failing: false });
        }
        if (changed) o.onStatus({ updatedAt: nowSec() });
        return changed;
      } catch (err) {
        fails += 1;
        console.warn("live update failed", err);
        if (fails >= 2 && !failing) {
          failing = true;
          o.onStatus({ failing: true });
        }
        return false;
      } finally {
        inflight = null;
      }
    })();
    return inflight;
  }

  const visible = () => document.visibilityState !== "hidden";
  function start() {
    if (o.enabled === false || timer) return;
    timer = setInterval(() => visible() && poll(), POLL_MS);
  }
  function stop() {
    clearInterval(timer);
    timer = null;
  }
  window.__awForceUpdate = () => poll();
  if (o.enabled === false) return { poll };
  document.addEventListener("visibilitychange", () => {
    if (visible()) {
      poll();
      start();
    } else stop();
  });
  if (visible()) {
    start();
    poll(); // at once too: a page that came out of a cache with older code reloads now, not a minute later
  }
  return { poll };
}
