"""Check that the Monitor updates itself in place, without losing the reader's place.

Serves a build (default dist; DIST=dist_fixture or --root for another) with data/core.json and data/version.json from
memory: a base copy, and after ``/__mode/variant`` a variant with a new build_id and one more round (a copy of the last
round row, no crown) whose close is a new event. A harness page loads the Monitor (``?nopoll=1&theme=light``) in an
iframe, then in the headless shell:

  1. sets the reader's state on the board: switches it to every round (.bd-head .ui-seg button[data-value=all]), pins a
     round with the keyboard (arrow keys and Enter on .bd-stack), opens a row's "How it is measured" (details.ui-how) and
     the table view (details.bd-tv), turns a marker kind off (.bd-kind) and scrolls into the board;
  2. swaps in the variant and calls ``window.__awForceUpdate()``;
  3. asserts that the round kicker (a.mn-kick-link) names the new round, the board's latest round (.bd-tick.now) is the new
     one, the new round's event is listed under What changed (ol.mn-log) and the top bar says "updated"; and that the
     pinned round (#round=N in the hash, .bd-tick.pinned), the window, the open disclosures, the marker toggle and the
     scroll position survived, with no section error and no error banner;
  4. makes data/version.json fail twice and asserts the "could not reach the data, retrying" note, then restores it and
     asserts the note goes away.

Run:  python3 tools/check_live.py [--root dist]     (DIST=dist_fixture also works; exit 0 on success, 1 on failure)
"""

from __future__ import annotations

import argparse
import copy
import html
import json
import os
import re
import subprocess
import sys
import threading
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DIST = ROOT / os.environ.get("DIST", "dist")
SHELL = (Path.home() / ".cache/ms-playwright/chromium_headless_shell-1223/chrome-headless-shell-linux64/"
         "chrome-headless-shell")

HARNESS = r"""<!doctype html><meta charset="utf-8"><title>live check</title>
<style>body{margin:0}iframe{width:1400px;height:900px;border:0;display:block}pre{white-space:pre-wrap;font:12px monospace}</style>
<iframe id="f"></iframe><pre id="result">running</pre>
<script>
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
async function waitFor(fn, what, ms = 30000) {
  const t0 = Date.now();
  for (;;) {
    let v = null;
    try { v = fn(); } catch (e) { v = null; }
    if (v) return v;
    if (Date.now() - t0 > ms) throw new Error("timed out waiting for " + what);
    await sleep(100);
  }
}
const out = { ok: false, fails: [], info: {} };
const check = (cond, msg) => { if (!cond) out.fails.push(msg); };
const roundOf = (a) => (a ? Number(a.textContent.replace(/\D/g, "")) : NaN);
const key = (el, k) => el.dispatchEvent(new KeyboardEvent("keydown", { key: k, bubbles: true, cancelable: true }));
(async () => {
  try {
    const f = document.getElementById("f");
    f.src = "/index.html?nopoll=1&theme=light";
    await waitFor(() => f.contentDocument && f.contentDocument.querySelector("#round-mount a.mn-kick-link") && f.contentDocument.querySelector("#board-mount .bd-stack .bd-row[data-row]") && f.contentDocument.querySelector("#news-mount ol.mn-log"), "the Monitor to draw");
    const W = f.contentWindow, D = f.contentDocument;
    const latest = roundOf(D.querySelector("#round-mount a.mn-kick-link"));
    out.info.latest_before = latest;
    check(Number(D.querySelector("#board-mount .bd-tick.now")?.dataset.round) === latest, "the board's latest round is not the round of the kicker");

    // 1. the reader's state
    D.querySelector("#board-mount .bd-head .ui-seg button[data-value=all]").click();
    await waitFor(() => W.location.hash.includes("win=all") && f.contentDocument.querySelector("#board-mount .bd-stack"), "the board to show every round");
    await sleep(200);
    const ticks = [...D.querySelectorAll("#board-mount .bd-lane .bd-tick")].map((t) => Number(t.dataset.round)).filter((r) => r < latest);
    const R0 = ticks[ticks.length - 1]; // a round with a number on the axis, so its pinned tick shows
    out.info.pinned = R0;
    const stack = D.querySelector("#board-mount .bd-stack");
    stack.focus();
    for (let i = 0; i <= latest - R0; i++) key(stack, "ArrowLeft"); // the first press shows the latest round
    key(stack, "Enter");
    await sleep(200);
    check(W.location.hash.includes("round=" + R0) && W.location.hash.includes("win=all"), "hash after pinning round " + R0 + " is " + W.location.hash);
    check(Number(D.querySelector("#board-mount .bd-tick.pinned")?.dataset.round) === R0, "round " + R0 + " is not pinned on the axis");
    key(stack, "Escape");
    const rowHow = D.querySelector("#board-mount .bd-row[data-row] details.ui-how");
    rowHow.open = true;
    const howRow = rowHow.closest(".bd-row").dataset.row;
    const kind = D.querySelector("#board-mount .bd-kind");
    kind.click();
    const kindLabel = kind.textContent.trim();
    check(kind.getAttribute("aria-pressed") === "false", "the marker kind toggle did not turn off");
    const tv = D.querySelector("#board-mount details.bd-tv");
    tv.open = true;
    await sleep(200);
    const board = D.getElementById("board");
    W.scrollTo(0, Math.round(board.getBoundingClientRect().top + W.scrollY + 600)); // the reader is inside the board
    await sleep(300);
    const pre = { y: W.scrollY, board: board.getBoundingClientRect().top };
    out.info.pre = pre;
    check(pre.y > 500, "test setup: the page did not scroll (scrollY " + pre.y + ")");

    // 2. a new build arrives
    await fetch("/__mode/variant");
    const changed = await W.__awForceUpdate();
    await sleep(500);
    out.info.changed = changed;
    check(changed === true, "__awForceUpdate did not report a change");

    // 3. what must have happened, and what must have survived
    const D2 = f.contentDocument;
    const rn = roundOf(D2.querySelector("#round-mount a.mn-kick-link"));
    check(rn === latest + 1, "the round kicker shows round " + rn + ", expected " + (latest + 1));
    check(Number(D2.querySelector("#board-mount .bd-tick.now")?.dataset.round) === latest + 1, "the board's latest round is not the new round");
    check([...D2.querySelectorAll("#news-mount ol.mn-log li")].some((e) => e.textContent.includes("live check variant")), "the new event is not listed under What changed");
    const note = D2.getElementById("upd-note");
    check(note && /updated/.test(note.textContent), "the top bar has no 'updated' note: " + (note && note.textContent));
    check(D2.querySelectorAll(".sec-error").length === 0, "a section drew an error");
    check(D2.getElementById("error-banner").hidden, "the error banner is showing");
    check(W.location.hash.includes("round=" + R0) && W.location.hash.includes("win=all"), "hash after the update is " + W.location.hash);
    check(Number(D2.querySelector("#board-mount .bd-tick.pinned")?.dataset.round) === R0, "the pinned round did not survive");
    check(D2.querySelector("#board-mount .bd-head .ui-seg button[data-value=all]")?.getAttribute("aria-pressed") === "true", "the board went back to the last 30 rounds");
    check(D2.querySelector(`#board-mount .bd-row[data-row="${howRow}"] details.ui-how`)?.open, "the row's 'How it is measured' closed");
    check(D2.querySelector("#board-mount details.bd-tv")?.open, "the table view closed");
    const kind2 = [...D2.querySelectorAll("#board-mount .bd-kind")].find((c) => c.textContent.trim() === kindLabel);
    check(kind2 && kind2.getAttribute("aria-pressed") === "false", "the marker kind toggle was reset");
    const post = { y: W.scrollY, board: D2.getElementById("board").getBoundingClientRect().top };
    out.info.post = post;
    check(Math.abs(post.board - pre.board) <= 2, "the board moved by " + (post.board - pre.board) + " px");
    // parts above the reader may change height with the new build; what must hold is that the part being read stays put
    check(Math.abs(post.y - pre.y) <= 400, "scrollY moved from " + pre.y + " to " + post.y);

    // 4. the data goes away, then comes back
    await fetch("/__mode/fail");
    await W.__awForceUpdate();
    check(!/could not reach/.test(D2.getElementById("upd-note").textContent), "the failure note showed after one failure");
    await W.__awForceUpdate();
    await sleep(200);
    const bad = D2.getElementById("upd-note");
    check(/could not reach the data, retrying/.test(bad.textContent) && bad.classList.contains("bad"), "no failure note after two failures: " + bad.textContent);
    check(D2.querySelectorAll(".sec-error").length === 0 && D2.getElementById("error-banner").hidden, "the page broke while the data was unreachable");
    check(roundOf(D2.querySelector("#round-mount a.mn-kick-link")) === latest + 1, "the page changed while the data was unreachable");
    await fetch("/__mode/variant");
    await W.__awForceUpdate();
    await sleep(200);
    check(!/could not reach/.test(D2.getElementById("upd-note").textContent), "the failure note stayed after the data came back");
    out.ok = out.fails.length === 0;
  } catch (e) {
    out.fails.push("harness error: " + (e && e.message ? e.message : e));
  }
  document.getElementById("result").textContent = "RESULT " + JSON.stringify(out) + " END";
})();
</script>
"""


def make_variant(core: dict) -> tuple[dict, dict]:
    v = copy.deepcopy(core)
    last = max(v["rounds"], key=lambda r: r["round"])
    row = copy.deepcopy(last)
    row["round"] = last["round"] + 1
    row["opened_at"] = last["closed_at"] + 60
    row["closed_at"] = last["closed_at"] + 5000
    row["outcome"], row["crown"], row["crown_status"], row["crown_retest"], row["winner_uid"] = "null", None, None, None, None
    v["rounds"].append(row)
    m = v["meta"]
    m["latest_round"] = row["round"]
    m["latest_closed_at"] = row["closed_at"]
    m["prev_built_at"] = m["built_at"]
    m["built_at"] = m["built_at"] + 1800
    m["build_id"] = f"live-check-{m['built_at']}"
    v["events"] = [{"id": f"round:{row['round']}", "at": row["closed_at"], "seen_at": m["built_at"], "kind": "round",
                    "round": row["round"], "text": f"Round {row['round']} closed (live check variant)", "tone": "ok"},
                   *v.get("events", [])]
    ver = {"build_id": m["build_id"], "built_at": m["built_at"], "latest_round": row["round"], "last_refresh_at": m.get("last_refresh_at")}
    return v, ver


class Handler(SimpleHTTPRequestHandler):
    mode = "base"
    base: tuple[bytes, bytes] = (b"", b"")
    variant: tuple[bytes, bytes] = (b"", b"")

    def log_message(self, *args: object) -> None:
        pass

    def reply(self, code: int, body: bytes, ctype: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802
        path = self.path.split("?", 1)[0]
        cls = type(self)
        if path == "/__harness.html":
            return self.reply(200, HARNESS.encode(), "text/html; charset=utf-8")
        if path.startswith("/__mode/"):
            cls.mode = path.rsplit("/", 1)[1]
            return self.reply(200, b"ok", "text/plain")
        if path in ("/data/core.json", "/data/version.json"):
            if path.endswith("version.json") and cls.mode == "fail":
                return self.reply(503, b"unavailable", "text/plain")
            pair = cls.base if cls.mode == "base" else cls.variant
            return self.reply(200, pair[0 if path.endswith("core.json") else 1], "application/json")
        return super().do_GET()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=DIST)
    a = ap.parse_args()
    if not SHELL.exists():
        print(f"FAIL: headless shell not found at {SHELL}")
        return 1
    core = json.loads((a.root / "data" / "core.json").read_text())
    ver_path = a.root / "data" / "version.json"
    base_ver = json.loads(ver_path.read_text()) if ver_path.exists() else {
        "build_id": core["meta"].get("build_id") or f"base-{core['meta']['built_at']}", "built_at": core["meta"]["built_at"],
        "latest_round": core["meta"]["latest_round"], "last_refresh_at": core["meta"].get("last_refresh_at")}
    variant, variant_ver = make_variant(core)
    Handler.base = (json.dumps(core).encode(), json.dumps(base_ver).encode())
    Handler.variant = (json.dumps(variant).encode(), json.dumps(variant_ver).encode())
    server = ThreadingHTTPServer(("127.0.0.1", 0), partial(Handler, directory=str(a.root)))
    port = server.server_address[1]
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        out = subprocess.run(
            [str(SHELL), "--headless", "--no-sandbox", "--disable-gpu", "--window-size=1400,1000", "--virtual-time-budget=120000",
             "--dump-dom", f"http://127.0.0.1:{port}/__harness.html"],
            capture_output=True, text=True, timeout=240)
    finally:
        server.shutdown()
    m = re.search(r"RESULT (.*?) END", html.unescape(out.stdout), re.S)
    if not m:
        print("FAIL: the harness did not finish; DOM tail:\n" + out.stdout[-600:] + "\n" + out.stderr[-300:])
        return 1
    res = json.loads(m.group(1))
    print(f"info: {json.dumps(res['info'])}")
    for f in res["fails"]:
        print(f"FAIL: {f}")
    print("OK" if res["ok"] else "FAILED")
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
