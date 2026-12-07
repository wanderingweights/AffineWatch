"""Check that the pages show the whole stored text of an answer, in a real (headless) browser.

Run:  python3 tools/check_full.py [--root dist] [--chrome PATH] [--round 163] [--uid 829] [--id dapo:8337]

Serves ``--root`` (default ``dist/``) on a free port and opens two pages with the headless shell (``--dump-dom``):

  (a) the question page ``?page=question#question?id=<id>&full=1``: the full-text panel of the newest stored answer that has a
      full-text file must show the whole file: its ``data-chars`` equals the answer's ``chars`` and the stored text's length,
      and its first and last 200 characters and their checksum (``data-head``, ``data-tail``, ``data-sum``) equal the file's;
  (b) the round page of ``--round`` with ``--uid`` as the challenger and a question it gained open, its thinking shown
      (``?page=round&round=R#rv?vs=U&q=<id>&think=1``, a question whose answers of both are stored): the defending model's
      lane and the challenger's lane each count the whole thinking of the stored file ("Thinking, N characters", N worked out
      from the stored text by site/js/rich.js splitThink and cpLength under node, the code the page runs), and each draws
      at least nine tenths of it (the drawn text differs a little from the source where maths is set).

Exit status 0 when every check passes, 1 when one fails, 2 when the check cannot run (no headless shell, node or data).
The checksum is FNV-1a over the UTF-16 code units of text[:200] + "|" + text[-200:] (site/js/fulltext.js edgeSum).
"""

from __future__ import annotations

import argparse
import functools
import gzip
import http.server
import json
import re
import shutil
import subprocess
import sys
import threading
from html.parser import HTMLParser
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CHROME = Path.home() / ".cache/ms-playwright/chromium_headless_shell-1223/chrome-headless-shell-linux64/chrome-headless-shell"
RICH_JS = ROOT / "site" / "js" / "rich.js"


class CannotRun(Exception):
    pass


def qfile(qid: str) -> str:
    return qid.replace(":", "_").replace("/", "_")


def card_file(root: Path, qid: str) -> Path:
    prefix, _, rest = qid.partition(":")
    return root / "data" / "q" / prefix / (rest.replace("/", "_") + ".json")


def edge_sum(text: str) -> str:
    s = text[:200] + "|" + text[-200:]
    units = s.encode("utf-16-le")
    h = 0x811C9DC5
    for i in range(0, len(units), 2):
        h ^= units[i] | (units[i + 1] << 8)
        h = (h * 0x01000193) & 0xFFFFFFFF
    return f"{h:08x}"


def read_full(root: Path, rel: str) -> str:
    with gzip.open(root / "data" / "full" / rel, "rt", encoding="utf-8") as fh:
        return json.load(fh)["text"]


class Panels(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.panels: list[dict[str, str]] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        a = {k: (v or "") for k, v in attrs}
        if tag == "div" and "ft-panel" in a.get("class", "").split():
            self.panels.append(a)


def panels_of(dom: str) -> list[dict[str, str]]:
    p = Panels()
    p.feed(dom)
    return p.panels


class Lanes(HTMLParser):
    """Per lane of an open row (section.lx-lane, data-lane def | ch | file): the text of its "Thinking, N characters" line and
    how much text its thinking box holds."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.lanes: dict[str, dict[str, object]] = {}
        self.stack: list[tuple[str, str | None, str | None]] = []  # (tag, the lane it opens, the part of a lane it opens)

    def _where(self) -> tuple[str | None, str | None]:
        lane = next((x[1] for x in reversed(self.stack) if x[1]), None)
        part = next((x[2] for x in reversed(self.stack) if x[2]), None)
        return lane, part

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        a = {k: (v or "") for k, v in attrs}
        cls = a.get("class", "").split()
        lane = a.get("data-lane") if tag == "section" and "lx-lane" in cls else None
        if lane:
            self.lanes[lane] = {"label": "", "think": 0}
        part = "label" if "lx-fold-t" in cls else "think" if "lx-think" in cls else None
        if tag not in ("br", "img", "input", "meta", "link", "hr", "wbr"):
            self.stack.append((tag, lane, part))

    def handle_endtag(self, tag: str) -> None:
        for i in range(len(self.stack) - 1, -1, -1):
            if self.stack[i][0] == tag:
                del self.stack[i:]
                return

    def handle_data(self, data: str) -> None:
        lane, part = self._where()
        if not lane or not part:
            return
        if part == "label":
            self.lanes[lane]["label"] += data
        else:
            self.lanes[lane]["think"] += len(data.strip())


def lanes_of(dom: str) -> dict[str, dict[str, object]]:
    p = Lanes()
    p.feed(dom)
    return p.lanes


class Quiet(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *args: object) -> None:  # noqa: D102
        pass


def serve(root: Path) -> tuple[http.server.ThreadingHTTPServer, int]:
    handler = functools.partial(Quiet, directory=str(root))
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, srv.server_address[1]


def dump_dom(chrome: Path, url: str, budget_ms: int = 20000) -> str:
    cmd = [str(chrome), "--headless", "--no-sandbox", "--disable-gpu", "--window-size=1400,3000", f"--virtual-time-budget={budget_ms}", "--dump-dom", url]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=240)
    return res.stdout


def check_panel(label: str, panel: dict[str, str], text: str, want_chars: int | None) -> list[str]:
    errs: list[str] = []
    got = int(panel.get("data-chars", "-1"))
    if got != len(text):
        errs.append(f"{label}: panel shows {got} characters, the stored file has {len(text)}")
    if want_chars is not None and got != want_chars:
        errs.append(f"{label}: panel shows {got} characters, the data says {want_chars}")
    if panel.get("data-head") != text[:200]:
        errs.append(f"{label}: first 200 characters differ from the stored text")
    if panel.get("data-tail") != text[-200:]:
        errs.append(f"{label}: last 200 characters differ from the stored text")
    if panel.get("data-sum") != edge_sum(text):
        errs.append(f"{label}: checksum {panel.get('data-sum')} != {edge_sum(text)}")
    return errs


# ---------------------------------------------------------------------------------------------------------------
# (a) the question page's full-text panel


def check_question_panel(chrome: Path, port: int, root: Path, qid: str) -> list[str]:
    f = card_file(root, qid)
    if not f.exists():
        raise CannotRun(f"no card file for {qid}")
    card = json.loads(f.read_text())
    target = next((a for a in sorted(card.get("answers", []), key=lambda a: -a["round"]) if a.get("full")), None)
    if target is None:
        raise CannotRun(f"no stored answer of {qid} has a full-text file")
    text = read_full(root, target["full"].removeprefix("full/"))
    panels = panels_of(dump_dom(chrome, f"http://127.0.0.1:{port}/index.html?page=question&nopoll=1#question?id={qid}&full=1"))
    print(f"(a) question {qid}&full=1: {len(panels)} full-text panel(s); the newest answer with a full text has chars {target['chars']} "
          f"(stored {len(text)})")
    if len(panels) != 1:
        return [f"question page: expected one full-text panel, found {len(panels)}"]
    return check_panel("question page", panels[0], text, target["chars"])


# ---------------------------------------------------------------------------------------------------------------
# (b) the round page's lanes


def thinking_chars(texts: list[str]) -> list[int]:
    """cpLength of the thinking part of each text, as the page works it out (site/js/rich.js under node); 0 when there is none"""
    if shutil.which("node") is None:
        raise CannotRun("node is not installed")
    js = (f"import {{ splitThink, cpLength }} from {json.dumps(RICH_JS.as_uri())}; import {{ readFileSync }} from 'node:fs';"
          "const texts = JSON.parse(readFileSync(0, 'utf8'));"
          "console.log(JSON.stringify(texts.map((t) => { const p = splitThink(t); return p.think ? cpLength(t.slice(p.think[0], p.think[1])) : 0; })));")
    res = subprocess.run(["node", "--input-type=module", "-e", js], input=json.dumps(texts), capture_output=True, text=True, timeout=120)
    if res.returncode != 0:
        raise CannotRun(f"node failed: {res.stderr[-300:]}")
    return json.loads(res.stdout)


def pick_gained(root: Path, rnd: int, uid: int) -> tuple[str, str, str]:
    """a question of round `rnd` that `uid` passed and the defending model failed every time, with both answers stored as full
    text: (qid, the defending model's first answer, the challenger's answer)"""
    ix_path = root / "data" / "rv" / f"r{rnd:06d}.json"
    if not ix_path.exists():
        raise CannotRun(f"{ix_path} does not exist")
    ix = json.loads(ix_path.read_text())
    ch = next((c for c in ix.get("challengers", []) if c.get("uid") == uid), None)
    if ch is None:
        raise CannotRun(f"uid {uid} is not a challenger of round {rnd}")
    base = root / "data" / "full" / f"r{rnd:06d}"
    best = None
    for q in ix.get("questions", []):
        pos, d = q.get("pos"), q.get("d") or ""
        letter = ch["letters"][pos] if isinstance(pos, int) and pos < len(ch.get("letters") or "") else "-"
        if letter != "P" or not d or not set(d) <= {"F", "C"}:
            continue
        head = base / "head" / f"{qfile(q['qid'])}-0.json.gz"
        own = next((p for p in (base / f"entry-u{uid}" / f"{qfile(q['qid'])}.json.gz", base / "winner" / f"{qfile(q['qid'])}.json.gz") if p.exists()), None)
        if head.exists() and own is not None and (best is None or head.stat().st_size > best[1].stat().st_size):
            best = (q["qid"], head, own)
    if best is None:
        raise CannotRun(f"no question uid {uid} gained in round {rnd} has both answers stored")
    qid, head, own = best
    return qid, read_full(root, str(head.relative_to(root / "data" / "full"))), read_full(root, str(own.relative_to(root / "data" / "full")))


def check_lanes(chrome: Path, port: int, root: Path, rnd: int, uid: int) -> list[str]:
    qid, head_text, own_text = pick_gained(root, rnd, uid)
    want_def, want_ch = thinking_chars([head_text, own_text])
    url = f"http://127.0.0.1:{port}/index.html?page=round&round={rnd}&nopoll=1#rv?vs={uid}&q={qid}&think=1"
    lanes = lanes_of(dump_dom(chrome, url, budget_ms=30000))
    errs: list[str] = []
    for lane, want, who in (("def", want_def, "the defending model"), ("ch", want_ch, f"uid {uid}")):
        got = lanes.get(lane)
        label = str(got["label"]).strip() if got else ""
        m = re.search(r"Thinking, ([\d,]+) characters", label)
        n = int(m.group(1).replace(",", "")) if m else None
        print(f"(b) round {rnd} {qid}, {who}: the lane counts {n} characters of thinking (stored {want}), its box holds {got['think'] if got else 0}")
        if got is None:
            errs.append(f"round page: no lane for {who}")
        elif want and n != want:
            errs.append(f"round page: the lane of {who} counts {n} characters of thinking, the stored file has {want}")
        elif want and int(got["think"]) < 0.9 * want:  # drawn text differs a little from the source (maths, marks), never by a tenth
            errs.append(f"round page: the lane of {who} draws {got['think']} characters of its {want} of thinking")
    return errs


def run(root: Path, chrome: Path, rnd: int = 163, uid: int = 829, qid: str = "dapo:8337") -> list[str]:
    if not chrome.exists():
        raise CannotRun(f"headless shell not found at {chrome}")
    if not (root / "data" / "core.json").exists():
        raise CannotRun(f"{root} has no data/core.json")
    if not (root / "data" / "full" / "index.json").exists():
        raise CannotRun(f"{root}/data/full/index.json does not exist")
    srv, port = serve(root)
    try:
        return check_question_panel(chrome, port, root, qid) + check_lanes(chrome, port, root, rnd, uid)
    finally:
        srv.shutdown()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=ROOT / "dist")
    ap.add_argument("--chrome", type=Path, default=CHROME)
    ap.add_argument("--round", type=int, default=163)
    ap.add_argument("--uid", type=int, default=829)
    ap.add_argument("--id", default="dapo:8337")
    a = ap.parse_args()
    try:
        errs = run(a.root, a.chrome, a.round, a.uid, a.id)
    except CannotRun as e:
        print(f"cannot run: {e}")
        return 2
    for e in errs:
        print("FAIL", e)
    print("OK: the pages show the whole stored text" if not errs else f"{len(errs)} check(s) failed")
    return 1 if errs else 0


if __name__ == "__main__":
    sys.exit(main())
