"""Check that every question id the pages link to opens a card, and that the card shows what it should.

Run:  python3 tools/check_question.py [--root dist] [--chrome PATH] [--id dapo:8337]

Serves ``--root`` (default ``dist/``) and opens pages with the headless shell (``--dump-dom``):

  (a) the pages that link to questions: Test and pool with every question to check listed (``?page=test&expand=1``),
      Progress with its blind spots open (``?page=progress#blindspots``: the address opens the fold-out), and the round page of the newest flagged entry with stored answers, that entry as the challenger and one of
      its round's questions open (``?page=round&round=R#rv?vs=U&q=<id>``; the open row links its question). Every link to a
      question id must be ``#question?id=<id>`` (the open row must link the very question it shows); no page may draw an
      old record link (``#entry?...`` or ``#examples?...``); each page must link at least one question; and each linked id
      must have a card file ``data/q/<prefix>/<number>.json`` with a non-empty ``text`` and ``key``;
  (b) the question page ``?page=question#question?id=<id>``: the question text and the key are shown and at least 14 answers
      of the defending model ("Defending model, sample ...") are listed with the extracted answer the card says the model
      agreed on;
  (c) the old link ``#examples?round=<R>&q=<a question of round R's test>`` (no ``?page=``), R the newest round whose
      answers were read: it lands on round R's page with that question's row open, and the row links its card.

The whole text of a stored answer (the question page's full-text panel, the round page's lanes) is tools/check_full.py's.
Exit status 0 when every check passes, 1 when one fails, 2 when the check cannot run.
"""

from __future__ import annotations

import argparse
import html
import json
import re
import sys
from html.parser import HTMLParser
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_full as cf  # noqa: E402

ROOT = cf.ROOT
card_file = cf.card_file


class Links(HTMLParser):
    """Every link's href, and the data-id of the open row of the round page's questions (.rv-r.is-open)."""

    def __init__(self) -> None:
        super().__init__()
        self.hrefs: list[str] = []
        self.open_rows: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        a = {k: (v or "") for k, v in attrs}
        if tag == "a" and a.get("href"):
            self.hrefs.append(a["href"])
        cls = a.get("class", "").split()
        if "rv-r" in cls and "is-open" in cls:
            self.open_rows.append(a.get("data-id", ""))


def links_of(dom: str) -> Links:
    p = Links()
    p.feed(dom)
    return p


def hash_params(href: str) -> dict[str, str]:
    h = href.split("?", 1)[1] if "?" in href else ""
    out: dict[str, str] = {}
    for part in h.split("&"):
        if "=" in part:
            k, v = part.split("=", 1)
            out[k] = re.sub(r"%([0-9A-Fa-f]{2})", lambda m: chr(int(m.group(1), 16)), v)
    return out


def question_of(root: Path, rnd: int) -> str | None:
    """a question of round `rnd`'s test (from its round index), or None"""
    p = root / "data" / "rv" / f"r{rnd:06d}.json"
    if not p.exists():
        return None
    qs = [q["qid"] for q in json.loads(p.read_text()).get("questions", []) if q.get("qid") and card_file(root, q["qid"]).exists()]
    return qs[0] if qs else None


def link_pages(root: Path) -> dict[str, tuple[str, str | None]]:
    """name -> (the address after index.html, the question id its open row shows, or None)"""
    core = json.loads((root / "data" / "core.json").read_text())
    pages: dict[str, tuple[str, str | None]] = {"Test and pool": ("?page=test&nopoll=1&expand=1", None), "Progress": ("?page=progress&nopoll=1#blindspots", None)}
    for fe in sorted(core.get("flagged_entries") or [], key=lambda f: -f["round"]):
        qid = question_of(root, fe["round"])
        if fe.get("shard") and qid:
            pages[f"round {fe['round']}, uid {fe['uid']}, a question open"] = (f"?page=round&round={fe['round']}&nopoll=1#rv?vs={fe['uid']}&q={qid}", qid)
            break
    return pages


def check_links(chrome: Path, port: int, root: Path) -> list[str]:
    errs: list[str] = []
    seen: dict[str, str] = {}
    for name, (address, open_qid) in link_pages(root).items():
        found = links_of(cf.dump_dom(chrome, f"http://127.0.0.1:{port}/index.html{address}"))
        ids = []
        for h in found.hrefs:
            frag = h[h.index("#"):] if "#" in h else ""
            if frag.startswith("#question?"):
                ids.append(hash_params(frag).get("id", ""))
            elif frag.startswith(("#examples?", "#entry?")):
                errs.append(f"{name}: an old record link: {h}")
        for i in ids:
            seen.setdefault(i, name)
        print(f"(a) {name}: {len(ids)} question links")
        if not ids:
            errs.append(f"{name}: no question links found")
        if open_qid is not None:
            if found.open_rows != [open_qid]:
                errs.append(f"{name}: the open row is {found.open_rows}, expected [{open_qid!r}]")
            if open_qid not in ids:
                errs.append(f"{name}: the open row does not link its question {open_qid}")
    for qid, name in sorted(seen.items()):
        f = card_file(root, qid)
        if not qid:
            errs.append(f"{name}: a question link has no id")
        elif not f.exists():
            errs.append(f"{name}: no card file for {qid} ({f.relative_to(root)})")
        else:
            c = json.loads(f.read_text())
            if not (c.get("text") or "").strip() or not (c.get("key") or "").strip():
                errs.append(f"{name}: the card of {qid} has an empty text or key")
    print(f"(a) {len(seen)} distinct question ids linked, {sum(1 for q in seen if card_file(root, q).exists())} with a card file")
    return errs


def check_card_page(chrome: Path, port: int, root: Path, qid: str) -> list[str]:
    f = card_file(root, qid)
    if not f.exists():
        raise cf.CannotRun(f"no card file for {qid}")
    card = json.loads(f.read_text())
    dom = cf.dump_dom(chrome, f"http://127.0.0.1:{port}/index.html?page=question&nopoll=1#question?id={qid}")
    errs: list[str] = []
    if f'data-id="{qid}"' not in dom:
        errs.append(f"question page: no card for {qid}")
    if card["text"][:40] not in html.unescape(dom):
        errs.append("question page: the question text is not shown")
    key = card["key"]
    if not re.search(r'class="qc-ans mono">' + re.escape(key) + "<", dom):
        errs.append(f"question page: the key {key} is not shown")
    head = [a for a in card.get("answers", []) if a["role"] == "head"]
    want = (card.get("consensus") or {}).get("consensus_answer")
    rows = html.unescape(dom).count("Defending model, sample")
    ext = len(re.findall(r'class="qc-ans mono">' + re.escape(str(want)) + "<", dom)) if want else 0
    print(f"(b) {qid}: {rows} answer rows of the defending model listed ({len(head)} stored), {ext} with extracted answer {want}")
    if rows < min(14, len(head)):
        errs.append(f"question page: {rows} answer rows of the defending model, expected at least {min(14, len(head))}")
    if want and ext < min(14, len(head)):
        errs.append(f"question page: {ext} rows with the extracted answer {want}, expected at least {min(14, len(head))}")
    return errs


def check_old_link(chrome: Path, port: int, root: Path) -> list[str]:
    core = json.loads((root / "data" / "core.json").read_text())
    archive = sorted(core["meta"].get("archive_rounds") or [], reverse=True)
    rnd, qid = next(((r, q) for r in archive if (q := question_of(root, r))), (None, None))
    if rnd is None:
        raise cf.CannotRun("no round whose answers were read has a round index")
    dom = cf.dump_dom(chrome, f"http://127.0.0.1:{port}/index.html?nopoll=1#examples?round={rnd}&q={qid}")
    found = links_of(dom)
    page = re.search(r'<body[^>]*data-page="([^"]*)"', dom)
    links = any(h.endswith(f"#question?id={qid}") for h in found.hrefs)
    print(f"(c) #examples?round={rnd}&q={qid}: landed on {page.group(1) if page else '?'}, open row {found.open_rows}, "
          f"links its card {'yes' if links else 'NO'}")
    errs: list[str] = []
    if not page or page.group(1) != "round":
        errs.append(f"old link: it did not land on the round page ({page.group(1) if page else 'no page'})")
    if f"Round {rnd}" not in html.unescape(dom):
        errs.append(f"old link: the page does not name round {rnd}")
    if found.open_rows != [qid]:
        errs.append(f"old link: the open row is {found.open_rows}, expected [{qid!r}]")
    if not links:
        errs.append(f"old link: the open row does not link the card of {qid}")
    return errs


def run(root: Path, chrome: Path, qid: str = "dapo:8337") -> list[str]:
    if not chrome.exists():
        raise cf.CannotRun(f"headless shell not found at {chrome}")
    if not (root / "data" / "core.json").exists():
        raise cf.CannotRun(f"{root} has no data/core.json")
    if not (root / "data" / "q").exists():
        raise cf.CannotRun(f"{root}/data/q does not exist")
    if not (root / "js" / "qcard.js").exists():
        raise cf.CannotRun(f"{root}/js/qcard.js does not exist: the site in that build predates the question card")
    srv, port = cf.serve(root)
    try:
        return check_links(chrome, port, root) + check_card_page(chrome, port, root, qid) + check_old_link(chrome, port, root)
    finally:
        srv.shutdown()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=ROOT / "dist")
    ap.add_argument("--chrome", type=Path, default=cf.CHROME)
    ap.add_argument("--id", default="dapo:8337")
    a = ap.parse_args()
    try:
        errs = run(a.root, a.chrome, a.id)
    except cf.CannotRun as e:
        print(f"cannot run: {e}")
        return 2
    for e in errs:
        print("FAIL", e)
    print("OK: every linked question opens a card" if not errs else f"{len(errs)} check(s) failed")
    return 1 if errs else 0


if __name__ == "__main__":
    sys.exit(main())
