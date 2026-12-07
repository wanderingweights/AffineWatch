"""The question's record in a real (headless) browser: who answered, whether any model has reached the key, the judges'
ruling and the topic.

Opens question pages on the real build (dist/) and on the fixture (dist_fixture/, which holds a question of every kind of
ruling) and reads the DOM:

  * who answered: every answer is named the way roles.js names it ("Defending model, sample 1 of 2", "Winner uid 702", "Entry
    uid 243") with the marker of ui.roleTag (grey rule: the defending model; blue rule: a winner or an entry); the strip of
    rounds has its key line; nothing on the card says "current model" or "crowned model"; the rounds of the answers and of the
    reach line link to the round page with the question open (?page=round&round=N#rv?...q=<id>), an entry's with `vs`;
  * an answer's status words come from one place: a pass whose answer differs from the key says so and never "matches the key"
    beside it; the pipeline's own flag words ("clear false pass") are not shown;
  * where the model disagrees with the key: the sentence, the reach line (how many answers reached the key and up to three
    links to the rounds that did, or "No model has reached the key in N answers."), and the judges' ruling in the words of
    readings.js keyRuling, with the judges' own answers: a wrong key and an unclear question both judges found carry the "Open
    problem" mark while the question is in use; a blind spot (the key is right), judges who disagree and a question nobody has
    ruled on ("Not checked yet.") carry no state mark; a check made because the model keeps failing the question is worded so;
    the rolling audit's ruling is shown on a question the model agrees with the key on;
  * the topic: a fact row for a tagged question, none for an untagged one;
  * the text classifier's two quiet lines (synthetic cards: the real builds hold none yet): its screen of the wording, the flags at
    or above the threshold first in ink with their probabilities and the others dimmed, or "no flag"; its reading of one failing
    answer, with the cause in Progress's words, the probability and a link to the round; no state mark, no colour, no product name;
    a judges' ruling on the same card stays in its own section; a card without the fields reads as before;
  * every model's attempts (synthetic cards): one quiet row "Attempts by any model", "3 of 22 passed · first passed in round N by Entry
    uid 243" with the round linked to its page and the role named as elsewhere on the card, a title giving the window; none without
    its counts;
  * no sideways scroll at 400 px.

The tests that read the real builds hold on any well-formed build: they read a copy of core.json taken once, work out what a card
shows the way the page does (the newest ruling of the judges' summary and of the card's own verdict), and skip when the data in front
of them has nothing to check; the cases that need a particular kind of question (unruled, every form of the reach line) are
synthetic cards.

Every expectation is worked out from the card file and core.json of the build, so it holds for the real data as it changes.
Set QCARD2_SITE to a folder with the site sources (index.html, styles.css, css/, js/, vendor/) to run them over the build's data
before dist/ has been rebuilt from site/.
"""

from __future__ import annotations

import json
import os
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import quote, unquote

import pytest

from tests.test_pages_dom import BUILDS, SHELL, Node, Page, Served, built, card_file, dump, dump_all, load_core

pytestmark = pytest.mark.skipif(not SHELL.exists(), reason="headless shell not installed")

SITE_ENV = "QCARD2_SITE"
KEY_LINE = "Each mark is one answer of the defending model of that round; the last, set apart, is that round's winner."
JUDGES_NOTE = "Two LLM judges rule independently; a ruling counts when both agree."
FAILURE_WHY = "The judges checked this key because the model keeps failing the question."
UNCLEAR = {"ill_posed": "ill-posed", "needs_figure": "needs a figure", "multiple_answers": "several valid answers"}
VERDICT = {  # a judge's own verdict in plain words
    "wrong_key": "wrong key", "model_wrong": "key right, model wrong", "both_wrong": "key and model both wrong",
    "ill_posed": "ill-posed", "needs_figure": "needs a figure", "key_ok": "key right, same answer in another form",
    "ok": "sound", "multiple_answers": "several valid answers", "partial_key": "key covers part of the answer",
}
QUALITY = {"needs_figure": "needs a figure", "ambiguous": "ambiguous wording"}
ROUND_LINK = re.compile(r"^\?page=round&round=(\d+)(?:&[^#]*)?#rv\?.*$")
MEASURE = """<!doctype html><meta charset="utf-8"><body style="margin:0"><pre id="out">wait</pre>
<script>
const q = new URLSearchParams(location.search);
const w = Number(q.get("w") || 400), u = q.get("u");
const f = document.createElement("iframe");
f.style.cssText = `width:${w}px;height:3000px;border:0`;
f.src = u;
document.body.append(f);
setTimeout(() => {
  const d = f.contentDocument;
  document.getElementById("out").textContent = `SCROLLW ${d.documentElement.scrollWidth} of ${w}\\nSECERR ${d.querySelectorAll(".sec-error").length}\\nCARDS ${d.querySelectorAll(".qc[data-id]").length}`;
}, 6000);
</script>
"""


# ---------------------------------------------------------------------------------------------------------------
# the builds, served; the DOM


def compose(build_root: Path, into: Path, site_root: Path | None = None) -> Path:
    """The folder to serve: the site (QCARD2_SITE's sources, else `site_root`'s, else the build's own) over the build's data, and
    the page that measures a page's width."""
    src = Path(os.environ[SITE_ENV]) if os.environ.get(SITE_ENV) else site_root or build_root
    into.mkdir(parents=True, exist_ok=True)
    for entry in src.iterdir():
        if entry.name != "data":
            (into / entry.name).symlink_to(entry.resolve())
    (into / "data").symlink_to((build_root / "data").resolve())
    (into / "_qc_measure.html").write_text(MEASURE, "utf-8")
    return into


def synthetic_root(root: Path, into: Path, cards: dict[str, dict], patch=None) -> Path:
    """A folder whose data/ is the build's (every file linked) plus extra question cards, with core.json patched by `patch(core)`:
    for questions the real builds do not hold (every card id here has a prefix of its own, so nothing real is shadowed)."""
    src = root / "data"
    (into / "data" / "q").mkdir(parents=True)
    for e in src.iterdir():
        if e.name not in ("core.json", "q"):
            (into / "data" / e.name).symlink_to(e.resolve())
    for e in (src / "q").iterdir():
        (into / "data" / "q" / e.name).symlink_to(e.resolve())
    core = load_core(root)
    if patch:
        patch(core)
    (into / "data" / "core.json").write_text(json.dumps(core), "utf-8")
    for qid, card in cards.items():
        prefix, _, rest = qid.partition(":")
        folder = into / "data" / "q" / prefix
        folder.mkdir(exist_ok=True)
        (folder / f"{rest}.json").write_text(json.dumps(card), "utf-8")
    return into


@dataclass
class Build:
    name: str
    root: Path
    server: Served
    core: dict
    pages: dict[str, Page] = field(default_factory=dict)
    cards: dict[str, dict] = field(default_factory=dict)

    def card(self, qid: str) -> dict:
        if qid not in self.cards:
            self.cards[qid] = json.loads(card_file(self.root, qid).read_text("utf-8"))
        return self.cards[qid]

    def consensus(self, qid: str) -> dict | None:
        """The row the card draws "where the model disagrees with the key" from: its own, else the build's list (the card files
        are written by a step of their own and can be older than core.json)."""
        return self.card(qid).get("consensus") or next((r for r in self.core.get("consensus_wrong") or [] if r["qid"] == qid), None)

    def url(self, qid: str) -> str:
        return self.server.url("?page=question&nopoll=1&theme=light", f"#question?id={qid}")

    def load(self, qids: list[str]) -> None:
        """Dump the question pages not dumped yet, together."""
        todo = [q for q in dict.fromkeys(qids) if q not in self.pages]
        self.pages.update(dump_all({q: self.url(q) for q in todo}))

    def page(self, qid: str) -> Page:
        self.load([qid])
        return self.pages[qid]

    def measure(self, qids: list[str], width: int = 400) -> dict[str, str]:
        """The measuring page's reading of each question page at `width` px (the page is in an iframe of that width)."""
        base = self.server.url("").removesuffix("index.html") + "_qc_measure.html"
        urls = {q: f"{base}?w={width}&u={quote(f'/index.html?page=question&nopoll=1&theme=light#question?id={q}', safe='')}" for q in qids}
        with ThreadPoolExecutor(max_workers=4) as ex:
            return dict(zip(urls, (p.dom for p in ex.map(lambda u: dump(u, budget_ms=12000), urls.values()))))


def frozen_build(name: str, into: Path) -> Build:
    """A build served with its core.json copied once (the test and the page read the same one while others rewrite dist/); every
    other data file is linked."""
    root = built(name)
    sroot = synthetic_root(root, into, {})
    return Build(name, sroot, Served(compose(sroot, sroot / "site", site_root=root)), load_core(sroot))


@pytest.fixture(scope="module", params=BUILDS)
def build(request, tmp_path_factory):
    b = frozen_build(request.param, tmp_path_factory.mktemp(request.param))
    with b.server:
        yield b


def has(node: Node, name: str) -> list[Node]:
    return node.find(lambda n: name in n.classes)


def card_node(page: Page, qid: str) -> Node:
    node = page.root.first(lambda n: n.attrs.get("data-id") == qid)
    assert node is not None, f"{qid}: no card drawn on {page.url}"
    return node


def squash(s: str) -> str:
    return " ".join(s.split())


# ---------------------------------------------------------------------------------------------------------------
# what a card should say, from the build's data


def rulings(core: dict) -> tuple[list[dict], list[dict]]:
    j = core.get("judge") or {}
    return list(j.get("suspects") or []), list(j.get("audit_recent") or [])


def ruling_of(b: Build, qid: str) -> dict | None:
    """The ruling on a suspect key the card shows (qcard.js rulingsOf): the newest of the build's list and the card's own verdict,
    which can differ while the judges' summary or the card files are being rewritten."""
    own = b.card(qid).get("llm_verdict") if card_file(b.root, qid).exists() else None
    found = [v for v in rulings(b.core)[0] if v["qid"] == qid]
    if own and (own.get("task") or "audit") == "suspect":
        found.append(own)
    return max(found, key=lambda v: v.get("judged_at") or 0, default=None)


def audit_ruling_of(b: Build, qid: str) -> dict | None:
    """The rolling audit's ruling the card shows: only when no ruling on a suspect key stands"""
    if ruling_of(b, qid) is not None:
        return None
    own = b.card(qid).get("llm_verdict") if card_file(b.root, qid).exists() else None
    found = [v for v in rulings(b.core)[1] if v["qid"] == qid]
    if own and (own.get("task") or "audit") == "audit":
        found.append(own)
    return max(found, key=lambda v: v.get("judged_at") or 0, default=None)


def question_ruled(b: Build, qid: str) -> bool:
    """Has any ruling of the judges (on its key, in the audit, in a screen check) been made on this question?"""
    j = b.core.get("judge") or {}
    lists = [j.get(k) or [] for k in ("suspects", "audit_recent", "audit_faults", "screen_checks")]
    return bool(b.card(qid).get("llm_verdict")) or any(v.get("qid") == qid for lst in lists for v in lst)


def list_of(v: dict) -> str:
    """The list a ruling puts its question in (readings.js rulingList)."""
    if v.get("key_ruling") == "key_right":
        return "blind"
    if v.get("status") == "agreed" and v.get("key_ruling") == "key_wrong":
        return "wrong"
    if v.get("status") == "agreed" and v.get("key_ruling") == "unclear":
        return "unclear"
    return "unsettled"


def label_of(v: dict) -> str:
    """readings.js keyRuling's label, with who ruled, as the card words it."""
    kind = list_of(v)
    if kind == "wrong":
        return "Wrong key (both judges)"
    if kind == "unclear":
        return f"Unclear question: {UNCLEAR[v['verdict']]} (both judges)" if v["verdict"] in UNCLEAR else "Unclear question (both judges)"
    if kind == "unsettled":
        return "Judges disagree" if v["status"] == "disputed" or v["verdict"] == "disputed" else "One judge only"
    return "Model blind spot: the key is right Checked by " + ("both judges" if v["status"] == "agreed" else "one judge")


def audit_label_of(v: dict) -> str:
    if v["status"] == "disputed" or v["verdict"] == "disputed":
        return "Audit: judges disagree"
    if v["verdict"] == "ok":
        return "Audit: sound"
    return f"Audit: broken (both judges): {VERDICT[v['verdict']]}"


@dataclass
class Picks:
    """question ids by what the card should show"""

    by_kind: dict[str, str] = field(default_factory=dict)

    def __getitem__(self, k: str) -> str | None:
        return self.by_kind.get(k)


def picks(b: Build) -> Picks:
    suspects, audits = rulings(b.core)
    cw = {r["qid"] for r in b.core.get("consensus_wrong") or []}
    p = Picks()

    def first(kind: str, rows: list[dict], pred, shown=ruling_of) -> None:
        for qid in sorted({v["qid"] for v in rows}):
            v = shown(b, qid) if card_file(b.root, qid).exists() else None
            if v is not None and pred(v, b.card(qid)):
                p.by_kind[kind] = qid
                return

    use = lambda c: c["state"] == "in use"  # noqa: E731
    first("wrong", suspects, lambda v, c: list_of(v) == "wrong" and use(c) and v["qid"] in cw)
    first("wrong_out", suspects, lambda v, c: list_of(v) == "wrong" and not use(c))
    first("unclear", suspects, lambda v, c: list_of(v) == "unclear" and use(c) and v["qid"] in cw)
    first("unsettled", suspects, lambda v, c: list_of(v) == "unsettled" and v["a"] and v["b"] and v["qid"] in cw)
    first("blind", suspects, lambda v, c: list_of(v) == "blind" and v["status"] == "single" and v["qid"] in cw and v["verdict"] != "key_ok")
    first("blind_both", suspects, lambda v, c: list_of(v) == "blind" and v["status"] == "agreed")
    first("key_ok", suspects, lambda v, c: v["verdict"] == "key_ok" and v["qid"] in cw)
    first("failure", suspects, lambda v, c: v.get("origin") == "failure" and b.consensus(v["qid"]) is None)
    first("audit_ok", audits, lambda v, c: v["verdict"] == "ok" and b.consensus(v["qid"]) is None, audit_ruling_of)
    first("audit_broken", audits, lambda v, c: v.get("broken") is True and b.consensus(v["qid"]) is None, audit_ruling_of)
    first("audit_disputed", audits, lambda v, c: v["verdict"] == "disputed" and b.consensus(v["qid"]) is None, audit_ruling_of)
    pending = sorted(q for q in cw if card_file(b.root, q).exists() and ruling_of(b, q) is None)
    if pending:
        p.by_kind["pending"] = pending[0]
    return p


# ---------------------------------------------------------------------------------------------------------------
# the tests


def test_every_card_draws_cleanly(build: Build) -> None:
    p = picks(build)
    ids = list(p.by_kind.values())
    if not ids:
        pytest.skip("the build has no question with a ruling")
    build.load(ids)
    errs = []
    for q in ids:
        page = build.page(q)
        errs += [f"{q}: {e}" for e in page.errors()]
        card_node(page, q)
    assert not errs, "\n".join(errs)


def test_a_ruling_shows_its_label_its_mark_and_the_judges_answers(build: Build) -> None:
    suspects, _ = rulings(build.core)
    if not suspects:
        pytest.skip("the build has no ruling of the judges on a key")
    p = picks(build)
    checked = 0
    errs = []
    for kind in ("wrong", "wrong_out", "unclear", "unsettled", "blind", "blind_both", "key_ok"):
        qid = p[kind]
        if qid is None:
            continue
        checked += 1
        v, c = ruling_of(build, qid), build.card(qid)
        card = card_node(build.page(qid), qid)
        block = card.first(lambda n: n.attrs.get("data-ruling") is not None)
        if block is None:
            errs.append(f"{kind} {qid}: no ruling shown")
            continue
        want_list = list_of(v)
        if block.attrs["data-ruling"] != want_list:
            errs.append(f"{kind} {qid}: shows the list {block.attrs['data-ruling']!r}, expected {want_list!r}")
        head = block.first(lambda n: "qc-ruling-h" in n.classes)
        text = squash(head.text()) if head else ""
        want = label_of(v)
        if want.startswith("One judge only"):
            ok = text.startswith("One judge only")
        else:
            ok = want in text
        if not ok:
            errs.append(f"{kind} {qid}: the headline says {text!r}, expected {want!r}")
        # the mark: only a wrong key or an unclear question both judges found, and only while the question is in use
        marks = [n.attrs.get("data-state") for n in has(block, "ui-state")]
        fault = want_list in ("wrong", "unclear")
        if fault and c["state"] == "in use":
            if marks != ["open"]:
                errs.append(f"{kind} {qid}: marks {marks}, expected the one Open problem")
            if "Open problem" not in block.text():
                errs.append(f"{kind} {qid}: the mark has no words")
        elif marks:
            errs.append(f"{kind} {qid}: carries the state mark(s) {marks} but is not a fault of a question in use")
        if fault and c["state"] != "in use" and "not in the pool now" not in text:
            errs.append(f"{kind} {qid}: a ruling on a question out of the pool does not say so: {text!r}")
        # the judges' own answers (each shown as the judge gave it)
        body = squash(block.text())
        for name, op in (("Judge A", v.get("a")), ("Judge B", v.get("b"))):
            if not op or not op.get("answer"):
                continue
            if name not in body or squash(op["answer"]) not in body:
                errs.append(f"{kind} {qid}: {name}'s answer {op['answer'][:40]!r} is not shown")
        if list_of(v) == "unsettled":
            for op in (v["a"], v["b"]):
                if VERDICT.get(op["verdict"], op["verdict"]) not in body:
                    errs.append(f"{kind} {qid}: a judge's verdict {op['verdict']!r} is not shown in words")
        if not any(squash(n.text()) == JUDGES_NOTE for n in has(card, "qc-judge-note")):
            errs.append(f"{kind} {qid}: the note on who the judges are is missing")
        if len(has(card, "qc-judge-note")) != 1:
            errs.append(f"{kind} {qid}: the note on who the judges are is shown {len(has(card, 'qc-judge-note'))} times")
        # a blind spot is a good question: the card's own words (not the judges' free text) never call it a fault
        if want_list == "blind":
            keycheck = card.first(lambda n: "qc-keycheck" in n.classes)
            ours = squash(" ".join(n.text() for n in [head, *has(keycheck, "qc-consensus"), *has(keycheck, "qc-reach")] if n)).lower()
            if any(w in ours for w in ("suspect", "broken", "wrong key", "unclear", "open problem")):
                errs.append(f"{kind} {qid}: a blind spot is worded as a fault: {ours!r}")
    if not checked:
        pytest.skip("the build has no question of a kind to check")
    assert not errs, "\n".join(errs)


def check_unruled(card: Node) -> None:
    """a question in the disagreement list that nobody has ruled on: "Not checked yet.", no state mark, no judges' note"""
    none = has(card, "qc-none")
    assert [squash(n.text()) for n in none] == ["Not checked yet."], [squash(n.text()) for n in none]
    keycheck = card.first(lambda n: "qc-keycheck" in n.classes)
    assert not has(keycheck, "ui-state"), "an unchecked question carries a state mark"
    assert not has(card, "qc-judge-note"), "the judges are named on a card they have not ruled on"


def test_a_real_question_nobody_ruled_on_says_so(build: Build) -> None:
    """a question of the build's disagreement list with no ruling in its judges' summary and none on its card (the summary and
    the card files are written apart, so this is looked for in the data in front of it; the synthetic card covers the rest)"""
    qid = picks(build)["pending"]
    if qid is None:
        pytest.skip("every question where the model disagrees with the key has a ruling")
    check_unruled(card_node(build.page(qid), qid))


def test_the_disagreement_sentence_and_the_reach_line(build: Build) -> None:
    """the sentence, then the reach line: how often a model passed, or that none has (nothing when no round was counted)"""
    cw = [build.consensus(r["qid"]) for r in build.core.get("consensus_wrong") or [] if card_file(build.root, r["qid"]).exists()]
    if not cw:
        pytest.skip("no question where the model disagrees with the key")
    reached = next((r for r in cw if r["reach_rounds"] > 0 and (r["key_reached"] or r["reach_passes"] > 0) and r["reached_by"]), None)
    never = next((r for r in cw if r["reach_rounds"] > 0 and not (r["key_reached"] or r["reach_passes"] > 0)), None)
    uncounted = next((r for r in cw if r["reach_rounds"] == 0), None)
    ids = [r["qid"] for r in (reached, never, uncounted) if r]
    if not ids:
        pytest.skip("no question of the disagreement list to check")
    build.load(ids)
    errs = []
    for r in (reached, never, uncounted):
        if r is None:
            continue
        card = card_node(build.page(r["qid"]), r["qid"])
        c = build.card(r["qid"])
        cnt = int(r["share"] * r["n_rollouts"] + 0.5)
        sentence = f"The model gave the same answer, {r['consensus_answer']}, in {cnt} of {r['n_rollouts']} answers; the key is {c['key']}."
        got = [squash(n.text()) for n in has(card, "qc-consensus")]
        if got != [sentence]:
            errs.append(f"{r['qid']}: the sentence is {got}, expected {sentence!r}")
        lines = has(card, "qc-reach")
        if r is uncounted:
            if lines:
                errs.append(f"{r['qid']}: a reach line where no round was counted")
            continue
        if len(lines) != 1:
            errs.append(f"{r['qid']}: {len(lines)} reach lines")
            continue
        line = lines[0]
        text = squash(line.text())
        if r is never:
            want = f"No model has reached the key in {r['reach_tries']} answer{'' if r['reach_tries'] == 1 else 's'}."
            if text != want:
                errs.append(f"{r['qid']}: the reach line is {text!r}, expected {want!r}")
            if line.find(lambda n: n.tag == "a"):
                errs.append(f"{r['qid']}: a key no model reached links to a model that did")
            continue
        head = f"Key reached by a model: {r['reach_passes']} of {r['reach_tries']} answer{'' if r['reach_tries'] == 1 else 's'} passed"
        if not text.startswith(head):
            errs.append(f"{r['qid']}: the reach line is {text!r}, expected it to start {head!r}")
        if r["reach_entries_tried"] and f"{r['reach_entries']} of {r['reach_entries_tried']} entries" not in text:
            errs.append(f"{r['qid']}: {text!r} lacks the entries")
        if r["reach_model_tries"] and f"the defending model itself {r['reach_model_passes']} of {r['reach_model_tries']}" not in text:
            errs.append(f"{r['qid']}: {text!r} lacks the defending model's own count")
        links = line.find(lambda n: n.tag == "a")
        if not 1 <= len(links) <= 3:
            errs.append(f"{r['qid']}: {len(links)} links to the rounds that reached the key, expected 1 to 3")
        words = re.compile(r"^(the winner of|an entry of|the defending model in|the retest model in) round \d+$")
        for a in links:
            if not words.match(squash(a.text())):
                errs.append(f"{r['qid']}: a reach link says {squash(a.text())!r}")
            errs += link_errors(a.attrs.get("href", ""), r["qid"], f"{r['qid']} reach link")
    assert not errs, "\n".join(errs)


def link_errors(href: str, qid: str, what: str, vs: int | None = None) -> list[str]:
    """a link to a round's page with the question open: ?page=round&round=N#rv?...q=<id> (and vs=<uid> for an entry)"""
    m = ROUND_LINK.match(href)
    if not m:
        return [f"{what}: {href!r} is not a link to a round page with the question open (?page=round&round=N#rv?...q=)"]
    frag = unquote(href.partition("#")[2])
    errs = []
    if f"q={qid}" not in frag:
        errs.append(f"{what}: {href!r} does not carry q={qid}")
    if vs is not None and f"vs={vs}" not in frag:
        errs.append(f"{what}: {href!r} does not carry vs={vs}")
    return errs


def test_the_judges_ruling_on_a_question_the_model_keeps_failing(build: Build) -> None:
    qid = picks(build)["failure"]
    if qid is None:
        pytest.skip("no ruling made because the model keeps failing the question")
    v = ruling_of(build, qid)
    card = card_node(build.page(qid), qid)
    assert [squash(n.text()) for n in has(card, "qc-why")] == [FAILURE_WHY]
    assert not has(card, "qc-consensus") or all("qc-why" in n.classes for n in has(card, "qc-consensus")), "the disagreement sentence is shown without a disagreement"
    assert not has(card, "qc-reach"), "a reach line without a question in the disagreement list"
    block = card.first(lambda n: n.attrs.get("data-ruling") is not None)
    assert block is not None and block.attrs["data-ruling"] == list_of(v)


def test_the_rolling_audit_rules_on_a_question_the_model_agrees_with_the_key_on(build: Build) -> None:
    _, audits = rulings(build.core)
    p = picks(build)
    seen = 0
    errs = []
    for kind in ("audit_ok", "audit_broken", "audit_disputed"):
        qid = p[kind]
        if qid is None:
            continue
        seen += 1
        v, c = audit_ruling_of(build, qid), build.card(qid)
        card = card_node(build.page(qid), qid)
        block = card.first(lambda n: n.attrs.get("data-ruling") == "audit")
        if block is None:
            errs.append(f"{kind} {qid}: no audit ruling")
            continue
        text = squash(block.first(lambda n: "qc-ruling-h" in n.classes).text())
        if audit_label_of(v) not in text:
            errs.append(f"{kind} {qid}: says {text!r}, expected {audit_label_of(v)!r}")
        marks = [n.attrs.get("data-state") for n in has(block, "ui-state")]
        want = ["open"] if kind == "audit_broken" and c["state"] == "in use" else []
        if marks != want:
            errs.append(f"{kind} {qid}: marks {marks}, expected {want}")
        if v.get("reason") and kind != "audit_disputed" and squash(v["reason"])[:60] not in squash(block.text()):
            errs.append(f"{kind} {qid}: the reason is not shown")
        if has(card, "qc-consensus"):
            errs.append(f"{kind} {qid}: a disagreement sentence on a question the model agrees with the key on")
    if not seen:
        pytest.skip("the build has no ruling from the rolling audit")
    assert not errs, "\n".join(errs)


def test_the_topic_is_one_fact_row_for_a_tagged_question(build: Build) -> None:
    labels = ((build.core.get("judge") or {}).get("topics") or {}).get("labels") or {}
    suspects, audits = rulings(build.core)
    ids = [v["qid"] for v in suspects + audits if card_file(build.root, v["qid"]).exists()]
    if not ids:
        pytest.skip("no card with a ruling to open")
    cards = {q: build.card(q) for q in ids}
    tagged = [q for q, c in cards.items() if (c.get("llm_topic") or {}).get("topic")]
    flagged = [q for q in tagged if cards[q]["llm_topic"].get("quality") in QUALITY]
    untagged = [q for q, c in cards.items() if not (c.get("llm_topic") or {}).get("topic")]
    probe = [*tagged[:1], *flagged[:1], *untagged[:1]]
    if not probe:
        pytest.skip("no tagged or untagged card to open")
    build.load(probe)
    errs = []
    for q in probe:
        card = card_node(build.page(q), q)
        facts = card.first(lambda n: n.tag == "dl" and "qc-facts" in n.classes)
        rows = {squash(dt.text()): squash(dd.text()) for dt, dd in zip(facts.find(lambda n: n.tag == "dt"), facts.find(lambda n: n.tag == "dd"))}
        t = cards[q].get("llm_topic") or {}
        if q in untagged:
            if "Topic" in rows:
                errs.append(f"{q}: a topic row on an untagged question: {rows['Topic']!r}")
            continue
        if "Topic" not in rows:
            errs.append(f"{q}: no topic row")
            continue
        row = rows["Topic"]
        name = labels.get(t["topic"], t["topic"].replace("_", " ").capitalize())
        if not row.startswith(name):
            errs.append(f"{q}: the topic row is {row!r}, expected it to start {name!r}")
        if t.get("difficulty") and f"{t['difficulty']} level" not in row:
            errs.append(f"{q}: the topic row {row!r} lacks the difficulty {t['difficulty']!r}")
        if not row.endswith("(classifier)"):
            errs.append(f"{q}: the topic row {row!r} does not say it comes from the classifier")
        said = [w for k, w in QUALITY.items() if w in row]
        want = [QUALITY[t["quality"]]] if t.get("quality") in QUALITY else []
        if said != want:
            errs.append(f"{q}: the topic row {row!r} says {said} about the wording, expected {want}")
    assert not errs, "\n".join(errs)


# ---------------------------------------------------------------------------------------------------------------
# who answered: the real data, question dapo:12144 (key 48, the model says 8) and any question with stored answers


def stored_answers(b: Build) -> str | None:
    """a card with a winner's and an entry's stored answers beside the defending model's: dapo:12144 when the build has it"""
    for qid in ("dapo:12144", "dapo:8337"):
        if card_file(b.root, qid).exists() and {a["role"] for a in b.card(qid)["answers"]} >= {"head", "winner", "entry"}:
            return qid
    files = sorted((b.root / "data" / "q").glob("*/*.json"))
    for p in files if len(files) <= 500 else []:  # a small build (the fixture): look for one; the real build has 30,000 cards
        c = json.loads(p.read_text("utf-8"))
        if {a["role"] for a in c["answers"]} >= {"head", "winner", "entry"}:
            return c["id"]
    return None


def test_every_answer_is_named_by_who_gave_it(build: Build) -> None:
    qid = stored_answers(build)
    if qid is None:
        pytest.skip("the build has no card with stored answers")
    c = build.card(qid)
    page = build.page(qid)
    card = card_node(page, qid)
    rows = has(card, "qc-ansrow")
    assert len(rows) == len(c["answers"]), f"{len(rows)} rows for {len(c['answers'])} stored answers"
    winners = {r["round"]: r.get("winner_uid") for r in build.core["rounds"]}
    heads_in = {}
    for a in c["answers"]:
        if a["role"] == "head":
            heads_in[a["round"]] = heads_in.get(a["round"], 0) + 1
    want = []
    for a in c["answers"]:
        if a["role"] == "head":
            n = max(heads_in[a["round"]], next((len(r["head"]) for r in c["rounds"] if r["round"] == a["round"]), 0))
            want.append(f"Defending model, sample {a['sample'] + 1} of {n}" if n > 1 else "Defending model")
        elif a["role"] == "winner":
            uid = a.get("uid") if a.get("uid") is not None else winners.get(a["round"])
            want.append(f"Winner uid {uid}" if uid is not None else "Winner")
        else:
            want.append(f"Entry uid {a['uid']}" if a.get("uid") is not None else "Entry")
    got = [squash(r.first(lambda n: "ui-role" in n.classes and "ui-rolekey" not in n.classes).text()) for r in rows]
    assert sorted(got) == sorted(want), f"{qid}: answers named {sorted(got)[:6]}..., expected {sorted(want)[:6]}..."
    # the markers: grey rule for the defending model, blue for a winner or an entry
    for r in rows:
        tag = r.first(lambda n: "ui-role" in n.classes)
        role = r.attrs["data-role"]
        assert ("ui-role-defender" in tag.classes) == (role == "defender"), f"{qid}: {role} row marked {sorted(tag.classes)}"
        assert ("ui-role-challenger" in tag.classes) == (role in ("winner", "entry")), f"{qid}: {role} row marked {sorted(tag.classes)}"
    assert has(card, "ui-role-defender") and has(card, "ui-role-challenger")
    # no stale names
    text = squash(card.text()).lower()
    assert "current model" not in squash(card.first(lambda n: "qc-answers" in n.classes).text()).lower()
    assert "crowned model" not in text, "an answer is still named by the old words"
    # the strip of rounds has its key line, the list of answers has its one-line key
    assert KEY_LINE in squash(card.first(lambda n: "qc-key-line" in n.classes).text())
    key = card.first(lambda n: "ui-rolekey" in n.classes)
    assert key is not None and len(has(key, "ui-role-defender")) == 1 and has(key, "ui-role-challenger")
    # the rounds of the answers link to their page with the question open; an entry's answer names that entry
    errs = []
    groups = has(card, "qc-group")
    for g in groups:
        r = int(g.attrs["data-round"])
        a = g.first(lambda n: n.tag == "a")
        if a is None:
            errs.append(f"round {r}: the heading does not link")
        else:
            errs += link_errors(a.attrs["href"], qid, f"round {r} heading")
            if f"round={r}" not in a.attrs["href"]:
                errs.append(f"round {r}: the heading links to {a.attrs['href']!r}")
    for r in rows:
        if r.attrs["data-role"] != "entry":
            continue
        tag = r.first(lambda n: "ui-role" in n.classes)
        a = tag.first(lambda n: n.tag == "a")
        uid = int(re.search(r"uid (\d+)", squash(tag.text()))[1])
        if a is None:
            errs.append(f"{squash(tag.text())}: the entry's name does not link")
        else:
            errs += link_errors(a.attrs["href"], qid, f"{squash(tag.text())} link", vs=uid)
    assert not errs, "\n".join(errs)
    # a round with no crown says so, and only when only the defending model's answers are stored
    crownless = [g for g in groups if not winners.get(int(g.attrs["data-round"])) and int(g.attrs["data-round"]) in winners]
    for g in crownless:
        only_head = all(row.attrs["data-role"] == "defender" for row in has(g, "qc-ansrow"))
        said = "No crown this round" in squash(g.text())
        assert said == only_head, f"round {g.attrs['data-round']}: crownless group says {said}, only the defending model {only_head}"


def test_an_answers_status_words_do_not_contradict_each_other(build: Build) -> None:
    """One answer, one set of status words: a pass whose answer differs from the key says it differs (never "matches the key"
    beside it), and the pipeline's own flag words ("clear false pass") are not shown"""
    flagged = ("pass_needs_review", "clear_false_pass")
    ids = [q for q in ("gen:2410", "dapo:10958", "dapo:12144", "dapo:8337") if card_file(build.root, q).exists() and any(a.get("review_flag") in flagged for a in build.card(q)["answers"])]
    if not ids:
        pytest.skip("no card with a pass that differs from the key in form")
    build.load(ids)
    errs = []
    for qid in ids:
        card = card_node(build.page(qid), qid)
        want = sum(a.get("review_flag") in flagged for a in build.card(qid)["answers"])
        rows = has(card, "qc-ansrow")
        got = [r for r in rows if r.attrs.get("data-flag") == "differs"]
        if len(got) != want:
            errs.append(f"{qid}: {len(got)} flagged passes drawn, {want} in the card")
        for r in rows:
            result = squash(r.first(lambda n: "qc-oc" in n.classes).text())
            said = r.first(lambda n: "qc-ext-s" in n.classes)  # how a pass stands against the key; a failure says nothing here
            key = squash(said.text()) if said is not None else ""
            words = f"{result} {key} {squash(r.first(lambda n: 'qc-ext' in n.classes).text())}".lower()
            where = f"{qid} {squash(r.first(lambda n: 'qc-who' in n.classes).text())}"
            for banned in ("false pass", "clear", "certainly wrong", "needs review"):
                if banned in words:
                    errs.append(f"{where}: shows {banned!r}: {words!r}")
            if "match" in key.lower() and "differ" in key.lower():
                errs.append(f"{where}: says both that it matches the key and that it differs: {key!r}")
            if r.attrs.get("data-flag") == "differs":
                if "differ" not in key.lower() or "matches the key" in key.lower():
                    errs.append(f"{where}: a pass that differs from the key says {key!r}")
                if "pass" not in result.lower():
                    errs.append(f"{where}: a pass is worded {result!r}")
    assert not errs, "\n".join(errs)


def test_a_ruling_on_one_answer_is_shown_on_that_answer_only(build: Build) -> None:
    """The judges' ruling on a pass (core.judge.form_rulings) is the word of that answer's row, with the "Open problem" mark when
    both judges found it wrong and its question is in use; no other row carries a judges' word or a mark (the ruling on the
    question is the key check's)"""
    rows = [f for f in (build.core.get("judge") or {}).get("form_rulings") or [] if card_file(build.root, f["qid"]).exists()]
    cases = []
    for f in rows:
        answers = [a for a in build.card(f["qid"])["answers"] if (a["round"], a["role"], a["sample"]) == (f["round"], f["role"], f["sample"])]
        if answers:
            cases.append((f, answers[0]))
    if not cases:
        pytest.skip("no ruling of the judges on a stored answer")
    build.load([f["qid"] for f, _ in cases])
    errs = []
    for f, a in cases:
        qid = f["qid"]
        card = card_node(build.page(qid), qid)
        shown = [r for r in has(card, "qc-ansrow") if r.first(lambda n: "qc-ext-j" in n.classes) is not None]
        group = next((g for g in has(card, "qc-group") if g.attrs["data-round"] == str(f["round"])), None)
        role = {"head": "defender", "winner": "winner", "entry": "entry"}[f["role"]]
        mine = [r for r in has(group, "qc-ansrow") if r.attrs["data-role"] == role] if group is not None else []
        row = mine[f["sample"]] if len(mine) > f["sample"] else None
        if row is None:
            errs.append(f"{qid}: the answer of round {f['round']} ({f['role']}, sample {f['sample']}) is not drawn")
            continue
        word = row.first(lambda n: "qc-ext-j" in n.classes)
        if word is None:
            errs.append(f"{qid}: the judges' ruling on round {f['round']}'s {f['role']} answer is not shown on it")
            continue
        text = squash(word.text())
        if "judges" not in text.lower():
            errs.append(f"{qid}: the word on the answer is {text!r}")
        marks = [n.attrs.get("data-state") for n in has(word, "ui-state")]
        fault = f["status"] == "agreed" and f["verdict"] == "wrong" and build.card(qid)["state"] == "in use"
        if question_ruled(build, qid):  # the question has a ruling of its own: the mark is the key check's, so this row may leave it out
            ok = marks in ([], ["open"]) if fault else marks == []
        else:
            ok = marks == (["open"] if fault else [])
        if not ok:
            errs.append(f"{qid}: marks {marks} on a {f['verdict']} ({f['status']}) ruling of a {build.card(qid)['state']} question")
        others = [r for r in shown if r is not row]
        if others:
            errs.append(f"{qid}: {len(others)} other answers carry a judges' word: {[squash(r.first(lambda n: 'qc-ext-j' in n.classes).text()) for r in others][:2]}")
    assert not errs, "\n".join(errs)


def test_the_ruling_on_the_question_is_not_repeated_on_every_answer(build: Build) -> None:
    """The judges' word on a question (blind spot, wrong key, judges disagree) is the key check's: its answers carry no judges'
    word and no state mark of their own"""
    suspects, _ = rulings(build.core)
    ruled = {v["qid"] for v in suspects} | {f["qid"] for f in (build.core.get("judge") or {}).get("form_rulings") or []}
    ids = [q for q in ("dapo:12144", "dapo:8337", "dapo:10958") if q in ruled and card_file(build.root, q).exists() and build.card(q)["answers"]]
    if not ids:
        pytest.skip("no ruled question with stored answers")
    build.load(ids)
    errs = []
    for qid in ids:
        answers = card_node(build.page(qid), qid).first(lambda n: "qc-answers" in n.classes)
        if has(answers, "qc-ext-j") or has(answers, "ui-state"):
            errs.append(f"{qid}: its answers repeat the judges' word or a state mark ({len(has(answers, 'qc-ext-j'))} words, {len(has(answers, 'ui-state'))} marks)")
    assert not errs, "\n".join(errs)


def test_dapo_12144_on_the_real_data(tmp_path_factory) -> None:
    """the question the owner checked by hand: the key is 48, the model says 8 (and a judge has ruled it a blind spot)"""
    b = frozen_build("dist", tmp_path_factory.mktemp("real"))
    if not card_file(b.root, "dapo:12144").exists():
        pytest.skip("dist/ has no card for dapo:12144")
    with b.server:
        c = b.card("dapo:12144")
        card = card_node(b.page("dapo:12144"), "dapo:12144")
    k = b.consensus("dapo:12144")
    assert k, "dapo:12144 has no consensus row"
    assert [squash(n.text()) for n in has(card, "qc-consensus")] == [
        f"The model gave the same answer, {k['consensus_answer']}, in {int(k['share'] * k['n_rollouts'] + 0.5)} of {k['n_rollouts']} answers; the key is {c['key']}."
    ]
    reach = card.first(lambda n: "qc-reach" in n.classes)
    assert reach is not None
    assert f"Key reached by a model: {k['reach_passes']} of {k['reach_tries']} answers passed" in squash(reach.text())
    links = reach.find(lambda n: n.tag == "a")
    assert links, "no link to a round that reached the key"
    assert any(ROUND_LINK.match(a.attrs.get("href", "")) and "q=dapo:12144" in unquote(a.attrs["href"]) for a in links), [a.attrs.get("href") for a in links]
    # no amber, no red: the sentence and the reach line are neutral; a blind spot has no mark
    keycheck = card.first(lambda n: "qc-keycheck" in n.classes)
    ruling = ruling_of(b, "dapo:12144")  # the build's list or the card's own verdict, as the card reads them
    if ruling is None:
        assert "Not checked yet." in squash(keycheck.text())
    elif list_of(ruling) == "blind":
        assert not has(keycheck, "ui-state"), "a blind spot carries a state mark"
        assert "Model blind spot: the key is right" in squash(keycheck.text())
    else:
        assert label_of(ruling).split(" (")[0] in squash(keycheck.text())


# ---------------------------------------------------------------------------------------------------------------
# the text classifier's two lines, on synthetic cards (the real builds hold none yet): its screen of the question's wording
# (card.llm_screen) and its reading of one failing answer (card.llm_cause), as two quiet fact rows beside the topic

SCREEN_LABEL = "Classifier screen"
CAUSE_LABEL = "Classifier's reading of one failing answer"
SCREEN_TITLE = "A text classifier's screen of the question's wording. A flag is not a ruling."
FLAG_WORDS = {"unclear": "unclear as written", "needs_figure": "needs a figure", "multiple_answers": "several valid answers",
              "partial_key": "key covers part of the answer", "proof_style": "asks for a proof"}
BLIND = {"qid": "syn:blind", "group": "original", "task": "suspect", "consensus": "41", "ever_passed": False, "origin": "consensus",
         "key": "42", "verdict": "model_wrong", "key_ruling": "key_right", "broken": None, "status": "single", "agreed": None,
         "judged_at": 1795000000, "reason": "6 times 7 is 42; the model's 41 is a slip.",
         "a": {"model": "judge-a", "answer": "42", "verdict": "model_wrong", "agree": None, "confidence": "high",
               "reason": "6 times 7 is 42; the model's 41 is a slip.", "judged_at": 1795000000, "cost_usd": 0.0}, "b": None}
SYNTHETIC = [("dist", None), ("dist_fixture", None), ("dist", 0.5)]  # (build, the screen's threshold: None = the build gives none)


def plain_card(qid: str, **extra) -> dict:
    return {"id": qid, "group": "original", "text": "What is 6 times 7?", "key": "42", "state": "in use", "rounds": [], "trained_by": [],
            "answers": [], "transcript_rounds": [], "head_passes": 0, "head_rollouts": 0, **extra}


def consensus_row(qid: str, **over) -> dict:
    """a question where the model gives one answer that is not the key (models.ConsensusWrong), nothing reached the key by default"""
    return {"qid": qid, "group": "original", "key": "42", "consensus_answer": "41", "share": 0.9, "n_rollouts": 10, "state": "in use",
            "withdrawn_reason": None, "key_reached": False, "reach_passes": 0, "reach_tries": 0, "reach_entries": 0,
            "reach_entries_tried": 0, "reach_model_passes": 0, "reach_model_tries": 0, "reach_rounds": 0, "reached_by": [], **over}


def cause_of(qid: str, name: str, p: float, rnd: int, sample: int) -> dict:
    return {"qid": qid, "cause": name, "probabilities": {name: p, "misread": round(1 - p, 2)}, "confidence": 0.6, "round": rnd, "sample": sample}


def synthetic_cards(core: dict) -> dict[str, dict]:
    r = max(row["round"] for row in core["rounds"])
    return {
        # a flag above the threshold, flags below it, and a cause with its round
        "syn:both": plain_card("syn:both", llm_screen={"unclear": 0.91, "needs_figure": 0.12, "multiple_answers": 0.03, "partial_key": 0.004, "proof_style": 0.55},
                               llm_cause=cause_of("syn:both", "slip", 0.62, r, 1)),
        "syn:quiet": plain_card("syn:quiet", llm_screen={"unclear": 0.05, "needs_figure": 0.01, "multiple_answers": 0.02, "partial_key": 0.0, "proof_style": 0.1}),
        "syn:plain": plain_card("syn:plain"),
        "syn:screen": plain_card("syn:screen", llm_screen={"proof_style": 0.2, "unclear": 0.97, "multiple_answers": 0.85}),
        "syn:cause": plain_card("syn:cause", llm_cause=cause_of("syn:cause", "key_wrong", 0.7, r, 0)),
        "syn:unlabelled": plain_card("syn:unlabelled", llm_cause=cause_of("syn:unlabelled", "mystery_cause", 0.4, r, 0)),
        "syn:edge": plain_card("syn:edge", llm_screen={"unclear": 0.8, "needs_figure": 0.799}),
        # a blind spot the judges ruled, with a classifier that doubts the key: the ruling stays the stronger statement
        "syn:blind": plain_card("syn:blind", llm_screen={"unclear": 0.95}, llm_cause=cause_of("syn:blind", "key_wrong", 0.7, r, 0)),
        # where the model disagrees with the key and nobody has ruled: every form of the reach line
        "syn:reached": plain_card("syn:reached", consensus=consensus_row(
            "syn:reached", key_reached=True, reach_rounds=6, reach_passes=9, reach_tries=60, reach_entries=5, reach_entries_tried=32,
            reach_model_passes=2, reach_model_tries=18,
            reached_by=[{"round": r, "role": "crowned_entry", "uid": 702, "passes": 1}, {"round": r - 1, "role": "entry", "uid": 175, "passes": 1},
                        {"round": r - 1, "role": "entry", "uid": 176, "passes": 1}, {"round": r - 2, "role": "model", "uid": None, "passes": 1},
                        {"round": r - 3, "role": "retest_model", "uid": None, "passes": 1}])),
        "syn:retest": plain_card("syn:retest", consensus=consensus_row(
            "syn:retest", key_reached=True, reach_rounds=3, reach_passes=2, reach_tries=67, reach_model_tries=16,
            reached_by=[{"round": r - 1, "role": "retest_model", "uid": None, "passes": 2}])),
        "syn:never": plain_card("syn:never", consensus=consensus_row("syn:never", reach_rounds=4, reach_tries=26)),
        "syn:never_one": plain_card("syn:never_one", consensus=consensus_row("syn:never_one", reach_rounds=1, reach_tries=1)),
        "syn:single": plain_card("syn:single", consensus=consensus_row(
            "syn:single", key_reached=True, reach_rounds=1, reach_passes=1, reach_tries=1, reach_entries=1, reach_entries_tried=1,
            reached_by=[{"round": r, "role": "entry", "uid": 9, "passes": 1}])),
        "syn:uncounted": plain_card("syn:uncounted", consensus=consensus_row("syn:uncounted")),
        # every model's attempts and who passed first (tried_all, passed_all, first_pass)
        "syn:att_entry": plain_card("syn:att_entry", head_passes=5, head_rollouts=32, tried_all=22, passed_all=3,
                                    first_pass={"round": r - 2, "by": "entry", "uid": 243}),
        "syn:att_winner": plain_card("syn:att_winner", tried_all=122, passed_all=30, first_pass={"round": r - 3, "by": "crowned_entry", "uid": 702}),
        "syn:att_model": plain_card("syn:att_model", tried_all=40, passed_all=6, first_pass={"round": r - 4, "by": "model", "uid": None}),
        "syn:att_retest": plain_card("syn:att_retest", tried_all=18, passed_all=1, first_pass={"round": r - 1, "by": "retest_model", "uid": None}),
        "syn:att_zero": plain_card("syn:att_zero", tried_all=14, passed_all=0, first_pass=None),
        "syn:att_empty": plain_card("syn:att_empty", tried_all=0, passed_all=0, first_pass=None),
        "syn:att_partial": plain_card("syn:att_partial", tried_all=9),
        # what became of the first pass: it held, it did not, the question has not come up again, and a card that says only that it held
        "syn:att_held": plain_card("syn:att_held", tried_all=22, passed_all=3,
                                   first_pass={"round": r - 4, "by": "entry", "uid": 243, "held": True, "next_round": r - 2}),
        "syn:att_failed_again": plain_card("syn:att_failed_again", tried_all=31, passed_all=2,
                                           first_pass={"round": r - 5, "by": "model", "uid": None, "held": False, "next_round": r - 3}),
        "syn:att_unseen": plain_card("syn:att_unseen", tried_all=12, passed_all=1,
                                     first_pass={"round": r - 1, "by": "crowned_entry", "uid": 702, "held": None, "next_round": None}),
        "syn:att_held_noround": plain_card("syn:att_held_noround", tried_all=8, passed_all=2,
                                           first_pass={"round": r - 2, "by": "retest_model", "uid": None, "held": True, "next_round": None}),
    }


@pytest.fixture(scope="module", params=SYNTHETIC, ids=lambda p: f"{p[0]}-threshold-{p[1] if p[1] is not None else 'none'}")
def synthetic(request, tmp_path_factory):
    name, threshold = request.param
    root = built(name)

    def patch(core: dict) -> None:
        j = core["judge"] if isinstance(core.get("judge"), dict) else core.setdefault("judge", {})
        j["screen"] = None if threshold is None else {"threshold": threshold, "screened": 1}
        j.setdefault("suspects", []).append(BLIND)

    sroot = synthetic_root(root, tmp_path_factory.mktemp(f"syn-{name}"), synthetic_cards(load_core(root)), patch)
    with Served(compose(sroot, sroot / "site", site_root=root)) as s:
        yield Build(name, sroot, s, load_core(sroot))


def screen_cut(b: Build) -> float:
    screen = (b.core.get("judge") or {}).get("screen")
    return screen["threshold"] if screen else 0.8


def shown(p: float, cut: float) -> str:
    """a probability to two decimals; below the threshold it never reads as the threshold itself"""
    r = int(p * 100 + 0.5) / 100
    return f"{(int(p * 100) / 100 if p < cut and r >= cut else r):.2f}"


def fact_rows(card: Node) -> dict[str, tuple[Node, Node]]:
    facts = card.first(lambda n: n.tag == "dl" and "qc-facts" in n.classes)
    return {squash(dt.text()): (dt, dd) for dt, dd in zip(facts.find(lambda n: n.tag == "dt"), facts.find(lambda n: n.tag == "dd"))}


def screen_items(b: Build, qid: str) -> list[tuple[str, bool]]:
    """what the screen line should say: (flag and probability, whether it is at or above the threshold), the flags at or above the
    threshold first, each group by probability"""
    cut = screen_cut(b)
    order = list(FLAG_WORDS)
    flags = sorted(b.card(qid)["llm_screen"].items(), key=lambda kv: (-kv[1], order.index(kv[0])))
    raised = [(f"{FLAG_WORDS[f]} {shown(p, cut)}", True) for f, p in flags if p >= cut]
    return raised + [(f"{FLAG_WORDS[f]} {shown(p, cut)}", False) for f, p in flags if p < cut] if raised else []


def test_the_screen_line_lists_the_flags_at_or_above_the_threshold_first(synthetic: Build) -> None:
    b = synthetic
    card = card_node(b.page("syn:both"), "syn:both")
    assert SCREEN_LABEL in fact_rows(card), f"no screen line: {list(fact_rows(card))}"
    dt, dd = fact_rows(card)[SCREEN_LABEL]
    label = dt.first(lambda n: "title" in n.attrs)
    assert label is not None and label.attrs["title"] == SCREEN_TITLE, "the label has no title saying a flag is not a ruling"
    items = [(squash(n.text()), "qc-dim" not in n.classes) for n in has(dd, "qc-flag")]
    assert items == screen_items(b, "syn:both"), items
    assert [i for i, raised in items if raised] and items[0][1], "the first flag is not in ink"
    assert squash(dd.text()) == " · ".join(t for t, _ in items), squash(dd.text())  # one line: items joined by dots, nothing else
    assert all(len(d) == 2 for d in re.findall(r"\d\.(\d+)", squash(dd.text()))), "a probability is not to two decimals"


def test_the_cause_line_says_the_cause_its_probability_and_links_the_answer(synthetic: Build) -> None:
    b = synthetic
    card = card_node(b.page("syn:both"), "syn:both")
    assert CAUSE_LABEL in fact_rows(card), f"no cause line: {list(fact_rows(card))}"
    dt, dd = fact_rows(card)[CAUSE_LABEL]
    k = b.card("syn:both")["llm_cause"]
    labels = ((b.core.get("judge") or {}).get("failures") or {}).get("cause_label") or {}
    name = labels.get(k["cause"]) or k["cause"].replace("_", " ").capitalize()
    assert squash(dd.text()) == f"{name} {k['probabilities'][k['cause']]:.2f} · round {k['round']}, answer {k['sample'] + 1}", squash(dd.text())
    links = dd.find(lambda n: n.tag == "a")
    assert len(links) == 1 and squash(links[0].text()) == f"round {k['round']}, answer {k['sample'] + 1}"
    assert not link_errors(links[0].attrs["href"], "syn:both", "the cause link"), link_errors(links[0].attrs["href"], "syn:both", "the cause link")
    assert f"round={k['round']}" in links[0].attrs["href"]


def test_no_flag_when_none_reaches_the_threshold(synthetic: Build) -> None:
    card = card_node(synthetic.page("syn:quiet"), "syn:quiet")
    dt, dd = fact_rows(card)[SCREEN_LABEL]
    assert squash(dd.text()) == "no flag"
    title = dd.first(lambda n: "title" in n.attrs).attrs["title"]  # the probabilities stay behind the words
    for f, p in synthetic.card("syn:quiet")["llm_screen"].items():
        assert f"{FLAG_WORDS[f]} {shown(p, screen_cut(synthetic))}" in title, title


def test_a_card_without_the_classifier_lines_reads_as_before(synthetic: Build) -> None:
    rows = fact_rows(card_node(synthetic.page("syn:plain"), "syn:plain"))
    assert SCREEN_LABEL not in rows and CAUSE_LABEL not in rows, list(rows)
    assert "Topic" not in rows and "Source" in rows  # the rest of the facts as they were


def test_each_classifier_line_stands_alone(synthetic: Build) -> None:
    only_screen = fact_rows(card_node(synthetic.page("syn:screen"), "syn:screen"))
    assert SCREEN_LABEL in only_screen and CAUSE_LABEL not in only_screen
    # flags in order of probability when several reach the threshold; those below it dimmed after them
    items = [(squash(n.text()), "qc-dim" not in n.classes) for n in has(only_screen[SCREEN_LABEL][1], "qc-flag")]
    assert items == screen_items(synthetic, "syn:screen"), items
    only_cause = fact_rows(card_node(synthetic.page("syn:cause"), "syn:cause"))
    assert CAUSE_LABEL in only_cause and SCREEN_LABEL not in only_cause


def test_a_cause_the_data_does_not_name_reads_in_plain_words(synthetic: Build) -> None:
    dd = fact_rows(card_node(synthetic.page("syn:unlabelled"), "syn:unlabelled"))[CAUSE_LABEL][1]
    assert squash(dd.text()).startswith("Mystery cause 0.40 · round "), squash(dd.text())


def test_a_probability_under_the_threshold_never_reads_as_the_threshold(synthetic: Build) -> None:
    dd = fact_rows(card_node(synthetic.page("syn:edge"), "syn:edge"))[SCREEN_LABEL][1]
    items = [(squash(n.text()), "qc-dim" not in n.classes) for n in has(dd, "qc-flag")]
    assert items == screen_items(synthetic, "syn:edge"), items
    if screen_cut(synthetic) == 0.8:
        assert items == [("unclear as written 0.80", True), ("needs a figure 0.79", False)], items


def test_the_classifier_lines_carry_no_state_mark_no_colour_and_no_product_name(synthetic: Build) -> None:
    errs = []
    for qid in ("syn:both", "syn:quiet", "syn:screen", "syn:cause", "syn:blind"):
        card = card_node(synthetic.page(qid), qid)
        rows = fact_rows(card)
        for label in (SCREEN_LABEL, CAUSE_LABEL):
            if label not in rows:
                continue
            for part in rows[label]:
                for n in [part, *part.iter()]:
                    if n.tag == "svg" or "ui-state" in n.classes or "style" in n.attrs:
                        errs.append(f"{qid} {label}: a mark, an icon or a colour ({n.tag} {sorted(n.classes)} {n.attrs.get('style', '')})")
        everything = " ".join([squash(card.text()), *(str(v) for n in card.iter() for v in n.attrs.values())]).lower()
        if "jev" in everything or "typesafe" in everything:
            errs.append(f"{qid}: the classifier's product name is on the card")
    assert not errs, "\n".join(errs)


def test_a_judges_ruling_stays_where_it_is_and_stays_the_stronger_statement(synthetic: Build) -> None:
    card = card_node(synthetic.page("syn:blind"), "syn:blind")
    block = card.first(lambda n: n.attrs.get("data-ruling") == "blind")
    assert block is not None, "the blind spot ruling is not shown"
    assert "Model blind spot: the key is right" in squash(block.text())
    keycheck = card.first(lambda n: "qc-keycheck" in n.classes)
    assert block in list(keycheck.iter()), "the ruling left its section"
    rows = fact_rows(card)
    assert SCREEN_LABEL in rows and CAUSE_LABEL in rows
    inside = {id(n) for n in keycheck.iter()}
    assert not {id(rows[SCREEN_LABEL][1]), id(rows[CAUSE_LABEL][1])} & inside, "a classifier line is inside the ruling's section"
    assert not has(card, "ui-state"), "a blind spot, or a classifier line, carries a state mark"
    # the ruling is the bolder statement: its headline is set in the weight of a headline, the classifier lines in the facts' type
    assert block.first(lambda n: "qc-ruling-h" in n.classes).first(lambda n: n.tag == "strong") is not None


def test_the_classifier_lines_draw_cleanly_and_fit_a_phone(synthetic: Build) -> None:
    ids = ["syn:both", "syn:blind", "syn:quiet", "syn:cause"]
    synthetic.load(ids)
    errs = [f"{q}: {e}" for q in ids for e in synthetic.page(q).errors()]
    for q, dom in synthetic.measure(["syn:both", "syn:blind"]).items():
        m = re.search(r"SCROLLW (\d+) of (\d+)", dom)
        if not m or int(m[1]) > int(m[2]):
            errs.append(f"{q}: the page scrolls sideways at 400 px ({m[0] if m else dom[-200:]})")
    assert not errs, "\n".join(errs)


# ---------------------------------------------------------------------------------------------------------------
# where the model disagrees with the key and nobody has ruled, on synthetic cards: the sentence and every form of the reach line;
# these hold on any build, whatever its judges' summary holds

REACH_WHO = {"crowned_entry": "the winner of round {}", "entry": "an entry of round {}", "model": "the defending model in round {}",
             "retest_model": "the retest model in round {}"}


def plain(text: str) -> str:
    """a node's text with the blanks the parser puts before a comma or a stop taken out"""
    return re.sub(r"\s+([,.;])", r"\1", squash(text))


def reach_line(row: dict) -> str:
    n = row["reach_tries"]
    answers = f"{n} answer{'' if n == 1 else 's'}"
    if not row["reach_rounds"]:
        return ""
    if not (row["key_reached"] or row["reach_passes"] > 0):
        return f"No model has reached the key in {answers}."
    bits = []
    if row["reach_entries_tried"]:
        bits.append(f"{row['reach_entries']} of {row['reach_entries_tried']} {'entry' if row['reach_entries_tried'] == 1 else 'entries'}")
    if row["reach_model_tries"]:
        bits.append(f"the defending model itself {row['reach_model_passes']} of {row['reach_model_tries']}")
    return f"Key reached by a model: {row['reach_passes']} of {answers} passed" + (f" ({'; '.join(bits)})" if bits else "") + "."


def reached_links(row: dict) -> list[tuple[str, int, int | None]]:
    """up to three links, each a different (role, round): (its words, the round, the entry compared)"""
    out, seen = [], set()
    for by in row["reached_by"]:
        if len(out) == 3:
            break
        if (by["role"], by["round"]) in seen:
            continue
        seen.add((by["role"], by["round"]))
        out.append((REACH_WHO[by["role"]].format(by["round"]), by["round"], by["uid"] if by["role"] == "entry" else None))
    return out


def test_a_question_nobody_ruled_on_says_so(synthetic: Build) -> None:
    for qid in ("syn:reached", "syn:never", "syn:uncounted"):
        check_unruled(card_node(synthetic.page(qid), qid))


def test_the_reach_line_in_every_form(synthetic: Build) -> None:
    errs = []
    for qid in ("syn:reached", "syn:retest", "syn:never", "syn:never_one", "syn:single", "syn:uncounted"):
        card = card_node(synthetic.page(qid), qid)
        row = synthetic.card(qid)["consensus"]
        sentence = "The model gave the same answer, 41, in 9 of 10 answers; the key is 42."
        if [squash(n.text()) for n in has(card, "qc-consensus")] != [sentence]:
            errs.append(f"{qid}: the sentence is {[squash(n.text()) for n in has(card, 'qc-consensus')]}")
        lines = has(card, "qc-reach")
        want = reach_line(row)
        if not want:
            if lines:
                errs.append(f"{qid}: a reach line where no round was counted: {plain(lines[0].text())!r}")
            continue
        links = reached_links(row)
        if links:
            words = [w for w, _, _ in links]
            joined = words[0] if len(words) == 1 else f"{', '.join(words[:-1])} and {words[-1]}"
            want += f" Passed, for example, by {joined}."
        if len(lines) != 1 or plain(lines[0].text()) != want:
            errs.append(f"{qid}: the reach line is {[plain(n.text()) for n in lines]}, expected {want!r}")
            continue
        got = [(squash(a.text()), a.attrs["href"]) for a in lines[0].find(lambda n: n.tag == "a")]
        if [g[0] for g in got] != [w for w, _, _ in links]:
            errs.append(f"{qid}: the links say {[g[0] for g in got]}, expected {[w for w, _, _ in links]}")
            continue
        for (words_, href), (_, rnd, vs) in zip(got, links):
            errs += link_errors(href, qid, f"{qid} {words_}", vs=vs)
            if f"round={rnd}" not in href:
                errs.append(f"{qid} {words_}: links to {href!r}, not round {rnd}")
            if vs is None and "vs=" in unquote(href):
                errs.append(f"{qid} {words_}: names an entry ({href!r}) for a model that is not an entry")
    assert not errs, "\n".join(errs)


# ---------------------------------------------------------------------------------------------------------------
# every model's attempts at the question (card.tried_all, passed_all, first_pass): one quiet fact row beside the defending
# model's own, on synthetic cards

ATTEMPTS_LABEL = "Attempts by any model"
FIRST_WHO = {"model": "Defending model", "retest_model": "Retest model", "crowned_entry": "Winner", "entry": "Entry"}


def attempts_text(card: dict) -> str | None:
    t, p, f = card.get("tried_all"), card.get("passed_all"), card.get("first_pass")
    if not isinstance(t, int) or not isinstance(p, int):
        return None
    if t <= 0:
        return "no recorded answers"
    text = f"{p} of {t} passed"
    if f and p > 0:
        who = FIRST_WHO[f["by"]] + (f" uid {f['uid']}" if f.get("uid") is not None and f["by"] in ("crowned_entry", "entry") else "")
        text += f" · first passed in round {f['round']} by {who}"
        if f.get("held") in (True, False):
            nxt = f.get("next_round")
            text += (" · held: the defending model passed it again" if f["held"] else " · did not hold: the defending model failed it") + (
                f" in round {nxt}" if isinstance(nxt, int) and nxt > 0 else "")
        elif "held" in f and f["held"] is None:
            text += " · not answered again yet"  # (a card that does not carry `held` says nothing of it)
    return text


def attempts_links(card: dict) -> list[tuple[str, int, int | None]]:
    """the links of the attempts row: (its words, the round, the entry compared): the first pass's round, then the next appearance's"""
    f = card.get("first_pass")
    if not f or card["passed_all"] <= 0:
        return []
    out = [(f"round {f['round']}", f["round"], f["uid"] if f["by"] == "entry" else None)]
    nxt = f.get("next_round")
    if f.get("held") in (True, False) and isinstance(nxt, int) and nxt > 0:
        out.append((f"round {nxt}", nxt, None))
    return out


def test_the_attempts_row_counts_every_model_and_names_who_passed_first(synthetic: Build) -> None:
    b = synthetic
    meta = b.core["meta"]
    window = f", in rounds {meta['window_start']} to {meta['latest_round']}" if isinstance(meta.get("window_start"), int) and isinstance(meta.get("latest_round"), int) else ""
    title = f"Every recorded answer to this question by the defending model, the retest model and the entries{window}."
    errs = []
    for qid in ("syn:att_entry", "syn:att_winner", "syn:att_model", "syn:att_retest", "syn:att_zero", "syn:att_empty",
                "syn:att_held", "syn:att_failed_again", "syn:att_unseen", "syn:att_held_noround"):
        card = card_node(b.page(qid), qid)
        rows = fact_rows(card)
        if ATTEMPTS_LABEL not in rows:
            errs.append(f"{qid}: no attempts row ({list(rows)})")
            continue
        dt, dd = rows[ATTEMPTS_LABEL]
        c = b.card(qid)
        if plain(dd.text()) != attempts_text(c):
            errs.append(f"{qid}: the row says {plain(dd.text())!r}, expected {attempts_text(c)!r}")
        label = dt.first(lambda n: "title" in n.attrs)
        if label is None or label.attrs["title"] != title:
            errs.append(f"{qid}: the label's title is {label.attrs.get('title') if label else None!r}, expected {title!r}")
        labels = list(rows)
        if labels.index(ATTEMPTS_LABEL) != labels.index("Solved by the defending model") + 1:
            errs.append(f"{qid}: the row is not under the defending model's own: {labels}")
        want_links = attempts_links(c)
        links = dd.find(lambda n: n.tag == "a")
        if [squash(a.text()) for a in links] != [w for w, _, _ in want_links]:
            errs.append(f"{qid}: the links say {[squash(a.text()) for a in links]}, expected {[w for w, _, _ in want_links]}")
        else:
            for a, (words_, rnd, vs) in zip(links, want_links):
                errs += link_errors(a.attrs["href"], qid, f"{qid} {words_}", vs=vs)
                if f"round={rnd}" not in a.attrs["href"]:
                    errs.append(f"{qid} {words_}: links to {a.attrs['href']!r}")
                if vs is None and "vs=" in unquote(a.attrs["href"]):
                    errs.append(f"{qid} {words_}: names an entry for a round that is not an entry's")
        for n in [dt, dd, *dt.iter(), *dd.iter()]:
            if n.tag == "svg" or "ui-state" in n.classes or "style" in n.attrs:
                errs.append(f"{qid}: a mark, an icon or a colour in the attempts row ({n.tag} {sorted(n.classes)})")
    # the defending model's own row stays as it was
    rows = fact_rows(card_node(b.page("syn:att_entry"), "syn:att_entry"))
    assert squash(rows["Solved by the defending model"][1].text()) == "5 of 32 answers over the window (16%)"
    assert not errs, "\n".join(errs)


def test_the_attempts_row_is_absent_without_its_counts(synthetic: Build) -> None:
    for qid in ("syn:plain", "syn:att_partial", "syn:both"):
        rows = fact_rows(card_node(synthetic.page(qid), qid))
        assert ATTEMPTS_LABEL not in rows, f"{qid}: an attempts row from no counts: {list(rows)}"
        assert "Solved by the defending model" in rows


def test_a_first_pass_says_what_became_of_it_only_when_the_card_does(synthetic: Build) -> None:
    said = {"syn:att_held": "held: the defending model passed it again in round", "syn:att_failed_again": "did not hold: the defending model failed it in round",
            "syn:att_unseen": "not answered again yet", "syn:att_held_noround": "held: the defending model passed it again"}
    for qid, words in said.items():
        text = plain(fact_rows(card_node(synthetic.page(qid), qid))[ATTEMPTS_LABEL][1].text())
        assert words in text, f"{qid}: {text!r} does not say {words!r}"
    for qid in ("syn:att_entry", "syn:att_winner", "syn:att_model", "syn:att_retest"):  # first_pass without `held`
        text = plain(fact_rows(card_node(synthetic.page(qid), qid))[ATTEMPTS_LABEL][1].text())
        assert "again" not in text and "hold" not in text and "held" not in text, f"{qid}: says what became of a pass the card does not say anything about: {text!r}"


# three real questions whose first pass held, did not hold, and has not been answered again yet (as the data had them when this
# was written: a later refresh may decide the third, and then it is checked as what it has become)
FIRST_PASS_FATES = {"dapo:13993": True, "dapo:11819": False, "dapo:5673": None}
FATE_WORDS = {True: "held: the defending model passed it again", False: "did not hold: the defending model failed it", None: "not answered again yet"}


def test_a_first_pass_held_or_not_on_the_real_data(build: Build) -> None:
    present = [qid for qid in FIRST_PASS_FATES if card_file(build.root, qid).exists()]
    if not present:
        pytest.skip(f"{build.name} has none of {list(FIRST_PASS_FATES)}")
    build.load(present)
    errs = []
    for qid in present:
        c = build.card(qid)
        f = c.get("first_pass")
        if not isinstance(f, dict) or "held" not in f or not (c.get("passed_all") or 0) > 0:
            errs.append(f"{qid}: the card no longer says what became of its first pass ({f})")
            continue
        rows = fact_rows(card_node(build.page(qid), qid))
        if ATTEMPTS_LABEL not in rows:
            errs.append(f"{qid}: no attempts row ({list(rows)})")
            continue
        dd = rows[ATTEMPTS_LABEL][1]
        text = plain(dd.text())
        if text != attempts_text(c) or FATE_WORDS[f["held"]] not in text:
            errs.append(f"{qid}: the row says {text!r}, expected {attempts_text(c)!r}")
        want = [w for w, _, _ in attempts_links(c)]
        got = [squash(a.text()) for a in dd.find(lambda n: n.tag == "a")]
        if got != want:
            errs.append(f"{qid}: the links say {got}, expected {want}")
        if f["held"] in (True, False) and f.get("next_round") and f"round {f['next_round']}" not in got:
            errs.append(f"{qid}: no link to round {f['next_round']}, where the defending model answered it next")
    assert not errs, "\n".join(errs)


# ---------------------------------------------------------------------------------------------------------------
# phone width


def test_no_sideways_scroll_at_400_px(build: Build) -> None:
    p = picks(build)
    ids = [q for q in dict.fromkeys([stored_answers(build), p["wrong"], p["unsettled"], p["failure"], p["audit_broken"], p["pending"], p["wrong_out"]]) if q]
    if not ids:
        pytest.skip("no card to open")
    errs = []
    for q, dom in build.measure(ids).items():
        m = re.search(r"SCROLLW (\d+) of (\d+)\s+SECERR (\d+)\s+CARDS (\d+)", dom)
        if not m:
            errs.append(f"{q}: the measuring page gave no reading")
            continue
        scroll, width, secerr, cards = map(int, m.groups())
        if cards != 1:
            errs.append(f"{q}: {cards} cards in the measured page")
        if scroll > width:
            errs.append(f"{q}: the page scrolls sideways at {width} px (scroll width {scroll})")
        if secerr:
            errs.append(f"{q}: a section error at {width} px")
    assert not errs, "\n".join(errs)
