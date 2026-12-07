"""Tests for affinewatch.guess: the old guess rule split into an answer guess and a trial step, the classifier's
verdicts, the per-round marks read once from full texts, and, on real data (skipped when the cache is absent), the
counts recomputed the slow way for one crowned file and one round's test answers."""

from __future__ import annotations

import gzip
import re

import orjson
import pytest

from affinewatch import catalog as catalog_mod
from affinewatch import config, fetch, fulltext, store
from affinewatch import guess as G
from affinewatch import metrics_batch as MB
from affinewatch.models import GuessVerdict, GuessVerdicts, RoleStats, RolloutRound

needs_cache = pytest.mark.skipif(not fetch.cache_path(config.round_rel(183)).exists(),
                                 reason="cache not populated; run `python3 -m affinewatch refresh`")

# (text, old rule, answer guess by the phrase alone)
CASES = [
    ("Let's guess the form, then check: f(x) = ax + b.", True, False),
    ("We guess that f is linear and verify it on the first three values.", True, False),
    ("My best guess is 42.", True, True),
    ("I must provide an answer, so I'll guess.", True, True),
    ("Since I can't see the diagram, I have to guess the configuration.", False, True),
    ("Given the ambiguity, let me guess the answer is 3.", True, True),
    ("Without the figure I cannot be sure; my educated guess is 1/4.", True, True),
    ("The problem cannot be determined as stated, so we guess the intended reading.", True, True),
    ("However, I must output something. The most standard reading gives 12.", False, True),
    ("I need to give one final answer: the clean value 7.", False, True),
    ("I'll guess 2n-1? Let's check n = 4.", True, False),  # a hypothesis, then a check
    ("Earlier I guessed 5; recompute for n = 7.", True, False),
    ("The magician will guess the colour of the hidden card.", True, False),  # "will guess": the old rule's slip
    ("The probability of guessing right on one question is 1/4.", True, False),
    ("If A picks an even number, B must pick something odd.", False, False),  # no first person: not a guess
    ("We need to give the answer as a reduced fraction.", False, False),
    ("Each player makes a guess; the closest wins.", False, False),
    ("Let me make a reasonable guess for the missing value.", False, True),
    ("Honestly, without the condition (*) I'm guessing.", True, True),
    ("We can determine x exactly, no guessing needed.", True, False),
]


@pytest.mark.parametrize("text,old,answer", CASES)
def test_phrases(text: str, old: bool, answer: bool) -> None:
    m, found = G.marks(text)
    assert m.old == old and bool(m.strict) == answer, (text, m)
    assert G.flags(m, {}) == (answer, old and not answer)
    assert all(phrase in passage for phrase, passage in found)


def test_windows_find_what_the_plain_search_finds() -> None:
    """The windowed searches are an exact pre-filter: the same spans as the rules run on the whole text, including
    phrases that span most of a window."""
    texts = [t for t, _, _ in CASES]
    texts += ["x" * 50 + " I cannot determine " + "a" * 95 + " guess " + "y" * 20,
              "word " * 30 + "Due to time constraints " + "b" * 55 + " guess.",
              "I really have to commit to an answer, so " + "c" * 120,
              "É" * 5 + " my best guess is 3; I must give an answer.",  # lower() keeps offsets here
              "İ" + " best guess " + "I must provide a final answer."]  # lower() moves offsets: the plain search
    for t in texts:
        plain = sorted({m.span() for rx in (G.STRICT_GUESS, G.STRICT_MUST) for m in rx.finditer(t)})
        kept = []
        for s in plain:
            if not kept or s[0] >= kept[-1][1]:
                kept.append(s)
        assert G.strict_spans(t) == kept, t
        assert G.has_old(t) == bool(G.OLD.search(t)), t


def test_passage_and_id() -> None:
    text = ("First we set up. The figure is missing here. So my best guess is that the angle is 30 degrees. "
            "Then we box it. And stop.")
    m, found = G.marks(text)
    (phrase, passage), = found
    assert phrase == "best guess"
    assert passage == "The figure is missing here. So my best guess is that the angle is 30 degrees. Then we box it."
    assert m.strict == [G.candidate_id(passage)] and len(m.strict[0]) == 16
    assert G.marks("Intro. " + passage + " Outro.")[0].strict == m.strict  # the same passage, the same id
    long = "a" * 2000 + " my best guess is 5 " + "b" * 2000
    p = G.marks(long)[1][0][1]
    assert len(p) == G.PASSAGE_MAX and "best guess" in p
    two = "Since I must give an answer, my best guess is 3."
    assert len(G.marks(two)[0].strict) == 1  # two phrases in one passage: one candidate


def test_verdicts_decide() -> None:
    m = G.GuessMarks(old=True, strict=["a1", "b2"])
    assert G.flags(m, {}) == (True, False)  # no verdict: the phrase decides
    no = {"a1": GuessVerdict(answer_guess=False, p=0.1), "b2": GuessVerdict(answer_guess=False, p=0.2)}
    assert G.flags(m, no) == (False, True)  # both said no: a guess phrase that does not guess the answer
    assert G.flags(m, {"a1": GuessVerdict(answer_guess=False, p=0.1)}) == (True, False)  # b2 has none
    assert G.flags(G.GuessMarks(strict=["a1"]), no) == (False, False)  # no old-rule phrase: neither
    assert G.flags(G.GuessMarks(old=True), no) == (False, True)


def test_verdict_file(tmp_path, monkeypatch) -> None:
    p = tmp_path / "judge_guess.json"
    monkeypatch.setattr(G, "VERDICTS_PATH", p)
    assert G.verdicts() == {} and G.verdicts_key() == f"rule {G.RULE}; verdicts none"
    # a file that does not say it was checked against hand labels decides nothing, though it changes the key
    p.write_text(GuessVerdicts(model="m", verdicts={"x": GuessVerdict(answer_guess=True, p=0.9)}).model_dump_json())
    assert G.verdicts() == {} and G.verdicts_key().startswith(f"rule {G.RULE}; verdicts ")
    unchecked = G.verdicts_key()
    p.write_text(GuessVerdicts(model="m", validated=True, verdicts={"x": GuessVerdict(answer_guess=True, p=0.9)}).model_dump_json())
    assert G.verdicts()["x"].answer_guess and G.verdicts_key() != unchecked
    key = G.verdicts_key()
    p.write_text("not json")
    assert G.verdicts() == {} and G.verdicts_key() != key  # unreadable: no verdicts, and a new key


def test_row_flags_in_the_batch_module() -> None:
    assert MB.guess_flags("Let's guess the form and check.", {}) == ["trial_step"]
    assert MB.guess_flags("I must give an answer: 3.", {}) == ["answer_guess"]
    assert MB.guess_flags("Nothing to see.", {}) == []
    assert list(MB.FLAG_WEIGHT).index("answer_guess") < list(MB.FLAG_WEIGHT).index("trial_step")
    assert "guess" not in MB.FLAG_WEIGHT


# ---------------------------------------------------------------------------------------------------------------
# A round's marks, read once from its full texts


class _Draw:
    anchor_positions = [1]
    winner_uid = 7


def _item(root, n: int, kind: str, qid: str, sample: int, pos: int, outcome: str, text: str) -> None:
    d = root / config.round_id(n) / kind
    d.mkdir(parents=True, exist_ok=True)
    rec = {"round": n, "role": kind, "qid": qid, "pos": pos, "sample": sample, "outcome": outcome, "tokens": 1,
           "chars": len(text), "extracted": None, "text": text}
    (d / f"{qid}-{sample}.json.gz").write_bytes(gzip.compress(orjson.dumps(rec), mtime=0))


def _done(root, n: int, kind: str) -> None:
    files = list((root / config.round_id(n) / kind).glob("*.json.gz"))
    (root / config.round_id(n) / f"{kind}.done").write_bytes(
        fulltext.Marker(count=len(files), bytes=sum(f.stat().st_size for f in files)).model_dump_json().encode())


@pytest.fixture()
def texts(tmp_path, monkeypatch):
    root = tmp_path / "full"
    monkeypatch.setattr(fulltext, "full_root", lambda: root)
    monkeypatch.setattr(G, "GUESS_DIR", tmp_path / "guess")
    monkeypatch.setattr(G, "CANDIDATES_PATH", tmp_path / "guess_candidates.jsonl")
    monkeypatch.setattr(G, "VERDICTS_PATH", tmp_path / "judge_guess.json")
    monkeypatch.setattr(store, "draw", lambda n: _Draw())
    monkeypatch.setattr(store, "has_batch", lambda n: False)
    _item(root, 300, "head", "q:1", 0, 0, "P", "Let's guess the form. It checks out.")
    _item(root, 300, "head", "q:1", 1, 0, "F", "The figure is missing. My best guess is 4.")
    _item(root, 300, "head", "q:2", 0, 1, "P", "An easy one: 2.")
    _item(root, 300, "head", "q:2", 1, 1, "P", "Since I must give an answer: 2.")
    _item(root, 300, "winner", "q:1", 0, 0, "P", "Plain working, no phrase.")
    for kind in ("head", "winner"):
        _done(root, 300, kind)
    return root


def test_derive_round(texts) -> None:
    g = G.derive_round(300)
    head = g.kinds["head"]
    assert head.counts == {"test": [2, 1], "anchor": [2, 2]} and g.kinds["winner"].counts == {"test": [1, 1]}
    assert set(head.marks) == {"q:1#0", "q:1#1", "q:2#1"} and not g.kinds["winner"].marks
    assert head.marks["q:2#1"].anchor and head.marks["q:2#1"].passed and not head.marks["q:1#1"].anchor
    cands = [orjson.loads(x) for x in G.candidates_path(300).read_bytes().splitlines()]
    assert {(c["qid"], c["sample"], c["role"], c["phrase"]) for c in cands} == {
        ("q:1", 1, "head", "best guess"), ("q:2", 1, "head", "I must give an answer")}
    rg = G.round_guesses(300, "head", {})
    assert rg.answer_guess == {"q:1#1", "q:2#1"} and rg.trial_step == {"q:1#0"} and (rg.answers, rg.passes) == (4, 3)
    assert rg.old == {"q:1#0", "q:1#1"}
    test = G.round_guesses(300, "head", {}, "test")
    assert test.answer_guess == {"q:1#1"} and (test.answers, test.passes, test.answer_guess_passed) == (2, 1, 0)
    assert G.round_guesses(300, "entry-u5") is None and G.round_guesses(301, "head") is None
    assert G.write_candidates([300]) == 2 and G.CANDIDATES_PATH.read_bytes() == G.candidates_path(300).read_bytes()


def test_derive_round_reads_once_and_keeps_pruned_kinds(texts, monkeypatch) -> None:
    first = G.derive_round(300)
    calls = []
    real = G.read_kind
    monkeypatch.setattr(G, "read_kind", lambda n, kind, sink: calls.append(kind) or real(n, kind, sink))
    assert G.derive_round(300) == first and calls == []  # nothing changed: nothing read
    _item(texts, 300, "winner", "q:2", 0, 1, "P", "I'll just guess: 2.")
    _done(texts, 300, "winner")
    g = G.derive_round(300)
    assert calls == ["winner"] and set(g.kinds["winner"].marks) == {"q:2#0"}  # only the changed kind read again
    for p in (texts / config.round_id(300) / "head").glob("*"):  # retention prunes the defending model's texts
        p.unlink()
    (texts / config.round_id(300) / "head.done").unlink()
    g = G.derive_round(300)
    assert g.kinds["head"] == first.kinds["head"]  # what was read while they were there stays
    cands = [orjson.loads(x) for x in G.candidates_path(300).read_bytes().splitlines()]
    assert sorted(c["role"] for c in cands) == ["head", "head", "winner"]
    monkeypatch.setattr(G, "RULE", G.RULE + 1)  # a new rule: the stored marks no longer count, the gone texts' too
    g = G.derive_round(300)
    assert "head" not in g.kinds and g.rule == G.RULE


def test_with_rates_splits_test_and_easy_check(texts) -> None:
    G.derive_round(300)
    st = RoleStats(rows=2, passes=1, pass_needs_review=0, fail_looks_right=0, cap_hits=0, guess_rate=0.5,
                   guess_rate_on_pass=0.0, figure_remark_rate=0.0, tokens_p50=1, tokens_p90=1)
    rr = RolloutRound(round=300, roles={"head": st, "head_anchor": st, "winner": st}, false_pass_rate=0.0)
    out = G.with_rates(300, rr)
    assert out.roles["head"].answer_guess_rate == 0.5 and out.roles["head"].trial_step_rate == 0.5
    assert out.roles["head"].answer_guess_rate_on_pass == 0.0 and out.roles["head"].old_guess_rate == 0.5
    assert out.roles["head_anchor"].answer_guess_rate == 0.5 and out.roles["head_anchor"].trial_step_rate == 0.0
    assert out.roles["winner"].answer_guess_rate == 0.0
    blind = RolloutRound(round=301, roles={"head": st}, false_pass_rate=0.0)
    assert G.with_rates(301, blind).roles["head"].answer_guess_rate is None


# ---------------------------------------------------------------------------------------------------------------
# Real data: the counts recomputed the slow way


def _slow(text: str) -> tuple[bool, bool]:
    """(old rule, answer guess by the phrase) with the rules run on the whole text, no windows."""
    return bool(re.search(G.OLD, text)), bool(G.STRICT_GUESS.search(text) or G.STRICT_MUST.search(text))


@needs_cache
def test_r175_file_counts_slowly() -> None:
    """Round 175's crowned file (uid 141): the shares of its summary recounted from the cached file's rows."""
    s = MB.read_summary(175)
    if s is None or s.answer_guess_rate is None:
        pytest.skip("no derived batch summary with the split guess shares for round 175")
    rows = catalog_mod.batch_rows(store.batch(175))
    v = G.verdicts()
    old = answer = trial = 0
    for r in rows:
        o, a = _slow(r.output)
        if a and v:  # with verdicts, the rule's own candidates decide
            a = G.flags(G.marks(r.output)[0], v)[0]
        old, answer, trial = old + o, answer + a, trial + (o and not a)
    assert s.uid == 141 and s.n_rows == len(rows) == 128
    assert (s.old_guess_rate, s.answer_guess_rate, s.trial_step_rate) == pytest.approx(
        (old / len(rows), answer / len(rows), trial / len(rows)))
    assert round(s.old_guess_rate * 100, 1) == 22.7  # the owner's reading: 29 rows, most of them trial steps


@needs_cache
def test_r183_answers_count_slowly() -> None:
    """Round 183's test answers of the defending model: the marks stored once, recounted from the full texts."""
    if G.read_round(183) is None or "head" not in G.read_round(183).kinds:
        pytest.skip("round 183's guess marks are not derived (python3 -m affinewatch.guess)")
    d = store.draw(183)
    anchors = set(d.anchor_positions)
    counts = {"test": [0, 0, 0, 0], "anchor": [0, 0, 0, 0]}  # answers, old rule, answer guess, trial step
    for p in sorted((fulltext.round_dir(183) / "head").glob("*.json.gz")):
        x = fulltext.read_item(p)
        o, a = _slow(x["text"])
        c = counts["anchor" if x["pos"] in anchors else "test"]
        c[0], c[1], c[2], c[3] = c[0] + 1, c[1] + o, c[2] + a, c[3] + (o and not a)
    for group, (n, o, a, t) in counts.items():
        g = G.round_guesses(183, "head", {}, group)
        assert (g.answers, len(g.answer_guess), len(g.trial_step)) == (n, a, t), group
    assert counts["test"][0] == 4000 and counts["anchor"][0] == 600
