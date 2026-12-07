"""Habits (affinewatch.habit_facts, affinewatch.habits).

Each habit on hand-made texts with near misses; the two sources (an archive row streamed, the full text kept from it)
giving the same numbers; the statistics against slow recomputation; the stream pass, the build and the box's backfill on
the synthetic remote of tests/test_new_rounds.py; the fixture; and, where the kept full texts of rounds 168 to 186 are
present (this laptop's data), three rounds recounted the slow way from their texts.
"""

from __future__ import annotations

import math
import random
import statistics
import subprocess
import sys
from collections.abc import Iterator
from fractions import Fraction
from pathlib import Path

import numpy as np
import orjson
import pytest

from affinewatch import config, estimator, fulltext, guess, habit_facts, habits, store
from affinewatch.habit_facts import AnswerIn, HabitFact
from affinewatch.models import GuessVerdict
from tests.test_new_rounds import Home, Remote, _tree, uids

FINAL = "\\boxed{5}"


def answer(text: str, extracted: str | None = FINAL, outcome: str = "P", **kw) -> AnswerIn:
    capped = outcome == "C"
    return AnswerIn(qid=kw.pop("qid", "math:0"), pos=kw.pop("pos", 0), role=kw.pop("role", "head"), outcome=outcome,
                    tokens=kw.pop("tokens", 100), capped=kw.pop("capped", capped),
                    finish_reason=kw.pop("finish_reason", "length" if capped else "stop"), extracted=extracted,
                    text=text, **kw)


def m(text: str, extracted: str | None = FINAL, **kw) -> HabitFact:
    return habit_facts.measure(answer(text, extracted, **kw))


def words(prefix: str, k: int) -> list[str]:
    return [f"{prefix}{i}" for i in range(k)]


# ---------------------------------------------------------------------------------------------------------------
# Each habit on hand-made texts


def test_cut_off_from_both_sources() -> None:
    row = {"task_id": "math:0", "task_pos": 3, "role": "head", "outcome": "C", "capped": True,
           "finish_reason": "length", "completion_text": "it goes on", "output_tokens": 64000}
    item = {"qid": "math:0", "pos": 3, "role": "head", "outcome": "C", "tokens": 64000, "text": "it goes on"}
    for a in (habit_facts.from_row(row), habit_facts.from_item(item)):
        assert a.capped and a.finish_reason == "length"
    passed = habit_facts.from_item({**item, "outcome": "P"})
    assert not passed.capped and passed.finish_reason == "stop"
    assert m("x", None, outcome="C").capped and not m("x").capped


def test_looping_counts_repeated_runs_in_the_last_fifth_only() -> None:
    run = words("r", 8)
    text = " ".join(words("w", 96) + run * 3)  # 120 words: the last fifth is the 24 words of the run, three times
    assert m(text).looping == pytest.approx(9 / 17)  # 17 runs of 8 words, the last 9 seen earlier in the last fifth
    early = " ".join(run * 3 + words("w", 96))  # the same repetition, but in the first four fifths
    assert m(early).looping == 0.0
    seven = words("s", 7)
    near = " ".join(words("w", 92) + seven + ["x0"] + seven + ["x1"] + words("y", 4))  # 7 words repeated: no 8-word run
    assert len(near.split()) == 112 and m(near).looping == 0.0
    before = " ".join(words("w", 90) + run + words("z", 22))  # the run occurs before the last fifth only
    assert m(before).looping == 0.0
    assert m("a b c").looping == 0.0 and m("").looping == 0.0  # a last fifth of fewer than 8 words has no run


def test_looping_is_a_rate_of_answers_whose_ending_mostly_repeats() -> None:
    """Restating a formula repeats words too, so only an answer whose ending is mostly repetition counts."""
    expansion = "1 \\cdot 3^4 + 2 \\cdot 3^3 + 1 \\cdot 3^2 + 1 \\cdot 3^1 + 0 \\cdot 3^0 = 147".split()[:20]
    tail = expansion + words("so", 10) + expansion  # 50 words: the expansion, a sentence, the expansion again
    restated = m(" ".join(words("w", 200) + tail))
    assert restated.looping == pytest.approx(13 / 43)  # its second time: 13 of the 43 runs, about 0.3
    assert habits.value_of(restated, "looping") == 0.0  # not a loop
    degenerate = m(" ".join(words("w", 400) + ["*"] * 100), None, outcome="C")
    assert degenerate.looping > 0.9 and habits.value_of(degenerate, "looping") == 1.0
    assert habits.HABITS[1].id == "looping" and habits.HABITS[1].kind == "rate"


def test_a_rare_rate_keeps_a_range_when_nothing_was_seen() -> None:
    head = [HabitFact(qid=f"q:{p}", pos=p, role="head", sample=s, outcome="P") for p in range(2000) for s in (0, 1)]
    entry = [HabitFact(qid=f"q:{p}", pos=p, role="winner", uid=1, outcome="P") for p in range(2000)]
    s = habits.summarise(181, head, [("winner", 1, True, entry)], set(range(2000)), lambda n: frozenset())
    v = s.defender.values["looping"]
    assert (v.v, v.se, v.k, v.n, v.lo) == (0.0, 0.0, 0, 4000, 0.0)
    assert v.hi == pytest.approx(estimator.wilson(0, 4000).hi) and v.hi > 0.0009  # never a zero range
    one = habits.rate_range(1, 4000, 1 / 4000, 1 / 4000)
    assert one[0] == 0.0 < one[1] < 1.0  # within 0 and 1 though the normal range goes below 0
    d = s.entries[0].diffs["looping"]
    assert (d.d, d.se, d.k, d.k_defender, d.n_defender) == (0.0, 0.0, 0, 0, 4000)
    assert d.lo < 0.0 < d.hi  # Newcombe's interval on 0 of 2,000 against 0 of 4,000
    nc = habits.newcombe(3, 2000, 1, 4000)
    assert nc is not None and nc[0] == pytest.approx(3 / 2000 - 1 / 4000) and nc[1] < nc[0] < nc[2]
    h = habits.publish([habits.RoundHabits(round=n, entries=[e.model_copy(deep=True) for e in s.entries])
                        for n in (171, 172)], untrusted=set(), merged={172}, crowns={171, 172}, generated_at=0)
    p = h.pooled["looping"]
    assert p.crowns == 2 and p.d == 0.0 and p.lo < 0.0 < p.hi  # the t-range is zero here; the counts' range is not
    c = h.pooled["checking"]
    assert c.lo == c.hi == 0.0  # a count habit keeps the crown-clustered range alone


def test_overthinking_is_the_share_after_the_first_statement_of_the_final_answer() -> None:
    first = "Working. So the answer is 5."
    text = first + "\n" + "Checking it again. " * 20 + "\n\\boxed{5}"
    after = len(text) - (text.index("the answer is 5") + len("the answer is 5."))
    assert m(text).overthinking == pytest.approx(after / len(text))
    earlier_other = "So the answer is 7.\n" + "More work. " * 20 + "\\boxed{5}"  # 7 is not the final answer
    assert m(earlier_other).overthinking == pytest.approx(0.0)
    isnt = "The answer isn't 5 yet.\n" + "More work. " * 20 + "\\boxed{5}"  # "isn't" states nothing
    assert m(isnt).overthinking == pytest.approx(0.0)
    words_not_value = "The answer is not 5, clearly.\n" + "More. " * 20 + "\\boxed{5}"  # words, not a value
    assert m(words_not_value).overthinking == pytest.approx(0.0)
    assert m("No answer here.", None).overthinking is None  # no final answer: no value
    conditional = "If the answer is 5, then n = 3.\n" + "More work. " * 20 + "\\boxed{5}"  # a condition, no statement
    assert m(conditional).overthinking == pytest.approx(0.0)
    colon = "So n = 5. Answer: 5. Now let me write it up.\n" + "Write-up. " * 20 + "\\boxed{5}"
    assert m(colon).overthinking == pytest.approx(1 - (colon.index("Answer: 5.") + len("Answer: 5.")) / len(colon))
    should = "So the answer should be 5. Checking.\n" + "More. " * 20 + "\\boxed{5}"
    assert m(should).overthinking > 0.5
    assert m("The answer is 5.", "5").overthinking == pytest.approx(0.0)


def test_flip_flops_count_the_other_values_stated() -> None:
    text = "The answer is 3. Hmm, \\boxed{7}. No: the answer is 3 again. Finally \\boxed{5}"
    assert m(text).flip_flops == 2  # 3 and 7, each once
    assert m("The answer is \\boxed{7}. Then \\boxed{5}").flip_flops == 1  # "the answer is \boxed{7}" is one statement
    assert m("The answer is $5$. So \\boxed{ 5 }").flip_flops == 0  # the same value once normalised
    assert m("The answer is a nice number. \\boxed{5}").flip_flops == 0  # words are not a value
    assert m("Perhaps \\boxed{7}.", None).flip_flops is None  # no final answer: no value
    assert m("If answer is 4, then no. Maybe the answer is 6? Suppose the answer is 9. \\boxed{5}").flip_flops == 0
    assert m("Final answer: \\boxed{...} as asked. \\boxed{?} \\boxed{5}").flip_flops == 0  # no letter or digit


def test_no_final_answer_is_a_stop_with_no_box_and_nothing_extracted() -> None:
    assert m("I cannot finish this.", None).no_final
    assert not m("Then \\boxed{", None).no_final  # a box was opened
    assert not m("It goes on and on", None, outcome="C").no_final  # cut off, not stopped by itself
    assert not m("It is 5.", "\\boxed{5}").no_final  # the grader extracted an answer
    assert not m("I cannot finish this.", "  ", finish_reason="length").no_final


def test_checking_counts_the_answer_saying_it_checks_itself() -> None:
    text = ("Let me verify this. Let's double-check: fine. I should recheck the sum. A sanity check helps. "
            "Let me just make sure. We need to check that n is odd. Check. Verify that x > 0. Double check: ok.")
    assert m(text).checking == 6  # verify, double-check, recheck, sanity check, make sure, double check
    assert m("We need to check whether n is even; checking each case. Check: 5 = 5.").checking == 0


def test_guessing_is_affinewatch_guess_answer_guess(monkeypatch: pytest.MonkeyPatch) -> None:
    guessed = m("Without the diagram I cannot determine the angle, so my best guess is 5. \\boxed{5}")
    trial = m("Let's guess the form x = ab, then check it: it works. \\boxed{5}")  # a trial step, not an answer guess
    assert len(guessed.guess) == 1 and not trial.guess
    assert habits.value_of(guessed, "guessing") == 1.0 and habits.value_of(trial, "guessing") == 0.0
    monkeypatch.setattr(guess, "verdicts", lambda: {guessed.guess[0]: GuessVerdict(answer_guess=False, p=0.1)})
    assert habits.value_of(guessed, "guessing") == 0.0  # a validated verdict overrules the phrase
    assert habits.publish([], set(), set(), set(), 0).guess_judged


def test_facts_of_another_guess_rule_are_measured_again(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(habit_facts, "FACTS_DIR", tmp_path)
    p = habit_facts.write_facts(200, "head", [m("\\boxed{5}")])
    assert habit_facts.facts_current(p) and len(habit_facts.read_facts(p)) == 1
    monkeypatch.setattr(guess, "RULE", guess.RULE + 1)
    assert not habit_facts.facts_current(p) and habit_facts.read_facts(p) == []


def test_consistency_and_lengths_from_a_round_summary() -> None:
    def fact(pos: int, sample: int, final: str | None, outcome: str = "P", tokens: int = 100) -> HabitFact:
        return HabitFact(qid=f"math:{pos}", pos=pos, role="head", sample=sample, outcome=outcome, tokens=tokens,
                         final=habit_facts.final_hash(final) if final is not None else None)

    head = [fact(0, 0, "5"), fact(0, 1, "5"), fact(1, 0, "5"), fact(1, 1, "7", "F", 300),
            fact(2, 0, None, "C", 900), fact(2, 1, None, "C", 900), fact(3, 0, "1"), fact(4, 0, "2", "E")]
    s = habits.summarise(200, head, [], scored={0, 1, 2, 3, 4})
    v = s.defender.values["consistency"]
    assert (v.v, v.n) == (pytest.approx(1 / 3), 3)  # same at 0; different at 1; no final answers at 2 is not the same
    assert s.defender.answers == 7 and s.defender.questions == 4  # E is no answer; 3 has one answer
    assert (s.defender.tokens_passed.median, s.defender.tokens_passed.n) == (100.0, 4)
    assert (s.defender.tokens_failed.median, s.defender.tokens_failed.n) == (900.0, 3)


# ---------------------------------------------------------------------------------------------------------------
# The two sources on the same answers


TEXTS = [
    ("<think>Let me check. So the answer is 3.</think> Wait, let me verify. \\boxed{4}", "\\boxed{4}", "P"),
    (" ".join(words("w", 400) + words("r", 8) * 12), "\\boxed{2}", "F"),
    ("It runs out of length " * 50, None, "C"),
    ("No final answer at all.", None, "F"),
    ("", None, "E"),
]


def test_a_streamed_row_and_its_kept_text_give_the_same_numbers() -> None:
    for i, (text, extracted, outcome) in enumerate(TEXTS):
        row = {"task_id": f"math:{i}", "task_pos": i, "role": "head", "sample_index": i % 2, "outcome": outcome,
               "output_tokens": 50 + i, "capped": outcome == "C",
               "finish_reason": "length" if outcome == "C" else "stop",
               "extracted_answer": extracted, "completion_text": text}
        kept = fulltext.answer_record(200, "head", row).model_dump()  # what fulltext.AnswerSink keeps
        assert habit_facts.measure(habit_facts.from_row(row)) == habit_facts.measure(habit_facts.from_item(kept)), i
        entry = fulltext.answer_record(200, "entry", {**row, "role": "entry"}, 2011).model_dump()
        assert (habit_facts.measure(habit_facts.from_row({**row, "role": "entry"}, 2011))
                == habit_facts.measure(habit_facts.from_item(entry))), i


# ---------------------------------------------------------------------------------------------------------------
# The statistics against slow recomputation


def groups_of(seed: int, k: int = 40) -> list[list[float]]:
    rng = random.Random(seed)
    return [[float(rng.randint(0, 9)) for _ in range(rng.choice((1, 2, 2)))] for _ in range(k)]


def test_clustered_mean_against_an_exact_recount() -> None:
    for seed in range(5):
        groups = groups_of(seed)
        values = [Fraction(int(x)) for g in groups for x in g]
        mean = sum(values) / len(values)
        totals = [sum(Fraction(int(x)) - mean for x in g) for g in groups]
        var = Fraction(len(groups), len(groups) - 1) * sum(t * t for t in totals) / len(values) ** 2
        got = habits.clustered_mean(groups)
        assert got.v == pytest.approx(float(mean)) and got.se == pytest.approx(math.sqrt(var)) and got.n == len(values)
    assert habits.clustered_mean([]).v is None and habits.clustered_mean([[3.0]]).se is None


def test_clustered_median_against_a_loop_with_the_same_draws() -> None:
    groups = groups_of(9)
    got = habits.clustered_median(groups, seed=181)
    rng = np.random.default_rng(181)
    picks = rng.integers(0, len(groups), size=(habits.BOOTSTRAP, len(groups)))
    medians = [statistics.median([x for i in row for x in groups[i]]) for row in picks]
    assert got.v == statistics.median([x for g in groups for x in g])
    assert got.se == pytest.approx(statistics.stdev(medians))


def test_paired_differences_against_a_slow_recount() -> None:
    rng = random.Random(3)
    head, entry = [], []
    for pos in range(30):
        for s in (0, 1):
            head.append(HabitFact(qid=f"q:{pos}", pos=pos, role="head", sample=s, outcome="P",
                                  tokens=rng.randint(100, 900), checking=rng.randint(0, 5)))
        entry.append(HabitFact(qid=f"q:{pos}", pos=pos, role="winner", uid=7, outcome="F",
                               tokens=rng.randint(100, 900), checking=rng.randint(0, 5)))
    own = frozenset({"q:1", "q:2", "q:3"})
    s = habits.summarise(201, head, [("winner", 7, True, entry)], set(range(30)), lambda n: own)
    e = s.entries[0]
    assert (e.uid, e.role, e.file_known, e.questions) == (7, "winner", True, 27)
    for h, attr in (("checking", "checking"), ("length", "tokens")):
        xs = [getattr(f, attr) - statistics.fmean(getattr(g, attr) for g in head if g.pos == f.pos)
              for f in entry if f.qid not in own]
        d = e.diffs[h]
        assert d.d == pytest.approx(statistics.fmean(xs)) and d.n == 27
        assert d.se == pytest.approx(statistics.stdev(xs) / math.sqrt(27))


def test_the_pooled_range_uses_students_t_on_crowns_minus_one() -> None:
    assert habits.t975(1) == 12.7062 and habits.t975(5) == 2.5706 and habits.t975(30) == 2.0423
    assert habits.t975(100) == pytest.approx(1.9840, abs=2e-4)
    assert habits.t975(10_000) == pytest.approx(1.9602, abs=2e-4)
    ds = [0.02, -0.01, 0.04, 0.01]
    p = habits.pooled_range(ds)
    h = 3.1824 * statistics.stdev(ds) / 2
    assert (p.d, p.lo, p.hi, p.crowns) == (pytest.approx(0.015), pytest.approx(0.015 - h), pytest.approx(0.015 + h), 4)
    assert habits.pooled_range([0.3]) == habits.Pooled(d=0.3, crowns=1) and habits.pooled_range([]) == habits.Pooled()


def test_publish_flags_trust_and_merges_and_pools_trusted_merged_crowns_only() -> None:
    def rh(n: int, uid: int, d: float) -> habits.RoundHabits:
        return habits.RoundHabits(round=n, entries=[habits.EntryHabits(
            uid=uid, role="winner", file_known=True, questions=10, diffs={"checking": habits.Diff(d=d, se=0.1, n=10)})])

    rounds = [rh(171, 1, 1.0), rh(172, 2, 3.0), rh(173, 3, 50.0), rh(163, 4, 99.0)]
    h = habits.publish(rounds, untrusted={(173, 3)}, merged={172, 173}, crowns={171, 172, 173}, generated_at=5)
    assert [r.round for r in h.rounds] == [163, 171, 172, 173] and (h.first_round, h.last_round) == (163, 173)
    assert [r.merged for r in h.rounds] == [False, False, True, True]
    assert [e.trusted for r in h.rounds for e in r.entries] == [True, True, True, False]
    assert h.pooled["checking"].d == 2.0 and h.pooled["checking"].crowns == 2  # 163 not merged, 173 untrusted


# ---------------------------------------------------------------------------------------------------------------
# The stream pass, the build and the backfill on the synthetic remote


@pytest.fixture
def home(tmp_path: Path) -> Iterator[Home]:
    remote = Remote(tmp_path / "remote")
    try:
        h = Home(tmp_path / "home", remote, tmp_path / "touches.log")
        for n in (200, 201):  # 200 crowned, 201 not (its best entry, queue position 0, is read)
            h.close_round(n)
            remote.publish(n)
        out = h.run("derive", "--archives", "2", "--new", "0")
        assert out.returncode == 0 and h.read() == [200, 201], out.stdout + out.stderr
        yield h
    finally:
        remote.close()


def facts_dir(home: Home) -> Path:
    return home.root / "derived" / "habit_facts"


def kept(home: Home, n: int, kind: str) -> list[HabitFact]:
    d = home.root / "dist" / "data" / "full" / config.round_id(n) / kind
    return sorted((habit_facts.measure(habit_facts.from_item(fulltext.read_item(p))) for p in d.glob("*.json.gz")),
                  key=lambda f: (f.pos, f.sample))


def streamed(home: Home, n: int, kind: str) -> list[HabitFact]:
    return sorted(habit_facts.read_facts(facts_dir(home) / config.round_id(n) / f"{kind}.jsonl.zst"),
                  key=lambda f: (f.pos, f.sample))


BEST = f"entry-u{uids(201)[0]}"
KINDS = {200: ["head", "winner"], 201: [BEST, "head"]}


def test_the_stream_pass_measures_every_answer_and_the_build_publishes(home: Home) -> None:
    for n, kinds in KINDS.items():
        assert sorted(p.name for p in (facts_dir(home) / config.round_id(n)).iterdir()) == [
            f"{k}.jsonl.zst" for k in kinds]
        for kind in kinds:
            got = streamed(home, n, kind)
            assert got and got == kept(home, n, kind), (n, kind)  # the stream and the kept texts agree
    assert len(streamed(home, 200, "head")) == 12  # six questions, two samples
    out = home.run("build")
    assert out.returncode == 0, out.stdout + out.stderr
    h = habits.Habits.model_validate_json((home.root / "dist" / "data" / "habits.json").read_bytes())
    assert [r.round for r in h.rounds] == [200, 201] and [x.id for x in h.habits] == [x.id for x in habits.HABITS]
    r200, r201 = h.rounds
    assert r200.defender.answers == 10 and r200.defender.questions == 5  # the easy check is left out
    assert [(e.role, e.uid, e.file_known) for e in r200.entries] == [("winner", uids(200)[0], True)]
    assert [(e.role, e.uid, e.file_known) for e in r201.entries] == [("entry", uids(201)[0], False)]
    assert r200.defender.values["guessing"].k == 0 and not h.guess_judged  # no answer guesses; phrases alone decide
    core = orjson.loads((home.root / "dist" / "data" / "core.json").read_bytes())
    assert "habits" not in core  # a file of its own

    saved = {(n, k): streamed(home, n, k) for n, kinds in KINDS.items() for k in kinds}
    for p in facts_dir(home).rglob("*.jsonl.zst"):  # as on a laptop: only the kept texts
        p.unlink()
    out = home.run("derive", "--new", "0")
    assert out.returncode == 0 and "habits: 2 rounds measured from their kept texts, 2 rounds summarised" in (
        out.stdout), out.stdout + out.stderr
    assert {key: streamed(home, *key) for key in saved} == saved  # the local source gives the stream's numbers


def test_the_backfill_measures_again_only_what_is_missing(home: Home) -> None:
    for p in facts_dir(home).rglob("*.jsonl.zst"):  # rounds read before there were habits
        p.unlink()
    trees = ("cache", "derived", "dist", "dist.store", "state")
    before = {t: _tree(home.root / t) for t in trees}
    asked = len(home.remote.requests)
    out = home.run("habits", "--backfill", "200")
    assert out.returncode == 0, out.stdout + out.stderr
    assert "r200: habits of head, winner in " in out.stdout and f"r201: habits of head, {BEST} in " in out.stdout, (
        out.stdout)
    assert "MB read" in out.stdout and "backfill: 2 rounds measured" in out.stdout
    for n, kinds in KINDS.items():
        for kind in kinds:
            assert streamed(home, n, kind) == kept(home, n, kind), (n, kind)
    after = {t: _tree(home.root / t) for t in trees}
    for t in trees:  # nothing else written
        changed = {k for k in before[t].keys() | after[t].keys() if before[t].get(k) != after[t].get(k)}
        assert all(k.startswith("habit_facts/") for k in changed) if t == "derived" else not changed, (t, changed)
    assert sorted(set(home.remote.requests[asked:])) == sorted({
        "public/rollouts/index.json", "public/rollouts/gate/r000200/head.jsonl.gz",
        "public/rollouts/gate/r000200/winner.jsonl.gz", "public/rollouts/gate/r000201/head.jsonl.gz",
        "public/rollouts/gate/r000201/entries/0.jsonl.gz"})

    asked = len(home.remote.requests)  # resumable: a second run streams nothing
    out = home.run("habits", "--backfill", "200")
    assert out.returncode == 0 and "habits of" not in out.stdout, out.stdout
    assert home.remote.requests[asked:] == ["public/rollouts/index.json"]

    (facts_dir(home) / config.round_id(201) / "head.jsonl.zst").unlink()
    home.remote.publish(201, cut="head.jsonl.gz")  # served one row short of what index.json lists
    out = home.run("habits", "--backfill", "201")
    assert out.returncode == 1 and "FAILED: head (11 rows, index.json lists 12)" in out.stdout, out.stdout
    assert not (facts_dir(home) / config.round_id(201) / "head.jsonl.zst").exists()  # nothing written for it
    home.remote.publish(201)
    out = home.run("habits", "--backfill", "201")
    assert out.returncode == 0 and "r201: habits of head in " in out.stdout, out.stdout
    assert streamed(home, 201, "head") == kept(home, 201, "head")


# ---------------------------------------------------------------------------------------------------------------
# The fixture


@pytest.mark.skipif(not (config.ROOT / "seed").exists(), reason="seed/ not in this checkout")
def test_the_fixture_has_habits(tmp_path: Path) -> None:
    run = subprocess.run([sys.executable, str(config.ROOT / "tests" / "make_fixture.py"), "--out", str(tmp_path)],
                         capture_output=True, text=True, timeout=600)
    assert run.returncode == 0, run.stderr[-3000:]
    h = habits.Habits.model_validate_json((tmp_path / "data" / "habits.json").read_bytes())
    assert len(h.rounds) >= 6 and any(r.merged for r in h.rounds)
    assert all(r.defender.questions_same and r.defender.values_same for r in h.rounds)
    assert h.pooled["length"].crowns >= 2 and h.pooled["length"].lo is not None
    assert any(r.entries for r in h.rounds)


# ---------------------------------------------------------------------------------------------------------------
# Real data: three rounds recounted the slow way from their kept texts


def real_rounds() -> list[int]:
    have = [n for n in habit_facts.iter_kept_rounds() if 168 <= n <= 186]
    return [have[0], have[len(have) // 2], have[-1]] if len(have) >= 3 else []


def looping_slow(text: str) -> float:
    w = text.split()
    tail = w[len(w) - math.ceil(len(w) / 5):] if w else []
    seen: set[tuple[str, ...]] = set()
    repeated = total = 0
    for i in range(len(tail) - 7):
        run = tuple(tail[i:i + 8])
        repeated += run in seen
        total += 1
        seen.add(run)
    return repeated / total if total else 0.0


@pytest.mark.skipif(not real_rounds(), reason="the kept full texts of rounds 168 to 186 are not here")
def test_three_real_rounds_recounted_from_their_texts() -> None:
    for n in real_rounds():
        d = fulltext.round_dir(n) / "head"
        items = [fulltext.read_item(p) for p in sorted(d.glob("*.json.gz"))]
        scored = set(store.draw(n).gate_positions)
        facts = [habit_facts.measure(habit_facts.from_item(i)) for i in items]
        s = habits.summarise(n, facts, [], scored)
        by_pos: dict[int, list[dict]] = {}
        for i in items:
            if i["pos"] in scored and i["outcome"] in "PFC":
                by_pos.setdefault(i["pos"], []).append(i)
        answers = [i for v in by_pos.values() for i in v]
        assert s.defender.answers == len(answers) and s.defender.questions == len(by_pos)
        loops = [looping_slow(i["text"]) for i in answers]
        assert s.defender.values["looping"].v == pytest.approx(statistics.fmean(loops))
        assert s.defender.values["cut_off"].v == pytest.approx(sum(i["outcome"] == "C" for i in answers) / len(answers))
        assert s.defender.values["length"].v == statistics.median(float(i["tokens"]) for i in answers)
        same = [v for v in by_pos.values() if len(v) == 2]
        agree = [habit_facts._norm(a["extracted"]) is not None
                 and habit_facts._norm(a["extracted"]) == habit_facts._norm(b["extracted"]) for a, b in same]
        assert s.defender.values["consistency"].v == pytest.approx(sum(agree) / len(agree))
