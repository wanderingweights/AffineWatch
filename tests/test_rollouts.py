"""Tests for affinewatch.rollouts: the answer normaliser (offline) and r181 facts (skipped when not derived)."""

from __future__ import annotations

from pathlib import Path

import orjson
import pytest

from affinewatch import rollouts as R
from affinewatch.models import ConsensusWrong, RolloutRound, Shard


# (extracted answer, gold key) pairs taken from the r181 head/winner archives and the earlier training-file
# residual list of the earlier analysis. These differ only in formatting and must match.
SAME = [
    (r"\frac{(p-1)(p-5)}{24}", r"T=\dfrac{(p-1)(p-5)}{24}"),
    (r"\textbf{(D)}", "D"),
    ("5", "R=5"),
    ("2n-1", r"\( r_n = 2n - 1 \)"),
    (r"\frac{3\pi}{2}", r"\(\frac{3}{2}\pi\)"),
    (r"\left[-\frac{1}{2}, \infty\right)", r"[-\frac{1}{2},+\infty)"),
    (r"k\pi", r"x = k\pi"),
    (r"1, \frac{15}{13}", r"\,1\quad\text{or}\quad\frac{15}{13}\,"),
    (r"\{1, 2, 8, 128, 32768, 2147483648\}", r"\,n=1,\;2,\;8,\;128,\;32768,\;2147483648\,"),
    (r"30^\circ, 60^\circ, 90^\circ", "90,60,30"),
    (r"8\sqrt{2} - \pi - 4", r"8\sqrt{2}-4-\pi"),
    (r"\$675", "675"),
    ("(225, 5)", r"\( x = 225, y = 5 \)"),
    ("(18,1)", r"(a,b)=(18,\,1)"),
    ("0.486", r"0.486\text{ (approximately)}"),
    (r"\frac{2600}{3}", r"\(\frac{2600}{3}\) miles"),
    ("2817928042905600000000", r"\(2^{40} \cdot 3^8 \cdot 5^8\)"),
    (r"\left(\frac{6}{5}, \frac{3}{5}\right)", r"(1.2,\;0.6)"),
    ("34359738368", "2^{35}"),
    ("20259001", r"\((\tfrac{9000}{2}+1)^2\)"),
    ("362880", "9!"),
    (r"\frac{1}{\lambda}", r"1/\lambda"),
    (r"n \ge 5", r"n\\geqslant5"),
    ("4.5", r"4.5 \\text{ cm}^2"),
    (r"\begin{pmatrix} 1 & 0 \\ 0 & 0 \\ 0 & 1 \end{pmatrix}", r"\begin{pmatrix}1&0\\0&0\\0&1\end{pmatrix}"),
    ("10.99609375", r"\(8 + \frac{767}{256}\)"),
    ("6.82", r"\displaystyle A\approx6.82\text{ cm}^{2}"),
    (r"73.2^\circ", r"\theta\approx 73.2^{\circ}"),
    (r"2\sqrt{2},\ 4\sqrt{2}", r"4 \sqrt{2}, 2 \sqrt{2}"),
    (r"\pm 2", "2 and -2"),
    ("(991, 990), (991, -990), (-991, 990)", "(991;990),(991;-990),(-991;990)"),
    (r"\frac{1440}{1427}", r"1\frac{13}{1427}"),
    ("11", "11.0"),
    (r"\dfrac{968}{5}", "193.6"),
    (r"\text{yes}", "Yes"),
    (r"\frac{1}{2}", "0.5"),
    ("1/2", "0.5"),
    ("2", "2.0"),
    ("1000", "1,000"),
    (r"\frac{180^\circ}{2N+1}", r"\displaystyle a=\frac{180^{\circ}}{2N+1}"),
    ("243247547065600", r"8\cdot\binom{50}{19}"),
    (r"(k-1)+\sqrt{(k-1)^{2}+1}", r"k-1 + \sqrt{(k-1)^2 + 1}"),
    (r"(n-k+3)2^{n-k-2}", r"(n-k+3) \cdot 2^{n-k-2}"),
    ("e^4 + 4\\cosh 2", r"\,e^{4}+4\cosh(2)\,"),
    ("72", r"72\mathrm{~}^{2}"),
    (r"n \text{ multiplications and } n \text{ additions}", r"\( n \) multiplications and \( n \) additions."),
    ("1, -1, -1, 1", r"\(a = 1, b = -1, c = -1, d = 1\)"),
]

# Pairs that differ in substance (the first two are known false passes of the official grader).
DIFFERENT = [
    ("Yartni", "Ytiran"),
    ("602+752=1354", "502+862=1364"),
    ("-3.45162018", "-3.45161964"),
    (r"\frac{261976}{459425}", "0.570226"),
    (r"3.2 \times 10^{-37}", r"\(3.2294 \cdot 10^{-37}\)"),
    (r"\displaystyle \frac{380!}{256\;348!}", r"\frac{380!}{348!(16!)^2}"),
    ("2008, 1964", "(1964, 2008)"),  # an ordered pair in the other order
    (r"m = u + 4v,\ n = 3u", r"\,m=3u,\qquad n=u+4v\,"),  # the same values bound to other names
    (r"\frac{1}{3}", "0.333"),
    ("-2", "2"),
    ("(1,2)", "[1,2]"),
    ("2^{10^{9}}", "1"),  # too large to evaluate: compared as text
    (r"\frac{2^{98}}{99!}", r"\frac{2}{99!}"),
    (r"P\;\approx\;4\times10^{-176}", r"4 \times 10^{-172}"),
    ("502+862=1364", "395 + 845 = 1240"),
]


# Clear false passes found in the r168..r182 archives (answer, key): certainly a different answer.
CLEAR = [
    ("Yartni", "Ytiran"),
    ("602+752=1354", "502+862=1364"),
    ("395 + 845 = 1240", "502+862=1364"),
    ("895 + 725 = 1620", "502+862=1364"),
    (r"4 \times 10^{-172}", r"P\;\approx\;4\times10^{-176}"),
    (r"\frac{380!}{348!}", r"\displaystyle \frac{380!}{256\;348!}"),
    (r"\frac{380!}{348! \cdot 512}", r"\displaystyle \frac{380!}{256\;348!}"),
    (r"\frac{2}{99!}", r"\displaystyle \frac{2^{98}}{99!}"),
    (r"\frac{4}{3^{97}+3}", r"\displaystyle \frac{2^{98}}{99!}"),
    (r"3.4 \times 10^{-176}", r"P\;\approx\;4\times10^{-176}"),
    ("8", "48"),
    ("170", "10"),
    ("3, 4, 6, 10", r"\,n=2,\;3,\;4,\;6,\;10\,"),  # a list of another length
    (r"\text{No}", "Yes"),
    ("(1,2)", "(2,1)"),  # a tuple in the other order
    ("2,3", "2,4"),
]

# Needs review, but not certainly wrong: tolerance passes, rounded keys, algebraic equivalents, synonyms.
NOT_CLEAR = [
    ("-3.45161958", "-3.45162018"),
    ("-0.4040376447", "-0.4040376453"),
    ("0.000648", "0.000648069"),
    (r"3.2 \times 10^{-37}", r"\(3.2294 \cdot 10^{-37}\)"),
    (r"4.2 \times 10^{-176}", r"P\;\approx\;4\times10^{-176}"),  # rounds to the 1-digit key
    (r"1.446 \times 10^{-26}", r"1.445105293\times10^{-26}\text{(approximately)}"),
    ("0.54", "0.5"),
    (r"\frac{4z^2}{(z^2+1)^2}", r"\( \frac{4z^{2}}{(1+z^{2})^{2}} \)"),
    (r"\sec\theta + \ln\left|\csc\theta - \cot\theta\right| + C",
     r"\frac{1}{\cos(\theta)}+\ln|\csc(\theta)-\cot(\theta)|+C"),
    (r"\frac{1}{\sqrt{2}}", r"\\frac{\\sqrt{2}}{2}"),
    (r"\text{true}", "Yes"),
    ("ba", "ab"),
    (r"\mathbb{Z}_4", r"\( C_{4} \)"),
    (r"\frac{3\pi}{4}", r"135^\circ"),
    ("845+395=1240", "395+845=1240"),
    ("12, 21, 252", "21,12,252or12,21,252"),  # the key lists alternatives
    (r"\text{The line segment } BC.", "BC"),
    (r"G \text{ is finite}", r"\( G \) must be finite."),
    ("converges", "yes"),
    (r"\frac{87172}{2277667}", r"\frac{\binom{41}{12}}{\binom{52}{12}}"),  # equal: not even review
    (r"(x^4 + 2x^3 + 2x^2 + 2x + 2)(x^4 - 2x^3 + 2x^2 - 2x + 2)",
     r"\((x^4 - 2x^3 + 2x^2 - 2x + 2)(x^4 + 2x^3 + 2x^2 + 2x + 2)\)"),
]


@pytest.mark.parametrize("answer,key", CLEAR)
def test_clear_false_pass(answer: str, key: str) -> None:
    assert not R.answers_match(answer, key)
    assert R.is_clear_false_pass(answer, key), (R.norm_answer(answer), R.norm_answer(key))


@pytest.mark.parametrize("answer,key", NOT_CLEAR)
def test_not_clear_false_pass(answer: str, key: str) -> None:
    assert not R.is_clear_false_pass(answer, key), (R.norm_answer(answer), R.norm_answer(key))


def test_consensus_classes() -> None:
    k = R.norm_answer(r"\\frac{3\\pi}{4}")
    assert R.consensus_class("135", r"135^\circ", k, r"\\frac{3\\pi}{4}") == "degrees_vs_radians"
    assert R.consensus_class("yes", r"\text{yes}", r"\infty", r"\infty") == "boolean_vs_other"
    assert R.consensus_class("no", "No", "yes", "Yes") == "other"
    assert R.consensus_class("8", "8", "48", "48") == "numeric"


@pytest.mark.parametrize("answer,key", SAME)
def test_normaliser_same(answer: str, key: str) -> None:
    assert R.answers_match(answer, key), (R.norm_answer(answer), R.norm_answer(key))
    assert R.answers_match(key, answer)


@pytest.mark.parametrize("answer,key", DIFFERENT)
def test_normaliser_different(answer: str, key: str) -> None:
    assert not R.answers_match(answer, key), (R.norm_answer(answer), R.norm_answer(key))


def test_normaliser_details() -> None:
    assert R.norm_answer(r"\boxed{\dfrac{1}{2}}") == "1/2"
    assert R.norm_answer(None) is None
    assert R.boxed_inner(r"\boxed{\frac{a}{\sqrt{b}}}") == r"\frac{a}{\sqrt{b}}"
    # terms inside absolute value bars and matrices are never reordered
    assert "|a-b|" in R.norm_answer(r"\ln|a-b|+c")
    assert R.norm_answer(r"\begin{pmatrix}2\\-1\end{pmatrix}") == r"\begin{pmatrix}2\\-1\end{pmatrix}"
    assert R.eval_number("2^3!") == 64 and R.eval_number("(2^3)!") == 40320
    assert R.eval_number("1/0") is None and R.eval_number("2^{x}") is None


def test_regex_windows_equal_reference() -> None:
    texts = [
        "Let me guess the answer is 3.",
        "I'll Guess: 4",
        "educated guess here",
        "no guessing needed",
        "We cannot see the figure, so assume a square.",
        "Without the diagram we proceed.",
        "No. The image shows nothing; figure out.",
        "Since the figure is not provided, we assume.",
        "nothing to see",
    ]
    for t in texts:
        assert R.has_guess(t) == bool(R.GUESS.search(t)), t
        assert R.has_figure_remark(t) == bool(R.FIG.search(t)), t


# ---------------------------------------------------------------------------------------------------------
# Facts of r181 (derived by `python3 -m affinewatch.rollouts --round 181`)


@pytest.fixture(scope="module")
def r181_facts() -> list[R.RolloutFact]:
    p = R.FACTS_DIR / "r000181.jsonl.zst"
    if not p.exists():
        pytest.skip("derived/rollout_facts/r000181.jsonl.zst not derived yet")
    return list(R.read_facts(181))


@pytest.fixture(scope="module")
def r181_round() -> RolloutRound:
    p = R.ROLLOUT_DIR / "r000181.json"
    if not p.exists():
        pytest.skip("derived/rollout/r000181.json not derived yet")
    return RolloutRound.model_validate_json(p.read_bytes())


def test_r181_row_counts(r181_facts: list[R.RolloutFact]) -> None:
    head = [f for f in r181_facts if f.role == "head"]
    assert len(head) == 4600
    assert sum(f.anchor for f in head) == 600
    assert sum(f.role == "winner" for f in r181_facts) == 2300


def test_r181_outcomes_match_round_file(r181_facts: list[R.RolloutFact]) -> None:
    rf = R.round_file(181)
    if rf is None:
        pytest.skip("public/rounds/r000181/round.json not cached")
    s0, s1 = rf["null_outcomes"]["box-0"]
    w = rf["winner_outcomes"][0]
    head = [f for f in r181_facts if f.role == "head"]
    win = [f for f in r181_facts if f.role == "winner"]
    assert sum(f.outcome == "P" for f in head) == s0.count("P") + s1.count("P")
    assert sum(f.outcome == "P" for f in win) == w.count("P")
    strings = {0: s0, 1: s1}
    task_ids = rf["draw"]["task_ids"]
    for f in head:
        assert strings[f.sample][f.pos] == f.outcome
        assert task_ids[f.pos] == f.qid
    for f in win:
        assert w[f.pos] == f.outcome


def test_clear_subset_every_round() -> None:
    rounds = R.facts_rounds()
    if not rounds:
        pytest.skip("no rollout facts derived yet")
    for n in rounds:
        rr = RolloutRound.model_validate_json((R.ROLLOUT_DIR / f"r{n:06d}.json").read_bytes())
        for role, st in rr.roles.items():
            assert st.clear_false_pass <= st.pass_needs_review <= st.passes, (n, role)
        assert rr.clear_false_pass_rate is not None and rr.clear_false_pass_rate <= rr.false_pass_rate


def test_r181_clear_rows_are_clear(r181_facts: list[R.RolloutFact]) -> None:
    clear = [f for f in r181_facts if f.review_flag == "clear_false_pass"]
    assert clear
    assert all(f.reward >= 1.0 and not f.key_match for f in clear)


def test_r181_rates(r181_round: RolloutRound) -> None:
    assert 0.005 <= r181_round.false_pass_rate <= 0.08
    # A lower bound: Yartni-type passes alone are a few per round; above 1% would mean the tier
    # picked up equivalent forms (the needs-review rate is 0.07).
    assert 0.0005 <= r181_round.clear_false_pass_rate <= 0.01
    assert 0.10 <= r181_round.roles["head"].old_guess_rate <= 0.30
    assert r181_round.roles["head"].rows == 4000
    assert r181_round.roles["head_anchor"].rows == 600
    assert r181_round.winner_vs_head_tokens is not None


def test_r181_known_false_pass_flagged(r181_facts: list[R.RolloutFact]) -> None:
    # immutable archive content: r181 holds passed rollouts answering "Yartni" for the key "Ytiran"
    yartni = [f for f in r181_facts if f.qid == "gen:3338" and f.outcome == "P" and f.answer_norm == "yartni"]
    assert yartni
    assert all(f.review_flag == "clear_false_pass" for f in yartni)


def test_r181_test_rows_shard() -> None:
    p = R.TEST_ROWS_DIR / "r000181.json"
    if not p.exists():
        pytest.skip("derived/test_rows/r000181.json not derived yet")
    raw = p.read_bytes()
    shard = Shard.model_validate_json(raw)
    assert len(raw) < 1_200_000
    assert shard.train_rows == []
    assert all(r.qid in shard.questions for r in shard.test_rows)
    flagged = [r for r in shard.test_rows if r.review_flag]
    assert flagged
    # quotas per kind, plus trained/random rows that happen to carry a flag
    for kind in ("clear_false_pass", "pass_needs_review", "fail_looks_right"):
        n_kind = sum(r.review_flag == kind for r in shard.test_rows)
        plain = sum(r.review_flag == kind and not ({"trained", "retest_trained"} & set(r.flags)) for r in shard.test_rows)
        assert n_kind >= 1 or kind != "pass_needs_review"
        assert plain <= R._QUOTA[kind] + R.RANDOM_ROWS
    assert any("trained" in r.flags for r in shard.test_rows)  # r181 test overlap is 18 questions
    q = next(iter(shard.questions.values()))
    assert len(q.head_outcomes) == 2


def test_consensus_states_follow_withdrawn_list(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """States are recomputed from the withdrawn list current at rebuild time (the list grows on refresh)."""
    if not R.CONSENSUS_PATH.exists():
        pytest.skip("derived/consensus_wrong.json not derived yet")
    first = orjson.loads(R.CONSENSUS_PATH.read_bytes())
    if not first:
        pytest.skip("no consensus-wrong questions")
    qid = first[0]["qid"]
    monkeypatch.setattr(R, "CONSENSUS_PATH", tmp_path / "consensus_wrong.json")
    monkeypatch.setattr(R, "withdrawn", lambda: {qid: "quality:test"})
    rows = {x.qid: x for x in R.rebuild_consensus()}
    assert rows[qid].state == "withdrawn" and rows[qid].withdrawn_reason == "quality:test"
    assert all(x.state == "in use" and x.withdrawn_reason is None for q, x in rows.items() if q != qid)


def test_consensus_wrong_file() -> None:
    if not R.CONSENSUS_PATH.exists():
        pytest.skip("derived/consensus_wrong.json not derived yet")
    rows = [ConsensusWrong.model_validate(x) for x in orjson.loads(R.CONSENSUS_PATH.read_bytes())]
    # mutable inputs (withdrawn list, which rounds are processed): only bounds and invariants
    if len(R.facts_rounds()) >= 15:
        assert len(rows) >= 100
    for x in rows:
        assert x.state in ("in use", "withdrawn")
        assert (x.state == "withdrawn") == (x.withdrawn_reason is not None)
    for x in rows:
        assert x.n_rollouts >= R.CONSENSUS_MIN_ROLLOUTS and x.share >= R.CONSENSUS_MIN_SHARE
        assert not R.answers_match(x.consensus_answer, x.key)
    numeric = [
        R.consensus_class(R.norm_answer(x.consensus_answer), x.consensus_answer, R.norm_answer(x.key), x.key)
        == "numeric"
        for x in rows
    ]
    keys = [(not num, -x.n_rollouts, -x.share) for num, x in zip(numeric, rows)]
    assert keys == sorted(keys)
    for x in rows:
        c = R.consensus_class(R.norm_answer(x.consensus_answer), x.consensus_answer, R.norm_answer(x.key), x.key)
        assert c not in ("boolean_vs_other", "degrees_vs_radians")
