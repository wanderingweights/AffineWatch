"""Crowned training files (metrics_batch) against known values from real data.

Most tests read the derived files (``derive_round`` writes them on first use and skips them afterwards), so the
suite costs a full derive only once.
"""

from __future__ import annotations

import pytest

from affinewatch import catalog, config, fetch, metrics_batch as mb, store
from affinewatch.catalog import Catalog, Question
from affinewatch.models import CHARS_BINS, BatchSummary, Shard

pytestmark = pytest.mark.skipif(not fetch.cache_path(config.round_rel(181)).exists(),
                                reason="cache not populated; run `python3 -m affinewatch refresh`")

# The 26 crowned files published when these tests were written. Later crowns are derived too, but only these
# carry exact expectations. Values that depend on lists that grow after a round closed (the withdrawn list, the
# audit) are checked with lower bounds and invariants only.
KNOWN_CROWNS = [132, 133, 134, 135, 138, 139, 141, 142, 144, 145, 147, 149, 151, 152, 153, 158, 160, 163, 168, 171,
                172, 173, 175, 176, 179, 181]
KNOWN_TEST_OVERLAP = {160: 18, 163: 351, 168: 12, 171: 13, 172: 11, 173: 23, 175: 16, 176: 11, 179: 16, 181: 18}
ORDINARY = [n for n in KNOWN_TEST_OVERLAP if n != 163]


def summary(n: int) -> BatchSummary:
    s = mb.derive_round(n)
    assert s is not None
    return s


def shard(n: int) -> Shard:
    mb.derive_round(n)
    sh = mb.read_shard(n)
    assert sh is not None
    return sh


@pytest.mark.parametrize("n,expected", sorted(KNOWN_TEST_OVERLAP.items()))
def test_test_overlap(n: int, expected: int) -> None:
    assert summary(n).test_overlap == expected


def test_r172_overlap_counts_no_anchor() -> None:
    # 11 on the gate draw; the 12th trained question was one of the anchors
    cat = catalog.load_catalog()
    trained = catalog.batch_prompt_ids(store.batch(172), cat)
    d = store.draw(172)
    assert len(trained & set(d.task_ids)) == 12
    assert summary(172).test_overlap == 11


def test_expected_overlap_matches_chance() -> None:
    for n in KNOWN_TEST_OVERLAP:
        s = summary(n)
        assert s.test_overlap_expected is not None and s.test_overlap_p is not None
        assert s.test_overlap_expected / 2 <= s.test_overlap <= s.test_overlap_expected * 2, n
        assert s.test_overlap_p > 0.01, n
    s = summary(163)
    assert 300 < s.test_overlap_expected < 420  # 351 of 1,848 prompts is chance


def test_key_exposure() -> None:
    s = summary(163)
    assert s.key_exposure_test >= 0.97
    assert s.key_exposure_retest is None  # r164 made no decision and has no draw
    for n in (175, 181):
        s = summary(n)
        assert s.key_exposure_test < 0.02
        assert s.test_overlap / 2000 <= s.key_exposure_test  # at least the trained-and-tested share
        assert s.key_exposure_retest is not None and s.key_exposure_retest < 0.02


def test_retest_r181_r163() -> None:
    s = summary(181)
    assert s.retest_round == 182
    assert s.excluded_reported == 4 and s.excluded_replayed == 4
    assert s.retest_overlap is not None and s.retest_overlap >= s.excluded_reported
    s = summary(163)
    assert s.retest_round == 164
    assert s.excluded_reported == 1001
    assert s.retest_overlap is None


def test_retest_round_is_the_one_naming_the_crown() -> None:
    rt = mb.retest_rounds()
    for crown in KNOWN_CROWNS:
        k = rt[crown]
        assert store.round(k)["confirmation"]["pending_round_id"] == config.round_id(crown)
        assert summary(crown).retest_round == k


def test_r163_shape() -> None:
    s = summary(163)
    assert s.n_sft == 2630 and s.n_rows == 2630
    assert s.n_prompts == 1848
    assert s.unmapped == 0 and s.near_dup_unmapped == 0


def test_recitation() -> None:
    s = summary(163)
    assert s.recite_share > 0.05
    assert s.recite_rows_foreign >= 1000
    assert s.recite_share_incl_own >= s.recite_share
    s = summary(175)
    assert s.recite_share < 0.02
    # The validator's own measure (active pool, own prompt excluded) gives 0.0206 for r175's worst row; the
    # earlier hand analysis reported 0.046 with a different tokeniser and the whole catalog as its index.
    assert 0.01 < s.recite_max_row_share < 0.05
    for n in ORDINARY:
        assert summary(n).recite_share < 0.05, n


def test_other_questions_keys() -> None:
    s = summary(163)
    assert s.foreign_key_rows == s.n_rows == 2630
    for n in KNOWN_CROWNS:
        if n != 163:
            assert summary(n).foreign_key_rows == 0, n


def test_gain_trained_untrained() -> None:
    s = summary(163)
    assert abs(s.gain_trained.delta - 0.373) < 0.002
    assert abs(s.gain_untrained.delta - 0.248) < 0.002
    s = summary(181)
    assert abs(s.gain_trained.delta - 0.149) < 0.002 and s.gain_trained.n == 18
    assert abs(s.gain_untrained.delta - 0.019) < 0.002
    assert s.gain_trained.n + s.gain_untrained.n == 2000


def test_r181_mix_and_shares() -> None:
    s = summary(181)
    assert s.mix == {"miner": 70, "original": 4, "screened": 6}
    assert s.n_prompts == 80 and s.n_rows == 160
    assert abs(s.miner_share - 70 / 80) < 1e-12
    assert sum(s.mix_pool.values()) == 10_000 and abs(s.pool_coverage - 80 / 10_000) < 1e-12
    assert sum(s.mix_test.values()) == 2000
    assert s.rewards == {"0": 80, "1": 80}


def test_histograms() -> None:
    for n in (163, 181, 132):
        s = summary(n)
        assert len(s.solve_rate_hist) == 10 and len(s.solve_rate_hist_pool) == 10
        assert sum(s.solve_rate_hist) == sum(s.mix.values())  # every trained question has a value
        assert sum(s.solve_rate_hist_pool) == 10_000
        assert sum(s.solve_rate_hist_test) == 2000
        assert 0.0 <= s.solve_rate_median <= 1.0
        assert len(s.chars_hist_reward1) == len(CHARS_BINS) + 1
        assert sum(s.chars_hist_reward1) + sum(s.chars_hist_reward0) == s.n_rows
        assert s.chars_median <= s.chars_p90


def test_broken_trained() -> None:
    # grows with the withdrawn list (2 when first measured): lower bound plus the definition
    s = summary(175)
    trained = catalog.batch_prompt_ids(store.batch(175), catalog.load_catalog())
    assert s.broken_trained >= 2
    assert s.broken_trained == len(trained & mb.known_broken())
    assert abs(s.broken_trained_share - s.broken_trained / 64) < 1e-12
    sh = shard(175)
    for r in sh.train_rows:
        assert ("known_broken" in r.flags) == (r.qid in mb.known_broken())
    for qid, c in sh.questions.items():
        w = store.withdrawn().get(qid)
        assert c.withdrawn_reason == (w.reason if w else None)


def test_refresh_after_withdrawn_list_grows() -> None:
    n = 181
    before = summary(n)
    path = mb._inputs_path(n)
    seen = mb._read_inputs(n)
    assert seen is not None and seen.mutable == mb.mutable_key()
    stale = seen.model_copy(update={"mutable": "stale"})
    path.write_bytes(stale.model_dump_json().encode())  # as if the withdrawn list changed since
    after = summary(n)  # only the known-broken fields are recomputed
    assert mb._read_inputs(n).mutable == mb.mutable_key()
    assert after.model_dump(exclude={"broken_trained", "broken_trained_share"}) == \
        before.model_dump(exclude={"broken_trained", "broken_trained_share"})
    assert mb.read_shard(n).train_rows[0].head == shard(n).train_rows[0].head


def test_all_crowned_rounds_derived() -> None:
    assert set(KNOWN_CROWNS) <= set(store.batch_rounds())
    for n in KNOWN_CROWNS:
        s = summary(n)
        assert s.unmapped == 0, n
        assert s.uid == store.round(n)["winner_uid"]
        assert s.n_prompts >= sum(s.mix.values())
        sh = shard(n)
        assert (mb.TRAIN_ROWS_DIR / f"{config.round_id(n)}.json").stat().st_size <= mb.SHARD_MAX_BYTES, n


def test_shards() -> None:
    big = shard(163)
    assert len(big.train_rows) <= mb.LARGE_SAMPLE + mb.LARGE_FLAGGED
    assert sum(r.full is not None for r in big.train_rows) <= mb.FULL_ROWS
    assert all("cites_other_keys" in r.flags for r in big.train_rows)
    small = shard(181)
    assert [r.row for r in small.train_rows] == list(range(160))
    for sh in (big, small):
        assert {r.qid for r in sh.train_rows if r.qid} <= set(sh.questions)
        for r in sh.train_rows:
            if r.n_chars < mb.EXCERPT_HEAD + mb.EXCERPT_TAIL:
                assert r.tail == "" and len(r.head) == r.n_chars
            else:
                assert len(r.head) == mb.EXCERPT_HEAD and len(r.tail) == mb.EXCERPT_TAIL
            if r.reward == 1 and r.key_match is False:
                assert "reward1_answer_differs" in r.flags
    card = next(c for c in small.questions.values() if c.in_test)
    assert len(card.head_outcomes) == 2 and len(card.winner_outcome) == 1
    assert all(c.in_retest is not None for c in small.questions.values())
    assert all(c.in_retest is None for c in big.questions.values())


# ---------------------------------------------------------------------------------------------------------------
# Units


def _tiny_catalog() -> Catalog:
    problems = {
        "dapo:1": "Let $x$ be the number of red marbles in a jar holding forty marbles in total. If three quarters "
                  "of the marbles are blue, how many red marbles are there?",
        "dapo:2": "Find the sum of all positive integers $n$ less than one hundred such that $n^2 + 1$ is prime.",
        "gen:3": "A triangle has sides of length 5, 12 and 13. What is the radius of its inscribed circle?",
    }
    qs = {k: Question(id=k, group="original" if k.startswith("dapo") else "miner", prefix=k.split(":")[0], problem=v,
                      answer="10") for k, v in problems.items()}
    return Catalog(qs, frozenset(["dapo:1", "dapo:2"]), "tiny", 0)


def test_near_dup_synthetic() -> None:
    cat = _tiny_catalog()
    edited = catalog.PROMPT_PREFIX + cat["dapo:1"].problem.replace("forty", "fifty")
    assert cat.id_for_prompt(edited) is None
    qid, j = mb.best_shingle_match(edited, cat)
    assert qid == "dapo:1" and j >= 0.8
    unrelated = catalog.PROMPT_PREFIX + "Compute the determinant of the three by three identity matrix scaled by two."
    assert mb.near_dup_count([edited, unrelated], cat) == 1


def test_target_grams_reproduction() -> None:
    long_problem = " ".join(f"w{i}" for i in range(30))  # 21 word 10-grams
    short_problem = "solve x plus one equals two"
    vocab: dict[str, int] = {}
    for w in mb.words(long_problem) + mb.words(short_problem):
        vocab.setdefault(w, len(vocab))
    g = mb.TargetGrams(vocab)
    half = " ".join(f"w{i}" for i in range(20))  # the first 11 of 21 grams
    for t in (f"intro {half} outro", f"we must solve x plus one equals two now"):
        ids = mb.np.asarray([vocab.get(w, -1) for w in mb.words(t)], dtype=mb.np.int64)
        g.add(ids, mb._roll(ids, mb.N)[0])
    g.finish()
    assert g.reproduced(long_problem)
    assert g.reproduced(short_problem)
    assert not g.reproduced(" ".join(f"w{i}" for i in range(10, 30)))
    assert not g.reproduced("solve x plus two equals one")


def test_last_boxed() -> None:
    assert mb.last_boxed(r"so \boxed{\frac{1}{2}} wait</think> final \boxed{\frac{3}{\sqrt{4}}}") == r"\frac{3}{\sqrt{4}}"
    assert mb.last_boxed(r"<think>\boxed{7}</think> the answer is 7") == "7"
    assert mb.last_boxed("no box here") is None


def test_scan_matches_vendored_recite() -> None:
    cat = catalog.load_catalog()
    for n, limit in ((173, None), (163, 250)):
        rows = catalog.batch_rows(store.batch(n))[:limit]
        tasks = [(q.id, q.problem, q.answer) for q in (cat[t] for t in sorted(store.active(n)))]
        index = mb.PoolIndex(tasks)  # the validator's code, vendored
        tools = mb.PoolTools(tasks)
        assert tools.vocab == index.vocab
        ref = mb.measure_rows([(x.prompt, x.output) for x in rows], index)
        got = mb.scan_rows([(x.prompt, x.output, cat.id_for_prompt(x.prompt)) for x in rows], tools,
                           mb.TargetGrams(dict(tools.vocab))).recite
        assert (got.recited, got.total, got.rows_with_foreign_tasks) == (ref.recited, ref.total,
                                                                         ref.rows_with_foreign_tasks)
        assert got.max_row_share == ref.max_row_share and got.share == ref.share


# ---------------------------------------------------------------------------------------------------------------
# Training recipe


def test_recipe_r163() -> None:
    r = summary(163).recipe
    assert r.format == "affine-batch-v4"
    assert len(r.stages) == 5 and all(x.kind == "imitation" for x in r.stages)
    for x in r.stages:
        assert x.passes == 3 and x.learning_rate == 3e-4 and x.updates_per_pass == 170
        assert x.sft_rows == 526 and x.prompts == 0 and x.rollouts == 0
    assert r.sft_rows == 2630 and r.rl_prompts == 0 and r.sft_share == 1.0
    assert r.adapter_size == 64 and r.alpha == 128 and len(r.target_modules) == 10
    assert r.learning_rates == [3e-4]
    assert "sft_only_over_500" in r.flags and "lr_at_bound" not in r.flags


def test_recipe_r181() -> None:
    r = summary(181).recipe
    assert len(r.stages) == 1
    x = r.stages[0]
    assert x.kind == "reinforcement" and x.prompts == 80 and x.rollouts == 160 and x.sft_rows == 0
    assert r.adapter_size == 16 and r.alpha == 32 and r.target_modules == []
    assert x.learning_rate == 1.5e-4 and r.learning_rates == [1.5e-4]
    assert x.passes is None and "steps" in r.defaults and "target_modules" in r.defaults
    assert r.flags == []
    assert r.bounds["lora_lr"] == [1e-06, 0.01]
    assert r.sft_share == 0.0


def test_recipe_r144_and_mixed_files() -> None:
    r = summary(144).recipe
    assert [x.kind for x in r.stages] == ["imitation"] and r.sft_rows == 1614
    assert r.flags == ["sft_only_over_500"]
    r = summary(149).recipe  # two imitation stages then one reinforcement stage, two learning rates
    assert [x.kind for x in r.stages] == ["imitation", "imitation", "reinforcement"]
    assert r.learning_rates == [2e-05, 1.5e-4] and r.flags == []


def test_recipe_totals_all_crowns() -> None:
    # Guaranteed: imitation rows equal n_sft, and every distinct prompt is a group prompt or an imitation row's
    # prompt, so n_prompts <= rl_prompts + sft_rows. On the closed crowns, files without imitation rows have one
    # group per distinct prompt (n_prompts == rl_prompts).
    for n in store.batch_rounds():
        s = summary(n)
        r = s.recipe
        assert r is not None and r.format == s.version
        assert r.sft_rows == s.n_sft
        assert sum(x.rollouts for x in r.stages) + r.sft_rows == s.n_rows
        assert s.n_prompts <= r.rl_prompts + r.sft_rows
        assert r.learning_rates and all(lr > 0 for lr in r.learning_rates)
        for x in r.stages:
            assert x.kind == ("mixed" if x.sft_rows and x.prompts else "imitation" if x.sft_rows else "reinforcement")
    for n in KNOWN_CROWNS:
        s = summary(n)
        if s.n_sft == 0:
            assert s.n_prompts == s.recipe.rl_prompts, n
