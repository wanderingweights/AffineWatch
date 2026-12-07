"""The data contract of affine-watch.

Every derived table is one of these models. ``Core`` is ``dist/data/core.json`` and ``Shard`` is
``dist/data/ex/r000NNN.json``; the site reads nothing else. All rates are fractions in [0, 1] and all
gains are differences of fractions (the site converts to points). All times are integer Unix seconds;
the site shows them relative to now.
"""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Sequence
from typing import Literal

from pydantic import AliasChoices, BaseModel, Field, computed_field

from .judge.schema import Difficulty, JevCause, JudgeSummary, QuestionVerdict, TopicTag

State = Literal["ok", "watch", "alarm", "unknown"]
SourceGroup = Literal["miner", "original", "screened"]

# Plain-language names for source prefixes. Headings and legends use the group label, never the prefix.
SOURCE_GROUP: dict[str, SourceGroup] = {
    "gen": "miner",
    "dapo": "original",
    "math": "original",
    "nmv2": "screened",
    "dmath": "screened",
    "polaris": "screened",
    "crys": "screened",
    "omr": "screened",
    "arxm": "screened",
    "numina": "screened",
    "or1": "screened",
}
GROUP_LABEL: dict[SourceGroup, str] = {
    "miner": "Miner-submitted",
    "original": "Original pool",
    "screened": "Screened imports",
}


def source_group(task_id: str) -> SourceGroup:
    return SOURCE_GROUP.get(task_id.split(":", 1)[0], "screened")


class Est(BaseModel):
    """A weighted paired difference in pass rate, with the round estimator's standard error."""

    delta: float
    se: float
    n: int

    @computed_field  # serialised, so the site never recomputes it
    @property
    def z(self) -> float:
        return self.delta / self.se if self.se > 0 else 0.0


class Rate(BaseModel):
    value: float
    lo: float | None = None
    hi: float | None = None
    n: int | None = None


class PrRef(BaseModel):
    """A merged pull request on AffineFoundation/affine."""

    number: int
    title: str
    url: str
    merged_at: int
    base: str
    guard: bool = False  # touches the pool quality guard
    label: str | None = None  # the judges' plain label (Core.judge.pr_labels), joined at build time; None until labelled


class Marker(BaseModel):
    """A vertical line on the shared round axis. Every marker is derived from data at build time."""

    round: int
    kind: Literal["rule", "cleanup", "incident", "code"]
    label: str  # short and plain, at most about 28 characters
    detail: str
    evidence: str  # where the round number comes from (file and field, changelog line, or merge time)
    prs: list[PrRef] = Field(default_factory=list)  # for kind "code": the pull requests merged while this round was open


class Retest(BaseModel):
    """The retest run in this round of the crown from an earlier round."""

    crown_round: int
    crown_uid: int
    status: Literal["paid", "unpaid", "no_decision"]
    est: Est | None = None
    excluded_reported: int | None = None
    merged: bool | None = None
    reason: str = ""


class PoolRound(BaseModel):
    active_size: int
    mix: dict[SourceGroup, int]
    admitted: int
    admitted_mix: dict[SourceGroup, int] = Field(default_factory=dict)
    recycled: int = 0  # admitted questions that had been retired before
    readmitted_by_reason: dict[str, int] = Field(default_factory=dict)  # why they had been retired: high (too easy) / low (too hard) / withdrawn / displaced (rotated out by the earlier rule)
    retired_by_reason: dict[str, int] = Field(default_factory=dict)  # high / low / withdrawn
    withdrawn_cum: int = 0
    eligible: int | None = None  # next_up_eligible
    guard_pass: int | None = None
    guard_reject: int | None = None
    middle_share_pool: float | None = None  # predicted pass in (0.2, 0.8)
    middle_share_test: float | None = None
    broken_share_test: Rate | None = None  # audit rate by group, over audited questions still in this round's pool, x test mix
    audit_in_pool: int | None = None  # audited questions still in this round's active pool
    audit_broken_in_pool: int | None = None  # of those, judged broken
    listed_broken_in_test: int | None = None  # questions of this round's test that are on the removed-as-broken list


class RoleStats(BaseModel):
    rows: int
    passes: int
    pass_needs_review: int  # reward 1 but the answer differs from the key after normalisation (upper bound)
    clear_false_pass: int = 0  # the subset that is certainly wrong: different number, different word, wrong equation
    fail_looks_right: int  # reward 0 but the normalised answer equals the key
    cap_hits: int
    old_guess_rate: float = Field(0.0, validation_alias=AliasChoices("old_guess_rate", "guess_rate"))  # guess phrase (old rule), every round read
    old_guess_rate_on_pass: float = Field(0.0, validation_alias=AliasChoices("old_guess_rate_on_pass", "guess_rate_on_pass"))
    answer_guess_rate: float | None = None  # answers that guess their final answer (affinewatch.guess); None when the full texts were not read
    answer_guess_rate_on_pass: float | None = None
    trial_step_rate: float | None = None  # answers with a guess phrase of the old rule that do not guess the answer
    figure_remark_rate: float
    tokens_p50: int
    tokens_p90: int


class RolloutRound(BaseModel):
    """What the public test transcripts of one round show (stage 2)."""

    round: int
    roles: dict[str, RoleStats]  # "head", "winner"
    false_pass_rate: float  # pass_needs_review / passes, head and winner pooled: an upper bound
    clear_false_pass_rate: float | None = None  # clear_false_pass / passes: a lower bound
    clear_false_pass_by_group: dict[SourceGroup, Rate] = Field(default_factory=dict)
    false_pass_by_group: dict[SourceGroup, Rate] = Field(default_factory=dict)
    winner_vs_head_tokens: float | None = None  # median ratio on the same questions, sample 0


class RoundRow(BaseModel):
    round: int
    opened_at: int
    closed_at: int
    outcome: Literal["applied", "null", "no_decision"]
    reason: str = ""
    note: str = ""
    seats: int
    skipped: int
    wall_total_s: int | None = None
    wall_training_s: int | None = None
    wall_evaluation_s: int | None = None
    head_version_id: str
    params_hash: str
    n_tasks: int
    n_anchors: int = 0
    headline_pass: float | None = None
    head_cap_rate: float | None = None
    core_pass: Rate | None = None  # like-for-like: questions present in every round of the window
    core_untrained_pass: Rate | None = None  # the same, minus questions any merged crown trained on
    same_model_gap: Est | None = None  # head sample 0 against head sample 1
    flip_rate: float | None = None
    n_scored: int = 0
    z_values: list[float] = Field(default_factory=list)
    noise_crown_prob: float | None = None  # chance of a crown by luck alone: 1 - (1 - luck share)^n_scored (upper bound)
    winner_uid: int | None = None
    crown: Est | None = None
    crown_status: Literal["paid", "unpaid", "no_decision", "pending"] | None = None
    crown_retest: Est | None = None  # this round's crown, as retested in the next round
    crown_fate: Literal["retest_pending", "passed_merged", "failed_retest", "merged_failed_retest", "reverted", "no_decision"] | None = None
    # what happened to this round's crown, from head-version changes and retests: before merge-after-retest a failed
    # crown had already been merged ("merged_failed_retest"); "reverted" = merged, then reverted by hand
    retest: Retest | None = None
    top_drift: float | None = None  # largest kl_tok among scored entries
    top_drift_uid: int | None = None
    winner_drift: float | None = None
    anchor_head_pass: float | None = None
    anchor_vetoes: int = 0
    duplicates: int = 0
    train_time_median: float | None = None  # seconds, over scored entries
    step_size_median: float | None = None
    trained_share_of_test: float | None = None  # share of this test any merged crown has trained on
    pool: PoolRound | None = None
    rollout: RolloutRound | None = None
    has_batch: bool = False


class EntryRow(BaseModel):
    round: int
    queue_pos: int
    uid: int
    hotkey: str
    family: str | None = None
    registration_block: int | None = None
    status: str | None = None
    reason: str = ""
    est: Est | None = None
    z: float | None = None
    drift: float | None = None  # kl_tok
    step_size: float | None = None  # step_norm: size of the weight change
    step_before_cap: float | None = None  # norm_before_cap
    capped: bool | None = None  # the weight change was scaled down to the cap
    flags: list[str] = Field(default_factory=list)  # watch-only: "train_time_3x", "step_size_3x" (against the round's median)
    train_wall_s: float | None = None
    cap_rate: float | None = None
    anchor_z: float | None = None
    anchor_check: str | None = None
    recipe_cluster: str | None = None
    gain_by_group: dict[SourceGroup, Est] = Field(default_factory=dict)
    gain_by_band: dict[str, Est] = Field(default_factory=dict)  # "hard" p<0.2, "middle", "easy" p>0.8
    gain_by_status: dict[str, Est] = Field(default_factory=dict)  # "sound", "known_broken"


class StageRecipe(BaseModel):
    """One training stage of a crowned file, with its settings resolved (stage values override file values)."""

    kind: Literal["imitation", "reinforcement", "mixed"]  # SFT rows, reinforcement groups, or both
    sft_rows: int = 0
    prompts: int = 0  # reinforcement groups (one prompt each)
    rollouts: int = 0  # answers inside those groups
    learning_rate: float | None = None  # lora_lr; None = the published default
    passes: int | None = None  # steps: passes over the data
    updates_per_pass: int | None = None  # minibatches
    sft_weight: float | None = None
    sample_temperature: float | None = None
    group_size: int | None = None
    adam_eps: float | None = None
    updates: int | None = None  # passes x updates per pass, an unset one at its default (metrics_batch.with_updates)


class Recipe(BaseModel):
    """How a crowned file asked to be trained. Public for crowned files only."""

    format: str  # affine-batch-v2 / v3 / v4
    adapter_size: int | None = None  # LoRA rank
    alpha: float | None = None
    target_modules: list[str] = Field(default_factory=list)
    stages: list[StageRecipe] = Field(default_factory=list)
    sft_rows: int = 0
    rl_prompts: int = 0
    sft_share: float = 0.0  # imitation rows / all rows
    learning_rates: list[float] = Field(default_factory=list)  # distinct, in stage order (defaults resolved)
    defaults: dict = Field(default_factory=dict)  # the published defaults used where the file sets nothing
    bounds: dict = Field(default_factory=dict)  # published allowed range per setting, e.g. {"lora_lr": [1e-06, 0.01]}
    flags: list[str] = Field(default_factory=list)  # watch-only: "sft_only_over_500", "lr_at_bound"
    # weight updates the file asked for, the stages' `updates` summed by the stage's kind (metrics_batch.with_updates)
    updates_imitation: int | None = None
    updates_reinforcement: int | None = None
    updates_mixed: int | None = None


class BatchSummary(BaseModel):
    """One crowned training file."""

    round: int
    uid: int
    hotkey: str
    version: str
    train: dict = Field(default_factory=dict)
    stages: list[dict] = Field(default_factory=list)
    recipe: Recipe | None = None
    n_prompts: int
    n_rows: int
    n_sft: int
    unmapped: int
    near_dup_unmapped: int = 0
    pool_coverage: float  # distinct pool questions / active pool size
    mix: dict[SourceGroup, int]
    mix_pool: dict[SourceGroup, int] = Field(default_factory=dict)
    mix_test: dict[SourceGroup, int] = Field(default_factory=dict)
    miner_share: float
    solve_rate_hist: list[int]  # ten bins of 0.1 of the earlier solve rate
    solve_rate_hist_pool: list[int] = Field(default_factory=list)
    solve_rate_hist_test: list[int] = Field(default_factory=list)
    solve_rate_median: float | None = None
    chars_hist_reward1: list[int] = Field(default_factory=list)  # log-spaced bins, see CHARS_BINS
    chars_hist_reward0: list[int] = Field(default_factory=list)
    chars_median: float
    chars_p90: float
    test_overlap: int
    test_overlap_expected: float | None = None
    test_overlap_p: float | None = None
    retest_round: int | None = None
    retest_overlap: int | None = None
    retest_overlap_mix: dict[SourceGroup, int] = Field(default_factory=dict)
    excluded_reported: int | None = None
    excluded_replayed: int | None = None  # what the base-catalog mapping excludes; should equal reported
    key_exposure_test: float
    key_exposure_retest: float | None = None
    recite_share: float
    recite_share_incl_own: float
    recite_rows_foreign: int
    recite_max_row_share: float
    foreign_key_rows: int
    broken_trained: int
    broken_trained_share: float
    self_submitted: int = 0
    family_submitted: int = 0
    gain_trained: Est | None = None
    gain_untrained: Est | None = None
    answer_guess_rate: float | None = None  # share of rows that guess their final answer (affinewatch.guess); None until read
    trial_step_rate: float | None = None  # share of rows with a guess phrase of the old rule that do not guess the answer
    old_guess_rate: float = Field(0.0, validation_alias=AliasChoices("old_guess_rate", "guess_rate"))  # guess phrase (old rule); stored files say guess_rate
    rewards: dict[str, int] = Field(default_factory=dict)


# Upper edges (characters) of the answer-length bins; the last bin is open.
CHARS_BINS: list[int] = [1_000, 2_000, 4_000, 8_000, 16_000, 32_000, 64_000, 128_000]


class KeyReach(BaseModel):
    """One model whose answer to the question passed."""

    round: int
    role: Literal["model", "retest_model", "crowned_entry", "entry"]  # retest_model: see keyreach (parent_outcomes)
    uid: int | None = None  # entries only
    passes: int = 1  # passing answers by this model in this round


class ConsensusWrong(BaseModel):
    """A question where the head's answers agree with each other and not with the key."""

    qid: str
    group: SourceGroup
    key: str
    consensus_answer: str
    share: float
    n_rollouts: int
    state: str
    withdrawn_reason: str | None = None
    # Has any model reached the answer key? Filled by keyreach.enrich from the window's round files, leaving out the
    # answers of entries that could have learnt the key; all zero when no round was counted.
    key_reached: bool = False  # at least one counted pass
    reach_passes: int = 0  # counted passing answers, every model
    reach_tries: int = 0  # counted answers, every model
    reach_entries: int = 0  # distinct entries (round, uid), crowned ones included, with a pass
    reach_entries_tried: int = 0  # the same, with an answer
    reach_model_passes: int = 0  # the model's own samples only; the retest model's answers are in the totals
    reach_model_tries: int = 0
    reach_rounds: int = 0  # rounds of the window that drew the question
    reached_by: list[KeyReach] = Field(default_factory=list)  # at most 5: crowned entries first, newest first


class GeneratorEpoch(BaseModel):
    epoch: str
    closed_at: int
    tasks: int
    accepted: int
    broken: int | None = None  # None before the judge existed
    nulled: int | None = None
    admitted: int | None = None
    hotkeys: int


class FamilyRow(BaseModel):
    family: str
    hotkeys: int
    accepted_tasks: int
    pool_questions: int
    payout_share: float
    round_entries: int


class GeneratorSummary(BaseModel):
    epochs: list[GeneratorEpoch]
    families: list[FamilyRow]
    pool_miner_questions: int
    pool_by_origin: dict[str, int]
    sidelined_by_category: dict[str, int]
    reserve_size: int | None = None
    top_family_share_accepted: float
    top_family_share_payout: float
    withdrawn_by_reason: dict[str, int] = Field(default_factory=dict)


class AuditGroup(BaseModel):
    n: int
    broken: int
    rate: Rate


class AuditSummary(BaseModel):
    """The 200-question audit (two independent model passes): the only measured broken-share points."""

    n: int
    rounds: list[int]
    by_group: dict[SourceGroup, AuditGroup]
    by_verdict: dict[str, int]
    overall: Rate
    method: str = "audited by two independent model passes"  # never call it a hand check: no person judged these


class ZEra(BaseModel):
    label: str  # short: "Crown bar 1.5, rounds 163 to 182"
    note: str = ""  # what was left out of the statistics and why
    first_round: int
    last_round: int
    bar: float
    entries: int
    mean: float
    sd: float
    share_above_bar: float  # observed: share of the era's scored entries whose z cleared the bar
    rounds: int
    crowns: int
    crowns_expected_from_noise: float  # sum of the rounds' noise_crown_prob: crowns expected from luck alone
    paid: int
    luck_share: float | None = None  # chance one entry clears the bar by luck alone: standard normal upper tail at the bar


class CleanupNow(BaseModel):
    """Where the removed-as-broken list stands against the active pool, as of the latest round."""

    listed: int  # questions on the removed-as-broken list
    listed_miner: int  # of those, miner-submitted
    removed_from_pool: int  # retired from the pool as broken in a closed round
    still_in_pool: int  # listed but still in the latest active pool
    already_out: int  # listed after they had left the pool for another reason
    last_removal_round: int | None = None


class DifficultyNow(BaseModel):
    bins: list[float]  # lower edges of predicted-pass bins
    by_group: dict[SourceGroup, list[int]]


class TripPoint(BaseModel):
    """A tripwire's reading as of one round (computed with only the data up to that round)."""

    round: int
    value: float | None = None
    state: State = "unknown"


class Tripwire(BaseModel):
    id: str
    label: str
    value_text: str
    state: State
    why: str
    threshold_text: str
    section: str
    round: int | None = None
    value: float | None = None
    series: list[TripPoint] = Field(default_factory=list)  # the last 20 rounds, oldest first; the last point is now
    prev_state: State | None = None  # state as of the previous round
    delta_text: str = ""  # change against the previous round, in the tile's own unit, e.g. "+0.002 on round 181"
    normal_text: str = ""  # what normal looks like, e.g. "typical 0.010, cap 0.25"
    state_since: int | None = None  # first round of the current unbroken run of this state
    changed_recently: bool = False  # the state changed within the last 3 rounds; only then may a tile be drawn in its state colour


class LiveRound(BaseModel):
    """The round that is open right now, from mining.json at the last refresh."""

    round: int
    phase: str  # RUNNING / APPLY / IDLE
    service_state: str | None = None
    opened_at: int
    seats: int
    seat_cap: int | None = None
    skipped: int | None = None
    uids: list[int] = Field(default_factory=list)
    pending_crown_round: int | None = None  # the crown this round is retesting
    pending_crown_uid: int | None = None
    queue_seats: int | None = None
    queue_valid_files: int | None = None
    typical_round_s: int | None = None  # median length of the last 10 closed rounds
    fetched_at: int


class Event(BaseModel):
    """Something that changed. ``at`` is when it happened, ``seen_at`` the build that first saw it; the site compares
    ``seen_at`` with the viewer's last visit to mark what is new."""

    id: str  # stable, e.g. "round:183", "crown:181", "retest:181", "tripwire:drift:alarm:185", "marker:183:code", "pr:368"
    at: int  # when it happened: the close of its round (a retest: of the round that ran it), a pull request's merge
    # time; the build that first saw it when the data do not say
    seen_at: int | None = None  # build time when first seen (None only in records written before this field existed)
    kind: Literal["round", "crown", "retest", "tripwire", "marker", "code", "pool", "move"]  # "move": headline or like-for-like jumped
    round: int | None = None
    text: str
    tone: State = "ok"
    detail: str | None = None  # a longer text for hover; for a pull request its full title


class Meta(BaseModel):
    build_id: str = ""  # changes whenever the data change (not on an idle rebuild); the site polls data/version.json for it
    prev_built_at: int | None = None
    built_at: int
    last_refresh_at: int | None = None  # when public data was last fetched
    last_refresh_ok: bool | None = None
    window_start: int
    latest_round: int
    latest_closed_at: int
    archive_rounds: list[int]
    batch_rounds: list[int]
    links: dict[str, str]
    glossary: dict[str, str]
    group_labels: dict[SourceGroup, str]
    chars_bins: list[int]
    drift_cap: float = 0.25  # max_kl_tok
    drift_watch: float = 0.05  # configurable watch line
    retest_bar: float = 0.5  # z a retest must clear (validator z_bar); luck passes a retest with the normal tail here
    notes: list[str] = Field(default_factory=list)
    round_views: list[int] = []  # rounds that have a round index (data/rv/r000NNN.json)


class BenchmarkPoint(BaseModel):
    """One model's average over the outside benchmarks (``public/benchmarks.json``)."""

    round: int | None = None  # the crown round whose merge made this model; None for the launch model
    uid: int | None = None  # the crowned miner
    kind: Literal["launch", "merged"]
    score: float  # mean of the benchmark scores (each a pass rate in [0, 1])
    se: float  # sqrt(sum of the squared standard errors) / number of benchmarks
    n_benchmarks: int
    run_at: int | None = None  # when the last of those benchmark runs finished


class BenchSeriesPoint(BaseModel):
    """One merged model's result on one outside benchmark."""

    round: int  # the crown round whose merge made this model
    uid: int | None = None  # the crowned miner
    score: float  # pass rate in [0, 1]
    se: float | None = None  # standard error, when the file gives one
    run_at: int | None = None  # when the run finished


LAUNCH_LABEL = "Launch model"  # BenchRef.label of the launch model


class BenchRef(BaseModel):
    """A fixed model for comparison: the launch model, or an outside reference model."""

    label: str  # "Launch model" | the reference's own label, e.g. "Qwen3.5-9B"
    score: float
    se: float | None = None


class BenchSeries(BaseModel):
    """One outside benchmark over the merged models."""

    id: str
    label: str  # "HMMT Feb 2025"
    in_avg: bool = False  # part of the published average
    questions: int | None = None  # questions in the benchmark, when the file gives it
    launch: BenchRef | None = None
    reference: BenchRef | None = None
    # merged models with a complete result, oldest round first
    points: list[BenchSeriesPoint] = Field(default_factory=list)


class BenchmarkSummary(BaseModel):
    """Outside benchmarks: public math tests run by the operator on the launch model and every merged model.
    A model is listed in ``models`` only when every benchmark in the average is complete for it; ``series`` holds each
    benchmark on its own."""

    benchmarks: list[str]  # names of the benchmarks in the average
    launch: BenchmarkPoint | None = None
    models: list[BenchmarkPoint] = Field(default_factory=list)  # merged models, every round in the file, oldest first
    updated_at: int | None = None
    # the benchmarks of the average first, in the file's order, then the others in the file's order
    series: list[BenchSeries] = Field(default_factory=list)


class RemovalDay(BaseModel):
    """One day of the removed-as-broken list, and how many of its questions the judges had ruled on before (UTC days).
    Only rulings the judges' summary still carries count (its suspect list and its rolling-audit window)."""

    date: str  # the day the questions were added to the list, as the list gives it ("2026-11-27")
    removed: int = 0  # questions added that day
    by_reason: dict[str, int] = Field(default_factory=dict)  # reason in plain words (build.withdrawn_words) -> count
    by_source: dict[SourceGroup, int] = Field(default_factory=dict)  # miner | original | screened
    flagged: int = 0  # of them, both judges had ruled the key wrong or the question unclear on an earlier day
    flagged_one: int = 0  # of them, at least one judge had (single and disputed rulings included); flagged is part of it
    flagged_same_day: int = 0  # of them, ruled so by both judges on the same day (order within the day unknown)
    # of them, the judges had passed the question (key right, question clear) on an earlier day and never flagged it
    # before: the guard removed what the judges passed. A pass is the first judge's alone (the second is asked only
    # about a flag). Never a problem state: it drives no tripwire and no event.
    ruled_fine: int = 0


class FileMixSide(BaseModel):
    """What one set of questions is made of."""

    n: int = 0  # the file: its distinct questions that map to the catalog; the test: gate draw positions
    tagged: int = 0  # of them, with a difficulty tag from the classifier
    # school | competition | olympiad | advanced; counts over the tagged ones
    difficulty: dict[Difficulty, int] = Field(default_factory=dict)
    broken: int = 0  # on the removed-as-broken list as it stands at this build (store.withdrawn())


Band = Literal["b0", "b20", "b40", "b60", "b80", "none"]
BANDS: tuple[Band, ...] = ("b0", "b20", "b40", "b60", "b80")  # the bands of a question with a history, in order
BAND_EDGES: tuple[float, ...] = (0.2, 0.4, 0.6, 0.8)  # lower edges of b20, b40, b60 and b80 (see band_of)
MIN_BEFORE_ANSWERS = 1  # earlier answers a question needs for a history: the round page's "Correct before"


def band_of(before: Sequence[int]) -> Band:
    """The band of a question's record before a round: ``before`` = [passes, answers] of the defending model on it in
    the window's earlier rounds (``RvQuestion.before``, ``RvFileQuestion.before``). b0 [0, 0.2), b20 [0.2, 0.4), b40
    [0.4, 0.6), b60 [0.6, 0.8), b80 [0.8, 1.0]: each lower edge is inclusive, so exactly 0.2 is b20, 0.4 is b40, 0.6 is
    b60, 0.8 is b80, and 1.0 is b80. "none": fewer than MIN_BEFORE_ANSWERS earlier answers, where the round page shows
    "—" (its ``beforeOf`` needs one answer; the index stores [] for a question with none)."""
    if len(before) < 2 or before[1] < MIN_BEFORE_ANSWERS:
        return "none"
    return BANDS[bisect_right(BAND_EDGES, before[0] / before[1])]


class FileBands(BaseModel):
    """A training file's rows and questions by the band of the defending model's pass rate on the question before the
    round (``band_of``)."""

    rows: dict[Band, int] = Field(default_factory=dict)  # training rows of the file by the band of their question
    questions: dict[Band, int] = Field(default_factory=dict)  # distinct questions of the file by band
    mean_rows: float | None = None  # mean pass rate before over rows with a history (each row weighted once)
    mean_questions: float | None = None
    # standard deviation of that pass rate over the same rows and questions, population form (divided by their count)
    sd_rows: float | None = None
    sd_questions: float | None = None
    n_rows: int = 0  # all rows counted (sum of rows)
    n_questions: int = 0


class BandGain(BaseModel):
    """The challenger against the defending model on the scored test questions of one band (``band_of`` of each
    question's record before the round), the crowned file's own questions left out: transfer within the band, not
    recall of what the file trained on."""

    n: int = 0  # scored test questions of the round in the band, the file's own questions left out
    gain: float | None = None  # challenger minus defending model on them alone, the validator's weights, a fraction
    se: float | None = None  # the validator's standard error on the set
    defender: float | None = None  # the defending model's pass share on them (both samples), the validator's weights
    challenger: float | None = None  # the same for the challenger: challenger - defender = gain


class FileMixRound(BaseModel):
    """One crowned training file against the test of its round."""

    round: int
    uid: int  # the crowned miner
    file: FileMixSide
    test: FileMixSide
    bands: FileBands | None = None  # the crowned file
    # the same bands over that round's scored test questions (each question once): the reference row
    test_bands: dict[Band, int] = Field(default_factory=dict)
    test_mean: float | None = None
    test_sd: float | None = None  # population form, as FileBands.sd_questions
    # at the crowning round: the winner against the defending model on that round's test, band by band
    band_gain: dict[Band, BandGain] = Field(default_factory=dict)
    # at the retest: the new model against the old one (store.retest_sides) on the retest round's test; {} when the
    # crown has no retest with sample strings
    band_gain_retest: dict[Band, BandGain] = Field(default_factory=dict)
    retest_round: int | None = None


class TrainLimits(BaseModel):
    """The validator's limits on training, from the latest round's published parameters; None where they give none.

    The cost cap counts token-steps: per answer trained on, its prompt tokens + its answer tokens (as far as the
    context leaves room) + 1, times the passes over it. ``cost_questions`` says what that allows at one pass for a
    file with ``cost_answers`` answers per question at the defending model's median answer length; at k passes it
    allows 1/k of that."""

    round: int  # the round whose parameters these are
    drift_cap: float | None = None  # max_kl_tok
    train_time_s: int | None = None  # train_time_budget_s: the training window of a round
    stages_max: int | None = None  # max_stages
    passes_max: int | None = None  # the upper bound of `steps` a file may ask for in a stage
    updates_per_pass_max: int | None = None  # the upper bound of `minibatches`
    token_steps_cap: int | None = None  # max_train_token_steps
    cost_answers: int = 2  # answers per question in the common crowned file
    cost_answer_tokens: int | None = None  # the defending model's median answer length over `cost_rounds`
    cost_prompt_tokens: int | None = None  # a typical question's prompt, estimated from its characters
    cost_rounds: list[int] = Field(default_factory=list)  # the transcript rounds the answer length was read from
    cost_questions: int | None = None  # questions that fit under the cap at one pass (build.cost_questions)


class Core(BaseModel):
    meta: Meta
    tripwires: list[Tripwire]
    markers: list[Marker]
    rounds: list[RoundRow]
    entries: list[EntryRow]
    batches: list[BatchSummary]
    z_eras: list[ZEra]
    generator: GeneratorSummary | None = None
    audit: AuditSummary | None = None
    difficulty_now: DifficultyNow | None = None
    cleanup: CleanupNow | None = None
    live: LiveRound | None = None
    flagged_entries: list[FlaggedEntry] = Field(default_factory=list)  # newest first
    events: list[Event] = Field(default_factory=list)  # newest first, capped
    consensus_wrong: list[ConsensusWrong] = Field(default_factory=list)
    # question id -> "in use" / "withdrawn" / "retired" now, for every question the judge data names (keyreach)
    question_states: dict[str, str] = Field(default_factory=dict)
    benchmarks: BenchmarkSummary | None = None  # None when public/benchmarks.json is missing or unreadable
    judge: JudgeSummary | None = None  # LLM judges' verdicts (affinewatch/judge), kept apart from the mechanical metrics
    removals: list[RemovalDay] = Field(default_factory=list)  # the removed-as-broken list by day, oldest first
    file_mix: list[FileMixRound] = Field(default_factory=list)  # oldest round first
    limits: TrainLimits | None = None  # None when the latest round's parameters are not cached


class QuestionCard(BaseModel):
    id: str
    group: SourceGroup
    origin_dataset: str | None = None
    submitter_family: str | None = None
    text: str
    key: str
    state: str
    withdrawn_reason: str | None = None
    audit_verdict: str | None = None
    audit_reason: str | None = None
    head_passes: int = 0  # before this round
    head_rollouts: int = 0
    predicted_pass: float | None = None
    in_test: bool = False
    in_retest: bool | None = None
    head_outcomes: str = ""  # this round, one letter per head sample
    winner_outcome: str = ""


class TrainRow(BaseModel):
    row: int
    stage: int
    kind: Literal["paired", "imitation"]
    qid: str | None
    reward: float
    boxed: str | None
    key_match: bool | None
    n_chars: int
    recite_share: float
    flags: list[str] = Field(default_factory=list)
    head: str
    tail: str
    full: str | None = None


class TestRow(BaseModel):
    role: Literal["head", "winner"]
    qid: str
    sample: int
    outcome: str
    tokens: int
    extracted: str | None
    review_flag: str | None = None  # "clear_false_pass" / "pass_needs_review" / "fail_looks_right"
    flags: list[str] = Field(default_factory=list)
    head: str = ""
    tail: str = ""


class Shard(BaseModel):
    round: int
    uid: int | None = None
    questions: dict[str, QuestionCard]
    train_rows: list[TrainRow] = Field(default_factory=list)
    test_rows: list[TestRow] = Field(default_factory=list)

class FlaggedEntry(BaseModel):
    """A scored entry whose behaviour drift is above the watch line; it gets its own transcript shard."""

    round: int
    queue_pos: int
    uid: int
    drift: float
    level: Literal["over_cap", "watch"]
    won: bool = False
    shard: str | None = None  # path under data/, e.g. "entry/r000163_u829.json"; None when transcripts are not published
    note: str = ""


class EntryQuestion(BaseModel):
    """One test question as answered by a flagged entry and by the current model (same question, same sample 0)."""

    qid: str
    pos: int
    group: SourceGroup
    anchor: bool = False
    key: str
    kind: Literal["gained", "lost", "both_pass", "both_fail", "split"]  # the entry against both samples of the defending model (affinewatch.headtohead)
    entry_outcome: str
    entry_answer: str | None = None
    entry_tokens: int = 0
    head_outcome: str  # the current model, sample 0 (same seed as the entry)
    head_answer: str | None = None
    head_tokens: int = 0
    head_outcomes: str = ""  # every sample of the current model, one letter each
    in_training: bool | None = None  # the question is a prompt of the entry's training file (None: file not public)
    recited: bool | None = None  # its text and key are reproduced inside the training answers
    train_rows: list[int] = Field(default_factory=list)  # row numbers in that round's training-row shard
    text: str = ""  # question text, trimmed
    entry_head: str = ""  # excerpts are kept for a capped subset only (see EntryShard.excerpt_note)
    entry_tail: str = ""
    entry_chars: int = 0
    head_head: str = ""
    head_tail: str = ""
    head_chars: int = 0


class EntryShard(BaseModel):
    """dist/data/entry/r000NNN_u<uid>.json: everything about one flagged entry's test answers, or the best entry's of
    a round with no crown (``reason``)."""

    round: int
    queue_pos: int
    uid: int
    hotkey: str
    status: str | None = None
    won: bool = False
    reason: Literal["flagged", "best"] = "flagged"  # flagged: kept for good; best: kept while its round is among the latest 15
    drift: float
    drift_cap: float
    drift_watch: float
    est: Est | None = None  # published gain, se, z
    step_size: float | None = None
    n_questions: int  # gate questions answered by both
    entry_pass_rate: float  # unweighted, gate questions
    head_pass_rate: float  # current model, sample 0, same questions
    counts: dict[str, int]  # headtohead.counts over gate questions: gained, lost, both_pass, both_fail, split, split_pass, split_fail
    gain_trained: Est | None = None
    gain_untrained: Est | None = None
    gain_by_group: dict[SourceGroup, Est] = Field(default_factory=dict)
    gained_in_training: int | None = None
    gained_recited: int | None = None  # gained, not a prompt of the file, but reproduced in its training answers
    gained_neither: int | None = None
    tokens_median_entry: int | None = None
    tokens_median_head: int | None = None
    excerpt_note: str = ""  # which questions carry answer excerpts
    questions: list[EntryQuestion]


class QuestionRound(BaseModel):
    """One round in which a question was drawn into the test."""

    round: int
    anchor: bool = False  # drawn as an easy check question
    head: str = ""  # the current model's outcomes, one letter per sample
    winner: str = ""  # the winner's outcome when the round crowned one


class QuestionAnswer(BaseModel):
    """One stored answer to a question, from a round whose transcripts were read."""

    round: int
    role: Literal["head", "winner", "entry"]
    uid: int | None = None
    sample: int = 0
    outcome: str
    tokens: int = 0
    chars: int = 0
    extracted: str | None = None  # the boxed answer as given
    key_match: bool | None = None
    review_flag: str | None = None
    full: str | None = None  # path under data/ of the full text when it is kept, e.g. "full/r000183/head/dapo_8337-0.json.gz"


class FirstPassBy(BaseModel):
    """The first pass of a question that had been tried and never passed (affinewatch.firstpass)."""

    round: int
    by: Literal["model", "retest_model", "crowned_entry", "entry"]  # keyreach's names; crowned entry first in a tie
    uid: int | None = None  # entries only
    tried: int = 0  # attempts before it, every one failed
    held: bool | None = None  # the defending model passed it at its next answer to it; None: not answered again yet
    next_round: int | None = None  # the round of that next answer


class QuestionFile(BaseModel):
    """dist/data/q/<prefix>/<number>.json: everything the page knows about one question, independent of the shards."""

    id: str
    group: SourceGroup
    origin_dataset: str | None = None
    submitter_family: str | None = None
    text: str
    key: str
    state: Literal["in use", "retired", "withdrawn", "never in the pool"]
    withdrawn_reason: str | None = None
    withdrawn_at: str | None = None
    audit_verdict: str | None = None
    audit_reason: str | None = None
    predicted_pass: float | None = None
    head_passes: int = 0  # over the whole window
    head_rollouts: int = 0
    rounds: list[QuestionRound] = Field(default_factory=list)  # rounds it was drawn in, oldest first
    trained_by: list[int] = Field(default_factory=list)  # crowned rounds whose training file used it
    consensus: ConsensusWrong | None = None
    answers: list[QuestionAnswer] = Field(default_factory=list)  # newest round first
    transcript_rounds: list[int] = Field(default_factory=list)  # rounds whose transcripts were read (so "no answer here" is meaningful)
    llm_verdict: QuestionVerdict | None = None  # the LLM judges' ruling (suspect key, else rolling audit); None if never judged
    llm_topic: TopicTag | None = None  # topic, difficulty and text-quality tags with probabilities; None if untagged
    llm_cause: JevCause | None = None  # Jev's cause for one failing answer, for always-failed questions in use
    llm_screen: dict[str, float] | None = None  # Jev's text screen: flag -> probability (unclear, needs_figure,
    # multiple_answers, partial_key, proof_style); None when not screened (not in the active pool when it ran)
    tried_all: int = 0  # every recorded attempt by any model over the window (firstpass's rule)
    passed_all: int = 0
    first_pass: FirstPassBy | None = None  # None when never passed, or passed at its first attempt


Core.model_rebuild()


# ---------------------------------------------------------------------------------------------------------------
# Guessing the answer (affinewatch.guess): the candidates the judges' classifier reads, and the verdicts it writes


class GuessCandidate(BaseModel):
    """One line of derived/guess_candidates.jsonl: an answer-guess phrase in its context, for a yes / no classifier."""

    id: str  # the first 16 hex characters of sha256(text): the same passage anywhere has one id, and one verdict
    kind: Literal["train_row", "test_answer"]
    round: int
    qid: str | None = None  # None for a training row whose prompt is not a catalogue question
    row: int | None = None  # train_row: the row of the round's crowned file
    role: Literal["head", "winner", "entry"] | None = None  # test_answer: the defending model, the winner, an entry
    uid: int | None = None  # the winner's or entry's uid (train_row: the crowned file's); None for the defending model
    sample: int | None = None  # test_answer
    phrase: str = ""  # the matched phrase
    text: str = ""  # the matched sentence with one neighbour each side, at most 600 characters


class GuessVerdict(BaseModel):
    answer_guess: bool = False  # the passage guesses its final answer because the question cannot be solved as given
    p: float = 0.0  # the classifier's probability of that


class GuessVerdicts(BaseModel):
    """derived/judge_guess.json, written by the judges' job; read when present."""

    model: str = ""  # the classifier that gave the verdicts
    generated_at: int = 0
    # set by the judges' job once its verdicts agree with a hand-labelled set of passages; until then the verdicts are
    # kept but decide nothing, and the phrase rule alone counts (guess.verdicts)
    validated: bool = False
    verdicts: dict[str, GuessVerdict] = Field(default_factory=dict)  # candidate id -> verdict


# ---------------------------------------------------------------------------------------------------------------
# The round page: one index per round with every question and every actor (dist/data/rv/r000NNN.json, written by
# affinewatch.roundview), and the small file of what changes after a round has closed (dist/data/questions_now.json)


class RvAnswer(BaseModel):
    """What is kept of one answer besides pass or fail."""

    a: str | None = None  # the final answer (inside the last \boxed{}), cut to 120 characters; None when there is none
    chars: int = 0
    tokens: int = 0
    guess_old: bool = Field(False, validation_alias=AliasChoices("guess_old", "guess"))  # a guess phrase of the old rule (affinewatch.guess.OLD); stored indexes say guess
    guess_answer: bool = False  # it guesses its final answer (affinewatch.guess); known only where RoundIndex.guess_read holds the answer's kind
    guess_trial: bool = False  # a guess phrase of the old rule that does not guess the answer (a trial step); known as guess_answer is
    differs: bool = False  # passed, but the answer differs from the key in form
    looks_right: bool = False  # failed, but the answer looks right


class RvTrainRow(BaseModel):
    row: int
    stage: int = 0
    kind: Literal["paired", "imitation"] = "paired"  # paired: sampled and scored 1 or 0; imitation: an answer to copy
    reward: float = 0.0
    a: str | None = None  # the row's final answer, cut to 120
    match: bool | None = None  # it equals the key
    chars: int = 0
    copied: float = 0.0  # share of the row that is copied pool text
    flags: list[str] = []  # the row flags metrics_batch already computes, minus the ones that depend on today's lists


class RvFile(BaseModel):
    """What the winner's training file holds on one question."""

    rows: list[RvTrainRow] = []  # the question is a prompt of the file: its rows
    key_in_rows: list[int] = []  # it is not a prompt, but its text and key sit inside these rows (at most 20)
    share_challenger: int | None = None  # longest passage, in characters, that the winner's answer shares with these rows
    share_defender: int | None = None  # the same for the defending model's answers (the larger of its samples)


class RvQuestion(BaseModel):
    qid: str
    pos: int  # draw position: index into every letters string
    w: float  # draw weight
    easy: bool = False  # easy-check question: never scored
    group: SourceGroup
    text: str = ""  # the first 160 characters of the question
    key: str = ""  # cut to 120
    before: list[int] = []  # [passes, answers] of the defending model on it in earlier rounds of the window; [] when never drawn before
    d: str = ""  # the defending model's letters, one per sample (P, F, C, E or -)
    da: list[RvAnswer] = []  # one per sample, when the answers were read (a round with answer facts); else []
    ca: dict[str, RvAnswer] = {}  # uid (as a string) -> that challenger's answer, for challengers whose answers are kept
    file: RvFile | None = None  # only when the winner's file trained on the question or holds its key
    trained_before: int = 0  # merged crowned files in the defending model's lineage that trained on it before this round (roundview.lineage; files of the window only); left out when 0
    trained_last: int | None = None  # the crown round of the latest of those files; this round minus it is "rounds ago"; left out when never trained on
    tried_before: int = 0  # attempts at it by any model in earlier rounds of the window (firstpass's rule); left out when 0
    passed_before: int = 0  # passes among them; left out when 0
    p_first: float | None = None  # never-solved questions (an attempt, no pass): luck's chance of a pass per answer (firstpass.p_first); left out otherwise


class RvSummary(BaseModel):
    """Head to head on scored questions, by affinewatch.headtohead."""

    n: int = 0
    counts: dict[str, int] = {}  # gained, lost, both_pass, both_fail, split, split_pass, split_fail
    points: dict[str, float] = {}  # gained, lost, split_pass, split_fail, both_pass, both_fail: sum(w * term) / sum(w); 0.0193 is 1.93 points
    gain: float = 0.0  # the sum of points: must equal the validator's gain for this entry (estimator.paired_est)


class Paired(BaseModel):
    """The defending model's mean pass share on the same questions before (its control) and now, and the challenger's
    on those of them it answered."""

    n: int = 0  # questions (pooled: question-rounds) with both
    before: float = 0.0
    now: float = 0.0
    challenger: float | None = None  # the challenger's mean pass share over the ones it answered; left out when none
    challenger_n: int | None = None  # how many it answered, when not all n; left out otherwise


class TrainedBucket(BaseModel):
    """The scored test questions of one round by how many merged crowned files had trained on them before it.
    Questions in this round's challenger's own file are left out of the buckets and form ``GainRound.trained_file``."""

    times: int  # 0, 1, 2, 3 (3 = three or more); -1 for GainRound.trained_file; -2 every times together (GainRounds.trained_recency); -3 trained on at least once, the own file left out (trained_any)
    n: int  # scored questions
    defender: list[int]  # [passes, answers] of the defending model, both samples
    defender_rate: Rate  # mean over questions of the question's pass share; range from the spread across questions (not from answers, the two samples of a question are not independent)
    challenger: list[int] | None = None  # [passes, answers] of the default challenger
    challenger_rate: Rate | None = None
    gain: float | None = None  # challenger minus defending model on these questions alone, the validator's weights, as a fraction
    gain_se: float | None = None  # the validator's formula on these questions
    before: list[int] | None = None  # the control, [passes, answers] of the defending model on these questions: for a question trained on before, in the rounds up to and including the round whose crowned file first trained on it (that round's defender had not seen the file); otherwise in all earlier rounds
    before_rate: Rate | None = None  # same construction as defender_rate, over questions with at least one such answer; n = those questions
    lift: float | None = None  # the defending model now minus its own record before, over exactly the questions that have both (paired.now - paired.before; not defender_rate - before_rate, which cover different questions); a fraction
    lift_se: float | None = None  # from the per-question differences (question pass share now minus its own earlier share), so a question is its own control
    paired: Paired | None = None  # the mean pass shares before and now behind ``lift``; left out when no question has both
    first_met: int = 0  # never trained on (the bucket of times 0, the cell (0, "never") and their pooled forms) only: questions with no earlier answer of the defending model, met for the first time, so out of ``paired``; left out when 0


Recency = Literal["never", "old", "mid", "recent", "file"]  # never | last trained 21 or more rounds ago | 6 to 20 | 1 to 5 | in this round's challenger's own file


class TrainedCell(TrainedBucket):
    """One cell of the grid times trained (0, 1, 2, 3 or more) x how long ago the lineage last trained on the
    question (roundview.trained_grid); same fields and the same construction as a bucket."""

    recency: Recency


class RvChallenger(BaseModel):
    uid: int
    queue_pos: int
    role: Literal["winner", "entry"] = "entry"
    status: str | None = None
    letters: str = ""  # one letter per draw position
    text: Literal["full", "final", "none"] = "none"  # full: every answer's text can be opened; final: final answers only; none: pass or fail only
    flagged: bool = False  # drift above the watch line
    best: bool = False  # the best scored entry by signal
    summary: RvSummary = RvSummary()
    trained: list[TrainedBucket] = []  # its scored questions by how many merged crowned files trained on them before (roundview.trained_buckets); the winner's own file is left out of them; left out when empty
    trained_file: TrainedBucket | None = None  # the winner: the questions of its own file (times -1)
    trained_any: TrainedBucket | None = None  # every question trained on at least once, its own file left out as in the buckets (times -3)
    trained_grid: list[TrainedCell] = []  # cells with at least one question; times 0..3 x recency; left out when empty


class RvFileQuestion(BaseModel):
    """A question of the winner's file that is not in this round's test."""

    qid: str | None = None  # None for a row that maps to no pool question
    group: SourceGroup | None = None
    text: str = ""
    key: str = ""
    rows: list[RvTrainRow] = []
    before: list[int] = []  # [passes, answers] of the defending model on it in earlier rounds of the window (the rule of RvQuestion.before); [] when never drawn before


class RvFileInfo(BaseModel):
    uid: int
    questions: int = 0  # distinct questions the file trains on
    rows: int = 0
    in_test: int = 0  # of them, scored questions of this test
    in_easy: int = 0
    full: bool = False  # every row's full text can be opened (data/full/r000NNN/train/)
    others: list[RvFileQuestion] = []  # its questions that are not in this test
    holds: dict[str, list[str]] = {}  # row number -> ids of test questions whose key that row holds (at most 40 a row); {} for an ordinary file


class RoundIndex(BaseModel):
    version: int = 9  # 2: fields at their default value left out (roundview.dump_index); 3: identical; 4: trained_before; 5: trained_last, trained_grid; 6: lift and paired on every bucket, trained_any; 7: tried_before, passed_before; 8: p_first; 9: guess_old, guess_answer, guess_trial, guess_read
    round: int
    n_scored: int = 0
    n_easy: int = 0
    samples: int = 0  # samples of the defending model per question
    defender_pass: list[float] = []  # unweighted pass rate of each sample on scored questions
    defender_text: Literal["full", "final", "none"] = "none"
    default_uid: int | None = None  # the winner; else the best scored entry by signal; None when no entry was scored
    challengers: list[RvChallenger] = []  # queue order; every entry with an outcome string
    file: RvFileInfo | None = None  # the winner's training file, when it is published
    questions: list[RvQuestion] = []  # draw order
    identical: dict[str, float] = {}  # what a model identical to the defending one is expected to show in each class (headtohead.expected_identical), in points like RvSummary.points; the page subtracts it from any challenger's points; {} when it cannot be estimated
    guess_read: list[str] = []  # full-text kinds ("head", "winner", "entry-u<uid>") whose answers carry guess_answer and guess_trial (affinewatch.guess); the others' answers have guess_old only


class TopicIndex(BaseModel):
    """Topic tags, compactly: each tagged question's topic as an index into ``order``."""

    order: list[str] = []  # topic ids, in display order
    labels: dict[str, str] = {}  # topic id -> its name
    q: dict[str, int] = {}  # question id -> index into order


class QuestionsNow(BaseModel):
    """dist/data/questions_now.json: what changes after a round has closed. Written at every build."""

    generated_at: int = 0
    broken: dict[str, str] = {}  # question id -> why it is on today's removed-as-broken list, in plain words
    topics: TopicIndex | None = None  # None when no question has a topic tag


# ---------------------------------------------------------------------------------------------------------------
# Where the gain came from, round by round (dist/data/gain_rounds.json, written at every build from the round indexes)


class GainGroup(BaseModel):
    n: int = 0  # scored questions of the round's test in the group
    net: float | None = None  # points of the challenger's gain that fall in the group: sum over the group of w × term, divided by the sum of w over ALL scored questions (so the sources' nets add up to the gain). None for a group defined by the answers themselves (see below)
    se: float | None = None  # standard error of that net: the validator's estimator formula restricted to the group, scaled the same way
    counts: dict[str, int] = {}  # the six classes within the group


class GainEntry(BaseModel):
    uid: int
    gain: float
    won: bool = False


class GainEasy(BaseModel):
    n: int = 0
    challenger: int = 0  # easy-check questions the challenger passed
    defender: list[int] = []  # passed by each sample of the defending model


class FirstPassSide(BaseModel):
    """First-time passes of one round for one reading of "never passed" (affinewatch.firstpass): the scored questions
    of the test that had the earlier attempts and no pass, and who passed them now. Untrusted entries are left out."""

    never: int = 0  # scored questions of this round's test in the never-passed set
    defender: int = 0  # of them, passed by the defending model in this round (either sample)
    defender_answers: int = 0  # its passing answers on them
    defender_attempts: int = 0  # its answers on them (P, F or C): the "out of" of defender_answers
    challenger: int | None = None  # passed by the default challenger (GainRound.uid); None when it is not counted
    challenger_attempts: int | None = None  # questions of the set the default challenger answered
    entries: dict[str, list[int]] = {}  # uid -> [passed, answered], every trusted entry with an outcome string
    any_model: int = 0  # passed by any trusted model in this round: the questions that leave the set now
    expected_defender: float | None = None  # passes a model no better than the defending one makes by luck alone
    expected_challenger: float | None = None  # the same for one answer per question, on those the challenger answered
    expected_se_defender: float | None = None
    expected_se_challenger: float | None = None
    cum_first: int = 0  # distinct questions first passed in or before this round, by a trusted model
    cum_never: int = 0  # distinct questions in a test in the never-passed state in or before this round
    left_out: list[int] = []  # uids of this round's untrusted entries (keyreach): never counted
    min_attempts: int = 0  # earlier attempts, every one failed, that put a question in this set (firstpass.SIDES)
    first_held: int = 0  # of this round's first-time solves (any_model), passed again by the defending model at its next answer
    first_once: int = 0  # the rest of them: failed then, or not answered again yet (first_held + first_once = any_model)
    first_unseen: int = 0  # of first_once, not answered again by the defending model yet: undecided
    cum_held: int = 0  # first-time solves in or before this round that held, decided by this round
    cum_expected: float | None = None  # first-time solves luck gives in or before this round, every trusted answer while in the set
    cum_expected_se: float | None = None
    cum_expected_held: float | None = None  # a lucky first-time solve, then a lucky pass of the defending model at its next answer, decided by this round
    cum_expected_held_se: float | None = None


class FirstPass(BaseModel):
    min16: FirstPassSide | None = None  # at least 16 earlier attempts, no pass: the default reading (None only in files written before it)
    min4: FirstPassSide  # at least 4 earlier attempts, no pass
    any: FirstPassSide  # at least 1 earlier attempt, no pass


class GainRound(BaseModel):
    round: int
    uid: int | None = None  # the challenger: the winner, else the best scored entry by signal
    role: Literal["winner", "best"] = "best"
    n: int = 0
    counts: dict[str, int] = {}  # gained, lost, both_pass, both_fail, split, split_pass, split_fail
    points: dict[str, float] = {}  # six classes; they sum to gain
    identical: dict[str, float] = {}  # the yardstick (section 1); {} when it cannot be estimated
    gain: float = 0.0
    se: float | None = None  # the entry's published standard error (core entries), for the noise band
    bar: float | None = None  # the crown bar on the signal in that round
    groups: dict[str, GainGroup] = {}
    by_source: dict[str, GainGroup] = {}  # miner | original | screened
    by_topic: dict[str, GainGroup] = {}  # topic ids; {} when the round's questions are untagged
    easy: GainEasy | None = None
    entries: list[GainEntry] = []  # every scored entry of the round
    trained: list[TrainedBucket] = []  # buckets with at least one question, in order 0..3
    trained_file: TrainedBucket | None = None  # the questions in the challenger's own file (crowned rounds), times -1
    trained_any: TrainedBucket | None = None  # the default challenger's questions trained on at least once, as its round index has it (times -3)
    trained_grid: list[TrainedCell] = []  # the default challenger's grid, as its round index has it
    first: FirstPass | None = None  # first-time passes (affinewatch.firstpass); None when they could not be counted


class TrainedRange(BaseModel):
    """The three pooled training tables over one range of rounds (roundview.trained_ranges): the same function as the
    top-level tables, over only the rounds of the range. A question's history is not cut: times trained, rounds since
    last trained and the record before the first training come from every earlier round, as in each round's index."""

    first: int  # the first and last round of the build's round axis the range covers
    last: int
    rounds: int = 0  # rounds in it with pooled data
    trained_times: list[TrainedBucket] = []
    trained_pooled: list[TrainedCell] = []
    trained_recency: list[TrainedCell] = []


class GainRounds(BaseModel):
    generated_at: int = 0
    topics: TopicIndex | None = None  # order and labels only (q empty)
    rounds: list[GainRound] = []  # oldest first, every round that has an index and a scored entry
    trained_pooled: list[TrainedCell] = []  # the grid's cells over every round of the window, the default challengers' (roundview.pooled_cells): n = question-rounds; rates and lift as means over question-rounds; gain as the mean over rounds weighted by the cell's questions; every range and se clustered by round and by question (the same question returns in many rounds; the round part alone is the spread across rounds)
    trained_recency: list[TrainedCell] = []  # the same by recency alone (times -2): never; recent, mid and old, each over every times >= 1; file over every times
    trained_times: list[TrainedBucket] = []  # the same by times alone, the buckets pooled: 0, 1, 2, 3 and -3 (trained on at least once), the own file left out as in the buckets
    trained_by_range: dict[str, TrainedRange] = {}  # the three tables for the Progress page's range presets, keyed as the page writes them ("last10", "last30", "163-", "175-", "all"; roundview.RANGES); a preset whose start is outside the build is left out; "all" equals the three above
