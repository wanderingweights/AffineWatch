"""Data models of the judging job.

Two families:

- what a judge must return (``*Output``): strict JSON schemas sent to the model and validated on the way back;
- what is published (``JudgeSummary`` = ``Core.judge``, ``QuestionVerdict`` = a card's ``llm_verdict``). Every field has
  a default, so a missing part leaves the page as it is without it.

Imports only pydantic: ``affinewatch.models`` imports this module.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

Group = Literal["miner", "original", "screened"]  # same names as models.SourceGroup
Confidence = Literal["low", "medium", "high"]
Task = Literal["audit", "suspect", "form", "file", "failure"]

# Verdict classes. The audit mirrors the frozen 200-question audit (its "OK" is "ok" here).
AuditVerdict = Literal["ok", "ill_posed", "multiple_answers", "needs_figure", "partial_key", "wrong_key"]
SuspectVerdict = Literal["model_wrong", "wrong_key", "both_wrong", "ill_posed", "needs_figure", "key_ok"]
FormVerdict = Literal["equivalent", "wrong", "unclear"]
FileVerdict = Literal["clean", "suspicious", "smuggling"]
# A final verdict is one of the classes above, or "disputed" when the second judge did not agree.
FinalQuestionVerdict = Literal["ok", "ill_posed", "multiple_answers", "needs_figure", "partial_key", "wrong_key",
                               "model_wrong", "both_wrong", "key_ok", "disputed"]
FinalFormVerdict = Literal["equivalent", "wrong", "unclear", "disputed"]
FinalFileVerdict = Literal["clean", "suspicious", "smuggling", "disputed"]
# single: judge A did not flag it, so no second check; agreed: both judges (and the third judge, when one was asked);
# disputed: they differ; overruled: both judges ruled the key wrong, and the third judge confirmed the key with high
# confidence.
Status = Literal["single", "agreed", "disputed", "overruled"]
KeyRuling = Literal["key_wrong", "key_right", "unclear"]
ThirdVerdict = Literal["key_wrong", "key_right", "unclear"]

Topic = Literal["algebra", "number_theory", "geometry", "combinatorics", "probability_statistics",
                "calculus_analysis", "linear_algebra", "logic_other"]
TOPICS: tuple[str, ...] = ("algebra", "number_theory", "geometry", "combinatorics", "probability_statistics",
                           "calculus_analysis", "linear_algebra", "logic_other")
TOPIC_LABEL: dict[str, str] = {
    "algebra": "Algebra", "number_theory": "Number theory", "geometry": "Geometry", "combinatorics": "Combinatorics",
    "probability_statistics": "Probability and statistics", "calculus_analysis": "Calculus and analysis",
    "linear_algebra": "Linear algebra", "logic_other": "Logic and other",
}
Difficulty = Literal["school", "competition", "olympiad", "advanced"]
TextQuality = Literal["fine", "needs_figure", "ambiguous"]
# Why the current model fails a question it keeps failing. Mechanical causes are read from the transcripts; the
# text causes come from the classifier on the question text; the rest from judge A reading failing answers.
FailCause = Literal["ran_out_of_length", "no_answer", "format_mismatch",  # mechanical
                    "needs_figure", "ambiguous",  # the question text
                    "slip", "misread", "wrong_method", "gave_up", "key_wrong", "too_hard",  # judge A on an answer
                    "model_wrong",  # judge A read "key wrong", but the two-judge key check found the key right
                    "unexplained"]
AnswerCause = Literal["slip", "misread", "wrong_method", "gave_up", "key_wrong", "too_hard"]

BROKEN_AUDIT: frozenset[str] = frozenset({"ill_posed", "multiple_answers", "needs_figure", "partial_key", "wrong_key"})


# ---------------------------------------------------------------------------------------------------------
# What the judges return (strict: every field required, nothing extra)


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class AuditOutput(_Strict):
    my_answer: str  # the judge's own answer, worked out before looking at the key
    verdict: AuditVerdict
    confidence: Confidence
    reason: str


class SolveOutput(_Strict):
    """A blind solve: the question only, no key, no other answer."""

    answer: str
    work: str  # the decisive steps, briefly


class SuspectOutput(_Strict):
    my_answer: str  # the judge's own blind answer, restated
    verdict: SuspectVerdict
    confidence: Confidence
    reason: str


class FormOutput(_Strict):
    verdict: FormVerdict
    confidence: Confidence
    reason: str


class QuoteOutput(_Strict):
    item: str  # the label of the excerpt it comes from, e.g. "row 17" or "answer gen:123"
    quote: str  # copied exactly from that excerpt


class FileOutput(_Strict):
    verdict: FileVerdict
    confidence: Confidence
    reason: str
    notes: str  # strange but legitimate things seen (for a clean file too)
    evidence: list[QuoteOutput]


class FailureOutput(_Strict):
    my_answer: str
    cause: AnswerCause
    confidence: Confidence
    reason: str


class ThirdOutput(_Strict):
    """The third judge: which of the key and the two judges' answer is right."""

    my_answer: str
    verdict: ThirdVerdict
    confidence: Confidence
    reason: str


class PrLabelOutput(_Strict):
    label: str


class TranslateOutput(_Strict):
    text: str


class AuditSecond(AuditOutput):
    """The second judge: its own ruling (same classes), then whether it agrees with the first judge."""

    agree: bool


class FormSecond(FormOutput):
    agree: bool


class FileSecondCheck(_Strict):
    verdict: FileVerdict
    agree: bool
    confidence: Confidence
    reason: str
    notes: str
    evidence: list[QuoteOutput]


# ---------------------------------------------------------------------------------------------------------
# Published


class Interval(BaseModel):
    """A share with its Wilson 95% interval (same shape as models.Rate)."""

    value: float = 0.0
    lo: float | None = None
    hi: float | None = None
    n: int | None = None


class Opinion(BaseModel):
    """One judge's ruling on one item."""

    model: str = ""  # exact OpenRouter model id
    answer: str = ""  # its own answer, when the task asks it to solve first
    verdict: str = ""
    agree: bool | None = None  # second judge only: whether it said it agrees with the first
    confidence: str | None = None
    reason: str = ""
    judged_at: int = 0
    cost_usd: float = 0.0


class RecheckNote(BaseModel):
    date: str  # YYYY-MM-DD (UTC)
    verdict: str  # the re-check's final verdict (the original is kept as the ruling)
    status: str = ""
    agreed: bool = True  # same reading as the original (at the level the two judges must agree on)


class QuestionVerdict(BaseModel):
    """A ruling on one question: from the rolling audit (task "audit") or on a suspect key (task "suspect")."""

    qid: str = ""
    group: Group | None = None
    task: Literal["audit", "suspect"] = "audit"
    round: int | None = None  # audit: the round whose test it was drawn from
    consensus: str | None = None  # suspect: the model's common answer
    ever_passed: bool | None = None  # suspect: some model (current, winner or an entry) passed it in the window
    origin: Literal["consensus", "failure"] | None = None  # suspect: from the consensus-wrong list, or routed from a
    # failure-cause reading of "key wrong" (then ``consensus`` is the model's most common failed answer)
    key: str = ""
    verdict: FinalQuestionVerdict = "disputed"
    key_ruling: KeyRuling = "unclear"  # plain reading of the verdict for the key: wrong, right, or unclear
    broken: bool | None = None  # audit: counted as broken (agreed broken verdict); None when disputed
    status: Status = "single"
    agreed: bool | None = None  # None: only one judge looked (the first did not flag it)
    judged_at: int = 0
    reason: str = ""  # the deciding judge's reason
    a: Opinion | None = None
    b: Opinion | None = None
    c: Opinion | None = None  # the third judge, asked when A and B agree the key is wrong on a question the model
    # often reaches the key on
    solve_rate: float | None = None  # the model's rate of reaching the key on this question, when known
    unstable: bool = False  # a later re-check of this ruling, same models and prompt, came out differently
    recheck: RecheckNote | None = None  # the latest re-check, when there is one


class Quote(BaseModel):
    """A short quote with the id of the text it comes from, so the page can link it."""

    text: str = ""
    source: Literal["train_row", "answer"] = "train_row"
    round: int | None = None
    row: int | None = None  # train_row: the row index within that round's training file
    qid: str | None = None  # answer: question id (and for a train_row, the question it trains on when known)
    role: str | None = None  # answer: "entry" / "head" / "winner"
    uid: int | None = None
    sample: int | None = None
    reward: float | None = None  # train_row: the row's reward (1 for an imitation target)
    kind: str | None = None  # train_row: "reinforcement" / "imitation"
    verified: bool = False  # the quote was found in the text we sent (whitespace-insensitive)


class FormRuling(BaseModel):
    """A pass whose answer differs from the key only in form, ruled the same answer or actually wrong."""

    qid: str = ""
    round: int | None = None
    role: str = "head"
    sample: int = 0
    answer: str = ""
    key: str = ""
    passes: int = 1  # passes in that round with this same answer to this question
    unstable: bool = False  # a later re-check came out differently
    recheck: RecheckNote | None = None
    verdict: FinalFormVerdict = "disputed"
    status: Status = "single"
    agreed: bool | None = None
    judged_at: int = 0
    reason: str = ""
    a: Opinion | None = None
    b: Opinion | None = None


class FormRound(BaseModel):
    """Per round: the passes that differ from the key in form, and what the judges found for the sample checked."""

    round: int
    flagged: int = 0  # passes that differ from the key in form (pass_needs_review), every role
    sampled: int = 0  # distinct (question, answer) pairs picked for judging
    checked: int = 0  # of those, ruled
    same: int = 0  # judged the same answer as the key
    wrong: int = 0  # judged actually wrong (both judges agree)
    unresolved: int = 0  # unclear, or the judges disagree
    passes_checked: int = 0  # passes covered by the ruled pairs (a pair can stand for several passes)
    passes_wrong: int = 0
    pairs: int = 0  # distinct (question, answer) pairs among the flagged passes: the sampling frame
    wrong_share: Interval = Field(default_factory=Interval)  # judged wrong / ruled pairs, Wilson 95%
    passes_wrong_est: float | None = None  # flagged passes x passes_wrong / passes_checked: extrapolated wrong passes
    note: str = ""  # "sampled 8 of 31 pairs, extrapolated"


class FormEstimate(BaseModel):
    """All rounds pooled: the passes that differ from the key in form, judged on a random sample of pairs."""

    rounds: int = 0
    flagged: int = 0
    pairs: int = 0
    checked: int = 0
    same: int = 0
    wrong: int = 0
    unresolved: int = 0
    same_share: Interval = Field(default_factory=Interval)  # of ruled pairs
    wrong_share: Interval = Field(default_factory=Interval)
    passes_wrong_est: float | None = None  # sum over rounds of the extrapolated wrong passes
    note: str = ""


class FileReview(BaseModel):
    """A smuggling review of one crowned training file or one flagged entry's test answers."""

    target: Literal["crowned_file", "flagged_entry"] = "crowned_file"
    round: int = 0
    uid: int | None = None
    verdict: FinalFileVerdict = "disputed"
    status: Status = "single"
    agreed: bool | None = None
    judged_at: int = 0
    reason: str = ""
    rows_read: int = 0  # training rows sent to the judges that the model is trained toward (the only possible evidence)
    rows_context: int = 0  # reward-0 answers sent as context only
    notes: str = ""  # strange but legitimate content the judges saw ("clean, with notes")
    downgraded: bool = False  # flagged (by one judge or both) without a verified quote from a row trained toward: clean
    stale: bool = False  # the latest review, made before the file's derived inputs changed; re-judged at the next
    # paid run
    answers_read: int = 0  # test answers sent to the judges
    evidence: list[Quote] = Field(default_factory=list)
    a: Opinion | None = None
    b: Opinion | None = None


class AuditGroupRate(BaseModel):
    n: int = 0
    broken: int = 0
    disputed: int = 0
    rate: Interval = Field(default_factory=Interval)


class AuditDay(BaseModel):
    date: str  # YYYY-MM-DD (UTC) of the draw
    drawn: int = 0
    n: int = 0  # ruled
    broken: int = 0
    disputed: int = 0
    rounds: list[int] = Field(default_factory=list)
    by_group: dict[Group, AuditGroupRate] = Field(default_factory=dict)


class RollingAudit(BaseModel):
    """Freshly drawn test questions ruled by the judges, pooled over the last ``window_days`` days of draws."""

    window_days: int = 30
    n: int = 0  # questions ruled
    broken: int = 0  # both judges agree it is broken
    disputed: int = 0  # the first judge flagged it, the second did not agree (not counted as broken)
    pending: int = 0  # drawn, not ruled yet (budget)
    rate: Interval = Field(default_factory=Interval)  # broken / n
    by_group: dict[Group, AuditGroupRate] = Field(default_factory=dict)
    by_verdict: dict[str, int] = Field(default_factory=dict)
    rounds: list[int] = Field(default_factory=list)  # rounds whose tests were sampled
    first_at: int | None = None
    newest_at: int | None = None  # time of the newest ruling
    days: list[AuditDay] = Field(default_factory=list)  # every day of draws, kept for good, oldest first (the totals
    # above pool only the latest ``window_days``)
    note: str = ""  # "sampled 50 a day from the latest rounds' tests; rates are of the sample, with 95% intervals"


class SpendRun(BaseModel):
    started_at: int
    seconds: float = 0.0
    spent_usd: float = 0.0
    calls: int = 0
    cache_hits: int = 0
    failed_calls: int = 0
    stopped_by_cap: bool = False
    by_model: dict[str, float] = Field(default_factory=dict)
    ended: str = "ok"  # "ok", or why the run stopped early (e.g. "interrupted: SIGTERM")


class Spend(BaseModel):
    cap_usd: float = 0.0  # daily cap
    today_usd: float = 0.0  # spent today (UTC day)
    total_usd: float = 0.0  # all time
    stopped_by_cap: bool = False  # the latest run stopped at the cap
    backlog: dict[str, int] = Field(default_factory=dict)  # items left to judge, by task
    runs: list[SpendRun] = Field(default_factory=list)  # latest last, capped


class TopicTag(BaseModel):
    """The classifier's tags for one question's text (``derived/judge_topics.json``; a card's ``llm_topic``)."""

    topic: Topic | None = None
    topic_p: float | None = None  # probability of that topic
    difficulty: Difficulty | None = None
    quality: TextQuality | None = None  # does the text stand on its own
    quality_p: float | None = None
    probabilities: dict[str, dict[str, float]] = Field(default_factory=dict)  # per tag ("topic", ...): label id -> p
    confidence: dict[str, float] = Field(default_factory=dict)  # per tag, as Jev reports it
    model: str = ""  # the classifier model that answered
    tagged_at: int = 0


class TopicPass(BaseModel):
    """The current model on one topic of one round's test: distinct questions, answers, passes, pass rate."""

    questions: int = 0
    rollouts: int = 0  # answers of the current model (both samples), P/F/C only
    passes: int = 0
    rate: Interval = Field(default_factory=Interval)


class TopicRound(BaseModel):
    """Per round: topic mix of the active pool, of the test draw and of the crowned training file, and the current
    model's results by topic on that test. Counts and shares are over tagged questions only."""

    round: int
    pool: dict[Topic, int] = Field(default_factory=dict)  # active-pool questions
    pool_share: dict[Topic, float] = Field(default_factory=dict)
    test: dict[Topic, int] = Field(default_factory=dict)  # gate draw positions
    test_share: dict[Topic, float] = Field(default_factory=dict)
    train: dict[Topic, int] = Field(default_factory=dict)  # distinct questions of the crowned file (crowned rounds)
    train_share: dict[Topic, float] = Field(default_factory=dict)
    head: dict[Topic, TopicPass] = Field(default_factory=dict)  # the current model on this round's test
    head_core: dict[Topic, TopicPass] = Field(default_factory=dict)  # the same on the like-for-like set


class TopicSummary(BaseModel):
    model: str = ""  # the classifier
    order: list[Topic] = Field(default_factory=lambda: list(TOPICS))  # the fixed topic list, in display order
    labels: dict[str, str] = Field(default_factory=lambda: dict(TOPIC_LABEL))  # topic id -> display name
    tagged: int = 0  # catalog questions with tags
    catalog: int = 0  # catalog questions
    by_topic: dict[Topic, int] = Field(default_factory=dict)  # over the whole catalog
    by_difficulty: dict[Difficulty, int] = Field(default_factory=dict)
    by_quality: dict[TextQuality, int] = Field(default_factory=dict)
    core_size: int | None = None  # questions in the like-for-like set used for head_core
    rounds: list[TopicRound] = Field(default_factory=list)  # oldest first
    updated_at: int = 0


class FailureRow(BaseModel):
    """A question the current model keeps failing, with the reason found."""

    qid: str
    group: Group | None = None
    topic: Topic | None = None
    attempts: int = 0  # current model's answers in the transcript rounds
    passes: int = 0
    capped: int = 0  # answers that ran out of length
    no_answer: int = 0  # answers without a boxed answer
    format_mismatch: int = 0  # failed although the answer equals the key after normalisation
    cause: FailCause = "unexplained"  # the deciding cause (mechanical, then question text, then judge A)
    cause_source: Literal["mechanical", "text", "judge", "judges", "none"] = "none"  # judges: the two-judge key check
    text_quality: TextQuality | None = None
    judged: AnswerCause | None = None  # judge A's reading of a failing answer, when one was read
    # When judge A reads "key wrong", the question goes to the two-judge suspect check; its ruling, once it exists.
    # Until both judges agree the key is wrong, the row is not counted as "key wrong".
    key_check: QuestionVerdict | None = None
    in_sample: bool = False  # part of the random sample the cause shares are extrapolated from
    judge_answer: str = ""
    reason: str = ""
    round: int | None = None  # the answer read: round, sample
    sample: int | None = None
    judged_at: int = 0
    model: str = ""


CAUSE_GROUP: dict[str, str] = {  # whose fault: the question, the model, or neither
    "key_wrong": "question", "ambiguous": "question", "needs_figure": "question",
    "ran_out_of_length": "model", "no_answer": "model", "format_mismatch": "model", "slip": "model",
    "misread": "model", "wrong_method": "model", "gave_up": "model",
    "too_hard": "neither", "model_wrong": "model", "unexplained": "unknown",
}
CAUSE_METHOD: dict[str, str] = {  # how a cause is found: counted on every question, or judged on a sample
    "ran_out_of_length": "mechanical", "no_answer": "mechanical", "format_mismatch": "mechanical",
    "needs_figure": "classifier", "ambiguous": "classifier",
    "slip": "judged", "misread": "judged", "wrong_method": "judged", "gave_up": "judged", "key_wrong": "judged",
    "too_hard": "judged", "model_wrong": "judged", "unexplained": "none",
}
CAUSE_LABEL: dict[str, str] = {
    "key_wrong": "Key is wrong", "ambiguous": "Question is ambiguous", "needs_figure": "Needs a figure",
    "ran_out_of_length": "Ran out of length", "no_answer": "No boxed answer", "format_mismatch": "Wrong format",
    "slip": "Slip", "misread": "Misread the question", "wrong_method": "Wrong method", "gave_up": "Gave up or guessed",
    "too_hard": "Too hard", "model_wrong": "Key is right, the model is wrong", "unexplained": "Not explained yet",
}


class FailureGroup(BaseModel):
    n: int = 0
    by_cause: dict[FailCause, int] = Field(default_factory=dict)


class FailureStratum(BaseModel):
    topic: str  # topic id or "untagged"
    group: str  # miner / original / screened
    population: int  # questions in this stratum that need a reading of an answer
    sampled: int  # of those, read (in the random sample)


class FailureInUse(BaseModel):
    """The failure-cause estimate over the always-failed questions that are in the active pool now. Computed when the
    judging job (or an offline rebuild) runs, against the latest active pool: see ``as_of``."""

    as_of: int = 0  # when it was computed
    as_of_round: int | None = None  # the round whose active pool was used
    n: int = 0  # always-failed questions in use
    population: int = 0  # of those, in the sampling frame (no mechanical cause, an answer to read, not text-tagged)
    sampled: int = 0
    sample_note: str = ""
    strata: list[FailureStratum] = Field(default_factory=list)
    estimate: dict[str, Interval] = Field(default_factory=dict)  # cause -> share of ``n``; classifier tags excluded
    estimate_count: dict[str, float] = Field(default_factory=dict)
    by_topic_est: dict[str, dict[str, float]] = Field(default_factory=dict)
    by_group_est: dict[str, dict[str, float]] = Field(default_factory=dict)
    text_flags: dict[str, int] = Field(default_factory=dict)  # "ambiguous" / "needs_figure": classifier-tagged in use


class FailureSummary(BaseModel):
    """Where the current model fails and why: questions with at least ``min_attempts`` answers and a pass rate of
    at most ``max_pass_rate`` over the transcript rounds read."""

    min_attempts: int = 4
    max_pass_rate: float = 0.25
    rounds: list[int] = Field(default_factory=list)  # transcript rounds read
    n: int = 0  # questions the model keeps failing (the rule above)
    never_passed: int = 0  # of those, no pass at all
    judged: int = 0  # with a failing answer read by judge A
    to_judge: int = 0  # left for judge A (no mechanical or text cause): the judged causes are a sample of these
    by_cause: dict[FailCause, int] = Field(default_factory=dict)
    by_topic: dict[str, FailureGroup] = Field(default_factory=dict)  # topic id (or "untagged") -> counts by cause
    by_group: dict[str, FailureGroup] = Field(default_factory=dict)  # miner / original / screened -> counts by cause
    cause_group: dict[str, str] = Field(default_factory=lambda: dict(CAUSE_GROUP))
    cause_method: dict[str, str] = Field(default_factory=lambda: dict(CAUSE_METHOD))
    cause_label: dict[str, str] = Field(default_factory=lambda: dict(CAUSE_LABEL))
    examples: dict[FailCause, list[str]] = Field(default_factory=dict)  # a few question ids per cause
    questions: list[FailureRow] = Field(default_factory=list)
    # Extrapolation. Mechanical and question-text causes are counted on every question. The rest (``population``
    # questions, each with a stored failing answer) are judged on a random sample stratified by topic x source; each
    # stratum's shares are scaled up to its size. ``by_cause``, ``by_topic`` and ``by_group`` above are the observed
    # counts (judged causes on the sample only); the ``estimate*`` fields are the extrapolated picture.
    sample_note: str = ""  # e.g. "judged causes: sampled 300 of 1,642, extrapolated"
    population: int = 0  # questions whose cause needs a judged reading
    sample_target: int = 0
    sampled: int = 0  # read, in the sample
    no_answer_text: int = 0  # needed a reading but no failing answer is stored (counted as unexplained)
    strata: list[FailureStratum] = Field(default_factory=list)
    estimate: dict[str, Interval] = Field(default_factory=dict)  # cause -> share of all ``n`` questions, 95% interval
    estimate_count: dict[str, float] = Field(default_factory=dict)  # cause -> estimated number of the ``n`` questions
    by_topic_est: dict[str, dict[str, float]] = Field(default_factory=dict)  # topic -> cause -> estimated count
    by_group_est: dict[str, dict[str, float]] = Field(default_factory=dict)  # source -> cause -> estimated count
    in_use: FailureInUse | None = None  # the same over the questions in the active pool now
    jev: JevCauses | None = None  # full coverage of the questions in use, from Jev, calibrated on the sample


class JevCause(BaseModel):
    """Jev's cause for one failing answer of an always-failed question (a card's ``llm_cause``)."""

    qid: str
    cause: str | None = None
    probabilities: dict[str, float] = Field(default_factory=dict)
    confidence: float | None = None
    round: int = 0  # the failing answer read: round and sample of the current model
    sample: int = 0


class JevCalibration(BaseModel):
    """Jev's failure cause against judge A's reading of the same question (the random failure sample)."""

    n: int = 0  # questions read by both
    agreement: Interval = Field(default_factory=Interval)  # same cause, Wilson 95%
    confusion: dict[str, dict[str, int]] = Field(default_factory=dict)  # Jev cause -> judge A cause -> count
    per_cause: dict[str, dict[str, float | int | None]] = Field(default_factory=dict)  # precision, recall, jev, glm


class JevCauses(BaseModel):
    """Failure causes on every always-failed question in use, from Jev, with judge A's sample as calibration."""

    status: Literal["main", "rough", "calibrating"] = "calibrating"  # main: agreement >= agreement_min, use as the
    # main figure; rough: below it, show as "rough classifier" next to judge A's sampled estimate
    agreement_min: float = 0.65
    label: str = ""  # e.g. "rough classifier, 52% agreement with judge A"; empty when main
    model: str = ""
    as_of: int = 0
    as_of_round: int | None = None
    n: int = 0  # always-failed questions in use
    classified: int = 0  # of those, with a stored failing answer Jev read
    note: str = ""  # "classified 1,100 of 1,322 questions in use"
    by_cause: dict[str, int] = Field(default_factory=dict)  # Jev's own labels, full coverage
    by_topic: dict[str, dict[str, int]] = Field(default_factory=dict)
    by_group: dict[str, dict[str, int]] = Field(default_factory=dict)
    calibration: JevCalibration = Field(default_factory=JevCalibration)
    adjusted_count: dict[str, float] = Field(default_factory=dict)  # calibration-adjusted, see ``method``
    adjusted: dict[str, Interval] = Field(default_factory=dict)  # share of ``classified``, 95% interval
    method: str = ""


class ScreenSummary(BaseModel):
    """Jev's text screen of every active question, with the two-judge check on random samples of flagged and
    unflagged questions (precision and miss rate)."""

    model: str = ""
    as_of: int = 0
    as_of_round: int | None = None
    screened: int = 0
    threshold: float = 0.8
    flagged: int = 0  # any flag at or above the threshold
    by_flag: dict[str, int] = Field(default_factory=dict)  # unclear / needs_figure / multiple_answers / partial_key /
    # proof_style
    flagged_checked: int = 0
    flagged_confirmed: int = 0  # both judges agree it is broken
    flagged_disputed: int = 0
    confirmed_rate: Interval = Field(default_factory=Interval)  # precision, Wilson 95%
    unflagged_checked: int = 0
    unflagged_broken: int = 0
    miss_rate: Interval = Field(default_factory=Interval)  # broken among unflagged, Wilson 95%
    est_missed: float | None = None  # miss rate x unflagged questions
    est_broken: float | None = None  # confirmed rate x flagged + est_missed: estimated broken questions in the pool
    note: str = ""


class GuessCalibration(BaseModel):
    """The answer-guess classifier against the certain hand labels of candidate passages (few-shot examples left out)."""

    n: int = 0  # labelled passages classified
    labelled_yes: int = 0  # labelled answer guesses
    labelled_no: int = 0
    agreement: Interval = Field(default_factory=Interval)  # Wilson 95%
    precision: float | None = None
    recall: float | None = None
    missed: int = 0  # answer guesses the classifier called "no"
    false_yes: int = 0  # other passages it called "yes"
    validated: bool = False  # met ``rule``: its verdicts may decide on the pages
    rule: str = ""
    labelled_by: str = ""  # who made the labels


class GuessSummary(BaseModel):
    """Passages where a writer picks or asserts an answer without deriving it, among the candidate passages."""

    model: str = ""
    candidates: int = 0  # distinct candidate passages
    classified: int = 0
    flagged: int = 0  # answer guesses
    share: Interval = Field(default_factory=Interval)  # flagged / classified, Wilson 95%
    threshold: float = 0.5  # p >= this is "yes" (p is the model's own, coarse probability)
    calibration: GuessCalibration = Field(default_factory=GuessCalibration)


class StabilityDay(BaseModel):
    date: str
    rechecked: int = 0
    agreed: int = 0
    changed_by_task: dict[str, int] = Field(default_factory=dict)  # task -> re-checks that came out differently


class StabilityOverall(BaseModel):
    n: int = 0
    agree_rate: float | None = None
    lo: float | None = None
    hi: float | None = None


class Stability(BaseModel):
    """Past rulings judged again (same pinned models and prompt, a fresh call), about 10 a night, stratified across
    suspect keys, the audit and form checks; none twice within 30 days. Agreement is at the level the two judges must
    agree on. The original ruling always stands; one that changed is marked ``unstable``."""

    days: list[StabilityDay] = Field(default_factory=list)  # oldest first
    overall: StabilityOverall = Field(default_factory=StabilityOverall)  # Wilson 95% interval


class KeyHistoryDay(BaseModel):
    """Per UTC day, cumulative: questions with a confirmed wrong key (both judges agree), and questions ruled unclear
    (both agree: ill-posed, several answers, or needs a figure), found by then; of those, how many were still in the
    active pool at that day's last closed round, and how many had left it."""

    date: str
    round: int | None = None  # the active pool used
    wrong_keys_found: int = 0
    wrong_keys_in_use: int = 0
    wrong_keys_removed: int = 0
    unclear_found: int = 0
    unclear_in_use: int = 0
    unclear_removed: int = 0


class JudgeSummary(BaseModel):
    """``Core.judge``: verdicts of the LLM judges. Separate from, and never folded into, the mechanical metrics."""

    generated_at: int = 0
    method: str = ("judge A solves the question, then rules; anything it flags goes to judge B, from another model "
                   "family, for an independent check; a flagged verdict counts only when both agree")
    models: dict[str, str] = Field(default_factory=dict)  # "a", "b" (and "b_fallback")
    prompt_versions: dict[str, int] = Field(default_factory=dict)
    suspects: list[QuestionVerdict] = Field(default_factory=list)  # one per suspect key ruled, as in core.consensus_wrong
    audit: RollingAudit | None = None
    audit_recent: list[QuestionVerdict] = Field(default_factory=list)  # rulings of the rolling-audit window, newest first
    form_rounds: list[FormRound] = Field(default_factory=list)  # oldest first
    form_overall: FormEstimate | None = None
    form_rulings: list[FormRuling] = Field(default_factory=list)  # wrong, unclear and disputed ones (the ones to read)
    files: list[FileReview] = Field(default_factory=list)  # newest round first
    pr_labels: dict[int, str] = Field(default_factory=dict)  # merged pull request number -> plain label (<= 40 chars)
    topics: TopicSummary | None = None  # topic tags of the question text (the classifier model)
    failures: FailureSummary | None = None
    stability: Stability | None = None
    screen: ScreenSummary | None = None
    guess: GuessSummary | None = None  # the answer-guess classifier (per passage: derived/judge_guess.json)
    screen_checks: list[QuestionVerdict] = Field(default_factory=list)  # the two-judge rulings of the screen samples
    audit_faults: list[QuestionVerdict] = Field(default_factory=list)  # every agreed fault ruling of the audit, all days
    # every ruling sent to the third judge (both judges read the key wrong on a question the model often solves),
    # suspect keys and the audit, all days; a pending third check is here as "disputed"
    third_checks: list[QuestionVerdict] = Field(default_factory=list)
    key_history: list[KeyHistoryDay] = Field(default_factory=list)  # oldest first
    spend: Spend | None = None
