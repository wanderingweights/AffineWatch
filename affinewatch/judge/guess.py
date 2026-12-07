"""The "answer guess" classifier: does a passage pick or assert a final answer without deriving it?

Input: ``derived/guess_candidates.jsonl`` (``models.GuessCandidate``; one verdict per distinct ``id``). Output:
``derived/judge_guess.json`` (``models.GuessVerdicts``), with ``validated`` true only when the classifier agrees with
the hand labels well enough (``AGREE_MIN``, ``MISSES_MAX``); until then the pages use the phrase rule alone.

Classifier: the configured classifier model (``Judges.classifier``, reasoning off), few-shot with labelled passages
that are not candidates, so the validation passages stay unseen. Each verdict is cached by passage id.

Validation set: the labels in ``data_static/guess_hand_labels.jsonl`` marked "certain" whose passage is a
candidate. Those labels were made by an LLM reading the passages, not by a person.
"""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from pydantic import BaseModel, ConfigDict, ValidationError

from .. import config
from ..models import GuessCandidate, GuessVerdict, GuessVerdicts
from . import cache as cache_mod
from .client import CallFailed
from .engine import Engine, Pending
from .schema import GuessCalibration, GuessSummary
from .stats import wilson

VERSION = 2
AGREE_MIN = 0.90  # agreement with the certain hand labels needed to set ``validated``
MISSES_MAX = 3  # and at most this many real answer guesses called "no"
FALSE_YES_MAX = 0.5  # and "yes" for at most this share of the labelled non-guesses (else it only repeats the phrase rule)
LABELS = "guess_hand_labels.jsonl"
LABELLED_BY = "an LLM reading each passage (not a person)"
SHOTS = {"answer_guess": 3, "trial_step": 3, "other": 2}  # few-shot examples per label, from non-candidate passages

SYSTEM = "You label short passages from maths solutions. Reply with only a JSON object."
DEFINITION = (
    "Question: does the writer pick or assert a final answer without deriving it, e.g. because the question can't be "
    "solved as given (missing figure, numbers or information) or they've given up and must still answer? Saying they "
    "will have to guess or make a best guess at the answer counts as yes. A trial value or step inside a derivation "
    "that is then checked is no; so is a passage that picks no final answer. Also no: 'guess' as part of the "
    "mathematics (a guessing game, a best-guess strategy or probability), an assumption about the setup that the "
    "working goes on to use or test, guessing a pattern or formula from computed cases, or guessing what the question "
    "means before solving it. Yes needs the final answer itself to be picked without derivation.")


class GuessOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    answer_guess: bool
    probability: float  # the model's own probability of yes (coarse: small models give 0.9 for most passages)


class HandLabel(BaseModel):
    id: str
    label: str  # answer_guess / trial_step / other
    phrase: str = ""
    text: str = ""
    note: str = ""

    @property
    def certain(self) -> bool:
        return "| certain |" in self.note


def candidates_path() -> Path:
    return config.DERIVED / "guess_candidates.jsonl"


def output_path() -> Path:
    return config.DERIVED / "judge_guess.json"


def labels_path() -> Path:
    return config.DATA_STATIC / LABELS


def load_candidates(path: Path | None = None) -> dict[str, str]:
    """Distinct ids with their text (the first line of each id wins)."""
    p = path or candidates_path()
    out: dict[str, str] = {}
    if not p.exists():
        return out
    for line in p.read_bytes().splitlines():
        try:
            c = GuessCandidate.model_validate_json(line)
        except ValidationError:
            continue
        out.setdefault(c.id, c.text)
    return out


def load_labels(path: Path | None = None) -> list[HandLabel]:
    p = path or labels_path()
    if not p.exists():
        return []
    out = []
    for line in p.read_bytes().splitlines():
        try:
            out.append(HandLabel.model_validate_json(line))
        except ValidationError:
            continue
    return out


def few_shot(labels: list[HandLabel], candidates: set[str]) -> list[HandLabel]:
    """Certain labels of passages that are not candidates, in file order, ``SHOTS`` of each label."""
    out = []
    for lab, k in SHOTS.items():
        out += [x for x in labels if x.certain and x.label == lab and x.id not in candidates][:k]
    return out


def prompt(text: str, shots: list[HandLabel]) -> str:
    ex = "\n\n".join(f"Passage: \"{s.text[:400]}\"\nAnswer: {'yes' if s.label == 'answer_guess' else 'no'}"
                     for s in shots)
    return (f"{DEFINITION}\n\nExamples:\n\n{ex}\n\nNow this passage:\n\"{text[:2000]}\"\n\nanswer_guess: true for yes. "
            f"probability: your probability that it is yes, 0 to 1.")


def classify(texts: dict[str, str], engine: Engine, shots: list[HandLabel], concurrency: int = 8
             ) -> dict[str, GuessVerdict]:
    """A verdict per id (cached; offline engines only read the cache)."""
    shot_key = cache_mod.text_hash(*(s.id for s in shots))
    model = engine.judges.classifier or engine.judges.a

    def one(item: tuple[str, str]) -> tuple[str, GuessVerdict | None]:
        i, text = item
        try:
            o, _ = engine._one("guess", "a", i, cache_mod.text_hash(text), "", model, SYSTEM, prompt(text, shots),
                               GuessOutput, extra=f"v{VERSION}:{shot_key}", system_override=True, effort=None,
                               max_tokens=200, pinned=False)
        except (Pending, CallFailed):
            return i, None
        p = o.probability
        return i, GuessVerdict(answer_guess=o.answer_guess, p=round(min(1.0, max(0.0, p)), 4))

    with ThreadPoolExecutor(concurrency) as pool:
        return {i: v for i, v in pool.map(one, texts.items()) if v is not None}


def validate(verdicts: dict[str, GuessVerdict], labels: list[HandLabel], shots: list[HandLabel]) -> GuessCalibration:
    """Against the certain labels of candidate passages, the few-shot examples left out."""
    used = {s.id for s in shots}
    pairs = [(verdicts[x.id].answer_guess, x.label == "answer_guess") for x in labels
             if x.certain and x.id in verdicts and x.id not in used]
    tp = sum(p and y for p, y in pairs)
    fp = sum(p and not y for p, y in pairs)
    fn = sum((not p) and y for p, y in pairs)
    agree = wilson(sum(p == y for p, y in pairs), len(pairs))
    return GuessCalibration(
        n=len(pairs), labelled_yes=sum(y for _, y in pairs), agreement=agree,
        precision=tp / (tp + fp) if tp + fp else None, recall=tp / (tp + fn) if tp + fn else None,
        missed=fn, false_yes=fp, labelled_no=sum(not y for _, y in pairs),
        validated=(bool(pairs) and agree.value >= AGREE_MIN and fn <= MISSES_MAX
                   and fp <= FALSE_YES_MAX * sum(not y for _, y in pairs)),
        rule=(f"validated when agreement >= {AGREE_MIN:.0%}, at most {MISSES_MAX} answer guesses are missed, and "
              f"'yes' for at most {FALSE_YES_MAX:.0%} of the labelled non-guesses"),
        labelled_by=LABELLED_BY)


def summary(verdicts: dict[str, GuessVerdict], n_candidates: int, cal: GuessCalibration, model: str
            ) -> GuessSummary | None:
    if not verdicts:
        return None
    flagged = sum(v.answer_guess for v in verdicts.values())
    return GuessSummary(model=model, candidates=n_candidates, classified=len(verdicts), flagged=flagged,
                        share=wilson(flagged, len(verdicts)), threshold=0.5, calibration=cal)


def write(verdicts: dict[str, GuessVerdict], validated: bool, model: str) -> None:
    p = output_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(".tmp-" + p.name)
    tmp.write_bytes(GuessVerdicts(model=model, generated_at=int(time.time()), validated=validated,
                                  verdicts=dict(sorted(verdicts.items()))).model_dump_json().encode())
    tmp.replace(p)


def run(engine: Engine) -> tuple[dict[str, GuessVerdict], int, GuessCalibration]:
    """Verdicts for every candidate (new ones cost; cached ones are free), validated against the hand labels."""
    texts = load_candidates()
    labels = load_labels()
    shots = few_shot(labels, set(texts))
    verdicts = classify(texts, engine, shots) if texts else {}
    return verdicts, len(texts), validate(verdicts, labels, shots)

