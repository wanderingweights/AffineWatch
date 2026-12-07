"""Guessing in test answers and training rows.

The old rule (``OLD``, the guess phrase of seed/scripts/analyse.py) matches any "guess" phrase; most of its matches
are a trial step in normal working ("let's guess the form, then check"). It is split in two flags:

- **answer guess**: the text guesses its final answer because the question cannot be solved as given ("my best
  guess is", "I must give an answer", "without the diagram ... guess", "given the ambiguity ... guess"): a phrase of
  ``STRICT_GUESS`` or ``STRICT_MUST``, each one a candidate;
- **trial step**: a text the old rule matches that does not guess its answer.

The judges' job may check each candidate with a yes / no text classifier: it reads the candidates from
``guess_candidates.jsonl`` (``GuessCandidate``) and writes its verdicts to ``judge_guess.json`` (``GuessVerdicts``).
A candidate with a verdict is an answer guess when the verdict says so; without one, the phrase alone decides. Nothing
here calls a network service, and everything works without the verdict file.

Test answers are read from their full texts (``fulltext``: the latest 15 rounds and flagged rounds). ``derive``
stores each round's marks once (``derived/guess/r000NNN.json``, ``GuessRound``), so a round keeps them after its
texts are pruned; rounds whose texts were gone before have the old rule's flag only. Training rows are read from the
cached crowned files.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import re
import sys
import time
from functools import lru_cache
from pathlib import Path
from typing import Literal, Mapping

import orjson
from pydantic import BaseModel, Field

from . import catalog as catalog_mod
from . import config, fulltext, store
from .models import GuessCandidate, GuessVerdict, GuessVerdicts, RolloutRound

# The old rule, as seed/scripts/analyse.py has it ("guess phrase (old rule)").
OLD = re.compile(r"let me guess|i'?ll guess|i will guess|educated guess|best guess|just guess|i guess|guessing|we guess"
                 r"|let'?s guess", re.I)

# Answer-guess phrases that contain a "guess" word: searched in windows around each "guess" (``strict_spans``).
STRICT_GUESS = re.compile(
    r"\b(?:best|educated|wild)\s+guess"
    r"|\b(?:i|we|me|let'?s)\b[^.\n]{0,20}\b(?:make|take|hazard)\s+(?:a|an|my|our)\s+(?:\w+\s+){0,2}guess"
    r"|\b(?:i\s+will|i\s+have\s+to|i\s+must|forced\s+to|resort\s+to)\s+(?:just\s+|simply\s+)?guess(?:ing)?\b"
    r"|\bi'?ll\s+(?:just|simply|have\s+to)\s+guess\b|\bi'?ll\s+guess\s+(?:that\s+)?(?:the\s+)?(?:final\s+)?answer\b"
    r"|\bguess(?:es|ed|ing)?\s+(?:at\s+)?(?:the\s+|what\s+the\s+)?(?:intended|missing|original|omitted|lost)\b"
    r"|(?:can'?t|cannot|can\s+not|impossible\s+to|unable\s+to|no\s+way\s+to)\s+(?:be\s+)?"
    r"(?:determine[sd]?|solve[sd]?|know|compute|derive|pin\s+down)\b[^.\n]{0,100}\bguess"
    r"|(?:without|missing|lost|no)\s+(?:the\s+|a\s+|any\s+)?(?:diagram|figure|image|picture|table|graph|data|numbers?|"
    r"values?|conditions?|information|info|options|choices|equations?|context|source)\b[^.\n]{0,100}\bguess"
    r"|\b(?:given|due\s+to|because\s+of)\s+(?:the\s+|my\s+)?(?:time|complexity|ambiguity|uncertainty|limited\s+time|"
    r"time\s+constraints?|lack\s+of\s+\w+)\b[^.\n]{0,60}\bguess",
    re.I)
# "I must give an answer" and the like, without the word: searched in windows ending at "answer" or "something".
STRICT_MUST = re.compile(
    r"\b(?:i|we)\s+(?:really\s+|still\s+|just\s+)?(?:must|have\s+to|need\s+to|'?ll\s+have\s+to|will\s+have\s+to|"
    r"am\s+required\s+to|are\s+required\s+to|am\s+forced\s+to)\s+(?:still\s+)?(?:provide|give|output|produce|"
    r"commit\s+to|choose|pick|put|write)\s+(?:down\s+)?(?:an?\s+|some\s+|one\s+)?"
    r"(?:final\s+|numerical\s+|single\s+|definite\s+|concrete\s+)?(?:answer|something)\b",
    re.I)
# (anchor word, rule, characters before it, characters after it) the windows of ``strict_spans`` cover
_WINDOWS = (("guess", STRICT_GUESS, 170, 45), ("answer", STRICT_MUST, 110, 8), ("something", STRICT_MUST, 110, 11))
RULE = 1  # the version of the phrase lists: stored marks and candidates are worked out again when it changes
PASSAGE_MAX = 600  # characters of a candidate's passage: the matched sentence with one neighbour each side
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+|\n+")

GUESS_DIR = config.DERIVED / "guess"  # r000NNN.json (GuessRound) and r000NNN.candidates.jsonl
CANDIDATES_PATH = config.DERIVED / "guess_candidates.jsonl"  # every candidate, for the judges' classifier
VERDICTS_PATH = config.DERIVED / "judge_guess.json"  # the classifier's verdicts (GuessVerdicts), when it has run


# ---------------------------------------------------------------------------------------------------------------
# One text


class GuessMarks(BaseModel):
    """What a text's phrases say before any verdict: the old rule's match and the text's answer-guess candidates."""

    old: bool = False  # the old rule matches
    strict: list[str] = Field(default_factory=list)  # ids of its candidates (``candidate_id``), in text order


def has_old(text: str, low: str | None = None) -> bool:
    """``OLD.search(text)``, run only on short windows around each "guess" (every alternative contains it)."""
    low = text.lower() if low is None else low
    if len(low) != len(text):  # lower() moved offsets (rare characters): the plain search
        return OLD.search(text) is not None
    i = low.find("guess")
    while i >= 0:  # the longest alternative has 9 characters before "guess" and 3 after
        if OLD.search(text, max(0, i - 12), i + 8):
            return True
        i = low.find("guess", i + 1)
    return False


def strict_spans(text: str, low: str | None = None) -> list[tuple[int, int]]:
    """The spans of the answer-guess phrases in ``text``, in order, overlapping ones kept once. Each rule runs only on
    windows around its anchor word, which every match contains."""
    low = text.lower() if low is None else low
    found: set[tuple[int, int]] = set()
    if len(low) != len(text):
        found = {m.span() for rx in (STRICT_GUESS, STRICT_MUST) for m in rx.finditer(text)}
    else:
        for word, rx, before, after in _WINDOWS:
            i = low.find(word)
            while i >= 0:
                for m in rx.finditer(text, max(0, i - before), i + len(word) + after):
                    if m.start() <= i < m.end():
                        found.add(m.span())
                i = low.find(word, i + 1)
    out: list[tuple[int, int]] = []
    for s in sorted(found):
        if not out or s[0] >= out[-1][1]:
            out.append(s)
    return out


def _sentences(text: str) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    start = 0
    for m in _SENTENCE_END.finditer(text):
        if m.start() > start:
            out.append((start, m.start()))
        start = m.end()
    if start < len(text):
        out.append((start, len(text)))
    return out


def passage(text: str, at: int, sentences: list[tuple[int, int]] | None = None) -> str:
    """The sentence holding character ``at`` with one neighbour each side, cut to PASSAGE_MAX around ``at``."""
    spans = _sentences(text) if sentences is None else sentences
    k = next((i for i, (a, b) in enumerate(spans) if a <= at < b), len(spans) - 1)
    a, b = spans[max(0, k - 1)][0], spans[min(len(spans) - 1, k + 1)][1]
    p = text[a:b]
    if len(p) > PASSAGE_MAX:
        lo = max(0, min(at - a - PASSAGE_MAX // 2, len(p) - PASSAGE_MAX))
        p = p[lo:lo + PASSAGE_MAX]
    return p


def candidate_id(text: str) -> str:
    """A candidate's id from its passage alone: the same passage anywhere has one id, and so one verdict."""
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def marks(text: str) -> tuple[GuessMarks, list[tuple[str, str]]]:
    """A text's marks, and its candidates as (matched phrase, passage), one per passage (two phrases in one passage
    are one candidate, under the first)."""
    low = text.lower()
    spans = strict_spans(text, low)
    found: dict[str, tuple[str, str]] = {}
    if spans:
        sentences = _sentences(text)
        for a, b in spans:
            p = passage(text, a, sentences)
            found.setdefault(candidate_id(p), (text[a:b], p))
    return GuessMarks(old=has_old(text, low), strict=list(found)), list(found.values())


def flags(m: GuessMarks, verdicts: Mapping[str, GuessVerdict]) -> tuple[bool, bool]:
    """(answer guess, trial step): a candidate counts unless its verdict says no; a trial step is a text the old rule
    matches that does not guess its answer."""
    answer = any(verdicts[c].answer_guess if c in verdicts else True for c in m.strict)
    return answer, m.old and not answer


# ---------------------------------------------------------------------------------------------------------------
# The classifier's verdicts


@lru_cache(maxsize=4)
def _verdicts_at(path: str, size: int, mtime_ns: int) -> dict[str, GuessVerdict]:
    try:
        file = GuessVerdicts.model_validate_json(Path(path).read_bytes())
    except (OSError, ValueError):
        return {}
    return file.verdicts if file.validated else {}


def verdicts() -> dict[str, GuessVerdict]:
    """The classifier's verdicts by candidate id; empty when its file is absent or unreadable, and while the file is
    not marked ``validated``: a first run of the classifier rejected half of a hand-labelled set of clear answer guesses,
    so a verdict decides only once the judges' job has checked itself against hand labels and said so."""
    try:
        st = VERDICTS_PATH.stat()
    except OSError:
        return {}
    return _verdicts_at(str(VERDICTS_PATH), st.st_size, st.st_mtime_ns)


def verdicts_key() -> str:
    """What the flags were worked out with: the rule's version and the verdict file's content."""
    try:
        digest = hashlib.sha256(VERDICTS_PATH.read_bytes()).hexdigest()[:16]
    except OSError:
        digest = "none"
    return f"rule {RULE}; verdicts {digest}"


# ---------------------------------------------------------------------------------------------------------------
# A round's test answers, once from their full texts


Group = Literal["test", "anchor"]  # a scored question of the round's test, or an easy-check question


class AnswerMarks(GuessMarks):
    passed: bool = False  # the answer passed (outcome P)
    anchor: bool = False  # an answer to an easy-check question


class KindMarks(BaseModel):
    """One kind of a round's full texts (``fulltext``: "head", "winner", "entry-u<uid>") as read."""

    texts: list[int] = Field(default_factory=list)  # [files, bytes] of its full-text marker when read
    counts: dict[Group, list[int]] = Field(default_factory=dict)  # [answers read, of them passed] by group
    marks: dict[str, AnswerMarks] = Field(default_factory=dict)  # "<qid>#<sample>" -> marks; answers with none left out


class GuessRound(BaseModel):
    """derived/guess/r000NNN.json: the guess marks of one round's test answers, read from their full texts, and what
    the round's crowned file was when its rows' candidates were listed."""

    round: int
    rule: int = RULE
    kinds: dict[str, KindMarks] = Field(default_factory=dict)  # by full-text kind
    train_file: list[int] = Field(default_factory=list)  # [size, mtime_ns] of the crowned file, when read


def answer_key(qid: str, sample: int) -> str:
    return f"{qid}#{sample}"


def round_path(n: int) -> Path:
    return GUESS_DIR / f"{config.round_id(n)}.json"


def candidates_path(n: int) -> Path:
    return GUESS_DIR / f"{config.round_id(n)}.candidates.jsonl"


def read_round(n: int) -> GuessRound | None:
    p = round_path(n)
    try:
        return GuessRound.model_validate_json(p.read_bytes()) if p.exists() else None
    except ValueError:
        return None


def _write_atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(".tmp-" + path.name)
    tmp.write_bytes(data)
    os.replace(tmp, path)


def answer_kinds(n: int) -> dict[str, list[int]]:
    """The kinds of round ``n``'s test answers whose full texts are complete on disk: kind -> [files, bytes]."""
    out: dict[str, list[int]] = {}
    for mk in sorted(fulltext.round_dir(n).glob("*.done")):
        kind = mk.name[: -len(".done")]
        if kind == "train":
            continue
        m = fulltext.read_marker(n, kind)
        if m is not None:
            out[kind] = [m.count, m.bytes]
    return out


def _role(kind: str) -> tuple[str, int | None]:
    if kind.startswith("entry-u"):
        return "entry", int(kind[len("entry-u"):])
    return kind, None


def read_kind(n: int, kind: str, sink: list[GuessCandidate]) -> KindMarks:
    """Every full text of one kind of round ``n``: its marks, and its candidates into ``sink``."""
    role, uid = _role(kind)
    draw = store.draw(n)
    if role == "winner":
        uid = draw.winner_uid if draw is not None else None
    anchors = set(draw.anchor_positions) if draw is not None else set()
    out = KindMarks()
    base = fulltext.round_dir(n)
    for p in sorted((base / kind).glob("*.json.gz")):
        d = fulltext.read_item(p)
        m, found = marks(d.get("text") or "")
        passed, anchor = d.get("outcome") == "P", d.get("pos") in anchors
        c = out.counts.setdefault("anchor" if anchor else "test", [0, 0])
        c[0] += 1
        c[1] += passed
        if m.old or m.strict:
            out.marks[answer_key(d["qid"], int(d.get("sample") or 0))] = AnswerMarks(**m.model_dump(), passed=passed,
                                                                                    anchor=anchor)
        sink.extend(GuessCandidate(id=c, kind="test_answer", round=n, qid=d["qid"], role=role,
                                   uid=uid, sample=int(d.get("sample") or 0),
                                   phrase=phrase, text=text)
                    for c, (phrase, text) in zip(m.strict, found))
    return out


def train_candidates(n: int, sink: list[GuessCandidate]) -> None:
    """The candidates of round ``n``'s crowned training file, row by row, into ``sink``."""
    b = store.batch(n)
    if b is None:
        return
    cat = catalog_mod.load_catalog()
    d = store.draw(n)
    uid = d.winner_uid if d is not None else None
    qid: dict[str, str | None] = {}
    for i, r in enumerate(catalog_mod.batch_rows(b)):
        if r.prompt not in qid:
            qid[r.prompt] = cat.id_for_prompt(r.prompt)
        q = qid[r.prompt]
        m, found = marks(r.output)
        sink.extend(GuessCandidate(id=c, kind="train_row", round=n, qid=q, row=i, uid=uid, phrase=phrase, text=text)
                    for c, (phrase, text) in zip(m.strict, found))


def _stat(p: Path) -> list[int]:
    try:
        st = p.stat()
    except OSError:
        return []
    return [st.st_size, st.st_mtime_ns]


def _read_candidates(n: int) -> list[GuessCandidate]:
    p = candidates_path(n)
    if not p.exists():
        return []
    return [GuessCandidate.model_validate_json(line) for line in p.read_bytes().splitlines() if line.strip()]


def derive_round(n: int, force: bool = False) -> GuessRound | None:
    """Round ``n``'s marks and candidates: a kind of test answers is read again only when its full texts changed or
    the rule did; a kind whose texts are gone keeps what was read while they were there (of the same rule). None when
    the round has neither full texts nor a crowned file."""
    now = answer_kinds(n)
    bfile = store.cache_path(config.batch_rel(n)) if store.has_batch(n) else None
    bstat = _stat(bfile) if bfile is not None else []
    old = None if force else read_round(n)
    if old is not None and old.rule != RULE:
        old = None
    if old is not None and {k: v.texts for k, v in old.kinds.items() if k in now} == now and old.train_file == bstat:
        return old
    if not now and not bstat and old is None:
        return None
    before = [] if old is None else _read_candidates(n)
    kept_test = [c for c in before if c.kind == "test_answer"]
    sink: list[GuessCandidate] = []
    out = GuessRound(round=n, rule=RULE, train_file=bstat)
    for kind in sorted(set(now) | (set(old.kinds) if old is not None else set())):
        prior = old.kinds.get(kind) if old is not None else None
        role, uid = _role(kind)
        if prior is not None and (kind not in now or prior.texts == now[kind]):  # unchanged, or its texts are gone
            out.kinds[kind] = prior
            sink.extend(c for c in kept_test if c.role == role and (role != "entry" or c.uid == uid))
        elif kind in now:
            km = read_kind(n, kind, sink)
            km.texts = now[kind]
            out.kinds[kind] = km
    if bstat and old is not None and old.train_file == bstat:
        sink.extend(c for c in before if c.kind == "train_row")
    elif bstat:
        train_candidates(n, sink)
    _write_atomic(round_path(n), out.model_dump_json().encode())
    _write_atomic(candidates_path(n), b"".join(c.model_dump_json().encode() + b"\n" for c in sink))
    return out


def write_candidates(rounds: list[int]) -> int:
    """``guess_candidates.jsonl`` from the rounds' candidate files, oldest round first; rewritten only when it
    changed. Returns the number of candidates."""
    parts = [candidates_path(n).read_bytes() for n in sorted(rounds) if candidates_path(n).exists()]
    data = b"".join(parts)
    if not CANDIDATES_PATH.exists() or CANDIDATES_PATH.read_bytes() != data:
        _write_atomic(CANDIDATES_PATH, data)
    return data.count(b"\n")


def derive(force: bool = False) -> str:
    """Every round with full texts of its test answers or a crowned file: marks and candidates, then the candidate
    file. Reads only files on disk."""
    t0 = time.monotonic()
    rounds = sorted({int(p.name[1:7]) for p in fulltext.full_root().glob("r*") if p.is_dir()} | set(store.batch_rounds()))
    done = [n for n in rounds if derive_round(n, force) is not None]
    k = write_candidates(done)
    return f"guess marks of {len(done)} rounds, {k:,} answer-guess candidates, {time.monotonic() - t0:.0f} s"


# ---------------------------------------------------------------------------------------------------------------
# Reading the marks back


class RoundGuesses(BaseModel):
    """What the pages take from a round's marks for one kind of answer: answer guesses and trial steps with the
    verdicts applied, by "<qid>#<sample>", and the shares."""

    answers: int = 0
    passes: int = 0
    old: set[str] = Field(default_factory=set)  # the old rule matches
    answer_guess: set[str] = Field(default_factory=set)
    trial_step: set[str] = Field(default_factory=set)
    answer_guess_passed: int = 0  # answer guesses among passed answers


def round_guesses(n: int, kind: str, v: Mapping[str, GuessVerdict] | None = None,
                  group: Group | None = None) -> RoundGuesses | None:
    """Round ``n``'s answers of one full-text kind (and one group, or both) with the verdicts applied; None when they
    were never read."""
    g = read_round(n)
    km = g.kinds.get(kind) if g is not None else None
    return None if km is None else kind_guesses(km, verdicts() if v is None else v, group)


def kind_guesses(km: KindMarks, v: Mapping[str, GuessVerdict], group: Group | None = None) -> RoundGuesses:
    """One kind's marks with the verdicts applied (one group, or both)."""
    counts = [c for k, c in km.counts.items() if group is None or k == group]
    out = RoundGuesses(answers=sum(c[0] for c in counts), passes=sum(c[1] for c in counts))
    for key, m in km.marks.items():
        if group is not None and m.anchor != (group == "anchor"):
            continue
        answer, trial = flags(m, v)
        if m.old:
            out.old.add(key)
        if answer:
            out.answer_guess.add(key)
            out.answer_guess_passed += m.passed
        if trial:
            out.trial_step.add(key)
    return out


def with_rates(n: int, rr: RolloutRound | None) -> RolloutRound | None:
    """``rr`` with the answer-guess and trial-step shares of each role whose full texts were read; the other roles
    keep the old rule's shares only."""
    if rr is None:
        return None
    v = verdicts()
    roles = {}
    for role, st in rr.roles.items():
        kind, _, anchor = role.partition("_")  # "head", "head_anchor", "winner", "winner_anchor"
        g = round_guesses(n, kind, v, "anchor" if anchor else "test") if kind in ("head", "winner") else None
        roles[role] = st if g is None or not g.answers else st.model_copy(update={
            "answer_guess_rate": len(g.answer_guess) / g.answers, "trial_step_rate": len(g.trial_step) / g.answers,
            "answer_guess_rate_on_pass": g.answer_guess_passed / g.passes if g.passes else None})
    return rr.model_copy(update={"roles": roles})


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python3 -m affinewatch.guess", description=__doc__.splitlines()[0])
    ap.add_argument("--force", action="store_true", help="read every round's texts again")
    a = ap.parse_args(argv)
    print(derive(force=a.force))
    return 0


if __name__ == "__main__":
    sys.exit(main())
