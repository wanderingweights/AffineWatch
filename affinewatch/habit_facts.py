"""Habit facts: the habit numbers of every answer, measured with no language model, and where they are kept.

``measure`` takes one answer as either source gives it: an archive row while it is streamed (``from_row``: the stream
pass of ``rollouts.process_round``, ``entry_view``'s entry streams, ``habits --backfill``) or a full text the pipeline
keeps (``from_item``: ``dist/data/full/r000NNN/<kind>/``, which has no ``capped`` and no ``finish_reason``: both are
read from the outcome letter, C being a cut-off, which the facts of every round show with finish reason "length").

Per answer: cut off (outcome C); looping (of the 8-word runs in the last fifth of the words, the share that occurred
earlier in that last fifth; 0 when the last fifth has fewer than 8 words); overthinking (the share of the text, in
characters, after the end of the first statement of the final answer); flip-flops (the distinct values the answer
states as its answer, ``\\boxed{}`` or "the answer is", other than its final answer); no final answer (stopped by
itself with no ``\\boxed{}`` and no extracted answer); checking (how many times it says it checks itself, ``CHECK``);
the output tokens; and a hash of its normalised final answer, for consistency. No text is kept.

``derived/habit_facts/r000NNN/<kind>.jsonl.zst``: one ``HabitFact`` per answer of one kind ("head", "winner" or
"entry-u<uid>", as in ``fulltext``), written whole when its stream checked out (``HabitSink``), after a header line
with ``FACTS_VERSION``: a file of another version is measured again.
"""

from __future__ import annotations

import hashlib
import math
import os
import re
import sys
import time
from collections.abc import Iterable, Iterator, Sequence
from pathlib import Path
from typing import Literal

import orjson
import zstandard
from pydantic import BaseModel, Field

from . import config, fulltext, guess

FACTS_DIR = config.DERIVED / "habit_facts"
ANSWERS = frozenset("PFC")  # a pass, a fail or a cut-off is an answer; an infra error (E) or "-" is not
LOOP_RUN = 8  # words in a run
LOOP_TAIL = 0.2  # the last fifth of the words
STATED_MAX = 40  # characters of a value after "the answer is"; a longer one is a sentence, not a value
FACTS_VERSION = 7  # of HabitFact: facts written by an older version are measured again

AnswerRole = Literal["head", "winner", "entry"]

# "the answer is", "the final answer is", "answer:", "the answer should / would / must be" (not "the answer isn't")
ANSWER_IS = re.compile(r"\b(?:the\s+)?(?:final\s+)?answer(?:\s+(?:is(?!n['\u2019]t)|should\s+be|would\s+be|must\s+be)\b"
                       r"\s*:?|\s*:)\s*", re.IGNORECASE)
LATEX_CMD = re.compile(r"\\[A-Za-z]+")
# a conditional before "the answer is" in its clause: "if the answer is 4, ...", "suppose the answer is 9"
CONDITIONAL = re.compile(r"\b(?:if|whether|suppose|supposing|assume|assuming|unless)\b")
CLAUSE_END = re.compile(r"[.!?;:\n]\s*")
SENTENCE_END = re.compile(r"[.,;](?:\s|$)")  # where a value stated after "the answer is" ends
WORD = re.compile(r"[A-Za-z]{3,}")  # a word: what a value stated after "the answer is" never holds
# The answer saying it checks itself (matched in lower case): a first-person intention, an optional "just", "quickly",
# "also", "now", "again" or "first", and a checking verb; or "double-check", "sanity check" or "cross-check" on its
# own. Read on thirty answers of rounds 180 and 183: "let me double check", "let's double check", "let me re-verify",
# "let me just make sure", "let's recheck", "i should double check", "wait, let me recheck" are the common forms.
CHECK_WHO = r"(?:let me|let's|let us|i should|i need to|i'll|i will|i want to|i must)"
CHECK_FILL = r"(?: just| quickly| also| now| again| first)?"
CHECK_VERB = r"(?:double[- ]?check|re-?check|re-?verify|verify|check|confirm|make sure)"
CHECK = re.compile(rf"\b{CHECK_WHO}{CHECK_FILL} {CHECK_VERB}|\bdouble[- ]check|\bsanity[- ]check|\bcross[- ]check")


# ---------------------------------------------------------------------------------------------------------------
# One answer


class AnswerIn(BaseModel):
    """One answer as a source gives it."""

    qid: str
    pos: int
    role: AnswerRole
    uid: int | None = None
    sample: int = 0
    outcome: str
    tokens: int = 0
    capped: bool = False
    finish_reason: str | None = None
    extracted: str | None = None  # the grader's extracted answer, raw (``\\boxed{...}``)
    text: str = ""


class HabitFact(BaseModel):
    """One answer's habit numbers (no text)."""

    qid: str
    pos: int
    role: AnswerRole
    uid: int | None = None
    sample: int = 0
    outcome: str
    tokens: int = 0
    capped: bool = False
    no_final: bool = False
    looping: float = 0.0
    overthinking: float | None = None
    flip_flops: int | None = None
    checking: int = 0
    final: int | None = None  # a hash of the normalised final answer (consistency); None without one
    guess: list[str] = Field(default_factory=list)  # ids of its answer-guess candidates (affinewatch.guess), no text


def _norm(value: str | None) -> str | None:
    # rollouts imports this module for its streaming hooks, so it is imported here to break the cycle
    from affinewatch import rollouts

    if value is None or not value.strip():
        return None
    try:
        out = rollouts.norm_answer(value)
    except Exception:  # noqa: BLE001 - one odd answer string must not lose the round
        return None
    return out if out is not None and any(c.isalnum() for c in out) else None  # "\boxed{...}", "\boxed{?}": no value


def boxed_values(text: str) -> list[tuple[int, int, str]]:
    """Every ``\\boxed{...}`` of the text with balanced braces: (start, end, inner)."""
    out: list[tuple[int, int, str]] = []
    i = text.find("\\boxed")
    while i >= 0:
        j = text.find("{", i)
        if j < 0:
            break
        depth, k = 0, j
        while k < len(text):
            c = text[k]
            if c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
                if depth == 0:
                    break
            k += 1
        if depth != 0:  # unbalanced: the text ends inside it
            break
        out.append((i, k + 1, text[j + 1:k]))
        i = text.find("\\boxed", k + 1)
    return out


_WRAP = re.compile(r"^(?:\$+|\\\(|\\\[|\*\*)\s*|\s*(?:\$+|\\\)|\\\]|\*\*)$")


def looks_like_value(v: str) -> bool:
    """Whether what follows "the answer is" is a value rather than words: with LaTeX commands left out it holds no
    word of three letters or more, and it has a digit or a LaTeX command or is at most three characters long."""
    bare = LATEX_CMD.sub("", v)
    if WORD.search(bare):
        return False
    return any(c.isdigit() for c in bare) or "\\" in v or len(bare.strip()) <= 3


def stated_values(text: str) -> list[tuple[int, int, str]]:
    """Every value the text states as its answer, in order: each ``\\boxed{}``, and each "the answer is X" whose X is
    not a ``\\boxed{}`` (counted once, as the box), is short (``STATED_MAX`` characters), looks like a value
    (``looks_like_value``), is not a question (no "?") and is not a condition (no "if", "whether", "suppose",
    "assume" or "unless" earlier in its clause): X runs to the end of the line, cut at a sentence end, without math
    delimiters, bold marks or a final period. Read on thirty answers of rounds 176 and 181."""
    boxes = boxed_values(text)
    out = list(boxes)
    for m in ANSWER_IS.finditer(text):
        rest = text[m.end():m.end() + 200]
        line = rest.split("\n", 1)[0]
        stop = SENTENCE_END.search(line)
        cut = stop.start() + 1 if stop else len(line)  # the value and its period; what follows is not part of it
        value = line[: stop.start() if stop else len(line)].strip()
        if "\\boxed" in value:  # "the answer is \boxed{...}": the box is the statement
            continue
        if "?" in value:  # a question ("maybe the answer is 4?"), not a statement
            continue
        clause = CLAUSE_END.split(text[max(0, m.start() - 120):m.start()])[-1].lower()
        if CONDITIONAL.search(clause):  # "if the answer is 4, then ..."
            continue
        for _ in range(3):
            value = _WRAP.sub("", value).strip()
        value = value.rstrip(".").strip()
        if 0 < len(value) <= STATED_MAX and looks_like_value(value):
            out.append((m.start(), m.end() + cut, value))
    return sorted(out)


def looping(text: str) -> float:
    """The share of the 8-word runs of the last fifth of the words that occurred earlier in that last fifth."""
    words = text.split()
    tail = words[len(words) - math.ceil(len(words) * LOOP_TAIL):] if words else []
    runs = len(tail) - LOOP_RUN + 1
    if runs <= 0:
        return 0.0
    distinct = len(set(zip(*(tail[i:] for i in range(LOOP_RUN)), strict=False)))  # zip stops at the shortest
    return (runs - distinct) / runs


def final_hash(norm: str) -> int:
    return int.from_bytes(hashlib.blake2b(norm.encode(), digest_size=6).digest(), "big")


def measure(a: AnswerIn) -> HabitFact:
    """The habit numbers of one answer (the module's docstring has the definitions)."""
    text = a.text or ""
    final = _norm(a.extracted)
    over = flips = None
    if final is not None:
        stated = [(s, e, _norm(v)) for s, e, v in stated_values(text)]
        first = next((e for s, e, v in stated if v == final), None)
        over = (len(text) - first) / len(text) if first is not None and text else None
        flips = len({v for _, _, v in stated if v is not None} - {final})
    no_final = (a.finish_reason == "stop" and "\\boxed{" not in text and not (a.extracted or "").strip())
    return HabitFact(qid=a.qid, pos=a.pos, role=a.role, uid=a.uid, sample=a.sample, outcome=a.outcome,
                     tokens=a.tokens, capped=a.capped, no_final=no_final, looping=looping(text), overthinking=over,
                     flip_flops=flips, checking=len(CHECK.findall(text.lower())),
                     final=final_hash(final) if final is not None else None, guess=guess.marks(text)[0].strict)


def from_row(row: dict, uid: int | None = None) -> AnswerIn:
    """An archive row as an answer (the stream source)."""
    role = row.get("role") or "head"
    return AnswerIn(qid=row["task_id"], pos=int(row["task_pos"]), role=role if role in ("head", "winner") else "entry",
                    uid=uid, sample=int(row.get("sample_index") or 0), outcome=row.get("outcome") or "",
                    tokens=int(row.get("output_tokens") or 0), capped=bool(row.get("capped")),
                    finish_reason=row.get("finish_reason"), extracted=row.get("extracted_answer"),
                    text=row.get("completion_text") or "")


def from_item(item: dict) -> AnswerIn:
    """A kept full text as an answer (the local source): cut off and the finish reason from the outcome letter."""
    role = item.get("role") or "head"
    capped = item.get("outcome") == "C"
    return AnswerIn(qid=item["qid"], pos=int(item["pos"]), role=role if role in ("head", "winner") else "entry",
                    uid=item.get("uid"), sample=int(item.get("sample") or 0), outcome=item.get("outcome") or "",
                    tokens=int(item.get("tokens") or 0), capped=capped, finish_reason="length" if capped else "stop",
                    extracted=item.get("extracted"), text=item.get("text") or "")


# ---------------------------------------------------------------------------------------------------------------
# Per-answer files


def round_dir(n: int) -> Path:
    return FACTS_DIR / config.round_id(n)


def facts_path(n: int, kind: str) -> Path:
    return round_dir(n) / f"{kind}.jsonl.zst"


def kind_of(role: str, uid: int | None) -> str:
    return fulltext.entry_kind(uid) if role == "entry" and uid is not None else role


def write_facts(n: int, kind: str, facts: Iterable[HabitFact]) -> Path:
    """Write one kind's facts at once (a temporary file renamed into place)."""
    p = facts_path(n, kind)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f".{p.name}.{os.getpid()}.tmp")
    data = b"".join(orjson.dumps(f.model_dump(exclude_defaults=True)) + b"\n" for f in facts)
    head = orjson.dumps({"version": FACTS_VERSION, "guess_rule": guess.RULE}) + b"\n"
    tmp.write_bytes(zstandard.ZstdCompressor(level=10).compress(head + data))
    os.replace(tmp, p)
    return p


def read_facts(p: Path) -> list[HabitFact]:
    lines = zstandard.ZstdDecompressor().stream_reader(p.open("rb")).read().splitlines()
    if not lines or not _current(orjson.loads(lines[0])):
        return []
    return [HabitFact.model_validate(orjson.loads(x)) for x in lines[1:] if x]


def facts_current(p: Path) -> bool:
    """Whether a facts file exists and was written by this version."""
    if not p.exists():
        return False
    with p.open("rb") as fh:
        first = zstandard.ZstdDecompressor().stream_reader(fh).read(64).split(b"\n", 1)[0]  # the header line
    try:
        return _current(orjson.loads(first))
    except (ValueError, AttributeError):
        return False


def _current(header: dict) -> bool:
    """Whether a facts file's header names this version and affinewatch.guess's phrase rule."""
    return header.get("version") == FACTS_VERSION and header.get("guess_rule") == guess.RULE


class HabitSink:
    """Measures the rows of one stream as they pass; ``finish`` writes them, ``abandon`` (a failed stream) writes
    nothing, so a kind's file always holds a whole, verified stream."""

    def __init__(self, n: int, kind: str, uid: int | None = None) -> None:
        self.n, self.kind, self.uid = n, kind, uid
        self.facts: list[HabitFact] = []
        self.seconds = 0.0

    def add(self, row: dict) -> None:
        t0 = time.perf_counter()
        try:
            self.facts.append(measure(from_row(row, self.uid)))
        except Exception as exc:  # noqa: BLE001 - a habit must never stop a stream
            print(f"habits: r{self.n} {self.kind}: an answer was not measured ({type(exc).__name__}: {exc})",
                  file=sys.stderr)
        self.seconds += time.perf_counter() - t0

    def finish(self) -> Path:
        return write_facts(self.n, self.kind, self.facts)


def kept_kinds(n: int) -> list[str]:
    """The kinds of answers whose full texts are kept whole for round ``n`` (their marker exists)."""
    d = fulltext.round_dir(n)
    if not d.is_dir():
        return []
    out = []
    for p in sorted(d.glob("*.done")):
        kind = p.name[: -len(".done")]
        if kind == "head" or kind == "winner" or kind.startswith("entry-u"):
            out.append(kind)
    return out


def from_texts(n: int, force: bool = False, kinds: Sequence[str] | None = None) -> list[str]:
    """Measure the kept full texts of round ``n`` (the local source), for each kind with no current facts file;
    returns the kinds written."""
    written = []
    for kind in kinds if kinds is not None else kept_kinds(n):
        if not force and facts_current(facts_path(n, kind)):
            continue
        d = fulltext.round_dir(n) / kind
        facts = [measure(from_item(fulltext.read_item(p))) for p in sorted(d.glob("*.json.gz"))]
        write_facts(n, kind, facts)
        written.append(kind)
    return written


def facts_rounds() -> list[int]:
    return sorted(int(p.name[1:]) for p in FACTS_DIR.glob("r*") if p.is_dir() and any(p.glob("*.jsonl.zst")))


def iter_kept_rounds() -> Iterator[int]:
    root = fulltext.full_root()
    for p in sorted(root.glob("r*")) if root.is_dir() else []:
        if p.is_dir() and (p / "head.done").exists():
            yield int(p.name[1:])
