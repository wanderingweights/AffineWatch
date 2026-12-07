"""Test transcripts: stream the public gate rollout archives and derive grader-review facts.

For each closed round with an archive we stream ``head.jsonl.gz`` (and ``winner.jsonl.gz`` when the round
crowned a winner) straight from affine.io, one row at a time, and write:

- ``derived/rollout_facts/r000NNN.jsonl.zst``: one ``RolloutFact`` per archive row.
- ``derived/rollout/r000NNN.json``: ``models.RolloutRound``.
- ``derived/test_rows/r000NNN.json``: ``models.Shard`` with ``questions`` + ``test_rows`` (excerpts).

``derived/consensus_wrong.json`` (list of ``models.ConsensusWrong``) is rebuilt from all facts files.

Archives are never written to disk and never held whole in memory: HTTP response -> gzip decompressor ->
line split -> ``orjson.loads`` per row.
"""

from __future__ import annotations

import argparse
import hashlib
import math
import os
import random
import re
import resource
import statistics
import sys
import time
import unicodedata
import urllib.request
import zlib
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path
from typing import Iterator, Literal

import orjson
import zstandard
from pydantic import AliasChoices, BaseModel, Field

from affinewatch import config, fulltext, guess, habit_facts, store
from affinewatch.models import (
    ConsensusWrong,
    QuestionCard,
    Rate,
    RoleStats,
    RolloutRound,
    Shard,
    SourceGroup,
    TestRow,
    source_group,
)

# ---------------------------------------------------------------------------------------------------------
# Constants (paths, base URL and HTTP identity come from config)
ROLLOUT_INDEX = "public/rollouts/index.json"
FACTS_DIR = config.DERIVED / "rollout_facts"
ROLLOUT_DIR = config.DERIVED / "rollout"
TEST_ROWS_DIR = config.DERIVED / "test_rows"
CONSENSUS_PATH = config.DERIVED / "consensus_wrong.json"

ANSWER_MAX = 120  # characters kept of a normalised / extracted answer in the facts
KEY_MAX = 200
EXCERPT_HEAD = 1_200
EXCERPT_TAIL = 800
QUESTION_TEXT_MAX = 2_000
MAX_CLEAR_ROWS = 40  # per-kind quotas of review rows in a test-row shard (no roll-over between kinds)
MAX_REVIEW_ROWS = 40
MAX_FAIL_RIGHT_ROWS = 25
CLEAR_REL_TOL = 0.01  # numbers closer than 1% relative are never a clear false pass
RANDOM_ROWS = 30
SHARD_TARGET_BYTES = 1_000_000
CONSENSUS_MIN_ROLLOUTS = 6
CONSENSUS_MIN_SHARE = 0.8

MANDATE = (
    "Solve the math problem. Reason step by step in plain text, then end your response with the final "
    "answer in `\\boxed{}`. Emit exactly one `\\boxed{}` block and nothing after it."
)

# Reference regexes (seed/scripts/analyse.py). GUESS is the old guess rule (affinewatch.guess.OLD).
GUESS = guess.OLD
FIG = re.compile(
    r"(without|no|missing|not (been )?(given|provided|shown)|can'?t see|cannot see|don'?t have)[^.\n]{0,40}"
    r"(figure|diagram|image|picture)",
    re.I,
)

Role = Literal["head", "winner"]
ReviewFlag = Literal["clear_false_pass", "pass_needs_review", "fail_looks_right"]
NEEDS_REVIEW: frozenset[str] = frozenset({"clear_false_pass", "pass_needs_review"})


# ---------------------------------------------------------------------------------------------------------
# Derived records owned by this module


class RolloutFact(BaseModel):
    """One archive row reduced to what the grader review needs."""

    qid: str
    role: Role
    sample: int
    pos: int
    anchor: bool
    outcome: str  # P pass, F fail, C token cap, E infra error
    reward: float
    capped: bool
    tokens: int
    chars: int
    finish_reason: str | None = None
    extracted: str | None = None  # inner of the last \boxed{}, raw, truncated
    key: str  # gold answer, raw, truncated
    answer_norm: str | None = None  # normalised extracted answer, truncated
    key_norm: str
    key_match: bool
    review_flag: ReviewFlag | None = None
    guess_old: bool = Field(False, validation_alias=AliasChoices("guess_old", "guess"))  # guess phrase (old rule); stored facts say guess
    figure_remark: bool


class StreamStats(BaseModel):
    key: str
    rows: int
    mb: float
    seconds: float
    peak_rss_mb: float
    sha_ok: bool | None = None


# ---------------------------------------------------------------------------------------------------------
# Answer normalisation
#
# Only formatting is removed; there is no symbolic algebra (sympy on arbitrary strings is slow and is how the
# official grader gets fooled). Plain numeric expressions (digits, + - * / ^ ! parentheses, \frac, \cdot) are
# evaluated exactly with fractions and compared as numbers.

_TEXT_CMDS = r"text|textbf|textit|textrm|textnormal|textsf|mathrm|mathbf|mathit|mathsf|mathtt|mbox|operatorname"
_TEXT_WRAPPERS = re.compile(r"\\(?:" + _TEXT_CMDS + r")\s*\{([^{}]*)\}")
_TEXT_JOIN = re.compile(r"\\(?:text|mbox|textrm|mathrm)\s*\{\s*(?:and|or)\s*\}")
_TRAILING_UNIT = re.compile(
    r"(?:\\[,;! ]|~|\s)*\\(?:text|mathrm|mbox|textrm)\s*\{\s*~?\s*(?:\(?[A-Za-z][A-Za-z .()~/]*)?\}"
    r"(?:\^\{?[23]\}?)?\s*$"
)
_TRAILING_WORD = re.compile(r"(?<=[\d}])\s+[A-Za-z][A-Za-z.]{2,}(?:\^\{?[23]\}?)?\s*$")
_SPACING = re.compile(r"(?<!\\)\\[,;:!> ]|\\q?quad(?![a-zA-Z])|~")
_LEFT_RIGHT = re.compile(r"\\(?:left|right|[bB]igg?[lr]?)(?![a-zA-Z])\.?")
_DEGREE = re.compile(r"\^\{\\circ\}|\^\\circ|°|\\degree(?![a-zA-Z])|\^\{\\text\{o\}\}")
_SINGLE_ARG_CMD = re.compile(r"\\(mathbb|mathcal|sqrt|bar|overline)\s+([a-zA-Z0-9])")
_SQRT_DIGIT = re.compile(r"\\sqrt(\d)")
_FRAC_DIGITS = re.compile(r"\\frac(\d)(\d)")
_FRAC_PI = re.compile(r"\\frac\{(\d+)\}\{(\d+)\}\\pi(?![a-z])")
_FRAC_ATOM = re.compile(r"(?<![\d.])\\frac\{(\d+(?:\.\d+)?|[a-z]|\\[a-z]+)\}\{(\d+(?:\.\d+)?|[a-z]|\\[a-z]+)\}")
_MIXED = re.compile(r"^([+-]?)(\d+)\\frac\{(\d+)\}\{(\d+)\}$")
_BINOM = re.compile(r"\\binom\{(\d{1,4})\}\{(\d{1,4})\}")
_DIGIT_GAP = re.compile(r"(?<=\d)(?:\\[,;: !]|\s)+(?=\d)")
_CDOT_IMPLICIT = re.compile(r"(?<=[)}])\\cdot(?![a-z])|(?<=\d)\\cdot(?=[a-z(\\])")
_FUNC_NAMES = r"sin|cos|tan|cot|sec|csc|sinh|cosh|tanh|arcsin|arccos|arctan|ln|log|exp|dim|det|ker|deg"
_FUNC_BRACE = re.compile(r"\\(" + _FUNC_NAMES + r")(\^\d)?\{([a-z0-9]|\\[a-z]+)\}")
_SCRIPT_BRACE = re.compile(r"([_^])\{([a-zA-Z0-9]|\\[a-zA-Z]+)\}")
_FUNC_PARENS = re.compile(r"\\(" + _FUNC_NAMES + r")\(([a-z0-9\\]+)\)(?!\^)")
_RELATIONS = {
    "\\geqslant": "\\ge", "\\geq": "\\ge", "\\leqslant": "\\le", "\\leq": "\\le", "\\neq": "\\ne",
    "\\times": "\\cdot", "\\overline": "\\bar", "\\dots": "\\ldots", "\\cdots": "\\ldots",
}
_RELATION_RX = re.compile("|".join(re.escape(k) + r"(?![a-zA-Z])" for k in sorted(_RELATIONS, key=len, reverse=True)))
_PLUS_INF = re.compile(r"(^|[,(\[])\+\\infty")
_THOUSANDS = re.compile(r"^[+-]?\d{1,3}(?:,\d{3})+(?:\.\d+)?$")
_IDENT = r"(?:[a-z]{1,6}|\\[a-z]+)(?:_(?:\{[^{}=]{1,12}\}|[a-z0-9]|\\[a-z]+))?'{0,3}(?:\([a-z0-9,]{1,8}\))?"
_LHS = re.compile(r"^(?:" + _IDENT + r"|\(" + _IDENT + r"(?:," + _IDENT + r")+\))(?:=|\\in(?![a-z]))")
_LHS_ONLY = re.compile(r"^(?:" + _IDENT + r")$")
_JOIN_BETWEEN = re.compile(r"(?<=[\d}])(?:and|or)(?=[-\d\\])")
_PAREN_LETTER = re.compile(r"^\(([a-z])\)$")
_NO_SORT = re.compile(r"\\begin|\\\\|&|\||\\l(?:floor|ceil|angle)|\\[a-z]*sum|\\int|\\prod|\\lim")
_RELATION_CHARS = re.compile(r"[=<>:]|\\(?:le|ge|ne|in|to|subset|cup|cap|pm|mp|approx|sim)(?![a-z])")
_ARITH = re.compile(r"^[0-9+\-*/^().!]+$")

MAX_EXPONENT = 10_000
MAX_BITS = 12_000  # about 3,600 digits, below Python's 4,300-digit int-to-str limit
MAX_FACTORIAL = 1_000


def boxed_inner(s: str | None) -> str | None:
    """The content of the last ``\\boxed{...}`` (balanced braces); the string itself when it has none."""
    if s is None:
        return None
    i = s.rfind("\\boxed")
    if i < 0:
        return s
    j = s.find("{", i)
    if j < 0:
        return s
    depth = 0
    for k in range(j, len(s)):
        c = s[k]
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return s[j + 1 : k]
    return s[j + 1 :]


def _split_top(s: str, seps: str) -> list[tuple[str, int]]:
    """Split ``s`` at characters in ``seps`` that sit outside every bracket; returns (piece, start) pairs."""
    out: list[tuple[str, int]] = []
    depth = 0
    start = 0
    for i, c in enumerate(s):
        if c in "([{":
            depth += 1
        elif c in ")]}":
            depth -= 1
        elif depth == 0 and c in seps and i > start:
            out.append((s[start:i], start))
            start = i if c in "+-" else i + 1
    out.append((s[start:], start))
    return out


def split_list(s: str) -> list[str]:
    return [p for p, _ in _split_top(s, ",")]


def _outer_wrapped(s: str) -> bool:
    """True when the first bracket of ``s`` closes at its last character."""
    if len(s) < 2 or s[0] not in "([" or s[-1] not in ")]":
        return False
    depth = 0
    for i, c in enumerate(s):
        if c in "([{":
            depth += 1
        elif c in ")]}":
            depth -= 1
            if depth == 0 and i < len(s) - 1:
                return False
    return depth == 0


# --- exact evaluation of plain numeric expressions


class _Eval:
    def __init__(self, s: str):
        self.s = s
        self.i = 0

    def peek(self) -> str:
        return self.s[self.i] if self.i < len(self.s) else ""

    def eat(self, c: str) -> bool:
        if self.peek() == c:
            self.i += 1
            return True
        return False

    def expr(self) -> Fraction:
        v = self.term()
        while self.peek() in ("+", "-") and self.peek():
            op = self.s[self.i]
            self.i += 1
            w = self.term()
            v = v + w if op == "+" else v - w
        return v

    def term(self) -> Fraction:
        v = self.unary()
        while True:
            c = self.peek()
            if c == "*":
                self.i += 1
                v = v * self.unary()
            elif c == "/":
                self.i += 1
                w = self.unary()
                if w == 0:
                    raise ValueError("division by zero")
                v = v / w
            elif c == "(" or c.isdigit() or c == ".":  # implicit multiplication
                v = v * self.unary()
            else:
                return v

    def unary(self) -> Fraction:
        if self.eat("-"):
            return -self.unary()
        if self.eat("+"):
            return self.unary()
        return self.power()

    def power(self) -> Fraction:
        base = self.postfix()
        if self.eat("^"):
            e = self.unary()
            if e.denominator != 1 or abs(e.numerator) > MAX_EXPONENT:
                raise ValueError("exponent")
            bits = max(abs(base.numerator).bit_length(), base.denominator.bit_length())
            if bits * abs(e.numerator) > MAX_BITS:
                raise ValueError("too large")
            if base == 0 and e < 0:
                raise ValueError("division by zero")
            return base ** int(e)
        return base

    def postfix(self) -> Fraction:
        v = self.primary()
        while self.eat("!"):
            if v.denominator != 1 or not 0 <= v <= MAX_FACTORIAL:
                raise ValueError("factorial")
            v = Fraction(math.factorial(int(v)))
        return v

    def primary(self) -> Fraction:
        if self.eat("("):
            v = self.expr()
            if not self.eat(")"):
                raise ValueError("paren")
            return v
        j = self.i
        while self.i < len(self.s) and (self.s[self.i].isdigit() or self.s[self.i] == "."):
            self.i += 1
        if j == self.i:
            raise ValueError("number expected")
        return Fraction(self.s[j : self.i])


def _frac_to_parens(s: str) -> str | None:
    """``\\frac{A}{B}`` -> ``((A)/(B))`` with balanced braces; None when a brace group is missing."""
    while True:
        i = s.find("\\frac")
        if i < 0:
            return s
        parts = []
        k = i + len("\\frac")
        for _ in range(2):
            if k >= len(s) or s[k] != "{":
                return None
            depth = 0
            for m in range(k, len(s)):
                if s[m] == "{":
                    depth += 1
                elif s[m] == "}":
                    depth -= 1
                    if depth == 0:
                        break
            else:
                return None
            parts.append(s[k + 1 : m])
            k = m + 1
        s = s[:i] + f"(({parts[0]})/({parts[1]}))" + s[k:]


def eval_number(s: str) -> Fraction | None:
    """Exact value of a plain numeric expression, or None when ``s`` is not one."""
    if not any(c.isdigit() for c in s):
        return None
    t = s.replace("\\cdot", "*").replace("\\ast", "*").replace("\\div", "/")
    t = _frac_to_parens(t)
    if t is None:
        return None
    t = t.replace("{", "(").replace("}", ")")
    if not _ARITH.match(t):
        return None
    try:
        p = _Eval(t)
        v = p.expr()
        if p.i != len(t) or max(v.numerator.bit_length(), v.denominator.bit_length()) > MAX_BITS:
            return None
        return v
    except (ValueError, ZeroDivisionError, OverflowError):
        return None


def _num_str(v: Fraction) -> str:
    return str(v.numerator) if v.denominator == 1 else f"{v.numerator}/{v.denominator}"


def _canon_element(e: str) -> str:
    """One list element: a number becomes its exact value; a sum's top-level terms are put in order."""
    if _LHS.match(e) and e.count("=") == 1:  # one assignment of a list of assignments
        i = e.index("=")
        return e[: i + 1] + _canon_element(e[i + 1 :])
    m = _MIXED.match(e)
    if m and int(m.group(4)) and int(m.group(3)) < int(m.group(4)):
        v = int(m.group(2)) + Fraction(int(m.group(3)), int(m.group(4)))
        return _num_str(-v if m.group(1) == "-" else v)
    v = eval_number(e)
    if v is not None:
        return _num_str(v)
    if _outer_wrapped(e) and "," in e:
        inner = split_list(e[1:-1])
        if len(inner) > 1:
            return e[0] + ",".join(_canon_element(x) for x in inner) + e[-1]
    if _RELATION_CHARS.search(e) or _NO_SORT.search(e):
        return e
    terms = []
    for piece, start in _split_top(_unparen_terms(e), "+-"):
        if start > 0 and e[start - 1] in "^_(*/" and piece[:1] in "+-":
            # a sign after an exponent mark or operator is unary: glue it back
            if terms:
                terms[-1] += piece
                continue
        terms.append(piece)
    if len(terms) < 2:
        return e
    signed = sorted(t if t[:1] in "+-" else "+" + t for t in terms)
    out = "".join(signed)
    return out[1:] if out.startswith("+") else out


def _unparen_terms(e: str) -> str:
    """Drop parentheses around a whole top-level term that has a plus sign or none: ``(k-1)+x`` -> ``k-1+x``."""
    out = []
    for piece, start in _split_top(e, "+-"):
        body = piece[1:] if piece[:1] in "+-" else piece
        sign = piece[:1] if piece[:1] in "+-" else ""
        if sign != "-" and body.startswith("(") and _outer_wrapped(body) and "," not in body:
            inner = body[1:-1]
            out.append(sign + inner if sign or not out else "+" + inner)
        else:
            out.append(piece if (piece[:1] in "+-" or not out) else "+" + piece)
    return "".join(out)


def _expand_pm(parts: list[str]) -> list[str]:
    out = []
    for p in parts:
        if p.startswith("\\pm") and "\\pm" not in p[3:] and "\\mp" not in p:
            out += [p[3:], "-" + p[3:]]
        else:
            out.append(p)
    return out


def _binom_value(m: re.Match) -> str:
    v = math.comb(int(m.group(1)), int(m.group(2)))
    return f"({v})" if v.bit_length() <= MAX_BITS else m.group(0)


def _strip_lhs(s: str) -> str:
    m = _LHS.match(s)
    if m and s.count("=") <= 1:
        return s[m.end() :]
    return s


def norm_answer(a: str | None, key: str | None = None) -> str | None:
    """Canonical form of an answer string; equal forms are the same answer up to formatting.

    ``key`` is accepted for call-site symmetry; the canonical form does not depend on it. Removed: ``\\boxed``,
    math delimiters, ``\\left``/``\\right``, ``\\displaystyle``, text wrappers, spacing commands, degree
    marks, trailing units and periods, thousands separators, a leading single-variable assignment (``x=``,
    ``x\\in``, also per element of a list of assignments), and an approximate value after ``\\approx``.
    Plain numeric expressions are replaced by their exact value; top-level sum terms are put in order.
    """
    if a is None:
        return None
    s = boxed_inner(a.strip())
    if s is None:
        return None
    s = unicodedata.normalize("NFKC", s)
    if "\\begin" not in s:
        s = re.sub(r"\\\\(?=[a-zA-Z{}$])", r"\\", s)  # double-escaped commands: \\frac -> \frac
    s = s.replace("\\$", "").replace("\\%", "%").replace("\\*", "*")
    s = s.replace("\\(", "").replace("\\)", "").replace("\\[", "").replace("\\]", "").replace("$", "")
    s = s.replace("\\displaystyle", "").replace("\\textstyle", "")
    s = _LEFT_RIGHT.sub("", s)
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac").replace("\\cfrac", "\\frac")
    s = _TEXT_JOIN.sub(",", s)
    s = s.strip().rstrip(".").strip()
    for _ in range(2):
        t = _TRAILING_UNIT.sub("", s)
        if t != s and any(c.isdigit() for c in t):
            s = t.strip()
    t = _TRAILING_WORD.sub("", s)
    if t != s and any(c.isdigit() for c in t):
        s = t
    for _ in range(3):
        t = _TEXT_WRAPPERS.sub(r"\1", s)
        if t == s:
            break
        s = t
    s = _DIGIT_GAP.sub(lambda m: "" if re.match(r"\d{3}(?![\d!^.])", s[m.end() :]) else "*", s)
    s = _SPACING.sub("", s)
    s = _DEGREE.sub("", s)
    s = _SINGLE_ARG_CMD.sub(r"\\\1{\2}", s)
    s = _RELATION_RX.sub(lambda m: _RELATIONS[m.group(0)], s)
    s = re.sub(r"\s+", "", s)
    s = _SQRT_DIGIT.sub(r"\\sqrt{\1}", s)
    s = _FRAC_DIGITS.sub(r"\\frac{\1}{\2}", s)
    s = _SCRIPT_BRACE.sub(r"\1\2", s)
    s = s.replace("{,}", ",")
    s = s.lower().rstrip(".")
    s = _FUNC_PARENS.sub(r"\\\1\2", s)
    s = _FUNC_BRACE.sub(lambda m: "\\" + m.group(1) + (m.group(2) or "") + m.group(3), s)
    s = _BINOM.sub(_binom_value, s)
    s = _CDOT_IMPLICIT.sub("", s)
    s = s.replace(";", ",")
    s = _JOIN_BETWEEN.sub(",", s)
    s = _PLUS_INF.sub(r"\1\\infty", s)
    if "\\approx" in s:
        before, after = s.split("\\approx", 1)
        s = after if (not before or _LHS_ONLY.match(before)) else before
    if s.startswith("\\{") and s.endswith("\\}") and s.count("\\{") == 1:
        s = s[2:-2]
    top = split_list(s)
    if len(top) == 1 or not any(_LHS.match(p) for p in top[1:]):  # "x=3" and "n=1,2,8" alike
        s = _strip_lhs(s)
    if s.startswith("\\{") and s.endswith("\\}") and s.count("\\{") == 1:
        s = s[2:-2]
    m = _PAREN_LETTER.match(s)
    if m:
        s = m.group(1)
    if _THOUSANDS.match(s):
        s = s.replace(",", "")
    s = _FRAC_PI.sub(r"\\frac{\1\\pi}{\2}", s).replace("\\frac{1\\pi}", "\\frac{\\pi}")
    parts = split_list(s)
    if len(parts) == 1:
        parts = [_strip_lhs(parts[0])]
    parts = [_FRAC_ATOM.sub(r"\1/\2", p) if not _MIXED.match(p) else p for p in _expand_pm(parts)]
    return ",".join(_canon_element(p) for p in parts)


def _is_assignment(e: str) -> bool:
    return e.count("=") == 1 and _LHS.match(e) is not None


def _values(parts: list[str]) -> list[str]:
    return [p[p.index("=") + 1 :] if _is_assignment(p) else p for p in parts]


def answers_match(answer: str | None, key: str) -> bool:
    """Whether ``answer`` equals ``key`` up to formatting (see ``norm_answer`` and ``canon_match``)."""
    a = norm_answer(answer)
    k = norm_answer(key)
    if a is None or k is None:
        return False
    return canon_match(a, k)


def canon_match(a: str, k: str) -> bool:
    """Equality of two canonical forms, plus three list rules.

    Bare lists (and sets) match in any order. A list of assignments matches the same assignments in any
    order, or a list of bare values in the same order. A tuple in parentheses matches the same bare list in
    the same order.
    """
    if a == k:
        return True
    la, lk = split_list(a), split_list(k)
    for x, y in ((la, lk), (lk, la)):
        if len(x) == 1 and x[0].startswith("(") and _outer_wrapped(x[0]):
            inner = split_list(x[0][1:-1])
            if len(inner) > 1 and inner == _values(y):
                return True
    if len(la) != len(lk) or len(la) < 2:
        return False
    asg_a = all(_is_assignment(p) for p in la)
    asg_k = all(_is_assignment(p) for p in lk)
    if asg_a and asg_k:
        return sorted(la) == sorted(lk)
    if asg_a or asg_k:
        return _values(la) == _values(lk)
    return sorted(la) == sorted(lk)


# ---------------------------------------------------------------------------------------------------------
# Clear false passes: a conservative subset of "pass needs review" that is certainly wrong

_PLAIN_NUM = re.compile(r"^-?\d+(?:/\d+)?$")
_WORD = re.compile(r"^[a-z]{2,}$")
_NUM_EQUATION = re.compile(r"^(-?\d+)([+\-*/]|\\cdot)(-?\d+)=(-?\d+)$")
_DECIMAL_KEY = re.compile(
    r"^[-+]?(\d*\.\d+|\d+\.?)(?:(?:\\times|\\cdot|\*|×)10\^\{?([-+]?\d+)\}?)?$"
)
_BOOLEAN: dict[str, str] = {"yes": "yes", "true": "yes", "correct": "yes", "no": "no", "false": "no",
                            "incorrect": "no"}


def _plain_value(c: str) -> Fraction | None:
    """Exact value of a canonical form that is a plain number (or a plain numeric expression)."""
    if _PLAIN_NUM.match(c):
        return Fraction(c)
    return eval_number(c)


def _far(a: Fraction, k: Fraction) -> bool:
    """Relative difference above CLEAR_REL_TOL (relative to the larger magnitude)."""
    big = max(abs(a), abs(k))
    return big > 0 and abs(a - k) > CLEAR_REL_TOL * big


def _rounds_to_key(a: Fraction, raw_key: str) -> bool:
    """Whether ``a`` rounded to the key's own significant digits gives the key (for a decimal key)."""
    t = re.sub(r"[\s$]|\\[,;! ]", "", boxed_inner(raw_key) or "")
    t = re.sub(r"^.*\\approx", "", t)
    m = _DECIMAL_KEY.match(t)
    if not m or ("." not in m.group(1) and m.group(2) is None):  # an integer key is exact
        return False
    mant = m.group(1)
    whole, _, frac = mant.partition(".")
    exp = int(m.group(2) or 0)
    if whole.lstrip("0"):
        e = len(whole.lstrip("0")) - 1 + exp
    elif frac.strip("0"):
        e = -(len(frac) - len(frac.lstrip("0")) + 1) + exp
    else:
        return a == 0
    sig = len((whole + frac).lstrip("0"))
    k = Fraction(mant) * Fraction(10) ** exp
    if t.startswith("-"):
        k = -k
    q = Fraction(10) ** (e - sig + 1)
    return round(a / q) == round(k / q)


def _num_list(c: str) -> tuple[str, list[Fraction]] | None:
    """('tuple'|'list', values) when ``c`` is a tuple in parentheses or a bare list of plain numbers."""
    kind = "list"
    parts = split_list(c)
    if len(parts) == 1 and c.startswith("(") and c.endswith(")") and _outer_wrapped(c):
        parts = split_list(c[1:-1])
        kind = "tuple"
    if len(parts) == 1 and kind == "list":
        return None
    vals = []
    for p in parts:
        v = _plain_value(p)
        if v is None:
            return None
        vals.append(v)
    return kind, vals


_JOIN_WORD = re.compile(r"(?<![a-z])(?:or|and)(?![a-z])", re.I)
_WRAPPER = re.compile(r"\\(?:text|textbf|textit|textrm|mathrm|mathbf|mbox|operatorname)\s*\{|[{}$]|\\[()\[\]]")


def _single_word(raw: str) -> bool:
    """The raw answer is one word of 2+ letters once wrappers and a final period are removed."""
    t = _WRAPPER.sub("", boxed_inner(raw) or "").strip().rstrip(".").strip()
    return re.fullmatch(r"[A-Za-z]{2,}", t) is not None


def clear_false_pass_canon(a: str, k: str, raw_key: str = "", raw_answer: str = "") -> bool:
    """Whether two canonical forms (already known not to match) are certainly different answers.

    Four cases, all conservative: two plain numbers more than 1% apart (and the answer does not round to a
    decimal key at the key's own precision); two plain words that differ (yes/no/true/false compared as
    booleans; short anagrams such as ``ab``/``ba`` are not counted); two numeric equations ``a op b = c``
    with different numbers; two lists of plain numbers of different length or with an element more than 1%
    off (in order for tuples, in any order for bare lists).
    """
    if canon_match(a, k):
        return False
    va, vk = _plain_value(a), _plain_value(k)
    if va is not None and vk is not None:
        return _far(va, vk) and not _rounds_to_key(va, raw_key)
    if _WORD.match(a) and _WORD.match(k) and _single_word(raw_answer or a) and _single_word(raw_key or k):
        ba, bk = _BOOLEAN.get(a), _BOOLEAN.get(k)
        if ba or bk:
            return bool(ba and bk and ba != bk)
        if sorted(a) == sorted(k) and len(a) <= 3:
            return False
        return a != k
    ea, ek = _NUM_EQUATION.match(a), _NUM_EQUATION.match(k)
    if ea and ek:
        if ea.group(2) == ek.group(2) and ea.group(2) in ("+", "*", "\\cdot") and ea.group(4) == ek.group(4):
            if sorted((ea.group(1), ea.group(3))) == sorted((ek.group(1), ek.group(3))):
                return False
        return a != k
    la, lk = _num_list(a), _num_list(k)
    if la and lk and (len(la[1]) > 1 or len(lk[1]) > 1):
        if len(la[1]) != len(lk[1]):
            # a key or answer that joins alternatives with "or"/"and" may list one solution twice
            return not (_JOIN_WORD.search(raw_key) or _JOIN_WORD.search(raw_answer))
        xa, xk = la[1], lk[1]
        if la[0] == "list" or lk[0] == "list":
            if not (la[0] == "tuple" or lk[0] == "tuple"):
                xa, xk = sorted(xa), sorted(xk)
        return any(_far(x, y) for x, y in zip(xa, xk))
    return False


def is_clear_false_pass(answer: str | None, key: str) -> bool:
    """``clear_false_pass_canon`` on raw strings (for tests and callers outside the stream)."""
    a, k = norm_answer(answer), norm_answer(key)
    if a is None or k is None:
        return False
    return clear_false_pass_canon(a, k, key, answer)


# ---------------------------------------------------------------------------------------------------------
# Inputs


def _peak_rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def _request(url: str) -> urllib.request.Request:
    return urllib.request.Request(url, headers=dict(config.HTTP_HEADERS))


def _get_json(rel: str) -> object:
    with urllib.request.urlopen(_request(config.BASE_URL + rel), timeout=config.HTTP_TIMEOUT_S) as r:
        return orjson.loads(r.read())


def _first_existing(*paths: Path) -> Path | None:
    for p in paths:
        if p.exists():
            return p
    return None


def _load_json(path: Path | None) -> object | None:
    if path is None:
        return None
    return orjson.loads(path.read_bytes())


def rollout_index() -> dict:
    """``public/rollouts/index.json``: fresh from the site, else the cached copy."""
    try:
        return _get_json(ROLLOUT_INDEX)  # type: ignore[return-value]
    except OSError as e:
        p = _first_existing(store.cache_path(ROLLOUT_INDEX))
        if p is None:
            raise
        print(f"index.json fetch failed ({e}); using {p}", file=sys.stderr)
        return _load_json(p)  # type: ignore[return-value]


def _round_no(round_id: str) -> int:
    return int(round_id.lstrip("r"))


def gate_entries(index: dict) -> dict[int, dict]:
    return {_round_no(e["round_id"]): e for e in index.get("gate", [])}


def round_file(n: int) -> dict | None:
    """The cached round.json of round ``n`` (None when it is not cached)."""
    try:
        return store.round(n)
    except FileNotFoundError:
        return None


def batch_file(n: int) -> dict | None:
    """The cached crowned training file of round ``n`` (None when the round has none)."""
    return store.batch(n)


def batch_prompts(b: dict) -> list[str]:
    out: list[str] = []
    stages = b.get("stages")
    if stages is None:
        stages = [{"groups": b.get("groups", [])}]
    for st in stages:
        out.extend(g["prompt"] for g in st.get("groups", []) or [])
        out.extend(x["prompt"] for x in st.get("sft", []) or [])
    return out


def problem_text(prompt: str) -> str:
    pre = MANDATE + "\n\n"
    return prompt[len(pre) :] if prompt.startswith(pre) else prompt


def trained_texts(n: int | None) -> set[str]:
    """Problem texts trained on by the crown of round ``n`` (empty when no batch is known)."""
    if n is None:
        return set()
    b = batch_file(n)
    return {problem_text(p) for p in batch_prompts(b)} if b else set()


def withdrawn() -> dict[str, str]:
    """Withdrawn question id -> reason, from the current cached list (it grows on refresh)."""
    return {qid: row.reason for qid, row in store.withdrawn().items()}


def stream_rows(key: str, expect_sha256: str | None = None, stats: dict | None = None) -> Iterator[dict]:
    """Yield the rows of a public ``.jsonl.gz`` one at a time without storing the archive.

    ``stats`` (if given) receives ``bytes``, ``rows`` and ``sha_ok`` once the stream is exhausted.
    """
    sha = hashlib.sha256()
    nbytes = 0
    rows = 0
    dec = zlib.decompressobj(31)
    buf = b""
    with urllib.request.urlopen(_request(config.BASE_URL + key), timeout=config.HTTP_TIMEOUT_S) as resp:
        while True:
            chunk = resp.read(config.CHUNK)
            if not chunk:
                break
            nbytes += len(chunk)
            sha.update(chunk)
            data = dec.decompress(chunk)
            while dec.unused_data:  # concatenated gzip members
                rest = dec.unused_data
                dec = zlib.decompressobj(31)
                data += dec.decompress(rest)
            buf += data
            if b"\n" not in data:
                continue
            lines = buf.split(b"\n")
            buf = lines.pop()
            for line in lines:
                if line.strip():
                    rows += 1
                    yield orjson.loads(line)
        buf += dec.flush()
    if buf.strip():
        for line in buf.split(b"\n"):
            if line.strip():
                rows += 1
                yield orjson.loads(line)
    if stats is not None:
        stats["bytes"] = nbytes
        stats["rows"] = rows
        stats["sha_ok"] = (sha.hexdigest() == expect_sha256) if expect_sha256 else None


# ---------------------------------------------------------------------------------------------------------
# Per-row reduction


def user_message(row: dict) -> str:
    users = [m.get("content", "") for m in row.get("prompt") or [] if m.get("role") == "user"]
    return users[-1] if users else ""


_FIG_NOUNS = ("figure", "diagram", "image", "picture")


def has_guess(text: str, low: str | None = None) -> bool:
    """The old guess rule (``guess.has_old``)."""
    return guess.has_old(text, low)


def has_figure_remark(text: str, low: str | None = None) -> bool:
    """``FIG.search(text)``, run only on short windows that end at a figure/diagram/image/picture word."""
    low = text.lower() if low is None else low
    if len(low) != len(text):
        return FIG.search(text) is not None
    for noun in _FIG_NOUNS:
        i = low.find(noun)
        while i >= 0:
            if FIG.search(text, max(0, i - 120), i + len(noun)):
                return True
            i = low.find(noun, i + 1)
    return False


def _safe_norm(a: str | None) -> str | None:
    """``norm_answer`` that never stops a stream: on an unexpected error, fall back to the bare text."""
    try:
        return norm_answer(a)
    except Exception as e:  # noqa: BLE001 - one odd answer string must not lose the round
        print(f"  warning: normaliser failed on {a!r:.80}: {e}", file=sys.stderr)
        inner = boxed_inner(a)
        return re.sub(r"\s+", "", inner).lower() if inner is not None else None


def _safe_clear(ans: str, key_n: str, key: str, raw_answer: str) -> bool:
    try:
        return clear_false_pass_canon(ans, key_n, key, raw_answer)
    except Exception as e:  # noqa: BLE001 - one odd answer string must not lose the round
        print(f"  warning: clear-false-pass check failed on {ans!r:.80}: {e}", file=sys.stderr)
        return False


def make_fact(row: dict, anchor: bool) -> RolloutFact:
    text = row.get("completion_text") or ""
    low = text.lower()
    key = str(row.get("gold_answer") if row.get("gold_answer") is not None else "")
    extracted = boxed_inner(row.get("extracted_answer"))
    ans = _safe_norm(row.get("extracted_answer"))
    key_n = _safe_norm(key) or ""
    match = ans is not None and canon_match(ans, key_n)
    reward = float(row.get("reward") or 0.0)
    capped = bool(row.get("capped"))
    flag: ReviewFlag | None = None
    if reward >= 1.0 and not match:
        flag = "pass_needs_review"
        if ans is not None and key_n and _safe_clear(ans, key_n, key, row.get("extracted_answer") or ""):
            flag = "clear_false_pass"
    elif reward <= 0.0 and not capped and match:
        flag = "fail_looks_right"
    return RolloutFact(
        qid=row["task_id"],
        role=row["role"],
        sample=int(row.get("sample_index") or 0),
        pos=int(row["task_pos"]),
        anchor=anchor,
        outcome=row.get("outcome") or "",
        reward=reward,
        capped=capped,
        tokens=int(row.get("output_tokens") or 0),
        chars=len(text),
        finish_reason=row.get("finish_reason"),
        extracted=extracted[:ANSWER_MAX] if extracted is not None else None,
        key=key[:KEY_MAX],
        answer_norm=ans[:ANSWER_MAX] if ans is not None else None,
        key_norm=key_n[:KEY_MAX],
        key_match=match,
        review_flag=flag,
        guess_old=has_guess(text, low),
        figure_remark=has_figure_remark(text, low),
    )


def excerpt(text: str, head: int = EXCERPT_HEAD, tail: int = EXCERPT_TAIL) -> tuple[str, str]:
    if len(text) < head + tail:
        return text, ""
    return text[:head], text[-tail:]


class _Kept(BaseModel):
    fact: RolloutFact
    head: str
    tail: str
    flags: list[str] = Field(default_factory=list)
    extracted_raw: str | None = None


class _QInfo(BaseModel):
    text: str
    key: str
    head: dict[int, str] = Field(default_factory=dict)  # sample -> outcome
    winner: str = ""


# ---------------------------------------------------------------------------------------------------------
# Round aggregation


def _wilson(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n == 0:
        return 0.0, 1.0
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, c - h), min(1.0, c + h)


def _quantile(xs: list[int], q: float) -> int:
    if not xs:
        return 0
    s = sorted(xs)
    return int(s[min(len(s) - 1, int(round(q * (len(s) - 1))))])


def role_stats(facts: list[RolloutFact]) -> RoleStats:
    passes = [f for f in facts if f.outcome == "P"]
    n = len(facts)
    return RoleStats(
        rows=n,
        passes=len(passes),
        pass_needs_review=sum(f.review_flag in NEEDS_REVIEW for f in facts),
        clear_false_pass=sum(f.review_flag == "clear_false_pass" for f in facts),
        fail_looks_right=sum(f.review_flag == "fail_looks_right" for f in facts),
        cap_hits=sum(f.capped or f.outcome == "C" for f in facts),
        old_guess_rate=sum(f.guess_old for f in facts) / n if n else 0.0,
        old_guess_rate_on_pass=sum(f.guess_old for f in passes) / len(passes) if passes else 0.0,
        figure_remark_rate=sum(f.figure_remark for f in facts) / n if n else 0.0,
        tokens_p50=_quantile([f.tokens for f in facts], 0.5),
        tokens_p90=_quantile([f.tokens for f in facts], 0.9),
    )


def _rate_by_group(facts: list[RolloutFact], hit) -> dict[SourceGroup, Rate]:
    grp: dict[SourceGroup, list[int]] = defaultdict(lambda: [0, 0])
    for f in facts:
        g = grp[source_group(f.qid)]
        g[1] += 1
        g[0] += bool(hit(f))
    out: dict[SourceGroup, Rate] = {}
    for g, (k, m) in sorted(grp.items()):
        lo, hi = _wilson(k, m)
        out[g] = Rate(value=k / m if m else 0.0, lo=lo, hi=hi, n=m)
    return out


def rollout_round(n: int, facts: list[RolloutFact]) -> RolloutRound:
    roles: dict[str, RoleStats] = {}
    for role in ("head", "winner"):
        gate = [f for f in facts if f.role == role and not f.anchor]
        anch = [f for f in facts if f.role == role and f.anchor]
        if gate:
            roles[role] = role_stats(gate)
        if anch:
            roles[f"{role}_anchor"] = role_stats(anch)
    pooled = [f for f in facts if not f.anchor]
    passes = [f for f in pooled if f.outcome == "P"]
    npr = sum(f.review_flag in NEEDS_REVIEW for f in passes)
    ncl = sum(f.review_flag == "clear_false_pass" for f in passes)
    by_group = _rate_by_group(passes, lambda f: f.review_flag in NEEDS_REVIEW)
    clear_by_group = _rate_by_group(passes, lambda f: f.review_flag == "clear_false_pass")
    head0 = {f.pos: f.tokens for f in pooled if f.role == "head" and f.sample == 0}
    ratios = [f.tokens / head0[f.pos] for f in pooled if f.role == "winner" and head0.get(f.pos)]
    return RolloutRound(
        round=n,
        roles=roles,
        false_pass_rate=npr / len(passes) if passes else 0.0,
        false_pass_by_group=by_group,
        clear_false_pass_rate=ncl / len(passes) if passes else 0.0,
        clear_false_pass_by_group=clear_by_group,
        winner_vs_head_tokens=statistics.median(ratios) if ratios else None,
    )


def _shard_size(shard: Shard) -> int:
    return len(shard.model_dump_json())


_FLAG_ORDER = {"clear_false_pass": 0, "pass_needs_review": 1, "fail_looks_right": 2}
_QUOTA = {"clear_false_pass": MAX_CLEAR_ROWS, "pass_needs_review": MAX_REVIEW_ROWS,
          "fail_looks_right": MAX_FAIL_RIGHT_ROWS}


def pick_review_rows(review: list["_Kept"]) -> list["_Kept"]:
    """Up to the quota of each review kind; within a kind, one row per question first, then repeats."""
    out = []
    for flag, quota in _QUOTA.items():
        rows = sorted((k for k in review if k.fact.review_flag == flag),
                      key=lambda k: (k.fact.pos, k.fact.role, k.fact.sample))
        seen: set[str] = set()
        first, rest = [], []
        for k in rows:
            (rest if k.fact.qid in seen else first).append(k)
            seen.add(k.fact.qid)
        out += (first + rest)[:quota]
    return out


def build_shard(n: int, kept: dict[tuple[str, int, int], _Kept], qinfo: dict[str, _QInfo], uid: int | None) -> Shard:
    rows = sorted(
        kept.values(),
        key=lambda k: (
            _FLAG_ORDER.get(k.fact.review_flag, 3),
            k.fact.pos,
            k.fact.role != "head",
            k.fact.sample,
        ),
    )
    cards: dict[str, QuestionCard] = {}
    for k in rows:
        q = qinfo.get(k.fact.qid)
        if q is None or k.fact.qid in cards:
            continue
        cards[k.fact.qid] = QuestionCard(
            id=k.fact.qid,
            group=source_group(k.fact.qid),
            text=q.text[:QUESTION_TEXT_MAX],
            key=q.key,
            state="unknown",
            in_test=True,
            head_outcomes="".join(q.head[s] for s in sorted(q.head)),
            winner_outcome=q.winner,
        )

    def test_rows(scale: float) -> list[TestRow]:
        out = []
        for k in rows:
            h, t = k.head, k.tail
            if scale < 1.0 and k.fact.review_flag is None:  # shrink non-review excerpts first
                h, t = excerpt(h + t, int(EXCERPT_HEAD * scale), int(EXCERPT_TAIL * scale))
            out.append(
                TestRow(
                    role=k.fact.role,
                    qid=k.fact.qid,
                    sample=k.fact.sample,
                    outcome=k.fact.outcome,
                    tokens=k.fact.tokens,
                    extracted=k.extracted_raw,
                    review_flag=k.fact.review_flag,
                    flags=k.flags,
                    head=h,
                    tail=t,
                )
            )
        return out

    shard = Shard(round=n, uid=uid, questions=cards, test_rows=test_rows(1.0))
    scale = 1.0
    while _shard_size(shard) > SHARD_TARGET_BYTES and scale > 0.15:
        scale *= 0.7
        shard = Shard(round=n, uid=uid, questions=cards, test_rows=test_rows(scale))
    return shard


def _paths(n: int) -> tuple[Path, Path, Path]:
    return (
        FACTS_DIR / f"r{n:06d}.jsonl.zst",
        ROLLOUT_DIR / f"r{n:06d}.json",
        TEST_ROWS_DIR / f"r{n:06d}.json",
    )


def _write_atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


class StreamMismatch(RuntimeError):
    """An archive file whose row count or sha256 differs from index.json (cut short, or changed): its round is not
    read."""


def process_round(n: int, force: bool = False, index: dict | None = None, full: bool = True) -> RolloutRound | None:
    """Stream round ``n``'s head (and winner) archive and write its facts, summary and test-row shard.

    With ``full`` the same pass also writes every answer's whole text under ``dist/data/full/`` (fulltext).

    Skips (returns None) when all three outputs exist and ``force`` is false, or when the round has no
    archive. Raises ``StreamMismatch`` when a file's row count or sha256 differs from index.json: no facts file is
    written, so the round stays unread.
    """
    facts_p, roll_p, rows_p = _paths(n)
    if not force and facts_p.exists() and roll_p.exists() and rows_p.exists():
        print(f"r{n}: already derived, skipping")
        return None
    entry = gate_entries(index or rollout_index()).get(n)
    files = {f["role"]: f for f in (entry or {}).get("files", []) if f.get("role") in ("head", "winner")}
    if "head" not in files:
        print(f"r{n}: no head archive in index.json, skipping")
        return None

    rf = round_file(n) or {}
    draw = rf.get("draw") or {}
    anchor_ids = set(draw.get("anchor_ids") or [])
    uid = rf.get("winner_uid")
    pending = (rf.get("confirmation") or {}).get("pending_round_id")
    trained = trained_texts(n) if "winner" in files else set()
    retest = trained_texts(_round_no(pending)) if pending else set()

    facts: list[RolloutFact] = []
    kept: dict[tuple[str, int, int], _Kept] = {}
    review: list[_Kept] = []
    reservoir: list[_Kept] = []
    seen_gate = 0
    rng = random.Random(n)
    qinfo: dict[str, _QInfo] = {}

    facts_p.parent.mkdir(parents=True, exist_ok=True)
    tmp_facts = facts_p.with_suffix(".zst.tmp")
    cctx = zstandard.ZstdCompressor(level=10)
    with tmp_facts.open("wb") as raw, cctx.stream_writer(raw) as zw:
        for role in ("head", "winner"):
            if role not in files:
                continue
            fi = files[role]
            st: dict = {}
            t0 = time.monotonic()
            sink = fulltext.AnswerSink(n, role, force=force) if full else None
            # every answer's habit numbers, written when the file checks out
            habit_sink = habit_facts.HabitSink(n, role)
            for row in stream_rows(fi["key"], fi.get("sha256"), st):
                if sink is not None:
                    sink.add(row)
                habit_sink.add(row)
                anchor = bool(row.get("anchor")) or row.get("task_id") in anchor_ids
                f = make_fact(row, anchor)
                facts.append(f)
                zw.write(f.model_dump_json().encode() + b"\n")
                text = row.get("completion_text") or ""
                umsg = user_message(row)
                q = qinfo.get(f.qid)
                if q is None:
                    q = qinfo[f.qid] = _QInfo(text=umsg[:QUESTION_TEXT_MAX], key=str(row.get("gold_answer") or ""))
                if role == "head":
                    q.head[f.sample] = f.outcome
                else:
                    q.winner = f.outcome
                flags = []
                if f.guess_old:
                    flags.append("guess_old")
                if f.figure_remark:
                    flags.append("figure_remark")
                if umsg in trained:
                    flags.append("trained")
                if umsg in retest:
                    flags.append("retest_trained")
                if f.anchor:
                    flags.append("anchor")
                ident = (f.role, f.sample, f.pos)

                def keep() -> _Kept:
                    h, t = excerpt(text)
                    return _Kept(fact=f, head=h, tail=t, flags=flags, extracted_raw=f.extracted)

                if "trained" in flags or "retest_trained" in flags:
                    kept[ident] = keep()
                if f.review_flag:
                    review.append(keep())
                if not f.anchor:  # reservoir sample over gate rows, seeded by round number
                    seen_gate += 1
                    if len(reservoir) < RANDOM_ROWS:
                        reservoir.append(keep())
                    else:
                        j = rng.randrange(seen_gate)
                        if j < RANDOM_ROWS:
                            reservoir[j] = keep()
            dt = time.monotonic() - t0
            ss = StreamStats(
                key=fi["key"],
                rows=st.get("rows", 0),
                mb=st.get("bytes", 0) / 1e6,
                seconds=dt,
                peak_rss_mb=_peak_rss_mb(),
                sha_ok=st.get("sha_ok"),
            )
            print(
                f"r{n} {role}: {ss.mb:.1f} MB streamed, {ss.rows} rows, {ss.seconds:.1f} s, "
                f"peak RSS {ss.peak_rss_mb:.0f} MB, sha {'ok' if ss.sha_ok else ss.sha_ok}",
                flush=True,
            )
            problems: list[str] = []
            if fi.get("rows") and ss.rows != fi["rows"]:
                problems.append(f"{ss.rows} rows, index.json lists {fi['rows']}")
            if ss.sha_ok is False:
                problems.append("sha256 differs from index.json")
            if problems:  # a short or changed file: no facts, so the round stays unread and the next run retries it
                tmp_facts.unlink(missing_ok=True)
                raise StreamMismatch(f"{fi['key']}: {'; '.join(problems)}")
            if sink is not None:
                sink.finish()
            habit_sink.finish()
            print(f"r{n} {role}: habits measured in {habit_sink.seconds:.1f} s", flush=True)
    os.replace(tmp_facts, facts_p)

    for k in pick_review_rows(review):
        kept.setdefault((k.fact.role, k.fact.sample, k.fact.pos), k)
    for k in reservoir:
        kept.setdefault((k.fact.role, k.fact.sample, k.fact.pos), k)

    rr = rollout_round(n, facts)
    _write_atomic(roll_p, rr.model_dump_json(indent=1).encode())
    shard = build_shard(n, kept, qinfo, uid)
    _write_atomic(rows_p, shard.model_dump_json().encode())
    return rr


def archive_rounds(index: dict) -> list[int]:
    """Closed rounds that have a head archive, ascending."""
    out = []
    for n, e in gate_entries(index).items():
        if e.get("closed_at") and any(f.get("role") == "head" for f in e.get("files", [])):
            out.append(n)
    return sorted(out)


def process_latest(k: int = 15, force: bool = False) -> list[int]:
    index = rollout_index()
    rounds = archive_rounds(index)[-k:]
    t0 = time.monotonic()
    for n in rounds:
        process_round(n, force=force, index=index)
    rebuild_consensus()
    print(f"done {len(rounds)} rounds in {time.monotonic() - t0:.0f} s, peak RSS {_peak_rss_mb():.0f} MB")
    return rounds


def kept_window() -> list[int]:
    """The latest ``fulltext.KEEP_LATEST`` closed rounds (a cached round file with a draw), ascending: the rounds
    ``process_new`` reads when they are unread, the window whose answer texts are kept."""
    out: list[int] = []
    for n in reversed(store.all_rounds()):
        if store.draw(n) is not None:
            out.append(n)
            if len(out) == fulltext.KEEP_LATEST:
                break
    return sorted(out)


class NewRounds(BaseModel):
    """What ``process_new`` found: the rounds it read (oldest first), closed rounds whose archive is not published
    yet (tried again on the next call), published rounds left for the next call (over ``max_rounds``), and rounds
    whose reading failed (round -> the error; they stay unread and are tried again on the next call)."""

    read: list[int] = Field(default_factory=list)
    not_published: list[int] = Field(default_factory=list)
    later: list[int] = Field(default_factory=list)
    failed: dict[int, str] = Field(default_factory=dict)


def process_new(max_rounds: int = 2, index: dict | None = None) -> NewRounds:
    """Read the transcripts of the closed rounds not read yet (``facts_rounds``) among the latest
    ``fulltext.KEEP_LATEST`` closed rounds, the window whose answer texts are kept: a round that has just closed, or
    one left unread below a newer one. Oldest first, at most ``max_rounds`` per call, each with ``process_round``
    (which also writes the answers' full texts); then the consensus-wrong list is rebuilt when anything was read.

    A closed round is one with a cached round file and a draw. It is published when index.json lists its head file,
    and its winner file when the round file has a winner; until then it is skipped and tried again on the next call.
    Nothing is read while no round has been read at all: reading the window is ``process_latest``'s. A round whose
    reading fails stays unread (its facts file is written only after every stream of the round is complete and
    checks out) and goes in ``failed``; the next round still goes on, and a failed attempt counts toward
    ``max_rounds``, so one broken archive costs at most one of the call's reads."""
    out = NewRounds()
    done = facts_rounds()
    if max_rounds <= 0 or not done:
        return out
    closed = sorted(set(kept_window()) - set(done))
    if not closed:
        return out
    index = rollout_index() if index is None else index
    listed = gate_entries(index)

    def published(n: int) -> bool:
        e = listed.get(n) or {}
        roles = {f.get("role") for f in e.get("files", [])}
        crowned = bool(store.round(n).get("winner_outcomes"))
        return bool(e.get("closed_at")) and "head" in roles and ("winner" in roles or not crowned)

    for n in closed:
        if not published(n):
            out.not_published.append(n)
        elif len(out.read) + len(out.failed) < max_rounds:
            try:
                process_round(n, index=index)
            except Exception as exc:  # noqa: BLE001 - the round stays unread and is tried again; the next goes on
                out.failed[n] = f"{type(exc).__name__}: {exc}"
                print(f"r{n}: reading the transcripts failed ({out.failed[n]}); tried again next run", file=sys.stderr)
                continue
            out.read.append(n)
        else:
            out.later.append(n)
    if out.read:
        rebuild_consensus()
    return out


# ---------------------------------------------------------------------------------------------------------
# Facts readers and consensus-wrong


def read_facts(n: int) -> Iterator[RolloutFact]:
    p = _paths(n)[0]
    dctx = zstandard.ZstdDecompressor()
    with p.open("rb") as raw, dctx.stream_reader(raw) as zr:
        buf = b""
        while True:
            chunk = zr.read(config.CHUNK)
            if not chunk:
                break
            buf += chunk
            lines = buf.split(b"\n")
            buf = lines.pop()
            for line in lines:
                if line:
                    yield RolloutFact.model_validate_json(line)
        if buf.strip():
            yield RolloutFact.model_validate_json(buf)


def facts_rounds() -> list[int]:
    return sorted(int(p.name[1:7]) for p in FACTS_DIR.glob("r*.jsonl.zst"))


_DEGREE_MARK = re.compile(r"\\circ|°|\\degree|degrees?\b", re.I)


def _pi_multiple(c: str) -> Fraction | None:
    """The coefficient k of a canonical form that is k times pi (``\\frac{3\\pi}{4}``, ``\\pi/2``)."""
    if "\\pi" not in c:
        return None
    return eval_number(re.sub(r"\\pi(?![a-z])", "(1)", c))


def consensus_class(ans: str, ans_raw: str, key: str, key_raw: str) -> str:
    """'boolean_vs_other', 'degrees_vs_radians', 'numeric' (two numbers more than 1% apart) or 'other'."""
    ba, bk = ans in _BOOLEAN, key in _BOOLEAN
    if ba != bk:
        return "boolean_vs_other"
    for c1, r1, c2 in ((ans, ans_raw, key), (key, key_raw, ans)):
        d = _plain_value(c1)
        k = _pi_multiple(c2)
        if d is not None and k is not None and _DEGREE_MARK.search(r1) and k * 180 == d:
            return "degrees_vs_radians"
    va, vk = _plain_value(ans), _plain_value(key)
    if va is not None and vk is not None and _far(va, vk):
        return "numeric"
    return "other"


def rebuild_consensus() -> list[ConsensusWrong]:
    """Questions whose head answers agree (share >= 0.8 over >= 6 answered rollouts) on a non-key answer.

    Counted over head rollouts (gate and anchor) of every processed round. Left out as likely equivalent: a
    cluster the grader mostly passed (it treats that answer as the key), yes/no against a non-boolean key or
    the reverse, and the same angle in degrees against radians. Plain-number disagreements come first.
    """
    answers: dict[str, Counter[str]] = defaultdict(Counter)
    rewarded: dict[str, Counter[str]] = defaultdict(Counter)
    raw: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)
    key: dict[str, tuple[str, str]] = {}
    for n in facts_rounds():
        for f in read_facts(n):
            if f.role != "head" or f.answer_norm is None:
                continue
            answers[f.qid][f.answer_norm] += 1
            rewarded[f.qid][f.answer_norm] += f.reward >= 1.0
            raw[(f.qid, f.answer_norm)][f.extracted or ""] += 1
            key[f.qid] = (f.key, f.key_norm)
    wd = withdrawn()
    out: list[ConsensusWrong] = []
    numeric: set[str] = set()
    classes: Counter[str] = Counter()
    for qid, c in answers.items():
        total = sum(c.values())
        if total < CONSENSUS_MIN_ROLLOUTS:
            continue
        ans, cnt = c.most_common(1)[0]
        share = cnt / total
        k_raw, k_norm = key[qid]
        if share < CONSENSUS_MIN_SHARE or canon_match(ans, k_norm) or rewarded[qid][ans] * 2 > cnt:
            continue
        shown = raw[(qid, ans)].most_common(1)[0][0]
        kind = consensus_class(ans, shown, k_norm, k_raw)
        classes[kind] += 1
        if kind in ("boolean_vs_other", "degrees_vs_radians"):
            continue
        if kind == "numeric":
            numeric.add(qid)
        out.append(
            ConsensusWrong(
                qid=qid,
                group=source_group(qid),
                key=k_raw,
                consensus_answer=shown,
                share=share,
                n_rollouts=total,
                state="withdrawn" if qid in wd else "in use",
                withdrawn_reason=wd.get(qid),
            )
        )
    out.sort(key=lambda x: (x.qid not in numeric, -x.n_rollouts, -x.share, x.qid))
    _write_atomic(CONSENSUS_PATH, orjson.dumps([x.model_dump() for x in out], option=orjson.OPT_INDENT_2))
    print(
        f"consensus-wrong: {len(out)} questions kept ({classes['numeric']} numeric, {classes['other']} other); "
        f"excluded {classes['boolean_vs_other']} yes/no-vs-other and {classes['degrees_vs_radians']} "
        f"degrees-vs-radians; rounds {facts_rounds()}"
    )
    return out


# ---------------------------------------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python3 -m affinewatch.rollouts", description=__doc__.splitlines()[0])
    ap.add_argument("--round", type=int, action="append", help="process this round (repeatable)")
    ap.add_argument("--latest", type=int, help="process the latest K closed rounds that have archives")
    ap.add_argument("--consensus", action="store_true", help="only rebuild consensus_wrong.json")
    ap.add_argument("--force", action="store_true", help="redo rounds whose outputs exist")
    a = ap.parse_args(argv)
    if a.round:
        index = rollout_index()
        for n in a.round:
            process_round(n, force=a.force, index=index)
        rebuild_consensus()
    elif a.latest:
        process_latest(a.latest, force=a.force)
    elif a.consensus:
        rebuild_consensus()
    else:
        ap.print_help()
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
