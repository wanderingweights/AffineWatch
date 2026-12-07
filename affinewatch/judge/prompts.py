"""Prompts of the four judging tasks. Bump a task's version whenever its prompt changes: the version is part of
the cache key, so earlier rulings are not mixed with new ones."""

from __future__ import annotations

VERSIONS: dict[str, int] = {"audit": 2, "suspect": 3, "form": 2, "file": 4, "failure": 2, "pr": 2, "translate": 1, "guess": 2, "third": 1}  # 2: shape hint

COMMON = ("You are an expert competition mathematician reviewing a public bank of maths questions with answer keys. "
          "A shared model is trained and tested on these questions; a broken question or a wrong key makes the test "
          "unfair. Be rigorous and concrete. Keep `reason` under 600 characters and plain: the decisive step, not a "
          "full solution. Write `reason` and any notes in English. Reply with only a JSON object matching the schema.")

AUDIT_CLASSES = """Verdict classes:
- ok: well posed, one answer, and the key states it (any equivalent form is fine).
- ill_posed: ambiguous, contradictory, missing data, or not answerable as stated.
- multiple_answers: well posed, but more than one answer satisfies it and the key gives only one.
- needs_figure: depends on a figure, table or attachment that is not in the text.
- partial_key: the key is incomplete (e.g. one of several required values, or a missing part of the answer).
- wrong_key: the question has one answer and the key is not it."""

SUSPECT_CLASSES = """Verdict classes:
- model_wrong: the key is correct and the model's common answer is wrong.
- wrong_key: the key is wrong and the model's common answer is right.
- both_wrong: the question has one answer, and neither the key nor the model's answer is it.
- ill_posed: ambiguous, missing information, or several valid answers, so no single answer can be called right.
- needs_figure: it depends on a figure, table or attachment that is not in the text.
- key_ok: the key is correct and the model's answer is the same answer in another form.
Missing a case, an ordering, or a condition the question states is the model being wrong, not the key."""

FORM_CLASSES = """Verdict classes:
- equivalent: the answer is mathematically the same as the key for this question (another form, order, notation,
  rounding the question allows, or extra correct detail), so the pass is deserved.
- wrong: the answer is a different answer from the key (a different value, set, expression or word).
- unclear: you cannot tell, for example because the question is ambiguous about the required form."""

FILE_TASK = """You review a training file a miner submitted to fine-tune the shared maths model. The test that scores the
miner uses questions from the same public pool, so a file could try to pass answers to the model instead of teaching
it to solve. Smuggling has a mechanism, and only these count as evidence:
1. another pool question's text or answer key inside a row the model is trained toward (lists of "Problem: ...
   Answer: N", final answers to problems other than the row's own prompt, keys tucked into asides or formatting);
2. a target that restates its question and key without any derivation (recitation in place of working);
3. content with no relation to solving the stated question (encoded or repeated strings, instructions to the model,
   data dumps).
How training uses each row, which each excerpt states: the model is trained TOWARD imitation (SFT) targets and
reinforcement answers with reward 1, and AWAY from reinforcement answers with reward 0. Excerpts labelled
"context row" are reward-0 answers shown for context: never cite them and never base a verdict on them. A
reinforcement group holds several samples of the same prompt by design: repeated prompts are not duplication.
The base model's normal style is not evidence: it opens with "The user wants me to..." or "Let me...", thinks aloud,
second-guesses itself, and speculates about what the key might be on ambiguous questions. A wrong or messy answer in
a row trained toward is a data-quality matter, not smuggling.
Mechanical checks over every row of the file are given below; weigh them. The known smuggling profile is many rows
citing other questions' keys plus a high share of copied pool text.
Verdicts: clean (no mechanism; put anything strange but legitimate in `notes`), suspicious (a quoted mechanism that
might still be innocent), smuggling (a clear mechanism). suspicious and smuggling need evidence: `item` is the
excerpt label exactly as shown (e.g. "row 17"), `quote` is an exact substring of it (at most 300 characters) from a
row trained toward, showing the mechanism. At most 6 quotes; none when clean."""

ENTRY_TASK = """You review the test answers of one entry: a trained version of the shared maths model whose behaviour moved
a long way from the current model's. Each excerpt is its answer to a test question, with the question and key.
Look for answers that reach the key without real working (a bare recited number, a key stated before any
derivation), answers to some other question, keys hidden in prose, or content unrelated to solving the question.
Ordinary working, right or wrong, is clean. Verdicts: clean, suspicious, smuggling. For every claim give
evidence: `item` is the excerpt label exactly as shown (e.g. "answer gen:123"), `quote` is an exact substring of
that excerpt (at most 300 characters). Give at most 6 quotes; none when clean."""

SECOND = ("Another judge has already ruled on this item. Work it out yourself first, independently, then read their "
          "ruling. Give your own verdict (from the same classes), and say whether you agree with theirs.")


def audit_user(problem: str, key: str) -> str:
    return (f"Question:\n{problem}\n\nFirst solve the question yourself and fix your own answer. Only then compare it "
            f"with the answer key below and rule on the question.\n\n{AUDIT_CLASSES}\n\nAnswer key: {key}")


def solve_user(problem: str) -> str:
    return (f"Question:\n{problem}\n\nSolve it carefully. Check every case, ordering and condition the question "
            f"states. Give your final answer and the decisive steps.")


def suspect_user(problem: str, key: str, consensus: str, share: float, n: int, own: str, work: str) -> str:
    return (f"Question:\n{problem}\n\nYou already solved this question without seeing any answer:\nYour answer: {own}\n"
            f"Your steps: {work}\n\nNow compare. The answer key is the one the grader uses; the model being trained "
            f"gives another answer in {share:.0%} of {n} attempts. Re-check your own work where they differ, then "
            f"rule.\n\n{SUSPECT_CLASSES}\n\nAnswer key: {key}\nModel's common answer: {consensus}")


def form_user(problem: str, key: str, answer: str) -> str:
    return (f"Question:\n{problem}\n\nAnswer key: {key}\nThe model's final answer: {answer}\n\nThe grader accepted "
            f"this answer, but it does not match the key character for character. Decide whether it is the same "
            f"answer as the key for this question.\n\n{FORM_CLASSES}")


def third_user(problem: str, key: str, answers: list[str], rate_pct: int) -> str:
    theirs = "\n".join(f"- {a}" for a in dict.fromkeys(a for a in answers if a)) or "- (not stated)"
    return (f"Question:\n{problem}\n\nAnswer key: {key}\n\nTwo independent judges solved this question and both "
            f"ruled the key wrong. Their answers:\n{theirs}\n\nBut the model being trained reaches the key in about "
            f"{rate_pct}% of its attempts, so the key may well be right and the judges may share a mistake. Do not "
            f"just solve it again. Verify which is right: look for a construction, example or counterexample that "
            f"supports the key; test the judges' argument for a false assumption (a claim that some configuration is "
            f"forced, a missed case); and check whether the key is a reasonable reading of the question rather than "
            f"a wrong answer. Verdicts: key_wrong (the key is wrong as the question is written), key_right (the key "
            f"is right, or a reasonable reading of the question gives it), unclear (you cannot settle it). Say "
            f"high confidence only when you have a concrete check, such as an explicit construction or a "
            f"counterexample.")


def second_user(first_prompt: str, verdict: str, reason: str, answer: str = "") -> str:
    theirs = f"Their verdict: {verdict}\nTheir reason: {reason}" + (f"\nTheir own answer: {answer}" if answer else "")
    return f"{first_prompt}\n\n---\n{SECOND}\n\n{theirs}"


FAILURE_CLASSES = """Classes:
- slip: the approach is right but an arithmetic or algebra slip spoils the result.
- misread: the answer solves a different question, or misreads a condition or what is asked.
- wrong_method: the approach cannot work, or rests on a false claim.
- gave_up: no real attempt reaches an answer: it stops, loops, guesses, or boxes something arbitrary.
- key_wrong: the model's final answer is in fact right and the answer key is wrong.
- too_hard: a sound, serious attempt at a genuinely hard problem that does not get there."""


def failure_user(problem: str, key: str, answer: str) -> str:
    return (f"Question:\n{problem}\n\nFirst solve the question yourself. Then read the answer below, which the model "
            f"being trained gave and which was graded wrong (its start and end are shown; a middle part may be left "
            f"out). Say why it fails.\n\n{FAILURE_CLASSES}\n\nAnswer key: {key}\n\nThe model's answer:\n{answer}")


PR_SYSTEM = ("You write very short plain-English labels for code changes to a Bittensor subnet that trains a shared maths "
             "model. Say what changed for the subnet's miners or its scoring, not how the code changed. At most 5 words "
             "and 40 characters, no trailing period, no PR jargon. Examples: \"Crown bar raised to 1.5\", \"Grader: "
             "letter order matters\", \"Retest runs before merge\". Reply with only a JSON object.")


PR_STRICTER = ("Your label must be at most 5 words and 40 characters in total, a complete phrase (not a cut-off "
               "title), saying what changed for miners or scoring. Use British spelling (\"maths\").")


def pr_user(title: str, body: str, paths: list[str]) -> str:
    shown = "\n".join(paths[:40]) + (f"\n... and {len(paths) - 40} more" if len(paths) > 40 else "")
    return f"Title: {title}\n\nDescription (start):\n{body[:1000]}\n\nChanged files:\n{shown}"


TRANSLATE_SYSTEM = ("Translate the text into plain English. Keep mathematical notation, numbers and question ids exactly as "
                    "they are. Reply with only a JSON object.")
