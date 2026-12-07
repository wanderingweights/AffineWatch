"""timeline markers against real data, plus the no-literals rule for the module source."""

from __future__ import annotations

import ast
import io
import re
import tokenize
from collections import Counter
from pathlib import Path

import pytest

from affinewatch import config, fetch, metrics_round, store, timeline

pytestmark = pytest.mark.skipif(not fetch.cache_path(config.round_rel(182)).exists(),
                                reason="cache not populated; run `python3 -m affinewatch refresh`")

CUT = 170
CLOSED = 183  # round files up to here are immutable; exact assertions only on these


def _closed() -> list[int]:
    return [n for n in store.rounds() if n <= CLOSED]


@pytest.fixture(scope="module")
def markers():
    """Markers over the closed rounds only, so a refresh that adds rounds does not move the expectations."""
    return timeline.build_markers(_closed())


@pytest.fixture(scope="module")
def markers_live():
    return timeline.build_markers()


def _one(markers, kind, round_):
    hits = [m for m in markers if m.kind == kind and m.round == round_]
    assert len(hits) == 1, (kind, round_, hits)
    return hits[0]


# --- source rule ------------------------------------------------------------------------------------------------


def _code_literals(path: Path) -> list[str]:
    """Number and string literals of a module, docstrings and comments left out."""
    src = path.read_text("utf-8")
    doc_lines: set[int] = set()
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and node.body:
            first = node.body[0]
            if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) \
                    and isinstance(first.value.value, str):
                doc_lines.update(range(first.lineno, first.end_lineno + 1))
    out = []
    for tok in tokenize.generate_tokens(io.StringIO(src).readline):
        if tok.start[0] in doc_lines:
            continue
        if tok.type in (tokenize.NUMBER, tokenize.STRING) or tok.type == getattr(tokenize, "FSTRING_MIDDLE", -1):
            out.append(tok.string)
    return out


def test_no_window_literals_in_source() -> None:
    lits = _code_literals(Path(timeline.__file__))
    assert lits  # the scan sees the module's literals
    bad = [t for t in lits if re.search(r"\b1[3-9]\d\b", t) or re.search(r"\b20\d\d-\d\d-\d\d\b", t)]
    assert not bad, bad


# --- cleanups, incidents ----------------------------------------------------------------------------------------


def test_cleanups(markers) -> None:
    c = [m for m in markers if m.kind == "cleanup"]
    assert [m.round for m in c] == [161, 162, 169, 171, 172, 183]
    for m in c:
        k = store.round(m.round)["pool"]["retire_reason_counts"]["withdrawn"]
        assert m.label == f"{k} broken questions removed"
    assert [int(m.label.split()[0]) for m in c] == [298, 296, 298, 38, 298, 997]
    assert "wrong key 265" in _one(markers, "cleanup", 172).detail


def test_crown_bar_at_reason_change(markers) -> None:
    rs = _closed()
    stated = [(n, metrics_round.round_bar(n)) for n in rs if metrics_round.round_bar(n) is not None]
    changes = [b for (a, x), (b, y) in zip(stated, stated[1:]) if x != y]
    assert changes == [163]
    assert _one(markers, "rule", 163).label == "Crown bar raised to 1.5"


def test_reverts_from_head_chain(markers) -> None:
    rv = store.head_chain().reverts
    assert len(rv) >= 1  # later reverts may be added
    at = rv[0].at
    rs = _closed()
    n = next(m for m in rs if store.round(m)["opened_at"] > at)  # it fell between two rounds
    assert store.round(rs[rs.index(n) - 1])["closed_at"] < at
    assert _one(markers, "incident", n).label == "Reverted by hand"
    assert _one(markers, "incident", 163).label == "Answer keys smuggled in (+27 points)"
    assert _one(markers, "incident", 164).label == "4 rounds without a decision"


# --- rules ------------------------------------------------------------------------------------------------------


def test_easy_checks_through_generic_first_appearance(markers) -> None:
    keys = timeline.new_keys(_closed())
    assert "anchors" in keys[168] and "entries.anchor_check" in keys[168]
    assert min(n for n, ks in keys.items() if "anchors" in ks) == 168
    assert "confirmation" not in {k for ks in keys.values() for k in ks}  # intermittent blocks are not news
    m = _one(markers, "rule", 168)
    assert m.label == "Easy check questions added" and "anchors" in m.evidence


def test_rule_rounds(markers) -> None:
    rules = {m.round: m for m in markers if m.kind == "rule"}
    assert rules[164].label.startswith("Pool entry rule") and "pool.guard_pass" in rules[164].evidence
    assert rules[175].label == "Merge only after a passed retest"  # first crown held back; r176 reports merged
    assert rules[165].evidence.startswith("inferred")
    assert not rules[163].evidence.startswith("inferred") and not rules[168].evidence.startswith("inferred")


def test_every_params_change_has_a_rule_marker(markers_live) -> None:
    markers = markers_live
    rs = store.rounds()
    changes = {b for a, b in zip(rs, rs[1:]) if store.round(a)["params_hash"] != store.round(b)["params_hash"]}
    assert changes <= {m.round for m in markers if m.kind == "rule"}


def test_snapshot_diff_names_parameters() -> None:
    a = {"z_crown": 0.5, "max_kl_tok": 0.0, "merge_after_confirm": False, "odd_knob": 1}
    b = {"z_crown": 1.5, "max_kl_tok": 0.25, "merge_after_confirm": True, "odd_knob": 2}
    evs = timeline._snapshot_events(11, 10, a, b)
    labels = {e.rule: e.label for e in evs}
    assert labels == {"z_crown": "Crown bar raised to 1.5", "max_kl_tok": "Drift cap set to 0.25",
                      "merge_after_confirm": "Merge only after a passed retest", "odd_knob": "Settings changed"}
    assert all("odd_knob" not in e.label for e in evs)
    merged = timeline.merge_events(evs)
    assert len(merged) == 1 and merged[0].label == "Crown bar raised to 1.5"
    assert "odd_knob: 1 → 2" in merged[0].detail


# --- code -------------------------------------------------------------------------------------------------------


def test_code_markers_map_to_open_round(markers_live) -> None:
    markers = markers_live
    rs = store.rounds()
    code = [m for m in markers if m.kind == "code"]
    assert code
    for m in code:
        i = rs.index(m.round)
        lo = store.round(m.round)["opened_at"]
        hi = store.round(rs[i + 1])["opened_at"] if i + 1 < len(rs) else float("inf")
        for p in m.prs:
            # a group is placed by its first merge; the other branches follow within two hours
            first = min(q.merged_at for q in m.prs if timeline._norm_title(q.title, q.base)
                        == timeline._norm_title(p.title, p.base))
            assert lo <= first < hi
        assert m.evidence == timeline.EVIDENCE_CODE
        if any(p.guard for p in m.prs):
            assert m.detail.startswith("Pool guard: ")


def test_code_pr_367_368(markers_live) -> None:
    prs = {p.number: p for p in store.pull_requests()}
    assert {367, 368} <= set(prs)
    hit = [m for m in markers_live if m.kind == "code" and {367, 368} <= {p.number for p in m.prs}]
    assert len(hit) == 1
    for num in (367, 368):  # merged 2026-11-29 04:35-04:52 UTC
        t = prs[num].merged_at
        assert 1795926900 <= t <= 1795927980
        expect = max(n for n in store.rounds() if store.round(n)["opened_at"] <= t)  # the round open then
        assert hit[0].round == expect


def test_code_grouping_merges_branch_duplicates(markers) -> None:
    items = timeline.code_items(store.pull_requests())
    groups = {tuple(sorted(p.number for p in it.prs)) for it in items}
    assert (363, 364, 365) in groups  # same title with the base in brackets, three branches
    assert (353, 354, 355) in groups and (349, 351) in groups
    m = next(m for m in markers if m.kind == "code" and 363 in {p.number for p in m.prs})
    assert not m.label.endswith("code changes")  # one change, three branches


# --- shape and truncation ---------------------------------------------------------------------------------------


def test_one_marker_per_round_and_kind(markers_live) -> None:
    markers = markers_live
    c = Counter((m.round, m.kind) for m in markers)
    assert max(c.values()) == 1
    rs = set(store.rounds())
    assert markers == sorted(markers, key=lambda m: (m.round, timeline.KIND_ORDER[m.kind]))
    for m in markers:
        assert m.round in rs and m.evidence and m.detail
        assert len(m.label) <= timeline.LABEL_MAX + 4 or m.kind == "incident"
        assert "r000" not in m.label


def test_truncated_window(markers_live) -> None:
    markers = markers_live
    rs = [n for n in store.rounds() if n <= CUT]
    cut = timeline.build_markers(rs)
    assert all(m.round <= CUT for m in cut)
    assert [m for m in markers if m.round < CUT] == [m for m in cut if m.round < CUT]
    assert any(m.round > CUT for m in markers)


def test_no_internal_round_ids_in_text(markers_live) -> None:
    for m in markers_live:
        for t in (m.label, m.detail):
            assert not re.search(r"\br\d{3}\b", t), t
            if m.kind == "incident":  # pull request titles may use the validator's words; our texts do not
                assert "pending crown" not in t and "confirmation" not in t.lower()


def test_incident_wording(markers) -> None:
    m = _one(markers, "incident", 163)
    assert m.detail.startswith("The operator reverted this crown: the crowned file contained the answer keys.")
    assert "Gain +27 points; behaviour drift 1.04" in m.detail
    assert _one(markers, "incident", 164).detail.startswith("Rounds 164 to 167 ended with no decision: nothing was "
                                                            "crowned.")
    assert "round 163’s crown" in _one(markers, "incident", 165).detail
    plain = timeline._revert_words("pending crown failed confirmation (too much drift); head reverted to the head "
                                   "before that crown").detail
    assert "head" not in plain and "confirmation" not in plain and "pending" not in plain


OLD_WORDS = re.compile(r"\bpaid\b|like-for-like|headline|signal strength|step size|\bz\b|\bheads?\b|round file",
                       re.IGNORECASE)


def test_marker_words(markers_live) -> None:
    for m in markers_live:
        if m.kind == "code":
            continue  # pull request titles are their authors' words
        for t in (m.label, m.detail):
            assert not OLD_WORDS.search(t), t
    rules = {m.round: m for m in markers_live if m.kind == "rule"}
    assert rules[163].detail == "A crown now needs a signal above 1.5 (it was 0.5)."
    assert rules[164].detail.startswith("The pool entry rule changed from v2 to v3. Each round now publishes ")
    cleanup = _one(markers_live, "cleanup", 172)
    assert cleanup.detail.startswith("298 questions found broken left the pool before this round’s test: ")
