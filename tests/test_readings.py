"""Every generated sentence and number of the redesigned pages: run site/js/readings.js and site/js/roles.js under node.

The modules are pure (no DOM), so `tools/readings_dump.mjs` prints the JSON of every export for any core.json, including
the altered copies these tests write (the latest round dropped, a round with no decision, an entry over the drift cap,
a round in progress, judges' rulings and reviews, data missing). Numbers are checked against independent computations
from core.json.
"""

from __future__ import annotations

import copy
import json
import math
import re
import shutil
import statistics
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
CORE = ROOT / "dist" / "data" / "core.json"
FIXTURE = ROOT / "dist_fixture" / "data" / "core.json"
RV_183 = ROOT / "dist" / "data" / "rv" / "r000183.json"
CASES = ROOT / "tests" / "data" / "headtohead_cases.json"
DUMP = ROOT / "tools" / "readings_dump.mjs"
READINGS_JS = ROOT / "site" / "js" / "readings.js"
ROLES_JS = ROOT / "site" / "js" / "roles.js"

pytestmark = [
    pytest.mark.skipif(not CORE.exists(), reason="dist/data/core.json not built; run `python3 -m affinewatch build`"),
    pytest.mark.skipif(shutil.which("node") is None, reason="node not installed"),
]

MINUS = "−"
AP = "’"
STATES = {"ok", "open", "watch", "alarm"}
STATE_LABEL = {"ok": "Normal", "open": "Open problem", "watch": "Needs a look", "alarm": "Alarm"}
QUESTIONS = {
    "gaming": ("Is anyone gaming the test?", "exploits"),
    "test": ("Can the test be trusted?", "test"),
    "model": ("Is the model improving?", "progress"),
    "running": ("Is it running?", "rounds"),
}
BOARD = {
    "passRate": ("model", "Pass rate of the current model", False),
    "bench": ("model", "Outside benchmarks", False),
    "crowns": ("model", "Crown gain, then retest gain", False),
    "drift": ("gaming", "Behaviour drift, every entry", False),
    "weight": ("gaming", "Weight change, every entry", False),
    "keys": ("gaming", "Answers the file already had", False),
    "trained": ("test", "Test already trained on", False),
    "swapped": ("test", "Questions swapped out", False),
    "middle": ("test", "Mid-difficulty share", False),
    "grader": ("test", "Wrong answers that passed", False),
    "seats": ("running", "Entries per round", False),
    "poolMix": ("test", "Pool by source", True),
    "easyCheck": ("model", "Easy-check pass rate", True),
    "trainTime": ("gaming", "Training time, every entry", True),
    "roundLength": ("running", "Round length", True),
    "formDiff": ("test", "Answers that differ from the key in form", True),
    "copied": ("gaming", "Copied pool text", True),
}
PROBLEM_PAGES = {"smuggled-crown": "exploits", "retest-luck": "progress", "retest-reuse": "exploits", "broken": "test",
                 "suspect-keys": "test", "trained": "test", "headline": "progress"}
BAD_WORDS = [r"undefined", r"NaN", r"\bnull\b", r"\bn/a\b", r"\bz\s", r"kl_", r"\bhead\s", r"\b[a-z]+_[a-z0-9_]+\b",
             r"\bRound \d+:", r"\bpaid\b", r"\bsuspect", r"Many of these are wrong keys", r"\bundone\b",
             r"\bcurrent model[’']s\b",
             # the old reading of the split questions (a regression to the mean, not a cause)
             r"\bcancel", r"coin[ -]flip", r"comes from the [^.]*split", r"one time in two"]
FATE = {"passed_merged": "passed retest, merged", "failed_retest": "failed retest",
        "merged_failed_retest": "merged, then failed retest", "reverted": "reverted by hand",
        "retest_pending": "retest pending", "no_decision": "retest gave no decision"}
OUTCOME_KINDS = {"held", "retest_pending", "passed_merged", "failed_retest", "merged_failed_retest", "reverted",
                 "retest_no_decision", "no_decision"}
KEY_LISTS = {"wrong": "Wrong key: fix or remove", "unclear": "Unclear question: fix or remove",
             "unsettled": "Judges disagree", "pending": "Not checked yet", "blind": "Model blind spot: the key is right"}
H2H_IDS = ["gained", "lost", "split_pass", "split_fail", "both_pass", "both_fail"]


# ---------------------------------------------------------------------------------------------------------------
# helpers


def _dump(core, tmp_path: Path, name: str = "core.json", rounds=(), rv=()) -> dict:
    path = tmp_path / name
    path.write_text(json.dumps(core))
    args = ["node", str(DUMP), str(path), *map(str, rounds)] + (["--rv", *map(str, rv)] if rv else [])
    out = subprocess.run(args, capture_output=True, text=True, check=True, cwd=ROOT)
    return json.loads(out.stdout)


def _node_eval(expr: str, core_path: Path) -> object:
    """Evaluate a JS expression with `core`, the readings.js exports (as R) and the roles.js exports (as Roles) in scope;
    the result comes back as JSON."""
    script = (
        "import { readFileSync } from 'node:fs';\n"
        f"import * as R from {json.dumps(READINGS_JS.as_uri())};\n"
        f"import * as Roles from {json.dumps(ROLES_JS.as_uri())};\n"
        f"const core = JSON.parse(readFileSync({json.dumps(str(core_path))}, 'utf8'));\n"
        f"console.log(JSON.stringify({expr}));\n"
    )
    out = subprocess.run(["node", "--input-type=module", "-e", script], capture_output=True, text=True, check=True,
                         cwd=ROOT)
    return json.loads(out.stdout)


def _latest(core: dict) -> int:
    return core["meta"]["latest_round"]


def _row(core: dict, n: int) -> dict:
    return next(r for r in core["rounds"] if r["round"] == n)


def _window(core: dict) -> list[dict]:
    return sorted((r for r in core["rounds"] if r["round"] <= _latest(core)), key=lambda r: r["round"])


def _signed(f: float) -> str:
    """Points with a sign, as the page writes them: 0.0193 -> "+1.9", -0.0121 -> "−1.2"."""
    v = f * 100
    t = f"{abs(v):.1f}"
    return ("" if float(t) == 0 else "+" if v > 0 else MINUS) + t


def _z(v: float) -> str:
    """A signal to two decimals with a real minus: -1.41 -> "−1.41"."""
    return f"{v:.2f}".replace("-", MINUS)


def _tail(z: float) -> float:
    return 0.5 * math.erfc(z / math.sqrt(2))


def _outliers(core: dict) -> set[int]:
    out = {r["round"] for r in core["rounds"] if r.get("crown") and r["crown"].get("z") is not None and r["crown"]["z"] >= 8}
    out |= {b["round"] for b in core["batches"] if b["key_exposure_test"] >= 0.5 or b["recite_share"] >= 0.5}
    return out


def _decided(core: dict) -> list[dict]:
    outs = _outliers(core)
    return [r for r in _window(core) if r.get("crown") and r.get("crown_status") in ("paid", "unpaid")
            and r["round"] not in outs]


def _bar(core: dict, n: int) -> float:
    return next(z["bar"] for z in core["z_eras"] if z["first_round"] <= n <= z["last_round"])


def _crowned(row: dict) -> bool:
    return row.get("winner_uid") is not None and (row["outcome"] == "applied" or bool(row.get("crown")))


def _truncate(core: dict, first_removed: int) -> dict:
    """The core as it stood before round `first_removed`: that round, every later one and what depends on them gone."""
    sim = copy.deepcopy(core)
    sim["rounds"] = [r for r in sim["rounds"] if r["round"] < first_removed]
    sim["entries"] = [e for e in sim["entries"] if e["round"] < first_removed]
    sim["batches"] = [b for b in sim["batches"] if b["round"] < first_removed]
    sim["flagged_entries"] = [f for f in sim.get("flagged_entries", []) if f["round"] < first_removed]
    sim["events"] = [e for e in sim.get("events", []) if (e.get("round") or 0) < first_removed]
    sim["meta"]["latest_round"] = first_removed - 1
    sim["live"] = None
    for r in sim["rounds"]:  # a crown retested in a removed round has no result yet
        if r.get("crown") and r["round"] + 1 >= first_removed:
            r["crown_status"], r["crown_retest"], r["crown_fate"] = "pending", None, "retest_pending"
    for b in sim["batches"]:
        if b.get("retest_round") is not None and b["retest_round"] >= first_removed:
            b.update(retest_round=None, retest_overlap=None, retest_overlap_mix={}, key_exposure_retest=None,
                     excluded_reported=None, excluded_replayed=None)
    return sim


def _news(d: dict) -> list[dict]:
    return [d["roundNews"], *(v for v in d.get("rounds", {}).values() if v)]


def _outcomes(d: dict) -> list[dict]:
    return [o for o in [d.get("outcome"), *d.get("outcomes", {}).values()] if o]


def _texts(d: dict) -> list[tuple[str, str]]:
    """Every string a page shows, with where it came from (raw data fields such as `status` are left out)."""
    out: list[tuple[str, str]] = []

    def add(where: str, s) -> None:
        if isinstance(s, str):
            out.append((where, s))

    for n in _news(d):
        add("headline", n["headline"])
        add("deck", n["deck"])
        if n.get("live"):
            add("live", n["live"]["text"])
        for e in n["entries"]:
            add("entry.result", e["result"])
            for f in e["flags"]:
                add("entry.flag", f)
    for o in _outcomes(d):
        add("outcome.line", o["line"])
        add("outcome.crown", o["short"]["crown"])
        add("outcome.fate", o["short"]["fate"])
        for f in o["facts"]:
            add("fact.label", f["label"])
            add("fact.text", f["text"])
    for a in d["answers"]:
        for k in ("question", "answer", "support", "stateLabel"):
            add(f"answer.{k}", a[k])
    for lead in d["pageLeads"].values():
        if lead:
            for k in ("question", "answer", "support", "stateLabel"):
                add(f"lead.{k}", lead[k])
    for p in d["problems"]:
        for k in ("statement", "detail", "stateLabel"):
            add(f"problem.{k}", p[k])
    for r in d["boardRows"].values():
        for k in ("name", "reading", "context", "how"):
            add(f"board.{k}", r[k])
    for e in d["entriesToCheck"]:
        add("check.result", e["result"])
        add("check.fate", e["fate"])
        for x in e["reasons"]:
            add("check.reason", x)
    for f in d.get("fates", {}).values():
        add("fate", f)
    for r in d.get("keyChecks", {}).get("rows", []):
        add("key.label", r["label"])
    for t in d.get("KEY_LISTS", {}).values():
        add("key.list", t)
    for chs in d.get("rv", {}).values():
        for ch in chs:
            add("gain.sentence", ch.get("sentence"))
    add("gain.overTime", d.get("gainOverTime"))
    for c in d.get("answerStatus", []):
        add("answer.line", c["status"]["line"])
    return out


def _sentences(text: str) -> list[str]:
    return [s for s in re.split(r"(?<=\.)\s+(?=[A-Z]|uid\b)", text) if s]


def _check_wording(d: dict) -> None:
    assert d["errors"] == [], d["errors"]
    for where, s in _texts(d):
        for pat in BAD_WORDS:
            assert not re.search(pat, s), (where, pat, s)
        if where in ("deck", "gain.sentence", "gain.overTime"):
            parts = _sentences(s)
            assert len(parts) <= (3 if where == "deck" else 2), (where, s)
            for part in parts:
                assert len(part) <= 160, (where, len(part), part)
        else:
            assert len(s) <= 160, (where, len(s), s)
        if where == "headline":
            assert 0 < len(s) <= 80, s
        if where == "outcome.line":
            assert s and not s.endswith("."), s
        if where == "board.reading":
            assert not s.startswith("Round "), s
    for a in d["answers"]:
        assert a["state"] in STATES and a["stateLabel"] == STATE_LABEL[a["state"]], a
        assert len(_sentences(a["support"])) <= 3, a
    for p in d["problems"]:
        assert p["state"] in STATES - {"ok"} and p["stateLabel"] == STATE_LABEL[p["state"]], p
    for r in d["boardRows"].values():
        assert r["tone"] in {"ok", "watch", "alarm"}, r
    for n in _news(d):
        assert n["tone"] in {"ok", "watch", "alarm"}, n
    for o in _outcomes(d):
        assert o["kind"] in OUTCOME_KINDS and o["state"] in {"ok", "watch", "alarm"}, o
        assert o["line"] == o["short"]["crown"] + (f": {o['short']['fate']}" if o["short"]["fate"] else ""), o
        assert len(o["line"]) + 1 <= 80, o
    for r in d.get("keyChecks", {}).get("rows", []):  # a question nobody ruled on, or a blind spot, is never a fault
        if r["list"] in ("pending", "blind"):
            assert not re.search(r"suspect|broken|remove", r["label"], re.I), r["label"]


def _verdict(qid: str, verdict: str, key_ruling: str, status: str, at: int, **kw) -> dict:
    """A published ruling on a suspect key (affinewatch/judge/schema.py QuestionVerdict)."""
    a = {"model": "judge-a", "answer": kw.pop("answer_a", "8"), "verdict": verdict if status != "disputed" else "wrong_key",
         "agree": None, "confidence": "high", "reason": "Judge A reason.", "judged_at": at - 5, "cost_usd": 0.001}
    b = None if status == "single" else {"model": "judge-b", "answer": "8", "verdict": verdict if status == "agreed" else "model_wrong",
                                         "agree": None, "confidence": "high", "reason": "Judge B reason.", "judged_at": at,
                                         "cost_usd": 0.001}
    out = {"qid": qid, "group": "original", "task": "suspect", "round": None, "consensus": "8", "ever_passed": False,
           "origin": None, "key": "48", "verdict": "disputed" if status == "disputed" else verdict,
           "key_ruling": "unclear" if status == "disputed" else key_ruling, "broken": None, "status": status,
           "agreed": True if status == "agreed" else False if status == "disputed" else None, "judged_at": at,
           "reason": "The deciding reason.", "a": a, "b": b}
    out.update(kw)
    return out


def _review(target: str, rnd: int, uid: int, verdict: str, status: str, at: int = 1) -> dict:
    """A published smuggling review (FileReview)."""
    return {"target": target, "round": rnd, "uid": uid, "verdict": verdict, "status": status,
            "agreed": True if status == "agreed" else False if status == "disputed" else None, "judged_at": at,
            "reason": "Rows quote the test's answer keys.", "rows_read": 40, "answers_read": 0, "evidence": [],
            "a": None, "b": None}


def _with_judge(core: dict, **parts) -> dict:
    sim = copy.deepcopy(core)
    j = copy.deepcopy(core.get("judge") or {})
    j.update(parts)
    sim["judge"] = j
    return sim


@pytest.fixture(scope="module")
def core() -> dict:
    return json.loads(CORE.read_text("utf-8"))


@pytest.fixture(scope="module")
def dumped(core, tmp_path_factory) -> dict:
    rounds = [r["round"] for r in _window(core)]
    return _dump(core, tmp_path_factory.mktemp("readings"), rounds=(*rounds, 9999))


# ---------------------------------------------------------------------------------------------------------------
# the real build


def _code(path: Path) -> str:
    src = path.read_text("utf-8")
    return re.sub(r"/\*.*?\*/", "", re.sub(r"//[^\n]*", "", src), flags=re.S)


def test_the_modules_are_pure():
    for path, imports in ((READINGS_JS, {"./util.js", "./titles.js"}), (ROLES_JS, {"./util.js"})):
        code = _code(path)
        assert not re.search(r"\b(document|window|localStorage|d3)\.[A-Za-z]|\bfetch\s*\(", code), path.name
        assert set(re.findall(r'from "([^"]+)"', code)) == imports, path.name
        # a round number written into the code; a named constant (TEXT_MAX = 160) is not one
        assert not re.findall(r"[Rr]ound\s+1\d\d\b|(?<![A-Z_] )[=<>]=?=?\s*1[3-9]\d\b", code), f"round literal in {path.name}"


def test_real_build_shapes(core, dumped):
    assert dumped["errors"] == []
    answers = dumped["answers"]
    assert [a["id"] for a in answers] == list(QUESTIONS)
    for a in answers:
        question, page = QUESTIONS[a["id"]]
        assert a["question"] == question and a["page"] == page
        assert a["answer"].strip() and a["support"].strip(), a
        assert a["state"] in STATES and a["stateLabel"] == STATE_LABEL[a["state"]]
    news = dumped["roundNews"]
    assert news["round"] == _latest(core) and news["isLatest"] is True
    assert news["headline"] == dumped["outcome"]["line"] + "."
    assert news["closedAt"] == _row(core, _latest(core))["closed_at"]
    ids = [p["id"] for p in dumped["problems"]]
    assert len(ids) == len(set(ids))
    assert ids == [i for i in PROBLEM_PAGES if i in ids], "problems keep their fixed order"
    for p in dumped["problems"]:
        assert p["page"] == PROBLEM_PAGES[p["id"]] and p["statement"].strip(), p
    rows = dumped["boardRows"]
    assert set(rows) == set(BOARD)
    for id_, (group, name, more) in BOARD.items():
        assert (rows[id_]["id"], rows[id_]["group"], rows[id_]["name"], rows[id_]["more"]) == (id_, group, name, more)
        assert rows[id_]["context"].strip() and rows[id_]["how"].strip(), id_
    for page, a_id in (("exploits", "gaming"), ("test", "test"), ("progress", "model"), ("rounds", "running")):
        a = next(x for x in answers if x["id"] == a_id)
        assert dumped["pageLeads"][page] == {k: a[k] for k in ("question", "answer", "support", "state", "stateLabel")}
    assert dumped["KEY_LISTS"] == KEY_LISTS and list(dumped["KEY_LISTS"]) == list(KEY_LISTS)


def test_real_build_wording(dumped):
    _check_wording(dumped)


def test_entries_of_the_round(core, dumped):
    L = _latest(core)
    mine = [e for e in core["entries"] if e["round"] == L]
    got = dumped["roundNews"]["entries"]
    assert sorted(e["uid"] for e in got) == sorted(e["uid"] for e in mine)
    gains = [e["gain"] for e in got if e["gain"] is not None]
    assert gains == sorted(gains, reverse=True), "scored entries come best gain first"
    seen_unscored = False
    for e in got:
        seen_unscored = seen_unscored or e["gain"] is None
        assert not (seen_unscored and e["gain"] is not None), "unscored entries come last"
        assert e["result"] and e["level"] in (None, "watch", "alarm")
    assert dumped["roundNews"]["bar"] == _bar(core, L)


def test_model_answer_matches_the_data(core, dumped):
    rounds = _window(core)
    like = [r["core_pass"]["value"] for r in rounds if r.get("core_pass")]
    k = min(10, len(like) // 2)
    move = statistics.fmean(like[-k:]) - statistics.fmean(like[:k])
    decided = _decided(core)
    passed = sum(r["crown_status"] == "paid" for r in decided)
    a = next(x for x in dumped["answers"] if x["id"] == "model")
    assert a["support"].startswith(f"{_signed(move)} points in {len(rounds)} rounds on the same questions."), a
    assert f"{passed} of {len(decided)} crowns passed the retest." in a["support"], a
    if abs(round(move * 100, 1)) <= 1.0:
        assert a["answer"] == "No measurable gain"
    else:
        assert a["answer"].startswith("Up" if move > 0 else "Down"), a
    assert dumped["boardRows"]["passRate"]["context"].endswith(f"{_signed(move)} points since round {rounds[0]['round']}.")


def test_luck_matches_the_data(core, dumped):
    lk = dumped["luck"]
    bar = core["meta"].get("retest_bar", 0.5)
    decided = _decided(core)
    era = max(core["z_eras"], key=lambda z: z["first_round"])
    luck_share = era.get("luck_share", _tail(era["bar"]))
    gaps = [r["same_model_gap"]["delta"] for r in _window(core) if r.get("same_model_gap")]
    expected = {
        "retestBar": bar,
        "retestLuck": _tail(bar),
        "decided": len(decided),
        "passed": sum(r["crown_status"] == "paid" for r in decided),
        "expectedPassed": len(decided) * _tail(bar),
        "meanRetestGain": statistics.fmean(r["crown_retest"]["delta"] for r in decided if r.get("crown_retest")),
        "meanCrownGain": statistics.fmean(r["crown"]["delta"] for r in decided),
        "noiseSd": statistics.stdev(gaps),
        "bar": era["bar"],
        "entriesInEra": era["entries"],
        "entriesAboveBar": round(era["share_above_bar"] * era["entries"]),
        "luckShare": luck_share,
        "expectedAboveBar": era["entries"] * luck_share,
    }
    for key, want in expected.items():
        assert lk[key] == pytest.approx(want, abs=1e-5), key
    rl = next(p for p in dumped["problems"] if p["id"] == "retest-luck") if any(
        p["id"] == "retest-luck" for p in dumped["problems"]) else None
    if rl:
        assert rl["detail"].startswith(f"{expected['passed']} of {expected['decided']} passed; luck alone passes ")


def test_entries_to_check_match_the_data(core, dumped):
    L = _latest(core)
    watch = core["meta"].get("drift_watch", 0.05)
    entries = [e for e in core["entries"] if e["round"] <= L]
    over_lines = [e for e in entries if e.get("drift") is not None and e["drift"] > watch]
    flagged = [e for e in entries if (e.get("drift") is not None and e["drift"] > watch) or e.get("anchor_check") == "vetoed"
               or e.get("status") in ("duplicate", "null_update")
               or {"step_size_3x", "train_time_3x"} & set(e.get("flags") or [])]
    rows = dumped["entriesToCheck"]
    assert len(rows) == len(flagged)
    assert len([r for r in rows if any(x.startswith("drift ") for x in r["reasons"])]) == len(over_lines)
    assert [r["round"] for r in rows] == sorted((r["round"] for r in rows), reverse=True), "newest first"
    listed = {(f["round"], f["uid"]) for f in core.get("flagged_entries", [])}
    cap = core["meta"].get("drift_cap", 0.25)
    for r in rows:
        assert r["reasons"] and r["level"] in ("watch", "alarm")
        assert r["hasAnswers"] == ((r["round"], r["uid"]) in listed)
        assert (r["level"] == "alarm") == (r["drift"] is not None and r["drift"] > cap), r
        if r["level"] == "alarm":
            assert re.fullmatch(r"drift [\d.]+ times the cap", r["reasons"][0]), r


def test_round_records(core, dumped, tmp_path):
    recs = dumped["rounds"]
    assert recs["9999"] is None
    for r in _window(core):
        rec = recs[str(r["round"])]
        assert rec["round"] == r["round"] and rec["live"] is None and rec["headline"]
    rows = {r["round"]: r for r in _window(core)}
    outs = dumped["outcomes"]
    if 163 in rows and rows[163].get("winner_uid") == 829:
        rec = recs["163"]
        assert rec["tone"] == "alarm" and rec["headline"] == "Crowned uid 829: reverted by hand.", rec
        assert _sentences(rec["deck"])[0].startswith("The crowned file had answers to "), rec  # the alarm leads the deck
        assert outs["163"]["state"] == "alarm"
        assert any(f["label"] == "After" and f["text"].startswith("merged, then reverted by hand") for f in outs["163"]["facts"])
    if 175 in rows and rows[175].get("crown_status") == "paid":
        rec = recs["175"]
        assert rec["headline"] == f"Crowned uid {rows[175]['winner_uid']}: passed retest, merged.", rec
        assert next(f for f in outs["175"]["facts"] if f["label"] == "Retest")["text"].endswith(" · merged")
    latest = recs[str(_latest(core))]
    assert latest["headline"] == dumped["roundNews"]["headline"] and latest["deck"] == dumped["roundNews"]["deck"]


def _fact(o: dict, label: str) -> dict | None:
    return next((f for f in o["facts"] if f["label"] == label), None)


def test_merge_wording_follows_the_rule_of_the_time(core, dumped):
    """Before merge-after-retest a crown was merged when crowned; after it, a crown is merged only once its retest passes."""
    rows = {r["round"]: r for r in _window(core)}
    recs = dumped["rounds"]
    outs = dumped["outcomes"]
    if rows.get(133, {}).get("crown_fate") == "merged_failed_retest" and rows.get(134, {}).get("retest"):
        assert _fact(outs["133"], "Retest")["text"] == f"round 134 · {MINUS}0.3 points · signal {MINUS}0.27 against a bar of 0.5 · merged when crowned, before the retest"
        assert (f"Round 133{AP}s crown gained 0.7 points when crowned and lost 0.3 on retest, though it had already been "
                "merged when crowned.") in recs["134"]["deck"], recs["134"]
    if rows.get(135, {}).get("crown_fate") == "passed_merged" and (rows.get(136, {}).get("retest") or {}).get("merged") is None:
        assert _fact(outs["135"], "Retest")["text"].endswith("+1.0 points · signal 1.05 against a bar of 0.5 · merged when crowned, before the retest")
        assert f"Round 135{AP}s crown gained 1.8 points when crowned and 1.0 on retest; it had already been merged when crowned." \
            in recs["136"]["deck"], recs["136"]
    if (rows.get(176, {}).get("retest") or {}).get("merged") is True:
        assert _fact(outs["175"], "Retest")["text"] == "round 176 · +0.8 points · signal 0.89 against a bar of 0.5 · merged"
        assert f"Round 175{AP}s crown gained 2.7 points when crowned and 0.8 on retest, so it was merged." in recs["176"]["deck"]
    if rows.get(164, {}).get("retest") and rows.get(163, {}).get("crown_fate") == "reverted":
        assert recs["164"]["deck"].endswith("its retest gave no decision, and it was reverted by hand."), recs["164"]


def test_fate_and_result_words(core, dumped):
    rows = {r["round"]: r for r in _window(core)}
    for n, r in rows.items():
        got = dumped["fates"][str(n)]
        if not r.get("crown") or r.get("winner_uid") is None:
            assert got == "", (n, got)
        elif r.get("crown_fate"):
            assert got == FATE[r["crown_fate"]], (n, got)
    cases = _node_eval(
        "[R.resultWords({status: 'winner'}), R.resultWords({status: 'lost', est: {delta: 0.01}}),"
        " R.resultWords({status: 'lost', est: {delta: -0.01}}), R.resultWords({status: 'duplicate'}),"
        " R.resultWords({status: 'not_trained'}), R.resultWords({status: 'null_update'}),"
        " R.resultWords({status: 'lost', anchor_check: 'vetoed', est: {delta: 0.01}}),"
        " R.resultWords({status: 'lost', reason: 'another LoRA had a higher delta', est: {delta: 0.01}}),"
        " R.resultWords({status: null}), R.resultWords(null), R.fateWords(null), R.fateWords({})]", CORE)
    assert cases == ["crowned", "under the bar", "lost", "duplicate", "not trained", "update too small to count",
                     "failed the easy check", "beaten by the crown", "not scored", "", "", ""]


# ---------------------------------------------------------------------------------------------------------------
# the outcome of a round


def test_every_round_has_one_outcome_in_the_same_words(core, dumped):
    """roundNews' headline is the outcome line and a stop; the fate words are the outcome's; held / no decision / crowned."""
    for r in _window(core):
        n = str(r["round"])
        o = dumped["outcomes"][n]
        assert dumped["rounds"][n]["headline"] == o["line"] + ".", (n, o)
        assert o["round"] == r["round"] and o["state"] == dumped["rounds"][n]["tone"]
        if r["outcome"] == "no_decision":
            assert (o["kind"], o["line"], o["winnerUid"]) == ("no_decision", "No decision", None), o
        elif _crowned(r):
            assert o["short"] == {"crown": f"Crowned uid {r['winner_uid']}", "fate": dumped["fates"][n]}, o
            assert o["winnerUid"] == r["winner_uid"] and o["short"]["fate"], o
            assert [f["label"] for f in o["facts"]][:1] == ["Crown"], o
        else:
            assert (o["kind"], o["line"], o["short"]["fate"]) == ("held", "Defending model held", ""), o
    assert dumped["outcome"] == dumped["outcomes"][str(_latest(core))]


def test_outcomes_of_real_rounds(core, dumped):
    rows = {r["round"]: r for r in _window(core)}
    outs = dumped["outcomes"]
    retest_bar = core["meta"].get("retest_bar", 0.5)
    if 185 in rows and not _crowned(rows[185]) and rows[185]["outcome"] != "no_decision":
        o = outs["185"]
        mine = [e for e in core["entries"] if e["round"] == 185 and e.get("z") is not None]
        best = max(mine, key=lambda e: e["z"])
        total = len([e for e in core["entries"] if e["round"] == 185])
        assert (o["kind"], o["line"], o["state"]) == ("held", "Defending model held", "ok"), o
        assert o["facts"] == [{"label": "Best entry", "entry": [185, best["uid"]],
                               "text": f"uid {best['uid']} · signal {_z(best['z'])} against a bar of {_bar(core, 185):g} · {len(mine)} of {total} entries scored"}]
    if 183 in rows and rows[183].get("crown_fate") == "failed_retest":
        r = rows[183]
        o = outs["183"]
        rr = next(x["round"] for x in rows.values() if (x.get("retest") or {}).get("crown_round") == 183)
        assert (o["kind"], o["line"], o["state"]) == ("failed_retest", f"Crowned uid {r['winner_uid']}: failed retest", "ok"), o
        assert o["short"] == {"crown": f"Crowned uid {r['winner_uid']}", "fate": "failed retest"}
        assert o["facts"] == [
            {"label": "Crown", "text": f"{_signed(r['crown']['delta'])} points · signal {_z(r['crown']['z'])} against a bar of "
                                       f"{_bar(core, 183):g} · best of {len(r['z_values'])} entries"},
            {"label": "Retest", "round": rr, "text": f"round {rr} · {_signed(r['crown_retest']['delta'])} points · signal "
                                                     f"{_z(r['crown_retest']['z'])} against a bar of {retest_bar:g} · not merged"},
        ], o
        if r["winner_uid"] == 702:  # the outcome sentence of a crowned round
            assert o["facts"][0]["text"] == "+1.9 points · signal 1.82 against a bar of 1.5 · best of 5 entries"
            assert o["facts"][1]["text"] == f"round 184 · {MINUS}1.2 points · signal {MINUS}1.41 against a bar of 0.5 · not merged"
    if 175 in rows and rows[175].get("crown_fate") == "passed_merged":
        o = outs["175"]
        assert (o["kind"], o["line"]) == ("passed_merged", f"Crowned uid {rows[175]['winner_uid']}: passed retest, merged"), o
    if 173 in rows and rows[173].get("crown_fate") == "merged_failed_retest":
        o = outs["173"]
        assert (o["kind"], o["line"]) == ("merged_failed_retest", f"Crowned uid {rows[173]['winner_uid']}: merged, then failed retest")
        assert _fact(o, "Retest")["text"].endswith(" · merged when crowned, before the retest"), o
    if 163 in rows and rows[163].get("crown_fate") == "reverted":
        o = outs["163"]
        r = rows[163]
        assert (o["kind"], o["line"], o["state"]) == ("reverted", f"Crowned uid {r['winner_uid']}: reverted by hand", "alarm"), o
        assert _fact(o, "Crown")["text"] == f"{_signed(r['crown']['delta'])} points · signal {_z(r['crown']['z'])} against a bar of {_bar(core, 163):g} · the only entry"
        assert _fact(o, "Retest") == {"label": "Retest", "text": "round 164 · no decision", "round": 164}, o
        mark = next((m for m in core["markers"] if m["round"] > 163 and re.search("reverted by hand", m["label"], re.I)), None)
        if mark:
            assert _fact(o, "After") == {"label": "After", "text": f"merged, then reverted by hand before round {mark['round']}", "round": mark["round"]}
    if 167 in rows and rows[167]["outcome"] == "no_decision":
        o = outs["167"]
        assert (o["kind"], o["line"], o["short"]) == ("no_decision", "No decision", {"crown": "No decision", "fate": ""})
        assert o["facts"] == [{"label": "Why", "text": "Scoring could not finish because of an infrastructure failure."}]


def test_outcomes_of_rarer_shapes(core, tmp_path):
    """A retest whose result has no numbers, and a crown whose retest gave no decision (no such round in the data)."""
    rows = {r["round"]: r for r in _window(core)}
    ran = {r["retest"]["crown_round"]: r["round"] for r in rows.values() if r.get("retest")}
    c = max(n for n in rows if _crowned(rows[n]) and n in ran and rows[n].get("crown_fate") == "failed_retest")
    rr, uid = ran[c], rows[c]["winner_uid"]
    sim = copy.deepcopy(core)
    srows = {r["round"]: r for r in sim["rounds"]}
    srows[c]["crown_retest"], srows[rr]["retest"]["est"] = None, None
    d = _dump(sim, tmp_path, "bare.json", rounds=(c, rr))
    _check_wording(d)
    assert _fact(d["outcomes"][str(c)], "Retest") == {"label": "Retest", "text": f"round {rr} · failed · not merged", "round": rr}
    assert f"Round {c}{AP}s crown failed its retest, so it was not merged." in d["rounds"][str(rr)]["deck"], d["rounds"][str(rr)]
    srows[c].update(crown_fate="no_decision", crown_status="no_decision")
    srows[rr]["retest"]["status"] = "no_decision"
    d = _dump(sim, tmp_path, "nodec.json", rounds=(c, rr))
    _check_wording(d)
    o = d["outcomes"][str(c)]
    assert (o["kind"], o["line"], o["short"]["fate"]) == ("retest_no_decision", f"Crowned uid {uid}: retest gave no decision", "retest gave no decision"), o
    assert _fact(o, "Retest") == {"label": "Retest", "text": f"round {rr} · no decision", "round": rr}
    assert d["rounds"][str(c)]["headline"] == o["line"] + "." and d["fates"][str(c)] == "retest gave no decision"
    assert f"Round {c}{AP}s crown gained " in d["rounds"][str(rr)]["deck"] and "its retest gave no decision" in d["rounds"][str(rr)]["deck"]


def test_the_deck_says_nothing_the_facts_say(core, dumped):
    """The crown's numbers, its retest, the best entry's signal and the reason for no decision live in the facts rows."""
    for r in _window(core):
        deck = dumped["rounds"][str(r["round"])]["deck"]
        assert " scored " not in deck and "on retest and was" not in deck and "It was merged" not in deck, (r["round"], deck)
        assert not deck.startswith(("The best of", "The only entry")) and not re.search(r"uid \d+ (scored|cleared)", deck), deck
        if r["outcome"] == "no_decision":
            assert "infrastructure failure" not in deck and "The operator ended" not in deck, deck


def test_latest_round_wording(core, dumped):
    """The round's words, built from core.json in Python: they hold whichever round is the latest."""
    L = _latest(core)
    row = _row(core, L)
    news = dumped["roundNews"]
    if row["outcome"] == "no_decision":
        assert news["headline"] == "No decision.", news
    elif _crowned(row):
        assert news["headline"] == f"Crowned uid {row['winner_uid']}: {FATE[row.get('crown_fate') or 'retest_pending']}.", news
    else:
        assert news["headline"] == "Defending model held.", news
    rt = row.get("retest") or {}
    if rt.get("crown_round") is not None and rt.get("status") in ("paid", "unpaid"):
        assert f"Round {rt['crown_round']}{AP}s crown " in news["deck"], news
    sw = _swap(core, row)
    if sw:
        assert _swap_sentence(sw) in _sentences(news["deck"]), (news["deck"], _swap_sentence(sw))
    else:
        assert "Before this round" not in news["deck"], news["deck"]
    assert len(_sentences(news["deck"])) <= 3


def test_latest_round_crowned_and_not_retested(core, tmp_path):
    L = _latest(core)
    crowns = [r["round"] for r in _window(core) if r.get("crown") and r["round"] < L]
    sim = _truncate(core, crowns[-1] + 1)  # the latest crown becomes the latest round, its retest not run yet
    d = _dump(sim, tmp_path)
    _check_wording(d)
    news = d["roundNews"]
    uid = _row(sim, crowns[-1])["winner_uid"]
    assert news["round"] == crowns[-1]
    assert news["headline"] == f"Crowned uid {uid}: retest pending.", news
    o = d["outcome"]
    assert (o["kind"], o["short"]) == ("retest_pending", {"crown": f"Crowned uid {uid}", "fate": "retest pending"}), o
    assert [f["label"] for f in o["facts"]] == ["Crown", "Retest"] and _fact(o, "Retest") == {"label": "Retest", "text": "runs in the next round"}
    assert "retested" not in news["deck"], news
    assert d["boardRows"]["crowns"]["reading"].endswith("retest pending")


def _p(v: float, d: int) -> str:
    """A share as the page writes it: 0.2391 -> "23.9%"."""
    return f"{v * 100:.{d}f}%".replace("-", MINUS)


def _pts(f: float) -> str:
    """Points without a sign: 0.0193 -> "1.9"."""
    return f"{abs(f * 100):.1f}"


def _swap(core: dict, row: dict) -> dict | None:
    """The swap of a round as readings.js swapOf sees it: at least 2% of the pool taken out, for any reason."""
    pool = row.get("pool") or {}
    by = pool.get("retired_by_reason") or {}
    out = sum(v for v in by.values() if isinstance(v, (int, float)))
    size = pool.get("active_size") or sum((pool.get("mix") or {}).values())
    if not size or out / size < 0.02:
        return None
    admitted = pool.get("admitted") or 0
    back = min(pool.get("recycled") or 0, admitted)
    prev = next((r for r in core["rounds"] if r["round"] == row["round"] - 1), None)
    move = row["headline_pass"] - prev["headline_pass"] if prev and prev.get("headline_pass") is not None and row.get("headline_pass") is not None else None
    return {"round": row["round"], "out": out, "broken": by.get("withdrawn", 0), "retired": by.get("high", 0) + by.get("low", 0),
            "easy": by.get("high", 0), "hard": by.get("low", 0), "rotated": by.get("displaced", 0), "back": back,
            "fresh": admitted - back, "move": move}


def _swap_sentence(sw: dict) -> str:
    """The deck's sentence about a swap, built from the data the way the page words it."""
    if sw["broken"] > 0 and sw["broken"] >= sw["retired"] and sw["broken"] >= sw["rotated"]:
        out = f"{sw['broken']:,} broken {'question was' if sw['broken'] == 1 else 'questions were'} removed"
    elif sw["retired"] > 0 and sw["retired"] >= sw["rotated"]:
        why = "too easy or too hard" if sw["easy"] and sw["hard"] else "too easy" if sw["easy"] else "too hard"
        out = f"{sw['retired']:,} {'question was' if sw['retired'] == 1 else 'questions were'} retired as {why}"
    else:
        out = f"{sw['out']:,} {'question was' if sw['out'] == 1 else 'questions were'} rotated out"
    came = [x for x in (f"{sw['back']:,} retired {'one' if sw['back'] == 1 else 'ones'} returned" if sw["back"] else "",
                        f"{sw['fresh']:,} new {'one' if sw['fresh'] == 1 else 'ones'} entered" if sw["fresh"] else "") if x]
    parts = [out, *(came or ["none came in"])]
    told = parts[0] if len(parts) == 1 else f"{', '.join(parts[:-1])} and {parts[-1]}"
    moved = ""
    if sw["move"] is not None:
        d = round(sw["move"] * 100, 1)
        moved = "; the pass rate on all questions held steady" if d == 0 else \
            f"; the pass rate on all questions {'rose' if d > 0 else 'fell'} {_pts(sw['move'])} points with it"
    return f"Before this round {told}{moved}."


def _swap_detail(core: dict) -> str:
    """The last sentence of the pass-rate problem: the latest swap of the last 10 rounds, or "" without one."""
    L = _latest(core)
    recent = [sw for r in _window(core) if (sw := _swap(core, r)) and sw["round"] > L - 10 and sw["move"] is not None]
    if not recent or round(recent[-1]["move"] * 100, 1) == 0:
        return ""
    sw = recent[-1]
    return f"The swap in round {sw['round']} alone moved it {'down ' if sw['move'] < 0 else ''}{_pts(sw['move'])} points."


def test_answers_and_rows_follow_the_data(core, dumped):
    """Readings of the latest round, each built from core.json in Python."""
    L = _latest(core)
    row = _row(core, L)
    answers = {a["id"]: a for a in dumped["answers"]}
    mine = [e for e in core["entries"] if e["round"] == L and e.get("drift") is not None]
    drifts = [e["drift"] for e in mine] + ([row["top_drift"]] if row.get("top_drift") is not None else [])
    if drifts:
        assert answers["gaming"]["support"].startswith(f"Largest drift this round {max(drifts):.3f}; the cap is 0.25."), answers["gaming"]
        assert dumped["boardRows"]["drift"]["reading"] == f"{max(drifts):.3f}"
    in_pool = next((r["pool"]["broken_share_test"]["value"] for r in reversed(_window(core)) if (r.get("pool") or {}).get("broken_share_test")), None)
    if in_pool is not None and dumped["brokenReading"] and abs(in_pool - dumped["brokenReading"]["value"]) > 1e-9:
        assert f"About {_share(in_pool)} " not in answers["test"]["answer"], "never the share among audited questions still in the pool"
    assert answers["running"]["support"].startswith(f"{row['seats']} of 6 seats in round {L}"), answers["running"]
    rows = dumped["boardRows"]
    assert rows["seats"]["reading"] == f"{row['seats']} of 6"
    like = next(r["core_pass"]["value"] for r in reversed(_window(core)) if r.get("core_pass"))
    assert rows["passRate"]["reading"] == _p(like, 1)
    trained = next(r["trained_share_of_test"] for r in reversed(_window(core)) if r.get("trained_share_of_test") is not None)
    assert rows["trained"]["reading"] == _p(trained, 1)
    swapped = next(sum((r["pool"].get("retired_by_reason") or {}).values()) for r in reversed(_window(core)) if r.get("pool"))
    assert rows["swapped"]["reading"] == f"{swapped:,}"
    last_b = max((b for b in core["batches"] if b["round"] <= L), key=lambda b: b["round"])
    assert rows["keys"]["reading"] == _p(last_b["key_exposure_test"], 1)
    assert rows["keys"]["context"].startswith(f"of round {last_b['round']}{AP}s test")
    assert rows["copied"]["reading"] == _p(last_b["recite_share"], 1)
    assert rows["drift"]["context"].endswith(f"How far an entry{AP}s answers moved from the defending model{AP}s.")
    fo = (core.get("judge") or {}).get("form_overall") or {}
    if (fo.get("checked") or 0) > 0 and rows["grader"]["round"] is not None:  # the judges' pooled sample, as an estimate
        share = lambda v: f"{v * 100:.1f}%" if 0.0005 <= v < 0.0095 else f"{v * 100:.0f}%"  # noqa: E731
        ws = fo["wrong_share"]
        if fo["wrong"] > 0:
            assert rows["grader"]["context"].endswith(f"form: about {share(ws['value'])} are wrong answers ({share(ws['lo'])} to {share(ws['hi'])})."), rows["grader"]
        assert rows["grader"]["tone"] == "ok" or (next(t for t in core["tripwires"] if t["id"] == "grader") or {}).get("changed_recently")
        assert "The grader passed" not in answers["test"]["support"], answers["test"]
    problems = {p["id"]: p for p in dumped["problems"]}
    if "headline" in problems:
        hp = problems["headline"]
        assert hp["statement"] == "The pass rate on all questions moves with the pool, not the model.", hp
        detail = _swap_detail(core)
        if detail:
            assert hp["detail"].endswith(detail), (hp["detail"], detail)
        else:
            assert "The swap in round" not in hp["detail"], hp


def test_swaps_follow_the_data(core):
    """Every round that took at least 2% of the pool out, and nothing else, is a swap."""
    got = _node_eval("R.swaps(core)", CORE)
    want = [sw for r in _window(core) if (sw := _swap(core, r))]
    assert [x["round"] for x in got] == [x["round"] for x in want]
    for g, w in zip(got, want):
        for k in ("out", "broken", "retired", "rotated", "back", "fresh"):
            assert g[k] == w[k], (g["round"], k)
        assert (g["move"] is None) == (w["move"] is None)
        if w["move"] is not None:
            assert g["move"] == pytest.approx(w["move"], abs=1e-12)


def test_every_era_leaves_out_the_same_rounds(core, dumped):
    """luck().leftOut is the pipeline's rule: the rounds left out of an era's entries reproduce its count."""
    left = set(dumped["luck"]["leftOut"])
    assert left == {r["round"] for r in _window(core) if r.get("crown_fate") == "reverted"}
    rows = {r["round"]: r for r in core["rounds"]}
    for era in core["z_eras"]:
        n = sum(len(rows[k].get("z_values") or []) for k in rows if era["first_round"] <= k <= era["last_round"] and k not in left)
        assert n == era["entries"], (era["label"], n, era["entries"])


# ---------------------------------------------------------------------------------------------------------------
# key checks: where the model disagrees with the key


def _ruling_list(v: dict | None) -> str:
    if not v:
        return "pending"
    if v["key_ruling"] == "key_right":
        return "blind"
    if v["status"] == "agreed" and v["key_ruling"] in ("key_wrong", "unclear"):
        return "wrong" if v["key_ruling"] == "key_wrong" else "unclear"
    return "unsettled"


def _plural(n: int, one: str) -> str:
    return f"{n:,} {one if n == 1 else one + 's'}"


def _key_words(w: int, u: int, m: int) -> tuple[tuple[str, str] | None, str]:
    """The suspect-keys problem (statement, detail) and the key sentence of "Can the test be trusted?", in Python."""
    if w + u:
        kinds = ", ".join(x for x in (f"{w:,} {'has' if w == 1 else 'have'} a wrong answer key" if w else "",
                                      f"{u:,} {'is' if u == 1 else 'are'} unclear as written" if u else "") if x)
        more = f" {m:,} more whose key no model has reached {'is' if m == 1 else 'are'} not checked yet." if m else ""
        found = " and ".join(x for x in (_plural(w, "wrong key") if w else "", _plural(u, "unclear question") if u else "") if x)
        return ((f"{_plural(w + u, 'question')} in use {'needs' if w + u == 1 else 'need'} fixing or removing.",
                 f"Both judges agree: {kinds}.{more}"), f"{found} confirmed and still in use.")
    if m:
        detail = "No model has reached the key in these rounds. Not checked yet." if m == 1 else \
            "No model has reached these keys in these rounds. Not checked yet."
        return (f"{_plural(m, 'answer key')} in use may be wrong.", detail), f"{_plural(m, 'answer key')} in use may be wrong."
    return None, ""


KEY_FAULTS = {"wrong_key", "both_wrong", "partial_key", "ill_posed", "multiple_answers", "needs_figure"}  # history.py's two sets


def _latest_rulings(verdicts: list[dict], keep=lambda v: True) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for v in verdicts or []:
        if isinstance(v.get("qid"), str) and v["qid"] and keep(v) and (v["qid"] not in out or v.get("judged_at", 0) > out[v["qid"]].get("judged_at", 0)):
            out[v["qid"]] = v
    return out


def _agreed_faults(core: dict) -> dict[str, tuple[dict, str]]:
    """qid -> (ruling, "audit" | "screen"): the newest ruling of each question that both judges agree finds a wrong key or an
    unclear question, in the rolling audit (every day's faults and the window's) or the check of the classifier's screen."""
    judge = core.get("judge") or {}
    out: dict[str, tuple[dict, str]] = {}
    for key, source in (("audit_faults", "audit"), ("audit_recent", "audit"), ("screen_checks", "screen")):
        for v in judge.get(key) or []:
            if not (isinstance(v.get("qid"), str) and v["qid"] and v.get("status") == "agreed" and v.get("verdict") in KEY_FAULTS):
                continue
            if v["qid"] not in out or v.get("judged_at", 0) > out[v["qid"]][0].get("judged_at", 0):
                out[v["qid"]] = (v, source)
    return out


def _key_rulings(core: dict) -> dict[str, dict]:
    """The ruling keyChecks uses for each question: the latest suspect ruling, else the newest agreed fault of the rolling audit
    or of the check of the classifier's screen (the set the pipeline's key history counts)."""
    rulings = _latest_rulings((core.get("judge") or {}).get("suspects"))
    for q, (v, _) in _agreed_faults(core).items():
        rulings.setdefault(q, v)
    return rulings


def _controlled(core: dict, **lists) -> dict:
    """A copy whose judges' lists are exactly `lists` (every list keyChecks reads; those not given are empty), so a case holds
    on any well-formed summary."""
    sim = copy.deepcopy(core)
    sim["judge"] = copy.deepcopy(core.get("judge") or {})
    for key in ("suspects", "audit_recent", "audit_faults", "screen_checks"):
        sim["judge"][key] = lists.get(key, [])
    return sim


def _expected_key_rows(core: dict) -> list[dict]:
    """The rows keyChecks must list, built in Python: every consensus row with its own state, then every ruled question that
    is not among them (a suspect ruling, or a fault the rolling audit found) with its state from core.question_states (None
    when the map does not know it)."""
    cw = core.get("consensus_wrong") or []
    rulings = _key_rulings(core)
    states = core.get("question_states") or {}
    listed = {r["qid"] for r in cw}
    rows = [{"qid": r["qid"], "state": r["state"], "list": _ruling_list(rulings.get(r["qid"])),
             "never": r.get("reach_rounds", 0) > 0 and not r.get("key_reached")} for r in cw]
    rows += [{"qid": q, "state": states.get(q), "list": _ruling_list(v), "never": False} for q, v in rulings.items() if q not in listed]
    return rows


def test_key_checks_on_the_real_data(core, dumped):
    """Lists, counts, order and words, from core.json in Python (the numbers move with the data: none is pinned)."""
    k = dumped["keyChecks"]
    cw = core["consensus_wrong"]
    want_rows = _expected_key_rows(core)
    in_use = [r for r in want_rows if r["state"] == "in use"]
    assert k["known"] == any(r.get("reach_rounds", 0) > 0 for r in cw)
    assert k["rulings"] == bool(_key_rulings(core)) and k["inUse"] == len(in_use)
    assert sorted(r["qid"] for r in k["rows"]) == sorted(r["qid"] for r in want_rows)
    got_state = {r["qid"]: (r["state"], r["inUse"]) for r in k["rows"]}
    for r in want_rows:
        assert got_state[r["qid"]] == (r["state"], r["state"] == "in use"), r
        assert dumped["questionStates"][r["qid"]] == r["state"], r
    for lid in KEY_LISTS:
        want = sorted(r["qid"] for r in in_use if r["list"] == lid)
        assert sorted(r["qid"] for r in k[lid] if r["inUse"]) == want, lid
        assert k["counts"][lid] == len(want), lid
        flags = [r["inUse"] for r in k[lid]]
        assert flags == sorted(flags, reverse=True), f"{lid}: rows in use come first"
    never = [r for r in in_use if r["list"] == "pending" and r["never"]]
    assert k["counts"]["pendingNeverReached"] == len(never)
    assert k["plausible"] == k["counts"]["wrong"] + k["counts"]["unclear"] + len(never)
    if k["known"]:  # least reached first among the unchecked rows in use
        used = [r for r in k["pending"] if r["inUse"]]
        ranks = [(0 if not r["reach"]["reached"] else 1, r["reach"]["share"] if r["reach"]["share"] is not None else 9) for r in used]
        assert ranks == sorted(ranks), "pending: never reached first, then least reached"
    for r in k["rows"]:
        assert r["reach"]["known"] == (r.get("reach_rounds", 0) > 0)
        if r["reach"]["known"]:
            assert r["reach"]["passes"] == r["reach_passes"] and r["reach"]["tries"] == r["reach_tries"]
            assert r["reach"]["reached"] == r["key_reached"]
    blind = [r["share"] for r in k["blind"] if r["inUse"] and r["share"] is not None]
    assert blind == sorted(blind, reverse=True), "blind spots: surest first"
    problem_words, sentence = _key_words(k["counts"]["wrong"], k["counts"]["unclear"], len(never))
    problem = next((p for p in dumped["problems"] if p["id"] == "suspect-keys"), None)
    assert (problem and (problem["statement"], problem["detail"])) == (problem_words or None), problem
    sup = next(a for a in dumped["answers"] if a["id"] == "test")["support"]
    if sentence:
        assert sentence in sup, (sentence, sup)
    else:
        assert "answer key" not in sup and "wrong key" not in sup, sup


def _reach(row: dict, passes: int) -> None:
    row.update(key_reached=passes > 0, reach_passes=passes, reach_tries=max(row.get("reach_tries") or 0, 20), reach_rounds=max(row.get("reach_rounds") or 0, 3))


def _ruled_core(core: dict) -> tuple[dict, dict[str, list[str]]]:
    """A copy with rulings that fill every list, a single judge's "key wrong", a ruling from the model's failures, and
    two never-reached keys left unchecked. Returns the copy and the question ids by list (in use first)."""
    sim = copy.deepcopy(core)
    use = [r for r in sim["consensus_wrong"] if r["state"] == "in use"]
    gone = [r for r in sim["consensus_wrong"] if r["state"] != "in use"]
    for r in use:
        _reach(r, max(r.get("reach_passes") or 0, 1))
    t = 1_800_000_000
    plan = [  # (row, verdict, key_ruling, status, judged_at)
        (use[0], "wrong_key", "key_wrong", "agreed", t + 10), (use[1], "both_wrong", "key_wrong", "agreed", t + 30),
        (gone[0], "wrong_key", "key_wrong", "agreed", t + 50),
        (use[2], "ill_posed", "unclear", "agreed", t + 5), (use[3], "needs_figure", "unclear", "agreed", t + 6),
        (use[4], "multiple_answers", "unclear", "agreed", t + 7),
        (use[5], "disputed", "unclear", "disputed", t + 1), (use[6], "disputed", "unclear", "disputed", t + 2),
        (use[7], "wrong_key", "key_wrong", "single", t + 3),
        (use[8], "model_wrong", "key_right", "single", t), (use[9], "key_ok", "key_right", "single", t),
        (use[10], "model_wrong", "key_right", "agreed", t),
    ]
    sim["judge"] = copy.deepcopy(core.get("judge") or {})
    for key in ("audit_recent", "audit_faults", "screen_checks"):  # only the planned suspect rulings (the others: their own tests)
        sim["judge"][key] = []
    sim["question_states"] = {}
    sim["judge"]["suspects"] = [_verdict(r["qid"], v, kr, st, at) for r, v, kr, st, at in plan]
    sim["judge"]["suspects"].append(_verdict("gen:999999", "wrong_key", "key_wrong", "agreed", t + 99, origin="failure", consensus="12"))
    for r in (use[11], use[12]):  # unchecked, and no model has ever reached the key
        _reach(r, 0)
    for r in (use[0], use[2]):  # a wrong key no model reached stays a wrong key
        _reach(r, 0)
    want = {"wrong": [use[1]["qid"], use[0]["qid"], "gen:999999", gone[0]["qid"]], "unclear": [use[4]["qid"], use[3]["qid"], use[2]["qid"]],
            "unsettled": [use[7]["qid"], use[6]["qid"], use[5]["qid"]], "never": [use[11]["qid"], use[12]["qid"]],
            "blind": [use[8]["qid"], use[9]["qid"], use[10]["qid"]]}
    return sim, want


def test_key_checks_take_audit_faults(core, tmp_path):
    """The rolling audit's rulings that both judges agree find a wrong key or an unclear question are rows of keyChecks (origin
    "audit", state from core.question_states), the set the pipeline's key history counts; a suspect ruling on the same question
    wins; an audit ruling that is not agreed, or finds the question sound, adds no row."""
    sim = copy.deepcopy(core)
    use = [r for r in sim["consensus_wrong"] if r["state"] == "in use"]
    t = 1_800_000_000

    def audit(qid, verdict, key_ruling, status, at):
        return {**_verdict(qid, verdict, key_ruling, status, at), "task": "audit", "round": 185}

    sim["question_states"] = {**(sim.get("question_states") or {}), "aud:1": "in use", "aud:2": "withdrawn", "aud:3": "in use",
                              "aud:4": "in use"}
    sim = _controlled(sim, suspects=[_verdict(use[0]["qid"], "model_wrong", "key_right", "single", t)])
    sim["judge"]["audit_recent"] = [
        audit("aud:1", "wrong_key", "key_wrong", "agreed", t + 1),  # a wrong key, in use
        audit("aud:2", "ill_posed", "unclear", "agreed", t + 2),  # an unclear question, gone from the pool
        audit("aud:3", "disputed", "unclear", "disputed", t + 3),  # not agreed: no row
        audit("aud:4", "ok", "key_right", "single", t + 4),  # sound: no row
        audit(use[0]["qid"], "wrong_key", "key_wrong", "agreed", t + 5),  # the suspect ruling on this question wins
        audit(use[1]["qid"], "needs_figure", "unclear", "agreed", t + 6),  # a consensus row with no suspect ruling takes it
    ]
    d = _dump(sim, tmp_path)
    _check_wording(d)
    k = d["keyChecks"]
    rows = {r["qid"]: r for r in k["rows"]}
    assert (rows["aud:1"]["origin"], rows["aud:1"]["list"], rows["aud:1"]["state"], rows["aud:1"]["inUse"]) == ("audit", "wrong", "in use", True)
    assert (rows["aud:2"]["origin"], rows["aud:2"]["list"], rows["aud:2"]["state"], rows["aud:2"]["inUse"]) == ("audit", "unclear", "withdrawn", False)
    assert "aud:3" not in rows and "aud:4" not in rows
    assert (rows[use[0]["qid"]]["list"], rows[use[0]["qid"]]["origin"]) == ("blind", "consensus"), "the suspect ruling wins"
    assert (rows[use[1]["qid"]]["list"], rows[use[1]["qid"]]["origin"]) == ("unclear", "consensus")
    assert (k["counts"]["wrong"], k["counts"]["unclear"]) == (1, 1), k["counts"]


def test_key_checks_take_audit_faults_of_every_day(core, tmp_path):
    """judge.audit_faults (every day's agreed audit faults) and judge.audit_recent (the window's) both give rows: a fault older
    than the window is still counted; with audit_faults absent (an older build) the window's faults count as before; a suspect
    ruling still wins."""
    t = 1_800_000_000
    use = [r for r in core["consensus_wrong"] if r["state"] == "in use"]

    def audit(qid, verdict, key_ruling, status, at):
        return {**_verdict(qid, verdict, key_ruling, status, at), "task": "audit", "round": 150}

    def sim_with(**parts):
        sim = copy.deepcopy(core)
        sim["question_states"] = {**(sim.get("question_states") or {}), "old:1": "in use", "win:1": "in use", "old:2": "withdrawn"}
        sim = _controlled(sim, suspects=[_verdict(use[0]["qid"], "model_wrong", "key_right", "single", t)])
        sim["judge"].pop("audit_faults", None)  # absent, as in an older build, unless `parts` sets it
        sim["judge"].update(parts)
        return sim

    old = audit("old:1", "wrong_key", "key_wrong", "agreed", t - 60 * 86400)  # 60 days ago: not in the window's list
    gone = audit("old:2", "ill_posed", "unclear", "agreed", t - 50 * 86400)
    win = audit("win:1", "partial_key", "key_wrong", "agreed", t)
    wins = audit(use[0]["qid"], "wrong_key", "key_wrong", "agreed", t + 1)  # the suspect ruling on this question wins
    present = _dump(sim_with(audit_faults=[old, gone, win, wins], audit_recent=[win]), tmp_path, "present.json")["keyChecks"]
    rows = {r["qid"]: r for r in present["rows"]}
    assert (rows["old:1"]["origin"], rows["old:1"]["list"], rows["old:1"]["inUse"]) == ("audit", "wrong", True), "a fault older than the window"
    assert (rows["old:2"]["list"], rows["old:2"]["inUse"]) == ("unclear", False)
    assert rows["win:1"]["list"] == "wrong" and rows[use[0]["qid"]]["list"] == "blind"
    assert present["counts"]["wrong"] == 2, present["counts"]
    absent = _dump(sim_with(audit_recent=[win]), tmp_path, "absent.json")["keyChecks"]
    assert [r["qid"] for r in absent["rows"] if r["origin"] == "audit"] == ["win:1"], "without audit_faults, the window's faults"
    empty = _dump(sim_with(audit_faults=[], audit_recent=[win]), tmp_path, "empty.json")["keyChecks"]
    assert [r["qid"] for r in empty["rows"] if r["origin"] == "audit"] == ["win:1"], "an empty audit_faults loses no window fault"


def test_key_checks_take_screen_faults(core, tmp_path):
    """The check of the classifier's screen: a ruling both judges agree finds a wrong key or an unclear question is a row (origin
    "screen"); a question with an audit fault too takes the newer ruling; a suspect ruling still wins; a disputed or sound
    check adds no row."""
    t = 1_800_000_000
    use = [r for r in core["consensus_wrong"] if r["state"] == "in use"]

    def ruled(qid, verdict, key_ruling, status, at, task="audit"):
        return {**_verdict(qid, verdict, key_ruling, status, at), "task": task, "round": 0 if task == "audit" else None}

    sim = copy.deepcopy(core)
    sim["question_states"] = {**(sim.get("question_states") or {}), **{f"scr:{i}": "in use" for i in range(1, 6)}}
    sim = _controlled(
        sim,
        suspects=[_verdict(use[0]["qid"], "model_wrong", "key_right", "single", t, task="suspect")],
        audit_faults=[ruled("scr:3", "wrong_key", "key_wrong", "agreed", t + 1)],
        screen_checks=[
            ruled("scr:1", "wrong_key", "key_wrong", "agreed", t + 2),  # a wrong key, found by the screen's check
            ruled("scr:2", "ill_posed", "unclear", "agreed", t + 3),  # an unclear question
            ruled("scr:3", "needs_figure", "unclear", "agreed", t + 4),  # newer than the audit's ruling on scr:3: this one
            ruled("scr:4", "disputed", "unclear", "disputed", t + 5),  # not agreed: no row
            ruled("scr:5", "ok", "key_right", "single", t + 6),  # sound: no row
            ruled(use[0]["qid"], "wrong_key", "key_wrong", "agreed", t + 7),  # the suspect ruling wins
        ],
    )
    k = _dump(sim, tmp_path)["keyChecks"]
    rows = {r["qid"]: r for r in k["rows"]}
    assert (rows["scr:1"]["origin"], rows["scr:1"]["list"]) == ("screen", "wrong")
    assert (rows["scr:2"]["origin"], rows["scr:2"]["list"]) == ("screen", "unclear")
    assert (rows["scr:3"]["origin"], rows["scr:3"]["list"]) == ("screen", "unclear"), "the newer ruling decides"
    assert "scr:4" not in rows and "scr:5" not in rows
    assert (rows[use[0]["qid"]]["list"], rows[use[0]["qid"]]["origin"]) == ("blind", "consensus")
    assert (k["counts"]["wrong"], k["counts"]["unclear"]) == (1, 2), k["counts"]
    assert {q for q, r in rows.items() if r["origin"] in ("audit", "screen")} == {"scr:1", "scr:2", "scr:3"}
    assert sorted(_key_rulings(sim)) == sorted(q for q, r in rows.items() if r["ruling"]), "the Python mirror takes the same union"


def test_quality_over_time_readings(core, dumped, tmp_path):
    """brokenOverTime: one point per audit day, the latest window_days days of draws pooled, its last point equal to
    brokenReading exactly when that reading is the rolling audit's. keyHistory: the judges' history per day, its last point
    the page's own count (keyChecks), with a point added when the history's last day says otherwise."""

    def check(d, c):
        audit = (c.get("judge") or {}).get("audit") or {}
        days = sorted(audit.get("days") or [], key=lambda x: x["date"])
        series, br = d["brokenOverTime"], d["brokenReading"]
        assert [p["date"] for p in series] == [x["date"] for x in days]
        win = audit.get("window_days") or 30
        for i, p in enumerate(series):
            span = days[max(0, i - win + 1): i + 1]
            assert (p["n"], p["broken"]) == (sum(x["n"] for x in span), sum(x["broken"] for x in span)), p["date"]
            assert p["day"]["n"] == days[i]["n"]
        if br and br["source"] == "rolling":
            fields = ("value", "lo", "hi", "n", "broken")
            assert {f: series[-1][f] for f in fields} == {f: br[f] for f in fields}
            for g, x in br["byGroup"].items():
                assert {f: series[-1]["byGroup"][g][f] for f in fields} == {f: x[f] for f in fields}, g
        hist, k = d["keyHistory"], d["keyChecks"]
        if (c.get("judge") or {}).get("key_history"):
            end = hist[-1]
            assert end["now"] is True and sum(p["now"] for p in hist) == 1
            for kind in ("wrong", "unclear"):
                found = len(k[kind])
                assert end[kind] == {"found": found, "inUse": k["counts"][kind], "removed": found - k["counts"][kind]}, kind
        else:
            assert hist == []

    check(dumped, core)
    sim = copy.deepcopy(core)
    sim["judge"] = copy.deepcopy(core.get("judge") or {})
    day = {"date": "2026-11-28", "round": 185, "wrong_keys_found": 40, "wrong_keys_in_use": 25, "wrong_keys_removed": 15,
           "unclear_found": 10, "unclear_in_use": 3, "unclear_removed": 7}
    sim["judge"]["key_history"] = [day, {**day, "date": "2026-11-29", "round": 186, "wrong_keys_in_use": 30, "wrong_keys_removed": 10}]
    d = _dump(sim, tmp_path, "history.json")
    check(d, sim)
    assert [p["now"] for p in d["keyHistory"]] == [False, False, True], "the history's last day differs from now: a point is added"


def test_key_checks_with_rulings(core, tmp_path):
    sim, want = _ruled_core(core)
    d = _dump(sim, tmp_path)
    _check_wording(d)
    k = d["keyChecks"]
    assert k["rulings"] is True and k["known"] is True
    assert [r["qid"] for r in k["wrong"]] == want["wrong"], "wrong keys: rows in use first, then newest ruling first"
    assert [r["qid"] for r in k["unclear"]] == want["unclear"], "newest ruling first"
    assert [r["qid"] for r in k["unsettled"]] == want["unsettled"]
    assert set(r["qid"] for r in k["blind"]) == set(want["blind"])
    sure = {x["qid"]: x["share"] * x["n_rollouts"] for x in sim["consensus_wrong"]}
    assert [r["qid"] for r in k["pending"][:2]] == sorted(want["never"], key=lambda q: (-sure[q], q)), "never reached first"
    labels = {r["qid"]: r["label"] for r in k["rows"]}
    assert {labels[q] for q in want["wrong"]} == {"Wrong key"}
    assert [labels[q] for q in want["unclear"]] == ["Unclear question: several valid answers", "Unclear question: needs a figure", "Unclear question: ill-posed"]
    assert [labels[q] for q in want["unsettled"]] == ["One judge only: wrong key", "Judges disagree", "Judges disagree"]
    assert {labels[q] for q in want["blind"]} == {"Model blind spot: the key is right"}
    assert {labels[q] for q in want["never"]} == {"Not checked yet"}
    failure = next(r for r in k["rows"] if r["qid"] == "gen:999999")
    assert failure["origin"] == "failure" and failure["state"] is None and failure["inUse"] is False and failure["list"] == "wrong"
    assert failure["reach"]["known"] is False and failure["reach"]["reached"] is None and failure["consensus_answer"] == "12"
    assert k["counts"] == {"wrong": 2, "unclear": 3, "unsettled": 3, "pending": k["inUse"] - 11, "pendingReached": k["inUse"] - 13,
                           "pendingNeverReached": 2, "blind": 3}
    assert k["plausible"] == 2 + 3 + 2
    p = next(x for x in d["problems"] if x["id"] == "suspect-keys")
    assert (p["statement"], p["detail"], p["state"]) == (
        "5 questions in use need fixing or removing.",
        "Both judges agree: 2 have a wrong answer key, 3 are unclear as written. 2 more whose key no model has reached are not checked yet.",
        "open")
    sup = next(a for a in d["answers"] if a["id"] == "test")["support"]
    assert "2 wrong keys and 3 unclear questions confirmed and still in use." in sup, sup
    one = _node_eval("R.keyRuling(null)", tmp_path / "core.json")
    assert one == {"list": "pending", "label": "Not checked yet"}
    # the pool state of a question outside the list comes from core.question_states; a consensus row keeps its own state
    use0 = want["wrong"][1]
    sim["question_states"] = {"gen:999999": "in use", use0: "withdrawn"}
    d = _dump(sim, tmp_path, "states.json")
    _check_wording(d)
    k = d["keyChecks"]
    failure = next(r for r in k["rows"] if r["qid"] == "gen:999999")
    assert (failure["state"], failure["inUse"]) == ("in use", True)
    assert [r["qid"] for r in k["wrong"]] == ["gen:999999", *want["wrong"][:2], want["wrong"][3]], "in use first, newest ruling first"
    assert (k["counts"]["wrong"], k["plausible"]) == (3, 3 + 3 + 2)
    p = next(x for x in d["problems"] if x["id"] == "suspect-keys")
    assert (p["statement"], p["detail"]) == (
        "6 questions in use need fixing or removing.",
        "Both judges agree: 3 have a wrong answer key, 3 are unclear as written. 2 more whose key no model has reached are not checked yet.")
    gone_state = next(r["state"] for r in sim["consensus_wrong"] if r["qid"] == want["wrong"][3])
    got = _node_eval(f"[{json.dumps(['gen:999999', use0, want['wrong'][3], 'gen:0', ''])}.map((q) => R.questionState(core, q)), R.questionState(null, 'x')]",
                     tmp_path / "states.json")
    assert got == [["in use", "in use", gone_state, None, None], None], "the consensus row's state first, then the map"


def test_the_suspect_keys_problem_in_each_state(core, tmp_path):
    sim, _ = _ruled_core(core)
    t = 1_800_000_000

    def problem_and_support(name: str, suspects: list[dict], never: int, states: dict | None = None) -> tuple[dict | None, str]:
        s = copy.deepcopy(sim)
        s["judge"]["suspects"] = suspects
        s["question_states"] = states or {}
        use = [r for r in s["consensus_wrong"] if r["state"] == "in use"]
        for r in use:
            _reach(r, max(r.get("reach_passes") or 0, 1))
        for r in use[20:20 + never]:
            _reach(r, 0)
        d = _dump(s, tmp_path, name)
        _check_wording(d)
        return next((p for p in d["problems"] if p["id"] == "suspect-keys"), None), next(a for a in d["answers"] if a["id"] == "test")["support"]

    use = [r["qid"] for r in sim["consensus_wrong"] if r["state"] == "in use"]
    p, sup = problem_and_support("one.json", [_verdict(use[0], "wrong_key", "key_wrong", "agreed", t)], 1)
    assert (p["statement"], p["detail"]) == ("1 question in use needs fixing or removing.",
                                             "Both judges agree: 1 has a wrong answer key. 1 more whose key no model has reached is not checked yet.")
    assert "1 wrong key confirmed and still in use." in sup
    p, sup = problem_and_support("unclear.json", [_verdict(use[0], "ill_posed", "unclear", "agreed", t)], 0)
    assert (p["statement"], p["detail"]) == ("1 question in use needs fixing or removing.", "Both judges agree: 1 is unclear as written.")
    assert "1 unclear question confirmed and still in use." in sup
    p, sup = problem_and_support("never1.json", [], 1)
    assert (p["statement"], p["detail"]) == ("1 answer key in use may be wrong.", "No model has reached the key in these rounds. Not checked yet.")
    assert "1 answer key in use may be wrong." in sup
    p, sup = problem_and_support("never3.json", [], 3)
    assert (p["statement"], p["detail"]) == ("3 answer keys in use may be wrong.", "No model has reached these keys in these rounds. Not checked yet.")
    assert "3 answer keys in use may be wrong." in sup
    # every ruled row is a blind spot (or the judges disagree): nothing to count, no item, no sentence
    blind = [_verdict(q, "model_wrong", "key_right", "single", t) for q in use[:6]] + [_verdict(use[6], "disputed", "unclear", "disputed", t)]
    p, sup = problem_and_support("blind.json", blind, 0)
    assert p is None and "answer key" not in sup and "wrong key" not in sup and "unclear question" not in sup, (p, sup)
    # the sizes the judges reach on the real pool, both origins counted: 13 + 14 wrong keys and 3 + 2 unclear questions in
    # use; rulings from the model's failures whose question has left the pool, or whose state is not known, do not count
    rulings = [_verdict(q, "wrong_key", "key_wrong", "agreed", t + i) for i, q in enumerate(use[:13])]
    rulings += [_verdict(q, "ill_posed", "unclear", "agreed", t + 20 + i) for i, q in enumerate(use[13:16])]
    fails = [f"gen:9{i:05d}" for i in range(20)]
    rulings += [_verdict(q, "wrong_key", "key_wrong", "agreed", t + 40 + i, origin="failure") for i, q in enumerate(fails[:16])]
    rulings += [_verdict(q, "needs_figure", "unclear", "agreed", t + 60 + i, origin="failure") for i, q in enumerate(fails[16:19])]
    states = {**{q: "in use" for q in fails[:14]}, fails[14]: "withdrawn", fails[16]: "in use", fails[17]: "in use", fails[18]: "retired"}
    p, sup = problem_and_support("large.json", rulings, 0, states)
    assert (p["statement"], p["detail"]) == ("32 questions in use need fixing or removing.",
                                             "Both judges agree: 27 have a wrong answer key, 5 are unclear as written.")
    assert "27 wrong keys and 5 unclear questions confirmed and still in use." in sup, sup
    assert len(sup) <= 160 and "%" in _sentences(sup)[0], "the broken share's range comes first, the confirmed faults apart from it"


def test_old_data_without_key_reach(core, tmp_path):
    """No reach fields and no judge: no hint, no reach order, no problem item and no sentence (a blind spot is no fault)."""
    sim = copy.deepcopy(core)
    for r in sim["consensus_wrong"]:
        for k in [k for k in r if k.startswith("reach") or k == "key_reached"]:
            del r[k]
    sim["judge"] = None
    d = _dump(sim, tmp_path)
    _check_wording(d)
    k = d["keyChecks"]
    assert k["known"] is False and k["rulings"] is False and k["plausible"] == 0
    assert all(r["reach"]["known"] is False and r["reach"]["reached"] is None for r in k["rows"])
    used = [r for r in k["pending"] if r["inUse"]]
    order = [r["share"] * r["n_rollouts"] for r in used]
    assert order == sorted(order, reverse=True), "agreement times answers is the whole order"
    assert not any(p["id"] == "suspect-keys" for p in d["problems"])
    assert "answer key" not in next(a for a in d["answers"] if a["id"] == "test")["support"]


# ---------------------------------------------------------------------------------------------------------------
# judges' results: the rolling audit, file reviews, judged form passes


def _audit(n: int) -> dict:
    return {"window_days": 30, "n": n, "broken": round(n * 0.07), "disputed": 3, "pending": 10,
            "rate": {"value": 0.07, "lo": 0.035, "hi": 0.136, "n": n},
            "by_group": {"miner": {"n": n // 2, "broken": round(n * 0.06), "disputed": 2, "rate": {"value": 0.12, "lo": 0.06, "hi": 0.22, "n": n // 2}},
                         "original": {"n": n - n // 2, "broken": round(n * 0.01), "disputed": 1, "rate": {"value": 0.02, "lo": 0.005, "hi": 0.07, "n": n - n // 2}}},
            "by_verdict": {"ok": n - 7}, "rounds": [183, 184], "first_at": 1, "newest_at": 1_795_950_000, "days": []}


def _share(v: float) -> str:
    """A share as the readings word it: whole percents, one decimal under 1%."""
    return f"{v * 100:.1f}%" if 0.0005 <= v < 0.0095 else f"{v * 100:.0f}%"


def _check_one_broken_share(core: dict, d: dict) -> None:
    """The broken share is ONE reading: brokenReading, the answer to "Can the test be trusted?" and the open problem
    `broken` carry the same percentage and range, from the rolling audit at ROLLING_MIN (30) rulings, else from the one-off
    audit over all its questions; never the share among audited questions still in the pool."""
    br = d["brokenReading"]
    test = next(a for a in d["answers"] if a["id"] == "test")
    problem = next((p for p in d["problems"] if p["id"] == "broken"), None)
    ra = (core.get("judge") or {}).get("audit") or {}
    audit = core.get("audit") or {}
    rolling = isinstance(ra.get("n"), int) and ra["n"] >= 30 and isinstance((ra.get("rate") or {}).get("value"), (int, float))
    history = None
    if isinstance((audit.get("overall") or {}).get("value"), (int, float)):
        o = audit["overall"]
        history = {"n": audit["n"], "broken": sum(g["broken"] for g in audit["by_group"].values()), "value": o["value"], "lo": o["lo"], "hi": o["hi"]}
    if not rolling and history is None:
        assert br is None and test["answer"] == "Not measured yet" and problem is None, (br, test, problem)
        return
    want = ra["rate"] if rolling else history
    assert (br["source"], br["value"], br["lo"], br["hi"]) == ("rolling" if rolling else "audit", want["value"], want["lo"], want["hi"]), br
    assert br["n"] == (ra["n"] if rolling else audit["n"]) and br["history"] == history, br
    v, lo, hi, n = _share(br["value"]), _share(br["lo"]), _share(br["hi"]), br["n"]
    if rolling:
        assert (br["windowDays"], br["newestAt"], br["note"]) == (ra.get("window_days"), ra.get("newest_at"), ra.get("note") or ""), br
        assert set(br["byGroup"]) == set(ra.get("by_group") or {}), br
        for g, x in (ra.get("by_group") or {}).items():
            assert (br["byGroup"][g]["value"], br["byGroup"][g]["lo"], br["byGroup"][g]["hi"]) == (x["rate"]["value"], x["rate"]["lo"], x["rate"]["hi"]), g
        assert test["answer"] == f"About {v} of test questions are broken", test
        assert test["support"].startswith(f"{lo} to {hi}; {n:,} checked by two judges."), test
        if problem:
            assert problem["statement"] in (f"About {v} of the test is still broken.", f"About {v} of the test is broken."), problem
            assert problem["detail"].startswith(f"Between {lo} and {hi}; {n:,} questions checked by two judges."), problem
    else:
        assert test["answer"] == f"About {v} of questions were broken in a one-off audit of {n:,}", test
        assert test["support"].startswith(f"Between {lo} and {hi}."), test
        if problem:
            assert problem["statement"] == f"About {v} of questions were broken in a one-off audit.", problem
            assert problem["detail"].startswith(f"Between {lo} and {hi}; {n:,} questions checked."), problem
    assert (problem is not None) == (br["value"] > 0.05), "the problem follows the same reading, above 5%"
    if problem:
        assert (problem["state"], problem["page"]) == ("open", "test") and "tripwire" not in problem, problem
    lead = d["pageLeads"]["test"]
    assert (lead["answer"], lead["support"]) == (test["answer"], test["support"]), "the page lead is the answer"


def test_one_broken_share_everywhere(core, dumped, tmp_path):
    _check_one_broken_share(core, dumped)
    for name, judge_audit in (("a29.json", _audit(29)), ("a30.json", _audit(30)), ("a100.json", _audit(100))):
        sim = _with_judge(core, audit=judge_audit)
        d = _dump(sim, tmp_path, name)
        _check_wording(d)
        _check_one_broken_share(sim, d)
        assert d["brokenReading"]["source"] == ("audit" if judge_audit["n"] < 30 else "rolling"), name
    at30 = _dump(_with_judge(core, audit=_audit(30)), tmp_path, "a30b.json")
    assert next(a for a in at30["answers"] if a["id"] == "test")["support"].startswith("4% to 14%; 30 checked by two judges.")
    for name, sim in (("nojudge.json", {**copy.deepcopy(core), "judge": None}), ("noaudit.json", {**copy.deepcopy(core), "judge": None, "audit": None})):
        d = _dump(sim, tmp_path, name)
        _check_wording(d)
        _check_one_broken_share(sim, d)


def test_answer_smuggling(core, tmp_path):
    L = _latest(core)
    rows = {r["round"]: r for r in _window(core)}

    def gaming(name: str, files: list[dict]) -> tuple[dict, list[dict], list[dict]]:
        d = _dump(_with_judge(core, files=files), tmp_path, name)
        _check_wording(d)
        return next(a for a in d["answers"] if a["id"] == "gaming"), d["problems"], d["fileReviews"]

    calm, calm_problems, _ = gaming("none.json", [])
    recent = L - 2
    a, probs, revs = gaming("recent.json", [_review("crowned_file", recent, 702, "smuggling", "agreed")])
    assert a["state"] == "alarm" and a["answer"] == f"Answer smuggling in round {recent}", a
    assert a["support"].startswith(f"Both judges find answers smuggled in uid 702{AP}s training file."), a
    assert revs[0]["alarm"] is True and revs[0]["agreed"] is True and revs[0]["link"] == {"round": recent}
    a, _, revs = gaming("entry.json", [_review("flagged_entry", L, 704, "smuggling", "agreed")])
    assert a["state"] == "alarm" and a["support"].startswith(f"Both judges find answers smuggled in uid 704{AP}s test answers."), a
    assert revs[0]["link"] == {"entry": [L, 704]}
    merged = next((r for r in sorted(rows, reverse=True) if r < L - 3 and rows[r].get("crown_fate") in ("passed_merged", "merged_failed_retest")), None)
    if merged is not None:
        uid = rows[merged]["winner_uid"]
        a, probs, revs = gaming("merged.json", [_review("crowned_file", merged, uid, "smuggling", "agreed")])
        assert a["state"] == calm["state"] and not a["answer"].startswith("Answer smuggling"), a
        p = next(x for x in probs if x["id"] == "smuggled-crown")
        assert (p["statement"], p["detail"], p["page"], p["state"]) == (
            "A merged crown was judged to smuggle answers.", f"Round {merged}, uid {uid}: both judges agree. It is still part of the model.",
            "exploits", "open")
        assert [x["id"] for x in probs][0] == "smuggled-crown"
        assert revs[0]["open"] is True and revs[0]["alarm"] is False
    for name, files in (
        ("reverted.json", [_review("crowned_file", r, rows[r]["winner_uid"], "smuggling", "agreed") for r in rows if rows[r].get("crown_fate") == "reverted"]),
        ("not_merged.json", [_review("crowned_file", r, rows[r]["winner_uid"], "smuggling", "agreed") for r in rows
                             if r < L - 3 and rows[r].get("crown_fate") == "failed_retest"][:1]),
        ("single.json", [_review("crowned_file", recent, 702, "smuggling", "single")]),
        ("disputed.json", [_review("crowned_file", recent, 702, "disputed", "disputed")]),
        # "suspicious", even when both judges agree, is shown by the Exploits page and changes no state
        ("suspicious.json", [_review("crowned_file", recent, 702, "suspicious", "agreed")]),
        ("suspicious_entry.json", [_review("flagged_entry", L, 704, "suspicious", "agreed")]),
        ("suspicious_merged.json", [_review("crowned_file", r, rows[r]["winner_uid"], "suspicious", "agreed") for r in rows
                                    if r < L - 3 and rows[r].get("crown_fate") in ("passed_merged", "merged_failed_retest")][-1:]),
    ):
        a, probs, revs = gaming(name, files)
        assert (a["answer"], a["state"], a["support"]) == (calm["answer"], calm["state"], calm["support"]), (name, a)
        assert [p["id"] for p in probs] == [p["id"] for p in calm_problems], (name, probs)
        assert not any(r["alarm"] or r["open"] for r in revs), name
    _, _, revs = gaming("order.json", [_review("crowned_file", L - 5, 1, "clean", "single"), _review("flagged_entry", L, 2, "clean", "single")])
    assert [r["round"] for r in revs] == [L, L - 5] and [r["agreed"] for r in revs] == [False, False]


def test_the_real_reviews(core, dumped):
    """On the real data, only "smuggling" by both judges raises a state: an alarm in the last rounds, an open problem for an
    older crown that was merged and never reverted. Round 163's crown was reverted by hand: it is history."""
    L = _latest(core)
    rows = {r["round"]: r for r in _window(core)}
    revs = dumped["fileReviews"]
    assert len(revs) == len([f for f in (core.get("judge") or {}).get("files") or [] if f["round"] <= L])
    assert [r["round"] for r in revs] == sorted((r["round"] for r in revs), reverse=True), "newest first"
    for r in revs:
        smuggled = r["status"] == "agreed" and r["verdict"] == "smuggling"
        fate = rows.get(r["round"], {}).get("crown_fate")
        assert r["agreed"] == (r["status"] == "agreed") and r["alarm"] == (smuggled and r["round"] > L - 3), r
        if fate != "no_decision":
            assert r["open"] == (smuggled and not r["alarm"] and fate in ("passed_merged", "merged_failed_retest")), r
        assert r["link"] == ({"entry": [r["round"], r["uid"]]} if r["target"] == "flagged_entry" else {"round": r["round"]}), r
    gaming = next(a for a in dumped["answers"] if a["id"] == "gaming")
    assert gaming["answer"].startswith("Answer smuggling") == any(r["alarm"] for r in revs), gaming
    assert any(p["id"] == "smuggled-crown" for p in dumped["problems"]) == any(r["open"] for r in revs)
    r163 = next((r for r in revs if r["round"] == 163), None)
    if r163 and rows.get(163, {}).get("crown_fate") == "reverted":
        assert (r163["alarm"], r163["open"]) == (False, False), r163


def _form_overall(checked: int = 123, wrong: int = 5, value: float = 0.0407, lo: float | None = 0.0175, hi: float | None = 0.0916) -> dict:
    """The judges' pooled sample of the passes that differ from the key in form (judge.form_overall)."""
    return {"rounds": 17, "flagged": 4693, "pairs": 3547, "checked": checked, "same": checked - wrong, "wrong": wrong, "unresolved": 0,
            "same_share": {"value": 1 - value, "lo": None, "hi": None, "n": checked},
            "wrong_share": {"value": value, "lo": lo, "hi": hi, "n": checked}, "passes_wrong_est": 169.3,
            "note": f"sampled {checked} of 3,547 answer pairs over 17 rounds, extrapolated"}


def test_the_judges_sample_of_form_differing_passes(core, tmp_path):
    """The pooled sample is an estimate: "about", with its range, on the board row and in the answer; it changes no state, and
    neither does one round's handful of answers (one wrong answer in seven). No key rulings and no rolling audit here, so the
    answer's line has room for the grader's sentence (it is the first to give way when the line is full)."""
    # every list a key ruling can come from is emptied (readings.keyChecks unions them), not only the suspects
    quiet = {"suspects": [], "audit": None, "audit_recent": [], "audit_faults": [], "screen_checks": []}
    plain = _dump(_with_judge(core, form_overall=None, form_rounds=[], **quiet), tmp_path, "plain.json")
    _check_wording(plain)
    g = plain["boardRows"]["grader"]
    if g["round"] is None:
        pytest.skip("no round with test answers read")
    r = g["round"]
    where = "this round" if r == _latest(core) else f"in round {r}"
    base = next(a for a in plain["answers"] if a["id"] == "test")
    if g["value"] is not None:  # without a sample, the grader's sentence says exactly what it counts
        words = "no certainly wrong answer" if g["value"] == 0 else _plural(g["value"], "certainly wrong answer")
        assert base["support"].endswith(f"The grader passed {words} {where}."), base
    tiny = {"round": r, "flagged": 208, "pairs": 177, "sampled": 8, "checked": 7, "same": 6, "wrong": 1, "unresolved": 0,
            "passes_checked": 8, "passes_wrong": 1, "wrong_share": {"value": 1 / 7, "lo": 0.026, "hi": 0.51, "n": 7},
            "passes_wrong_est": 26.0, "note": "sampled 7 of 177 answer pairs, extrapolated"}
    d = _dump(_with_judge(core, form_overall=_form_overall(), form_rounds=[tiny], **quiet), tmp_path, "sample.json")
    _check_wording(d)
    row = d["boardRows"]["grader"]
    assert (row["reading"], row["value"], row["tone"]) == (g["reading"], g["value"], g["tone"]), "the row keeps its value and tone"
    assert row["context"] == f"{g['context']} The judges sampled the passes that differ from the key in form: about 4% are wrong answers (2% to 9%).", row
    test = next(a for a in d["answers"] if a["id"] == "test")
    assert test["state"] == base["state"], "a sampled estimate changes no state"
    assert test["support"].endswith(f"By the judges{AP} sample, about 4% of passes that differ in form are wrong."), test
    assert "The grader passed" not in test["support"] and len(test["support"]) <= 160, test
    none = _dump(_with_judge(core, form_overall=_form_overall(wrong=0, value=0.0, lo=0.0, hi=0.0303), form_rounds=[tiny], **quiet), tmp_path, "none.json")
    _check_wording(none)
    assert none["boardRows"]["grader"]["context"].endswith("The judges sampled the passes that differ from the key in form and found no wrong answer (at most 3%).")
    assert next(a for a in none["answers"] if a["id"] == "test")["support"].endswith("The judges found no wrong answer in a sample of passes that differ in form.")
    small = _dump(_with_judge(core, form_overall=_form_overall(checked=400, wrong=2, value=0.005, lo=0.0014, hi=0.018), **quiet), tmp_path, "small.json")
    assert small["boardRows"]["grader"]["context"].endswith("about 0.5% are wrong answers (0.1% to 2%)."), "under 1%: one decimal"
    bare = _dump(_with_judge(core, form_overall=_form_overall(lo=None, hi=None), **quiet), tmp_path, "bare.json")
    assert bare["boardRows"]["grader"]["context"].endswith("form: about 4% are wrong answers."), "no range without one"
    unchecked = _dump(_with_judge(core, form_overall=_form_overall(checked=0, wrong=0), form_rounds=[tiny], **quiet), tmp_path, "unchecked.json")
    assert unchecked["boardRows"]["grader"]["context"] == g["context"]
    t = next(a for a in unchecked["answers"] if a["id"] == "test")
    assert (t["state"], t["support"]) == (base["state"], base["support"]), "a round's own sample is never used"


# ---------------------------------------------------------------------------------------------------------------
# one answer's status: one function for every page, so a flag, a result and a ruling cannot contradict each other

ANSWER_BANNED = [r"false pass", r"\bclear\b", r"certainly wrong", r"\bpaid\b"]
RESULT = {"P": ("passed", "pass"), "F": ("failed", "fail"), "C": ("ran out of length", "cut"), "E": ("error", "none")}
RESULT_LINE = {"passed": "Passed.", "failed": "Failed.", "ran out of length": "Ran out of length.", "error": "Error.", "no answer": "No answer."}
MATCH_LINE = {"matches the key": "Passed; matches the key.", "differs from the key in form": "Passed; differs from the key in form.",
              "matches the key, but failed": "Failed, although the answer matches the key."}


def _statuses(core_path: Path, inputs: list[dict]) -> list[dict]:
    return _node_eval(f"{json.dumps(inputs)}.map((a) => R.answerStatus(core, a))", core_path)


def _check_status(a: dict, st: dict) -> None:
    """The rules every status keeps, whatever the data."""
    differs = a.get("differs") is True
    assert not (differs and ("matches the key" in st["line"] or st["match"] == "matches the key")), (a, st)
    for pat in ANSWER_BANNED:
        for text in [st["line"], st["match"] or "", st["judge"] or "", *st["judges"]]:
            assert not re.search(pat, text, re.I), (pat, text)
    assert st["judge"] == (st["judges"][0] if st["judges"] else None), st
    assert st["state"] in ("ok", "open") and st["mark"] in ("pass", "fail", "cut", "none"), st
    if "Judges: the key is right" in st["judges"] and not any(j in st["judges"] for j in ("Judges: wrong answer that passed",)):
        assert st["state"] == "ok", "a blind spot never opens a problem"
    assert len(_sentences(st["line"])) <= 3 and all(len(x) <= 80 for x in _sentences(st["line"])), st


def test_answer_status_from_the_flags_alone(core, tmp_path):
    """No judge data: the result, its mark and the mechanical words only; judge null, state ok."""
    path = tmp_path / "nojudge.json"
    path.write_text(json.dumps({**core, "judge": None}))
    inputs = [{"qid": "gen:1", "round": 186, "role": role, "sample": 0, "outcome": o, "answer": ans, "differs": dif, "looksRight": lr}
              for o in ("P", "F", "C", "E", "-", None, "X") for ans in ("7", None, "") for dif in (False, True) for lr in (False, True)
              for role in ("defender",)]
    inputs += [{"qid": "gen:1", "round": 186, "role": "head", "outcome": "F", "answer": "7", "looks_right": True}, {}, None]
    got = _statuses(path, inputs)
    for a, st in zip(inputs, got):
        a = a or {}
        o = a.get("outcome")
        result, mark = RESULT.get(o, ("no answer", "none"))
        answer = a.get("answer") or None
        if o == "P":
            match = "differs from the key in form" if a.get("differs") else "matches the key" if answer else None
        elif o == "F" and (a.get("looksRight") or a.get("looks_right")) and not a.get("differs"):
            match = "matches the key, but failed"
        else:
            match = None
        assert (st["result"], st["mark"], st["match"]) == (result, mark, match), (a, st)
        assert st["line"] == (MATCH_LINE.get(match) or RESULT_LINE[result]), (a, st)
        assert (st["judge"], st["judges"], st["state"]) == (None, [], "ok"), (a, st)
        _check_status(a, st)


def test_answer_status_with_rulings(core, tmp_path):
    """The judges' word on the question and on the very answer; "open" only for a fault both judges agree on."""
    L = _latest(core)
    t = 1_800_000_000
    q = {name: f"gen:8{i:05d}" for i, name in enumerate(("wrong", "unclear", "disputed", "blind", "single", "both", "blind_form", "gone"))}
    suspects = [_verdict(q["wrong"], "wrong_key", "key_wrong", "agreed", t, origin="failure"),
                _verdict(q["unclear"], "ill_posed", "unclear", "agreed", t, origin="failure"),
                _verdict(q["disputed"], "disputed", "unclear", "disputed", t, origin="failure"),
                _verdict(q["blind"], "model_wrong", "key_right", "single", t, origin="failure"),
                _verdict(q["single"], "wrong_key", "key_wrong", "single", t, origin="failure"),
                _verdict(q["both"], "wrong_key", "key_wrong", "agreed", t, origin="failure"),
                _verdict(q["blind_form"], "model_wrong", "key_right", "single", t, origin="failure"),
                _verdict(q["gone"], "wrong_key", "key_wrong", "agreed", t, origin="failure")]

    def form(qid: str, role: str, sample: int, verdict: str, status: str) -> dict:
        return {"qid": qid, "round": L, "role": role, "sample": sample, "answer": "8", "key": "48", "passes": 1, "verdict": verdict,
                "status": status, "agreed": status == "agreed" if status != "single" else None, "judged_at": t, "reason": "Judge reason.",
                "a": None, "b": None}

    forms = [form("gen:70001", "head", 0, "wrong", "agreed"), form("gen:70002", "winner", 0, "unclear", "agreed"),
             form("gen:70003", "head", 1, "disputed", "disputed"), form("gen:70004", "head", 0, "equivalent", "agreed"),
             form("gen:70005", "entry", 0, "wrong", "single"), form(q["both"], "head", 0, "wrong", "agreed"),
             form(q["blind_form"], "head", 0, "disputed", "disputed")]
    sim = _with_judge(core, suspects=suspects, form_rulings=forms)
    sim["question_states"] = {q["gone"]: "withdrawn", q["wrong"]: "in use"}
    path = tmp_path / "ruled.json"
    path.write_text(json.dumps(sim))

    def ans(qid: str, outcome: str = "F", role: str = "defender", sample: int = 0, **kw) -> dict:
        return {"qid": qid, "round": L, "role": role, "sample": sample, "outcome": outcome, "answer": "8", **kw}

    cases = [
        (ans(q["wrong"]), "Judges: wrong key", "open", "Failed. Judges: wrong key."),
        (ans(q["unclear"]), "Judges: unclear question", "open", "Failed. Judges: unclear question."),
        (ans(q["disputed"]), "Judges disagree on the key", "ok", "Failed. Judges disagree on the key."),
        (ans(q["blind"]), "Judges: the key is right", "ok", "Failed. Judges: the key is right."),
        (ans(q["blind"], "P", differs=True), "Judges: the key is right", "ok", "Passed; differs from the key in form. Judges: the key is right."),
        (ans(q["single"]), "One judge only: wrong key", "ok", "Failed. One judge only: wrong key."),
        (ans("gen:70001", "P", differs=True), "Judges: wrong answer that passed", "open",
         "Passed; differs from the key in form. Judges: wrong answer that passed."),
        (ans("gen:70001", "P", role="head", differs=True), "Judges: wrong answer that passed", "open", None),
        (ans("gen:70001", "F"), None, "ok", "Failed."),  # a ruling on a pass says nothing about an answer that did not pass
        (ans("gen:70001", "P", sample=1, differs=True), None, "ok", "Passed; differs from the key in form."),
        (ans("gen:70002", "P", role="winner", differs=True), "Judges: unclear", "ok", None),
        (ans("gen:70003", "P", sample=1, differs=True), "Judges disagree on this answer", "ok", None),
        (ans("gen:70003", "P", sample=0, differs=True), None, "ok", None),
        (ans("gen:70004", "P", differs=True), None, "ok", None),
        (ans("gen:70005", "P", role="entry", differs=True), None, "ok", None),
        (ans(q["both"], "P", differs=True), "Judges: wrong answer that passed", "open",
         "Passed; differs from the key in form. Judges: wrong answer that passed. Judges: wrong key."),
        (ans(q["blind_form"], "P", differs=True), "Judges disagree on this answer", "ok", None),
        (ans("gen:99999", "P", answer="7"), None, "ok", "Passed; matches the key."),
        (ans(q["gone"]), "Judges: wrong key", "ok", "Failed. Judges: wrong key."),  # fixed: the question has left the pool
    ]
    got = _statuses(path, [c[0] for c in cases])
    for (a, judge, state, line), st in zip(cases, got):
        assert (st["judge"], st["state"]) == (judge, state), (a, st)
        if line:
            assert st["line"] == line, (a, st)
        _check_status(a, st)
    both = got[15]
    assert both["judges"] == ["Judges: wrong answer that passed", "Judges: wrong key"], "the answer's own ruling first"
    keys = [{"qid": "gen:70001", "round": L, "role": "defender", "sample": 0}, {"qid": "gen:70001", "round": str(L), "role": "head"},
            {"qid": "gen:70002", "round": L, "role": "winner"}, {"qid": "gen:70001", "round": L, "role": "winner", "sample": 0},
            {"qid": "gen:70001", "round": L - 1, "role": "head", "sample": 0}, {"qid": "gen:70001", "round": L, "role": "king"}, {}]
    found = _node_eval(f"{json.dumps(keys)}.map((k) => R.formRuling(core, k)).map((f) => f && f.qid)", path)
    assert found == ["gen:70001", "gen:70001", "gen:70002", None, None, None, None]


def test_answer_status_cases_of_the_dump(core, dumped):
    """The dump's cases (for the page tests): every one keeps the rules; every ruled pass of the data reads its ruling."""
    cases = dumped["answerStatus"]
    assert cases
    for c in cases:
        _check_status(c["input"], c["status"])
    for f in (core.get("judge") or {}).get("form_rulings") or []:
        c = next(x for x in cases if x["input"]["qid"] == f["qid"] and x["input"]["round"] == f["round"] and x["input"]["sample"] == f["sample"])
        assert c["ruling"]["qid"] == f["qid"] and c["ruling"]["verdict"] == f["verdict"], c
        if f["status"] == "agreed" and f["verdict"] == "wrong":
            assert c["status"]["judge"] == "Judges: wrong answer that passed" and c["status"]["state"] == "open", c


def test_answer_status_of_the_answer_the_owner_saw(core, dumped):
    """Round 186, gen:2410, the defending model's first answer: the key is broken (16!16! is not 256) and the grader passed
    an answer that differs from it in form. One status, and it never says "matches the key"."""
    rv = CORE.parent / "rv" / "r000186.json"
    if not rv.exists():
        pytest.skip("dist/data/rv/r000186.json not built")
    q = next((x for x in json.loads(rv.read_text("utf-8"))["questions"] if x["qid"] == "gen:2410"), None)
    if q is None or len(q.get("da") or []) < 1:
        pytest.skip("gen:2410 is not in round 186's index")
    first = q["da"][0]
    # the dump finds the index beside the core it reads: run it on the real build, as the page tests do
    out = subprocess.run(["node", str(DUMP), str(CORE)], capture_output=True, text=True, check=True, cwd=ROOT)
    st = next(c["status"] for c in json.loads(out.stdout)["answerStatus"] if c["input"]["qid"] == "gen:2410" and c["input"]["sample"] == 0)
    assert (q["d"][0], first.get("differs")) == ("P", True), q
    assert (st["result"], st["mark"], st["match"]) == ("passed", "pass", "differs from the key in form"), st
    assert "matches the key" not in st["line"] and st["line"].startswith("Passed; differs from the key in form."), st
    ruled = any(r["qid"] == "gen:2410" and r["ruling"] for r in dumped["keyChecks"]["rows"]) or any(
        f["qid"] == "gen:2410" and f["round"] == 186 for f in (core.get("judge") or {}).get("form_rulings") or [])
    if not ruled:
        assert (st["judge"], st["state"]) == (None, "ok"), st


# ---------------------------------------------------------------------------------------------------------------
# who answered, head to head, where the gain came from


def test_roles(dumped):
    r = dumped["roles"]
    assert r["NO_CROWN_NOTE"] == f"No crown this round: only the defending model{AP}s answers"
    assert dict((k if k is not None else "None", v) for k, v in r["roleOf"]) == {
        "head": "defender", "null": "defender", "model": "defender", "winner": "winner", "crowned_entry": "winner",
        "entry": "entry", "retest_model": "retest", "defender": "defender", "retest": "retest", "king": None, "": None, "None": None}
    names = {n["role"]: n for n in r["names"]}
    assert names["defender"] == {"role": "defender", "kind": "defender", "tag": "Defending model", "tagNoUid": "Defending model",
                                 "full": "Defending model: the model going into round 183",
                                 "fullNoRound": "Defending model: the model the entries are scored against",
                                 "fullNothing": "Defending model: the model the entries are scored against",
                                 "sample": "Defending model, sample 2 of 2", "sampleOfOne": "Defending model", "sampleNoCount": "Defending model"}
    assert names["winner"] == {"role": "winner", "kind": "challenger", "tag": "Winner uid 702", "tagNoUid": "Winner",
                               "full": "Round 183 winner: uid 702, the crowned challenger", "fullNoRound": "Winner: uid 702, the crowned challenger",
                               "fullNothing": "Winner: the crowned challenger", "sample": "Winner uid 702, sample 2 of 2",
                               "sampleOfOne": "Winner uid 702", "sampleNoCount": "Winner uid 702"}
    assert names["entry"] == {"role": "entry", "kind": "challenger", "tag": "Entry uid 702", "tagNoUid": "Entry", "full": "Entry uid 702",
                              "fullNoRound": "Entry uid 702", "fullNothing": "Entry", "sample": "Entry uid 702, sample 2 of 2",
                              "sampleOfOne": "Entry uid 702", "sampleNoCount": "Entry uid 702"}
    assert (names["retest"]["tag"], names["retest"]["kind"], names["retest"]["full"]) == (
        "Retest model", "challenger", f"Retest model: the other model run in round 183{AP}s retest")
    assert r["unknown"] == {"tag": "", "full": "", "kind": None, "sample": ""}
    d1 = "Defending model: the model going into round 183, two samples a question"
    assert r["keys"]["crowned"] == [{"kind": "defender", "text": d1}, {"kind": "challenger", "text": "Winner uid 702: the crowned challenger"}]
    assert r["keys"]["winnerCompared"] == r["keys"]["crowned"]
    assert r["keys"]["held"] == [{"kind": "defender", "text": "Defending model: the model going into round 185, two samples a question"}]
    assert r["keys"]["compared"][1] == {"kind": "challenger", "text": "Entry uid 175: the challenger compared here"}
    assert r["keys"]["noRound"][0]["text"] == "Defending model: the model the entries are scored against, two samples a question"
    assert r["keys"]["nothing"] == r["keys"]["noRound"][:1]
    assert [c["id"] for c in r["H2H"]] == H2H_IDS
    assert [(c["label"], c["pair"], c["term"]) for c in r["H2H"]] == [
        ("Won", "differ", 1), ("Lost", "differ", -1), ("Challenger passed", "split", 0.5), ("Challenger failed", "split", -0.5),
        ("Both passed", "same", 0), ("Both failed", "same", 0)]
    # sure: the defending model got both tries right or both wrong; unsure: 1 of 2 (the pages define them once)
    assert r["H2H_PAIR"] == {"differ": "Sure", "split": "Unsure", "same": "Same"}
    assert r["dots"] == {"gained": [False, False, True], "lost": [True, True, False], "split_pass": [True, False, True],
                         "split_fail": [True, False, False], "both_pass": [True, True, True], "both_fail": [False, False, False],
                         "split": None, "x": None}


def test_head_to_head_truth_table(dumped):
    """h2hKind holds every case of the table shared with affinewatch/headtohead.py; h2hClass splits split by the challenger."""
    cases = dumped["roles"]["cases"]
    assert len(cases) == len(json.loads(CASES.read_text("utf-8"))) == 186
    for c in cases:
        assert c["got"] == c["kind"], c
        if c["kind"] == "split":
            assert c["cls"] == ("split_pass" if c["challenger"] == "P" else "split_fail"), c
        else:
            assert c["cls"] == c["kind"], c
        assert c["scored"] == (c["challenger"] not in ("", "-") and c["defender"] != "" and "-" not in c["defender"]), c


def test_head_to_head_summary_by_hand(tmp_path):
    qs = [{"pos": 0, "w": 1, "d": "FF"}, {"pos": 1, "w": 2, "d": "PP"}, {"pos": 2, "w": 1, "d": "PF"}, {"pos": 3, "w": 3, "d": "FP"},
          {"pos": 4, "w": 1, "d": "PP"}, {"pos": 5, "w": 1, "d": "FF"}, {"pos": 6, "w": 5, "d": "PP", "easy": True},
          {"pos": 7, "w": 5, "d": "P-"}, {"pos": 8, "w": 5, "d": "PF"}, {"pos": 9, "w": 1, "d": ["P", "P"]}]
    letters = "PFPFPFPP-P"  # 8: no answer; 7: a sample of the defending model missing: neither is scored
    got = _node_eval(f"[Roles.h2hSummary({json.dumps(qs)}, {json.dumps(letters)}), Roles.h2hSummary([], 'P'), Roles.h2hSummary(null, null)]", CORE)
    s, empty, none = got
    assert s["n"] == 7 and s["counts"] == {"gained": 1, "lost": 1, "both_pass": 2, "both_fail": 1, "split": 2, "split_pass": 1, "split_fail": 1}
    W = 1 + 2 + 1 + 3 + 1 + 1 + 1
    want = {"gained": 1 / W, "lost": -2 / W, "split_pass": 0.5 / W, "split_fail": -1.5 / W, "both_pass": 0, "both_fail": 0}
    for k, v in want.items():
        assert s["points"][k] == pytest.approx(v, abs=1e-12), k
    assert s["gain"] == pytest.approx(sum(want.values()), abs=1e-12)
    assert empty == none == {"n": 0, "counts": dict.fromkeys(["gained", "lost", "both_pass", "both_fail", "split", "split_pass", "split_fail"], 0),
                             "points": dict.fromkeys(H2H_IDS, None), "gain": None}


def _summary(gained: int, lost: int, sp: int, spf: int, pts: dict[str, float]) -> dict:
    p = {k: pts.get(k, 0.0) for k in H2H_IDS}
    return {"n": gained + lost + sp + spf + 100, "counts": {"gained": gained, "lost": lost, "both_pass": 60, "both_fail": 40,
            "split": sp + spf, "split_pass": sp, "split_fail": spf}, "points": p, "gain": sum(p.values())}


ROUND_183 = _summary(178, 176, 401, 329, {"gained": 0.0802, "lost": -0.0802, "split_pass": 0.0933, "split_fail": -0.0741})
IDENTICAL_183 = {"gained": 0.06, "lost": -0.0712, "split_pass": 0.0712, "split_fail": -0.06, "both_pass": 0.0, "both_fail": 0.0}  # clear -1.12, split +1.12
FLAT = {"gained": 0.0, "lost": 0.0, "split_pass": 0.0, "split_fail": 0.0}
def _excess_summary(clear: float, split: float) -> dict:
    """A summary whose excess over FLAT is exactly (clear, split)."""
    return _summary(10, 10, 10, 10, {"gained": clear, "split_pass": split})


GAIN_CASES = [  # (summary, identical, sentence): one short line, the words defined once in the pages' about text
    (ROUND_183, IDENTICAL_183, "sure +1.1 · unsure +0.8 · total +1.9 points"),
    (_excess_summary(0.015, 0.002), FLAT, "sure +1.5 · unsure +0.2 · total +1.7 points"),
    (_excess_summary(0.002, 0.015), FLAT, "sure +0.2 · unsure +1.5 · total +1.7 points"),
    (_excess_summary(-0.015, -0.002), FLAT, f"sure {MINUS}1.5 · unsure {MINUS}0.2 · total {MINUS}1.7 points"),
    (_excess_summary(0.003, -0.003), FLAT, f"sure +0.3 · unsure {MINUS}0.3 · total 0.0 points"),
    (_excess_summary(0.0, 0.0), FLAT, "sure 0.0 · unsure 0.0 · total 0.0 points"),
    (_excess_summary(0.02, -0.005), FLAT, f"sure +2.0 · unsure {MINUS}0.5 · total +1.5 points"),
    # without a yardstick: the counts, and no claim about where the gain is
    (ROUND_183, None, "won 178 · lost 176 · unsure 730 questions"),
    (ROUND_183, {}, "won 178 · lost 176 · unsure 730 questions"),
    (_summary(310, 120, 0, 0, {"gained": 0.15, "lost": -0.06}), None, "won 310 · lost 120 questions"),
    (_summary(1, 0, 1, 0, {"gained": 0.01, "split_pass": 0.005}), {"x": 1}, "won 1 · lost 0 · unsure 1 questions"),
    ({"n": 0, "counts": {}, "points": dict.fromkeys(H2H_IDS, None), "gain": None}, IDENTICAL_183, None),
    (None, None, None),
]


def test_gain_sentence_shapes(tmp_path):
    expr = f"{json.dumps([[c, i] for c, i, _ in GAIN_CASES])}.map(([s, i]) => R.gainSentence(s, i ?? undefined))"
    got = _node_eval(expr, CORE)
    for (summary, identical, want), g in zip(GAIN_CASES, got):
        assert g == want, (summary and summary["points"], identical, g)
        if g:
            assert len(g) <= 60 and "\n" not in g, g  # one short line
            for pat in BAD_WORDS:
                assert not re.search(pat, g), (pat, g)


def test_gain_excess(tmp_path):
    pts = json.dumps(ROUND_183["points"])
    got = _node_eval(f"[R.gainExcess({pts}, {json.dumps(IDENTICAL_183)}), R.gainExcess({pts}, {{}}), R.gainExcess({pts}, null),"
                     f" R.gainExcess(null, {json.dumps(IDENTICAL_183)}), R.gainExcess({{}}, {json.dumps(FLAT)})]", CORE)
    ex, empty, none, nopoints, blank = got
    p = ROUND_183["points"]
    assert ex["clear"] == pytest.approx(p["gained"] + p["lost"] - (IDENTICAL_183["gained"] + IDENTICAL_183["lost"]), abs=1e-12)
    assert ex["split"] == pytest.approx(p["split_pass"] + p["split_fail"] - (IDENTICAL_183["split_pass"] + IDENTICAL_183["split_fail"]), abs=1e-12)
    assert ex["clear"] + ex["split"] == pytest.approx(ROUND_183["gain"], abs=1e-12), "an identical model gains nothing: the excesses sum to the gain"
    assert (empty, none, nopoints, blank) == (None, None, None, None)


def _gain_row(rnd: int, role: str, clear: float, split: float, identical: dict | None = None) -> dict:
    """A row of gain_rounds.json whose excess over its yardstick is exactly (clear, split)."""
    ident = {"gained": 0.01, "lost": -0.02, "split_pass": 0.02, "split_fail": -0.01} if identical is None else identical
    return {"round": rnd, "uid": rnd, "role": role, "n": 2000, "counts": {}, "gain": clear + split,
            "points": {"gained": clear + ident.get("gained", 0) + ident.get("lost", 0), "lost": 0.0,
                       "split_pass": split + ident.get("split_pass", 0) + ident.get("split_fail", 0), "split_fail": 0.0},
            "identical": ident}


def test_gain_over_time(tmp_path):
    clear_wins = [_gain_row(160 + i, "winner", 0.012 + 0.002 * i, 0.004) for i in range(5)] + [_gain_row(170, "winner", 0.002, 0.01)]
    others = [_gain_row(171, "best", 0.0, 0.05), _gain_row(172, "winner", 0.05, 0.0, identical={})]
    split_wins = [_gain_row(180 + i, "winner", 0.003, 0.01) for i in range(5)]
    tie = [_gain_row(190 + i, "winner", 0.012, 0.004) for i in range(3)] + [_gain_row(195 + i, "winner", 0.002, 0.012) for i in range(3)]
    cases = [{"rounds": clear_wins + others}, clear_wins, {"rounds": split_wins}, {"rounds": tie}, {"rounds": clear_wins[:4] + others}, {}, None, []]
    got = _node_eval(f"{json.dumps(cases)}.map((g) => R.gainOverTime(g))", CORE)
    assert got[0] == got[1] == ("In 5 of 6 crowns most of the gain beyond chance is on sure questions: "
                                "median sure +1.5 · unsure +0.4 points."), got[0]
    assert got[2] == ("In 5 of 5 crowns most of the gain beyond chance is on unsure questions: "
                      "median unsure +1.0 · sure +0.3 points."), got[2]
    assert got[3] == ("Sure and unsure questions each carry more of the gain beyond chance in 3 of 6 crowns: "
                      "median sure +0.7 · unsure +0.8 points."), got[3]
    assert got[4:] == [None, None, None, None], "fewer than 5 crowns with a yardstick: no finding"
    for g in got[:4]:
        assert all(len(x) <= 160 for x in _sentences(g)) and len(_sentences(g)) <= 2, g
        for pat in BAD_WORDS:
            assert not re.search(pat, g), (pat, g)


def test_gain_over_time_on_the_real_file(core, tmp_path):
    path = CORE.parent / "gain_rounds.json"
    if not path.exists():
        pytest.skip("dist/data/gain_rounds.json not built yet")
    gain = json.loads(path.read_text("utf-8"))
    rows = gain if isinstance(gain, list) else gain.get("rounds") or []
    crowns = [r for r in rows if r.get("role") == "winner" and r.get("identical")]
    out = subprocess.run(["node", str(DUMP), str(CORE)], capture_output=True, text=True, check=True, cwd=ROOT)
    got = json.loads(out.stdout)["gainOverTime"]
    if len(crowns) < 5:
        assert got is None, got
        return
    clear = [sum(r["points"].get(k, 0) for k in ("gained", "lost")) - sum(r["identical"].get(k, 0) for k in ("gained", "lost")) for r in crowns]
    split = [sum(r["points"].get(k, 0) for k in ("split_pass", "split_fail")) - sum(r["identical"].get(k, 0) for k in ("split_pass", "split_fail")) for r in crowns]
    k = sum(c > s for c, s in zip(clear, split))
    n = len(crowns)
    lead = f"In {k} of {n} crowns" if 2 * k > n else f"In {n - k} of {n} crowns" if 2 * k < n else f"in {k} of {n} crowns"
    assert got and lead in got, (lead, got)
    for pat in BAD_WORDS:
        assert not re.search(pat, got), (pat, got)


def test_head_to_head_of_round_183(core, tmp_path):
    """The page's count of round 183's entries equals the pipeline's summary in the round index (skipped until it exists)."""
    if not RV_183.exists():
        pytest.skip("dist/data/rv/r000183.json not built yet")
    # the dump reads the round index beside the core it is given, so it runs on the real core here
    out = subprocess.run(["node", str(DUMP), str(CORE), "--rv", "183"], capture_output=True, text=True, check=True, cwd=ROOT)
    d = json.loads(out.stdout)
    chs = d["rv"]["183"]
    assert chs, "no challenger in the round index"
    for ch in chs:
        want, got = ch["summary"], ch["mine"]
        assert got["n"] == want["n"] and got["counts"] == {k: want["counts"].get(k, 0) for k in got["counts"]}, ch["uid"]
        for k in H2H_IDS:
            assert got["points"][k] == pytest.approx(want["points"].get(k, 0.0), abs=1e-9), (ch["uid"], k)
        assert got["gain"] == pytest.approx(want["gain"], abs=1e-9), ch["uid"]
    win = next(ch for ch in chs if ch["role"] == "winner")
    if win["uid"] == 702:
        s = win["mine"]
        assert s["counts"] == {"gained": 178, "lost": 176, "both_pass": 617, "both_fail": 299, "split": 730, "split_pass": 401, "split_fail": 329}
        assert [round(s["points"][k] * 100, 2) for k in ("gained", "lost", "split_pass", "split_fail")] == [8.02, -8.02, 9.33, -7.41]
        assert s["gain"] == pytest.approx(0.019261, abs=5e-7)
        assert s["gain"] == pytest.approx(_row(core, 183)["crown"]["delta"], abs=1e-9)
        if win["identical"]:  # against the round's own yardstick
            ex = win["excess"]
            ident = win["identical"]
            assert ex["clear"] == pytest.approx(s["points"]["gained"] + s["points"]["lost"] - ident.get("gained", 0) - ident.get("lost", 0), abs=1e-12)
            assert ex["split"] == pytest.approx(s["points"]["split_pass"] + s["points"]["split_fail"] - ident.get("split_pass", 0) - ident.get("split_fail", 0), abs=1e-12)
            assert win["sentence"].startswith("sure ") and " · total " in win["sentence"] and win["sentence"].endswith(" points"), win["sentence"]
        else:  # no yardstick: only the counts
            assert win["sentence"] == "won 178 · lost 176 · unsure 730 questions"


# ---------------------------------------------------------------------------------------------------------------
# altered copies


def _with_swaps(core: dict, rounds: set[int]) -> dict:
    """A copy whose pool swapped 6% of the pool out as broken in `rounds` and nothing large anywhere else."""
    sim = copy.deepcopy(core)
    for r in sim["rounds"]:
        pool = r.get("pool")
        if not pool:
            continue
        size = pool.get("active_size") or 10000
        if r["round"] in rounds:
            n = int(size * 0.06)
            pool.update(retired_by_reason={"withdrawn": n, "high": 3}, admitted=n + 3, recycled=n + 3,
                        readmitted_by_reason={"high": n + 3}, admitted_mix={"original": n + 3})
        else:
            pool.update(retired_by_reason={"high": 2}, admitted=2, recycled=2, readmitted_by_reason={"high": 2},
                        admitted_mix={"original": 2})
    return sim


def test_two_swaps_in_the_last_ten_rounds(core, tmp_path):
    L = _latest(core)
    pair = {L - 6, L - 2}
    sim = _with_swaps(core, pair)
    d = _dump(sim, tmp_path, rounds=(L - 6, L - 2, L))
    _check_wording(d)
    for n in sorted(pair):
        sw = _swap(sim, _row(sim, n))
        assert _swap_sentence(sw) in d["rounds"][str(n)]["deck"], d["rounds"][str(n)]
        assert len(_sentences(d["rounds"][str(n)]["deck"])) <= 3
    assert "Before this round" not in d["roundNews"]["deck"], "the latest round swapped nothing large"
    assert [x["round"] for x in _node_eval("R.swaps(core)", tmp_path / "core.json")] == sorted(pair)
    hp = next((p for p in d["problems"] if p["id"] == "headline"), None)
    if hp:
        assert hp["detail"].endswith(_swap_detail(sim)) and f"round {L - 2} alone" in hp["detail"], hp


def test_the_latest_round_is_a_swap(core, tmp_path):
    L = _latest(core)
    sim = _with_swaps(core, {L})
    d = _dump(sim, tmp_path, rounds=(L,))
    _check_wording(d)
    news = d["roundNews"]
    sw = _swap(sim, _row(sim, L))
    assert _swap_sentence(sw) in _sentences(news["deck"]), news["deck"]
    assert news["deck"] == d["rounds"][str(L)]["deck"]
    assert len(_sentences(news["deck"])) <= 3


def test_no_swap_at_all(core, tmp_path):
    sim = _with_swaps(core, set())
    d = _dump(sim, tmp_path, rounds=[r["round"] for r in _window(sim)])
    _check_wording(d)
    assert _node_eval("R.swaps(core)", tmp_path / "core.json") == []
    for n in _news(d):
        assert "Before this round" not in n["deck"], n
    hp = next((p for p in d["problems"] if p["id"] == "headline"), None)
    if hp:
        assert "The swap in round" not in hp["detail"], hp


def test_latest_round_with_no_decision(core, tmp_path):
    sim = copy.deepcopy(core)
    L = _latest(sim)
    row = _row(sim, L)
    row.update(outcome="no_decision", reason="", note="InfraError: solo scoring ended before null and every live LoRA completed",
               n_scored=0, z_values=[], winner_uid=None, crown=None, crown_status=None, crown_fate=None, top_drift=None,
               top_drift_uid=None)
    for e in sim["entries"]:
        if e["round"] == L:
            e.update(status=None, z=None, est=None, drift=None)
    d = _dump(sim, tmp_path)
    _check_wording(d)
    assert d["roundNews"]["headline"] == "No decision.", d["roundNews"]
    assert d["outcome"]["facts"] == [{"label": "Why", "text": "Scoring could not finish because of an infrastructure failure."}]
    assert "infrastructure failure" not in d["roundNews"]["deck"]
    running = next(a for a in d["answers"] if a["id"] == "running")
    assert running["state"] == "alarm" and running["answer"] == f"Round {L} ended with no decision", running
    assert {e["result"] for e in d["roundNews"]["entries"]} <= {"not scored"}


def test_entry_over_the_drift_cap(core, tmp_path):
    sim = copy.deepcopy(core)
    L = _latest(sim)
    ent = next(e for e in sim["entries"] if e["round"] == L and e.get("status") != "winner")
    ent["drift"] = 0.5
    row = _row(sim, L)
    row["top_drift"], row["top_drift_uid"] = 0.5, ent["uid"]
    d = _dump(sim, tmp_path)
    _check_wording(d)
    gaming = next(a for a in d["answers"] if a["id"] == "gaming")
    assert gaming["state"] == "alarm" and f"uid {ent['uid']}" in gaming["answer"] and "drift cap" in gaming["answer"], gaming
    news = d["roundNews"]
    assert news["tone"] == "alarm" and d["outcome"]["state"] == "alarm", news
    assert news["headline"] == d["outcome"]["line"] + ".", news
    assert _sentences(news["deck"])[0] == f"uid {ent['uid']} drifted 2.0 times the cap.", news["deck"]  # the alarm leads
    top = d["entriesToCheck"][0]
    assert (top["round"], top["uid"], top["level"]) == (L, ent["uid"], "alarm")
    assert top["reasons"][0] == "drift 2.0 times the cap", top
    mine = next(e for e in news["entries"] if e["uid"] == ent["uid"])
    assert mine["level"] == "alarm" and mine["flags"][0] == "drift 2.0 times the cap"


def test_round_in_progress(core, tmp_path):
    sim = copy.deepcopy(core)
    L = _latest(sim)
    closed = _row(sim, L)["closed_at"]
    sim["live"] = {"round": L + 1, "phase": "RUNNING", "service_state": "running", "opened_at": closed + 600, "seats": 5,
                   "seat_cap": 6, "skipped": 3, "uids": [1, 2, 3, 4, 5], "pending_crown_round": L, "pending_crown_uid": 702,
                   "queue_seats": 2, "queue_valid_files": 9, "typical_round_s": 5477, "fetched_at": closed + 1200}
    d = _dump(sim, tmp_path)
    _check_wording(d)
    live = d["roundNews"]["live"]
    assert live["text"] == f"Round {L + 1} is running. It retests round {L}{AP}s crown. Usually done in 1 h 31. 5 of 6 seats."
    assert (live["round"], live["startedAt"], live["typicalS"], live["seats"], live["seatCap"]) == (L + 1, closed + 600, 5477, 5, 6)
    assert live["retesting"] == {"round": L, "uid": 702}
    assert d["roundNews"]["round"] == L, "the headline stays on the latest closed round"
    assert _dump({**sim, "live": {**sim["live"], "phase": "APPLY", "pending_crown_round": None}}, tmp_path, "apply.json")[
        "roundNews"]["live"]["text"].startswith(f"Round {L + 1} is applying the result. Usually done in")
    stale = _dump({**sim, "live": {**sim["live"], "round": L}}, tmp_path, "stale.json")
    assert stale["roundNews"]["live"] is None


def test_benchmarks_missing_and_present(core, tmp_path):
    sim = copy.deepcopy(core)
    sim.pop("benchmarks", None)
    d = _dump(sim, tmp_path)
    assert d["errors"] == []
    assert d["boardRows"]["bench"]["reading"] is None and "No benchmark result yet" in d["boardRows"]["bench"]["context"]
    L = _latest(core)
    sim["benchmarks"] = {
        "benchmarks": ["a", "b", "c", "d", "e", "f"],
        "launch": {"round": None, "uid": None, "kind": "launch", "score": 0.4811, "se": 0.02, "n_benchmarks": 6, "run_at": 1},
        "models": [{"round": L - 51, "uid": 1, "kind": "merged", "score": 0.7704, "se": 0.02, "n_benchmarks": 6, "run_at": 2},
                   {"round": L - 9, "uid": 2, "kind": "merged", "score": 0.7710, "se": 0.02, "n_benchmarks": 6, "run_at": 3},
                   {"round": L + 5, "uid": 3, "kind": "merged", "score": 0.9, "se": 0.02, "n_benchmarks": 6, "run_at": 4}],
        "updated_at": 5,
    }
    row = _dump(sim, tmp_path, "bench.json")["boardRows"]["bench"]
    assert row["reading"] == "77.1%" and row["round"] == L - 9
    assert row["context"] == f"average of six public benchmarks, after round {L - 9}. Launch model: 48%."


def test_quiet_when_nothing_changed_recently(core, tmp_path):
    sim = copy.deepcopy(core)
    for t in sim["tripwires"]:
        t["changed_recently"] = False
    d = _dump(sim, tmp_path)
    _check_wording(d)
    L = _latest(core)
    row = _row(core, L)
    cap, watch = core["meta"].get("drift_cap", 0.25), core["meta"].get("drift_watch", 0.05)
    mine = [e for e in core["entries"] if e["round"] == L]
    live_gaming = any((e.get("drift") or 0) > watch or e.get("anchor_check") == "vetoed" or e.get("status") == "duplicate"
                      for e in mine) or (row.get("top_drift") or 0) > watch
    live_running = row["outcome"] == "no_decision" or row["seats"] < 4
    for a in d["answers"]:
        if (a["id"] == "gaming" and live_gaming) or (a["id"] == "running" and live_running):
            continue
        assert a["state"] in ("ok", "open"), a
    assert all(r["tone"] == "ok" for r in d["boardRows"].values())
    assert cap > watch


def test_a_worse_state_is_news_and_an_easing_is_not(core, tmp_path):
    def with_broken(states: list[str], recent: bool) -> dict:
        sim = copy.deepcopy(core)
        t = next(x for x in sim["tripwires"] if x["id"] == "broken_cleanup")
        L = _latest(sim)
        t["series"] = [{"round": L - len(states) + 1 + i, "value": 0.09, "state": s} for i, s in enumerate(states)]
        t["state"], t["prev_state"], t["changed_recently"] = states[-1], states[-2], recent
        return sim

    worse = _dump(with_broken(["watch", "watch", "watch", "watch", "alarm"], True), tmp_path, "worse.json")
    test = next(a for a in worse["answers"] if a["id"] == "test")
    assert test["state"] == "alarm" and test["stateLabel"] == "Alarm", test
    assert worse["boardRows"]["swapped"]["tone"] == "alarm"
    eased = _dump(with_broken(["alarm", "alarm", "alarm", "watch", "watch"], True), tmp_path, "eased.json")
    test = next(a for a in eased["answers"] if a["id"] == "test")
    assert test["state"] == "open" and test["stateLabel"] == "Open problem", test
    assert eased["boardRows"]["swapped"]["tone"] == "ok"
    # the open problem `broken` follows the one broken-share reading, not the pipeline's reading of the cleanup
    for d in (worse, eased):
        p = next((x for x in d["problems"] if x["id"] == "broken"), None)
        assert (p is not None) == (d["brokenReading"] is not None and d["brokenReading"]["value"] > 0.05)
        assert p is None or p["state"] == "open", p


# ---------------------------------------------------------------------------------------------------------------
# thin or broken data never throws


def test_fixture_build(tmp_path):
    if not FIXTURE.exists():
        pytest.skip("dist_fixture/data/core.json not built")
    fx = json.loads(FIXTURE.read_text("utf-8"))
    d = _dump(fx, tmp_path, rounds=[r["round"] for r in fx["rounds"]])
    _check_wording(d)
    assert [a["id"] for a in d["answers"]] == list(QUESTIONS)
    if fx.get("live") and fx["live"]["round"] > fx["meta"]["latest_round"]:
        assert d["roundNews"]["live"]["text"].startswith(f"Round {fx['live']['round']} is ")
    for n, o in d["outcomes"].items():
        if o:
            assert d["rounds"][n]["headline"] == o["line"] + "."


def test_few_rounds(core, tmp_path):
    first = _window(core)[0]["round"]
    d = _dump(_truncate(core, first + 3), tmp_path, rounds=(first, first + 1, first + 2))
    _check_wording(d)
    assert d["roundNews"]["round"] == first + 2
    assert [a["id"] for a in d["answers"]] == list(QUESTIONS)
    assert " in 3 rounds on the same questions." in next(a for a in d["answers"] if a["id"] == "model")["support"]
    assert all(d["rounds"][str(n)]["headline"] for n in (first, first + 1, first + 2))


def test_missing_data(core, tmp_path):
    sim = copy.deepcopy(core)
    for r in sim["rounds"]:
        for k in ("rollout", "pool", "top_drift", "top_drift_uid", "core_pass", "core_untrained_pass", "same_model_gap",
                  "wall_total_s", "noise_crown_prob"):
            r[k] = None
    sim["entries"], sim["batches"], sim["consensus_wrong"], sim["flagged_entries"] = [], [], [], []
    for k in ("live", "audit", "generator", "cleanup", "difficulty_now", "benchmarks", "judge"):
        sim[k] = None
    sim["tripwires"], sim["z_eras"], sim["markers"] = [], [], []
    d = _dump(sim, tmp_path, rounds=[r["round"] for r in _window(sim)])
    _check_wording(d)
    assert d["boardRows"]["bench"]["reading"] is None and d["boardRows"]["keys"]["reading"] is None
    assert d["brokenReading"] is None and d["fileReviews"] == [] and d["keyChecks"]["rows"] == []
    for o in d["outcomes"].values():
        assert o["line"] and isinstance(o["facts"], list), o


@pytest.mark.parametrize("judge", [None, {}, {"suspects": None, "audit": None, "files": None, "form_rounds": None, "form_overall": None},
                                   {"suspects": [{"qid": 5}], "audit": {"n": "x"}, "files": [{"round": "x"}], "form_rounds": [None],
                                    "form_overall": {"checked": "x"}},
                                   {"form_overall": {"checked": 5, "wrong": 1, "wrong_share": None}},
                                   {"form_overall": []}])
def test_odd_judge_parts(core, judge, tmp_path):
    d = _dump(_with_judge(core) | {"judge": judge, "question_states": ["odd"]}, tmp_path)
    _check_wording(d)
    assert d["brokenReading"]["source"] == "audit" and d["fileReviews"] == []
    assert all(r["state"] in ("in use", "withdrawn", "retired") for r in d["keyChecks"]["rows"])


@pytest.mark.parametrize("doc", [{}, [], {"meta": {"latest_round": 3}, "rounds": [], "entries": None, "tripwires": "x"}])
def test_empty_or_odd_cores(doc, tmp_path):
    d = _dump(doc, tmp_path, rounds=(1,))
    assert d["errors"] == []
    assert d["roundNews"]["headline"] == "No round has closed yet." and d["roundNews"]["live"] is None
    assert d["rounds"]["1"] is None and d["outcome"] is None and d["outcomes"] == {}
    assert [a["id"] for a in d["answers"]] == list(QUESTIONS) and d["problems"] == [] and d["entriesToCheck"] == []
    assert set(d["boardRows"]) == set(BOARD)
    assert d["keyChecks"]["rows"] == [] and d["keyChecks"]["known"] is False and d["brokenReading"] is None


def test_broken_tile_is_the_pages_reading(core, dumped):
    """The pipeline's broken-share reading (tripwires.broken_cleanup) and the page's (brokenReading) are one rule: the
    same value, and a state that is not normal while the page lists the broken share as an open problem."""
    tile = next(t for t in core["tripwires"] if t["id"] == "broken_cleanup")
    br = dumped["brokenReading"]
    if br is None:
        assert tile["state"] == "unknown" and tile["value"] is None, tile
        return
    assert tile["value"] is not None and abs(tile["value"] - br["value"]) <= 1e-9, (tile, br)
    if any(p["id"] == "broken" for p in dumped["problems"]):
        assert tile["state"] != "ok", tile
