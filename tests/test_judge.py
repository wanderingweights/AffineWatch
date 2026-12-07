"""The judging job without the network: schema parsing, the cache, the hard daily cap, the two-judge agreement
rule, and that the API key never reaches a log, the cache or a derived file."""

from __future__ import annotations

import datetime as dt
import json
import threading
from pathlib import Path

import orjson
import pytest
from pydantic import ValidationError

from affinewatch import config
from affinewatch.judge import cache as cache_mod
from affinewatch.judge import client as client_mod
from affinewatch.judge import engine as engine_mod
from affinewatch.judge import items as items_mod
from affinewatch.judge import failures as failures_mod
from affinewatch.judge import guess as guess_mod
from affinewatch.judge import history as history_mod
from affinewatch.judge import jevscan
from affinewatch.judge import prompts as prompts_mod
from affinewatch.judge import run as run_mod
from affinewatch.judge import schema as schema_mod
from affinewatch.judge import topics as topics_mod
from affinewatch.judge.schema import AuditOutput, FailureRow, FileOutput, FileReview, JudgeSummary, QuestionVerdict, QuoteOutput
from affinewatch import catalog, entry_view
from affinewatch import fulltext as fulltext_mod
from affinewatch.models import Core, EntryQuestion, EntryShard, GuessVerdict, GuessVerdicts, QuestionFile

FAKE_KEY = "sk-test-" + "0123456789abcdef" * 4


@pytest.fixture(autouse=True)
def _no_real_answers(monkeypatch):
    """The model's answers come from the repo's real rollout facts unless a test supplies its own."""
    monkeypatch.setattr(failures_mod, "head_stats", lambda rounds=None: ({}, []))

JUDGES = engine_mod.Judges(a="judge/a", b="judge/b", b_fallback="judge/c", classifier="judge/cls")
PRICES = {m: client_mod.Price(prompt=1e-7, completion=1e-6) for m in ("judge/a", "judge/b", "judge/c", "judge/cls")}
# what OpenRouter's public model list would say about the test models (a run fetches it)
PRICE_LIST = orjson.dumps({"data": [{"id": m, "pricing": {"prompt": str(p.prompt), "completion": str(p.completion)}}
                                    for m, p in PRICES.items()]})


class FakeTransport(client_mod.Transport):
    """Answers every call with a fixed verdict per model; each call costs ``cost`` dollars."""

    def __init__(self, verdicts: dict[str, str], cost: float = 0.001, fail_models: set[str] | None = None,
                 content: str | None = None) -> None:
        super().__init__(FAKE_KEY)
        self.verdicts = verdicts
        self.cost = cost
        self.fail = fail_models or set()
        self.content = content
        self.calls: list[str] = []
        self.bodies: list[dict] = []

    def post(self, path, body, timeout):
        m = body["model"]
        self.calls.append(m)
        self.bodies.append(body)
        if m in self.fail:  # a body that echoes the key, as a careless proxy might
            return 400, f'{{"error": "bad key {FAKE_KEY}"}}'.encode()
        props = body["response_format"]["json_schema"]["schema"]["properties"] if "response_format" in body else \
            {"label": {}}
        fill = {"verdict": self.verdicts.get(m), "confidence": "high", "reason": "because", "my_answer": "42",
                "answer": "42", "work": "steps", "cause": self.verdicts.get("cause", "slip"), "notes": "", "answer_guess": False, "probability": 0.5, "label": self.verdicts.get("label", "Short label"),
                "agree": self.verdicts.get(m) == self.verdicts.get("judge/a"),
                "evidence": [{"item": "row 3", "quote": "the answer is 7"}, {"item": "row 3", "quote": "not in the text"}]}
        out = {k: fill[k] for k in props}
        content = self.content if self.content is not None else "```json\n" + json.dumps(out) + "\n```"
        return 200, orjson.dumps({"id": "gen-1", "model": m, "choices": [{"message": {"content": content}}],
                                  "usage": {"prompt_tokens": 100, "completion_tokens": 50, "cost": self.cost}})

    def get(self, path, timeout):
        return 404, b""


def make_engine(tmp_path: Path, t: FakeTransport, cap: float = 10.0) -> tuple[engine_mod.Engine, client_mod.Client]:
    budget = client_mod.Budget(cap, ledger=tmp_path / "ledger.jsonl")
    c = client_mod.Client(t, budget, PRICES, sleep=lambda s: None)
    return engine_mod.Engine(c, cache_mod.Cache(tmp_path / "cache"), JUDGES), c


def audit_item(i: int = 0) -> items_mod.AuditItem:
    return items_mod.AuditItem(qid=f"gen:{i}", round=184, group="miner", day="2026-11-29", problem=f"What is {i}+1?",
                               key=str(i + 1))


# ---------------------------------------------------------------------------------------------------------
# Schema parsing


def test_parse_json_object_tolerates_fences_and_preambles():
    assert client_mod.parse_json_object('```json\n{"a": 1}\n```') == {"a": 1}
    assert client_mod.parse_json_object('Here it is: {"a": {"b": 2}} done') == {"a": {"b": 2}}
    with pytest.raises(ValueError):
        client_mod.parse_json_object("no json here")


def test_outputs_are_strict():
    ok = {"my_answer": "3", "verdict": "wrong_key", "confidence": "low", "reason": "x"}
    assert AuditOutput.model_validate(ok).verdict == "wrong_key"
    with pytest.raises(ValidationError):
        AuditOutput.model_validate({**ok, "verdict": "maybe"})
    with pytest.raises(ValidationError):
        AuditOutput.model_validate({**ok, "extra": 1})


def test_strict_schema_inlines_refs():
    s = client_mod.strict_schema(FileOutput)
    text = json.dumps(s)
    assert "$ref" not in text and "$defs" not in text
    assert s["additionalProperties"] is False
    assert s["properties"]["evidence"]["items"]["additionalProperties"] is False
    assert set(s["required"]) == {"verdict", "confidence", "reason", "notes", "evidence"}


def test_bad_reply_gets_one_more_call_then_fails(tmp_path):
    t = FakeTransport({"judge/a": "ok"}, content="I think it is fine.")
    eng, c = make_engine(tmp_path, t)
    assert eng.audit(audit_item()) is None
    assert len(t.calls) == 2 and c.failed == 1 and eng.errors


# ---------------------------------------------------------------------------------------------------------
# Agreement


@pytest.mark.parametrize("task,a,b,final,status,agreed", [
    ("audit", "ok", None, "ok", "single", None),
    ("audit", "wrong_key", "wrong_key", "wrong_key", "agreed", True),
    ("audit", "ill_posed", "multiple_answers", "ill_posed", "agreed", True),  # both broken
    ("audit", "partial_key", "ok", "disputed", "disputed", False),
    ("suspect", "model_wrong", "key_ok", "model_wrong", "agreed", True),  # both: the key is right
    ("suspect", "wrong_key", "model_wrong", "disputed", "disputed", False),
    ("form", "wrong", "equivalent", "disputed", "disputed", False),
    ("file", "suspicious", "smuggling", "disputed", "disputed", False),
    ("file", "smuggling", "smuggling", "smuggling", "agreed", True),
])
def test_decide(task, a, b, final, status, agreed):
    assert engine_mod.decide(task, a, b) == (final, status, agreed)


def test_benign_verdict_needs_no_second_judge(tmp_path):
    t = FakeTransport({"judge/a": "ok", "judge/b": "wrong_key"})
    eng, _ = make_engine(tmp_path, t)
    v = eng.audit(audit_item())
    assert t.calls == ["judge/a"]
    assert (v.verdict, v.status, v.agreed, v.broken, v.b) == ("ok", "single", None, False, None)


def test_flag_confirmed_by_second_judge(tmp_path):
    t = FakeTransport({"judge/a": "wrong_key", "judge/b": "wrong_key"})
    eng, _ = make_engine(tmp_path, t)
    v = eng.audit(audit_item())
    assert t.calls == ["judge/a", "judge/b"]
    assert (v.verdict, v.status, v.agreed, v.broken, v.key_ruling) == ("wrong_key", "agreed", True, True, "key_wrong")
    assert v.b.agree is True and v.b.model == "judge/b"
    # judge B sees A's ruling after the question
    user_b = t.bodies[1]["messages"][1]["content"]
    assert "Their verdict: wrong_key" in user_b and user_b.index("Question:") < user_b.index("Their verdict")


def test_flag_disputed_is_not_counted_broken(tmp_path):
    t = FakeTransport({"judge/a": "ill_posed", "judge/b": "ok"})
    eng, _ = make_engine(tmp_path, t)
    v = eng.audit(audit_item())
    assert (v.verdict, v.status, v.agreed, v.broken) == ("disputed", "disputed", False, None)
    draws = items_mod.AuditDraws(days={"2026-11-29": [items_mod.AuditPick(qid="gen:0", round=184, group="miner")]})
    ra = run_mod.rolling_audit(draws, {("2026-11-29", "gen:0"): v})
    assert (ra.n, ra.broken, ra.disputed, ra.pending) == (1, 0, 1, 0)


def test_second_judge_falls_back(tmp_path, capsys):
    t = FakeTransport({"judge/a": "wrong_key", "judge/b": "wrong_key", "judge/c": "wrong_key"}, fail_models={"judge/b"})
    eng, _ = make_engine(tmp_path, t)
    v = eng.audit(audit_item())
    assert v.status == "agreed" and v.b.model == "judge/c"
    assert FAKE_KEY not in capsys.readouterr().out


def test_quotes_are_checked_against_the_excerpt(tmp_path):
    it = items_mod.FileItem(target="crowned_file", round=183, uid=7, excerpts=[
        items_mod.Excerpt(label="row 3", text="Training target:\nso   the answer is 7.", source="train_row", round=183,
                          row=3, qid="gen:1")])
    qs = engine_mod.Engine.quotes(it, [QuoteOutput(item="Row 3", quote="the answer is 7"),
                                       QuoteOutput(item="row 3", quote="invented"),
                                       QuoteOutput(item="row 3", quote="the answer is 7")])
    assert [(q.row, q.verified, q.source) for q in qs] == [(3, True, "train_row"), (3, False, "train_row")]


# ---------------------------------------------------------------------------------------------------------
# Cache and budget


def test_cache_hits_cost_nothing(tmp_path):
    t = FakeTransport({"judge/a": "wrong_key", "judge/b": "wrong_key"})
    eng, c = make_engine(tmp_path, t)
    first = eng.audit(audit_item())
    eng2, c2 = make_engine(tmp_path, t)
    second = eng2.audit(audit_item())
    assert len(t.calls) == 2 and c2.calls == 0 and eng2.hits == 2
    assert first.model_dump() == second.model_dump()
    # a changed key is a different item
    it = audit_item().model_copy(update={"key": "99"})
    eng2.audit(it)
    assert len(t.calls) == 4


def test_offline_reads_only_the_cache(tmp_path):
    eng = engine_mod.Engine(None, cache_mod.Cache(tmp_path / "cache"), JUDGES)
    assert eng.audit(audit_item()) is None


def test_budget_cap_stops_cleanly_and_carries_the_backlog(tmp_path):
    # each call costs $0.01 and reserves 1.5 * (2000 * 4e-6 + prompt) ~= $0.012; cap $0.035 allows 3 calls, not 4
    t = FakeTransport({"judge/a": "ok"}, cost=0.01)
    budget = client_mod.Budget(0.035, ledger=tmp_path / "ledger.jsonl")
    prices = {"judge/a": client_mod.Price(prompt=1e-7, completion=4e-6)}
    c = client_mod.Client(t, budget, prices, sleep=lambda s: None)
    engine_mod.MAX_TOKENS["audit"], saved = 2000, engine_mod.MAX_TOKENS["audit"]
    try:
        eng = engine_mod.Engine(c, cache_mod.Cache(tmp_path / "cache"), JUDGES)
        out = [eng.audit(audit_item(i)) for i in range(10)]
    finally:
        engine_mod.MAX_TOKENS["audit"] = saved
    done = [v for v in out if v is not None]
    assert len(done) == 3 and out[3:] == [None] * 7
    assert budget.exhausted and len(t.calls) == 3
    assert budget.today <= 0.035
    # the ledger carries the spend over to a second run the same day, which then cannot call at all
    b2 = client_mod.Budget(0.035, ledger=tmp_path / "ledger.jsonl", day=budget.day)
    assert b2.spent_before == pytest.approx(0.03)
    with pytest.raises(client_mod.BudgetExhausted):
        b2.reserve(0.01)


def test_reservation_waits_for_calls_in_flight():
    b = client_mod.Budget(1.0)
    b.reserve(0.6)
    got: list[str] = []
    th = threading.Thread(target=lambda: (b.reserve(0.6), got.append("reserved")))
    th.start()
    th.join(0.2)
    assert got == []  # 0.6 in flight + 0.6 > 1.0: waits rather than failing
    b.settle(0.6, client_mod.LedgerLine(at=0, day=b.day, model="m", cost_usd=0.1, cost_source="usage"))
    th.join(2)
    assert got == ["reserved"] and b.in_flight == 1 and not b.exhausted


def test_wilson():
    iv = run_mod.wilson(3, 50)
    assert iv.value == pytest.approx(0.06) and 0.01 < iv.lo < 0.06 < iv.hi < 0.17
    assert run_mod.wilson(0, 0).n == 0


def test_allocate_is_proportional_and_exact():
    a = items_mod.allocate({"gen": 8090, "dapo": 3162, "nmv2": 967, "math": 563, "dmath": 449, "polaris": 378,
                            "crys": 173, "omr": 7}, 200)
    w = {"gen": 8090, "dapo": 3162, "nmv2": 967, "math": 563, "dmath": 449, "polaris": 378, "crys": 173, "omr": 7}
    assert sum(a.values()) == 200 and a["omr"] == 0
    assert all(abs(a[k] - 200 * w[k] / sum(w.values())) < 1 for k in w)


# ---------------------------------------------------------------------------------------------------------
# A whole run, with every path in a temporary home; the key must appear nowhere


def test_full_run_never_leaks_the_key(tmp_path, monkeypatch, capsys):
    for name in ("CACHE", "DERIVED", "STATE"):
        monkeypatch.setattr(config, name, tmp_path / name.lower())
    monkeypatch.setattr(run_mod.catalog_mod, "load_catalog", lambda: None)
    sus = items_mod.SuspectItem(qid="dapo:1", group="original", problem="Find x.", key="48", consensus="8", share=0.9,
                                n_rollouts=16)
    monkeypatch.setattr(items_mod, "suspect_items", lambda cat, limit=None: [sus])
    monkeypatch.setattr(items_mod, "draw_audit", lambda day, draws, n=50, cat=None: [
        items_mod.AuditPick(qid="gen:0", round=184, group="miner")])
    monkeypatch.setattr(items_mod, "audit_items", lambda draws, cat, days=None: [audit_item().model_copy(update={"day": client_mod.utc_day()})])
    form = items_mod.FormItem(qid="gen:5", round=183, role="head", sample=0, answer="1/2", key="0.5", problem="Half?",
                              passes=3)
    monkeypatch.setattr(items_mod, "form_rounds", lambda cat, per_round=20, rounds=None: [
        items_mod.FormCounts(round=183, flagged=10, picked=[form], pairs=4)])
    fi = items_mod.FileItem(target="crowned_file", round=183, uid=7, excerpts=[items_mod.Excerpt(
        label="row 3", text="so the answer is 7", source="train_row", round=183, row=3)])
    monkeypatch.setattr(items_mod, "file_items", lambda cat, limit=None: [fi])

    class Switch(FakeTransport):  # per-task verdicts for judge A / C
        def post(self, path, body, timeout):
            name = body["response_format"]["json_schema"]["name"]
            v = {"SolveOutput": None, "SuspectOutput": "wrong_key", "AuditOutput": "ok",
                 "FormOutput": "wrong", "FormSecond": "wrong", "FileOutput": "smuggling",
                 "FileSecondCheck": "smuggling"}[name]
            self.verdicts = {"judge/a": v, "judge/b": v, "judge/c": v}
            return super().post(path, body, timeout)

    sw = Switch({}, fail_models={"judge/b"})
    monkeypatch.setattr(run_mod, "ALL_TASKS", ["suspect", "form", "audit", "file"])
    opts = run_mod.Options(cap_usd=1.0, judges=JUDGES, concurrency=2, tasks=["suspect", "form", "audit", "file"])
    rep = run_mod.run(opts, transport=sw, fetch_prices=lambda url: PRICE_LIST)
    s = rep.summary

    assert [(v.qid, v.verdict, v.status, v.key_ruling, v.b.model) for v in s.suspects] == [
        ("dapo:1", "wrong_key", "agreed", "key_wrong", "judge/c")]
    assert (s.audit.n, s.audit.broken, s.audit.by_group["miner"].n) == (1, 0, 1)
    fr = s.form_rounds[0]
    assert fr.model_dump(include={"round", "flagged", "sampled", "checked", "same", "wrong", "unresolved",
                                  "passes_checked", "passes_wrong", "pairs"}) == {
        "round": 183, "flagged": 10, "sampled": 1, "checked": 1, "same": 0, "wrong": 1, "unresolved": 0,
        "passes_checked": 3, "passes_wrong": 3, "pairs": 4}
    assert fr.passes_wrong_est == 10.0 and fr.note == "sampled 1 of 4 answer pairs, extrapolated"
    assert s.form_overall.wrong == 1 and s.form_overall.passes_wrong_est == 10.0
    f = s.files[0]
    assert (f.verdict, f.rows_read) == ("smuggling", 1) and [q.verified for q in f.evidence] == [True, False]
    assert s.spend.today_usd > 0 and s.spend.backlog == {}
    assert s.spend.runs[-1].calls == rep.run.calls > 0

    # what the build reads
    loaded = run_mod.load_summary()
    assert loaded is not None and loaded.model_dump() == s.model_dump()
    assert run_mod.load_question_verdicts()["dapo:1"].task == "suspect"
    assert Core.model_fields["judge"].default is None and QuestionFile.model_fields["llm_verdict"].default is None
    JudgeSummary.model_validate({})  # every part optional

    out = capsys.readouterr()
    assert FAKE_KEY not in out.out + out.err
    for p in tmp_path.rglob("*"):
        if p.is_file():
            assert FAKE_KEY.encode() not in p.read_bytes(), p


def test_redact():
    client_mod.KEYS_SEEN.add(FAKE_KEY)
    assert FAKE_KEY not in client_mod.redact(f"Bearer {FAKE_KEY} failed")
    assert "sk-" + "a" * 40 not in client_mod.redact("x sk-" + "a" * 40)


def test_an_empty_key_is_refused():
    with pytest.raises(client_mod.NoKey):
        client_mod.Transport("  ")


def test_plain_openai_endpoints_get_no_openrouter_extras(tmp_path):
    class Plain(FakeTransport):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            self.openrouter = False

    t = Plain({"other/model": "ok"}, cost=0.001)
    budget = client_mod.Budget(10.0, ledger=tmp_path / "ledger.jsonl")
    c = client_mod.Client(t, budget, {}, sleep=lambda s: None,
                          default_price=client_mod.configured_price(1.0, 2.0))
    o, reply = c.ask("other/model", "sys", "user", AuditOutput, max_tokens=100)
    assert not {"provider", "usage", "reasoning"} & set(t.bodies[0]) and "response_format" in t.bodies[0]
    assert reply.cost_usd == 0.001  # the reported cost when there is one
    assert c.price("other/model") == client_mod.Price(prompt=1e-6, completion=2e-6)
    assert client_mod.Client(t, budget, {}).price("x") == client_mod.PRICE_MAX  # no configured price


# ---------------------------------------------------------------------------------------------------------
# Suspect keys: blind solve, independent second judge


def suspect_item(**kw) -> items_mod.SuspectItem:
    # dapo:12144: the key (48) is right; the model forgets orderings and says 8
    base = dict(qid="dapo:12144", group="original", problem="How many ordered ways ...?", key="48", consensus="8",
                share=0.94, n_rollouts=16)
    return items_mod.SuspectItem(**{**base, **kw})


def test_suspect_judges_solve_blind(tmp_path):
    t = FakeTransport({"judge/a": "wrong_key", "judge/b": "wrong_key"})
    eng, _ = make_engine(tmp_path, t)
    v = eng.suspect(suspect_item())
    names = [b["response_format"]["json_schema"]["name"] for b in t.bodies]
    assert names == ["SolveOutput", "SuspectOutput", "SolveOutput", "SuspectOutput"]
    for i in (0, 2):  # the blind solves see the question only
        user = t.bodies[i]["messages"][1]["content"]
        assert "48" not in user and "Model's common answer" not in user and "Answer key" not in user
    # B rules without ever seeing A's ruling
    assert all("Their verdict" not in m["content"] for b in t.bodies[2:] for m in b["messages"])
    assert (v.verdict, v.status, v.key_ruling, v.consensus) == ("wrong_key", "agreed", "key_wrong", "8")


def test_suspect_key_wrong_needs_both_judges(tmp_path):
    t = FakeTransport({"judge/a": "wrong_key", "judge/b": "model_wrong"})
    eng, _ = make_engine(tmp_path, t)
    v = eng.suspect(suspect_item())
    assert (v.verdict, v.status, v.agreed, v.key_ruling) == ("disputed", "disputed", False, "unclear")


def test_suspect_key_correct_stands_alone(tmp_path):
    t = FakeTransport({"judge/a": "model_wrong"})
    eng, _ = make_engine(tmp_path, t)
    v = eng.suspect(suspect_item())
    assert len(t.calls) == 2 and (v.verdict, v.status, v.key_ruling) == ("model_wrong", "single", "key_right")


@pytest.mark.parametrize("a,b,ruling", [("both_wrong", "wrong_key", "key_wrong"), ("needs_figure", "ill_posed", "unclear")])
def test_suspect_coarse_agreement(a, b, ruling):
    final, status, _ = engine_mod.decide("suspect", a, b)
    assert status == "agreed" and engine_mod.key_ruling(final) == ruling


def test_shape_hint_and_soft_fields():
    h = client_mod.shape_hint(AuditOutput)
    assert '"verdict": one of "ok"' in h and '"reason": string' in h
    d = client_mod.fill_soft_fields(AuditOutput, {"verdict": "ok", "reason": "r"})
    assert AuditOutput.model_validate(d).confidence == "low"
    with pytest.raises(ValidationError):  # a missing ruling is never filled in
        AuditOutput.model_validate(client_mod.fill_soft_fields(AuditOutput, {"reason": "r"}))


# ---------------------------------------------------------------------------------------------------------
# Topic tags (the classifier), failure causes, PR labels


class FakeClassifier(FakeTransport):
    """Answers classification calls from their JSON schema: ``choose(prompt, property) -> label`` for the label
    properties, ``probs`` for yes/no probabilities, 0.9 for every confidence."""

    def __init__(self, choose=None, probs=None, cost: float = 0.0005) -> None:
        super().__init__({}, cost=cost)
        self.choose = choose or (lambda prompt, prop, enum: enum[0])
        self.probs = probs or {}
        self.prompts: list[str] = []

    def post(self, path, body, timeout):
        self.calls.append(body["model"])
        self.bodies.append(body)
        prompt = body["messages"][1]["content"]
        self.prompts.append(prompt)
        props = body["response_format"]["json_schema"]["schema"]["properties"]
        out = {}
        for k, v in props.items():
            if "enum" in v:
                out[k] = self.choose(prompt, k, v["enum"])
            elif k.endswith("_confidence"):
                out[k] = 0.9
            else:
                out[k] = self.probs(prompt, k) if callable(self.probs) else self.probs.get(k, 0.05)
        return 200, orjson.dumps({"id": "g", "model": body["model"], "choices": [{"message": {"content": json.dumps(out)}}],
                                  "usage": {"prompt_tokens": 100, "completion_tokens": 20, "cost": self.cost}})


def classifier_for(tmp_path: Path, t: FakeTransport, cap: float = 1.0) -> topics_mod.Classifier:
    budget = client_mod.Budget(cap, ledger=tmp_path / "ledger.jsonl")
    return topics_mod.Classifier(client_mod.Client(t, budget, PRICES, sleep=lambda s: None), "judge/cls")


class _Q:
    def __init__(self, problem):
        self.problem = problem


class _Cat:
    def __init__(self, texts):
        self.questions = {k: _Q(v) for k, v in texts.items()}

    def __len__(self):
        return len(self.questions)


def test_topic_tags_map_labels_and_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "CACHE", tmp_path / "cache")
    cat = _Cat({"gen:1": "Find n mod 7.", "gen:2": "Find n mod 7.", "gen:3": "In the figure, find x."})
    pick = {"topic": "number theory", "difficulty": "competition", "quality": "needs figure"}
    t = FakeClassifier(choose=lambda prompt, prop, enum: pick[prop])
    cl = classifier_for(tmp_path, t)
    tags, rep = topics_mod.tag_catalog(cat, "judge/cls", cl)
    assert len(t.calls) == 2 and rep.tagged_now == 2  # a shared text is tagged once
    schema = t.bodies[0]["response_format"]["json_schema"]["schema"]
    assert "number theory" in schema["properties"]["topic"]["enum"] and "quality_confidence" in schema["required"]
    tg = tags["gen:2"]
    assert (tg.topic, tg.difficulty, tg.quality, tg.model) == ("number_theory", "competition", "needs_figure", "judge/cls")
    assert tg.probabilities["topic"] == {"number_theory": 0.9} and tg.confidence["quality"] == 0.9
    assert cl.client.budget.spent == pytest.approx(2 * 0.0005)
    t2 = FakeClassifier()
    tags2, rep2 = topics_mod.tag_catalog(cat, "judge/cls", classifier_for(tmp_path, t2))
    assert t2.calls == [] and rep2.cached == 3 and tags2["gen:1"] == tags["gen:1"]
    assert FAKE_KEY.encode() not in (tmp_path / "cache" / "judge" / "topics.jsonl").read_bytes()
    tags3, rep3 = topics_mod.tag_catalog(cat, "other/model", None)  # another model: its own cache keys
    assert tags3 == {} and rep3.missing == 2


def test_topic_tags_without_a_classifier_read_the_cache_only(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "CACHE", tmp_path / "cache")
    tags, rep = topics_mod.tag_catalog(_Cat({"gen:1": "x"}), "judge/cls", None)
    assert tags == {} and rep.missing == 1 and rep.tagged_now == 0


def test_failure_mechanical_causes():
    q = failures_mod.QStats
    assert failures_mod.mechanical(q(qid="a", attempts=6, capped=3)) == "ran_out_of_length"
    assert failures_mod.mechanical(q(qid="a", attempts=6, no_answer=4)) == "no_answer"
    assert failures_mod.mechanical(q(qid="a", attempts=6, passes=1, format_mismatch=3)) == "format_mismatch"
    assert failures_mod.mechanical(q(qid="a", attempts=6, capped=1)) is None
    tag = topics_mod.TopicTag(quality="ambiguous", quality_p=0.7)
    assert failures_mod.text_cause(tag) == "ambiguous"
    assert failures_mod.text_cause(tag.model_copy(update={"quality_p": 0.4})) is None


def test_failure_summary_groups_and_examples():
    stats = {"gen:1": failures_mod.QStats(qid="gen:1", attempts=6, capped=4),
             "dapo:2": failures_mod.QStats(qid="dapo:2", attempts=5, passes=1),
             "dapo:3": failures_mod.QStats(qid="dapo:3", attempts=5)}
    tags = {"gen:1": topics_mod.TopicTag(topic="geometry"), "dapo:2": topics_mod.TopicTag(topic="algebra")}
    judged = {"dapo:2": FailureRow(qid="dapo:2", judged="slip", reason="sign error", round=184, sample=0)}
    s = failures_mod.summarise(stats, [183, 184], tags, judged)
    assert (s.n, s.never_passed, s.judged, s.to_judge) == (3, 2, 1, 2)
    assert s.by_cause == {"ran_out_of_length": 1, "slip": 1, "unexplained": 1}
    assert s.by_topic["geometry"].by_cause == {"ran_out_of_length": 1} and s.by_topic["untagged"].n == 1
    assert s.by_group["original"].n == 2 and s.examples["slip"] == ["dapo:2"]
    assert s.cause_group["slip"] == "model" and s.cause_method["ran_out_of_length"] == "mechanical"


def test_pr_label_falls_back_to_trimmed_title(tmp_path):
    t = FakeTransport({"label": "This label is far too long to fit within forty characters"})
    eng, _ = make_engine(tmp_path, t)
    title = "[Affine] Miner onboarding: live contract, boto3, processor files, docs"
    label = eng.pr_label("judge/a", 318, "abc", title, "body", ["v2/x.py"])
    assert label == "Miner onboarding: live contract, boto3" and len(label) <= 40
    assert "response_format" not in t.bodies[0]  # the label model is asked without a strict schema
    t2 = FakeTransport({"label": "Crown bar raised to 1.5"})
    eng2, _ = make_engine(tmp_path / "2", t2)
    assert eng2.pr_label("judge/a", 319, "def", "Raise z_crown", "", []) == "Crown bar raised to 1.5"


# ---------------------------------------------------------------------------------------------------------
# Failure readings of "key wrong" go to the two-judge key check


class _CatQ:
    def __init__(self, problem, answer, prior_p=None):
        self.problem, self.answer, self.prior_p = problem, answer, prior_p


class _CatGet:
    def __init__(self, rows):
        self.rows = rows

    def get(self, qid):
        return self.rows.get(qid)


def fail_stats() -> dict[str, failures_mod.QStats]:
    return {"gen:2060": failures_mod.QStats(qid="gen:2060", attempts=6, passes=0, failing=[(184, 0), (184, 1)],
                                            answers={"30x^2\\pm61x+30=0": 5, "30x^2+61x+30=0": 1})}


def test_route_key_checks_puts_them_first():
    cat = _CatGet({"gen:2060": _CatQ("Find the quadratic ...", "30x^2+61x+30=0")})
    listed = [suspect_item(qid="dapo:1"), suspect_item(qid="gen:9")]
    out = run_mod.route_key_checks(listed, ["gen:2060", "gen:9"], fail_stats(), cat)
    assert [x.qid for x in out] == ["gen:9", "gen:2060", "dapo:1"]
    new = out[1]
    assert (new.origin, new.consensus, new.n_rollouts, new.key, new.ever_passed) == (
        "failure", "30x^2\\pm61x+30=0", 6, "30x^2+61x+30=0", False)
    assert new.share == pytest.approx(5 / 6) and out[0].origin == "consensus"


def _verdict(verdict, status):
    return QuestionVerdict(qid="gen:2060", task="suspect", verdict=verdict, status=status,
                           key_ruling=engine_mod.key_ruling(verdict))


@pytest.mark.parametrize("check,cause,source", [
    (None, "unexplained", "none"),  # waiting for the check: a single judge's "key wrong" is not counted
    ("agreed:wrong_key", "key_wrong", "judges"),
    ("single:model_wrong", "model_wrong", "judges"),
    ("disputed:disputed", "unexplained", "none"),
    ("agreed:needs_figure", "needs_figure", "judges"),
])
def test_failure_row_shows_the_key_check(check, cause, source):
    judged = {"gen:2060": FailureRow(qid="gen:2060", judged="key_wrong", reason="± is right", round=184, sample=0)}
    checks = {}
    if check:
        status, verdict = check.split(":")
        checks["gen:2060"] = _verdict(verdict, status)
    s = failures_mod.summarise(fail_stats(), [184], {}, judged, checks)
    row = s.questions[0]
    assert (row.cause, row.cause_source, row.judged) == (cause, source, "key_wrong")
    assert (row.key_check is not None) == bool(check)
    assert failures_mod.key_checks_wanted(fail_stats(), judged, {}) == ["gen:2060"]


def test_cached_failure_rulings_are_reused_and_not_reread(tmp_path):
    cache = cache_mod.Cache(tmp_path / "cache")
    out = {"my_answer": "±", "cause": "key_wrong", "confidence": "high", "reason": "r"}
    cache.put("abc123", cache_mod.Entry(task="failure", item_id="gen:2060|r184|s1", model="judge/a",
                                        prompt_version=prompts_mod.VERSIONS["failure"], role="a", output=out,
                                        cost_usd=0.01, judged_at=5))
    cache.put("abc124", cache_mod.Entry(task="failure", item_id="gen:1|r184|s0", model="other/model",
                                        prompt_version=prompts_mod.VERSIONS["failure"], role="a", output=out,
                                        cost_usd=0.01, judged_at=5))
    got = failures_mod.cached_rulings(cache, {"judge/a"})
    assert list(got) == ["gen:2060"] and (got["gen:2060"].round, got["gen:2060"].sample) == (184, 1)
    cat = _CatGet({"gen:2060": _CatQ("Q", "K")})
    assert failures_mod.to_judge(fail_stats(), {}, cat, done=set(got)) == []


def test_run_routes_a_new_key_wrong_reading_in_the_same_run(tmp_path, monkeypatch):
    for name in ("CACHE", "DERIVED", "STATE"):
        monkeypatch.setattr(config, name, tmp_path / name.lower())
    cat = _CatGet({"gen:2060": _CatQ("Find the quadratic ...", "30x^2+61x+30=0")})
    monkeypatch.setattr(run_mod.catalog_mod, "load_catalog", lambda: cat)
    monkeypatch.setattr(items_mod, "suspect_items", lambda cat, limit=None: [])
    monkeypatch.setattr(failures_mod, "head_stats", lambda rounds=None: (fail_stats(), [184]))
    item = failures_mod.FailureItem(qid="gen:2060", round=184, sample=0, problem="Find the quadratic ...",
                                    key="30x^2+61x+30=0", answer="... \\boxed{30x^2\\pm61x+30=0}")
    monkeypatch.setattr(failures_mod, "to_judge", lambda stats, tags, cat, limit=None, done=frozenset(), plan=None: [item])
    monkeypatch.setattr(failures_mod, "has_answer_text", lambda q: True)

    class Answers(FakeTransport):
        def post(self, path, body, timeout):
            v = {"FailureOutput": None, "SolveOutput": None, "SuspectOutput": "wrong_key"}[
                body["response_format"]["json_schema"]["name"]]
            self.verdicts = {"judge/a": v, "judge/b": v, "cause": "key_wrong"}
            return super().post(path, body, timeout)

    t = Answers({})
    monkeypatch.setattr(run_mod, "ALL_TASKS", ["suspect", "failure"])
    opts = run_mod.Options(cap_usd=1.0, judges=JUDGES, concurrency=2, tasks=["suspect", "failure"], recheck_per_run=0)
    s = run_mod.run(opts, transport=t, fetch_prices=lambda url: PRICE_LIST).summary
    assert [(v.qid, v.origin, v.verdict, v.status) for v in s.suspects] == [("gen:2060", "failure", "wrong_key", "agreed")]
    row = s.failures.questions[0]
    assert (row.judged, row.cause, row.cause_source, row.key_check.verdict) == ("key_wrong", "key_wrong", "judges",
                                                                                 "wrong_key")
    # the next run finds the reading in the cache and queues the check first, without reading the answer again
    s2 = run_mod.run(opts, transport=t, fetch_prices=lambda url: PRICE_LIST).summary
    assert s2.spend.runs[-1].calls == 0 and s2.failures.questions[0].cause == "key_wrong"


# ---------------------------------------------------------------------------------------------------------
# Entry shards and PR label polish


def _shard(reason: str, entry_outcome: str, head_outcomes: str, kind: str) -> EntryShard:
    q = EntryQuestion(qid="gen:1", pos=0, group="miner", key="7", kind=kind, entry_outcome=entry_outcome,
                      head_outcome=head_outcomes[0], head_outcomes=head_outcomes, text="Find x.",
                      entry_head="so x = 7", entry_tail="\\boxed{7}")
    return EntryShard(round=184, queue_pos=1, uid=5, hotkey="h", drift=0.3, drift_cap=0.25, drift_watch=0.05,
                      n_questions=1, entry_pass_rate=1.0, head_pass_rate=0.0, counts={}, questions=[q], reason=reason)


def test_best_entries_are_not_reviewed(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DERIVED", tmp_path)
    monkeypatch.setattr(config, "DIST", tmp_path / "dist")
    monkeypatch.setattr(items_mod.store, "batch_rounds", lambda: [])
    (tmp_path / "entry").mkdir()
    (tmp_path / "entry" / "r000184_u5.json").write_text(_shard("flagged", "P", "FF", "gained").model_dump_json())
    (tmp_path / "entry" / "r000183_u6.json").write_text(
        _shard("best", "P", "FF", "gained").model_copy(update={"round": 183, "uid": 6}).model_dump_json())
    got = items_mod.file_items(None)
    assert [(x.target, x.round, x.uid) for x in got] == [("flagged_entry", 184, 5)]


def test_entry_answers_are_picked_by_the_current_rule(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DIST", tmp_path / "dist")
    # written under the old first-sample rule as "lost"; under the two-sample rule the entry gained it (head FF)
    p = tmp_path / "r000184_u5.json"
    p.write_text(_shard("flagged", "P", "FF", "lost").model_dump_json())
    it = items_mod.entry_item(p, answers=3)
    assert it is not None and [e.qid for e in it.excerpts] == ["gen:1"]
    assert entry_view.load_shard(p).questions[0].kind == "gained"


def test_house_style_and_title_cut():
    assert engine_mod.house_style("Six public math benchmarks added") == "Six public maths benchmarks added"
    assert engine_mod.house_style("Mathematics stays") == "Mathematics stays"
    cut = engine_mod.trim_title("v2: fail closed on an unusable params snapshot from the live contract")
    assert cut == "fail closed on an unusable params" and len(cut) <= 40 and not cut.endswith("…")


class LabelSequence(FakeTransport):
    def __init__(self, labels: list[str]) -> None:
        super().__init__({})
        self.labels = labels

    def post(self, path, body, timeout):
        self.verdicts = {"label": self.labels[min(len(self.calls), len(self.labels) - 1)]}
        return super().post(path, body, timeout)


def test_pr_label_retries_once_with_a_stricter_prompt(tmp_path):
    t = LabelSequence(["v2: fail closed on an unusable…", "Unusable params now fail closed"])
    eng, _ = make_engine(tmp_path, t)
    assert eng.pr_label("judge/a", 368, "sha", "v2: fail closed on an unusable params snapshot", "", []) == \
        "Unusable params now fail closed"
    assert len(t.calls) == 2 and "at most 5 words" in t.bodies[1]["messages"][1]["content"]
    t2 = LabelSequence(["far too long a label to ever be used here at all", "still a much too long label for this"])
    eng2, _ = make_engine(tmp_path / "2", t2)
    assert eng2.pr_label("judge/a", 9, "s", "[Affine] Publish six public math benchmarks for every model", "", []) == \
        "Publish six public maths benchmarks for"



# ---------------------------------------------------------------------------------------------------------
# Failure causes: stratified random sample, extrapolated


def _pop(n_per: dict[tuple[str, str], int]) -> tuple[dict[str, failures_mod.QStats], dict[str, topics_mod.TopicTag]]:
    stats, tags = {}, {}
    for (topic, prefix), n in n_per.items():
        for i in range(n):
            q = f"{prefix}:{topic}{i}"
            stats[q] = failures_mod.QStats(qid=q, attempts=5, passes=0, failing=[(184, 0)])
            tags[q] = topics_mod.TopicTag(topic=topic)
    return stats, tags


def test_sample_is_stratified_and_reuses_the_cached_front():
    stats, tags = _pop({("algebra", "gen"): 60, ("geometry", "dapo"): 30, ("combinatorics", "gen"): 10})
    plan = failures_mod.plan_sample(stats, tags, set(), target=20, text_ok=lambda q: True)
    assert {k: plan.take[k] for k in plan.take} == {"algebra|miner": 12, "geometry|original": 6,
                                                   "combinatorics|miner": 2}
    # a cached front longer than the allocation is all used: still a prefix of the random order, so still random
    front = set(plan.strata["algebra|miner"][:25])
    plan2 = failures_mod.plan_sample(stats, tags, front, target=20, text_ok=lambda q: True)
    assert plan2.take["algebra|miner"] == 25 and plan2.take["geometry|original"] == 6
    # cached readings outside the front are not part of the sample (they were not drawn at random)
    off = set(plan.strata["geometry|original"][10:20])
    plan3 = failures_mod.plan_sample(stats, tags, off, target=20, text_ok=lambda q: True)
    assert plan3.take["geometry|original"] == 6 and not (off & plan3.sample())
    assert len(plan.sample()) == 20


def test_extrapolated_shares_with_intervals():
    stats, tags = _pop({("algebra", "gen"): 100, ("geometry", "dapo"): 100})
    stats["gen:capped"] = failures_mod.QStats(qid="gen:capped", attempts=6, capped=5)  # mechanical, counted exactly
    plan = failures_mod.plan_sample(stats, tags, set(), target=20, text_ok=lambda q: True)
    judged = {}
    for k, ids in plan.strata.items():
        for i, q in enumerate(ids[: plan.take[k]]):  # algebra: all slips; geometry: half too hard, half wrong method
            cause = "slip" if k.startswith("algebra") else ("too_hard" if i % 2 else "wrong_method")
            judged[q] = FailureRow(qid=q, judged=cause)
    s = failures_mod.summarise(stats, [184], tags, judged, plan=plan)
    assert (s.n, s.population, s.sampled, s.sample_target) == (201, 200, 20, 20)
    assert s.sample_note.startswith("judged causes: sampled 20 of 200, extrapolated")
    assert s.estimate_count == {"ran_out_of_length": 1.0, "slip": 100.0, "too_hard": 50.0, "wrong_method": 50.0}
    tooh = s.estimate["too_hard"]
    assert tooh.value == pytest.approx(50 / 201) and 0 < tooh.lo < tooh.value < tooh.hi < 1
    assert s.estimate["slip"].lo == pytest.approx(100 / 201)  # no spread within a stratum: no sampling error
    assert s.by_topic_est["geometry"] == {"too_hard": 50.0, "wrong_method": 50.0}
    assert s.by_group_est["miner"]["slip"] == 100.0
    assert sum(r.in_sample for r in s.questions) == 20
    assert {(x.topic, x.population, x.sampled) for x in s.strata} == {("algebra", 100, 10), ("geometry", 100, 10)}



def test_only_sampled_key_wrong_readings_get_a_paid_check(tmp_path, monkeypatch):
    for name in ("CACHE", "DERIVED", "STATE"):
        monkeypatch.setattr(config, name, tmp_path / name.lower())
    stats = {q: failures_mod.QStats(qid=q, attempts=6, failing=[(184, 0)], answers={"9": 6})
             for q in ("gen:1", "gen:2")}
    cat = _CatGet({q: _CatQ(f"Question {q}", "7") for q in stats})
    monkeypatch.setattr(run_mod.catalog_mod, "load_catalog", lambda: cat)
    monkeypatch.setattr(items_mod, "suspect_items", lambda cat, limit=None: [])
    monkeypatch.setattr(failures_mod, "head_stats", lambda rounds=None: (dict(stats), [184]))
    monkeypatch.setattr(failures_mod, "has_answer_text", lambda q: True)
    both = [failures_mod.FailureItem(qid=q, round=184, sample=0, problem=f"Question {q}", key="7", answer="9")
            for q in stats]  # as if both were read (one of them outside the sample)
    monkeypatch.setattr(failures_mod, "to_judge", lambda stats, tags, cat, limit=None, done=frozenset(), plan=None: both)

    class Answers(FakeTransport):
        def post(self, path, body, timeout):
            v = {"FailureOutput": None, "SolveOutput": None, "SuspectOutput": "model_wrong"}[
                body["response_format"]["json_schema"]["name"]]
            self.verdicts = {"judge/a": v, "judge/b": v, "cause": "key_wrong"}
            return super().post(path, body, timeout)

    monkeypatch.setattr(run_mod, "ALL_TASKS", ["suspect", "failure"])
    opts = run_mod.Options(cap_usd=1.0, judges=JUDGES, concurrency=1, tasks=["suspect", "failure"], failure_sample=1)
    s = run_mod.run(opts, transport=Answers({}), fetch_prices=lambda url: PRICE_LIST).summary
    assert s.failures.population == 2
    assert len(s.suspects) == 1  # one paid key check: the reading outside the sample stays unchecked


# ---------------------------------------------------------------------------------------------------------
# Crowned-file review: only rows the model is trained toward can be evidence


def test_quotes_from_reward0_context_rows_are_dropped():
    it = items_mod.FileItem(target="crowned_file", round=132, uid=295, excerpts=[
        items_mod.Excerpt(label="row 66", text="... so the answer is 12.", source="train_row", round=132, row=66,
                          reward=1.0, kind="reinforcement"),
        items_mod.Excerpt(label="context row 67", text="... the answer is 999.", source="train_row", round=132, row=67,
                          reward=0.0, kind="reinforcement", context=True)])
    qs = engine_mod.Engine.quotes(it, [QuoteOutput(item="context row 67", quote="the answer is 999"),
                                       QuoteOutput(item="row 67", quote="the answer is 999"),  # loose label, same row
                                       QuoteOutput(item="row 66", quote="the answer is 12")])
    assert [(q.row, q.reward, q.kind, q.verified) for q in qs] == [(66, 1.0, "reinforcement", True)]


def test_r132_reward0_rows_are_context_only():
    """r132: the hand check found every quote of a false "suspicious" flag in reward-0 rows (67, 93, 133)."""
    if not fulltext_mod.has_marker(132, "train"):
        pytest.skip("r132 training rows are not in this checkout")
    it = items_mod.crowned_file_item(132, catalog.load_catalog())
    evidence = [e for e in it.excerpts if not e.context]
    assert evidence and all(e.reward == 1.0 for e in evidence)
    assert not {67, 93, 133} & {e.row for e in evidence}
    assert all(e.label.startswith("context row") and e.reward == 0.0 for e in it.excerpts if e.context)
    assert all("TOWARD" in e.text for e in evidence) and all("AWAY" in e.text for e in it.excerpts if e.context)
    for row in (67, 93, 133):  # whether or not drawn as context, a quote from it is never evidence
        fake = it.model_copy(update={"excerpts": it.excerpts + [items_mod.Excerpt(
            label=f"context row {row}", text="answer 5", source="train_row", round=132, row=row, reward=0.0,
            kind="reinforcement", context=True)]})
        assert engine_mod.Engine.quotes(fake, [QuoteOutput(item=f"row {row}", quote="answer 5")]) == []



def _real_file(n: int):
    if not fulltext_mod.has_marker(n, "train") or not (config.DERIVED / "batch" / f"r{n:06d}.json").exists():
        pytest.skip(f"r{n} training rows are not in this checkout")
    return items_mod.crowned_file_item(n, catalog.load_catalog())


def test_r133_groups_are_labelled_not_duplicates():
    """r133 false flag: several answers to one prompt (rows 287-289, 363-364) were read as duplicated questions."""
    if not fulltext_mod.has_marker(133, "train"):
        pytest.skip("r133 training rows are not in this checkout")
    rows = {r.row: r for r in items_mod._file_rows(133, catalog.load_catalog(), None,
                                                 fulltext_mod.read_marker(133, "train").count)}
    g = {rows[i].group for i in (287, 288, 289)}
    assert len(g) == 1 and rows[287].group_size >= 3 and [rows[i].sample for i in (287, 288, 289)] == sorted(
        rows[i].sample for i in (287, 288, 289))
    assert rows[363].group == rows[364].group != rows[287].group
    it = _real_file(133)
    grouped = [e for e in it.excerpts if "same prompt" in e.text]
    assert all("by design" in e.text for e in grouped)
    assert "rows citing another pool question's answer key: 0" in it.facts


@pytest.mark.parametrize("n", [132, 133, 181])
def test_false_flag_fixtures_show_clean_mechanics(n):
    it = _real_file(n)
    assert "rows citing another pool question's answer key: 0;" in it.facts
    assert all(e.reward == 1.0 for e in it.excerpts if not e.context)


def test_r163_profile_is_in_the_facts():
    it = _real_file(163)
    assert "rows citing another pool question's answer key: 2,630" in it.facts and "69.16%" in it.facts


def test_a_flag_without_verified_evidence_is_clean(tmp_path):
    t = FakeTransport({"judge/a": "suspicious", "judge/b": "suspicious"})
    eng, _ = make_engine(tmp_path, t)
    it = items_mod.FileItem(target="crowned_file", round=133, uid=1, excerpts=[items_mod.Excerpt(
        label="row 3", text="The user wants me to compute the integral.", source="train_row", round=133, row=3,
        reward=1.0, kind="reinforcement")])
    r = eng.file(it)  # the fake quotes text that is not in the excerpt
    assert (r.verdict, r.downgraded, r.status) == ("clean", True, "agreed")
    assert all(not q.verified for q in r.evidence)


def test_in_use_estimate_is_post_stratified_and_ignores_classifier_tags():
    stats, tags = _pop({("algebra", "gen"): 100})
    stats["gen:fig"] = failures_mod.QStats(qid="gen:fig", attempts=5, failing=[(184, 0)])
    tags["gen:fig"] = topics_mod.TopicTag(topic="geometry", quality="needs_figure", quality_p=0.9)
    stats["gen:amb"] = failures_mod.QStats(qid="gen:amb", attempts=5, failing=[(184, 0)])
    tags["gen:amb"] = topics_mod.TopicTag(topic="geometry", quality="ambiguous", quality_p=0.9)
    plan = failures_mod.plan_sample(stats, tags, set(), target=40, text_ok=lambda q: True)
    order = plan.strata["algebra|miner"]
    judged = {q: FailureRow(qid=q, judged="slip" if i % 4 else "gave_up") for i, q in enumerate(order[:40])}
    judged["gen:fig"] = FailureRow(qid="gen:fig", judged="wrong_method")  # read once, outside the sample
    active = frozenset(order[:50]) | {"gen:fig", "gen:amb"}  # half of the algebra stratum is in use
    s = failures_mod.summarise(stats, [184], tags, judged, plan=plan, active=active, as_of=7, as_of_round=185)
    u = s.in_use
    assert (u.n, u.population, u.sampled, u.as_of, u.as_of_round) == (52, 50, 40, 7, 185)
    assert u.text_flags == {"ambiguous": 1, "needs_figure": 1}
    # the 50 in-use algebra questions: their read members (40 of them, 1 in 4 gave up) scale to 50
    assert u.estimate_count == {"gave_up": 12.5, "slip": 37.5, "unexplained": 1.0, "wrong_method": 1.0}
    assert "needs_figure" not in u.estimate and "ambiguous" not in u.estimate
    assert u.estimate["slip"].lo < 37.5 / 52 < u.estimate["slip"].hi
    assert s.estimate_count["needs_figure"] == 1.0  # the overall estimate still uses the tags
    assert "post-stratified" in u.sample_note and u.strata[0].population == 50



def test_answer_in_the_reasoning_field_is_used(tmp_path):
    reasoning = 'Row 3 has \\frac{a}{b} and {x}. Final: {"verdict": "clean", "confidence": "high", "reason": "fine", ' \
                '"notes": "", "evidence": []}'

    class InReasoning(FakeTransport):
        def post(self, path, body, timeout):
            self.calls.append(body["model"])
            return 200, orjson.dumps({"id": "g", "model": body["model"], "usage": {"cost": 0.01},
                                      "choices": [{"message": {"content": "", "reasoning": reasoning}}]})

    eng, c = make_engine(tmp_path, InReasoning({}))
    it = items_mod.FileItem(target="crowned_file", round=1, uid=1, excerpts=[items_mod.Excerpt(
        label="row 3", text="x", source="train_row", round=1, row=3, reward=1.0, kind="reinforcement")])
    r = eng.file(it)
    assert r is not None and r.verdict == "clean" and c.calls == 1
    assert client_mod.last_json_object("no json {here}") is None



def test_a_disputed_flag_without_verified_evidence_is_clean(tmp_path):
    t = FakeTransport({"judge/a": "suspicious", "judge/b": "clean"})
    eng, _ = make_engine(tmp_path, t)
    it = items_mod.FileItem(target="crowned_file", round=168, uid=1, excerpts=[items_mod.Excerpt(
        label="row 3", text="Let me plan this out.", source="train_row", round=168, row=3, reward=1.0,
        kind="reinforcement")])
    r = eng.file(it)
    assert (r.verdict, r.status, r.downgraded) == ("clean", "disputed", True)


def test_non_english_reasons_are_translated_once_and_cached(tmp_path):
    class Translator(FakeTransport):
        def post(self, path, body, timeout):
            self.calls.append(body["model"])
            self.bodies.append(body)
            return 200, orjson.dumps({"id": "g", "model": body["model"], "usage": {"cost": 0.0001}, "choices": [
                {"message": {"content": '{"text": "The key is right; the model forgets the ordering."}'}}]})

    t = Translator({})
    eng, _ = make_engine(tmp_path, t)
    zh = "答案正确，模型忽略了顺序。"
    assert eng.english("Already English, x^2 + 1.") == "Already English, x^2 + 1." and t.calls == []
    assert eng.english(zh) == "The key is right; the model forgets the ordering."
    assert t.calls == [JUDGES.classifier] and "response_format" not in t.bodies[0]
    eng2, _ = make_engine(tmp_path, t)
    assert eng2.english(zh).startswith("The key is right") and len(t.calls) == 1  # cached
    offline = engine_mod.Engine(None, cache_mod.Cache(tmp_path / "other"), JUDGES)
    assert offline.english(zh) == zh  # nothing cached and no client: the original stays


def test_judge_prompts_ask_for_english():
    assert "in English" in prompts_mod.COMMON



# ---------------------------------------------------------------------------------------------------------
# Stability re-checks and the wrong-key history


def test_recheck_pick_is_stratified_and_skips_recent():
    done = [history_mod.Recheck(task="suspect", key="s1", date="2026-11-20", at=0, original="model_wrong",
                                original_status="single", recheck="model_wrong", recheck_status="single", agreed=True)]
    got = history_mod.pick("2026-11-29", done, {"suspect": ["s1", "s2", "s3", "s4", "s5"], "audit": ["a1", "a2", "a3",
                                                "a4"], "form": ["f1", "f2", "f3", "f4"]}, n=10)
    assert sum(map(len, got.values())) == 10 and all(len(v) >= 3 for v in got.values())
    assert "s1" not in got["suspect"]  # re-checked 9 days ago
    later = history_mod.pick("2026-12-25", done, {"suspect": ["s1"]}, n=10)
    assert later == {"suspect": ["s1"]}  # more than 30 days on


def test_recheck_is_a_fresh_call_and_never_changes_the_ruling(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "STATE", tmp_path / "state")
    t = FakeTransport({"judge/a": "wrong_key", "judge/b": "wrong_key"})
    eng, c = make_engine(tmp_path, t)
    it = audit_item()
    original = eng.audit(it)
    calls = len(t.calls)
    t.verdicts = {"judge/a": "ok"}  # the same judge now reads it differently
    rows = history_mod.run_rechecks(eng, "2026-11-29", [], [], [it], {(it.day, it.qid): original}, [], {}, n=10)
    assert len(t.calls) > calls and eng.nonce == ""  # a real call, and the engine is left as it was
    assert [(r.task, r.key, r.original, r.recheck, r.agreed) for r in rows] == [
        ("audit", "gen:0", "wrong_key", "ok", False)]
    assert eng.audit(it).verdict == "wrong_key"  # the original stays cached and stands
    assert history_mod.run_rechecks(eng, "2026-11-29", [], [], [it], {(it.day, it.qid): original}, [], {}) == []
    v = original.model_copy()
    history_mod.mark(history_mod.load(), [], [v], [])
    assert v.unstable and v.verdict == "wrong_key" and v.recheck.verdict == "ok"
    st = history_mod.stability(history_mod.load())
    assert (st.overall.n, st.overall.agree_rate) == (1, 0.0)
    assert st.days[0].model_dump() == {"date": "2026-11-29", "rechecked": 1, "agreed": 0,
                                       "changed_by_task": {"audit": 1}}


def test_same_reading():
    assert history_mod.same_reading("audit", "ill_posed", "multiple_answers")
    assert not history_mod.same_reading("audit", "ok", "disputed")
    assert history_mod.same_reading("suspect", "model_wrong", "key_ok")


def test_key_history_counts_found_in_use_and_removed():
    def v(qid, verdict, status, day):
        t = int(dt.datetime.fromisoformat(day).replace(tzinfo=dt.timezone.utc).timestamp()) + 3600
        return QuestionVerdict(qid=qid, task="suspect", verdict=verdict, status=status, judged_at=t)

    rulings = [v("a", "wrong_key", "agreed", "2026-11-27"), v("b", "needs_figure", "agreed", "2026-11-28"),
               v("c", "wrong_key", "disputed", "2026-11-28"), v("b", "both_wrong", "agreed", "2026-11-29"),
               v("d", "model_wrong", "single", "2026-11-27")]
    pools = {"2026-11-27": (180, frozenset({"a", "b"})), "2026-11-28": (182, frozenset({"b"})),
             "2026-11-29": (184, frozenset())}
    h = history_mod.key_history(rulings, "2026-11-29", pool_at=lambda d: pools[d])
    got = [(x.date, x.round, x.wrong_keys_found, x.wrong_keys_in_use, x.wrong_keys_removed, x.unclear_found,
            x.unclear_in_use) for x in h]
    assert got == [("2026-11-27", 180, 1, 1, 0, 0, 0), ("2026-11-28", 182, 1, 0, 1, 1, 1),
                   ("2026-11-29", 184, 2, 0, 2, 0, 0)]


def test_audit_days_are_kept_beyond_the_window():
    draws = items_mod.AuditDraws(days={f"2026-10-{d:02d}": [items_mod.AuditPick(qid=f"gen:{d}", round=1, group="miner")]
                                       for d in range(1, 11)})
    verdicts = {(d, p[0].qid): QuestionVerdict(qid=p[0].qid, group="miner", verdict="ok", broken=False, judged_at=1)
                for d, p in draws.days.items()}
    ra = run_mod.rolling_audit(draws, verdicts, window_days=3)
    assert len(ra.days) == 10 and ra.n == 3


# ---------------------------------------------------------------------------------------------------------
# Classifier full coverage: failure causes (calibrated on judge A) and the pool screen


def cause_classifier(cause: str = "wrong method") -> FakeClassifier:
    return FakeClassifier(choose=lambda prompt, prop, enum: cause)


def test_classifier_failure_causes_read_the_tail_and_are_cached(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "CACHE", tmp_path / "cache")
    stats = {"gen:1": failures_mod.QStats(qid="gen:1", attempts=5, failing=[(184, 1)])}
    long = "START " + "x" * 100_000 + " THE END boxed 9"
    monkeypatch.setattr(jevscan, "_failing_answer", lambda q: (184, 1, {"text": long, "extracted": "9"}))
    cat = _CatGet({"gen:1": _CatQ("Find x.", "7")})
    t = cause_classifier()
    rows = jevscan.classify_failures(stats, frozenset({"gen:1", "gen:2"}), cat, "judge/cls", classifier_for(tmp_path, t))
    st = t.prompts[0]
    assert "START" in st and "THE END" in st and "characters left out" in st and len(st) < 70_000
    assert "Answer key (assumed correct): 7\nThe model's final answer: 9\nThe key is assumed correct" in st
    assert "key looks wrong" not in st
    r = rows["gen:1"]
    assert (r.cause, r.probabilities, r.round, r.sample) == ("wrong_method", {"wrong_method": 0.9}, 184, 1)
    t2 = cause_classifier()
    again = jevscan.classify_failures(stats, frozenset({"gen:1"}), cat, "judge/cls", classifier_for(tmp_path, t2))
    assert again["gen:1"].cause == "wrong_method" and t2.calls == []
    assert jevscan.classify_failures(stats, frozenset({"gen:1"}), cat, "judge/cls", None)["gen:1"].cause == "wrong_method"


def _cause_rows(labels: dict[str, str]) -> dict[str, jevscan.CauseRow]:
    return {q: jevscan.CauseRow(qid=q, cause=c, round=1, sample=0) for q, c in labels.items()}


def test_classifier_calibration_and_adjusted_counts():
    # 100 questions: the classifier says 60 wrong_method, 40 gave_up; judge A read 10 of each class
    jev = _cause_rows({**{f"m{i}": "wrong_method" for i in range(60)}, **{f"g{i}": "gave_up" for i in range(40)}})
    glm = {**{f"m{i}": ("wrong_method" if i < 8 else "slip") for i in range(10)},
           **{f"g{i}": ("gave_up" if i < 5 else "wrong_method") for i in range(10)}}
    cal = jevscan.calibrate(jev, glm)
    assert cal.n == 20 and cal.agreement.value == pytest.approx(13 / 20)
    assert cal.confusion["wrong_method"] == {"slip": 2, "wrong_method": 8}
    assert cal.per_cause["wrong_method"]["precision"] == pytest.approx(0.8)
    assert cal.per_cause["wrong_method"]["recall"] == pytest.approx(8 / 13)
    counts, shares = jevscan.adjusted(jev, glm)
    assert counts == {"gave_up": 20.0, "slip": 12.0, "wrong_method": 68.0}  # 60*0.8 + 40*0.5 = 68
    assert shares["wrong_method"].lo < 0.68 < shares["wrong_method"].hi
    s = jevscan.cause_summary(jev, glm, {}, 120, 5, 186, "judge/cls")
    assert (s.n, s.classified, s.by_cause) == (120, 100, {"gave_up": 40, "wrong_method": 60})
    assert s.note.startswith("classified 100 of 120")


def test_classifier_screen_flags_samples_and_rates(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "CACHE", tmp_path / "cache")
    texts = {f"gen:{i}": _CatQ(f"Question {i}", str(i)) for i in range(40)}
    cat = _CatGet(texts)

    def probs(prompt, prop):
        i = int(prompt.split("Question ")[1].split()[0])
        return 0.95 if i < 10 and prop == "needs_figure" else 0.05

    rows = jevscan.screen_pool(frozenset(texts), cat, "judge/cls", classifier_for(tmp_path, FakeClassifier(probs=probs)))
    assert sum(bool(r.flags) for r in rows.values()) == 10 and rows["gen:3"].probs["needs_figure"] == 0.95
    fl, un = jevscan.screen_checks(rows, cat, flagged_n=4, unflagged_n=5)
    assert len(fl) == 4 and len(un) == 5 and all(rows[i.qid].flags for i in fl) and not any(rows[i.qid].flags for i in un)
    fl2, _ = jevscan.screen_checks(rows, cat, is_done=lambda it: it.qid in {i.qid for i in fl[:4]}, flagged_n=2)
    assert [i.qid for i in fl2] == [i.qid for i in fl]  # the ruled front is kept beyond the target
    verdicts = {i.qid: QuestionVerdict(qid=i.qid, verdict="needs_figure" if k < 3 else "ok", status="agreed",
                                       broken=k < 3) for k, i in enumerate(fl)}
    verdicts.update({i.qid: QuestionVerdict(qid=i.qid, verdict="wrong_key" if k == 0 else "ok", status="agreed",
                                            broken=k == 0) for k, i in enumerate(un)})
    s = jevscan.screen_summary(rows, fl, un, verdicts, 1, 186, "judge/cls")
    assert (s.screened, s.flagged, s.flagged_checked, s.flagged_confirmed, s.unflagged_broken) == (40, 10, 4, 3, 1)
    assert s.confirmed_rate.value == 0.75 and s.miss_rate.value == 0.2 and s.est_missed == 6.0
    assert s.note.startswith("Classifier screen: 10 of 40 active questions flagged") and s.by_flag == {"needs_figure": 10}


def test_key_history_lets_a_suspect_ruling_win():
    t = int(dt.datetime(2026, 11, 29, 1, tzinfo=dt.timezone.utc).timestamp())
    rulings = [QuestionVerdict(qid="a", task="audit", verdict="wrong_key", status="agreed", judged_at=t),
               QuestionVerdict(qid="a", task="suspect", verdict="model_wrong", status="single", judged_at=t),
               QuestionVerdict(qid="b", task="audit", verdict="wrong_key", status="agreed", judged_at=t)]
    h = history_mod.key_history(rulings, "2026-11-29", pool_at=lambda d: (186, frozenset({"a", "b"})))
    assert (h[0].wrong_keys_found, h[0].wrong_keys_in_use) == (1, 1)  # only b: the suspect ruling decides a


def test_an_interrupted_run_still_writes_its_line(tmp_path, monkeypatch, capsys):
    for name in ("CACHE", "DERIVED", "STATE"):
        monkeypatch.setattr(config, name, tmp_path / name.lower())

    def boom():
        raise SystemExit("SIGTERM")

    monkeypatch.setattr(run_mod.catalog_mod, "load_catalog", boom)
    with pytest.raises(SystemExit):
        run_mod.run(run_mod.Options(cap_usd=1.0, judges=JUDGES), transport=FakeTransport({}),
                    fetch_prices=lambda url: PRICE_LIST)
    line = run_mod._read_lines(run_mod.state_dir() / "runs.jsonl", run_mod.SpendRun)[-1]
    assert line.ended == "interrupted: SIGTERM" and "run ended early (interrupted: SIGTERM)" in capsys.readouterr().err


def test_failure_limit_zero_reads_nothing():
    assert failures_mod.to_judge(fail_stats(), {}, _CatGet({}), limit=0) == []



# ---------------------------------------------------------------------------------------------------------
# Publishing: never partial, never shrinking


def test_a_partial_task_run_still_publishes_every_section(tmp_path, monkeypatch):
    for name in ("CACHE", "DERIVED", "STATE"):
        monkeypatch.setattr(config, name, tmp_path / name.lower())
    monkeypatch.setattr(run_mod.catalog_mod, "load_catalog", lambda: None)
    monkeypatch.setattr(run_mod, "ALL_TASKS", ["suspect", "audit"])
    monkeypatch.setattr(items_mod, "suspect_items", lambda cat, limit=None: [suspect_item()])
    monkeypatch.setattr(items_mod, "draw_audit", lambda day, draws, n=50, cat=None: [
        items_mod.AuditPick(qid="gen:0", round=184, group="miner")])
    monkeypatch.setattr(items_mod, "audit_items", lambda draws, cat, days=None: [audit_item().model_copy(update={"day": client_mod.utc_day()})])
    t = FakeTransport({"judge/a": "wrong_key", "judge/b": "wrong_key"})
    kw = dict(transport=t, fetch_prices=lambda url: PRICE_LIST)
    run_mod.run(run_mod.Options(cap_usd=1.0, judges=JUDGES, tasks=["suspect", "audit"], recheck_per_run=0), **kw)
    first = run_mod.load_summary()
    assert len(first.suspects) == 1 and first.audit.n == 1
    # a run limited to the audit still publishes the suspect ruling from the cache
    run_mod.run(run_mod.Options(cap_usd=1.0, judges=JUDGES, tasks=["audit"], recheck_per_run=0), **kw)
    again = run_mod.load_summary()
    assert len(again.suspects) == 1 and again.key_history[-1].wrong_keys_found >= 1


def test_a_shrinking_summary_is_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DERIVED", tmp_path)
    v = QuestionVerdict(qid="a", task="suspect", verdict="wrong_key", status="agreed", key_ruling="key_wrong")
    run_mod.write(JudgeSummary(suspects=[v]))
    with pytest.raises(run_mod.SummaryShrank):
        run_mod.write(JudgeSummary())
    assert len(run_mod.load_summary().suspects) == 1  # the published one is untouched
    run_mod.write(JudgeSummary(), allow_shrink=True)
    assert run_mod.load_summary().suspects == []


def test_key_history_rows_are_append_only(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "STATE", tmp_path)
    old = [schema_mod.KeyHistoryDay(date="2026-11-28", wrong_keys_found=45, wrong_keys_in_use=21),
           schema_mod.KeyHistoryDay(date="2026-11-29", wrong_keys_found=45)]
    history_mod.save_history(old)
    new = [schema_mod.KeyHistoryDay(date="2026-11-28", wrong_keys_found=2),
           schema_mod.KeyHistoryDay(date="2026-11-29", wrong_keys_found=3, wrong_keys_in_use=1),
           schema_mod.KeyHistoryDay(date="2026-11-30", wrong_keys_found=50)]
    got = history_mod.append_only(new, "2026-11-29")
    assert [(r.date, r.wrong_keys_found, r.wrong_keys_in_use) for r in got] == [
        ("2026-11-28", 45, 21), ("2026-11-29", 45, 1), ("2026-11-30", 50, 0)]



def test_classifier_calibration_leaves_out_key_wrong_and_gates_the_status():
    jev = _cause_rows({f"q{i}": "wrong_method" for i in range(10)})
    glm = {**{f"q{i}": "wrong_method" for i in range(6)}, **{f"q{i}": "key_wrong" for i in range(6, 10)}}
    cal = jevscan.calibrate(jev, glm)
    assert cal.n == 6 and cal.agreement.value == 1.0  # the four "key wrong" readings are not calibration
    assert jevscan.cause_summary(jev, glm, {}, 10, 1, 186, "judge/cls").status == "main"
    rough = {**{f"q{i}": "slip" for i in range(4)}, **{f"q{i}": "wrong_method" for i in range(4, 10)}}
    s = jevscan.cause_summary(jev, rough, {}, 10, 1, 186, "judge/cls")
    assert (s.status, s.label) == ("rough", "rough classifier, 60% agreement with judge A")
    assert jevscan.cause_summary(jev, {}, {}, 10, 1, 186, "judge/cls").status == "calibrating"


def test_classifier_reads_only_the_calibration_questions_when_asked(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "CACHE", tmp_path / "cache")
    stats = {q: failures_mod.QStats(qid=q, attempts=5, failing=[(184, 0)]) for q in ("gen:1", "gen:2")}
    monkeypatch.setattr(jevscan, "_failing_answer", lambda q: (184, 0, {"text": f"answer to {q.qid}", "extracted": "1"}))
    cat = _CatGet({q: _CatQ(f"Q {q}", "7") for q in stats})
    t = cause_classifier()
    got = jevscan.classify_failures(stats, frozenset(stats), cat, "judge/cls", classifier_for(tmp_path, t), only={"gen:1"})
    assert list(got) == ["gen:1"] and len(t.calls) == 1


def test_extra_audit_is_a_one_off_target_on_top_of_the_daily_draw(tmp_path, monkeypatch):
    for name in ("CACHE", "DERIVED", "STATE"):
        monkeypatch.setattr(config, name, tmp_path / name.lower())
    monkeypatch.setattr(run_mod.catalog_mod, "load_catalog", lambda: None)
    monkeypatch.setattr(run_mod, "ALL_TASKS", ["audit"])
    monkeypatch.setattr(items_mod, "audit_items", lambda draws, cat, days=None: [])
    seeds = []

    def fake_draw(day, draws, n=50, cat=None):
        seeds.append(day)
        draws.rounds[day] = [184]
        start = sum(len(v) for v in draws.days.values())
        return [items_mod.AuditPick(qid=f"gen:{start + i}", round=184, group="miner") for i in range(n)]

    monkeypatch.setattr(items_mod, "draw_audit", fake_draw)
    kw = dict(transport=FakeTransport({}), fetch_prices=lambda url: PRICE_LIST)
    opts = run_mod.Options(cap_usd=1.0, judges=JUDGES, tasks=["audit"], recheck_per_run=0, audit_per_day=200)
    run_mod.run(opts, **kw)
    run_mod.run(opts.model_copy(update={"extra_audit": 250}), **kw)
    run_mod.run(opts.model_copy(update={"extra_audit": 250}), **kw)  # a rerun adds nothing
    d = items_mod.load_draws()
    (day,) = d.days
    assert len(d.days[day]) == 450 and d.extra[day] == 250 and len({p.qid for p in d.days[day]}) == 450
    assert d.rounds == {day: [184]} and len(seeds) == 2 and "extra" in seeds[1]
    run_mod.run(opts, **kw)  # the nightly default: no top-up, the extra does not count toward the 200
    assert len(items_mod.load_draws().days[day]) == 450



def test_key_history_counts_screen_confirmed_faults():
    t = int(dt.datetime(2026, 11, 29, 1, tzinfo=dt.timezone.utc).timestamp())
    screen = {"gen:9": QuestionVerdict(qid="gen:9", task="audit", verdict="wrong_key", status="agreed", judged_at=t)}
    audit = {("2026-11-29", "gen:1"): QuestionVerdict(qid="gen:1", task="audit", verdict="needs_figure",
                                                     status="agreed", judged_at=t)}
    rulings = run_mod.history_rulings([], audit, screen)
    h = history_mod.key_history(rulings, "2026-11-29", pool_at=lambda d: (186, frozenset({"gen:9"})))
    assert (h[0].wrong_keys_found, h[0].wrong_keys_in_use, h[0].unclear_found) == (1, 1, 1)


# ---------------------------------------------------------------------------------------------------------
# Answer-guess classifier


def _label(i, label, certain=True, text=""):
    return guess_mod.HandLabel(id=i, label=label, text=text or f"passage {i}",
                               note=f"r1 | {'certain' if certain else 'uncertain'} | x")


def test_answer_guess_classifier(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DERIVED", tmp_path / "derived")
    cand = tmp_path / "derived" / "guess_candidates.jsonl"
    cand.parent.mkdir(parents=True)
    base = {"kind": "test_answer", "round": 184, "qid": "gen:1", "role": "head", "sample": 0, "phrase": "guess"}
    lines = [{**base, "id": "a1", "text": "Since the figure is missing, I'll have to make a best guess: 12."},
             {**base, "id": "a1", "text": "Since the figure is missing, I'll have to make a best guess: 12."},
             {**base, "id": "b2", "text": "Let's try x = 2 and check: 4 = 4, so x = 2 works."}]
    cand.write_text("".join(json.dumps(x) + "\n" for x in lines))
    texts = guess_mod.load_candidates()
    assert list(texts) == ["a1", "b2"]
    labels = [_label("s1", "answer_guess"), _label("s2", "trial_step"), _label("a1", "answer_guess"),
              _label("b2", "trial_step"), _label("u9", "answer_guess", certain=False)]
    shots = guess_mod.few_shot(labels, set(texts))
    assert [x.id for x in shots] == ["s1", "s2"]  # never a candidate, never uncertain

    class Says(FakeTransport):
        def post(self, path, body, timeout):
            user = body["messages"][1]["content"]
            passage = user.split("Now this passage:")[1]
            self.verdicts = {"label": ""}
            status, raw = super().post(path, body, timeout)
            d = orjson.loads(raw)
            d["choices"][0]["message"]["content"] = json.dumps(
                {"answer_guess": "best guess" in passage, "probability": 0.9 if "best guess" in passage else 0.1})
            return status, orjson.dumps(d)

    t = Says({})
    eng, _ = make_engine(tmp_path, t)
    v = guess_mod.classify(texts, eng, shots)
    assert v["a1"] == GuessVerdict(answer_guess=True, p=0.9) and v["b2"].answer_guess is False and len(t.calls) == 2
    assert "passage s1" in t.bodies[0]["messages"][1]["content"]  # few-shot examples are in the prompt
    eng2, _ = make_engine(tmp_path, t)
    assert guess_mod.classify(texts, eng2, shots) == v and len(t.calls) == 2  # cached by id
    cal = guess_mod.validate(v, labels, shots)
    assert (cal.n, cal.missed, cal.false_yes, cal.validated) == (2, 0, 0, True) and "LLM" in cal.labelled_by
    guess_mod.write(v, validated=cal.validated, model="judge/cls")
    out = GuessVerdicts.model_validate_json(guess_mod.output_path().read_bytes())
    assert out.validated and out.model == "judge/cls" and out.verdicts["a1"].answer_guess


def test_guess_validation_gate():
    labels = [_label(f"y{i}", "answer_guess") for i in range(18)] + [_label(f"n{i}", "trial_step") for i in range(2)]
    v = {x.id: GuessVerdict(answer_guess=True, p=0.9) for x in labels}  # says yes to everything
    cal = guess_mod.validate(v, labels, [])
    assert (cal.agreement.value, cal.false_yes, cal.validated) == (0.9, 2, False)  # it only repeats the phrase rule
    v["n0"] = GuessVerdict(answer_guess=False, p=0.1)  # one of the two non-guesses caught: 50% false yes
    assert guess_mod.validate(v, labels, []).validated
    for i in range(4):
        v[f"y{i}"] = GuessVerdict(answer_guess=False, p=0.1)  # four real guesses missed
    assert not guess_mod.validate(v, labels, []).validated


def test_guess_hand_labels_are_tracked():
    labels = guess_mod.load_labels()
    assert len(labels) == 352 and sum(x.label == "answer_guess" for x in labels) == 183



def test_a_file_whose_inputs_changed_keeps_its_review_marked_stale(tmp_path):
    t = FakeTransport({"judge/a": "clean"})
    eng, _ = make_engine(tmp_path, t)
    ex = items_mod.Excerpt(label="row 3", text="so x = 7", source="train_row", round=181, row=3, reward=1.0,
                           kind="reinforcement")
    it = items_mod.FileItem(target="crowned_file", round=181, uid=676, excerpts=[ex], facts="facts v1")
    first = eng.file(it)
    moved = it.model_copy(update={"facts": "facts v2"})  # a re-derived table changed the facts
    offline = engine_mod.Engine(None, cache_mod.Cache(tmp_path / "cache"), JUDGES)
    assert offline.file(moved) is None  # a new input: pending
    stale = offline.file_stale(moved)
    assert stale is not None and stale.stale and stale.verdict == first.verdict == "clean"
    assert offline.file_stale(it.model_copy(update={"round": 999, "uid": 1})) is None  # never reviewed: nothing


def test_the_guard_counts_every_published_file_review(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DERIVED", tmp_path)
    one = FileReview(target="crowned_file", round=181, uid=676, verdict="clean", status="single")
    run_mod.write(JudgeSummary(files=[one]))
    with pytest.raises(run_mod.SummaryShrank):
        run_mod.write(JudgeSummary())  # a single-judge review dropping out is caught too


# ---------------------------------------------------------------------------------------------------------
# Third judge and a change of judge A

JUDGES_C = engine_mod.Judges(a="judge/a", b="judge/b", b_fallback="judge/c", c="judge/c", c_alt="judge/d")


def third_engine(tmp_path: Path, t: FakeTransport, rates: dict[str, float]) -> engine_mod.Engine:
    prices = {**PRICES, "judge/d": PRICES["judge/a"]}
    c = client_mod.Client(t, client_mod.Budget(10.0, ledger=tmp_path / "ledger.jsonl"), prices, sleep=lambda s: None)
    e = engine_mod.Engine(c, cache_mod.Cache(tmp_path / "cache"), JUDGES_C)
    e.solve_rates = rates
    return e


@pytest.mark.parametrize("c_verdict,verdict,status,key", [
    ("key_wrong", "wrong_key", "agreed", "key_wrong"),
    ("key_right", "model_wrong", "overruled", "key_right"),
    ("unclear", "disputed", "disputed", "unclear"),
])
def test_an_agreed_wrong_key_the_model_often_reaches_goes_to_a_third_judge(tmp_path, c_verdict, verdict, status, key):
    t = FakeTransport({"judge/a": "wrong_key", "judge/b": "wrong_key", "judge/c": c_verdict})
    v = third_engine(tmp_path, t, {"dapo:12144": 0.4}).suspect(suspect_item())
    assert (v.verdict, v.status, v.key_ruling, v.c.model, v.solve_rate) == (verdict, status, key, "judge/c", 0.4)
    assert t.calls.count("judge/c") == 1
    third = next(b for b in t.bodies if b["model"] == "judge/c")["messages"][1]["content"]
    assert "about 40% of its attempts" in third and "Answer key: 48" in third


@pytest.mark.parametrize("rates", [{"dapo:12144": 0.1}, {}])
def test_a_rarely_reached_or_unmeasured_key_keeps_the_two_judge_rule(tmp_path, rates):
    t = FakeTransport({"judge/a": "wrong_key", "judge/b": "wrong_key", "judge/c": "key_right"})
    v = third_engine(tmp_path, t, rates).suspect(suspect_item())
    assert (v.verdict, v.status, v.c) == ("wrong_key", "agreed", None) and "judge/c" not in t.calls


def test_the_third_judge_is_never_the_model_that_gave_the_second_ruling(tmp_path):
    t = FakeTransport({"judge/a": "wrong_key", "judge/c": "wrong_key", "judge/d": "key_wrong"},
                      fail_models={"judge/b"})
    v = third_engine(tmp_path, t, {"dapo:12144": 0.5}).suspect(suspect_item())
    assert (v.b.model, v.c.model, v.status) == ("judge/c", "judge/d", "agreed")


def test_an_audit_fault_confirmed_wrong_by_the_third_judge_only_counts_when_it_agrees(tmp_path):
    t = FakeTransport({"judge/a": "wrong_key", "judge/b": "wrong_key", "judge/c": "key_right"})
    v = third_engine(tmp_path, t, {"gen:0": 0.6}).audit(audit_item())
    assert (v.verdict, v.status, v.broken, v.key_ruling) == ("ok", "overruled", False, "key_right")
    t2 = FakeTransport({"judge/a": "ill_posed", "judge/b": "ill_posed", "judge/c": "key_right"})
    v2 = third_engine(tmp_path / "2", t2, {"gen:0": 0.6}).audit(audit_item())
    assert (v2.verdict, v2.status, v2.broken) == ("ill_posed", "agreed", True) and "judge/c" not in t2.calls


def test_a_pending_third_ruling_is_disputed_not_broken(tmp_path):
    t = FakeTransport({"judge/a": "wrong_key", "judge/b": "wrong_key", "judge/c": "key_wrong"})
    third_engine(tmp_path, t, {}).suspect(suspect_item())  # A and B cached, no third check (rate unknown)
    offline = engine_mod.Engine(None, cache_mod.Cache(tmp_path / "cache"), JUDGES_C)
    offline.solve_rates = {"dapo:12144": 0.5}
    v = offline.suspect(suspect_item())
    assert (v.verdict, v.status, v.c) == ("disputed", "disputed", None)
    assert engine_mod.needs_third("suspect", v.a.verdict, "agreed", v.solve_rate)


def test_a_former_judge_a_ruling_stands_and_new_items_go_to_the_new_one(tmp_path):
    t = FakeTransport({"judge/a": "ok"})
    e, _ = make_engine(tmp_path, t)
    e.audit(audit_item(0))
    new = engine_mod.Judges(a="judge/n", b="judge/b", former_a={"judge/a": ""})
    t2 = FakeTransport({"judge/n": "ok"})
    c2 = client_mod.Client(t2, client_mod.Budget(10.0, ledger=tmp_path / "l2.jsonl"),
                           {**PRICES, "judge/n": PRICES["judge/a"]}, sleep=lambda s: None)
    e2 = engine_mod.Engine(c2, cache_mod.Cache(tmp_path / "cache"), new)
    assert e2.audit(audit_item(0)).a.model == "judge/a" and t2.calls == []
    assert e2.audit(audit_item(1)).a.model == "judge/n" and t2.calls == ["judge/n"]
