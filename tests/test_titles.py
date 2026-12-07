"""The words a reader sees follow one vocabulary, and the pure helpers of site/js/titles.js and summary.js hold.

The wording scan reads every visible string of the page code (string literals of the modules under site/js, the text of
index.html) and the texts core.json hands to the pages as they are (change events, markers, glossary, notes, era notes).
The helpers run under node, as the page runs them.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
CORE = ROOT / "dist" / "data" / "core.json"
TITLES_JS = ROOT / "site" / "js" / "titles.js"
SUMMARY_JS = ROOT / "site" / "js" / "summary.js"

needs_node = pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
needs_core = pytest.mark.skipif(not CORE.exists(), reason="dist/data/core.json not built; run `python3 -m affinewatch build`")

# words the pages no longer use: "paid" never; "signal" for z; "the same questions"; "pass rate on all questions"; "weight
# change"; "points"; "luck" for chance; "same-model spread" for the spread between two runs of the same model
BANNED = [r"\bpaid\b", r"crown applied", r"in the latest build", r"hand[ -]check", r"a person checked", r"is in findings",
          r"signal strength", r"like-for-like", r"headline pass rate", r"step size", r"\bpts\b",
          r"\bnoise\b"]


def _strip_comments(src: str) -> str:
    src = re.sub(r"/\*.*?\*/", "", src, flags=re.S)
    return re.sub(r"(^|[^:\"'\\])//[^\n]*", r"\1", src, flags=re.M)


def _visible_strings(src: str) -> list[str]:
    """String literals of a module that can reach a reader: those with a space in them (labels and sentences), with the
    expressions of template strings left out. Single words are data keys and class names (`paid`, `--noise`)."""
    out = []
    for m in re.finditer(r'"((?:[^"\\\n]|\\.)*)"|\'((?:[^\'\\\n]|\\.)*)\'|`((?:[^`\\]|\\.)*)`', _strip_comments(src), flags=re.S):
        t = re.sub(r"\$\{[^}]*\}", " ", m.group(1) or m.group(2) or m.group(3) or "")
        if " " in t.strip():
            out.append(t)
    return out


def _shown_core_texts(core: dict) -> list[tuple[str, str]]:
    out = [("event", e.get("text") or "") for e in core.get("events") or []]
    out += [(f"marker.{k}", m.get(k) or "") for m in core.get("markers") or [] for k in ("label", "detail")]
    out += [("glossary", x) for kv in (core["meta"].get("glossary") or {}).items() for x in kv]
    out += [("note", n) for n in core["meta"].get("notes") or []]
    out += [(f"era.{k}", z.get(k) or "") for z in core.get("z_eras") or [] for k in ("label", "note")]
    return out


def test_no_banned_wording_in_the_page_code():
    hits = []
    for path in sorted((ROOT / "site").rglob("*")):
        if path.suffix not in {".js", ".html"} or "vendor" in path.parts:
            continue
        src = path.read_text("utf-8")
        texts = [re.sub(r"<[^>]+>", "\n", src)] if path.suffix == ".html" else _visible_strings(src)
        for t in texts:
            for pat in BANNED:
                if re.search(pat, t, re.I):
                    hits.append(f"{path.relative_to(ROOT)}: {pat} in {t[:120]!r}")
    assert not hits, "\n".join(hits[:20])


@needs_core
def test_no_banned_wording_in_the_texts_the_pages_show():
    core = json.loads(CORE.read_text("utf-8"))
    hits = [f"{where}: {pat} in {t[:140]!r}" for where, t in _shown_core_texts(core) for pat in BANNED if re.search(pat, t, re.I)]
    assert not hits, "\n".join(hits[:20])


def test_the_scan_finds_what_it_must():
    src = 'const a = "Signal strength (z)"; const b = `standard error ${x} pts`; const c = "paid"; // a paid comment\n' \
          'const d = "noise alone"; const e = "same-model spread ±1.3"; const f = `${pts(g)} points`;'
    found = {pat for t in _visible_strings(src) for pat in BANNED if re.search(pat, t, re.I)}
    assert found == {r"signal strength", r"\bpts\b", r"\bnoise\b"}


# ---------------------------------------------------------------------------------------------------------------
# helpers, under node


def _node_eval(expr: str, module: Path = TITLES_JS, name: str = "T") -> object:
    """Evaluate a JS expression with `core` (when built) and a module's exports in scope; the result comes back as JSON."""
    load = f"const core = JSON.parse(readFileSync({json.dumps(str(CORE))}, 'utf8'));\n" if CORE.exists() else "const core = null;\n"
    script = (
        "import { readFileSync } from 'node:fs';\n"
        f"import * as {name} from {json.dumps(module.as_uri())};\n"
        f"{load}console.log(JSON.stringify({expr}));\n"
    )
    out = subprocess.run(["node", "--input-type=module", "-e", script], capture_output=True, text=True, check=True, cwd=ROOT)
    return json.loads(out.stdout)


def _chips(recipe: dict) -> str:
    return f"T.stageChipList({json.dumps(recipe)}).map((x) => x.text).join(' → ')"


@needs_node
def test_stage_chips_from_recipe_shapes():
    r163 = {"stages": [{"kind": "imitation", "sft_rows": 526, "prompts": 0, "passes": 3, "learning_rate": 3e-4} for _ in range(5)], "defaults": {"lora_lr": 1e-5}}
    r181 = {"stages": [{"kind": "reinforcement", "sft_rows": 0, "prompts": 80, "passes": 1, "learning_rate": None}], "defaults": {"lora_lr": 1.5e-4}}
    mixed = {"stages": r163["stages"] + r181["stages"], "defaults": {"lora_lr": 1e-5}}
    out = _node_eval(f"[{_chips(r163)}, {_chips(r181)}, {_chips(mixed)}, T.recipeLrText({json.dumps(r163)}), T.recipeLrText({json.dumps(r181)}), T.recipeLrText({json.dumps(mixed)}), T.stageChipList({json.dumps(mixed)}).map((x) => x.kind)]")
    assert out[0] == "5 × Imitation 526 rows ×3"
    assert out[1] == "Reinforcement 80 prompts ×1"
    assert out[2] == "5 × Imitation 526 rows ×3 → Reinforcement 80 prompts ×1"
    assert out[3] == "3e-4"
    assert out[4] == "default (1.5e-4)"
    assert out[5] == "3e-4 → default (1e-5)"
    assert out[6] == ["imitation", "reinforcement"]


@needs_node
def test_unset_settings_show_the_default():
    rc = {"stages": [{"kind": "reinforcement", "prompts": 64, "passes": None, "updates_per_pass": None}], "defaults": {"steps": 1, "minibatches": 1, "rank": 16, "alpha": 32.0}, "adapter_size": None, "alpha": None}
    explicit = {"stages": [{"kind": "imitation", "sft_rows": 526, "passes": 3, "updates_per_pass": 170}], "defaults": {"steps": 1}, "adapter_size": 64, "alpha": 128.0}
    raw = {"stages": [{"kind": "reinforcement", "prompts": 64, "passes": None}], "defaults": {}}
    out = _node_eval(f"[T.stageSetting({json.dumps(rc)}, 'passes'), T.stageSetting({json.dumps(rc)}, 'updates_per_pass'), T.adapterText({json.dumps(rc)}), {_chips(rc)}, T.stageSetting({json.dumps(explicit)}, 'passes'), T.adapterText({json.dumps(explicit)}), T.stageSetting({json.dumps(raw)}, 'passes')]")
    assert out == ["1 (default)", "1 (default)", "16 (default) / 32 (default)", "Reinforcement 64 prompts", "3", "64 / 128", "n/a"]


@needs_node
def test_recipe_read_from_a_raw_file():
    raw = {"version": "affine-batch-v4", "train": {"rank": 16, "alpha": 32, "lora_lr": 2e-4},
           "stages": [{"sft": 600, "groups": 0}, {"sft": 0, "groups": 40, "rollouts": 320, "train": {"lora_lr": 1e-4}}]}
    out = _node_eval(f"(() => {{ const r = T.recipeOf({json.dumps(raw)}); return [r.derived, r.sft_rows, r.rl_prompts, r.flags, T.recipeLrText(r), T.formatName(r.format), T.adapterText(r)]; }})()")
    assert out == [True, 600, 40, [], "2e-4 → 1e-4", "version 4", "16 / 32"]


@needs_node
@needs_core
def test_recipe_of_round_163_from_the_data():
    core = json.loads(CORE.read_text("utf-8"))
    b = next((b for b in core["batches"] if b["round"] == 163), None)
    if b is None or not b.get("recipe"):
        pytest.skip("BatchSummary.recipe is null for round 163 in dist/data/core.json")
    out = _node_eval(f"(() => {{ const b = core.batches.find((x) => x.round === 163); return [{_chips(b['recipe'])}, T.recipeLrText(b.recipe), b.recipe.adapter_size]; }})()")
    assert out == ["5 × Imitation 526 rows ×3", "3e-4", 64]


@needs_node
@needs_core
def test_outliers_and_limits_from_the_data():
    core = json.loads(CORE.read_text("utf-8"))
    out = _node_eval("[[...T.outlierRounds(core)], Object.fromEntries(core.batches.map((b) => [b.round, T.overLimit(b)]))]")
    want = {r["round"] for r in core["rounds"] if (r.get("crown") or {}).get("z") is not None and r["crown"]["z"] >= 8}
    want |= {b["round"] for b in core["batches"] if b["key_exposure_test"] >= 0.5 or b["recite_share"] >= 0.5}
    assert set(out[0]) == want
    if any(b["round"] == 163 for b in core["batches"]):
        assert "answer keys for its own test" in out[1]["163"]
    for b in core["batches"]:
        clean = b["key_exposure_test"] <= 0.03 and b["recite_share"] <= 0.05 and b["foreign_key_rows"] < 5 and b["pool_coverage"] <= 0.05 \
            and (b.get("test_overlap_p") is None or b["test_overlap_p"] >= 0.001)
        assert (out[1][str(b["round"])] == []) == clean, b["round"]


@needs_node
def test_summary_helpers():
    """summary.js: the round index main.js builds, and the minutes the round pages show."""
    core = {"rounds": [{"round": 7, "seats": 3}], "batches": [{"round": 7, "n_rows": 9}]}
    out = _node_eval(f"(() => {{ const ix = S.indexCore({json.dumps(core)}); return [ix.rounds.get(7).seats, ix.batches.get(7).n_rows, ix.rounds.has(8), S.fmtMin(498), S.fmtMin(2040), S.fmtMin(null)]; }})()", SUMMARY_JS, "S")
    assert out == [3, 9, False, "8.3 min", "34 min", "n/a"]
