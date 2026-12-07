"""The question catalog: every question we can name, its text, key, source and submitter; prompt -> id.

Built from the base catalog (``dapo:``/``math:``), every reserve shard and ``retired_tasks.json``, joined to
``generator/accepted-all.jsonl`` (submitter of each ``gen:`` question) and ``withdrawn.jsonl``. The built table is
cached under ``derived/catalog/`` keyed by the sha256 of its inputs.

Prompt mapping follows the validator (``envs/math_pool.py:task_for_prompt``): exact string match of the problem
after removing ``MANDATE + "\\n\\n"`` from the front of the prompt.
"""

from __future__ import annotations

import hashlib
import os
from functools import lru_cache
from pathlib import Path
from typing import Iterator, Literal

import orjson
from pydantic import BaseModel

from . import config, store
from .fetch import cache_path, iter_jsonl
from .models import SourceGroup, source_group

# Copied verbatim from v2/sn120_v2/gpu/batch.py (origin/affine/merge-after-confirm).
MANDATE = (
    "Solve the math problem. Reason step by step in plain text, then end your response with the final answer "
    "in `\\boxed{}`. Emit exactly one `\\boxed{}` block and nothing after it."
)
PROMPT_PREFIX = MANDATE + "\n\n"

BASE_ORIGIN = {"dapo": "DAPO", "math": "MATH"}
CATALOG_VERSION = 1


class Question(BaseModel):
    id: str
    group: SourceGroup
    prefix: str
    problem: str
    answer: str
    origin_dataset: str | None = None
    shard: str | None = None  # reserve shard file name; None for the base catalog
    generator_epoch: str | None = None
    generator_task_id: str | None = None
    submitter_hotkey: str | None = None
    submitter_uid: int | None = None
    prior_p: float | None = None
    added_at: str | None = None
    withdrawn_reason: str | None = None
    withdrawn_at: str | None = None

    @property
    def in_base(self) -> bool:
        return self.prefix in BASE_ORIGIN


class TrainingRow(BaseModel):
    """One (prompt, target) row of a training file. SFT traces are imitation rows with reward 1.0."""

    stage: int
    kind: Literal["paired", "imitation"]
    group: int | None = None  # index of the prompt group within its stage (paired rows)
    prompt: str
    output: str
    reward: float


def strip_prompt(prompt: str) -> str:
    return prompt.removeprefix(PROMPT_PREFIX)


def parse_generator_source(source: str) -> tuple[str | None, str | None, str | None]:
    """``sn120-generator:<epoch>:<task_id>;prior_source=<dataset>@<rev>`` -> (epoch, task_id, dataset)."""
    if not source.startswith("sn120-generator:"):
        return None, None, None
    head, _, rest = source.partition(";")
    parts = head.split(":")
    epoch = parts[1] if len(parts) > 1 else None
    task_id = parts[2] if len(parts) > 2 else None
    dataset = None
    for kv in rest.split(";"):
        k, _, v = kv.partition("=")
        if k == "prior_source" and v:
            dataset = v.split("@", 1)[0]
    return epoch, task_id, dataset


def source_dataset(source: str | None) -> str | None:
    """``nvidia/Nemotron-Math-v2@8e79...:9f3c...`` -> ``nvidia/Nemotron-Math-v2``."""
    if not source:
        return None
    return source.split("@", 1)[0] or None


class Catalog:
    """Every question we can name. ``catalog[id]`` -> Question."""

    def __init__(self, questions: dict[str, Question], base_ids: frozenset[str], key: str, collisions: int) -> None:
        self.questions = questions
        self.base_ids = base_ids
        self.key = key
        self.collisions = collisions  # problem texts shared by more than one id (first id wins)
        self._by_problem: dict[str, str] = {}
        self._base_by_problem: dict[str, str] = {}
        for qid, q in questions.items():  # insertion order: base, shards in manifest order, retired
            self._by_problem.setdefault(q.problem, qid)
            if qid in base_ids:
                self._base_by_problem.setdefault(q.problem, qid)

    def __getitem__(self, qid: str) -> Question:
        return self.questions[qid]

    def __contains__(self, qid: object) -> bool:
        return qid in self.questions

    def __len__(self) -> int:
        return len(self.questions)

    def __iter__(self) -> Iterator[str]:
        return iter(self.questions)

    def get(self, qid: str) -> Question | None:
        return self.questions.get(qid)

    def values(self):
        return self.questions.values()

    def id_for_prompt(self, prompt: str) -> str | None:
        """The question a training prompt belongs to: exact match after removing ``MANDATE + "\\n\\n"``."""
        return self._by_problem.get(strip_prompt(prompt))

    def base_id_for_prompt(self, prompt: str) -> str | None:
        """The same, through the base catalog only. This is what the validator's retest exclusion does today
        (``assembly.py`` passes the base pool as ``prompt_pool``), so it misses every reserve question."""
        return self._base_by_problem.get(strip_prompt(prompt))


def _input_paths() -> list[Path]:
    paths = [store.base_catalog_path()]
    paths += [cache_path(row.rel) for row in store.reserve_manifest()]
    paths += [cache_path(config.RETIRED_TASKS), cache_path(config.GEN_ACCEPTED), cache_path(config.WITHDRAWN),
              cache_path(config.RESERVE_MANIFEST)]
    return paths


def _inputs_key(paths: list[Path]) -> str:
    h = hashlib.sha256(f"catalog-v{CATALOG_VERSION}".encode())
    for p in paths:
        h.update(p.name.encode())
        if p.exists():
            with open(p, "rb") as fh:
                while chunk := fh.read(config.CHUNK):
                    h.update(chunk)
        else:
            h.update(b"<missing>")
    return h.hexdigest()


def _build_rows() -> tuple[list[dict], list[str], int]:
    accepted: dict[tuple[str, str], tuple[str | None, int | None]] = {}
    for row in store.iter_accepted():
        key = (str(row.get("epoch")), str(row.get("task_id") or row.get("id")))
        accepted[key] = (row.get("hotkey") or row.get("submitter"), row.get("uid"))
    wd = store.withdrawn()

    rows: dict[str, dict] = {}
    base_ids: list[str] = []

    def add(qid: str, problem: str, answer: str, **extra) -> None:
        if qid in rows:
            return
        prefix = qid.split(":", 1)[0]
        w = wd.get(qid)
        rows[qid] = {
            "id": qid, "group": source_group(qid), "prefix": prefix, "problem": problem, "answer": answer,
            "withdrawn_reason": w.reason if w else None, "withdrawn_at": w.added_at if w else None, **extra,
        }

    base_path = store.base_catalog_path()
    for r in iter_jsonl(base_path):
        qid = r["id"]
        add(qid, r["problem"], str(r["answer"]), origin_dataset=BASE_ORIGIN.get(qid.split(":", 1)[0]))
        base_ids.append(qid)

    for m in store.reserve_manifest():
        path = cache_path(m.rel)
        if not path.exists():
            continue
        for r in iter_jsonl(path):
            qid = r["id"]
            src = r.get("source") or ""
            epoch, task_id, prior = parse_generator_source(src)
            extra: dict = {"shard": m.shard, "prior_p": r.get("prior_p"), "added_at": r.get("added_at") or m.added_at}
            if epoch is not None:
                hk, uid = accepted.get((epoch, task_id or ""), (None, None))
                extra.update(origin_dataset=prior, generator_epoch=epoch, generator_task_id=task_id,
                             submitter_hotkey=hk, submitter_uid=uid)
            else:
                extra.update(origin_dataset=source_dataset(src))
            add(qid, r["problem"], str(r["answer"]), **extra)

    for r in store.retired_tasks():
        qid = r["id"]
        add(qid, r["problem"], str(r["answer"]), origin_dataset=BASE_ORIGIN.get(qid.split(":", 1)[0]))

    seen: set[str] = set()
    collisions = 0
    for r in rows.values():
        if r["problem"] in seen:
            collisions += 1
        seen.add(r["problem"])
    return list(rows.values()), base_ids, collisions


@lru_cache(maxsize=1)
def load_catalog() -> Catalog:
    """The catalog, built once per set of inputs and cached as one compact file under derived/catalog/."""
    paths = _input_paths()
    key = _inputs_key(paths)
    out_dir = config.DERIVED / "catalog"
    out = out_dir / f"catalog-{key[:16]}.json"
    if out.exists():
        data = orjson.loads(out.read_bytes())
        cols = data["columns"]
        questions = {r[0]: Question.model_construct(**dict(zip(cols, r))) for r in data["rows"]}
        return Catalog(questions, frozenset(data["base_ids"]), key, data["collisions"])
    rows, base_ids, collisions = _build_rows()
    questions = {r["id"]: Question(**r) for r in rows}
    cols = list(Question.model_fields)
    payload = {
        "key": key, "columns": cols, "base_ids": base_ids, "collisions": collisions,
        "rows": [[getattr(q, c) for c in cols] for q in questions.values()],
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("catalog-*.json"):
        old.unlink()
    tmp = out.with_name(".tmp-" + out.name)
    tmp.write_bytes(orjson.dumps(payload))
    os.replace(tmp, out)
    return Catalog(questions, frozenset(base_ids), key, collisions)


# ---------------------------------------------------------------------------------------------------------------
# Training files


def batch_stages(batch: dict) -> list[dict]:
    """The stages of a training file: v4 has ``stages``; v1-v3 are one stage of ``groups``."""
    if batch.get("stages"):
        return list(batch["stages"])
    return [{"train": batch.get("train") or {}, "groups": batch.get("groups") or [], "sft": batch.get("sft") or []}]


def iter_batch_rows(batch: dict) -> Iterator[TrainingRow]:
    for si, stage in enumerate(batch_stages(batch)):
        for gi, g in enumerate(stage.get("groups") or []):
            for ro in g.get("rollouts") or []:
                yield TrainingRow(stage=si, kind="paired", group=gi, prompt=g["prompt"], output=ro.get("output", ""),
                                  reward=float(ro.get("reward", 0.0)))
        for s in stage.get("sft") or []:
            yield TrainingRow(stage=si, kind="imitation", prompt=s["prompt"], output=s.get("output", ""), reward=1.0)


def batch_rows(batch: dict) -> list[TrainingRow]:
    """Every (prompt, target) row of a training file, in file order."""
    return list(iter_batch_rows(batch))


def batch_prompts(batch: dict) -> list[str]:
    """Distinct prompts of a training file, in first-seen order."""
    seen: dict[str, None] = {}
    for stage in batch_stages(batch):
        for g in stage.get("groups") or []:
            seen.setdefault(g["prompt"], None)
        for s in stage.get("sft") or []:
            seen.setdefault(s["prompt"], None)
    return list(seen)


def batch_prompt_ids(batch: dict, catalog: Catalog | None = None) -> set[str]:
    """Distinct question ids the training file's prompts map to (unmapped prompts are left out)."""
    cat = catalog or load_catalog()
    return {qid for p in batch_prompts(batch) if (qid := cat.id_for_prompt(p)) is not None}


def batch_unmapped_prompts(batch: dict, catalog: Catalog | None = None) -> list[str]:
    cat = catalog or load_catalog()
    return [p for p in batch_prompts(batch) if cat.id_for_prompt(p) is None]
