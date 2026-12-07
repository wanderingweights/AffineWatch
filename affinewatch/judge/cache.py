"""Every judge reply, kept under ``cache/judge/`` and keyed by what it depends on, so nothing is judged twice.

Key = (task, item id, hash of the text sent, key, model, prompt version, and for a second check the first judge's
ruling). A changed question text, key, model or prompt makes a new key, so a stale ruling is never reused.
"""

from __future__ import annotations

import hashlib
import os
import time
from pathlib import Path

import orjson
from pydantic import BaseModel

from .. import config


def root() -> Path:
    return config.CACHE / "judge"


def text_hash(*parts: str) -> str:
    h = hashlib.sha256()
    for p in parts:
        h.update(p.encode("utf-8", "surrogatepass"))
        h.update(b"\x00")
    return h.hexdigest()[:24]


def cache_key(task: str, item_id: str, text_sha: str, key: str, model: str, prompt_version: int, extra: str = "") -> str:
    return text_hash(task, item_id, text_sha, key, model, f"v{prompt_version}", extra)


class Entry(BaseModel):
    task: str
    item_id: str
    model: str  # the model id we asked for
    served_model: str = ""  # the id OpenRouter reported
    prompt_version: int
    role: str  # "a" / "b"
    output: dict  # the validated judge output
    cost_usd: float
    judged_at: int


class Cache:
    def __init__(self, base: Path | None = None) -> None:
        self.base = base or root()

    def path(self, task: str, k: str) -> Path:
        return self.base / task / k[:2] / f"{k}.json"

    def get(self, task: str, k: str) -> Entry | None:
        p = self.path(task, k)
        if not p.exists():
            return None
        try:
            return Entry.model_validate_json(p.read_bytes())
        except ValueError:
            return None

    def put(self, k: str, e: Entry) -> None:
        p = self.path(e.task, k)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_name(f".tmp-{os.getpid()}-{time.monotonic_ns()}-{p.name}")
        tmp.write_bytes(orjson.dumps(e.model_dump()))
        os.replace(tmp, p)
