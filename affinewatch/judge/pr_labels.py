"""Plain-English labels (at most 40 characters) for the merged pull requests the timeline shows.

Input per pull request: its title, the first ~1k characters of its description and its changed paths. The
description and merge sha are fetched once from GitHub and kept in ``cache/judge/pr/<number>.json``; the label is
cached by pull request number and merge sha (through the judge cache), so each one is asked for once.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import orjson
from pydantic import BaseModel, ValidationError

from .. import config, fetch
from . import cache as cache_mod
from .engine import Engine, house_style, trim_title

class PrInfo(BaseModel):
    number: int
    title: str
    merged_at: int | None = None
    paths: list[str] = []
    body: str = ""
    merge_sha: str = ""


def _detail_path(n: int) -> Path:
    return cache_mod.root() / "pr" / f"{n}.json"


def _detail(n: int) -> tuple[str, str] | None:
    """(body, merge sha), fetched once. None when GitHub cannot be reached (tried again next run)."""
    p = _detail_path(n)
    if p.exists():
        d = orjson.loads(p.read_bytes())
        return d.get("body") or "", d.get("merge_sha") or ""
    try:
        d = fetch._gh(f"repos/{config.GITHUB_REPO}/pulls/{n}", fetch.GithubReport())
    except fetch.GhError as exc:
        print(f"judge: PR {n} description unavailable ({exc})")
        return None
    body, sha = str(d.get("body") or "")[:4000], str(d.get("merge_commit_sha") or "")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(orjson.dumps({"body": body, "merge_sha": sha}))
    return body, sha


def pulls() -> list[PrInfo]:
    path = config.CACHE / config.GITHUB_DIR_REL / "pulls.json"
    if not path.exists():
        return []
    out = []
    for x in orjson.loads(path.read_bytes()):
        try:
            n = int(x["number"])
        except (KeyError, TypeError, ValueError):
            continue
        files_p = config.CACHE / config.GITHUB_DIR_REL / "pr_files" / f"{n}.json"
        paths = orjson.loads(files_p.read_bytes()) if files_p.exists() else list(x.get("v2_files") or [])
        try:
            out.append(PrInfo(number=n, title=str(x.get("title") or ""), merged_at=x.get("merged_at"),
                              paths=[str(p) for p in paths]))
        except ValidationError:
            continue
    return out


def labels(engine: Engine, model: str, concurrency: int = 4) -> dict[int, str]:
    prs = pulls()
    details = {pr.number: _detail(pr.number) for pr in prs}  # sequential: polite to GitHub, cached after once

    def one(pr: PrInfo) -> tuple[int, str | None]:
        body, sha = details[pr.number] or ("", "")
        label = engine.pr_label(model, pr.number, sha or f"merged:{pr.merged_at}", pr.title, body, pr.paths)
        if label is None and engine.client is not None:  # failed or over budget: the trimmed title for now
            label = house_style(trim_title(pr.title))
        return pr.number, label  # offline and not cached: None, say nothing rather than guess

    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        return {n: lab for n, lab in pool.map(one, prs) if lab is not None}
