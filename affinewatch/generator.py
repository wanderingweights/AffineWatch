"""Generator attribution, the epoch funnel and hotkey families.

Writes ``derived/generator.json`` (``models.GeneratorSummary``) and ``derived/generator_batches.json``
(``GeneratorBatches``: per-crown submitter overlap, the hotkey -> family map, the worst submitters).
"""

from __future__ import annotations

import argparse
import statistics
from collections import Counter
from datetime import datetime, timezone
from functools import lru_cache

import orjson
from pydantic import BaseModel, Field

from . import catalog, config, store
from .fetch import cache_path
from .models import FamilyRow, GeneratorEpoch, GeneratorSummary

PREFIX_LEN = 3
FAMILY_MIN_HOTKEYS = 20
FAMILY_MIN_MEDIAN_RATIO = 5
WORST_MIN_QUESTIONS = 20
WORST_TOP = 10
POOL_SUMMARY_REL = "public/pool/summary.json"

OUT_SUMMARY = "generator.json"
OUT_BATCHES = "generator_batches.json"


class CrownSubmission(BaseModel):
    """Who submitted the questions in one crowned training file."""

    round: int
    hotkey: str
    miner_prompts: int
    self_submitted: int
    family_submitted: int
    distinct_submitters: int
    top_submitter_count: int


class WorstSubmitter(BaseModel):
    hotkey: str  # first 8 characters
    questions: int
    withdrawn: int
    share: float


class GeneratorBatches(BaseModel):
    crowns: list[CrownSubmission]
    families: dict[str, str]  # hotkey -> family label
    worst_submitters: list[WorstSubmitter] = Field(default_factory=list)


# ---------------------------------------------------------------------------------------------------------------
# Families


def _accepted_rows() -> list[dict]:
    return list(store.iter_accepted())


def _row_hotkey(row: dict) -> str | None:
    return row.get("hotkey") or row.get("submitter")


def family_label(prefix: str) -> str:
    return prefix + "…"


def detect_families(hotkeys: set[str]) -> dict[str, str]:
    """hotkey -> family label, for hotkeys whose 3-character prefix is over-represented."""
    by_prefix: dict[str, list[str]] = {}
    for hk in hotkeys:
        by_prefix.setdefault(hk[:PREFIX_LEN], []).append(hk)
    if not by_prefix:
        return {}
    median = statistics.median(len(v) for v in by_prefix.values())
    out: dict[str, str] = {}
    for prefix, hks in by_prefix.items():
        if len(hks) >= FAMILY_MIN_HOTKEYS and len(hks) >= FAMILY_MIN_MEDIAN_RATIO * median:
            out.update({hk: family_label(prefix) for hk in hks})
    return out


@lru_cache(maxsize=1)
def family_map() -> dict[str, str]:
    """hotkey -> family label for every Generator submitter hotkey that belongs to a family."""
    return detect_families({hk for r in _accepted_rows() if (hk := _row_hotkey(r))})


def family_of(hotkey: str | None) -> str | None:
    """The family label of a hotkey. Any hotkey sharing a family prefix counts, even one never seen as a submitter."""
    if not hotkey:
        return None
    fam = family_map().get(hotkey)
    if fam is not None:
        return fam
    label = family_label(hotkey[:PREFIX_LEN])
    return label if label in set(family_map().values()) else None


# ---------------------------------------------------------------------------------------------------------------
# Summary


def epoch_closed_at(epoch: str) -> int:
    return int(datetime.strptime(epoch, "%Y%m%dT%H%MZ").replace(tzinfo=timezone.utc).timestamp())


def epoch_ids() -> list[str]:
    root = cache_path("generator/epochs")
    return sorted(p.name for p in root.iterdir() if p.is_dir()) if root.exists() else []


def epochs() -> list[GeneratorEpoch]:
    """One row per published epoch, oldest first. Void epochs (no results) are skipped; older epochs carry no
    ``broken``/``nulled`` counts, which stay None, and no judge block, so ``admitted`` stays None."""
    out = []
    for eid in epoch_ids():
        res = store.generator_results(eid)
        if not res:
            continue
        c = res.get("counts") or {}
        judge = res.get("judge")
        out.append(GeneratorEpoch(
            epoch=eid, closed_at=epoch_closed_at(eid), tasks=int(c.get("tasks", 0)),
            accepted=int(c.get("accepted", 0)), broken=c.get("broken"), nulled=c.get("nulled"),
            admitted=int(judge["admitted"]) if judge and judge.get("admitted") is not None else None,
            hotkeys=len(res.get("hotkeys") or {})))
    return out


def latest_pool() -> frozenset[str]:
    """The active pool of the latest round that has one."""
    for n in reversed(store.rounds()):
        pool = store.active(n)
        if pool is not None:
            return pool
    return frozenset()


def _reserve_size() -> int | None:
    path = cache_path(POOL_SUMMARY_REL)
    if not path.exists():
        return None
    size = orjson.loads(path.read_bytes()).get("reserve_size")
    return int(size) if size is not None else None


def _round_entry_hotkeys() -> list[str]:
    return [e["hotkey"] for n in store.rounds() for e in store.round(n).get("entries") or [] if e.get("hotkey")]


def families(cat: catalog.Catalog, pool: frozenset[str]) -> list[FamilyRow]:
    fmap = family_map()
    rows = _accepted_rows()
    uid_hotkey = {int(r["uid"]): _row_hotkey(r) for r in rows if r.get("uid") is not None}
    weights = (store.generator_payout() or {}).get("weights") or {}
    accepted = Counter(fmap[hk] for r in rows if (hk := _row_hotkey(r)) in fmap)
    hotkeys = Counter(fmap.values())
    pool_q = Counter(fam for qid in pool if (q := cat.get(qid)) is not None and (fam := family_of(q.submitter_hotkey)))
    payout: Counter = Counter()
    for uid, w in weights.items():
        fam = fmap.get(uid_hotkey.get(int(uid)) or "")
        if fam:
            payout[fam] += float(w)
    entries = Counter(fam for hk in _round_entry_hotkeys() if (fam := family_of(hk)))
    out = [FamilyRow(family=f, hotkeys=hotkeys[f], accepted_tasks=accepted[f], pool_questions=pool_q[f],
                     payout_share=payout[f], round_entries=entries[f]) for f in hotkeys]
    return sorted(out, key=lambda r: -r.accepted_tasks)


def summary() -> GeneratorSummary:
    cat = catalog.load_catalog()
    pool = latest_pool()
    fam_rows = families(cat, pool)
    n_accepted = len(_accepted_rows())
    miner_pool = [q for qid in pool if (q := cat.get(qid)) is not None and q.group == "miner"]
    top_acc = max((r.accepted_tasks for r in fam_rows), default=0)
    top_pay = max((r.payout_share for r in fam_rows), default=0.0)
    withdrawn = Counter(q.withdrawn_reason.removeprefix("quality:") for q in cat.values()
                        if q.group == "miner" and q.withdrawn_reason)
    return GeneratorSummary(
        epochs=epochs(), families=fam_rows, pool_miner_questions=len(miner_pool),
        pool_by_origin=dict(Counter(q.origin_dataset or "unknown" for q in miner_pool).most_common()),
        sidelined_by_category=dict(Counter(r.get("category", "unknown") for r in store.iter_sidelined()).most_common()),
        reserve_size=_reserve_size(),
        top_family_share_accepted=top_acc / n_accepted if n_accepted else 0.0,
        top_family_share_payout=top_pay,
        withdrawn_by_reason=dict(withdrawn.most_common()))


# ---------------------------------------------------------------------------------------------------------------
# Per-crown submitter overlap


def crown_submission(n: int, cat: catalog.Catalog) -> CrownSubmission | None:
    b = store.batch(n)
    if not b:
        return None
    hotkey = b.get("hotkey") or ""
    fam = family_of(hotkey)
    miner = [q for qid in catalog.batch_prompt_ids(b, cat) if (q := cat.get(qid)) is not None and q.group == "miner"]
    subs = Counter(q.submitter_hotkey for q in miner if q.submitter_hotkey)
    return CrownSubmission(
        round=n, hotkey=hotkey, miner_prompts=len(miner),
        self_submitted=sum(1 for q in miner if q.submitter_hotkey == hotkey),
        family_submitted=sum(1 for q in miner if fam and family_of(q.submitter_hotkey) == fam),
        distinct_submitters=len(subs), top_submitter_count=max(subs.values(), default=0))


def worst_submitters(cat: catalog.Catalog) -> list[WorstSubmitter]:
    total: Counter = Counter()
    bad: Counter = Counter()
    for q in cat.values():
        if q.submitter_hotkey:
            total[q.submitter_hotkey] += 1
            bad[q.submitter_hotkey] += q.withdrawn_reason is not None
    rows = [WorstSubmitter(hotkey=hk[:8], questions=t, withdrawn=bad[hk], share=bad[hk] / t)
            for hk, t in total.items() if t >= WORST_MIN_QUESTIONS]
    rows.sort(key=lambda r: (-r.share, -r.questions, r.hotkey))
    return rows[:WORST_TOP]


def batches() -> GeneratorBatches:
    cat = catalog.load_catalog()
    crowns = [c for n in store.batch_rounds() if (c := crown_submission(n, cat)) is not None]
    return GeneratorBatches(crowns=crowns, families=dict(sorted(family_map().items())),
                            worst_submitters=worst_submitters(cat))


# ---------------------------------------------------------------------------------------------------------------
# CLI


def derive(force: bool = False) -> tuple[GeneratorSummary, GeneratorBatches]:
    """Always recomputes (cheap); ``force`` is accepted for CLI symmetry with the other modules."""
    family_map.cache_clear()
    summ, bat = summary(), batches()
    config.DERIVED.mkdir(parents=True, exist_ok=True)
    (config.DERIVED / OUT_SUMMARY).write_bytes(orjson.dumps(summ.model_dump(), option=orjson.OPT_INDENT_2))
    (config.DERIVED / OUT_BATCHES).write_bytes(orjson.dumps(bat.model_dump(), option=orjson.OPT_INDENT_2))
    return summ, bat


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python3 -m affinewatch.generator")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args(argv)
    summ, bat = derive(force=args.force)
    print(f"generator: {len(summ.epochs)} epochs, {len(summ.families)} families, {len(bat.crowns)} crowns")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
