"""Rule-change, cleanup, incident and code-change markers on the shared round axis -> ``derived/markers.json``.

Every marker is derived from data at build time; nothing about a particular round is written here. Sources:

- rules: a ``params_hash`` change between consecutive rounds, named by diffing the two parameter snapshots when both
  are known, else matched by date to the "Rule changelog" of ``llms.txt`` (marked inferred); changes visible in the
  round files themselves (the crown bar in the reason text, ``pool.rule_version``, the first crown that is not folded
  into the head at once) and the first appearance of any new key in round.json (top level, ``entries[]``, ``pool``,
  ``confirmation``);
- incidents: head reverts (``head_chain.reverts``), the crown each revert undid, runs of ``no_decision`` rounds;
- cleanups: ``pool.retired[]`` rows with reason withdrawn, joined to ``withdrawn.jsonl`` for the reasons;
- code: merged pull requests that touch the validator, mapped to the round open at merge time.

At most one marker per (round, kind): several rule changes in one round share a marker labelled by the most
important one. Run: ``python3 -m affinewatch.timeline``.
"""

from __future__ import annotations

import datetime as dt
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Iterable

import orjson
from pydantic import BaseModel, Field, TypeAdapter

from . import config, store
from .fetch import cache_path
from .metrics_round import crown_bars, winner_entry
from .models import Marker, PrRef

MARKERS_PATH = config.DERIVED / "markers.json"
CHANGELOG_PATHS = [cache_path("public/llms.txt")]
_MARKERS_ADAPTER = TypeAdapter(list[Marker])
_CHANGELOG_LINE = re.compile(r"^- (\d{4}-\d{2}-\d{2}) / (.+)$")
_TICKED = re.compile(r"`([^`]+)`")
# An entry that says the hashes did not change cannot explain a hash change ("existing ... unchanged" can: the new
# approved settings get a new hash).
_NO_HASH_CHANGE = re.compile(r"(?<!existing )params hashes are unchanged|without changing hashes")
_ERROR_NOTE = re.compile(r"^(\w+Error):")

LABEL_MAX = 32
CODE_LABEL_MAX = 28  # a pull request title used as a label
PR_LABEL_MAX = 40  # the judges' plain label of a pull request (Core.judge.pr_labels)
CODE_GROUP_WINDOW_S = 2 * 3600  # the same change merged into several branches within this time is one item
CODE_DETAIL_MAX = 6
AP = "’"  # the apostrophe the pages print
EVIDENCE_CODE = ("merge time of the pull requests mapped to the round open then (merged, not necessarily deployed "
                 "in this round)")


class ParamWord(BaseModel):
    short: str  # for labels
    long: str  # for details
    priority: int  # lower = more important when a round has several rule changes


# Plain words for validator parameters. Unknown parameters keep their raw name, in ``detail`` only.
PARAM_WORDS: dict[str, ParamWord] = {
    "z_crown": ParamWord(short="crown bar", long="crown bar", priority=0),
    "merge_after_confirm": ParamWord(short="merge after retest", long="merge only after a passed retest",
                                     priority=1),
    "max_kl_tok": ParamWord(short="drift cap", long="behaviour-drift cap", priority=2),
    "recite_max_share": ParamWord(short="copy limit", long="copied-text limit", priority=2),
    "anchor_n": ParamWord(short="easy checks", long="easy check questions", priority=3),
    "anchor_z_veto": ParamWord(short="easy-check veto", long="easy-check veto threshold", priority=3),
    "z_bar": ParamWord(short="retest bar", long="retest bar", priority=4),
    "rotation_rule": ParamWord(short="pool entry rule", long="pool entry rule", priority=4),
    "null_samples_per_task": ParamWord(short="runs per question", long="runs of the defending model per question",
                                       priority=5),
    "n_tasks": ParamWord(short="test size", long="test size", priority=5),
    "batch_cap": ParamWord(short="seats per round", long="seats per round", priority=5),
    "max_stages": ParamWord(short="stages per file", long="training stages per file", priority=5),
    "min_kl_tok": ParamWord(short="minimum drift", long="minimum behaviour drift per token", priority=5),
    "min_kl_seq": ParamWord(short="minimum drift", long="minimum behaviour drift per answer", priority=5),
    "squat_min_wait_s": ParamWord(short="seat wait", long="longest wait for a seat", priority=5),
}
PRIORITY_OTHER = 6
PRIORITY_UNLISTED = 8
PRIORITY_NEW_FIELDS = 9

# Plain words for new round.json keys: (key prefix, the parameter it belongs to, words).
KEY_WORDS: list[tuple[str, str, str]] = [
    ("anchors", "anchor_n", "its easy check questions"),
    ("entries.anchor_", "anchor_n", f"each entry{AP}s result on the easy check questions"),
    ("pool.guard_", "rotation_rule", "the pool entry check results"),
    ("pool.next_up_eligible", "rotation_rule", "the number of questions cleared to enter next"),
    ("confirmation.merged", "merge_after_confirm", "whether a retested crown was merged"),
]

WITHDRAWN_WORDS = {  # as the Test and pool page names them
    "duplicate": "duplicate",
    "bad_key": "wrong key",
    "multi_answer": "several valid answers",
    "ill_posed": "ill-posed",
    "ambiguous": "ambiguous",
    "format_mismatch": "answer format mismatch",
    "proof": "asks for a proof",
    "partial_key": "key covers part of the answer",
    "needs_figure": "needs a missing figure",
    "truncated": "cut off",
    "trivial": "trivial",
    "mc_letter_key": "multiple-choice letter as key",
}
ERROR_WORDS = {"InfraError": "infrastructure failure"}
# What a revert's reason says the undone crown did: (substring of the reason, label).
class RevertWords(BaseModel):
    keys: tuple[str, ...]  # substrings of the revert's reason (lower case)
    label: str
    detail: str


REVERT_WORDS: list[RevertWords] = [
    RevertWords(keys=("memoriz", "memoris", "recit"), label="Answer keys smuggled in",
                detail="The operator reverted this crown: the crowned file contained the answer keys."),
]
REVERT_DEFAULT = "Crown reverted by hand"
# Validator words in a revert's reason, said plainly (applied in order).
REASON_PLAIN: list[tuple[str, str]] = [
    (r"pending crown", "crown"),
    (r"failed confirmation", "failed its retest"),
    (r"confirmation", "retest"),
    (r";?\s*head reverted to the head before that crown", ""),
    (r"\bheads?\b", "model"),
]

KIND_ORDER = {"incident": 0, "cleanup": 1, "rule": 2, "code": 3}


class Event(BaseModel):
    """A candidate marker before merging per (round, kind)."""

    round: int
    kind: str
    rule: str  # what changed (parameter name or detector id); events with the same rule in a round merge
    priority: int
    label: str
    detail: str
    evidence: str
    inferred: bool = False
    prs: list[PrRef] = Field(default_factory=list)


class ChangelogEntry(BaseModel):
    date: dt.date
    text: str  # the whole entry, continuation lines joined

    @property
    def ticked(self) -> list[str]:
        return _TICKED.findall(self.text)

    @property
    def head(self) -> str:
        return self.text.split(" / ", 1)[0]

    @property
    def changes_hash(self) -> bool:
        return not _NO_HASH_CHANGE.search(self.text)


# ---------------------------------------------------------------------------------------------------------------
# Inputs


def changelog() -> list[ChangelogEntry]:
    """Entries of the "Rule changelog" section of the newest llms.txt we have (cached live copy, else the seed)."""
    path = next((p for p in CHANGELOG_PATHS if p.exists() and "## Rule changelog" in p.read_text("utf-8")), None)
    if path is None:
        return []
    lines = path.read_text("utf-8").split("## Rule changelog", 1)[1].splitlines()
    out: list[ChangelogEntry] = []
    cur: list[str] | None = None
    date: dt.date | None = None

    def close() -> None:
        if cur is not None and date is not None:
            out.append(ChangelogEntry(date=date, text=" ".join(cur)))

    for line in lines[1:]:
        if line.startswith("## "):
            break
        m = _CHANGELOG_LINE.match(line)
        if m:
            close()
            date, cur = dt.date.fromisoformat(m.group(1)), [m.group(2).strip()]
        elif cur is not None and line.startswith("  ") and line.strip():
            cur.append(line.strip())
        elif cur is not None and (not line.strip() or line.startswith("- ")):
            close()
            cur, date = None, None
    close()
    return out


def _params_snapshot(h: str) -> dict | None:
    fn = getattr(store, "params_snapshot", None)
    if fn is None or not h:
        return None
    try:
        return fn(h)
    except FileNotFoundError:
        return None


def _flatten(d: dict, prefix: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(_flatten(v, key + "."))
        else:
            out[key] = v
    return out


def _known_params() -> set[str]:
    names = set(PARAM_WORDS)
    mining = store.mining() or {}
    names |= set(_flatten(mining.get("params") or {}))
    names |= {k.rsplit(".", 1)[-1] for k in _flatten(mining.get("params") or {})}
    hashes = getattr(store, "params_hashes", None)
    for h in (hashes() if hashes else []):
        snap = _params_snapshot(h)
        if snap:
            names |= set(_flatten(snap))
    return names


def _pull_requests() -> list:
    fn = getattr(store, "pull_requests", None)
    if fn is None:
        return []
    try:
        return list(fn() or [])
    except FileNotFoundError:
        return []


def _get(obj, name: str, default=None):
    return obj.get(name, default) if isinstance(obj, dict) else getattr(obj, name, default)


def _unix(v) -> int | None:
    if v is None:
        return None
    if isinstance(v, (int, float)):
        return int(v)
    return int(dt.datetime.fromisoformat(str(v).replace("Z", "+00:00")).timestamp())


# ---------------------------------------------------------------------------------------------------------------
# Small helpers


def _opened(n: int) -> dt.date:
    return dt.datetime.fromtimestamp(store.round(n)["opened_at"], dt.UTC).date()


def _rel(n: int) -> str:
    return config.round_rel(n)


def _cap(text: str) -> str:
    return text[:1].upper() + text[1:]


def _short(text: str, n: int = LABEL_MAX) -> str:
    text = " ".join(text.split())
    return text if len(text) <= n else text[: n - 1].rstrip() + "…"


def _fmt(v) -> str:
    if isinstance(v, bool):
        return "on" if v else "off"
    if isinstance(v, float):
        return f"{v:g}"
    return str(v)


def _word(param: str) -> ParamWord | None:
    return PARAM_WORDS.get(param) or PARAM_WORDS.get(param.rsplit(".", 1)[-1])


def _priority(param: str) -> int:
    w = _word(param)
    return w.priority if w else PRIORITY_OTHER


def _round_at(rounds: list[int], t: int, *, after_last: bool) -> int | None:
    """The round open at time t: opened_at <= t < next round's opened_at. Before the first round: None. After the
    last round opened: the last round when ``after_last``, else only while it is still open."""
    if not rounds or t < store.round(rounds[0])["opened_at"]:
        return None
    for a, b in zip(rounds, rounds[1:]):
        if store.round(a)["opened_at"] <= t < store.round(b)["opened_at"]:
            return a
    last = rounds[-1]
    if after_last or t <= store.round(last)["closed_at"]:
        return last
    return None


def _changelog_for(log: list[ChangelogEntry], param: str, n: int) -> ChangelogEntry | None:
    """The changelog entry naming ``param`` dated nearest to round n's opening (same day first, then the latest
    one before it, then the earliest after it)."""
    cands = [e for e in log if param in e.ticked]
    if not cands:
        return None
    day = _opened(n)
    same = [e for e in cands if e.date == day]
    before = [e for e in cands if e.date < day]
    return (same or before[-1:] or sorted(cands, key=lambda e: e.date))[0]


def _date_note(entry: ChangelogEntry | None, n: int, param: str) -> str:
    if entry is None:
        return ""
    opened = _opened(n)
    agree = "same day" if opened == entry.date else f"round opened {opened.isoformat()}"
    return f"; changelog {entry.date.isoformat()} `{param}` ({agree})"


# ---------------------------------------------------------------------------------------------------------------
# Rule detectors (each returns events; the rule id is the parameter the change belongs to)


def _bar_events(rounds: list[int], log: list[ChangelogEntry]) -> list[Event]:
    bars = crown_bars(rounds)
    out = []
    for a, b in zip(rounds, rounds[1:]):
        if a in bars and b in bars and bars[a] != bars[b]:
            verb = "raised" if bars[b] > bars[a] else "lowered"
            out.append(Event(
                round=b, kind="rule", rule="z_crown", priority=_priority("z_crown"),
                label=f"Crown bar {verb} to {bars[b]:g}",
                detail=f"A crown now needs a signal above {bars[b]:g} (it was {bars[a]:g}).",
                evidence=f"{_rel(b)} reason/entries[].reason say 'z above {bars[b]:g}', {_rel(a)} "
                         f"'{bars[a]:g}'" + _date_note(_changelog_for(log, "z_crown", b), b, "z_crown")))
    return out


def _version_tail(v: str) -> str:
    return v.rsplit("-", 1)[-1]


def _rule_version_events(rounds: list[int], log: list[ChangelogEntry]) -> list[Event]:
    out = []
    vs = [(n, (store.round(n).get("pool") or {}).get("rule_version")) for n in rounds]
    for (a, va), (b, vb) in zip(vs, vs[1:]):
        if va and vb and va != vb:
            out.append(Event(
                round=b, kind="rule", rule="rotation_rule", priority=_priority("rotation_rule"),
                label=_short(f"Pool entry rule {_version_tail(va)} → {_version_tail(vb)}"),
                detail=f"The pool entry rule changed from {_version_tail(va)} to {_version_tail(vb)}.",
                evidence=f"{_rel(b)} pool.rule_version {va} -> {vb}"
                         + _date_note(_changelog_for(log, "rotation_rule", b), b, "rotation_rule")))
    return out


def _held_crown_events(rounds: list[int], log: list[ChangelogEntry]) -> list[Event]:
    """The first crown that the next round still does not test against: merging waits for the retest."""
    first_merged = next((n for n in rounds if "merged" in (store.round(n).get("confirmation") or {})), None)
    for a, b in zip(rounds, rounds[1:]):
        ra, rb = store.round(a), store.round(b)
        if winner_entry(a) is None or ra.get("new_head_version_id"):
            continue
        if rb.get("head_version_id") == ra.get("head_version_id"):
            ev = f"{_rel(a)} is the first crown with no new_head_version_id; r{b} still tests the same head_version_id"
            if first_merged is not None:
                ev += f"; {_rel(first_merged)} confirmation.merged first present"
            return [Event(
                round=a, kind="rule", rule="merge_after_confirm", priority=_priority("merge_after_confirm"),
                label=_short(_cap(PARAM_WORDS["merge_after_confirm"].long)),
                detail="A crown is merged only after it passes its retest in the next round. Until then the defending "
                       "model stays as it was: every entry starts from it and is scored against it.",
                evidence=ev + _date_note(_changelog_for(log, "merge_after_confirm", a), a, "merge_after_confirm"))]
    return []


_BLOCKS: dict[str, Callable[[dict], list[dict]]] = {
    "": lambda r: [r],
    "entries.": lambda r: [e for e in r.get("entries") or [] if isinstance(e, dict)],
    "pool.": lambda r: [r["pool"]] if isinstance(r.get("pool"), dict) else [],
    "confirmation.": lambda r: [r["confirmation"]] if isinstance(r.get("confirmation"), dict) else [],
}


def new_keys(rounds: list[int]) -> dict[int, list[str]]:
    """round -> keys (``pool.guard_pass``, ``entries.anchor_z``, ``anchors``) first published in that round.

    A key counts when its block (the round, an entry, the pool or the confirmation) appeared in an earlier round
    without it, and it is present in every later instance of the block (so intermittent blocks are not news)."""
    out: dict[int, list[str]] = {}
    for prefix, get in _BLOCKS.items():
        inst: list[tuple[int, set[str]]] = []
        for n in rounds:
            objs = get(store.round(n))
            if objs:
                inst.append((n, set().union(*(o.keys() for o in objs))))
        seen: set[str] = set()
        for i, (n, keys) in enumerate(inst):
            if i > 0:
                for k in sorted(keys - seen):
                    if all(k in later for _, later in inst[i:]):
                        out.setdefault(n, []).append(prefix + k)
            seen |= keys
    return out


def _value_size(n: int, key: str) -> int | None:
    if "." in key:
        return None
    v = store.round(n).get(key)
    if isinstance(v, dict) and isinstance(v.get("ids"), list):
        return len(v["ids"])
    return len(v) if isinstance(v, list) else None


def _new_key_events(rounds: list[int], log: list[ChangelogEntry]) -> list[Event]:
    out = []
    for n, keys in sorted(new_keys(rounds).items()):
        named: dict[str, list[tuple[str, str]]] = {}
        unnamed: list[str] = []
        for k in keys:
            hit = next(((rule, words) for pre, rule, words in KEY_WORDS if k.startswith(pre)), None)
            if hit is None:
                unnamed.append(k)
            else:
                named.setdefault(hit[0], []).append((k, hit[1]))
        for rule, items in named.items():
            words = list(dict.fromkeys(w for _, w in items))
            sizes = [s for k, _ in items if (s := _value_size(n, k))]
            size = f" ({sizes[0]} per round)" if sizes else ""
            w = PARAM_WORDS[rule]
            out.append(Event(
                round=n, kind="rule", rule=rule, priority=w.priority, label=_short(f"{_cap(w.long)} added"),
                detail=f"Each round now publishes {' and '.join(words)}{size}.",
                evidence=f"{_rel(n)} first round with " + ", ".join(k for k, _ in items)
                         + _date_note(_changelog_for(log, rule, n), n, rule)))
        if unnamed:
            out.append(Event(
                round=n, kind="rule", rule="new_fields", priority=PRIORITY_NEW_FIELDS, label="New public fields",
                detail=f"First published in this round: {', '.join(unnamed)}.",
                evidence=f"{_rel(n)} first round with these keys"))
    return out


def _snapshot_events(n: int, prev: int, a: dict, b: dict) -> list[Event]:
    fa, fb = _flatten(a), _flatten(b)
    out = []
    for p in sorted(set(fa) | set(fb)):
        old, new = fa.get(p), fb.get(p)
        if old == new:
            continue
        w = _word(p)
        if w is None:
            label, detail = "Settings changed", f"{p}: {_fmt(old)} → {_fmt(new)}."
        else:
            if isinstance(new, bool):
                label = _cap(w.long) if new else f"{_cap(w.short)} off"
            elif isinstance(new, (int, float)) and isinstance(old, (int, float)) and not isinstance(old, bool):
                if not old:
                    label = f"{_cap(w.short)} set to {_fmt(new)}"
                elif not new:
                    label = f"{_cap(w.short)} off"
                else:
                    label = f"{_cap(w.short)} {'raised' if new > old else 'lowered'} to {_fmt(new)}"
            else:
                label = f"{_cap(w.short)} changed"
            detail = f"{_cap(w.long)}: {_fmt(old)} → {_fmt(new)}."
        out.append(Event(round=n, kind="rule", rule=p, priority=_priority(p), label=_short(label), detail=detail,
                         evidence=f"params snapshots of {_rel(prev)} and {_rel(n)} differ in {p}"))
    return out


def _hash_events(rounds: list[int], log: list[ChangelogEntry], observed: set[tuple[int, str]]) -> list[Event]:
    """Name every params_hash change: snapshot diff when both are known, else an observed change in the same round,
    else the changelog entry of the same day (inferred), else an unlisted change."""
    changes = [(a, b) for a, b in zip(rounds, rounds[1:])
               if store.round(a).get("params_hash") != store.round(b).get("params_hash")]
    observed_rounds = {n for n, _ in observed}
    observable = {rule for _, rule in observed} | set(_OBSERVABLE)
    known = _known_params()
    entries = [e for e in log if e.changes_hash]
    out: list[Event] = []
    pending: list[tuple[int, int]] = []
    for a, b in changes:
        ha, hb = store.round(a)["params_hash"], store.round(b)["params_hash"]
        sa, sb = _params_snapshot(ha), _params_snapshot(hb)
        if sa is not None and sb is not None:
            out.extend(_snapshot_events(b, a, sa, sb))
        elif b not in observed_rounds:
            pending.append((a, b))
    # changelog entries about settings no round file shows, matched to same-day unexplained hash changes
    for e in sorted(entries, key=lambda e: e.date):
        params = [t for t in dict.fromkeys(e.ticked) if t in known]
        if not params or set(params) & observable:
            continue
        hit = next(((a, b) for a, b in pending if _opened(b) == e.date), None)
        if hit is None:
            continue
        pending.remove(hit)
        a, b = hit
        params.sort(key=_priority)
        named = [_word(p) for p in params if _word(p) is not None]
        label = " and ".join(w.short for w in named) + " changed" if named else "Settings changed"
        label = label if len(label) <= LABEL_MAX else named[0].short + " and more changed"
        longs = " and ".join(w.long for w in named) or " and ".join(params)
        out.append(Event(
            round=b, kind="rule", rule=params[0], priority=min(_priority(p) for p in params),
            label=_short(_cap(label)), inferred=True,
            detail=f"The settings changed here; by date this matches the changelog entry on the {longs}.",
            evidence=f"inferred: no parameter snapshot for these hashes; params_hash {store.round(a)['params_hash'][:8]}"
                     f" -> {store.round(b)['params_hash'][:8]} ({_rel(a)} -> {_rel(b)}) is the first unexplained change "
                     f"on the changelog date; changelog {e.date.isoformat()} `{e.head.strip('`')}`"))
    for a, b in pending:
        out.append(Event(
            round=b, kind="rule", rule="settings", priority=PRIORITY_UNLISTED, label="Unlisted settings change",
            detail=f"The validator{AP}s settings changed; no parameter snapshot or changelog entry explains it.",
            evidence=f"{_rel(a)} params_hash {store.round(a)['params_hash'][:8]} -> {_rel(b)} "
                     f"{store.round(b)['params_hash'][:8]}; no changelog entry left to match on {_opened(b).isoformat()}"))
    # observed changes that coincide with a hash change say so in their evidence
    return out


# Parameters with a round-file detector: their changelog entries annotate observations, never drive inference.
_OBSERVABLE = ("z_crown", "z_bar", "rotation_rule", "merge_after_confirm") + tuple(
    dict.fromkeys(rule for _, rule, _ in KEY_WORDS))


def _rule_events(rounds: list[int], log: list[ChangelogEntry]) -> list[Event]:
    events = _bar_events(rounds, log) + _rule_version_events(rounds, log) + _held_crown_events(rounds, log) \
        + _new_key_events(rounds, log)
    observed = {(e.round, e.rule) for e in events if e.rule != "new_fields"}
    hash_rounds = {b for a, b in zip(rounds, rounds[1:])
                   if store.round(a).get("params_hash") != store.round(b).get("params_hash")}
    for e in events:
        if e.round in hash_rounds and e.rule != "new_fields":
            prev = rounds[rounds.index(e.round) - 1]
            e.evidence += (f"; params_hash {store.round(prev)['params_hash'][:8]} -> "
                           f"{store.round(e.round)['params_hash'][:8]} in the same round")
    return events + _hash_events(rounds, log, observed)


# ---------------------------------------------------------------------------------------------------------------
# Cleanups, incidents, code


def _cleanup_events(rounds: list[int]) -> list[Event]:
    wd = store.withdrawn()
    out = []
    for n in rounds:
        ids = [x["id"] for x in (store.round(n).get("pool") or {}).get("retired") or []
               if x.get("reason") == "withdrawn"]
        if not ids:
            continue
        c = Counter(wd[i].reason.split(":", 1)[-1] if i in wd else "reason not published" for i in ids)
        parts = ", ".join(f"{WITHDRAWN_WORDS.get(k, k.replace('_', ' '))} {v}" for k, v in c.most_common())
        k = len(ids)
        out.append(Event(
            round=n, kind="cleanup", rule="withdrawn", priority=0,
            label=f"{k:,} broken {'question' if k == 1 else 'questions'} removed",
            detail=f"{k:,} {'question' if k == 1 else 'questions'} found broken left the pool before this "
                   f"round{AP}s test: {parts}.",
            evidence=f"{_rel(n)} pool.retired[] reason withdrawn ({len(ids)}), reasons from {config.WITHDRAWN}"))
    return out


def _revert_words(reason: str) -> RevertWords:
    low = reason.lower()
    hit = next((w for w in REVERT_WORDS if any(k in low for k in w.keys)), None)
    if hit is not None:
        return hit
    plain = reason
    for pat, rep in REASON_PLAIN:
        plain = re.sub(pat, rep, plain, flags=re.IGNORECASE)
    plain = plain.strip(" ;,.")
    return RevertWords(keys=(), label=REVERT_DEFAULT,
                       detail="The operator reverted this crown" + (f": {plain}." if plain else "."))


def _drift_cap(n: int) -> float | None:
    """The behaviour-drift cap: from round n's params snapshot, else the newest snapshot, else the live params."""
    cands = [_params_snapshot(store.round(n).get("params_hash") or "")]
    hashes = getattr(store, "params_hashes", None)
    cands += [_params_snapshot(h) for h in reversed(hashes() if hashes else [])]
    cands.append((store.mining() or {}).get("params"))
    for snap in cands:
        if snap and snap.get("max_kl_tok"):
            return float(snap["max_kl_tok"])
    return None


def _incident_events(rounds: list[int]) -> list[Event]:
    out: list[Event] = []
    rset = set(rounds)
    chain = store.head_chain()
    by_new_head = {store.round(n).get("new_head_version_id"): n for n in rounds
                   if store.round(n).get("new_head_version_id")}
    for rv in chain.reverts:
        crowns = sorted(by_new_head[v] for v in rv.reverted_version_ids if v in by_new_head)
        for c in crowns:
            if c not in rset:
                continue
            w = winner_entry(c) or {}
            delta, kl = w.get("delta"), w.get("kl_tok")
            words = _revert_words(rv.reason)
            pts = f" (+{delta * 100:.0f} points)" if delta is not None and delta > 0 else ""
            cap = _drift_cap(c)
            facts = [f"Gain {delta * 100:+.0f} points" if delta is not None else "",
                     (f"behaviour drift {kl:.2f}" + (f" against a {cap:g} cap" if cap else "")) if kl is not None
                     else ""]
            facts_text = "; ".join(x for x in facts if x)
            out.append(Event(
                round=c, kind="incident", rule="reverted_crown", priority=0,
                label=_short(words.label + pts, LABEL_MAX + 10),
                detail=words.detail + (f" {_cap(facts_text)}." if facts_text else ""),
                evidence=f"{config.HEAD_CHAIN} reverts[].reverted_version_ids holds {_rel(c)} new_head_version_id; "
                         f"entries[winner] delta/z/kl_tok"))
        if rv.at is None:
            continue
        n = _round_at(rounds, rv.at, after_last=False)
        if n is None:
            continue
        r = store.round(n)
        if r["opened_at"] <= rv.at <= r["closed_at"]:
            where = f"while {_rel(n)} was open"
        else:
            nxt = next((m for m in rounds if store.round(m)["opened_at"] > rv.at), None)
            if nxt is None:
                continue
            n, where = nxt, f"after {_rel(n)} closed, before r{nxt} opened"
        back = f"the version before round {crowns[0]}{AP}s crown" if crowns else "an earlier version"
        same = store.round(n).get("head_version_id") == rv.to_version_id
        out.append(Event(
            round=n, kind="incident", rule="revert", priority=1, label="Reverted by hand",
            detail=f"The operator put the model back to {back}"
                   + ("; from this round on it is the defending model." if same else "."),
            evidence=f"{config.HEAD_CHAIN} reverts[].at = {rv.at} ({where})"
                     + (f"; {_rel(n)} head_version_id = reverts[].to_version_id" if same else "")))
    # runs of rounds without a decision
    i = 0
    while i < len(rounds):
        if store.round(rounds[i]).get("outcome") != "no_decision":
            i += 1
            continue
        j = i
        while j + 1 < len(rounds) and store.round(rounds[j + 1]).get("outcome") == "no_decision":
            j += 1
        first, last, k = rounds[i], rounds[j], j - i + 1
        notes = Counter(_plain_note(str(store.round(rounds[x]).get("note") or store.round(rounds[x]).get("reason")
                                        or "")) for x in range(i, j + 1))
        note_text = "; ".join(f"{t} ({c})" for t, c in notes.most_common() if t)
        out.append(Event(
            round=first, kind="incident", rule="no_decision", priority=2,
            label=f"{k} rounds without a decision" if k > 1 else "Round without a decision",
            detail=(f"Rounds {first} to {last} ended with no decision: nothing was crowned." if k > 1
                    else "The round ended with no decision: nothing was crowned.")
                   + (f" Notes: {note_text}." if note_text else ""),
            evidence=f"{_rel(first)}" + (f" to r{last}" if k > 1 else "") + " outcome = no_decision"))
        i = j + 1
    return out


def _plain_note(note: str) -> str:
    m = _ERROR_NOTE.match(note)
    return ERROR_WORDS.get(m.group(1), "error") if m else note


def _norm_title(title: str, base: str = "") -> str:
    t = title.strip()
    if base and t.endswith(f"({base})"):
        t = t[: -len(base) - 2]
    t = t.lower()
    t = re.sub(r"^\s*(\[[^\]]*\]\s*)+", "", t)
    t = re.sub(r"^(backport|cherry[- ]pick)\b[:\s-]*", "", t)
    return re.sub(r"[^a-z0-9]+", " ", t).strip()


class CodeItem(BaseModel):
    """One change, possibly merged into several branches."""

    prs: list[PrRef]

    @property
    def guard(self) -> bool:
        return any(p.guard for p in self.prs)

    @property
    def label(self) -> str | None:
        """The judges' plain label of the change: its first pull request's, else another of its pull requests'."""
        return next((p.label for p in self.prs if p.label), None)

    def text(self) -> str:
        nums = "/".join(f"#{p.number}" for p in self.prs)
        return f"{nums} {self.label or _short(self.prs[0].title, CODE_LABEL_MAX * 2)}"


def _group(refs: list[PrRef]) -> list[CodeItem]:
    """Pull requests as changes: the same normalised title merged within two hours is one change."""
    items: list[CodeItem] = []
    for r in sorted(refs, key=lambda r: (r.merged_at, r.number)):
        key = _norm_title(r.title, r.base)
        hit = next((it for it in reversed(items) if _norm_title(it.prs[0].title, it.prs[0].base) == key
                    and r.merged_at - it.prs[0].merged_at <= CODE_GROUP_WINDOW_S), None)
        if hit is not None:
            hit.prs.append(r)
        else:
            items.append(CodeItem(prs=[r]))
    return items


def code_items(prs: Iterable) -> list[CodeItem]:
    """Merged pull requests that touch the validator, grouped: same normalised title merged within two hours."""
    refs: list[PrRef] = []
    for p in prs:
        if not _get(p, "touches_v2", False):
            continue
        t = _unix(_get(p, "merged_at"))
        if t is None:
            continue
        refs.append(PrRef(number=int(_get(p, "number")), title=str(_get(p, "title") or ""),
                          url=str(_get(p, "url") or ""), merged_at=t, base=str(_get(p, "base") or ""),
                          guard=bool(_get(p, "guard", False))))
    return _group(refs)


def _code_order(items: list[CodeItem]) -> list[CodeItem]:
    """The changes of one code marker as it lists them: those touching the pool guard first, then by merge time."""
    return sorted(items, key=lambda it: (not it.guard, it.prs[0].merged_at))


def _code_detail(items: list[CodeItem]) -> str:
    """"#366 Fix …; #367 …; +2 more", led by "Pool guard: " when a change touches the pool quality guard."""
    shown = [it.text() for it in items[:CODE_DETAIL_MAX]]
    more = len(items) - len(shown)
    detail = "; ".join(shown) + (f"; +{more} more" if more else "")
    return "Pool guard: " + detail if any(it.guard for it in items) else detail


def _code_events(rounds: list[int]) -> list[Event]:
    by_round: dict[int, list[CodeItem]] = {}
    for it in code_items(_pull_requests()):
        n = _round_at(rounds, it.prs[0].merged_at, after_last=True)
        if n is not None:
            by_round.setdefault(n, []).append(it)
    out = []
    for n, items in sorted(by_round.items()):
        items = _code_order(items)
        label = _short(items[0].prs[0].title, CODE_LABEL_MAX) if len(items) == 1 else f"{len(items)} code changes"
        out.append(Event(round=n, kind="code", rule="code", priority=0, label=label, detail=_code_detail(items),
                         evidence=EVIDENCE_CODE, prs=[p for it in items for p in it.prs]))
    return out


def label_code_markers(markers: list[Marker], labels: dict[int, str]) -> list[Marker]:
    """``markers`` with the judges' plain pull-request labels joined in (they arrive after the markers are derived).

    Every labelled pull request gets its label. A code marker that stands for one change (one pull request, the same
    change merged into several branches, or several pull requests with one label) is named by that label. A marker
    that stands for several changes keeps "N code changes" and lists them in ``detail`` by label (by the trimmed title
    where a pull request has none). Markers with no labelled pull request come back as they were."""
    out: list[Marker] = []
    for m in markers:
        prs = [p.model_copy(update={"label": _short(labels[p.number], PR_LABEL_MAX)}) if labels.get(p.number) else p
               for p in m.prs]
        if not any(p.label for p in prs):
            out.append(m)
            continue
        m = m.model_copy(update={"prs": prs})
        if m.kind == "code":
            items = _code_order(_group(prs))
            names = {it.label for it in items}
            if len(items) == 1 or (len(names) == 1 and None not in names):
                name = items[0].label or next(iter(names))
                if name:
                    m = m.model_copy(update={"label": name})
            else:
                m = m.model_copy(update={"detail": _code_detail(items)})
        out.append(m)
    return out


# ---------------------------------------------------------------------------------------------------------------
# Merge and build


def merge_events(events: list[Event]) -> list[Marker]:
    """One marker per (round, kind): the most important event names it, the others join its detail."""
    groups: dict[tuple[int, str], list[Event]] = {}
    for e in events:
        groups.setdefault((e.round, e.kind), []).append(e)
    out: list[Marker] = []
    for (n, kind), evs in groups.items():
        evs.sort(key=lambda e: (e.priority, e.inferred))
        by_rule: dict[str, list[Event]] = {}
        for e in evs:
            by_rule.setdefault(e.rule, []).append(e)
        details, evidence, prs = [], [], []
        for rule_evs in by_rule.values():
            details.extend(dict.fromkeys(e.detail for e in rule_evs))
            evidence.extend(dict.fromkeys(e.evidence for e in rule_evs))
            for e in rule_evs:
                prs.extend(e.prs)
        out.append(Marker(round=n, kind=kind, label=evs[0].label, detail=" ".join(details),
                          evidence=" | ".join(evidence), prs=prs))
    out.sort(key=lambda m: (m.round, KIND_ORDER[m.kind]))
    return out


def build_events(rounds: list[int] | None = None) -> list[Event]:
    rs = sorted(store.rounds() if rounds is None else rounds)
    if not rs:
        return []
    log = changelog()
    return _rule_events(rs, log) + _cleanup_events(rs) + _incident_events(rs) + _code_events(rs)


def build_markers(rounds: list[int] | None = None) -> list[Marker]:
    """Markers for ``rounds`` (default: every round of the window), from the data alone."""
    return merge_events(build_events(rounds))


def write_markers(path: Path = MARKERS_PATH) -> list[Marker]:
    markers = build_markers()
    data = orjson.dumps([m.model_dump(mode="json") for m in markers], option=orjson.OPT_INDENT_2)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(".tmp-" + path.name)
    tmp.write_bytes(data)
    tmp.replace(path)
    return markers


def load_markers(path: Path = MARKERS_PATH) -> list[Marker]:
    return _MARKERS_ADAPTER.validate_json(path.read_bytes()) if path.exists() else []


def main(argv: list[str] | None = None) -> int:
    markers = write_markers()
    for m in markers:
        prs = f"  [{len(m.prs)} PRs]" if m.prs else ""
        print(f"r{m.round:<4} {m.kind:<8} {m.label}{prs}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
