"""End-to-end proof that a new round flows through `python3 -m affinewatch all` with no manual step.

1. Build a fake remote under a temp dir from hard links of the real cache/, with a pull_index that omits every
   object of the latest closed round N, and serve it with `python3 -m http.server` on a free port.
2. Run `all --archives 0 --no-github` against it with a fresh AFFINEWATCH_HOME: the site must show round N-1.
3. Publish round N on the fake remote (full pull_index, N's objects linked back) and run the same command again:
   round N must appear, everything that depends on it must update by itself, and the second refresh must fetch
   only N's objects.

The real cache/, derived/, dist/ and state/ are only read (checked before and after). Files the CLI opens under
seed/ are recorded with an audit hook and must be none. Prints one JSON summary line last; exit 1 on a failure.

    python3 tools/simulate_new_round.py [--keep] [--workdir DIR]
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import orjson
from pydantic import BaseModel, Field

REPO = Path(__file__).resolve().parent.parent
REAL_CACHE = REPO / "cache"
PUBLIC_PREFIXES = ("public/", "generator/")
GITHUB_DIR = "github"

# Runs the CLI with an audit hook that records every path it opens, lists, renames or removes under seed/ (must
# not be read) or under the real cache/, derived/, dist/ or state/ (must not be touched at all).
RUNNER = r"""
import os, runpy, sys
repo = os.environ["AFFINEWATCH_SIM_REPO"]
watched = [os.path.join(repo, d) for d in ("seed", "cache", "derived", "dist", "state")]
log = os.environ["AFFINEWATCH_SIM_SEEDLOG"]
EVENTS = ("open", "os.listdir", "os.scandir", "os.rename", "os.remove", "os.mkdir", "os.rmdir", "os.chmod",
          "os.utime", "os.link", "os.symlink", "shutil.copyfile", "shutil.rmtree")
def hook(event, args):
    if event not in EVENTS or not args:
        return
    for a in args[:2]:
        if isinstance(a, (str, bytes, os.PathLike)):
            p = os.path.abspath(os.fsdecode(a))
            if any(p == w or p.startswith(w + os.sep) for w in watched):
                with open(log, "a") as fh:  # the log itself is in the temp dir
                    fh.write(f"{event} {p}\n")
sys.addaudithook(hook)
sys.argv = ["affinewatch", *sys.argv[1:]]
runpy.run_module("affinewatch", run_name="__main__", alter_sys=True)
"""

STAGE_ARGS = ["all", "--archives", "0", "--no-github"]


class Check(BaseModel):
    name: str
    ok: bool
    detail: str = ""


class Stage(BaseModel):
    exit_code: int
    wall_s: float
    latest_round: int | None
    last_refresh_at: int | None
    refresh_ok: bool | None
    new_rounds: list[int] = Field(default_factory=list)
    fetched_objects: int = 0
    fetched_bytes: int = 0
    requests: int = 0
    not_modified: int = 0
    served_200: list[str] = Field(default_factory=list)
    seed_opens: list[str] = Field(default_factory=list)  # paths under seed/
    real_touches: list[str] = Field(default_factory=list)  # paths under the real cache/, derived/, dist/, state/


class SimResult(BaseModel):
    round: int
    omitted: list[str]
    stage1: Stage | None = None
    stage2: Stage | None = None
    checks: list[Check] = Field(default_factory=list)
    workdir: str = ""

    @property
    def ok(self) -> bool:
        return bool(self.checks) and all(c.ok for c in self.checks)


def _json(path: Path):
    return orjson.loads(path.read_bytes())


def _link_or_copy(src: Path, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        dest.unlink()
    try:
        os.link(src, dest)
    except OSError:
        shutil.copy2(src, dest)


def _replace_file(dest: Path, data: bytes) -> None:
    """Write a new file at ``dest`` without touching the inode a hard link there shares with the real cache."""
    if dest.exists():
        dest.unlink()
    dest.write_bytes(data)


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _round_num(rid: str) -> int:
    return int(rid.lstrip("r"))


def omitted_objects(n: int, index_files: list[str]) -> list[str]:
    """Every public object of round n, plus IRT snapshots and active lists named by no other cached round."""
    rid = f"r{n:06d}"
    own = [p for p in index_files if p.startswith((f"public/rounds/{rid}/", f"public/rollouts/gate/{rid}/"))
           or p in (f"public/pool/rotation/{rid}.json", f"public/pool/ranking/{rid}.json")]
    rnd = _json(REAL_CACHE / f"public/rounds/{rid}/round.json")
    others_irt: set[str] = set()
    others_active: set[str] = set()
    for d in (REAL_CACHE / "public/rounds").glob("r*"):
        f = d / "round.json"
        if d.name == rid or not f.exists():
            continue
        r = _json(f)
        others_irt.update(x for x in (r.get("irt_snapshot_id"), (r.get("draw") or {}).get("snapshot_id")) if x)
        if (r.get("pool") or {}).get("active_sha"):
            others_active.add(r["pool"]["active_sha"])
    for snap in {rnd.get("irt_snapshot_id"), (rnd.get("draw") or {}).get("snapshot_id")} - {None} - others_irt:
        own.append(f"public/irt/{snap}.json")
    sha = (rnd.get("pool") or {}).get("active_sha")
    if sha and sha not in others_active:
        own.append(f"public/pool/active/{sha}.json")
    return sorted(set(own))


def build_remote(remote: Path, omit: set[str]) -> int:
    count = 0
    for dirpath, _dirs, files in os.walk(REAL_CACHE):
        for name in files:
            src = Path(dirpath) / name
            rel = src.relative_to(REAL_CACHE).as_posix()
            if not rel.startswith(PUBLIC_PREFIXES) or name.startswith((".part-", ".tmp-", ".seed-")) or rel in omit:
                continue
            _link_or_copy(src, remote / rel)
            count += 1
    index = _json(REAL_CACHE / "public/pull_index.json")
    index["files"] = [p for p in index["files"] if p not in omit]
    _replace_file(remote / "public/pull_index.json", orjson.dumps(index))
    return count


def publish_round(remote: Path, omit: list[str]) -> None:
    for rel in omit:
        src = REAL_CACHE / rel
        if src.exists():
            _link_or_copy(src, remote / rel)
    # A fresh file (never a link, so the real cache's inode and mtime stay untouched), newer than the one the
    # first stage saw; the caller waits a second first because Last-Modified has one-second resolution.
    _replace_file(remote / "public/pull_index.json", (REAL_CACHE / "public/pull_index.json").read_bytes())


_LOG_LINE = re.compile(r'"GET /(\S*) HTTP/[\d.]+" (\d{3})')


def served_200(log: Path, offset: int) -> tuple[list[str], int]:
    text = log.read_text(errors="replace") if log.exists() else ""
    hits = [m.group(1) for m in _LOG_LINE.finditer(text[offset:]) if m.group(2) == "200"]
    return hits, len(text)


def run_stage(home: Path, port: int, seedlog: Path) -> tuple[int, float, str]:
    env = {**os.environ, "AFFINEWATCH_HOME": str(home), "AFFINEWATCH_BASE_URL": f"http://127.0.0.1:{port}/",
           "AFFINEWATCH_NO_GITHUB": "1", "AFFINEWATCH_SIM_REPO": str(REPO), "AFFINEWATCH_SIM_SEEDLOG": str(seedlog),
           "PYTHONUNBUFFERED": "1"}
    env.pop("AFFINEWATCH_FROM", None)
    t = time.monotonic()
    out = subprocess.run([sys.executable, "-c", RUNNER, *STAGE_ARGS], cwd=str(REPO), env=env,
                         capture_output=True, text=True, timeout=3600)
    return out.returncode, time.monotonic() - t, out.stdout + out.stderr


def read_stage(home: Path, code: int, wall: float, hits: list[str], seedlog: Path) -> Stage:
    core = _json(home / "dist/data/core.json") if (home / "dist/data/core.json").exists() else {}
    meta = core.get("meta") or {}
    st = _json(home / "state/refresh.json") if (home / "state/refresh.json").exists() else {}
    events = [line.split(" ", 1) for line in seedlog.read_text().splitlines()] if seedlog.exists() else []
    seed_dir = str(REPO / "seed")
    seeds = sorted({p for _, p in events if p == seed_dir or p.startswith(seed_dir + os.sep)})
    real = sorted({f"{e} {p}" for e, p in events if not (p == seed_dir or p.startswith(seed_dir + os.sep))})
    return Stage(exit_code=code, wall_s=round(wall, 1), latest_round=meta.get("latest_round"),
                 last_refresh_at=meta.get("last_refresh_at"), refresh_ok=meta.get("last_refresh_ok"),
                 new_rounds=st.get("new_rounds") or [], fetched_objects=st.get("fetched_objects", 0),
                 fetched_bytes=st.get("fetched_bytes", 0), requests=st.get("requests", 0),
                 not_modified=st.get("not_modified", 0), served_200=sorted(set(hits)), seed_opens=seeds,
                 real_touches=real)


def _snapshot(paths: list[Path]) -> dict[str, tuple[int, int] | None]:
    return {str(p): ((p.stat().st_mtime_ns, p.stat().st_size) if p.exists() else None) for p in paths}


def _by_id(items: list[dict], key: str = "id") -> dict:
    return {x[key]: x for x in items}


def simulate(workdir: Path) -> SimResult:
    rounds = sorted(_round_num(d.name) for d in (REAL_CACHE / "public/rounds").glob("r*") if (d / "round.json").exists())
    n = rounds[-1]
    index_files = _json(REAL_CACHE / "public/pull_index.json")["files"]
    omit = omitted_objects(n, index_files)
    res = SimResult(round=n, omitted=omit, workdir=str(workdir))
    checks = res.checks

    def check(name: str, ok: bool, detail: str = "") -> None:
        checks.append(Check(name=name, ok=bool(ok), detail=detail))

    real = [REPO / "state/refresh.json", REPO / "dist/data/core.json", REPO / "cache/public/pull_index.json",
            REPO / f"derived/round/r{n:06d}.json", REPO / "derived/markers.json"]
    before = _snapshot(real)

    remote, home = workdir / "remote", workdir / "home"
    linked = build_remote(remote, set(omit))
    gh_src = REAL_CACHE / GITHUB_DIR
    if gh_src.exists():
        shutil.copytree(gh_src, home / "cache" / GITHUB_DIR, dirs_exist_ok=True)
    port = _free_port()
    log = workdir / "server.log"
    seed1, seed2 = workdir / "seed1.log", workdir / "seed2.log"
    with open(log, "w") as logfh:
        server = subprocess.Popen([sys.executable, "-m", "http.server", str(port), "--bind", "127.0.0.1",
                                   "--directory", str(remote)], stdout=logfh, stderr=subprocess.STDOUT)
    try:
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            try:
                socket.create_connection(("127.0.0.1", port), timeout=0.5).close()
                break
            except OSError:
                time.sleep(0.1)
        print(f"remote: {linked} objects linked, round {n} withheld ({len(omit)} objects); port {port}", flush=True)

        code1, wall1, out1 = run_stage(home, port, seed1)
        hits1, offset = served_200(log, 0)
        s1 = res.stage1 = read_stage(home, code1, wall1, hits1, seed1)
        (workdir / "stage1.out").write_text(out1)
        print(f"stage 1: exit {code1}, {wall1:.0f} s, latest r{s1.latest_round}", flush=True)
        core1 = _json(home / "dist/data/core.json")
        rows1 = _by_id(core1["rounds"], "round")
        trip1 = _by_id(core1["tripwires"])
        batch1 = _by_id(core1["batches"], "round")
        markers_mtime1 = (home / "derived/markers.json").stat().st_mtime_ns

        check("stage 1 exits 0", code1 == 0, f"exit {code1}")
        check("stage 1 latest round is N-1", s1.latest_round == n - 1, f"latest r{s1.latest_round}, N={n}")
        check("stage 1 refresh ok", s1.refresh_ok is True)
        check("stage 1 opened nothing under seed/", not s1.seed_opens, ", ".join(s1.seed_opens[:5]))
        check("stage 1 withheld objects were never served", not set(omit) & set(hits1))

        publish_round(remote, omit)
        time.sleep(1.1)
        code2, wall2, out2 = run_stage(home, port, seed2)
        hits2, _ = served_200(log, offset)
        s2 = res.stage2 = read_stage(home, code2, wall2, hits2, seed2)
        (workdir / "stage2.out").write_text(out2)
        print(f"stage 2: exit {code2}, {wall2:.0f} s, latest r{s2.latest_round}", flush=True)
        core2 = _json(home / "dist/data/core.json")
        rows2 = _by_id(core2["rounds"], "round")
        trip2 = _by_id(core2["tripwires"])
        batch2 = _by_id(core2["batches"], "round")

        rnd = _json(REAL_CACHE / f"public/rounds/r{n:06d}/round.json")
        row = rows2.get(n)
        check("stage 2 exits 0", code2 == 0, f"exit {code2}")
        check("stage 2 latest round is N", s2.latest_round == n, f"latest r{s2.latest_round}")
        check("round N row has the round's real values",
              row is not None and row["outcome"] == rnd["outcome"] and row["n_tasks"] == int(rnd["n_tasks"])
              and row["closed_at"] == int(rnd["closed_at"]) and row.get("headline_pass") is not None,
              f"outcome {row and row['outcome']}, headline_pass {row and row.get('headline_pass')}")
        check("last refresh time advanced", (s2.last_refresh_at or 0) > (s1.last_refresh_at or 0),
              f"{s1.last_refresh_at} -> {s2.last_refresh_at}")
        check("refresh state lists N as new", s2.new_rounds == [n], f"new_rounds {s2.new_rounds}")
        check("stage 2 opened nothing under seed/", not s2.seed_opens, ", ".join(s2.seed_opens[:5]))
        allowed = set(omit) | {"public/pull_index.json"}
        extra = sorted(set(hits2) - allowed)
        check("stage 2 downloaded only round N's objects and the new pull_index", not extra and
              f"public/rounds/r{n:06d}/round.json" in hits2, f"unexpected: {extra}; served: {sorted(set(hits2))}")
        check("refresh counts match the downloads", s2.fetched_objects == len(hits2),
              f"{s2.fetched_objects} fetched, {len(hits2)} served 200, {s2.fetched_bytes} bytes")

        prev = rnd.get("confirmation") or {}
        p = n - 1
        if prev.get("pending_round_id") == f"r{p:06d}" and rows1.get(p, {}).get("crown") is not None:
            st1, st2 = rows1[p].get("crown_status"), rows2[p].get("crown_status")
            want = "paid" if prev.get("paid") else ("unpaid" if prev.get("confirmed") is not None else "no_decision")
            # Stage 1 may already know the outcome: confirmation-stats.json and mining.json on the remote are the
            # current ones (they already report N-1's retest), so only the final status is asserted.
            check("round N-1's crown status matches the retest", st2 == want, f"{st1} -> {st2} (want {want})")
            check("round N-1's crown retest filled in",
                  rows1[p].get("crown_retest") is None and rows2[p].get("crown_retest") is not None,
                  f"{rows1[p].get('crown_retest')} -> {rows2[p].get('crown_retest')}")
            check("round N carries the retest of N-1's crown", (row or {}).get("retest") is not None and
                  row["retest"]["crown_round"] == p)
            if p in batch2:
                check("round N-1's training file gets its retest round",
                      batch1.get(p, {}).get("retest_round") is None and batch2[p].get("retest_round") == n,
                      f"{batch1.get(p, {}).get('retest_round')} -> {batch2[p].get('retest_round')}")
                check("retest-reuse reading moves to round N-1",
                      trip2["retest_reuse"].get("round") == p,
                      f"r{trip1['retest_reuse'].get('round')} -> r{trip2['retest_reuse'].get('round')}")
        bc1, bc2 = trip1["broken_cleanup"].get("round"), trip2["broken_cleanup"].get("round")
        check("cleanup reading moves to round N", bc2 == n, f"r{bc1} -> r{bc2}")
        check("markers recomputed", (home / "derived/markers.json").stat().st_mtime_ns > markers_mtime1
              and all(m["round"] <= n for m in core2["markers"]), f"{len(core2['markers'])} markers")
        if (REAL_CACHE / f"public/rounds/r{n:06d}/batch.json").exists():
            check("a shard exists for round N", (home / f"dist/data/ex/r{n:06d}.json").exists())
        check("tripwire rounds never exceed N", all((t.get("round") or 0) <= n for t in core2["tripwires"]))
    finally:
        server.terminate()
        server.wait(timeout=10)
    after = _snapshot(real)
    touched = sorted(set((res.stage1.real_touches if res.stage1 else []) + (res.stage2.real_touches if res.stage2 else [])))
    changed = [k for k in before if before[k] != after[k]]
    check("the runs never touched the real cache/, derived/, dist/ or state/", not touched,
          "; ".join(touched[:5]) or (f"(changed meanwhile by another process: {', '.join(changed)})" if changed else ""))
    return res


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--keep", action="store_true", help="keep the temp dir (remote, home, logs)")
    ap.add_argument("--workdir", type=Path, default=None,
                    help="parent dir for the temp dir; default ~/.cache/affine-watch-sim (same disk as the repo, so "
                         "the remote can be hard links)")
    args = ap.parse_args(argv)
    parent = args.workdir or Path.home() / ".cache" / "affine-watch-sim"
    parent.mkdir(parents=True, exist_ok=True)
    workdir = Path(tempfile.mkdtemp(prefix="sim-", dir=parent))
    t = time.monotonic()
    try:
        res = simulate(workdir)
    finally:
        if not args.keep:
            shutil.rmtree(workdir, ignore_errors=True)
    for c in res.checks:
        print(f"  [{'ok' if c.ok else 'FAIL'}] {c.name}" + (f"  ({c.detail})" if c.detail else ""))
    print(f"simulation: {'PASSED' if res.ok else 'FAILED'} in {time.monotonic() - t:.0f} s"
          + (f"; kept {workdir}" if args.keep else ""))
    print(res.model_dump_json())
    return 0 if res.ok else 1


if __name__ == "__main__":
    sys.exit(main())
