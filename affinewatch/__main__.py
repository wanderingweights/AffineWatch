"""CLI: python3 -m affinewatch refresh | derive | build | serve | all | poll | habits | judge | config."""

from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import fcntl
import functools
import http.server
import sys
import time
import urllib.parse
from collections.abc import Callable, Iterator

from . import build, config, fetch, generator, metrics_round, settings, store, timeline

try:  # other workers may still be finishing these two; the CLI must work without them
    from . import metrics_batch
except ImportError as exc:
    metrics_batch = None
    METRICS_BATCH_ERROR = str(exc)
try:
    from . import rollouts
except ImportError as exc:
    rollouts = None
    ROLLOUTS_ERROR = str(exc)
try:
    from . import entry_view
except ImportError as exc:
    entry_view = None
    ENTRY_VIEW_ERROR = str(exc)
try:
    from . import fulltext
except ImportError as exc:
    fulltext = None
    FULLTEXT_ERROR = str(exc)
try:
    from . import questions
except ImportError as exc:
    questions = None
    QUESTIONS_ERROR = str(exc)
try:
    from . import roundview
except ImportError as exc:
    roundview = None
    ROUNDVIEW_ERROR = str(exc)
try:
    from . import guess
except ImportError as exc:
    guess = None
    GUESS_ERROR = str(exc)
try:
    from . import poll
except ImportError as exc:
    poll = None
    POLL_ERROR = str(exc)
try:
    from . import habits
except ImportError as exc:
    habits = None
    HABITS_ERROR = str(exc)
from .judge import client as judge_client
from .judge import run as judge_run

NEW_ROUNDS = 2  # --new: unread closed rounds of the kept window read per run (a backlog waits for the next run)
NEW_HELP = (f"read the transcripts of up to N unread closed rounds among the latest ones, the window whose "
            f"answers are kept (default {NEW_ROUNDS}; 0: off)")
LOCK_WAIT_S = 1800  # `all --archives N` (the nightly) waits this long for a run in progress instead of losing its slot
LOCK_RETRY_S = 5.0  # while it waits, the lock is tried without blocking this often (a tenth of a shorter wait)


def _seed_wanted() -> bool:
    """Import seed/ only to bootstrap the repo's own cache: never for a relocated home, never once fetched."""
    return (config.HOME == config.ROOT and config.SEED.exists()
            and not fetch.cache_path(config.PULL_INDEX).exists())


def cmd_refresh(args: argparse.Namespace) -> int:
    if _seed_wanted():
        rep = fetch.import_seed()
        if rep.copied:
            print(f"seed: copied {rep.copied} files into cache/")
        for why in rep.skipped:
            print(f"seed: skipped {why}")
    github = not (getattr(args, "no_github", False) or config.NO_GITHUB)
    try:
        out = fetch.refresh(config.window_start(), github=github)
    except fetch.RefreshError as exc:
        print(f"refresh: FAILED: {exc}", file=sys.stderr)
        return 1
    # A GitHub error (usually the 60-an-hour anonymous limit while the first run lists every PR) keeps the cached
    # PR list and is retried next run, so it does not fail the step.
    return 1 if any(not e.startswith("github:") for e in out.errors) else 0


def _step(name: str, failures: list[str], fn: Callable[[], str | None]) -> None:
    """Run one derive step; a failure is recorded and printed, and the next step still runs."""
    try:
        msg = fn()
        if msg:
            print(f"derive: {msg}")
    except Exception as exc:  # noqa: BLE001 - a scheduled job must get past one broken step
        failures.append(name)
        print(f"derive: step '{name}' failed: {type(exc).__name__}: {exc}", file=sys.stderr)


@contextlib.contextmanager
def _run_lock(args: argparse.Namespace) -> Iterator[bool]:
    """True while this process holds the run lock: `all` holds it for its whole run; a `derive` run alone takes it
    here without waiting, and gets False while another run holds it. Transcripts are read only under it, since two
    runs reading the same round at once would write the same temporary files."""
    if getattr(args, "run_locked", False):
        yield True
        return
    config.STATE.mkdir(parents=True, exist_ok=True)
    with open(config.RUN_LOCK, "a+") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            locked = True
        except BlockingIOError:
            locked = False
        yield locked


def cmd_derive(args: argparse.Namespace) -> int:
    """Round tables, markers, crowned-batch tables, generator tables and transcript readings: newly closed rounds
    (--new N, default 2) and the latest N rounds (--archives N). Under `all --no-refresh` no transcript is read at all:
    flagged and best entries with no shard yet are left to the next full run."""
    force = bool(getattr(args, "force", False))
    offline = bool(getattr(args, "no_refresh", False))  # `all --no-refresh`: nothing is fetched
    archives = 0 if offline else int(getattr(args, "archives", 0) or 0)
    new = 0 if offline else int(getattr(args, "new", NEW_ROUNDS) or 0)
    failures: list[str] = []

    def rounds_step() -> str:
        rep = metrics_round.derive_all(force=force)
        return (f"{rep.rounds} rounds ({len(rep.written_rounds)} written)"
                + (f"; like-for-like set {rep.core.size:,} questions" if rep.core else ""))

    def batch_step() -> str:
        if metrics_batch is None:
            return f"skipping crowned training files, metrics_batch is not importable ({METRICS_BATCH_ERROR})"
        return f"{len(metrics_batch.derive_all(force=force))} crowned training files"

    def generator_step() -> str:
        summ, bat = generator.derive(force=force)
        return f"generator {len(summ.epochs)} epochs, {len(bat.crowns)} crowns"

    def rollouts_step() -> str | None:
        if archives <= 0 and new <= 0:
            return None
        if rollouts is None:
            return f"skipping transcripts, rollouts is not importable ({ROLLOUTS_ERROR})"
        with _run_lock(args) as locked:
            if not locked:
                return "skipping transcripts, another run is in progress"
            # Newly closed rounds first, so the latest-N pass skips them and each round is read once; with --force
            # that pass reads its rounds again, so it runs alone.
            fresh = rollouts.process_new(new) if new > 0 and not (force and archives > 0) else rollouts.NewRounds()
            done: list[int] = []
            if archives > 0:
                done = rollouts.process_latest(archives, force=force)  # also writes the answers' full texts
                rollouts.rebuild_consensus()
                if fulltext is not None:  # full texts of already-read rounds that are still missing (normally none)
                    fulltext.backfill_answers([n for n in done if not fulltext.has_marker(n, "head")])
        names = f" ({', '.join(f'r{n}' for n in fresh.read)})" if fresh.read else ""
        msg = (f"read {len(fresh.read)} rounds{names}, {len(fresh.not_published)} not published yet"
               + (f", {len(fresh.later)} left for the next run" if fresh.later else "")
               + (f"; transcripts for the latest {len(done)} rounds" if archives > 0 else ""))
        if fresh.failed:  # the step counts as failed; those rounds stay unread and are tried again next run
            raise RuntimeError(msg + "; failed: " + "; ".join(f"r{n} ({why})" for n, why in fresh.failed.items()))
        return msg

    _step("rounds", failures, rounds_step)
    _step("markers", failures, lambda: f"{len(timeline.write_markers())} markers")
    _step("training files", failures, batch_step)
    _step("generator", failures, generator_step)
    def entry_step() -> str:
        if entry_view is None:
            return f"skipping flagged-entry transcripts, entry_view is not importable ({ENTRY_VIEW_ERROR})"
        if offline:  # flagged entries with no shard yet are read by the next full run
            flagged = entry_view.flagged_entries(entry_view.drift_watch())
        else:
            flagged = entry_view.derive_flagged()  # streams only flagged entries that have no shard yet
            if fulltext is not None:  # full texts of flagged entries read before they existed (normally none)
                fulltext.backfill_entries()
        return (f"{len(flagged)} flagged entries, {sum(f.shard is not None for f in flagged)} with transcripts"
                + ("; none read (--no-refresh)" if offline else ""))

    _step("transcripts", failures, rollouts_step)
    _step("flagged entries", failures, entry_step)

    def best_step() -> str:
        if entry_view is None:
            return f"skipping the best entries' answers, entry_view is not importable ({ENTRY_VIEW_ERROR})"
        if offline:  # best entries with no shard yet are read by the next full run
            best = entry_view.best_entries()
        else:
            best = entry_view.derive_best()  # rounds with no crown among the latest 15: streams each best entry once
        removed = entry_view.prune_best()  # and drops those whose round is older than the latest 15
        read = sum(entry_view.shard_path(e.round, e.uid).exists() for e in best)
        return (f"{len(best)} best entries of rounds with no crown, {read} with answers, {len(removed)} pruned"
                + ("; none read (--no-refresh)" if offline else ""))

    _step("best entries", failures, best_step)

    def guess_step() -> str:
        if guess is None:
            return f"skipping guess marks, guess is not importable ({GUESS_ERROR})"
        return guess.derive(force=force)  # once every full text is written, and before retention prunes old ones

    _step("guess marks", failures, guess_step)

    def fulltext_step() -> str:
        if fulltext is None:
            return f"skipping full texts, fulltext is not importable ({FULLTEXT_ERROR})"
        return fulltext.derive(force=force)  # training rows of new crowned rounds, retention, index; no network

    _step("full texts", failures, fulltext_step)

    def roundview_step() -> str:
        if roundview is None:
            return f"skipping round indexes, roundview is not importable ({ROUNDVIEW_ERROR})"
        # after the entry shards (their answers) and the full texts (what can be opened); unchanged rounds are skipped
        return f"{len(roundview.derive(force=force))} round indexes written"

    _step("round indexes", failures, roundview_step)

    def questions_step() -> str:
        if questions is None:
            return f"skipping question cards, questions is not importable ({QUESTIONS_ERROR})"
        return questions.summary(questions.derive(force=force))  # after full texts, so answer paths are right

    _step("question cards", failures, questions_step)

    def habits_step() -> str:
        if habits is None:
            return f"skipping habits, habits is not importable ({HABITS_ERROR})"
        return habits.derive(force=force)  # the kept texts of rounds with no habit numbers yet (no network), summaries

    _step("habits", failures, habits_step)
    if failures:
        print(f"derive: FAILED steps: {', '.join(failures)}", file=sys.stderr)
    return 1 if failures else 0


def run_in_progress() -> bool:
    """Whether an `all` run holds config.RUN_LOCK. Looks without waiting, through a shared lock dropped at once, so two
    builds looking at the same moment do not see each other (`all` takes the lock exclusively)."""
    config.STATE.mkdir(parents=True, exist_ok=True)
    with open(config.RUN_LOCK, "a+") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
    return False


def cmd_build(args: argparse.Namespace) -> int:
    """`build` on its own (and after `judge --build`): like a second `all`, nothing to do while an `all` run holds the
    run lock, since that run builds when it ends. Builds take turns on state/build.lock (build.build)."""
    if run_in_progress():
        print("build: another run is in progress; nothing to do")
        return 0
    return _build_step(args)


def _build_step(args: argparse.Namespace) -> int:
    """The build step of `all`, which holds the run lock already."""
    build.print_report(build.build())
    return 0


VENDOR_CACHE = "public, max-age=604800"  # deploy/Caddyfile: the vendored libraries for a week, everything else no-cache


class ServeHandler(http.server.SimpleHTTPRequestHandler):
    """The cache rule of the server (deploy/Caddyfile) on every response: vendor/ may be kept for a week, anything else is
    revalidated each time (cheap 304s), so a browser never keeps index.html or the data by its own guess."""

    def end_headers(self) -> None:
        path = urllib.parse.urlsplit(self.path).path
        self.send_header("Cache-Control", VENDOR_CACHE if path.startswith("/vendor/") else "no-cache")
        super().end_headers()


def cmd_serve(args: argparse.Namespace) -> int:
    root = config.DIST
    port = args.port if getattr(args, "port", None) is not None else config.PORT
    root.mkdir(parents=True, exist_ok=True)
    handler = functools.partial(ServeHandler, directory=str(root))
    with http.server.ThreadingHTTPServer(("127.0.0.1", port), handler) as httpd:
        print(f"serving {root} at http://127.0.0.1:{port}/")
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            pass
    return 0


def cmd_judge(args: argparse.Namespace) -> int:
    """LLM verdicts into derived/judge.json (the next build puts them in core.json and the question cards). Models,
    endpoint, key and budget come from the [llm] section of the config file; flags override some of them."""
    try:
        llm = settings.load().llm
    except settings.SettingsError as exc:
        print(f"judge: bad config file: {exc}", file=sys.stderr)
        return 1
    if not args.offline:
        if not llm.enabled:
            print(f"judge: LLM judges are off (set [llm] enabled = true in {settings.config_path()})", file=sys.stderr)
            return 1
        if llm.problems():
            print(f"judge: {'; '.join(llm.problems())} ({settings.config_path()})", file=sys.stderr)
            return 1
    kw: dict = {k: v for k, v in (
        ("offline", args.offline), ("limit_suspects", args.limit_suspects), ("limit_audit", args.limit_audit),
        ("limit_form", args.limit_form), ("limit_files", args.limit_files), ("limit_topics", args.limit_topics),
        ("limit_failures", args.limit_failures), ("concurrency", args.concurrency), ("cap_usd", args.cap),
        ("audit_per_day", args.audit_per_day), ("screen_flagged", args.screen_flagged),
        ("screen_unflagged", args.screen_unflagged)) if v is not None}
    if args.effort is not None:
        kw["reasoning_effort"] = None if args.effort == "none" else args.effort
    if args.qids:
        kw["qids"] = args.qids.split(",")
    if args.tasks:
        kw["tasks"] = args.tasks.split(",")
    if args.no_screen_checks:
        kw.update(screen_flagged=0, screen_unflagged=0)
    opts = judge_run.options_from(llm, allow_shrink=args.allow_shrink, extra_audit=args.extra_audit, **kw)
    try:
        rep = judge_run.locked_run(opts)
    except (judge_client.NoKey, judge_run.SummaryShrank) as exc:
        print(f"judge: {exc}", file=sys.stderr)
        return 1
    if rep is None:
        return 0
    if args.build:
        return cmd_build(args)
    return 0


def cmd_config(args: argparse.Namespace) -> int:
    """Check the config file. --shell prints the values setup.sh needs (no secrets); --llm-toml prints the [llm]
    section, key included, for the judging container's secrets file; --site-password prints the site password for
    ``caddy hash-password``. The last two are for pipes into a file or a program, never a terminal."""
    try:
        s = settings.load()
    except settings.SettingsError as exc:
        print(f"config: {exc}", file=sys.stderr)
        return 1
    if args.shell:
        sys.stdout.write(settings.shell_exports(s))
    elif args.llm_toml:
        if sys.stdout.isatty():
            print("config: refusing to print the API key to a terminal", file=sys.stderr)
            return 1
        sys.stdout.write(settings.llm_toml(s))
    elif args.site_password:
        if sys.stdout.isatty():
            print("config: refusing to print the password to a terminal", file=sys.stderr)
            return 1
        sys.stdout.write(s.site.password.get_secret_value())
    else:
        p = settings.config_path()
        print(f"config: {p} {'is valid' if p.exists() else 'does not exist (defaults)'}")
        problem = s.site.password_problem()
        if problem:
            print(f"config: {problem}")
        print(f"config: LLM judges {'on' if s.llm.enabled else 'off'}"
              + (f" ({'; '.join(s.llm.problems())})" if s.llm.enabled and s.llm.problems() else ""))
    return 0


def _run_steps(args: argparse.Namespace) -> list[str]:
    failed: list[str] = []
    for name, step in (("refresh", cmd_refresh), ("derive", cmd_derive), ("build", _build_step)):
        if name == "refresh" and getattr(args, "no_refresh", False):  # a local run: nothing is fetched
            print("all: refresh skipped (--no-refresh); no transcript is read")
            continue
        t0 = time.monotonic()
        try:
            code = step(args)
        except BaseException as exc:  # noqa: BLE001 - a scheduled run must reach build; SystemExit included
            if isinstance(exc, KeyboardInterrupt):
                raise
            print(f"{name}: failed: {type(exc).__name__}: {exc}", file=sys.stderr)
            code = 1
        print(f"all: {name} took {time.monotonic() - t0:.1f} s" + (" (FAILED)" if code else ""))
        if code:
            failed.append(name)
    return failed


def _span(seconds: float) -> str:
    return f"{seconds / 60:.0f} min" if seconds >= 120 else f"{seconds:.0f} s"


def _take_lock(lock, wait_s: float) -> float | None:
    """Take the run lock on the open file ``lock`` without ever blocking in ``flock``: at once, or within ``wait_s``
    by trying every LOCK_RETRY_S seconds (a tenth of a shorter wait). The seconds waited, or None when another run
    still holds it."""
    t0 = time.monotonic()
    waiting = False
    while True:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            left = wait_s - (time.monotonic() - t0)
            if left <= 0:
                return None
            if not waiting:
                print(f"all: another run is in progress; waiting up to {_span(wait_s)} for the run lock", flush=True)
                waiting = True
            time.sleep(min(LOCK_RETRY_S, wait_s / 10, left))
            continue
        waited = time.monotonic() - t0
        if waiting:
            print(f"all: waited {waited:.0f} s for the run lock", flush=True)
        return waited


def cmd_all(args: argparse.Namespace) -> int:
    """refresh, derive, build under the run lock. While another run holds it, `all` does nothing, except with
    --archives N (the nightly), which waits up to --wait-lock seconds (default LOCK_WAIT_S) for it to end instead of
    losing its slot. Every step runs even if an earlier one failed, so stale or partial data is still built (the page
    then shows that the last refresh failed). One summary line goes to state/run.log."""
    config.STATE.mkdir(parents=True, exist_ok=True)
    wait = getattr(args, "wait_lock", None)
    if wait is None:
        wait = LOCK_WAIT_S if int(getattr(args, "archives", 0) or 0) > 0 else 0
    with open(config.RUN_LOCK, "a+") as lock:
        waited = _take_lock(lock, max(float(wait), 0.0))
        if waited is None:
            print("all: another run is in progress; nothing to do" if wait <= 0
                  else f"all: another run still holds the lock after {_span(wait)}; nothing done", flush=True)
            return 0
        args.waited_s = waited
        return _run_all(args)


def _run_all(args: argparse.Namespace) -> int:
    """refresh, derive, build, with the run lock held by the caller (`all`, or a poll that found something new).
    One summary line goes to state/run.log."""
    args.run_locked = True  # the derive step reads transcripts under this lock (_run_lock)
    if getattr(args, "no_refresh", False):  # nothing is fetched: no transcript is read (cmd_derive), as the log says
        args.new, args.archives = 0, 0
    started = time.time()
    failed = _run_steps(args)
    code = 1 if failed else 0
    state = store.refresh_state()
    stamp = dt.datetime.fromtimestamp(started, dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    line = (f"{stamp} duration_s={time.time() - started:.1f} waited_s={getattr(args, 'waited_s', 0):.0f} exit={code} "
            f"latest=r{state.latest_round if state else None} "
            f"failed={','.join(failed) if failed else '-'} archives={getattr(args, 'archives', 0)} "
            f"new={getattr(args, 'new', NEW_ROUNDS)} via={getattr(args, 'command', None) or 'all'}\n")
    with open(config.RUN_LOG, "a", encoding="utf-8") as log:
        log.write(line)
    if failed:
        print(f"all: FAILED steps: {', '.join(failed)}", file=sys.stderr)
    return code


def cmd_habits(args: argparse.Namespace) -> int:
    """Habit numbers. With --backfill N (on the server): every round from N whose archives are listed, streamed again for
    its habit numbers only (resumable; facts, shards and full texts are not touched; it runs beside the scheduled runs
    and takes no lock). Without it: the derive step's part, every round's kept full texts at once (no network; the
    derive step takes a few rounds per run) and the round summaries."""
    if habits is None:
        print(f"habits: affinewatch.habits is not importable ({HABITS_ERROR})", file=sys.stderr)
        return 1
    if args.backfill is not None:
        reps = habits.backfill(args.backfill, force=args.force)
        return 1 if any(r.failed for r in reps) else 0
    print(habits.derive(force=args.force, limit=None))  # every round's kept texts at once
    return 0


def cmd_poll(args: argparse.Namespace) -> int:
    """Every 2 minutes: two conditional GETs (the pull index, mining.json), compared by content with what the last
    poll saw (affinewatch.poll); when something happened, the full run (refresh, derive, build) at once, under the
    run lock. A poll that finds the lock held, or nothing new, makes no other request and exits 0."""
    t0 = time.monotonic()
    if poll is None:
        print(f"poll: skipped, affinewatch.poll is not importable ({POLL_ERROR})", file=sys.stderr)
        return 1
    config.STATE.mkdir(parents=True, exist_ok=True)
    with open(config.RUN_LOCK, "a+") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            poll.write_log("another run is in progress", "-", 0, time.monotonic() - t0)
            print("poll: another run is in progress; nothing to do")
            return 0
        prev = poll.load_state()
        try:
            found = poll.check(prev, int(getattr(args, "new", NEW_ROUNDS) or 0))
        except fetch.FetchError as exc:
            poll.write_log(f"the check failed: {exc}", "-", 1, time.monotonic() - t0)
            print(f"poll: the check failed: {exc}", file=sys.stderr)
            return 1
        if not found.changes:
            poll.write_log("nothing", "-", 0, time.monotonic() - t0)
            print(f"poll: nothing new ({found.requests} requests, {time.monotonic() - t0:.1f} s)")
            return 0
        what = "; ".join(found.changes)
        local = bool(found.code) and not found.data  # new code only: derive and build it, nothing is fetched
        if local:
            args.no_refresh, found.max_rounds = True, 0  # as `all --no-refresh`: no round is tried
        ran = "derive,build" if local else "refresh,derive,build"
        print(f"poll: {what}: {ran.replace(',', ', ')}", flush=True)
        code = _run_all(args)
        poll.save_state(poll.after_run(prev, found))
        poll.write_log(what, ran, code, time.monotonic() - t0)
    return code


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="affinewatch", description="Affine Watch: a dashboard for the Affine subnet "
                                                                      "(Bittensor SN120)")
    parser.add_argument("--from", dest="window_from", type=int, default=None,
                        help=f"first round of the window (default {config.window_start()}, env AFFINEWATCH_FROM)")
    sub = parser.add_subparsers(dest="command", required=True)

    def add(name: str, fn, help_text: str) -> argparse.ArgumentParser:
        p = sub.add_parser(name, help=help_text)
        p.add_argument("--from", dest="sub_from", type=int, default=None, help="first round of the window")
        p.set_defaults(fn=fn)
        return p

    p_refresh = add("refresh", cmd_refresh, "fetch what is missing or changed from affine.io")
    p_refresh.add_argument("--no-github", action="store_true", help="skip merged pull requests (env AFFINEWATCH_NO_GITHUB=1)")
    p_derive = add("derive", cmd_derive, "compute derived tables")
    p_derive.add_argument("--force", action="store_true", help="recompute per-round files that exist")
    p_derive.add_argument("--archives", type=int, default=0, metavar="N",
                          help="also read the transcripts of the latest N rounds (default 0: skip)")
    p_derive.add_argument("--new", type=int, default=NEW_ROUNDS, metavar="N", help=NEW_HELP)
    add("build", cmd_build, "assemble dist/")
    p_serve = add("serve", cmd_serve, "serve dist/")
    p_serve.add_argument("--port", type=int, default=None, help=f"default {config.PORT}")
    p_all = add("all", cmd_all, "refresh, derive, build")
    p_all.add_argument("--force", action="store_true")
    p_all.add_argument("--no-github", action="store_true", help="skip merged pull requests (env AFFINEWATCH_NO_GITHUB=1)")
    p_all.add_argument("--archives", type=int, default=0, metavar="N",
                       help="also read the transcripts of the latest N rounds (default 0: skip)")
    p_all.add_argument("--new", type=int, default=NEW_ROUNDS, metavar="N", help=NEW_HELP)
    p_all.add_argument("--no-refresh", action="store_true",
                       help="fetch nothing: no refresh step and no transcript read (new rounds, archives, flagged and "
                            "best entries wait for the next full run); derive and build what is cached. "
                            "setup.sh runs it after every update")
    p_all.add_argument("--wait-lock", type=int, default=None, metavar="SECONDS",
                       help=f"wait up to SECONDS for a run in progress to end (default {LOCK_WAIT_S} with --archives, "
                            f"else 0: nothing to do)")
    p_poll = add("poll", cmd_poll, "check affine.io for a closed round or changed files (two conditional GETs); "
                                   "the full run at once when something happened")
    p_poll.add_argument("--no-github", action="store_true",
                        help="skip merged pull requests (env AFFINEWATCH_NO_GITHUB=1)")
    p_poll.add_argument("--new", type=int, default=NEW_ROUNDS, metavar="N", help=NEW_HELP)

    p_habits = add("habits", cmd_habits, "habit numbers of every answer: the kept full texts (no network) and the "
                                         "round summaries; --backfill N streams the archives again")
    p_habits.add_argument("--backfill", type=int, default=None, metavar="N",
                          help="stream again the archives of every round from N for their habit numbers only "
                               "(resumable: a round already measured is skipped); prints each round's cost")
    p_habits.add_argument("--force", action="store_true", help="measure again what is already measured")

    p_judge = add("judge", cmd_judge, "LLM verdicts: suspect keys, form-differs passes, rolling audit, topics, "
                                      "failure causes, PR labels (models and budget from the [llm] config section)")
    p_judge.add_argument("--cap", type=float, default=None, help="daily spending cap in USD (default llm.daily_budget_usd)")
    p_judge.add_argument("--offline", action="store_true", help="no calls: rebuild derived/judge.json from the cache")
    p_judge.add_argument("--build", action="store_true", help="run build afterwards")
    p_judge.add_argument("--tasks", default=None,
                         help=f"comma list of {','.join(judge_run.ALL_TASKS)} (default all, in that order)")
    p_judge.add_argument("--concurrency", type=int, default=None, help="parallel calls (default llm.concurrency)")
    p_judge.add_argument("--effort", default=None, choices=["low", "medium", "high", "none"],
                         help="reasoning effort asked of the judges (default llm.reasoning_effort)")
    p_judge.add_argument("--qids", default=None, help="comma list: judge only these suspect keys")
    p_judge.add_argument("--extra-audit", type=int, default=0, metavar="N",
                         help="one-off: draw N audit questions today beyond the daily size (reruns do not add more)")
    p_judge.add_argument("--screen-flagged", type=int, default=None, metavar="N",
                         help="size of the flagged sample sent to the two-judge check")
    p_judge.add_argument("--screen-unflagged", type=int, default=None, metavar="N",
                         help="size of the unflagged sample sent to the two-judge check")
    p_judge.add_argument("--allow-shrink", action="store_true",
                         help="publish even if the summary holds fewer agreed rulings than the published one")
    p_judge.add_argument("--no-screen-checks", action="store_true",
                         help="run the classifier's pool screen but not the paid two-judge checks of its samples")
    p_judge.add_argument("--audit-per-day", type=int, default=None, help="questions drawn per day for the audit")
    for name in ("suspects", "audit", "form", "files", "topics", "failures"):
        p_judge.add_argument(f"--limit-{name}", type=int, default=None, help=f"judge at most N {name} (test runs)")

    p_config = add("config", cmd_config, "check the config file (config.toml, or env AFFINEWATCH_CONFIG)")
    g = p_config.add_mutually_exclusive_group()
    g.add_argument("--shell", action="store_true", help="print the values setup.sh needs as shell assignments")
    g.add_argument("--llm-toml", action="store_true", help="print the [llm] section, key included (for setup.sh)")
    g.add_argument("--site-password", action="store_true", help="print the site password (for setup.sh, into a pipe)")

    args = parser.parse_args(argv)
    start = args.sub_from if args.sub_from is not None else args.window_from
    if start is not None:
        config.set_window_start(start)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
