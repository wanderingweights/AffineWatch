# Architecture

Affine Watch reads the public data of the Affine subnet (Bittensor SN120) from affine.io, derives tables from it,
and builds a static site. An optional job asks LLM judges about questions, answers and training files. Nothing in
the pipeline writes back to affine.io; every input is public.

```
affine.io ──refresh──> cache/ ──derive──> derived/ ──build──> dist/ (+ dist.store/) ──Caddy──> browser
                                   ^
                    judge ─────────┘ (derived/judge*.json, optional)
```

## Commands

`python3 -m affinewatch <command>` (in the container, the image's entry point):

| Command | What it does |
|---|---|
| `refresh` | Fetch what is new or changed from affine.io into `cache/` (conditional GETs, same paths as on the site). Also lists merged pull requests of the subnet's GitHub repository. |
| `derive` | Compute the derived tables into `derived/`. Per-round files are written once and skipped later (`--force` redoes them). `--new N` and `--archives N` read test transcripts (large gzip files, streamed with constant memory). |
| `build` | Assemble the site in `dist.tmp/` and swap it in for `dist/` in one step. |
| `all` | `refresh`, `derive`, `build` under one lock (`state/run.lock`). Every step runs even if an earlier one failed. |
| `poll` | Two conditional GETs; when a round closed or a file changed, the full run at once. |
| `serve` | Serve `dist/` on 127.0.0.1:8799 (for local use; the server uses Caddy). |
| `habits` | Habit numbers of every kept answer text. |
| `judge` | The LLM judges (below). |
| `config` | Check `config.toml`; also used by `setup.sh`. |

## Directories

| Path | Holds |
|---|---|
| `affinewatch/` | the pipeline (Python 3.14, Pydantic models for every table: `models.py` is the data contract) |
| `affinewatch/judge/` | the LLM judges |
| `site/` | the page: static HTML, CSS and ES modules; it reads `data/core.json` and the files under `data/` |
| `data_static/` | tracked inputs that are not public objects: the base question catalog and a one-off hand audit |
| `deploy/` | the Dockerfile, the Caddyfile template and the systemd unit templates `setup.sh` installs |
| `tests/` | pytest: metrics against fixtures, `site/js/readings.js` under node, DOM checks in a headless browser |
| `tools/` | helpers the tests use (a simulated new round, headless-browser checks) |

Data directories (gitignored; under `AFFINEWATCH_HOME`, which is `/opt/affine-watch/data` on a server):

| Path | Holds |
|---|---|
| `cache/` | raw public objects, same relative paths as on affine.io; `cache/judge/` caches every LLM reply |
| `derived/` | per-module derived tables (each module owns its files) |
| `dist/` | the built site, replaced in one step by each build |
| `dist.store/` | question cards (`q/`) and full texts (`full/`), linked from `dist/data/` |
| `state/` | run log, locks, HTTP validators, the judges' spend ledger |

## Pipeline modules

| Module | Role |
|---|---|
| `config.py` | paths, the analysis window, HTTP identity, thresholds |
| `settings.py` | the config file (`config.toml`), loaded into Pydantic models |
| `fetch.py`, `store.py` | cached and streaming GETs; typed loaders over `cache/` |
| `catalog.py` | every question that can be named: id, text, key, source, submitter |
| `estimator.py`, `headtohead.py` | the round's paired estimator, restricted to any subset; head-to-head classes |
| `metrics_round.py` | per-round facts, entries, the like-for-like question set, luck, pool and difficulty |
| `metrics_batch.py` | crowned training files: recipe, recitation, difficulty mix |
| `rollouts.py`, `entry_view.py` | streaming the test transcripts; answers of flagged and best entries |
| `roundview.py` | the round page index: every test question with each side's result |
| `generator.py` | the question generator: attribution, funnel, payouts |
| `timeline.py`, `events.py` | markers (rule changes, incidents, code changes) and what changed between builds |
| `tripwires.py` | the readings and their states (normal, watch, alarm) |
| `questions.py`, `fulltext.py` | question cards and full texts |
| `guess.py`, `habits.py`, `habit_facts.py`, `keyreach.py`, `firstpass.py` | answer habits, guessing, first-time passes |
| `poll.py` | the cheap check behind the poll timer |
| `build.py` | `core.json`, the shards and the page code; versioned asset URLs so an open page reloads on new code |

How each number is computed is in [METRICS.md](METRICS.md).

## Builds

The build writes the whole site into `dist.tmp/`, hard-linking every file the served site already has byte for
byte, then swaps `dist.tmp/` and `dist/` with one `renameat2(RENAME_EXCHANGE)`. A reader gets the old site or the
new one, never a mix, and a failed build leaves `dist/` as it was. Question cards and full texts live in
`dist.store/` and are reached through relative links. Each stylesheet and script URL carries a content hash; an
open page whose code changed reloads itself once.

## Schedule (set up by `setup.sh`)

| Timer | Default | Runs |
|---|---|---|
| `affine-watch-poll.timer` | every 2 min | `poll`: two conditional GETs; the full run when something changed |
| `affine-watch-refresh.timer` | every 30 min | `all --archives 0`: the safety net |
| `affine-watch-nightly.timer` | 04:20 | `all --archives 15`: also the transcripts of the latest 15 rounds |
| `affine-watch-judge.timer` | 05:00 | `judge` (only when `[llm] enabled = true`) |

Only one run at a time holds `state/run.lock`. A poll or refresh that finds it held does nothing; the nightly run
waits up to 30 minutes for it. `setup.sh` writes the installed code's revision to `app/REVISION`; a poll that finds
the served build was made from other code rebuilds it. Each job runs in a container with CPU and memory limits
that fit the machine.

## LLM judges (`affinewatch/judge/`)

Verdicts from LLMs, published in `core.json` (`judge`) and on the question cards. They sit beside the mechanical
metrics and never change them. The whole part is optional: with no judge output, the pages leave the judge panels
out.

- **Endpoint and models** come from `[llm]` in `config.toml`: any OpenAI-compatible chat completions endpoint
  (OpenRouter by default). One `model` serves every role unless a role is overridden.
- **Two-judge rule.** Judge A rules on every item. Anything A flags goes to judge B, which works the item out on its
  own, then reads A's ruling. A flagged verdict counts only when both agree; otherwise it is "disputed". For suspect
  answer keys each judge first solves the question with no key and no model answer, then compares.
- **Third judge.** When A and B agree a key is wrong on a question the current model reaches that key on in at least
  25% of its attempts, judge C is asked to verify. The key counts as wrong only if C agrees; if C confirms the key
  with high confidence, the ruling is overruled.
- **Classifier.** Cheap, high-volume passes with reasoning off: topic, difficulty and text-quality tags of every
  question; the cause of failure of every always-failed question in use (calibrated against judge A's readings of a
  random sample, and used in full only when it agrees well enough); a five-flag screen of the active pool, whose
  flagged and unflagged samples go to the two-judge check; the answer-guess check (validated against labelled
  passages); short labels for merged pull requests; translation of non-English replies.
- **What is judged.** Suspect answer keys (in full), a daily stratified sample of test questions (the rolling
  audit), a sample of passes whose answer differs in form from the key, crowned training files and flagged entries,
  and a stratified random sample of failure causes. Samples are labelled as such, with 95% intervals.
- **Budget.** A hard cap per UTC day (`daily_budget_usd`). Each call reserves its worst case before it is sent and
  settles at the reported cost; `state/judge/ledger.jsonl` records every paid call, so a crash still counts. When
  the cap is reached the run stops cleanly and the rest waits for the next day.
- **Cache.** Every reply is cached under `cache/judge/`, keyed by task, item, text hash, model and prompt version, so
  a rerun costs nothing and changing a model only judges new items with it. `judge --offline` rebuilds the
  published summary from the cache.
- **Key handling.** The key is read from the config only and never printed, logged or cached. On a server,
  `setup.sh` gives the judging container the `[llm]` section alone, in a mode-600 file mounted read-only.
