# Affine Watch

A dashboard for the Affine subnet (Bittensor SN120). It downloads the public round data from
[affine.io](https://affine.io), works out what happened in each round, and serves the result as a password-protected
website that updates itself a few minutes after each round closes.

Pages:

- **Monitor**: the latest round and its entries, the main readings, what changed, open problems, every reading over time.
- **Exploits**: entries worth a look, what crowned miners trained on, what was caught.
- **Test and pool**: broken questions, the grader, difficulty, the question pool by source.
- **Progress**: crowns against their retests and luck, where the gains came from.
- **Rounds**: every round with its outcome, and a page per round and per question with the answers side by side.

Optional LLM judges add rulings on suspect answer keys, a rolling audit of test questions, topics and causes of
failure. The dashboard works fully without them.

## Requirements

- A server running **Ubuntu 22.04 or 24.04**, with a user that can `sudo`.
- **4 CPUs, 8 GB RAM** at least (16 GB recommended). Jobs are capped at 6 CPUs and 16 GB.
- **40 GB free disk.** A fresh install uses about 3 GB today (public data, derived tables, stored answer texts).
  It grows with every round.
- **Ports 80 and 443** open to the internet (for the HTTPS certificate and the site).
- A DNS name is optional. Without one, the site is served on `<your-ip-with-dashes>.sslip.io`, which points at your
  server with no DNS setup.

The setup script installs everything else: Docker, Caddy (web server with automatic HTTPS) and the systemd timers.

## Quick start

1. Clone the repository on the server:
   ```bash
   git clone https://github.com/wanderingweights/AffineWatch.git && cd AffineWatch
   ```
2. Create your config:
   ```bash
   cp config.example.toml config.toml
   ```
3. Edit three fields in `config.toml`:
   - `site.domain`: your host name, or leave it empty to use `<ip>.sslip.io`
   - `site.username`: the login name
   - `site.password`: at least 12 characters
4. Run the setup:
   ```bash
   ./setup.sh
   ```
   The first run downloads all public data, which usually takes 15 to 45 minutes. It prints progress as it goes.
5. Open the URL printed at the end and log in.

## Configuration

Everything lives in `config.toml`. Run `./setup.sh` again after any change.

| Key | Default | Meaning |
|---|---|---|
| `site.domain` | `""` | Host name for the site. Empty: `<public-ip-with-dashes>.sslip.io`. |
| `site.username` | `"admin"` | Login name (HTTP basic auth). |
| `site.password` | placeholder | Login password, at least 12 characters. Setup refuses the placeholder. |
| `llm.enabled` | `false` | Turn the LLM judges on. |
| `llm.base_url` | `"https://openrouter.ai/api/v1"` | Any OpenAI-compatible chat completions endpoint. |
| `llm.api_key` | `""` | API key for that endpoint. |
| `llm.model` | `"deepseek/deepseek-chat"` | The model for every judge role. It must support JSON-schema structured output. |
| `llm.judge_a`, `judge_b`, `judge_c` | unset (`model`) | Per-role model overrides. |
| `llm.judge_b_fallback`, `judge_c_alt` | unset (not used) | Backup models for judge B and judge C. |
| `llm.classifier` | unset (`model`) | Model for the cheap high-volume passes. |
| `llm.daily_budget_usd` | `2.0` | Hard cap on spend per UTC day. |
| `llm.price_prompt_per_mtok`, `price_completion_per_mtok` | unset | USD per million tokens, for models not on OpenRouter. |
| `llm.reasoning_effort` | `"medium"` | `low`, `medium`, `high` or `none` (OpenRouter only). |
| `llm.concurrency` | `4` | Calls in flight at once. |
| `schedule.poll` | `true` | Check affine.io every few minutes and update at once when a round closes. |
| `schedule.poll_minutes` | `2` | How often to check. |
| `schedule.refresh_minutes` | `30` | Full refresh interval, whatever the check saw. |
| `schedule.nightly` | `"04:20"` | Server-local time of the nightly run (also reads recent answer transcripts). |
| `schedule.judge` | `"05:00"` | Server-local time of the daily judging run. |

## LLM judges

When `llm.enabled = true`, a daily job asks LLMs about the data and the site shows their rulings:

- **Suspect answer keys**: questions where the model keeps giving another answer. Is the key wrong?
- **Rolling audit**: a daily sample of test questions, checked for broken keys and unclear wording.
- **Form checks**: passes whose answer is written differently from the key. Is it really the same answer?
- **Training files and flagged entries**: anything suspicious in what crowned miners trained on.
- **Topics and failure causes**: what each question is about, and why the model fails the ones it fails.

Judge A rules on everything. Judge B checks only what A flags, and a ruling counts only when both agree. Judge C
breaks ties in a few high-stakes cases. A cheaper "classifier" role does the high-volume passes. By default one
model plays every role. A second model from another family for `judge_b` makes the agreement rule much more
meaningful.

**Picking a model.** It must support JSON-schema structured output. A capable reasoning model gives better rulings;
the classifier can be a small, cheap one. On OpenRouter, any model id from https://openrouter.ai/models works.

**Cost.** Every call is cached, so each item is paid for once. The first days cost the most, as the backlog is
worked through; after that, a day's new items are much cheaper. The budget cap is hard: the job reserves the
worst-case cost before each call, stops when the day's cap is reached, and continues the next day. Spend is logged
per call in `/opt/affine-watch/data/state/judge/ledger.jsonl`.

On OpenRouter, prices are read from its public model list and each reply reports its real cost. On another
endpoint, set `price_prompt_per_mtok` and `price_completion_per_mtok`. Without them a high price is assumed: the cap
still holds, but spend is over-counted and less gets done per day.

Run the judges once by hand:

```bash
sudo systemctl start --no-block affine-watch-judge
journalctl -u affine-watch-judge -f
```

Results appear on the site after the next refresh (within 30 minutes).

## Updating

```bash
git pull && ./setup.sh
```

This rebuilds the image and the site with the new code. It does not download anything again.

## Where things live

| Path | What |
|---|---|
| `/opt/affine-watch/app` | A copy of the code, replaced by every `./setup.sh` |
| `/opt/affine-watch/data` | Downloaded data, derived tables, the built site, run state |
| `/opt/affine-watch/secrets/llm.toml` | The `[llm]` section with the API key (mode 600; only when the judges are on) |
| `/etc/caddy/sites/affine-watch.caddy` | The web server's site config |
| `/etc/systemd/system/affine-watch-*` | The services and timers |

Logs:

```bash
journalctl -u affine-watch-refresh      # the 30-minute refresh
journalctl -u affine-watch-poll         # the frequent check (and the runs it starts)
journalctl -u affine-watch-nightly      # the nightly run
journalctl -u affine-watch-judge        # the LLM judges
journalctl -u caddy                     # the web server and its certificate
systemctl list-timers 'affine-watch*'   # when each job runs next
tail /opt/affine-watch/data/state/run.log   # one line per full run
```

## Uninstall

```bash
./setup.sh --uninstall           # stop and remove the services, the site config and the API key; keep the data
./setup.sh --uninstall --purge   # also delete /opt/affine-watch and the Docker image
```

Docker and Caddy stay installed.

## Troubleshooting

- **The browser says the certificate is invalid, or the site does not load.** Caddy could not get a certificate.
  Check that ports 80 and 443 are open in the server's firewall and in your cloud provider's security group, and
  that `site.domain` points at this server. See `journalctl -u caddy`.
- **The first run takes a long time.** It downloads about 1 GB and reads the latest rounds' transcripts: 15 to 45
  minutes is normal. If it stops early, the timers pick it up again; `journalctl -u affine-watch-refresh` shows
  their progress.
- **"github: HTTP 403, rate limit" in the logs.** The first run lists every recent pull request of the Affine repo,
  which can use up GitHub's 60 anonymous requests an hour. Nothing is lost: the rest is fetched within the next
  hour or two.
- **A run is killed, or the server swaps.** The machine has too little RAM. Use 8 GB or more.
- **The site shows old data.** Check `tail /opt/affine-watch/data/state/run.log` and the logs above. A failed step
  is named there; the site keeps serving the last good build.
- **The judge panels are missing.** They appear only when `llm.enabled = true` and after the first judging run plus
  the next refresh. Check `journalctl -u affine-watch-judge`.
- **"config.toml is not valid".** The message names the field. Unknown keys are refused, so check the spelling.

## Development

The pipeline is plain Python (3.14, as in the Docker image) with `pydantic`, `orjson`, `numpy` and `zstandard`;
tests need `pytest` (and `node` plus a headless Chrome for the page tests, which are skipped without them).

```bash
python3 -m pytest -q
AFFINEWATCH_HOME=/tmp/aw python3 -m affinewatch all   # a full local run into /tmp/aw
python3 -m affinewatch serve                            # serve dist/ on 127.0.0.1:8799
```

How it fits together: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md). How each number is computed:
[docs/METRICS.md](docs/METRICS.md).

## License

MIT. See [LICENSE](LICENSE).
