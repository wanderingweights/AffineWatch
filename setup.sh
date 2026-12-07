#!/usr/bin/env bash
# Install or update Affine Watch on this machine (Ubuntu 22.04 or 24.04). Run from the checkout, as a user with sudo:
#
#   ./setup.sh                 install, or update after `git pull` or a config.toml change (safe to re-run)
#   ./setup.sh --uninstall     stop and remove the services and the Caddy site; keep the data
#   ./setup.sh --uninstall --purge   also delete /opt/affine-watch (all data) and the Docker image
#
# Layout: /opt/affine-watch/app (a copy of this checkout, replaced on every run, mounted read-only into the
# containers), /opt/affine-watch/data (cache, derived, dist, state; never touched by an update) and
# /opt/affine-watch/secrets (mode 700; the [llm] section of config.toml when the judges are on).
# Every job runs in a Docker container started by a systemd timer, as the user who ran this script.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE=/opt/affine-watch
IMAGE=affine-watch:latest
CONFIG="$REPO/config.toml"
SITE_FILE=/etc/caddy/sites/affine-watch.caddy
SERVICES=(affine-watch-refresh.service affine-watch-nightly.service affine-watch-poll.service affine-watch-judge.service)
TIMERS=(affine-watch-refresh.timer affine-watch-nightly.timer affine-watch-poll.timer affine-watch-judge.timer)

UNINSTALL=0
PURGE=0
for arg in "$@"; do
    case "$arg" in
        --uninstall) UNINSTALL=1 ;;
        --purge) PURGE=1 ;;
        -h|--help) sed -n '2,13p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) echo "unknown argument: $arg (see ./setup.sh --help)" >&2; exit 2 ;;
    esac
done
if (( PURGE && !UNINSTALL )); then
    echo "--purge only goes with --uninstall" >&2
    exit 2
fi

say() { printf '\n== %s\n' "$*"; }
die() { printf 'setup: %s\n' "$*" >&2; exit 1; }

if [[ $EUID -eq 0 ]]; then
    SUDO=()
else
    command -v sudo >/dev/null || die "run as root or as a user with sudo"
    SUDO=(sudo)
fi
as_root() { "${SUDO[@]}" "$@"; }

# ---------------------------------------------------------------------------------------------------------------------
# Uninstall

if (( UNINSTALL )); then
    say "stopping and removing the services"
    as_root systemctl disable --now "${TIMERS[@]}" >/dev/null 2>&1 || true
    as_root systemctl stop "${SERVICES[@]}" >/dev/null 2>&1 || true
    for u in "${SERVICES[@]}" "${TIMERS[@]}"; do as_root rm -f "/etc/systemd/system/$u"; done
    as_root systemctl daemon-reload
    if [[ -f $SITE_FILE ]]; then
        say "removing the Caddy site"
        as_root rm -f "$SITE_FILE"
        as_root systemctl reload caddy 2>/dev/null || true
    fi
    as_root rm -rf "$BASE/secrets"
    if (( PURGE )); then
        say "deleting $BASE and the Docker image"
        as_root rm -rf "$BASE"
        as_root docker image rm "$IMAGE" >/dev/null 2>&1 || true
        echo "removed everything (Docker and Caddy themselves stay installed)"
    else
        echo "removed the services, the Caddy site and the API key; the data stays in $BASE/data"
        echo "(./setup.sh --uninstall --purge deletes it)"
    fi
    exit 0
fi

# ---------------------------------------------------------------------------------------------------------------------
# Checks

[[ -r /etc/os-release ]] || die "cannot read /etc/os-release; this script supports Ubuntu 22.04 and 24.04"
# shellcheck disable=SC1091
. /etc/os-release
[[ "${ID:-}" == ubuntu ]] || die "this script supports Ubuntu only (found ${PRETTY_NAME:-unknown})"
case "${VERSION_ID:-}" in
    22.04|24.04) ;;
    *) echo "warning: tested on Ubuntu 22.04 and 24.04, this is ${VERSION_ID:-unknown}; carrying on" >&2 ;;
esac
[[ -f "$CONFIG" ]] || die "no config.toml: run 'cp config.example.toml config.toml', edit it, then run ./setup.sh again"
[[ -f "$REPO/affinewatch/__main__.py" && -f "$REPO/deploy/Dockerfile" ]] || die "run this from the Affine Watch checkout"

RUN_UID="$(id -u)"
RUN_GID="$(id -g)"

# ---------------------------------------------------------------------------------------------------------------------
# Packages: Docker and Caddy from their own apt repositories

apt_install() { as_root env DEBIAN_FRONTEND=noninteractive apt-get install -y -qq "$@" >/dev/null; }

say "packages"
as_root apt-get update -qq
apt_install ca-certificates curl gnupg debian-keyring debian-archive-keyring apt-transport-https
as_root install -m 0755 -d /etc/apt/keyrings

if ! command -v docker >/dev/null; then
    echo "installing Docker"
    curl -fsSL https://download.docker.com/linux/ubuntu/gpg | as_root gpg --batch --yes --dearmor -o /etc/apt/keyrings/docker.gpg
    as_root chmod a+r /etc/apt/keyrings/docker.gpg
    echo "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/docker.gpg] https://download.docker.com/linux/ubuntu ${VERSION_CODENAME} stable" \
        | as_root tee /etc/apt/sources.list.d/docker.list >/dev/null
    as_root apt-get update -qq
    apt_install docker-ce docker-ce-cli containerd.io docker-buildx-plugin
fi
as_root systemctl enable --now docker >/dev/null
echo "docker: $(as_root docker version --format '{{.Server.Version}}')"

if ! command -v caddy >/dev/null; then
    echo "installing Caddy"
    curl -1sLf https://dl.cloudsmith.io/public/caddy/stable/gpg.key | as_root gpg --batch --yes --dearmor -o /usr/share/keyrings/caddy-stable-archive-keyring.gpg
    curl -1sLf https://dl.cloudsmith.io/public/caddy/stable/debian.deb.txt | as_root tee /etc/apt/sources.list.d/caddy-stable.list >/dev/null
    as_root chmod o+r /usr/share/keyrings/caddy-stable-archive-keyring.gpg /etc/apt/sources.list.d/caddy-stable.list
    as_root apt-get update -qq
    apt_install caddy
fi
echo "caddy: $(caddy version | cut -d' ' -f1)"

# ---------------------------------------------------------------------------------------------------------------------
# Code and image

say "code"
as_root mkdir -p "$BASE/data" "$BASE/secrets"
as_root chown "$RUN_UID:$RUN_GID" "$BASE" "$BASE/data" "$BASE/secrets"
chmod 755 "$BASE" "$BASE/data"
chmod 700 "$BASE/secrets"

# The files to ship: with git, every tracked or untracked file that is not ignored (config.toml and the data
# directories are ignored); without git, the checkout minus those.
staging="$(mktemp -d)"
trap 'rm -rf "$staging"' EXIT
if git -C "$REPO" rev-parse --git-dir >/dev/null 2>&1; then
    git -C "$REPO" ls-files -z -co --exclude-standard | tar -C "$REPO" --null -T - -cf "$staging/app.tar"
    REV="$(git -C "$REPO" rev-parse --short HEAD 2>/dev/null || echo local)"
    [[ -z "$(git -C "$REPO" status --porcelain 2>/dev/null)" ]] || REV="$REV-$(sha256sum "$staging/app.tar" | cut -c1-6)"
else
    tar -C "$REPO" --exclude=./.git --exclude=./config.toml --exclude=./cache --exclude=./derived \
        --exclude='./dist*' --exclude=./state --exclude=./seed -cf "$staging/app.tar" .
    REV="local-$(sha256sum "$staging/app.tar" | cut -c1-7)"
fi
rm -rf "$BASE/app.new"
mkdir "$BASE/app.new"
tar -C "$BASE/app.new" -xf "$staging/app.tar"
rm -f "$BASE/app.new/config.toml"  # never shipped (it holds the password and key)
echo "$REV" > "$BASE/app.new/REVISION"
rm -rf "$BASE/app.old"
if [[ -d "$BASE/app" ]]; then mv "$BASE/app" "$BASE/app.old"; fi
mv "$BASE/app.new" "$BASE/app"
rm -rf "$BASE/app.old"
echo "installed revision $REV in $BASE/app"

say "image"
as_root docker build -q -t "$IMAGE" -f "$BASE/app/deploy/Dockerfile" "$BASE/app/deploy" >/dev/null
echo "built $IMAGE"

# The config is read by the app's own Pydantic model, in the image (the host Python may be too old for tomllib).
in_image() {  # run the CLI with config.toml mounted read-only; stdout is the command's
    as_root docker run --rm -i --user "$RUN_UID:$RUN_GID" -v "$BASE/app:/app:ro" -v "$CONFIG:/run/config.toml:ro" \
        -e AFFINEWATCH_CONFIG=/run/config.toml "$IMAGE" "$@"
}

say "config"
exports="$(in_image config --shell)" || die "config.toml is not valid (see above)"
AW_DOMAIN="" AW_USERNAME="" AW_PASSWORD_PROBLEM="" AW_LLM_ENABLED=0 AW_LLM_PROBLEMS="" AW_POLL=1
AW_POLL_MINUTES=2 AW_REFRESH_MINUTES=30 AW_NIGHTLY=04:20 AW_JUDGE_TIME=05:00
eval "$exports"
[[ -z "$AW_PASSWORD_PROBLEM" ]] || die "$AW_PASSWORD_PROBLEM (edit config.toml)"
[[ -z "$AW_LLM_PROBLEMS" ]] || die "[llm] is enabled but: $AW_LLM_PROBLEMS (edit config.toml, or set enabled = false)"

if [[ -z "$AW_DOMAIN" ]]; then
    ip="$(curl -4 -fsS --max-time 10 https://api.ipify.org || curl -4 -fsS --max-time 10 https://ifconfig.me || true)"
    [[ "$ip" =~ ^[0-9]+\.[0-9]+\.[0-9]+\.[0-9]+$ ]] || die "could not find this machine's public IPv4 address; set site.domain in config.toml"
    AW_DOMAIN="${ip//./-}.sslip.io"
fi
echo "site: https://$AW_DOMAIN/ (login: $AW_USERNAME)"
echo "LLM judges: $([[ $AW_LLM_ENABLED == 1 ]] && echo on || echo off)"

# The judging container gets the [llm] section only (key included), never the site password.
if [[ $AW_LLM_ENABLED == 1 ]]; then
    tmp="$(mktemp "$BASE/secrets/.llm.XXXXXX")"
    chmod 600 "$tmp"
    in_image config --llm-toml > "$tmp" || { rm -f "$tmp"; die "could not write the judges' config"; }
    mv -f "$tmp" "$BASE/secrets/llm.toml"
    echo "wrote $BASE/secrets/llm.toml (mode 600)"
else
    rm -f "$BASE/secrets/llm.toml"
fi

# ---------------------------------------------------------------------------------------------------------------------
# Container limits that fit the box: up to 6 CPUs and 16 GB for the pipeline, 4 and 8 for the judges, 2 GB kept back.

n="$(nproc)"
m=$(( $(awk '/MemTotal/ {print int($2/1048576)}' /proc/meminfo) - 2 ))
(( m >= 1 )) || m=1
CPUS=$(( n < 6 ? n : 6 ))
MEM="$(( m < 16 ? m : 16 ))g"
JCPUS=$(( n < 4 ? n : 4 ))
JMEM="$(( m < 8 ? m : 8 ))g"
(( m >= 6 )) || echo "warning: about $((m + 2)) GB of RAM; 8 GB or more is recommended (the first run may be slow or fail)" >&2

# ---------------------------------------------------------------------------------------------------------------------
# Caddy: a site file of its own, imported from the main Caddyfile

say "Caddy"
as_root mkdir -p /etc/caddy/sites
main=/etc/caddy/Caddyfile
if [[ ! -f $main ]] || grep -q '/usr/share/caddy' "$main"; then  # missing, or the stock welcome page
    [[ -f $main ]] && as_root cp "$main" "$main.orig"
    printf '# Each site has its own file in /etc/caddy/sites/.\nimport /etc/caddy/sites/*.caddy\n' | as_root tee "$main" >/dev/null
elif ! grep -qF 'import /etc/caddy/sites/*.caddy' "$main"; then
    as_root cp "$main" "$main.bak.$(date +%s)"
    printf '\nimport /etc/caddy/sites/*.caddy\n' | as_root tee -a "$main" >/dev/null
    echo "added 'import /etc/caddy/sites/*.caddy' to $main (a backup is beside it)"
fi
# The plaintext goes from the config straight into caddy's stdin; only the bcrypt hash is kept.
HASH="$(in_image config --site-password | caddy hash-password | tail -n 1)"
[[ "$HASH" == \$2* ]] || die "caddy hash-password failed"
site="$(mktemp)"
sed -e "s|@HOST@|$AW_DOMAIN|g" -e "s|@DIST@|$BASE/data/dist|g" -e "s|@USER@|$AW_USERNAME|g" -e "s|@HASH@|$HASH|g" \
    "$BASE/app/deploy/Caddyfile" > "$site"
as_root install -m 644 "$site" "$SITE_FILE"
rm -f "$site"
if ! as_root caddy validate --adapter caddyfile --config "$main" >/dev/null 2>&1; then
    as_root caddy validate --adapter caddyfile --config "$main" || true
    die "the Caddy configuration does not validate (see above)"
fi
as_root systemctl enable caddy >/dev/null 2>&1
if as_root systemctl is-active --quiet caddy; then as_root systemctl reload caddy; else as_root systemctl start caddy; fi
echo "serving $BASE/data/dist on https://$AW_DOMAIN/"

# ---------------------------------------------------------------------------------------------------------------------
# systemd units

say "systemd"
for u in "${SERVICES[@]}" "${TIMERS[@]}"; do
    sed -e "s|@UID@|$RUN_UID|g" -e "s|@GID@|$RUN_GID|g" -e "s|@BASE@|$BASE|g" \
        -e "s|@CPUS@|$CPUS|g" -e "s|@MEM@|$MEM|g" -e "s|@JCPUS@|$JCPUS|g" -e "s|@JMEM@|$JMEM|g" \
        -e "s|@POLL_MIN@|$AW_POLL_MINUTES|g" -e "s|@REFRESH_MIN@|$AW_REFRESH_MINUTES|g" \
        -e "s|@NIGHTLY@|$AW_NIGHTLY|g" -e "s|@JUDGE_TIME@|$AW_JUDGE_TIME|g" \
        "$BASE/app/deploy/systemd/$u" | as_root tee "/etc/systemd/system/$u" >/dev/null
done
as_root systemctl daemon-reload
echo "containers: $CPUS CPUs, $MEM memory (judges: $JCPUS CPUs, $JMEM)"

# ---------------------------------------------------------------------------------------------------------------------
# Data: the first run downloads everything; an update rebuilds the site with the new code (nothing is fetched)

run_pipeline() {  # $1 = container name, then the CLI arguments
    local name="$1"; shift
    as_root docker rm -f "$name" >/dev/null 2>&1 || true
    as_root docker run --rm --name "$name" --user "$RUN_UID:$RUN_GID" --cpus "$CPUS" --memory "$MEM" \
        -v "$BASE/app:/app:ro" -v "$BASE/data:/data" "$IMAGE" "$@"
}

if [[ ! -f "$BASE/data/dist/index.html" ]]; then
    say "first run: downloading the public data from affine.io and building the site"
    echo "This fetches about 1 GB and usually takes 15-45 minutes. Progress is printed below."
    as_root systemctl stop "${TIMERS[@]}" >/dev/null 2>&1 || true  # nothing else may start a run meanwhile
    run_pipeline affine-watch-first all --archives 0 --wait-lock 3600 \
        || echo "warning: the first run reported failures; the timers retry, see 'journalctl -u affine-watch-refresh'" >&2
else
    say "rebuilding the site with this code (nothing is fetched)"
    run_pipeline affine-watch-setup all --no-refresh --new 0 --archives 0 --wait-lock 600 \
        || die "the rebuild failed (see above)"
fi

say "timers"
enable=(affine-watch-refresh.timer affine-watch-nightly.timer)
disable=()
if [[ $AW_POLL == 1 ]]; then enable+=(affine-watch-poll.timer); else disable+=(affine-watch-poll.timer); fi
if [[ $AW_LLM_ENABLED == 1 ]]; then enable+=(affine-watch-judge.timer); else disable+=(affine-watch-judge.timer); fi
as_root systemctl enable --now "${enable[@]}" >/dev/null 2>&1
if (( ${#disable[@]} )); then as_root systemctl disable --now "${disable[@]}" >/dev/null 2>&1 || true; fi
as_root systemctl restart "${enable[@]}"  # pick up a changed schedule
systemctl list-timers 'affine-watch*' --no-pager || true

say "done"
echo "Open https://$AW_DOMAIN/"
echo "Login: $AW_USERNAME, with the password from config.toml"
echo "The certificate is requested on the first visit; ports 80 and 443 must be open."
[[ $AW_LLM_ENABLED == 1 ]] && echo "The judges run daily at $AW_JUDGE_TIME; start one now with: sudo systemctl start --no-block affine-watch-judge"
echo "Logs: journalctl -u affine-watch-refresh -u affine-watch-poll -u affine-watch-nightly -u affine-watch-judge"
