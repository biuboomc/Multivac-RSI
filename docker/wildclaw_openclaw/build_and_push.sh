#!/bin/bash
# Build the WildClaw task image with its grader dependencies carried, diff it
# against the image it replaces, check every upstream pip warmup line with no
# network at all, push it under a new tag, and record the registry digest.
#
# Nothing is overwritten: the new tag is new, and the image it derives from
# stays reachable under the site value it is pinned by today.
#
# The build itself runs with --network none, so what it installs has to be
# staged in the context first; run prepare_offline_context.sh before this.
#
# Site values and the proxy are never echoed; every subprocess's output goes
# through red().
#
# Usage: build_and_push.sh <wildclawbench-checkout> <tag-suffix> [out-dir]
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
SOURCE="${1:?the pinned WildClawBench checkout (the directory holding tasks/)}"
SUFFIX="${2:?a tag suffix, e.g. 20261126}"
OUT="${3:-$PWD/wildclaw-image-$SUFFIX}"
DOCKER="${DOCKER_COMMAND:-sudo -n docker}"
mkdir -p "$OUT" || exit 1

eval "$(python3 -I - <<'PY'
import json, os, shlex
from pathlib import Path
# site_profile.CONFIG_DIR_NAME and site_profile.PROFILE_FILE, spelled out
# because ``python3 -I`` ignores PYTHONPATH and so cannot import the package.
# tests/test_config_directory_name.py compares every spelling under a config
# home with the name the code builds, so the day that name moves this line
# fails there instead of quietly reading a directory nothing creates.
profile = Path(os.environ.get("XDG_CONFIG_HOME") or "~/.config").expanduser() / "multivac-rsi" / "site.json"
site = json.load(open(profile))
values = site.get("values", site)
print("OLD=" + shlex.quote(values["wildclawbench_openclaw_image"]))
print("REPO=" + shlex.quote(values["user_images"]))
PY
)" || { echo "could not read the site profile"; exit 1; }
PROXY="${https_proxy:-${HTTPS_PROXY:-}}"
TAG="$REPO:multivac-rsi-wildclaw-graderdeps-$SUFFIX"
red() {
  sed -e "s|${PROXY:-__no_proxy__}|<proxy>|g" -e "s|$REPO|<user_images>|g" \
      -e "s|${OLD%@*}|<user_images>|g" -e "s|${OLD#*@}|<old_digest>|g"
}
step() { echo "[$(date -u +%H:%M:%SZ)] $*"; }

# ---------------------------------------------------------------- 0. the list
step "checking requirements.txt against the pinned task statements"
python3 -I "$HERE/warmup_requirements.py" "$SOURCE" --check || {
  echo "ABORT: the tracked requirement list does not match the task statements"; exit 2; }
mapfile -t PIP_LINES < <(python3 -I "$HERE/warmup_requirements.py" "$SOURCE" --lines)
[ "${#PIP_LINES[@]}" -gt 0 ] || { echo "ABORT: no pip warmup line derived"; exit 2; }
step "${#PIP_LINES[@]} distinct foreground pip warmup lines to satisfy"

# An offline build with an unstaged context would install nothing and still
# succeed, so the context is checked before the build rather than after.
for needed in "$HERE/wheels" "$HERE/ms-playwright"; do
  [ -d "$needed" ] && [ -n "$(ls -A "$needed" 2>/dev/null)" ] \
    || { echo "ABORT: $(basename "$needed")/ is missing or empty; run prepare_offline_context.sh first"; exit 2; }
done
ls "$HERE/wheels"/playwright-*.whl >/dev/null 2>&1 \
  || { echo "ABORT: the staged wheels hold no playwright wheel"; exit 2; }
step "context staged: $(ls "$HERE/wheels" | wc -l) wheels, browsers $(ls "$HERE/ms-playwright" | tr "\n" " ")"

# ------------------------------------------------- 1. the replaced image, read
# A rebuilt image is compared with the one it replaces, package and tool, so a
# layer that quietly drops something cannot reach a run.
inventory() {   # inventory <image> <destination-prefix>
  $DOCKER run --rm --network none --entrypoint python3 "$1" -c '
import importlib.metadata as metadata
rows = []
for dist in metadata.distributions():
    name = dist.metadata["Name"]
    if name:
        rows.append(name + "==" + (dist.version or "?"))
print("\n".join(sorted(rows)))
' > "$2.pip" 2>"$2.pip.err"
  $DOCKER run --rm --network none "$1" /bin/bash -lc '
    export PATH="$HOME/.local/bin:$PATH"
    for t in node npm npx python3 pip ffmpeg openclaw git apt-get playwright pdftotext; do
      printf "%-12s %s\n" "$t" "$(command -v "$t" || echo MISSING)"
    done
    echo "node $(node -v 2>/dev/null)"; echo "npm $(npm -v 2>/dev/null)"
    echo "python $(python3 -V 2>&1)"
    echo "conda-eval-pip $(test -x /root/miniconda3/envs/eval/bin/pip && echo present || echo MISSING)"
    npm ls -g --depth=0 2>/dev/null | sed -e "s/^/npm-global /"
    ls /root/.cache/ms-playwright 2>/dev/null | sed -e "s/^/browser /"
  ' > "$2.tools" 2>"$2.tools.err"
}
step "reading the replaced image"
$DOCKER image inspect "$OLD" >/dev/null 2>&1 || {
  step "pulling the replaced image"; $DOCKER pull "$OLD" > "$OUT/pull-old.log" 2>&1 \
    || { tail -3 "$OUT/pull-old.log" | red; echo "ABORT: cannot read the image being replaced"; exit 3; }; }
inventory "$OLD" "$OUT/old"
[ -s "$OUT/old.pip" ] && [ -s "$OUT/old.tools" ] || { echo "ABORT: empty inventory of the replaced image"; cat "$OUT/old.pip.err" "$OUT/old.tools.err" 2>/dev/null | red; exit 3; }
step "replaced image: $(wc -l < "$OUT/old.pip") distributions"

# -------------------------------------------------------------- 2. build
step "building $(echo "$TAG" | red) with no network"
$DOCKER build --network none -f "$HERE/Dockerfile" \
  --build-arg BASE="$OLD" -t "$TAG" "$HERE" > "$OUT/build.log" 2>&1
rc=$?
step "build rc=$rc"
[ "$rc" = 0 ] || { tail -25 "$OUT/build.log" | red; exit 4; }

# Nothing here passes the deployment's own proxy to the build, so nothing
# should be able to record it. Checked anyway: a value in `docker history` is
# readable by anyone who can pull the image.
if [ -n "$PROXY" ]; then
  n=$($DOCKER history --no-trunc --format '{{.CreatedBy}}' "$TAG" | grep -c -F -- "$PROXY")
  step "history lines holding this host's proxy value: $n"
  [ "$n" = 0 ] || { echo "ABORT: the proxy value is recorded in the image history"; exit 5; }
fi

# The base image's own stale proxy is left in place on purpose: it is what
# keeps a graded task from reaching an index. A build that dropped it would
# change grading from hermetic to networked without saying so.
oldenv=$($DOCKER image inspect "$OLD" --format '{{range .Config.Env}}{{println .}}{{end}}' | sort)
newenv=$($DOCKER image inspect "$TAG" --format '{{range .Config.Env}}{{println .}}{{end}}' | sort)
if [ "$oldenv" != "$newenv" ]; then
  echo "ABORT: the new image's environment differs from the replaced one:"
  diff <(echo "$oldenv") <(echo "$newenv") | red
  exit 5
fi
step "environment unchanged from the replaced image"

# ------------------------------------------------- 3. diff, then the real test
step "reading the new image"
inventory "$TAG" "$OUT/new"
[ -s "$OUT/new.pip" ] && [ -s "$OUT/new.tools" ] || { echo "ABORT: empty inventory of the new image"; exit 6; }
{
  echo "=== distributions added or changed"
  comm -13 <(sort "$OUT/old.pip") <(sort "$OUT/new.pip")
  echo "=== distributions removed or changed away (must be only versions the floors moved)"
  comm -23 <(sort "$OUT/old.pip") <(sort "$OUT/new.pip")
  echo "=== tool diff (left: replaced, right: new)"
  diff "$OUT/old.tools" "$OUT/new.tools" || true
} > "$OUT/diff.txt" 2>&1
red < "$OUT/diff.txt"

# A tool that was there and is gone is a regression, whatever else improved.
lost=$(comm -23 <(grep -E "^[a-z0-9-]+ +/" "$OUT/old.tools" | awk '{print $1}' | sort) \
                <(grep -E "^[a-z0-9-]+ +/" "$OUT/new.tools" | awk '{print $1}' | sort))
[ -z "$lost" ] || { echo "ABORT: the new image lost tools: $lost"; exit 7; }

step "running every upstream pip warmup line with no network at all"
# --network none is the whole point: a line that exits 0 here cannot have
# reached an index, so grading does not depend on one.
fail=0
for line in "${PIP_LINES[@]}"; do
  out=$($DOCKER run --rm --network none "$TAG" /bin/bash -lc \
          'export PATH="$HOME/.local/bin:$PATH"; eval "$1"' rsi-wildclaw-grader-deps "$line" 2>&1)
  rc=$?
  if [ "$rc" = 0 ]; then
    printf '  ok   %s\n' "$line"
  else
    printf '  FAIL %s (exit %s)\n' "$line" "$rc"; echo "$out" | tail -4 | red; fail=1
  fi
done
step "running the one non-pip warmup line that failed in acc15s-wcw-1125a"
out=$($DOCKER run --rm --network none "$TAG" /bin/bash -lc \
        'export PATH="$HOME/.local/bin:$PATH"; eval "$1"' rsi-wildclaw-warmup "playwright install chromium" 2>&1)
rc=$?
if [ "$rc" = 0 ]; then echo "  ok   playwright install chromium"; else
  printf '  FAIL playwright install chromium (exit %s)\n' "$rc"; echo "$out" | tail -4 | red; fail=1; fi
[ "$fail" = 0 ] || { echo "ABORT: a warmup line still needs an index"; exit 8; }

# ------------------------------------------------------------- 4. push, record
step "pushing"
$DOCKER push "$TAG" > "$OUT/push.log" 2>&1; rc=$?
step "push rc=$rc"
[ "$rc" = 0 ] || { tail -5 "$OUT/push.log" | red; exit 9; }
dg=$(grep -o "digest: sha256:[0-9a-f]\{64\}" "$OUT/push.log" | tail -1 | cut -d" " -f2)
held=$($DOCKER image inspect "$TAG" --format '{{range .RepoDigests}}{{println .}}{{end}}' | grep -c -F "@$dg")
[ -n "$dg" ] && [ "$held" -ge 1 ] || { echo "ABORT: the pushed digest is not confirmed"; exit 10; }
{
  echo "replaced ${OLD#*@}"
  echo "built    $dg"
  echo "tag      ${TAG#*:}"
} > "$OUT/digests.txt"
step "pushed; digests recorded in $OUT/digests.txt"
cat "$OUT/digests.txt"
