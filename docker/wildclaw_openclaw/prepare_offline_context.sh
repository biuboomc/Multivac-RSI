#!/bin/bash
# Fill the build context so the image build itself needs no network at all.
#
# The base image carries an http_proxy/https_proxy that does not exist in this
# deployment, and pip is the only tool in it that reads those variables. That
# proxy is left in place on purpose -- it is what keeps grading hermetic -- so
# the build cannot reach an index either. Everything the build installs is
# therefore staged here first, by the control host's own pip, and installed
# with --no-index.
#
# Writes into the build context: wheels/ and ms-playwright/. Both are
# .gitignore'd: they are 250 MB of binaries, not source.
#
# Usage: prepare_offline_context.sh [context-dir]
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
CTX="${1:-$HERE}"
REQ="$HERE/requirements.txt"
step() { echo "[$(date -u +%H:%M:%SZ)] $*"; }

[ -f "$REQ" ] || { echo "no requirements.txt beside $0"; exit 2; }
mkdir -p "$CTX/wheels" "$CTX/ms-playwright" || exit 1

# The task image's system interpreter is CPython 3.10 on x86_64; the control
# host's is the same, but the platform is stated rather than inherited so a
# host upgrade cannot quietly change what the image gets.
step "downloading wheels for cp310 / x86_64"
python3 -m pip download -r "$REQ" -d "$CTX/wheels" \
  --only-binary=:all: --implementation cp --python-version 3.10 \
  --platform manylinux2014_x86_64 --platform manylinux_2_28_x86_64 \
  --platform manylinux_2_17_x86_64 --platform any \
  > "$CTX/wheels.log" 2>&1
rc=$?
step "pip download rc=$rc"
[ "$rc" = 0 ] || { tail -20 "$CTX/wheels.log"; exit 3; }
step "$(ls "$CTX/wheels" | wc -l) wheels, $(du -sh "$CTX/wheels" | cut -f1)"

# The browser build `playwright install chromium` asks for depends on the
# playwright version, so take it from the wheel that was just downloaded
# rather than from a number written here.
WHEEL=$(ls "$CTX/wheels"/playwright-*.whl 2>/dev/null | head -1)
[ -n "$WHEEL" ] || { echo "no playwright wheel in the context"; exit 4; }
VERSION=$(basename "$WHEEL" | sed -e 's/^playwright-//' -e 's/-cp.*$//' -e 's/-py.*$//')
step "staging the browsers playwright $VERSION asks for"
VENV="$CTX/.pwvenv"
rm -rf "$VENV"
python3 -m venv "$VENV" > "$CTX/browsers.log" 2>&1 \
  && "$VENV/bin/python" -m pip install --quiet --no-index --find-links="$CTX/wheels" \
       "playwright==$VERSION" >> "$CTX/browsers.log" 2>&1 \
  && PLAYWRIGHT_BROWSERS_PATH="$CTX/ms-playwright" "$VENV/bin/python" -m playwright install chromium \
       >> "$CTX/browsers.log" 2>&1
rc=$?
rm -rf "$VENV"
step "playwright install rc=$rc"
[ "$rc" = 0 ] || { tail -20 "$CTX/browsers.log"; exit 5; }
step "browsers staged: $(ls "$CTX/ms-playwright" | tr '\n' ' ')($(du -sh "$CTX/ms-playwright" | cut -f1))"
