#!/usr/bin/env bash
# Run on control-host after extracting rsi-full-vendor-sync into the build tree.
# Usage: bash scripts/hdev-rebuild-full.sh [ROOT]
set -euo pipefail
ROOT="${1:-${ROOT:-$HOME/rsi-platform-build}}"
cd "$ROOT"
test -f docker/agent-runner/Dockerfile
test -f docker/agent-runner/vendor/lib/libatomic.so.1
test -x docker/agent-runner/vendor/bin/bwrap
test -f docker/agent-runner/bwrap.codex-digest
expected="$(sed 's/^sha256://' docker/agent-runner/bwrap.codex-digest | tr -d '[:space:]')"
got="$(sha256sum docker/agent-runner/vendor/bin/bwrap | awk '{print $1}')"
test -n "$expected" && test "$got" = "$expected"
test -d docker/agent-runner/vendor/pi/node_modules/@earendil-works/chord
test -d docker/agent-runner/vendor/pi/node_modules/@earendil-works/pi-agent-core
test -d docker/agent-runner/vendor/pi/node_modules/@earendil-works/pi-ai
test -d docker/agent-runner/vendor/pi/node_modules/@earendil-works/pi-tui
WHL=$(ls docker/agent-runner/wheels/multivac_rsi-*.whl 2>/dev/null | head -1 || true)
if [[ -z "${WHL}" ]]; then
  echo "missing docker/agent-runner/wheels/multivac_rsi-*.whl" >&2
  exit 2
fi
sudo -n docker build --network=host -f docker/agent-runner/Dockerfile --target full -t multivac-rsi-agent-runner:full .
sudo -n docker run --rm --entrypoint bash multivac-rsi-agent-runner:full -c \
  'export PATH=/opt/harness/bin:$PATH LD_LIBRARY_PATH=/opt/harness/lib:${LD_LIBRARY_PATH:-}
   ls /opt/harness/pi/node_modules/@earendil-works
   test -f /opt/harness/lib/libatomic.so.1
   test -x /opt/harness/bin/bwrap && bwrap --version
   ldd /opt/harness/bin/node 2>/dev/null | head -5 || true
   pi --help 2>&1 | head -5 || true'
echo REBUILD_OK
