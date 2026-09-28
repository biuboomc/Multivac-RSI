#!/usr/bin/env bash
# Copy Codex-bundled bwrap into docker/agent-runner/vendor/bin/ and verify
# against docker/agent-runner/bwrap.codex-digest.
#
# Usage:
#   bash scripts/sync-codex-bwrap.sh
#   CODEX_ROOT=/path/to/@openai/codex bash scripts/sync-codex-bwrap.sh
#
# Prefer the bwrap shipped next to the same Codex version already vendored
# into the image (codex-resources/bwrap). NEVER copy system /usr/bin/bwrap.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PIN="$ROOT/docker/agent-runner/bwrap.codex-digest"
DEST="$ROOT/docker/agent-runner/vendor/bin/bwrap"
mkdir -p "$(dirname "$DEST")"

expected="$(sed 's/^sha256://' "$PIN" | tr -d '[:space:]')"
test -n "$expected"

candidates=()
if [[ -n "${CODEX_BWRAP:-}" ]]; then
  candidates+=("$CODEX_BWRAP")
fi
if [[ -n "${CODEX_ROOT:-}" ]]; then
  candidates+=(
    "$CODEX_ROOT/node_modules/@openai/codex-linux-x64/vendor/x86_64-unknown-linux-musl/codex-resources/bwrap"
  )
fi
# Common local npm prefixes
for prefix in \
  "${NPM_CONFIG_PREFIX:-}" \
  "$HOME/.local" \
  /usr/local \
  "$HOME/.npm-global"
do
  [[ -z "$prefix" ]] && continue
  candidates+=(
    "$prefix/lib/node_modules/@openai/codex/node_modules/@openai/codex-linux-x64/vendor/x86_64-unknown-linux-musl/codex-resources/bwrap"
  )
done
# npx / npm root -g
if command -v npm >/dev/null 2>&1; then
  npm_root="$(npm root -g 2>/dev/null || true)"
  if [[ -n "$npm_root" ]]; then
    candidates+=(
      "$npm_root/@openai/codex/node_modules/@openai/codex-linux-x64/vendor/x86_64-unknown-linux-musl/codex-resources/bwrap"
    )
  fi
fi

src=""
for c in "${candidates[@]}"; do
  if [[ -x "$c" ]]; then
    got="$(sha256sum "$c" | awk '{print $1}')"
    if [[ "$got" == "$expected" ]]; then
      src="$c"
      break
    fi
    echo "skip (digest mismatch): $c ($got)" >&2
  fi
done

if [[ -z "$src" ]]; then
  echo "ERROR: no Codex-bundled bwrap matching $expected" >&2
  echo "Install matching @openai/codex (pin expects Codex 0.154.0 musl bwrap)," >&2
  echo "or set CODEX_BWRAP=/path/to/codex-resources/bwrap" >&2
  exit 2
fi

cp -a "$src" "$DEST"
chmod +x "$DEST"
got="$(sha256sum "$DEST" | awk '{print $1}')"
test "$got" = "$expected"
echo "synced $src -> $DEST"
echo "sha256:$got"
