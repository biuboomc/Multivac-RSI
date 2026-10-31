#!/bin/sh
# Point this checkout's git at the hooks the repository ships.
#
# One git config entry, and `git config --unset core.hooksPath` undoes it.
set -e
root=$(git rev-parse --show-toplevel)
hooks="$root/scripts/hooks"
[ -d "$hooks" ] || { echo "no $hooks in this checkout" >&2; exit 1; }
chmod +x "$hooks"/* 2>/dev/null || true
git -C "$root" config core.hooksPath scripts/hooks
echo "core.hooksPath = scripts/hooks"
echo "installed: $(ls "$hooks" | tr '\n' ' ')"
