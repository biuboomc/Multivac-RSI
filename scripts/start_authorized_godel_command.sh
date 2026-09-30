#!/usr/bin/env bash
# Read the previously authorized provider key from the controlling PTY only.
# The key is never written to disk, passed as an argument, or mounted into a
# solver worker. The caller must use an SSH PTY and keep echo disabled.
set -euo pipefail
if [[ ! -t 0 ]]; then
  echo "authorized key must arrive through a TTY stdin" >&2
  exit 2
fi
stty -echo
trap 'stty echo; unset RSI_LLM_API_KEY' EXIT
IFS= read -r RSI_LLM_API_KEY
export RSI_LLM_API_KEY
stty echo
exec "$@"
