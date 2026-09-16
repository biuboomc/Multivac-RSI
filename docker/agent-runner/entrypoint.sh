#!/bin/sh
set -eu
# Refuse obvious host-docker-socket mistakes if someone remounts it later.
if [ -S /var/run/docker.sock ]; then
  echo "refusing to start: host Docker socket is mounted (violates RSI isolation)" >&2
  exit 3
fi
cd "${RSI_WORKDIR:-/workspace}"
exec rsi-agent-runner "$@"
