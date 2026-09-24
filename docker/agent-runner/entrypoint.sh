#!/bin/sh
set -eu
# Refuse obvious host-docker-socket mistakes if someone remounts it later.
if [ -S /var/run/docker.sock ]; then
  echo "refusing to start: host Docker socket is mounted (violates RSI isolation)" >&2
  exit 3
fi

# Optional: turn off baked-in mihomo proxy (image defaults to http://100.96.226.167:17890).
if [ "${RSI_DISABLE_PROXY:-0}" = "1" ]; then
  unset HTTP_PROXY HTTPS_PROXY http_proxy https_proxy ALL_PROXY all_proxy || true
fi

cd "${RSI_WORKDIR:-/workspace}"
exec rsi-agent-runner "$@"
