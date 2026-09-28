# RSI Agent Runner — lean (:dev) or multi-harness (:full).
#
#   docker build -f docker/agent-runner/Dockerfile --target lean -t rsiplat-agent-runner:dev .
#   docker build -f docker/agent-runner/Dockerfile --target full -t rsiplat-agent-runner:full .
#
# rsiplat always installs from docker/agent-runner/wheels/ (offline).
# :full additionally COPY docker/agent-runner/vendor/{bin,pi,wheels}/ which
# must be prepared on a networked machine (see docs/AGENT_RUNNER_IMAGE.md).
# No apt/npm at build time — control-host typically cannot reach Debian/npm.

FROM python:3.12-slim AS base

LABEL org.opencontainers.image.title="rsiplat-agent-runner"
LABEL org.opencontainers.image.description="Pluggable open-source harness runner for rsi-platform"
# Stamp Host tip sha at rebuild (override: --build-arg RSI_TIP_SHA=$(git rev-parse --short HEAD))
ARG RSI_TIP_SHA=4ce37be
LABEL rsi.tip_sha=$RSI_TIP_SHA

# Default outbound proxy = control-host mihomo at 198.51.100.11. Engines honor HTTP(S)_PROXY
# automatically; callers should not need to export proxy themselves.
# Default points at control-host 198.51.100.11 (not loopback; old .140 is dead).
# Runtime Host collect_worker_env / -e HTTP_PROXY=... overrides apply.
# General image may disable via RSI_DISABLE_PROXY=1; pack1 agent_cpu launch forbids it.
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    RSI_HARNESS=stub \
    RSI_WORKDIR=/workspace \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PATH="/opt/harness/bin:${PATH}" \
    HTTP_PROXY=http://198.51.100.11:17890 \
    HTTPS_PROXY=http://198.51.100.11:17890 \
    http_proxy=http://198.51.100.11:17890 \
    https_proxy=http://198.51.100.11:17890 \
    ALL_PROXY=socks5h://198.51.100.11:17891 \
    all_proxy=socks5h://198.51.100.11:17891 \
    NO_PROXY=127.0.0.1,localhost,::1,10.0.0.0/8,198.51.100.0/12,.example \
    no_proxy=127.0.0.1,localhost,::1,10.0.0.0/8,198.51.100.0/12,.example

RUN useradd --create-home --uid 10001 --shell /bin/bash rsi \
 && mkdir -p /workspace /opt/rsiplat /opt/harness/bin \
 && chown -R rsi:rsi /workspace /opt/rsiplat /opt/harness

WORKDIR /opt/rsiplat

COPY docker/agent-runner/wheels/ /opt/wheels/
RUN pip install --no-cache-dir --no-index --find-links=/opt/wheels rsiplat \
 && printf '%s\n' '#!/bin/sh' 'exec python -m rsiplat.runner.main "$@"' > /usr/local/bin/rsi-agent-runner \
 && chmod +x /usr/local/bin/rsi-agent-runner \
 && rm -rf /opt/wheels

COPY docker/agent-runner/entrypoint.sh /usr/local/bin/entrypoint.sh
RUN chmod +x /usr/local/bin/entrypoint.sh

# ---------- lean = :dev ----------
FROM base AS lean
USER rsi
WORKDIR /workspace
ENTRYPOINT ["/usr/local/bin/entrypoint.sh"]
CMD ["--health"]

# ---------- full: vendored native CLIs + DSH SDK (offline) ----------
FROM base AS full

USER root
COPY docker/agent-runner/vendor/bin/codex     /opt/harness/bin/codex
COPY docker/agent-runner/vendor/bin/opencode  /opt/harness/bin/opencode
COPY docker/agent-runner/vendor/bin/node      /opt/harness/bin/node
COPY docker/agent-runner/vendor/bin/pi        /opt/harness/bin/pi
# Codex sandbox (workspace-write) needs bubblewrap on PATH.
# MUST be Codex-bundled codex-resources/bwrap (same Codex version as vendor/bin/codex),
# NOT system /usr/bin/bwrap — Codex embeds expected sha256 and rejects mismatch
# (BWRAP_DIGEST_MISMATCH; approval=never cannot bypass). See bwrap.codex-digest.
COPY docker/agent-runner/vendor/bin/bwrap     /opt/harness/bin/bwrap
COPY docker/agent-runner/bwrap.codex-digest   /opt/harness/bin/bwrap.codex-digest
# vendor/pi/ includes node_modules/@earendil-works/{chord,pi-agent-core,pi-ai,pi-tui}
# (gitignored; prepare via docs bake checklist / rsi-full-vendor-sync.tgz).
COPY docker/agent-runner/vendor/pi/           /opt/harness/pi/
COPY docker/agent-runner/vendor/wheels/       /opt/wheels-dsh/

# Optional: vendor libatomic.so.1 for Pi/Node (see docs/AGENT_RUNNER_IMAGE.md).
# Place file at docker/agent-runner/vendor/lib/libatomic.so.1 before build.
COPY docker/agent-runner/vendor/lib/ /opt/harness/lib/
RUN chmod +x /opt/harness/bin/codex /opt/harness/bin/opencode \
             /opt/harness/bin/node /opt/harness/bin/pi /opt/harness/bin/bwrap \
 && expected="$(sed 's/^sha256://' /opt/harness/bin/bwrap.codex-digest | tr -d '[:space:]')" \
 && got="$(sha256sum /opt/harness/bin/bwrap | awk '{print $1}')" \
 && test -n "$expected" && test "$got" = "$expected" \
 && /opt/harness/bin/bwrap --version \
 && if [ -f /opt/harness/lib/libatomic.so.1 ]; then \
      ln -sf /opt/harness/lib/libatomic.so.1 /usr/local/lib/libatomic.so.1; \
      ldconfig || true; \
    fi \
 && test -d /opt/harness/pi/node_modules/@earendil-works/chord \
 && test -d /opt/harness/pi/node_modules/@earendil-works/pi-agent-core \
 && test -d /opt/harness/pi/node_modules/@earendil-works/pi-ai \
 && test -d /opt/harness/pi/node_modules/@earendil-works/pi-tui \
 && pip install --no-cache-dir --no-index --find-links=/opt/wheels-dsh \
        deepseek-harness-sdk deepseek-harness-runtime-bin \
 && rm -rf /opt/wheels-dsh \
 && chown -R rsi:rsi /opt/harness
ENV LD_LIBRARY_PATH="/opt/harness/lib:${LD_LIBRARY_PATH}"

USER root
WORKDIR /workspace
ENV RSI_HARNESS=stub
ENTRYPOINT ["/usr/local/bin/entrypoint.sh"]
CMD ["--health"]
