# RSI Agent Runner — lean (:dev) or multi-harness (:full).
# Build:
#   docker build -f docker/agent-runner/Dockerfile --target lean -t rsiplat-agent-runner:dev .
#   docker build -f docker/agent-runner/Dockerfile --target full -t rsiplat-agent-runner:full .
# Offline for rsiplat: put wheels under docker/agent-runner/wheels/ first.
# :full needs network at build time to pull Node / npm packages and deepseek-harness-sdk.

ARG NODE_VERSION=22

# ---------- base: python + rsiplat ----------
FROM python:3.12-slim AS base

LABEL org.opencontainers.image.title="rsiplat-agent-runner"
LABEL org.opencontainers.image.description="Pluggable open-source harness runner for rsi-platform"

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    RSI_HARNESS=stub \
    RSI_WORKDIR=/workspace \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PATH="/opt/harness/bin:${PATH}"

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

# ---------- lean = current :dev ----------
FROM base AS lean
USER rsi
WORKDIR /workspace
ENTRYPOINT ["/usr/local/bin/entrypoint.sh"]
CMD ["--health"]

# ---------- full: Node CLIs + DSH SDK ----------
FROM base AS full

USER root
RUN apt-get update \
 && apt-get install -y --no-install-recommends curl ca-certificates gnupg \
 && curl -fsSL https://deb.nodesource.com/setup_${NODE_VERSION}.x | bash - \
 && apt-get install -y --no-install-recommends nodejs \
 && rm -rf /var/lib/apt/lists/*

# Global npm CLIs into /opt/harness (shared PATH).
# Packages may change names; keep install best-effort with clear markers.
RUN npm install -g @openai/codex \
 && ln -sf "$(npm root -g)/@openai/codex/bin/codex.js" /opt/harness/bin/codex 2>/dev/null \
 || ln -sf "$(command -v codex)" /opt/harness/bin/codex \
 && npm install -g opencode-ai \
 && (command -v opencode >/dev/null && ln -sf "$(command -v opencode)" /opt/harness/bin/opencode \
     || command -v opencode-ai >/dev/null && ln -sf "$(command -v opencode-ai)" /opt/harness/bin/opencode) \
 && npm install -g @earendil-works/pi-coding-agent \
 && (command -v pi >/dev/null && ln -sf "$(command -v pi)" /opt/harness/bin/pi \
     || true) \
 && npm cache clean --force \
 && chown -R rsi:rsi /opt/harness

# DeepSeek Harness Python SDK (+ bundled runtime wheel when available).
RUN pip install --no-cache-dir "deepseek-harness-sdk" \
 || pip install --no-cache-dir "deepseek-harness-sdk==0.1.2rc1" \
 || echo "WARN: deepseek-harness-sdk not installable; dsh surface still works"

USER rsi
WORKDIR /workspace
ENV RSI_HARNESS=stub
ENTRYPOINT ["/usr/local/bin/entrypoint.sh"]
CMD ["--health"]
