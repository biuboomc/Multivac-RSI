# RSI Agent Runner — lean (:dev) or multi-harness (:full).
#
#   docker build -f docker/agent-runner/Dockerfile --target lean        -t multivac-rsi-agent-runner:dev .
#   docker build -f docker/agent-runner/Dockerfile --target pi          -t multivac-rsi-agent-runner:pi .
#   docker build -f docker/agent-runner/Dockerfile --target codex       -t multivac-rsi-agent-runner:codex .
#   docker build -f docker/agent-runner/Dockerfile --target opencode    -t multivac-rsi-agent-runner:opencode .
#   docker build -f docker/agent-runner/Dockerfile --target claude-code -t multivac-rsi-agent-runner:claude-code .
#   docker build -f docker/agent-runner/Dockerfile --target dsh         -t multivac-rsi-agent-runner:dsh .
#   docker build -f docker/agent-runner/Dockerfile --target full-online -t multivac-rsi-agent-runner:full-online .
#   docker build -f docker/agent-runner/Dockerfile --target full        -t multivac-rsi-agent-runner:full .
#
# multivac_rsi always installs from docker/agent-runner/wheels/ (offline).
# :full additionally COPY docker/agent-runner/vendor/{bin,pi,wheels}/ which
# must be prepared on a networked machine (see docs/AGENT_RUNNER_IMAGE.md).
# No apt/npm at build time — control-host typically cannot reach Debian/npm.
#
# :full holds a binary for every engine in BUILTIN_ENGINES, claude-code
# included, so selecting a harness no longer also selects an image. Carrying
# claude does not permit it: it is not open source, and require_open_source
# (src/multivac_rsi/runner/harness.py) refuses the engine unless the operator's
# RSI_ACCEPTED_PROPRIETARY_HARNESSES names it. Image and permission stay
# separate — this build makes the engine startable, not allowed.

FROM python:3.12-slim AS base

LABEL org.opencontainers.image.title="multivac-rsi-agent-runner"
LABEL org.opencontainers.image.description="Pluggable open-source harness runner for Multivac-RSI"
# Stamp Host tip sha at rebuild (override: --build-arg RSI_TIP_SHA=$(git rev-parse --short HEAD))
ARG RSI_TIP_SHA=unknown
LABEL rsi.tip_sha=$RSI_TIP_SHA

# Proxy and physical network settings are supplied by run configuration.
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    RSI_HARNESS=dsh \
    RSI_WORKDIR=/workspace \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PATH="/opt/harness/bin:${PATH}"

RUN useradd --create-home --uid 10001 --shell /bin/bash rsi \
 && mkdir -p /workspace /opt/multivac-rsi /opt/harness/bin \
 && chown -R rsi:rsi /workspace /opt/multivac-rsi /opt/harness \
 && chmod 0777 /workspace

WORKDIR /opt/multivac-rsi

COPY docker/agent-runner/wheels/ /opt/wheels/
RUN pip install --no-cache-dir --no-index --find-links=/opt/wheels multivac-rsi \
 && printf '%s\n' '#!/bin/sh' 'exec python -m multivac_rsi.runner.main "$@"' > /usr/local/bin/rsi-agent-runner \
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

# ---------- node-base: shared multi-arch (linux/amd64, linux/arm64) Node.js runtime ----------
# Honors Docker predefined proxy build args (--build-arg http_proxy=... --build-arg https_proxy=...).
FROM base AS node-base

ARG TARGETARCH
ARG NODE_VERSION=v26.8.2

USER root
RUN apt-get update \
 && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
      ca-certificates \
      curl \
      git \
      libatomic1 \
      xz-utils \
 && rm -rf /var/lib/apt/lists/* \
 && arch="${TARGETARCH:-$(uname -m)}" \
 && case "${arch}" in \
      amd64|x86_64)  node_arch="linux-x64" ;; \
      arm64|aarch64) node_arch="linux-arm64" ;; \
      *) echo "unsupported architecture: ${arch}" >&2; exit 1 ;; \
    esac \
 && curl -fsSL "https://nodejs.org/dist/${NODE_VERSION}/node-${NODE_VERSION}-${node_arch}.tar.xz" -o /tmp/node.tar.xz \
 && mkdir -p /opt/node \
 && tar -xJf /tmp/node.tar.xz --strip-components=1 -C /opt/node \
 && rm -f /tmp/node.tar.xz \
 && ln -sf /opt/node/bin/node /opt/harness/bin/node \
 && ln -sf /opt/node/bin/npm  /opt/harness/bin/npm \
 && ln -sf /opt/node/bin/npx  /opt/harness/bin/npx \
 && /opt/harness/bin/node --version

# ---------- 1/5 pi (multi-arch: linux/amd64, linux/arm64) ----------
FROM node-base AS pi

ARG PI_VERSION=0.85.1

USER root
RUN mkdir -p /opt/harness/pi \
 && /opt/harness/bin/npm install --prefix /opt/harness/pi --no-audit --no-fund --omit=dev \
      "@earendil-works/pi-coding-agent@${PI_VERSION}" \
      "@earendil-works/chord@${PI_VERSION}" \
      "@earendil-works/pi-agent-core@${PI_VERSION}" \
      "@earendil-works/pi-ai@${PI_VERSION}" \
      "@earendil-works/pi-tui@${PI_VERSION}" \
 && /opt/harness/bin/npm cache clean --force \
 && printf '%s\n' '#!/bin/sh' 'exec /opt/harness/bin/node /opt/harness/pi/node_modules/@earendil-works/pi-coding-agent/dist/bundle/cli.js "$@"' > /opt/harness/bin/pi \
 && chmod +x /opt/harness/bin/pi \
 && /opt/harness/bin/pi --version \
 && chown -R rsi:rsi /opt/harness

USER root
WORKDIR /workspace
ENV RSI_HARNESS=pi
ENTRYPOINT ["/usr/local/bin/entrypoint.sh"]
CMD ["--health"]

# Backward-compatible alias for --target oss-pi
FROM pi AS oss-pi

# ---------- 2/5 codex (multi-arch: linux/amd64, linux/arm64) ----------
FROM node-base AS codex

ARG CODEX_VERSION=latest

USER root
RUN mkdir -p /opt/harness/codex \
 && /opt/harness/bin/npm install --prefix /opt/harness/codex --no-audit --no-fund --omit=dev \
      "@openai/codex@${CODEX_VERSION}" \
 && /opt/harness/bin/npm cache clean --force \
 && ln -sf /opt/harness/codex/node_modules/.bin/codex /opt/harness/bin/codex \
 && bwrap_bin="$(find /opt/harness/codex/node_modules -type f -path '*/codex-resources/bwrap' | head -n 1 || true)" \
 && if [ -n "${bwrap_bin}" ]; then \
      chmod +x "${bwrap_bin}"; \
      ln -sf "${bwrap_bin}" /opt/harness/bin/bwrap; \
      /opt/harness/bin/bwrap --version; \
    fi \
 && /opt/harness/bin/codex --version \
 && chown -R rsi:rsi /opt/harness

USER root
WORKDIR /workspace
ENV RSI_HARNESS=codex
ENTRYPOINT ["/usr/local/bin/entrypoint.sh"]
CMD ["--health"]

# ---------- 3/5 opencode (multi-arch: linux/amd64, linux/arm64) ----------
FROM node-base AS opencode

ARG OPENCODE_VERSION=latest

USER root
RUN mkdir -p /opt/harness/opencode \
 && /opt/harness/bin/npm install --prefix /opt/harness/opencode --no-audit --no-fund --omit=dev \
      "opencode-ai@${OPENCODE_VERSION}" \
 && /opt/harness/bin/npm cache clean --force \
 && if [ -x /opt/harness/opencode/node_modules/.bin/opencode ]; then \
      ln -sf /opt/harness/opencode/node_modules/.bin/opencode /opt/harness/bin/opencode; \
    elif [ -x /opt/harness/opencode/node_modules/.bin/opencode-ai ]; then \
      ln -sf /opt/harness/opencode/node_modules/.bin/opencode-ai /opt/harness/bin/opencode; \
    else \
      echo "opencode binary not found after npm install" >&2; exit 1; \
    fi \
 && /opt/harness/bin/opencode --version \
 && chown -R rsi:rsi /opt/harness

USER root
WORKDIR /workspace
ENV RSI_HARNESS=opencode
ENTRYPOINT ["/usr/local/bin/entrypoint.sh"]
CMD ["--health"]

# ---------- 4/5 claude-code (multi-arch: linux/amd64, linux/arm64) ----------
# Carrying claude does not permit it: require_open_source still refuses the engine
# unless the operator's RSI_ACCEPTED_PROPRIETARY_HARNESSES names claude-code.
FROM node-base AS claude-code

ARG CLAUDE_CODE_NPM_VERSION=latest

USER root
RUN mkdir -p /opt/harness/claude-code \
 && /opt/harness/bin/npm install --prefix /opt/harness/claude-code --no-audit --no-fund --omit=dev \
      "@anthropic-ai/claude-code@${CLAUDE_CODE_NPM_VERSION}" \
 && /opt/harness/bin/npm cache clean --force \
 && ln -sf /opt/harness/claude-code/node_modules/.bin/claude /opt/harness/bin/claude \
 && DISABLE_AUTOUPDATER=1 /opt/harness/bin/claude --version \
 && chown -R rsi:rsi /opt/harness

USER root
WORKDIR /workspace
ENV RSI_HARNESS=claude-code
ENTRYPOINT ["/usr/local/bin/entrypoint.sh"]
CMD ["--health"]

# ---------- 5/5 dsh (multi-arch: linux/amd64, linux/arm64 via PyPI wheels) ----------
FROM base AS dsh

ARG DSH_VERSION=

USER root
RUN if [ -n "${DSH_VERSION}" ]; then \
      pip install --no-cache-dir "deepseek-harness-sdk==${DSH_VERSION}" deepseek-harness-runtime-bin; \
    else \
      pip install --no-cache-dir deepseek-harness-sdk deepseek-harness-runtime-bin; \
    fi \
 && python -c "import deepseek_harness" \
 && chown -R rsi:rsi /opt/harness

USER root
WORKDIR /workspace
ENV RSI_HARNESS=dsh
ENTRYPOINT ["/usr/local/bin/entrypoint.sh"]
CMD ["--health"]

# ---------- full-online: all 5 harnesses (multi-arch: linux/amd64, linux/arm64, no offline vendor pack) ----------
FROM node-base AS full-online

ARG DSH_VERSION=

USER root
COPY --from=pi          /opt/harness/pi          /opt/harness/pi
COPY --from=pi          /opt/harness/bin/pi      /opt/harness/bin/pi
COPY --from=codex       /opt/harness/codex       /opt/harness/codex
COPY --from=opencode    /opt/harness/opencode    /opt/harness/opencode
COPY --from=claude-code /opt/harness/claude-code /opt/harness/claude-code

RUN ln -sf /opt/harness/codex/node_modules/.bin/codex /opt/harness/bin/codex \
 && bwrap_bin="$(find /opt/harness/codex/node_modules -type f -path '*/codex-resources/bwrap' | head -n 1 || true)" \
 && if [ -n "${bwrap_bin}" ]; then \
      chmod +x "${bwrap_bin}"; \
      ln -sf "${bwrap_bin}" /opt/harness/bin/bwrap; \
      /opt/harness/bin/bwrap --version; \
    fi \
 && if [ -x /opt/harness/opencode/node_modules/.bin/opencode ]; then \
      ln -sf /opt/harness/opencode/node_modules/.bin/opencode /opt/harness/bin/opencode; \
    else \
      ln -sf /opt/harness/opencode/node_modules/.bin/opencode-ai /opt/harness/bin/opencode; \
    fi \
 && ln -sf /opt/harness/claude-code/node_modules/.bin/claude /opt/harness/bin/claude \
 && if [ -n "${DSH_VERSION}" ]; then \
      pip install --no-cache-dir "deepseek-harness-sdk==${DSH_VERSION}" deepseek-harness-runtime-bin; \
    else \
      pip install --no-cache-dir deepseek-harness-sdk deepseek-harness-runtime-bin; \
    fi \
 && /opt/harness/bin/pi --version \
 && /opt/harness/bin/codex --version \
 && /opt/harness/bin/opencode --version \
 && DISABLE_AUTOUPDATER=1 /opt/harness/bin/claude --version \
 && python -c "import deepseek_harness" \
 && chown -R rsi:rsi /opt/harness

USER root
WORKDIR /workspace
ENV RSI_HARNESS=dsh
ENTRYPOINT ["/usr/local/bin/entrypoint.sh"]
CMD ["--health"]

# ---------- full: vendored native CLIs + DSH SDK (offline) ----------
FROM base AS full

# The Claude Code CLI build vendored at vendor/bin/claude, asserted below.
# No default on purpose: the assertion is `grep -F`, which an empty value
# satisfies against any output, so the build requires the version be stated.
ARG CLAUDE_CODE_VERSION

USER root
COPY docker/agent-runner/vendor/bin/claude    /opt/harness/bin/claude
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
RUN chmod +x /opt/harness/bin/claude /opt/harness/bin/codex /opt/harness/bin/opencode \
             /opt/harness/bin/node /opt/harness/bin/pi /opt/harness/bin/bwrap \
 && test -n "${CLAUDE_CODE_VERSION}" \
 && DISABLE_AUTOUPDATER=1 /opt/harness/bin/claude --version | grep -F "${CLAUDE_CODE_VERSION}" \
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
LABEL org.multivac-rsi.claude-code.version="${CLAUDE_CODE_VERSION}"

USER root
WORKDIR /workspace
ENV RSI_HARNESS=dsh
ENTRYPOINT ["/usr/local/bin/entrypoint.sh"]
CMD ["--health"]
