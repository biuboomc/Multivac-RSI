# RSI Agent Runner image — isolated work-container runtime.
# Selects an open-source harness via RSI_HARNESS (default: stub).
# Installs from a prebuilt wheel (no PyPI at build time).
# Does NOT mount the host Docker socket. No secrets baked in.

FROM python:3.12-slim

LABEL org.opencontainers.image.title="rsiplat-agent-runner"
LABEL org.opencontainers.image.description="Pluggable open-source harness runner for rsi-platform"

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    RSI_HARNESS=stub \
    RSI_WORKDIR=/workspace \
    PIP_DISABLE_PIP_VERSION_CHECK=1

RUN useradd --create-home --uid 10001 --shell /bin/bash rsi \
 && mkdir -p /workspace /opt/rsiplat \
 && chown -R rsi:rsi /workspace /opt/rsiplat

WORKDIR /opt/rsiplat

# Prebuilt wheel + thin installer (no network required for rsiplat itself).
COPY docker/agent-runner/wheels/ /opt/wheels/
RUN pip install --no-cache-dir --no-index --find-links=/opt/wheels rsiplat \
 && printf '%s\n' '#!/bin/sh' 'exec python -m rsiplat.runner.main "$@"' > /usr/local/bin/rsi-agent-runner \
 && chmod +x /usr/local/bin/rsi-agent-runner \
 && rm -rf /opt/wheels

COPY docker/agent-runner/entrypoint.sh /usr/local/bin/entrypoint.sh
RUN chmod +x /usr/local/bin/entrypoint.sh

USER rsi
WORKDIR /workspace

ENTRYPOINT ["/usr/local/bin/entrypoint.sh"]
CMD ["--health"]
