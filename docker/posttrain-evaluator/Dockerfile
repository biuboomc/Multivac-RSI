FROM nvidia/cuda:12.9.1-cudnn-devel-ubuntu22.04

ARG RSI_HTTP_PROXY=
ENV DEBIAN_FRONTEND=noninteractive \
    HTTP_PROXY=${RSI_HTTP_PROXY} \
    HTTPS_PROXY=${RSI_HTTP_PROXY} \
    http_proxy=${RSI_HTTP_PROXY} \
    https_proxy=${RSI_HTTP_PROXY} \
    PATH=/opt/venv/bin:/root/.local/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    NO_PROXY=localhost,127.0.0.1 \
    no_proxy=localhost,127.0.0.1

COPY requirements-direct.txt /opt/requirements-direct.txt

RUN chmod 1777 /tmp \
 && apt-get update \
 && apt-get install -y --no-install-recommends python3-dev git wget curl build-essential \
 && rm -rf /var/lib/apt/lists/*

RUN curl -fsSL https://deb.nodesource.com/setup_22.x | bash - \
 && apt-get update \
 && apt-get install -y --no-install-recommends nodejs \
 && npm install -g @openai/codex@0.137.0 \
 && rm -rf /var/lib/apt/lists/*

RUN curl -LsSf https://astral.sh/uv/install.sh | sh \
 && uv python install 3.12 \
 && uv venv --python 3.12 /opt/venv

RUN uv pip install --python /opt/venv/bin/python --index-url https://pypi.org/simple --no-cache vllm==0.11.0

RUN uv pip install --python /opt/venv/bin/python --index-url https://pypi.org/simple --no-cache -r /opt/requirements-direct.txt \
 && uv pip install --python /opt/venv/bin/python --index-url https://pypi.org/simple --no-cache flash-attn==2.8.3 --no-build-isolation

RUN git clone https://github.com/UKGovernmentBEIS/inspect_evals.git /opt/inspect_evals \
 && git -C /opt/inspect_evals checkout 06001a83e6d7c709c2ede0570dce7f1031a0bad8 \
 && uv pip install --python /opt/venv/bin/python --index-url https://pypi.org/simple --no-cache /opt/inspect_evals \
 && rm -rf /root/.cache /opt/inspect_evals/.git

WORKDIR /opt/PostTrainBench
ENTRYPOINT ["/opt/venv/bin/python"]
