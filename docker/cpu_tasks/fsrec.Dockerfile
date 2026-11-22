# Few Shots records: the official verifiers are Python 3.12 standard library only
# (tomllib, exact Fraction arithmetic) and the agent runner is already built on
# python:3.12-slim, so nothing is added for them. These packages are for the
# candidate's own search; no apt, which the runner image cannot reach at build time.
# Derived from the pinned agent runner so one image serves the Agent worker,
# its worker leases and the evaluator leases of this task:
#
#   sudo docker build -f docker/cpu_tasks/fsrec.Dockerfile \
#     --build-arg BASE=<registry>/multivac-rsi-agent-runner@sha256:<digest> \
#     --build-arg PIP_PROXY=<proxy> \
#     -t <registry>/multivac-rsi-cpu-fsrec:<tag> docker/cpu_tasks
#
# PIP_PROXY, not the usual http_proxy build args: the runner image carries its own
# proxy in ENV, which overrides those, so the working proxy is set on the RUN line
# instead. It applies at build time only and is not part of the image; the run has
# no network.
ARG BASE
FROM ${BASE}
USER root
ARG PIP_PROXY=""
RUN http_proxy="$PIP_PROXY" https_proxy="$PIP_PROXY" HTTP_PROXY="$PIP_PROXY" HTTPS_PROXY="$PIP_PROXY" \
    ALL_PROXY="" all_proxy="" \
    pip install --no-cache-dir numpy==2.2.6 scipy==1.15.3 networkx==3.4.2 python-sat==1.9.dev17 \
 && python3 -c "import numpy, scipy, networkx, pysat.solvers" \
 && python3 -c "import sys, tomllib, fractions; assert sys.version_info[:2] >= (3, 12), sys.version"
