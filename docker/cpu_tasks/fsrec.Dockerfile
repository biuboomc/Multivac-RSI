# Few Shots records: the official verifiers are Python 3.12 standard library only
# (tomllib, exact Fraction arithmetic) and the agent runner is already built on
# python:3.12-slim, so nothing is added for them. These packages are for the
# candidate's own search; no apt is needed.
# Derived from the pinned agent runner so one image serves the Agent worker,
# its worker leases and the evaluator leases of this task:
#
#   sudo docker build -f docker/cpu_tasks/fsrec.Dockerfile \
#     --build-arg BASE=<registry>/rsiplat-agent-runner@sha256:<digest> \
#     --build-arg http_proxy=<proxy> --build-arg https_proxy=<proxy> \
#     -t <registry>/multivac-rsi-cpu-fsrec:<tag> docker/cpu_tasks
#
# Package mirrors are reached through the site proxy at build time only; the run
# itself has no network. The proxy is passed through docker's own predefined build
# arguments, which docker keeps out of the history it records, and never through an
# ARG of ours: the value of a build argument we declare is written into the image and
# travels to whoever pulls it. This file used to declare ARG PIP_PROXY and set it on
# the RUN line, on the belief that the runner image carried a proxy in its own ENV
# that would override the predefined arguments. Measured on 2026-11-22 against runner
# @sha256:63dddabe: it carries no such ENV, the five sibling task images build through
# the predefined arguments alone, and the image this file produced carried the proxy's
# address in its own metadata.
ARG BASE
FROM ${BASE}
USER root
RUN pip install --no-cache-dir numpy==2.2.6 scipy==1.15.3 networkx==3.4.2 python-sat==1.9.dev17 \
 && python3 -c "import numpy, scipy, networkx, pysat.solvers" \
 && python3 -c "import sys, tomllib, fractions; assert sys.version_info[:2] >= (3, 12), sys.version"
