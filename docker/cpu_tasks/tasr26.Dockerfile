# ROADEF/EURO 2026 segment routing: Python graph tools and a C++ toolchain for solvers; the static checker binary ships in the source.
# Derived from the pinned agent runner so one image serves the Agent worker,
# its worker leases and the evaluator leases of this task:
#
#   sudo docker build -f docker/cpu_tasks/tasr26.Dockerfile \
#     --build-arg BASE=<registry>/multivac-rsi-agent-runner@sha256:<digest> \
#     --build-arg http_proxy=<proxy> --build-arg https_proxy=<proxy> \
#     -t <registry>/multivac-rsi-cpu-tasr26:<tag> docker/cpu_tasks
#
# Package mirrors are reached through the site proxy at build time only; the
# run itself has no network.
ARG BASE
FROM ${BASE}
USER root
RUN apt-get update \
 && apt-get install -y --no-install-recommends g++ make \
 && rm -rf /var/lib/apt/lists/* \
 && pip install --no-cache-dir numpy==2.2.6 networkx==3.4.2 \
 && g++ --version >/dev/null && python3 -c "import numpy, networkx"
