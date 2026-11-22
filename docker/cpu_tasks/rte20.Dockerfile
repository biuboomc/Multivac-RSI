# ROADEF/EURO 2020 RTE maintenance planning: the official checker needs numpy.
# Derived from the pinned agent runner so one image serves the Agent worker,
# its worker leases and the evaluator leases of this task:
#
#   sudo docker build -f docker/cpu_tasks/rte20.Dockerfile \
#     --build-arg BASE=<registry>/multivac-rsi-agent-runner@sha256:<digest> \
#     --build-arg http_proxy=<proxy> --build-arg https_proxy=<proxy> \
#     -t <registry>/multivac-rsi-cpu-rte20:<tag> docker/cpu_tasks
#
# Package mirrors are reached through the site proxy at build time only; the
# run itself has no network.
ARG BASE
FROM ${BASE}
USER root
RUN pip install --no-cache-dir numpy==2.2.6 \
 && python3 -c "import numpy"
