# MIPLIB 2017 primal heuristics: HiGHS (highspy) for the baseline and for reading models in the checker.
# Derived from the pinned agent runner so one image serves the Agent worker,
# its worker leases and the evaluator leases of this task:
#
#   sudo docker build -f docker/cpu_tasks/mip17.Dockerfile \
#     --build-arg BASE=<registry>/multivac-rsi-agent-runner@sha256:<digest> \
#     --build-arg http_proxy=<proxy> --build-arg https_proxy=<proxy> \
#     -t <registry>/multivac-rsi-cpu-mip17:<tag> docker/cpu_tasks
#
# Package mirrors are reached through the site proxy at build time only; the
# run itself has no network.
ARG BASE
FROM ${BASE}
USER root
RUN pip install --no-cache-dir highspy==1.11.0 numpy==2.2.6 scipy==1.15.3 \
 && python3 -c "import highspy, numpy, scipy"
