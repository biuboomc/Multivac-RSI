# AISLE color-matching-safety: the stack upstream's own agent image installs.
#
# Upstream tasks/chemistry/color-matching-safety/environment/Dockerfile (commit
# ff377f3b92966383d262c957740f797bec5a6add) pip-installs exactly these three
# versions into the image the evaluated agent lives in, then seals that agent
# offline. Upstream's own solution/solve.py happens to be standard library
# only, so the reference never exercises the gap -- but an agent planning a
# constrained search under a forbidden CIEDE2000 band is the case these
# libraries are installed for, and ours had none of them.
#
# Derived from the pinned agent runner so one image serves the evaluated DSH
# sessions (an env lease on session.worker_image), the candidate solver and
# checker leases, and the worker leases the Agent requests:
#
#   sudo docker build -f docker/aisle_tasks/safety.Dockerfile \
#     --build-arg BASE=<registry>/multivac-rsi-agent-runner@sha256:<digest> \
#     --build-arg http_proxy=<proxy> --build-arg https_proxy=<proxy> \
#     -t <registry>/multivac-rsi-aisle-safety:<tag> docker/aisle_tasks
#
# The build proxy goes in as Docker's predefined proxy build args, which RUN
# sees in its environment but `docker history` does not record. A custom ARG
# such as the PIP_PROXY of docker/cpu_tasks/fsrec.Dockerfile is written into
# the image history in clear text: the first build of this image, on
# 2026-11-18, carried the site's proxy address that way and was rebuilt
# before it was pushed. The pinned runner sets no proxy in ENV (checked the
# same day), so nothing overrides these args. The proxy is used at build
# time only; the run has no network.
#
# After pushing, record the digest as the site value aisle_safety_image. If
# this image is ever also used for agent.worker.image, add its digest to
# SOLVER_BUILDS in tests/test_portable_agent_runner_image.py, which records
# which harness binaries a build holds; a digest nobody recorded is refused.
#
# Not installed here: the XGBoost lab simulator upstream trains at lab-image
# build time. That simulator is the lab service, which upstream's agent reaches
# only over HTTP and which this packaging keeps with the checker, never in an
# instance directory -- see the package's known_gameable_surface.
ARG BASE
FROM ${BASE}
USER root
RUN pip install --no-cache-dir numpy==2.2.6 scipy==1.15.3 scikit-learn==1.6.1 \
 && python3 -c "import numpy, scipy, sklearn"
