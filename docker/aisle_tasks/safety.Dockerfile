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
#     --build-arg BASE=<registry>/rsiplat-agent-runner@sha256:<digest> \
#     --build-arg PIP_PROXY=<proxy> \
#     -t <registry>/rsiplat-aisle-safety:<tag> docker/aisle_tasks
#
# PIP_PROXY, not the usual http_proxy build args: the runner image carries its
# own proxy in ENV, which overrides those, so the working proxy is set on the
# RUN line instead (as in docker/cpu_tasks/fsrec.Dockerfile). It applies at
# build time only and is not part of the image; the run has no network.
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
ARG PIP_PROXY=""
RUN http_proxy="$PIP_PROXY" https_proxy="$PIP_PROXY" HTTP_PROXY="$PIP_PROXY" HTTPS_PROXY="$PIP_PROXY" \
    ALL_PROXY="" all_proxy="" \
    pip install --no-cache-dir numpy==2.2.6 scipy==1.15.3 scikit-learn==1.6.1 \
 && python3 -c "import numpy, scipy, sklearn"
