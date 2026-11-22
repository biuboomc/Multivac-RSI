# AISLE pka-estimation: the stack upstream's own agent image installs.
#
# Upstream tasks/chemistry/pka-estimation/environment/Dockerfile (commit
# ff377f3b92966383d262c957740f797bec5a6add) pip-installs exactly these four
# versions into the image the evaluated agent lives in, then seals that agent
# offline. Upstream's reference solution (solution/solve.py) opens the spectrum
# PNGs with PIL and digitises them with numpy, so without them the reference
# cannot even import -- and in aisle-pka-smoke-20261117e one evaluated session
# spent 57 of its 60 minutes writing a pure-Python PNG decoder instead.
#
# Derived from the pinned agent runner so one image serves the evaluated DSH
# sessions (an env lease on session.worker_image), the candidate solver and
# checker leases, and the worker leases the Agent requests:
#
#   sudo docker build -f docker/aisle_tasks/pka.Dockerfile \
#     --build-arg BASE=<registry>/multivac-rsi-agent-runner@sha256:<digest> \
#     --build-arg http_proxy=<proxy> --build-arg https_proxy=<proxy> \
#     -t <registry>/multivac-rsi-aisle-pka:<tag> docker/aisle_tasks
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
# After pushing, record the digest as the site value aisle_pka_image. If this
# image is ever also used for agent.worker.image, add its digest to
# SOLVER_BUILDS in tests/test_portable_agent_runner_image.py, which records
# which harness binaries a build holds; a digest nobody recorded is refused.
#
# matplotlib builds a font cache under $HOME/.config/matplotlib on first
# import. The runner creates a home for its rsi user, so no MPLCONFIGDIR is
# needed here.
ARG BASE
FROM ${BASE}
USER root
RUN pip install --no-cache-dir numpy==2.2.6 scipy==1.15.3 pillow==11.2.1 matplotlib==3.10.3 \
 && python3 -c "import numpy, scipy, PIL, matplotlib"
