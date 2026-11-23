# ROADEF/EURO 2026 segment routing: Python graph tools and a C++ toolchain for solvers; the static checker binary ships in the source.
# Derived from the pinned agent runner so one image serves the Agent worker,
# its worker leases and the evaluator leases of this task:
#
#   sudo docker build -f docker/cpu_tasks/tasr26.Dockerfile \
#     --build-arg BASE=<registry>/rsiplat-agent-runner@sha256:<digest> \
#     --build-arg http_proxy=<proxy> --build-arg https_proxy=<proxy> \
#     -t <registry>/multivac-rsi-cpu-tasr26:<tag> docker/cpu_tasks
#
# Package mirrors are reached through the site proxy at build time only; the
# run itself has no network.
#
# The command above is the whole story for anybody building this image, and it is
# unchanged. OFFLINE=1 adds a second path for one deployment only, whose proxy
# could not deliver this image's apt archives: three builds died because a large
# archive fetch failed, apt retried it, and the retry drove the builder past a
# 3 GiB memory cap -- on a different package each time, so it is any large
# archive and not one package. There the archives are fetched one URL at a time,
# each checked against the size and hash apt itself declared, and left in
# docker/cpu_tasks/offline-packages; this branch installs from that directory
# and runs no apt at all:
#
#   sudo docker build -f docker/cpu_tasks/tasr26.Dockerfile \
#     --build-arg BASE=<registry>/rsiplat-agent-runner@sha256:<digest> \
#     --build-arg http_proxy=<proxy> --build-arg https_proxy=<proxy> \
#     --build-arg OFFLINE=1 \
#     -t <registry>/multivac-rsi-cpu-tasr26:<tag> docker/cpu_tasks
#
# It covers apt and nothing else, and still passes the proxy, because pip is
# still reached over the network on both paths. The fault that was measured is in
# apt's archive fetch; what pip does through that proxy has not been measured, and
# a requirement to supply wheels offline would be fixing a fault nobody has seen.
# If pip turns out to fail the same way, that is a second measurement and a second
# branch, not a guess made here.
#
# offline-packages holds nothing but its README in the repository, because docker
# cannot make a COPY conditional: the directory has to be there for every build.
# So a build that does not set OFFLINE behaves exactly as it did before this
# branch existed, and the branch refuses rather than build an image without a
# compiler when it finds the directory empty. See docs/CPU_SOLVER_TASKS.md.
ARG BASE
FROM ${BASE}
USER root
ARG OFFLINE=0
COPY offline-packages /offline-packages
RUN set -eu \
 && if [ "$OFFLINE" = 1 ]; then \
        ls /offline-packages/*.deb >/dev/null 2>&1 \
          || { echo "OFFLINE=1 but offline-packages holds no .deb"; exit 9; }; \
        dpkg -i /offline-packages/*.deb; \
    else \
        apt-get update; \
        apt-get install -y --no-install-recommends g++ make; \
        rm -rf /var/lib/apt/lists/*; \
    fi \
 && pip install --no-cache-dir numpy==2.2.6 networkx==3.4.2 \
 && rm -rf /offline-packages \
 && g++ --version >/dev/null && make --version >/dev/null \
 && python3 -c "import numpy, networkx"
