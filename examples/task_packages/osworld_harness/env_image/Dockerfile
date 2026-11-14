# Loop image for the OSWorld evaluator: the Python side of upstream DesktopEnv
# (setup controller, action controller and every evaluator), run in a nested
# container on the evaluator's container device next to the VM container.
# Upstream code is not baked in; the evaluator copies the pinned desktop_env/
# tree and its own loop into each container it starts.
#
#   docker build --network=host \
#     --build-arg BASE=<registry>/<ubuntu-22.04 image> \
#     --build-arg APT_MIRROR=<apt mirror URL for jammy, ending in /ubuntu/> \
#     --build-arg PIP_INDEX=<PyPI simple index URL> \
#     --build-arg PIP_TRUSTED_HOST=<that index's host, when it is plain http> \
#     --build-arg TORCH_CPU_LINKS=<find-links page holding the torch CPU wheels> \
#     -t <registry>/<project>/<repo>:<tag> \
#     examples/task_packages/osworld_harness/env_image
#
# Every deployment value is a build argument; the site profile then names the
# pushed image by digest (values.osworld_env_image).
ARG BASE
FROM ${BASE}

ARG APT_MIRROR
ARG PIP_INDEX
ARG TORCH_CPU_LINKS
ARG PIP_TRUSTED_HOST=
USER root
ENV DEBIAN_FRONTEND=noninteractive PIP_NO_CACHE_DIR=1 PYTHONDONTWRITEBYTECODE=1
COPY requirements.txt /opt/osworld-env-requirements.txt
RUN test -n "${APT_MIRROR}" && test -n "${PIP_INDEX}" && test -n "${TORCH_CPU_LINKS}" \
 && . /etc/os-release \
 && printf 'deb %s %s main restricted universe multiverse\n' \
      "${APT_MIRROR}" "${VERSION_CODENAME}" "${APT_MIRROR}" "${VERSION_CODENAME}-updates" \
      "${APT_MIRROR}" "${VERSION_CODENAME}-security" > /etc/apt/sources.list \
 && rm -f /etc/apt/sources.list.d/*.list /etc/apt/sources.list.d/*.sources \
 && apt-get update \
 && apt-get install -y --no-install-recommends \
      python3 python3-venv python3-pip ca-certificates bash coreutils tar \
      libsndfile1 ffmpeg libchromaprint-tools libglib2.0-0 \
 && rm -rf /var/lib/apt/lists/* \
 && python3 -m venv /opt/osworld-env \
 && export PIP_TRUSTED_HOST="${PIP_TRUSTED_HOST}" \
 && /opt/osworld-env/bin/pip install --index-url "${PIP_INDEX}" --upgrade pip \
 && /opt/osworld-env/bin/pip install --index-url "${PIP_INDEX}" --find-links "${TORCH_CPU_LINKS}" \
      "torch==2.5.1+cpu" "torchvision==0.20.1+cpu" \
 && /opt/osworld-env/bin/pip install --index-url "${PIP_INDEX}" --find-links "${TORCH_CPU_LINKS}" \
      "torch==2.5.1+cpu" "torchvision==0.20.1+cpu" -r /opt/osworld-env-requirements.txt \
 && /opt/osworld-env/bin/python -c "import gymnasium, easyocr, librosa, playwright, skimage, cv2, torch; assert not torch.cuda.is_available()"
ENV PATH=/opt/osworld-env/bin:${PATH}
