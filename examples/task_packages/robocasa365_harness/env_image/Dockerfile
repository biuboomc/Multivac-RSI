# Evaluation-unit image for RoboCasa365 on the rjob-gpu-render device: MuJoCo
# renders through EGL on the unit GPU, and the policy (LeRobot SmolVLA) runs on
# the same GPU. Upstream robocasa/robosuite code and the kitchen assets are not
# baked in; the unit mounts them from {site:rsi_root}/source/sources/robocasa365.
#
#   sudo docker build --network=host \
#     --build-arg BASE=<python:3.12-slim image, pinned by digest> \
#     --build-arg APT_MIRROR=<Debian mirror URL, ending in /> \
#     --build-arg PIP_INDEX=<PyPI simple index URL> \
#     --build-arg PIP_TRUSTED_HOST=<that index host, when it is plain http> \
#     -t <registry>/<project>/<repo>:<tag> \
#     examples/task_packages/robocasa365_harness/env_image
#
# Every deployment value is a build argument; the site profile then names the
# pushed image by digest (values.robocasa_env_image). LeRobot 0.7 needs
# Python >= 3.12, hence the Debian python base rather than Ubuntu 22.04.
ARG BASE
FROM ${BASE}

ARG APT_MIRROR
ARG PIP_INDEX
ARG PIP_TRUSTED_HOST=
USER root
ENV DEBIAN_FRONTEND=noninteractive PIP_NO_CACHE_DIR=1 PYTHONDONTWRITEBYTECODE=1
COPY requirements.txt /opt/robocasa-env-requirements.txt
COPY 10_nvidia.json /usr/share/glvnd/egl_vendor.d/10_nvidia.json
RUN test -n "${APT_MIRROR}" && test -n "${PIP_INDEX}" \
 && . /etc/os-release \
 && rm -f /etc/apt/sources.list.d/*.sources /etc/apt/sources.list.d/*.list \
 && printf 'deb %s %s main\ndeb %s %s-updates main\n' \
      "${APT_MIRROR}" "${VERSION_CODENAME}" "${APT_MIRROR}" "${VERSION_CODENAME}" > /etc/apt/sources.list \
 && apt-get update \
 && apt-get install -y --no-install-recommends \
      bash coreutils tar procps ca-certificates ffmpeg \
      libegl1 libgl1 libglvnd0 libgles2 libopengl0 libglib2.0-0 \
 && rm -rf /var/lib/apt/lists/* \
 && python3 -m venv /opt/robocasa-env \
 && PIP_TRUSTED_HOST="${PIP_TRUSTED_HOST}" /opt/robocasa-env/bin/pip install --index-url "${PIP_INDEX}" \
      -r /opt/robocasa-env-requirements.txt \
 && /opt/robocasa-env/bin/pip freeze > /opt/robocasa-env-freeze.txt
# The rjob unit contract wants python3 on the non-login PATH
# (/bin:/usr/bin:/sbin:/usr/sbin:/opt/ssh-static/bin); the python base keeps it
# in /usr/local/bin, so the first lease answered `python3: command not found`.
RUN ln -sf /usr/local/bin/python3 /usr/bin/python3
# The NVIDIA EGL vendor entry above names libEGL_nvidia.so.0, which the
# container runtime injects only when the unit asks for the graphics
# capability; rjob-gpu-render sets it at submit, and the image says so too.
ENV NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
