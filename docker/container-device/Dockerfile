# Unit image for the rjob-container device (docs/SCP_LAB_COMPUTE_PROFILE.md section 10).
#
# A privileged unit that runs nested containers and VMs: Docker (daemon and
# CLI), QEMU/KVM and libvirt tools baked in, so nothing is installed at run
# time. It also meets the rjob unit contract the platform relies on: bash,
# coreutils/tar/procps, and python3 >= 3.10 (the research process boundary, the
# credential probe, tar transfers and the platform runtime install).
#
#   sudo docker build --network=host -f docker/container-device/Dockerfile \
#     --build-arg BASE=<registry>/<ubuntu-22.04 image> \
#     --build-arg APT_MIRROR=<apt mirror URL for jammy, ending in /ubuntu/> \
#     -t <registry>/<project>/<repo>:<tag> docker/container-device
#
# Every deployment value is a build argument; the site profile then names the
# pushed image by digest (values.container_device_image).
ARG BASE
FROM ${BASE}

ARG APT_MIRROR
USER root
ENV DEBIAN_FRONTEND=noninteractive
RUN test -n "${APT_MIRROR}" \
 && . /etc/os-release \
 && printf 'deb %s %s main restricted universe multiverse\n' \
      "${APT_MIRROR}" "${VERSION_CODENAME}" "${APT_MIRROR}" "${VERSION_CODENAME}-updates" \
      "${APT_MIRROR}" "${VERSION_CODENAME}-security" > /etc/apt/sources.list \
 && rm -f /etc/apt/sources.list.d/*.list /etc/apt/sources.list.d/*.sources \
 && apt-get update \
 && apt-get install -y --no-install-recommends \
      docker.io qemu-kvm libvirt-daemon-system libvirt-clients bridge-utils \
      ca-certificates openssh-server \
      python3 bash coreutils tar procps iproute2 \
 && rm -rf /var/lib/apt/lists/* \
 && docker --version && dockerd --version && qemu-system-x86_64 --version \
 && python3 -c "import sys; assert sys.version_info >= (3, 10), sys.version"
