# Public, reproducible pure-CUDA SpatialRT embodied simulation images.
#
# CRITICAL: Explicitly sets NVIDIA_DRIVER_CAPABILITIES=compute,utility ONLY
# (ZERO graphics/EGL/Vulkan/Xorg) so datacenter GPUs (A100/A800/H100/H200)
# never open graphics contexts or trigger NVIDIA Xid 109 errors.
#
# Build Route 1 (OpenFlyV2 / 3D Visual Navigation + WorldMutator):
#   docker build --target spatialrt-nav3d -t multivac-rsi/spatialrt-nav3d:0.1.0 docker/spatialrt
#
# Build Route 2 (Headless Isaac Lab 3.0 Newton/Warp Manipulation + SpatialRT):
#   docker build --target spatialrt-isaaclab -t multivac-rsi/spatialrt-isaaclab:3.0.0 docker/spatialrt

ARG PYTORCH_CUDA_BASE=pytorch/pytorch:2.6.0-cuda12.4-cudnn9-devel
ARG ISAACLAB_KITLESS_BASE=nvcr.io/nvidia/isaac-lab:3.0.0-kitless
ARG SPATIALRT_REPO=https://github.com/xkqin/SpatialRT.git
ARG SPATIALRT_REF=main
ARG CUDA_ARCH_LIST="80;86;89;90"

# ---------------------------------------------------------------------------
# Target 1: spatialrt-nav3d (Route 1 — lightweight pure-CUDA 3D visual nav)
# ---------------------------------------------------------------------------
FROM ${PYTORCH_CUDA_BASE} AS spatialrt-nav3d

ARG SPATIALRT_REPO
ARG SPATIALRT_REF
ARG CUDA_ARCH_LIST

ENV DEBIAN_FRONTEND=noninteractive \
    PIP_NO_CACHE_DIR=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility \
    SPATIALRT_CACHE_DIR=/opt/spatialrt_cache

RUN apt-get update \
 && apt-get install -y --no-install-recommends git ca-certificates build-essential \
 && rm -rf /var/lib/apt/lists/* \
 && git clone --depth 1 --branch "${SPATIALRT_REF}" "${SPATIALRT_REPO}" /opt/SpatialRT \
 && pip install --no-build-isolation --no-deps /opt/SpatialRT \
 && pip install numpy scipy \
 && mkdir -p /opt/spatialrt_cache \
 && nvcc -O3 --use_fast_math -shared -Xcompiler -fPIC \
      -gencode arch=compute_80,code=sm_80 \
      -gencode arch=compute_86,code=sm_86 \
      -gencode arch=compute_89,code=sm_89 \
      -gencode arch=compute_90,code=sm_90 \
      -DSPATIALRT_EXPORTS=1 \
      -I/opt/SpatialRT/csrc \
      /opt/SpatialRT/csrc/splitspace_kernels.cu \
      -o /opt/spatialrt_cache/libspatialrt_cuda_multiarch.so

# ---------------------------------------------------------------------------
# Target 2: spatialrt-isaaclab (Route 2 — headless Isaac Lab 3.0 Newton/Warp)
# ---------------------------------------------------------------------------
FROM ${ISAACLAB_KITLESS_BASE} AS spatialrt-isaaclab

ARG SPATIALRT_REPO
ARG SPATIALRT_REF

ENV DEBIAN_FRONTEND=noninteractive \
    PIP_NO_CACHE_DIR=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility \
    SPATIALRT_CACHE_DIR=/opt/spatialrt_cache

RUN apt-get update \
 && apt-get install -y --no-install-recommends git ca-certificates \
 && rm -rf /var/lib/apt/lists/* \
 && git clone --depth 1 --branch "${SPATIALRT_REF}" "${SPATIALRT_REPO}" /opt/SpatialRT \
 && pip install --no-build-isolation --no-deps /opt/SpatialRT \
 && mkdir -p /opt/spatialrt_cache
