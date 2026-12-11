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
#
# Build Route 3 (RoboCasa365 MuJoCo CPU Physics + SpatialRT Pure-CUDA + SmolVLA/LeRobot/PEFT):
#   docker build --target spatialrt-robocasa -t multivac-rsi/spatialrt-robocasa:0.2.0 docker/spatialrt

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

# ---------------------------------------------------------------------------
# Target 3: spatialrt-robocasa (Route 3 — RoboCasa365 MuJoCo CPU + SpatialRT + SmolVLA)
# ---------------------------------------------------------------------------
# Builds directly on spatialrt-nav3d so PyTorch CUDA, forward-compat libs,
# /opt/SpatialRT, and libspatialrt_cuda_multiarch.so share one verified CUDA stack.
FROM spatialrt-nav3d AS spatialrt-robocasa

# CRITICAL PURE-COMPUTE SAFETY: compute,utility ONLY (zero EGL/graphics/Xid 109).
ENV DEBIAN_FRONTEND=noninteractive \
    PIP_NO_CACHE_DIR=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility \
    SPATIALRT_CACHE_DIR=/opt/spatialrt_cache \
    MUJOCO_GL="" \
    PYOPENGL_PLATFORM=""

RUN rm -f /usr/share/glvnd/egl_vendor.d/10_nvidia.json /etc/glvnd/egl_vendor.d/10_nvidia.json \
 && python3 -m venv --system-site-packages /opt/robocasa-env \
 && /opt/robocasa-env/bin/python -c "import torch, torchvision; print(f'torch=={torch.__version__}\ntorchvision=={torchvision.__version__}')" > /opt/robocasa-env-constraints.txt \
 && /opt/robocasa-env/bin/pip install --upgrade pip \
 && /opt/robocasa-env/bin/pip install -c /opt/robocasa-env-constraints.txt \
      "lerobot[smolvla]==0.7.0" \
      "mujoco==3.3.1" \
      "peft>=0.15.0" \
      "numpy==2.2.5" \
      "numba==0.61.2" \
      "scipy==1.15.3" \
      "qpsolvers[quadprog]>=4.3.1" \
      "PyOpenGL>=3.1.7" \
      "glfw>=2.7.0" \
      "av<16.0.0,>=15.0.0" \
      opencv-python-headless Pillow pyyaml tqdm termcolor imageio imageio-ffmpeg \
      h5py lxml gymnasium pydantic numpydantic trimesh pandas pyarrow psutil \
 && /opt/robocasa-env/bin/python -c "import hashlib, pathlib; from spatialrt.ops.compiler import BIN_DIR, get_cuda_source_path; so = pathlib.Path('/opt/spatialrt_cache/libspatialrt_cuda_multiarch.so'); assert so.is_file(); BIN_DIR.mkdir(parents=True, exist_ok=True); dst = BIN_DIR / 'libspatialrt_cuda.so'; dst.unlink(missing_ok=True); dst.symlink_to(so); cu = get_cuda_source_path(); h = cu.with_name('splitspace_kernels.h'); sh = hashlib.sha256(cu.read_bytes() + (h.read_bytes() if h.exists() else b'')).hexdigest()[:12]; [((p := pathlib.Path('/opt/spatialrt_cache') / f'libspatialrt_cuda_{a}_{sh}.so').unlink(missing_ok=True), p.symlink_to(so)) for a in ('sm_80', 'sm_86', 'sm_89', 'sm_90')]"
