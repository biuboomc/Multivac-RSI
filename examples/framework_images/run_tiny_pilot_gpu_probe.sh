#!/usr/bin/env bash
set -u

export LD_LIBRARY_PATH="/usr/local/nvidia/lib64:/usr/local/nvidia/lib:${LD_LIBRARY_PATH:-}"
export USER=account
export HOME=/mnt/shared-storage-user/account/rsi/runs/framework-trio-smoke-20261012-01

/usr/local/nvidia/bin/nvidia-smi || nvidia-smi || true
/usr/bin/python3 -c 'import torch; print("torch=" + torch.__version__); print("torch_cuda=" + str(torch.version.cuda)); print("device_count=" + str(torch.cuda.device_count())); print("is_available=" + str(torch.cuda.is_available())); torch.cuda.init()'
