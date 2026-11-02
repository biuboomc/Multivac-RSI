#!/usr/bin/env python3
# Reused, not rewritten. Every line below the header is byte-for-byte the
# operator's own scripts/gpu_keepalive.py from the pjlab-gpu-keepalive skill,
# which is where the knobs KEEPALIVE_TARGET_GIB, KEEPALIVE_MATMUL_N,
# KEEPALIVE_SLEEP and KEEPALIVE_CHUNK_MIB and the setting that worked on 4-GPU
# Qwen3-14B SFT workers come from. scripts/gpu_power_keepalive.py is the trigger
# that decides when to start this and with which knobs; this file is the load.
import os
import time

import torch
import torch.multiprocessing as mp


TARGET_GIB = float(os.environ.get("KEEPALIVE_TARGET_GIB", "120"))
CHUNK_MIB = int(os.environ.get("KEEPALIVE_CHUNK_MIB", "512"))
MATMUL_N = int(os.environ.get("KEEPALIVE_MATMUL_N", "8192"))
SLEEP = float(os.environ.get("KEEPALIVE_SLEEP", "0.0"))


def worker(rank: int):
    torch.cuda.set_device(rank)
    name = torch.cuda.get_device_name(rank)
    props = torch.cuda.get_device_properties(rank)
    total_gib = props.total_memory / (1024**3)
    target_gib = min(TARGET_GIB, max(1.0, total_gib - 18.0))
    chunk_elems = CHUNK_MIB * 1024 * 1024 // 2
    chunks = int(target_gib * 1024 / CHUNK_MIB)
    held = []
    allocated = 0
    for _ in range(chunks):
        try:
            t = torch.empty((chunk_elems,), device="cuda", dtype=torch.float16)
            t.fill_(0)
            held.append(t)
            allocated += CHUNK_MIB
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            break
    print(
        f"gpu={rank} name={name} total_gib={total_gib:.1f} "
        f"held_gib={allocated / 1024:.1f} matmul_n={MATMUL_N}",
        flush=True,
    )
    a = torch.randn((MATMUL_N, MATMUL_N), device="cuda", dtype=torch.bfloat16)
    b = torch.randn((MATMUL_N, MATMUL_N), device="cuda", dtype=torch.bfloat16)
    i = 0
    while True:
        _ = a @ b
        if i % 10 == 0:
            torch.cuda.synchronize()
            print(
                f"gpu={rank} iter={i} "
                f"reserved_gib={torch.cuda.memory_reserved(rank) / (1024**3):.1f}",
                flush=True,
            )
        i += 1
        if SLEEP:
            time.sleep(SLEEP)


if __name__ == "__main__":
    count = torch.cuda.device_count()
    print(f"visible_gpu_count={count}", flush=True)
    if count <= 0:
        raise SystemExit("no visible CUDA devices")
    mp.set_start_method("spawn", force=True)
    ps = [mp.Process(target=worker, args=(i,), daemon=False) for i in range(count)]
    for p in ps:
        p.start()
    for p in ps:
        p.join()
