"""Pure-compute verification guards ensuring zero graphics/EGL/Vulkan context loading (zero Xid 109)."""
from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
from typing import Any

FORBIDDEN_GRAPHICS_LIBS: tuple[str, ...] = (
    "libegl",
    "libgl.",
    "libglx",
    "libvulkan",
    "libosmesa",
)


def scan_loaded_graphics_libs(maps_path: Path = Path("/proc/self/maps")) -> list[str]:
    """Return any graphics/EGL/Vulkan shared libraries mapped into the current process."""
    if not maps_path.is_file():
        return []
    try:
        text = maps_path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return []
    hits: set[str] = set()
    for line in text.splitlines():
        parts = line.split()
        if not parts:
            continue
        candidate = parts[-1]
        lowered = candidate.lower()
        if any(token in lowered for token in FORBIDDEN_GRAPHICS_LIBS):
            hits.add(candidate)
    return sorted(hits)


def sample_gpu_telemetry() -> dict[str, Any]:
    """Best-effort single-shot GPU power/utilization/memory snapshot via nvidia-smi."""
    smi = shutil.which("nvidia-smi") or "/usr/local/nvidia/bin/nvidia-smi"
    if not Path(smi).exists():
        return {"available": False}
    try:
        out = subprocess.check_output(
            [
                smi,
                "--query-gpu=name,power.draw,utilization.gpu,memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=10,
        ).strip()
        first = out.splitlines()[0]
        parts = [p.strip() for p in first.split(",")]
        return {
            "available": True,
            "gpu_name": parts[0],
            "power_draw_w": float(parts[1]),
            "utilization_gpu_pct": float(parts[2]),
            "memory_used_mib": float(parts[3]),
            "memory_total_mib": float(parts[4]),
        }
    except Exception as exc:  # noqa: BLE001
        return {"available": False, "error": repr(exc)}


def assert_pure_compute_environment(*, allow_graphics_env: bool = False) -> dict[str, Any]:
    """Verify the process runs strictly in pure-CUDA compute mode with zero EGL/OpenGL/Vulkan loaded."""
    caps_raw = os.environ.get("NVIDIA_DRIVER_CAPABILITIES", "")
    caps = [c.strip().lower() for c in caps_raw.split(",") if c.strip()]
    if not allow_graphics_env and any(c in ("graphics", "display", "all") for c in caps):
        raise RuntimeError(
            f"Refusing non-pure-compute NVIDIA_DRIVER_CAPABILITIES={caps_raw!r}; "
            "SpatialRT requires pure compute (compute,utility) to prevent datacenter Xid 109."
        )
    loaded = scan_loaded_graphics_libs()
    if loaded:
        raise RuntimeError(
            f"Forbidden graphics/EGL/Vulkan libraries mapped in pure-compute SpatialRT process: {loaded}"
        )
    return {
        "pure_compute_verified": True,
        "nvidia_driver_capabilities": caps_raw or "<unset>",
        "loaded_graphics_libs": loaded,
        "gpu_telemetry": sample_gpu_telemetry(),
    }
