"""Offline recursive worker smoke through the real local ComputeAdapter bridge.

This exercises Host -> PolicyGateway -> ComputeClientAdapter ->
LocalProcessBackend. It never requests a GPU, contacts rjob, or invokes an
evaluator.
"""

from __future__ import annotations

import json
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rsiplat.adapters import ComputeClientAdapter
from rsiplat.compute.backends.local import LocalProcessBackend
from rsiplat.host import Host
from rsiplat.recursive_runtime import (
    ComputeAdapterWorkerSpawner,
    RecursiveLevelSpec,
    RecursiveRunConfig,
    RecursiveWorkerCoordinator,
)
from rsiplat.spec import BudgetSpec, ComputeMode, FeedbackGranularity, TaskSpec, dev_open_role_table


def main() -> int:
    root = Path(tempfile.mkdtemp(prefix="rsiplat-recursive-compute-"))
    try:
        task = TaskSpec(
            task_id="recursive-adapter-smoke",
            run_id="local",
            goal="offline recursive worker contract",
            domain="test",
            feedback=FeedbackGranularity.AGGREGATE,
            compute_mode=ComputeMode.INTERACTIVE_WORKER,
            budget=BudgetSpec(wall_s=120, lease_count=8, max_concurrent_leases=4),
            roles=dev_open_role_table(train_gpu=0),
        )
        host = Host.create(task, LocalProcessBackend(root / "units"), root / "run")
        try:
            adapter = ComputeClientAdapter(host.agent_context().compute)
            config = RecursiveRunConfig(
                config_id="local-recursive",
                levels=(
                    RecursiveLevelSpec(level=0, worker_id="rsi-l0", resources={"timeout_s": 30}),
                    RecursiveLevelSpec(level=1, worker_id="rsi-l1", resources={"timeout_s": 30}),
                ),
            )
            coordinator = RecursiveWorkerCoordinator(
                config,
                spawn=ComputeAdapterWorkerSpawner(adapter, defaults={"cpu": 1, "mem_gb": 1}),
            )
            workers = coordinator.start()
            assert len(workers) == 2
            for worker in workers:
                result = worker.exec(["python", "-c", "print('recursive-worker-ready')"], timeout_s=30)
                assert result.ok, getattr(result, "stderr", "")
            coordinator.stop()
            summary = {
                "ok": True,
                "backend": "local-process",
                "adapter": "compute-client",
                "worker_count": len(workers),
                "gpu_requested": 0,
                "released": all(worker.released for worker in workers),
            }
        finally:
            host.close()
        print(json.dumps(summary, ensure_ascii=False))
        return 0
    finally:
        shutil.rmtree(root, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
