"""Stage the pinned public DPO datasets on a CPU rjob worker.

The IFEval full source is written only to worker-local storage. The operator
must transfer it to a Host-private directory before the worker is stopped.
Never put that source under the Agent's shared RSI mount.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from huggingface_hub import snapshot_download


ULTRAFEEDBACK_REV = "3949bf5f8c17c394422ccfab0c31ea9c20bdeb85"
IFEVAL_REV = "966cd89545d6b6acfd7638bc708b98261ca58e84"
IFEVAL_SHA256 = "6a85310ca8ce15eff755aa08a3a4ff931c7e273e7515ebb3c492ea85fd8288f2"


def main() -> None:
    shared = Path("/mnt/shared-storage-user/account/rsi/ai4ai-assets/ultrafeedback")
    private = Path("/tmp/ai4ai-dpo-ifeval-final")
    shared.mkdir(parents=True, exist_ok=True)
    private.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        "HuggingFaceH4/ultrafeedback_binarized",
        repo_type="dataset",
        revision=ULTRAFEEDBACK_REV,
        local_dir=shared,
        allow_patterns=["*.parquet", "README.md", "dataset_infos.json"],
    )
    snapshot_download(
        "google/IFEval",
        repo_type="dataset",
        revision=IFEVAL_REV,
        local_dir=private,
        allow_patterns=["*.jsonl", "*.json", "README.md"],
    )
    matches = list(private.rglob("ifeval_input_data.jsonl"))
    if len(matches) != 1:
        raise RuntimeError(f"expected one IFEval input JSONL, found {len(matches)}")
    path = matches[0]
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    rows = sum(1 for line in path.read_text(encoding="utf-8").splitlines() if line)
    if actual != IFEVAL_SHA256 or rows != 541:
        raise RuntimeError(f"IFEval hash/row mismatch: sha256={actual}, rows={rows}")
    train = list(shared.rglob("train_prefs-*.parquet")) + list(shared.rglob("train_prefs.parquet"))
    test = list(shared.rglob("test_prefs-*.parquet")) + list(shared.rglob("test_prefs.parquet"))
    if not train or not test:
        raise RuntimeError("UltraFeedback snapshot lacks train_prefs/test_prefs parquet")
    print(json.dumps({"ultrafeedback_train_shards": len(train), "test_shards": len(test),
                      "ifeval_rows": rows, "ifeval_sha256": actual,
                      "ifeval_worker_private_path": str(path)}, sort_keys=True))


if __name__ == "__main__":
    main()
