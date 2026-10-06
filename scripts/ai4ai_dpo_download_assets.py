"""Stage the pinned UltraFeedback preference splits on a CPU rjob worker.

The full IFEval source is staged separately in a Host-private directory.
Never put that source under the Agent's shared RSI mount.
"""

from __future__ import annotations

import json
from pathlib import Path

from huggingface_hub import snapshot_download


ULTRAFEEDBACK_REV = "3949bf5f8c17c394422ccfab0c31ea9c20bdeb85"


def main() -> None:
    shared = Path("/mnt/shared-storage-user/account/rsi/ai4ai-assets/ultrafeedback")
    shared.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        "HuggingFaceH4/ultrafeedback_binarized",
        repo_type="dataset",
        revision=ULTRAFEEDBACK_REV,
        local_dir=shared,
        allow_patterns=["data/train_prefs*.parquet", "data/test_prefs*.parquet", "README.md"],
    )
    train = list(shared.rglob("train_prefs-*.parquet")) + list(shared.rglob("train_prefs.parquet"))
    test = list(shared.rglob("test_prefs-*.parquet")) + list(shared.rglob("test_prefs.parquet"))
    if not train or not test:
        raise RuntimeError("UltraFeedback snapshot lacks train_prefs/test_prefs parquet")
    print(json.dumps({"ultrafeedback_train_shards": len(train),
                      "test_shards": len(test), "revision": ULTRAFEEDBACK_REV}, sort_keys=True))


if __name__ == "__main__":
    main()
