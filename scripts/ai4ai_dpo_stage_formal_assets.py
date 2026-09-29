"""Copy fixed public DPO inputs into a dedicated Formal RSI mount on a CPU worker."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path


RSI_ROOT = Path("/mnt/shared-storage-user/account/rsi")
MODEL = RSI_ROOT / "models/models--openbmb--MiniCPM5-2B"
ULTRAFEEDBACK = RSI_ROOT / "ai4ai-assets/ultrafeedback"
EXPECTED_MODEL_SHA256 = "14fb8e7f0a18d53d1f239773758bf581cee7e456a4523a54622c3a245b64402c"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rsi-name", required=True)
    parser.add_argument("--model-only", action="store_true")
    args = parser.parse_args()
    name = args.rsi_name
    if not name.startswith("ai4ai-dpo-formal-") or "/" in name or ".." in name:
        parser.error("use a new ai4ai-dpo-formal-* direct child name")
    if not (MODEL / "config.json").is_file():
        raise FileNotFoundError(MODEL / "config.json")
    source_weight = MODEL / "model-00000-of-00001.safetensors"
    if sha256(source_weight) != EXPECTED_MODEL_SHA256:
        raise RuntimeError("global MiniCPM5 weight hash mismatch")
    target = RSI_ROOT / name
    target.mkdir(mode=0o755, exist_ok=True)
    assets = target / "assets"
    assets.mkdir(exist_ok=True)
    if not (assets / "policy_start").exists():
        shutil.copytree(MODEL, assets / "policy_start", ignore=shutil.ignore_patterns(".cache"))
    copied_weight = assets / "policy_start/model-00000-of-00001.safetensors"
    if sha256(copied_weight) != EXPECTED_MODEL_SHA256:
        raise RuntimeError("copied MiniCPM5 weight hash mismatch")
    if args.model_only:
        print(json.dumps({"formal_rsi_name": name, "model_weight_sha256": EXPECTED_MODEL_SHA256,
                          "status": "model_staged_only"}, sort_keys=True))
        return
    train = list(ULTRAFEEDBACK.rglob("train_prefs*.parquet"))
    test = list(ULTRAFEEDBACK.rglob("test_prefs*.parquet"))
    if not train or not test:
        raise RuntimeError("pinned UltraFeedback preference shards are incomplete")
    import pyarrow.parquet as pq
    train_rows = sum(pq.ParquetFile(path).metadata.num_rows for path in train)
    test_rows = sum(pq.ParquetFile(path).metadata.num_rows for path in test)
    if (train_rows, test_rows) != (61135, 2000):
        raise RuntimeError(f"UltraFeedback row count mismatch: {train_rows}, {test_rows}")
    if not (assets / "ultrafeedback").exists():
        shutil.copytree(ULTRAFEEDBACK, assets / "ultrafeedback", ignore=shutil.ignore_patterns(".cache"))
    manifest = {
        "schema_version": 1,
        "purpose": "ai4ai-dpo-formal-only",
        "model": "openbmb/MiniCPM5-2B",
        "model_weight_sha256": EXPECTED_MODEL_SHA256,
        "ultrafeedback_revision": "3949bf5f8c17c394422ccfab0c31ea9c20bdeb85",
        "train_shards": len(train), "test_shards": len(test),
        "train_pairs": train_rows, "test_pairs": test_rows,
    }
    (target / "asset_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (target / ".ai4ai_formal_only").write_text("Host-only Formal mount\n")
    print(json.dumps({"formal_rsi_name": name, **manifest}, sort_keys=True))


if __name__ == "__main__":
    main()
