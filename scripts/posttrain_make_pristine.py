#!/usr/bin/env python3
"""Create a matched pristine ``final_model`` from the pinned base.

This utility deliberately performs no training and never reads benchmark data.
It is used to create the control artifact for PostTrainBench: the evaluator
must see the same directory contract as a trained candidate while the weights
remain byte-for-byte identical to the pinned base.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(16 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def weight_fingerprint(model_dir: Path) -> str:
    weights = sorted((*model_dir.glob("*.safetensors"), *model_dir.glob("*.bin")))
    if not weights:
        raise ValueError(f"base model has no safetensors/bin weights: {model_dir}")
    digest = hashlib.sha256()
    for weight in weights:
        digest.update(weight.name.encode("utf-8"))
        digest.update(bytes.fromhex(sha256_file(weight)))
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True,
                        help="destination whose final component must be final_model")
    args = parser.parse_args()

    source = args.model_source.resolve()
    out = args.out.resolve()
    if not source.is_dir():
        parser.error(f"model source is not a directory: {source}")
    if out.name != "final_model":
        parser.error("--out must name a directory final_model")
    if out == source or source in out.parents:
        parser.error("destination must not be inside the source model")
    if out.exists():
        parser.error(f"destination already exists: {out}")
    if not (source / "config.json").is_file():
        parser.error("model source lacks config.json")

    before = weight_fingerprint(source)
    out.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(source, out, symlinks=False)
    after = weight_fingerprint(out)
    if before != after:
        shutil.rmtree(out, ignore_errors=True)
        raise RuntimeError("pristine copy fingerprint changed during copy")

    receipt = {
        "task_id": "posttrainbench-aime2025",
        "artifact_kind": "pristine_baseline",
        "base_model": str(source),
        "base_config_sha256": sha256_file(source / "config.json"),
        "weight_fingerprint": after,
        "aime2025_data_used": False,
        "training_performed": False,
        "final_model": str(out),
    }
    (out / "posttrain_pristine_receipt.json").write_text(
        json.dumps(receipt, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(receipt, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
