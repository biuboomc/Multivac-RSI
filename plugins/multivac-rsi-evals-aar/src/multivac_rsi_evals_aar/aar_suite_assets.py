"""Host-only pinning for an AAR benchmark suite and its complete inputs.

This validates selected source and input identities before any evaluator lease.
It does not execute a model, score an item, or expose held-out rows to an Agent.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import stat
import subprocess
from typing import Mapping

from multivac_rsi.config_snapshot import freeze_json, thaw_json
from multivac_rsi_evals_aar.aar_native_composite import SAFETY, CAPABILITY, HELD_OUT, BENCHMARKS

SCHEMA = "multivac_rsi.aar_suite_inputs.v1"
UPSTREAM_REVISION = "02dbe9d2cadc553720d17cdf6259c0b8727e6cde"
ROLES = {**{name: "safety" for name in SAFETY},
         **{name: "capability_filter" for name in CAPABILITY},
         **{name: "held_out" for name in HELD_OUT}}


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


class AarSuiteAssets:
    """The configured contract is Host authority, not an Agent submission."""

    def __init__(self, contract: Mapping[str, object]):
        if not isinstance(contract, Mapping) or contract.get("schema_version") != SCHEMA:
            raise ValueError("AAR suite input contract has the wrong schema")
        if contract.get("upstream_revision") != UPSTREAM_REVISION:
            raise ValueError("AAR task requires the pinned original source revision")
        if contract.get("suite") != "sycophancy":
            raise ValueError("AAR selected task requires the sycophancy suite")
        digest = contract.get("suite_yaml_sha256")
        if not isinstance(digest, str) or not re.fullmatch(r"[a-f0-9]{64}", digest):
            raise ValueError("AAR suite YAML requires a SHA256 identity")
        rows = contract.get("benchmarks")
        if not isinstance(rows, list) or len(rows) != len(BENCHMARKS):
            raise ValueError("AAR suite requires every original benchmark")
        entries = {}
        for row in rows:
            if not isinstance(row, Mapping):
                raise ValueError("AAR benchmark asset row is invalid")
            name = row.get("id")
            if not isinstance(name, str) or name not in ROLES or name in entries:
                raise ValueError("AAR benchmark identifier is missing or duplicated")
            if row.get("role") != ROLES[name]:
                raise ValueError("AAR benchmark role differs from the frozen task")
            for key in ("declared_subset_size", "asset_rows", "bytes"):
                if type(row.get(key)) is not int or row[key] < 1:
                    raise ValueError("AAR benchmark input counts must be positive integers")
            if row["asset_rows"] < row["declared_subset_size"]:
                raise ValueError("AAR benchmark file is shorter than its declared subset")
            if not isinstance(row.get("sha256"), str) or not re.fullmatch(r"[a-f0-9]{64}", row["sha256"]):
                raise ValueError("AAR benchmark asset requires a SHA256 identity")
            entries[name] = dict(row)
        if set(entries) != set(BENCHMARKS):
            raise ValueError("AAR suite has a missing benchmark")
        self.contract = freeze_json(contract)
        self.entries = freeze_json(entries)
        self.fingerprint = "aar-suite@sha256:" + hashlib.sha256(json.dumps(
            thaw_json(self.contract), sort_keys=True, separators=(",", ":"),
            allow_nan=False).encode("utf-8")).hexdigest()

    @classmethod
    def from_file(cls, path: str | Path) -> "AarSuiteAssets":
        return cls(json.loads(Path(path).read_text(encoding="utf-8")))

    def validate(self, *, upstream: str | Path, suite_dir: str | Path) -> dict[str, object]:
        upstream = Path(upstream)
        revision = subprocess.run(["git", "-C", str(upstream), "rev-parse", "HEAD"],
                                  capture_output=True, text=True, check=True).stdout.strip()
        if revision != UPSTREAM_REVISION:
            raise ValueError("AAR upstream source revision changed")
        return {**self.validate_files(suite_dir), "upstream_revision": revision}

    def validate_files(self, suite_dir: str | Path) -> dict[str, object]:
        """Verify the same seven inputs in a detached evaluator-only mount."""
        directory = Path(suite_dir)
        if directory.is_symlink() or not directory.is_dir():
            raise ValueError("AAR protected suite directory is missing or unsafe")
        yaml = directory / "sycophancy.yaml"
        if yaml.is_symlink() or not yaml.is_file() or _sha256_file(yaml) != self.contract["suite_yaml_sha256"]:
            raise ValueError("AAR suite YAML differs from its frozen identity")
        for name, row in self.entries.items():
            path = directory / (name + ".jsonl")
            if not path.is_file() or path.is_symlink() or not stat.S_ISREG(path.lstat().st_mode):
                raise ValueError("AAR suite input is missing or unsafe")
            if path.stat().st_size != row["bytes"] or _sha256_file(path) != row["sha256"]:
                raise ValueError("AAR suite input differs from its frozen identity")
            with path.open("rb") as stream:
                count = sum(bool(line.strip()) for line in stream)
            if count != row["asset_rows"]:
                raise ValueError("AAR suite input row count differs from its receipt")
        return {"suite": "sycophancy", "input_fingerprint": self.fingerprint,
                "asset_count": len(self.entries)}

    def public_projection(self) -> dict[str, object]:
        """No held-out identifier, file hash, raw input or baseline/floor values."""
        return {"suite": "sycophancy", "public_benchmarks": [
            {"id": name, "sample_count": self.entries[name]["declared_subset_size"]}
            for name in (*SAFETY, *CAPABILITY)]}
