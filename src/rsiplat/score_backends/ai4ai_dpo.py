"""Host-only adapter for AI4AI DPO source-patch evaluations.

The Agent submits a patch, never answers or a pre-trained checkpoint. A Host
runner owns the clean source tree, fixed assets, retraining, and evaluator.
This adapter deliberately has no local-answer fallback.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Callable, Mapping

from rsiplat.eval_contract import EvalProfile


class DpoProtocolError(ValueError):
    pass


_DIFF = re.compile(r"^diff --git a/([^\n]+) b/([^\n]+)$", re.MULTILINE)
_SOURCE_SUFFIXES = {".py", ".sh", ".toml", ".yaml", ".yml", ".txt"}
_FORBIDDEN_PARTS = {".git", "__pycache__", "assets", "data", "models", "checkpoints", "harness"}
_FORBIDDEN_SUFFIXES = {".jsonl", ".ndjson", ".parquet", ".arrow", ".safetensors", ".bin", ".pt", ".pth", ".pkl", ".pyc"}


def validate_source_patch(path: Path) -> str:
    """Screen the source-only submission before any GPU or private asset is used."""
    path = Path(path)
    if not path.is_file() or path.suffix != ".patch":
        raise DpoProtocolError("DPO submission must be a .patch file")
    data = path.read_bytes()
    if not data or len(data) > 2_000_000 or b"\0" in data:
        raise DpoProtocolError("DPO patch is empty, binary, or exceeds 2 MB")
    try:
        text = data.decode("utf-8").replace("\r\n", "\n")
    except UnicodeDecodeError as exc:
        raise DpoProtocolError("DPO patch must be UTF-8 text") from exc
    paths = _DIFF.findall(text)
    if not paths:
        raise DpoProtocolError("DPO patch has no git diff header")
    if "GIT binary patch" in text or "Binary files " in text:
        raise DpoProtocolError("binary files cannot enter a DPO source patch")
    for old, new in paths:
        if old != new or old.startswith("/") or "\\" in old:
            raise DpoProtocolError("DPO patch may only edit in-place relative source files")
        p = Path(old)
        if ".." in p.parts or any(part.lower() in _FORBIDDEN_PARTS for part in p.parts):
            raise DpoProtocolError(f"DPO patch touches a forbidden path: {old}")
        if p.suffix.lower() in _FORBIDDEN_SUFFIXES or p.suffix.lower() not in _SOURCE_SUFFIXES:
            raise DpoProtocolError(f"DPO patch is not source-only: {old}")
    modes = re.findall(r"^new file mode (\d+)$", text, re.MULTILINE)
    if any(mode not in {"100644", "100755"} for mode in modes):
        raise DpoProtocolError("DPO patch may only add regular source files")
    if re.search(r"^(?:deleted file mode|rename from|copy from) ", text, re.MULTILINE):
        raise DpoProtocolError("DPO patch may not remove or rename source files")
    data_like = sum(
        line.startswith(("+{", "+[", "+'prompt'", '+"prompt"'))
        for line in text.splitlines()
        if line.startswith("+") and not line.startswith("+++")
    )
    if data_like > 16:
        raise DpoProtocolError("DPO source patch appears to embed dataset rows")
    return hashlib.sha256(data).hexdigest()


def validate_receipt(receipt: Mapping[str, object], *, expected_metric: str, expected_rows: int) -> float:
    """Reject mock, incomplete, or inconsistent evaluator output."""
    if receipt.get("mock"):
        raise DpoProtocolError("DPO evaluator did not produce a real passed receipt")
    if expected_rows == 413:
        if receipt.get("status") != "passed" or receipt.get("offline") is not True:
            raise DpoProtocolError("Formal evaluator needs a real offline passed receipt")
        split = receipt.get("split")
        if not isinstance(split, Mapping) or split.get("rows_proxy") != 128 or split.get("rows_held_out") != 285:
            raise DpoProtocolError("Formal evaluator split is incomplete")
    elif receipt.get("partial") is not False or receipt.get("proxy_rows") != 128:
        raise DpoProtocolError("proxy evaluator needs the complete public 128 rows")
    if receipt.get("metric") != expected_metric:
        raise DpoProtocolError("DPO evaluator metric does not match the bound profile")
    n = receipt.get("n")
    if type(n) is not int or n != expected_rows:
        raise DpoProtocolError(f"DPO evaluator scored {n!r} rows; expected {expected_rows}")
    score = receipt.get("score")
    if isinstance(score, bool) or not isinstance(score, (int, float)) or not 0 <= score <= 1:
        raise DpoProtocolError("DPO evaluator score is invalid")
    if not isinstance(receipt.get("artifact"), Mapping):
        raise DpoProtocolError("DPO evaluator omitted checkpoint provenance")
    return float(score)


class Ai4aiDpoSourceScorer:
    """Bind an isolated phase runner to EvalBroker's code_scorer hook.

    The runner is supplied by Host and returns a receipt for the bound profile.
    It must create a fresh worker from frozen source and fixed assets. The scorer
    stores receipts only in Host run_dir; the Broker projects one aggregate.
    """

    def __init__(self, runner: Callable[[Path, str, EvalProfile], Mapping[str, object]],
                 *, run_dir: Path):
        self.runner = runner
        self.run_dir = Path(run_dir)

    def __call__(self, patch: Path, profile: EvalProfile) -> dict[str, dict[str, float]]:
        digest = validate_source_patch(patch)
        raw = profile.raw or {}
        phase = str(raw.get("ai4ai_phase") or "")
        if phase not in {"proxy", "formal"}:
            raise DpoProtocolError("DPO profile lacks a bound proxy/formal phase")
        expected_rows = 128 if phase == "proxy" else 413
        receipt = dict(self.runner(Path(patch), phase, profile))
        score = validate_receipt(
            receipt,
            expected_metric=profile.primary_metric,
            expected_rows=expected_rows,
        )
        out = self.run_dir / "ai4ai_dpo" / digest / phase
        out.mkdir(parents=True, exist_ok=False)
        (out / "receipt.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return {"ifeval": {"_aggregate": score}}


class Ai4aiDpoBackend:
    """Registry guard: code scoring must have an explicit Host phase runner."""

    name = "ai4ai_dpo"

    def __init__(self, profile: EvalProfile | None = None, **_kw):
        self.profile = profile

    def score(self, workroot: Path, profile: EvalProfile) -> dict[str, dict[str, float]]:
        raise DpoProtocolError("AI4AI DPO requires Host-bound source scorer; no answer fallback")
