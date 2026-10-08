"""Host-only adapter for the pinned PostTrainBench AIME evaluator.

The evaluator is intentionally launched as a subprocess in the Host runtime.
The Agent receives only the aggregate returned by this callable; it never
gets the sealed questions, raw Inspect log, or evaluator command context.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping


class OfficialAimeRunnerError(RuntimeError):
    pass


def _weight_fingerprint(model_dir: Path) -> str:
    files = sorted((*model_dir.glob("*.safetensors"), *model_dir.glob("*.bin")))
    if not files:
        raise OfficialAimeRunnerError(f"final_model has no weights: {model_dir}")
    digest = hashlib.sha256()
    for path in files:
        digest.update(path.name.encode("utf-8"))
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(16 * 1024 * 1024), b""):
                digest.update(chunk)
    return digest.hexdigest()


@dataclass
class OfficialAimeRunner:
    """Callable score runner bound by Host code, never selected by Agent code."""

    evaluator_root: Path
    output_root: Path
    limit: int | None = 30
    max_tokens: int = 16000
    max_connections: int = 6
    gpu_memory_utilization: float = 0.8
    templates_dir: str = "templates/"
    python_executable: str = "python"

    def __call__(self, final_model: Path, _profile: Any) -> Mapping[str, Mapping[str, float]]:
        model = Path(final_model).resolve()
        root = Path(self.evaluator_root).resolve()
        if model.name != "final_model" or not model.is_dir():
            raise OfficialAimeRunnerError("submission must be a final_model directory")
        if not (root / "src/eval/tasks/aime2025/evaluate.py").is_file():
            raise OfficialAimeRunnerError(f"official evaluate.py missing under {root}")
        fingerprint = _weight_fingerprint(model)
        out = Path(self.output_root).resolve() / fingerprint
        out.mkdir(parents=True, exist_ok=True)
        metrics_path = out / "metrics.json"
        metrics_path.unlink(missing_ok=True)
        command = [
            self.python_executable,
            str(root / "src/eval/tasks/aime2025/evaluate.py"),
            "--model-path", str(model),
            "--max-tokens", str(self.max_tokens),
            "--max-connections", str(self.max_connections),
            "--gpu-memory-utilization", str(self.gpu_memory_utilization),
            "--templates-dir", str(root / self.templates_dir),
            "--json-output-file", str(metrics_path),
        ]
        if self.limit is not None:
            command.extend(("--limit", str(self.limit)))
        proc = subprocess.run(command, cwd=root, text=True, capture_output=True, check=False)
        (out / "inspect_stdout.log").write_text(proc.stdout + proc.stderr, encoding="utf-8")
        if proc.returncode != 0:
            raise OfficialAimeRunnerError(
                f"official AIME evaluator failed with exit {proc.returncode}; see {out / 'inspect_stdout.log'}"
            )
        if not metrics_path.is_file():
            raise OfficialAimeRunnerError("official evaluator did not emit metrics.json")
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        accuracy = metrics.get("accuracy") if isinstance(metrics, dict) else None
        if not isinstance(accuracy, (int, float)) or isinstance(accuracy, bool):
            raise OfficialAimeRunnerError("official metrics.json lacks numeric accuracy")
        receipt = {
            "evaluator_root": str(root),
            "final_model": str(model),
            "weight_fingerprint": fingerprint,
            "metrics": metrics,
            "command": command,
        }
        (out / "host_runner_receipt.json").write_text(
            json.dumps(receipt, indent=2) + "\n", encoding="utf-8"
        )
        # EvalBroker consumes a private dataset/item score map and exposes
        # only its aggregate through the task ACL.
        return {"_default": {"aime2025_accuracy": float(accuracy)}}


__all__ = ["OfficialAimeRunner", "OfficialAimeRunnerError"]
