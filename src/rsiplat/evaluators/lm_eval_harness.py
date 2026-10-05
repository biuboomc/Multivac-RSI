"""Host-only adapter for EleutherAI lm-evaluation-harness.

The adapter does not import ``lm_eval``. The evaluator image supplies that
dependency and runs the configured command. This keeps the platform package
small while still standardizing the library's result JSON into the platform
receipt and feedback contracts.
"""

from __future__ import annotations

import json
import os
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

from rsiplat.adapters import EvaluationReceipt


class LmEvalRuntimeError(RuntimeError):
    pass


def _numeric_metrics(results: Mapping[str, object]) -> dict[str, float]:
    out: dict[str, float] = {}
    for task, values in results.items():
        if not isinstance(values, Mapping):
            continue
        for metric, value in values.items():
            if isinstance(value, bool):
                continue
            if isinstance(value, (int, float)):
                out[f"{task}.{metric}"] = float(value)
    return out


@dataclass
class LmEvalHarnessAdapter:
    evaluator_fingerprint: str
    command: tuple[str, ...]
    name: str = "lm_eval_harness"
    timeout_s: int = 3600
    env: Mapping[str, str] = field(default_factory=dict)
    _last_receipt: EvaluationReceipt | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        if "@sha256:" not in str(self.evaluator_fingerprint):
            raise ValueError("lm-eval evaluator_fingerprint must be digest-pinned")
        if not self.command:
            raise ValueError("lm-eval command is required")

    @classmethod
    def from_target(cls, target: Mapping[str, object]) -> "LmEvalHarnessAdapter":
        runtime = target.get("evaluator_runtime")
        if not isinstance(runtime, Mapping):
            raise LmEvalRuntimeError("target.evaluator_runtime is required")
        command = runtime.get("command")
        if not isinstance(command, (list, tuple)) or not command:
            raise LmEvalRuntimeError("evaluator_runtime.command must be a non-empty list")
        fingerprint = str(runtime.get("fingerprint") or runtime.get("image") or "").strip()
        if not fingerprint:
            raise LmEvalRuntimeError("evaluator fingerprint or image is required")
        return cls(
            evaluator_fingerprint=fingerprint,
            command=tuple(str(x) for x in command),
            timeout_s=int(runtime.get("timeout_s") or 3600),
            env={str(k): str(v) for k, v in dict(runtime.get("env") or {}).items()},
        )

    def prepare(self, target: Mapping[str, object], *, run_dir: Path) -> Path:
        run = Path(run_dir)
        run.mkdir(parents=True, exist_ok=True)
        path = run / "evaluation_target.json"
        path.write_text(json.dumps(dict(target), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return path

    def _argv(self, *, candidate: object, target_path: Path, results_path: Path,
              run_dir: Path, target: Mapping[str, object]) -> list[str]:
        replacements = {
            "{candidate}": str(candidate),
            "{target}": str(target_path),
            "{results}": str(results_path),
            "{run_dir}": str(run_dir),
            "{suite}": str(target.get("suite") or ""),
            "{split}": str(target.get("split") or ""),
        }
        return [
            next((value.replace(marker, replacement) for marker, replacement in replacements.items()
                  if marker in value), value)
            for value in self.command
        ]

    def score(self, candidate: object, target: Mapping[str, object], *, run_dir: Path) -> EvaluationReceipt:
        run = Path(run_dir)
        target_path = self.prepare(target, run_dir=run)
        results_path = run / "results.json"
        env = os.environ.copy()
        env.update(self.env)
        try:
            proc = subprocess.run(
                self._argv(candidate=candidate, target_path=target_path,
                           results_path=results_path, run_dir=run, target=target),
                cwd=str(run), env=env, capture_output=True, text=True,
                timeout=self.timeout_s, check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise LmEvalRuntimeError(f"lm-eval timed out after {self.timeout_s}s") from exc
        if proc.returncode != 0:
            raise LmEvalRuntimeError(
                f"lm-eval exited {proc.returncode}: {(proc.stderr or proc.stdout)[-1000:]}"
            )
        if not results_path.is_file():
            raise LmEvalRuntimeError("lm-eval did not write results JSON")
        try:
            raw = json.loads(results_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise LmEvalRuntimeError("invalid lm-eval results JSON") from exc
        results = raw.get("results") if isinstance(raw, Mapping) else None
        if not isinstance(results, Mapping):
            raise LmEvalRuntimeError("lm-eval results JSON needs a results object")
        metrics = _numeric_metrics(results)
        if not metrics:
            raise LmEvalRuntimeError("lm-eval results contain no numeric metrics")
        receipt_path = run / "receipt.json"
        receipt_raw = {
            "schema": "rsiplat.evaluator_receipt.v1",
            "adapter": self.name,
            "evaluator_fingerprint": self.evaluator_fingerprint,
            "model_fingerprint": raw.get("model_fingerprint"),
            "metrics": metrics,
            "source_results": str(results_path),
        }
        receipt_path.write_text(json.dumps(receipt_raw, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        receipt = EvaluationReceipt(
            adapter=self.name,
            evaluator_fingerprint=self.evaluator_fingerprint,
            model_fingerprint=(None if raw.get("model_fingerprint") is None else str(raw["model_fingerprint"])),
            metrics=metrics,
            artifact=str(receipt_path),
            metadata={"library": "lm-evaluation-harness", "returncode": proc.returncode},
        )
        self._last_receipt = receipt
        return receipt

    def receipt(self) -> EvaluationReceipt | None:
        return self._last_receipt

    def project_feedback(self, receipt: EvaluationReceipt, *, policy: Mapping[str, object]) -> Mapping[str, object]:
        allowed = policy.get("metrics")
        if isinstance(allowed, (list, tuple, set)):
            names = {str(item) for item in allowed}
            metrics = {key: value for key, value in receipt.metrics.items() if key in names}
        else:
            metrics = dict(receipt.metrics)
        return {"metrics": metrics}


__all__ = ["LmEvalHarnessAdapter", "LmEvalRuntimeError"]
