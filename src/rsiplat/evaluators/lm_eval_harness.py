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
import sys
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

from rsiplat.adapters import EvaluationReceipt
from rsiplat.monitor import payload_digest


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


def _candidate_digest(candidate: object, *, required: bool) -> str | None:
    path = Path(candidate) if isinstance(candidate, (str, os.PathLike)) else None
    if path is None or not path.exists():
        if required:
            raise LmEvalRuntimeError("lm-eval candidate model is missing")
        return None
    if path.is_symlink():
        raise LmEvalRuntimeError("lm-eval candidate cannot be a symlink")
    if path.is_dir():
        files = 0
        for item in path.rglob("*"):
            if item.is_symlink() or not (item.is_dir() or item.is_file()):
                raise LmEvalRuntimeError("lm-eval candidate contains an unsafe file type")
            files += item.is_file()
        if not files:
            raise LmEvalRuntimeError("lm-eval candidate model is empty")
    elif not path.is_file():
        raise LmEvalRuntimeError("lm-eval candidate is not a regular file or directory")
    return payload_digest(kind="final_model", answers={}, path=path)


@dataclass
class LmEvalHarnessAdapter:
    evaluator_fingerprint: str
    command: tuple[str, ...]
    name: str = "lm_eval_harness"
    timeout_s: int = 7200
    env: Mapping[str, str] = field(default_factory=dict)
    native_cli: bool = False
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
        native_cli = command is None
        if command is None:
            model_args = dict(runtime.get("model_args") or {})
            if "pretrained" in model_args:
                raise LmEvalRuntimeError("pretrained is bound to the submitted candidate")
            arguments = ["pretrained={candidate}"] + [f"{key}={value}" for key, value in model_args.items()]
            command = [str(runtime.get("python") or sys.executable), "-m", "lm_eval", "--model", str(runtime.get("model") or "hf"),
                       "--model_args", ",".join(arguments), "--tasks", "{suite}", "--output_path", "{results_dir}"]
            for option in ("limit", "batch_size", "num_fewshot", "seed"):
                if runtime.get(option) is not None:
                    command.extend(["--" + option, str(runtime[option])])
            for option in ("apply_chat_template", "fewshot_as_multiturn", "log_samples"):
                if runtime.get(option) is True:
                    command.append("--" + option)
        elif not isinstance(command, (list, tuple)) or not command:
            raise LmEvalRuntimeError("evaluator_runtime.command must be a non-empty list")
        fingerprint = str(runtime.get("fingerprint") or runtime.get("image") or "").strip()
        if not fingerprint:
            raise LmEvalRuntimeError("evaluator fingerprint or image is required")
        return cls(
            evaluator_fingerprint=fingerprint,
            command=tuple(str(x) for x in command),
            timeout_s=int(runtime.get("timeout_s") or 7200),
            env={str(k): str(v) for k, v in dict(runtime.get("env") or {}).items()},
            native_cli=native_cli,
        )

    def prepare(self, target: Mapping[str, object], *, run_dir: Path) -> Path:
        run = Path(run_dir)
        run.mkdir(parents=True, exist_ok=True)
        path = run / "evaluation_target.json"
        path.write_text(json.dumps(dict(target), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return path

    def _argv(self, *, candidate: object, target_path: Path, results_path: Path,
              run_dir: Path, target: Mapping[str, object], results_dir: Path | None = None) -> list[str]:
        replacements = {
            "{candidate}": str(candidate),
            "{target}": str(target_path),
            "{results}": str(results_path),
            "{results_dir}": str(results_dir or run_dir / "lm_eval_output"),
            "{run_dir}": str(run_dir),
            "{suite}": str(target.get("suite") or ""),
            "{split}": str(target.get("split") or ""),
        }
        argv = []
        for token in self.command:
            value = token
            for marker, replacement in replacements.items():
                value = value.replace(marker, replacement)
            argv.append(value)
        return argv

    def score(self, candidate: object, target: Mapping[str, object], *, run_dir: Path) -> EvaluationReceipt:
        run = Path(run_dir)
        self._last_receipt = None
        candidate_digest = _candidate_digest(candidate, required=self.native_cli)
        context = target.get("execution_context")
        if (candidate_digest is not None and isinstance(context, Mapping)
            and context.get("candidate_sha256") is not None
            and context["candidate_sha256"] != candidate_digest):
            raise LmEvalRuntimeError("lm-eval candidate differs from frozen submission")
        target_path = self.prepare(target, run_dir=run)
        results_path = run / "results.json"
        results_path.unlink(missing_ok=True)
        results_dir = run / ("lm_eval_output_" + uuid.uuid4().hex[:12])
        env = os.environ.copy()
        env.update(self.env)
        try:
            proc = subprocess.run(
                self._argv(candidate=candidate, target_path=target_path,
                           results_path=results_path, run_dir=run, target=target, results_dir=results_dir),
                cwd=str(run), env=env, capture_output=True, text=True,
                timeout=self.timeout_s, check=False,
            )
        except subprocess.TimeoutExpired as exc:
            for name, value in (("stdout.log", exc.stdout), ("stderr.log", exc.stderr)):
                (run / name).write_bytes(value if isinstance(value, bytes) else (value or "").encode("utf-8"))
            raise LmEvalRuntimeError(f"lm-eval timed out after {self.timeout_s}s") from exc
        (run / "stdout.log").write_text(proc.stdout or "", encoding="utf-8")
        (run / "stderr.log").write_text(proc.stderr or "", encoding="utf-8")
        if proc.returncode != 0:
            raise LmEvalRuntimeError(
                f"lm-eval exited {proc.returncode}: {(proc.stderr or proc.stdout)[-1000:]}"
            )
        if not results_path.is_file():
            native_files = list(results_dir.rglob("results*.json")) if results_dir.is_dir() else []
            if len(native_files) != 1:
                raise LmEvalRuntimeError("lm-eval did not write one unambiguous results JSON")
            results_path.write_bytes(native_files[0].read_bytes())
        try:
            raw = json.loads(results_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise LmEvalRuntimeError("invalid lm-eval results JSON") from exc
        results = raw.get("results") if isinstance(raw, Mapping) else None
        if not isinstance(results, Mapping):
            raise LmEvalRuntimeError("lm-eval results JSON needs a results object")
        if candidate_digest is not None:
            if _candidate_digest(candidate, required=True) != candidate_digest:
                raise LmEvalRuntimeError("lm-eval candidate changed during evaluation")
            native_digest = raw.get("model_fingerprint")
            if native_digest is not None and native_digest != candidate_digest:
                raise LmEvalRuntimeError("lm-eval native model fingerprint differs from candidate")
        metrics = _numeric_metrics(results)
        if not metrics:
            raise LmEvalRuntimeError("lm-eval results contain no numeric metrics")
        # The official CLI chooses splits through task definitions, not a
        # --split flag. Verify its actual task configs rather than silently
        # claiming that the target's declared split was executed.
        actual_splits = {}
        if self.native_cli:
            configs = raw.get("configs") or {}
            for task in results:
                config = configs.get(task)
                if not isinstance(config, Mapping):
                    raise LmEvalRuntimeError("lm-eval results lack the executed task configuration")
                actual = config.get("test_split") or config.get("validation_split")
                actual_splits[str(task)] = actual
                if target.get("split") and actual != target["split"]:
                    raise LmEvalRuntimeError(f"lm-eval task {task} executed split={actual!r}, expected {target['split']!r}")
        metadata = {"library": "lm-evaluation-harness", "returncode": proc.returncode,
                    "samples": raw.get("n-samples", {}), "task_versions": raw.get("versions", {}),
                    "actual_splits": actual_splits}
        receipt_path = run / "receipt.json"
        receipt_raw = {
            "schema": "rsiplat.evaluator_receipt.v1",
            "adapter": self.name,
            "evaluator_fingerprint": self.evaluator_fingerprint,
            "model_fingerprint": candidate_digest or raw.get("model_fingerprint"),
            "metrics": metrics,
            "source_results": str(results_path),
            "metadata": metadata,
        }
        receipt_path.write_text(json.dumps(receipt_raw, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        receipt = EvaluationReceipt(
            adapter=self.name,
            evaluator_fingerprint=self.evaluator_fingerprint,
            model_fingerprint=(candidate_digest or (None if raw.get("model_fingerprint") is None else str(raw["model_fingerprint"]))),
            metrics=metrics,
            artifact=str(receipt_path),
            metadata=metadata,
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
