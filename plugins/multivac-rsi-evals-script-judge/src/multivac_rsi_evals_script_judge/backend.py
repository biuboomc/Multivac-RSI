"""Execution backend and adapter for caller-supplied judge scripts (E5).

Runs a Host-frozen judge script/bundle against a Host-frozen candidate and
Host-frozen split data, either as an isolated local subprocess or inside a
generic compute lease (Role.HEVAL) on any registered compute backend.

Every receipt carries:
* ``metadata["judge_identity"]``: cryptographic digest of the frozen judge
  bundle plus canonical command template, name, and version.
* ``metadata["judge_dispersion"]``: per-metric repeat statistics (``n``,
  ``mean``, ``std``, ``min``, ``max``, ``range``, ``values``, ``seeds``,
  ``consistent``) so callers can separate true candidate gains from judge
  variance (including stochastic or LLM-as-a-judge scorers).
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys
import tempfile
from typing import Any, Mapping, Sequence

from multivac_rsi.adapters import EvaluationReceipt
from multivac_rsi.artifacts import path_identity
from multivac_rsi.compute.lease import LeaseSpec, Role
from multivac_rsi.evaluation_backend import (
    EvaluationExecutionError,
    ThreadedEvaluationBackend,
)

NAME = "script_judge"
SAFE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
ALLOWED_PLACEHOLDERS = (
    "{python}",
    "{judge}",
    "{candidate}",
    "{split}",
    "{data}",
    "{out}",
    "{repeat}",
    "{seed}",
    "{workdir}",
)
AGGREGATES = ("mean", "median")
DIRECTIONS = ("maximize", "minimize")
MAX_REPEATS = 25
MAX_NOTES_CHARS = 2000


def is_bytecode(path: Path) -> bool:
    return "__pycache__" in path.parts or path.suffix in {".pyc", ".pyo"}


def ignore_bytecode(_directory: str, names: Sequence[str]) -> set[str]:
    return {n for n in names if n == "__pycache__" or n.endswith((".pyc", ".pyo"))}


def clean_path_digest(path: Path) -> str:
    """Deterministic SHA-256 of a file or directory, ignoring Python bytecode."""
    path = Path(path).resolve()
    if path.is_file():
        return hashlib.sha256(path.read_bytes()).hexdigest()
    if not path.is_dir():
        raise ValueError("path must be an existing file or directory: " + str(path))
    hasher = hashlib.sha256()
    for item in sorted(path.rglob("*")):
        rel = item.relative_to(path)
        if is_bytecode(rel):
            continue
        if item.is_symlink():
            raise ValueError("source data must not contain symlinks: " + rel.as_posix())
        if item.is_file():
            hasher.update(rel.as_posix().encode("utf-8"))
            hasher.update(b"\0")
            hasher.update(hashlib.sha256(item.read_bytes()).digest())
            hasher.update(b"\n")
    return hasher.hexdigest()


def judge_identity_record(
    *,
    name: str,
    version: str,
    bundle_sha256: str,
    argv: Sequence[str],
    env: Mapping[str, str],
) -> dict[str, Any]:
    canonical = {
        "name": str(name),
        "version": str(version),
        "bundle_sha256": str(bundle_sha256),
        "argv": list(argv),
        "env": {str(k): str(v) for k, v in sorted(env.items())},
    }
    sha = hashlib.sha256(
        json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return {
        "name": canonical["name"],
        "version": canonical["version"],
        "sha256": sha,
        "bundle_sha256": canonical["bundle_sha256"],
        "argv": canonical["argv"],
    }


def evaluator_fingerprint(protocol: Mapping[str, Any]) -> str:
    payload = {
        "adapter": NAME,
        "candidate_kind": protocol["candidate_kind"],
        "judge_identity": protocol["judge_identity"],
        "splits": protocol["splits"],
        "metrics": protocol["metrics"],
        "repeats": protocol["repeats"],
        "final_repeats": protocol["final_repeats"],
        "seeds": protocol["seeds"],
        "dispersion_max_std": protocol["dispersion_max_std"],
        "execution": protocol["execution"],
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def script_judge_capabilities(candidate_kind: str) -> dict[str, Any]:
    return {
        "api_version": "multivac_rsi.evaluation_backend.v1",
        "adapter": NAME,
        "candidate_kind": candidate_kind,
        "execution_mode": "async",
        "capabilities": ["asynchronous", "cancel_pending", "resume_completed"],
    }


def _candidate_path(candidate: object) -> Path:
    if isinstance(candidate, Path):
        return candidate
    if isinstance(candidate, str) and candidate:
        return Path(candidate)
    if isinstance(candidate, Mapping):
        for key in ("candidate_path", "artifact_path", "path"):
            val = candidate.get(key)
            if isinstance(val, (str, Path)) and str(val):
                return Path(val)
    raise EvaluationExecutionError(
        "candidate must provide an existing frozen path",
        kind="candidate",
        retryable=False,
        code="invalid_candidate",
    )


def _assert_not_live_agent_root(candidate_path: Path, forbidden_root: object) -> None:
    if not forbidden_root:
        return
    try:
        cand_resolved = candidate_path.resolve()
        forb_resolved = Path(str(forbidden_root)).resolve()
    except OSError:
        return
    if cand_resolved == forb_resolved or forb_resolved in cand_resolved.parents:
        raise EvaluationExecutionError(
            "refusing to score live agent workspace directly; candidate must be Host-frozen",
            kind="evaluator",
            retryable=False,
            code="live_workspace_forbidden",
        )


def _render_argv(template: Sequence[str], mapping: Mapping[str, str]) -> list[str]:
    rendered: list[str] = []
    for token in template:
        out = token
        for placeholder, value in mapping.items():
            out = out.replace(placeholder, value)
        rendered.append(out)
    return rendered


def _parse_judge_output(out_file: Path, stdout_text: str, declared_metrics: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    payload: Any = None
    if out_file.is_file() and out_file.stat().st_size > 0:
        try:
            payload = json.loads(out_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise EvaluationExecutionError(
                "judge output file is not valid JSON: " + str(exc),
                kind="evaluator",
                retryable=False,
                code="invalid_judge_output",
            ) from exc
    else:
        lines = [ln.strip() for ln in stdout_text.splitlines() if ln.strip()]
        for line in reversed(lines):
            if line.startswith("{") and line.endswith("}"):
                try:
                    payload = json.loads(line)
                    break
                except json.JSONDecodeError:
                    continue
    if not isinstance(payload, dict):
        raise EvaluationExecutionError(
            "judge did not produce a JSON object in --out or stdout",
            kind="evaluator",
            retryable=False,
            code="missing_judge_output",
        )
    raw_metrics = payload.get("metrics")
    if not isinstance(raw_metrics, Mapping):
        raise EvaluationExecutionError(
            "judge JSON output must contain a metrics object",
            kind="evaluator",
            retryable=False,
            code="missing_metrics",
        )
    parsed_metrics: dict[str, float] = {}
    for spec in declared_metrics:
        mid = str(spec["id"])
        if mid not in raw_metrics:
            raise EvaluationExecutionError(
                "judge output is missing declared metric: " + mid,
                kind="evaluator",
                retryable=False,
                code="missing_metric",
            )
        val = raw_metrics[mid]
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
            raise EvaluationExecutionError(
                "judge metric must be a finite number: " + mid,
                kind="evaluator",
                retryable=False,
                code="invalid_metric_value",
            )
        parsed_metrics[mid] = float(val)
    per_task = payload.get("per_task")
    if per_task is not None and not isinstance(per_task, Mapping):
        per_task = None
    notes = payload.get("notes")
    if isinstance(notes, str) and len(notes) > MAX_NOTES_CHARS:
        notes = notes[:MAX_NOTES_CHARS]
    elif not isinstance(notes, str):
        notes = ""
    return {
        "metrics": parsed_metrics,
        "per_task": dict(per_task) if isinstance(per_task, Mapping) else None,
        "notes": notes,
    }


def _aggregate_repeats(
    repeat_outputs: Sequence[Mapping[str, Any]],
    declared_metrics: Sequence[Mapping[str, Any]],
    seeds: Sequence[int],
    dispersion_max_std: float | None,
) -> tuple[dict[str, float], dict[str, dict[str, Any]]]:
    aggregated: dict[str, float] = {}
    dispersion: dict[str, dict[str, Any]] = {}
    n = len(repeat_outputs)
    for spec in declared_metrics:
        mid = str(spec["id"])
        agg_mode = str(spec.get("aggregate", "mean"))
        vals = [float(out["metrics"][mid]) for out in repeat_outputs]
        mean_val = float(statistics.fmean(vals))
        value = float(statistics.median(vals)) if agg_mode == "median" else mean_val
        std_val = float(statistics.pstdev(vals)) if n > 1 else 0.0
        min_val = float(min(vals))
        max_val = float(max(vals))
        rng = float(max_val - min_val)
        if n <= 1:
            consistent = True
        elif dispersion_max_std is not None:
            consistent = std_val <= float(dispersion_max_std)
        else:
            consistent = std_val == 0.0
        aggregated[mid] = value
        dispersion[mid] = {
            "n": n,
            "aggregate": agg_mode,
            "value": value,
            "mean": mean_val,
            "std": std_val,
            "min": min_val,
            "max": max_val,
            "range": rng,
            "values": vals,
            "seeds": list(seeds),
            "consistent": consistent,
        }
    return aggregated, dispersion


class ScriptJudgeRunner:
    """Executes the frozen caller-supplied judge locally or via compute lease."""

    def __init__(
        self,
        protocol: Mapping[str, Any],
        *,
        judge_root: Path,
        splits_root: Path,
        eval_host: object | None = None,
    ):
        self.protocol = dict(protocol)
        self.judge_root = Path(judge_root)
        self.splits_root = Path(splits_root)
        self.eval_host = eval_host

    def _verify_frozen_inputs(self, split: str) -> tuple[Path, Path]:
        if split not in self.protocol["splits"]:
            raise EvaluationExecutionError(
                "unknown split requested: " + split,
                kind="evaluator",
                retryable=False,
                code="unknown_split",
            )
        judge_path = self.judge_root / self.protocol["judge"]["entry_rel"]
        if not judge_path.exists():
            raise EvaluationExecutionError(
                "frozen judge path is missing",
                kind="evaluator",
                retryable=False,
                code="missing_judge",
            )
        actual_judge_sha = clean_path_digest(self.judge_root)
        expected_judge_sha = self.protocol["judge_identity"]["bundle_sha256"]
        if actual_judge_sha != expected_judge_sha:
            raise EvaluationExecutionError(
                "frozen judge bundle digest mismatch",
                kind="evaluator",
                retryable=False,
                code="judge_digest_mismatch",
            )
        split_meta = self.protocol["splits"][split]
        split_path = self.splits_root / split / split_meta["entry_rel"]
        if not split_path.exists():
            raise EvaluationExecutionError(
                "frozen split data is missing: " + split,
                kind="evaluator",
                retryable=False,
                code="missing_split_data",
            )
        actual_split_sha = clean_path_digest(self.splits_root / split)
        if actual_split_sha != split_meta["sha256"]:
            raise EvaluationExecutionError(
                "frozen split digest mismatch: " + split,
                kind="evaluator",
                retryable=False,
                code="split_digest_mismatch",
            )
        return judge_path, split_path

    def _build_env(self, split: str, repeat_idx: int, seed: int) -> dict[str, str]:
        env: dict[str, str] = {}
        for base_key in ("PATH", "LANG", "LC_ALL", "HOME", "TMPDIR"):
            if base_key in os.environ:
                env[base_key] = os.environ[base_key]
        for pass_key in self.protocol["judge"].get("pass_env", ()):
            if pass_key in os.environ:
                env[pass_key] = os.environ[pass_key]
        for k, v in self.protocol["judge"].get("env", {}).items():
            env[str(k)] = str(v)
        env["MULTIVAC_JUDGE_SPLIT"] = str(split)
        env["MULTIVAC_JUDGE_REPEAT"] = str(repeat_idx)
        env["MULTIVAC_JUDGE_SEED"] = str(seed)
        return env

    def _run_local_repeat(
        self,
        *,
        judge_path: Path,
        split_path: Path,
        candidate_path: Path,
        split: str,
        repeat_idx: int,
        seed: int,
    ) -> dict[str, Any]:
        timeout_s = float(self.protocol["judge"]["timeout_s"])
        with tempfile.TemporaryDirectory(prefix="multivac_script_judge_") as tmp:
            workdir = Path(tmp)
            out_file = workdir / "judge_output.json"
            argv = _render_argv(
                self.protocol["judge"]["argv"],
                {
                    "{python}": sys.executable,
                    "{judge}": str(judge_path),
                    "{candidate}": str(candidate_path),
                    "{split}": str(split),
                    "{data}": str(split_path),
                    "{out}": str(out_file),
                    "{repeat}": str(repeat_idx),
                    "{seed}": str(seed),
                    "{workdir}": str(workdir),
                },
            )
            env = self._build_env(split, repeat_idx, seed)
            try:
                proc = subprocess.run(
                    argv,
                    cwd=str(workdir),
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=timeout_s,
                    check=False,
                )
            except subprocess.TimeoutExpired as exc:
                raise EvaluationExecutionError(
                    f"judge script timed out after {timeout_s:.1f}s on repeat {repeat_idx}",
                    kind="evaluator",
                    retryable=True,
                    code="judge_timeout",
                ) from exc
            except OSError as exc:
                raise EvaluationExecutionError(
                    "failed to launch judge command: " + str(exc),
                    kind="evaluator",
                    retryable=False,
                    code="judge_launch_error",
                ) from exc
            if proc.returncode != 0:
                stderr_tail = (proc.stderr or "").strip()[-400:]
                raise EvaluationExecutionError(
                    f"judge exited with code {proc.returncode}: {stderr_tail}",
                    kind="evaluator",
                    retryable=False,
                    code="judge_nonzero_exit",
                )
            return _parse_judge_output(out_file, proc.stdout or "", self.protocol["metrics"])

    def _run_compute_repeat(
        self,
        *,
        judge_path: Path,
        split_path: Path,
        candidate_path: Path,
        split: str,
        repeat_idx: int,
        seed: int,
    ) -> dict[str, Any]:
        if self.eval_host is None:
            raise EvaluationExecutionError(
                "compute execution requested without an evaluator compute host",
                kind="infrastructure",
                retryable=False,
                code="missing_evaluator_host",
            )
        compute = getattr(self.eval_host, "compute", None)
        if compute is None:
            raise EvaluationExecutionError(
                "evaluator host has no compute client",
                kind="infrastructure",
                retryable=False,
                code="missing_compute_client",
            )
        res = self.protocol.get("resources") or {}
        timeout_s = float(self.protocol["judge"]["timeout_s"])
        spec = LeaseSpec(
            role=Role.HEVAL,
            cpu=int(res.get("cpu", 2)),
            mem_gb=int(res.get("mem_gb", 4)),
            disk_gb=int(res.get("disk_gb", 10)),
            gpu=int(res.get("gpu", 0)),
            image=res.get("image"),
            timeout_s=int(max(timeout_s + 120, 180)),
            label="script-judge-" + str(split),
        )
        remote_root = "/tmp/multivac_script_judge"
        remote_judge = remote_root + "/judge/" + self.protocol["judge"]["entry_rel"]
        remote_data = remote_root + "/data/" + self.protocol["splits"][split]["entry_rel"]
        remote_cand = remote_root + "/candidate"
        remote_out = remote_root + "/judge_output.json"
        remote_work = remote_root + "/work"
        with compute.lease(spec) as lease_id:
            compute.exec(lease_id, ["sh", "-c", "mkdir -p " + remote_root + "/judge " + remote_root + "/data " + remote_work], timeout_s=60)
            compute.put(lease_id, self.judge_root, remote_root + "/judge")
            compute.put(lease_id, self.splits_root / split, remote_root + "/data")
            compute.put(lease_id, candidate_path, remote_cand)
            argv = _render_argv(
                self.protocol["judge"]["argv"],
                {
                    "{python}": str(res.get("python", "python3")),
                    "{judge}": remote_judge,
                    "{candidate}": remote_cand,
                    "{split}": str(split),
                    "{data}": remote_data,
                    "{out}": remote_out,
                    "{repeat}": str(repeat_idx),
                    "{seed}": str(seed),
                    "{workdir}": remote_work,
                },
            )
            result = compute.exec(
                lease_id,
                argv,
                cwd=remote_work,
                env=self._build_env(split, repeat_idx, seed),
                timeout_s=int(timeout_s),
            )
            exit_code = int(getattr(result, "exit_code", getattr(result, "returncode", 1)))
            stdout_text = str(getattr(result, "stdout", "") or "")
            stderr_text = str(getattr(result, "stderr", "") or "")
            if exit_code != 0:
                raise EvaluationExecutionError(
                    f"compute judge exited with code {exit_code}: {stderr_text.strip()[-400:]}",
                    kind="evaluator",
                    retryable=False,
                    code="judge_nonzero_exit",
                )
            with tempfile.TemporaryDirectory(prefix="multivac_script_judge_get_") as tmp:
                local_out = Path(tmp) / "judge_output.json"
                try:
                    compute.get(lease_id, remote_out, local_out)
                except Exception:
                    pass
                return _parse_judge_output(local_out, stdout_text, self.protocol["metrics"])

    def evaluate(
        self,
        *,
        candidate_path: Path,
        split: str,
        run_dir: Path,
    ) -> dict[str, Any]:
        judge_path, split_path = self._verify_frozen_inputs(split)
        is_final = split == self.protocol["split_names"]["final"]
        k = int(self.protocol["final_repeats"] if is_final else self.protocol["repeats"])
        configured_seeds = list(self.protocol["seeds"])
        seeds = [configured_seeds[i] if i < len(configured_seeds) else i for i in range(k)]

        repeat_outputs: list[dict[str, Any]] = []
        mode = self.protocol["execution"]
        for idx, seed in enumerate(seeds):
            if mode == "compute":
                out = self._run_compute_repeat(
                    judge_path=judge_path,
                    split_path=split_path,
                    candidate_path=candidate_path,
                    split=split,
                    repeat_idx=idx,
                    seed=seed,
                )
            else:
                out = self._run_local_repeat(
                    judge_path=judge_path,
                    split_path=split_path,
                    candidate_path=candidate_path,
                    split=split,
                    repeat_idx=idx,
                    seed=seed,
                )
            repeat_outputs.append(out)

        metrics, dispersion = _aggregate_repeats(
            repeat_outputs,
            self.protocol["metrics"],
            seeds,
            self.protocol["dispersion_max_std"],
        )
        per_task_last = repeat_outputs[-1]["per_task"] if repeat_outputs else None
        notes_list = [out["notes"] for out in repeat_outputs if out["notes"]]
        run_dir.mkdir(parents=True, exist_ok=True)
        record = {
            "schema_version": "multivac_rsi.script_judge_receipt.v1",
            "split": split,
            "candidate_sha256": path_identity(candidate_path)["sha256"],
            "metrics": metrics,
            "judge_identity": dict(self.protocol["judge_identity"]),
            "judge_dispersion": dispersion,
            "repeats": k,
            "seeds": seeds,
            "per_task": per_task_last,
            "notes": notes_list[-1] if notes_list else "",
        }
        receipt_path = run_dir / "private_replay_receipt.json"
        receipt_path.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return {
            "metrics": metrics,
            "artifact": str(receipt_path),
            "model_fingerprint": record["candidate_sha256"],
            "metadata": {
                "split": split,
                "judge_identity": record["judge_identity"],
                "judge_dispersion": dispersion,
                "repeats": k,
                "seeds": seeds,
                **({"per_task": per_task_last} if per_task_last is not None else {}),
                **({"notes": record["notes"]} if record["notes"] else {}),
            },
        }


class ScriptJudgeAdapter:
    """EvaluationAdapter bridging ScriptJudgeRunner to EvalBroker / ConfiguredTaskSetup."""

    name = NAME

    def __init__(self, runner: ScriptJudgeRunner, protocol: Mapping[str, Any], fingerprint: str):
        self.runner = runner
        self.protocol = dict(protocol)
        self.fingerprint = str(fingerprint)
        self._last_receipt: EvaluationReceipt | None = None

    def validate_target(self, target: Mapping[str, Any]) -> None:
        split = target.get("split")
        if not isinstance(split, str) or split not in self.protocol["splits"]:
            raise ValueError("script-judge target split is not declared: " + repr(split))

    def prepare(self, target: Mapping[str, object], *, run_dir: Path) -> object:
        self.validate_target(target)
        return {"split": target["split"], "evaluator_fingerprint": self.fingerprint}

    def score(self, candidate: object, target: Mapping[str, object], *, run_dir: Path) -> EvaluationReceipt:
        self.validate_target(target)
        cand_path = _candidate_path(candidate)
        if not cand_path.exists():
            raise EvaluationExecutionError(
                "candidate path does not exist",
                kind="candidate",
                retryable=False,
                code="missing_candidate",
            )
        _assert_not_live_agent_root(cand_path, target.get("forbidden_agent_root"))
        split = str(target["split"])
        outcome = self.runner.evaluate(candidate_path=cand_path, split=split, run_dir=Path(run_dir))
        receipt = EvaluationReceipt(
            adapter=NAME,
            evaluator_fingerprint=self.fingerprint,
            model_fingerprint=outcome["model_fingerprint"],
            metrics=outcome["metrics"],
            artifact=outcome["artifact"],
            metadata=outcome["metadata"],
        )
        self._last_receipt = receipt
        return receipt

    def receipt(self) -> EvaluationReceipt | None:
        return self._last_receipt

    def project_feedback(self, receipt: EvaluationReceipt, *, policy: Mapping[str, object]) -> Mapping[str, object]:
        public_ids = {
            str(m["id"]) for m in self.protocol["metrics"] if m.get("public", True) is not False
        }
        visible_metrics = {
            k: v for k, v in receipt.metrics.items() if k in public_ids
        }
        meta = receipt.metadata if isinstance(receipt.metadata, Mapping) else {}
        ji = meta.get("judge_identity") if isinstance(meta.get("judge_identity"), Mapping) else {}
        disp = meta.get("judge_dispersion") if isinstance(meta.get("judge_dispersion"), Mapping) else {}
        visible_disp = {k: v for k, v in disp.items() if k in public_ids}
        projected: dict[str, object] = {
            "metrics": visible_metrics,
            "judge_identity": {
                "name": ji.get("name"),
                "version": ji.get("version"),
                "sha256": ji.get("sha256"),
            },
            "judge_dispersion": visible_disp,
        }
        if isinstance(meta.get("notes"), str) and meta["notes"]:
            projected["notes"] = meta["notes"][:MAX_NOTES_CHARS]
        split = meta.get("split")
        if (
            self.protocol.get("feedback_detail") == "measure"
            and split != self.protocol["split_names"]["final"]
            and isinstance(meta.get("per_task"), Mapping)
        ):
            projected["per_task"] = dict(meta["per_task"])
        return projected


def register_script_judge_evaluation(
    registry,
    *,
    runner: ScriptJudgeRunner,
    protocol: Mapping[str, Any],
    max_parallel_evaluations: int = 1,
) -> str:
    fingerprint = evaluator_fingerprint(protocol)

    def adapter(target):
        instance = ScriptJudgeAdapter(runner, protocol, fingerprint)
        instance.validate_target(target)
        return instance

    def backend(target):
        adapter(target)
        return ThreadedEvaluationBackend(
            adapter,
            script_judge_capabilities(protocol["candidate_kind"]),
            max_workers=max(1, int(max_parallel_evaluations)),
        )

    registry.register("evaluation", NAME, adapter)
    registry.register("evaluation_backend", NAME, backend)
    return fingerprint
