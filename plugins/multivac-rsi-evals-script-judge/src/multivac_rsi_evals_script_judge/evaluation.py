"""Caller-supplied script judge task evaluation plugin (``script-judge``).

Designed for external callers and external Agents who want to hand a custom
problem to Multivac-RSI without writing a custom Python evaluation plugin.
The caller supplies:

* a judge script or directory (``judge.path`` + ``judge.argv``),
* named splits (at minimum a gate ``feedback_split`` and a Host-sealed
  ``final_split`` that is never staged into the Agent workspace),
* declared ``metrics`` (with ``direction`` and optional ``aggregate``),
* optional repeat counts (``repeats`` / ``final_repeats``) so every receipt
  records both cryptographic ``judge_identity`` and numeric
  ``judge_dispersion``.
"""
from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path, PurePosixPath
import shutil
from typing import Any, Mapping, Sequence

from multivac_rsi.artifacts import path_identity
from multivac_rsi_evals_script_judge.backend import (
    AGGREGATES,
    ALLOWED_PLACEHOLDERS,
    DIRECTIONS,
    MAX_REPEATS,
    NAME,
    SAFE_ID,
    ScriptJudgeRunner,
    clean_path_digest,
    evaluator_fingerprint,
    ignore_bytecode,
    judge_identity_record,
    register_script_judge_evaluation,
)


def _safe_rel(raw: object, label: str) -> str:
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError(label + " must be a non-empty relative path")
    value = raw.strip()
    path = PurePosixPath(value)
    if path.is_absolute() or ".." in path.parts or path.as_posix() != value:
        raise ValueError(label + " must be a plain relative path without ..")
    return value


def _validate_argv(raw: object) -> list[str]:
    if not isinstance(raw, list) or not raw or any(not isinstance(t, str) or not t for t in raw):
        raise ValueError("judge.argv must be a non-empty list of strings")
    for token in raw:
        rest = token
        for ph in ALLOWED_PLACEHOLDERS:
            rest = rest.replace(ph, "")
        if "{" in rest or "}" in rest:
            raise ValueError("judge.argv contains an unknown placeholder: " + token)
    return list(raw)


def _validate_metrics(raw: object) -> list[dict[str, Any]]:
    if not isinstance(raw, list) or not raw:
        raise ValueError("metrics must be a non-empty list of metric declarations")
    parsed: list[dict[str, Any]] = []
    seen: set[str] = set()
    primary_indices: list[int] = []
    for idx, item in enumerate(raw):
        if not isinstance(item, Mapping):
            raise ValueError("each metric entry must be an object")
        mid = item.get("id")
        if not isinstance(mid, str) or not SAFE_ID.fullmatch(mid):
            raise ValueError("metric.id must be a safe identifier: " + repr(mid))
        if mid in seen:
            raise ValueError("duplicate metric.id: " + mid)
        seen.add(mid)
        direction = item.get("direction", "maximize")
        if direction not in DIRECTIONS:
            raise ValueError("metric.direction must be maximize or minimize: " + repr(direction))
        aggregate = item.get("aggregate", "mean")
        if aggregate not in AGGREGATES:
            raise ValueError("metric.aggregate must be mean or median: " + repr(aggregate))
        is_primary = bool(item.get("primary", False))
        if is_primary:
            primary_indices.append(idx)
        parsed.append({
            "id": mid,
            "direction": direction,
            "aggregate": aggregate,
            "public": bool(item.get("public", True)),
            "primary": is_primary,
        })
    if len(primary_indices) > 1:
        raise ValueError("at most one metric may set primary=true")
    if primary_indices:
        p = primary_indices[0]
        if p != 0:
            parsed.insert(0, parsed.pop(p))
    else:
        parsed[0]["primary"] = True
    return parsed


def _copy_entry(src: Path, dst_root: Path) -> str:
    """Copy a file or directory into dst_root, returning its entry relative path."""
    dst_root.mkdir(parents=True, exist_ok=True)
    if src.is_symlink():
        raise ValueError("source data must not contain symlinks: " + str(src))
    if src.is_file():
        dst = dst_root / src.name
        shutil.copy2(src, dst)
        return src.name
    if src.is_dir():
        dst = dst_root / src.name
        shutil.copytree(src, dst, ignore=ignore_bytecode)
        return src.name
    raise ValueError("judge/split source path not found: " + str(src))


class ScriptJudgeEvaluation:
    """Caller-supplied script judge evaluation plugin with identity and dispersion."""

    @classmethod
    def evaluation_shape(cls):
        return ("script_judge", ("script",), ("code",))

    @classmethod
    def catalog_entry(cls):
        from multivac_rsi.library_catalog import LibraryEntry
        return LibraryEntry(
            "eval",
            "script_judge",
            "multivac_rsi",
            "score candidates with a caller-supplied frozen judge script and repeat dispersion",
            status="implemented",
            entrypoint="registered:multivac_rsi.task_evaluations:script-judge",
            notes="E5 caller-supplied judge with judge_identity and judge_dispersion metadata",
        )

    def __init__(
        self,
        *,
        judge: Mapping[str, Any],
        splits: Mapping[str, str],
        metrics: Sequence[Mapping[str, Any]],
        source: str | None = None,
        feedback_split: str = "practice",
        final_split: str = "sealed",
        agent_split: str | None = "practice",
        suite: str = "script-judge",
        candidate_kind: str = "code",
        reference_id: str | None = None,
        repeats: int = 1,
        final_repeats: int | None = None,
        seeds: Sequence[int] | None = None,
        dispersion_max_std: float | None = None,
        feedback_detail: str = "measure",
        execution: str = "local",
        evaluator_compute: Mapping[str, Any] | None = None,
        image: str | None = None,
        python: str = "python3",
        cpu: int = 2,
        mem_gb: int = 4,
        disk_gb: int = 10,
        gpu: int = 0,
        max_candidate_mb: int = 256,
        max_parallel_evaluations: int = 1,
        max_evaluator_leases: int = 64,
    ):
        if not isinstance(judge, Mapping):
            raise ValueError("judge must be an object")
        judge_path = _safe_rel(judge.get("path"), "judge.path")
        judge_argv = _validate_argv(judge.get("argv"))
        timeout_s = judge.get("timeout_s", 300)
        if isinstance(timeout_s, bool) or not isinstance(timeout_s, (int, float)) or timeout_s <= 0:
            raise ValueError("judge.timeout_s must be positive")
        judge_env = judge.get("env", {})
        if not isinstance(judge_env, Mapping) or any(
            not isinstance(k, str) or not isinstance(v, str) for k, v in judge_env.items()
        ):
            raise ValueError("judge.env must map strings to strings")
        pass_env = judge.get("pass_env", [])
        if not isinstance(pass_env, list) or any(not isinstance(k, str) or not k for k in pass_env):
            raise ValueError("judge.pass_env must be a list of environment variable names")
        self.judge_cfg = {
            "path": judge_path,
            "argv": judge_argv,
            "timeout_s": float(timeout_s),
            "env": {str(k): str(v) for k, v in judge_env.items()},
            "pass_env": list(pass_env),
            "name": str(judge.get("name", "caller-judge")),
            "version": str(judge.get("version", "1")),
        }

        if not isinstance(splits, Mapping) or not splits:
            raise ValueError("splits must map split names to relative paths")
        self.split_paths = {str(k): _safe_rel(v, f"splits.{k}") for k, v in splits.items()}
        for key in self.split_paths:
            if not SAFE_ID.fullmatch(key):
                raise ValueError("split name must be a safe identifier: " + repr(key))
        if feedback_split not in self.split_paths:
            raise ValueError("feedback_split is not declared in splits: " + repr(feedback_split))
        if final_split not in self.split_paths:
            raise ValueError("final_split is not declared in splits: " + repr(final_split))
        if agent_split is not None:
            if agent_split not in self.split_paths:
                raise ValueError("agent_split is not declared in splits: " + repr(agent_split))
            if agent_split == final_split:
                raise ValueError("agent_split must never equal final_split (sealed split cannot be staged to Agent)")
        self.split_names = {
            "agent": agent_split,
            "feedback": feedback_split,
            "final": final_split,
        }

        self.metrics = _validate_metrics(list(metrics))
        self.source = source
        self.suite = str(suite)
        if not isinstance(candidate_kind, str) or not SAFE_ID.fullmatch(candidate_kind):
            raise ValueError("candidate_kind must be a safe identifier")
        self.candidate_kind = candidate_kind
        self.reference_id = str(reference_id) if reference_id else None

        if isinstance(repeats, bool) or not isinstance(repeats, int) or not 1 <= repeats <= MAX_REPEATS:
            raise ValueError(f"repeats must be an integer between 1 and {MAX_REPEATS}")
        self.repeats = repeats
        if final_repeats is None:
            self.final_repeats = repeats
        else:
            if isinstance(final_repeats, bool) or not isinstance(final_repeats, int) or not 1 <= final_repeats <= MAX_REPEATS:
                raise ValueError(f"final_repeats must be an integer between 1 and {MAX_REPEATS}")
            self.final_repeats = final_repeats

        max_k = max(self.repeats, self.final_repeats)
        if seeds is None:
            self.seeds = list(range(max_k))
        else:
            if not isinstance(seeds, (list, tuple)) or any(isinstance(s, bool) or not isinstance(s, int) for s in seeds):
                raise ValueError("seeds must be a list of integers")
            self.seeds = list(seeds)

        if dispersion_max_std is not None:
            if isinstance(dispersion_max_std, bool) or not isinstance(dispersion_max_std, (int, float)) or dispersion_max_std < 0:
                raise ValueError("dispersion_max_std must be a non-negative number")
            self.dispersion_max_std: float | None = float(dispersion_max_std)
        else:
            self.dispersion_max_std = None

        if feedback_detail not in {"measure", "summary"}:
            raise ValueError("feedback_detail must be measure or summary")
        self.feedback_detail = feedback_detail

        if execution not in {"local", "compute"}:
            raise ValueError("execution must be local or compute")
        self.execution = execution
        self.compute_config = dict(evaluator_compute) if isinstance(evaluator_compute, Mapping) else None
        if self.execution == "compute":
            if self.compute_config is None:
                raise ValueError("execution=compute requires evaluator_compute configuration")
            if not isinstance(image, str) or not image.strip():
                raise ValueError("execution=compute requires a non-empty image")
        self.resources = {
            "image": image,
            "python": str(python),
            "cpu": int(cpu),
            "mem_gb": int(mem_gb),
            "disk_gb": int(disk_gb),
            "gpu": int(gpu),
        }
        self.max_candidate_bytes = int(max_candidate_mb) << 20
        self.max_parallel_evaluations = max(1, int(max_parallel_evaluations))
        self.max_evaluator_leases = max(1, int(max_evaluator_leases))

        self.resolver = None
        self.backend = None
        self.eval_host = None
        self.data: dict[str, Any] = {}
        self.protocol: dict[str, Any] = {}
        self.fingerprint: str = ""
        self.private: Path | None = None

    def configure_compute(self, resolver) -> None:
        self.resolver = resolver

    def metric_directions(self) -> dict[str, str]:
        return {m["id"]: m["direction"] for m in self.metrics}

    def evaluation_fields(self) -> dict[str, Any]:
        return {
            "adapter": NAME,
            "candidate_kind": self.candidate_kind,
            "backend_api_version": "multivac_rsi.evaluation_backend.v1",
            "execution_mode": "async",
            "required_capabilities": ["asynchronous"],
        }

    def _resolve_root(self, context) -> Path:
        if self.source is not None:
            sources = getattr(context, "sources", {}) or {}
            if self.source not in sources:
                raise ValueError("script-judge source is not a configured source: " + self.source)
            entry = sources[self.source]
            root = entry.path if hasattr(entry, "path") else Path(entry)
            return Path(root).resolve()
        pkg = getattr(context, "package", None)
        pkg_root = getattr(pkg, "root", None) or getattr(context, "package_root", None)
        if pkg_root is None:
            raise ValueError("script-judge requires either source or a task package root")
        return Path(pkg_root).resolve()

    def _resolve_under(self, root: Path, rel: str, label: str) -> Path:
        candidate = (root / rel).resolve()
        try:
            candidate.relative_to(root)
        except ValueError as exc:
            raise ValueError(label + " escapes its source root: " + rel) from exc
        if not candidate.exists():
            raise ValueError(label + " path not found: " + rel)
        if candidate.is_symlink():
            raise ValueError("source data must not contain symlinks: " + rel)
        return candidate

    def prepare(self, context) -> dict[str, Any]:
        root = self._resolve_root(context)
        judge_src = self._resolve_under(root, self.judge_cfg["path"], "judge.path")
        split_srcs: dict[str, Path] = {}
        split_digests: dict[str, dict[str, str]] = {}
        for name, rel in sorted(self.split_paths.items()):
            path = self._resolve_under(root, rel, f"splits.{name}")
            split_srcs[name] = path
            split_digests[name] = {
                "entry_rel": path.name,
                "sha256": clean_path_digest(path),
            }

        bundle_sha = clean_path_digest(judge_src)
        j_identity = judge_identity_record(
            name=self.judge_cfg["name"],
            version=self.judge_cfg["version"],
            bundle_sha256=bundle_sha,
            argv=self.judge_cfg["argv"],
            env=self.judge_cfg["env"],
        )

        if self.execution == "compute":
            from multivac_rsi.compute.resolver import ComputeBackendResolver
            self.backend = (self.resolver or ComputeBackendResolver()).create(self.compute_config)

        self.data = {"judge": judge_src, "splits": split_srcs}
        self.protocol = {
            "candidate_kind": self.candidate_kind,
            "judge": {
                **self.judge_cfg,
                "entry_rel": judge_src.name,
            },
            "judge_identity": j_identity,
            "splits": split_digests,
            "split_names": dict(self.split_names),
            "metrics": [dict(m) for m in self.metrics],
            "repeats": self.repeats,
            "final_repeats": self.final_repeats,
            "seeds": list(self.seeds),
            "dispersion_max_std": self.dispersion_max_std,
            "feedback_detail": self.feedback_detail,
            "execution": self.execution,
            "resources": dict(self.resources),
        }
        self.fingerprint = evaluator_fingerprint(self.protocol)

        target: dict[str, Any] = {
            **self.evaluation_fields(),
            "suite": self.suite,
            "split": self.split_names["feedback"],
            "metrics": [
                {"id": m["id"], "direction": m["direction"], "public": m["public"]}
                for m in self.metrics
            ],
            "evaluator_runtime": {
                "fingerprint": self.fingerprint,
                "judge_identity": j_identity,
            },
        }
        if self.reference_id:
            target["baseline"] = {
                "required": True,
                "comparison": "matched_reference",
                "metric": self.metrics[0]["id"],
                "reference_id": self.reference_id,
            }
        return target

    def freeze(self, context) -> dict[str, Any]:
        root = Path(context.private_dir) / "script_judge"
        if root.exists():
            shutil.rmtree(root)
        judge_dst = root / "judge"
        entry_rel = _copy_entry(self.data["judge"], judge_dst)
        frozen_judge_sha = clean_path_digest(judge_dst)
        # Recompute identity against the frozen directory container so score() verifies the exact tree
        self.protocol["judge"]["entry_rel"] = entry_rel
        self.protocol["judge_identity"] = judge_identity_record(
            name=self.judge_cfg["name"],
            version=self.judge_cfg["version"],
            bundle_sha256=frozen_judge_sha,
            argv=self.judge_cfg["argv"],
            env=self.judge_cfg["env"],
        )

        splits_dst = root / "splits"
        for name, src in sorted(self.data["splits"].items()):
            s_dir = splits_dst / name
            s_rel = _copy_entry(src, s_dir)
            s_sha = clean_path_digest(s_dir)
            self.protocol["splits"][name] = {"entry_rel": s_rel, "sha256": s_sha}

        self.fingerprint = evaluator_fingerprint(self.protocol)
        self.private = root
        (Path(context.private_dir) / "script_judge_protocol.json").write_text(
            json.dumps(self.protocol, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        return {
            "primary_metric": self.metrics[0]["id"],
            "metrics": [m["id"] for m in self.metrics],
            "candidate_kind": self.candidate_kind,
            "judge_name": self.protocol["judge_identity"]["name"],
            "judge_version": self.protocol["judge_identity"]["version"],
            "judge_sha256": self.protocol["judge_identity"]["sha256"],
            "repeats": self.repeats,
            "final_repeats": self.final_repeats,
            "feedback_split": self.split_names["feedback"],
            **({"practice_dir": "practice"} if self.split_names["agent"] else {}),
        }

    def restore(self, context) -> None:
        root = Path(context.private_dir) / "script_judge"
        proto_path = Path(context.private_dir) / "script_judge_protocol.json"
        if root.is_symlink() or not root.is_dir() or not proto_path.is_file():
            raise ValueError("retained script_judge private directory is missing")
        self.private = root
        self.protocol = json.loads(proto_path.read_text(encoding="utf-8"))
        self.fingerprint = evaluator_fingerprint(self.protocol)

    def stage(self, context, stage: Path) -> None:
        agent_split = self.split_names.get("agent")
        if not agent_split:
            return
        # Never stage final_split (already validated in __init__, enforced again here).
        if agent_split == self.split_names["final"]:
            raise ValueError("refusing to stage sealed final_split into Agent workspace")
        src = self.data["splits"][agent_split]
        dst = Path(stage) / "practice"
        _copy_entry(src, dst)

    def bind(self, context, registry, workspace) -> None:
        if self.private is None:
            raise ValueError("script-judge must be frozen or restored before bind")
        if self.execution == "compute":
            from multivac_rsi.execution_accounting import record_private_scope
            from multivac_rsi.host import Host
            task = context.package.task_spec
            task = replace(
                task,
                budget=replace(
                    task.budget,
                    lease_count=self.max_evaluator_leases,
                    max_concurrent_leases=max(task.budget.max_concurrent_leases, self.max_parallel_evaluations),
                ),
            )
            eval_dir = context.host.run_dir / "evaluator_host"
            eval_auth = eval_dir / "control" / "authority.json"
            eval_resume = bool(getattr(context.host, "resumed", False)) and eval_auth.is_file()
            self.eval_host = Host.create(task, self.backend, eval_dir, resume=eval_resume)
            record_private_scope(context.host, self.eval_host, purpose="evaluator_host")

        runner = ScriptJudgeRunner(
            self.protocol,
            judge_root=self.private / "judge",
            splits_root=self.private / "splits",
            eval_host=self.eval_host,
        )
        register_script_judge_evaluation(
            registry,
            runner=runner,
            protocol=self.protocol,
            max_parallel_evaluations=self.max_parallel_evaluations,
        )

    def candidate_digest(self, path: Path) -> str:
        p = Path(path)
        if not p.exists():
            raise ValueError("candidate path does not exist: " + str(p))
        total = 0
        if p.is_file():
            total = p.stat().st_size
        else:
            for item in p.rglob("*"):
                if item.is_symlink():
                    raise ValueError("candidate must not contain symlinks: " + str(item))
                if item.is_file():
                    total += item.stat().st_size
        if total > self.max_candidate_bytes:
            raise ValueError(f"candidate exceeds size limit ({total} > {self.max_candidate_bytes} bytes)")
        return path_identity(p)["sha256"]

    def close(self, context) -> None:
        if self.eval_host is not None:
            self.eval_host.close()
