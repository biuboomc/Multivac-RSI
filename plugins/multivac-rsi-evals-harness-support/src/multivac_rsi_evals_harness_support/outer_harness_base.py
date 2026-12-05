"""Shared DSH outer-harness builder worker contracts, evaluation helpers, and runner."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict, dataclass
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import sys
import tempfile
import time
from typing import Callable, Mapping, Sequence
import uuid

from . import paired_scoring as _paired_scoring

_RESERVED_WORKER_ENV = frozenset({
    "PYTHONPATH",
    "RSI_TURN_TIMEOUT_S",
    "NO_PROXY",
    "no_proxy",
    "RSI_DRIVER_PROXY_SCOPE_ID",
    "RSI_AGENT_DRIVER_API_KEY",
    "OPENAI_API_KEY",
    "DSH_API_KEY",
    "DEEPSEEK_API_KEY",
    "RSI_LLM_API_KEY",
})

DEFAULT_DRIVER_PROTOCOL_KEYS = (
    "kind",
    "model",
    "timeout_s",
    "api_protocol",
    "output_limit_parameter",
    "reasoning_allowance",
)
DEFAULT_TRANSPORT_PROTOCOL_KEYS = (
    "kind",
    "bounds_plugin",
    "options",
    "advertise_host",
    "delivery",
)
WORKER_PACKAGES = ("multivac_rsi_evals_harness_support",)


class BuilderFailure(RuntimeError):
    """Non-diagnostic outer builder failure (no provider text or secrets leak)."""


@dataclass(frozen=True)
class OuterWorkerSettings:
    """Fixed resource and runtime contract for a downstream DSH outer builder."""

    image: str
    runtime_source_root: Path
    python: str = "python3"
    session_timeout_s: int = 7200
    execution_timeout_s: int = 9000
    queue_timeout_s: int = 7200
    cpu: float = 2.0
    mem_gb: int = 8
    environment: Mapping[str, str] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.image, str) or not self.image:
            raise ValueError("outer harness worker image is required")
        if not isinstance(self.python, str) or not self.python:
            raise ValueError("outer harness worker python is required")
        for name in ("session_timeout_s", "execution_timeout_s", "queue_timeout_s", "mem_gb"):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ValueError(f"outer harness worker {name} must be a positive integer")
        if isinstance(self.cpu, bool) or not isinstance(self.cpu, (int, float)) or self.cpu <= 0:
            raise ValueError("outer harness worker cpu must be positive")
        environment = dict(self.environment or {})
        if (
            any(not isinstance(k, str) or not k or not isinstance(v, str) for k, v in environment.items())
            or _RESERVED_WORKER_ENV & set(environment)
        ):
            raise ValueError("outer harness worker environment overrides a reserved driver setting")
        object.__setattr__(self, "environment", environment)

    def protocol(self) -> dict[str, object]:
        return {
            "image": self.image,
            "python": self.python,
            "session_timeout_s": self.session_timeout_s,
            "execution_timeout_s": self.execution_timeout_s,
            "queue_timeout_s": self.queue_timeout_s,
            "cpu": self.cpu,
            "mem_gb": self.mem_gb,
            "environment": dict(self.environment or {}),
            "runtime": "staged-multivac-rsi-source",
        }


@dataclass(frozen=True)
class OuterHarnessScore:
    """Outcome of one outer-harness round (inner task results plus builder manifest)."""

    results: tuple[object, ...]
    builder_manifest: Mapping[str, object]
    #: Set when the outer profile used all the time it declares for its own
    #: builder session: no target harness was produced, so no task ran, and
    #: this round's score is the zero that says so. Not an error: the profile
    #: had its time.
    builder_deadline: bool = False


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def driver_protocol(
    driver: Mapping[str, object],
    *,
    keys: Sequence[str] = DEFAULT_DRIVER_PROTOCOL_KEYS,
) -> dict[str, object]:
    return {key: driver[key] for key in keys if key in driver}


def transport_protocol(
    transport: Mapping[str, object],
    *,
    keys: Sequence[str] = DEFAULT_TRANSPORT_PROTOCOL_KEYS,
) -> dict[str, object]:
    return {key: transport[key] for key in keys if key in transport}


def worker_proxy_bypass(environment: Mapping[str, str], host: str) -> dict[str, str]:
    """Ensure both ``NO_PROXY`` and ``no_proxy`` include the Host proxy address."""
    values: list[str] = []
    seen: set[str] = set()
    for key in ("NO_PROXY", "no_proxy"):
        for part in str(environment.get(key, "")).split(","):
            stripped = part.strip()
            if stripped and stripped.lower() not in seen:
                values.append(stripped)
                seen.add(stripped.lower())
    if host.lower() not in seen:
        values.append(host)
    joined = ",".join(values)
    return {**dict(environment), "NO_PROXY": joined, "no_proxy": joined}


def assert_no_credential(path: Path, files: Sequence[str], credential: str) -> None:
    """A scoped key must not be smuggled into the generated harness."""
    for relative in files:
        if credential in (path / relative).read_text(encoding="utf-8"):
            raise RuntimeError("outer builder attempted to place a scoped credential in the target harness")


def outer_harness_fingerprint(
    prefix: str,
    *,
    sources: Mapping[str, str],
    protocol: Mapping[str, object],
) -> str:
    """Compute a deterministic evaluator fingerprint from source digests and protocol."""
    manifest = {"sources": dict(sources), "protocol": dict(protocol)}
    encoded = json.dumps(
        manifest,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return f"{prefix}@sha256:{hashlib.sha256(encoded).hexdigest()}"


def bound_reference_digest(scorer: object) -> str | None:
    reference = getattr(scorer, "baseline_reference", None)
    return None if reference is None else scorer.candidate_digest(reference)


@contextmanager
def outer_session_driver(
    host,
    *,
    outer_driver: Mapping[str, object],
    outer_driver_transport: Mapping[str, object],
    purpose: str,
):
    """Yield a DSH driver plus its one scoped, file-only credential."""
    from multivac_rsi.agent_driver import AgentDriverSpec
    from multivac_rsi.agent_process import DRIVER_CREDENTIAL_ENV
    from multivac_rsi.driver_proxy import DriverStreamProxy
    from multivac_rsi.driver_transport import SCOPE_ENV, configured_model_client

    spec = AgentDriverSpec(**dict(outer_driver))
    transport = dict(outer_driver_transport)
    journal = host.trajectory_journal()

    def on_failure(**fields):
        journal.append("driver_upstream_failure", purpose=purpose, **fields)

    with configured_model_client(host, spec, transport) as client:
        proxy = DriverStreamProxy(
            client,
            host=transport.get("listen_host", "0.0.0.0"),
            port=transport.get("port", 0),
            on_failure=on_failure,
        )
        proxy.start()
        try:
            advertised = str(transport["advertise_host"])
            host_part = "[" + advertised + "]" if ":" in advertised else advertised
            driver = {
                **spec.to_dict(),
                "base_url": "http://" + host_part + ":" + str(proxy.server.server_port) + "/v1",
                "api_key_env": DRIVER_CREDENTIAL_ENV,
            }
            yield driver, {SCOPE_ENV: proxy.scope_id}, proxy.api_key, advertised
        finally:
            proxy.close()


def build_inner_harness(
    host,
    *,
    candidate: Path,
    inner_seed: Path,
    worker: OuterWorkerSettings,
    outer_driver: Mapping[str, object],
    outer_driver_transport: Mapping[str, object],
    worker_packages: Sequence[str],
    worker_files: Sequence[tuple[Path, str]],
    validate_generated: Callable[[Path], Sequence[str]],
    schema_version: str,
    session_id: str,
    purpose: str,
    label_prefix: str,
    temp_prefix: str,
    run_dir: Path,
    session_driver_ctx: Callable[[], object] | None = None,
    failure_message: str = "outer harness builder failed; Host worker evidence is retained",
    invalid_manifest_message: str = "outer harness builder did not return a valid manifest",
    manifest_differs_message: str = "outer harness builder manifest differs",
    incomplete_manifest_message: str | None = "outer harness builder did not complete",
) -> tuple[Path | None, dict[str, object]]:
    """Lease a worker, stage runtime and files, run one outer DSH builder turn, and validate output."""
    from multivac_rsi.agent_cpu import stage_platform_runtime
    from multivac_rsi.compute.lease import LeaseSpec, Role
    from multivac_rsi.compute.readiness import wait_compute_ready
    from multivac_rsi.deadline import DEADLINE as DEADLINE_OWN
    from multivac_rsi.deadline import OK as DEADLINE_OK
    from multivac_rsi.deadline import deadline_verdict
    from multivac_rsi.evaluation_backend import EvaluationExecutionError

    compute = host.host_compute()
    lease = compute.request(
        LeaseSpec(
            Role.WORKER,
            worker.image,
            worker.execution_timeout_s + 900,
            gpu=0,
            cpu=float(worker.cpu),
            mem_gb=worker.mem_gb,
            label=label_prefix + uuid.uuid4().hex[:10],
        )
    )
    evidence = run_dir / "outer_builder"
    evidence.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    try:
        wait_compute_ready(compute, lease, worker.queue_timeout_s)
        runtime = stage_platform_runtime(compute, lease, worker.runtime_source_root, worker_packages)
        worker_root = compute.agent_mount_path(lease)
        compute.put(lease, candidate, worker_root + "/outer_harness")
        compute.put(lease, inner_seed, worker_root + "/inner_seed")
        for source_path, relative_dest in worker_files:
            compute.put(lease, Path(source_path), worker_root + "/" + relative_dest.lstrip("/"))
        driver_ctx = (
            session_driver_ctx()
            if session_driver_ctx is not None
            else outer_session_driver(
                host,
                outer_driver=outer_driver,
                outer_driver_transport=outer_driver_transport,
                purpose=purpose,
            )
        )
        with driver_ctx as (driver, driver_environment, credential, advertise_host):
            with tempfile.TemporaryDirectory(prefix=temp_prefix) as temporary:
                temporary_root = Path(temporary)
                credential_path = temporary_root / "driver_credential"
                credential_path.touch(mode=0o600)
                credential_path.write_text(credential, encoding="utf-8")
                config = {
                    "schema_version": schema_version,
                    "outer_harness": worker_root + "/outer_harness",
                    "inner_seed": worker_root + "/inner_seed",
                    "workdir": worker_root + "/session",
                    "output": worker_root + "/out",
                    "prompt": worker_root + "/agent_outer_protocol.md",
                    "credential_file": worker_root + "/driver_credential",
                    "driver": driver,
                    "session_id": session_id,
                }
                config_path = temporary_root / "config.json"
                config_path.write_text(json.dumps(config, ensure_ascii=False) + "\n", encoding="utf-8")
                compute.put(lease, credential_path, worker_root + "/driver_credential")
                compute.put(lease, config_path, worker_root + "/config.json")
            environment = worker_proxy_bypass(
                {
                    **dict(worker.environment or {}),
                    **driver_environment,
                    "PYTHONPATH": runtime["PYTHONPATH"],
                    "RSI_TURN_TIMEOUT_S": str(worker.session_timeout_s),
                },
                advertise_host,
            )
            result = compute.connect_exec(
                lease,
                [
                    "env",
                    *[key + "=" + value for key, value in sorted(environment.items())],
                    worker.python,
                    worker_root + "/outer_harness_worker.py",
                    worker_root + "/config.json",
                ],
                timeout_s=worker.execution_timeout_s,
            )
            (evidence / "worker.json").write_text(
                json.dumps(
                    {
                        "schema_version": schema_version,
                        "exit_code": result.exit_code,
                        "timed_out": result.timed_out,
                        "elapsed_s": round(time.monotonic() - started, 3),
                        "lease_id": str(lease),
                    },
                    ensure_ascii=False,
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )
            verdict = deadline_verdict(
                timed_out=result.timed_out,
                failed=result.exit_code != 0 and not result.timed_out,
                declared_s=worker.session_timeout_s,
                effective_s=min(worker.session_timeout_s, worker.execution_timeout_s),
            )
            if verdict == DEADLINE_OWN:
                return None, {
                    "status": "deadline",
                    "turn_status": "deadline",
                    "deadline": "outer_session_timeout_s",
                    "session_timeout_s": worker.session_timeout_s,
                }
            if verdict != DEADLINE_OK:
                raise EvaluationExecutionError(failure_message, kind="provider", retryable=False)
            output_artifact = compute.get(lease, worker_root + "/out")
            output = host.artifacts.resolve(output_artifact)
            manifest_path = output / "manifest.json"
            generated = output / "generated_harness"
            try:
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            except (OSError, ValueError) as error:
                raise EvaluationExecutionError(invalid_manifest_message, kind="evaluator") from error
            if not isinstance(manifest, Mapping) or manifest.get("schema_version") != schema_version:
                raise EvaluationExecutionError(manifest_differs_message, kind="evaluator")
            if manifest.get("status") != "ok" or manifest.get("turn_status") != "ok":
                if incomplete_manifest_message is None:
                    raise EvaluationExecutionError(manifest_differs_message, kind="evaluator")
                raise EvaluationExecutionError(incomplete_manifest_message, kind="provider")
            files = list(validate_generated(generated))
            assert_no_credential(generated, files, credential)
            return generated, dict(manifest)
    finally:
        compute.release(lease)


class OuterHarnessScorerBase:
    """Shared candidate digest and invocation flow for nested outer-harness scorers."""

    OUTER_RUNTIME: str = "dsh"
    CANDIDATE_KIND: str = "agent_harness"

    def candidate_digest(self, path: str | Path) -> str:
        from multivac_rsi.monitor import payload_digest
        from multivac_rsi.self_iteration import validate_harness

        candidate = Path(path)
        validate_harness(candidate, runtime=self.OUTER_RUNTIME, scope="outer_rsi_agent")
        return payload_digest(kind=self.CANDIDATE_KIND, answers={}, path=candidate)

    def _run_outer_score(
        self,
        candidate: str | Path,
        *,
        baseline: bool,
        run_dir: str | Path,
        run_target: Callable[[Path, Path], Sequence[object]],
    ) -> OuterHarnessScore:
        from multivac_rsi.self_iteration import validate_harness

        resolved = Path(candidate).resolve()
        validate_harness(resolved, runtime=self.OUTER_RUNTIME, scope="outer_rsi_agent")
        if baseline:
            if self.baseline_reference is None or resolved != self.baseline_reference.resolve():
                raise ValueError("baseline must be the Host-bound outer DSH profile reference")
        elif self.forbidden_agent_root is not None and resolved.is_relative_to(self.forbidden_agent_root):
            raise ValueError("score the Host-frozen candidate, never the live Agent tree")
        generated, manifest = self._build_inner_harness(resolved, run_dir=Path(run_dir))
        if generated is None:
            return OuterHarnessScore((), manifest, builder_deadline=True)
        results = run_target(generated, Path(run_dir) / "target_evaluation")
        return OuterHarnessScore(tuple(results), manifest)


class OuterHarnessAdapterBase:
    """Shared EvaluationAdapter bridge for candidate outer DSH profiles."""

    SUBJECT: str = "outer harness"
    name: str = ""

    def __init__(
        self,
        scorer,
        *,
        fingerprint: str,
        split: str,
        baseline_receipt_path: Path | None = None,
        container_unit_facts: Mapping[str, object] | None = None,
    ) -> None:
        self.scorer = scorer
        self.fingerprint = fingerprint
        self.split = split
        self.baseline_receipt_path = baseline_receipt_path
        self.container_unit_facts = dict(container_unit_facts) if container_unit_facts is not None else None
        self._receipt = None

    def prepare(self, target: Mapping[str, object], *, run_dir: Path) -> Path:
        run_dir.mkdir(parents=True, exist_ok=True)
        return run_dir

    def _baseline_receipt(self) -> Mapping[str, object]:
        """The outer reference round's own receipt, checked to be this protocol's."""
        if self.baseline_receipt_path is None or not self.baseline_receipt_path.is_file():
            raise ValueError(f"{self.SUBJECT} candidate evaluation requires a completed baseline receipt")
        return _paired_scoring.checked_reference_receipt(
            json.loads(self.baseline_receipt_path.read_text(encoding="utf-8")),
            fingerprint=self.fingerprint,
            what="outer baseline receipt",
            expected_model=bound_reference_digest(self.scorer),
        )

    def _baseline_score(self) -> float:
        baseline = self._baseline_receipt()
        try:
            return float(baseline["metrics"]["overall_score"])
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"{self.SUBJECT} baseline receipt has no overall_score") from error

    def _aggregate_results(self, results: Sequence[object]) -> dict[str, object]:
        raise NotImplementedError

    def _task_outcomes(self, results: Sequence[object]) -> dict[str, object]:
        raise NotImplementedError

    def _extra_metadata(self, run_dir: Path) -> dict[str, object]:
        return {}

    def score(self, candidate: object, target: Mapping[str, object], *, run_dir: Path):
        from multivac_rsi.adapters import EvaluationReceipt

        if target.get("split") != self.split:
            raise ValueError(f"configured {self.SUBJECT} split differs from the bound task set")
        context = target.get("execution_context", {})
        if not isinstance(context, Mapping):
            raise ValueError(f"{self.SUBJECT} execution context must be an object")
        reference = context.get("purpose") == "reference"
        candidate_path = Path(candidate)
        outcome = self.scorer(candidate_path, baseline=reference, run_dir=run_dir)
        paired_tasks = None
        if outcome.builder_deadline:
            metrics: dict[str, object] = {
                "overall_score": 0.0,
                "scored_task_rate": 0.0,
                "agent_error_rate": 0.0,
                "overall_score_gain": 0.0 if reference else -self._baseline_score(),
                _paired_scoring.PAIRED_GAIN: 0.0,
            }
        elif reference:
            metrics = self._aggregate_results(outcome.results)
            metrics["overall_score_gain"] = 0.0
            metrics[_paired_scoring.PAIRED_GAIN] = 0.0
        else:
            metrics = self._aggregate_results(outcome.results)
            paired = _paired_scoring.paired_reference_round(
                context,
                fingerprint=self.fingerprint,
                expected_model=bound_reference_digest(self.scorer),
            )
            round_dir, baseline = (None, self._baseline_receipt()) if paired is None else paired
            metrics["overall_score_gain"] = metrics["overall_score"] - float(
                baseline["metrics"]["overall_score"]
            )
            reference_round = (
                _paired_scoring.baseline_round_dir(baseline) if round_dir is None else Path(round_dir)
            )
            metrics[_paired_scoring.PAIRED_GAIN], paired_tasks = _paired_scoring.checked_paired_scored_gain(
                outcome.results,
                reference_round / "target_evaluation",
                where="outer paired comparison",
            )
        generated = outcome.builder_manifest.get("generated_harness", {})
        metadata = {
            "tasks": len(outcome.results),
            "scored_tasks": sum(result.scored for result in outcome.results),
            "agent_errors": sum(result.error is not None for result in outcome.results),
            **self._extra_metadata(Path(run_dir)),
            "purpose": "reference" if reference else "candidate",
            "split": self.split,
            **({} if paired_tasks is None else {"paired_scored_tasks": paired_tasks}),
            **({"builder_deadline": "outer_session_timeout_s"} if outcome.builder_deadline else {}),
            "outcomes": (
                self._task_outcomes(outcome.results)
                if outcome.results
                else {"classes": {"outer_harness_build": "scored"}, "scored_mean": 0.0}
            ),
            **({} if self.container_unit_facts is None else {"container_unit": dict(self.container_unit_facts)}),
            "builder": {
                "status": outcome.builder_manifest.get("status"),
                "turn_status": outcome.builder_manifest.get("turn_status"),
                "generated_file_count": len(generated.get("files", ())) if isinstance(generated, Mapping) else 0,
                "generated_size_bytes": generated.get("size_bytes") if isinstance(generated, Mapping) else None,
            },
        }
        receipt = EvaluationReceipt(
            self.name,
            self.fingerprint,
            str(context.get("candidate_sha256") or self.scorer.candidate_digest(candidate_path)),
            metrics,
            str(Path(run_dir) / "receipt.json"),
            metadata,
        )
        Path(run_dir).mkdir(parents=True, exist_ok=True)
        Path(run_dir, "receipt.json").write_text(
            json.dumps(asdict(receipt), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        if reference and self.baseline_receipt_path is not None:
            self.baseline_receipt_path.parent.mkdir(parents=True, exist_ok=True)
            self.baseline_receipt_path.write_text(
                json.dumps(asdict(receipt), ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
        self._receipt = receipt
        return receipt

    def receipt(self):
        return self._receipt

    def project_feedback(self, receipt, *, policy: Mapping[str, object]) -> Mapping[str, object]:
        names = {str(value) for value in policy.get("metrics", ())}
        return {"metrics": {name: value for name, value in receipt.metrics.items() if name in names}}


def register_outer_harness_evaluation(
    registry,
    *,
    adapter_name: str,
    candidate_kind: str,
    modalities: frozenset[str],
    adapter_factory: Callable[[], object],
    fingerprint: str,
    split: str,
    allowed_metrics: set[str] | frozenset[str],
    adapter_mismatch_message: str,
    candidate_kind_mismatch_message: str,
    split_mismatch_message: str,
    fingerprint_mismatch_message: str,
    metric_mismatch_message: str,
) -> str:
    from multivac_rsi.evaluation_backend import EvaluationCapabilities, ThreadedEvaluationBackend

    def adapter(target):
        if target.get("adapter") != adapter_name:
            raise ValueError(adapter_mismatch_message)
        if target.get("candidate_kind") != candidate_kind:
            raise ValueError(candidate_kind_mismatch_message)
        if target.get("split") != split:
            raise ValueError(split_mismatch_message)
        if target.get("evaluator_runtime", {}).get("fingerprint") != fingerprint:
            raise ValueError(fingerprint_mismatch_message)
        if any(metric.get("id") not in allowed_metrics for metric in target.get("metrics", ())):
            raise ValueError(metric_mismatch_message)
        return adapter_factory()

    def backend(target):
        adapter(target)
        return ThreadedEvaluationBackend(
            adapter,
            EvaluationCapabilities(
                name=adapter_name,
                modalities=modalities,
                candidate_kinds=frozenset({candidate_kind}),
            ),
        )

    registry.register("evaluation", adapter_name, adapter)
    registry.register("evaluation_backend", adapter_name, backend)
    return fingerprint


class OuterHarnessEvaluationBase:
    """Shared lifecycle hooks for outer DSH-harness evaluations."""

    paired_reference_required = True
    OUTER_RUNTIME: str = "dsh"
    CANDIDATE_KIND: str = "agent_harness"

    def configure_compute(self, resolver) -> None:
        self.resolver = resolver

    def preflight_notes(self) -> dict[str, object]:
        return {"container_unit": dict(self.container_unit_facts)}

    def candidate_digest(self, path):
        if self.scorer is not None:
            return self.scorer.candidate_digest(path)
        from multivac_rsi.monitor import payload_digest
        from multivac_rsi.self_iteration import validate_harness

        validate_harness(path, runtime=self.OUTER_RUNTIME, scope="outer_rsi_agent")
        return payload_digest(kind=self.CANDIDATE_KIND, answers={}, path=Path(path))

    def close(self, context) -> None:
        if self.container_host is not None:
            self.container_host.close()


def mapping_value(value: object, label: str) -> dict[str, object]:
    if not isinstance(value, Mapping):
        raise BuilderFailure(f"{label} must be an object")
    return dict(value)


def absolute_path(value: object, label: str) -> Path:
    if not isinstance(value, str) or not value:
        raise BuilderFailure(f"{label} must be an absolute path")
    path = Path(value)
    if not path.is_absolute() or ".." in path.parts:
        raise BuilderFailure(f"{label} must be an absolute path")
    return path


def copy_files(source: Path, destination: Path, files: Sequence[str]) -> None:
    """Copy a validator-approved list of relative paths into a fresh destination."""
    if destination.exists():
        raise BuilderFailure("worker destination already exists")
    destination.mkdir(parents=True)
    for relative in files:
        safe = PurePosixPath(relative)
        if safe.is_absolute() or ".." in safe.parts:
            raise BuilderFailure("validator returned an unsafe path")
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source / relative, target)


def copy_outer_profile(source: Path, destination: Path) -> list[str]:
    from multivac_rsi.self_iteration import validate_harness

    files = list(validate_harness(source, runtime="dsh", scope="outer_rsi_agent"))
    copy_files(source, destination, files)
    return files


def validate_dsh_target(path: Path, *, subject: str = "target") -> list[str]:
    """Validate a standard ``AGENTS.md`` + ``skills/*.md`` DSH target harness."""
    if path.is_symlink() or not path.is_dir():
        raise BuilderFailure(f"{subject} harness must be a directory")
    files: list[str] = []
    total = 0
    for item in sorted(path.rglob("*")):
        relative = item.relative_to(path).as_posix()
        if item.is_symlink():
            raise BuilderFailure(f"{subject} harness may not contain links")
        if item.is_dir():
            if relative != "skills":
                raise BuilderFailure(f"{subject} harness layout differs")
            continue
        parts = PurePosixPath(relative).parts
        if relative != "AGENTS.md" and not (
            len(parts) == 2 and parts[0] == "skills" and parts[1].endswith(".md")
        ):
            raise BuilderFailure(f"{subject} harness layout differs")
        text = item.read_text(encoding="utf-8")
        total += len(text.encode("utf-8"))
        if parts[0] == "skills":
            header = text.split("\n---\n", 1)[0] if text.startswith("---\n") else ""
            keys = {line.split(":", 1)[0].strip() for line in header.splitlines()[1:] if ":" in line}
            if not {"name", "description"} <= keys:
                raise BuilderFailure(f"{subject} harness skill frontmatter differs")
        files.append(relative)
    if "AGENTS.md" not in files or total > 1 << 20:
        raise BuilderFailure(f"{subject} harness differs")
    return files


def target_manifest(root: Path, files: Sequence[str]) -> dict[str, object]:
    digest = hashlib.sha256()
    total = 0
    for relative in files:
        data = (root / relative).read_bytes()
        digest.update(relative.encode("utf-8") + b"\0")
        digest.update(data)
        total += len(data)
    return {"files": list(files), "size_bytes": total, "sha256": digest.hexdigest()}


def write_manifest(path: Path, value: Mapping[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(dict(value), ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


@dataclass(frozen=True)
class OuterHarnessWorkerConfig:
    """Benchmark-specific hooks for running an outer DSH builder worker."""

    schema_version: str
    subject: str = "target"
    validate_target: Callable[[Path], list[str]] | None = None
    manifest_builder: Callable[[Path, list[str]], dict[str, object]] | None = None


def run_outer_worker(config_path: Path, *, worker_config: OuterHarnessWorkerConfig) -> int:
    """Validate inputs, run one DSH turn, validate and manifest the generated target harness."""
    from multivac_rsi import legacy_identifiers
    from multivac_rsi.runner.engines import DshHarness

    config = mapping_value(json.loads(config_path.read_text(encoding="utf-8")), "worker config")
    if legacy_identifiers.current(config.get("schema_version")) != worker_config.schema_version:
        raise BuilderFailure("worker config schema differs")
    outer_harness = absolute_path(config.get("outer_harness"), "outer_harness")
    inner_seed = absolute_path(config.get("inner_seed"), "inner_seed")
    workdir = absolute_path(config.get("workdir"), "workdir")
    output = absolute_path(config.get("output"), "output")
    prompt_path = absolute_path(config.get("prompt"), "prompt")
    credential_path = absolute_path(config.get("credential_file"), "credential_file")
    session_id = config.get("session_id")
    if not isinstance(session_id, str) or not session_id:
        raise BuilderFailure("session_id is required")
    driver = mapping_value(config.get("driver"), "driver")
    key_name = driver.get("api_key_env")
    if not isinstance(key_name, str) or not key_name.isidentifier():
        raise BuilderFailure("driver credential environment variable is invalid")
    credential = credential_path.read_text(encoding="utf-8").strip()
    if not credential:
        raise BuilderFailure("scoped driver credential is empty")
    os.environ[key_name] = credential

    validate_fn = worker_config.validate_target or (
        lambda p: validate_dsh_target(p, subject=worker_config.subject)
    )
    manifest_fn = worker_config.manifest_builder or (
        lambda root, files: target_manifest(root, files)
    )

    profile = workdir / "harness" / "dsh" / "profile"
    target = workdir / "self" / "harness"
    outer_files = copy_outer_profile(outer_harness, profile)
    copy_files(inner_seed, target, validate_fn(inner_seed))
    prompt = prompt_path.read_text(encoding="utf-8")
    if not prompt.strip():
        raise BuilderFailure("outer builder prompt is empty")

    harness = DshHarness()
    harness.start(workdir=workdir, config={"agent_driver": driver})
    try:
        result = harness.run_turn(prompt, session_id=session_id)
    finally:
        harness.stop()
    if getattr(result, "status", None) != "ok":
        raise BuilderFailure("outer DSH turn did not complete")

    generated = output / "generated_harness"
    files = validate_fn(target)
    copy_files(target, generated, files)
    write_manifest(
        output / "manifest.json",
        {
            "schema_version": worker_config.schema_version,
            "status": "ok",
            "turn_status": "ok",
            "outer_profile_files": outer_files,
            "generated_harness": manifest_fn(generated, files),
        },
    )
    return 0


def failure_manifest(config_path: Path, *, schema_version: str) -> None:
    """Best-effort fixed failure receipt; never include exception text."""
    try:
        config = mapping_value(json.loads(config_path.read_text(encoding="utf-8")), "worker config")
        output = absolute_path(config.get("output"), "output")
        write_manifest(
            output / "manifest.json",
            {"schema_version": schema_version, "status": "error", "error_kind": "builder_failed"},
        )
    except Exception:  # noqa: BLE001 - no diagnostic material crosses the boundary.
        pass


def worker_main(
    argv: Sequence[str] | None = None,
    *,
    worker_config: OuterHarnessWorkerConfig,
) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) != 1:
        raise SystemExit("usage: outer_harness_worker.py CONFIG.json")
    os.environ.setdefault("PYTHONUNBUFFERED", "1")
    config_path = Path(args[0])
    try:
        return run_outer_worker(config_path, worker_config=worker_config)
    except Exception:  # noqa: BLE001 - see BuilderFailure contract.
        failure_manifest(config_path, schema_version=worker_config.schema_version)
        print(json.dumps({"status": "error", "error_kind": "outer_harness_builder_failed"}))
        return 2


__all__ = [
    "BuilderFailure",
    "DEFAULT_DRIVER_PROTOCOL_KEYS",
    "DEFAULT_TRANSPORT_PROTOCOL_KEYS",
    "OuterHarnessAdapterBase",
    "OuterHarnessEvaluationBase",
    "OuterHarnessScore",
    "OuterHarnessScorerBase",
    "OuterHarnessWorkerConfig",
    "OuterWorkerSettings",
    "WORKER_PACKAGES",
    "absolute_path",
    "assert_no_credential",
    "bound_reference_digest",
    "build_inner_harness",
    "copy_files",
    "copy_outer_profile",
    "driver_protocol",
    "failure_manifest",
    "mapping_value",
    "outer_harness_fingerprint",
    "outer_session_driver",
    "register_outer_harness_evaluation",
    "run_outer_worker",
    "sha256_file",
    "target_manifest",
    "transport_protocol",
    "validate_dsh_target",
    "worker_main",
    "worker_proxy_bypass",
    "write_manifest",
]
