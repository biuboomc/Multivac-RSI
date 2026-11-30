"""Nested WildClawBench evaluator for an outer DSH harness profile.

The evaluated candidate is the outer RSI Agent's DSH profile, not an OpenClaw
workspace.  A Host-owned worker lease starts one fresh DSH session under that
profile; the session edits a fresh copy of a fixed OpenClaw seed harness.  The
existing WildClawBench OpenClaw runner then scores the generated target harness
on the same Host-bound task profile used by the inner-harness run.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
import hashlib
import json
from pathlib import Path
import tempfile
import time
import uuid
from typing import Mapping, Sequence

from .evaluation import (
    WildClawBenchScorer,
    _judge_driver,
    _judge_transport,
    judge_driver_protocol,
    bind_container_host,
    PAIRED_GAIN,
    assert_lease_wall_fits,
    assert_round_fits_its_units,
    baseline_round_dir,
    checked_reference_receipt,
    concurrency_option,
    container_device_config,
    container_unit_facts,
    paired_reference_round,
    checked_paired_scored_gain,
    create_container_backend,
    _load_task_profile,
    _safe_source_pin,
    _validate_profile_source_coverage,
    evaluator_fingerprint as inner_evaluator_fingerprint,
    task_outcomes,
)
from multivac_rsi.deadline import DEADLINE as DEADLINE_OWN
from multivac_rsi.deadline import OK, deadline_verdict

from .runner import (RunnerSettings, TaskResult, TaskSpec, aggregate_task_results, held_out_fingerprints,
                     parse_task, task_input_manifest)


ADAPTER = "wildclawbench_outer_harness"
CANDIDATE_KIND = "agent_harness"
OUTER_RUNTIME = "dsh"
TARGET_RUNTIME = "openclaw"
_WORKER_SCHEMA = "multivac_rsi.wildclawbench.outer-builder.v1"
_RESERVED_WORKER_ENV = frozenset({
    "PYTHONPATH", "NO_PROXY", "no_proxy", "RSI_DRIVER_PROXY_SCOPE_ID", "RSI_AGENT_DRIVER_API_KEY",
    "OPENAI_API_KEY", "DSH_API_KEY", "DEEPSEEK_API_KEY", "RSI_LLM_API_KEY",
})


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _driver_protocol(driver: Mapping[str, object]) -> dict[str, object]:
    return {
        key: driver[key]
        for key in ("kind", "model", "timeout_s", "api_protocol", "output_limit_parameter", "reasoning_allowance")
        if key in driver
    }


def _transport_protocol(transport: Mapping[str, object]) -> dict[str, object]:
    return {
        key: transport[key]
        for key in ("kind", "bounds_plugin", "options", "advertise_host", "request_identity_header",
                    "request_identity_namespace")
        if key in transport
    }


WORKER_PACKAGES = ("multivac_rsi_evals_harness_support",)


def evaluator_fingerprint(protocol: Mapping[str, object]) -> str:
    """Fingerprint all nested semantics without a credential or local path."""
    from multivac_rsi import self_iteration
    from multivac_rsi.runner import engines
    from multivac_rsi_evals_harness_support import outer_harness_base

    sources = {
        "outer_harness_evaluation.py": _sha256(Path(__file__)),
        "outer_harness_worker.py": _sha256(Path(__file__).with_name("outer_harness_worker.py")),
        "multivac_rsi_evals_harness_support/outer_harness_base.py": _sha256(Path(outer_harness_base.__file__)),
        "agent_outer_protocol.md": _sha256(Path(__file__).resolve().parents[1] / "agent_outer_protocol.md"),
        "inner_evaluation.py": _sha256(Path(__file__).with_name("evaluation.py")),
        "inner_runner.py": _sha256(Path(__file__).with_name("runner.py")),
        "self_iteration.py": _sha256(Path(self_iteration.__file__)),
        "openclaw_harness.py": _sha256(Path(__file__).with_name("openclaw_harness.py")),
        "dsh_engine.py": _sha256(Path(engines.__file__)),
    }
    manifest = {"sources": sources, "protocol": dict(protocol)}
    encoded = json.dumps(manifest, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return "wildclawbench-outer-harness@sha256:" + hashlib.sha256(encoded.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class OuterWorkerSettings:
    """Fixed resource and runtime contract for a downstream DSH builder."""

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
                raise ValueError("outer harness worker " + name + " must be a positive integer")
        if type(self.cpu) not in (int, float) or self.cpu <= 0:
            raise ValueError("outer harness worker cpu must be positive")
        environment = dict(self.environment or {})
        if (any(not isinstance(key, str) or not key or not isinstance(value, str) for key, value in environment.items())
                or _RESERVED_WORKER_ENV & set(environment)):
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
    results: tuple[TaskResult, ...]
    builder_manifest: Mapping[str, object]
    #: Set when the outer profile used all the time it declares for its own
    #: builder session: no target harness was produced, so no task ran, and
    #: this round's score is the zero that says so. Not an error: the profile
    #: had its time.
    builder_deadline: bool = False


class WildClawBenchOuterHarnessScorer:
    """Host-only nested scorer: outer profile -> generated target -> task score."""

    def __init__(
        self,
        host,
        *,
        source_root: str | Path,
        tasks: Sequence[TaskSpec],
        target_settings: RunnerSettings,
        input_manifest: Mapping[str, object],
        target_driver: Mapping[str, object],
        target_driver_transport: Mapping[str, object],
        outer_driver: Mapping[str, object],
        outer_driver_transport: Mapping[str, object],
        inner_seed: str | Path,
        worker: OuterWorkerSettings,
        forbidden_agent_root: str | Path | None = None,
        container_host=None,
        container_unit: Mapping[str, object] | None = None,
        judge_driver_transport: Mapping[str, object] | None = None,
        judge_driver: Mapping[str, object] | None = None,
    ):
        self.host = host
        self.source_root = Path(source_root).resolve()
        self.tasks = tuple(tasks)
        self.target_settings = target_settings
        self.input_manifest = dict(input_manifest)
        self.target_driver = dict(target_driver)
        self.target_driver_transport = dict(target_driver_transport)
        self.outer_driver = dict(outer_driver)
        self.outer_driver_transport = dict(outer_driver_transport)
        self.inner_seed = Path(inner_seed).resolve()
        self.worker = worker
        self.forbidden_agent_root = (
            Path(forbidden_agent_root).resolve() if forbidden_agent_root is not None else None
        )
        self.baseline_reference: Path | None = None
        self.target_scorer = WildClawBenchScorer(
            host,
            source_root=self.source_root,
            tasks=self.tasks,
            settings=self.target_settings,
            input_manifest=self.input_manifest,
            driver=self.target_driver,
            driver_transport=self.target_driver_transport,
            forbidden_agent_root=self.forbidden_agent_root,
            container_host=container_host,
            container_unit=container_unit,
            judge_driver_transport=judge_driver_transport,
            judge_driver=judge_driver,
        )

    def candidate_digest(self, path: str | Path) -> str:
        from multivac_rsi.monitor import payload_digest
        from multivac_rsi.self_iteration import validate_harness

        candidate = Path(path)
        validate_harness(candidate, runtime=OUTER_RUNTIME, scope="outer_rsi_agent")
        return payload_digest(kind=CANDIDATE_KIND, answers={}, path=candidate)

    @contextmanager
    def _outer_session_driver(self):
        """Yield a DSH driver plus its one scoped, file-only credential."""
        from multivac_rsi.agent_driver import AgentDriverSpec
        from multivac_rsi.agent_process import DRIVER_CREDENTIAL_ENV
        from multivac_rsi.driver_proxy import DriverStreamProxy
        from multivac_rsi.driver_transport import SCOPE_ENV, configured_model_client

        spec = AgentDriverSpec(**self.outer_driver)
        transport = self.outer_driver_transport
        journal = self.host.trajectory_journal()

        def on_failure(**fields):
            journal.append("driver_upstream_failure", purpose="wildclawbench_outer_harness", **fields)

        with configured_model_client(self.host, spec, transport) as client:
            proxy = DriverStreamProxy(
                client,
                host=transport.get("listen_host", "0.0.0.0"),
                port=transport.get("port", 0),
                on_failure=on_failure,
            )
            proxy.start()
            try:
                advertise = str(transport["advertise_host"])
                host_part = "[" + advertise + "]" if ":" in advertise else advertise
                worker_driver = {
                    **spec.to_dict(),
                    "base_url": "http://" + host_part + ":" + str(proxy.server.server_port) + "/v1",
                    "api_key_env": DRIVER_CREDENTIAL_ENV,
                }
                yield worker_driver, {SCOPE_ENV: proxy.scope_id}, proxy.api_key, advertise
            finally:
                proxy.close()

    @staticmethod
    def _assert_no_credential(path: Path, files: Sequence[str], credential: str) -> None:
        """A scoped key must not be smuggled into the generated harness."""
        for relative in files:
            if credential in (path / relative).read_text(encoding="utf-8"):
                raise RuntimeError("outer builder attempted to place a scoped credential in the target harness")

    def _build_inner_harness(self, candidate: Path, *, run_dir: Path) -> tuple[Path, Mapping[str, object]]:
        from multivac_rsi.agent_cpu import stage_platform_runtime
        from multivac_rsi.compute.lease import LeaseSpec, Role
        from multivac_rsi.compute.readiness import wait_compute_ready
        from multivac_rsi.driver_transport import _worker_proxy_bypass_env
        from multivac_rsi.evaluation_backend import EvaluationExecutionError
        from .openclaw_harness import validate_openclaw_harness

        compute = self.host.host_compute()
        lease = compute.request(
            LeaseSpec(
                Role.WORKER,
                self.worker.image,
                self.worker.execution_timeout_s + 900,
                gpu=0,
                cpu=float(self.worker.cpu),
                mem_gb=self.worker.mem_gb,
                label="wildclaw-outer-builder-" + uuid.uuid4().hex[:10],
            )
        )
        started = time.monotonic()
        evidence = run_dir / "outer_builder"
        evidence.mkdir(parents=True, exist_ok=True)
        try:
            wait_compute_ready(compute, lease, self.worker.queue_timeout_s)
            runtime = stage_platform_runtime(compute, lease, self.worker.runtime_source_root, WORKER_PACKAGES)
            # The worker role is connected but intentionally runs as the
            # image's unprivileged user.  Its lease-specific submission mount
            # is writable; `/job` is not guaranteed to exist or be writable
            # in a hardened agent-runner image.  The mount is fresh for every
            # Role.WORKER lease, so it also keeps one nested build isolated.
            worker_root = compute.agent_mount_path(lease)
            compute.put(lease, candidate, worker_root + "/outer_harness")
            compute.put(lease, self.inner_seed, worker_root + "/inner_seed")
            compute.put(
                lease,
                Path(__file__).with_name("outer_harness_worker.py"),
                worker_root + "/outer_harness_worker.py",
            )
            # The harness layout is package code; the worker imports it from beside itself.
            compute.put(
                lease,
                Path(__file__).with_name("openclaw_harness.py"),
                worker_root + "/openclaw_harness.py",
            )
            compute.put(
                lease,
                Path(__file__).resolve().parents[1] / "agent_outer_protocol.md",
                worker_root + "/agent_outer_protocol.md",
            )
            with self._outer_session_driver() as (driver, driver_environment, credential, advertise_host):
                with tempfile.TemporaryDirectory(prefix="rsi-wildclaw-outer-") as temporary:
                    temporary_root = Path(temporary)
                    credential_path = temporary_root / "driver_credential"
                    credential_path.touch(mode=0o600)
                    credential_path.write_text(credential, encoding="utf-8")
                    config = {
                        "schema_version": _WORKER_SCHEMA,
                        "outer_harness": worker_root + "/outer_harness",
                        "inner_seed": worker_root + "/inner_seed",
                        "workdir": worker_root + "/session",
                        "output": worker_root + "/out",
                        "prompt": worker_root + "/agent_outer_protocol.md",
                        "credential_file": worker_root + "/driver_credential",
                        "driver": driver,
                        "session_id": "outer-harness-builder",
                    }
                    config_path = temporary_root / "config.json"
                    config_path.write_text(json.dumps(config, ensure_ascii=False) + "\n", encoding="utf-8")
                    compute.put(lease, credential_path, worker_root + "/driver_credential")
                    compute.put(lease, config_path, worker_root + "/config.json")
                environment = {
                    **dict(self.worker.environment or {}),
                    **driver_environment,
                    "PYTHONPATH": runtime["PYTHONPATH"],
                    "RSI_TURN_TIMEOUT_S": str(self.worker.session_timeout_s),
                }
                environment = _worker_proxy_bypass_env(environment, advertise_host)
                result = compute.connect_exec(
                    lease,
                    [
                        "env",
                        *[key + "=" + value for key, value in sorted(environment.items())],
                        self.worker.python,
                        worker_root + "/outer_harness_worker.py",
                        worker_root + "/config.json",
                    ],
                    timeout_s=self.worker.execution_timeout_s,
                )
                (evidence / "worker.json").write_text(
                    json.dumps(
                        {
                            "schema_version": _WORKER_SCHEMA,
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
                # Whose deadline ended the builder session (``multivac_rsi.deadline``),
                # by the same rule the target runner uses. The outer profile
                # declares its own session deadline; the Host's execution bound
                # is this evaluator's. A session that used all the time the
                # profile itself allows is that profile's own result -- the
                # outer candidate failed to build a target harness in its
                # time -- and not evaluator infrastructure failing, which is
                # what every timeout here used to be reported as.
                verdict = deadline_verdict(
                    timed_out=result.timed_out, failed=result.exit_code != 0 and not result.timed_out,
                    declared_s=self.worker.session_timeout_s,
                    effective_s=min(self.worker.session_timeout_s, self.worker.execution_timeout_s))
                if verdict == DEADLINE_OWN:
                    return None, {"status": "deadline", "turn_status": "deadline",
                                  "deadline": "outer_session_timeout_s",
                                  "session_timeout_s": self.worker.session_timeout_s}
                if verdict != OK:
                    raise EvaluationExecutionError(
                        "outer harness builder failed; Host worker evidence is retained",
                        kind="provider",
                        retryable=False,
                    )
                output_artifact = compute.get(lease, worker_root + "/out")
                output = self.host.artifacts.resolve(output_artifact)
                manifest_path = output / "manifest.json"
                generated = output / "generated_harness"
                try:
                    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                except (OSError, ValueError) as error:
                    raise EvaluationExecutionError(
                        "outer harness builder did not return a valid manifest",
                        kind="evaluator",
                    ) from error
                if not isinstance(manifest, Mapping) or manifest.get("schema_version") != _WORKER_SCHEMA:
                    raise EvaluationExecutionError("outer harness builder manifest differs", kind="evaluator")
                if manifest.get("status") != "ok" or manifest.get("turn_status") != "ok":
                    raise EvaluationExecutionError("outer harness builder did not complete", kind="provider")
                files = validate_openclaw_harness(generated)
                self._assert_no_credential(generated, files, credential)
                return generated, dict(manifest)
        finally:
            compute.release(lease)

    def __call__(self, candidate: str | Path, *, baseline: bool, run_dir: str | Path) -> OuterHarnessScore:
        from multivac_rsi.self_iteration import validate_harness

        candidate = Path(candidate).resolve()
        validate_harness(candidate, runtime=OUTER_RUNTIME, scope="outer_rsi_agent")
        if baseline:
            if self.baseline_reference is None or candidate != self.baseline_reference.resolve():
                raise ValueError("baseline must be the Host-bound outer DSH profile reference")
        elif self.forbidden_agent_root is not None and candidate.is_relative_to(self.forbidden_agent_root):
            raise ValueError("score the Host-frozen candidate, never the live Agent tree")
        generated, manifest = self._build_inner_harness(candidate, run_dir=Path(run_dir))
        if generated is None:
            # The builder used all the time the outer profile declares. There
            # is no target harness to measure, which is this profile's result.
            return OuterHarnessScore((), manifest, builder_deadline=True)
        # This is an inner *candidate* evaluation in both outer baseline and
        # outer candidate cases.  Its baseline is the outer profile's score,
        # not the fixed OpenClaw seed itself.
        results = self.target_scorer(generated, baseline=False, run_dir=Path(run_dir) / "target_evaluation")
        return OuterHarnessScore(tuple(results), manifest)


class WildClawBenchOuterHarnessAdapter:
    """EvaluationAdapter bridge for a candidate outer DSH profile."""

    name = ADAPTER

    def __init__(self, scorer: WildClawBenchOuterHarnessScorer, *, fingerprint: str, split: str,
                 baseline_receipt_path: Path | None = None,
                 container_unit_facts: Mapping[str, object] | None = None):
        self.scorer = scorer
        self.fingerprint = fingerprint
        self.split = split
        self.baseline_receipt_path = baseline_receipt_path
        self.container_unit_facts = dict(container_unit_facts) if container_unit_facts is not None else None
        self._receipt = None

    def prepare(self, target: Mapping[str, object], *, run_dir: Path) -> Path:
        run_dir.mkdir(parents=True, exist_ok=True)
        return run_dir

    def _bound_reference_digest(self) -> str | None:
        reference = getattr(self.scorer, "baseline_reference", None)
        return None if reference is None else self.scorer.candidate_digest(reference)

    def _baseline_receipt(self) -> Mapping[str, object]:
        """The outer reference round's own receipt, checked to be this protocol's."""
        if self.baseline_receipt_path is None or not self.baseline_receipt_path.is_file():
            raise ValueError("outer WildClaw candidate evaluation requires a completed baseline receipt")
        return checked_reference_receipt(
            json.loads(self.baseline_receipt_path.read_text(encoding="utf-8")),
            fingerprint=self.fingerprint, what="outer baseline receipt",
            expected_model=self._bound_reference_digest())

    def _baseline_score(self) -> float:
        baseline = self._baseline_receipt()
        try:
            return float(baseline["metrics"]["overall_score"])
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError("outer WildClaw baseline receipt has no overall_score") from error

    def score(self, candidate: object, target: Mapping[str, object], *, run_dir: Path):
        from multivac_rsi.adapters import EvaluationReceipt

        if target.get("split") != self.split:
            raise ValueError("configured outer WildClaw split differs from the bound task set")
        context = target.get("execution_context", {})
        if not isinstance(context, Mapping):
            raise ValueError("outer WildClaw execution context must be an object")
        reference = context.get("purpose") == "reference"
        candidate_path = Path(candidate)
        outcome = self.scorer(candidate_path, baseline=reference, run_dir=run_dir)
        paired_tasks = None
        if outcome.builder_deadline:
            # One thing was asked of this profile and it ran out of its own
            # time doing it: a scored zero, like a target task that reaches its
            # own deadline, not an unmeasured round.
            # No target task was measured, so no rate over them can be 1.0:
            # reporting a full scored rate here would have satisfied the
            # ``scored_task_rate`` floor that the paired gain depends on, and
            # a round that measured nothing would have read as comparable.
            metrics = {"overall_score": 0.0, "scored_task_rate": 0.0, "agent_error_rate": 0.0,
                       "overall_score_gain": 0.0 if reference else -self._baseline_score(),
                       PAIRED_GAIN: 0.0}
        else:
            metrics = aggregate_task_results(outcome.results)
            if reference:
                metrics["overall_score_gain"] = 0.0
                # The reference is the arm everything is measured against, so
                # its own paired gain is zero by construction.
                metrics[PAIRED_GAIN] = 0.0
            else:
                paired = paired_reference_round(context, fingerprint=self.fingerprint,
                                                expected_model=self._bound_reference_digest())
                round_dir, baseline = ((None, self._baseline_receipt()) if paired is None else paired)
                metrics["overall_score_gain"] = metrics["overall_score"] - float(
                    baseline["metrics"]["overall_score"])
                # An outer round keeps its target tasks' records one level
                # down, under ``target_evaluation``, whichever way the
                # reference round was named: the receipt's own directory
                # (``baseline_round_dir``) when the protocol named no pairing,
                # and the named round otherwise. Reading the round directory
                # itself found no task records at all, so every gate
                # submission and every report target reported a paired gain of
                # 0.0 over 0 tasks -- "nothing was compared" printed as "no
                # change", which are different answers to the only question
                # the Agent is asking.
                reference_round = baseline_round_dir(baseline) if round_dir is None else Path(round_dir)
                metrics[PAIRED_GAIN], paired_tasks = checked_paired_scored_gain(
                    outcome.results, reference_round / "target_evaluation",
                    where="outer paired comparison")
        generated = outcome.builder_manifest.get("generated_harness", {})
        metadata = {
            "tasks": len(outcome.results),
            "scored_tasks": sum(result.scored for result in outcome.results),
            "agent_errors": sum(result.error is not None for result in outcome.results),
            "purpose": "reference" if reference else "candidate",
            "split": self.split,
            **({} if paired_tasks is None else {"paired_scored_tasks": paired_tasks}),
            **({"builder_deadline": "outer_session_timeout_s"} if outcome.builder_deadline else {}),
            "outcomes": (task_outcomes(outcome.results) if outcome.results else
                         {"classes": {"outer_harness_build": "scored"}, "scored_mean": 0.0}),
            **({} if self.container_unit_facts is None else {"container_unit": dict(self.container_unit_facts)}),
            # Only a structural manifest crosses into the receipt. Never put
            # the downstream DSH response, scoped key, or target text here.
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
            json.dumps(asdict(receipt), ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        if reference and self.baseline_receipt_path is not None:
            self.baseline_receipt_path.parent.mkdir(parents=True, exist_ok=True)
            self.baseline_receipt_path.write_text(
                json.dumps(asdict(receipt), ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
        self._receipt = receipt
        return receipt

    def receipt(self):
        return self._receipt

    def project_feedback(self, receipt, *, policy: Mapping[str, object]) -> Mapping[str, object]:
        names = {str(value) for value in policy.get("metrics", ())}
        return {"metrics": {name: value for name, value in receipt.metrics.items() if name in names}}


def register_wildclawbench_outer_harness_evaluation(
    registry,
    *,
    scorer: WildClawBenchOuterHarnessScorer,
    fingerprint: str,
    split: str,
    baseline_receipt_path: Path,
    container_unit_facts: Mapping[str, object] | None = None,
) -> str:
    from multivac_rsi.evaluation_backend import EvaluationCapabilities, ThreadedEvaluationBackend

    allowed_metrics = {"overall_score", "overall_score_gain", PAIRED_GAIN, "scored_task_rate",
                       "agent_error_rate"}

    def adapter(target):
        if target.get("adapter") != ADAPTER:
            raise ValueError("configured outer WildClaw adapter differs from the bound evaluator")
        if target.get("candidate_kind") != CANDIDATE_KIND:
            raise ValueError("configured outer WildClaw candidate kind differs from the bound evaluator")
        if target.get("split") != split:
            raise ValueError("configured outer WildClaw split differs from the bound task set")
        if target.get("evaluator_runtime", {}).get("fingerprint") != fingerprint:
            raise ValueError("outer WildClaw evaluator fingerprint differs from the bound protocol")
        if any(metric.get("id") not in allowed_metrics for metric in target.get("metrics", ())):
            raise ValueError("unsupported outer WildClaw metric")
        return WildClawBenchOuterHarnessAdapter(
            scorer, fingerprint=fingerprint, split=split, baseline_receipt_path=baseline_receipt_path,
            container_unit_facts=container_unit_facts,
        )

    def backend(target):
        adapter(target)
        return ThreadedEvaluationBackend(
            adapter,
            EvaluationCapabilities(
                name=ADAPTER,
                modalities=frozenset({"agent"}),
                candidate_kinds=frozenset({CANDIDATE_KIND}),
            ),
        )

    registry.register("evaluation", ADAPTER, adapter)
    registry.register("evaluation_backend", ADAPTER, backend)
    return fingerprint


class WildClawBenchOuterHarnessEvaluation:
    """Configured plugin for outer DSH harness self-iteration."""

    #: This evaluation's promotion metric pairs the two arms task by task, so
    #: the final protocol measures one reference before the candidate in every
    #: repeat and tells the candidate's measurement which reference round is
    #: its pair.
    paired_reference_required = True

    def __init__(
        self,
        *,
        source: str,
        inner_seed_source: str,
        split: str,
        image: str,
        proxy_advertise_host: str,
        driver: Mapping[str, object],
        driver_transport: Mapping[str, object],
        outer_driver: Mapping[str, object],
        outer_driver_transport: Mapping[str, object],
        outer_worker_image: str,
        runtime_source_root: str | Path,
        task_paths: Sequence[str] = (),
        task_profile: str | None = None,
        target_runtime: str = TARGET_RUNTIME,
        outer_runtime: str = OUTER_RUNTIME,
        container_compute: Mapping[str, object] | None = None,
        container_unit: Mapping[str, object] | None = None,
        cpu: float = 2.0,
        mem_gb: int = 8,
        pids_limit: int = 512,
        gateway_port: int = 18789,
        gateway_ready_s: float = 2.0,
        task_timeout_s: int = 900,
        model_timeout_s: int = 120,
        model_max_tokens: int = 8192,
        grader_timeout_s: int = 180,
        warmup_timeout_s: int = 300,
        driver_relay_port: int = 18790,
        input_max_bytes: int = 8 << 30,
        output_max_bytes: int = 256 << 20,
        network: str = "open",
        verifier_network: str = "open",
        grade_on_agent_error: bool = False,
        ambient_env_names: Sequence[str] = (),
        egress: Mapping[str, object] | None = None,
        judge_driver_transport: Mapping[str, object] | None = None,
        judge_driver: Mapping[str, object] | None = None,
        concurrency: object = None,
        outer_python: str = "python3",
        outer_session_timeout_s: int = 7200,
        outer_execution_timeout_s: int = 9000,
        outer_queue_timeout_s: int = 7200,
        outer_cpu: float = 2.0,
        outer_mem_gb: int = 8,
        outer_environment: Mapping[str, str] | None = None,
    ):
        if not isinstance(source, str) or not source.strip() or "/" in source:
            raise ValueError("WildClaw source must name one configured source")
        if not isinstance(inner_seed_source, str) or not inner_seed_source.strip() or "/" in inner_seed_source:
            raise ValueError("outer WildClaw inner_seed_source must name one configured source")
        profile = _load_task_profile(task_profile) if task_profile is not None else None
        if profile is not None:
            profile_paths = profile["task_paths"]
            if task_paths and tuple(task_paths) != profile_paths:
                raise ValueError("WildClaw task_paths differ from the selected task_profile")
            task_paths = profile_paths
        if (not isinstance(task_paths, (list, tuple)) or not task_paths
                or any(not isinstance(path, str) or not path for path in task_paths)
                or len(set(task_paths)) != len(task_paths)):
            raise ValueError("WildClaw task_paths must be a nonempty list of distinct paths")
        if not isinstance(split, str) or not split.strip():
            raise ValueError("WildClaw split is required")
        if target_runtime != TARGET_RUNTIME:
            raise ValueError("outer WildClaw evaluator supports only target_runtime=openclaw")
        if outer_runtime != OUTER_RUNTIME:
            raise ValueError("outer WildClaw evaluator supports only outer_runtime=dsh")
        from multivac_rsi.agent_driver import AgentDriverSpec
        from multivac_rsi.driver_transport import validate_transport

        target_spec = AgentDriverSpec(**dict(driver))
        outer_spec = AgentDriverSpec(**dict(outer_driver))
        if target_spec.kind != "openai_compatible" or outer_spec.kind != "openai_compatible":
            raise ValueError("outer WildClaw evaluation needs openai_compatible target and outer drivers")
        target_transport = validate_transport(driver_transport)
        outer_transport = validate_transport(outer_driver_transport)
        if (not target_transport or not target_transport.get("advertise_host") or target_transport.get("service_binding")
                or not outer_transport or not outer_transport.get("advertise_host") or outer_transport.get("service_binding")):
            raise ValueError("outer WildClaw evaluation needs metered external target and outer driver transports")
        if target_transport["advertise_host"] != proxy_advertise_host:
            raise ValueError("WildClaw proxy_advertise_host must match target driver_transport.advertise_host")

        self.source_name, self.inner_seed_source = source, inner_seed_source
        self.task_paths, self.split, self.task_profile = tuple(task_paths), split, profile
        self.target_runtime, self.outer_runtime = target_runtime, outer_runtime
        self.target_settings = RunnerSettings(
            image=image,
            proxy_advertise_host=proxy_advertise_host,
            cpu=cpu,
            mem_gb=mem_gb,
            pids_limit=pids_limit,
            gateway_port=gateway_port,
            gateway_ready_s=gateway_ready_s,
            task_timeout_s=task_timeout_s,
            model_timeout_s=model_timeout_s,
            model_max_tokens=model_max_tokens,
            grader_timeout_s=grader_timeout_s,
            warmup_timeout_s=warmup_timeout_s,
            driver_relay_port=driver_relay_port,
            proxy_transport=target_transport.get("delivery", "tcp"),
            input_max_bytes=input_max_bytes,
            output_max_bytes=output_max_bytes,
            network=network,
            verifier_network=verifier_network,
            grade_on_agent_error=grade_on_agent_error,
            ambient_env_names=tuple(ambient_env_names),
            egress=egress,
        )
        if outer_transport.get("delivery", "tcp") != "tcp":
            raise ValueError("the outer builder reaches its driver over tcp")
        self.container_compute, self.container_unit = container_device_config(container_compute, container_unit,
                                                                              cpu=cpu, mem_gb=mem_gb)
        self.container_unit_facts = container_unit_facts(container_compute, container_unit, self.container_unit)
        #: How many target task units a round runs at once, on the inner
        #: scorer this plugin builds; part of the protocol, so the fingerprint
        #: carries it.
        self.concurrency = concurrency_option(concurrency)
        assert_round_fits_its_units(self.container_unit, self.concurrency)
        self.resolver = self.container_backend = self.container_host = None
        self.target_driver, self.target_driver_transport = target_spec.to_dict(), dict(target_transport)
        self.judge_driver_transport = _judge_transport(judge_driver_transport, target_transport)
        self.judge_driver = _judge_driver(judge_driver, self.judge_driver_transport)
        self.outer_driver, self.outer_driver_transport = outer_spec.to_dict(), dict(outer_transport)
        self.worker = OuterWorkerSettings(
            image=outer_worker_image,
            runtime_source_root=Path(runtime_source_root),
            python=outer_python,
            session_timeout_s=outer_session_timeout_s,
            execution_timeout_s=outer_execution_timeout_s,
            queue_timeout_s=outer_queue_timeout_s,
            cpu=outer_cpu,
            mem_gb=outer_mem_gb,
            environment=outer_environment,
        )
        self.tasks: tuple[TaskSpec, ...] = ()
        self.source_root: Path | None = None
        self.inner_seed: Path | None = None
        self.input_manifest: Mapping[str, object] = {}
        self.inner_fingerprint = ""
        self.fingerprint = ""
        self.scorer: WildClawBenchOuterHarnessScorer | None = None

    def required_gpu_leases(self):
        """The leases one outer round holds at once, for launch readiness.

        The target units, which is the most of them live together: the
        builder's own worker lease is taken and released before the target
        round starts, so it never overlaps them.
        """
        return [{"gpu": 0, "role": "heval", "label": "container task unit %d" % index}
                for index in range(1, self.concurrency + 1)]

    def configure_compute(self, resolver):
        self.resolver = resolver

    def preflight_notes(self) -> dict[str, object]:
        return {"container_unit": dict(self.container_unit_facts)}

    def prepare(self, context):
        from multivac_rsi.agent_cpu import assert_image_digest_pinned
        from multivac_rsi.artifacts import path_identity

        from .openclaw_harness import openclaw_harness_manifest

        self.container_backend = create_container_backend(self.resolver, self.container_compute)

        self.target_settings = RunnerSettings(
            **{**self.target_settings.__dict__, "image": assert_image_digest_pinned(self.target_settings.image)}
        )
        self.worker = replace(self.worker, image=assert_image_digest_pinned(self.worker.image))
        if not (self.worker.runtime_source_root / "src" / "multivac_rsi").is_dir():
            raise ValueError("outer harness runtime_source_root must contain src/multivac_rsi")
        source = Path(context.sources[self.source_name]).resolve()
        inner_seed = Path(context.sources[self.inner_seed_source]).resolve()
        if not (source / "tasks").is_dir():
            raise ValueError("WildClaw source lacks tasks/")
        if self.task_profile is not None:
            pinned = (context.source_pins.get(self.source_name) or {}).get("git_commit")
            if pinned != self.task_profile["upstream_git_commit"]:
                raise ValueError("WildClaw task profile and configured source pin differ")
            _validate_profile_source_coverage(self.task_profile, source)
        tasks = []
        for relative in self.task_paths:
            safe = Path(relative)
            if safe.is_absolute() or ".." in safe.parts or "\\" in relative:
                raise ValueError("WildClaw task_paths must stay inside the source")
            tasks.append(parse_task(source / safe, source_root=source))
        from .openclaw_harness import validate_openclaw_harness

        validate_openclaw_harness(inner_seed)
        self.source_root, self.inner_seed, self.tasks = source, inner_seed, tuple(tasks)
        # The target rounds this outer round runs are the inner rounds, on the
        # same unit shape, so the same worst case has to fit the same lease.
        assert_lease_wall_fits(self.tasks, settings=self.target_settings, unit=self.container_unit,
                               concurrency=self.concurrency)
        self.input_manifest = task_input_manifest(self.tasks, source_root=source)
        evaluation = context.package.host.run_intent.evaluation
        baseline = evaluation.get("baseline", {})
        if baseline.get("reference_id") != "generation_harness":
            raise ValueError("outer WildClaw evaluation requires the generation_harness baseline")
        inner_protocol = {
            "source": _safe_source_pin(context.source_pins.get(self.source_name)),
            "target_runtime": self.target_runtime,
            "split": self.split,
            "task_paths": list(self.task_paths),
            **(
                {
                    "task_profile": {
                        key: self.task_profile[key]
                        for key in ("id", "sha256", "upstream_git_commit", "upstream_dataset_revision")
                    }
                }
                if self.task_profile is not None
                else {}
            ),
            "input_manifest": self.input_manifest,
            "concurrency": self.concurrency,
            "runner": self.target_settings.protocol(),
            "driver": _driver_protocol(self.target_driver),
            "driver_transport": _transport_protocol(self.target_driver_transport),
            **({"judge_driver_transport": _transport_protocol(self.judge_driver_transport)}
               if self.judge_driver_transport is not None else {}),
            **({"judge_driver": judge_driver_protocol(self.judge_driver)} if self.judge_driver is not None else {}),
        }
        self.inner_fingerprint = inner_evaluator_fingerprint(inner_protocol)
        prompt = Path(__file__).resolve().parents[1] / "agent_outer_protocol.md"
        outer_protocol = {
            "candidate_scope": "outer_rsi_agent",
            "outer_runtime": self.outer_runtime,
            "target_runtime": self.target_runtime,
            "inner_evaluator_fingerprint": self.inner_fingerprint,
            "inner_seed": {**path_identity(inner_seed), "manifest": openclaw_harness_manifest(inner_seed)},
            "outer_builder": self.worker.protocol(),
            "outer_driver": _driver_protocol(self.outer_driver),
            "outer_driver_transport": _transport_protocol(self.outer_driver_transport),
            "prompt_sha256": _sha256(prompt),
        }
        self.fingerprint = evaluator_fingerprint(outer_protocol)
        metrics = [dict(metric) for metric in evaluation.get("metrics", ())]
        if not any(metric.get("id") == "overall_score_gain" for metric in metrics):
            metrics.append({"id": "overall_score_gain", "direction": "maximize", "public": True})
        return {
            "adapter": ADAPTER,
            "split": self.split,
            "candidate_kind": CANDIDATE_KIND,
            "backend_api_version": "multivac_rsi.evaluation_backend.v1",
            "execution_mode": "async",
            "required_capabilities": ["asynchronous"],
            "metrics": metrics,
            "evaluator_runtime": {
                "image": self.target_settings.image,
                "outer_worker_image": self.worker.image,
                "fingerprint": self.fingerprint,
                "target_runtime": self.target_runtime,
                "outer_runtime": self.outer_runtime,
                **({"task_profile": self.task_profile["id"]} if self.task_profile is not None else {}),
            },
            "baseline": {
                "required": True,
                "reference_id": "generation_harness",
                "comparison": "generation_harness",
                "metric": "overall_score",
            },
        }

    def freeze(self, context):
        if self.source_root is None or self.inner_seed is None:
            raise RuntimeError("outer WildClaw evaluator has not prepared its source")
        private = Path(context.private_dir)
        (private / "wildclawbench_outer_harness_protocol.json").write_text(
            json.dumps(
                {
                    "fingerprint": self.fingerprint,
                    "inner_evaluator_fingerprint": self.inner_fingerprint,
                    "task_paths": self.task_paths,
                    "input_manifest": self.input_manifest,
                    "task_profile": self.task_profile,
                },
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        # Register the measured split with the run's training guard: this
        # package has one split, gate and final both score on it, and no task
        # of it is published to the improvement side. What the record can and
        # cannot catch is in ``held_out_fingerprints``; without it a run that
        # trains reports that no check was performed.
        host = getattr(context, "host", None)
        held = held_out_fingerprints(self.tasks, split=self.split)
        if held and host is not None:
            from multivac_rsi.heldout_guard import record_fingerprints

            record_fingerprints(host.run_dir, held, source=self.source_name)
        return {
            "candidate_kind": CANDIDATE_KIND,
            "generation_reference": "generation_harness",
            "outer_runtime": self.outer_runtime,
            "target_runtime": self.target_runtime,
            "task_profile": self.task_profile,
            "task_count": len(self.tasks),
        }

    def bind(self, context, registry, workspace):
        if self.source_root is None or self.inner_seed is None or not self.fingerprint:
            raise RuntimeError("outer WildClaw evaluator was not prepared")
        self.container_host = bind_container_host(context, self.container_backend, self.container_unit,
                                                   concurrency=self.concurrency)
        self.scorer = WildClawBenchOuterHarnessScorer(
            context.host,
            source_root=self.source_root,
            tasks=self.tasks,
            target_settings=self.target_settings,
            input_manifest=self.input_manifest,
            target_driver=self.target_driver,
            target_driver_transport=self.target_driver_transport,
            outer_driver=self.outer_driver,
            outer_driver_transport=self.outer_driver_transport,
            inner_seed=self.inner_seed,
            worker=self.worker,
            forbidden_agent_root=workspace,
            container_host=self.container_host,
            container_unit=self.container_unit,
            judge_driver_transport=self.judge_driver_transport,
            judge_driver=self.judge_driver,
            concurrency=self.concurrency,
        )
        register_wildclawbench_outer_harness_evaluation(
            registry,
            scorer=self.scorer,
            fingerprint=self.fingerprint,
            split=self.split,
            baseline_receipt_path=context.host.run_dir / "heval/baseline_receipt.json",
            container_unit_facts=self.container_unit_facts,
        )

    def reference_bound(self, reference_id, path):
        if reference_id != "generation_harness":
            raise ValueError("unexpected outer WildClaw reference id")
        if self.scorer is None:
            raise RuntimeError("outer WildClaw scorer is not bound")
        self.scorer.baseline_reference = Path(path)

    def candidate_digest(self, path):
        if self.scorer is not None:
            return self.scorer.candidate_digest(path)
        from multivac_rsi.monitor import payload_digest
        from multivac_rsi.self_iteration import validate_harness

        validate_harness(path, runtime=OUTER_RUNTIME, scope="outer_rsi_agent")
        return payload_digest(kind=CANDIDATE_KIND, answers={}, path=Path(path))

    def close(self, context):
        if self.container_host is not None:
            self.container_host.close()


__all__ = [
    "ADAPTER",
    "CANDIDATE_KIND",
    "OUTER_RUNTIME",
    "TARGET_RUNTIME",
    "OuterHarnessScore",
    "OuterWorkerSettings",
    "WildClawBenchOuterHarnessAdapter",
    "WildClawBenchOuterHarnessEvaluation",
    "WildClawBenchOuterHarnessScorer",
    "evaluator_fingerprint",
    "register_wildclawbench_outer_harness_evaluation",
]
