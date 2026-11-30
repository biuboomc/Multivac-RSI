"""Nested evaluation for an outer DSH harness that builds an OSWorld harness."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import tempfile
import time
import uuid
from typing import Mapping

from multivac_rsi.deadline import DEADLINE as DEADLINE_OWN
from multivac_rsi.deadline import OK as DEADLINE_OK
from multivac_rsi.deadline import deadline_verdict

from .evaluation import (
    PAIRED_GAIN,
    OsWorldHarnessScorer,
    baseline_round_dir,
    bound_reference_digest,
    checked_reference_receipt,
    paired_reference_round,
    checked_paired_scored_gain,
    _safe_source_pin,
    bind_container_host,
    container_device_config,
    container_unit_facts,
    create_container_backend,
    evaluator_fingerprint as inner_fingerprint,
    pin_runner_images,
    runner_settings_and_driver,
    task_outcomes,
    task_record_count,
)
from .runner import (
    RunnerSettings,
    TARGET_RUNTIME,
    TaskResult,
    TaskSpec,
    aggregate_task_results,
    desktop_env_digest,
    load_task_profile,
    osworld_harness_manifest,
    parse_task,
    task_input_manifest,
    validate_osworld_harness,
)


ADAPTER = "osworld_outer_harness"
CANDIDATE_KIND = "agent_harness"
OUTER_RUNTIME = "dsh"
_WORKER_SCHEMA = "multivac_rsi.osworld.outer-builder.v1"
_RESERVED_ENV = frozenset({"PYTHONPATH", "NO_PROXY", "no_proxy", "RSI_DRIVER_PROXY_SCOPE_ID", "RSI_AGENT_DRIVER_API_KEY", "OPENAI_API_KEY", "DSH_API_KEY", "DEEPSEEK_API_KEY", "RSI_LLM_API_KEY"})


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _driver_protocol(driver: Mapping[str, object]) -> dict[str, object]:
    return {key: driver[key] for key in ("kind", "model", "timeout_s", "api_protocol", "output_limit_parameter", "reasoning_allowance") if key in driver}


def _transport_protocol(transport: Mapping[str, object]) -> dict[str, object]:
    return {key: transport[key] for key in ("kind", "bounds_plugin", "options", "advertise_host", "delivery") if key in transport}


WORKER_PACKAGES = ("multivac_rsi_evals_harness_support",)


def evaluator_fingerprint(protocol: Mapping[str, object]) -> str:
    from multivac_rsi import self_iteration
    from multivac_rsi.runner import engines
    from multivac_rsi_evals_harness_support import outer_harness_base

    sources = {
        "outer_harness_evaluation.py": _sha256(Path(__file__)),
        "outer_harness_worker.py": _sha256(Path(__file__).with_name("outer_harness_worker.py")),
        "multivac_rsi_evals_harness_support/outer_harness_base.py": _sha256(Path(outer_harness_base.__file__)),
        "evaluation.py": _sha256(Path(__file__).with_name("evaluation.py")),
        "runner.py": _sha256(Path(__file__).with_name("runner.py")),
        "unit_loop.py": _sha256(Path(__file__).with_name("unit_loop.py")),
        "self_iteration.py": _sha256(Path(self_iteration.__file__)),
        "dsh_engine.py": _sha256(Path(engines.__file__)),
    }
    payload = json.dumps({"sources": sources, "protocol": dict(protocol)}, ensure_ascii=False,
                         sort_keys=True, separators=(",", ":")).encode("utf-8")
    return "osworld-outer-harness@sha256:" + hashlib.sha256(payload).hexdigest()


@dataclass(frozen=True)
class OuterWorkerSettings:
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
            raise ValueError("outer OSWorld worker image is required")
        if not isinstance(self.python, str) or not self.python:
            raise ValueError("outer OSWorld worker python is required")
        for name in ("session_timeout_s", "execution_timeout_s", "queue_timeout_s", "mem_gb"):
            if type(getattr(self, name)) is not int or getattr(self, name) <= 0:
                raise ValueError("outer OSWorld worker " + name + " must be a positive integer")
        if isinstance(self.cpu, bool) or not isinstance(self.cpu, (int, float)) or self.cpu <= 0:
            raise ValueError("outer OSWorld worker cpu must be positive")
        environment = dict(self.environment or {})
        if (any(not isinstance(key, str) or not key or not isinstance(value, str) for key, value in environment.items())
                or _RESERVED_ENV & set(environment)):
            raise ValueError("outer OSWorld worker environment overrides a reserved setting")
        object.__setattr__(self, "environment", environment)

    def protocol(self) -> dict[str, object]:
        return {"image": self.image, "python": self.python, "session_timeout_s": self.session_timeout_s,
                "execution_timeout_s": self.execution_timeout_s, "queue_timeout_s": self.queue_timeout_s,
                "cpu": self.cpu, "mem_gb": self.mem_gb, "environment": dict(self.environment or {}),
                "runtime": "staged-multivac-rsi-source"}


@dataclass(frozen=True)
class OuterHarnessScore:
    results: tuple[TaskResult, ...]
    builder_manifest: Mapping[str, object]
    #: Set when the outer profile used all the time it declares for its own
    #: builder session: no target harness was produced, so no task ran, and
    #: this round's score is the zero that says so. Not an error: the profile
    #: had its time.
    builder_deadline: bool = False


def _worker_proxy_bypass(environment: Mapping[str, str], host: str) -> dict[str, str]:
    values = dict(environment)
    existing = [part.strip() for part in values.get("NO_PROXY", values.get("no_proxy", "")).split(",") if part.strip()]
    if host not in existing:
        existing.append(host)
    values["NO_PROXY"] = ",".join(existing)
    values["no_proxy"] = values["NO_PROXY"]
    return values


class OsWorldOuterHarnessScorer:
    """Outer profile -> fresh inner target harness -> OSWorld task score."""

    def __init__(self, host, *, source_root: str | Path, tasks: tuple[TaskSpec, ...], target_settings: RunnerSettings,
                 input_manifest: Mapping[str, object], target_driver: Mapping[str, object],
                 target_driver_transport: Mapping[str, object], outer_driver: Mapping[str, object],
                 outer_driver_transport: Mapping[str, object], inner_seed: str | Path, worker: OuterWorkerSettings,
                 forbidden_agent_root: str | Path | None = None, container_host=None,
                 container_unit: Mapping[str, object] | None = None, split: str = "domains_n3_v1",
                 task_profile: Mapping[str, object] | None = None, concurrency: object = None):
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
        self.forbidden_agent_root = Path(forbidden_agent_root).resolve() if forbidden_agent_root is not None else None
        self.baseline_reference: Path | None = None
        from .target_serving import TaskSets

        # The outer variant scores one split: the inner scorer is given that one
        # task set, already verified here, under the split's own name.
        task_sets = TaskSets({split: dict(task_profile or {})}, gate=split)
        task_sets.tasks[split] = self.tasks
        task_sets.manifests[split] = self.input_manifest
        self.split = split
        self.target_scorer = OsWorldHarnessScorer(
            host, source_root=self.source_root, task_sets=task_sets, settings=self.target_settings,
            driver=self.target_driver,
            driver_transport=self.target_driver_transport, forbidden_agent_root=self.forbidden_agent_root,
            container_host=container_host, container_unit=container_unit,
            concurrency=concurrency,
        )

    def candidate_digest(self, path: str | Path) -> str:
        from multivac_rsi.monitor import payload_digest
        from multivac_rsi.self_iteration import validate_harness

        validate_harness(path, runtime=OUTER_RUNTIME, scope="outer_rsi_agent")
        return payload_digest(kind=CANDIDATE_KIND, answers={}, path=Path(path))

    @contextmanager
    def _outer_session_driver(self):
        from multivac_rsi.agent_driver import AgentDriverSpec
        from multivac_rsi.agent_process import DRIVER_CREDENTIAL_ENV
        from multivac_rsi.driver_proxy import DriverStreamProxy
        from multivac_rsi.driver_transport import SCOPE_ENV, configured_model_client

        spec = AgentDriverSpec(**self.outer_driver)
        transport = self.outer_driver_transport
        journal = self.host.trajectory_journal()

        def on_failure(**fields):
            journal.append("driver_upstream_failure", purpose="osworld_outer_harness", **fields)

        with configured_model_client(self.host, spec, transport) as client:
            proxy = DriverStreamProxy(client, host=transport.get("listen_host", "0.0.0.0"),
                                      port=transport.get("port", 0), on_failure=on_failure)
            proxy.start()
            try:
                advertised = str(transport["advertise_host"])
                host_part = "[" + advertised + "]" if ":" in advertised else advertised
                driver = {**spec.to_dict(), "base_url": "http://" + host_part + ":" + str(proxy.server.server_port) + "/v1",
                          "api_key_env": DRIVER_CREDENTIAL_ENV}
                yield driver, {SCOPE_ENV: proxy.scope_id}, proxy.api_key, advertised
            finally:
                proxy.close()

    @staticmethod
    def _assert_no_credential(path: Path, files: list[str], credential: str) -> None:
        for relative in files:
            if credential in (path / relative).read_text(encoding="utf-8"):
                raise RuntimeError("outer builder attempted to place a scoped credential in the target harness")

    def _build_inner_harness(self, candidate: Path, *, run_dir: Path) -> tuple[Path, Mapping[str, object]]:
        from multivac_rsi.agent_cpu import stage_platform_runtime
        from multivac_rsi.compute.lease import LeaseSpec, Role
        from multivac_rsi.compute.readiness import wait_compute_ready
        from multivac_rsi.evaluation_backend import EvaluationExecutionError

        compute = self.host.host_compute()
        lease = compute.request(LeaseSpec(Role.WORKER, self.worker.image, self.worker.execution_timeout_s + 900,
                                          gpu=0, cpu=float(self.worker.cpu), mem_gb=self.worker.mem_gb,
                                          label="osworld-outer-builder-" + uuid.uuid4().hex[:10]))
        evidence = run_dir / "outer_builder"
        evidence.mkdir(parents=True, exist_ok=True)
        started = time.monotonic()
        try:
            wait_compute_ready(compute, lease, self.worker.queue_timeout_s)
            runtime = stage_platform_runtime(compute, lease, self.worker.runtime_source_root, WORKER_PACKAGES)
            worker_root = compute.agent_mount_path(lease)
            compute.put(lease, candidate, worker_root + "/outer_harness")
            compute.put(lease, self.inner_seed, worker_root + "/inner_seed")
            compute.put(lease, Path(__file__).with_name("outer_harness_worker.py"), worker_root + "/outer_harness_worker.py")
            compute.put(lease, Path(__file__).resolve().parents[1] / "agent_outer_protocol.md", worker_root + "/agent_outer_protocol.md")
            with self._outer_session_driver() as (driver, driver_environment, credential, advertised):
                with tempfile.TemporaryDirectory(prefix="rsi-osworld-outer-") as temporary:
                    temp = Path(temporary)
                    secret = temp / "driver_credential"
                    secret.touch(mode=0o600)
                    secret.write_text(credential, encoding="utf-8")
                    config = {
                        "schema_version": _WORKER_SCHEMA, "outer_harness": worker_root + "/outer_harness",
                        "inner_seed": worker_root + "/inner_seed", "workdir": worker_root + "/session",
                        "output": worker_root + "/out", "prompt": worker_root + "/agent_outer_protocol.md",
                        "credential_file": worker_root + "/driver_credential", "driver": driver,
                        "session_id": "osworld-outer-harness-builder",
                    }
                    config_path = temp / "config.json"
                    config_path.write_text(json.dumps(config, ensure_ascii=False) + "\n", encoding="utf-8")
                    compute.put(lease, secret, worker_root + "/driver_credential")
                    compute.put(lease, config_path, worker_root + "/config.json")
                environment = _worker_proxy_bypass({**dict(self.worker.environment or {}), **driver_environment,
                    "PYTHONPATH": runtime["PYTHONPATH"], "RSI_TURN_TIMEOUT_S": str(self.worker.session_timeout_s)}, advertised)
                result = compute.connect_exec(lease, ["env", *[key + "=" + value for key, value in sorted(environment.items())],
                    self.worker.python, worker_root + "/outer_harness_worker.py", worker_root + "/config.json"],
                    timeout_s=self.worker.execution_timeout_s)
                (evidence / "worker.json").write_text(json.dumps({"schema_version": _WORKER_SCHEMA,
                    "exit_code": result.exit_code, "timed_out": result.timed_out,
                    "elapsed_s": round(time.monotonic() - started, 3), "lease_id": str(lease)}, indent=2) + "\n",
                    encoding="utf-8")
                # Whose deadline ended the builder session (``multivac_rsi.deadline``),
                # by the same rule the target runner uses: a session that used
                # all the time the outer profile declares for itself is that
                # profile's own result, not evaluator infrastructure failing.
                verdict = deadline_verdict(
                    timed_out=result.timed_out, failed=result.exit_code != 0 and not result.timed_out,
                    declared_s=self.worker.session_timeout_s,
                    effective_s=min(self.worker.session_timeout_s, self.worker.execution_timeout_s))
                if verdict == DEADLINE_OWN:
                    return None, {"status": "deadline", "turn_status": "deadline",
                                  "deadline": "outer_session_timeout_s",
                                  "session_timeout_s": self.worker.session_timeout_s}
                if verdict != DEADLINE_OK:
                    raise EvaluationExecutionError("outer OSWorld harness builder failed; Host evidence is retained", kind="provider", retryable=False)
                artifact = compute.get(lease, worker_root + "/out")
                output = self.host.artifacts.resolve(artifact)
                try:
                    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
                except (OSError, ValueError) as error:
                    raise EvaluationExecutionError("outer OSWorld builder returned no valid manifest", kind="evaluator") from error
                generated = output / "generated_harness"
                if not isinstance(manifest, Mapping) or manifest.get("schema_version") != _WORKER_SCHEMA or manifest.get("status") != "ok" or manifest.get("turn_status") != "ok":
                    raise EvaluationExecutionError("outer OSWorld builder manifest differs", kind="evaluator")
                files = validate_osworld_harness(generated)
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
        # ``split`` is required here: this branch made it a keyword-only
        # argument of ``OsWorldHarnessScorer.__call__``, so the call trunk
        # carries would raise TypeError rather than score the wrong split.
        results = self.target_scorer(generated, baseline=False, run_dir=Path(run_dir) / "target_evaluation",
                                     split=self.split)
        return OuterHarnessScore(tuple(results), manifest)


class OsWorldOuterHarnessAdapter:
    name = ADAPTER

    def __init__(self, scorer: OsWorldOuterHarnessScorer, *, fingerprint: str, split: str,
                 baseline_receipt_path: Path | None = None,
                 container_unit_facts: Mapping[str, object] | None = None):
        self.scorer, self.fingerprint, self.split = scorer, fingerprint, split
        self.baseline_receipt_path, self._receipt = baseline_receipt_path, None
        self.container_unit_facts = dict(container_unit_facts) if container_unit_facts is not None else None

    def prepare(self, target: Mapping[str, object], *, run_dir: Path) -> Path:
        run_dir.mkdir(parents=True, exist_ok=True)
        return run_dir

    def _baseline_receipt(self) -> Mapping[str, object]:
        """The outer reference round's own receipt, checked to be this protocol's."""
        if self.baseline_receipt_path is None or not self.baseline_receipt_path.is_file():
            raise ValueError("outer OSWorld candidate evaluation requires a completed baseline receipt")
        return checked_reference_receipt(
            json.loads(self.baseline_receipt_path.read_text(encoding="utf-8")),
            fingerprint=self.fingerprint, what="outer baseline receipt",
            expected_model=bound_reference_digest(self.scorer))

    def _baseline_score(self) -> float:
        baseline = self._baseline_receipt()
        try:
            return float(baseline["metrics"]["overall_score"])
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError("outer OSWorld baseline receipt has no overall_score") from error

    def score(self, candidate: object, target: Mapping[str, object], *, run_dir: Path):
        from multivac_rsi.adapters import EvaluationReceipt

        if target.get("split") != self.split:
            raise ValueError("configured outer OSWorld split differs from the bound task set")
        context = target.get("execution_context", {})
        if not isinstance(context, Mapping):
            raise ValueError("outer OSWorld execution context must be an object")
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
        elif reference:
            metrics = aggregate_task_results(outcome.results)
            metrics["overall_score_gain"] = 0.0
            # The reference is the arm everything is measured against, so its
            # own paired gain is zero by construction.
            metrics[PAIRED_GAIN] = 0.0
        else:
            metrics = aggregate_task_results(outcome.results)
            paired = paired_reference_round(context, fingerprint=self.fingerprint,
                                            expected_model=bound_reference_digest(self.scorer))
            round_dir, baseline = ((None, self._baseline_receipt()) if paired is None else paired)
            metrics["overall_score_gain"] = metrics["overall_score"] - float(baseline["metrics"]["overall_score"])
            # An outer round keeps its target tasks' records one level down,
            # under ``target_evaluation``, whichever way the reference round
            # was named. Reading the round directory itself found no task
            # records, so every gate submission and every report target
            # reported a paired gain of 0.0 over 0 tasks -- "nothing was
            # compared" printed as "no change".
            reference_round = baseline_round_dir(baseline) if round_dir is None else Path(round_dir)
            metrics[PAIRED_GAIN], paired_tasks = checked_paired_scored_gain(
                outcome.results, reference_round / "target_evaluation",
                where="outer paired comparison")
        generated = outcome.builder_manifest.get("generated_harness", {})
        metadata = {"tasks": len(outcome.results), "scored_tasks": sum(item.scored for item in outcome.results),
                    "agent_errors": sum(item.error is not None for item in outcome.results),
                    "task_records": task_record_count(Path(run_dir) / "target_evaluation"),
                    "purpose": "reference" if reference else "candidate", "split": self.split,
                    **({} if paired_tasks is None else {"paired_scored_tasks": paired_tasks}),
                    **({"builder_deadline": "outer_session_timeout_s"} if outcome.builder_deadline else {}),
                    "outcomes": (task_outcomes(outcome.results) if outcome.results else
                                 {"classes": {"outer_harness_build": "scored"}, "scored_mean": 0.0}),
                    **({} if self.container_unit_facts is None else {"container_unit": dict(self.container_unit_facts)}),
                    "builder": {"status": outcome.builder_manifest.get("status"),
                                "turn_status": outcome.builder_manifest.get("turn_status"),
                                "generated_file_count": len(generated.get("files", ())) if isinstance(generated, Mapping) else 0,
                                "generated_size_bytes": generated.get("size_bytes") if isinstance(generated, Mapping) else None}}
        receipt = EvaluationReceipt(self.name, self.fingerprint,
            str(context.get("candidate_sha256") or self.scorer.candidate_digest(candidate_path)), metrics,
            str(Path(run_dir) / "receipt.json"), metadata)
        Path(run_dir).mkdir(parents=True, exist_ok=True)
        Path(run_dir, "receipt.json").write_text(json.dumps(asdict(receipt), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        if reference and self.baseline_receipt_path is not None:
            self.baseline_receipt_path.parent.mkdir(parents=True, exist_ok=True)
            self.baseline_receipt_path.write_text(json.dumps(asdict(receipt), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        self._receipt = receipt
        return receipt

    def receipt(self):
        return self._receipt

    def project_feedback(self, receipt, *, policy: Mapping[str, object]) -> Mapping[str, object]:
        names = {str(value) for value in policy.get("metrics", ())}
        return {"metrics": {name: value for name, value in receipt.metrics.items() if name in names}}


def register_osworld_outer_evaluation(registry, *, scorer: OsWorldOuterHarnessScorer, fingerprint: str, split: str,
                                      baseline_receipt_path: Path,
                                      container_unit_facts: Mapping[str, object] | None = None) -> str:
    from multivac_rsi.evaluation_backend import EvaluationCapabilities, ThreadedEvaluationBackend
    allowed = {"overall_score", "overall_score_gain", PAIRED_GAIN, "scored_task_rate", "agent_error_rate"}

    def adapter(target):
        if target.get("adapter") != ADAPTER or target.get("candidate_kind") != CANDIDATE_KIND:
            raise ValueError("configured outer OSWorld adapter or candidate kind differs from the bound evaluator")
        if target.get("split") != split or target.get("evaluator_runtime", {}).get("fingerprint") != fingerprint:
            raise ValueError("configured outer OSWorld protocol differs from the bound evaluator")
        if any(metric.get("id") not in allowed for metric in target.get("metrics", ())):
            raise ValueError("unsupported outer OSWorld metric")
        return OsWorldOuterHarnessAdapter(scorer, fingerprint=fingerprint, split=split,
                                          baseline_receipt_path=baseline_receipt_path,
                                          container_unit_facts=container_unit_facts)

    def backend(target):
        adapter(target)
        return ThreadedEvaluationBackend(adapter, EvaluationCapabilities(
            name=ADAPTER, modalities=frozenset({"agent", "vision"}), candidate_kinds=frozenset({CANDIDATE_KIND}),
        ))

    registry.register("evaluation", ADAPTER, adapter)
    registry.register("evaluation_backend", ADAPTER, backend)
    return fingerprint


class OsWorldOuterHarnessEvaluation:
    """Configured plugin for outer DSH-harness self-iteration."""

    #: This evaluation's promotion metric pairs the two arms task by task, so
    #: the final protocol measures one reference before the candidate in every
    #: repeat and tells the candidate's measurement which reference round is
    #: its pair.
    paired_reference_required = True

    def __init__(self, *, source: str, inner_seed_source: str, split: str, driver: Mapping[str, object],
                 driver_transport: Mapping[str, object], outer_driver: Mapping[str, object],
                 outer_driver_transport: Mapping[str, object], outer_worker_image: str,
                 runtime_source_root: str | Path, vm_image: str, env_image: str, path_to_vm: str,
                 container_compute: Mapping[str, object], container_unit: Mapping[str, object],
                 task_profile: str = "domains_n3_v1",
                 target_runtime: str = TARGET_RUNTIME, outer_runtime: str = OUTER_RUNTIME,
                 provider_name: str = "docker", screen_width: int = 1920, screen_height: int = 1080,
                 max_steps: int = 15, task_timeout_s: int = 900, task_setup_timeout_s: int = 300, model_timeout_s: int = 120,
                 model_max_tokens: int = 4096, action_pause_s: float = 1.0, enable_proxy: bool = False,
                 vm_cpus: int = 4, vm_ram_gb: int = 4, vm_mem_gb: int = 6, vm_disk_size_gb: int = 32,
                 vm_ready_timeout_s: int = 600, env_cpus: float = 2.0, env_mem_gb: int = 4,
                 network: str = "default", relay_port: int = 18790, max_invalid_replies: int | None = None,
                 egress: Mapping[str, object] | None = None,
                 temperature: float = 0.0, top_p: float | None = None, top_k: int | None = None,
                 min_p: float | None = None, presence_penalty: float | None = None,
                 history_steps: int = 0, concurrency: object = None,
                 outer_python: str = "python3", outer_session_timeout_s: int = 7200,
                 outer_execution_timeout_s: int = 9000, outer_queue_timeout_s: int = 7200,
                 outer_cpu: float = 2.0, outer_mem_gb: int = 8, outer_environment: Mapping[str, str] | None = None):
        if not all(isinstance(value, str) and value and "/" not in value for value in (source, inner_seed_source)):
            raise ValueError("outer OSWorld source names must name configured sources")
        if not isinstance(split, str) or not split:
            raise ValueError("outer OSWorld split is required")
        if target_runtime != TARGET_RUNTIME or outer_runtime != OUTER_RUNTIME:
            raise ValueError("outer OSWorld evaluator supports target_runtime=osworld and outer_runtime=dsh")
        from multivac_rsi.agent_driver import AgentDriverSpec
        from multivac_rsi.driver_transport import validate_transport

        outer_spec = AgentDriverSpec(**dict(outer_driver))
        if outer_spec.kind != "openai_compatible" or outer_spec.api_protocol != "chat_completions":
            raise ValueError("outer OSWorld evaluation needs OpenAI-compatible chat-completions drivers")
        outer_transport = validate_transport(outer_driver_transport)
        if not outer_transport or outer_transport.get("service_binding") or not outer_transport.get("advertise_host"):
            raise ValueError("outer OSWorld evaluation needs external metered driver transports")
        self.source_name, self.inner_seed_source, self.split = source, inner_seed_source, split
        self.target_runtime, self.outer_runtime = target_runtime, outer_runtime
        self.task_profile = load_task_profile(task_profile)
        self.target_settings, self.target_driver, self.target_driver_transport = runner_settings_and_driver(
            driver, driver_transport, vm_image=vm_image, env_image=env_image, path_to_vm=path_to_vm,
            provider_name=provider_name, screen_width=screen_width, screen_height=screen_height,
            max_steps=max_steps, task_timeout_s=task_timeout_s,
            task_setup_timeout_s=task_setup_timeout_s, model_timeout_s=model_timeout_s,
            model_max_tokens=model_max_tokens, action_pause_s=action_pause_s, enable_proxy=enable_proxy,
            vm_cpus=vm_cpus, vm_ram_gb=vm_ram_gb, vm_mem_gb=vm_mem_gb, vm_disk_size_gb=vm_disk_size_gb,
            vm_ready_timeout_s=vm_ready_timeout_s, env_cpus=env_cpus, env_mem_gb=env_mem_gb, network=network,
            relay_port=relay_port, max_invalid_replies=max_invalid_replies,
            temperature=temperature, top_p=top_p, top_k=top_k, min_p=min_p,
            presence_penalty=presence_penalty, history_steps=history_steps, egress=egress)
        self.concurrency = concurrency
        self.container_compute, self.container_unit = container_device_config(
            container_compute, container_unit, settings=self.target_settings)
        self.container_unit_facts = container_unit_facts(container_compute, container_unit, self.container_unit)
        self.resolver = None
        self.container_backend = None
        self.container_host = None
        self.desktop_env_sha256 = ""
        self.outer_driver, self.outer_driver_transport = outer_spec.to_dict(), dict(outer_transport)
        self.worker = OuterWorkerSettings(image=outer_worker_image, runtime_source_root=Path(runtime_source_root),
            python=outer_python, session_timeout_s=outer_session_timeout_s, execution_timeout_s=outer_execution_timeout_s,
            queue_timeout_s=outer_queue_timeout_s, cpu=outer_cpu, mem_gb=outer_mem_gb, environment=outer_environment)
        self.source_root: Path | None = None
        self.inner_seed: Path | None = None
        self.tasks: tuple[TaskSpec, ...] = ()
        self.input_manifest: Mapping[str, object] = {}
        self.inner_evaluator_fingerprint = ""
        self.fingerprint = ""
        self.scorer: OsWorldOuterHarnessScorer | None = None

    def configure_compute(self, resolver):
        self.resolver = resolver

    def preflight_notes(self) -> dict[str, object]:
        return {"container_unit": dict(self.container_unit_facts)}

    @staticmethod
    def required_gpu_leases():
        """None of its own: the target is an endpoint this evaluator does not serve."""
        return []

    @staticmethod
    def required_candidate_producer():
        """An outer harness tree, written by the Agent in its own workspace."""
        return "agent"

    def prepare(self, context):
        from multivac_rsi.agent_cpu import assert_image_digest_pinned

        # Refused here, before any source, proxy or lease exists.
        self.container_backend = create_container_backend(self.resolver, self.container_compute)
        self.target_settings = pin_runner_images(self.target_settings)
        self.worker = OuterWorkerSettings(**{**self.worker.__dict__, "image": assert_image_digest_pinned(self.worker.image)})
        if not (self.worker.runtime_source_root / "src" / "multivac_rsi").is_dir():
            raise ValueError("outer OSWorld runtime_source_root must contain src/multivac_rsi")
        source, inner_seed = Path(context.sources[self.source_name]).resolve(), Path(context.sources[self.inner_seed_source]).resolve()
        if not (source / "evaluation_examples" / "examples").is_dir():
            raise ValueError("OSWorld source lacks evaluation_examples/examples/")
        if (context.source_pins.get(self.source_name) or {}).get("git_commit") != self.task_profile["upstream_git_commit"]:
            raise ValueError("OSWorld task profile and configured source pin differ")
        validate_osworld_harness(inner_seed)
        self.tasks = tuple(parse_task(source, entry) for entry in self.task_profile["selection"])
        self.source_root, self.inner_seed = source, inner_seed
        self.input_manifest = task_input_manifest(self.tasks)
        self.desktop_env_sha256 = desktop_env_digest(source)
        evaluation = context.package.host.run_intent.evaluation
        if (evaluation.get("baseline") or {}).get("reference_id") != "generation_harness":
            raise ValueError("outer OSWorld evaluation requires the generation_harness baseline")
        inner_protocol = {"source": _safe_source_pin(context.source_pins.get(self.source_name)),
            "target_runtime": self.target_runtime, "split": self.split,
            "task_profile": {key: self.task_profile[key] for key in ("id", "sha256", "upstream_git_commit")},
            "input_manifest": self.input_manifest, "runner": self.target_settings.protocol(),
            "desktop_env_sha256": self.desktop_env_sha256,
            "driver": _driver_protocol(self.target_driver), "driver_transport": _transport_protocol(self.target_driver_transport)}
        self.inner_evaluator_fingerprint = inner_fingerprint(inner_protocol)
        prompt = Path(__file__).resolve().parents[1] / "agent_outer_protocol.md"
        outer_protocol = {"candidate_scope": "outer_rsi_agent", "outer_runtime": self.outer_runtime,
            "target_runtime": self.target_runtime, "inner_evaluator_fingerprint": self.inner_evaluator_fingerprint,
            "inner_seed": osworld_harness_manifest(inner_seed), "outer_builder": self.worker.protocol(),
            "outer_driver": _driver_protocol(self.outer_driver), "outer_driver_transport": _transport_protocol(self.outer_driver_transport),
            "prompt_sha256": _sha256(prompt)}
        self.fingerprint = evaluator_fingerprint(outer_protocol)
        metrics = [dict(metric) for metric in evaluation.get("metrics", ())]
        if not any(metric.get("id") == "overall_score_gain" for metric in metrics):
            metrics.append({"id": "overall_score_gain", "direction": "maximize", "public": True})
        return {"adapter": ADAPTER, "split": self.split, "candidate_kind": CANDIDATE_KIND,
                "backend_api_version": "multivac_rsi.evaluation_backend.v1", "execution_mode": "async",
                "required_capabilities": ["asynchronous"], "metrics": metrics,
                "evaluator_runtime": {"fingerprint": self.fingerprint, "target_runtime": self.target_runtime,
                    "outer_runtime": self.outer_runtime, "task_profile": self.task_profile["id"],
                    "provider_name": self.target_settings.provider_name, "outer_worker_image": self.worker.image},
                "baseline": {"required": True, "reference_id": "generation_harness",
                    "comparison": "generation_harness", "metric": "overall_score"}}

    def freeze(self, context):
        if self.source_root is None or self.inner_seed is None:
            raise RuntimeError("outer OSWorld evaluator has not prepared its source")
        (Path(context.private_dir) / "osworld_outer_protocol.json").write_text(json.dumps({
            "fingerprint": self.fingerprint, "inner_evaluator_fingerprint": self.inner_evaluator_fingerprint,
            "task_profile": self.task_profile, "input_manifest": self.input_manifest,
        }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return {"candidate_kind": CANDIDATE_KIND, "generation_reference": "generation_harness",
                "outer_runtime": self.outer_runtime, "target_runtime": self.target_runtime,
                "task_profile": self.task_profile["id"], "task_count": len(self.tasks)}

    def bind(self, context, registry, workspace):
        if self.source_root is None or self.inner_seed is None or not self.fingerprint:
            raise RuntimeError("outer OSWorld evaluator was not prepared")
        self.container_host = bind_container_host(context, self.container_backend, self.container_unit)
        self.scorer = OsWorldOuterHarnessScorer(context.host, source_root=self.source_root, tasks=self.tasks,
            split=self.split, task_profile=self.task_profile,
            target_settings=self.target_settings, input_manifest=self.input_manifest, target_driver=self.target_driver,
            target_driver_transport=self.target_driver_transport, outer_driver=self.outer_driver,
            outer_driver_transport=self.outer_driver_transport, inner_seed=self.inner_seed, worker=self.worker,
            forbidden_agent_root=workspace, container_host=self.container_host,
            container_unit=self.container_unit, concurrency=self.concurrency)
        register_osworld_outer_evaluation(registry, scorer=self.scorer, fingerprint=self.fingerprint, split=self.split,
            baseline_receipt_path=context.host.run_dir / "heval" / "baseline_receipt.json",
            container_unit_facts=self.container_unit_facts)

    def reference_bound(self, reference_id, path):
        if reference_id != "generation_harness" or self.scorer is None:
            raise ValueError("unexpected outer OSWorld reference binding")
        from multivac_rsi.self_iteration import validate_harness
        validate_harness(path, runtime=OUTER_RUNTIME, scope="outer_rsi_agent")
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
    "ADAPTER", "CANDIDATE_KIND", "OUTER_RUNTIME", "OsWorldOuterHarnessAdapter", "OsWorldOuterHarnessEvaluation",
    "OsWorldOuterHarnessScorer", "OuterHarnessScore", "OuterWorkerSettings", "evaluator_fingerprint",
    "register_osworld_outer_evaluation",
]
