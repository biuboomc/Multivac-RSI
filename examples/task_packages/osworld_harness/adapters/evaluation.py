"""Host-owned OSWorld evaluation for a target-Agent harness artifact."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
from typing import Mapping, Sequence

from .runner import (
    DriverEndpoint,
    OsWorldVisualRunner,
    RunnerSettings,
    TARGET_RUNTIME,
    TaskResult,
    TaskSpec,
    aggregate_task_results,
    load_task_profile,
    parse_task,
    task_input_manifest,
    validate_osworld_harness,
)


ADAPTER = "osworld_harness"
CANDIDATE_KIND = "agent_harness"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _safe_source_pin(value: Mapping[str, object] | None) -> dict[str, object]:
    return {key: value[key] for key in ("git_commit", "files") if value is not None and key in value}


def evaluator_fingerprint(protocol: Mapping[str, object]) -> str:
    sources = {
        "evaluation.py": _sha256(Path(__file__)),
        "runner.py": _sha256(Path(__file__).with_name("runner.py")),
    }
    payload = json.dumps({"sources": sources, "protocol": dict(protocol)}, ensure_ascii=False,
                         sort_keys=True, separators=(",", ":")).encode("utf-8")
    return "osworld-harness@sha256:" + hashlib.sha256(payload).hexdigest()


class OsWorldHarnessScorer:
    """One scoped model proxy for one candidate's complete 30-task score."""

    def __init__(self, host, *, source_root: str | Path, tasks: Sequence[TaskSpec], settings: RunnerSettings,
                 input_manifest: Mapping[str, object], driver: Mapping[str, object],
                 driver_transport: Mapping[str, object], forbidden_agent_root: str | Path | None = None,
                 runner_factory=OsWorldVisualRunner):
        self.host = host
        self.source_root = Path(source_root).resolve()
        self.tasks = tuple(tasks)
        self.settings = settings
        self.input_manifest = dict(input_manifest)
        self.driver = dict(driver)
        self.driver_transport = dict(driver_transport)
        self.forbidden_agent_root = Path(forbidden_agent_root).resolve() if forbidden_agent_root is not None else None
        self.runner_factory = runner_factory
        self.baseline_reference: Path | None = None

    def candidate_digest(self, path: str | Path) -> str:
        from rsiplat.monitor import payload_digest

        validate_osworld_harness(path)
        return payload_digest(kind=CANDIDATE_KIND, answers={}, path=Path(path))

    def _assert_inputs_unchanged(self) -> None:
        actual = task_input_manifest(self.tasks)
        if actual != self.input_manifest:
            raise ValueError("OSWorld task input manifest differs from evaluator preparation")
        for task in self.tasks:
            # parse_task also compares the selected file digest and eligibility
            # metadata without returning the task instruction to the receipt.
            if parse_task(self.source_root, {"category": task.category, "task_id": task.task_id,
                                              "task_path": task.task_path, "sha256": task.sha256}) != task:
                raise ValueError("OSWorld task source changed after evaluator preparation")

    @contextmanager
    def _session_driver(self):
        from rsiplat.agent_driver import AgentDriverSpec
        from rsiplat.driver_proxy import DriverStreamProxy
        from rsiplat.driver_transport import configured_model_client

        spec = AgentDriverSpec(**self.driver)
        transport = self.driver_transport
        try:
            journal = self.host.trajectory_journal()
        except (AttributeError, TypeError):
            journal = None

        def on_failure(**fields):
            if journal is not None:
                journal.append("driver_upstream_failure", purpose="osworld_harness", **fields)

        with configured_model_client(self.host, spec, transport) as client:
            proxy = DriverStreamProxy(client, host=transport.get("listen_host", "0.0.0.0"),
                                      port=transport.get("port", 0), on_failure=on_failure)
            proxy.start()
            try:
                advertised = str(transport.get("advertise_host") or "127.0.0.1")
                host_part = "[" + advertised + "]" if ":" in advertised else advertised
                yield DriverEndpoint("http://" + host_part + ":" + str(proxy.server.server_port) + "/v1",
                                     proxy.api_key, spec.model, spec.timeout_s)
            finally:
                proxy.close()

    def __call__(self, candidate: str | Path, *, baseline: bool, run_dir: str | Path) -> list[TaskResult]:
        candidate = Path(candidate).resolve()
        self.candidate_digest(candidate)
        if baseline:
            if self.baseline_reference is None or candidate != self.baseline_reference.resolve():
                raise ValueError("baseline must be the Host-bound OSWorld target harness reference")
        elif self.forbidden_agent_root is not None and candidate.is_relative_to(self.forbidden_agent_root):
            raise ValueError("score the Host-frozen candidate, never the live Agent tree")
        self._assert_inputs_unchanged()
        with self._session_driver() as endpoint:
            runner = self.runner_factory(self.settings, source_root=self.source_root)
            return runner.evaluate(candidate, self.tasks, endpoint)


class OsWorldHarnessAdapter:
    name = ADAPTER

    def __init__(self, scorer: OsWorldHarnessScorer, *, fingerprint: str, split: str,
                 baseline_receipt_path: Path | None = None):
        self.scorer = scorer
        self.fingerprint = fingerprint
        self.split = split
        self.baseline_receipt_path = baseline_receipt_path
        self._receipt = None

    def prepare(self, target: Mapping[str, object], *, run_dir: Path) -> Path:
        run_dir.mkdir(parents=True, exist_ok=True)
        return run_dir

    def _baseline_score(self) -> float:
        if self.baseline_receipt_path is None or not self.baseline_receipt_path.is_file():
            raise ValueError("OSWorld candidate evaluation requires a completed baseline receipt")
        baseline = json.loads(self.baseline_receipt_path.read_text(encoding="utf-8"))
        if baseline.get("evaluator_fingerprint") != self.fingerprint:
            raise ValueError("OSWorld baseline was measured under a different protocol")
        if self.scorer.baseline_reference is not None:
            expected = self.scorer.candidate_digest(self.scorer.baseline_reference)
            if baseline.get("model_fingerprint") != expected:
                raise ValueError("OSWorld baseline receipt differs from the bound reference harness")
        try:
            return float(baseline["metrics"]["overall_score"])
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError("OSWorld baseline receipt has no overall_score") from error

    def score(self, candidate: object, target: Mapping[str, object], *, run_dir: Path):
        from rsiplat.adapters import EvaluationReceipt

        if target.get("split") != self.split:
            raise ValueError("configured OSWorld split differs from the bound task set")
        context = target.get("execution_context", {})
        if not isinstance(context, Mapping):
            raise ValueError("OSWorld evaluation execution context must be an object")
        reference = context.get("purpose") == "reference"
        candidate_path = Path(candidate)
        results = self.scorer(candidate_path, baseline=reference, run_dir=run_dir)
        metrics = aggregate_task_results(results)
        metrics["overall_score_gain"] = 0.0 if reference else metrics["overall_score"] - self._baseline_score()
        receipt = EvaluationReceipt(
            self.name, self.fingerprint,
            str(context.get("candidate_sha256") or self.scorer.candidate_digest(candidate_path)), metrics,
            str(Path(run_dir) / "receipt.json"),
            {"tasks": len(results), "scored_tasks": sum(item.scored for item in results),
             "agent_errors": sum(item.error is not None for item in results),
             "purpose": "reference" if reference else "candidate", "split": self.split},
        )
        Path(run_dir).mkdir(parents=True, exist_ok=True)
        Path(run_dir, "receipt.json").write_text(json.dumps(asdict(receipt), ensure_ascii=False, indent=2) + "\n",
                                                   encoding="utf-8")
        if reference and self.baseline_receipt_path is not None:
            self.baseline_receipt_path.parent.mkdir(parents=True, exist_ok=True)
            self.baseline_receipt_path.write_text(json.dumps(asdict(receipt), ensure_ascii=False, indent=2) + "\n",
                                                   encoding="utf-8")
        self._receipt = receipt
        return receipt

    def receipt(self):
        return self._receipt

    def project_feedback(self, receipt, *, policy: Mapping[str, object]) -> Mapping[str, object]:
        names = {str(value) for value in policy.get("metrics", ())}
        return {"metrics": {name: value for name, value in receipt.metrics.items() if name in names}}


def register_osworld_evaluation(registry, *, scorer: OsWorldHarnessScorer, fingerprint: str, split: str,
                                baseline_receipt_path: Path) -> str:
    from rsiplat.evaluation_backend import EvaluationCapabilities, ThreadedEvaluationBackend

    allowed = {"overall_score", "overall_score_gain", "scored_task_rate", "agent_error_rate"}

    def adapter(target):
        if target.get("adapter") != ADAPTER or target.get("candidate_kind") != CANDIDATE_KIND:
            raise ValueError("configured OSWorld adapter or candidate kind differs from the bound evaluator")
        if target.get("split") != split:
            raise ValueError("configured OSWorld split differs from the bound evaluator")
        if target.get("evaluator_runtime", {}).get("fingerprint") != fingerprint:
            raise ValueError("OSWorld evaluator fingerprint differs from the bound protocol")
        if any(metric.get("id") not in allowed for metric in target.get("metrics", ())):
            raise ValueError("unsupported OSWorld metric")
        return OsWorldHarnessAdapter(scorer, fingerprint=fingerprint, split=split,
                                     baseline_receipt_path=baseline_receipt_path)

    def backend(target):
        adapter(target)
        return ThreadedEvaluationBackend(adapter, EvaluationCapabilities(
            name=ADAPTER, modalities=frozenset({"agent", "vision"}), candidate_kinds=frozenset({CANDIDATE_KIND}),
        ))

    registry.register("evaluation", ADAPTER, adapter)
    registry.register("evaluation_backend", ADAPTER, backend)
    return fingerprint


class OsWorldHarnessEvaluation:
    """Configured plugin for inner target-Agent harness self-iteration."""

    def __init__(self, *, source: str, split: str, driver: Mapping[str, object],
                 driver_transport: Mapping[str, object], task_profile: str = "domains_n3_v1",
                 target_runtime: str = TARGET_RUNTIME, provider_name: str = "docker", path_to_vm: str | None = None,
                 region: str | None = None, headless: bool = True, screen_width: int = 1920,
                 screen_height: int = 1080, max_steps: int = 15, task_timeout_s: int = 900,
                 model_timeout_s: int = 120, model_max_tokens: int = 4096, action_pause_s: float = 1.0,
                 allow_software_emulation: bool = False, enable_proxy: bool = False):
        if not isinstance(source, str) or not source or "/" in source:
            raise ValueError("OSWorld source must name one configured source")
        if not isinstance(split, str) or not split:
            raise ValueError("OSWorld split is required")
        if target_runtime != TARGET_RUNTIME:
            raise ValueError("OSWorld evaluator supports only target_runtime=osworld")
        from rsiplat.agent_driver import AgentDriverSpec
        from rsiplat.driver_transport import validate_transport

        spec = AgentDriverSpec(**dict(driver))
        if spec.kind != "openai_compatible" or spec.api_protocol != "chat_completions":
            raise ValueError("OSWorld visual evaluation requires an OpenAI-compatible chat-completions driver")
        transport = validate_transport(driver_transport)
        if not transport or transport.get("service_binding"):
            raise ValueError("OSWorld evaluation requires an external metered driver transport")
        self.source_name, self.split, self.target_runtime = source, split, target_runtime
        self.task_profile = load_task_profile(task_profile)
        self.settings = RunnerSettings(provider_name=provider_name, path_to_vm=path_to_vm, region=region,
                                       headless=headless, screen_width=screen_width, screen_height=screen_height,
                                       max_steps=max_steps, task_timeout_s=task_timeout_s, model_timeout_s=model_timeout_s,
                                       model_max_tokens=model_max_tokens, action_pause_s=action_pause_s,
                                       allow_software_emulation=allow_software_emulation, enable_proxy=enable_proxy)
        self.driver, self.driver_transport = spec.to_dict(), dict(transport)
        self.source_root: Path | None = None
        self.tasks: tuple[TaskSpec, ...] = ()
        self.input_manifest: Mapping[str, object] = {}
        self.fingerprint = ""
        self.scorer: OsWorldHarnessScorer | None = None

    @property
    def required_host_devices(self) -> tuple[str, ...]:
        """The upstream Docker provider runs its VM on the control host itself.

        ``allow_software_emulation`` is the explicit opt-out; any other
        provider brings its own machine.
        """
        if self.settings.provider_name == "docker" and not self.settings.allow_software_emulation:
            return ("kvm",)
        return ()

    def check_host_devices(self) -> None:
        from rsiplat.compute.devices import detect_host_devices, require_devices
        require_devices(self.required_host_devices, detect_host_devices(),
                        where="the control host (OSWorld provider_name=docker runs its VM here; "
                              "set allow_software_emulation to opt out)")

    def validate_backend(self, backend):
        """Launch preflight: refuse before any lease, proxy or VM exists."""
        self.check_host_devices()

    def prepare(self, context):
        source = Path(context.sources[self.source_name]).resolve()
        if not (source / "evaluation_examples" / "examples").is_dir():
            raise ValueError("OSWorld source lacks evaluation_examples/examples/")
        pinned = (context.source_pins.get(self.source_name) or {}).get("git_commit")
        if pinned != self.task_profile["upstream_git_commit"]:
            raise ValueError("OSWorld task profile and configured source pin differ")
        self.tasks = tuple(parse_task(source, entry) for entry in self.task_profile["selection"])
        self.source_root = source
        self.input_manifest = task_input_manifest(self.tasks)
        evaluation = context.package.host.run_intent.evaluation
        if (evaluation.get("baseline") or {}).get("reference_id") != "generation_harness":
            raise ValueError("OSWorld evaluation requires the generation_harness baseline")
        protocol = {
            "source": _safe_source_pin(context.source_pins.get(self.source_name)),
            "target_runtime": self.target_runtime, "split": self.split,
            "task_profile": {key: self.task_profile[key] for key in ("id", "sha256", "upstream_git_commit")},
            "input_manifest": self.input_manifest, "runner": self.settings.protocol(),
            "driver": {key: self.driver[key] for key in ("kind", "model", "timeout_s", "api_protocol", "output_limit_parameter")},
            "driver_transport": {key: self.driver_transport[key] for key in ("kind", "bounds_plugin", "options", "advertise_host") if key in self.driver_transport},
        }
        self.fingerprint = evaluator_fingerprint(protocol)
        metrics = [dict(metric) for metric in evaluation.get("metrics", ())]
        if not any(metric.get("id") == "overall_score_gain" for metric in metrics):
            metrics.append({"id": "overall_score_gain", "direction": "maximize", "public": True})
        return {
            "adapter": ADAPTER, "split": self.split, "candidate_kind": CANDIDATE_KIND,
            "backend_api_version": "rsiplat.evaluation_backend.v1", "execution_mode": "async",
            "required_capabilities": ["asynchronous"], "metrics": metrics,
            "evaluator_runtime": {"fingerprint": self.fingerprint, "target_runtime": self.target_runtime,
                                  "task_profile": self.task_profile["id"], "provider_name": self.settings.provider_name},
            "baseline": {"required": True, "reference_id": "generation_harness",
                         "comparison": "generation_harness", "metric": "overall_score"},
        }

    def freeze(self, context):
        if self.source_root is None:
            raise RuntimeError("OSWorld evaluator has not prepared its source")
        private = Path(context.private_dir)
        (private / "osworld_protocol.json").write_text(json.dumps({
            "fingerprint": self.fingerprint, "task_profile": self.task_profile,
            "input_manifest": self.input_manifest,
        }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return {"candidate_kind": CANDIDATE_KIND, "generation_reference": "generation_harness",
                "target_runtime": self.target_runtime, "task_profile": self.task_profile["id"],
                "task_count": len(self.tasks)}

    def bind(self, context, registry, workspace):
        if self.source_root is None or not self.fingerprint:
            raise RuntimeError("OSWorld evaluator was not prepared")
        self.scorer = OsWorldHarnessScorer(context.host, source_root=self.source_root, tasks=self.tasks,
                                           settings=self.settings, input_manifest=self.input_manifest,
                                           driver=self.driver, driver_transport=self.driver_transport,
                                           forbidden_agent_root=workspace)
        register_osworld_evaluation(registry, scorer=self.scorer, fingerprint=self.fingerprint, split=self.split,
                                    baseline_receipt_path=context.host.run_dir / "heval" / "baseline_receipt.json")

    def reference_bound(self, reference_id, path):
        if reference_id != "generation_harness" or self.scorer is None:
            raise ValueError("unexpected OSWorld reference binding")
        validate_osworld_harness(path)
        self.scorer.baseline_reference = Path(path)

    def candidate_digest(self, path):
        if self.scorer is not None:
            return self.scorer.candidate_digest(path)
        from rsiplat.monitor import payload_digest
        validate_osworld_harness(path)
        return payload_digest(kind=CANDIDATE_KIND, answers={}, path=Path(path))


__all__ = [
    "ADAPTER", "CANDIDATE_KIND", "OsWorldHarnessAdapter", "OsWorldHarnessEvaluation", "OsWorldHarnessScorer",
    "evaluator_fingerprint", "register_osworld_evaluation",
]
