"""Nested evaluation for an outer DSH harness that builds an OSWorld harness."""
from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
from typing import Mapping

from multivac_rsi_evals_harness_support.outer_harness_base import (
    OuterHarnessAdapterBase,
    OuterHarnessEvaluationBase,
    OuterHarnessScore,
    OuterHarnessScorerBase,
    OuterWorkerSettings,
    WORKER_PACKAGES,
    assert_no_credential,
    build_inner_harness,
    driver_protocol as _driver_protocol,
    outer_harness_fingerprint,
    outer_session_driver,
    register_outer_harness_evaluation,
    sha256_file as _sha256,
    transport_protocol as _transport_protocol,
    worker_proxy_bypass as _worker_proxy_bypass,
)

from .evaluation import (
    PAIRED_GAIN,
    OsWorldHarnessScorer,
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
    TaskSpec,
    aggregate_task_results,
    desktop_env_digest,
    load_task_profile,
    osworld_harness_manifest,
    parse_task,
    task_input_manifest,
    validate_osworld_harness,
    validate_task_profile_name,
)


ADAPTER = "osworld_outer_harness"
CANDIDATE_KIND = "agent_harness"
OUTER_RUNTIME = "dsh"
_WORKER_SCHEMA = "multivac_rsi.osworld.outer-builder.v1"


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
    return outer_harness_fingerprint("osworld-outer-harness", sources=sources, protocol=protocol)


class OsWorldOuterHarnessScorer(OuterHarnessScorerBase):
    """Outer profile -> fresh inner target harness -> OSWorld task score."""

    def __init__(self, host, *, source_root: str | Path, tasks: tuple[TaskSpec, ...], target_settings: RunnerSettings,
                 input_manifest: Mapping[str, object], target_driver: Mapping[str, object],
                 target_driver_transport: Mapping[str, object], outer_driver: Mapping[str, object],
                 outer_driver_transport: Mapping[str, object], inner_seed: str | Path, worker: OuterWorkerSettings,
                 outer_protocol_path: str | Path | None = None,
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
        self.outer_protocol_path = Path(outer_protocol_path).resolve() if outer_protocol_path is not None else None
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

    def _outer_session_driver(self):
        return outer_session_driver(
            self.host,
            outer_driver=self.outer_driver,
            outer_driver_transport=self.outer_driver_transport,
            purpose="osworld_outer_harness",
        )

    @staticmethod
    def _assert_no_credential(path: Path, files: list[str], credential: str) -> None:
        assert_no_credential(path, files, credential)

    def _build_inner_harness(self, candidate: Path, *, run_dir: Path) -> tuple[Path | None, Mapping[str, object]]:
        if self.outer_protocol_path is None:
            raise RuntimeError("outer OSWorld evaluator requires outer_protocol_path from package root")
        return build_inner_harness(
            self.host,
            candidate=candidate,
            inner_seed=self.inner_seed,
            worker=self.worker,
            outer_driver=self.outer_driver,
            outer_driver_transport=self.outer_driver_transport,
            worker_packages=WORKER_PACKAGES,
            worker_files=(
                (Path(__file__).with_name("outer_harness_worker.py"), "outer_harness_worker.py"),
                (self.outer_protocol_path, "agent_outer_protocol.md"),
            ),
            validate_generated=validate_osworld_harness,
            schema_version=_WORKER_SCHEMA,
            session_id="osworld-outer-harness-builder",
            purpose="osworld_outer_harness",
            label_prefix="osworld-outer-builder-",
            temp_prefix="rsi-osworld-outer-",
            run_dir=run_dir,
            session_driver_ctx=self._outer_session_driver,
            failure_message="outer OSWorld harness builder failed; Host evidence is retained",
            invalid_manifest_message="outer OSWorld builder returned no valid manifest",
            manifest_differs_message="outer OSWorld builder manifest differs",
            incomplete_manifest_message=None,
        )

    def __call__(self, candidate: str | Path, *, baseline: bool, run_dir: str | Path) -> OuterHarnessScore:
        # ``split`` is required here: ``OsWorldHarnessScorer.__call__`` takes it
        # keyword-only so an outer round never scores the wrong split.
        return self._run_outer_score(
            candidate,
            baseline=baseline,
            run_dir=run_dir,
            run_target=lambda generated, target_dir: self.target_scorer(
                generated, baseline=False, run_dir=target_dir, split=self.split
            ),
        )


class OsWorldOuterHarnessAdapter(OuterHarnessAdapterBase):
    SUBJECT = "outer OSWorld"
    name = ADAPTER

    def _aggregate_results(self, results):
        return aggregate_task_results(results)

    def _task_outcomes(self, results):
        return task_outcomes(results)

    def _extra_metadata(self, run_dir: Path) -> dict[str, object]:
        return {"task_records": task_record_count(run_dir / "target_evaluation")}


def register_osworld_outer_evaluation(registry, *, scorer: OsWorldOuterHarnessScorer, fingerprint: str, split: str,
                                      baseline_receipt_path: Path,
                                      container_unit_facts: Mapping[str, object] | None = None) -> str:
    allowed = {"overall_score", "overall_score_gain", PAIRED_GAIN, "scored_task_rate", "agent_error_rate"}
    return register_outer_harness_evaluation(
        registry,
        adapter_name=ADAPTER,
        candidate_kind=CANDIDATE_KIND,
        modalities=frozenset({"agent", "vision"}),
        adapter_factory=lambda: OsWorldOuterHarnessAdapter(
            scorer, fingerprint=fingerprint, split=split,
            baseline_receipt_path=baseline_receipt_path,
            container_unit_facts=container_unit_facts,
        ),
        fingerprint=fingerprint,
        split=split,
        allowed_metrics=allowed,
        adapter_mismatch_message="configured outer OSWorld adapter or candidate kind differs from the bound evaluator",
        candidate_kind_mismatch_message="configured outer OSWorld adapter or candidate kind differs from the bound evaluator",
        split_mismatch_message="configured outer OSWorld protocol differs from the bound evaluator",
        fingerprint_mismatch_message="configured outer OSWorld protocol differs from the bound evaluator",
        metric_mismatch_message="unsupported outer OSWorld metric",
    )


class OsWorldOuterHarnessEvaluation(OuterHarnessEvaluationBase):
    """Configured plugin for outer DSH-harness self-iteration."""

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
                 outer_cpu: float = 2.0, outer_mem_gb: int = 8, outer_environment: Mapping[str, str] | None = None,
                 package_root: str | Path | None = None):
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
        validate_task_profile_name(task_profile)
        self.source_name, self.inner_seed_source, self.split = source, inner_seed_source, split
        self.target_runtime, self.outer_runtime = target_runtime, outer_runtime
        self._task_profile_name = task_profile
        self._package_root = Path(package_root) if package_root is not None else None
        self.task_profile = (
            load_task_profile(task_profile, package_root=self._package_root)
            if self._package_root is not None
            else None
        )
        self.outer_protocol_path: Path | None = (
            self._package_root / "agent_outer_protocol.md" if self._package_root is not None else None
        )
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
        if outer_transport.get("delivery", "tcp") != "tcp":
            raise ValueError("the outer builder reaches its driver over tcp")
        self.container_compute, self.container_unit = container_device_config(container_compute, container_unit,
                                                                              settings=self.target_settings)
        self.container_unit_facts = container_unit_facts(container_compute, container_unit, self.container_unit)
        from multivac_rsi_evals_harness_support.unit_pool import concurrency_option
        self.concurrency = concurrency_option(concurrency, transport=self.target_driver_transport)
        self.resolver = self.container_backend = self.container_host = None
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
        if self.task_profile is None or self.outer_protocol_path is None:
            pkg_root = self._package_root or Path(context.package.root)
            if self.task_profile is None:
                self.task_profile = load_task_profile(self._task_profile_name, package_root=pkg_root)
            if self.outer_protocol_path is None:
                self.outer_protocol_path = pkg_root / "agent_outer_protocol.md"
        self.target_settings = pin_runner_images(self.target_settings)
        self.worker = replace(self.worker, image=assert_image_digest_pinned(self.worker.image))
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
        prompt = self.outer_protocol_path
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
            outer_protocol_path=self.outer_protocol_path,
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


__all__ = [
    "ADAPTER", "CANDIDATE_KIND", "OUTER_RUNTIME", "OsWorldOuterHarnessAdapter", "OsWorldOuterHarnessEvaluation",
    "OsWorldOuterHarnessScorer", "OuterHarnessScore", "OuterWorkerSettings", "evaluator_fingerprint",
    "register_osworld_outer_evaluation",
]
