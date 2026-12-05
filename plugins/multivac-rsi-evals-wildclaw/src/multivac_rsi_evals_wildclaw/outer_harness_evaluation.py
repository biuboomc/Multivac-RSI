"""Nested WildClawBench evaluator for an outer DSH harness profile.

The evaluated candidate is the outer RSI Agent's DSH profile, not an OpenClaw
workspace.  A Host-owned worker lease starts one fresh DSH session under that
profile; the session edits a fresh copy of a fixed OpenClaw seed harness.  The
existing WildClawBench OpenClaw runner then scores the generated target harness
on the same Host-bound task profile used by the inner-harness run.
"""
from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
from typing import Mapping, Sequence

from multivac_rsi_evals_harness_support.outer_harness_base import (
    OuterHarnessAdapterBase,
    OuterHarnessEvaluationBase,
    OuterHarnessScore,
    OuterHarnessScorerBase,
    OuterWorkerSettings,
    WORKER_PACKAGES,
    assert_no_credential,
    build_inner_harness,
    driver_protocol,
    outer_harness_fingerprint,
    outer_session_driver,
    register_outer_harness_evaluation,
    sha256_file as _sha256,
    transport_protocol,
)

from .evaluation import (
    DRIVER_PROTOCOL_KEYS,
    PAIRED_GAIN,
    WildClawBenchScorer,
    _judge_driver,
    _judge_transport,
    _load_task_profile,
    _safe_source_pin,
    _validate_profile_source_coverage,
    _validate_task_profile_name,
    assert_lease_wall_fits,
    assert_round_fits_its_units,
    bind_container_host,
    concurrency_option,
    container_device_config,
    container_unit_facts,
    create_container_backend,
    evaluator_fingerprint as inner_evaluator_fingerprint,
    judge_driver_protocol,
    task_outcomes,
)
from .runner import (
    RunnerSettings,
    TaskSpec,
    aggregate_task_results,
    held_out_fingerprints,
    parse_task,
    task_input_manifest,
)


ADAPTER = "wildclawbench_outer_harness"
CANDIDATE_KIND = "agent_harness"
OUTER_RUNTIME = "dsh"
TARGET_RUNTIME = "openclaw"
_WORKER_SCHEMA = "multivac_rsi.wildclawbench.outer-builder.v1"
_TRANSPORT_PROTOCOL_KEYS = (
    "kind",
    "bounds_plugin",
    "options",
    "advertise_host",
    "request_identity_header",
    "request_identity_namespace",
)


def _driver_protocol(driver: Mapping[str, object]) -> dict[str, object]:
    return driver_protocol(driver, keys=DRIVER_PROTOCOL_KEYS)


def _transport_protocol(transport: Mapping[str, object]) -> dict[str, object]:
    return transport_protocol(transport, keys=_TRANSPORT_PROTOCOL_KEYS)


def evaluator_fingerprint(
    protocol: Mapping[str, object],
    *,
    outer_protocol_path: str | Path | None = None,
) -> str:
    """Fingerprint all nested semantics without a credential or local path."""
    from multivac_rsi import self_iteration
    from multivac_rsi.runner import engines
    from multivac_rsi_evals_harness_support import outer_harness_base

    sources = {
        "outer_harness_evaluation.py": _sha256(Path(__file__)),
        "outer_harness_worker.py": _sha256(Path(__file__).with_name("outer_harness_worker.py")),
        "multivac_rsi_evals_harness_support/outer_harness_base.py": _sha256(Path(outer_harness_base.__file__)),
        **({"agent_outer_protocol.md": _sha256(Path(outer_protocol_path))} if outer_protocol_path is not None else {}),
        "inner_evaluation.py": _sha256(Path(__file__).with_name("evaluation.py")),
        "inner_runner.py": _sha256(Path(__file__).with_name("runner.py")),
        "self_iteration.py": _sha256(Path(self_iteration.__file__)),
        "openclaw_harness.py": _sha256(Path(__file__).with_name("openclaw_harness.py")),
        "dsh_engine.py": _sha256(Path(engines.__file__)),
    }
    return outer_harness_fingerprint("wildclawbench-outer-harness", sources=sources, protocol=protocol)


class WildClawBenchOuterHarnessScorer(OuterHarnessScorerBase):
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
        outer_protocol_path: str | Path | None = None,
        forbidden_agent_root: str | Path | None = None,
        container_host=None,
        container_unit: Mapping[str, object] | None = None,
        judge_driver_transport: Mapping[str, object] | None = None,
        judge_driver: Mapping[str, object] | None = None,
        concurrency: int = 1,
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
        self.outer_protocol_path = Path(outer_protocol_path).resolve() if outer_protocol_path is not None else None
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
            concurrency=concurrency,
        )

    def _outer_session_driver(self):
        return outer_session_driver(
            self.host,
            outer_driver=self.outer_driver,
            outer_driver_transport=self.outer_driver_transport,
            purpose="wildclawbench_outer_harness",
        )

    @staticmethod
    def _assert_no_credential(path: Path, files: Sequence[str], credential: str) -> None:
        assert_no_credential(path, files, credential)

    def _build_inner_harness(self, candidate: Path, *, run_dir: Path) -> tuple[Path | None, Mapping[str, object]]:
        from .openclaw_harness import validate_openclaw_harness

        if self.outer_protocol_path is None:
            raise RuntimeError("outer WildClaw evaluator requires outer_protocol_path from package root")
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
                (Path(__file__).with_name("openclaw_harness.py"), "openclaw_harness.py"),
                (self.outer_protocol_path, "agent_outer_protocol.md"),
            ),
            validate_generated=validate_openclaw_harness,
            schema_version=_WORKER_SCHEMA,
            session_id="outer-harness-builder",
            purpose="wildclawbench_outer_harness",
            label_prefix="wildclaw-outer-builder-",
            temp_prefix="rsi-wildclaw-outer-",
            run_dir=run_dir,
            session_driver_ctx=self._outer_session_driver,
        )

    def __call__(self, candidate: str | Path, *, baseline: bool, run_dir: str | Path) -> OuterHarnessScore:
        # This is an inner *candidate* evaluation in both outer baseline and
        # outer candidate cases.  Its baseline is the outer profile's score,
        # not the fixed OpenClaw seed itself.
        return self._run_outer_score(
            candidate,
            baseline=baseline,
            run_dir=run_dir,
            run_target=lambda generated, target_dir: self.target_scorer(
                generated, baseline=False, run_dir=target_dir
            ),
        )


class WildClawBenchOuterHarnessAdapter(OuterHarnessAdapterBase):
    """EvaluationAdapter bridge for a candidate outer DSH profile."""

    SUBJECT = "outer WildClaw"
    name = ADAPTER

    def _aggregate_results(self, results):
        return aggregate_task_results(results)

    def _task_outcomes(self, results):
        return task_outcomes(results)


def register_wildclawbench_outer_harness_evaluation(
    registry,
    *,
    scorer: WildClawBenchOuterHarnessScorer,
    fingerprint: str,
    split: str,
    baseline_receipt_path: Path,
    container_unit_facts: Mapping[str, object] | None = None,
) -> str:
    allowed_metrics = {
        "overall_score",
        "overall_score_gain",
        PAIRED_GAIN,
        "scored_task_rate",
        "agent_error_rate",
    }
    return register_outer_harness_evaluation(
        registry,
        adapter_name=ADAPTER,
        candidate_kind=CANDIDATE_KIND,
        modalities=frozenset({"agent"}),
        adapter_factory=lambda: WildClawBenchOuterHarnessAdapter(
            scorer,
            fingerprint=fingerprint,
            split=split,
            baseline_receipt_path=baseline_receipt_path,
            container_unit_facts=container_unit_facts,
        ),
        fingerprint=fingerprint,
        split=split,
        allowed_metrics=allowed_metrics,
        adapter_mismatch_message="configured outer WildClaw adapter differs from the bound evaluator",
        candidate_kind_mismatch_message="configured outer WildClaw candidate kind differs from the bound evaluator",
        split_mismatch_message="configured outer WildClaw split differs from the bound task set",
        fingerprint_mismatch_message="outer WildClaw evaluator fingerprint differs from the bound protocol",
        metric_mismatch_message="unsupported outer WildClaw metric",
    )


class WildClawBenchOuterHarnessEvaluation(OuterHarnessEvaluationBase):
    """Configured plugin for outer DSH harness self-iteration."""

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
        package_root: str | Path | None = None,
    ):
        if not isinstance(source, str) or not source.strip() or "/" in source:
            raise ValueError("WildClaw source must name one configured source")
        if not isinstance(inner_seed_source, str) or not inner_seed_source.strip() or "/" in inner_seed_source:
            raise ValueError("outer WildClaw inner_seed_source must name one configured source")
        self._package_root = Path(package_root) if package_root is not None else None
        self._task_profile_name = task_profile
        if task_profile is not None:
            _validate_task_profile_name(task_profile)
        if task_paths:
            if (
                not isinstance(task_paths, (list, tuple))
                or any(not isinstance(path, str) or not path for path in task_paths)
                or len(set(task_paths)) != len(task_paths)
            ):
                raise ValueError("WildClaw task_paths must be a nonempty list of distinct paths")
        elif task_profile is None:
            raise ValueError("WildClaw task_paths must be a nonempty list of distinct paths")
        profile = (
            _load_task_profile(task_profile, package_root=self._package_root)
            if task_profile is not None and self._package_root is not None
            else None
        )
        if profile is not None:
            profile_paths = profile["task_paths"]
            if task_paths and tuple(task_paths) != profile_paths:
                raise ValueError("WildClaw task_paths differ from the selected task_profile")
            task_paths = profile_paths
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
        if (
            not target_transport
            or not target_transport.get("advertise_host")
            or target_transport.get("service_binding")
            or not outer_transport
            or not outer_transport.get("advertise_host")
            or outer_transport.get("service_binding")
        ):
            raise ValueError("outer WildClaw evaluation needs metered external target and outer driver transports")
        if target_transport["advertise_host"] != proxy_advertise_host:
            raise ValueError("WildClaw proxy_advertise_host must match target driver_transport.advertise_host")

        self.source_name, self.inner_seed_source = source, inner_seed_source
        self.task_paths, self.split, self.task_profile = tuple(task_paths), split, profile
        self.outer_protocol_path: Path | None = (
            self._package_root / "agent_outer_protocol.md" if self._package_root is not None else None
        )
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
            model_image_input=bool(target_spec.image_input),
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
        self.container_compute, self.container_unit = container_device_config(
            container_compute, container_unit, cpu=cpu, mem_gb=mem_gb
        )
        self.container_unit_facts = container_unit_facts(container_compute, container_unit, self.container_unit)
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
        return [
            {"gpu": 0, "role": "heval", "label": "container task unit %d" % index}
            for index in range(1, self.concurrency + 1)
        ]

    def prepare(self, context):
        from multivac_rsi.agent_cpu import assert_image_digest_pinned
        from multivac_rsi.artifacts import path_identity

        from .openclaw_harness import openclaw_harness_manifest, validate_openclaw_harness

        self.container_backend = create_container_backend(self.resolver, self.container_compute)
        if (self.task_profile is None and self._task_profile_name is not None) or self.outer_protocol_path is None:
            pkg_root = self._package_root or Path(context.package.root)
            if self.task_profile is None and self._task_profile_name is not None:
                profile = _load_task_profile(self._task_profile_name, package_root=pkg_root)
                if self.task_paths and self.task_paths != profile["task_paths"]:
                    raise ValueError("WildClaw task_paths differ from the selected task_profile")
                self.task_profile = profile
                self.task_paths = profile["task_paths"]
            if self.outer_protocol_path is None:
                self.outer_protocol_path = pkg_root / "agent_outer_protocol.md"
        if self.task_profile is not None and not self.task_paths:
            self.task_paths = self.task_profile["task_paths"]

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
        validate_openclaw_harness(inner_seed)
        self.source_root, self.inner_seed, self.tasks = source, inner_seed, tuple(tasks)
        assert_lease_wall_fits(
            self.tasks, settings=self.target_settings, unit=self.container_unit, concurrency=self.concurrency
        )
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
        prompt = self.outer_protocol_path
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
        self.fingerprint = evaluator_fingerprint(outer_protocol, outer_protocol_path=prompt)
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
        self.container_host = bind_container_host(
            context, self.container_backend, self.container_unit, concurrency=self.concurrency
        )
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
            outer_protocol_path=self.outer_protocol_path,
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
