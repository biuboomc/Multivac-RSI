"""Host-owned OSWorld evaluation for a target-Agent harness artifact."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict
import hashlib
import json
from pathlib import Path, PurePosixPath
from typing import Mapping, Sequence
import uuid

import multivac_rsi  # noqa: F401  -- activates plugins/*/src on sys.path

from multivac_rsi_evals_harness_support import paired_scoring as _paired_scoring
from multivac_rsi_evals_harness_support import unit_pool as _unit_pool
from multivac_rsi_evals_harness_support.paired_scoring import PAIRED_GAIN
from multivac_rsi_evals_harness_support.unit_pool import MergedRunner

from .runner import (
    OsWorldUnitRunner,
    RunnerSettings,
    TARGET_RUNTIME,
    TASK_RECORD_FILE,
    TaskResult,
    OsWorldRunnerError,
    aggregate_task_results,
    assert_egress_for_tasks,
    desktop_env_digest,
    task_record_dirname,
    validate_osworld_harness,
)
from .target_serving import ServeSettings, TaskSets, served_target, session_endpoint


ADAPTER = "osworld_harness"
CANDIDATE_KIND = "agent_harness"
REQUIRED_DEVICES = ("container", "kvm")
_SUBJECT = "OSWorld"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def round_task_scores(round_dir: str | Path) -> dict[str, tuple[float, bool]]:
    """Each task's score and whether it was scored, from one round's own records."""
    return _paired_scoring.round_task_scores(
        round_dir, record_file=TASK_RECORD_FILE, score_field="score", subject=_SUBJECT, error_label="name"
    )


def bound_reference_digest(scorer) -> str | None:
    """The digest of the reference this scorer is bound to, when it is bound to one."""
    reference = getattr(scorer, "baseline_reference", None)
    return None if reference is None else scorer.candidate_digest(reference)


def checked_reference_receipt(receipt: Mapping[str, object], *, fingerprint: str, what: str,
                              expected_model: str | None = None) -> Mapping[str, object]:
    """A reference round's receipt, checked to be this protocol's and this reference's."""
    return _paired_scoring.checked_reference_receipt(
        receipt, fingerprint=fingerprint, what=what, expected_model=expected_model,
        subject=_SUBJECT, reference_label="reference harness",
    )


def paired_reference_round(context: Mapping[str, object], *, fingerprint: str,
                           expected_model: str | None = None):
    """The reference measurement this one is paired with, as (round dir, receipt)."""
    return _paired_scoring.paired_reference_round(
        context, fingerprint=fingerprint, expected_model=expected_model,
        subject=_SUBJECT, reference_label="reference harness",
    )


def baseline_round_dir(baseline: Mapping[str, object]) -> Path:
    """Where the reference round left its per-task records, from its receipt."""
    return _paired_scoring.baseline_round_dir(baseline, subject=_SUBJECT)


def paired_scored_gain(results: Sequence[TaskResult], reference_dir: str | Path) -> tuple[float, int]:
    """The mean gain over the tasks both arms scored, and how many those are."""
    return _paired_scoring.paired_scored_gain(
        results, reference_dir, score_attr="score", record_file=TASK_RECORD_FILE,
        score_field="score", subject=_SUBJECT, error_label="name",
    )


def checked_paired_scored_gain(results, reference_dir, *, where: str):
    """The paired gain, or a refusal when the two arms share no scored task."""
    return _paired_scoring.checked_paired_scored_gain(
        results, reference_dir, where=where, score_attr="score", record_file=TASK_RECORD_FILE,
        score_field="score", subject=_SUBJECT, error_label="name",
    )


def task_record_count(run_dir: str | Path) -> int:
    """How many per-task records this round left, counted where they are written."""
    try:
        return sum(1 for path in Path(run_dir).glob("task-*/" + TASK_RECORD_FILE) if path.is_file())
    except OSError:
        return 0


MODEL_ANSWER_ERRORS = frozenset({"model_response_invalid"})
MODEL_ANSWER_ERROR_PREFIX = "model_action_invalid_"


def task_outcome(result: TaskResult) -> str:
    """One task's outcome class (``multivac_rsi.outcome_classes``), by what ended the task."""
    return _paired_scoring.task_outcome(
        result, require_allowed_error_when_scored=True,
        scored_error_values=MODEL_ANSWER_ERRORS,
        scored_error_prefixes=(MODEL_ANSWER_ERROR_PREFIX,),
        timeout_attr="timed_out",
    )


def task_outcomes(results: Sequence[TaskResult]) -> dict[str, object]:
    """The receipt's outcome record: a class per task and ``overall_score`` over the scored ones."""
    return _paired_scoring.task_outcomes(
        results, outcome_fn=task_outcome,
        key_fn=lambda index, _r: f"task-{index + 1:03d}",
        unique_key_fn=lambda r: (r.category, r.task_id),
        score_attr="score", metric="overall_score",
        duplicate_error="OSWorld tasks must be unique within one evaluation",
    )


def _safe_source_pin(value: Mapping[str, object] | None) -> dict[str, object]:
    return {key: value[key] for key in ("git_commit", "files") if value is not None and key in value}


def evaluator_fingerprint(protocol: Mapping[str, object]) -> str:
    from multivac_rsi import driver_file_bridge
    from multivac_rsi.compute import containers, egress
    from multivac_rsi_evals_harness_support import served_weights

    sources = {
        "evaluation.py": _sha256(Path(__file__)),
        "runner.py": _sha256(Path(__file__).with_name("runner.py")),
        "unit_loop.py": _sha256(Path(__file__).with_name("unit_loop.py")),
        "target_serving.py": _sha256(Path(__file__).with_name("target_serving.py")),
        "multivac_rsi_evals_harness_support/served_weights.py": _sha256(Path(served_weights.__file__)),
        "multivac_rsi_evals_harness_support/unit_pool.py": _sha256(Path(_unit_pool.__file__)),
        "multivac_rsi_evals_harness_support/paired_scoring.py": _sha256(Path(_paired_scoring.__file__)),
        "multivac_rsi/driver_file_bridge.py": _sha256(Path(driver_file_bridge.__file__)),
        "multivac_rsi/compute/containers.py": _sha256(Path(containers.__file__)),
        "multivac_rsi/compute/egress.py": _sha256(Path(egress.__file__)),
    }
    payload = json.dumps({"sources": sources, "protocol": dict(protocol)}, ensure_ascii=False,
                         sort_keys=True, separators=(",", ":")).encode("utf-8")
    return "osworld-harness@sha256:" + hashlib.sha256(payload).hexdigest()


def runner_settings_and_driver(driver: Mapping[str, object], driver_transport: Mapping[str, object],
                               **settings) -> tuple[RunnerSettings, dict[str, object], dict[str, object]]:
    """The validated runner settings and target-model driver both OSWorld evaluators share."""
    from multivac_rsi.agent_driver import AgentDriverSpec
    from multivac_rsi.driver_transport import validate_transport

    for name in ("chat_template_kwargs", "extra_body", "default_chat_template_kwargs"):
        if name in driver:
            raise ValueError("an OSWorld driver sends a fixed chat-completions body and carries no "
                             + name + ": a served target's chat template defaults belong in "
                             "serve.server_args, and an external target's in its own deployment")
    spec = AgentDriverSpec(**dict(driver))
    if spec.kind != "openai_compatible" or spec.api_protocol != "chat_completions":
        raise ValueError("OSWorld visual evaluation requires an OpenAI-compatible chat-completions driver")
    transport = validate_transport(driver_transport)
    if not transport or transport.get("service_binding"):
        raise ValueError("OSWorld evaluation requires an external metered driver transport")
    runner_settings = RunnerSettings(**settings)
    check_step_allowance(spec, transport, int(runner_settings.model_max_tokens))
    return runner_settings, spec.to_dict(), dict(transport)


def check_step_allowance(spec, transport: Mapping[str, object], model_max_tokens: int) -> None:
    """Refuse a configuration whose own driver bound refuses every model request a task sends."""
    options = transport.get("options") or {}
    if transport.get("bounds_plugin") != "declared-api-limits" or "max_output_tokens" not in options:
        return
    from multivac_rsi.driver_transport import selected_bound_entry

    bound = selected_bound_entry(transport["bounds_plugin"]).load()(driver=spec, **dict(options))
    try:
        body = json.dumps({"model": spec.model, "messages": [{"role": "user", "content": "one step"}],
                           spec.output_limit_parameter: model_max_tokens})
        try:
            bound.bound_request("/chat/completions", body)
        except ValueError as error:
            raise ValueError(
                "OSWorld model_max_tokens %d is refused by this configuration's own driver bound "
                "(declared-api-limits, driver_transport.options.max_output_tokens %r: %s): every model "
                "request a task sends would be refused before it leaves and every task would end with "
                "zero steps. Lower model_max_tokens or raise max_output_tokens"
                % (model_max_tokens, options.get("max_output_tokens"), error)) from error
    finally:
        close = getattr(bound, "close", None)
        if close is not None:
            close()


def pin_runner_images(settings: RunnerSettings) -> RunnerSettings:
    """Both images by digest: a tag could move under a recorded fingerprint."""
    from dataclasses import replace

    from multivac_rsi.agent_cpu import assert_image_digest_pinned

    return replace(settings, vm_image=assert_image_digest_pinned(settings.vm_image),
                   env_image=assert_image_digest_pinned(settings.env_image))


def container_device_config(container_compute, container_unit, *, settings: RunnerSettings):
    """Validate the evaluator's own container device: ``{backend, options}`` plus its lease shape."""
    defaults = {"cpu": 4, "mem_gb": 16, "wall_s": 12 * 3600, "ready_timeout_s": 3600, "max_leases": 64}
    disk_dir = str(PurePosixPath(settings.path_to_vm).parent)
    return _unit_pool.container_device_config(
        container_compute, container_unit, subject=_SUBJECT, defaults=defaults,
        min_mem_gb=settings.vm_mem_gb + settings.env_mem_gb,
        mem_fit_error="OSWorld VM and loop containers must fit inside container_unit.mem_gb",
        extra_host_data_dirs=(disk_dir,),
    )


def container_unit_facts(container_compute, container_unit, unit: Mapping[str, object]) -> dict[str, object]:
    """Return secret-free effective ``container_unit`` metadata including timeout provenance."""
    _, source = _unit_pool.resolve_ready_timeout(
        container_compute, container_unit, defaults={"ready_timeout_s": 3600}, subject=_SUBJECT,
    )
    return _unit_pool.container_unit_metadata(unit, ready_timeout_source=source)


def create_container_backend(resolver, container_compute):
    """The device, created through the run's compute plugins and refused unless it offers containers and KVM."""
    return _unit_pool.create_container_backend(
        resolver, container_compute, required_devices=REQUIRED_DEVICES, subject=_SUBJECT,
        where_suffix=" (the VM runs nested in its units, never on the control host)",
    )


def bind_container_host(context, backend, unit):
    """An evaluator Host on the container device, charged to the run's accounting."""
    return _unit_pool.bind_container_host(context, backend, unit, required_devices=REQUIRED_DEVICES)


@contextmanager
def container_lease(container_host, unit: Mapping[str, object], *, label: str = "osworld"):
    """One lease on the container device and its nested-container handle, released whatever happens."""
    with _unit_pool.container_lease(container_host, unit, label=label, subject=_SUBJECT) as item:
        yield item


@contextmanager
def container_leases(container_host, unit: Mapping[str, object], *, count: int,
                     label: str = "osworld"):
    """``count`` leases on the container device, every one released whatever happens."""
    with _unit_pool.container_leases(container_host, unit, count=count, label=label, subject=_SUBJECT, lease_fn=container_lease) as items:
        yield items


def evaluate_in_parallel(runners, harness_path, tasks, endpoint, *, record_dir=None,
                         trajectory_root=None):
    """Every task once, spread over the runners, returned in the task set's own order."""
    extra = {} if trajectory_root is None else {"trajectory_root": trajectory_root}
    return _unit_pool.evaluate_in_parallel(
        runners, tasks,
        lambda runner, share: runner.evaluate(harness_path, share, endpoint, record_dir=record_dir, **extra),
        task_key=task_record_dirname, subject=_SUBJECT,
        incomplete_error=lambda _missing: OsWorldRunnerError("osworld_round_incomplete"),
    )


def concurrency_option(value: object, *, transport: Mapping[str, object]) -> int:
    """How many task units a round runs at once, validated against the transport."""
    return _unit_pool.concurrency_option(
        value, transport=transport, forbid_shared_file=True, subject=_SUBJECT,
    )


class OsWorldHarnessScorer:
    """One container-device lease and one scoped target endpoint for one candidate's score."""

    def __init__(self, host, *, source_root: str | Path, task_sets: TaskSets, settings: RunnerSettings,
                 driver: Mapping[str, object], driver_transport: Mapping[str, object],
                 serve: ServeSettings | None = None, served_weights: str | Path | None = None,
                 forbidden_agent_root: str | Path | None = None,
                 runner_factory=OsWorldUnitRunner, container_host=None,
                 container_unit: Mapping[str, object] | None = None,
                 concurrency: int = 1):
        self.host = host
        self.concurrency = concurrency
        self.container_host = container_host
        self.container_unit = dict(container_unit or {})
        self.source_root = Path(source_root).resolve()
        self.task_sets = task_sets
        self.settings = settings
        self.driver = dict(driver)
        self.driver_transport = dict(driver_transport)
        self.serve = serve
        self.served_weights = Path(served_weights).resolve() if served_weights is not None else None
        if (self.serve is None) != (self.served_weights is None):
            raise ValueError("serving an OSWorld target needs both the serve declaration and its weights")
        self.forbidden_agent_root = Path(forbidden_agent_root).resolve() if forbidden_agent_root is not None else None
        self.runner_factory = runner_factory
        self.baseline_reference: Path | None = None
        self.last_serving: dict[str, object] = {}

    def candidate_digest(self, path: str | Path) -> str:
        from multivac_rsi.monitor import payload_digest

        validate_osworld_harness(path)
        return payload_digest(kind=CANDIDATE_KIND, answers={}, path=Path(path))

    def _assert_inputs_unchanged(self, split: str) -> None:
        self.task_sets.assert_unchanged(self.source_root, split)

    @contextmanager
    def _target(self, *, purpose: str, split: str):
        """The target's base URL for one round, and the facts a receipt keeps about it."""
        if self.serve is None:
            yield None, {}
            return
        label = "osworld-harness-" + uuid.uuid4().hex[:10]
        with served_target(self.host, self.serve, self.served_weights, label=label,
                           journal_fields={"purpose": purpose, "split": split}) as (base_url, facts):
            yield base_url, facts

    def __call__(self, candidate: str | Path, *, baseline: bool, run_dir: str | Path,
                 split: str) -> list[TaskResult]:
        """Every task of one split for one candidate, each leaving its record in ``run_dir``."""
        candidate = Path(candidate).resolve()
        self.candidate_digest(candidate)
        if baseline:
            if self.baseline_reference is None or candidate != self.baseline_reference.resolve():
                raise ValueError("baseline must be the Host-bound OSWorld target harness reference")
        elif self.forbidden_agent_root is not None and candidate.is_relative_to(self.forbidden_agent_root):
            raise ValueError("score the Host-frozen candidate, never the live Agent tree")
        self._assert_inputs_unchanged(split)
        if self.container_host is None:
            raise RuntimeError("OSWorld scorer has no container device bound")
        purpose = "reference" if baseline else "candidate"
        tasks = self.task_sets.of(split)
        with self._target(purpose=purpose, split=split) as (base_url, facts),                 container_leases(self.container_host, self.container_unit,
                                 count=self.concurrency) as leases:
            compute, lease, _ = leases[0]
            with session_endpoint(self.host, self.driver, self.driver_transport, base_url=base_url,
                                  model=None if self.serve is None else self.serve.served_model,
                                  purpose=ADAPTER, compute=compute, lease=lease) as endpoint:
                self.last_serving = ({**facts, "purpose": purpose, "split": split,
                                      "concurrency": len(leases)} if facts else {})
                runners = [self.runner_factory(self.settings, source_root=self.source_root,
                                               containers=boxes) for _, _, boxes in leases]
                return evaluate_in_parallel(runners, candidate, tasks, endpoint,
                                            record_dir=Path(run_dir))


class OsWorldHarnessAdapter:
    name = ADAPTER

    def __init__(self, scorer: OsWorldHarnessScorer, *, fingerprint: str, splits: Sequence[str],
                 gate_split: str, baseline_receipt_path: Path | None = None,
                 container_unit_facts: Mapping[str, object] | None = None):
        self.scorer = scorer
        self.fingerprint = fingerprint
        self.splits = tuple(splits)
        self.gate_split = gate_split
        self.baseline_receipt_path = baseline_receipt_path
        self.container_unit_facts = dict(container_unit_facts) if container_unit_facts is not None else None
        self._receipt = None

    def prepare(self, target: Mapping[str, object], *, run_dir: Path) -> Path:
        run_dir.mkdir(parents=True, exist_ok=True)
        return run_dir

    def _checked_reference(self, receipt: Mapping[str, object], what: str) -> Mapping[str, object]:
        return checked_reference_receipt(receipt, fingerprint=self.fingerprint, what=what,
                                         expected_model=bound_reference_digest(self.scorer))

    def _baseline_receipt(self) -> Mapping[str, object]:
        if self.baseline_receipt_path is None or not self.baseline_receipt_path.is_file():
            raise ValueError("OSWorld candidate evaluation requires a completed baseline receipt")
        baseline = self._checked_reference(
            json.loads(self.baseline_receipt_path.read_text(encoding="utf-8")), "baseline receipt")
        if baseline.get("metadata", {}).get("split") != self.gate_split:
            raise ValueError("OSWorld baseline receipt was measured on another split")
        return baseline

    def _paired_round(self, context: Mapping[str, object]):
        return paired_reference_round(context, fingerprint=self.fingerprint,
                                      expected_model=bound_reference_digest(self.scorer))

    def _baseline_score(self) -> float:
        baseline = self._baseline_receipt()
        try:
            return float(baseline["metrics"]["overall_score"])
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError("OSWorld baseline receipt has no overall_score") from error

    _baseline_round_dir = staticmethod(baseline_round_dir)

    def score(self, candidate: object, target: Mapping[str, object], *, run_dir: Path):
        from multivac_rsi.adapters import EvaluationReceipt

        split = str(target.get("split") or "")
        if split not in self.splits:
            raise ValueError("configured OSWorld split differs from the bound task sets")
        context = target.get("execution_context", {})
        if not isinstance(context, Mapping):
            raise ValueError("OSWorld evaluation execution context must be an object")
        reference = context.get("purpose") == "reference"
        candidate_path = Path(candidate)
        results = self.scorer(candidate_path, baseline=reference, run_dir=run_dir, split=split)
        metrics = aggregate_task_results(results)
        paired_tasks = None
        gain_basis = "gate_split_reference"
        if split != self.gate_split:
            gain_basis = "none: a held-out split's arms are compared with each other"
        elif reference:
            metrics["overall_score_gain"] = 0.0
            metrics[PAIRED_GAIN] = 0.0
        else:
            paired = self._paired_round(context)
            round_dir, baseline = (None, self._baseline_receipt()) if paired is None else paired
            try:
                baseline_score = float(baseline["metrics"]["overall_score"])
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError("OSWorld baseline receipt has no overall_score") from error
            metrics["overall_score_gain"] = metrics["overall_score"] - baseline_score
            metrics[PAIRED_GAIN], paired_tasks = checked_paired_scored_gain(
                results, self._baseline_round_dir(baseline) if round_dir is None else round_dir,
                where="paired comparison")
        receipt = EvaluationReceipt(
            self.name, self.fingerprint,
            str(context.get("candidate_sha256") or self.scorer.candidate_digest(candidate_path)), metrics,
            str(Path(run_dir) / "receipt.json"),
            {"tasks": len(results), "scored_tasks": sum(item.scored for item in results),
             "agent_errors": sum(item.error is not None for item in results),
             "timed_out_tasks": sum(item.timed_out for item in results),
             "task_records": task_record_count(run_dir),
             "purpose": "reference" if reference else "candidate", "split": split,
             "gain_basis": gain_basis,
             **({} if paired_tasks is None else {"paired_scored_tasks": paired_tasks}),
             **({"serving": dict(serving)} if (serving := getattr(self.scorer, "last_serving", None)) else {}),
             **({} if self.container_unit_facts is None else {"container_unit": dict(self.container_unit_facts)}),
             "outcomes": task_outcomes(results)},
        )
        Path(run_dir).mkdir(parents=True, exist_ok=True)
        Path(run_dir, "receipt.json").write_text(json.dumps(asdict(receipt), ensure_ascii=False, indent=2) + "\n",
                                                   encoding="utf-8")
        if reference and split == self.gate_split and self.baseline_receipt_path is not None:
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


def evaluation_capabilities():
    from multivac_rsi.evaluation_backend import EvaluationCapabilities

    return EvaluationCapabilities(name=ADAPTER, modalities=frozenset({"agent", "vision"}),
                                  candidate_kinds=frozenset({CANDIDATE_KIND}))


def evaluation_fields() -> dict[str, object]:
    return {"adapter": ADAPTER, "candidate_kind": CANDIDATE_KIND, "execution_mode": "async",
            "required_capabilities": ["asynchronous"],
            "backend_api_version": "multivac_rsi.evaluation_backend.v1"}


def register_osworld_evaluation(registry, *, scorer: OsWorldHarnessScorer, fingerprint: str,
                                splits: Sequence[str], gate_split: str,
                                baseline_receipt_path: Path,
                                container_unit_facts: Mapping[str, object] | None = None) -> str:
    from multivac_rsi.evaluation_backend import ThreadedEvaluationBackend

    allowed = {"overall_score", "overall_score_gain", PAIRED_GAIN, "scored_task_rate",
               "agent_error_rate"}
    splits = tuple(splits)

    def adapter(target):
        if target.get("adapter") != ADAPTER or target.get("candidate_kind") != CANDIDATE_KIND:
            raise ValueError("configured OSWorld adapter or candidate kind differs from the bound evaluator")
        if target.get("split") not in splits:
            raise ValueError("configured OSWorld split differs from the bound evaluator")
        if target.get("evaluator_runtime", {}).get("fingerprint") != fingerprint:
            raise ValueError("OSWorld evaluator fingerprint differs from the bound protocol")
        if any(metric.get("id") not in allowed for metric in target.get("metrics", ())):
            raise ValueError("unsupported OSWorld metric")
        return OsWorldHarnessAdapter(scorer, fingerprint=fingerprint, splits=splits,
                                     gate_split=gate_split,
                                     baseline_receipt_path=baseline_receipt_path,
                                     container_unit_facts=container_unit_facts)

    def backend(target):
        adapter(target)
        return ThreadedEvaluationBackend(adapter, evaluation_capabilities())

    registry.register("evaluation", ADAPTER, adapter)
    registry.register("evaluation_backend", ADAPTER, backend)
    return fingerprint


class OsWorldHarnessEvaluation:
    """Configured plugin for inner target-Agent harness self-iteration."""

    paired_reference_required = True

    def __init__(self, *, source: str, split: str, driver: Mapping[str, object],
                 driver_transport: Mapping[str, object], vm_image: str, env_image: str, path_to_vm: str,
                 container_compute: Mapping[str, object], container_unit: Mapping[str, object],
                 concurrency: int | None = None,
                 task_profiles: Sequence[str] = ("domains_n3_v1",), target_runtime: str = TARGET_RUNTIME,
                 provider_name: str = "docker", screen_width: int = 1920, screen_height: int = 1080,
                 max_steps: int = 15, task_timeout_s: int = 900, task_setup_timeout_s: int = 300, model_timeout_s: int = 120,
                 model_max_tokens: int = 4096, action_pause_s: float = 1.0, enable_proxy: bool = False,
                 vm_cpus: int = 4, vm_ram_gb: int = 4, vm_mem_gb: int = 6, vm_disk_size_gb: int = 32,
                 vm_ready_timeout_s: int = 600, env_cpus: float = 2.0, env_mem_gb: int = 4,
                 network: str = "default", relay_port: int = 18790, max_invalid_replies: int | None = None,
                 temperature: float = 0.0, top_p: float | None = None, top_k: int | None = None,
                 min_p: float | None = None, presence_penalty: float | None = None,
                 history_steps: int = 0,
                 egress: Mapping[str, object] | None = None, serve: Mapping[str, object] | None = None,
                 served_model_source: str | None = None, served_model_revision: str | None = None,
                 package_root: str | Path | None = None):
        if not isinstance(source, str) or not source or "/" in source:
            raise ValueError("OSWorld source must name one configured source")
        if not isinstance(split, str) or not split:
            raise ValueError("OSWorld split is required")
        if target_runtime != TARGET_RUNTIME:
            raise ValueError("OSWorld evaluator supports only target_runtime=osworld")
        self.source_name, self.split, self.target_runtime = source, split, target_runtime
        self._task_profiles = TaskSets.validate_names(task_profiles, gate=split)
        self._package_root = Path(package_root) if package_root is not None else None
        self.task_sets = (
            TaskSets.load(self._task_profiles, gate=split, package_root=self._package_root)
            if self._package_root is not None
            else None
        )
        self._concurrency_asked = concurrency
        self.settings, self.driver, self.driver_transport = runner_settings_and_driver(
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
        if (serve is None) != (served_model_source is None):
            raise ValueError("a served OSWorld target needs both serve and served_model_source")
        self.serve = None if serve is None else ServeSettings(
            **{"served_model": self.driver["model"], **dict(serve)})
        self.served_model_source = served_model_source
        self.served_model_revision = served_model_revision
        if served_model_revision is not None and (not isinstance(served_model_revision, str)
                                                  or not served_model_revision):
            raise ValueError("OSWorld served_model_revision must be a non-empty string")
        self.container_compute, self.container_unit = container_device_config(container_compute, container_unit,
                                                                              settings=self.settings)
        self.container_unit_facts = container_unit_facts(container_compute, container_unit, self.container_unit)
        self.resolver = None
        self.container_backend = None
        self.container_host = None
        self.source_root: Path | None = None
        self.served_weights: Path | None = None
        self.desktop_env_sha256 = ""
        self.fingerprint = ""
        self.scorer: OsWorldHarnessScorer | None = None

    def configure_compute(self, resolver):
        self.resolver = resolver

    @staticmethod
    def evaluation_capabilities():
        return evaluation_capabilities()

    @staticmethod
    def evaluation_fields():
        return evaluation_fields()

    def preflight_notes(self) -> dict[str, object]:
        return {"container_unit": dict(self.container_unit_facts)}

    def required_gpu_leases(self):
        """A served target holds one deploy lease per round; an external one holds none."""
        return [] if self.serve is None else [
            {"gpu": self.serve.gpu, "role": "deploy", "label": "the target model served for one round"}]

    @staticmethod
    def required_candidate_producer():
        return "agent"

    @property
    def concurrency(self) -> int:
        return concurrency_option(self._concurrency_asked, transport=self.driver_transport)

    def prepare(self, context):
        self.container_backend = create_container_backend(self.resolver, self.container_compute)
        if self.task_sets is None:
            pkg_root = self._package_root or Path(context.package.root)
            self.task_sets = TaskSets.load(self._task_profiles, gate=self.split, package_root=pkg_root)
        self.settings = pin_runner_images(self.settings)
        source = Path(context.sources[self.source_name]).resolve()
        if not (source / "evaluation_examples" / "examples").is_dir():
            raise ValueError("OSWorld source lacks evaluation_examples/examples/")
        pinned = (context.source_pins.get(self.source_name) or {}).get("git_commit")
        if pinned != self.task_sets.upstream_commit():
            raise ValueError("OSWorld task profile and configured source pin differ")
        if self.serve is not None:
            weights = Path(self.served_model_source).resolve()
            if not weights.is_dir() or not (weights / "config.json").is_file():
                raise ValueError("a served OSWorld target needs the model checkpoint directory")
            self.served_weights = weights
        self.task_sets.parse(source)
        self.egress_tasks = {split: assert_egress_for_tasks(self.task_sets.of(split),
                                                            self.settings.egress, split=split)
                             for split in self.task_sets.splits}
        self.source_root = source
        self.desktop_env_sha256 = desktop_env_digest(source)
        evaluation = context.package.host.run_intent.evaluation
        if (evaluation.get("baseline") or {}).get("reference_id") != "generation_harness":
            raise ValueError("OSWorld evaluation requires the generation_harness baseline")
        protocol = {
            "source": _safe_source_pin(context.source_pins.get(self.source_name)),
            "target_runtime": self.target_runtime, "splits": self.task_sets.protocol(),
            "runner": self.settings.protocol(),
            "desktop_env_sha256": self.desktop_env_sha256,
            "serve": None if self.serve is None else self.serve.protocol(),
            "served_model_revision": self.served_model_revision,
            "driver": {key: self.driver[key] for key in ("kind", "model", "timeout_s", "api_protocol",
                                                          "output_limit_parameter", "reasoning_allowance")
                       if key in self.driver},
            "driver_transport": {key: self.driver_transport[key] for key in ("kind", "bounds_plugin", "options", "advertise_host", "delivery") if key in self.driver_transport},
        }
        self.fingerprint = evaluator_fingerprint(protocol)
        metrics = [dict(metric) for metric in evaluation.get("metrics", ())]
        if not any(metric.get("id") == "overall_score_gain" for metric in metrics):
            metrics.append({"id": "overall_score_gain", "direction": "maximize", "public": True})
        return {
            **evaluation_fields(), "split": self.split, "metrics": metrics,
            "evaluator_runtime": {"fingerprint": self.fingerprint, "target_runtime": self.target_runtime,
                                  "task_profiles": list(self.task_sets.splits),
                                  "gate_split": self.task_sets.gate,
                                  "provider_name": self.settings.provider_name,
                                  "vm_image": self.settings.vm_image, "env_image": self.settings.env_image,
                                  **({} if self.serve is None else {"serve_image": self.serve.image})},
            "baseline": {"required": True, "reference_id": "generation_harness",
                         "comparison": "generation_harness", "metric": "overall_score"},
        }

    def freeze(self, context):
        if self.source_root is None:
            raise RuntimeError("OSWorld evaluator has not prepared its source")
        private = Path(context.private_dir)
        (private / "osworld_protocol.json").write_text(json.dumps({
            "fingerprint": self.fingerprint, "splits": self.task_sets.protocol(),
            "serve": None if self.serve is None else self.serve.protocol(),
        }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return {"candidate_kind": CANDIDATE_KIND, "generation_reference": "generation_harness",
                "target_runtime": self.target_runtime, **self.task_sets.freeze_record()}

    def bind(self, context, registry, workspace):
        if self.source_root is None or not self.fingerprint:
            raise RuntimeError("OSWorld evaluator was not prepared")
        self.container_host = bind_container_host(context, self.container_backend, self.container_unit)
        self.scorer = OsWorldHarnessScorer(context.host, source_root=self.source_root,
                                           task_sets=self.task_sets, settings=self.settings,
                                           driver=self.driver, driver_transport=self.driver_transport,
                                           serve=self.serve, served_weights=self.served_weights,
                                           forbidden_agent_root=workspace, container_host=self.container_host,
                                           container_unit=self.container_unit,
                                           concurrency=self.concurrency)
        register_osworld_evaluation(registry, scorer=self.scorer, fingerprint=self.fingerprint,
                                    splits=self.task_sets.splits, gate_split=self.task_sets.gate,
                                    baseline_receipt_path=context.host.run_dir / "heval" / "baseline_receipt.json",
                                    container_unit_facts=self.container_unit_facts)

    def reference_bound(self, reference_id, path):
        if reference_id != "generation_harness" or self.scorer is None:
            raise ValueError("unexpected OSWorld reference binding")
        validate_osworld_harness(path)
        self.scorer.baseline_reference = Path(path)

    def candidate_digest(self, path):
        if self.scorer is not None:
            return self.scorer.candidate_digest(path)
        from multivac_rsi.monitor import payload_digest
        validate_osworld_harness(path)
        return payload_digest(kind=CANDIDATE_KIND, answers={}, path=Path(path))

    def close(self, context):
        if self.container_host is not None:
            self.container_host.close()


__all__ = [
    "ADAPTER", "CANDIDATE_KIND", "OsWorldHarnessAdapter", "OsWorldHarnessEvaluation", "OsWorldHarnessScorer",
    "MergedRunner", "REQUIRED_DEVICES", "bind_container_host", "concurrency_option",
    "container_device_config", "container_lease", "container_leases", "evaluate_in_parallel",
    "create_container_backend", "evaluation_capabilities", "evaluation_fields", "evaluator_fingerprint",
    "pin_runner_images", "register_osworld_evaluation",
    "runner_settings_and_driver", "task_outcome", "task_outcomes", "task_record_count",
]
