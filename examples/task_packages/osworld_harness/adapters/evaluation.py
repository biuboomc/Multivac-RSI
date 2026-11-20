"""Host-owned OSWorld evaluation for a target-Agent harness artifact.

The VM never runs on the control host. The evaluator holds its own container
device -- a compute backend whose units offer ``container`` and ``kvm``, named by
``container_compute`` and created through the run's compute plugins -- and
scores each candidate on one lease of it (see ``runner.py``).
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict
import hashlib
import json
from pathlib import Path, PurePosixPath
from typing import Mapping, Sequence

from .runner import (
    DriverEndpoint,
    OsWorldUnitRunner,
    RunnerSettings,
    TARGET_RUNTIME,
    TASK_RECORD_FILE,
    TaskResult,
    TaskSpec,
    aggregate_task_results,
    desktop_env_digest,
    load_task_profile,
    parse_task,
    task_input_manifest,
    validate_osworld_harness,
)


ADAPTER = "osworld_harness"
CANDIDATE_KIND = "agent_harness"
#: What a unit of the evaluator's own device must offer.
REQUIRED_DEVICES = ("container", "kvm")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


PAIRED_GAIN = "paired_scored_gain"


def round_task_scores(round_dir: str | Path) -> dict[str, tuple[float, bool]]:
    """Each task's score and whether it was scored, from one round's own records."""
    out: dict[str, tuple[float, bool]] = {}
    for path in sorted(Path(round_dir).glob("task-*/" + TASK_RECORD_FILE)):
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            raise ValueError("OSWorld task record cannot be read: " + path.name) from error
        task_id, score = record.get("task_id"), record.get("score")
        if not isinstance(task_id, str) or not task_id or isinstance(score, bool) \
                or not isinstance(score, (int, float)):
            raise ValueError("OSWorld task record has no task id and score: " + path.name)
        out[task_id] = (float(score), bool(record.get("scored")))
    return out


def bound_reference_digest(scorer) -> str | None:
    """The digest of the reference this scorer is bound to, when it is bound to one."""
    reference = getattr(scorer, "baseline_reference", None)
    return None if reference is None else scorer.candidate_digest(reference)


def checked_reference_receipt(receipt: Mapping[str, object], *, fingerprint: str, what: str,
                             expected_model: str | None = None) -> Mapping[str, object]:
    """A reference round's receipt, checked to be this protocol's and this reference's.

    Shared by the target evaluation and the outer-harness one, which measure
    the same task set under their own protocols: the check is the same, and two
    copies of it drifted apart once already.
    """
    if receipt.get("evaluator_fingerprint") != fingerprint:
        raise ValueError("OSWorld %s was measured under a different protocol" % what)
    if expected_model is not None and receipt.get("model_fingerprint") != expected_model:
        raise ValueError("OSWorld %s differs from the bound reference harness" % what)
    return receipt


def paired_reference_round(context: Mapping[str, object], *, fingerprint: str,
                           expected_model: str | None = None):
    """The reference measurement this one is paired with, as (round dir, receipt).

    None when the protocol named none, and then the shared baseline receipt is
    the only reference there is. When it did name one, this reads that round's
    own receipt and leaves its per-task records where they are, so a protocol
    that measures the reference k times pairs candidate repeat i with reference
    repeat i -- not with whichever reference round happened to write the shared
    baseline file last.
    """
    paired = context.get("paired_reference")
    if paired is None:
        return None
    run_dir = paired.get("run_dir") if isinstance(paired, Mapping) else None
    if not isinstance(run_dir, str) or not run_dir:
        raise ValueError("OSWorld paired reference must say where its round is")
    receipt = Path(run_dir) / "receipt.json"
    if not receipt.is_file():
        raise ValueError("OSWorld paired reference round has no receipt")
    return Path(run_dir), checked_reference_receipt(
        json.loads(receipt.read_text(encoding="utf-8")), fingerprint=fingerprint,
        what="paired reference receipt", expected_model=expected_model)


def baseline_round_dir(baseline: Mapping[str, object]) -> Path:
    """Where the reference round left its per-task records, from its receipt."""
    artifact = baseline.get("artifact")
    if not isinstance(artifact, str) or not artifact:
        raise ValueError("OSWorld baseline receipt does not say where its round is")
    return Path(artifact).parent


def paired_scored_gain(results: Sequence[TaskResult], reference_dir: str | Path) -> tuple[float, int]:
    """The mean gain over the tasks **both** arms scored, and how many those are.

    The headline ``overall_score`` averages an unscored task in as its 0.0, so
    a round that lost tasks to the environment reads as a worse candidate: in
    runs/v02cua-wildclaw-smoke-20261119a the candidate's headline fell 0.086
    while its mean over the tasks both arms scored rose 0.084. This pairs the
    arms first and compares only what both measured. An empty intersection is
    0.0 -- nothing was compared -- and the round is meant to be refused by a
    ``scored_task_rate`` floor, not read as "no change".
    """
    reference = round_task_scores(reference_dir)
    both = [(item.score, reference[item.task_id][0]) for item in results
            if item.scored and reference.get(item.task_id, (0.0, False))[1]]
    if not both:
        return 0.0, 0
    return (sum(candidate for candidate, _ in both) - sum(other for _, other in both)) / len(both), len(both)

def checked_paired_scored_gain(results, reference_dir, *, where: str):
    """The paired gain, or a refusal when the two arms share no scored task.

    A 0.0 here cannot be told apart from "no change", and the Agent cannot
    see the difference anywhere else: ``paired_scored_tasks`` lives in the
    receipt's metadata, and ``_project_receipt`` projects only ``metrics``, so
    neither a gate submission nor a ``final.report_targets`` scoring carries
    it. The ``scored_task_rate`` floor does not cover it either -- it is
    checked at promotion, over each arm's own rate, so two arms that each
    scored plenty of tasks and no task in common pass it.

    With the reference records read from the right place, an empty
    intersection means the comparison could not be made: the reference
    round's records are missing, or this round scored none of the tasks it
    scored. Neither is a measured zero, so this refuses with the reason
    instead of reporting one.
    """
    gain, count = paired_scored_gain(results, reference_dir)
    if count == 0:
        scored = sum(1 for item in results if item.scored)
        raise ValueError(
            "OSWorld " + where + " has nothing to compare: no task was scored by both this round ("
            + str(scored) + " of " + str(len(results)) + " scored) and the reference round "
            + Path(reference_dir).name + ". A paired gain of 0.0 would read as "
            "'no change'; the comparison was not made.")
    return gain, count



def task_record_count(run_dir: str | Path) -> int:
    """How many per-task records this round left, counted where they are written.

    The receipt states it so a round that kept no record of a task is visible
    without walking the run directory; the count names no task.
    """
    try:
        return sum(1 for path in Path(run_dir).glob("task-*/" + TASK_RECORD_FILE) if path.is_file())
    except OSError:
        return 0


def task_outcome(result: TaskResult) -> str:
    """One task's outcome class (``rsiplat.outcome_classes``), from the runner's own facts.

    ``scored`` is the loop's ``scored``: OSWorld's checker measured the VM's
    final state -- including after a model request failed mid-task, which the
    loop still scores. An unscored task ran out of its time (``timed_out``: the
    loop's deadline or the Host's exec bound) or failed otherwise (VM attach,
    task setup, a container command, an unreadable loop result). OSWorld has no
    separate "no answer": a task is checked on whatever state the Agent left.
    """
    from rsiplat import outcome_classes

    if result.scored:
        return outcome_classes.SCORED
    return outcome_classes.TIMEOUT if result.timed_out else outcome_classes.ERROR


def task_outcomes(results: Sequence[TaskResult]) -> dict[str, object]:
    """The receipt's outcome record: a class per task and ``overall_score`` over the scored ones.

    A receipt names no task, so a task is keyed by its position in the round
    (``task-001`` is the first task the round ran, in the task profile's fixed
    order); its own ``task-<domain>-<task id>/result.json`` beside the receipt
    says which task that was. Beside the metrics, never in them:
    ``overall_score`` still averages an unscored task in as its 0.0, exactly
    as before.
    """
    from rsiplat import outcome_classes

    if len({(result.category, result.task_id) for result in results}) != len(results):
        raise ValueError("OSWorld tasks must be unique within one evaluation")
    keys = [f"task-{index:03d}" for index in range(1, len(results) + 1)]
    return outcome_classes.summarize(
        {key: task_outcome(result) for key, result in zip(keys, results)},
        {key: result.score for key, result in zip(keys, results)}, metric="overall_score")


def _safe_source_pin(value: Mapping[str, object] | None) -> dict[str, object]:
    return {key: value[key] for key in ("git_commit", "files") if value is not None and key in value}


def evaluator_fingerprint(protocol: Mapping[str, object]) -> str:
    from rsiplat import driver_file_bridge
    from rsiplat.compute import containers, egress

    sources = {
        "evaluation.py": _sha256(Path(__file__)),
        "runner.py": _sha256(Path(__file__).with_name("runner.py")),
        "unit_loop.py": _sha256(Path(__file__).with_name("unit_loop.py")),
        "rsiplat/driver_file_bridge.py": _sha256(Path(driver_file_bridge.__file__)),
        "rsiplat/compute/containers.py": _sha256(Path(containers.__file__)),
        "rsiplat/compute/egress.py": _sha256(Path(egress.__file__)),
    }
    payload = json.dumps({"sources": sources, "protocol": dict(protocol)}, ensure_ascii=False,
                         sort_keys=True, separators=(",", ":")).encode("utf-8")
    return "osworld-harness@sha256:" + hashlib.sha256(payload).hexdigest()


def runner_settings_and_driver(driver: Mapping[str, object], driver_transport: Mapping[str, object],
                               **settings) -> tuple[RunnerSettings, dict[str, object], dict[str, object]]:
    """The validated runner settings and target-model driver both OSWorld evaluators share."""
    from rsiplat.agent_driver import AgentDriverSpec
    from rsiplat.driver_transport import validate_transport

    spec = AgentDriverSpec(**dict(driver))
    if spec.kind != "openai_compatible" or spec.api_protocol != "chat_completions":
        raise ValueError("OSWorld visual evaluation requires an OpenAI-compatible chat-completions driver")
    transport = validate_transport(driver_transport)
    if not transport or transport.get("service_binding"):
        raise ValueError("OSWorld evaluation requires an external metered driver transport")
    return RunnerSettings(**settings), spec.to_dict(), dict(transport)


def pin_runner_images(settings: RunnerSettings) -> RunnerSettings:
    """Both images by digest: a tag could move under a recorded fingerprint."""
    from dataclasses import replace

    from rsiplat.agent_cpu import assert_image_digest_pinned

    return replace(settings, vm_image=assert_image_digest_pinned(settings.vm_image),
                   env_image=assert_image_digest_pinned(settings.env_image))


def container_device_config(container_compute, container_unit, *, settings: RunnerSettings):
    """Validate the evaluator's own container device: ``{backend, options}`` plus its lease shape.

    The unit must mount the VM disk's directory: when the device options do not
    list it in ``host_data_dirs`` it is added here, so a run config names the
    disk once (``path_to_vm``).
    """
    if (not isinstance(container_compute, Mapping) or not isinstance(container_compute.get("backend"), str)
            or not isinstance(container_compute.get("options", {}), Mapping)):
        raise ValueError("OSWorld container_compute must name the container device: {backend, options}")
    unit = dict(container_unit or {})
    if (set(unit) - {"image", "cpu", "mem_gb", "wall_s", "ready_timeout_s", "max_leases"}
            or not isinstance(unit.get("image"), str)):
        raise ValueError("OSWorld container_unit takes image, cpu, mem_gb, wall_s, ready_timeout_s, max_leases")
    # One lease holds a whole 30-task evaluation: a VM of vm_cpus vCPUs beside the loop.
    unit = {"cpu": 4, "mem_gb": 16, "wall_s": 12 * 3600, "ready_timeout_s": 3600, "max_leases": 64, **unit}
    for name in ("cpu", "mem_gb", "wall_s", "ready_timeout_s", "max_leases"):
        if isinstance(unit[name], bool) or not isinstance(unit[name], (int, float)) or unit[name] <= 0:
            raise ValueError("OSWorld container_unit." + name + " must be positive")
    if settings.vm_mem_gb + settings.env_mem_gb > unit["mem_gb"]:
        raise ValueError("OSWorld VM and loop containers must fit inside container_unit.mem_gb")
    options = dict(container_compute.get("options", {}))
    disk_dir = str(PurePosixPath(settings.path_to_vm).parent)
    data_dirs = list(options.get("host_data_dirs", ()))
    if not any(PurePosixPath(disk_dir).is_relative_to(entry) for entry in data_dirs):
        data_dirs.append(disk_dir)
    options["host_data_dirs"] = data_dirs
    return {"backend": container_compute["backend"], "options": options}, unit


def create_container_backend(resolver, container_compute):
    """The device, created through the run's compute plugins and refused unless it offers containers and KVM."""
    from rsiplat.compute.devices import require_devices
    from rsiplat.compute.resolver import ComputeBackendResolver

    backend = (resolver or ComputeBackendResolver()).create(container_compute)
    caps = backend.capabilities()
    require_devices(REQUIRED_DEVICES, getattr(caps, "devices", frozenset()),
                    where="OSWorld container_compute backend " + repr(caps.name)
                          + " (the VM runs nested in its units, never on the control host)")
    return backend


def bind_container_host(context, backend, unit):
    """An evaluator Host on the container device, charged to the run's accounting."""
    from dataclasses import replace

    from rsiplat.compute.lease import Role
    from rsiplat.host import Host

    task = context.package.task_spec
    roles = dict(task.roles)
    roles[Role.WORKER] = replace(roles[Role.WORKER], devices=REQUIRED_DEVICES)
    task = replace(task, roles=roles, budget=replace(task.budget, lease_count=int(unit["max_leases"]),
                                                      max_concurrent_leases=max(1, task.budget.max_concurrent_leases)))
    return Host.create(task, backend, context.host.run_dir / "container_host", accounting_host=context.host)


@contextmanager
def container_lease(container_host, unit: Mapping[str, object], *, label: str = "osworld"):
    """One lease on the container device and its nested-container handle, released whatever happens."""
    from rsiplat.compute.containers import LeaseContainers
    from rsiplat.compute.lease import LeaseSpec, Role
    from rsiplat.compute.readiness import wait_compute_ready

    compute = container_host.host_compute()
    lease = compute.request(LeaseSpec(Role.WORKER, str(unit["image"]), int(unit["wall_s"]), cpu=unit["cpu"],
                                      mem_gb=unit["mem_gb"], label=label + "-containers"))
    try:
        wait_compute_ready(compute, lease, unit["ready_timeout_s"])
        boxes = LeaseContainers.on_lease(compute, lease, label=label)
        try:
            yield compute, lease, boxes
        finally:
            boxes.close()
    finally:
        compute.release(lease)


class OsWorldHarnessScorer:
    """One container-device lease and one scoped model endpoint for one candidate's complete score."""

    def __init__(self, host, *, source_root: str | Path, tasks: Sequence[TaskSpec], settings: RunnerSettings,
                 input_manifest: Mapping[str, object], driver: Mapping[str, object],
                 driver_transport: Mapping[str, object], forbidden_agent_root: str | Path | None = None,
                 runner_factory=OsWorldUnitRunner, container_host=None,
                 container_unit: Mapping[str, object] | None = None):
        self.host = host
        self.container_host = container_host
        self.container_unit = dict(container_unit or {})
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
    def _session_driver(self, compute=None, lease=None):
        from rsiplat.agent_driver import AgentDriverSpec
        from rsiplat.driver_transport import budgeted_endpoint

        spec = AgentDriverSpec(**self.driver)
        shared = {}
        if self.driver_transport.get("delivery") == "shared_file":
            # The lease's own Host-shared mount carries the bridge; nothing site-specific.
            shared = {"shared_root": compute.host_mount_path(lease),
                      "consumer_shared_root": compute.agent_mount_path(lease)}
        with budgeted_endpoint(self.host, spec, self.driver_transport, purpose=ADAPTER, **shared) as endpoint:
            yield DriverEndpoint(endpoint.base_url, endpoint.api_key, endpoint.model, spec.timeout_s,
                                 scope_id=endpoint.scope_id, operation=endpoint.operation,
                                 transport=endpoint.delivery, bridge_root=endpoint.bridge_root)

    def __call__(self, candidate: str | Path, *, baseline: bool, run_dir: str | Path) -> list[TaskResult]:
        """Every task of one candidate, each leaving its record in this round's ``run_dir``."""
        candidate = Path(candidate).resolve()
        self.candidate_digest(candidate)
        if baseline:
            if self.baseline_reference is None or candidate != self.baseline_reference.resolve():
                raise ValueError("baseline must be the Host-bound OSWorld target harness reference")
        elif self.forbidden_agent_root is not None and candidate.is_relative_to(self.forbidden_agent_root):
            raise ValueError("score the Host-frozen candidate, never the live Agent tree")
        self._assert_inputs_unchanged()
        if self.container_host is None:
            raise RuntimeError("OSWorld scorer has no container device bound")
        with container_lease(self.container_host, self.container_unit) as (compute, lease, boxes), \
                self._session_driver(compute, lease) as endpoint:
            runner = self.runner_factory(self.settings, source_root=self.source_root, containers=boxes)
            return runner.evaluate(candidate, self.tasks, endpoint, record_dir=Path(run_dir))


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

    def _checked_reference(self, receipt: Mapping[str, object], what: str) -> Mapping[str, object]:
        """A reference round's receipt, checked to be this protocol's and this reference's."""
        return checked_reference_receipt(receipt, fingerprint=self.fingerprint, what=what,
                                         expected_model=bound_reference_digest(self.scorer))

    def _baseline_receipt(self) -> Mapping[str, object]:
        """The reference round's own receipt, checked to be this protocol's."""
        if self.baseline_receipt_path is None or not self.baseline_receipt_path.is_file():
            raise ValueError("OSWorld candidate evaluation requires a completed baseline receipt")
        return self._checked_reference(
            json.loads(self.baseline_receipt_path.read_text(encoding="utf-8")), "baseline receipt")

    def _paired_round(self, context: Mapping[str, object]):
        """The reference measurement this one is paired with, as (round dir, receipt)."""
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
        paired_tasks = None
        if reference:
            metrics["overall_score_gain"] = 0.0
            # The reference is the arm everything is measured against, so its
            # own paired gain is zero by construction; promotion subtracts it.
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
             "task_records": task_record_count(run_dir),
             "purpose": "reference" if reference else "candidate", "split": self.split,
             **({} if paired_tasks is None else {"paired_scored_tasks": paired_tasks}),
             "outcomes": task_outcomes(results)},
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

    allowed = {"overall_score", "overall_score_gain", PAIRED_GAIN, "scored_task_rate", "agent_error_rate"}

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

    #: This evaluation's promotion metric pairs the two arms task by task, so
    #: the final protocol measures one reference before the candidate in every
    #: repeat and tells the candidate's measurement which reference round is
    #: its pair.
    paired_reference_required = True

    def __init__(self, *, source: str, split: str, driver: Mapping[str, object],
                 driver_transport: Mapping[str, object], vm_image: str, env_image: str, path_to_vm: str,
                 container_compute: Mapping[str, object], container_unit: Mapping[str, object],
                 task_profile: str = "domains_n3_v1", target_runtime: str = TARGET_RUNTIME,
                 provider_name: str = "docker", screen_width: int = 1920, screen_height: int = 1080,
                 max_steps: int = 15, task_timeout_s: int = 900, model_timeout_s: int = 120,
                 model_max_tokens: int = 4096, action_pause_s: float = 1.0, enable_proxy: bool = False,
                 vm_cpus: int = 4, vm_ram_gb: int = 4, vm_mem_gb: int = 6, vm_disk_size_gb: int = 32,
                 vm_ready_timeout_s: int = 600, env_cpus: float = 2.0, env_mem_gb: int = 4,
                 network: str = "default", relay_port: int = 18790, max_invalid_replies: int | None = None,
                 egress: Mapping[str, object] | None = None):
        if not isinstance(source, str) or not source or "/" in source:
            raise ValueError("OSWorld source must name one configured source")
        if not isinstance(split, str) or not split:
            raise ValueError("OSWorld split is required")
        if target_runtime != TARGET_RUNTIME:
            raise ValueError("OSWorld evaluator supports only target_runtime=osworld")
        self.source_name, self.split, self.target_runtime = source, split, target_runtime
        self.task_profile = load_task_profile(task_profile)
        self.settings, self.driver, self.driver_transport = runner_settings_and_driver(
            driver, driver_transport, vm_image=vm_image, env_image=env_image, path_to_vm=path_to_vm,
            provider_name=provider_name, screen_width=screen_width, screen_height=screen_height,
            max_steps=max_steps, task_timeout_s=task_timeout_s, model_timeout_s=model_timeout_s,
            model_max_tokens=model_max_tokens, action_pause_s=action_pause_s, enable_proxy=enable_proxy,
            vm_cpus=vm_cpus, vm_ram_gb=vm_ram_gb, vm_mem_gb=vm_mem_gb, vm_disk_size_gb=vm_disk_size_gb,
            vm_ready_timeout_s=vm_ready_timeout_s, env_cpus=env_cpus, env_mem_gb=env_mem_gb, network=network,
            relay_port=relay_port, max_invalid_replies=max_invalid_replies, egress=egress)
        self.container_compute, self.container_unit = container_device_config(container_compute, container_unit,
                                                                              settings=self.settings)
        self.resolver = None
        self.container_backend = None
        self.container_host = None
        self.source_root: Path | None = None
        self.tasks: tuple[TaskSpec, ...] = ()
        self.input_manifest: Mapping[str, object] = {}
        self.desktop_env_sha256 = ""
        self.fingerprint = ""
        self.scorer: OsWorldHarnessScorer | None = None

    def configure_compute(self, resolver):
        self.resolver = resolver

    def prepare(self, context):
        # Refused here, before any source, proxy or lease exists.
        self.container_backend = create_container_backend(self.resolver, self.container_compute)
        self.settings = pin_runner_images(self.settings)
        source = Path(context.sources[self.source_name]).resolve()
        if not (source / "evaluation_examples" / "examples").is_dir():
            raise ValueError("OSWorld source lacks evaluation_examples/examples/")
        pinned = (context.source_pins.get(self.source_name) or {}).get("git_commit")
        if pinned != self.task_profile["upstream_git_commit"]:
            raise ValueError("OSWorld task profile and configured source pin differ")
        self.tasks = tuple(parse_task(source, entry) for entry in self.task_profile["selection"])
        self.source_root = source
        self.input_manifest = task_input_manifest(self.tasks)
        self.desktop_env_sha256 = desktop_env_digest(source)
        evaluation = context.package.host.run_intent.evaluation
        if (evaluation.get("baseline") or {}).get("reference_id") != "generation_harness":
            raise ValueError("OSWorld evaluation requires the generation_harness baseline")
        protocol = {
            "source": _safe_source_pin(context.source_pins.get(self.source_name)),
            "target_runtime": self.target_runtime, "split": self.split,
            "task_profile": {key: self.task_profile[key] for key in ("id", "sha256", "upstream_git_commit")},
            "input_manifest": self.input_manifest, "runner": self.settings.protocol(),
            "desktop_env_sha256": self.desktop_env_sha256,
            # ``reasoning_allowance`` adds hidden-thinking tokens to the
            # caller's visible limit, so two rounds that differ only in it are
            # two protocols: the target had more room to think in one of them.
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
            "adapter": ADAPTER, "split": self.split, "candidate_kind": CANDIDATE_KIND,
            "backend_api_version": "rsiplat.evaluation_backend.v1", "execution_mode": "async",
            "required_capabilities": ["asynchronous"], "metrics": metrics,
            "evaluator_runtime": {"fingerprint": self.fingerprint, "target_runtime": self.target_runtime,
                                  "task_profile": self.task_profile["id"], "provider_name": self.settings.provider_name,
                                  "vm_image": self.settings.vm_image, "env_image": self.settings.env_image},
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
        self.container_host = bind_container_host(context, self.container_backend, self.container_unit)
        self.scorer = OsWorldHarnessScorer(context.host, source_root=self.source_root, tasks=self.tasks,
                                           settings=self.settings, input_manifest=self.input_manifest,
                                           driver=self.driver, driver_transport=self.driver_transport,
                                           forbidden_agent_root=workspace, container_host=self.container_host,
                                           container_unit=self.container_unit)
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

    def close(self, context):
        if self.container_host is not None:
            self.container_host.close()


__all__ = [
    "ADAPTER", "CANDIDATE_KIND", "OsWorldHarnessAdapter", "OsWorldHarnessEvaluation", "OsWorldHarnessScorer",
    "REQUIRED_DEVICES", "bind_container_host", "container_device_config", "container_lease",
    "create_container_backend", "evaluator_fingerprint", "pin_runner_images", "register_osworld_evaluation",
    "runner_settings_and_driver", "task_outcome", "task_outcomes", "task_record_count",
]
