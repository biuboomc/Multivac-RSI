"""Host-owned OSWorld evaluation for a target-Agent harness artifact.

The VM never runs on the control host. The evaluator holds its own container
device -- a compute backend whose units offer ``container`` and ``kvm``, named by
``container_compute`` and created through the run's compute plugins -- and
scores each candidate on one lease of it (see ``runner.py``).
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from dataclasses import asdict
import hashlib
import json
from pathlib import Path, PurePosixPath
from typing import Mapping, Sequence
import uuid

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


#: The ``error`` values with which a task ends on the evaluated model's own
#: reply: it answered, and what it answered is not an action (upstream's parser
#: yields none), past ``max_invalid_replies``. The VM holds what the model did,
#: so a scored task that ended this way is a measurement of the model.
MODEL_ANSWER_ERRORS = frozenset({"model_response_invalid"})
MODEL_ANSWER_ERROR_PREFIX = "model_action_invalid_"


def task_outcome(result: TaskResult) -> str:
    """One task's outcome class (``multivac_rsi.outcome_classes``), by what ended the task.

    ``scored`` is the loop's ``scored``: OSWorld's checker measured the VM's
    final state. The loop scores the VM after every failure of the
    ``ModelRequestFailure`` family too, so ``scored`` alone does not say
    whether the task was measured. The ``error`` does, by its value, never by
    the number of steps taken:

    * none, or the model's own reply was not an action
      (:data:`MODEL_ANSWER_ERRORS`, ``model_action_invalid_*``): ``scored``.
      In smoke06-osworld-1123g a task took one step and then gave thirteen
      replies that were no action; the model failed the task, and its 0.0 is
      a measurement.
    * anything else -- ``model_request_failed`` (no answer came back:
      transport, HTTP status, timeout, a body that is not a chat completion, a
      refusal by the declared bound), ``screenshot_invalid`` (the model was
      never asked), a value this list does not know -- ``error``, or
      ``timeout`` when that is what ended it. In the acceptance smoke of
      2026-11-23 every task of a round had its first request refused and the
      round read as ten measured zeros.

    OSWorld has no separate "no answer": a task is checked on whatever state
    the Agent left. The receipt's metrics are unchanged; ``agent_error_rate``
    still counts every task with an ``error``.
    """
    from multivac_rsi import outcome_classes

    error = result.error
    if result.scored and (error is None or error in MODEL_ANSWER_ERRORS
                          or error.startswith(MODEL_ANSWER_ERROR_PREFIX)):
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
    from multivac_rsi import outcome_classes

    if len({(result.category, result.task_id) for result in results}) != len(results):
        raise ValueError("OSWorld tasks must be unique within one evaluation")
    keys = [f"task-{index:03d}" for index in range(1, len(results) + 1)]
    return outcome_classes.summarize(
        {key: task_outcome(result) for key, result in zip(keys, results)},
        {key: result.score for key, result in zip(keys, results)}, metric="overall_score")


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
        # The serving half of ``target_serving`` is now one shared module
        # (``multivac_rsi_evals_harness_support.served_weights``). It is part of
        # this protocol exactly as it was when it sat in the file above, so its
        # digest is here: moving code may not move anything out of the identity
        # a receipt is bound to.
        "multivac_rsi_evals_harness_support/served_weights.py": _sha256(Path(served_weights.__file__)),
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

    # The loop sends a body it builds itself, so a per-request template
    # option in the driver would be read by nothing and would be mistaken for
    # the suppression that actually lives in ``serve.server_args``. Named
    # rather than left to the dataclass's own unexpected-keyword error, which
    # says nothing about where the setting belongs.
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
    """Refuse a configuration whose own driver bound refuses every model request a task sends.

    ``unit_loop`` sends ``model_max_tokens`` as the output allowance of every
    model call, and a ``declared-api-limits`` bound refuses an allowance above
    its ``max_output_tokens`` -- two numbers in the same ``evaluation.options``.
    In the acceptance smoke of 2026-11-23 they were 8192 and 4096: the check
    passed and every call of the run was refused before it left, so every task
    ended with zero steps. This builds the run's own bound and asks it the
    proxy's question once, with a one-message body; it does not restate the
    comparison. Only ``declared-api-limits`` is asked: another bound may refuse
    that body for reasons that have nothing to do with the allowance, and only
    when the cap is declared: without one the bound cannot be built at all,
    which is not this question.
    """
    options = transport.get("options") or {}
    if transport.get("bounds_plugin") != "declared-api-limits" or "max_output_tokens" not in options:
        return
    from multivac_rsi.driver_transport import selected_bound_entry

    bound = selected_bound_entry(transport["bounds_plugin"]).load()(
        driver=spec, **dict(options))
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
    from multivac_rsi.compute.devices import require_devices
    from multivac_rsi.compute.resolver import ComputeBackendResolver

    backend = (resolver or ComputeBackendResolver()).create(container_compute)
    caps = backend.capabilities()
    require_devices(REQUIRED_DEVICES, getattr(caps, "devices", frozenset()),
                    where="OSWorld container_compute backend " + repr(caps.name)
                          + " (the VM runs nested in its units, never on the control host)")
    return backend


def bind_container_host(context, backend, unit):
    """An evaluator Host on the container device, charged to the run's accounting."""
    from dataclasses import replace

    from multivac_rsi.compute.lease import Role
    from multivac_rsi.host import Host

    task = context.package.task_spec
    roles = dict(task.roles)
    roles[Role.WORKER] = replace(roles[Role.WORKER], devices=REQUIRED_DEVICES)
    task = replace(task, roles=roles, budget=replace(task.budget, lease_count=int(unit["max_leases"]),
                                                      max_concurrent_leases=max(1, task.budget.max_concurrent_leases)))
    return Host.create(task, backend, context.host.run_dir / "container_host", accounting_host=context.host)


@contextmanager
def container_lease(container_host, unit: Mapping[str, object], *, label: str = "osworld"):
    """One lease on the container device and its nested-container handle, released whatever happens."""
    from multivac_rsi.compute.containers import LeaseContainers
    from multivac_rsi.compute.lease import LeaseSpec, Role
    from multivac_rsi.compute.readiness import wait_compute_ready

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


@contextmanager
def container_leases(container_host, unit: Mapping[str, object], *, count: int,
                     label: str = "osworld"):
    """``count`` leases on the container device, every one released whatever happens.

    Plan B: concurrency is more units of the same shape rather than a bigger
    unit. One task holds one nested VM and one loop container beside it, and
    the device's CPU and memory bounds are per unit, so N tasks at once is N
    units -- 8 CPU and 16 GiB each, four at a time in a formal run.

    The leases are requested one after another, so N of them wait N times in
    the worst case. That is the cost of asking the scheduler for the units
    separately, and it is paid once a round rather than once a task.
    """
    if type(count) is not int or count < 1:
        raise ValueError("OSWorld concurrency must be a positive integer")
    with ExitStack() as stack:
        yield [stack.enter_context(container_lease(container_host, unit,
                                                   label=label + "-" + str(index + 1)))
               for index in range(count)]


class MergedRunner:
    """The counters and the timings of several runners, as one round's receipt reads them.

    A round's receipt reports what the round did, not what one of its units
    did, so the per-runner counters are summed and the per-task timings
    concatenated. The order of the timings is the order the tasks finished,
    which is no longer the task set's order -- each entry stands on its own.
    """

    _COUNTERS = ("records_written", "records_failed", "trajectories_written",
                 "trajectories_failed", "trajectory_steps")

    def __init__(self, runners):
        self.timings = [item for runner in runners for item in getattr(runner, "timings", ())]
        for name in self._COUNTERS:
            setattr(self, name, sum(int(getattr(runner, name, 0)) for runner in runners))


def evaluate_in_parallel(runners, harness_path, tasks, endpoint, *, record_dir=None,
                         trajectory_root=None):
    """Every task once, spread over the runners, returned in the task set's own order.

    A share that raises fails the round. That is deliberate: a round missing
    some of its tasks is not the measurement the protocol describes, and an
    aggregate over the tasks that happened to finish would be a different
    quantity wearing the same name.
    """
    runners, tasks = list(runners), list(tasks)
    # Passed only when there is one: an evaluator that exports no trajectory
    # calls ``evaluate`` exactly as it did before this function existed.
    extra = {} if trajectory_root is None else {"trajectory_root": trajectory_root}
    if len(runners) == 1 or len(tasks) <= 1:
        return runners[0].evaluate(harness_path, tasks, endpoint, record_dir=record_dir, **extra)
    shares = [tasks[index::len(runners)] for index in range(len(runners))]
    done: dict[str, object] = {}
    with ThreadPoolExecutor(max_workers=len(runners)) as pool:
        futures = [pool.submit(runner.evaluate, harness_path, share, endpoint,
                               record_dir=record_dir, **extra)
                   for runner, share in zip(runners, shares) if share]
        for share, future in zip([share for share in shares if share], futures):
            for task, result in zip(share, future.result()):
                done[task_record_dirname(task)] = result
    missing = [task_record_dirname(task) for task in tasks if task_record_dirname(task) not in done]
    if missing:
        raise OsWorldRunnerError("osworld_round_incomplete")
    return [done[task_record_dirname(task)] for task in tasks]


def concurrency_option(value: object, *, transport: Mapping[str, object]) -> int:
    """How many task units a round runs at once, validated against the transport.

    A ``shared_file`` endpoint is bound to one lease's own Host-shared mount
    (``session_endpoint``), so a second unit would have no bridge to read. The
    27B profiles use a TCP endpoint, where one metered endpoint serves every
    unit.
    """
    if value is None:
        return 1
    if type(value) is not int or value < 1:
        raise ValueError("OSWorld concurrency must be a positive integer: how many task units a "
                         "round runs at once, 1 for one at a time")
    if value > 1 and dict(transport).get("delivery") == "shared_file":
        raise ValueError("an OSWorld round with a shared-file endpoint runs one task unit at a "
                         "time: the bridge is one lease's own mount")
    return value


class OsWorldHarnessScorer:
    """One container-device lease and one scoped target endpoint for one candidate's score.

    The target the desktop Agent runs on is either an endpoint the run
    configuration names -- an external API -- or, when the configuration
    declares ``serve``, a model this evaluator serves on a GPU lease of its own
    for the duration of a round (``target_serving.served_target``). The second
    is what it takes to measure a harness candidate on a model this cluster
    holds rather than on a vendor API, which is what the acceptance matrix asks
    for: the harness variant and the weights variant of one task must measure
    one model.
    """

    def __init__(self, host, *, source_root: str | Path, task_sets: TaskSets, settings: RunnerSettings,
                 driver: Mapping[str, object], driver_transport: Mapping[str, object],
                 serve: ServeSettings | None = None, served_weights: str | Path | None = None,
                 forbidden_agent_root: str | Path | None = None,
                 runner_factory=OsWorldUnitRunner, container_host=None,
                 container_unit: Mapping[str, object] | None = None,
                 concurrency: int = 1):
        self.host = host
        #: How many task units a round runs at once; see ``container_leases``.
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
        #: Per-round serving facts, for the receipt's metadata; empty when the
        #: target is an endpoint the configuration named.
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
        with self._target(purpose=purpose, split=split) as (base_url, facts), \
                container_leases(self.container_host, self.container_unit,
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
                 gate_split: str, baseline_receipt_path: Path | None = None):
        self.scorer = scorer
        self.fingerprint = fingerprint
        self.splits = tuple(splits)
        self.gate_split = gate_split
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
        baseline = self._checked_reference(
            json.loads(self.baseline_receipt_path.read_text(encoding="utf-8")), "baseline receipt")
        if baseline.get("metadata", {}).get("split") != self.gate_split:
            # ``checked_reference_receipt`` verifies the protocol and the bound
            # reference, and neither of those says which split the receipt was
            # measured on. A gate comparison against a receipt from another
            # split is not a comparison, so this check stays.
            raise ValueError("OSWorld baseline receipt was measured on another split")
        return baseline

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
            # A held-out split has no reference round of its own: its arms are
            # compared with each other. So neither gain is written at all --
            # 0.0 would be read as "no change" when the fact is "not
            # measured", and a receipt cannot tell those two apart afterwards.
            gain_basis = "none: a held-out split's arms are compared with each other"
        elif reference:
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
             "timed_out_tasks": sum(item.timed_out for item in results),
             "task_records": task_record_count(run_dir),
             "purpose": "reference" if reference else "candidate", "split": split,
             "gain_basis": gain_basis,
             **({} if paired_tasks is None else {"paired_scored_tasks": paired_tasks}),
             **({"serving": dict(serving)} if (serving := getattr(self.scorer, "last_serving", None)) else {}),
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
    """The capabilities of the backend :func:`register_osworld_evaluation` registers.

    Declared so the launch check can refuse a target this backend would refuse,
    before any lease (``multivac_rsi.evaluation_preflight``).
    """
    from multivac_rsi.evaluation_backend import EvaluationCapabilities

    return EvaluationCapabilities(name=ADAPTER, modalities=frozenset({"agent", "vision"}),
                                  candidate_kinds=frozenset({CANDIDATE_KIND}))


def evaluation_fields() -> dict[str, object]:
    """The capability fields :meth:`OsWorldHarnessEvaluation.prepare` sets on the target."""
    return {"adapter": ADAPTER, "candidate_kind": CANDIDATE_KIND, "execution_mode": "async",
            "required_capabilities": ["asynchronous"],
            "backend_api_version": "multivac_rsi.evaluation_backend.v1"}


def register_osworld_evaluation(registry, *, scorer: OsWorldHarnessScorer, fingerprint: str,
                                splits: Sequence[str], gate_split: str,
                                baseline_receipt_path: Path) -> str:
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
                                     baseline_receipt_path=baseline_receipt_path)

    def backend(target):
        adapter(target)
        return ThreadedEvaluationBackend(adapter, evaluation_capabilities())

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
                 served_model_source: str | None = None, served_model_revision: str | None = None):
        if not isinstance(source, str) or not source or "/" in source:
            raise ValueError("OSWorld source must name one configured source")
        if not isinstance(split, str) or not split:
            raise ValueError("OSWorld split is required")
        if target_runtime != TARGET_RUNTIME:
            raise ValueError("OSWorld evaluator supports only target_runtime=osworld")
        self.source_name, self.split, self.target_runtime = source, split, target_runtime
        self.task_sets = TaskSets.load(task_profiles, gate=split)
        # Plan B: concurrency is more task units of the same shape. The
        # transport decides whether more than one is possible at all, so it
        # is validated here, where both are known.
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
        # A served target: the model is this cluster's, not a vendor's. Both are
        # the same contract to the loop -- one OpenAI-compatible endpoint behind
        # the Host's metered proxy -- so only where it comes from differs.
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

    def required_gpu_leases(self):
        """A served target holds one deploy lease per round; an external one holds none."""
        return [] if self.serve is None else [
            {"gpu": self.serve.gpu, "role": "deploy", "label": "the target model served for one round"}]

    @staticmethod
    def required_candidate_producer():
        """A harness tree, written by the Agent in its own workspace."""
        return "agent"

    @property
    def concurrency(self) -> int:
        """How many task units a round runs at once, as this transport allows.

        Read off the validated transport rather than stored at construction,
        because the degree a ``shared_file`` endpoint allows is one and the
        transport is built further down this same constructor.
        """
        return concurrency_option(self._concurrency_asked, transport=self.driver_transport)

    def prepare(self, context):
        # Refused here, before any source, proxy or lease exists.
        self.container_backend = create_container_backend(self.resolver, self.container_compute)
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
        # Before any lease: a split whose tasks need the internet in a unit
        # that has none can only produce hangs and agent errors.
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
                                    baseline_receipt_path=context.host.run_dir / "heval" / "baseline_receipt.json")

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
