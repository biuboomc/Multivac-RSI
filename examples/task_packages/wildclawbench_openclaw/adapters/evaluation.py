"""Package-local RSI evaluation for WildClawBench's OpenClaw target harness.

The evaluated artifact is not an LLM checkpoint.  It is the portable OpenClaw
target-Agent harness that the target OpenClaw agent reads at startup.  A
fresh task container executes that workspace through a Host-owned metered
model proxy; a second fresh container grades a reconstructed workspace delta.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import re
from typing import Callable, Mapping, Sequence

from .runner import (
    NO_MODEL_ANSWER,
    GRADER_DEPS_ATTEMPTS,
    GRADER_DEPS_BACKOFF_S,
    PIP_WARMUP,
    ProxyEndpoint,
    RunnerSettings,
    TaskResult,
    TaskSpec,
    WildClawOpenClawRunner,
    aggregate_task_results,
    held_out_fingerprints,
    parse_task,
    task_input_manifest,
)


ADAPTER = "wildclawbench_openclaw"
CANDIDATE_KIND = "agent_harness"
TARGET_RUNTIME = "openclaw"
TASK_PROFILE_SCHEMA = "multivac_rsi.wildclawbench.task-profile.v1"
_TASK_PROFILES = {
    "domains_n2_v1": "profile_domains_n2_v1.json",
    "all_tasks_v1": "profile_all_tasks_v1.json",
    # One task per domain, disjoint from domains_n2_v1: what a weights run
    # scores its attempts on, so the set its final arms are measured on stays
    # out of the Agent's reach. The harness variants do not select it.
    "gate_n1_v1": "profile_gate_n1_v1.json",
}
_TASK_PATH = re.compile(r"tasks/[0-9][0-9]_[A-Za-z_]+/[A-Za-z0-9_.-]+\.md\Z")
_TASK_SELECTION_SCOPES = frozenset({"fixed", "all_upstream_tasks"})


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def evaluator_fingerprint(protocol: Mapping[str, object]) -> str:
    """Pin code plus task bytes/configuration, never a provider credential."""
    from multivac_rsi import driver_file_bridge
    from multivac_rsi.compute import containers, egress

    sources = {
        "evaluation.py": _sha256(Path(__file__)),
        "runner.py": _sha256(Path(__file__).with_name("runner.py")),
        "openclaw_harness.py": _sha256(Path(__file__).with_name("openclaw_harness.py")),
        "multivac_rsi/driver_file_bridge.py": _sha256(Path(driver_file_bridge.__file__)),
        "multivac_rsi/compute/containers.py": _sha256(Path(containers.__file__)),
        "multivac_rsi/compute/egress.py": _sha256(Path(egress.__file__)),
    }
    manifest = {"sources": sources, "protocol": dict(protocol)}
    encoded = json.dumps(manifest, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return "wildclawbench-openclaw@sha256:" + hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def task_outcome(result: TaskResult) -> str:
    """One task's outcome class (``multivac_rsi.outcome_classes``), in this package's own words.

    ``scored`` is the runner's ``scored``: the grader measured the workspace,
    or the task ran out of the deadline it declares itself and so scored zero
    (``agent_timed_out`` still says so beside the score -- a task's own
    deadline is part of the task, not an environment fault).
    An unscored task timed out because this evaluator's own bound cut the
    declared deadline short, or failed otherwise (a nonzero agent exit, a
    container or grader fault, or ``NO_MODEL_ANSWER``: the evaluated model
    answered none of its requests). WildClaw has no separate "no submission":
    a run the model answered in is graded on whatever workspace it left.
    A task the model answered nothing in is an ``error`` even where a deadline
    also ran out: nothing about the model was measured, and a round of them
    is one the Broker refuses (``EvalBroker._refuse_unmeasured_round``).
    """
    from multivac_rsi import outcome_classes

    if result.scored:
        return outcome_classes.SCORED
    if (result.error or "").startswith(NO_MODEL_ANSWER):
        return outcome_classes.ERROR
    return outcome_classes.TIMEOUT if result.agent_timed_out else outcome_classes.ERROR


PAIRED_GAIN = "paired_scored_gain"
#: Where one round leaves a task's own record, beside the round's receipt.
TASK_RECORD_FILE = "result.json"


def round_task_scores(round_dir: str | Path) -> dict[str, tuple[float, bool]]:
    """Each task's score and whether it was scored, from one round's own records."""
    out: dict[str, tuple[float, bool]] = {}
    for path in sorted(Path(round_dir).glob("task-*/" + TASK_RECORD_FILE)):
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            raise ValueError("WildClaw task record cannot be read: " + path.parent.name) from error
        task_id, score = record.get("task_id"), record.get("overall_score")
        if not isinstance(task_id, str) or not task_id or isinstance(score, bool) \
                or not isinstance(score, (int, float)):
            raise ValueError("WildClaw task record has no task id and overall_score: " + path.parent.name)
        out[task_id] = (float(score), bool(record.get("scored")))
    return out


def _bound_reference_digest(scorer) -> str | None:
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
        raise ValueError("WildClaw %s was measured under a different protocol" % what)
    if expected_model is not None and receipt.get("model_fingerprint") != expected_model:
        raise ValueError("WildClaw %s differs from the bound reference workspace" % what)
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
        raise ValueError("WildClaw paired reference must say where its round is")
    receipt = Path(run_dir) / "receipt.json"
    if not receipt.is_file():
        raise ValueError("WildClaw paired reference round has no receipt")
    return Path(run_dir), checked_reference_receipt(
        json.loads(receipt.read_text(encoding="utf-8")), fingerprint=fingerprint,
        what="paired reference receipt", expected_model=expected_model)


def baseline_round_dir(baseline: Mapping[str, object]) -> Path:
    """Where the reference round left its per-task records, from its receipt."""
    artifact = baseline.get("artifact")
    if not isinstance(artifact, str) or not artifact:
        raise ValueError("WildClaw baseline receipt does not say where its round is")
    return Path(artifact).parent


def paired_scored_gain(results: Sequence[TaskResult], reference_dir: str | Path) -> tuple[float, int]:
    """The mean gain over the tasks **both** arms scored, and how many those are.

    The headline ``overall_score`` averages an unscored task in as its 0.0, so
    a round that lost tasks to the environment reads as a worse candidate: in
    runs/v02cua-wildclaw-smoke-20261119a the candidate's headline fell 0.086
    (6 of 12 tasks scored against the reference's 9) while its mean over the
    tasks both arms scored rose 0.084. This pairs the arms first and compares
    only what both measured. An empty intersection is 0.0 -- nothing was
    compared -- and the round is meant to be refused by a ``scored_task_rate``
    floor, not read as "no change".
    """
    reference = round_task_scores(reference_dir)
    both = [(item.overall_score, reference[item.task_id][0]) for item in results
            if item.scored and reference.get(item.task_id, (0.0, False))[1]]
    if not both:
        return 0.0, 0
    return (sum(candidate for candidate, _ in both) - sum(other for _, other in both)) / len(both), len(both)


def checked_paired_scored_gain(results: Sequence[TaskResult], reference_dir: str | Path,
                               *, where: str) -> tuple[float, int]:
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
            "WildClaw " + where + " has nothing to compare: no task was scored by both this round ("
            + str(scored) + " of " + str(len(results)) + " scored) and the reference round "
            + Path(reference_dir).name + ". A paired gain of 0.0 would read as "
            "'no change'; the comparison was not made.")
    return gain, count


def task_outcomes(results: Sequence[TaskResult]) -> dict[str, object]:
    """The receipt's outcome record: classes per task and ``overall_score`` over the scored ones.

    Beside the metrics, never in them: ``overall_score`` still averages an
    unscored task in as its 0.0, exactly as before.
    """
    from multivac_rsi import outcome_classes

    classes = {result.task_id: task_outcome(result) for result in results}
    if len(classes) != len(results):
        raise ValueError("WildClaw task ids must be unique within one evaluation")
    return outcome_classes.summarize(classes, {result.task_id: result.overall_score for result in results},
                                     metric="overall_score")


def _safe_source_pin(value: Mapping[str, object] | None) -> dict[str, object]:
    """Keep the meaningful pin, never a controller-local source path."""
    pin = dict(value or {})
    return {key: pin[key] for key in ("git_commit", "files") if key in pin}


def _load_task_profile(name: str) -> dict[str, object]:
    """Load a package-owned, immutable task selection by its stable ID."""
    if not isinstance(name, str) or name not in _TASK_PROFILES:
        raise ValueError("WildClaw task_profile is unsupported")
    path = Path(__file__).resolve().parents[1] / "eval" / _TASK_PROFILES[name]
    raw_bytes = path.read_bytes()
    try:
        raw = json.loads(raw_bytes)
    except json.JSONDecodeError as error:
        raise ValueError("WildClaw task profile is not valid JSON") from error
    if not isinstance(raw, Mapping) or raw.get("schema_version") != TASK_PROFILE_SCHEMA:
        raise ValueError("WildClaw task profile has an unsupported schema")
    if raw.get("profile_id") != name:
        raise ValueError("WildClaw task profile id differs from its configured ID")
    selection_scope = raw.get("selection_scope")
    if selection_scope not in _TASK_SELECTION_SCOPES:
        raise ValueError("WildClaw task profile has an unsupported selection_scope")
    upstream = raw.get("upstream")
    if not isinstance(upstream, Mapping) or not isinstance(upstream.get("git_commit"), str):
        raise ValueError("WildClaw task profile lacks its upstream commit")
    selection = raw.get("selection")
    if not isinstance(selection, list) or not selection:
        raise ValueError("WildClaw task profile has no task selection")
    paths: list[str] = []
    domains: dict[str, int] = {}
    for item in selection:
        if not isinstance(item, Mapping):
            raise ValueError("WildClaw task profile selection entries must be objects")
        domain, task_path = item.get("domain"), item.get("task_path")
        if (not isinstance(domain, str) or not isinstance(task_path, str)
                or not _TASK_PATH.fullmatch(task_path)
                or not task_path.startswith("tasks/" + domain + "/")):
            raise ValueError("WildClaw task profile has an invalid task path")
        paths.append(task_path)
        domains[domain] = domains.get(domain, 0) + 1
    if len(paths) != len(set(paths)):
        raise ValueError("WildClaw task profile repeats a task")
    coverage = raw.get("coverage")
    if not isinstance(coverage, Mapping):
        raise ValueError("WildClaw task profile lacks coverage metadata")
    task_count, domain_counts = coverage.get("task_count"), coverage.get("domain_counts")
    if type(task_count) is not int or task_count <= 0:
        raise ValueError("WildClaw task profile has an invalid coverage task_count")
    if not isinstance(domain_counts, Mapping) or not domain_counts:
        raise ValueError("WildClaw task profile has invalid coverage domain_counts")
    expected_domains: dict[str, int] = {}
    for domain, count in domain_counts.items():
        if not isinstance(domain, str) or not domain or type(count) is not int or count <= 0:
            raise ValueError("WildClaw task profile has invalid coverage domain_counts")
        expected_domains[domain] = count
    if len(paths) != task_count or domains != expected_domains:
        raise ValueError("WildClaw task profile selection differs from its coverage metadata")
    dataset_revision = upstream.get("dataset_revision")
    if dataset_revision is not None and not isinstance(dataset_revision, str):
        raise ValueError("WildClaw task profile has an invalid dataset revision")
    return {"id": name, "task_paths": tuple(paths), "upstream_git_commit": upstream["git_commit"],
            "upstream_dataset_revision": dataset_revision, "selection_scope": selection_scope,
            "coverage": {"task_count": task_count, "domain_counts": expected_domains},
            "sha256": hashlib.sha256(raw_bytes).hexdigest()}


def _validate_profile_source_coverage(profile: Mapping[str, object], source_root: str | Path) -> None:
    """Require an all-upstream profile to name precisely the pinned source tasks."""
    if profile.get("selection_scope") != "all_upstream_tasks":
        return
    source = Path(source_root).resolve()
    task_root = source / "tasks"
    if not task_root.is_dir():
        raise ValueError("WildClaw source lacks tasks/")
    source_paths: set[str] = set()
    for path in task_root.rglob("*.md"):
        if not path.is_file():
            continue
        relative = path.relative_to(source).as_posix()
        if relative == "tasks/task0_template.md":
            continue
        if not _TASK_PATH.fullmatch(relative):
            raise ValueError("WildClaw source has an unsupported task markdown path")
        source_paths.add(relative)
    if source_paths != set(profile["task_paths"]):
        raise ValueError("WildClaw all_upstream_tasks profile differs from pinned source tasks")


def container_device_config(container_compute, container_unit, *, cpu: float, mem_gb: float):
    """Validate the evaluator's own container device: ``{backend, options}`` plus its lease shape."""
    if (not isinstance(container_compute, Mapping) or not isinstance(container_compute.get("backend"), str)
            or not isinstance(container_compute.get("options", {}), Mapping)):
        raise ValueError("WildClaw container_compute must name the container device: {backend, options}")
    unit = dict(container_unit or {})
    if (set(unit) - {"image", "cpu", "mem_gb", "wall_s", "ready_timeout_s", "max_leases"}
            or not isinstance(unit.get("image"), str)):
        raise ValueError("WildClaw container_unit takes image, cpu, mem_gb, wall_s, ready_timeout_s, max_leases")
    # A container-device lease is held for one whole evaluation; <=4 CPU unless the task asks for more.
    unit = {"cpu": 4, "mem_gb": 16, "wall_s": 6 * 3600, "ready_timeout_s": 3600, "max_leases": 64, **unit}
    for name in ("cpu", "mem_gb", "wall_s", "ready_timeout_s", "max_leases"):
        if isinstance(unit[name], bool) or not isinstance(unit[name], (int, float)) or unit[name] <= 0:
            raise ValueError("WildClaw container_unit." + name + " must be positive")
    if cpu > unit["cpu"] or mem_gb > unit["mem_gb"]:
        raise ValueError("WildClaw task containers must fit inside container_unit")
    return ({"backend": container_compute["backend"], "options": dict(container_compute.get("options", {}))}, unit)


#: What one task costs a lease beyond its own deadline: copying the task
#: workspace in and the changed tree out. The warmup and the checker have
#: their own configured bounds and are counted from those.
TASK_OVERHEAD_S = 120
#: What a lease costs before and after its tasks: the nested daemon coming up,
#: the evaluated image loading, and the release.
LEASE_SETUP_S = 1800


@contextmanager
def container_lease(container_host, unit: Mapping[str, object], *, label: str = "wildclaw"):
    """One lease on the container device and its nested-container handle, released whatever happens."""
    from multivac_rsi.compute.containers import LeaseContainers
    from multivac_rsi.compute.lease import LeaseSpec, Role
    from multivac_rsi.compute.readiness import wait_compute_ready

    if container_host is None:
        raise RuntimeError("WildClaw scorer has no container device bound")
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
def container_leases(container_host, unit: Mapping[str, object], *, count: int, label: str = "wildclaw"):
    """``count`` leases on the container device, every one released whatever happens.

    Concurrency is more units of the same shape rather than a bigger unit: one
    task holds its own target container and its own verifier container, and the
    device's CPU and memory bounds are per unit, so N tasks at once is N units.

    The leases are requested one after another, so N of them wait N times in
    the worst case; that is paid once a round rather than once a task. If one
    cannot be acquired, the stack releases the ones already held -- a round
    that cannot have its units does not run on some of them, because an
    aggregate over part of the task set is a different quantity wearing the
    same name.
    """
    if type(count) is not int or count < 1:
        raise ValueError("WildClaw concurrency must be a positive integer")
    with ExitStack() as stack:
        yield [stack.enter_context(container_lease(container_host, unit, label=label + "-" + str(index + 1)))
               for index in range(count)]


#: What a lease must have left over its worst case. A wall equal to the worst
#: case leaves the round's last task nothing: the lease ends while that task
#: runs, and the round loses it. The margin is checked here rather than in a
#: test, so a profile cannot be written without it.
LEASE_WALL_MARGIN_S = 3600


def task_wall_cost(task, *, settings) -> int:
    """The longest one task can hold a unit: its own deadline and every bound around it.

    Not one warmup bound per task. ``_run_warmup`` applies
    ``warmup_timeout_s`` to **every** warmup line the task declares, and
    ``_install_grader_dependencies`` applies it again to every pip line among
    them -- the same lines, by the same pattern and the same ``&`` exclusion
    the runner uses -- up to ``GRADER_DEPS_ATTEMPTS`` times with the backoffs
    between the attempts. The upstream set has tasks with five warmup lines
    and two pip installs: at the configured bounds that is over half an hour
    beyond the task's own deadline, where the first model of this counted five
    minutes. A requirement that models the runner wrongly is the thing it was
    written to prevent.

    It is an upper bound, not a prediction, and not every part of it is
    equally tight. The deadlines and the configured bounds are real ceilings
    the runner enforces. The retried pip line is the loosest: three attempts
    only happen when every failure is transient, since a settled pip answer
    or a timeout stops the retry at the first attempt. ``TASK_OVERHEAD_S`` is
    the one part that is not a ceiling at all -- it is a flat allowance for
    the workspace copies, which have no bound of their own.
    """
    warmup = tuple(getattr(task, "warmup", ()) or ())
    # The runner leaves a backgrounded install to the warmup line that started
    # it, so it is not retried and must not be counted as if it were.
    pip = [line for line in warmup
           if PIP_WARMUP.match(line) and not line.rstrip().endswith("&")]
    backoff = sum(GRADER_DEPS_BACKOFF_S[min(index, len(GRADER_DEPS_BACKOFF_S) - 1)]
                  for index in range(GRADER_DEPS_ATTEMPTS - 1))
    return int(min(task.timeout_seconds, settings.task_timeout_s)
               + len(warmup) * settings.warmup_timeout_s
               + len(pip) * (GRADER_DEPS_ATTEMPTS * settings.warmup_timeout_s + backoff)
               + settings.grader_timeout_s + TASK_OVERHEAD_S)


def lease_wall_requirement(tasks, *, settings, concurrency: int) -> tuple[int, int]:
    """The longest one lease can be busy, and how many tasks that share holds.

    Each task at its own worst case (``task_wall_cost``), because the lease
    has to outlast it: a lease that ends mid-round takes its tasks with it,
    and a round missing tasks is not the measurement the protocol describes.
    The full WildClaw set declares 52,860 s of deadlines over 60 tasks and 77
    warmup lines with 28 checker installs among them, so one lease running
    them all needs over 30 h -- a 6 h lease loses the round somewhere around
    its ninth task, with nothing in the configuration saying so beforehand.
    """
    cost = [task_wall_cost(task, settings=settings) for task in tasks]
    shares = [cost[index::concurrency] for index in range(concurrency)]
    worst = max(range(len(shares)), key=lambda index: sum(shares[index]))
    return int(sum(shares[worst]) + LEASE_SETUP_S), len(shares[worst])


def assert_lease_wall_fits(tasks, *, settings, unit: Mapping[str, object], concurrency: int,
                           margin_s: int = LEASE_WALL_MARGIN_S) -> None:
    """Refuse at launch a profile whose worst case plus the margin does not fit its lease."""
    required, count = lease_wall_requirement(tasks, settings=settings, concurrency=concurrency)
    wall = int(unit["wall_s"])
    if required + margin_s > wall:
        raise ValueError(
            "WildClaw container_unit.wall_s %d s cannot hold this profile's worst case with its margin: "
            "%d of the %d tasks run on one of %d unit(s) and need %d s, plus %d s of margin (their "
            "declared deadlines, each capped at task_timeout_s %d, plus warmup_timeout_s %d for every "
            "warmup line and %d attempts of it for every pip line, grader_timeout_s %d and %d s of "
            "workspace copies per task, and %d s of lease setup). Raise container_unit.wall_s, raise "
            "concurrency, or measure a smaller task profile."
            % (wall, count, len(tasks), concurrency, required, margin_s, settings.task_timeout_s,
               settings.warmup_timeout_s, GRADER_DEPS_ATTEMPTS, settings.grader_timeout_s,
               TASK_OVERHEAD_S, LEASE_SETUP_S))


#: What one round may hold at once, as the user set it for this lane: four
#: task units of 8 CPU and 16 GiB each, about 32 CPU in all. The ceiling is
#: here, not in a test that pins today's value: a configuration asking for
#: eight units would otherwise be refused by nothing until the cluster
#: refused it.
MAX_CONCURRENT_UNITS = 4
MAX_UNIT_CPU = 8
MAX_UNIT_MEM_GB = 16


def concurrency_option(value: object) -> int:
    """How many task units a round runs at once, 1 for one at a time, at most four.

    Unlike the OSWorld evaluator, a shared-file endpoint is no reason to refuse
    more than one here: each unit gets its own lease, its own Host-shared mount
    and its own scoped endpoint on it, so there is one bridge per unit rather
    than one bridge for the round.
    """
    if value is None:
        return 1
    if type(value) is not int or value < 1:
        raise ValueError("WildClaw concurrency must be a positive integer: how many task units a "
                         "round runs at once, 1 for one at a time")
    if value > MAX_CONCURRENT_UNITS:
        raise ValueError("WildClaw concurrency is at most %d task units at once (%d CPU and %d GiB each, "
                         "about %d CPU in all)" % (MAX_CONCURRENT_UNITS, MAX_UNIT_CPU, MAX_UNIT_MEM_GB,
                                                   MAX_CONCURRENT_UNITS * MAX_UNIT_CPU))
    return value


def assert_round_fits_its_units(unit: Mapping[str, object], concurrency: int) -> None:
    """Refuse a round that would hold more of this cluster than the lane was given.

    Per unit, which is the half ``concurrency_option`` does not cover: it
    already refuses more than ``MAX_CONCURRENT_UNITS`` units, and with at most
    that many units of at most 8 CPU and 16 GiB the round's own total cannot
    pass 32 CPU or 64 GiB. So the round total needs no check of its own, and
    the ``concurrency`` check that stood here briefly could not be reached by
    any caller. A plugin that reads ``cpu`` and ``mem_gb`` from a
    configuration and hands them to the scheduler has to be the thing that
    refuses a unit over the lane's share.
    """
    if unit["cpu"] > MAX_UNIT_CPU or unit["mem_gb"] > MAX_UNIT_MEM_GB:
        raise ValueError("WildClaw container_unit is at most %d CPU and %d GiB; this one asks for %s CPU "
                         "and %s GiB" % (MAX_UNIT_CPU, MAX_UNIT_MEM_GB, unit["cpu"], unit["mem_gb"]))
    if concurrency > MAX_CONCURRENT_UNITS:  # pragma: no cover - concurrency_option refused it first
        raise ValueError("WildClaw round is at most %d task units at once" % MAX_CONCURRENT_UNITS)


def evaluate_in_parallel(units, candidate, tasks, *, evidence_dir):
    """Every task once, spread over the units, returned in the task set's own order.

    ``units`` are ``(runner, endpoint, judge)``: each has its own lease, its own
    containers and its own scoped endpoint. A share that raises fails the whole
    round, deliberately -- a round missing some of its tasks is not the
    measurement the protocol describes, and the aggregate over the tasks that
    happened to finish would be a different quantity under the same name.
    """
    units, tasks = list(units), list(tasks)
    if not units:
        raise ValueError("WildClaw round has no task unit to run on")

    def run(unit, share):
        runner, endpoint, judge = unit
        extra = {} if judge is None else {"judge": judge}
        return runner.evaluate(candidate, share, endpoint, evidence_dir=evidence_dir, **extra)

    if len(units) == 1 or len(tasks) <= 1:
        return list(run(units[0], tasks))
    shares = [tasks[index::len(units)] for index in range(len(units))]
    done: dict[str, object] = {}
    with ThreadPoolExecutor(max_workers=len(units)) as pool:
        busy = [(share, pool.submit(run, unit, share))
                for unit, share in zip(units, shares) if share]
        for share, future in busy:
            for task, result in zip(share, future.result()):
                done[task.id] = result
    missing = [task.id for task in tasks if task.id not in done]
    if missing:
        raise ValueError("WildClaw round is incomplete: no result for " + ", ".join(sorted(missing)))
    return [done[task.id] for task in tasks]


def create_container_backend(resolver, container_compute):
    """The device, created through the run's compute plugins and refused unless it offers containers."""
    from multivac_rsi.compute.devices import require_devices
    from multivac_rsi.compute.resolver import ComputeBackendResolver

    backend = (resolver or ComputeBackendResolver()).create(container_compute)
    caps = backend.capabilities()
    require_devices(("container",), getattr(caps, "devices", frozenset()),
                    where="WildClaw container_compute backend " + repr(caps.name))
    return backend


def bind_container_host(context, backend, unit, *, concurrency: int = 1):
    """An evaluator Host on the container device, charged to the run's accounting.

    Its own budget has to allow the units a round holds at once. It used to
    inherit the *run's* ``max_concurrent_leases``, which is 2 in every CUA
    profile: the third ``container_lease`` of a four-unit round met this
    Host's own gateway ceiling ("max concurrent leases (2) reached") and the
    round ended there. The concurrency the round was configured with is what
    decides it, and ``concurrency_option`` is what bounds that.
    """
    from dataclasses import replace

    from multivac_rsi.compute.lease import Role
    from multivac_rsi.host import Host

    at_once = max(1, int(concurrency))
    task = context.package.task_spec
    roles = dict(task.roles)
    roles[Role.WORKER] = replace(roles[Role.WORKER], devices=("container",))
    task = replace(task, roles=roles, budget=replace(
        task.budget, lease_count=max(int(unit["max_leases"]), at_once),
        max_concurrent_leases=max(at_once, task.budget.max_concurrent_leases)))
    return Host.create(task, backend, context.host.run_dir / "container_host", accounting_host=context.host)


def _judge_transport(judge, agent):
    """The checker's own budgeted transport: same proxy and delivery as the agent's, its own bound options."""
    if judge is None:
        return None
    from multivac_rsi.driver_transport import validate_transport

    judge = validate_transport(judge)
    if not judge or not judge.get("advertise_host") or judge.get("service_binding"):
        raise ValueError("WildClaw judge_driver_transport must be a metered external driver transport")
    if judge["advertise_host"] != agent["advertise_host"] or judge.get("delivery", "tcp") != agent.get("delivery", "tcp"):
        raise ValueError("WildClaw judge_driver_transport must share the agent transport's advertise_host and delivery")
    return dict(judge)


#: The judge driver fields that are part of the evaluator's identity.
JUDGE_DRIVER_PROTOCOL_KEYS = ("kind", "model", "timeout_s", "api_protocol", "output_limit_parameter",
                              "reasoning_allowance", "image_input")


def _judge_driver(judge_driver, judge_transport):
    """The checker's own model behind its own transport; None judges with the evaluated driver.

    WildClaw's graders are fixed clients written for a vision, non-reasoning
    judge (upstream defaults to a GPT model): they send screenshots and ask
    for small JSON answers. A run can name such a model here instead of
    judging with the target model it is evaluating.
    """
    if judge_driver is None:
        return None
    if judge_transport is None:
        raise ValueError("WildClaw judge_driver needs its own judge_driver_transport")
    from multivac_rsi.agent_driver import AgentDriverSpec

    spec = AgentDriverSpec(**dict(judge_driver))
    if spec.kind != "openai_compatible":
        raise ValueError("WildClaw judge_driver must be an openai_compatible driver")
    return spec.to_dict()


def judge_driver_protocol(judge_driver):
    return {key: judge_driver[key] for key in JUDGE_DRIVER_PROTOCOL_KEYS if key in judge_driver}


def runner_settings_and_driver(driver: Mapping[str, object], driver_transport: Mapping[str, object],
                               *, ambient_env_names: Sequence[str] = (), **options):
    """``(settings, driver, transport)`` for one WildClaw round, checked together.

    Both variants of this task run the same containers over the same tasks with
    the same runner, and only the candidate differs -- a harness tree in one, a
    weights directory served behind the target's model endpoint in the other.
    So the settings, the metered driver and the three checks that bind them
    live here rather than in either constructor:

    * the target's model is reached over an OpenAI-compatible protocol, because
      that is what the OpenClaw target speaks;
    * the transport is a metered external one, so no round can send the
      target's prompts anywhere the Host is not counting;
    * the proxy's advertised host and the runner's are the same host, which is
      the one thing a configuration can set twice and get wrong.

    A weights round passes its own ``base_url`` and ``model`` per unit at serve
    time (the served target does not exist when the configuration is written),
    so what this returns is the driver *shape* both variants share.
    """
    from multivac_rsi.agent_driver import AgentDriverSpec
    from multivac_rsi.driver_transport import validate_transport

    spec = AgentDriverSpec(**dict(driver))
    if spec.kind != "openai_compatible":
        raise ValueError("WildClaw OpenClaw evaluation needs an openai_compatible driver")
    transport = validate_transport(driver_transport)
    if not transport or not transport.get("advertise_host") or transport.get("service_binding"):
        raise ValueError("WildClaw OpenClaw evaluation needs a metered external driver transport")
    settings = RunnerSettings(proxy_transport=transport.get("delivery", "tcp"),
                              ambient_env_names=tuple(ambient_env_names), **options)
    if transport["advertise_host"] != settings.proxy_advertise_host:
        raise ValueError("WildClaw proxy_advertise_host must match driver_transport.advertise_host")
    return settings, spec.to_dict(), dict(transport)


class WildClawBenchScorer:
    """Host-only candidate runner: one container lease and one scoped proxy per eval.

    The target and verifier containers run nested in a lease on the
    evaluator's own container device (``compute.container.*``); this package
    never runs a container engine on the control host.
    """

    def __init__(self, host, *, source_root: str | Path, tasks: Sequence[TaskSpec], settings: RunnerSettings,
                 input_manifest: Mapping[str, object], driver: Mapping[str, object],
                 driver_transport: Mapping[str, object], forbidden_agent_root: str | Path | None = None,
                 runner_factory: Callable[..., WildClawOpenClawRunner] = WildClawOpenClawRunner,
                 container_host=None, container_unit: Mapping[str, object] | None = None,
                 judge_driver_transport: Mapping[str, object] | None = None,
                 judge_driver: Mapping[str, object] | None = None, concurrency: int = 1):
        self.host = host
        self.container_host = container_host
        self.container_unit = dict(container_unit or {})
        #: How many task units a round runs at once; see ``container_leases``.
        self.concurrency = concurrency_option(concurrency)
        self.source_root = Path(source_root).resolve()
        self.tasks = tuple(tasks)
        self.settings = settings
        self.input_manifest = dict(input_manifest)
        self.driver = dict(driver)
        self.driver_transport = dict(driver_transport)
        #: The checker's own scoped endpoint (judge/VLM calls); None shares the agent's.
        self.judge_driver_transport = dict(judge_driver_transport) if judge_driver_transport else None
        #: The checker's own model; None judges with ``driver``.
        self.judge_driver = dict(judge_driver) if judge_driver else None
        if self.judge_driver is not None and self.judge_driver_transport is None:
            raise ValueError("WildClaw judge_driver needs its own judge_driver_transport")
        self.forbidden_agent_root = (Path(forbidden_agent_root).resolve() if forbidden_agent_root is not None else None)
        self.runner_factory = runner_factory
        self.baseline_reference: Path | None = None

    def candidate_digest(self, path: str | Path) -> str:
        from multivac_rsi.monitor import payload_digest

        from .openclaw_harness import validate_openclaw_harness

        validate_openclaw_harness(path)
        # Evaluation receipts carry the broker's candidate identity, not the
        # ArtifactStore content hash.  Keep this helper in the same identity
        # domain so a frozen baseline receipt can be bound to its reference
        # workspace during a later candidate evaluation.
        return payload_digest(kind=CANDIDATE_KIND, answers={}, path=Path(path))

    def _assert_inputs_unchanged(self) -> None:
        actual = task_input_manifest(self.tasks, source_root=self.source_root)
        if actual != self.input_manifest:
            raise ValueError("WildClaw task source changed after the evaluator was prepared")

    @contextmanager
    def _session_driver(self, compute=None, lease=None):
        from multivac_rsi.agent_driver import AgentDriverSpec
        from multivac_rsi.driver_transport import budgeted_endpoint

        shared = {}
        if self.driver_transport.get("delivery") == "shared_file":
            # The lease's own Host-shared mount carries the bridge; nothing site-specific.
            shared = {"shared_root": compute.host_mount_path(lease),
                      "consumer_shared_root": compute.agent_mount_path(lease)}

        def proxy_endpoint(endpoint):
            return ProxyEndpoint(endpoint.base_url, endpoint.api_key, endpoint.model, endpoint.scope_id,
                                 operation=endpoint.operation, transport=endpoint.delivery,
                                 bridge_root=endpoint.bridge_root)

        spec = AgentDriverSpec(**self.driver)
        with ExitStack() as stack:
            agent = stack.enter_context(budgeted_endpoint(self.host, spec, self.driver_transport,
                                                          purpose=ADAPTER, **shared))
            judge = None
            if self.judge_driver_transport is not None:
                judge_spec = AgentDriverSpec(**self.judge_driver) if self.judge_driver is not None else spec
                judge = proxy_endpoint(stack.enter_context(budgeted_endpoint(
                    self.host, judge_spec, self.judge_driver_transport, purpose=ADAPTER + "_judge", **shared)))
            yield proxy_endpoint(agent), judge

    def __call__(self, candidate: str | Path, *, baseline: bool, run_dir: str | Path) -> list[TaskResult]:
        candidate = Path(candidate).resolve()
        self.candidate_digest(candidate)
        if baseline:
            if self.baseline_reference is None or candidate != self.baseline_reference.resolve():
                raise ValueError("baseline must be the Host-bound OpenClaw target-harness reference")
        elif self.forbidden_agent_root is not None and candidate.is_relative_to(self.forbidden_agent_root):
            raise ValueError("score the Host-frozen candidate, never the live Agent tree")
        self._assert_inputs_unchanged()
        with ExitStack() as stack:
            # Every unit is a lease of its own with its own containers and its
            # own scoped endpoint on that lease's mount. All of them are held
            # before any task starts, so a round either has the units it was
            # configured with or does not run.
            units = []
            for compute, lease, boxes in stack.enter_context(
                    container_leases(self.container_host, self.container_unit, count=self.concurrency)):
                endpoint, judge = stack.enter_context(self._session_driver(compute, lease))
                units.append((self.runner_factory(self.settings, source_root=self.source_root, containers=boxes),
                              endpoint, judge))
            return evaluate_in_parallel(units, candidate, self.tasks, evidence_dir=Path(run_dir))


class WildClawBenchAdapter:
    """EvaluationAdapter bridge: workspace -> aggregate WildClaw metrics."""

    name = ADAPTER

    def __init__(self, scorer: WildClawBenchScorer, *, fingerprint: str, split: str,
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
                                         expected_model=_bound_reference_digest(self.scorer))

    def _baseline_receipt(self) -> Mapping[str, object]:
        """The reference round's own receipt, checked to be this protocol's."""
        if self.baseline_receipt_path is None or not self.baseline_receipt_path.is_file():
            raise ValueError("WildClaw candidate evaluation requires a completed baseline receipt")
        return self._checked_reference(
            json.loads(self.baseline_receipt_path.read_text(encoding="utf-8")), "baseline receipt")

    def _paired_round(self, context: Mapping[str, object]):
        """The reference measurement this one is paired with, as (round dir, receipt)."""
        return paired_reference_round(context, fingerprint=self.fingerprint,
                                      expected_model=_bound_reference_digest(self.scorer))

    def _baseline_score(self) -> float:
        baseline = self._baseline_receipt()
        try:
            value = float(baseline["metrics"]["overall_score"])
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError("WildClaw baseline receipt has no overall_score") from error
        return value

    _baseline_round_dir = staticmethod(baseline_round_dir)

    def score(self, candidate: object, target: Mapping[str, object], *, run_dir: Path):
        from multivac_rsi.adapters import EvaluationReceipt

        if target.get("split") != self.split:
            raise ValueError("configured WildClaw split differs from the bound task set")
        context = target.get("execution_context", {})
        if not isinstance(context, Mapping):
            raise ValueError("WildClaw evaluation execution context must be an object")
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
                raise ValueError("WildClaw baseline receipt has no overall_score") from error
            metrics["overall_score_gain"] = metrics["overall_score"] - baseline_score
            metrics[PAIRED_GAIN], paired_tasks = checked_paired_scored_gain(
                results, self._baseline_round_dir(baseline) if round_dir is None else round_dir,
                where="paired comparison")
        receipt = EvaluationReceipt(
            self.name,
            self.fingerprint,
            str(context.get("candidate_sha256") or self.scorer.candidate_digest(candidate_path)),
            metrics,
            str(Path(run_dir) / "receipt.json"),
            {
                "tasks": len(results),
                "scored_tasks": sum(result.scored for result in results),
                "agent_errors": sum(result.error is not None for result in results),
                "purpose": "reference" if reference else "candidate",
                "split": self.split,
                **({} if paired_tasks is None else {"paired_scored_tasks": paired_tasks}),
                "outcomes": task_outcomes(results),
            },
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


def register_wildclawbench_evaluation(registry, *, scorer: WildClawBenchScorer, fingerprint: str, split: str,
                                      baseline_receipt_path: Path) -> str:
    """Register the package-local adapter and its asynchronous backend."""
    from multivac_rsi.evaluation_backend import EvaluationCapabilities, ThreadedEvaluationBackend

    allowed_metrics = {"overall_score", "overall_score_gain", PAIRED_GAIN, "scored_task_rate", "agent_error_rate"}

    def adapter(target):
        if target.get("adapter") != ADAPTER:
            raise ValueError("configured WildClaw adapter differs from the bound evaluator")
        if target.get("candidate_kind") != CANDIDATE_KIND:
            raise ValueError("configured WildClaw candidate kind differs from the bound evaluator")
        if target.get("split") != split:
            raise ValueError("configured WildClaw split differs from the bound task set")
        if target.get("evaluator_runtime", {}).get("fingerprint") != fingerprint:
            raise ValueError("WildClaw evaluator fingerprint differs from the bound protocol")
        if any(metric.get("id") not in allowed_metrics for metric in target.get("metrics", ())):
            raise ValueError("unsupported WildClaw metric")
        return WildClawBenchAdapter(scorer, fingerprint=fingerprint, split=split,
                                    baseline_receipt_path=baseline_receipt_path)

    def backend(target):
        adapter(target)
        return ThreadedEvaluationBackend(adapter, EvaluationCapabilities(
            name=ADAPTER, modalities=frozenset({"agent"}), candidate_kinds=frozenset({CANDIDATE_KIND}),
        ))

    registry.register("evaluation", ADAPTER, adapter)
    registry.register("evaluation_backend", ADAPTER, backend)
    return fingerprint


class WildClawBenchEvaluation:
    """Configured task-evaluation plugin carried by this task package."""

    #: This evaluation's promotion metric pairs the two arms task by task, so
    #: the final protocol measures one reference before the candidate in every
    #: repeat and tells the candidate's measurement which reference round is
    #: its pair.
    paired_reference_required = True

    def __init__(self, *, source: str, split: str, image: str, proxy_advertise_host: str,
                 driver: Mapping[str, object], driver_transport: Mapping[str, object],
                 task_paths: Sequence[str] = (), task_profile: str | None = None,
                 target_runtime: str = TARGET_RUNTIME,
                 container_compute: Mapping[str, object] | None = None,
                 container_unit: Mapping[str, object] | None = None,
                 cpu: float = 2.0, mem_gb: int = 8, pids_limit: int = 512,
                 gateway_port: int = 18789, gateway_ready_s: float = 2.0, task_timeout_s: int = 900,
                 model_timeout_s: int = 120, model_max_tokens: int = 8192,
                 grader_timeout_s: int = 180, warmup_timeout_s: int = 300, driver_relay_port: int = 18790,
                 input_max_bytes: int = 8 << 30, output_max_bytes: int = 256 << 20,
                 network: str = "open", verifier_network: str = "open", grade_on_agent_error: bool = False,
                 ambient_env_names: Sequence[str] = (), egress: Mapping[str, object] | None = None,
                 judge_driver_transport: Mapping[str, object] | None = None,
                 judge_driver: Mapping[str, object] | None = None, concurrency: object = None):
        if not isinstance(source, str) or not source.strip() or "/" in source:
            raise ValueError("WildClaw source must name one configured source")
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
            raise ValueError("WildClawBench OpenClaw evaluator supports only target_runtime=openclaw")
        settings, spec_dict, transport = runner_settings_and_driver(
            driver, driver_transport, image=image, proxy_advertise_host=proxy_advertise_host,
            cpu=cpu, mem_gb=mem_gb, pids_limit=pids_limit, gateway_port=gateway_port,
            gateway_ready_s=gateway_ready_s, task_timeout_s=task_timeout_s,
            model_timeout_s=model_timeout_s, model_max_tokens=model_max_tokens,
            grader_timeout_s=grader_timeout_s, warmup_timeout_s=warmup_timeout_s,
            driver_relay_port=driver_relay_port, input_max_bytes=input_max_bytes,
            output_max_bytes=output_max_bytes, network=network, verifier_network=verifier_network,
            grade_on_agent_error=grade_on_agent_error, ambient_env_names=ambient_env_names,
            egress=egress)
        self.container_compute, self.container_unit = container_device_config(container_compute, container_unit,
                                                                              cpu=cpu, mem_gb=mem_gb)
        #: How many task units a round runs at once. Part of the protocol: a
        #: round of four units is not the round of one that measured the
        #: reference, so the fingerprint carries it.
        self.concurrency = concurrency_option(concurrency)
        assert_round_fits_its_units(self.container_unit, self.concurrency)
        self.resolver = None
        self.container_backend = None
        self.container_host = None
        self.source_name, self.task_paths, self.split = source, tuple(task_paths), split
        self.task_profile = profile
        self.target_runtime = target_runtime
        self.settings = settings
        self.driver, self.driver_transport = spec_dict, dict(transport)
        self.judge_driver_transport = _judge_transport(judge_driver_transport, transport)
        self.judge_driver = _judge_driver(judge_driver, self.judge_driver_transport)
        self.tasks: tuple[TaskSpec, ...] = ()
        self.source_root: Path | None = None
        self.input_manifest: Mapping[str, object] = {}
        self.fingerprint = ""
        self.scorer: WildClawBenchScorer | None = None

    def required_gpu_leases(self):
        """The leases one round of this evaluation holds at once, for launch readiness.

        Zero GPUs each, and every one still counts against the run's
        ``max_concurrent_leases`` (``launch_readiness.check_lease_demand``).
        Before this, a profile with ``concurrency: 4`` and a run budget of 2
        passed every launch check and then lost its third unit at run time.
        """
        return [{"gpu": 0, "role": "heval", "label": "container task unit %d" % index}
                for index in range(1, self.concurrency + 1)]

    def configure_compute(self, resolver):
        self.resolver = resolver

    def prepare(self, context):
        from multivac_rsi.agent_cpu import assert_image_digest_pinned

        # Refused here, before any source, proxy or lease exists.
        self.container_backend = create_container_backend(self.resolver, self.container_compute)

        self.settings = RunnerSettings(**{**self.settings.__dict__, "image": assert_image_digest_pinned(self.settings.image)})
        source = Path(context.sources[self.source_name]).resolve()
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
        self.source_root, self.tasks = source, tuple(tasks)
        self._assert_lease_wall_fits()
        self.input_manifest = task_input_manifest(self.tasks, source_root=source)
        evaluation = context.package.host.run_intent.evaluation
        baseline = evaluation.get("baseline", {})
        if baseline.get("reference_id") != "generation_harness":
            raise ValueError("WildClaw evaluation requires the generation_harness baseline")
        protocol = {
            "source": _safe_source_pin(context.source_pins.get(self.source_name)),
            "target_runtime": self.target_runtime,
            "split": self.split,
            "task_paths": list(self.task_paths),
            **({"task_profile": {key: self.task_profile[key] for key in
                                  ("id", "sha256", "upstream_git_commit", "upstream_dataset_revision")}}
               if self.task_profile is not None else {}),
            "input_manifest": self.input_manifest,
            "concurrency": self.concurrency,
            "runner": self.settings.protocol(),
            "driver": {key: self.driver[key] for key in ("kind", "model", "timeout_s", "api_protocol",
                                                           "output_limit_parameter", "reasoning_allowance")
                       if key in self.driver},
            "driver_transport": {key: self.driver_transport[key] for key in
                                 ("kind", "bounds_plugin", "options", "advertise_host") if key in self.driver_transport},
            **({"judge_driver_transport": {key: self.judge_driver_transport[key] for key in
                                           ("kind", "bounds_plugin", "options", "advertise_host")
                                           if key in self.judge_driver_transport}}
               if self.judge_driver_transport is not None else {}),
            **({"judge_driver": judge_driver_protocol(self.judge_driver)} if self.judge_driver is not None else {}),
        }
        self.fingerprint = evaluator_fingerprint(protocol)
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
            "evaluator_runtime": {"image": self.settings.image, "fingerprint": self.fingerprint,
                                  "target_runtime": self.target_runtime,
                                  **({"task_profile": self.task_profile["id"]}
                                     if self.task_profile is not None else {})},
            "baseline": {"required": True, "reference_id": "generation_harness",
                         "comparison": "generation_harness", "metric": "overall_score"},
        }

    def _assert_lease_wall_fits(self) -> None:
        assert_lease_wall_fits(self.tasks, settings=self.settings, unit=self.container_unit,
                               concurrency=self.concurrency)

    def freeze(self, context):
        if self.source_root is None:
            raise RuntimeError("WildClaw evaluator has not prepared its source")
        private = Path(context.private_dir)
        (private / "wildclawbench_protocol.json").write_text(json.dumps({
            "fingerprint": self.fingerprint,
            "task_paths": self.task_paths,
            "input_manifest": self.input_manifest,
            "task_profile": self.task_profile,
        }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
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
        return {"candidate_kind": CANDIDATE_KIND, "generation_reference": "generation_harness",
                "target_runtime": self.target_runtime, "task_profile": self.task_profile,
                "task_count": len(self.tasks), "concurrency": self.concurrency}

    def bind(self, context, registry, workspace):
        if self.source_root is None or not self.fingerprint:
            raise RuntimeError("WildClaw evaluator was not prepared")
        self.container_host = bind_container_host(context, self.container_backend, self.container_unit,
                                                   concurrency=self.concurrency)
        self.scorer = WildClawBenchScorer(context.host, source_root=self.source_root, tasks=self.tasks,
                                          settings=self.settings, input_manifest=self.input_manifest,
                                          driver=self.driver, driver_transport=self.driver_transport,
                                          forbidden_agent_root=workspace, container_host=self.container_host,
                                          container_unit=self.container_unit,
                                          judge_driver_transport=self.judge_driver_transport,
                                          judge_driver=self.judge_driver, concurrency=self.concurrency)
        register_wildclawbench_evaluation(registry, scorer=self.scorer, fingerprint=self.fingerprint, split=self.split,
                                          baseline_receipt_path=context.host.run_dir / "heval/baseline_receipt.json")

    def reference_bound(self, reference_id, path):
        if reference_id != "generation_harness":
            raise ValueError("unexpected WildClaw reference id")
        if self.scorer is None:
            raise RuntimeError("WildClaw scorer is not bound")
        self.scorer.baseline_reference = Path(path)

    def candidate_digest(self, path):
        from multivac_rsi.monitor import payload_digest

        from .openclaw_harness import validate_openclaw_harness

        validate_openclaw_harness(path)
        return payload_digest(kind=CANDIDATE_KIND, answers={}, path=Path(path))

    def close(self, context):
        if self.container_host is not None:
            self.container_host.close()


__all__ = [
    "LEASE_WALL_MARGIN_S", "MAX_CONCURRENT_UNITS", "MAX_UNIT_CPU", "MAX_UNIT_MEM_GB",
    "assert_round_fits_its_units", "checked_paired_scored_gain", "task_wall_cost",
    "assert_lease_wall_fits", "baseline_round_dir", "checked_reference_receipt", "concurrency_option",
    "container_lease", "container_leases", "evaluate_in_parallel", "lease_wall_requirement",
    "paired_reference_round",
    "ADAPTER", "CANDIDATE_KIND", "WildClawBenchAdapter", "WildClawBenchEvaluation", "WildClawBenchScorer",
    "TARGET_RUNTIME", "TASK_PROFILE_SCHEMA", "_load_task_profile", "_validate_profile_source_coverage",
    "bind_container_host", "container_device_config", "create_container_backend",
    "evaluator_fingerprint", "register_wildclawbench_evaluation", "runner_settings_and_driver",
]
