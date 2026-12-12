"""Package-local RSI evaluation for WildClawBench's OpenClaw target harness."""
from __future__ import annotations

from contextlib import ExitStack, contextmanager
from dataclasses import asdict
import hashlib
import inspect
import json
from pathlib import Path
import re
from typing import Callable, Mapping, Sequence

import multivac_rsi  # noqa: F401  -- activates plugins/*/src on sys.path

from multivac_rsi_evals_harness_support import agentic_eval_base as _agentic_eval_base
from multivac_rsi_evals_harness_support import paired_scoring as _paired_scoring
from multivac_rsi_evals_harness_support import unit_pool as _unit_pool
from multivac_rsi_evals_harness_support.agentic_eval_base import served_session_driver
from multivac_rsi_evals_harness_support.paired_scoring import PAIRED_GAIN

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
    "gate_n1_v1": "profile_gate_n1_v1.json",
}
_TASK_PATH = re.compile(r"tasks/[0-9][0-9]_[A-Za-z_]+/[A-Za-z0-9_.-]+\.md\Z")
_TASK_SELECTION_SCOPES = frozenset({"fixed", "all_upstream_tasks"})
_SUBJECT = "WildClaw"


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
        "multivac_rsi_evals_harness_support/unit_pool.py": _sha256(Path(_unit_pool.__file__)),
        "multivac_rsi_evals_harness_support/paired_scoring.py": _sha256(Path(_paired_scoring.__file__)),
        "multivac_rsi_evals_harness_support/agentic_eval_base.py": _sha256(Path(_agentic_eval_base.__file__)),
        "multivac_rsi/driver_file_bridge.py": _sha256(Path(driver_file_bridge.__file__)),
        "multivac_rsi/compute/containers.py": _sha256(Path(containers.__file__)),
        "multivac_rsi/compute/egress.py": _sha256(Path(egress.__file__)),
    }
    manifest = {"sources": sources, "protocol": dict(protocol)}
    encoded = json.dumps(manifest, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return "wildclawbench-openclaw@sha256:" + hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def task_outcome(result: TaskResult) -> str:
    """One task's outcome class (``multivac_rsi.outcome_classes``), in this package's own words."""
    return _paired_scoring.task_outcome(
        result, require_allowed_error_when_scored=False,
        force_error_prefixes=(NO_MODEL_ANSWER,), timeout_attr="agent_timed_out",
    )


TASK_RECORD_FILE = "result.json"


def round_task_scores(round_dir: str | Path) -> dict[str, tuple[float, bool]]:
    """Each task's score and whether it was scored, from one round's own records."""
    return _paired_scoring.round_task_scores(
        round_dir, record_file=TASK_RECORD_FILE, score_field="overall_score",
        subject=_SUBJECT, error_label="parent",
    )


def _bound_reference_digest(scorer) -> str | None:
    reference = getattr(scorer, "baseline_reference", None)
    return None if reference is None else scorer.candidate_digest(reference)


def checked_reference_receipt(receipt: Mapping[str, object], *, fingerprint: str, what: str,
                              expected_model: str | None = None) -> Mapping[str, object]:
    """A reference round's receipt, checked to be this protocol's and this reference's."""
    return _paired_scoring.checked_reference_receipt(
        receipt, fingerprint=fingerprint, what=what, expected_model=expected_model,
        subject=_SUBJECT, reference_label="reference workspace",
    )


def paired_reference_round(context: Mapping[str, object], *, fingerprint: str,
                           expected_model: str | None = None):
    """The reference measurement this one is paired with, as (round dir, receipt)."""
    return _paired_scoring.paired_reference_round(
        context, fingerprint=fingerprint, expected_model=expected_model,
        subject=_SUBJECT, reference_label="reference workspace",
    )


def baseline_round_dir(baseline: Mapping[str, object]) -> Path:
    """Where the reference round left its per-task records, from its receipt."""
    return _paired_scoring.baseline_round_dir(baseline, subject=_SUBJECT)


def paired_scored_gain(results: Sequence[TaskResult], reference_dir: str | Path) -> tuple[float, int]:
    """The mean gain over the tasks both arms scored, and how many those are."""
    return _paired_scoring.paired_scored_gain(
        results, reference_dir, score_attr="overall_score", record_file=TASK_RECORD_FILE,
        score_field="overall_score", subject=_SUBJECT, error_label="parent",
    )


def checked_paired_scored_gain(results: Sequence[TaskResult], reference_dir: str | Path,
                               *, where: str) -> tuple[float, int]:
    """The paired gain, or a refusal when the two arms share no scored task."""
    return _paired_scoring.checked_paired_scored_gain(
        results, reference_dir, where=where, score_attr="overall_score", record_file=TASK_RECORD_FILE,
        score_field="overall_score", subject=_SUBJECT, error_label="parent",
    )


def task_outcomes(results: Sequence[TaskResult]) -> dict[str, object]:
    """The receipt's outcome record: classes per task and ``overall_score`` over the scored ones."""
    return _paired_scoring.task_outcomes(
        results, outcome_fn=task_outcome, key_fn=lambda _index, r: r.task_id,
        score_attr="overall_score", metric="overall_score",
        duplicate_error="WildClaw task ids must be unique within one evaluation",
    )


def _safe_source_pin(value: Mapping[str, object] | None) -> dict[str, object]:
    pin = dict(value or {})
    return {key: pin[key] for key in ("git_commit", "files") if key in pin}


def _validate_task_profile_name(name: str) -> None:
    """Validate a WildClaw task profile identifier without touching disk."""
    if not isinstance(name, str) or name not in _TASK_PROFILES:
        raise ValueError("WildClaw task_profile is unsupported")


def _load_task_profile(name: str, *, package_root: str | Path) -> dict[str, object]:
    """Load a package-owned, immutable task selection by its stable ID."""
    _validate_task_profile_name(name)
    path = Path(package_root) / "eval" / _TASK_PROFILES[name]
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
    required_assets: dict[str, tuple[str, ...]] = {}
    for item in selection:
        assets = item.get("required_assets")
        if assets is None:
            continue
        if (not isinstance(assets, list)
                or any(not isinstance(rel, str) or not rel or rel.startswith("/") or ".." in Path(rel).parts
                       or "\\" in rel for rel in assets)):
            raise ValueError("WildClaw task profile has invalid required_assets")
        required_assets[item["task_path"]] = tuple(assets)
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
            **({"required_assets": required_assets} if required_assets else {}),
            "sha256": hashlib.sha256(raw_bytes).hexdigest()}

_PREPARE_VAR_DIR = re.compile(r'^([A-Z0-9_]+)="?(workspace/[^"\s]+)"?\s*$')
_PREPARE_FILE_CHECK = re.compile(r'\[\s*!\s*-f\s*"\$([A-Z0-9_]+)/([^"]+)"\s*\]')
_PREPARE_DOT_GIT_DIR = re.compile(r'^\s*(workspace/[^\s\\]+/exec/[^\s\\]+)\s*\\?\s*$')
_PROMPT_SECTION = re.compile(r"^##\s+Prompt\s*$(.*?)(?=^##\s+|\Z)", re.MULTILINE | re.DOTALL)
_WORKSPACE_SECTION = re.compile(r"^##\s+Workspace Path\s*$(.*?)(?=^##\s+|\Z)", re.MULTILINE | re.DOTALL)
_WORKSPACE_REF = re.compile(r"/tmp_workspace/([A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)*)")
_REQUIRED_INPUT_EXTS = frozenset({".pt", ".pth", ".ckpt", ".safetensors", ".onnx"})
_REQUIRED_INPUT_VIDEOS = frozenset({"first_half.mp4", "recording.mp4", "video.mp4"})


def _prepared_script_targets(source: Path) -> tuple[dict[str, set[str]], dict[str, set[str]]]:
    """Parse required prepared file/dir targets from upstream ``script/prepare.sh`` if present."""
    prepare_sh = source / "script/prepare.sh"
    if not prepare_sh.is_file():
        return {}, {}
    text = prepare_sh.read_text(encoding="utf-8", errors="replace")
    var_dirs: dict[str, str] = {}
    required_files: dict[str, set[str]] = {}
    required_dirs: dict[str, set[str]] = {}
    in_dot_git = False
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if "dot_git.tar.gz" in line and line.startswith("#"):
            in_dot_git = True
        elif in_dot_git and line.startswith("done"):
            in_dot_git = False
        match_var = _PREPARE_VAR_DIR.match(line)
        if match_var:
            var_dirs[match_var.group(1)] = match_var.group(2).rstrip("/")
            continue
        match_file = _PREPARE_FILE_CHECK.search(line)
        if match_file:
            base = var_dirs.get(match_file.group(1))
            if base and "/exec" in base:
                exec_prefix, _, tail = base.partition("/exec")
                exec_key = exec_prefix + "/exec"
                rel = (tail.lstrip("/") + "/" + match_file.group(2)).lstrip("/")
                required_files.setdefault(exec_key, set()).add(rel)
            continue
        if in_dot_git:
            match_git = _PREPARE_DOT_GIT_DIR.match(raw_line)
            if match_git:
                target = match_git.group(1).rstrip("/")
                exec_prefix, _, tail = target.partition("/exec/")
                exec_key = exec_prefix + "/exec"
                rel = (tail.lstrip("/") + "/.git").lstrip("/")
                required_dirs.setdefault(exec_key, set()).add(rel)
    return required_files, required_dirs


def _prompt_required_assets(task_text: str) -> set[str]:
    match = _PROMPT_SECTION.search(task_text)
    if not match:
        return set()
    required: set[str] = set()
    for rel in _WORKSPACE_REF.findall(match.group(1)):
        cleaned = rel.rstrip(".,;:)")
        if not cleaned or cleaned.startswith(("results/", "output/")):
            continue
        name = Path(cleaned).name
        if name in {"output.mp4", "highlights.mp4"}:
            continue
        if Path(cleaned).suffix.lower() in _REQUIRED_INPUT_EXTS or name in _REQUIRED_INPUT_VIDEOS:
            required.add(cleaned)
    return required


def _task_exec_relative(task_text: str) -> str | None:
    match = _WORKSPACE_SECTION.search(task_text)
    if not match:
        return None
    body = match.group(1).strip()
    if body.startswith("```"):
        lines = body.splitlines()
        body = "\n".join(lines[1:-1] if len(lines) >= 2 and lines[-1].strip().startswith("```") else lines[1:]).strip()
    rel = body.strip().strip("/")
    return (rel + "/exec") if rel else None


def _validate_profile_required_assets(profile: Mapping[str, object], source: Path) -> None:
    """Verify selected tasks have required non-empty workspace assets staged under ``exec/``."""
    prepared_files, prepared_dirs = _prepared_script_targets(source)
    explicit_assets = profile.get("required_assets")
    explicit_map = explicit_assets if isinstance(explicit_assets, Mapping) else {}
    require_exec_dir = profile.get("selection_scope") != "all_upstream_tasks"
    missing: list[str] = []
    for relative in profile["task_paths"]:
        task_path = source / relative
        if not task_path.is_file():
            missing.append(f"{relative}: task markdown missing")
            continue
        task_text = task_path.read_text(encoding="utf-8", errors="replace")
        exec_rel = _task_exec_relative(task_text)
        if exec_rel is None:
            continue
        exec_dir = (source / exec_rel).resolve()
        if not exec_dir.is_relative_to(source.resolve()):
            raise ValueError("WildClaw task workspace escapes source: " + relative)
        if not exec_dir.is_dir():
            if require_exec_dir:
                missing.append(f"{relative}: missing exec directory {exec_rel}")
            continue
        flagged_dirs: set[str] = set()
        for archive in sorted(exec_dir.rglob("dot_git.tar.gz")):
            if not (archive.parent / ".git").is_dir():
                rel_arch = archive.relative_to(exec_dir).as_posix()
                rel_git = (archive.parent / ".git").relative_to(exec_dir).as_posix()
                flagged_dirs.add(rel_git)
                missing.append(f"{relative}: unextracted archive {exec_rel}/{rel_arch} (missing sibling .git/)")
        req_files = set(prepared_files.get(exec_rel, ()))
        req_files.update(_prompt_required_assets(task_text))
        req_files.update(explicit_map.get(relative, ()))
        for asset in sorted(req_files):
            target = (exec_dir / asset).resolve()
            if not target.is_relative_to(exec_dir):
                raise ValueError("WildClaw required asset escapes exec workspace: " + relative)
            if not target.is_file() or target.stat().st_size <= 0:
                missing.append(f"{relative}: missing or empty required asset {exec_rel}/{asset}")
        for req_dir in sorted(prepared_dirs.get(exec_rel, ())):
            if req_dir in flagged_dirs:
                continue
            target_dir = (exec_dir / req_dir).resolve()
            if not target_dir.is_relative_to(exec_dir):
                raise ValueError("WildClaw required prepared directory escapes exec workspace: " + relative)
            if not target_dir.is_dir():
                missing.append(f"{relative}: missing required prepared directory {exec_rel}/{req_dir}")
    if missing:
        raise ValueError(
            "WildClaw source is missing required task workspace assets (run upstream script/prepare.sh or "
            "stage healthy assets): " + "; ".join(missing)
        )


def _validate_profile_source_coverage(profile: Mapping[str, object], source: Path) -> None:
    if profile.get("selection_scope") == "all_upstream_tasks":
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
    _validate_profile_required_assets(profile, source)


def container_device_config(container_compute, container_unit, *, cpu: float, mem_gb: float):
    """Validate the evaluator's own container device: ``{backend, options}`` plus its lease shape."""
    return _unit_pool.container_device_config(
        container_compute, container_unit, subject=_SUBJECT,
        defaults={"cpu": 4, "mem_gb": 16, "wall_s": 6 * 3600, "ready_timeout_s": 3600, "max_leases": 64},
        min_cpu=cpu, min_mem_gb=mem_gb,
        mem_fit_error="WildClaw task containers must fit inside container_unit",
    )


def container_unit_facts(container_compute, container_unit, unit: Mapping[str, object]) -> dict[str, object]:
    """Return secret-free effective ``container_unit`` metadata including timeout provenance."""
    _, source = _unit_pool.resolve_ready_timeout(
        container_compute, container_unit, defaults={"ready_timeout_s": 3600}, subject=_SUBJECT,
    )
    return _unit_pool.container_unit_metadata(unit, ready_timeout_source=source)


TASK_OVERHEAD_S = 120
LEASE_SETUP_S = 1800
LEASE_WALL_MARGIN_S = 3600


@contextmanager
def container_lease(container_host, unit: Mapping[str, object], *, label: str = "wildclaw"):
    """One lease on the container device and its nested-container handle, released whatever happens."""
    with _unit_pool.container_lease(container_host, unit, label=label, subject=_SUBJECT) as item:
        yield item


@contextmanager
def container_leases(container_host, unit: Mapping[str, object], *, count: int, label: str = "wildclaw"):
    """``count`` leases on the container device, every one released whatever happens."""
    with _unit_pool.container_leases(container_host, unit, count=count, label=label, subject=_SUBJECT, lease_fn=container_lease) as items:
        yield items


def task_wall_cost(task, *, settings) -> int:
    """The longest one task can hold a unit: its own deadline and every bound around it."""
    warmup = tuple(getattr(task, "warmup", ()) or ())
    pip = [line for line in warmup
           if PIP_WARMUP.match(line) and not line.rstrip().endswith("&")]
    backoff = sum(GRADER_DEPS_BACKOFF_S[min(index, len(GRADER_DEPS_BACKOFF_S) - 1)]
                  for index in range(GRADER_DEPS_ATTEMPTS - 1))
    return int(min(task.timeout_seconds, settings.task_timeout_s)
               + len(warmup) * settings.warmup_timeout_s
               + len(pip) * (GRADER_DEPS_ATTEMPTS * settings.warmup_timeout_s + backoff)
               + settings.grader_timeout_s + TASK_OVERHEAD_S)


def lease_wall_requirement(tasks, *, settings, concurrency: int) -> tuple[int, int]:
    """The longest share across ``concurrency`` units plus setup, and how many tasks that is."""
    return _unit_pool.lease_wall_requirement(
        tasks, task_cost_fn=lambda task: task_wall_cost(task, settings=settings),
        setup_s=LEASE_SETUP_S, concurrency=concurrency,
    )


def assert_lease_wall_fits(tasks, *, settings, unit: Mapping[str, object], concurrency: int,
                           margin_s: int = LEASE_WALL_MARGIN_S) -> None:
    """Refuse at launch a profile whose worst case plus the margin does not fit its lease."""
    def _msg(wall, count, total, conc, required, margin):
        return (
            "WildClaw container_unit.wall_s %d s cannot hold this profile's worst case with its margin: "
            "%d of the %d tasks run on one of %d unit(s) and need %d s, plus %d s of margin (their "
            "declared deadlines, each capped at task_timeout_s %d, plus warmup_timeout_s %d for every "
            "warmup line and %d attempts of it for every pip line, grader_timeout_s %d and %d s of "
            "workspace copies per task, and %d s of lease setup). Raise container_unit.wall_s, raise "
            "concurrency, or measure a smaller task profile."
            % (wall, count, total, conc, required, margin, settings.task_timeout_s,
               settings.warmup_timeout_s, GRADER_DEPS_ATTEMPTS, settings.grader_timeout_s,
               TASK_OVERHEAD_S, LEASE_SETUP_S)
        )

    _unit_pool.assert_lease_wall_fits(
        tasks, task_cost_fn=lambda task: task_wall_cost(task, settings=settings),
        setup_s=LEASE_SETUP_S, unit=unit, concurrency=concurrency,
        margin_s=margin_s, subject=_SUBJECT, detail_message=_msg,
    )


MAX_CONCURRENT_UNITS = 16
MAX_UNIT_CPU = 8
MAX_UNIT_MEM_GB = 16


def concurrency_option(value: object) -> int:
    """How many task units a round runs at once, 1 for one at a time, at most sixteen."""
    return _unit_pool.concurrency_option(
        value, max_concurrent_units=MAX_CONCURRENT_UNITS,
        max_unit_cpu=MAX_UNIT_CPU, max_unit_mem_gb=MAX_UNIT_MEM_GB, subject=_SUBJECT,
    )


def assert_round_fits_its_units(unit: Mapping[str, object], concurrency: int) -> None:
    """Refuse a round that would hold more of this cluster than the lane was given."""
    _unit_pool.assert_round_fits_its_units(
        unit, concurrency, max_unit_cpu=MAX_UNIT_CPU, max_unit_mem_gb=MAX_UNIT_MEM_GB,
        max_concurrent_units=MAX_CONCURRENT_UNITS, subject=_SUBJECT,
    )


def evaluate_in_parallel(units, candidate, tasks, *, evidence_dir):
    """Every task once, spread over the units, returned in the task set's own order."""
    def run(unit, share):
        runner, endpoint, judge = unit
        extra = {} if judge is None else {"judge": judge}
        return runner.evaluate(candidate, share, endpoint, evidence_dir=evidence_dir, **extra)

    return list(_unit_pool.evaluate_in_parallel(
        units, tasks, run, task_key=lambda task: task.id, subject=_SUBJECT,
    ))


def create_container_backend(resolver, container_compute):
    """The device, created through the run's compute plugins and refused unless it offers containers."""
    return _unit_pool.create_container_backend(
        resolver, container_compute, required_devices=("container",), subject=_SUBJECT,
    )


def bind_container_host(context, backend, unit, *, concurrency: int = 1):
    """An evaluator Host on the container device, charged to the run's accounting."""
    return _unit_pool.bind_container_host(
        context, backend, unit, required_devices=("container",), concurrency=concurrency,
    )


def _judge_transport(judge, agent):
    if judge is None:
        return None
    from multivac_rsi.driver_transport import validate_transport

    judge = validate_transport(judge)
    if not judge or not judge.get("advertise_host") or judge.get("service_binding"):
        raise ValueError("WildClaw judge_driver_transport must be a metered external driver transport")
    if judge["advertise_host"] != agent["advertise_host"] or judge.get("delivery", "tcp") != agent.get("delivery", "tcp"):
        raise ValueError("WildClaw judge_driver_transport must share the agent transport's advertise_host and delivery")
    return dict(judge)


DRIVER_PROTOCOL_KEYS = ("kind", "model", "timeout_s", "api_protocol", "output_limit_parameter",
                        "reasoning_allowance", "image_input")
JUDGE_DRIVER_PROTOCOL_KEYS = DRIVER_PROTOCOL_KEYS


def _judge_driver(judge_driver, judge_transport):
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
    """``(settings, driver, transport)`` for one WildClaw round, checked together."""
    from multivac_rsi.agent_driver import AgentDriverSpec
    from multivac_rsi.driver_transport import validate_transport

    spec = AgentDriverSpec(**dict(driver))
    if spec.kind != "openai_compatible":
        raise ValueError("WildClaw OpenClaw evaluation needs an openai_compatible driver")
    transport = validate_transport(driver_transport)
    if not transport or not transport.get("advertise_host") or transport.get("service_binding"):
        raise ValueError("WildClaw OpenClaw evaluation needs a metered external driver transport")
    settings = RunnerSettings(proxy_transport=transport.get("delivery", "tcp"),
                              model_image_input=bool(spec.image_input),
                              ambient_env_names=tuple(ambient_env_names), **options)
    if transport["advertise_host"] != settings.proxy_advertise_host:
        raise ValueError("WildClaw proxy_advertise_host must match driver_transport.advertise_host")
    return settings, spec.to_dict(), dict(transport)


def host_staging_dir(host) -> Path | None:
    """Return the run's transfer_temp directory when the Host exposes ``run_dir``."""
    run_dir = getattr(host, "run_dir", None)
    if run_dir is None:
        return None
    return Path(run_dir) / "transfer_temp"


def runner_factory_kwargs(runner_factory: Callable[..., WildClawOpenClawRunner], *,
                          staging_dir: Path | None) -> dict[str, object]:
    if staging_dir is None:
        return {}
    if runner_factory is WildClawOpenClawRunner:
        return {"staging_dir": staging_dir}
    try:
        params = inspect.signature(runner_factory).parameters
    except (TypeError, ValueError):
        return {}
    if "staging_dir" in params or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return {"staging_dir": staging_dir}
    return {}


class WildClawBenchScorer:
    """Host-only candidate runner: one container lease and one scoped proxy per eval."""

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
        self.concurrency = concurrency_option(concurrency)
        self.source_root = Path(source_root).resolve()
        self.tasks = tuple(tasks)
        self.settings = settings
        self.input_manifest = dict(input_manifest)
        self.driver = dict(driver)
        self.driver_transport = dict(driver_transport)
        self.judge_driver_transport = dict(judge_driver_transport) if judge_driver_transport else None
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
        return payload_digest(kind=CANDIDATE_KIND, answers={}, path=Path(path))

    def _assert_inputs_unchanged(self) -> None:
        actual = task_input_manifest(self.tasks, source_root=self.source_root)
        if actual != self.input_manifest:
            raise ValueError("WildClaw task source changed after the evaluator was prepared")

    @contextmanager
    def _session_driver(self, compute=None, lease=None):
        def proxy_endpoint(endpoint):
            return ProxyEndpoint(endpoint.base_url, endpoint.api_key, endpoint.model, endpoint.scope_id,
                                 operation=endpoint.operation, transport=endpoint.delivery,
                                 bridge_root=endpoint.bridge_root)

        with served_session_driver(
            self.host, self.driver, self.driver_transport,
            base_url=self.driver["base_url"], model=self.driver["model"],
            api_key_env=self.driver["api_key_env"], purpose=ADAPTER,
            compute=compute, lease=lease,
            judge_driver_transport=self.judge_driver_transport,
            judge_driver=self.judge_driver,
            endpoint_factory=proxy_endpoint,
        ) as pair:
            yield pair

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
            units = []
            for compute, lease, boxes in stack.enter_context(
                    container_leases(self.container_host, self.container_unit, count=self.concurrency)):
                endpoint, judge = stack.enter_context(self._session_driver(compute, lease))
                extra = runner_factory_kwargs(self.runner_factory, staging_dir=host_staging_dir(self.host))
                units.append((self.runner_factory(self.settings, source_root=self.source_root, containers=boxes,
                                                  **extra),
                              endpoint, judge))
            return evaluate_in_parallel(units, candidate, self.tasks, evidence_dir=Path(run_dir))


class WildClawBenchAdapter:
    """EvaluationAdapter bridge: workspace -> aggregate WildClaw metrics."""

    name = ADAPTER

    def __init__(self, scorer: WildClawBenchScorer, *, fingerprint: str, split: str,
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

    def _checked_reference(self, receipt: Mapping[str, object], what: str) -> Mapping[str, object]:
        return checked_reference_receipt(receipt, fingerprint=self.fingerprint, what=what,
                                         expected_model=_bound_reference_digest(self.scorer))

    def _baseline_receipt(self) -> Mapping[str, object]:
        if self.baseline_receipt_path is None or not self.baseline_receipt_path.is_file():
            raise ValueError("WildClaw candidate evaluation requires a completed baseline receipt")
        return self._checked_reference(
            json.loads(self.baseline_receipt_path.read_text(encoding="utf-8")), "baseline receipt")

    def _paired_round(self, context: Mapping[str, object]):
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
                **({} if self.container_unit_facts is None else {"container_unit": dict(self.container_unit_facts)}),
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
                                      baseline_receipt_path: Path,
                                      container_unit_facts: Mapping[str, object] | None = None) -> str:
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
                                    baseline_receipt_path=baseline_receipt_path,
                                    container_unit_facts=container_unit_facts)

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
                 judge_driver: Mapping[str, object] | None = None, concurrency: object = None,
                 package_root: str | Path | None = None):
        if not isinstance(source, str) or not source.strip() or "/" in source:
            raise ValueError("WildClaw source must name one configured source")
        self._package_root = Path(package_root) if package_root is not None else None
        self._task_profile_name = task_profile
        if task_profile is not None:
            _validate_task_profile_name(task_profile)
        if task_paths:
            if (not isinstance(task_paths, (list, tuple))
                    or any(not isinstance(path, str) or not path for path in task_paths)
                    or len(set(task_paths)) != len(task_paths)):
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
        self.container_unit_facts = container_unit_facts(container_compute, container_unit, self.container_unit)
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
        return [{"gpu": 0, "role": "heval", "label": "container task unit %d" % index}
                for index in range(1, self.concurrency + 1)]

    def configure_compute(self, resolver):
        self.resolver = resolver

    def preflight_notes(self) -> dict[str, object]:
        return {"container_unit": dict(self.container_unit_facts)}

    def prepare(self, context):
        from multivac_rsi.agent_cpu import assert_image_digest_pinned

        self.container_backend = create_container_backend(self.resolver, self.container_compute)
        if self.task_profile is None and self._task_profile_name is not None:
            pkg_root = self._package_root or Path(context.package.root)
            profile = _load_task_profile(self._task_profile_name, package_root=pkg_root)
            if self.task_paths and self.task_paths != profile["task_paths"]:
                raise ValueError("WildClaw task_paths differ from the selected task_profile")
            self.task_profile = profile
            self.task_paths = profile["task_paths"]
        elif self.task_profile is not None and not self.task_paths:
            self.task_paths = self.task_profile["task_paths"]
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
            "driver": {key: self.driver[key] for key in DRIVER_PROTOCOL_KEYS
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
                                          baseline_receipt_path=context.host.run_dir / "heval/baseline_receipt.json",
                                          container_unit_facts=self.container_unit_facts)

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
