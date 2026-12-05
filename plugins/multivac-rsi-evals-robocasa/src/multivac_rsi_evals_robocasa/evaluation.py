"""Host-owned RoboCasa365 evaluation of a policy harness around a frozen smolvla.

The candidate is a small harness directory (``harness.py`` plus an optional
``harness.json``). Every score runs on one lease of the evaluator's own render
device -- a compute backend whose units offer ``egl`` (normally the registered
``rjob-gpu-render``) -- and never on the control host. In that unit
``unit_eval.py`` runs K simulator processes and one policy process (see there).
Only per-episode structural results leave the unit: success, steps, timings and
a fixed error category. No frame, instruction or action does.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict, replace
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
from typing import Mapping

ADAPTER = "robocasa365_harness"
CANDIDATE_KIND = "agent_harness"
REQUIRED_DEVICES = ("egl",)
PER_TASK = "per_task"
FEEDBACK_MODES = ("aggregate", "none", PER_TASK)
METRICS = ("success_rate", "success_rate_gain", "episode_error_rate")
PLUGIN_DIR = Path(__file__).resolve().parent
UNIT_FILES = ("unit_eval.py", "policy_server.py")
HARNESS_SUFFIXES = (".py", ".json", ".md")
UNIT_ROOT = "/job"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate_profile_name(name: str) -> None:
    """Validate a RoboCasa task profile identifier without touching disk."""
    if not isinstance(name, str) or not name or "/" in name or name.startswith("."):
        raise ValueError("RoboCasa task profile must be a bare profile id")


def load_profile(name: str, *, package_root: str | Path) -> dict:
    """A task profile from ``package_root/eval/``, with its digest."""
    validate_profile_name(name)
    path = Path(package_root) / "eval" / ("profile_" + name + ".json")
    profile = json.loads(path.read_text(encoding="utf-8"))
    if profile.get("profile_id") != name:
        raise ValueError("RoboCasa task profile id differs from its file name")
    splits = profile.get("splits")
    if not isinstance(splits, Mapping) or not splits:
        raise ValueError("RoboCasa task profile declares no splits")
    for split, entry in splits.items():
        tasks, kitchens = entry.get("tasks"), entry.get("kitchens")
        if not tasks or not kitchens or int(entry.get("episodes_per_task", 0)) <= 0:
            raise ValueError("RoboCasa split %s needs tasks, kitchens and episodes_per_task" % split)
        for task in tasks:
            if task not in profile["horizons"]:
                raise ValueError("RoboCasa task %s has no registered horizon" % task)
    return {**profile, "sha256": _sha256(path)}


def backend_capabilities():
    """What the evaluation backend accepts: evaluation.json's targets are ``embodied`` / ``agent_harness``."""
    from multivac_rsi.evaluation_backend import EvaluationCapabilities
    return EvaluationCapabilities(name=ADAPTER, modalities=frozenset({"embodied"}),
                                  candidate_kinds=frozenset({CANDIDATE_KIND}), feedback_modes=frozenset(FEEDBACK_MODES))


def instruction_source(profile: dict) -> str:
    """What the policy is told each episode: the task class name or the episode's language (profile ``instruction``)."""
    source = profile.get("instruction", "lang")
    if source not in ("lang", "task_name"):
        raise ValueError("profile instruction must be 'lang' or 'task_name', got %r" % (source,))
    return source


def episodes(profile: Mapping, split: str, *, seed_offset: int = 0) -> list[dict]:
    """The split's episodes, in a fixed order: task by task, kitchens in rotation, one seed each.

    A task may avoid kitchens it cannot be built in (``kitchen_exclusions``);
    its episodes then rotate over the rest of the split's kitchens.
    """
    entry = profile["splits"][split]
    excluded = profile.get("kitchen_exclusions", {})
    out = []
    for task_index, task in enumerate(entry["tasks"]):
        kitchens = [k for k in entry["kitchens"] if list(k) not in [list(x) for x in excluded.get(task, ())]]
        if not kitchens:
            raise ValueError("RoboCasa task %s has no buildable kitchen in split %s" % (task, split))
        for i in range(int(entry["episodes_per_task"])):
            layout, style = kitchens[i % len(kitchens)]
            seed = int(entry["seed_base"]) + 1000 * task_index + i + int(seed_offset)
            out.append({"id": "%s-%s-%03d" % (split, task, i), "task": task, "layout": int(layout),
                        "style": int(style), "seed": seed, "horizon": int(profile["horizons"][task])})
    return out


def validate_harness(path: str | Path, *, max_bytes: int = 262144) -> None:
    """A candidate is a flat directory: harness.py, optionally harness.json and notes."""
    root = Path(path)
    if not root.is_dir() or root.is_symlink():
        raise ValueError("a RoboCasa harness is a directory")
    if not (root / "harness.py").is_file():
        raise ValueError("a RoboCasa harness needs harness.py at its root")
    total = 0
    for entry in sorted(root.rglob("*")):
        if entry.is_symlink():
            raise ValueError("a RoboCasa harness holds no links: " + entry.name)
        if entry.is_dir():
            if entry.name != "__pycache__":
                raise ValueError("a RoboCasa harness is flat; it holds no directory " + entry.name)
            continue
        if entry.parent.name == "__pycache__":
            continue
        if entry.suffix not in HARNESS_SUFFIXES:
            raise ValueError("a RoboCasa harness holds only .py, .json and .md files: " + entry.name)
        total += entry.stat().st_size
    if total > max_bytes:
        raise ValueError("a RoboCasa harness is at most %d bytes" % max_bytes)
    config = root / "harness.json"
    if config.is_file() and not isinstance(json.loads(config.read_text(encoding="utf-8")), dict):
        raise ValueError("harness.json must be one JSON object")


def evaluator_fingerprint(protocol: Mapping[str, object]) -> str:
    sources = {name: _sha256(PLUGIN_DIR / name) for name in ("evaluation.py", *UNIT_FILES)}
    payload = json.dumps({"sources": sources, "protocol": dict(protocol)}, sort_keys=True,
                         separators=(",", ":")).encode("utf-8")
    return "robocasa365-harness@sha256:" + hashlib.sha256(payload).hexdigest()


def check_against_stdout(results: Mapping, stdout: str) -> None:
    """results.json must match the summary the evaluator printed on its own stdout.

    The policy process (which runs the candidate harness) writes to its own log, never to
    the evaluator's stdout; when the unit cannot give it another uid, this is what shows a
    results file rewritten inside the unit.
    """
    import hashlib
    lines = [line for line in (stdout or "").splitlines() if line.startswith("{")]
    try:
        stated = json.loads(lines[-1])
    except (IndexError, ValueError):
        raise RuntimeError("RoboCasa unit printed no summary on stdout") from None
    if not results.get("ok"):
        return
    digest = hashlib.sha256(json.dumps(list(results.get("rows", ())), sort_keys=True,
                                       separators=(",", ":")).encode()).hexdigest()
    if (stated.get("rows_sha256") != digest or results.get("rows_sha256") != digest
            or stated.get("by_task") != results.get("by_task")):
        raise RuntimeError("RoboCasa results.json does not match the evaluator's stdout summary")


def aggregate(results: Mapping, plan: list[dict]) -> tuple[dict, dict]:
    """Metrics (mean over tasks of each task's success rate) and per-task rows."""
    rows = list(results.get("rows", ()))
    if not results.get("ok") or len(rows) != len(plan):
        raise RuntimeError("RoboCasa unit evaluation incomplete: " + "; ".join(results.get("fatal") or ["rows missing"]))
    if sorted(r["id"] for r in rows) != sorted(e["id"] for e in plan):
        raise RuntimeError("RoboCasa unit evaluation returned other episodes than planned")
    per_task: dict[str, dict] = {}
    for row in rows:
        entry = per_task.setdefault(row["task"], {"n": 0, "ok": 0, "err": 0, "wall": 0.0})
        entry["n"] += 1
        entry["ok"] += int(bool(row["success"]))
        entry["err"] += int(row.get("error") is not None)
        entry["wall"] += float(row.get("wall_s") or 0.0)
    rates = {task: e["ok"] / e["n"] for task, e in per_task.items()}
    metrics = {"success_rate": sum(rates.values()) / len(rates),
               "episode_error_rate": sum(e["err"] for e in per_task.values()) / len(rows)}
    table = {task: {"measured_value": round(rates[task], 4), "seconds": round(e["wall"] / e["n"], 1),
                    "note": "episodes=%d successes=%d errors=%d" % (e["n"], e["ok"], e["err"])}
             for task, e in sorted(per_task.items())}
    return metrics, table


@contextmanager
def render_lease(compute, unit: Mapping[str, object], network, label: str):
    from multivac_rsi.compute.lease import LeaseSpec, Role
    lease = compute.request_ready(LeaseSpec(Role.HEVAL, str(unit["image"]), int(unit["wall_s"]), gpu=1,
                                            cpu=unit["cpu"], mem_gb=unit["mem_gb"], label=label),
                                  timeout_s=float(unit["ready_timeout_s"]))
    try:
        yield lease
    finally:
        compute.release(lease)


class RoboCasaScorer:
    """One render-device lease per score: put the unit scripts, the harness and the plan, run, fetch."""

    def __init__(self, host, eval_host, *, protocol: Mapping, profile: Mapping, unit: Mapping,
                 forbidden_agent_root: Path | None):
        self.host, self.eval_host = host, eval_host
        self.protocol, self.profile, self.unit = dict(protocol), dict(profile), dict(unit)
        self.forbidden_agent_root = forbidden_agent_root
        self.baseline_reference: Path | None = None

    def __call__(self, candidate: Path, *, split: str, run_dir: Path, reference: bool) -> tuple[dict, dict, dict]:
        candidate = candidate.resolve()
        validate_harness(candidate)
        if reference:
            if self.baseline_reference is None or candidate != self.baseline_reference.resolve():
                raise ValueError("a reference score must be of the Host-bound reference harness")
        elif self.forbidden_agent_root is not None and candidate.is_relative_to(self.forbidden_agent_root):
            raise ValueError("score the Host-frozen candidate, never the live Agent tree")
        plan = episodes(self.profile, split)
        protocol = self.protocol
        spec = {"robocasa_src": protocol["paths"]["robocasa"], "robosuite_src": protocol["paths"]["robosuite"],
                "assets": protocol["paths"]["assets"], "checkpoint": protocol["paths"]["checkpoint"],
                "vlm_config": protocol["paths"]["vlm_config"], "work": UNIT_ROOT + "/work",
                "out": UNIT_ROOT + "/out", "harness": UNIT_ROOT + "/harness", "episodes": plan,
                **{key: protocol["unit_eval"][key] for key in protocol["unit_eval"]}}
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "unit_spec.json").write_text(json.dumps(spec, indent=1), encoding="utf-8")
        compute = self.eval_host.host_compute()
        wall = int(self.unit["wall_s"])
        with render_lease(compute, self.unit, None, "robocasa-" + split) as lease:
            for name in UNIT_FILES:
                compute.put(lease, str(PLUGIN_DIR / name), UNIT_ROOT + "/unit/" + name)
            compute.put(lease, str(candidate), UNIT_ROOT + "/harness")
            compute.put(lease, str(run_dir / "unit_spec.json"), UNIT_ROOT + "/unit/spec.json")
            opened = compute.exec(lease, ["chmod", "-R", "a+rX", UNIT_ROOT + "/unit", UNIT_ROOT + "/harness"],
                                  timeout_s=120)
            if not opened.ok:
                raise RuntimeError("RoboCasa unit could not open the harness to the policy process")
            compute.exec(lease, ["chmod", "a+rx", UNIT_ROOT], timeout_s=60)
            result = compute.exec(lease, [self.unit["python"], "-I", UNIT_ROOT + "/unit/unit_eval.py",
                                          UNIT_ROOT + "/unit/spec.json"], timeout_s=wall)
            (run_dir / "unit_stdout.txt").write_text(result.stdout[-65536:], encoding="utf-8")
            (run_dir / "unit_stderr.txt").write_text(result.stderr[-65536:], encoding="utf-8")
            fetched = compute.get(lease, UNIT_ROOT + "/out/results.json")
            log = compute.get(lease, UNIT_ROOT + "/out/policy_server.log")
        results_path = Path(self.eval_host.artifacts.resolve(fetched))
        results = json.loads(results_path.read_text(encoding="utf-8"))
        check_against_stdout(results, result.stdout)
        (run_dir / "results.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
        try:
            (run_dir / "policy_server.log").write_text(
                Path(self.eval_host.artifacts.resolve(log)).read_text(encoding="utf-8", errors="replace")[-65536:],
                encoding="utf-8")
        except OSError:
            pass
        metrics, table = aggregate(results, plan)
        facts = {"episodes": len(plan), "wall_s": results.get("wall_s"), "env_steps_per_s": results.get("env_steps_per_s"),
                 "gpu": results.get("gpu"), "isolation": results.get("isolation")}
        validate_harness(candidate)
        return metrics, table, facts


class RoboCasaHarnessAdapter:
    name = ADAPTER

    def __init__(self, scorer: RoboCasaScorer, *, fingerprint: str, receipts_root: Path):
        self.scorer, self.fingerprint, self.receipts_root = scorer, fingerprint, receipts_root
        self._receipt = None

    def validate_target(self, target: Mapping) -> None:
        if target.get("adapter") != ADAPTER or target.get("candidate_kind") != CANDIDATE_KIND:
            raise ValueError("target does not select the RoboCasa harness evaluator")
        if target.get("split") not in self.scorer.profile["splits"]:
            raise ValueError("RoboCasa evaluation needs a split of the bound profile")
        if any(metric.get("id") not in METRICS for metric in target.get("metrics", ())):
            raise ValueError("unsupported RoboCasa metric")
        if target.get("feedback", "aggregate") not in FEEDBACK_MODES:
            raise ValueError("RoboCasa evaluation supports " + ", ".join(FEEDBACK_MODES) + " feedback")
        if target.get("evaluator_runtime", {}).get("fingerprint") != self.fingerprint:
            raise ValueError("RoboCasa evaluator fingerprint differs from the bound protocol")

    def prepare(self, target, *, run_dir: Path) -> Path:
        self.validate_target(target)
        run_dir.mkdir(parents=True, exist_ok=True)
        return run_dir

    def _reference_path(self, split: str) -> Path:
        return self.receipts_root / ("reference_receipt_" + split + ".json")

    def score(self, candidate, target, *, run_dir: Path):
        from multivac_rsi.adapters import EvaluationReceipt
        self.prepare(target, run_dir=run_dir)
        context = target.get("execution_context", {})
        reference = isinstance(context, Mapping) and context.get("purpose") == "reference"
        split = str(target["split"])
        metrics, table, facts = self.scorer(Path(candidate), split=split, run_dir=Path(run_dir), reference=reference)
        if reference:
            metrics["success_rate_gain"] = 0.0
        else:
            path = self._reference_path(split)
            if not path.is_file():
                raise ValueError("RoboCasa candidate scored on %s before the reference was" % split)
            baseline = json.loads(path.read_text(encoding="utf-8"))
            if baseline.get("evaluator_fingerprint") != self.fingerprint:
                raise ValueError("RoboCasa reference was measured under a different protocol")
            metrics["success_rate_gain"] = metrics["success_rate"] - float(baseline["metrics"]["success_rate"])
        if any(not math.isfinite(v) for v in metrics.values()):
            raise ValueError("RoboCasa metrics must be finite")
        metadata = {"split": split, "purpose": "reference" if reference else "candidate", **facts}
        if target.get("feedback") == PER_TASK:
            metadata[PER_TASK] = table
        else:
            metadata["tasks"] = table
        digest = str(context.get("candidate_sha256") or candidate_digest(candidate))
        receipt = EvaluationReceipt(self.name, self.fingerprint, digest,
                                    {key: float(metrics[key]) for key in METRICS}, str(Path(run_dir) / "receipt.json"),
                                    metadata)
        text = json.dumps(asdict(receipt), indent=2) + "\n"
        Path(run_dir, "receipt.json").write_text(text, encoding="utf-8")
        if reference:
            self.receipts_root.mkdir(parents=True, exist_ok=True)
            self._reference_path(split).write_text(text, encoding="utf-8")
        self._receipt = receipt
        return receipt

    def receipt(self):
        return self._receipt

    def project_feedback(self, receipt, *, policy: Mapping) -> Mapping:
        mode = policy.get("feedback", "aggregate")
        names = set(policy.get("metrics", ())) if mode in ("aggregate", PER_TASK) else set()
        out = {"metrics": {key: value for key, value in receipt.metrics.items() if key in names}}
        if mode == PER_TASK and isinstance(receipt.metadata, Mapping) and receipt.metadata.get(PER_TASK):
            out[PER_TASK] = {name: dict(row) for name, row in receipt.metadata[PER_TASK].items()}
        return out


def candidate_digest(path) -> str:
    from multivac_rsi.monitor import payload_digest
    validate_harness(path)
    return payload_digest(kind=CANDIDATE_KIND, answers={}, path=Path(path))


def register_robocasa_evaluation(registry, *, scorer: RoboCasaScorer, fingerprint: str, receipts_root: Path) -> None:
    from multivac_rsi.evaluation_backend import EvaluationCapabilities, ThreadedEvaluationBackend

    def adapter(target):
        instance = RoboCasaHarnessAdapter(scorer, fingerprint=fingerprint, receipts_root=receipts_root)
        instance.validate_target(target)
        return instance

    def backend(target):
        adapter(target)
        return ThreadedEvaluationBackend(adapter, backend_capabilities())

    registry.register("evaluation", ADAPTER, adapter)
    registry.register("evaluation_backend", ADAPTER, backend)


class RoboCasaHarnessEvaluation:
    """Configured plugin: a frozen-smolvla harness scored on a RoboCasa365 task profile.

    ``source`` names one configured source (the staged ``robocasa365`` tree);
    ``layout`` gives each input's path inside it and ``pins`` the SHA-256 of each
    input's ``SHA256SUMS``, so a re-staged tree cannot pass for the measured one.
    """

    def __init__(self, *, source: str, layout: Mapping[str, object], pins: Mapping[str, str], split: str,
                 render_compute: Mapping[str, object], render_unit: Mapping[str, object],
                 profile: str = "atomic_seen_v1", feedback: str = PER_TASK, workers: int = 24,
                 step_timeout_s: float = 120.0, batch_window_ms: float = 20.0, gpu_sample_s: float = 1.0,
                 object_split: str = "target", obj_registries=("objaverse", "lightwheel"),
                 unit_python: str = "/opt/robocasa-env/bin/python",
                 package_root: str | Path | None = None):
        if not isinstance(source, str) or not source or "/" in source:
            raise ValueError("RoboCasa source must name one configured source")
        if not isinstance(split, str) or not split:
            raise ValueError("RoboCasa split is required")
        validate_profile_name(profile)
        self.source, self.split, self.feedback = source, split, feedback
        self._profile_name = profile
        self._package_root = Path(package_root) if package_root is not None else None
        self.profile = (
            load_profile(profile, package_root=self._package_root)
            if self._package_root is not None
            else None
        )
        if self.profile is not None and split not in self.profile["splits"]:
            raise ValueError("RoboCasa split is not in the profile")
        if feedback not in FEEDBACK_MODES:
            raise ValueError("RoboCasa feedback must be one of " + ", ".join(FEEDBACK_MODES))
        expected = {"robocasa", "robosuite", "assets", "checkpoint", "vlm_config"}
        if set(layout) != expected:
            raise ValueError("RoboCasa layout names " + ", ".join(sorted(expected)))
        self.layout, self.pins = dict(layout), dict(pins)
        if (not isinstance(render_compute, Mapping) or not isinstance(render_compute.get("backend"), str)
                or not isinstance(render_compute.get("options", {}), Mapping)):
            raise ValueError("RoboCasa render_compute must name the render device: {backend, options}")
        unit = dict(render_unit or {})
        if set(unit) - {"image", "cpu", "mem_gb", "wall_s", "ready_timeout_s", "max_leases"} or not isinstance(unit.get("image"), str):
            raise ValueError("RoboCasa render_unit takes image, cpu, mem_gb, wall_s, ready_timeout_s, max_leases")
        self.unit = {"cpu": 48, "mem_gb": 192, "wall_s": 3 * 3600, "ready_timeout_s": 3600, "max_leases": 64,
                     **unit, "python": unit_python}
        self.render_compute = dict(render_compute)
        self.unit_eval = {"workers": int(workers), "step_timeout_s": float(step_timeout_s),
                          "batch_window_ms": float(batch_window_ms), "gpu_sample_s": float(gpu_sample_s),
                          "object_split": object_split, "obj_registries": list(obj_registries),
                          **({"instruction": instruction_source(self.profile)} if self.profile is not None else {}),
                          "device": "cuda", "drop_privileges": True,
                          "wall_s": float(self.unit["wall_s"]) - 600.0}
        self.resolver = None
        self.backend = None
        self.eval_host = None
        self.protocol: dict = {}
        self.fingerprint = ""
        self.scorer: RoboCasaScorer | None = None

    def configure_compute(self, resolver):
        self.resolver = resolver

    def required_gpu_leases(self):
        """One render evaluation lease per round: 1 GPU on the render device."""
        return [{"gpu": 1, "role": "heval", "label": "RoboCasa365 render evaluation"}]

    def evaluation_capabilities(self):
        """The registered backend's capabilities, checked before any lease (``multivac_rsi.evaluation_preflight``)."""
        return backend_capabilities()

    def evaluation_fields(self):
        """The capability fields :meth:`prepare` sets; ``modality`` stays the package's (``embodied``)."""
        return {"adapter": ADAPTER, "candidate_kind": CANDIDATE_KIND, "feedback": self.feedback,
                "backend_api_version": "multivac_rsi.evaluation_backend.v1", "execution_mode": "async",
                "required_capabilities": ["asynchronous"]}

    def prepare(self, context):
        from multivac_rsi.agent_cpu import assert_image_digest_pinned
        from multivac_rsi.compute.devices import require_devices
        from multivac_rsi.compute.resolver import ComputeBackendResolver

        if self.profile is None:
            pkg_root = self._package_root or Path(context.package.root)
            self.profile = load_profile(self._profile_name, package_root=pkg_root)
        if self.split not in self.profile["splits"]:
            raise ValueError("RoboCasa split is not in the profile")
        self.unit_eval["instruction"] = instruction_source(self.profile)
        self.unit["image"] = assert_image_digest_pinned(self.unit["image"])
        if self.source not in context.sources:
            raise ValueError("RoboCasa source is not a configured source: " + self.source)
        root = Path(context.sources[self.source]).resolve()
        paths = {}
        for key in ("robocasa", "robosuite", "checkpoint", "vlm_config"):
            paths[key] = str(root / str(self.layout[key]))
        paths["assets"] = []
        for entry in self.layout["assets"]:
            relative, _, subdir = str(entry).partition("=")
            paths["assets"].append(str(root / relative) + ("=" + subdir if subdir else ""))
        for relative, digest in sorted(self.pins.items()):
            sums = root / relative / "SHA256SUMS"
            if not sums.is_file() or _sha256(sums) != digest:
                raise ValueError("RoboCasa input changed since it was pinned: " + relative)
        for value in [paths[k] for k in ("robocasa", "robosuite", "checkpoint", "vlm_config")] + \
                [a.partition("=")[0] for a in paths["assets"]]:
            if not Path(value).is_dir():
                raise ValueError("RoboCasa input is missing: " + value)
        options = dict(self.render_compute.get("options", {}))
        data_dirs = list(options.get("host_data_dirs", ()))
        if not any(PurePosixPath(str(root)).is_relative_to(entry) for entry in data_dirs):
            data_dirs.append(str(root))
        options["host_data_dirs"] = data_dirs
        self.render_compute["options"] = options
        self.backend = (self.resolver or ComputeBackendResolver()).create(self.render_compute)
        caps = self.backend.capabilities()
        require_devices(REQUIRED_DEVICES, getattr(caps, "devices", frozenset()),
                        where="RoboCasa render_compute backend " + repr(caps.name)
                              + " (simulation renders in its units, never on the control host)")
        self.protocol = {"profile": {"id": self.profile["profile_id"], "sha256": self.profile["sha256"]},
                         "pins": dict(sorted(self.pins.items())), "paths": paths, "image": self.unit["image"],
                         "unit": {k: self.unit[k] for k in ("cpu", "mem_gb", "wall_s", "python")},
                         "unit_eval": dict(self.unit_eval),
                         "source_pin": {k: v for k, v in (context.source_pins.get(self.source) or {}).items() if k != "path"}}
        self.fingerprint = evaluator_fingerprint(self.protocol)
        evaluation = context.package.host.run_intent.evaluation
        metrics = [dict(m) for m in evaluation.get("metrics", ())] or [
            {"id": "success_rate", "direction": "maximize", "public": True},
            {"id": "success_rate_gain", "direction": "maximize", "public": True},
            {"id": "episode_error_rate", "direction": "minimize", "public": True}]
        return {**self.evaluation_fields(), "split": self.split, "metrics": metrics,
                "evaluator_runtime": {"fingerprint": self.fingerprint, "profile": self.profile["profile_id"],
                                      "image": self.unit["image"]},
                "baseline": {"required": True, "reference_id": "generation_harness",
                             "comparison": "generation_harness", "metric": "success_rate"}}

    def freeze(self, context):
        private = Path(context.private_dir)
        (private / "robocasa365_protocol.json").write_text(
            json.dumps({"fingerprint": self.fingerprint, "protocol": self.protocol}, indent=2) + "\n", encoding="utf-8")
        split = self.profile["splits"][self.split]
        return {"candidate_kind": CANDIDATE_KIND, "generation_reference": "generation_harness",
                "profile": self.profile["profile_id"], "feedback_split": self.split,
                "feedback_tasks": list(split["tasks"]), "episodes_per_task": split["episodes_per_task"],
                "horizons": {t: self.profile["horizons"][t] for t in split["tasks"]},
                "harness_contract": "harness.py defines Harness(policy, config) with reset(instruction) and act(observation)"}

    def bind(self, context, registry, workspace):
        from multivac_rsi.compute.lease import Role
        from multivac_rsi.execution_accounting import record_private_scope
        from multivac_rsi.host import Host

        task = context.package.task_spec
        roles = dict(task.roles)
        roles[Role.HEVAL] = replace(roles[Role.HEVAL], max_gpu=1, devices=REQUIRED_DEVICES)
        task = replace(task, roles=roles, budget=replace(
            task.budget, lease_count=int(self.unit["max_leases"]), max_concurrent_leases=1, max_gpu_per_lease=1,
            max_cpu_per_lease=float(self.unit["cpu"])))
        self.eval_host = Host.create(task, self.backend, context.host.run_dir / "render_host",
                                     accounting_host=context.host)
        record_private_scope(context.host, self.eval_host, purpose="evaluator_host")
        self.scorer = RoboCasaScorer(context.host, self.eval_host, protocol=self.protocol, profile=self.profile,
                                     unit=self.unit, forbidden_agent_root=Path(workspace).resolve())
        register_robocasa_evaluation(registry, scorer=self.scorer, fingerprint=self.fingerprint,
                                     receipts_root=context.host.run_dir / "heval")

    def reference_bound(self, reference_id, path):
        if reference_id != "generation_harness" or self.scorer is None:
            raise ValueError("unexpected RoboCasa reference binding")
        validate_harness(path)
        self.scorer.baseline_reference = Path(path)

    def candidate_digest(self, path):
        return candidate_digest(path)

    def close(self, context):
        if self.eval_host is not None:
            self.eval_host.close()


__all__ = ["ADAPTER", "CANDIDATE_KIND", "RoboCasaHarnessEvaluation", "aggregate", "episodes", "load_profile",
           "validate_harness"]
