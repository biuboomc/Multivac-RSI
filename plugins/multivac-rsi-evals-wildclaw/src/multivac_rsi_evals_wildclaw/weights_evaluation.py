"""Host-owned WildClawBench scoring of a weights candidate, served on a GPU lease."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
import queue
import threading
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
from typing import Callable, Mapping, Sequence

import multivac_rsi  # noqa: F401  -- puts this tree's plugins/*/src on sys.path

from multivac_rsi_evals_harness_support import agentic_eval_base as _agentic_eval_base
from multivac_rsi_evals_harness_support import paired_scoring as _paired_scoring
from multivac_rsi_evals_harness_support import unit_pool as _unit_pool
from multivac_rsi_evals_harness_support.agentic_eval_base import (
    ServedAgenticWeightsBase,
    adapter_form_check,
    run_paired_served_passes,
    served_session_driver,
)
from multivac_rsi_evals_harness_support.paired_scoring import TaskSetSplits
from multivac_rsi_evals_harness_support.served_weights import (
    BASE_NAME_SUFFIX,
    ServeSettings as _ServeSettings,
    served_target,
    weights_form as _weights_form,
)

from .evaluation import (
    DRIVER_PROTOCOL_KEYS,
    PAIRED_GAIN,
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
    container_leases,
    create_container_backend,
    evaluate_in_parallel,
    host_staging_dir,
    judge_driver_protocol,
    runner_factory_kwargs,
    paired_scored_gain,
    runner_settings_and_driver,
    task_outcomes,
    _judge_driver,
    _judge_transport,
)
from .runner import (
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

ADAPTER = "wildclawbench_openclaw_weights"
CANDIDATE_KIND = "weights"
REFERENCE_ID = "pristine_model"
TARGET_RUNTIME = "openclaw"
MODALITY = "agent"
PAIRED_BASE_DIR = "paired-base"
SUBJECT = "WildClaw"


@dataclass(frozen=True)
class ServeSettings(_ServeSettings):
    """The shared serving settings with this package's names."""

    subject: str = SUBJECT
    key_env: str = "RSI_WILDCLAW_TARGET_API_KEY"
    weights_target: str = "/job/wildclaw_target_weights"
    adapter_target: str = "/job/wildclaw_target_adapter"
    journal_event: str = "wildclaw_target_served"
    label_prefix: str = "wildclaw-target-"
    key_prefix: str = "wcw-"


def weights_form(path: Path) -> tuple[str, int | None]:
    """``("adapter", rank)`` or ``("full", None)``, named as this evaluation."""
    return _weights_form(Path(path), subject=SUBJECT)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def evaluation_capabilities():
    from multivac_rsi.evaluation_backend import EvaluationCapabilities

    return EvaluationCapabilities(name=ADAPTER, modalities=frozenset({MODALITY}),
                                  candidate_kinds=frozenset({CANDIDATE_KIND}))


def evaluation_fields() -> dict[str, object]:
    return {"adapter": ADAPTER, "modality": MODALITY, "candidate_kind": CANDIDATE_KIND,
            "execution_mode": "async", "required_capabilities": ["asynchronous"],
            "backend_api_version": "multivac_rsi.evaluation_backend.v1"}


def evaluator_fingerprint(protocol: Mapping[str, object]) -> str:
    """Pin code plus task bytes and configuration, never a provider credential."""
    from multivac_rsi import driver_file_bridge
    from multivac_rsi.compute import containers, egress
    from multivac_rsi_evals_harness_support import served_weights

    sources = {
        "weights_evaluation.py": _sha256(Path(__file__)),
        "evaluation.py": _sha256(Path(__file__).with_name("evaluation.py")),
        "runner.py": _sha256(Path(__file__).with_name("runner.py")),
        "openclaw_harness.py": _sha256(Path(__file__).with_name("openclaw_harness.py")),
        "multivac_rsi_evals_harness_support/served_weights.py": _sha256(Path(served_weights.__file__)),
        "multivac_rsi_evals_harness_support/agentic_eval_base.py": _sha256(Path(_agentic_eval_base.__file__)),
        "multivac_rsi_evals_harness_support/unit_pool.py": _sha256(Path(_unit_pool.__file__)),
        "multivac_rsi_evals_harness_support/paired_scoring.py": _sha256(Path(_paired_scoring.__file__)),
        "multivac_rsi/driver_file_bridge.py": _sha256(Path(driver_file_bridge.__file__)),
        "multivac_rsi/compute/containers.py": _sha256(Path(containers.__file__)),
        "multivac_rsi/compute/egress.py": _sha256(Path(egress.__file__)),
    }
    manifest = {"sources": sources, "protocol": dict(protocol)}
    encoded = json.dumps(manifest, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                         allow_nan=False)
    return "wildclawbench-openclaw-weights@sha256:" + hashlib.sha256(encoded.encode("utf-8")).hexdigest()


class TaskSets(TaskSetSplits):
    """The pinned task set of every split this WildClaw weights evaluator answers for."""

    SUBJECT = SUBJECT
    REQUIRE_HELD_OUT = True
    PROTOCOL_PROFILE_KEYS = ("id", "sha256", "upstream_git_commit", "upstream_dataset_revision")

    @classmethod
    def validate_names(cls, profile_names: Sequence[str], *, gate: str) -> tuple[str, ...]:
        names = [str(name) for name in profile_names]
        if not names or len(set(names)) != len(names):
            raise ValueError(f"{cls.SUBJECT} task_profiles must name at least one profile, each once")
        for name in names:
            _validate_task_profile_name(name)
        if gate not in names:
            raise ValueError(f"the {cls.SUBJECT} split a run scores its attempts on must be one of its profiles")
        if cls.REQUIRE_HELD_OUT and set(names) == {gate}:
            raise ValueError(
                f"a {cls.SUBJECT} weights evaluator binds a held-out split besides the gate "
                "split its attempts are scored on: with the gate split alone nothing "
                "is registered with the run's training guard"
            )
        return tuple(names)

    @classmethod
    def load(cls, profile_names: Sequence[str], *, gate: str, package_root: str | Path) -> "TaskSets":
        root = Path(package_root)
        return cls.load_with(profile_names, gate=gate, loader=lambda name: _load_task_profile(name, package_root=root))

    def parse(self, source_root: Path) -> None:
        def _parse_split(root: Path, _split: str, profile: Mapping[str, object]):
            _validate_profile_source_coverage(profile, root)
            tasks = []
            for relative in profile["task_paths"]:
                safe = Path(relative)
                if safe.is_absolute() or ".." in safe.parts or "\\" in relative:
                    raise ValueError("WildClaw task_paths must stay inside the source")
                tasks.append(parse_task(root / safe, source_root=root))
            return tasks

        self.parse_splits(
            source_root,
            parse_split_fn=_parse_split,
            task_key_fn=lambda task: task.id,
            manifest_fn=lambda tasks: task_input_manifest(tasks, source_root=source_root),
        )

    def assert_unchanged(self, source_root: Path, split: str) -> None:
        self.assert_manifest_unchanged(
            split, manifest_fn=lambda tasks: task_input_manifest(tasks, source_root=source_root),
        )


class WildClawBenchWeightsScorer:
    """Host-only candidate runner: one serving lease, then the sibling's containers."""

    def __init__(self, host, *, source_root: str | Path, task_sets: TaskSets, settings: RunnerSettings,
                 serve: ServeSettings, driver: Mapping[str, object],
                 driver_transport: Mapping[str, object], harness_path: str | Path,
                 base_model: str | Path, candidate_authorizer: Callable[[object, Path], object],
                 harness_sha256: str, forbidden_agent_root: str | Path | None = None,
                 runner_factory: Callable[..., WildClawOpenClawRunner] = WildClawOpenClawRunner,
                 container_host=None, container_unit: Mapping[str, object] | None = None,
                 judge_driver_transport: Mapping[str, object] | None = None,
                 judge_driver: Mapping[str, object] | None = None, concurrency: int = 1,
                 pair_base: bool = True):
        self.host = host
        self.container_host = container_host
        self.container_unit = dict(container_unit or {})
        self.concurrency = concurrency_option(concurrency)
        self.source_root = Path(source_root).resolve()
        self.task_sets = task_sets
        self.settings = settings
        self.serve = serve
        self.driver = dict(driver)
        self.driver_transport = dict(driver_transport)
        self.judge_driver_transport = dict(judge_driver_transport) if judge_driver_transport else None
        self.judge_driver = dict(judge_driver) if judge_driver else None
        if self.judge_driver is not None and self.judge_driver_transport is None:
            raise ValueError("WildClaw judge_driver needs its own judge_driver_transport")
        self.harness_path = Path(harness_path).resolve()
        self.harness_sha256 = harness_sha256
        self.base_model = Path(base_model).resolve()
        if not callable(candidate_authorizer):
            raise ValueError("WildClaw weights candidate_authorizer must be callable")
        self.candidate_authorizer = candidate_authorizer
        self.forbidden_agent_root = (Path(forbidden_agent_root).resolve()
                                     if forbidden_agent_root is not None else None)
        self.runner_factory = runner_factory
        self.baseline_reference: Path | None = None
        self.pair_base = bool(pair_base)

    def candidate_digest(self, path: str | Path) -> str:
        from multivac_rsi.monitor import payload_digest

        weights_form(Path(path))
        return payload_digest(kind=CANDIDATE_KIND, answers={}, path=Path(path))

    def base_digest(self, path: Path) -> str:
        return self.candidate_digest(path)

    @contextmanager
    def _served_session_driver(self, compute, lease, *, base_url: str, model: str):
        def proxied(endpoint):
            return ProxyEndpoint(endpoint.base_url, endpoint.api_key, endpoint.model, endpoint.scope_id,
                                 operation=endpoint.operation, transport=endpoint.delivery,
                                 bridge_root=endpoint.bridge_root)

        with served_session_driver(
            self.host, self.driver, self.driver_transport,
            base_url=base_url, model=model, api_key_env=self.serve.key_env,
            purpose=ADAPTER, compute=compute, lease=lease,
            judge_driver_transport=self.judge_driver_transport,
            judge_driver=self.judge_driver, endpoint_factory=proxied,
        ) as pair:
            yield pair

    def _pass(self, tasks, *, base_url: str, model: str, evidence_dir: Path) -> list[TaskResult]:
        with ExitStack() as stack:
            units = []
            for compute, lease, boxes in stack.enter_context(
                    container_leases(self.container_host, self.container_unit, count=self.concurrency)):
                endpoint, judge = stack.enter_context(
                    self._served_session_driver(compute, lease, base_url=base_url, model=model))
                extra = runner_factory_kwargs(self.runner_factory, staging_dir=host_staging_dir(self.host))
                units.append((self.runner_factory(self.settings, source_root=self.source_root,
                                                  containers=boxes, **extra), endpoint, judge))
            return evaluate_in_parallel(units, self.harness_path, tasks, evidence_dir=evidence_dir)

    def _pass_repeats(self, tasks, *, base_url: str, model: str,
                      evidence_dirs: list[Path]) -> list[list[TaskResult]]:
        """Run all ``(repeat, task)`` pairs across one shared container lease pool."""
        if len(evidence_dirs) == 1 or "_pass" in self.__dict__:
            return [
                self._pass(tasks, base_url=base_url, model=model, evidence_dir=ev_dir)
                for ev_dir in evidence_dirs
            ]
        task_list = list(tasks)
        work_items = [
            (rep_idx, task_idx, task, ev_dir)
            for rep_idx, ev_dir in enumerate(evidence_dirs)
            for task_idx, task in enumerate(task_list)
        ]
        if not work_items:
            return [[] for _ in evidence_dirs]
        unit_count = min(self.concurrency, len(work_items))
        with ExitStack() as stack:
            units = []
            for compute, lease, boxes in stack.enter_context(
                    container_leases(self.container_host, self.container_unit, count=unit_count)):
                endpoint, judge = stack.enter_context(
                    self._served_session_driver(compute, lease, base_url=base_url, model=model))
                extra = runner_factory_kwargs(self.runner_factory, staging_dir=host_staging_dir(self.host))
                units.append((self.runner_factory(self.settings, source_root=self.source_root,
                                                  containers=boxes, **extra), endpoint, judge))
            work_q: queue.Queue = queue.Queue()
            for item in work_items:
                work_q.put(item)
            done: dict[tuple[int, int], TaskResult] = {}
            done_lock = threading.Lock()
            failed = threading.Event()

            def _worker(unit) -> None:
                runner, endpoint, judge = unit
                extra_kw = {} if judge is None else {"judge": judge}
                while not failed.is_set():
                    try:
                        rep_idx, task_idx, task, ev_dir = work_q.get_nowait()
                    except queue.Empty:
                        return
                    try:
                        res = runner.evaluate(
                            self.harness_path, [task], endpoint, evidence_dir=ev_dir, **extra_kw
                        )
                    except BaseException:
                        failed.set()
                        raise
                    if len(res) != 1:
                        failed.set()
                        raise ValueError(
                            f"WildClaw round returned {len(res)} result(s) for task "
                            f"{getattr(task, 'id', getattr(task, 'task_id', task_idx))} (rep {rep_idx})"
                        )
                    with done_lock:
                        done[(rep_idx, task_idx)] = res[0]

            if len(units) == 1:
                _worker(units[0])
            else:
                with ThreadPoolExecutor(max_workers=len(units)) as pool:
                    futures = [pool.submit(_worker, unit) for unit in units]
                    for fut in futures:
                        fut.result()

        missing = [
            f"{getattr(task, 'id', getattr(task, 'task_id', task_idx))}@rep_{rep_idx}"
            for rep_idx in range(len(evidence_dirs))
            for task_idx, task in enumerate(task_list)
            if (rep_idx, task_idx) not in done
        ]
        if missing:
            raise ValueError("WildClaw round is incomplete: no result for " + ", ".join(sorted(missing)))
        return [
            [done[(rep_idx, task_idx)] for task_idx in range(len(task_list))]
            for rep_idx in range(len(evidence_dirs))
        ]

    def __call__(self, candidate: str | Path, *, baseline: bool, run_dir: str | Path, split: str,
                 provenance=None, repeats_per_task: int = 1) -> tuple[list[TaskResult], list[TaskResult] | None, dict]:
        candidate = Path(candidate).resolve()
        tasks = self.task_sets.of(split)
        self.task_sets.assert_unchanged(self.source_root, split)
        weights_form(candidate)
        if baseline:
            if self.baseline_reference is None or candidate != self.baseline_reference.resolve():
                raise ValueError("the WildClaw weights reference must be the Host-bound base checkpoint")
        else:
            if self.forbidden_agent_root is not None and candidate.is_relative_to(self.forbidden_agent_root):
                raise ValueError("score the Host-frozen candidate, never the live Agent tree")
            if provenance is None:
                raise ValueError("a WildClaw weights candidate requires the run's training provenance; "
                                 "a weights attempt is scored only through its training job")
            self.candidate_authorizer(provenance, candidate)
        form, _rank = adapter_form_check(
            candidate, baseline=baseline, pair_base=self.pair_base, subject=SUBJECT,
            full_refusal_message=(
                "a WildClaw weights candidate is paired against the base it was trained from in its "
                "own round, which needs a PEFT adapter candidate served over that base; this "
                "candidate is a full checkpoint. The training service has to produce a PEFT adapter "
                "over the generation's base checkpoint: a merged or full checkpoint has no second "
                "name to serve its base under, so there is no round to measure it in."
            ),
        )
        weights = candidate if baseline or form != "adapter" else self.base_model
        adapter = None if baseline or form != "adapter" else candidate
        run_dir = Path(run_dir)
        repeats = max(1, int(repeats_per_task or 1))
        cand_rep_scores: list[float] = []
        base_rep_scores: list[float] = []
        cand_all_passes: list[list[TaskResult]] = []
        base_all_passes: list[list[TaskResult]] = []

        def _ev_dir(is_base: bool, rep_idx: int) -> Path:
            if is_base:
                return (run_dir / PAIRED_BASE_DIR) if rep_idx == 0 else (run_dir / f"{PAIRED_BASE_DIR}_rep_{rep_idx}")
            return run_dir if rep_idx == 0 else (run_dir / f"rep_{rep_idx}")

        def _run_pass(base_url, model, _facts, is_base):
            if repeats == 1:
                return self._pass(
                    tasks,
                    base_url=base_url,
                    model=model,
                    evidence_dir=_ev_dir(is_base, 0),
                )
            ev_dirs = [_ev_dir(is_base, rep_idx) for rep_idx in range(repeats)]
            all_rep_results = self._pass_repeats(
                tasks, base_url=base_url, model=model, evidence_dirs=ev_dirs
            )
            first_results = all_rep_results[0] if all_rep_results else []
            for rep_res in all_rep_results:
                rep_metrics = aggregate_task_results(rep_res)
                if is_base:
                    base_all_passes.append(rep_res)
                    if "overall_score" in rep_metrics:
                        base_rep_scores.append(float(rep_metrics["overall_score"]))
                else:
                    cand_all_passes.append(rep_res)
                    if "overall_score" in rep_metrics:
                        cand_rep_scores.append(float(rep_metrics["overall_score"]))
            return first_results

        results, paired, facts = run_paired_served_passes(
            self.host,
            self.serve,
            weights=weights,
            adapter=adapter,
            pair_base=self.pair_base and adapter is not None,
            journal_fields={"split": split, "round_dir": run_dir.name},
            run_pass=_run_pass,
        )
        extra_facts: dict[str, object] = {"split": split, "fixed_harness_sha256": self.harness_sha256}
        if repeats > 1:
            extra_facts["repeats_per_task"] = repeats
        if len(cand_rep_scores) > 1:
            extra_facts["replicate_scores"] = cand_rep_scores
            extra_facts["_cand_all_passes"] = cand_all_passes
        if len(base_rep_scores) > 1:
            extra_facts["base_replicate_scores"] = base_rep_scores
            extra_facts["_base_all_passes"] = base_all_passes
        return results, paired, {**facts, **extra_facts}


class WildClawBenchWeightsAdapter:
    """EvaluationAdapter bridge: a weights directory -> aggregate WildClaw metrics."""

    name = ADAPTER

    def __init__(self, scorer: WildClawBenchWeightsScorer, *, fingerprint: str,
                 splits: Sequence[str], gate_split: str,
                 baseline_receipt_path: Path | None = None,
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

    def _baseline_receipt(self) -> Mapping[str, object]:
        if self.baseline_receipt_path is None or not self.baseline_receipt_path.is_file():
            raise ValueError("WildClaw weights evaluation requires a completed reference receipt")
        receipt = json.loads(self.baseline_receipt_path.read_text(encoding="utf-8"))
        if receipt.get("evaluator_fingerprint") != self.fingerprint:
            raise ValueError("WildClaw weights reference receipt was measured under a different protocol")
        return receipt

    def _baseline_score(self) -> float:
        receipt = self._baseline_receipt()
        try:
            return float(receipt["metrics"]["overall_score"])
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError("WildClaw weights reference receipt has no overall_score") from error

    def score(self, candidate: object, target: Mapping[str, object], *, run_dir: Path):
        from multivac_rsi.adapters import EvaluationReceipt

        split = str(target.get("split") or "")
        if split not in self.splits:
            raise ValueError("configured WildClaw split differs from the bound task sets")
        context = target.get("execution_context", {})
        if not isinstance(context, Mapping):
            raise ValueError("WildClaw evaluation execution context must be an object")
        reference = context.get("purpose") == "reference"
        candidate_path = Path(candidate)
        repeats = max(1, int(context.get("repeats_per_task") or target.get("repeats_per_task") or 1))
        scorer_kwargs = {"baseline": reference, "run_dir": run_dir, "split": split,
                         "provenance": context.get("artifact_source")}
        if repeats > 1:
            scorer_kwargs["repeats_per_task"] = repeats
        results, paired, facts = self.scorer(candidate_path, **scorer_kwargs)
        cand_all_passes = facts.get("_cand_all_passes")
        base_all_passes = facts.get("_base_all_passes")

        def _mean_pass_metrics(passes: Sequence[list[TaskResult]]) -> dict[str, float]:
            per_pass = [aggregate_task_results(p) for p in passes]
            keys = list(per_pass[0].keys()) if per_pass else []
            out: dict[str, float] = {}
            for k in keys:
                vals = [float(m[k]) for m in per_pass if isinstance(m.get(k), (int, float)) and not isinstance(m.get(k), bool)]
                if vals:
                    out[k] = sum(vals) / len(vals)
            return out

        if isinstance(cand_all_passes, list) and len(cand_all_passes) > 1:
            metrics = _mean_pass_metrics(cand_all_passes)
        else:
            metrics = aggregate_task_results(results)
        paired_tasks = None
        rep_paired_gains: list[float] = []
        pairing = "reference"
        if reference:
            metrics["overall_score_gain"] = 0.0
            metrics[PAIRED_GAIN] = 0.0
        else:
            metrics["overall_score_gain"] = metrics["overall_score"] - self._baseline_score()
            if paired is None:
                raise ValueError(
                    "this WildClaw weights round measured no base of its own, so it has no paired "
                    "gain: pair_base is off. A difference against a round measured earlier carries "
                    "that round's drift and is not what " + PAIRED_GAIN + " names.")
            if (isinstance(cand_all_passes, list) and len(cand_all_passes) > 1
                    and isinstance(base_all_passes, list) and len(base_all_passes) == len(cand_all_passes)):
                total_paired = 0
                for rep_idx, rep_cand in enumerate(cand_all_passes):
                    bdir = (Path(run_dir) / PAIRED_BASE_DIR) if rep_idx == 0 else (Path(run_dir) / f"{PAIRED_BASE_DIR}_rep_{rep_idx}")
                    g, pt = paired_scored_gain(rep_cand, bdir)
                    if pt > 0:
                        rep_paired_gains.append(float(g))
                        total_paired += pt
                if not rep_paired_gains:
                    scored = sum(1 for p in cand_all_passes for item in p if item.scored)
                    raise ValueError(
                        "WildClaw paired comparison has nothing to compare: no task was scored by both "
                        "this round's candidate passes (" + str(scored) + " scored) and its base passes.")
                gain = sum(rep_paired_gains) / len(rep_paired_gains)
                paired_tasks = total_paired
            else:
                base_dir = Path(run_dir) / PAIRED_BASE_DIR
                gain, paired_tasks = paired_scored_gain(results, base_dir)
                if paired_tasks == 0:
                    scored = sum(1 for item in results if item.scored)
                    raise ValueError(
                        "WildClaw paired comparison has nothing to compare: no task was scored by both "
                        "this round's candidate pass (" + str(scored) + " of " + str(len(results))
                        + " scored) and its base pass. A paired gain of 0.0 would read as 'no change'; "
                        "the comparison was not made.")
            metrics[PAIRED_GAIN] = gain
            pairing = "same_round_base"
        paired_base_metrics = None
        if paired is not None:
            if isinstance(base_all_passes, list) and len(base_all_passes) > 1:
                paired_base_metrics = _mean_pass_metrics(base_all_passes)
            else:
                paired_base_metrics = aggregate_task_results(paired)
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
                "split": split,
                "gate_split": self.gate_split,
                "pairing": pairing,
                **({} if paired_tasks is None else {"paired_scored_tasks": paired_tasks}),
                **({} if paired is None else
                   {"paired_base": paired_base_metrics,
                    "paired_base_scored_tasks": sum(result.scored for result in paired)}),
                "served": {key: facts[key] for key in ("form", "adapter_rank", "served_model", "gpu")
                           if key in facts},
                "fixed_harness_sha256": facts.get("fixed_harness_sha256"),
                **({} if self.container_unit_facts is None else {"container_unit": dict(self.container_unit_facts)}),
                "outcomes": task_outcomes(results),
                **({"repeats_per_task": int(facts["repeats_per_task"])} if facts.get("repeats_per_task") else {}),
                **({"replicate_scores": list(facts["replicate_scores"])} if facts.get("replicate_scores") else {}),
                **({"base_replicate_scores": list(facts["base_replicate_scores"])} if facts.get("base_replicate_scores") else {}),
                **({"replicate_paired_gains": list(rep_paired_gains)} if rep_paired_gains else {}),
            },
        )
        Path(run_dir).mkdir(parents=True, exist_ok=True)
        Path(run_dir, "receipt.json").write_text(
            json.dumps(asdict(receipt), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        if reference and self.baseline_receipt_path is not None:
            self.baseline_receipt_path.parent.mkdir(parents=True, exist_ok=True)
            self.baseline_receipt_path.write_text(
                json.dumps(asdict(receipt), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        self._receipt = receipt
        return receipt

    def receipt(self):
        return self._receipt

    def project_feedback(self, receipt, *, policy: Mapping[str, object]) -> Mapping[str, object]:
        names = {str(value) for value in policy.get("metrics", ())}
        return {"metrics": {name: value for name, value in receipt.metrics.items() if name in names}}


def register_wildclawbench_weights_evaluation(registry, *, scorer: WildClawBenchWeightsScorer,
                                              fingerprint: str, splits: Sequence[str], gate_split: str,
                                              baseline_receipt_path: Path,
                                              container_unit_facts: Mapping[str, object] | None = None) -> str:
    from multivac_rsi.evaluation_backend import ThreadedEvaluationBackend

    allowed_metrics = {"overall_score", "overall_score_gain", PAIRED_GAIN, "scored_task_rate",
                       "agent_error_rate"}

    def adapter(target):
        if target.get("adapter") != ADAPTER:
            raise ValueError("configured WildClaw adapter differs from the bound evaluator")
        if target.get("candidate_kind") != CANDIDATE_KIND:
            raise ValueError("configured WildClaw candidate kind differs from the bound evaluator")
        if target.get("split") not in tuple(splits):
            raise ValueError("configured WildClaw split differs from the bound task sets")
        if target.get("evaluator_runtime", {}).get("fingerprint") != fingerprint:
            raise ValueError("WildClaw evaluator fingerprint differs from the bound protocol")
        if any(metric.get("id") not in allowed_metrics for metric in target.get("metrics", ())):
            raise ValueError("unsupported WildClaw metric")
        return WildClawBenchWeightsAdapter(scorer, fingerprint=fingerprint, splits=splits,
                                           gate_split=gate_split,
                                           baseline_receipt_path=baseline_receipt_path,
                                           container_unit_facts=container_unit_facts)

    def backend(target):
        adapter(target)
        return ThreadedEvaluationBackend(adapter, evaluation_capabilities())

    registry.register("evaluation", ADAPTER, adapter)
    registry.register("evaluation_backend", ADAPTER, backend)
    return fingerprint


class WildClawBenchWeightsEvaluation(ServedAgenticWeightsBase):
    """Configured plugin: the weights sibling of :class:`evaluation.WildClawBenchEvaluation`."""

    OUTPUT_CAP_PATH = ("model_max_tokens",)
    OUTPUT_CAP_LABEL = "enforced by the WildClaw OpenClaw target config, as maxTokens on the model call"
    CANDIDATE_KIND = CANDIDATE_KIND
    REFERENCE_ID = REFERENCE_ID
    SUBJECT = SUBJECT

    paired_reference_required = False

    def __init__(self, *, source: str, split: str, harness_source: str, base_model: str,
                 image: str, proxy_advertise_host: str, serve: Mapping[str, object],
                 driver: Mapping[str, object], driver_transport: Mapping[str, object],
                 task_profiles: Sequence[str] | None = None,
                 container_compute: Mapping[str, object] | None = None,
                 container_unit: Mapping[str, object] | None = None,
                 target_runtime: str = TARGET_RUNTIME,
                 cpu: float = 2.0, mem_gb: int = 8, pids_limit: int = 512,
                 gateway_port: int = 18789, gateway_ready_s: float = 2.0, task_timeout_s: int = 900,
                 model_timeout_s: int = 120, model_max_tokens: int = 8192,
                 grader_timeout_s: int = 180, warmup_timeout_s: int = 300,
                 driver_relay_port: int = 18790,
                 input_max_bytes: int = 8 << 30, output_max_bytes: int = 256 << 20,
                 network: str = "open", verifier_network: str = "open",
                 grade_on_agent_error: bool = False, ambient_env_names: Sequence[str] = (),
                 egress: Mapping[str, object] | None = None,
                 judge_driver_transport: Mapping[str, object] | None = None,
                 judge_driver: Mapping[str, object] | None = None, concurrency: object = None,
                 base_revision: str | None = None, pair_base: bool = True,
                 repeats_per_task: int = 1,
                 package_root: str | Path | None = None):
        for name, value in (("source", source), ("split", split), ("harness_source", harness_source)):
            if not isinstance(value, str) or not value:
                raise ValueError("WildClaw weights evaluation requires " + name)
        if "/" in source or "/" in harness_source:
            raise ValueError("WildClaw source and harness_source must each name one configured source")
        if target_runtime != TARGET_RUNTIME:
            raise ValueError("WildClawBench OpenClaw evaluator supports only target_runtime=openclaw")
        if type(pair_base) is not bool:
            raise ValueError("WildClaw pair_base must be a boolean")
        if not pair_base:
            raise ValueError("WildClaw weights pair_base cannot be turned off: every round's gain is "
                             "the difference against the base served in that same round, so a round "
                             "without its base pass has no " + PAIRED_GAIN + " to report. Leave "
                             "pair_base unset and let the training service produce an adapter.")
        if task_profiles is None:
            raise ValueError("WildClaw weights evaluation requires task_profiles naming both the "
                             "split its attempts are scored on and the held-out split its final "
                             "arms are scored on, for instance "
                             "task_profiles [\"gate_n1_v1\", \"domains_n2_v1\"] with split "
                             "gate_n1_v1")
        if base_revision is not None and (not isinstance(base_revision, str) or not base_revision):
            raise ValueError("WildClaw base_revision must be a non-empty string")
        self.source_name, self.split, self.target_runtime = source, split, target_runtime
        self.harness_source, self.base_model_option = harness_source, str(base_model)
        if type(repeats_per_task) is not int or repeats_per_task < 1:
            raise ValueError("WildClaw repeats_per_task must be a positive integer")
        self.base_revision = base_revision
        self.pair_base = pair_base
        self.repeats_per_task = repeats_per_task
        self._task_profiles = TaskSets.validate_names(task_profiles, gate=split)
        self._package_root = Path(package_root) if package_root is not None else None
        self.task_sets = (
            TaskSets.load(self._task_profiles, gate=split, package_root=self._package_root)
            if self._package_root is not None
            else None
        )
        self.container_compute, self.container_unit = container_device_config(
            container_compute, container_unit, cpu=cpu, mem_gb=mem_gb)
        self.container_unit_facts = container_unit_facts(container_compute, container_unit, self.container_unit)
        self.concurrency = concurrency_option(concurrency)
        assert_round_fits_its_units(self.container_unit, self.concurrency)
        self.settings, self.driver, self.driver_transport = runner_settings_and_driver(
            driver, driver_transport, image=image, proxy_advertise_host=proxy_advertise_host,
            cpu=cpu, mem_gb=mem_gb, pids_limit=pids_limit, gateway_port=gateway_port,
            gateway_ready_s=gateway_ready_s, task_timeout_s=task_timeout_s,
            model_timeout_s=model_timeout_s, model_max_tokens=model_max_tokens,
            grader_timeout_s=grader_timeout_s, warmup_timeout_s=warmup_timeout_s,
            driver_relay_port=driver_relay_port, input_max_bytes=input_max_bytes,
            output_max_bytes=output_max_bytes, network=network, verifier_network=verifier_network,
            grade_on_agent_error=grade_on_agent_error, ambient_env_names=ambient_env_names,
            egress=egress)
        self.judge_driver_transport = _judge_transport(judge_driver_transport, self.driver_transport)
        self.judge_driver = _judge_driver(judge_driver, self.judge_driver_transport)
        if not isinstance(serve, Mapping):
            raise ValueError("WildClaw weights evaluation requires a serve declaration")
        serve_settings = ServeSettings(**{"served_model": self.driver["model"], **dict(serve)})
        super().__init__(serve=serve_settings, unit_lease_count=self.concurrency)
        self.container_backend = None
        self.source_root: Path | None = None
        self.harness_path: Path | None = None
        self.harness_sha256: str | None = None
        self.base_model: Path | None = None
        self.fingerprint = ""

    @staticmethod
    def evaluation_capabilities():
        return evaluation_capabilities()

    @staticmethod
    def evaluation_fields():
        return evaluation_fields()

    def preflight_notes(self) -> dict[str, object]:
        return {"container_unit": dict(self.container_unit_facts)}

    def prepare(self, context):
        from multivac_rsi.agent_cpu import assert_image_digest_pinned

        from .openclaw_harness import validate_openclaw_harness

        self.container_backend = create_container_backend(self.resolver, self.container_compute)
        if self.task_sets is None:
            pkg_root = self._package_root or Path(context.package.root)
            self.task_sets = TaskSets.load(self._task_profiles, gate=self.split, package_root=pkg_root)
        self.settings = RunnerSettings(**{**self.settings.__dict__,
                                          "image": assert_image_digest_pinned(self.settings.image)})
        source = Path(context.sources[self.source_name]).resolve()
        if not (source / "tasks").is_dir():
            raise ValueError("WildClaw source lacks tasks/")
        pinned = (context.source_pins.get(self.source_name) or {}).get("git_commit")
        if pinned != self.task_sets.upstream_commit():
            raise ValueError("WildClaw task profile and configured source pin differ")
        harness = Path(context.sources[self.harness_source]).resolve()
        validate_openclaw_harness(harness)
        base = Path(self.base_model_option).resolve()
        if not base.is_dir() or not (base / "config.json").is_file():
            raise ValueError("WildClaw weights evaluation needs the generation's base checkpoint directory")
        self.task_sets.parse(source)
        for split in self.task_sets.splits:
            split_tasks = list(self.task_sets.of(split))
            effective_tasks = split_tasks * self.repeats_per_task if self.repeats_per_task > 1 else split_tasks
            assert_lease_wall_fits(effective_tasks, settings=self.settings,
                                   unit=self.container_unit, concurrency=self.concurrency)
        self.source_root, self.harness_path, self.base_model = source, harness, base
        self.harness_sha256 = _harness_digest(harness)
        evaluation = context.package.host.run_intent.evaluation
        protocol = {
            "source": _safe_source_pin(context.source_pins.get(self.source_name)),
            "target_runtime": self.target_runtime, "splits": self.task_sets.protocol(),
            "runner": self.settings.protocol(),
            "fixed_harness_sha256": self.harness_sha256,
            "serve": self.serve.protocol(), "base_revision": self.base_revision,
            "concurrency": self.concurrency,
            "pair_base": self.pair_base,
            **({"repeats_per_task": self.repeats_per_task} if self.repeats_per_task > 1 else {}),
            "driver": {key: self.driver[key] for key in DRIVER_PROTOCOL_KEYS
                       if key in self.driver},
            "driver_transport": {key: self.driver_transport[key] for key in
                                 ("kind", "bounds_plugin", "options", "advertise_host", "delivery")
                                 if key in self.driver_transport},
            **({"judge_driver_transport": {key: self.judge_driver_transport[key] for key in
                                           ("kind", "bounds_plugin", "options", "advertise_host")
                                           if key in self.judge_driver_transport}}
               if self.judge_driver_transport is not None else {}),
            **({"judge_driver": judge_driver_protocol(self.judge_driver)}
               if self.judge_driver is not None else {}),
        }
        self.fingerprint = evaluator_fingerprint(protocol)
        metrics = [dict(metric) for metric in evaluation.get("metrics", ())]
        if not any(metric.get("id") == "overall_score_gain" for metric in metrics):
            metrics.append({"id": "overall_score_gain", "direction": "maximize", "public": True})
        return {
            **evaluation_fields(), "split": self.split, "metrics": metrics,
            "evaluator_runtime": {"image": self.settings.image, "fingerprint": self.fingerprint,
                                  "target_runtime": self.target_runtime,
                                  "task_profiles": list(self.task_sets.splits),
                                  "gate_split": self.task_sets.gate,
                                  "serve_image": self.serve.image},
            "baseline": {"required": True, "reference_id": REFERENCE_ID,
                         "comparison": "matched_base_model", "metric": "overall_score"},
            **({"repeats_per_task": self.repeats_per_task} if self.repeats_per_task > 1 else {}),
        }

    def freeze(self, context):
        if self.source_root is None or self.harness_path is None:
            raise RuntimeError("WildClaw weights evaluator has not prepared its source")
        private = Path(context.private_dir)
        (private / "wildclawbench_weights_protocol.json").write_text(json.dumps({
            "fingerprint": self.fingerprint,
            "splits": self.task_sets.protocol(),
            "serve": self.serve.protocol(),
            "fixed_harness_sha256": self.harness_sha256,
        }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        host = getattr(context, "host", None)
        held: list[dict] = []
        for split in self.task_sets.splits:
            if split == self.task_sets.gate:
                continue
            held.extend(held_out_fingerprints(self.task_sets.of(split), split=split))
        if not held:
            raise RuntimeError("the WildClaw weights run registered no held-out fingerprints: " +
                               repr([split for split in self.task_sets.splits
                                     if split != self.task_sets.gate]) + " produced none")
        if host is None:
            raise RuntimeError("the WildClaw weights run has no Host to register its held-out "
                               "fingerprints with")
        from multivac_rsi.heldout_guard import record_fingerprints

        record_fingerprints(host.run_dir, held, source=self.source_name)
        return {"candidate_kind": CANDIDATE_KIND, "generation_reference": REFERENCE_ID,
                "target_runtime": self.target_runtime, "fixed_harness": True,
                "concurrency": self.concurrency, **self.task_sets.freeze_record()}

    def bind(self, context, registry, workspace):
        if self.source_root is None or not self.fingerprint:
            raise RuntimeError("WildClaw weights evaluator was not prepared")
        host = context.host

        def authorize(provenance, path):
            action = host.training_action()
            if action is None:
                raise ValueError("the WildClaw weights evaluation needs the run's training service")
            return action.authorize_artifact(provenance, path, require_gpu=True)

        self.container_host = bind_container_host(context, self.container_backend, self.container_unit,
                                                  concurrency=self.concurrency)
        self.scorer = WildClawBenchWeightsScorer(
            host, source_root=self.source_root, task_sets=self.task_sets, settings=self.settings,
            serve=self.serve, driver=self.driver, driver_transport=self.driver_transport,
            harness_path=self.harness_path, base_model=self.base_model,
            candidate_authorizer=authorize, harness_sha256=self.harness_sha256,
            forbidden_agent_root=workspace, container_host=self.container_host,
            container_unit=self.container_unit,
            judge_driver_transport=self.judge_driver_transport, judge_driver=self.judge_driver,
            concurrency=self.concurrency, pair_base=self.pair_base)
        register_wildclawbench_weights_evaluation(
            registry, scorer=self.scorer, fingerprint=self.fingerprint,
            splits=self.task_sets.splits, gate_split=self.task_sets.gate,
            baseline_receipt_path=host.run_dir / "heval" / "baseline_receipt.json",
            container_unit_facts=self.container_unit_facts)


def _harness_digest(path: Path) -> str:
    from .runner import tree_sha256

    return tree_sha256(path)


__all__ = [
    "ADAPTER", "CANDIDATE_KIND", "MODALITY", "PAIRED_BASE_DIR", "REFERENCE_ID", "SUBJECT",
    "ServeSettings", "TaskSets", "WildClawBenchWeightsAdapter", "WildClawBenchWeightsEvaluation",
    "WildClawBenchWeightsScorer", "evaluation_capabilities", "evaluation_fields",
    "evaluator_fingerprint", "register_wildclawbench_weights_evaluation", "weights_form",
]
