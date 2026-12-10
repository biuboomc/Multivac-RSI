"""Host-owned OSWorld evaluation for a weights candidate served on a GPU lease."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
from typing import Mapping, Sequence
import uuid

import multivac_rsi  # noqa: F401  -- activates plugins/*/src on sys.path

from multivac_rsi_evals_harness_support import agentic_eval_base as _agentic_eval_base
from multivac_rsi_evals_harness_support import paired_scoring as _paired_scoring
from multivac_rsi_evals_harness_support import unit_pool as _unit_pool
from multivac_rsi_evals_harness_support.agentic_eval_base import (
    ServedAgenticWeightsBase,
    adapter_form_check,
)

from .evaluation import (
    MergedRunner,
    PAIRED_GAIN,
    bind_container_host,
    paired_scored_gain,
    concurrency_option,
    container_device_config,
    container_unit_facts,
    container_leases,
    evaluate_in_parallel,
    create_container_backend,
    pin_runner_images,
    runner_settings_and_driver,
    task_outcomes,
    task_record_count,
)
from .runner import (
    OsWorldUnitRunner,
    RunnerSettings,
    TARGET_RUNTIME,
    TaskResult,
    aggregate_task_results,
    assert_egress_for_tasks,
    screenshot_tokens,
    step_token_floor,
    desktop_env_digest,
    task_record_dirname,
    validate_osworld_harness,
)
from .target_serving import (BASE_NAME_SUFFIX, ServeSettings, TaskSets, served_target,
                              session_endpoint, weights_form)
from .trajectory_seal import (TRAJECTORY_DIRNAME, TrajectorySealError, assert_outside_agent_tree,
                              assert_sealed, assert_under_agent_tree, held_out_fingerprints, publish,
                              publish_round_facts, publishable)


ADAPTER = "osworld_weights"
CANDIDATE_KIND = "weights"
REFERENCE_ID = "pristine_model"
MODALITY = "vision"
PAIRED_BASE_DIR = "paired-base"
BASE_DRIFT_THRESHOLD = 0.30
_SUBJECT = "OSWorld"


def _published_outcomes(tasks, results, published) -> dict[str, dict[str, object]]:
    if not results:
        return {}
    names = set(published)
    outcomes: dict[str, dict[str, object]] = {}
    for task, result in zip(tasks, results):
        name = task_record_dirname(task)
        if name not in names:
            continue
        outcomes[name] = {"score": float(result.score), "scored": bool(result.scored),
                          "steps": int(result.steps), "timed_out": bool(result.timed_out),
                          "error": result.error,
                          "invalid_replies": int(result.invalid_replies)}
    return outcomes


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def harness_digest(path: str | Path) -> str:
    """The digest of the fixed target harness, the way the protocol records it."""
    from multivac_rsi.monitor import payload_digest

    return payload_digest(kind="agent_harness", answers={}, path=Path(path))


def evaluation_capabilities():
    from multivac_rsi.evaluation_backend import EvaluationCapabilities

    return EvaluationCapabilities(name=ADAPTER, modalities=frozenset({MODALITY}),
                                  candidate_kinds=frozenset({CANDIDATE_KIND}))


def evaluation_fields() -> dict[str, object]:
    return {"adapter": ADAPTER, "modality": MODALITY, "candidate_kind": CANDIDATE_KIND,
            "execution_mode": "async", "required_capabilities": ["asynchronous"],
            "backend_api_version": "multivac_rsi.evaluation_backend.v1"}


def evaluator_fingerprint(protocol: Mapping[str, object]) -> str:
    from multivac_rsi import driver_file_bridge
    from multivac_rsi.compute import containers, egress
    from multivac_rsi_evals_harness_support import served_weights

    sources = {
        "weights_evaluation.py": _sha256(Path(__file__)),
        "target_serving.py": _sha256(Path(__file__).with_name("target_serving.py")),
        "multivac_rsi_evals_harness_support/served_weights.py": _sha256(Path(served_weights.__file__)),
        "multivac_rsi_evals_harness_support/agentic_eval_base.py": _sha256(Path(_agentic_eval_base.__file__)),
        "multivac_rsi_evals_harness_support/unit_pool.py": _sha256(Path(_unit_pool.__file__)),
        "multivac_rsi_evals_harness_support/paired_scoring.py": _sha256(Path(_paired_scoring.__file__)),
        "runner.py": _sha256(Path(__file__).with_name("runner.py")),
        "unit_loop.py": _sha256(Path(__file__).with_name("unit_loop.py")),
        "multivac_rsi/driver_file_bridge.py": _sha256(Path(driver_file_bridge.__file__)),
        "multivac_rsi/compute/containers.py": _sha256(Path(containers.__file__)),
        "multivac_rsi/compute/egress.py": _sha256(Path(egress.__file__)),
    }
    payload = json.dumps({"sources": sources, "protocol": dict(protocol)}, ensure_ascii=False,
                         sort_keys=True, separators=(",", ":")).encode("utf-8")
    return "osworld-weights@sha256:" + hashlib.sha256(payload).hexdigest()


@dataclass(frozen=True)
class RoundValidity:
    """When a round's own numbers say it measured nothing a decision may read."""

    max_agent_error_rate: float | None = 0.2
    max_timed_out_rate: float | None = 0.3
    max_invalid_reply_rate: float | None = 0.2

    FIELDS = ("max_agent_error_rate", "max_timed_out_rate", "max_invalid_reply_rate")

    def __post_init__(self) -> None:
        for name in self.FIELDS:
            value = getattr(self, name)
            if value is None:
                continue
            if (type(value) not in (int, float)
                    or not 0.0 <= float(value) <= 1.0):
                raise ValueError("OSWorld round_validity " + name
                                 + " must be null or a fraction from 0 to 1")

    @classmethod
    def from_option(cls, option: Mapping[str, object] | None) -> "RoundValidity":
        if option is None:
            return cls()
        if not isinstance(option, Mapping):
            raise ValueError("OSWorld round_validity must be an object")
        unknown = set(option) - set(cls.FIELDS)
        if unknown:
            raise ValueError("OSWorld round_validity has unknown fields: "
                             + ", ".join(sorted(str(name) for name in unknown)))
        return cls(**{str(key): value for key, value in option.items()})

    def protocol(self) -> dict[str, object]:
        return {name: getattr(self, name) for name in self.FIELDS}

    @staticmethod
    def rates(results: Sequence[TaskResult]) -> dict[str, float]:
        total = len(results)
        if not total:
            raise ValueError("OSWorld round validity has no task results")
        steps = sum(int(item.steps) for item in results)
        invalid = sum(int(item.invalid_replies) for item in results)
        replies = steps + invalid
        return {"agent_error_rate": sum(item.error is not None for item in results) / total,
                "timed_out_rate": sum(bool(item.timed_out) for item in results) / total,
                "invalid_reply_rate": (invalid / replies) if replies else 0.0,
                "replies": float(replies)}

    def verdict(self, results: Sequence[TaskResult]) -> dict[str, object]:
        rates = self.rates(results)
        reasons: list[str] = []
        for name in self.FIELDS:
            ceiling = getattr(self, name)
            measured = name[len("max_"):]
            if ceiling is None or rates[measured] <= float(ceiling):
                continue
            reason = "%s %.3f is over its ceiling %.3f" % (measured, rates[measured], float(ceiling))
            if measured == "invalid_reply_rate":
                reason += (" -- most replies could not be read as an action, which is what a target"
                           " whose reasoning suppression stopped working looks like; check that the"
                           " served model still answers with the harness's action dialect")
            reasons.append(reason)
        return {"valid": not reasons, "rates": rates, "reasons": reasons,
                "criteria": self.protocol()}


class OsWorldWeightsScorer:
    """One serving lease, one container-device lease and one fixed harness per candidate."""

    def __init__(self, host, *, source_root: str | Path, task_sets: TaskSets,
                 settings: RunnerSettings, serve: ServeSettings, driver: Mapping[str, object],
                 driver_transport: Mapping[str, object], harness_path: str | Path,
                 base_model: str | Path, candidate_authorizer=None,
                 forbidden_agent_root: str | Path | None = None,
                 runner_factory=OsWorldUnitRunner, container_host=None,
                 container_unit: Mapping[str, object] | None = None,
                 trajectory_export: bool = False,
                 agent_trajectory_root: str | Path | None = None,
                 harness_sha256: str | None = None,
                 concurrency: int = 1):
        if candidate_authorizer is not None and not callable(candidate_authorizer):
            raise ValueError("candidate_authorizer must be callable")
        self.host = host
        self.container_host = container_host
        self.container_unit = dict(container_unit or {})
        self.concurrency = concurrency
        self.source_root = Path(source_root).resolve()
        self.task_sets = task_sets
        self.settings = settings
        self.serve = serve
        self.driver = dict(driver)
        self.driver_transport = dict(driver_transport)
        self.harness_path = Path(harness_path).resolve()
        self.harness_sha256 = harness_sha256
        self.base_model = Path(base_model).resolve()
        self.candidate_authorizer = candidate_authorizer
        self.forbidden_agent_root = Path(forbidden_agent_root).resolve() if forbidden_agent_root is not None else None
        self.runner_factory = runner_factory
        self.baseline_reference: Path | None = None
        self._base_checked = False
        self.trajectory_export = bool(trajectory_export)
        self.agent_trajectory_root = (Path(agent_trajectory_root).resolve()
                                      if agent_trajectory_root is not None else None)
        self.last_trajectories: dict[str, object] = {}
        self._base_digests: dict[tuple, str] = {}
        self.last_serving: dict[str, object] = {}
        self.last_paired: dict[str, object] = {}
        self._round_facts: dict[str, dict[str, object]] = {}

    @staticmethod
    def _round_key(run_dir) -> str:
        return str(Path(run_dir))

    def _note_round(self, run_dir, name: str, value) -> None:
        self._round_facts.setdefault(self._round_key(run_dir), {})[name] = dict(value or {})

    def facts_for(self, run_dir, name: str) -> dict:
        """What *this* round recorded under ``name``, not what the last one did."""
        facts = self._round_facts.get(self._round_key(run_dir)) or {}
        value = facts.get(name)
        return {} if value is None else dict(value)

    def candidate_digest(self, path: str | Path) -> str:
        from multivac_rsi.monitor import payload_digest

        weights_form(Path(path))
        return payload_digest(kind=CANDIDATE_KIND, answers={}, path=Path(path))

    def base_digest(self, path: Path) -> str:
        resolved = Path(path).resolve()
        files = [item for item in resolved.rglob("*") if item.is_file()]
        stats = [item.stat() for item in files]
        key = (str(resolved), len(files), sum(stat.st_size for stat in stats),
               max((stat.st_mtime_ns for stat in stats), default=0))
        if key not in self._base_digests:
            self._base_digests[key] = self.candidate_digest(resolved)
        return self._base_digests[key]

    def _adapter_base(self) -> Path:
        if self.baseline_reference is None:
            raise ValueError("an OSWorld adapter is served over the run's bound base reference, "
                             "and this run bound none")
        bound = self.baseline_reference.resolve()
        if not self._base_checked:
            if bound != self.base_model and (self.base_digest(bound)
                                             != self.base_digest(self.base_model)):
                raise ValueError("the configured OSWorld base checkpoint and the reference the run "
                                 "bound are different bytes")
            self._base_checked = True
        return bound

    def _trajectory_root(self, run_dir: str | Path) -> Path | None:
        if not self.trajectory_export:
            return None
        root = Path(run_dir) / "trajectories"
        assert_outside_agent_tree(root, self.forbidden_agent_root)
        return root

    def _after_round(self, runner, tasks, *, split: str, trajectories: Path | None,
                     results=None, round_id: str, weights_form: str | None = None,
                     candidate_sha256: str | None = None) -> None:
        facts: dict[str, object] = {"split": split, "exported": trajectories is not None}
        if trajectories is not None:
            facts.update({"written": int(getattr(runner, "trajectories_written", 0)),
                          "failed": int(getattr(runner, "trajectories_failed", 0)),
                          "steps": int(getattr(runner, "trajectory_steps", 0))})
        gate = self.task_sets.gate
        if (trajectories is not None and self.agent_trajectory_root is not None
                and publishable(split, gate=gate)):
            if not round_id or "/" in round_id or round_id in (".", ".."):
                raise ValueError("an OSWorld round publishes under its own round directory name")
            round_root = self.agent_trajectory_root / round_id
            assert_under_agent_tree(round_root, self.forbidden_agent_root
                                    or self.agent_trajectory_root)
            published: list[str] = []
            refused: list[dict[str, str]] = []
            for task in tasks:
                name = task_record_dirname(task)
                source = trajectories / name / TRAJECTORY_DIRNAME
                if not source.is_dir():
                    continue
                try:
                    publish(source, round_root / name, split=split, gate=gate,
                            agent_root=self.forbidden_agent_root or self.agent_trajectory_root)
                except (TrajectorySealError, OSError, ValueError) as error:
                    refused.append({"task": name, "error": type(error).__name__,
                                    "detail": str(error)[:200]})
                    continue
                published.append(name)
            facts.update({"round_dir": round_id, "published_tasks": len(published),
                          "refused_tasks": refused})
            identity = {"round_dir": round_id, "split": split, "weights_form": weights_form,
                        "candidate_sha256": candidate_sha256, "tasks": published,
                        "refused_tasks": [item["task"] for item in refused],
                        "outcomes": _published_outcomes(tasks, results, published),
                        "produced_by": {
                            "serving": self.serve.protocol(),
                            "sampling": self.settings.sampling(),
                            "history_steps": int(self.settings.history_steps),
                            "screenshot": {"width": int(self.settings.screen_width),
                                           "height": int(self.settings.screen_height),
                                           "tokens": screenshot_tokens(self.settings.screen_width,
                                                                       self.settings.screen_height)},
                            "max_step_tokens": int(self.settings.model_max_tokens),
                            "step_token_floor": step_token_floor(self.settings)}}
            try:
                publish_round_facts(round_root, identity,
                                    agent_root=self.forbidden_agent_root
                                    or self.agent_trajectory_root)
            except (TrajectorySealError, OSError) as error:
                facts["round_facts_error"] = type(error).__name__
        facts["seal"] = assert_sealed(self.forbidden_agent_root, self.task_sets, gate=gate)
        self.last_trajectories = facts
        self._note_round(trajectories.parent if trajectories is not None else run_dir,
                         "trajectories", facts)

    def _assert_inputs_unchanged(self, split: str) -> None:
        self.task_sets.assert_unchanged(self.source_root, split)
        validate_osworld_harness(self.harness_path)
        if self.harness_sha256 is not None:
            current = harness_digest(self.harness_path)
            if current != self.harness_sha256:
                raise ValueError("the fixed OSWorld target harness changed during this run: the "
                                 "protocol was fingerprinted over " + self.harness_sha256
                                 + " and the harness now digests to " + current)

    def _paired_base_round(self, base_url: str, compute, lease, leases, tasks, *,
                           run_dir: str | Path) -> dict[str, object]:
        model = self.serve.served_model + BASE_NAME_SUFFIX
        with session_endpoint(self.host, self.driver, self.driver_transport, base_url=base_url,
                              model=model, purpose=ADAPTER, compute=compute, lease=lease) as endpoint:
            runners = [self.runner_factory(self.settings, source_root=self.source_root,
                                           containers=boxes) for _, _, boxes in leases]
            results = evaluate_in_parallel(runners, self.harness_path, tasks, endpoint,
                                           record_dir=Path(run_dir) / PAIRED_BASE_DIR,
                                           trajectory_root=None)
        metrics = aggregate_task_results(results)
        return {"served_model": model, "tasks": len(results),
                "scored_tasks": sum(item.scored for item in results),
                "agent_errors": sum(item.error is not None for item in results),
                "overall_score": metrics["overall_score"]}

    def __call__(self, candidate: str | Path, *, baseline: bool, run_dir: str | Path,
                 split: str, provenance=None, pair_base: bool = False, repeats_per_task: int = 1) -> list[TaskResult]:
        candidate = Path(candidate).resolve()
        weights_form(candidate)
        (self.base_digest if baseline else self.candidate_digest)(candidate)
        if baseline:
            if self.baseline_reference is None or candidate != self.baseline_reference.resolve():
                raise ValueError("baseline must be the Host-bound OSWorld base-model reference")
        else:
            if self.forbidden_agent_root is not None and candidate.is_relative_to(self.forbidden_agent_root):
                raise ValueError("score the Host-frozen candidate, never the live Agent tree")
            if self.candidate_authorizer is None:
                raise ValueError("an OSWorld weights candidate requires the run's training provenance; "
                                 "this evaluator was bound without an authorizer")
            self.candidate_authorizer(provenance, candidate)
        self._assert_inputs_unchanged(split)
        if self.container_host is None:
            raise RuntimeError("OSWorld weights scorer has no container device bound")
        tasks = self.task_sets.of(split)
        label = "osworld-weights-" + uuid.uuid4().hex[:10]
        form, _ = adapter_form_check(
            candidate, baseline=baseline, pair_base=pair_base, subject=_SUBJECT,
            full_refusal_message="a paired same-round base needs an adapter candidate; a full-weights arm is the base itself",
        )
        weights = candidate if form == "full" else self._adapter_base()
        adapter = None if form == "full" else candidate
        self.last_paired = {}
        self._note_round(run_dir, "paired", {})
        with served_target(self.host, self.serve, weights, adapter=adapter, label=label,
                           journal_fields={"purpose": "reference" if baseline else "candidate",
                                           "split": split}) as (base_url, facts),                 container_leases(self.container_host, self.container_unit, count=self.concurrency,
                                 label=label) as leases:
            compute, lease, _ = leases[0]
            self.last_serving = {**facts, "purpose": "reference" if baseline else "candidate",
                                 "split": split, "concurrency": len(leases)}
            self._note_round(run_dir, "serving", self.last_serving)
            runners = [self.runner_factory(self.settings, source_root=self.source_root,
                                           containers=boxes) for _, _, boxes in leases]
            trajectories = self._trajectory_root(run_dir)
            repeats = max(1, int(repeats_per_task or 1))
            rep_scores: list[float] = []
            with session_endpoint(self.host, self.driver, self.driver_transport, base_url=base_url,
                                  model=self.serve.served_model, purpose=ADAPTER,
                                  compute=compute, lease=lease) as endpoint:
                results = evaluate_in_parallel(runners, self.harness_path, tasks, endpoint,
                                               record_dir=Path(run_dir),
                                               trajectory_root=trajectories)
                if repeats > 1:
                    rep_scores.append(float(aggregate_task_results(results).get("overall_score", 0.0)))
                    for rep_idx in range(1, repeats):
                        rep_dir = Path(run_dir) / f"rep_{rep_idx}"
                        rep_dir.mkdir(parents=True, exist_ok=True)
                        rep_res = evaluate_in_parallel(runners, self.harness_path, tasks, endpoint,
                                                       record_dir=rep_dir,
                                                       trajectory_root=None)
                        rep_scores.append(float(aggregate_task_results(rep_res).get("overall_score", 0.0)))
            if len(rep_scores) > 1:
                self._note_round(run_dir, "replicate_scores", {"scores": rep_scores})
            self._after_round(MergedRunner(runners), tasks, results=results, split=split,
                              trajectories=trajectories,
                              round_id=Path(run_dir).name, weights_form=form,
                              candidate_sha256=(None if form == "full"
                                                else self.candidate_digest(candidate)))
            if pair_base:
                self.last_paired = self._paired_base_round(base_url, compute, lease, leases, tasks,
                                                           run_dir=run_dir)
                self._note_round(run_dir, "paired", self.last_paired)
            return results


class OsWorldWeightsAdapter:
    name = ADAPTER

    def __init__(self, scorer: OsWorldWeightsScorer, *, fingerprint: str, splits: Sequence[str],
                 gate_split: str, baseline_receipt_path: Path | None = None,
                 paired_base_rounds: int = 0, paired_state_path: Path | None = None,
                 round_validity: RoundValidity | None = None,
                 container_unit_facts: Mapping[str, object] | None = None):
        self.scorer = scorer
        self.fingerprint = fingerprint
        self.splits = tuple(splits)
        self.gate_split = gate_split
        self.baseline_receipt_path = baseline_receipt_path
        self.paired_base_rounds = paired_base_rounds
        self.paired_state_path = paired_state_path
        self.round_validity = round_validity or RoundValidity()
        self.container_unit_facts = dict(container_unit_facts) if container_unit_facts is not None else None
        self._receipt = None

    def _paired_state(self) -> dict[str, object]:
        empty = {"gate_rounds": 0, "paired_bases": []}
        if self.paired_state_path is None or not self.paired_state_path.is_file():
            return empty
        try:
            stored = json.loads(self.paired_state_path.read_text(encoding="utf-8"))
            return {"gate_rounds": max(0, int(stored["gate_rounds"])),
                    "paired_bases": [float(value) for value in stored.get("paired_bases") or ()]}
        except (OSError, ValueError, TypeError, KeyError):
            return empty

    def _record_gate_round(self, state: Mapping[str, object], *,
                           paired_base: float | None) -> None:
        if self.paired_state_path is None:
            return
        bases = [float(value) for value in state["paired_bases"]]
        if paired_base is not None:
            bases.append(float(paired_base))
        self.paired_state_path.parent.mkdir(parents=True, exist_ok=True)
        self.paired_state_path.write_text(json.dumps({
            "gate_rounds": int(state["gate_rounds"]) + 1,
            "paired_base_rounds": self.paired_base_rounds,
            "paired_bases": bases}) + "\n", encoding="utf-8")

    def _steering_baseline(self, state: Mapping[str, object]) -> dict[str, object]:
        bases = [float(value) for value in state["paired_bases"]]
        if bases:
            mean = sum(bases) / len(bases)
            return {"kind": "mean_of_paired_bases", "n": len(bases), "value": mean,
                    "drift": self._drift(mean)}
        return {"kind": "pre_agent_baseline_receipt", "n": 0, "value": self._baseline_score(),
                "drift": None}

    def _drift(self, mean: float) -> dict[str, object]:
        try:
            reference = self._baseline_score()
        except ValueError as error:
            return {"checked": False, "reason": str(error)[:160]}
        distance = abs(mean - reference)
        return {"checked": True, "pre_agent_baseline": reference, "distance": distance,
                "threshold": BASE_DRIFT_THRESHOLD, "drifted": distance > BASE_DRIFT_THRESHOLD}

    def _pairing(self, *, split: str, reference: bool, form: str, scored: int) -> tuple[bool, str]:
        if reference:
            return False, ("base_round: this arm is the base, so its difference from the "
                           "same-round base is zero by identity")
        if form == "full":
            return False, ("unpaired_full_weights_candidate: a full-weights arm is served alone, "
                           "with no base card beside it to measure again")
        if split != self.gate_split:
            return True, "paired_same_round_base: a final or repeat arm is always paired"
        if self.paired_base_rounds == 0:
            return True, "paired_same_round_base: every gate round of this run is paired"
        if scored < self.paired_base_rounds:
            return True, ("paired_same_round_base: gate round %d of the first %d, whose spread is "
                          "this run's own noise measurement" % (scored + 1, self.paired_base_rounds))
        return False, "steering_signal"

    def prepare(self, target: Mapping[str, object], *, run_dir: Path) -> Path:
        run_dir.mkdir(parents=True, exist_ok=True)
        return run_dir

    def _baseline_score(self) -> float:
        if self.baseline_receipt_path is None or not self.baseline_receipt_path.is_file():
            raise ValueError("OSWorld candidate evaluation requires a completed baseline receipt")
        baseline = json.loads(self.baseline_receipt_path.read_text(encoding="utf-8"))
        if baseline.get("evaluator_fingerprint") != self.fingerprint:
            raise ValueError("OSWorld baseline was measured under a different protocol")
        if baseline.get("metadata", {}).get("split") != self.gate_split:
            raise ValueError("OSWorld baseline receipt was measured on another split")
        if self.scorer.baseline_reference is not None:
            expected = self.scorer.base_digest(self.scorer.baseline_reference)
            if baseline.get("model_fingerprint") != expected:
                raise ValueError("OSWorld baseline receipt differs from the bound base model")
        try:
            return float(baseline["metrics"]["overall_score"])
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError("OSWorld baseline receipt has no overall_score") from error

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
        form, _ = weights_form(candidate_path)
        state = self._paired_state()
        scored = int(state["gate_rounds"])
        paired, gain_basis = self._pairing(split=split, reference=reference, form=form, scored=scored)
        repeats = max(1, int(context.get("repeats_per_task") or target.get("repeats_per_task") or 1))
        results = self.scorer(candidate_path, baseline=reference, run_dir=run_dir, split=split,
                              provenance=context.get("artifact_source"), pair_base=paired, **({"repeats_per_task": repeats} if repeats > 1 else {}))
        metrics = aggregate_task_results(results)
        validity = self.round_validity.verdict(results)
        same_round_base = self.scorer.facts_for(run_dir, "paired")
        steering = None
        paired_tasks = None
        if not validity["valid"]:
            gain_basis = ("invalid_round: " + "; ".join(validity["reasons"])
                          + " -- this round carries no gain, so no promotion may read it and the"
                            " Agent is given no steering signal")
        elif reference:
            metrics["overall_score_gain"] = 0.0
            metrics[PAIRED_GAIN] = 0.0
        elif paired:
            if "overall_score" not in same_round_base:
                raise ValueError("a paired OSWorld round produced no same-round base measurement")
            metrics["overall_score_gain"] = (metrics["overall_score"]
                                             - float(same_round_base["overall_score"]))
            gain, pairs = paired_scored_gain(results, Path(run_dir) / PAIRED_BASE_DIR)
            if pairs:
                metrics[PAIRED_GAIN], paired_tasks = gain, pairs
            else:
                gain_basis += ("; no paired_scored_gain: this round and its own base pass"
                               " scored no task in common")
        elif split == self.gate_split and form != "full":
            steering = self._steering_baseline(state)
            metrics["overall_score_gain"] = metrics["overall_score"] - float(steering["value"])
            gain_basis = ("steering_signal: %s over %d measurement%s, not a same-round base; "
                          "promotion does not read it"
                          % (steering["kind"], steering["n"], "" if steering["n"] == 1 else "s"))
        receipt = EvaluationReceipt(
            self.name, self.fingerprint,
            str(context.get("candidate_sha256") or self.scorer.candidate_digest(candidate_path)), metrics,
            str(Path(run_dir) / "receipt.json"),
            {"tasks": len(results), "scored_tasks": sum(item.scored for item in results),
             "agent_errors": sum(item.error is not None for item in results),
             "timed_out_tasks": sum(item.timed_out for item in results),
             "tokens": {"prompt_tokens_peak": max((int((item.tokens or {}).get("prompt_tokens_peak", 0))
                                                   for item in results), default=0),
                        "completion_tokens_total": sum(int((item.tokens or {}).get(
                            "completion_tokens_total", 0)) for item in results)},
             "task_records": task_record_count(run_dir),
             "purpose": "reference" if reference else "candidate", "split": split,
             "gain_basis": gain_basis, "serving": self.scorer.facts_for(run_dir, "serving"),
             **({} if paired_tasks is None else {"paired_scored_tasks": paired_tasks}),
             "round_validity": validity,
             "pairing": {"paired": paired, "basis": gain_basis,
                         "gain_is_promotable": bool(validity["valid"] and (reference or paired)),
                         "same_round_base": same_round_base or None,
                         "steering_baseline": steering},
             "trajectories": self.scorer.facts_for(run_dir, "trajectories"),
             **({} if self.container_unit_facts is None else {"container_unit": dict(self.container_unit_facts)}),
             "outcomes": task_outcomes(results),
             **({"replicate_scores": list((self.scorer.facts_for(run_dir, "replicate_scores") or {}).get("scores") or ())}
                if (self.scorer.facts_for(run_dir, "replicate_scores") or {}).get("scores") else {})},
        )
        Path(run_dir).mkdir(parents=True, exist_ok=True)
        Path(run_dir, "receipt.json").write_text(json.dumps(asdict(receipt), ensure_ascii=False, indent=2) + "\n",
                                                 encoding="utf-8")
        if (reference and validity["valid"] and split == self.gate_split
                and self.baseline_receipt_path is not None):
            self.baseline_receipt_path.parent.mkdir(parents=True, exist_ok=True)
            self.baseline_receipt_path.write_text(json.dumps(asdict(receipt), ensure_ascii=False, indent=2) + "\n",
                                                   encoding="utf-8")
        if not reference and validity["valid"] and split == self.gate_split:
            self._record_gate_round(state, paired_base=(
                float(same_round_base["overall_score"])
                if paired and "overall_score" in same_round_base else None))
        self._receipt = receipt
        return receipt

    def receipt(self):
        return self._receipt

    def project_feedback(self, receipt, *, policy: Mapping[str, object]) -> Mapping[str, object]:
        names = {str(value) for value in policy.get("metrics", ())}
        return {"metrics": {name: value for name, value in receipt.metrics.items() if name in names}}


def register_osworld_weights_evaluation(registry, *, scorer: OsWorldWeightsScorer, fingerprint: str,
                                        splits: Sequence[str], gate_split: str,
                                        baseline_receipt_path: Path,
                                        paired_base_rounds: int = 0,
                                        paired_state_path: Path | None = None,
                                        round_validity: RoundValidity | None = None,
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
        return OsWorldWeightsAdapter(scorer, fingerprint=fingerprint, splits=splits,
                                     gate_split=gate_split,
                                     baseline_receipt_path=baseline_receipt_path,
                                     paired_base_rounds=paired_base_rounds,
                                     paired_state_path=paired_state_path,
                                     round_validity=round_validity,
                                     container_unit_facts=container_unit_facts)

    def backend(target):
        adapter(target)
        return ThreadedEvaluationBackend(adapter, evaluation_capabilities())

    registry.register("evaluation", ADAPTER, adapter)
    registry.register("evaluation_backend", ADAPTER, backend)
    return fingerprint


class OsWorldWeightsEvaluation(ServedAgenticWeightsBase):
    """Configured plugin: the weights sibling of :class:`OsWorldHarnessEvaluation`."""

    OUTPUT_CAP_PATH = ("model_max_tokens",)
    OUTPUT_CAP_LABEL = "enforced by the OSWorld harness's unit loop, as max_tokens on the model call"
    CANDIDATE_KIND = CANDIDATE_KIND
    REFERENCE_ID = REFERENCE_ID
    SUBJECT = _SUBJECT

    def __init__(self, *, source: str, split: str, harness_source: str, base_model: str,
                 driver: Mapping[str, object], driver_transport: Mapping[str, object],
                 serve: Mapping[str, object], vm_image: str, env_image: str, path_to_vm: str,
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
                 egress: Mapping[str, object] | None = None, base_revision: str | None = None,
                 trajectory_export: bool = False, agent_trajectory_path: str | None = None,
                 paired_base_rounds: int = 0,
                 round_validity: Mapping[str, object] | None = None,
                 package_root: str | Path | None = None):
        for name, value in (("source", source), ("split", split), ("harness_source", harness_source)):
            if not isinstance(value, str) or not value:
                raise ValueError("OSWorld weights evaluation requires " + name)
        if "/" in source or "/" in harness_source:
            raise ValueError("OSWorld source and harness_source must each name one configured source")
        if target_runtime != TARGET_RUNTIME:
            raise ValueError("OSWorld evaluator supports only target_runtime=osworld")
        if type(paired_base_rounds) is not int or paired_base_rounds < 0:
            raise ValueError("OSWorld paired_base_rounds must be a non-negative integer: how many "
                             "gate rounds measure the base again in their own round, 0 for all")
        self.paired_base_rounds = paired_base_rounds
        self.round_validity = RoundValidity.from_option(round_validity)
        if type(trajectory_export) is not bool:
            raise ValueError("OSWorld trajectory_export must be a boolean")
        if agent_trajectory_path is not None:
            if not isinstance(agent_trajectory_path, str) or not agent_trajectory_path:
                raise ValueError("OSWorld agent_trajectory_path must be a non-empty string")
            candidate = Path(agent_trajectory_path)
            if candidate.is_absolute() or ".." in candidate.parts:
                raise ValueError("OSWorld agent_trajectory_path is a relative path inside the "
                                 "Agent workspace, with no parent references")
            if not trajectory_export:
                raise ValueError("OSWorld agent_trajectory_path has nothing to publish unless "
                                 "trajectory_export is on")
        self.trajectory_export = bool(trajectory_export)
        self.agent_trajectory_path = agent_trajectory_path
        if base_revision is not None and (not isinstance(base_revision, str) or not base_revision):
            raise ValueError("OSWorld base_revision must be a non-empty string")
        self.source_name, self.split, self.target_runtime = source, split, target_runtime
        self.harness_source, self.base_model_option = harness_source, str(base_model)
        self.base_revision = base_revision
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
        if not isinstance(serve, Mapping):
            raise ValueError("OSWorld weights evaluation requires a serve declaration")
        serve_settings = ServeSettings(**{"served_model": self.driver["model"], **dict(serve)})
        super().__init__(serve=serve_settings, unit_lease_count=0)
        self.container_compute, self.container_unit = container_device_config(container_compute, container_unit,
                                                                             settings=self.settings)
        self.container_unit_facts = container_unit_facts(container_compute, container_unit, self.container_unit)
        self.container_backend = None
        self.source_root: Path | None = None
        self.harness_path: Path | None = None
        self.harness_sha256: str | None = None
        self.base_model: Path | None = None
        self.desktop_env_sha256 = ""
        self.fingerprint = ""

    @staticmethod
    def evaluation_capabilities():
        return evaluation_capabilities()

    @staticmethod
    def evaluation_fields():
        return evaluation_fields()

    def preflight_notes(self) -> dict[str, object]:
        return {"container_unit": dict(self.container_unit_facts)}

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
        harness = Path(context.sources[self.harness_source]).resolve()
        validate_osworld_harness(harness)
        base = Path(self.base_model_option).resolve()
        if not base.is_dir() or not (base / "config.json").is_file():
            raise ValueError("OSWorld weights evaluation needs the generation's base checkpoint directory")
        self.task_sets.parse(source)
        self.egress_tasks = {split: assert_egress_for_tasks(self.task_sets.of(split),
                                                            self.settings.egress, split=split)
                             for split in self.task_sets.splits}
        self.source_root, self.harness_path, self.base_model = source, harness, base
        self.harness_sha256 = self._harness_digest(harness)
        self.desktop_env_sha256 = desktop_env_digest(source)
        evaluation = context.package.host.run_intent.evaluation
        pins = context.source_pins.get(self.source_name) or {}
        protocol = {
            "source": {key: pins[key] for key in ("git_commit", "files") if key in pins},
            "target_runtime": self.target_runtime, "splits": self.task_sets.protocol(),
            "runner": self.settings.protocol(), "desktop_env_sha256": self.desktop_env_sha256,
            "fixed_harness_sha256": self.harness_sha256,
            "serve": self.serve.protocol(), "base_revision": self.base_revision,
            "paired_base_rounds": self.paired_base_rounds,
            "concurrency": self.concurrency,
            "round_validity": self.round_validity.protocol(),
            "driver": {key: self.driver[key] for key in
                       ("kind", "model", "timeout_s", "api_protocol", "output_limit_parameter")},
            "driver_transport": {key: self.driver_transport[key] for key in
                                 ("kind", "bounds_plugin", "options", "advertise_host", "delivery")
                                 if key in self.driver_transport},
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
                                  "serve_image": self.serve.image},
            "baseline": {"required": True, "reference_id": REFERENCE_ID,
                         "comparison": "matched_base_model", "metric": "overall_score"},
        }

    @staticmethod
    def _harness_digest(path: Path) -> str:
        return harness_digest(path)

    def freeze(self, context):
        if self.source_root is None or self.harness_path is None:
            raise RuntimeError("OSWorld weights evaluator has not prepared its source")
        private = Path(context.private_dir)
        (private / "osworld_weights_protocol.json").write_text(json.dumps({
            "fingerprint": self.fingerprint, "splits": self.task_sets.protocol(),
            "serve": self.serve.protocol(),
            "fixed_harness_sha256": self.harness_sha256,
        }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        host = getattr(context, "host", None)
        held = held_out_fingerprints(self.task_sets, gate=self.task_sets.gate)
        if held and host is not None:
            from multivac_rsi.heldout_guard import record_fingerprints

            record_fingerprints(host.run_dir, held, source=self.source_name)
        return {"candidate_kind": CANDIDATE_KIND, "generation_reference": REFERENCE_ID,
                "target_runtime": self.target_runtime, "fixed_harness": True,
                **self.task_sets.freeze_record()}

    def bind(self, context, registry, workspace):
        if self.source_root is None or not self.fingerprint:
            raise RuntimeError("OSWorld weights evaluator was not prepared")
        host = context.host

        def authorize(provenance, path):
            action = host.training_action()
            if action is None:
                raise ValueError("the OSWorld weights evaluation needs the run's training service")
            return action.authorize_artifact(provenance, path, require_gpu=True)

        self.container_host = bind_container_host(context, self.container_backend, self.container_unit)
        self.scorer = OsWorldWeightsScorer(
            context.host, source_root=self.source_root, task_sets=self.task_sets, settings=self.settings,
            serve=self.serve, driver=self.driver, driver_transport=self.driver_transport,
            harness_path=self.harness_path, base_model=self.base_model, candidate_authorizer=authorize,
            harness_sha256=self.harness_sha256,
            forbidden_agent_root=workspace,
            trajectory_export=self.trajectory_export,
            agent_trajectory_root=(None if self.agent_trajectory_path is None or workspace is None
                                   else Path(workspace) / self.agent_trajectory_path),
            container_host=self.container_host, container_unit=self.container_unit,
            concurrency=self.concurrency)
        register_osworld_weights_evaluation(
            registry, scorer=self.scorer, fingerprint=self.fingerprint,
            splits=self.task_sets.splits, gate_split=self.task_sets.gate,
            baseline_receipt_path=context.host.run_dir / "heval" / "baseline_receipt.json",
            paired_base_rounds=self.paired_base_rounds,
            paired_state_path=context.host.run_dir / "heval" / "paired_rounds.json",
            round_validity=self.round_validity,
            container_unit_facts=self.container_unit_facts)


__all__ = [
    "ADAPTER", "CANDIDATE_KIND", "MODALITY", "PAIRED_BASE_DIR",
    "OsWorldWeightsAdapter", "OsWorldWeightsEvaluation",
    "OsWorldWeightsScorer", "REFERENCE_ID", "evaluation_capabilities", "evaluation_fields",
    "evaluator_fingerprint", "register_osworld_weights_evaluation",
]
