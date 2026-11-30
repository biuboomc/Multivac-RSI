"""Host-owned WildClawBench scoring of a weights candidate, served on a GPU lease.

Sibling of :mod:`evaluation`. Everything about the task is that module's and is
reused here: the pinned upstream tree, the task profiles, the container device,
the target and verifier containers per task, the grader, the per-task records,
the paired comparison. Three things differ, and only three.

* **The candidate is weights** -- a PEFT adapter directory, the form an adapter
  chain produces, or a full checkpoint -- not a harness tree.
* **The target's model is served by this evaluator** on a lease of its own
  (:func:`multivac_rsi_evals_harness_support.served_weights.served_target`),
  because a candidate adapter exists only after training and no configuration
  could name it. The harness variants name an external model instead; the
  containers reach either one the same way, through the Host's own metered
  proxy, so nothing about the task changes.
* **The harness is fixed** for every round: the tree the run configuration
  binds as this evaluation's ``harness_source``. So a round measures the
  weights and nothing else, and the harness variant of this same task
  (``candidate_kind: agent_harness``, same tasks, same containers, same
  grader) is its matched arm in the acceptance matrix.

**Two splits, disjoint.** Attempts are scored on ``gate_n1_v1`` (one task per
domain) and the final arms on ``domains_n2_v1`` (two per domain); which is
which is the configuration's, and :class:`TaskSets` refuses two splits that
share a task. A weights attempt costs a training job plus a pass with a card
held throughout, so the set every attempt is measured on cannot be the set that
decides the run -- and if it were, the Agent would be tuning the weights
against the measurement.

**The gain is a paired difference, measured in the round itself.** With an
adapter candidate, vLLM answers under two names at once -- the adapter under
the stable served name, the base it was trained from under that name plus
``-base`` -- so one card and one weight transfer measure both arms: the
candidate's pass over the task set, then the same tasks again against this
round's own base. ``paired_scored_gain`` is that difference over the tasks both
arms scored, which is the metric promotion reads, and the receipt carries both
passes. ``overall_score_gain`` beside it is the unpaired headline against the
pre-Agent reference round, which carries that round's drift inside it and is
there for continuity with the harness variant's receipts.

A reference round (``purpose: reference``) serves the base alone and reports
both gains as zero by construction: it is the arm everything else is measured
against. ``baseline_before_agent`` is what runs it, and it doubles as the
proof that the whole loop -- card, server, containers, grader -- works before
the Agent spends an attempt finding out.

What this module does **not** do: publish trajectories. The WildClaw runner
exports no per-step trace, so the Agent's training data here is whatever the
Agent itself writes under ``data/``; unlike the OSWorld weights variant there
is no Host-published copy of the evaluated rounds to learn from. That is a
property of the task, not a choice made here, and it is why this run's
``--check-only`` says the held-out guard registers the final split and nothing
more.
"""
from __future__ import annotations

from contextlib import ExitStack, contextmanager
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
from typing import Callable, Mapping, Sequence

import multivac_rsi  # noqa: F401  -- puts this tree's plugins/*/src on sys.path

from multivac_rsi_evals_harness_support.served_weights import (
    BASE_NAME_SUFFIX,
    ServeSettings as _ServeSettings,
    served_target,
    weights_form as _weights_form,
)

from .evaluation import (
    PAIRED_GAIN,
    _load_task_profile,
    _safe_source_pin,
    _validate_profile_source_coverage,
    assert_lease_wall_fits,
    assert_round_fits_its_units,
    bind_container_host,
    concurrency_option,
    container_device_config,
    container_leases,
    create_container_backend,
    evaluate_in_parallel,
    judge_driver_protocol,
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
#: The reference every arm is compared with: the generation's own base weights,
#: unmodified. Named the way an adapter chain names it.
REFERENCE_ID = "pristine_model"
TARGET_RUNTIME = "openclaw"
#: What the target is: an agent in a container, driven over an OpenAI-compatible
#: endpoint. No screenshots, so the modality is the harness variant's.
MODALITY = "agent"
#: Where a paired round keeps the base pass's per-task records: beside the
#: candidate's, under a name the ``task-*/`` glob does not reach, so the
#: receipt's record count stays the candidate's own.
PAIRED_BASE_DIR = "paired-base"
#: What this evaluation is called in a refusal about serving its target.
SUBJECT = "WildClaw"


@dataclass(frozen=True)
class ServeSettings(_ServeSettings):
    """The shared serving settings with this package's names.

    Only the defaults differ: a WildClaw round's refusals say WildClaw, its
    weights and adapter land on WildClaw paths inside the lease, and its key
    lives in a variable of its own -- so two evaluations serving at once never
    read each other's.
    """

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
        # The serving of the candidate is this protocol's as much as the task
        # loop is: the arm measured is "these weights, served this way".
        "multivac_rsi_evals_harness_support/served_weights.py": _sha256(Path(served_weights.__file__)),
        "multivac_rsi/driver_file_bridge.py": _sha256(Path(driver_file_bridge.__file__)),
        "multivac_rsi/compute/containers.py": _sha256(Path(containers.__file__)),
        "multivac_rsi/compute/egress.py": _sha256(Path(egress.__file__)),
    }
    manifest = {"sources": sources, "protocol": dict(protocol)}
    encoded = json.dumps(manifest, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                         allow_nan=False)
    return "wildclawbench-openclaw-weights@sha256:" + hashlib.sha256(encoded.encode("utf-8")).hexdigest()


class TaskSets:
    """The pinned task set of every split this evaluator answers for.

    A weights run scores its attempts on one split and its final arms on
    another, and the two must be disjoint: an attempt costs a training job plus
    a pass with a card held throughout, so the attempts cannot run on the set
    that decides the run, and if they did the Agent would be tuning against the
    measurement. Every task of every split is in the protocol the fingerprint
    covers, so a configuration cannot quietly move either set.

    Not shared with the OSWorld class of the same name: that one reads
    OSWorld's profile shape through its own runner, and the two benchmarks
    disagree about where a profile keeps its upstream pin and what parsing a
    task takes.
    """

    def __init__(self, profiles: Mapping[str, Mapping[str, object]], *, gate: str):
        if not profiles:
            raise ValueError("a WildClaw weights evaluator binds at least one task set")
        if gate not in profiles:
            raise ValueError("the WildClaw split a run scores its attempts on must be one of its profiles")
        if set(profiles) == {gate}:
            # The gate split alone is not a configuration this evaluation can
            # run: ``freeze`` registers every split that is not the gate, so
            # there would be nothing to register, and the platform's answer to
            # a weights run with no held-out record is to note that no check
            # was performed and let the training proceed. The run would train
            # against the set that scores it with nothing watching.
            raise ValueError("a WildClaw weights evaluator binds a held-out split besides the gate "
                             "split its attempts are scored on: with the gate split alone nothing "
                             "is registered with the run's training guard")
        self.profiles = {split: dict(profile) for split, profile in profiles.items()}
        self.gate = gate
        self.tasks: dict[str, tuple[TaskSpec, ...]] = {}
        self.manifests: dict[str, Mapping[str, object]] = {}

    @classmethod
    def load(cls, profile_names: Sequence[str], *, gate: str) -> "TaskSets":
        names = [str(name) for name in profile_names]
        if not names or len(set(names)) != len(names):
            raise ValueError("WildClaw task_profiles must name at least one profile, each once")
        return cls({name: _load_task_profile(name) for name in names}, gate=gate)

    @property
    def splits(self) -> tuple[str, ...]:
        return tuple(self.profiles)

    def upstream_commit(self) -> str:
        commits = {profile["upstream_git_commit"] for profile in self.profiles.values()}
        if len(commits) != 1:
            raise ValueError("WildClaw task profiles pin different upstream revisions")
        return commits.pop()

    def parse(self, source_root: Path) -> None:
        """Verify every task of every split against the configured source."""
        seen: dict[str, str] = {}
        for split, profile in self.profiles.items():
            _validate_profile_source_coverage(profile, source_root)
            tasks = []
            for relative in profile["task_paths"]:
                safe = Path(relative)
                if safe.is_absolute() or ".." in safe.parts or "\\" in relative:
                    raise ValueError("WildClaw task_paths must stay inside the source")
                tasks.append(parse_task(source_root / safe, source_root=source_root))
            for task in tasks:
                if task.id in seen and seen[task.id] != split:
                    raise ValueError("WildClaw splits " + seen[task.id] + " and " + split
                                     + " share a task: an attempt split and a held-out split must "
                                     "be disjoint")
                seen[task.id] = split
            self.tasks[split] = tuple(tasks)
            self.manifests[split] = task_input_manifest(self.tasks[split], source_root=source_root)

    def of(self, split: str) -> tuple[TaskSpec, ...]:
        if split not in self.tasks:
            raise ValueError("this WildClaw evaluator binds no task set for split " + repr(split))
        return self.tasks[split]

    def manifest(self, split: str) -> Mapping[str, object]:
        if split not in self.manifests:
            raise ValueError("this WildClaw evaluator binds no task set for split " + repr(split))
        return self.manifests[split]

    def assert_unchanged(self, source_root: Path, split: str) -> None:
        if task_input_manifest(self.of(split), source_root=source_root) != self.manifest(split):
            raise ValueError("WildClaw task source changed after the evaluator was prepared")

    def protocol(self) -> dict[str, object]:
        return {"gate": self.gate,
                "profiles": {split: {key: profile[key] for key in
                                     ("id", "sha256", "upstream_git_commit", "upstream_dataset_revision")}
                             for split, profile in sorted(self.profiles.items())},
                "input_manifests": {split: self.manifests[split] for split in sorted(self.manifests)}}

    def freeze_record(self) -> dict[str, object]:
        return {"gate_split": self.gate,
                "task_counts": {split: len(tasks) for split, tasks in sorted(self.tasks.items())}}


class WildClawBenchWeightsScorer:
    """Host-only candidate runner: one serving lease, then the sibling's containers.

    The weights are served on a card of this scorer's own for the length of a
    round, and the task units reach that server the way they reach any model --
    through the Host's own metered proxy on the control host. The containers,
    the grader and the per-task records are :mod:`evaluation`'s, unchanged.
    """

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
        self.base_model = Path(base_model).resolve()
        self.candidate_authorizer = candidate_authorizer
        self.harness_sha256 = harness_sha256
        self.forbidden_agent_root = (Path(forbidden_agent_root).resolve()
                                     if forbidden_agent_root is not None else None)
        self.runner_factory = runner_factory
        self.pair_base = bool(pair_base)
        #: Bound by ``reference_bound``: the base checkpoint a reference round serves.
        self.baseline_reference: Path | None = None

    # -- identities ----------------------------------------------------------
    def candidate_digest(self, path: str | Path) -> str:
        from multivac_rsi.monitor import payload_digest

        weights_form(Path(path))
        return payload_digest(kind=CANDIDATE_KIND, answers={}, path=Path(path))

    def base_digest(self, path: Path) -> str:
        return self.candidate_digest(path)

    # -- the endpoint a unit reaches ----------------------------------------
    @contextmanager
    def _served_session_driver(self, compute, lease, *, base_url: str, model: str):
        """One unit's metered endpoint over the target this round serves.

        The unit never reaches the server: it reaches the Host's proxy, which
        counts the call and forwards it. What changes for a served target is
        only where the proxy forwards to, which model name it asks for, and
        that the key it uses is the one the server was started with -- never a
        Host credential a configuration names, which is why the configurations
        name none.
        """
        from multivac_rsi.agent_driver import AgentDriverSpec
        from multivac_rsi.driver_transport import budgeted_endpoint

        shared = {}
        if self.driver_transport.get("delivery") == "shared_file":
            shared = {"shared_root": compute.host_mount_path(lease),
                      "consumer_shared_root": compute.agent_mount_path(lease)}

        def proxied(endpoint):
            return ProxyEndpoint(endpoint.base_url, endpoint.api_key, endpoint.model, endpoint.scope_id,
                                 operation=endpoint.operation, transport=endpoint.delivery,
                                 bridge_root=endpoint.bridge_root)

        spec = AgentDriverSpec(**{**self.driver, "base_url": base_url, "model": model,
                                  "api_key_env": self.serve.key_env})
        with ExitStack() as stack:
            agent = stack.enter_context(budgeted_endpoint(self.host, spec, self.driver_transport,
                                                          purpose=ADAPTER, **shared))
            judge = None
            if self.judge_driver_transport is not None:
                judge_spec = AgentDriverSpec(**self.judge_driver) if self.judge_driver is not None else spec
                judge = proxied(stack.enter_context(budgeted_endpoint(
                    self.host, judge_spec, self.judge_driver_transport, purpose=ADAPTER + "_judge",
                    **shared)))
            yield proxied(agent), judge

    # -- one pass over a task set -------------------------------------------
    def _pass(self, tasks, *, base_url: str, model: str, evidence_dir: Path) -> list[TaskResult]:
        """The fixed harness over these tasks, against the model name given.

        The units are this pass's own and are released when it ends: a paired
        round runs two passes one after the other, and holding the first
        pass's leases through the second would double what the round holds at
        once -- past the demand ``required_gpu_leases`` declared and past the
        evaluator Host's own ceiling. The serving lease is the one thing held
        across both, because both passes ask the same server.
        """
        with ExitStack() as stack:
            units = []
            for compute, lease, boxes in stack.enter_context(
                    container_leases(self.container_host, self.container_unit, count=self.concurrency)):
                endpoint, judge = stack.enter_context(
                    self._served_session_driver(compute, lease, base_url=base_url, model=model))
                units.append((self.runner_factory(self.settings, source_root=self.source_root,
                                                  containers=boxes), endpoint, judge))
            return evaluate_in_parallel(units, self.harness_path, tasks, evidence_dir=evidence_dir)

    def __call__(self, candidate: str | Path, *, baseline: bool, run_dir: str | Path, split: str,
                 provenance=None) -> tuple[list[TaskResult], list[TaskResult] | None, dict]:
        """``(results, paired_base_results, facts)`` for one round on one split.

        The reference round serves the base alone and has nothing to pair with
        -- it *is* the thing other rounds are paired against. A candidate round
        serves its adapter over the base it was trained from, and when both
        names are on one server it measures the base again over the same tasks
        in the same round, which is the difference promotion reads.
        """
        candidate = Path(candidate).resolve()
        tasks = self.task_sets.of(split)
        self.task_sets.assert_unchanged(self.source_root, split)
        form, _rank = weights_form(candidate)
        if baseline:
            if self.baseline_reference is None or candidate != self.baseline_reference.resolve():
                raise ValueError("the WildClaw weights reference must be the Host-bound base checkpoint")
            if form != "full":
                raise ValueError("the WildClaw weights reference is a full base checkpoint")
        else:
            if self.forbidden_agent_root is not None and candidate.is_relative_to(self.forbidden_agent_root):
                raise ValueError("score the Host-frozen candidate, never the live Agent tree")
            if provenance is None:
                raise ValueError("a WildClaw weights candidate requires the run's training provenance; "
                                 "a weights attempt is scored only through its training job")
            self.candidate_authorizer(provenance, candidate)
        if not baseline and self.pair_base and form != "adapter":
            # Refused before a card is held, not after a whole pass: the gain
            # this evaluation reports is a difference against the base inside
            # the same round, and only an adapter over that base can be served
            # under two names at once. A full checkpoint has no paired arm, so
            # there is nothing to report and nothing to serve it for.
            raise ValueError(
                "a WildClaw weights candidate is paired against the base it was trained from in its "
                "own round, which needs a PEFT adapter candidate served over that base; this "
                "candidate is a full checkpoint. The training service has to produce a PEFT adapter "
                "over the generation's base checkpoint: a merged or full checkpoint has no second "
                "name to serve its base under, so there is no round to measure it in.")
        weights = candidate if baseline or form != "adapter" else self.base_model
        adapter = None if baseline or form != "adapter" else candidate
        run_dir = Path(run_dir)
        with ExitStack() as stack:
            base_url, facts = stack.enter_context(
                served_target(self.host, self.serve, weights, adapter=adapter,
                              journal_fields={"split": split, "round_dir": run_dir.name}))
            results = self._pass(tasks, base_url=base_url, model=self.serve.served_model,
                                 evidence_dir=run_dir)
            paired = None
            if adapter is not None and self.pair_base:
                paired = self._pass(tasks, base_url=base_url,
                                    model=self.serve.served_model + BASE_NAME_SUFFIX,
                                    evidence_dir=run_dir / PAIRED_BASE_DIR)
        return results, paired, {**facts, "split": split, "fixed_harness_sha256": self.harness_sha256}


class WildClawBenchWeightsAdapter:
    """EvaluationAdapter bridge: a weights directory -> aggregate WildClaw metrics."""

    name = ADAPTER

    def __init__(self, scorer: WildClawBenchWeightsScorer, *, fingerprint: str,
                 splits: Sequence[str], gate_split: str,
                 baseline_receipt_path: Path | None = None):
        self.scorer = scorer
        self.fingerprint = fingerprint
        self.splits = tuple(splits)
        self.gate_split = gate_split
        self.baseline_receipt_path = baseline_receipt_path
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
        results, paired, facts = self.scorer(candidate_path, baseline=reference, run_dir=run_dir,
                                             split=split,
                                             provenance=context.get("artifact_source"))
        metrics = aggregate_task_results(results)
        paired_tasks = None
        pairing = "reference"
        if reference:
            # The arm everything is measured against: its own gain is zero by
            # construction, and promotion subtracts it.
            metrics["overall_score_gain"] = 0.0
            metrics[PAIRED_GAIN] = 0.0
        else:
            metrics["overall_score_gain"] = metrics["overall_score"] - self._baseline_score()
            if paired is None:
                # pair_base off: the comparison would be against a round
                # measured earlier, which is a different quantity under the
                # same name. The scorer refuses an unpairable candidate before
                # a card is held, so reaching here means the configuration
                # turned pairing off.
                raise ValueError(
                    "this WildClaw weights round measured no base of its own, so it has no paired "
                    "gain: pair_base is off. A difference against a round measured earlier carries "
                    "that round's drift and is not what " + PAIRED_GAIN + " names.")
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
                   {"paired_base": aggregate_task_results(paired),
                    "paired_base_scored_tasks": sum(result.scored for result in paired)}),
                "served": {key: facts[key] for key in ("form", "adapter_rank", "served_model", "gpu")
                           if key in facts},
                "fixed_harness_sha256": facts.get("fixed_harness_sha256"),
                "outcomes": task_outcomes(results),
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
                                              baseline_receipt_path: Path) -> str:
    """Register the package-local weights adapter and its asynchronous backend."""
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
                                           baseline_receipt_path=baseline_receipt_path)

    def backend(target):
        adapter(target)
        return ThreadedEvaluationBackend(adapter, evaluation_capabilities())

    registry.register("evaluation", ADAPTER, adapter)
    registry.register("evaluation_backend", ADAPTER, backend)
    return fingerprint


class WildClawBenchWeightsEvaluation:
    """Configured plugin: the weights sibling of :class:`evaluation.WildClawBenchEvaluation`."""

    #: Every candidate round pairs against the base inside itself, so the final
    #: protocol does not have to measure a reference arm before each repeat.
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
                 base_revision: str | None = None, pair_base: bool = True):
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
            # Refused here rather than by ``score()``: with pairing off a round
            # runs its candidate pass with the serving lease held over the
            # whole split and only then has no gain to report. Nothing about
            # that depends on the run, so it is a configuration error. There is
            # no across-rounds mode to fall back to -- that difference carries
            # the earlier round's drift, which is the reason this evaluation
            # pairs inside the round.
            raise ValueError("WildClaw weights pair_base cannot be turned off: every round's gain is "
                             "the difference against the base served in that same round, so a round "
                             "without its base pass has no " + PAIRED_GAIN + " to report. Leave "
                             "pair_base unset and let the training service produce an adapter.")
        if task_profiles is None:
            # Not defaulted: the default was the gate split alone, and the
            # registration a weights run depends on is of the splits that are
            # *not* the gate.
            raise ValueError("WildClaw weights evaluation requires task_profiles naming both the "
                             "split its attempts are scored on and the held-out split its final "
                             "arms are scored on, for instance "
                             "task_profiles [\"gate_n1_v1\", \"domains_n2_v1\"] with split "
                             "gate_n1_v1")
        if base_revision is not None and (not isinstance(base_revision, str) or not base_revision):
            raise ValueError("WildClaw base_revision must be a non-empty string")
        self.source_name, self.split, self.target_runtime = source, split, target_runtime
        self.harness_source, self.base_model_option = harness_source, str(base_model)
        self.base_revision = base_revision
        self.pair_base = pair_base
        self.task_sets = TaskSets.load(task_profiles, gate=split)
        self.container_compute, self.container_unit = container_device_config(
            container_compute, container_unit, cpu=cpu, mem_gb=mem_gb)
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
        self.serve = ServeSettings(**{"served_model": self.driver["model"], **dict(serve)})
        self.resolver = None
        self.container_backend = None
        self.container_host = None
        self.source_root: Path | None = None
        self.harness_path: Path | None = None
        self.harness_sha256: str | None = None
        self.base_model: Path | None = None
        self.fingerprint = ""
        self.scorer: WildClawBenchWeightsScorer | None = None

    def configure_compute(self, resolver):
        self.resolver = resolver

    @staticmethod
    def evaluation_capabilities():
        return evaluation_capabilities()

    @staticmethod
    def evaluation_fields():
        return evaluation_fields()

    @staticmethod
    def required_candidate_producer():
        """Weights, and the only thing here that may produce them is the run's training service."""
        return "training_service"

    def required_gpu_leases(self):
        """One deploy lease per round for the candidate's own server, plus the task units.

        The serving lease is held for the whole round -- both passes of a
        paired round -- so it overlaps the units rather than following them.
        """
        return [{"gpu": self.serve.gpu, "role": "deploy",
                 "label": "the candidate's weights served for one round"},
                *({"gpu": 0, "role": "heval", "label": "container task unit %d" % index}
                  for index in range(1, self.concurrency + 1))]

    def prepare(self, context):
        from multivac_rsi.agent_cpu import assert_image_digest_pinned

        from .openclaw_harness import validate_openclaw_harness

        # Refused here, before any source, proxy or lease exists.
        self.container_backend = create_container_backend(self.resolver, self.container_compute)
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
            # Per pass: a paired round runs two passes, each on units of its
            # own, so what one lease must outlast is one pass over one split.
            assert_lease_wall_fits(self.task_sets.of(split), settings=self.settings,
                                   unit=self.container_unit, concurrency=self.concurrency)
        self.source_root, self.harness_path, self.base_model = source, harness, base
        self.harness_sha256 = _harness_digest(harness)
        evaluation = context.package.host.run_intent.evaluation
        protocol = {
            "source": _safe_source_pin(context.source_pins.get(self.source_name)),
            "target_runtime": self.target_runtime,
            "splits": self.task_sets.protocol(),
            "concurrency": self.concurrency,
            "runner": self.settings.protocol(),
            # The harness is fixed for every round of a weights run, so it is
            # part of the protocol, not of the candidate.
            "fixed_harness_sha256": self.harness_sha256,
            "serve": self.serve.protocol(),
            "base_revision": self.base_revision,
            # How the gain is measured is part of the protocol a fingerprint
            # covers: a run that paired differently did not measure the same
            # quantity, and its receipts may not be compared with these.
            "pair_base": self.pair_base,
            "driver": {key: self.driver[key] for key in ("kind", "model", "timeout_s", "api_protocol",
                                                         "output_limit_parameter", "reasoning_allowance")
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
        # Register every split no Agent sees with the run's training guard.
        # This is a weights run: the Agent writes the training data, and every
        # snapshot it submits is compared against this record before it is
        # accepted (``multivac_rsi.training_action``). Without the record the run
        # states that no check was performed; what the record can and cannot
        # catch is in ``held_out_fingerprints``.
        host = getattr(context, "host", None)
        held: list[dict] = []
        for split in self.task_sets.splits:
            if split == self.task_sets.gate:
                # The gate set is what the Agent is scored on every attempt and
                # is a steering signal, not the verdict: it is not a held-out
                # set and is not registered as one. The final split is.
                continue
            held.extend(held_out_fingerprints(self.task_sets.of(split), split=split))
        # Refused rather than skipped. A configuration with no held-out split is
        # already refused when it is read, so reaching this means the
        # fingerprints of a split that exists came back empty -- and the
        # platform's answer to a weights run with no record is to note that no
        # check was performed and carry on, which on this path means training
        # against the set that decides the run with nothing watching.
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
            """The run's own training service must own this candidate, on a released GPU job."""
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
            baseline_receipt_path=host.run_dir / "heval" / "baseline_receipt.json")

    def reference_bound(self, reference_id, path):
        if reference_id != REFERENCE_ID or self.scorer is None:
            raise ValueError("unexpected WildClaw weights reference binding")
        form, _ = weights_form(Path(path))
        if form != "full":
            raise ValueError("the WildClaw weights reference is a full base checkpoint")
        self.scorer.baseline_reference = Path(path)

    def candidate_digest(self, path):
        if self.scorer is not None:
            return self.scorer.candidate_digest(path)
        from multivac_rsi.monitor import payload_digest

        weights_form(Path(path))
        return payload_digest(kind=CANDIDATE_KIND, answers={}, path=Path(path))

    def close(self, context):
        if self.container_host is not None:
            self.container_host.close()

    @classmethod
    def enforced_output_cap(cls, options):
        """Return the enforced completion cap from ``model_max_tokens``."""
        from multivac_rsi.training import read_positive_int_path

        found = read_positive_int_path(options, ("model_max_tokens",))
        return (found[0], f"{found[1]} (enforced by the WildClaw OpenClaw target config, as maxTokens on the model call)") if found else None


def _harness_digest(path: Path) -> str:
    """The fixed target harness's identity, over its bytes and its paths."""
    from .runner import tree_sha256

    return tree_sha256(path)


__all__ = [
    "ADAPTER", "CANDIDATE_KIND", "MODALITY", "PAIRED_BASE_DIR", "REFERENCE_ID", "SUBJECT",
    "ServeSettings", "TaskSets", "WildClawBenchWeightsAdapter", "WildClawBenchWeightsEvaluation",
    "WildClawBenchWeightsScorer", "evaluation_capabilities", "evaluation_fields",
    "evaluator_fingerprint", "register_wildclawbench_weights_evaluation", "weights_form",
]
