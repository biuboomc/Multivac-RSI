"""Host-owned OSWorld evaluation for a weights candidate served on a GPU lease.

Sibling of :mod:`evaluation`. Everything about the desktop task is that
module's and is reused here byte for byte through :mod:`runner`: the pinned
upstream tree, the task profiles, the loop container, the nested VM per task,
the JSON action dialect, the per-task records. Two things differ, and only two.

* **The candidate is weights** -- a PEFT adapter directory (the form an adapter
  chain produces) or a full checkpoint -- not a harness tree.
* **The target model is served by this evaluator** on its own lease
  (:func:`target_serving.served_target`), because a candidate adapter exists
  only after training and no configuration could name it.

The harness the target runs under is **fixed** for every round: the tree the
run configuration binds as the evaluation's harness source. So a round measures
the weights and nothing else, and the harness variant of this same task
(``candidate_kind: agent_harness``, same profiles, same loop, same action
dialect, its target served the same way) is its matched arm in the acceptance
matrix.

One server, two names, one card: with an adapter candidate vLLM answers for the
adapter under the stable served name while the base keeps a name of its own, so
a generation's candidate arm and its ``pristine_model`` arm run on one card with
one weight transfer, and the name the desktop Agent requests never changes.

Two splits, one evaluator. Attempts are scored on the practice split and the
final arms on the held-out one; which is which is the configuration's
(``task_profiles`` and ``split``), and :class:`target_serving.TaskSets` refuses
two splits that share a task. ``overall_score_gain`` is a gate-split metric: the
Host measures the reference on that split before the Agent starts, so the gain
has a reference to be a gain over. The held-out split has no such reference
round -- its two arms (``selected`` and ``pristine_model``) are the comparison --
so a receipt from it carries no gain rather than a zero that would read as one.

What this module does **not** do: export the target's trajectories. The loop
keeps screenshots, prompts and replies inside its container by design, and a
per-task record carries scalars and bounded file references only. So the
verified-successful-trajectory training data a weights generation really wants
has no path out of the unit yet. A run configured against this evaluator today
proves the training/serving/scoring handoff, not self-distillation from its own
successes.
"""
from __future__ import annotations

from dataclasses import asdict
import hashlib
import json
from pathlib import Path
from typing import Mapping, Sequence
import uuid

from .evaluation import (
    bind_container_host,
    container_device_config,
    container_lease,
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
    desktop_env_digest,
    task_record_dirname,
    validate_osworld_harness,
)
from .target_serving import ServeSettings, TaskSets, served_target, session_endpoint, weights_form
from .trajectory_seal import (TRAJECTORY_DIRNAME, assert_outside_agent_tree, assert_sealed,
                              publish, publishable)


#: The configuration names the fixed target harness by *source* id, in an
#: option called ``harness_source`` rather than ``harness``: a key named
#: ``harness`` anywhere in an example document is read as an agent-harness
#: engine name (``tests/test_harness_registry.py``), and a source id is not one.
ADAPTER = "osworld_weights"
CANDIDATE_KIND = "weights"
#: The reference every arm is compared with: the generation's own base weights,
#: unmodified. Named the way an adapter chain names it, so the final protocol's
#: two arms read as "selected adapter" against "the model it was trained from".
REFERENCE_ID = "pristine_model"
#: What the target is: a desktop task driven by one screenshot per step.
MODALITY = "vision"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def evaluation_capabilities():
    """The capabilities of the backend :func:`register_osworld_weights_evaluation` registers.

    Declared so the launch check can refuse an impossible run before any lease
    (``rsiplat.evaluation_preflight``): an evaluation that scores
    ``agent_harness`` under a run whose training produces weights is the failure
    that otherwise appears at ``train.evaluate``, hours in.
    """
    from rsiplat.evaluation_backend import EvaluationCapabilities

    return EvaluationCapabilities(name=ADAPTER, modalities=frozenset({MODALITY}),
                                  candidate_kinds=frozenset({CANDIDATE_KIND}))


def evaluation_fields() -> dict[str, object]:
    """The capability fields :meth:`OsWorldWeightsEvaluation.prepare` sets on the target."""
    return {"adapter": ADAPTER, "modality": MODALITY, "candidate_kind": CANDIDATE_KIND,
            "execution_mode": "async", "required_capabilities": ["asynchronous"],
            "backend_api_version": "rsiplat.evaluation_backend.v1"}


def evaluator_fingerprint(protocol: Mapping[str, object]) -> str:
    from rsiplat import driver_file_bridge
    from rsiplat.compute import containers, egress

    sources = {
        "weights_evaluation.py": _sha256(Path(__file__)),
        "target_serving.py": _sha256(Path(__file__).with_name("target_serving.py")),
        "runner.py": _sha256(Path(__file__).with_name("runner.py")),
        "unit_loop.py": _sha256(Path(__file__).with_name("unit_loop.py")),
        "rsiplat/driver_file_bridge.py": _sha256(Path(driver_file_bridge.__file__)),
        "rsiplat/compute/containers.py": _sha256(Path(containers.__file__)),
        "rsiplat/compute/egress.py": _sha256(Path(egress.__file__)),
    }
    payload = json.dumps({"sources": sources, "protocol": dict(protocol)}, ensure_ascii=False,
                         sort_keys=True, separators=(",", ":")).encode("utf-8")
    return "osworld-weights@sha256:" + hashlib.sha256(payload).hexdigest()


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
                 agent_trajectory_root: str | Path | None = None):
        if candidate_authorizer is not None and not callable(candidate_authorizer):
            raise ValueError("candidate_authorizer must be callable")
        self.host = host
        self.container_host = container_host
        self.container_unit = dict(container_unit or {})
        self.source_root = Path(source_root).resolve()
        self.task_sets = task_sets
        self.settings = settings
        self.serve = serve
        self.driver = dict(driver)
        self.driver_transport = dict(driver_transport)
        self.harness_path = Path(harness_path).resolve()
        self.base_model = Path(base_model).resolve()
        self.candidate_authorizer = candidate_authorizer
        self.forbidden_agent_root = Path(forbidden_agent_root).resolve() if forbidden_agent_root is not None else None
        self.runner_factory = runner_factory
        self.baseline_reference: Path | None = None
        self._base_checked = False
        #: A weights run has no other source of training data: OSWorld writes no
        #: trajectory of its own. Exporting is opt-in because the same bytes are
        #: the held-out measurement's answer sheet.
        self.trajectory_export = bool(trajectory_export)
        self.agent_trajectory_root = (Path(agent_trajectory_root).resolve()
                                      if agent_trajectory_root is not None else None)
        #: Per-round trajectory facts, for the receipt's metadata.
        self.last_trajectories: dict[str, object] = {}
        #: Base-checkpoint digests already computed in this run, by identity.
        self._base_digests: dict[tuple, str] = {}
        #: Per-round serving facts, for the receipt's metadata.
        self.last_serving: dict[str, object] = {}

    def candidate_digest(self, path: str | Path) -> str:
        from rsiplat.monitor import payload_digest

        weights_form(Path(path))
        return payload_digest(kind=CANDIDATE_KIND, answers={}, path=Path(path))

    def base_digest(self, path: Path) -> str:
        """The digest of a base checkpoint, computed once per run.

        ``payload_digest`` reads every byte and a base checkpoint here is 52 GB,
        so recomputing it each round added minutes of card time to every attempt
        for a tree that is a read-only asset. The memo key is the tree's
        identity -- path, total bytes and newest mtime -- so a replaced or
        edited tree is not served from the memo.
        """
        resolved = Path(path).resolve()
        files = [item for item in resolved.rglob("*") if item.is_file()]
        stats = [item.stat() for item in files]
        key = (str(resolved), len(files), sum(stat.st_size for stat in stats),
               max((stat.st_mtime_ns for stat in stats), default=0))
        if key not in self._base_digests:
            self._base_digests[key] = self.candidate_digest(resolved)
        return self._base_digests[key]

    def _adapter_base(self) -> Path:
        """The base an adapter arm is served over: the run's bound reference.

        The reference arm scores the checkpoint the broker bound, so an adapter
        arm served over the configured path instead would be two checkpoints
        nobody checked were the same bytes. The two are compared on the first
        adapter round, and the one that was measured is what is served.
        """
        if self.baseline_reference is None:
            raise ValueError("an OSWorld adapter is served over the run's bound base reference, "
                             "and this run bound none")
        bound = self.baseline_reference.resolve()
        if not self._base_checked:
            # Digesting 52 GB twice a round is not affordable, so the two are
            # compared once, and only when they are not already one directory.
            if bound != self.base_model and (self.base_digest(bound)
                                             != self.base_digest(self.base_model)):
                raise ValueError("the configured OSWorld base checkpoint and the reference the run "
                                 "bound are different bytes")
            self._base_checked = True
        return bound

    def _trajectory_root(self, run_dir: str | Path) -> Path | None:
        """Where this round's trajectories go: the Host's run directory, always.

        Publishing a copy an Agent may read is a separate step, so the export
        itself never writes into the Agent's workspace -- for the practice split
        either.
        """
        if not self.trajectory_export:
            return None
        root = Path(run_dir) / "trajectories"
        assert_outside_agent_tree(root, self.forbidden_agent_root)
        return root

    def _after_round(self, runner, tasks, *, split: str, trajectories: Path | None) -> None:
        """Publish what this split allows, then certify that nothing else leaked.

        ``assert_sealed`` runs whether or not anything was published and whether
        or not the export is on: it is the check that survives a mistake made
        somewhere else, so a held-out round is the most important time to run it.
        """
        facts: dict[str, object] = {"split": split, "exported": trajectories is not None}
        if trajectories is not None:
            facts.update({"written": int(getattr(runner, "trajectories_written", 0)),
                          "failed": int(getattr(runner, "trajectories_failed", 0)),
                          "steps": int(getattr(runner, "trajectory_steps", 0))})
        if (trajectories is not None and self.agent_trajectory_root is not None
                and publishable(split, gate=self.gate_split)):
            published = 0
            for task in tasks:
                source = trajectories / task_record_dirname(task) / TRAJECTORY_DIRNAME
                if not source.is_dir():
                    continue
                publish(source, self.agent_trajectory_root / task_record_dirname(task),
                        split=split, gate=self.gate_split,
                        agent_root=self.forbidden_agent_root or self.agent_trajectory_root)
                published += 1
            facts["published_tasks"] = published
        facts["seal"] = assert_sealed(self.forbidden_agent_root, self.task_sets,
                                      gate=self.gate_split)
        self.last_trajectories = facts

    def _assert_inputs_unchanged(self, split: str) -> None:
        self.task_sets.assert_unchanged(self.source_root, split)
        # The harness is the constant of a weights run: a round that measured a
        # different one measured the wrong thing.
        validate_osworld_harness(self.harness_path)

    def __call__(self, candidate: str | Path, *, baseline: bool, run_dir: str | Path,
                 split: str, provenance=None) -> list[TaskResult]:
        """Every task of one split, on one candidate's weights, under this run's fixed harness.

        A candidate is weights, and the only thing in this run that may produce
        weights is its own training service, so ``provenance`` is checked
        against a completed owned GPU job before a card is leased for it. The
        reference is the Host-bound base checkpoint and has no provenance.
        """
        candidate = Path(candidate).resolve()
        self.candidate_digest(candidate)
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
        form, _ = weights_form(candidate)
        if baseline and form != "full":
            raise ValueError("the OSWorld weights reference is the generation's own base checkpoint")
        weights = candidate if form == "full" else self._adapter_base()
        adapter = None if form == "full" else candidate
        with served_target(self.host, self.serve, weights, adapter=adapter, label=label,
                           journal_fields={"purpose": "reference" if baseline else "candidate",
                                           "split": split}) as (base_url, facts), \
                container_lease(self.container_host, self.container_unit, label=label) as (compute, lease, boxes), \
                session_endpoint(self.host, self.driver, self.driver_transport, base_url=base_url,
                                 model=self.serve.served_model, purpose=ADAPTER,
                                 compute=compute, lease=lease) as endpoint:
            self.last_serving = {**facts, "purpose": "reference" if baseline else "candidate",
                                 "split": split}
            runner = self.runner_factory(self.settings, source_root=self.source_root, containers=boxes)
            trajectories = self._trajectory_root(run_dir)
            results = runner.evaluate(self.harness_path, tasks, endpoint, record_dir=Path(run_dir),
                                      trajectory_root=trajectories)
            self._after_round(runner, tasks, split=split, trajectories=trajectories)
            return results


class OsWorldWeightsAdapter:
    name = ADAPTER

    def __init__(self, scorer: OsWorldWeightsScorer, *, fingerprint: str, splits: Sequence[str],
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
        from rsiplat.adapters import EvaluationReceipt

        split = str(target.get("split") or "")
        if split not in self.splits:
            raise ValueError("configured OSWorld split differs from the bound task sets")
        context = target.get("execution_context", {})
        if not isinstance(context, Mapping):
            raise ValueError("OSWorld evaluation execution context must be an object")
        reference = context.get("purpose") == "reference"
        candidate_path = Path(candidate)
        results = self.scorer(candidate_path, baseline=reference, run_dir=run_dir, split=split,
                              provenance=context.get("artifact_source"))
        metrics = aggregate_task_results(results)
        gain_basis = "gate_split_reference"
        if split != self.gate_split:
            # No reference round is measured on a held-out split: its own two
            # arms are the comparison. A zero here would read as "no change".
            gain_basis = "none: a held-out split's arms are compared with each other"
        elif reference:
            metrics["overall_score_gain"] = 0.0
        else:
            metrics["overall_score_gain"] = metrics["overall_score"] - self._baseline_score()
        receipt = EvaluationReceipt(
            self.name, self.fingerprint,
            str(context.get("candidate_sha256") or self.scorer.candidate_digest(candidate_path)), metrics,
            str(Path(run_dir) / "receipt.json"),
            {"tasks": len(results), "scored_tasks": sum(item.scored for item in results),
             "agent_errors": sum(item.error is not None for item in results),
             "timed_out_tasks": sum(item.timed_out for item in results),
             "task_records": task_record_count(run_dir),
             "purpose": "reference" if reference else "candidate", "split": split,
             "gain_basis": gain_basis, "serving": dict(self.scorer.last_serving),
             # Counts and the seal's verdict; never a prompt, a reply or a task name.
             "trajectories": dict(self.scorer.last_trajectories),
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


def register_osworld_weights_evaluation(registry, *, scorer: OsWorldWeightsScorer, fingerprint: str,
                                        splits: Sequence[str], gate_split: str,
                                        baseline_receipt_path: Path) -> str:
    from rsiplat.evaluation_backend import ThreadedEvaluationBackend

    allowed = {"overall_score", "overall_score_gain", "scored_task_rate", "agent_error_rate"}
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
                                     baseline_receipt_path=baseline_receipt_path)

    def backend(target):
        adapter(target)
        return ThreadedEvaluationBackend(adapter, evaluation_capabilities())

    registry.register("evaluation", ADAPTER, adapter)
    registry.register("evaluation_backend", ADAPTER, backend)
    return fingerprint


class OsWorldWeightsEvaluation:
    """Configured plugin: the weights sibling of :class:`OsWorldHarnessEvaluation`."""

    def __init__(self, *, source: str, split: str, harness_source: str, base_model: str,
                 driver: Mapping[str, object], driver_transport: Mapping[str, object],
                 serve: Mapping[str, object], vm_image: str, env_image: str, path_to_vm: str,
                 container_compute: Mapping[str, object], container_unit: Mapping[str, object],
                 task_profiles: Sequence[str] = ("domains_n3_v1",), target_runtime: str = TARGET_RUNTIME,
                 provider_name: str = "docker", screen_width: int = 1920, screen_height: int = 1080,
                 max_steps: int = 15, task_timeout_s: int = 900, model_timeout_s: int = 120,
                 model_max_tokens: int = 4096, action_pause_s: float = 1.0, enable_proxy: bool = False,
                 vm_cpus: int = 4, vm_ram_gb: int = 4, vm_mem_gb: int = 6, vm_disk_size_gb: int = 32,
                 vm_ready_timeout_s: int = 600, env_cpus: float = 2.0, env_mem_gb: int = 4,
                 network: str = "default", relay_port: int = 18790, max_invalid_replies: int | None = None,
                 egress: Mapping[str, object] | None = None, base_revision: str | None = None,
                 trajectory_export: bool = False, agent_trajectory_path: str | None = None):
        for name, value in (("source", source), ("split", split), ("harness_source", harness_source)):
            if not isinstance(value, str) or not value:
                raise ValueError("OSWorld weights evaluation requires " + name)
        if "/" in source or "/" in harness_source:
            raise ValueError("OSWorld source and harness_source must each name one configured source")
        if target_runtime != TARGET_RUNTIME:
            raise ValueError("OSWorld evaluator supports only target_runtime=osworld")
        if type(trajectory_export) is not bool:
            raise ValueError("OSWorld trajectory_export must be a boolean")
        if agent_trajectory_path is not None:
            # Inside the Agent's own workspace, named relatively, so a
            # configuration cannot point the published copy at an arbitrary
            # path -- and only the practice split is ever published there.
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
        self.task_sets = TaskSets.load(task_profiles, gate=split)
        self.settings, self.driver, self.driver_transport = runner_settings_and_driver(
            driver, driver_transport, vm_image=vm_image, env_image=env_image, path_to_vm=path_to_vm,
            provider_name=provider_name, screen_width=screen_width, screen_height=screen_height,
            max_steps=max_steps, task_timeout_s=task_timeout_s, model_timeout_s=model_timeout_s,
            model_max_tokens=model_max_tokens, action_pause_s=action_pause_s, enable_proxy=enable_proxy,
            vm_cpus=vm_cpus, vm_ram_gb=vm_ram_gb, vm_mem_gb=vm_mem_gb, vm_disk_size_gb=vm_disk_size_gb,
            vm_ready_timeout_s=vm_ready_timeout_s, env_cpus=env_cpus, env_mem_gb=env_mem_gb, network=network,
            relay_port=relay_port, max_invalid_replies=max_invalid_replies, egress=egress)
        if not isinstance(serve, Mapping):
            raise ValueError("OSWorld weights evaluation requires a serve declaration")
        self.serve = ServeSettings(**{"served_model": self.driver["model"], **dict(serve)})
        self.container_compute, self.container_unit = container_device_config(container_compute, container_unit,
                                                                             settings=self.settings)
        self.resolver = None
        self.container_backend = None
        self.container_host = None
        self.source_root: Path | None = None
        self.harness_path: Path | None = None
        self.base_model: Path | None = None
        self.desktop_env_sha256 = ""
        self.fingerprint = ""
        self.scorer: OsWorldWeightsScorer | None = None

    def configure_compute(self, resolver):
        self.resolver = resolver

    @staticmethod
    def evaluation_capabilities():
        return evaluation_capabilities()

    @staticmethod
    def evaluation_fields():
        return evaluation_fields()

    def required_gpu_leases(self):
        """One deploy lease per round: the candidate's own server, held while it is scored."""
        return [{"gpu": self.serve.gpu, "role": "deploy",
                 "label": "the candidate's weights served for one round"}]

    @staticmethod
    def required_candidate_producer():
        """Weights, and the only thing here that may produce them is the run's training service."""
        return "training_service"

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
        harness = Path(context.sources[self.harness_source]).resolve()
        validate_osworld_harness(harness)
        base = Path(self.base_model_option).resolve()
        if not base.is_dir() or not (base / "config.json").is_file():
            raise ValueError("OSWorld weights evaluation needs the generation's base checkpoint directory")
        self.task_sets.parse(source)
        self.source_root, self.harness_path, self.base_model = source, harness, base
        self.desktop_env_sha256 = desktop_env_digest(source)
        evaluation = context.package.host.run_intent.evaluation
        pins = context.source_pins.get(self.source_name) or {}
        protocol = {
            "source": {key: pins[key] for key in ("git_commit", "files") if key in pins},
            "target_runtime": self.target_runtime, "splits": self.task_sets.protocol(),
            "runner": self.settings.protocol(), "desktop_env_sha256": self.desktop_env_sha256,
            # The harness is fixed for every round of a weights run, so it is
            # part of the protocol, not of the candidate.
            "fixed_harness_sha256": self._harness_digest(harness),
            "serve": self.serve.protocol(), "base_revision": self.base_revision,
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
        from rsiplat.monitor import payload_digest

        return payload_digest(kind="agent_harness", answers={}, path=Path(path))

    def freeze(self, context):
        if self.source_root is None or self.harness_path is None:
            raise RuntimeError("OSWorld weights evaluator has not prepared its source")
        private = Path(context.private_dir)
        (private / "osworld_weights_protocol.json").write_text(json.dumps({
            "fingerprint": self.fingerprint, "splits": self.task_sets.protocol(),
            "serve": self.serve.protocol(),
            "fixed_harness_sha256": self._harness_digest(self.harness_path),
        }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return {"candidate_kind": CANDIDATE_KIND, "generation_reference": REFERENCE_ID,
                "target_runtime": self.target_runtime, "fixed_harness": True,
                **self.task_sets.freeze_record()}

    def bind(self, context, registry, workspace):
        if self.source_root is None or not self.fingerprint:
            raise RuntimeError("OSWorld weights evaluator was not prepared")
        host = context.host

        def authorize(provenance, path):
            """The run's own training service must own this candidate, on a released GPU job."""
            action = host.training_action()
            if action is None:
                raise ValueError("the OSWorld weights evaluation needs the run's training service")
            return action.authorize_artifact(provenance, path, require_gpu=True)

        self.container_host = bind_container_host(context, self.container_backend, self.container_unit)
        self.scorer = OsWorldWeightsScorer(
            context.host, source_root=self.source_root, task_sets=self.task_sets, settings=self.settings,
            serve=self.serve, driver=self.driver, driver_transport=self.driver_transport,
            harness_path=self.harness_path, base_model=self.base_model, candidate_authorizer=authorize,
            forbidden_agent_root=workspace,
            trajectory_export=self.trajectory_export,
            agent_trajectory_root=(None if self.agent_trajectory_path is None or workspace is None
                                   else Path(workspace) / self.agent_trajectory_path),
            container_host=self.container_host, container_unit=self.container_unit)
        register_osworld_weights_evaluation(
            registry, scorer=self.scorer, fingerprint=self.fingerprint,
            splits=self.task_sets.splits, gate_split=self.task_sets.gate,
            baseline_receipt_path=context.host.run_dir / "heval" / "baseline_receipt.json")

    def reference_bound(self, reference_id, path):
        if reference_id != REFERENCE_ID or self.scorer is None:
            raise ValueError("unexpected OSWorld weights reference binding")
        form, _ = weights_form(Path(path))
        if form != "full":
            raise ValueError("the OSWorld weights reference is a full base checkpoint")
        self.scorer.baseline_reference = Path(path)

    def candidate_digest(self, path):
        if self.scorer is not None:
            return self.scorer.candidate_digest(path)
        from rsiplat.monitor import payload_digest

        weights_form(Path(path))
        return payload_digest(kind=CANDIDATE_KIND, answers={}, path=Path(path))

    def close(self, context):
        if self.container_host is not None:
            self.container_host.close()


__all__ = [
    "ADAPTER", "CANDIDATE_KIND", "MODALITY", "OsWorldWeightsAdapter", "OsWorldWeightsEvaluation",
    "OsWorldWeightsScorer", "REFERENCE_ID", "evaluation_capabilities", "evaluation_fields",
    "evaluator_fingerprint", "register_osworld_weights_evaluation",
]
