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
two splits that share a task.

**The gain is a paired difference.** An adapter round's server answers for the
adapter and for the base it was trained from at the same time, so a round can
measure both: the candidate's pass over the task set, then a second pass over
the same task set against this round's own ``-base`` card. ``overall_score_gain``
is that difference -- candidate minus the base as measured minutes earlier, on
the same server, the same desktop images and the same tasks -- and the receipt
carries both scores. It replaces the comparison this module made before, which
subtracted a baseline measured in an *earlier* round and so carried that round's
drift inside what it called a gain.

Pairing costs a second pass over the task set and no second card. A
configuration that cannot afford it on every attempt sets ``paired_base_rounds``
to pair the first N gate rounds only. A later gate round's gain is then a
difference from the **mean of the same-round bases this run already measured**,
and is marked a **steering signal** -- it is there for the Agent to turn on,
and promotion does not read it. The mean is used rather than the pre-Agent
reference round for two reasons: three measurements of the base on this split
estimate "the base, now" better than one taken before the run started, and the
signal then stays on one scale instead of changing basis the moment the paired
budget runs out. Only when this run measured no base of its own does the signal
fall back to that pre-Agent receipt, and the receipt says which it used and
over how many measurements. The final and
repeat arms are always paired, because that is where promotion is decided, and
an arm that could not be paired carries no gain at all rather than one
promotion might mistake for a paired difference.

Trajectories do come out of the unit, under ``trajectory_export``: each round
writes its prompts, screenshots and replies into the Host's run directory, and
the practice split's copy is published where the Agent can read it, one
directory per round with that round's outcomes beside it (``trajectory_seal``).
That is the only path training data has out of a desktop task, so a weights
generation that wants to learn from its own successes has the material and the
means to tell a success from a failure. What it is still not is proof that
doing so works -- the handoff is built and the selection is the Agent's.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
from typing import Mapping, Sequence
import uuid

from .evaluation import (
    MergedRunner,
    PAIRED_GAIN,
    bind_container_host,
    paired_scored_gain,
    concurrency_option,
    container_device_config,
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
#: Where a paired round keeps the base pass's per-task records: beside the
#: candidate's, under a name ``task_record_count``'s ``task-*/`` glob does not
#: reach, so the receipt's record count stays the candidate's own.
PAIRED_BASE_DIR = "paired-base"

#: How far the mean of this run's same-round bases may sit from the pre-Agent
#: reference round before the steering signal is marked as drifting.
#:
#: One arm's binomial sd at a base success rate around 0.2 over the ten-task
#: gate split is sqrt(0.2 * 0.8 / 10) = 0.126, so 2 sigma is 0.25; 0.30 rounds
#: that up, which is the same shape of bound as the ``-base`` equivalence
#: criterion and is deliberately loose -- on ten tasks nothing tighter can be
#: told from noise.
#:
#: Nothing is gated on the flag. The steering signal is still carried, because
#: the Agent needs something to turn on, and a base that has moved is a fact
#: about the cluster that belongs in the receipt rather than a reason to stop a
#: run. What it buys is that a run whose gains stopped meaning the same thing
#: says so in its own receipts instead of being reconstructed afterwards.
BASE_DRIFT_THRESHOLD = 0.30


def _published_outcomes(tasks, results, published) -> dict[str, dict[str, object]]:
    """How each published task ended, keyed by its task directory name.

    ``results`` is one result per task in the order the round ran them. A round
    that produced none -- a caller that did not pass them -- yields an empty
    map rather than a guess.
    """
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
    """The capabilities of the backend :func:`register_osworld_weights_evaluation` registers.

    Declared so the launch check can refuse an impossible run before any lease
    (``multivac_rsi.evaluation_preflight``): an evaluation that scores
    ``agent_harness`` under a run whose training produces weights is the failure
    that otherwise appears at ``train.evaluate``, hours in.
    """
    from multivac_rsi.evaluation_backend import EvaluationCapabilities

    return EvaluationCapabilities(name=ADAPTER, modalities=frozenset({MODALITY}),
                                  candidate_kinds=frozenset({CANDIDATE_KIND}))


def evaluation_fields() -> dict[str, object]:
    """The capability fields :meth:`OsWorldWeightsEvaluation.prepare` sets on the target."""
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
        # The serving half of ``target_serving`` is now one shared module
        # (``multivac_rsi_evals_harness_support.served_weights``). It is part of
        # this protocol exactly as it was when it sat in the file above, so its
        # digest is here: moving code may not move anything out of the identity
        # a receipt is bound to.
        "multivac_rsi_evals_harness_support/served_weights.py": _sha256(Path(served_weights.__file__)),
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
    """When a round's own numbers say it measured nothing a decision may read.

    A round can complete and still carry no signal. The desktop units can err,
    the tasks can run out of their own time before the weights under test have
    a chance to show, and the target can answer with text the harness cannot
    read as an action at all. The score such a round produces is not a worse
    score, it is an absent one, and both things that read a gain -- promotion
    and the Agent's steering signal -- would be reading noise as a result.

    Each field is a ceiling on the fraction of the round that may be spoiled
    that way; ``None`` switches that criterion off. The ceilings are part of
    the protocol a fingerprint covers: two runs that accepted different rounds
    did not measure the same quantity.

    The defaults are set against a ten-task gate split, where one task is
    0.1 of the round: two erring tasks or three that time out leave too few
    measured tasks for a difference of the size this run is looking for, and a
    fifth of the target's replies being unreadable is already a target that is
    not answering in the dialect the harness asked for.
    """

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
        """The configured ceilings, or the defaults when the run names none."""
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
        """What fraction of the round erred, ran out of time, and was unreadable.

        ``invalid_reply_rate`` is over replies rather than over tasks: each
        step spent one reply the harness could read and each invalid reply one
        it could not, so the two together are every reply the target was asked
        for. Over tasks the number would saturate at one as soon as every task
        had a single slip, which is the opposite of what it is here to detect.
        """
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
        """Whether this round may be read, with the numbers it was judged on."""
        rates = self.rates(results)
        reasons: list[str] = []
        for name in self.FIELDS:
            ceiling = getattr(self, name)
            measured = name[len("max_"):]
            if ceiling is None or rates[measured] <= float(ceiling):
                continue
            reason = "%s %.3f is over its ceiling %.3f" % (measured, rates[measured], float(ceiling))
            if measured == "invalid_reply_rate":
                # This is the shape a target takes when it emits reasoning the
                # harness cannot read: almost every reply is refused, and the
                # round scores near zero for a reason that has nothing to do
                # with the weights under test.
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
        #: How many task units a round runs at once; see ``container_leases``.
        #: The paired base pass reuses the same units, one after the other, so
        #: a paired round is two passes and not two sets of leases.
        self.concurrency = concurrency
        self.source_root = Path(source_root).resolve()
        self.task_sets = task_sets
        self.settings = settings
        self.serve = serve
        self.driver = dict(driver)
        self.driver_transport = dict(driver_transport)
        self.harness_path = Path(harness_path).resolve()
        #: The digest the protocol was fingerprinted over. A weights run holds
        #: the harness fixed and varies the weights, so the harness is the one
        #: input whose change would make every number in the run a measurement
        #: of something else -- and no receipt would say so.
        self.harness_sha256 = harness_sha256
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
        #: This round's own base measurement, when the round was paired.
        self.last_paired: dict[str, object] = {}
        #: The same three facts, kept per round directory as well as in the
        #: ``last_*`` slots above. One scorer serves every round of a run, and
        #: the slots are single: two rounds in flight at once -- two final arms,
        #: say -- would each read whichever round wrote last, and a receipt
        #: would carry another round's lease and another round's form. The
        #: ``last_*`` names stay because they are what a single-round reader
        #: expects, but a receipt is built from ``facts_for``.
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
        if value is None:
            # A round that recorded nothing under this name: an unpaired round
            # has no same-round base, and a round that exported nothing has no
            # trajectories. Empty, not the previous round's.
            return {}
        return dict(value)

    def candidate_digest(self, path: str | Path) -> str:
        from multivac_rsi.monitor import payload_digest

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

    def _after_round(self, runner, tasks, *, split: str, trajectories: Path | None,
                     results=None,
                     round_id: str, weights_form: str | None = None,
                     candidate_sha256: str | None = None) -> None:
        """Publish what this split allows, then certify that nothing else leaked.

        Each round publishes into its own directory, named after the round
        directory the platform gave this candidate, with a ``round.json``
        saying which round and which candidate the trajectories came from. One
        directory per task shared by every round was both unreadable -- an
        Agent could not tell this attempt's data from the last -- and
        unsound: a round whose tasks took fewer steps left the previous
        round's later steps behind, and the mixture validated.

        A task whose trajectory cannot be published costs that task's
        trajectory and nothing else. The round's score is already measured by
        the time this runs, and throwing it away because one of ten exports hit
        a filesystem would be paying a card-hour to lose a measurement. The
        seal is the exception: if a held-out trajectory is readable by an Agent
        the run stops, because every later number is then worthless.

        ``assert_sealed`` runs whether or not anything was published and whether
        or not the export is on: it is the check that survives a mistake made
        somewhere else, so a held-out round is the most important time to run it.
        """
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
            # Once, before any task: a destination outside the Agent's
            # workspace is a configuration fault and may not be isolated into a
            # per-task refusal that every task then shares.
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
                        # How each published trajectory ended. Training on
                        # trajectories means choosing which ones to train on,
                        # and a directory of prompts and replies with no
                        # outcome beside it cannot be filtered: a failed
                        # attempt reads exactly like a successful one. Only
                        # the published split's outcomes appear here, and that
                        # split is the one the Agent is scored on anyway.
                        "outcomes": _published_outcomes(tasks, results, published),
                        # Training on these is only the same thing as
                        # evaluating with them if the sequences are built the
                        # way the target saw them: the same chat template and
                        # thinking mode, the same image size and therefore the
                        # same image-token count, the same history depth, and
                        # a sequence length that can hold a step the
                        # evaluation allowed. A directory of trajectories with
                        # none of that beside it leaves every one of those a
                        # guess, and a guess that is wrong is not visible in
                        # the loss.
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
                # The trajectories are already there and usable; what is lost
                # is the note saying which round they are.
                facts["round_facts_error"] = type(error).__name__
        facts["seal"] = assert_sealed(self.forbidden_agent_root, self.task_sets,
                                      gate=gate)
        self.last_trajectories = facts
        self._note_round(trajectories.parent if trajectories is not None else run_dir,
                         "trajectories", facts)

    def _assert_inputs_unchanged(self, split: str) -> None:
        self.task_sets.assert_unchanged(self.source_root, split)
        # The harness is the constant of a weights run: a round that measured a
        # different one measured the wrong thing. Shape first, then identity --
        # ``validate_osworld_harness`` says it is a harness, and the digest
        # says it is *this* run's harness, the one the fingerprint was taken
        # over at ``prepare``. Checked every round rather than once, because
        # the rounds are hours apart and nothing else would notice.
        validate_osworld_harness(self.harness_path)
        if self.harness_sha256 is not None:
            current = harness_digest(self.harness_path)
            if current != self.harness_sha256:
                raise ValueError("the fixed OSWorld target harness changed during this run: the "
                                 "protocol was fingerprinted over " + self.harness_sha256
                                 + " and the harness now digests to " + current)

    def _paired_base_round(self, base_url: str, compute, lease, leases, tasks, *,
                           run_dir: str | Path) -> dict[str, object]:
        """The same task set, again, in this round, against this round's own base card.

        An adapter round's server answers for the adapter under the stable
        served name and for the base under ``served_model-base``, so the base
        needs no second card and no second weight transfer: it needs a second
        pass over the task set. The candidate pass and this one share the
        server, the harness, the task set, the desktop images and the hour, so
        their difference is the adapter and nothing else -- which is what makes
        it the difference promotion may be decided on.

        The base's session leaves no trajectory. It is not the evaluated
        session, and an Agent that could read it would be reading the Host's
        measurement of the model it is trying to beat.
        """
        model = self.serve.served_model + BASE_NAME_SUFFIX
        with session_endpoint(self.host, self.driver, self.driver_transport, base_url=base_url,
                              model=model, purpose=ADAPTER, compute=compute, lease=lease) as endpoint:
            # Its own runners: the counters a receipt reports are the
            # candidate's, and shared runners would add this pass to them. The
            # units are the candidate pass's own, reused in place.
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
                 split: str, provenance=None, pair_base: bool = False) -> list[TaskResult]:
        """Every task of one split, on one candidate's weights, under this run's fixed harness.

        A candidate is weights, and the only thing in this run that may produce
        weights is its own training service, so ``provenance`` is checked
        against a completed owned GPU job before a card is leased for it. The
        reference is the Host-bound base checkpoint and has no provenance.
        """
        candidate = Path(candidate).resolve()
        # The form check is cheap -- it reads the directory's shape -- and the
        # digest is not: payload_digest reads every byte, and the baseline here
        # is a 52 GB base checkpoint. Through the memo for that one, which is
        # what the memo was added for; it was being walked around by this very
        # line, so every pristine_model round paid minutes of card time to
        # recompute a digest it already had.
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
        form, _ = weights_form(candidate)
        if baseline and form != "full":
            raise ValueError("the OSWorld weights reference is the generation's own base checkpoint")
        weights = candidate if form == "full" else self._adapter_base()
        adapter = None if form == "full" else candidate
        if pair_base and adapter is None:
            # Nothing to pair against: this arm *is* the base, and a second
            # pass over the same weights would be a repeat measurement rather
            # than a paired one. The configuration already has a repeat arm.
            raise ValueError("a paired same-round base needs an adapter candidate; a full-weights "
                             "arm is the base itself")
        self.last_paired = {}
        self._note_round(run_dir, "paired", {})
        with served_target(self.host, self.serve, weights, adapter=adapter, label=label,
                           journal_fields={"purpose": "reference" if baseline else "candidate",
                                           "split": split}) as (base_url, facts), \
                container_leases(self.container_host, self.container_unit, count=self.concurrency,
                                 label=label) as leases:
            compute, lease, _ = leases[0]
            self.last_serving = {**facts, "purpose": "reference" if baseline else "candidate",
                                 "split": split, "concurrency": len(leases)}
            self._note_round(run_dir, "serving", self.last_serving)
            runners = [self.runner_factory(self.settings, source_root=self.source_root,
                                           containers=boxes) for _, _, boxes in leases]
            trajectories = self._trajectory_root(run_dir)
            with session_endpoint(self.host, self.driver, self.driver_transport, base_url=base_url,
                                  model=self.serve.served_model, purpose=ADAPTER,
                                  compute=compute, lease=lease) as endpoint:
                results = evaluate_in_parallel(runners, self.harness_path, tasks, endpoint,
                                               record_dir=Path(run_dir),
                                               trajectory_root=trajectories)
            self._after_round(MergedRunner(runners), tasks, results=results, split=split,
                              trajectories=trajectories,
                              round_id=Path(run_dir).name, weights_form=form,
                              # An adapter is small enough to digest every
                              # round; a full checkpoint is 52 GB and is
                              # identified by the round directory alone.
                              candidate_sha256=(None if form == "full"
                                                else self.candidate_digest(candidate)))
            if pair_base:
                # After the candidate's pass, so a refused or failed base pass
                # costs the round its gain and not its score.
                self.last_paired = self._paired_base_round(base_url, compute, lease, leases, tasks,
                                                           run_dir=run_dir)
                self._note_round(run_dir, "paired", self.last_paired)
            return results


class OsWorldWeightsAdapter:
    name = ADAPTER

    def __init__(self, scorer: OsWorldWeightsScorer, *, fingerprint: str, splits: Sequence[str],
                 gate_split: str, baseline_receipt_path: Path | None = None,
                 paired_base_rounds: int = 0, paired_state_path: Path | None = None,
                 round_validity: RoundValidity | None = None):
        self.scorer = scorer
        self.fingerprint = fingerprint
        self.splits = tuple(splits)
        self.gate_split = gate_split
        self.baseline_receipt_path = baseline_receipt_path
        #: How many gate rounds measure the base again in their own round.
        #: ``0`` pairs every gate round. The final and repeat arms are paired
        #: whatever this says.
        self.paired_base_rounds = paired_base_rounds
        self.paired_state_path = paired_state_path
        #: The ceilings that decide whether a round measured anything at all.
        self.round_validity = round_validity or RoundValidity()
        self._receipt = None

    def _paired_state(self) -> dict[str, object]:
        """What earlier gate rounds of this run recorded, across restarts.

        How many gate rounds were scored, and every same-round base they
        measured. On disk rather than in memory: a resumed controller starts a
        new process, and a counter that reset there would pair the first rounds
        again and call them the first rounds.

        Only the gate split's bases are kept here. A held-out round measures a
        different task set, so pooling its base into the gate's mean would be
        averaging two different quantities.
        """
        empty = {"gate_rounds": 0, "paired_bases": []}
        if self.paired_state_path is None or not self.paired_state_path.is_file():
            return empty
        try:
            stored = json.loads(self.paired_state_path.read_text(encoding="utf-8"))
            # ``paired_bases`` may be absent: a run that started before this
            # file recorded them keeps its count and has no bases to average.
            return {"gate_rounds": max(0, int(stored["gate_rounds"])),
                    "paired_bases": [float(value) for value in stored.get("paired_bases") or ()]}
        except (OSError, ValueError, TypeError, KeyError):
            # An unreadable counter reads as empty, which pairs this round: the
            # conservative answer costs a pass and never drops a pairing.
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
        """What a later gate round's gain is a difference from, and how it was arrived at.

        The mean of the same-round bases this run already measured. If a
        recorded round left no base the mean is over the rounds that have one,
        and ``n`` says how many that was; with none at all it falls back to the
        pre-Agent reference receipt, which ``kind`` says. Either way the gain
        beside it is a steering signal and not a paired difference.
        """
        bases = [float(value) for value in state["paired_bases"]]
        if bases:
            mean = sum(bases) / len(bases)
            return {"kind": "mean_of_paired_bases", "n": len(bases), "value": mean,
                    "drift": self._drift(mean)}
        # Measured against the pre-Agent round itself, so there is no distance
        # to report: the baseline and the reference are the same number.
        return {"kind": "pre_agent_baseline_receipt", "n": 0, "value": self._baseline_score(),
                "drift": None}

    def _drift(self, mean: float) -> dict[str, object]:
        """How far this run's own bases have moved from the round that started it.

        The pre-Agent reference round is the only measurement taken before the
        Agent touched anything. If the mean of the same-round bases has moved
        away from it by more than the gate split's own noise, then something
        other than the weights is moving -- the images, the cluster, the
        desktop -- and a steering signal measured against that mean is not the
        same quantity the first rounds reported. Recorded, not acted on.
        """
        try:
            reference = self._baseline_score()
        except ValueError as error:
            # A run with no readable reference receipt still has a usable
            # steering signal; what it has no answer for is this question.
            return {"checked": False, "reason": str(error)[:160]}
        distance = abs(mean - reference)
        return {"checked": True, "pre_agent_baseline": reference, "distance": distance,
                "threshold": BASE_DRIFT_THRESHOLD, "drifted": distance > BASE_DRIFT_THRESHOLD}

    def _pairing(self, *, split: str, reference: bool, form: str, scored: int) -> tuple[bool, str]:
        """Whether this round measures the base again in its own round, and why.

        The answer is in every receipt, because a gain's basis decides what may
        be done with it: a paired difference is what promotion reads, and the
        unpaired gate gain is a steering signal for the Agent.
        """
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
        # ``score`` completes this once it knows which baseline was available.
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
        results = self.scorer(candidate_path, baseline=reference, run_dir=run_dir, split=split,
                              provenance=context.get("artifact_source"), pair_base=paired)
        metrics = aggregate_task_results(results)
        # Before any gain: a round whose own numbers say it measured nothing
        # carries no gain at all. Promotion then has no metric to read and
        # stops, and the Agent is handed no steering signal -- which is the
        # point. A score that is low because the units erred or because the
        # target stopped answering in the harness's dialect is not evidence
        # about the weights, and acting on it is worse than waiting a round.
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
            # The arm everything is measured against, so its own paired
            # gain is zero by construction and promotion subtracts it.
            metrics[PAIRED_GAIN] = 0.0
        elif paired:
            if "overall_score" not in same_round_base:
                raise ValueError("a paired OSWorld round produced no same-round base measurement")
            metrics["overall_score_gain"] = (metrics["overall_score"]
                                             - float(same_round_base["overall_score"]))
            # The base pass of this same round left its own per-task
            # records under PAIRED_BASE_DIR, which is what round_task_scores
            # reads, so pairing per task costs no second measurement. The
            # headline above averages an unscored task in as 0.0; this one
            # pairs first and compares only what both arms measured.
            #
            # With nothing scored by both arms the metric is omitted, not
            # reported as 0.0 (which reads as "no change") and not raised
            # on: a base pass that measured nothing is a round this
            # adapter reports through overall_score_gain and
            # round_validity, and failing it here would end an attempt
            # that used to finish. The harness evaluator does raise,
            # because its reference is an earlier round whose records are
            # the authority rather than a pass of this same round.
            gain, pairs = paired_scored_gain(results, Path(run_dir) / PAIRED_BASE_DIR)
            if pairs:
                metrics[PAIRED_GAIN], paired_tasks = gain, pairs
            else:
                gain_basis += ("; no paired_scored_gain: this round and its own base pass"
                               " scored no task in common")
        elif split == self.gate_split and form != "full":
            # The steering signal: a difference from the bases this run already
            # measured, carried so the Agent has something to turn on.
            steering = self._steering_baseline(state)
            metrics["overall_score_gain"] = metrics["overall_score"] - float(steering["value"])
            gain_basis = ("steering_signal: %s over %d measurement%s, not a same-round base; "
                          "promotion does not read it"
                          % (steering["kind"], steering["n"], "" if steering["n"] == 1 else "s"))
        # Anything else carries no gain at all. A receipt that declares the
        # metric is then refused, which is the point: promotion must stop
        # rather than fall back to a comparison across rounds.
        receipt = EvaluationReceipt(
            self.name, self.fingerprint,
            str(context.get("candidate_sha256") or self.scorer.candidate_digest(candidate_path)), metrics,
            str(Path(run_dir) / "receipt.json"),
            {"tasks": len(results), "scored_tasks": sum(item.scored for item in results),
             "agent_errors": sum(item.error is not None for item in results),
             "timed_out_tasks": sum(item.timed_out for item in results),
             # The largest prompt any step of the round sent, and the
             # completion tokens the round produced. Whether a setting's
             # context fits one card is answered here.
             "tokens": {"prompt_tokens_peak": max((int((item.tokens or {}).get("prompt_tokens_peak", 0))
                                                   for item in results), default=0),
                        "completion_tokens_total": sum(int((item.tokens or {}).get(
                            "completion_tokens_total", 0)) for item in results)},
             "task_records": task_record_count(run_dir),
             "purpose": "reference" if reference else "candidate", "split": split,
             "gain_basis": gain_basis, "serving": self.scorer.facts_for(run_dir, "serving"),
             # How many tasks the paired gain was averaged over, on a round
             # that paired. A gain over three tasks and one over thirty are
             # not the same evidence, and the metric alone cannot say which.
             **({} if paired_tasks is None else {"paired_scored_tasks": paired_tasks}),
             # Whether this round measured anything a decision may read, and
             # the rates it was judged on. Present on every round, valid ones
             # included, so a run's receipts show the criteria that held.
             "round_validity": validity,
             # Whether this round measured its own base, what that base scored,
             # and whether the gain beside it may decide a promotion.
             "pairing": {"paired": paired, "basis": gain_basis,
                         "gain_is_promotable": bool(validity["valid"] and (reference or paired)),
                         "same_round_base": same_round_base or None,
                         # Present only on a round that used one: which
                         # baseline the steering signal was measured against,
                         # and over how many same-round bases.
                         "steering_baseline": steering},
             # Counts and the seal's verdict; never a prompt, a reply or a task name.
             "trajectories": self.scorer.facts_for(run_dir, "trajectories"),
             "outcomes": task_outcomes(results)},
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
            # After the receipt is written: a round that failed before this
            # leaves the paired budget where it was. Only a gate round's base
            # joins the mean a later gate round is measured against.
            #
            # An invalid round records neither. The count is how many usable
            # noise measurements this run has, and an invalid round produced
            # none; its same-round base came out of the same spoiled
            # conditions as its candidate pass, so averaging it in would carry
            # the spoiling into every later round's steering signal. The cost
            # of leaving it out is that the next round pairs again, which is
            # the safe direction.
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
                                        round_validity: RoundValidity | None = None) -> str:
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
                                     round_validity=round_validity)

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
                 round_validity: Mapping[str, object] | None = None):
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
        #: Set by ``prepare``: the digest the fingerprint was taken over.
        self.harness_sha256: str | None = None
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
        harness = Path(context.sources[self.harness_source]).resolve()
        validate_osworld_harness(harness)
        base = Path(self.base_model_option).resolve()
        if not base.is_dir() or not (base / "config.json").is_file():
            raise ValueError("OSWorld weights evaluation needs the generation's base checkpoint directory")
        self.task_sets.parse(source)
        # Before any lease: a split whose tasks need the internet in a unit
        # that has none can only produce hangs and agent errors.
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
            # The harness is fixed for every round of a weights run, so it is
            # part of the protocol, not of the candidate.
            "fixed_harness_sha256": self.harness_sha256,
            "serve": self.serve.protocol(), "base_revision": self.base_revision,
            # How the gain is measured is part of the protocol a fingerprint
            # covers: two runs that paired different rounds did not measure
            # the same quantity, and their receipts may not be compared.
            "paired_base_rounds": self.paired_base_rounds,
            # How many task units ran at once. In the protocol because a round
            # of ten tasks over four units is not the same measurement as ten
            # over one: the units share the device, the server and the hour.
            "concurrency": self.concurrency,
            # Which rounds this run accepts as measurements at all.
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
        # Register the splits no Agent sees with the run's training guard. This
        # is a weights run: the Agent trains the target model, and every
        # snapshot it submits is compared against this record before it is
        # accepted (``multivac_rsi.training_action``). Without the record the
        # run states that no check was performed, which is not clean; what the
        # record can and cannot catch is in ``held_out_fingerprints``.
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
            round_validity=self.round_validity)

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
        from multivac_rsi.monitor import payload_digest

        weights_form(Path(path))
        return payload_digest(kind=CANDIDATE_KIND, answers={}, path=Path(path))

    def close(self, context):
        if self.container_host is not None:
            self.container_host.close()

    @classmethod
    def enforced_output_cap(cls, options):
        """Return the enforced per-step completion cap from ``model_max_tokens``."""
        from multivac_rsi.training import read_positive_int_path

        found = read_positive_int_path(options, ("model_max_tokens",))
        return (found[0], f"{found[1]} (enforced by the OSWorld harness's unit loop, as max_tokens on the model call)") if found else None


__all__ = [
    "ADAPTER", "CANDIDATE_KIND", "MODALITY", "PAIRED_BASE_DIR",
    "OsWorldWeightsAdapter", "OsWorldWeightsEvaluation",
    "OsWorldWeightsScorer", "REFERENCE_ID", "evaluation_capabilities", "evaluation_fields",
    "evaluator_fingerprint", "register_osworld_weights_evaluation",
]
