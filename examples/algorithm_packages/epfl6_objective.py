"""The epfl6 objective, as the *platform* issues it.

Nothing in this file runs a solver or a checker. It used to: it shelled out to
``sh run.sh`` and then to the task package's ``checker/score.py`` and scraped a
number off stdout, and that number was not signed by anything. Three external
algorithms were accepted on scores produced that way, so "an external algorithm
is plugged into the platform and the platform evaluates it" had no end-to-end
evidence behind it.

What this file is now
---------------------

It is the acceptance harness's *Host*. It opens the epfl_lut6_synthesis task
package's own registered evaluation (``multivac_rsi_evals_solvers.solver_checker``
-- the same plugin, protocol, fingerprint and receipt shape a configured
platform run uses), stands up a :class:`~multivac_rsi.host.Host` for it, and opens
one :class:`~multivac_rsi.eval_broker.EvalBroker` per *evaluation collection*. Every
score an algorithm sees comes back from ``broker.submit_attempt``:

* the **gate** collection (the ``gate`` split, billed) answers the round score.
  Receipts land in the official tree, the submission is counted against the
  task's ``max_attempts``, the Monitor sees the candidate and the rationale,
  and the anti-cheat digest audit sees the resubmission.
* the **train** collection (the ``train`` split) performs only the *unbilled*
  invocation levels the algorithm's configuration declared
  (``multivac_rsi.eval_levels.load_invocation_level``). This is the inner loop's
  probe: its receipts go to the level's own root, nothing bills it, and the
  collection cannot serve a billed level at all -- so a probe can neither reach
  the gate set nor the sealed one.
* the **sealed** collection (the ``sealed`` split) is opened only after the loop
  has ended and the gate collection has been asked to finalise, and it measures
  exactly the baseline and the selected candidate.

A collection is an evaluation *target*, and a broker session is bound to one
target (``EvalBroker._bind_levels`` says so: "this session evaluates one target,
so it cannot route a call at a second profile"). One session per collection is
how three sets are evaluated without any session being able to reach a set its
level does not permit.

What the platform will not serve, and is therefore no longer pretended
----------------------------------------------------------------------

* **Part of a split.** An invocation level names a split, the frozen protocol
  verifies the split's instances are exactly the frozen set, and there is no
  "part of one". A ``names`` subset is refused here rather than silently
  evaluated locally.

What the platform now serves, and where the rows come from
----------------------------------------------------------

**Per-instance figures.** The epfl6 task package declares
``feedback: per_task``, so :attr:`SplitResult.per_instance` is filled from
``last_result()["per_item"]`` for a billed score and from the call's own
``per_task`` rows for an unbilled one -- the platform's rows, not rows this
file computed. Each row is the instance's **own** measured LUT-6 count and the
best-known count it is measured against; the per-instance *ratio* is not in it,
because a ratio of one reads as a ceiling and the figure it was derived from is
what an algorithm needs to see. The ``sealed`` collection declares ``aggregate``
instead: per-instance detail of the sealed set is the seal's own contents.

The acceptance profile, stated rather than implied
--------------------------------------------------

The evaluator's compute is whatever the algorithm configuration's
``task.evaluation.evaluator_compute`` selects. ``backend: local`` makes a lease
a directory on the machine the job already runs on -- which for these runs *is*
the image the configuration pins, because the job runs inside it -- and that
backend offers no isolation, so the evaluator Host is created with a dev-open
role table and ``require_offline`` must be declared false. A configured
platform run of the same task instead leases a fresh offline worker per
evaluation. That difference is a property of this acceptance profile and is
written into the run's ``platform_evaluation.json``; it is not a difference in
who computes the score.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

#: The per-task row fields ``multivac_rsi.eval_broker`` validates: the instance's own
#: figure and the record it is measured against.
MEASURED, RECORD = "measured_value", "record_value"

#: From the task package's evaluation.json / the run config's metric block.
INFEASIBLE_SCORE = 3.0
METRIC_ID = "mean_lut_ratio"
DIRECTION = "minimize"
FEASIBLE_RATE = "feasible_rate"

#: The task's own solver and checker command lines, as
#: ``examples/run_configs/epfl_lut6_synthesis_configured.json`` declares them.
SOLVER_ARGV = ["sh", "{solver}/run.sh", "{instance}/circuit.aig", "{output}", "{time_limit_s}"]
CHECKER_ARGV = ["python3", "{checker}/score.py", "{instance}", "{output}"]
SOLVER_OUTPUT = "mapped.blif"

#: The reference the task's evaluation configuration requires before any
#: candidate is scored. The baseline measurement *is* this reference.
REFERENCE_ID = "baseline-solver"

#: The three collections, and the role each plays.
TRAIN, GATE, SEALED = "train", "gate", "sealed"


class Epfl6EvalError(RuntimeError):
    """The platform refused an evaluation, or was asked for one it does not do."""


@dataclass
class InstanceResult:
    """One instance's row, as the platform issues it.

    ``objective`` is the instance's own measured figure and ``reference`` the
    record it is measured against. ``score`` is kept at ``None`` on a
    platform-issued row: the platform does not disclose a per-instance relative
    score and this harness does not compute one, because a derived ratio here
    would be the number the per-task channel exists to replace.
    """

    name: str
    feasible: bool
    objective: float | None
    reference: float | None
    score: float | None
    seconds: float
    note: str = ""


#: The collections whose target declares ``per_task``. The sealed set is not
#: one: its instances are what the seal is.
PER_TASK_COLLECTIONS = (TRAIN, GATE)


@dataclass
class SplitResult:
    """One platform-issued evaluation of one candidate on one split."""

    split: str
    level: str
    billed: bool
    mean_lut_ratio: float
    feasible_rate: float
    per_instance: list[InstanceResult] = field(default_factory=list)
    collection: str = ""
    #: The broker's own identifier: an attempt id for a billed submission, a
    #: call id for an unbilled one.
    attempt_id: str = ""
    #: Where the platform wrote this evaluation's receipt.
    receipt_dir: str = ""
    purpose: str = "candidate"

    def to_dict(self) -> dict:
        return {
            "split": self.split,
            "level": self.level,
            "billed": self.billed,
            "mean_lut_ratio": self.mean_lut_ratio,
            "feasible_rate": self.feasible_rate,
            "collection": self.collection,
            "attempt_id": self.attempt_id,
            "receipt_dir": self.receipt_dir,
            "purpose": self.purpose,
            "per_instance": [
                {"name": r.name, "feasible": r.feasible, "lut_count": r.objective,
                 "reference": r.reference, "score": r.score,
                 "seconds": round(r.seconds, 2), "note": r.note}
                for r in self.per_instance
            ],
        }


def _metrics_for(protocol, split):
    """The metric list a target for *split* must declare, in the adapter's order."""
    from multivac_rsi_evals_solvers.solver_checker_backend import extra_metrics
    metric = protocol["metric"]
    return [{"id": metric["id"], "direction": "minimize", "public": True},
            {"id": FEASIBLE_RATE, "direction": "maximize", "public": True},
            *({"id": name, "direction": metric["objective"], "public": True}
              for name in extra_metrics(protocol, split))]


class Epfl6Bench:
    """Score a solver program through the platform, and nowhere else.

    The call shape is the one the algorithm library already uses --
    ``evaluate(solver_dir, split, level=..., billed=...)`` returning a
    :class:`SplitResult` -- because that contract has been exercised by runs on
    record. What changed is where the number comes from.
    """

    def __init__(self, source_root, package_root, *, run_dir, splits, levels,
                 options=None, monitor_rules=None, journal=None, describe=None,
                 time_limit_s: int = 600, grace_s: int = 60,
                 checker_timeout_s: int = 900):
        from multivac_rsi.eval_levels import GATE_LEVEL
        self.source = Path(source_root)
        self.package_root = Path(package_root)
        self.run_dir = Path(run_dir)
        self.options = dict(options or {})
        self.levels = dict(levels)
        self.monitor_rules = monitor_rules
        self.journal = journal
        self._describe = describe
        self.time_limit_s = int(time_limit_s)
        self.grace_s = int(grace_s)
        self.checker_timeout_s = int(checker_timeout_s)
        # {"train": "dev", "gate": "validation", "sealed": "test"}
        self.splits = dict(splits)
        missing = {GATE, SEALED} - set(self.splits)
        if missing:
            raise Epfl6EvalError("task.splits must name the gate and sealed splits; "
                                 "missing " + ", ".join(sorted(missing)))
        self._collection_of = {}
        for collection, split in self.splits.items():
            if split in self._collection_of:
                raise Epfl6EvalError(
                    "two collections name the same split (%r); a collection is an "
                    "evaluation target and one target is one set" % split)
            self._collection_of[split] = collection
        self.gate_level_name = GATE_LEVEL.name
        self.calls: list[dict] = []
        self._sessions: dict[str, Any] = {}
        self._references: dict[str, str] = {}
        self.instance_runs = 0
        self._build()

    # ------------------------------------------------------- the platform side
    def _build(self):
        """Prepare, freeze and bind the package's own registered evaluation."""
        from dataclasses import replace
        from types import SimpleNamespace

        from multivac_rsi.compute.resolver import ComputeBackendResolver
        from multivac_rsi.evaluation_runtime import default_evaluation_registry
        from multivac_rsi.host import Host
        from multivac_rsi.spec import dev_open_role_table
        from multivac_rsi.task_evaluation import TaskContext
        from multivac_rsi_evals_solvers.solver_checker import SolverCheckerEvaluation

        setup = dict(self.options.get("evaluation") or {})
        compute = dict(setup.get("evaluator_compute") or {"backend": "local", "options": {}})
        compute_options = dict(compute.get("options") or {})
        if compute.get("backend") == "local" and not compute_options.get("root"):
            # Keep the leases inside the run directory: a worker's /tmp is small
            # and one ABC run per instance writes a full BLIF netlist.
            compute_options["root"] = str(self.run_dir / "evaluator_units")
        compute = {"backend": compute["backend"], "options": compute_options}
        image = setup.get("image")
        if not image:
            raise Epfl6EvalError(
                "task.evaluation.image must name the digest-pinned image whose "
                "solver/checker build the protocol is bound to")
        shards = int(setup.get("shards", 1))
        self.evaluation = SolverCheckerEvaluation(
            evaluator_compute=compute,
            image=str(image),
            source="data",
            splits=str(setup.get("splits_file", "splits.json")),
            checksums=setup.get("checksums", "SHA256SUMS"),
            # No Agent here, so no split is Agent-visible and every split is
            # one the Host scores. That is what lets the probe level bind the
            # training split at all.
            agent_split=None,
            feedback_split=self.splits[GATE],
            final_split=self.splits[SEALED],
            suite=str(setup.get("suite", "EPFL combinational benchmarks, LUT-6 count")),
            reference_id=REFERENCE_ID,
            require_offline=bool(setup.get("require_offline", False)),
            shards=shards,
            max_candidate_mb=int(setup.get("max_candidate_mb", 64)),
            max_output_mb=int(setup.get("max_output_mb", 256)),
            max_evaluator_leases=int(setup.get("max_evaluator_leases", 8000)),
            solver={"argv": list(SOLVER_ARGV), "time_limit_s": self.time_limit_s,
                    "grace_s": self.grace_s, "output": SOLVER_OUTPUT,
                    "cpu": int(setup.get("solver_cpu", 1)),
                    "mem_gb": int(setup.get("solver_mem_gb", 8)),
                    "disk_gb": int(setup.get("solver_disk_gb", 20)),
                    "threads": int(setup.get("solver_threads", 1))},
            checker={"argv": list(CHECKER_ARGV), "timeout_s": self.checker_timeout_s,
                     "cpu": int(setup.get("checker_cpu", 1)),
                     "mem_gb": int(setup.get("checker_mem_gb", 8)),
                     "disk_gb": int(setup.get("checker_disk_gb", 20)),
                     "threads": int(setup.get("checker_threads", 1))},
            metric={"id": METRIC_ID, "objective": DIRECTION, "score": "ratio",
                    "infeasible_score": float(setup.get("infeasible_score", INFEASIBLE_SCORE))})
        self.evaluation.configure_compute(ComputeBackendResolver())

        from multivac_rsi.task_package import load_task_package
        self.package = load_task_package(self.package_root)
        task = self.package.task_spec
        # The local backend offers no isolation and says so, which is why a
        # strict role table is refused against it. Labelling the evaluator Host
        # dev-open states that rather than working around it.
        label = str(setup.get("isolation_label", "dev-open"))
        evaluator_task = replace(task, roles=dev_open_role_table(),
                                 isolation_label=label,
                                 run_id=str(task.run_id) + "-acceptance")
        context = TaskContext(package=SimpleNamespace(task_spec=evaluator_task),
                              sources={"data": self.source},
                              source_pins={"data": {}})
        self.fields = dict(self.evaluation.prepare(context))
        private = self.run_dir / "evaluation" / "private"
        private.mkdir(parents=True, exist_ok=True)
        context.host = SimpleNamespace(run_dir=self.run_dir / "evaluation")
        context.private_dir = private
        self.facts = dict(self.evaluation.freeze(context))
        self.registry = default_evaluation_registry()
        self.workroot = self.run_dir / "candidates"
        self.workroot.mkdir(parents=True, exist_ok=True)
        self.evaluation.bind(context, self.registry, self.workroot)
        self.protocol = dict(self.evaluation.protocol)
        self.fingerprint = str(self.evaluation.fingerprint)
        self.evaluator_host = self.evaluation.eval_host
        unknown = sorted(set(self.splits.values()) - set(self.protocol["splits"]))
        if unknown:
            raise Epfl6EvalError("task.splits names a split the package does not declare: "
                                 + ", ".join(unknown))
        (self.run_dir / "platform_evaluation.json").write_text(json.dumps({
            "adapter": self.fields["adapter"],
            "evaluator_fingerprint": self.fingerprint,
            "collections": {collection: {"split": split,
                                         "instances": sorted(self.protocol["splits"][split])}
                            for collection, split in self.splits.items()},
            "evaluator_compute": compute,
            "image": self.protocol["image"],
            "require_offline": bool(setup.get("require_offline", False)),
            "isolation_label": label,
            "agent_split": self.protocol["agent_split"],
            "levels": {name: level.to_dict() for name, level in self.levels.items()},
            "metric": self.protocol["metric"],
            "note": "every score in this run is issued by EvalBroker.submit_attempt "
                    "against this protocol; see summary.json for the receipts",
        }, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    def _target(self, split):
        target = dict(self.fields)
        collection = self._collection_of[split]
        # One instance cannot be traded off against another, and a single-instance
        # split already reports measured_value / record_value as metrics, so the
        # mode is declared only where it says something.
        per_task = (collection in PER_TASK_COLLECTIONS
                    and len(self.protocol["splits"].get(split) or ()) > 1)
        target.update({"id": "epfl6-" + collection, "config_id": "epfl6",
                       "split": split, "modality": "program",
                       "feedback": "per_task" if per_task else "aggregate",
                       "metrics": _metrics_for(self.protocol, split)})
        return target

    def _session(self, collection):
        """The broker bound to one collection, opened the first time it is used."""
        if collection in self._sessions:
            return self._sessions[collection]
        from multivac_rsi.adapters import ArtifactStoreAdapter
        from multivac_rsi.artifacts import ArtifactStore
        from multivac_rsi.eval_broker import EvalBroker
        from multivac_rsi.evaluation_runtime import evaluation_backend_from_config
        from multivac_rsi.iteration_stop import IterationStop

        split = self.splits[collection]
        target = self._target(split)
        root = self.run_dir / "evaluation" / collection
        root.mkdir(parents=True, exist_ok=True)
        # The train collection performs the declared unbilled levels and
        # nothing else, so asking it for a billed score is refused by the
        # broker itself rather than by a check here.
        levels = tuple(level for name, level in sorted(self.levels.items())
                       if not level.billed) if collection == TRAIN else ()
        if collection == TRAIN and not levels:
            raise Epfl6EvalError(
                "the inner loop probes the %r collection and the configuration declares no "
                "unbilled invocation level; declare one (access.billed: false) -- the "
                "built-in probe level is a default, not a permission" % TRAIN)
        backend = evaluation_backend_from_config(target, registry=self.registry)
        broker = EvalBroker.open(
            None, workroot=self.workroot, run_dir=root,
            evaluation_backend=backend, evaluation_target=target,
            artifact_adapter=ArtifactStoreAdapter(
                ArtifactStore(root / "candidate_artifacts")),
            # The layered rules every party declared, enforced on every
            # submission rather than only reported: the old harness resolved
            # them into a file and nothing read it at submission time.
            monitor_rules=self.monitor_rules, journal=self.journal,
            iteration_stop=IterationStop.from_mapping(
                self.package.task_spec.extra.get("iteration_stop")),
            levels=levels)
        self._sessions[collection] = broker
        return broker

    def sessions(self):
        return dict(self._sessions)

    # ------------------------------------------------------------- the splits
    def split_names(self, split: str) -> list[str]:
        """The instances of a split, from the frozen protocol."""
        try:
            return sorted(self.protocol["splits"][split])
        except KeyError:
            raise KeyError("no split %r in the frozen protocol; it has %s"
                           % (split, sorted(self.protocol["splits"]))) from None

    # ----------------------------------------------------------- the evaluation
    def evaluate(self, solver_dir, split: str, *, level: str = "probe",
                 billed: bool = False, names=None, reference: bool = False,
                 rationale: str = "", changed_surface: str = "", moves=()) -> SplitResult:
        """Score one solver program, through the collection that owns *split*.

        ``names`` is refused: an invocation level names a split, the frozen
        protocol checks that a split's instances are exactly the frozen set,
        and the platform has no way to say "part of one". The old harness
        evaluated a subset by running the checker itself, which is the bypass
        this file no longer has.
        """
        from multivac_rsi.eval_broker import EvalBrokerError

        collection = self._collection_of.get(split)
        if collection is None:
            raise Epfl6EvalError(
                "no collection evaluates split %r; this run declares %s"
                % (split, ", ".join("%s=%s" % item for item in sorted(self.splits.items()))))
        if names is not None and sorted(names) != self.split_names(split):
            raise Epfl6EvalError(
                "the platform evaluates a declared split in full: %r is %d of the %d frozen "
                "instances of %r, and an invocation level names a split rather than part of "
                "one" % (sorted(names), len(set(names)), len(self.split_names(split)), split))
        if billed and collection == TRAIN:
            raise Epfl6EvalError(
                "the %r collection performs unbilled levels only; a billed score comes from "
                "the gate or sealed collection" % TRAIN)
        if not billed and collection != TRAIN:
            raise Epfl6EvalError(
                "an unbilled level binds the training collection; %r is the %r collection "
                "and probing it would make the measured set the searched set"
                % (split, collection))
        broker = self._session(collection)
        path = Path(solver_dir).resolve()
        try:
            rel = str(path.relative_to(self.workroot.resolve()))
        except ValueError as error:
            raise Epfl6EvalError(
                "a candidate is evaluated where the broker can see it: %s is outside the "
                "workspace root %s" % (path, self.workroot)) from error
        meta = self._submission_metadata(path, rationale, changed_surface, moves)
        try:
            if reference:
                return self._reference_result(broker, collection, split, path, level)
            if billed:
                return self._billed_result(broker, collection, split, rel, level, meta)
            return self._probe_result(broker, collection, split, rel, level, meta)
        except EvalBrokerError as error:
            raise Epfl6EvalError("the platform refused this evaluation (%s collection, "
                                 "level %s): %s" % (collection, level, error)) from error

    def _submission_metadata(self, path, rationale, changed_surface, moves):
        """What the Monitor's required submission fields are filled from.

        The task's monitor rules require ``rationale`` and ``changed_surface``
        and an algorithm may add more (``moves``); every submission, billed or
        probed, is checked against them. The host knows what it staged, so it
        answers rather than the operator having to.
        """
        described = {}
        if callable(self._describe):
            described = dict(self._describe(path) or {})
        out = {
            "rationale": str(rationale or described.get("rationale") or "").strip(),
            "changed_surface": str(changed_surface or described.get("changed_surface")
                                   or "solver").strip(),
            "moves": str(moves and ", ".join(str(m) for m in moves)
                         or described.get("moves") or "").strip(),
        }
        if not out["rationale"]:
            out["rationale"] = "evaluate the staged solver program at " + path.name
        if not out["moves"]:
            out["moves"] = "unstated"
        return out

    def _rows(self, per_task):
        """The platform's per-task rows as the algorithm contract's rows.

        Nothing is derived here beyond the rename: an absent ``measured_value``
        stays absent (the instance was not solved) and no ratio is computed.
        """
        out = []
        for name in sorted(per_task or {}):
            row = dict(per_task[name])
            out.append(InstanceResult(
                name=name, feasible=bool(row.get("feasible")),
                objective=row.get(MEASURED), reference=row.get(RECORD), score=None,
                seconds=float(row.get("seconds") or 0.0), note=str(row.get("note") or "")))
        return out

    def _result(self, *, collection, split, level, billed, metrics, attempt_id,
                receipt_dir, purpose="candidate", per_task=None):
        mean = metrics.get(METRIC_ID)
        if mean is None:
            raise Epfl6EvalError(
                "the platform's result carries no %s; it reported %s"
                % (METRIC_ID, sorted(metrics)))
        self.calls.append({"level": level, "collection": collection, "split": split,
                           "billed": bool(billed), "attempt_id": attempt_id,
                           "purpose": purpose})
        self.instance_runs += len(self.split_names(split))
        return SplitResult(split=split, level=level, billed=bool(billed),
                           mean_lut_ratio=float(mean),
                           feasible_rate=float(metrics.get(FEASIBLE_RATE, 0.0)),
                           per_instance=self._rows(per_task),
                           collection=collection, attempt_id=attempt_id,
                           receipt_dir=str(receipt_dir), purpose=purpose)

    def _billed_result(self, broker, collection, split, rel, level, meta):
        """One billed submission: the broker's own gate path, in this collection.

        ``level`` is the configuration's name for the collection's billed level
        (``gate`` or ``sealed``) and is what the run reports. The broker
        performs exactly one billed level and it is called ``gate``
        (``_validated_levels``: being billed here *is* being in the session's
        history, which only the gate path writes), so the sealed collection's
        billed submission is that same path against the sealed set -- which is
        why the sealed set gets a session of its own rather than a second level.
        """
        from multivac_rsi.compute.lease import Requester
        answer = broker.submit_attempt(
            {"kind": self.protocol["candidate_kind"], "path": rel, "async": False, **meta},
            requester=Requester.HOST)
        aid = str(answer.get("attempt_id") or "")
        if answer.get("status") not in (None, "completed"):
            raise Epfl6EvalError("the platform did not complete attempt %s: %s"
                                 % (aid, answer.get("status")))
        result = broker.last_result()
        if str(result.get("attempt_id") or "") != aid:
            raise Epfl6EvalError("the platform's last result is for %r, not the attempt just "
                                 "submitted (%r)" % (result.get("attempt_id"), aid))
        return self._result(collection=collection, split=split, level=level, billed=True,
                            metrics=dict(result.get("metrics") or {}), attempt_id=aid,
                            per_task=result.get("per_item"),
                            receipt_dir=broker._run_root() / "evaluation_runs" / aid)

    def _probe_result(self, broker, collection, split, rel, level, meta):
        from multivac_rsi.compute.lease import Requester
        answer = broker.submit_attempt(
            {"kind": self.protocol["candidate_kind"], "path": rel, "level": level, **meta},
            requester=Requester.HOST)
        rows = list(answer.get("candidates") or ())
        if len(rows) != 1:
            raise Epfl6EvalError("an unbilled call for one candidate came back with %d"
                                 % len(rows))
        call_id = str(answer.get("call_id") or "")
        root = self.levels[level].receipt_dir(broker._run_root())
        return self._result(collection=collection, split=split, level=level, billed=False,
                            metrics=dict(rows[0].get("metrics") or {}), attempt_id=call_id,
                            per_task=rows[0].get("per_task"),
                            receipt_dir=root / "evaluation_runs" / call_id / "0",
                            purpose="unbilled")

    def _reference_result(self, broker, collection, split, path, level):
        """Measure the configured reference, which is what the baseline is.

        The task's evaluation configuration requires a matched reference solver
        before any candidate is scored, so the baseline measurement is not an
        extra evaluation invented here: it is the reference the platform asks
        for, and the platform refuses candidates until it has completed.
        """
        aid = self._references.get(collection)
        if aid is None:
            broker.bind_reference(REFERENCE_ID, path)
            answer = broker.submit_reference({"reference_id": REFERENCE_ID})
            aid = str(answer["attempt_id"])
            self._references[collection] = aid
        status = broker.attempt_status({"attempt_id": aid})
        while not status.get("terminal"):
            status = broker.wait_attempt({"attempt_id": aid, "timeout_s": 3600})
        if status.get("status") != "completed":
            raise Epfl6EvalError("the platform's reference evaluation did not complete: %s"
                                 % status.get("status"))
        return self._result(collection=collection, split=split, level=level, billed=True,
                            metrics=dict(status.get("metrics") or {}), attempt_id=aid,
                            receipt_dir=broker._run_root() / "evaluation_runs" / aid,
                            purpose="reference")

    # ------------------------------------------------------------- finalisation
    def request_final(self, attempt_id: str) -> dict:
        """Ask the gate collection to record which candidate was selected."""
        from multivac_rsi.eval_broker import EvalBrokerError
        broker = self._sessions.get(GATE)
        if broker is None:
            return {"selected": False, "reason": "no gate evaluation was made"}
        try:
            return dict(broker.request_final({"attempt_id": attempt_id}))
        except EvalBrokerError as error:
            return {"selected": False, "attempt_id": attempt_id, "refusal": str(error)}

    def accounting(self) -> dict:
        """What each collection billed, read from the broker and not from here."""
        out = {}
        for collection, broker in sorted(self._sessions.items()):
            status = broker.iteration_status()
            out[collection] = {
                "split": self.splits[collection],
                "root": str(broker._run_root()),
                "completed_attempts": status["completed_attempts"],
                "billed_calls": status["billed_calls"],
                "unbilled_calls": status["unbilled_calls"],
                "selected_attempt_id": status["selected_attempt_id"],
                "levels": sorted(broker.performed_levels()),
                "reference_attempt_id": self._references.get(collection),
            }
        return out

    def close(self):
        for broker in self._sessions.values():
            try:
                broker.close()
            except Exception:  # a close failure must not lose the run's report
                pass
        try:
            self.evaluation.close(None)
        except Exception:
            pass
        if self.evaluator_host is not None:
            try:
                self.evaluator_host.close()
            except Exception:
                pass
