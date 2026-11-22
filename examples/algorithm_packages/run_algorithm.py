"""Run one registered algorithm on epfl6, through the platform's loop runner.

This file used to walk the loop itself, because nothing else did: there was no
runner that iterated ``steps()``, called each operation's plugin and handed the
declared inputs over, and no statement anywhere of what a loop operation is
called with. So it invented a contract and wrote the invention down in
``PROTOCOL.md``.

``multivac_rsi.loop_runner`` is now that contract and that runner, so the walk is
gone from here: ``LoopRunner`` resolves the operators, orders the steps, hands
each one exactly its declared inputs, checks its declared outputs, credits each
covered position, and executes a ``newloop`` as another lap. What is left in
this file is what genuinely belongs to a host -- the epfl6 objective, staging a
candidate, the framework-owned evaluation at ``EXPERIMENT``, and the archive --
and it reaches the loop through ``before_step``, ``after_step`` and
``StopLap``. That the file got shorter in the places the platform took over is
the result.

What it uses from the platform:

* ``multivac_rsi.loop_runner`` -- the call contract, ``LoopRunner``, ``StopLap``.
* ``multivac_rsi.loop_structure``  -- the structure, its six positions, ``steps()``,
  ``parse_declared_loop()``, ``Position``, ``Operation``, ``coverage()``.
* ``multivac_rsi.plugin_reference`` -- every operator is resolved through
  ``resolve()``'s ``package:`` form, so the configuration says where the code is.
* ``multivac_rsi.improvement_object`` -- the declaration, the scan, the version
  ledger, ``undeclared_changes``, ``execution_scope``.
* ``multivac_rsi.eval_levels`` -- the probe / gate / sealed levels, with
  ``billed_attempts`` deciding what counts against the task's ``max_attempts``.
* ``multivac_rsi.eval_broker`` / ``multivac_rsi.host`` -- through ``epfl6_objective``,
  which is where every score in this run comes from. There is no second path
  to the evaluator here: the host does not run the task's checker, it submits
  to the broker and reports what the broker issued.
* ``multivac_rsi.declarations`` -- the four parties, the precedence order and the
  merge rules, resolved before the loop starts.
* ``multivac_rsi.monitor`` -- ``layered_monitor_rules`` with three labelled sources.

Usage::

    PYTHONPATH=src python3 examples/algorithm_packages/run_algorithm.py \\
        examples/algorithm_packages/rsihub_hill_climb.json --run-dir DIR
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from epfl6_objective import (  # noqa: E402
    Epfl6Bench,
    Epfl6EvalError,
    GATE,
    METRIC_ID,
    SEALED,
    TRAIN,
)

from multivac_rsi import declarations as dec  # noqa: E402
from multivac_rsi import eval_levels as el  # noqa: E402
from multivac_rsi import improvement_object as io  # noqa: E402
from multivac_rsi import loop_runner as lr  # noqa: E402
from multivac_rsi import loop_structure as ls  # noqa: E402
from multivac_rsi import monitor as mon  # noqa: E402

#: The group an operation is resolved in. It is the platform's name now
#: (``multivac_rsi.loop_runner.OPERATION_GROUP``) rather than one invented here, so a
#: selection in it is resolved the same way a backend or a task setup is.
OPERATOR_GROUP = lr.OPERATION_GROUP


# --------------------------------------------------------------- the run state
class Run:
    def __init__(self, config, run_dir, *, repo_root):
        self.config = config
        self.run_dir = Path(run_dir)
        self.repo_root = Path(repo_root)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.package = self.repo_root / config["task"]["package"]
        self.splits = dict(config["task"]["splits"])
        self.levels = {name: el.load_invocation_level(raw)
                       for name, raw in config["levels"].items()}
        # The evaluation is the platform's, so it is opened once the parties'
        # monitor rules are resolved -- the broker enforces them on every
        # submission, which is the half the old harness only reported.
        self.bench = None
        self.monitor_rules = None
        self.journal = mon.TrajectoryJournal(self.run_dir / "monitor_trajectory.jsonl")
        self.calls = []           # every evaluator call, for billed_attempts()
        self.state = {"archive": [], "rows": {}, "parents": [], "staged": None,
                      "policy": dict(config.get("policy") or {}), "credit": {}}
        self.ledger = io.VersionLedger(self.run_dir / "versions")
        self.events = (self.run_dir / "steps.jsonl").open("a", encoding="utf-8")
        self.declaration = None
        self.objects = {}
        self.genid = 0

    # ---- feature four: resolve every declaration before the loop runs
    def resolve_declarations(self):
        mode = dec.run_mode(self.config.get("isolation_label"))
        ledger = dec.DeclarationLedger(mode=mode)
        rows, refused = [], []
        for row in self.config["declarations"]:
            reason = ledger.try_declare(row["subject"], row["value"],
                                        row["declared_by"],
                                        note=row.get("note", ""))
            (refused if reason else rows).append(
                {**row, **({"refusal": reason} if reason else {})})
        resolutions = {}
        for subject in sorted({row["subject"] for row in self.config["declarations"]}):
            try:
                resolution = ledger.resolve(subject)
            except dec.DeclarationError as error:
                resolutions[subject] = {"error": str(error)}
                continue
            resolutions[subject] = resolution.to_dict()
        report = {"mode": mode.value, "order": [d.value for d in ledger.order],
                  "accepted": rows, "refused": refused,
                  "resolved": resolutions,
                  "algorithm_overrides": list(ledger.algorithm_overrides())}
        (self.run_dir / "declarations.json").write_text(
            json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
        return report

    # ---- the monitor, with three labelled sources
    def resolve_monitor(self):
        sources = []
        for row in self.config.get("monitor_sources") or ():
            value = row["source"]
            if isinstance(value, str):
                value = self.repo_root / value
            sources.append((dec.Declarer(row["declared_by"]), value))
        rules, ledger = mon.layered_monitor_rules(
            sources, mode=dec.run_mode(self.config.get("isolation_label")).value)
        self.monitor_rules = rules
        report = {"forbid_patterns": sorted(rules.forbid_patterns),
                  "distill_patterns": sorted(rules.distill_patterns),
                  "forbid_eval_path_leak": bool(rules.forbid_eval_path_leak),
                  "forbid_distill_stronger": bool(rules.forbid_distill_stronger),
                  "required_submission_fields": sorted(rules.required_submission_fields),
                  "reviews": [r.name for r in rules.reviews],
                  "journal": ledger.journal_rows()}
        (self.run_dir / "monitor_rules.resolved.json").write_text(
            json.dumps(report, indent=2, sort_keys=True, default=str), encoding="utf-8")
        return report

    # ---- the evaluation: the platform's, bound to this run's collections
    def open_bench(self):
        """Open the Host + brokers that issue every score in this run."""
        self.bench = Epfl6Bench(
            self.config["task"]["source_root"], self.package,
            run_dir=self.run_dir, splits=self.splits, levels=self.levels,
            options=self.config["task"], monitor_rules=self.monitor_rules,
            journal=self.journal, describe=self.describe_candidate,
            time_limit_s=int(self.config["task"].get("time_limit_s", 600)),
            grace_s=int(self.config["task"].get("grace_s", 60)),
            checker_timeout_s=int(self.config["task"].get("checker_timeout_s", 900)))
        return self.bench

    def describe_candidate(self, solver_dir):
        """The submission metadata the Monitor's required fields are filled from.

        Every submission -- billed or probed -- is checked against the required
        submission fields the task and the algorithm declared, and the staged
        row is where the rationale and the moves actually live.
        """
        root = Path(solver_dir).parent
        row = next((r for r in self.state["rows"].values()
                    if Path(r["root"]) == root), None)
        if row is None:
            return {}
        return {"rationale": row.get("rationale") or "",
                "changed_surface": ", ".join(
                    self.config["surface"]["include"]) or "solver",
                "moves": ", ".join(str(m) for m in (row.get("moves") or ()))}

    # ---- feature one: declare the improvement objects
    def declare_objects(self, resolved):
        for raw in self.config["objects"]:
            declaration = io.ObjectDeclaration.from_dict(raw)
            narrow = resolved.get("object.mutable_parts", {}).get("value")
            if narrow and declaration.object_id == self.config["primary_object"]:
                declaration = declaration.narrowed_to(mutable_parts=narrow)
            self.objects[declaration.object_id] = declaration
        self.declaration = self.objects[self.config["primary_object"]]
        (self.run_dir / "objects.json").write_text(
            json.dumps({oid: d.to_dict() for oid, d in self.objects.items()},
                       indent=2, sort_keys=True), encoding="utf-8")

    # ---- candidates
    def stage_candidate(self, *, pipeline, parent, moves, rationale, label=None):
        """Materialise a candidate, version it, and check its surface."""
        from library import abc_recipe as rep
        from library import guardrail
        if label is None:
            self.genid += 1
            genid = str(self.genid)
        else:
            genid = label
        root = self.run_dir / "candidates" / genid
        if root.exists():
            shutil.rmtree(root)
        parent_row = self.state["rows"].get(parent)
        # The candidate is a copy of the parent tree, then the mutation. That
        # is what makes a tree diff meaningful at all.
        if parent_row is not None:
            shutil.copytree(parent_row["root"], root)
        else:
            root.mkdir(parents=True)
        rep.write_solver(root / "solver", pipeline, author="genid " + genid)
        (root / "evaluator.json").write_text(
            json.dumps({"metric": METRIC_ID, "direction": "minimize"}) + "\n",
            encoding="utf-8")
        # RSIHub's guardrail checks the *tree diff* against the mutable surface
        # (``driver.py`` calls ``working_tree_changed_paths(child, parent_commit)``
        # and hands the result to ``surface.check_paths``), so the diff is what
        # is checked here too -- not every file in the candidate tree.
        changed = (sorted(str(p.relative_to(root))
                          for p in root.rglob("*") if p.is_file())
                   if parent_row is None
                   else _tree_diff(parent_row["root"], root))
        before = (None if parent_row is None
                  else self.declaration.scan(parent_row["root"], missing_ok=True))
        manifest = self.declaration.scan(root, missing_ok=True)
        violations = guardrail.surface_violations(
            changed, self.config["surface"]["include"],
            self.config["surface"].get("exclude"))
        undeclared = (() if before is None
                      else io.undeclared_changes(self.declaration, before, manifest))
        version = self.ledger.add(
            self.declaration, manifest,
            produced_by=self.current_step or ("round/%d/change/0" % self.round),
            author=self.config["algorithm"]["id"],
            parent=None if parent_row is None else parent_row["version_id"],
            note=rationale[:3000])
        row = {"genid": genid, "parent": parent, "root": root,
               "solver_dir": root / "solver", "pipeline": list(pipeline),
               "moves": list(moves), "rationale": rationale,
               "version_id": version.version_id,
               "manifest_digest": version.manifest_digest,
               "surface_violations": violations,
               "undeclared_parts": list(undeclared),
               "execution_scope": list(io.execution_scope(self.declaration)),
               "probe_score": None, "gate_score": None, "feasible_rate": None,
               "task_set": None, "verdict": None, "reason": None,
               "novelty": None, "validation": None}
        self.state["rows"][genid] = row
        self.state["staged"] = row
        return row

    def record_result(self, version_id, result):
        """Bind one evaluator result to the version that obtained it."""
        self.calls.append({"level": result.level, "version_id": version_id,
                           "split": result.split})
        self.ledger.record_result(
            version_id, metric=METRIC_ID, value=float(result.mean_lut_ratio),
            profile_id=result.split, step=self.current_step or "",
            billed=bool(result.billed),
            detail={"feasible_rate": result.feasible_rate,
                    "level": result.level,
                    "instances": [r.name for r in result.per_instance]})
        row = next((r for r in self.state["rows"].values()
                    if r["version_id"] == version_id), None)
        if row is not None:
            if result.billed:
                row["gate_score"] = result.mean_lut_ratio
                row["task_set"] = result.split
                # The platform's identifier for the score, so the selection
                # the run reports names the attempt the platform issued.
                row.setdefault("evaluations", []).append(result.to_dict())
                # A reference evaluation is not an attempt and cannot be
                # selected as the final candidate, so only a candidate
                # submission names one.
                if result.collection == GATE and result.purpose == "candidate":
                    row["gate_attempt_id"] = result.attempt_id
            else:
                row["probe_score"] = result.mean_lut_ratio
            row["feasible_rate"] = result.feasible_rate
        return result

    # ---- the loop
    round = 0
    current_step = ""

    def services(self):
        """This run's handles, which the platform passes through untouched.

        Everything the platform itself puts in the call -- the step, the
        position, the round, the options, the declared inputs, the run
        directory -- is ``multivac_rsi.loop_runner.RESERVED_CALL_KEYS`` and is not
        repeated here. What is left is the part only this run can supply, which
        is why the contract has a pass-through at all.
        """
        return {"state": self.state, "ledger": self.ledger,
                "declaration": self.declaration, "objects": self.objects,
                "bench": self.bench, "levels": self.levels,
                "splits": self.splits,
                "record_result": self.record_result,
                "stage_candidate": lambda **kw: self.stage_candidate(**kw),
                "config": self.config}

    def log(self, **row):
        self.events.write(json.dumps(row, default=str, sort_keys=True) + "\n")
        self.events.flush()


# ------------------------------------------------------------------ the driver
def build_structure(config):
    """The configured structure, by position or by RSIHub stage name.

    One platform call: ``parse_declared_loop`` is what an ordinary run
    configuration's ``loop`` field goes through, so this package reads its own
    loop exactly the way a configured run reads one.
    """
    return ls.parse_declared_loop(config["loop"])


def evaluation_triggers(structure):
    """After which steps the framework-owned evaluation has to happen.

    ``EXPERIMENT`` is ``FRAMEWORK_OWNED_POSITION``: evaluating the candidate is
    a stage name in neither RSIHub nor FlashRSI and has no ``Performer`` value,
    so no operation sits there and the host runs it between two positions. The
    last ``change->experiment`` step is where it goes when the recipe has one;
    a recipe without that connection has it straight after whatever produced
    the candidate. Nested cycles are included, because a candidate produced
    inside a lower lap has to be scored before the lap above reads a verdict.
    """
    out = set()
    guards = structure.at(ls.Position.CHANGE_TO_EXPERIMENT)
    if guards:
        out.add((ls.Position.CHANGE_TO_EXPERIMENT, guards[-1].name))
    else:
        for position in ls.CYCLE_ORDER:
            for operation in structure.at(position):
                if "candidate" in operation.outputs:
                    out.add((position, operation.name))
    for _, operation in structure.newloops():
        out |= evaluation_triggers(operation.newloop)
    return out


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("config")
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--rounds", type=int, default=None)
    parser.add_argument("--final-split", default=None)
    parser.add_argument("--site", default=os.environ.get("RSI_SITE_PROFILE"),
                        help="site profile whose {site:NAME} values the config uses")
    args = parser.parse_args(argv)

    config_path = Path(args.config).resolve()
    text = config_path.read_text(encoding="utf-8")
    if "{site:" in text:
        if not args.site:
            raise SystemExit("this config names {site:...} values; pass --site "
                             "or set RSI_SITE_PROFILE")
        from multivac_rsi.site_profile import bind_values, load_site
        text = bind_values(text, load_site(args.site))
    config = json.loads(text)
    repo_root = Path(config.get("repo_root") or
                     os.environ.get("RSI_REPO_ROOT") or
                     config_path.parent.parent.parent)
    run = Run(config, args.run_dir, repo_root=repo_root)

    declarations = run.resolve_declarations()
    monitor = run.resolve_monitor()
    run.declare_objects(declarations["resolved"])
    run.open_bench()

    structure = build_structure(config)

    summary = {"algorithm": config["algorithm"],
               "config": str(config_path),
               "structure": structure.to_dict(),
               "depth": structure.depth,
               "is_agent_driven": structure.is_agent_driven,
               "filled_positions": [p.value for p in structure.filled()],
               "coverage": {position.value: {"operations": list(row["operations"]),
                                             "anchor": row["anchor"].value,
                                             "outputs": list(row["outputs"]),
                                             "coarse": row["coarse"]}
                            for position, row in structure.coverage().items()},
               "covered_positions": [p.value for p in structure.covered_positions()],
               "free_positions": [p.value for p in structure.free_positions()],
               "agent_positions": [p.value for p in structure.agent_positions],
               "unoccupied": {p.value: {"vacancy": row.vacancy.value,
                                        "reason": row.reason}
                              for p, row in structure.unoccupied.items()},
               "coarse_operations": [{"position": position.value, "operation": op.name,
                                      "covers": {p.value: list(names)
                                                 for p, names in op.covers.items()}}
                                     for position, op in structure.coarse_operations()],
               "declarations": declarations,
               "monitor": monitor,
               "metric": METRIC_ID, "direction": "minimize",
               "splits": run.splits,
               "evaluation": {"adapter": run.bench.fields["adapter"],
                              "evaluator_fingerprint": run.bench.fingerprint,
                              "collections": dict(run.splits),
                              "receipt": str(run.run_dir / "platform_evaluation.json")},
               "rounds": []}

    # Generation zero: the task package's own baseline, versioned like any other.
    # It is submitted as the *configured reference*: the task's evaluation
    # configuration requires a matched reference solver and the broker refuses
    # candidates until it has completed, so the baseline measurement is the
    # platform's own precondition rather than an extra evaluation.
    from library import abc_recipe as rep
    baseline = run.stage_candidate(
        pipeline=list(rep.BASELINE), parent=None, moves=["baseline"],
        rationale="the task package's baseline/run.sh pipeline", label="0")
    run.state["archive"].append(baseline)
    run.current_step = "round/0/experiment->observe/0"
    gate_level = run.levels[config["gate_level"]]
    base_gate = run.bench.evaluate(baseline["solver_dir"], run.splits["gate"],
                                   level=gate_level.name, billed=gate_level.billed,
                                   reference=True)
    run.record_result(baseline["version_id"], base_gate)
    baseline["verdict"], baseline["reason"] = "keep", "generation zero"
    summary["baseline"] = {"genid": "0", "version_id": baseline["version_id"],
                           "pipeline": baseline["pipeline"],
                           "gate": base_gate.to_dict()}
    run.log(event="baseline", **summary["baseline"])

    # Everything below the loop is the host's half of the contract. The walk
    # itself -- order, inputs, outputs, coverage, nesting -- is the platform's.
    triggers = evaluation_triggers(structure)
    current = {"record": None}

    def before_step(step, operation):
        # An operator that stages a candidate inside its own call (OPRO does)
        # cannot pass the step id back out, so the host is told beforehand and
        # the version records the step rather than only the round.
        run.current_step = step.id

    def after_step(outcome):
        record = current["record"]
        produced = outcome.produced
        entry = {"step": outcome.step.id, "operation": outcome.operation,
                 "position": outcome.position.value,
                 "performer": outcome.performer.value,
                 "performed": outcome.performed,
                 "seconds": round(outcome.seconds, 2),
                 "inputs": list(outcome.inputs),
                 "satisfied": [credit.to_dict() for credit in outcome.satisfied],
                 "produced": {k: _brief(v) for k, v in produced.items()}}
        if outcome.note:
            entry["note"] = outcome.note
        if outcome.nested:
            entry["nested"] = [row.step.id for row in outcome.nested]
        record["steps"].append(entry)
        run.log(event="step", round=run.round, **entry)
        if "parents" in produced:
            run.state["parents"] = list(produced["parents"])
        if "policy" in produced:
            run.state["policy"] = produced["policy"]
        # A nested cycle's own steps already staged whatever they produced, so
        # the operation that holds the cycle must not stage it a second time.
        candidate = None if outcome.nested else produced.get("candidate")
        if candidate is not None:
            staged = run.stage_candidate(
                pipeline=candidate["pipeline"], parent=candidate["parent"],
                moves=candidate["moves"], rationale=candidate["rationale"])
            entry["staged"] = {"genid": staged["genid"],
                               "version_id": staged["version_id"],
                               "surface_violations": staged["surface_violations"],
                               "undeclared_parts": staged["undeclared_parts"]}
            if staged["surface_violations"]:
                raise lr.StopLap("surface violation: %s" % staged["surface_violations"])
        if "novelty" in produced and not produced["novelty"]["accept"]:
            run.state["staged"]["novelty"] = produced["novelty"]
            raise lr.StopLap("novelty rejected: " + produced["novelty"]["reason"])
        if "validation" in produced:
            run.state["staged"]["validation"] = produced["validation"]
            if not produced["validation"]["accept"]:
                raise lr.StopLap("validate rejected: "
                                 + produced["validation"]["reason"])
        if (outcome.position, outcome.operation) in triggers:
            staged = run.state["staged"]
            if staged.get("gate_score") is None:
                run.current_step = "round/%d/experiment/0" % run.round
                try:
                    result = run.bench.evaluate(
                        staged["solver_dir"], run.splits["gate"],
                        level=gate_level.name, billed=gate_level.billed)
                except Epfl6EvalError as error:
                    # A refusal is the platform's answer and is recorded as
                    # one: the candidate has no certified score, which the
                    # gate operator already reads as a discard. Scoring it
                    # some other way is the bypass this run does not have.
                    staged["refusal"] = str(error)
                    record["steps"].append(
                        {"step": run.current_step, "operation": "evaluate",
                         "performer": "framework", "position": "experiment",
                         "produced": {"refused": str(error)},
                         "note": "the platform refused this evaluation"})
                    run.log(event="evaluation_refused", round=run.round,
                            genid=staged["genid"], error=str(error))
                    return None
                run.record_result(staged["version_id"], result)
                record["steps"].append(
                    {"step": run.current_step, "operation": "evaluate",
                     "performer": "framework", "position": "experiment",
                     "produced": {"gate": result.to_dict()},
                     "note": "framework-owned; no stage name and no "
                             "Performer value for it"})
        return None

    runner = lr.LoopRunner(structure, package_root=config_path.parent,
                           run_dir=run.run_dir, services=run.services(),
                           before_step=before_step, after_step=after_step)
    summary["resolved_operations"] = sorted(runner.operations)

    rounds = args.rounds if args.rounds is not None else int(config["rounds"])
    carried: dict = {}
    for index in range(1, rounds + 1):
        run.round = index
        record = {"round": index, "steps": []}
        current["record"] = record
        lap = runner.lap(index, carried=carried)
        carried = dict(lap.carried)
        record["stopped"] = lap.stopped
        record["satisfied"] = [credit.to_dict() for credit in lap.satisfied()]
        record["free_positions"] = [p.value for p in lap.free_positions()]
        staged = run.state["staged"]
        if lap.stopped:
            staged["verdict"], staged["reason"] = "discard", lap.stopped
        elif staged is not baseline:
            verdict = lap.carried.get("gate") or {}
            staged["verdict"] = verdict.get("verdict") or "discard"
            staged["reason"] = verdict.get("reason") or "no gate operation ran"
        if staged is not baseline and staged["genid"] not in {
                row["genid"] for row in run.state["archive"]}:
            run.state["archive"].append(staged)
        record["candidate"] = {
            "genid": staged["genid"], "version_id": staged["version_id"],
            "pipeline": staged["pipeline"], "moves": staged["moves"],
            "probe_score": staged["probe_score"], "gate_score": staged["gate_score"],
            "feasible_rate": staged["feasible_rate"], "task_set": staged["task_set"],
            "verdict": staged["verdict"], "reason": staged["reason"]}
        record["billed_attempts_so_far"] = el.billed_attempts(run.calls)
        summary["rounds"].append(record)
        run.log(event="round", **record)

    # ---- the best accepted candidate, and one held-out measurement of it
    accepted = [row for row in run.state["archive"]
                if row.get("gate_score") is not None and row.get("verdict") == "keep"]
    best = min(accepted, key=lambda r: float(r["gate_score"])) if accepted else baseline
    summary["best"] = {"genid": best["genid"], "version_id": best["version_id"],
                       "pipeline": best["pipeline"],
                       "gate_mean_lut_ratio": best["gate_score"],
                       "gate_attempt_id": best.get("gate_attempt_id"),
                       "lineage": [v.version_id for v in
                                   run.ledger.lineage(best["version_id"])],
                       "trace": run.ledger.trace(best["version_id"])}
    # Selecting a candidate is a platform operation: the gate collection
    # records which attempt the run chose, and refuses when the task's stop
    # policy still wants attempts. A refusal is reported, not worked around.
    if best.get("gate_attempt_id"):
        summary["final_selection"] = run.bench.request_final(best["gate_attempt_id"])
        run.log(event="final_selection", **summary["final_selection"])
    # "or" would fall through on an empty string, so --final-split '' could
    # not switch the held-out measurement off: it quietly reverted to the
    # config's split and spent the sealed budget anyway.
    final_split = (config.get("final_split") if args.final_split is None
                   else args.final_split)
    if final_split:
        sealed = run.levels[config.get("sealed_level", "sealed")]
        run.current_step = "round/%d/experiment->observe/0" % run.round
        # The sealed collection is opened here and nowhere earlier, and its
        # baseline is the configured reference again: the same solver, the same
        # evaluator, the sealed set. The best candidate is one billed attempt
        # in that collection.
        for label, row in (("baseline", baseline), ("best", best)):
            try:
                result = run.bench.evaluate(
                    row["solver_dir"], final_split, level=sealed.name,
                    billed=sealed.billed, reference=(label == "baseline"))
            except Epfl6EvalError as error:
                summary.setdefault("held_out", {})[label] = {"refused": str(error)}
                run.log(event="held_out_refused", label=label, error=str(error))
                continue
            run.record_result(row["version_id"], result)
            summary.setdefault("held_out", {})[label] = result.to_dict()
            run.log(event="held_out", label=label, **result.to_dict())

    summary["evaluator_calls"] = len(run.calls)
    summary["billed_attempts"] = el.billed_attempts(run.calls)
    summary["instance_runs"] = run.bench.instance_runs
    summary["versions"] = len(run.ledger.versions())
    # What the platform says it did, read from the brokers rather than from
    # this file's own counters: the receipts, the completed attempts, and the
    # billed / unbilled split per collection.
    summary["platform_accounting"] = run.bench.accounting()
    summary["platform_calls"] = list(run.bench.calls)
    run.bench.close()
    (Path(args.run_dir) / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True, default=str), encoding="utf-8")
    print(json.dumps({"algorithm": config["algorithm"]["id"],
                      "metric": METRIC_ID, "direction": "minimize",
                      "baseline_gate": base_gate.mean_lut_ratio,
                      "best_gate": best.get("gate_score"),
                      "best_genid": best["genid"],
                      "held_out": {k: v.get("mean_lut_ratio")
                                   for k, v in (summary.get("held_out") or {}).items()},
                      "evaluator_calls": len(run.calls),
                      "billed_attempts": el.billed_attempts(run.calls),
                      "platform_accounting": summary["platform_accounting"],
                      "evaluator_fingerprint": run.bench.fingerprint,
                      "versions": len(run.ledger.versions())},
                     indent=2, sort_keys=True))
    return 0


def _tree_diff(before_root, after_root):
    """Paths that are new, removed or changed between two candidate trees."""
    before_root, after_root = Path(before_root), Path(after_root)

    def tree(root):
        return {str(p.relative_to(root)): p.read_bytes()
                for p in root.rglob("*") if p.is_file()}

    old, new = tree(before_root), tree(after_root)
    return sorted(name for name in set(old) | set(new)
                  if old.get(name) != new.get(name))


def _brief(value):
    text = json.dumps(value, default=str, sort_keys=True)
    return value if len(text) <= 600 else text[:600] + "...<truncated>"


if __name__ == "__main__":
    raise SystemExit(main())
