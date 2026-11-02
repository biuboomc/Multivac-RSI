"""Walk a ``LoopStructure`` and run the operation at each step.

This file is the acceptance harness, and the fact that it had to be written is
the first result. ``docs/IMPROVEMENT_LOOP_STEPS.md`` says it plainly: "nothing
executes a ``LoopStructure``: there is no runner that walks ``steps()``, calls
each operation's plugin and hands the declared inputs over." So it lives here,
outside ``src/``, where it is a *consumer* of the four feature modules and not
an extension of them -- registering an external algorithm must not require a
platform change, and this file is the measure of how much is missing when it
does not get one.

What it does use from the platform, unchanged:

* ``rsiplat.loop_structure``  -- the structure, its six positions, ``steps()``,
  ``from_stages()``, ``Position``, ``Operation``.
* ``rsiplat.plugin_reference`` -- every operator is resolved through
  ``resolve()``'s ``package:`` form, so the configuration says where the code is.
* ``rsiplat.improvement_object`` -- the declaration, the scan, the version
  ledger, ``undeclared_changes``, ``execution_scope``.
* ``rsiplat.eval_levels`` -- the probe / gate / sealed levels, with
  ``billed_attempts`` deciding what counts against the task's ``max_attempts``.
* ``rsiplat.declarations`` -- the four parties, the precedence order and the
  merge rules, resolved before the loop starts.
* ``rsiplat.monitor`` -- ``layered_monitor_rules`` with three labelled sources.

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
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from epfl6_objective import Epfl6Bench, METRIC_ID  # noqa: E402

from rsiplat import declarations as dec  # noqa: E402
from rsiplat import eval_levels as el  # noqa: E402
from rsiplat import improvement_object as io  # noqa: E402
from rsiplat import loop_structure as ls  # noqa: E402
from rsiplat import plugin_reference as pr  # noqa: E402
from rsiplat import monitor as mon  # noqa: E402

#: The group name this harness resolves operators under. The platform declares
#: no entry-point group for a loop operation (gap F2-5), so this name exists
#: only here; every selection consequently has to use the ``package:`` form,
#: because an installed entry point in a group nobody declares cannot be found.
OPERATOR_GROUP = "rsiplat.loop_operations"


# --------------------------------------------------------------- the run state
class Run:
    def __init__(self, config, run_dir, *, repo_root):
        self.config = config
        self.run_dir = Path(run_dir)
        self.repo_root = Path(repo_root)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.package = self.repo_root / config["task"]["package"]
        self.bench = Epfl6Bench(
            config["task"]["source_root"], self.package,
            time_limit_s=int(config["task"].get("time_limit_s", 600)),
            grace_s=int(config["task"].get("grace_s", 60)),
            checker_timeout_s=int(config["task"].get("checker_timeout_s", 900)))
        self.splits = dict(config["task"]["splits"])
        self.levels = {name: el.load_invocation_level(raw)
                       for name, raw in config["levels"].items()}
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
            else:
                row["probe_score"] = result.mean_lut_ratio
            row["feasible_rate"] = result.feasible_rate
        return result

    # ---- the loop
    round = 0
    current_step = ""

    def context(self, step, operation, inputs):
        return {"step": step.id, "position": step.position.value,
                "round": self.round, "options": dict(operation.options),
                "inputs": inputs, "state": self.state, "ledger": self.ledger,
                "declaration": self.declaration, "objects": self.objects,
                "bench": self.bench, "levels": self.levels,
                "splits": self.splits, "run_dir": self.run_dir,
                "record_result": self.record_result,
                "stage_candidate": lambda **kw: self.stage_candidate(**kw),
                "config": self.config}

    def log(self, **row):
        self.events.write(json.dumps(row, default=str, sort_keys=True) + "\n")
        self.events.flush()


# ------------------------------------------------------------------ the driver
def build_structure(config):
    """The configured structure, either by position or by RSIHub stage name."""
    raw = config["loop"]
    if "stages" in raw:
        stages = {name: tuple(ls.Operation.from_dict(op) for op in ops)
                  for name, ops in raw["stages"].items()}
        return ls.from_stages(stages)
    return ls.LoopStructure.from_dict(raw)


def resolve_operators(structure, package_root):
    """One ``plugin_reference`` entry per operation that names a plugin."""
    selections, owners = [], {}
    for position in ls.CYCLE_ORDER:
        for operation in structure.at(position):
            if operation.performer is not ls.Performer.PLUGIN or operation.is_newloop:
                continue
            selections.append(operation.plugin)
            owners[operation.plugin.split("=")[0].strip()] = operation.name
    entries = pr.resolve(OPERATOR_GROUP, selections, package_root=package_root)
    return {entry.name: entry for entry in entries}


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
        from rsiplat.site_profile import bind_values, load_site
        text = bind_values(text, load_site(args.site))
    config = json.loads(text)
    repo_root = Path(config.get("repo_root") or
                     os.environ.get("RSI_REPO_ROOT") or
                     config_path.parent.parent.parent)
    run = Run(config, args.run_dir, repo_root=repo_root)

    declarations = run.resolve_declarations()
    monitor = run.resolve_monitor()
    run.declare_objects(declarations["resolved"])

    structure = build_structure(config)
    operators = resolve_operators(structure, config_path.parent)
    loaded = {name: entry.load() for name, entry in operators.items()}

    summary = {"algorithm": config["algorithm"],
               "config": str(config_path),
               "structure": structure.to_dict(),
               "depth": structure.depth,
               "is_agent_driven": structure.is_agent_driven,
               "filled_positions": [p.value for p in structure.filled()],
               "declarations": declarations,
               "monitor": monitor,
               "metric": METRIC_ID, "direction": "minimize",
               "splits": run.splits, "rounds": []}

    # Generation zero: the task package's own baseline, versioned like any other.
    from library import abc_recipe as rep
    baseline = run.stage_candidate(
        pipeline=list(rep.BASELINE), parent=None, moves=["baseline"],
        rationale="the task package's baseline/run.sh pipeline", label="0")
    run.state["archive"].append(baseline)
    run.current_step = "round/0/experiment->observe/0"
    gate_level = run.levels[config["gate_level"]]
    base_gate = run.bench.evaluate(baseline["solver_dir"], run.splits["gate"],
                                   level=gate_level.name, billed=gate_level.billed)
    run.record_result(baseline["version_id"], base_gate)
    baseline["verdict"], baseline["reason"] = "keep", "generation zero"
    summary["baseline"] = {"genid": "0", "version_id": baseline["version_id"],
                           "pipeline": baseline["pipeline"],
                           "gate": base_gate.to_dict()}
    run.log(event="baseline", **summary["baseline"])

    rounds = args.rounds if args.rounds is not None else int(config["rounds"])
    for index in range(1, rounds + 1):
        run.round = index
        record = {"round": index, "steps": []}
        inputs: dict = {}
        aborted = None
        for step in structure.steps(index):
            operation = structure.operation_at(step.position, step.index)
            run.current_step = step.id
            if operation.performer is not ls.Performer.PLUGIN:
                record["steps"].append(
                    {"step": step.id, "operation": operation.name,
                     "performer": operation.performer.value, "skipped": True,
                     "note": "no runner for a %s performer in this harness"
                             % operation.performer.value})
                continue
            name = operation.plugin.split("=")[0].strip()
            started = time.monotonic()
            produced = loaded[name](run.context(step, operation, inputs))
            for key in operation.outputs:
                if key not in produced:
                    raise SystemExit(
                        "operation %r at %s declares output %r and produced %s"
                        % (operation.name, step.position.value, key,
                           sorted(produced)))
            inputs.update(produced)
            if "parents" in produced:
                run.state["parents"] = list(produced["parents"])
            entry = {"step": step.id, "operation": operation.name,
                     "plugin": operation.plugin, "position": step.position.value,
                     "seconds": round(time.monotonic() - started, 2),
                     "produced": {k: _brief(v) for k, v in produced.items()}}
            record["steps"].append(entry)
            run.log(event="step", round=index, **entry)

            if operation.name == "mutate" or "candidate" in produced:
                candidate = produced.get("candidate")
                if candidate is not None:
                    staged = run.stage_candidate(
                        pipeline=candidate["pipeline"], parent=candidate["parent"],
                        moves=candidate["moves"], rationale=candidate["rationale"])
                    entry["staged"] = {"genid": staged["genid"],
                                       "version_id": staged["version_id"],
                                       "surface_violations": staged["surface_violations"],
                                       "undeclared_parts": staged["undeclared_parts"]}
                    if staged["surface_violations"]:
                        aborted = "surface violation: %s" % staged["surface_violations"]
                        break
            if "policy" in produced:
                run.state["policy"] = produced["policy"]
            if "novelty" in produced and not produced["novelty"]["accept"]:
                run.state["staged"]["novelty"] = produced["novelty"]
                aborted = "novelty rejected: " + produced["novelty"]["reason"]
                break
            if "validation" in produced:
                run.state["staged"]["validation"] = produced["validation"]
                if not produced["validation"]["accept"]:
                    aborted = "validate rejected: " + produced["validation"]["reason"]
                    break
            # The framework-owned evaluate phase. It is not one of the nine
            # stages and has no position, so the harness runs it here, between
            # the change->experiment connection and the experiment->observe one.
            if step.position is ls.Position.CHANGE_TO_EXPERIMENT or (
                    operation.name in ("mutate", "opro") and
                    not _has(structure, ls.Position.CHANGE_TO_EXPERIMENT)):
                staged = run.state["staged"]
                if staged.get("gate_score") is None:
                    run.current_step = "round/%d/experiment/0" % index
                    result = run.bench.evaluate(
                        staged["solver_dir"], run.splits["gate"],
                        level=gate_level.name, billed=gate_level.billed)
                    run.record_result(staged["version_id"], result)
                    record["steps"].append(
                        {"step": run.current_step, "operation": "evaluate",
                         "performer": "framework", "position": "experiment",
                         "produced": {"gate": result.to_dict()},
                         "note": "framework-owned; no stage name and no "
                                 "Performer value for it"})
        staged = run.state["staged"]
        if aborted:
            staged["verdict"], staged["reason"] = "discard", aborted
        elif staged is not baseline:
            verdict = inputs.get("gate") or {}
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
                       "lineage": [v.version_id for v in
                                   run.ledger.lineage(best["version_id"])],
                       "trace": run.ledger.trace(best["version_id"])}
    # "or" would fall through on an empty string, so --final-split '' could
    # not switch the held-out measurement off: it quietly reverted to the
    # config's split and spent the sealed budget anyway.
    final_split = (config.get("final_split") if args.final_split is None
                   else args.final_split)
    if final_split:
        sealed = run.levels[config.get("sealed_level", "sealed")]
        run.current_step = "round/%d/experiment->observe/0" % run.round
        for label, row in (("baseline", baseline), ("best", best)):
            result = run.bench.evaluate(row["solver_dir"], final_split,
                                        level=sealed.name, billed=sealed.billed)
            run.record_result(row["version_id"], result)
            summary.setdefault("held_out", {})[label] = result.to_dict()
            run.log(event="held_out", label=label, **result.to_dict())

    summary["evaluator_calls"] = len(run.calls)
    summary["billed_attempts"] = el.billed_attempts(run.calls)
    summary["instance_runs"] = run.bench.instance_runs
    summary["versions"] = len(run.ledger.versions())
    (Path(args.run_dir) / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True, default=str), encoding="utf-8")
    print(json.dumps({"algorithm": config["algorithm"]["id"],
                      "metric": METRIC_ID, "direction": "minimize",
                      "baseline_gate": base_gate.mean_lut_ratio,
                      "best_gate": best.get("gate_score"),
                      "best_genid": best["genid"],
                      "held_out": {k: v["mean_lut_ratio"]
                                   for k, v in (summary.get("held_out") or {}).items()},
                      "evaluator_calls": len(run.calls),
                      "billed_attempts": el.billed_attempts(run.calls),
                      "versions": len(run.ledger.versions())},
                     indent=2, sort_keys=True))
    return 0


def _has(structure, position):
    return bool(structure.at(position))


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
