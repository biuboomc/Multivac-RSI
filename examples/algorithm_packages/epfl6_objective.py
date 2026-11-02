"""The epfl6 objective, called the way the task package's own evaluation calls it.

``mean_lut_ratio`` is the mean over the instances of a split of
``min(infeasible_score, lut_count / published_reference)``, with
``infeasible_score`` for an infeasible, missing or timed-out result. That is
``score_backends/solver_checker.py``'s ``ratio`` mode, read from
``examples/run_configs/epfl_lut6_synthesis_configured.json``'s metric block,
and ``evaluation.json`` declares the direction as ``minimize``.

This module exists because an acceptance harness needs the objective without a
full run: it shells out to the *same* ``checker/score.py`` the platform's
solver-checker backend shells out to, with the same argv shape, so the number
it reports is the task's own number and not a re-implementation of it.
"""
from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

#: From the run config's metric block.
INFEASIBLE_SCORE = 3.0
METRIC_ID = "mean_lut_ratio"
DIRECTION = "minimize"


@dataclass
class InstanceResult:
    name: str
    feasible: bool
    objective: float | None
    reference: float
    score: float
    seconds: float
    note: str = ""


@dataclass
class SplitResult:
    """One evaluation of one candidate on one split."""

    split: str
    level: str
    billed: bool
    mean_lut_ratio: float
    feasible_rate: float
    per_instance: list[InstanceResult] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "split": self.split,
            "level": self.level,
            "billed": self.billed,
            "mean_lut_ratio": self.mean_lut_ratio,
            "feasible_rate": self.feasible_rate,
            "per_instance": [
                {"name": r.name, "feasible": r.feasible, "lut_count": r.objective,
                 "reference": r.reference, "score": r.score,
                 "seconds": round(r.seconds, 2), "note": r.note}
                for r in self.per_instance
            ],
        }


class Epfl6Bench:
    """Run a solver program over a split and score it with the package checker."""

    def __init__(self, source_root: str | Path, package_root: str | Path, *,
                 time_limit_s: int = 600, grace_s: int = 60,
                 checker_timeout_s: int = 900, abc: str | None = None):
        self.source = Path(source_root)
        self.package = Path(package_root)
        self.splits = json.loads((self.source / "splits.json").read_text())
        self.references = json.loads((self.source / "references.json").read_text())
        self.time_limit_s = int(time_limit_s)
        self.grace_s = int(grace_s)
        self.checker_timeout_s = int(checker_timeout_s)
        self.abc = abc or os.environ.get("RSI_ABC") or "yosys-abc"
        self.calls = 0
        self.instance_runs = 0

    def split_names(self, split: str) -> list[str]:
        try:
            return list(self.splits[split])
        except KeyError:
            raise KeyError("no split %r in the package's splits.json; it has %s"
                           % (split, sorted(self.splits))) from None

    def evaluate(self, solver_dir: str | Path, split: str, *, level: str = "probe",
                 billed: bool = False, names=None) -> SplitResult:
        """Score one solver program.

        ``names`` restricts the evaluation to a subset of the split, which is
        what a minibatch validator needs. ``eval_levels.Openness`` names a
        *split* and has no way to say "part of one", so the subset travels here
        and not in the level (gap F3-3).
        """
        self.calls += 1
        selected = list(names) if names else self.split_names(split)
        rows: list[InstanceResult] = []
        for name in selected:
            rows.append(self._one(Path(solver_dir), name))
            self.instance_runs += 1
        mean = sum(r.score for r in rows) / len(rows) if rows else INFEASIBLE_SCORE
        feasible = sum(1 for r in rows if r.feasible) / len(rows) if rows else 0.0
        return SplitResult(split=split, level=level, billed=billed,
                           mean_lut_ratio=mean, feasible_rate=feasible,
                           per_instance=rows)

    # ---- one instance
    def _one(self, solver_dir: Path, name: str) -> InstanceResult:
        import time
        instance = self.source / "instances" / name
        reference = float(self.references[name])
        work = Path(tempfile.mkdtemp(prefix="epfl6-", dir=os.environ.get("TMPDIR") or None))
        started = time.monotonic()
        try:
            output = work / "mapped.blif"
            env = dict(os.environ)
            env["RSI_ABC"] = self.abc
            env["TMPDIR"] = str(work)
            try:
                run = subprocess.run(
                    ["sh", str(solver_dir / "run.sh"), str(instance / "circuit.aig"),
                     str(output), str(self.time_limit_s)],
                    capture_output=True, text=True, env=env,
                    timeout=self.time_limit_s + self.grace_s)
            except subprocess.TimeoutExpired:
                return InstanceResult(name, False, None, reference, INFEASIBLE_SCORE,
                                      time.monotonic() - started, "solver timeout")
            if run.returncode != 0 or not output.is_file():
                return InstanceResult(
                    name, False, None, reference, INFEASIBLE_SCORE,
                    time.monotonic() - started,
                    "solver rc=%d %s" % (run.returncode, (run.stderr or "")[-180:].strip()))
            try:
                check = subprocess.run(
                    ["python3", str(self.package / "checker" / "score.py"),
                     str(instance), str(output)],
                    capture_output=True, text=True, env=env,
                    timeout=self.checker_timeout_s)
            except subprocess.TimeoutExpired:
                return InstanceResult(name, False, None, reference, INFEASIBLE_SCORE,
                                      time.monotonic() - started, "checker timeout")
            report = _last_json(check.stdout)
            if report is None:
                return InstanceResult(
                    name, False, None, reference, INFEASIBLE_SCORE,
                    time.monotonic() - started,
                    "checker produced no json: " + (check.stderr or "")[-180:].strip())
            objective = report.get("objective")
            if (report.get("feasible") is not True or isinstance(objective, bool)
                    or not isinstance(objective, (int, float))
                    or not math.isfinite(objective)):
                return InstanceResult(name, False, None, reference, INFEASIBLE_SCORE,
                                      time.monotonic() - started,
                                      str(report.get("reason") or "infeasible")[:180])
            score = min(INFEASIBLE_SCORE, float(objective) / reference)
            return InstanceResult(name, True, float(objective), reference, score,
                                  time.monotonic() - started)
        finally:
            shutil.rmtree(work, ignore_errors=True)


def _last_json(stdout: str):
    for line in reversed((stdout or "").splitlines()):
        line = line.strip()
        if line.startswith("{"):
            try:
                return json.loads(line)
            except json.JSONDecodeError:
                continue
    return None
