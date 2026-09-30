"""Host binding for Gödel solver-source evaluations."""
from __future__ import annotations

from pathlib import Path
from typing import Callable, Mapping, Any

from rsiplat.godel_eval import GodelProtocolError, validate_solver_source


class GodelSolverBackend:
    name = "godel_solver"

    def __init__(self, *, runner: Callable[[Path, Any], Mapping[str, Mapping[str, float]]] | None = None, **_kw):
        self.runner = runner

    def score(self, workroot: Path, profile):
        raise GodelProtocolError("Gödel solver evaluation requires an explicit Host runner; no answer-file fallback")

    def score_source(self, source: Path, profile):
        validate_solver_source(source)
        if self.runner is None:
            raise GodelProtocolError("Gödel Host runner is not bound")
        return dict(self.runner(Path(source), profile))


class GodelSourceScorer:
    """Adapt a Host runner to EvalBroker's aggregate code-scorer shape."""

    def __init__(self, runner: Callable[[Path, Any], Mapping[str, Mapping[str, float]]]):
        self.runner = runner

    def __call__(self, source: Path, profile):
        validate_solver_source(Path(source))
        raw = dict(self.runner(Path(source), profile))
        metric = str(profile.primary_metric)
        if metric not in raw or "_aggregate" not in raw[metric]:
            raise GodelProtocolError(f"Host Gödel runner omitted aggregate {metric}")
        # EvalBroker's no-dataset path consumes `_default` item values and
        # computes one aggregate. Keep the task metric in Host receipt data;
        # expose only the scalar through the Agent projection.
        return {"_default": {metric: float(raw[metric]["_aggregate"])}}
