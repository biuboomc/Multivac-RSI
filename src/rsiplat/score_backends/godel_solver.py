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
        value = float(raw[metric]["_aggregate"])
        # Profiles bind an opaque one-item Host session so EvalBroker can
        # retain a trajectory. Put the task aggregate into that item while
        # keeping the real benchmark receipt Host-private.
        datasets = tuple(getattr(profile, "datasets", ()) or ())
        if datasets:
            ds = datasets[0]
            item_id = ds.items[0].id if ds.items else "aggregate"
            return {ds.id: {item_id: value}}
        return {"_default": {metric: value}}
