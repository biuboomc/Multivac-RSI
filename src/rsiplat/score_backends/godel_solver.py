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
