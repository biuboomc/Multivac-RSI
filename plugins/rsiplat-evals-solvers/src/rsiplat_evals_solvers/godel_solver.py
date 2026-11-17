"""Host binding for Gödel solver-source evaluations."""
from __future__ import annotations

from pathlib import Path
from typing import Callable, Mapping, Any

from rsiplat_evals_solvers.godel_eval import GodelProtocolError, validate_solver_source
