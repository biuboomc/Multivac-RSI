"""OSWorld task-evaluation plugins carried by the task package."""

from .evaluation import OsWorldHarnessEvaluation
from .outer_harness_evaluation import OsWorldOuterHarnessEvaluation

__all__ = ["OsWorldHarnessEvaluation", "OsWorldOuterHarnessEvaluation"]
