"""Optional evaluator runtime adapters.

Adapters in this package remain Host-only. Their dependencies belong in the
evaluator image selected by a task package, not in the RSI core environment.
"""

from rsiplat.evaluators.lm_eval_harness import LmEvalHarnessAdapter

__all__ = ["LmEvalHarnessAdapter"]
