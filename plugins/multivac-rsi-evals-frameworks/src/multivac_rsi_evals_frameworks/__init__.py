"""Evaluation framework adapters and the task groups built on them.

One external evaluation framework is adapted once (``registrations``, the
``multivac_rsi.evaluation_adapters`` group); a framework task group
(``framework_group``, ``lm_eval_group``) then makes every task that framework
knows selectable as an evaluation plugin. None of this is part of the
platform. See docs/EVALUATION_PLUGIN_GROUPS.md.
"""
