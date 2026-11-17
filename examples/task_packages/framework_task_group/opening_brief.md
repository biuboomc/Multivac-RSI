This package carries no benchmark of its own. The run configuration selects an
evaluation plugin group -- one external evaluation framework adapted once -- and
the framework tasks it scores (docs/EVALUATION_PLUGIN_GROUPS.md).

With `score_only` the run has no Agent: the platform scores the configured
reference models and reports their metrics. Without it, an Agent improves the
candidate and submits it as final_model, scored by the same tasks.
