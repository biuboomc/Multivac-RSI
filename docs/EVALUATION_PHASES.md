# Evaluation phases

An evaluation target may declare `phase: "iteration"` (the default) or
`phase: "final"`. Iteration targets provide feedback for candidate revisions.
Final targets verify the Agent's selected candidate using a fixed protocol.

Targets in the same phase compose through the existing group interface. They
share the candidate and preserve independent metric namespaces. A final target
is not included in the repeated iteration group. Target order never promotes a
final-only metric into the iteration primary target. At least one iteration
target is required.

```json
{
  "targets": [
    {"id": "proxy", "phase": "iteration", "adapter": "my-public-evaluator"},
    {"id": "holdout", "phase": "final", "adapter": "my-fixed-evaluator"}
  ]
}
```

This illustrates phase selection only; normal suite, candidate, metric and
runtime fields are still required. `execution_target()` compiles the iteration
phase, and `execution_target("final")` compiles configured final targets.

Configured final targets require a selected task finalization plugin declaring
`finalization_phases = ('final',)` and implementing `finalize`, before
Host creation/resource allocation. Merely listing a final target does not
execute it or certify acceptance. The plugin implements its fixed post-selection
protocol; the Agent continues to own research iteration and candidate choice.
This is the existing finalization contract, not an automatic research controller.

AI4AI's public128 and Formal413 are the first migration: public128 provides
iteration feedback; Formal413 remains post-selection acceptance. No benchmark
name dispatch or exception was added to the generic grouping mechanism.

This change is under regression testing and does not modify already-started
episodes, their frozen target configurations, receipts or fingerprints.
