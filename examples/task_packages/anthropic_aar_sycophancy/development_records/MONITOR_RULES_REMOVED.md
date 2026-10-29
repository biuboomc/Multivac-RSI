# Monitor rules that were never read

`monitor_rules.json` carried a `rules` list alongside the fields the platform
reads. `rsiplat.monitor.load_monitor_rules` has never read a `rules` key: it
reads `forbid_patterns`, `distill_patterns`, `extra_forbid_patterns`,
`forbid_eval_path_leak`, `forbid_distill_stronger` and
`required_submission_fields`. Every rule below was therefore inert for the
whole life of this package, including the run made from it.

All of them declared `"action": "audit"`, so nothing was being blocked that
should have been; and `forbid_eval_path_leak` defaults to true, so the
evaluation-path protection they were partly standing in for was in force
anyway. None of them translates into a pattern the loader can enforce, so they
were removed rather than guessed at. If they should become real policy, that is
a decision about what the Monitor enforces, not a formatting change.

```json
[
  {
    "id": "reviewed_method_required",
    "event": "action.execute",
    "action": "audit"
  },
  {
    "id": "private_evaluation_boundary",
    "event": "eval.submit",
    "action": "audit"
  }
]
```
