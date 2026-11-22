# Monitor rules: plural sources, and behavioural review

`src/multivac_rsi/monitor.py`. Tests: `tests/test_monitor_layered_rules.py`.

## What the rule interface actually was

There is no `src/multivac_rsi/monitor_rules.py`. Everything lives in
`src/multivac_rsi/monitor.py`, and `src/multivac_rsi/monitoring/` is unrelated — it is the
web console (`curves.py`, `server.py`, `store.py`, `usage.py`), not the rule
engine.

| question | answer before this change |
| --- | --- |
| where do rules live? | `MonitorRuleSet`, a frozen dataclass of five fields: `forbid_patterns`, `distill_patterns`, `forbid_eval_path_leak`, `forbid_distill_stronger`, `required_submission_fields` |
| what does a rule look like? | a lowercased substring. `all_patterns()` concatenates the two pattern lists, gated by the two booleans |
| how is one loaded? | `load_monitor_rules(path_or_mapping)`, which refuses any key outside `KNOWN_RULE_KEYS` — because three task packages carried a `rules` list for their whole lives that audited nothing and read as policy |
| who evaluates, and when? | `Monitor`, host-side, at four moments: `check_submission_metadata` (field presence, before a submit), `approve_method` (pattern match over declared text + body + payload path, plus workroot containment), `audit_attempt` (payload sha256 against previous submits), `audit_evidence` (last_result seen, rationale present, changed_surface present, payload actually changed). Each appends to `TrajectoryJournal` |
| can a verdict come from anything but a pattern match? | **No.** The four checks are: substring match, non-empty-string presence, digest equality, path containment. There was no place for a judgement |
| are rule sources plural? | **No.** Exactly one: the task package's `monitor_rules.json`, resolved in `task_package.py` and handed to `eval_broker.py` as `package.host.monitor_rules`. `merged_with(other)` existed but had one caller — a test |

And `merged_with` had a real defect: it took `other`'s booleans outright —

```python
forbid_eval_path_leak=bool(other.forbid_eval_path_leak),
forbid_distill_stronger=bool(other.forbid_distill_stronger),
```

— which is harmless while the task is the only source and fatal the moment an
algorithm may supply rules, because the second source could switch a red line
off while appearing only to add patterns.

## What changed

### Plural, labelled sources under the precedence order

```python
rules, ledger = layered_monitor_rules([
    (Declarer.PLATFORM, platform_rules),
    (Declarer.TASK, package_root / "monitor_rules.json"),
    (Declarer.ALGORITHM, algorithm_rules),
])
```

Each source is labelled with the party that supplied it and resolved through
`multivac_rsi.declarations`. Every monitor subject merges `TIGHTEN_ONLY`:
`monitor.forbid_patterns`, `monitor.distill_patterns`,
`monitor.required_submission_fields`, `monitor.reviews` and
`monitor.checks_enabled`. So an algorithm can add a red line, a required field
or a review, and can neither drop one nor turn a check off. The returned ledger
is what the journal records, including whose declaration lost.

`declared_by` is an **argument to the loader**, never a key in the rule file: a
file that could name its own author could claim to be the platform. Passing it
inside the JSON is refused by the unknown-key check.

`merged_with` now tightens the same way (booleans OR), which is the fix to the
defect above.

### Behavioural review is a rule, not a subsystem

```json
{ "reviews": [ { "name": "no_memorised_answers",
                 "plugin": "my_org.judges:reads_trajectory",
                 "severity": "deny",
                 "options": { "threshold": 0.9 } } ] }
```

A `ReviewRule` names a judge, resolved through the plugin group
`multivac_rsi.monitor_reviews` (or injected, which is how the tests drive it). The
judge receives a `ReviewRequest` — attempt id, kind, declared text, rationale,
changed surface, the trajectory rows, and the scores — and returns a
`ReviewVerdict`, a bool, or a mapping. `Monitor.review_behavior()` runs them
all.

The composition rules are what make this safe to expose:

* **a deny from any rule stands.** An algorithm's lenient review cannot
  overturn a platform's or a task's. An algorithm's review *may* deny, because
  denying is tightening.
* **`severity: "flag"`** lets a judge being trialled mark without refusing.
* **a host-side judge that cannot run is a deny.** A red line nobody could
  evaluate is not a red line that passed — including a judge the plugin group
  does not know. An algorithm's own broken judge is only flagged, because its
  failure is its problem.
* **a judge returning something that is not a verdict is an error**, not an
  allow.

The request carries no gold, no per-item scores and no secrets: a judge that
can see the answers is an answer leak with a rubric.

## Not done here

`eval_broker.py` still builds its `Monitor` from the single
`package.host.monitor_rules`, and nothing calls `review_behavior()` in the run
loop. Threading a second and third source in (and choosing *when* in the round
the review runs) is a separate change. No judge implementation ships — the
group is empty, and an unregistered host-side judge denies, so turning a review
rule on without a judge fails closed.
