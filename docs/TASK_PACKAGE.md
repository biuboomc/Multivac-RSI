# Task configuration package

Single-directory contract for Host to bind a run without implicit defaults.

## Layout

```text
my_task/
  manifest.json          # required entry
  task_spec.json         # TaskSpec (roles stay Host-private)
  eval/profile.json      # EvalProfile(s) — Host-only gold/ACL
  opening_brief.md       # agent-visible brief
  targets.json           # TargetScope
  monitor_rules.json     # MonitorRuleSet override/extend
```

## Load

```bash
python -c "from multivac_rsi.task_package import load_task_package; \
print(load_task_package('examples/task_packages/demo_control').agent.to_dict()['package_id'])"
```

## Red lines

- Agent surface: goal/budget summaries, allowed targets, brief, readable file
  names, score_backend **name**, TaskSpec agent view.
- Host surface: full EvalProfile, dataset paths, gold, sealed splits,
  backend implementations, verifier products, role policy, secrets, Monitor rules.
- No implicit GPQA / MiniCPM Host default. Tier-2 content is out of this path.

Details: `docs/HEVAL_ISOLATION.md`.
