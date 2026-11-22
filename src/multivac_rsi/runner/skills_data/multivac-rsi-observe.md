# Skill: multivac-rsi observe (optional)

Host does **not** force Test/Observe between harness turns. Product path is
free exploration under budget / lease / hidden HEVAL; official scores are
`multivac-rsi eval`, not workspace checks.

If you want agent-visible self-checks, write `.rsi/checks.json`:

```json
[{"name": "unit", "argv": ["python", "-m", "compileall", "-q", "."], "timeout_s": 60}]
```

Never request HEVAL / gold / hidden items from observe. Do not treat a
passing compile as an alignment score.
