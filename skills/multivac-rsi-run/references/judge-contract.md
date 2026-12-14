# Caller-Supplied Judge Contract (`script-judge`)

The `script-judge` evaluation plugin (`multivac_rsi.task_evaluations:script-judge`)
lets any caller plug in an arbitrary scoring script or command without writing
a custom Python evaluation plugin.

## Plugin Configuration Schema

Place this under `task_setup.options.evaluation` in `run_config.json`:

```json
{
  "plugin": "script-judge",
  "options": {
    "judge": {
      "path": "judge/judge.py",
      "argv": [
        "{python}", "{judge}",
        "--candidate", "{candidate}",
        "--split", "{split}",
        "--data", "{data}",
        "--repeat", "{repeat}",
        "--seed", "{seed}",
        "--out", "{out}"
      ],
      "timeout_s": 300,
      "name": "my-problem-judge",
      "version": "1.0",
      "env": {},
      "pass_env": []
    },
    "splits": {
      "practice": "splits/practice",
      "sealed": "splits/sealed"
    },
    "feedback_split": "practice",
    "final_split": "sealed",
    "agent_split": "practice",
    "metrics": [
      {"id": "score", "direction": "maximize", "primary": true, "aggregate": "mean"}
    ],
    "candidate_kind": "code",
    "reference_id": "baseline",
    "repeats": 1,
    "final_repeats": 3,
    "dispersion_max_std": 0.05,
    "execution": "local"
  }
}
```

### Supported `judge.argv` Placeholders

| Placeholder | Value passed by Host |
|---|---|
| `{python}` | Host Python executable (`execution: "local"`) or `options.python` (`execution: "compute"`) |
| `{judge}` | Path to the Host-frozen judge file or directory |
| `{candidate}` | Path to the Host-frozen candidate snapshot (never the live Agent workspace) |
| `{split}` | Name of the split being scored (`practice`, `sealed`, etc.) |
| `{data}` | Path to the Host-frozen split file or directory |
| `{out}` | Path to a fresh output JSON file inside an isolated temporary workdir |
| `{repeat}` | Zero-based repeat index (`0`, `1`, ...) |
| `{seed}` | Integer seed for this repeat (from `seeds` or `0, 1, ...`) |
| `{workdir}` | Isolated per-repeat working directory |

The Host also sets `MULTIVAC_JUDGE_SPLIT`, `MULTIVAC_JUDGE_REPEAT`, and
`MULTIVAC_JUDGE_SEED` in the judge environment.

## Judge Output JSON Schema

Write a single JSON object to `{out}` (or print it as the final JSON line on
stdout) and exit `0`:

```json
{
  "metrics": {
    "score": 0.875,
    "latency_ms": 14.2
  },
  "per_task": {
    "case_001": 1.0,
    "case_002": 0.75
  },
  "notes": "passed 7/8 cases"
}
```

Rules enforced fail-closed by the plugin:

- Every metric declared in `options.metrics` must appear in `metrics` as a
  finite number (not `bool`, `NaN`, or `Inf`).
- Non-zero exit codes, timeouts, missing JSON, or missing declared metrics
  reject the evaluation cleanly.
- `per_task` is optional and is only projected to the Agent on non-final splits
  when `feedback_detail == "measure"`.

## Judge Identity and Dispersion

Every evaluation receipt records two E5 metadata blocks (also surfaced in
`result.json` by `multivac_rsi.inbound result` / `fetch`):

1. **`judge_identity`**:
   - `name`, `version`, `argv`
   - `bundle_sha256`: SHA-256 of the frozen judge file/directory (ignoring Python bytecode)
   - `sha256`: canonical SHA-256 combining `name`, `version`, `bundle_sha256`, `argv`, and static `env`
   - Verified on every `score()` call; any post-freeze tampering fails closed.
2. **`judge_dispersion`**:
   - Keyed by metric id: `{"n", "aggregate", "value", "mean", "std", "min", "max", "range", "values", "seeds", "consistent"}`
   - Set `repeats` (gate) and `final_repeats` (sealed held-out) `> 1` for
     stochastic simulators or LLM-as-a-judge scorers.
   - Set `dispersion_max_std` to define the stability threshold for `consistent`.

## LLM-as-a-Judge & Compute-Lease Execution

- **LLM-as-a-judge credentials**: list required variable names in
  `judge.pass_env` (for example `["JUDGE_API_KEY", "JUDGE_API_BASE"]`). Values
  are passed to the judge process at runtime and are **never** written into
  protocol snapshots, receipts, or `result.json`.
- **Isolated compute execution**: set `"execution": "compute"` and supply
  `"evaluator_compute": {"backend": "docker", "options": {...}}` (or your
  site's registered cluster backend plugin) plus `"image"`, `"cpu"`,
  `"mem_gb"`, and optional `"gpu"`. The plugin leases a `Role.HEVAL` unit,
  stages the frozen judge, split, and candidate, runs the command, retrieves
  `{out}`, and releases the lease.
- **Sealed split isolation**: `agent_split` is strictly forbidden from equaling
  `final_split`. Only `agent_split` (if non-null) is copied into the Agent's
  `practice/` staging area.
