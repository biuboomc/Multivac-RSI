# Harness availability matrix

- Generated: `2026-11-04T18:29:44Z` (UTC) by `scripts/harness_availability_probe.py`. This file is that script's
  output; it is rewritten on every run, so an edit made here does not survive one.
  Correct the generator instead.
- Counts re-censused 2026-11-10: 176 top-level run directories, 172 with a run
  configuration; example configs counted as occurrences of `"harness": "<id>"`
  (91 occurrences across 84 files), which is the method this file has always used.
- Registered engines: `claude-code, codex, dsh, opencode, pi` — read from `src/multivac_rsi/harness_engine.py`
  (`BUILTIN_ENGINES`, plus whatever the additive entry-point group
  `multivac_rsi.harness_engines` installs). No engine name is written down in the
  generator, so this list cannot fall behind the registry. `python -m
  multivac_rsi.harness_engine` prints the same registry, with what each engine requires.
- Live model calls: `0` (default 0 = start and surface only;
  `RSI_HAVAIL_LIVE=1` lets each engine take one real turn).
- **`claude-code` is not open source** — Claude Code CLI (@anthropic-ai/claude-code, vendored native build; Anthropic commercial terms). `require_open_source` (`src/multivac_rsi/runner/harness.py`) refuses it unless
  `RSI_ACCEPTED_PROPRIETARY_HARNESSES` names it: a comma-separated list of exact engine
  ids, read from the **process environment**, not from any run-configuration
  field. Without it, `start()` raises before the engine does anything — which is
  what the `start` column below reports for it.
- What the columns are worth: `start`, `run_turn` and `gate inject` are this probe's
  own in-process result from the run that wrote this file, and say nothing about a real
  rjob. `exercised` is counted from configurations. `real rjob` is raised above
  `untested` only by a committed artifact directory that exists; the generator looks
  for one instead of asserting it, which is why none is claimed here.
- **`binary/sdk` is the machine this probe ran on, not the machine a run uses.** It is
  `shutil.which` in this process, and it is deliberately that: the probe measures what
  it can reach, and it cannot reach a registry image. A run's Agent does not execute
  here — it executes in the agent-runner container — so `not found on this host` is a
  fact about a control host and answers no question about whether a run can select the
  engine. The engine itself agrees: it reports a missing binary when a turn is taken,
  not when it is started, which is why such an engine still shows `start: yes` above.
  The question that column cannot answer — which *image* holds each binary — is
  answered by `RUNNER_BUILDS` and `SOLVER_BUILDS` in `tests/test_portable_agent_runner_image.py`, which record what
  each build held when somebody ran it. No digest is written here: the deployment's
  runner is a site value and this document is tracked.

| Engine | start | run_turn | gate inject | binary/sdk on the probe host | exercised | real rjob | requires |
|--------|-------|----------|-------------|------------------------------|-----------|-----------|----------|
| claude-code | refused | not reached | no | `/usr/local/bin/claude` | **exercised** — 40 runs, 16 example configs | untested | binaries `claude`; install prefix `RSI_CLAUDE_CODE_HOME`; credential `OPENAI_API_KEY`; config requires `base_url`, `model`; reads `agent.harness_profile`; native trace export; addable to a base that lacks it by `docker/agent-runner/Dockerfile.claude-code` |
| codex | yes | not run | yes | `/usr/local/bin/codex` | **exercised** — 55 runs, 12 example configs | untested | binaries `codex`; install prefix `RSI_CODEX_HOME`; credential `OPENAI_API_KEY`; config requires `model`; reads `agent.harness_profile`; native trace export |
| dsh | yes | not run | yes | `not found on this host` | **exercised** — 60 runs, 61 example configs | untested | binaries `dsh`; install prefix `RSI_DSH_HOME`; credential `DSH_API_KEY`, `DEEPSEEK_API_KEY`, `OPENAI_API_KEY`; config requires `model`; reads `agent.harness_profile`; native trace export |
| opencode | yes | not run | yes | `not found on this host` | **exercised** — 10 runs, 1 example config; one reached `ok: true` (`ac001-val-opencode-20261105n`) | untested | binaries `opencode`, `opencode-ai`; install prefix `RSI_OPENCODE_HOME`; credential `OPENAI_API_KEY`; config requires `model`; needs a PTY |
| pi | yes | not run | yes | `not found on this host` | **exercised** — 7 runs, 1 example config; one reached `ok: true` (`ac001-val-pi-20261105h`) | untested | binaries `pi`; install prefix `RSI_PI_HOME`; credential `OPENAI_API_KEY`; config requires `model`; needs a PTY |

## How `exercised` was counted

- **Runs:** every run configuration under this deployment's run root (`{site:rsi_root}/runs/`, which the site profile names and no tracked file does), read at its `agent.harness` field. Of 121 top-level run directories, 118 carry a run configuration (`<id>/control/run_config.json`, or `<id>/run_config.json` for the older ones) and 0 of those named no engine.
- The remaining 3 directories carry no run configuration at all (`adapter-smoke-20261102`, `algorithm_packages`, `nsprobe-20261102`) and were skipped rather than counted as runs that chose nothing.
- **Example configurations:** occurrences of a `"harness": "<id>"` key under `examples/` — 63 files name one.
- Neither count is a correctness claim. Each says only that something real selected the
  engine; an engine with none of either is adapted and registered and nothing more.

## Probe diagnostics

### `claude-code`
- start: `refused`; run_turn: `not reached`
- error: `ValueError: harness 'claude-code' is not open source; refused by multivac_rsi policy unless RSI_ACCEPTED_PROPRIETARY_HARNESSES names it`
- diagnostic: `None`
- notes: ['caps=claude-code open_source=False', 'refused by require_open_source before start() did anything']

## What is not evidenced here

- **No committed artifact in this repository evidences a real rjob run, for any engine.**
  The generator reports `evidenced` only for an engine with a committed
  `real-rjob-harness-smoke-<engine>` directory under `artifacts/`, and there is none. An earlier
  version of this document claimed `tested_elsewhere` for four engines and cited four such
  directories that have never existed; the citations were hard-coded, so nothing checked
  them. The real-rjob smoke is driven by `scripts/e2e-real-rjob-harness-smoke.sh` (and
  `scripts/e2e-real-rjob-harness-smoke-gpu1.sh`), which writes wherever it is pointed and
  commits nothing here; see `docs/CODEX_TURN_END.md` for how a codex rjob turn ends.
- The probe's per-engine JSON goes to the output directory below, which is not committed
  and so is absent from a fresh checkout. Run the probe to produce it.
- An engine whose binary is not on the host running the probe still starts: the engine
  reports the missing binary when a turn is taken, not when it is started.

## Reproduce

```bash
PYTHONPATH=src python3 scripts/harness_availability_probe.py
# one real model turn per engine (keys from the environment only):
RSI_HAVAIL_LIVE=1 PYTHONPATH=src python3 scripts/harness_availability_probe.py
# outputs: docs/HARNESS_AVAILABILITY.md and artifacts/harness-availability/matrix.{json,md}
# RSI_HAVAIL_OUT / RSI_HAVAIL_DOC / RSI_HAVAIL_RUNS_ROOT move each of those.
```
