# Harness availability matrix

- Generated: `2026-09-17T17:46:51Z` (UTC) by `scripts/harness_availability_probe.py`, then
  **corrected by hand on 2026-11-03**. This file is no longer the probe's output: re-running the
  probe overwrites it and reintroduces the false citations described under *Honesty*.
- Registered engines at generation: `stub, dsh, codex, opencode, pi`. The `stub` engine was
  removed on 2026-10-17 and `claude-code` was added after this probe ran. The registry today is
  `claude-code, codex, dsh, opencode, pi` — ask the platform rather than this file:
  `python -m rsiplat.harness_engine` prints every registered engine and what it requires.
- Live model calls: `0` (default 0 = surface/diagnostic only)
- Honesty: the `start` / `run_turn` / `gate inject` columns are this probe's own in-process surface
  check and claim nothing about a real rjob. The `real rjob` column as generated claimed
  `tested_elsewhere` for `codex`, `opencode`, `dsh` and `pi`, each citing an
  `artifacts/real-rjob-harness-smoke-<engine>/` directory. **None of those four directories has
  ever existed in this repository**, so none of those citations could be checked. The column below
  reports instead the evidence that can be: configured runs and example configurations.

| Engine | start | run_turn | gate inject | binary/sdk | exercised | notes |
|--------|-------|----------|-------------|------------|-----------|-------|
| claude-code | not probed | not probed | not probed | `claude` | **yes** — 37 runs, 15 example configs | **Not open source.** `require_open_source` refuses it unless `RSI_ACCEPTED_PROPRIETARY_HARNESSES` names it (comma-separated, exact engine id). Shipped by the separate `docker/agent-runner/Dockerfile.claude-code` variant, not by `:full` |
| codex | yes | yes (ok) | yes | `codex` | **yes** — 46 runs, 8 example configs | needs bwrap+codex from `:full`, NewAPI custom `model_providers`, workspace-write + network access |
| dsh | yes | yes (ok) | yes | `dsh` / `deepseek_harness.sdk` | **yes** — 35 runs, 47 example configs | needs deepseek-harness-sdk on the host interpreter (cp310 online if the vendored wheel is cp312); never `DSH_PROVIDER=openai` — use `deepseek-official` + `DEEPSEEK_*`/`OPENAI_*` |
| opencode | yes | yes (ok) | yes | `opencode`, `opencode-ai` | **no** — 0 runs, 0 example configs | **Adapted but never exercised.** The adapter is registered and passes the surface probe; no run has ever selected it and no example configuration names it. Needs PTY invoke + XDG `opencode.json` (newapi) + `RSI_OPENCODE_MODEL` |
| pi | yes | yes (ok) | yes | `pi` | **no** — 0 runs, 0 example configs | **Adapted but never exercised.** Same as `opencode`. `:full` has `/opt/harness/bin/pi` + libatomic + `@earendil-works`; a host run needs node + a pi-home extract + PTY |
| stub | yes | yes (ok) | yes | `n/a-stub` | removed | engine removed on 2026-10-17; it never drove a real rjob. Use the Host CLI or a real engine |

How *exercised* was counted on 2026-11-03:

- **Runs:** every run configuration under the deployment's run root (`{site:rsi_root}/runs/`),
  read at its `agent.harness` field. Of 121 top-level run directories, 116 carry
  `control/run_config.json` and 2 more carry a top-level `run_config.json`, so 118 run
  configurations were read and every one of them named an engine. The remaining 3 directories
  (an adapter smoke, a namespace probe, and a tree of algorithm-package runs) contain no
  `run_config.json` at any depth and were excluded rather than counted as zero.
- **Example configs:** occurrences of a `"harness": "<id>"` key under `examples/`.
- Neither count is a correctness claim — only that something real selected the engine.

## Failure diagnostics

- The probe writes per-engine errors to `artifacts/harness-availability/matrix.json`
  (plus `matrix.md`) when it runs. That directory is **not** committed, so it is absent in a fresh
  checkout; run the probe to produce it.
- There are no `artifacts/real-rjob-harness-smoke-<engine>/summary.json` files. The real-rjob
  harness smoke is `scripts/e2e-real-rjob-harness-smoke.sh` (and `-gpu1`); it writes wherever it is
  pointed and nothing from it is committed here.

## Reproduce

```bash
# Local / box (no cluster keys):
python scripts/harness_availability_probe.py
# Optional live NewAPI turns (keys from env only):
RSI_HAVAIL_LIVE=1 python scripts/harness_availability_probe.py
```

Note: the probe hard-codes the `tested_elsewhere` annotations and their citations
(`scripts/harness_availability_probe.py`, `_real_rjob_annotations`), and it rewrites this file on
every run. Running it therefore replaces the corrections above with the unverifiable claims.

No real rjob run is evidenced by any artifact committed in this repository, for any engine. See
`docs/CODEX_TURN_END.md` and `scripts/e2e-real-rjob-harness-smoke.sh` (`RSI_HARNESS=...`) for how
such a run is driven.
