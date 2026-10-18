# Harness availability matrix

- Generated: `2026-09-17T17:46:51Z` (UTC)
- Registered engines at generation: `stub, dsh, codex, opencode, pi` (the `stub` engine was removed on 2026-10-17; current engines: `dsh, codex, opencode, pi`)
- Live model calls: `0` (default 0 = surface/diagnostic only)
- Honesty: real_rjob=untested means NOT claimed available. tested_elsewhere points at real-rjob harness smoke artifacts (codex/opencode/dsh/pi), not this probe.

| Engine | start | run_turn | gate inject | binary/sdk | real rjob | blocker / notes |
|--------|-------|----------|-------------|------------|-----------|-----------------|
| stub | yes | yes (ok) | yes | `n/a-stub` | n/a | stub does not drive real rjob; use Host CLI or non-stub harness |
| dsh | yes | yes (ok) | yes | `deepseek_harness.sdk` | tested_elsewhere | see artifacts/real-rjob-harness-smoke-dsh/; needs deepseek-harness-sdk on host py (cp310 online if vendor is cp312); NEV |
| codex | yes | yes (ok) | yes | `/home/box/.local/bin/codex` | tested_elsewhere | see artifacts/real-rjob-harness-smoke-codex-turnend/ (+ gpu1-turnend); needs bwrap+codex from :full, NewAPI, workspace-w |
| opencode | yes | yes (ok) | yes | `/home/box/.local/bin/opencode` | tested_elsewhere | see artifacts/real-rjob-harness-smoke-opencode/; needs PTY invoke + XDG opencode.json (newapi) + RSI_OPENCODE_MODEL; ext |
| pi | yes | yes (ok) | yes | `:full /opt/harness/bin/pi` (host probe may show missing) | tested_elsewhere | see artifacts/real-rjob-harness-smoke-pi/; :full has /opt/harness/bin/pi + libatomic + @earendil-works; host needs node+ |

## Failure diagnostics

- Per-engine errors: `artifacts/harness-availability/matrix.json`
- Real-rjob: each `artifacts/real-rjob-harness-smoke-<engine>/summary.json`

## Reproduce

```bash
# Local / box (no cluster keys):
python scripts/harness_availability_probe.py
# Optional live NewAPI turns (keys from env only):
RSI_HAVAIL_LIVE=1 python scripts/harness_availability_probe.py
```

Real rjob evidenced for **codex, opencode, dsh, pi** (gpu=0 harness path): `artifacts/real-rjob-harness-smoke-{codex-turnend,opencode,dsh,pi}/` (+ codex gpu1-turnend). See also `docs/CODEX_TURN_END.md` / `scripts/e2e-real-rjob-harness-smoke.sh` with `RSI_HARNESS=...`.
