# Codex Turn Finalization × NewAPI/Gemini Model-Turn 400

## Symptom (GPU=1 Smoke Test)

- `Unified Gate` (`Agent Gate`): `lease.request → wait → connect → release` succeeded; `summary.ok=true`
- Codex CLI exited non-zero: `exec_status=error`, with `stderr` containing  
  `Requests ending with a model turn are not supported` (upstream HTTP 400)
- `cycle.ok=false` (tracking `exec`), decoupled from lease lifecycle success

## Root Cause

1. Step-by-step CLI smoke context grew large (`GPU=1` probe + multi-step tool outputs; observed ~109k tokens).
2. Codex (≥0.145) defaults to **`remote_compaction_v2=true`**; even after completing the task, it can send one more Responses API request to compact the conversation.
3. When NewAPI translates that compaction request into Gemini `contents`, the message history ends with a **model turn** → Gemini returns HTTP 400.
4. This is not a lease/release failure; it is an incompatibility between **Codex turn-end remote compaction and Gemini**.

References: CLIProxyAPI#5358 and crewAI#6984 report the same `"ending with a model turn"` rejection.

## Fix (Platform Side)

`CodexHarness` (`src/multivac_rsi/runner/engines.py`):

1. **Prevention**: Write `[features] remote_compaction_v2 = false` and `model_auto_compact_token_limit = 100000000` into `config.toml` for NewAPI runs, and also pass `--disable remote_compaction_v2` and `-c model_auto_compact_token_limit=100000000` on `argv`.
2. **Honest degradation**: If this specific 400 error still occurs *after* the turn output already contains **both `DONE` and lease-release evidence** → record `status=ok` + `meta.codex_turn_end_residual=model_turn_400_after_done` (documenting the residual condition in the `error` field).  
   **If `DONE` evidence is absent, keep `status=error`** (never mask an incomplete turn as a success).
3. Prompt / `AGENTS.md`: Explicitly instruct the agent to emit `DONE` as its final message after releasing the lease and make no further tool calls.

## Decoupling from Lease Success

| Signal | Meaning |
|------|------|
| `summary.ok` | Evaluates only gate audit trail + credible `last_connect` + probe (`HOSTNAME`/`NO_GPFS`[`/GPU`]) |
| `exec_status` | Turn status from Codex CLI exit or honest residual degradation |
| `codex_turn_end_residual` | Smoke-test evidence field; non-null indicates a model-turn finalization residual was observed |

**Never** mark an incomplete Codex turn as `ok` solely because `lease.release` succeeded.

## Regression Commands

```bash
# Mac -> control-host (zero mounts, project_gpu, ROLL_0722, destroy after test)
RSI_SMOKE_GPU=0 bash scripts/e2e-real-rjob-harness-smoke.sh artifacts/real-rjob-harness-smoke-codex-turnend
# Or with GPU=1:
bash scripts/e2e-real-rjob-harness-smoke-gpu1.sh artifacts/real-rjob-harness-smoke-gpu1-turnend
```

Expected behavior: `exec_status=ok` cleanly; if the residual path still triggers, the summary must carry `codex_turn_end_residual`, while `summary.ok` continues to track only the probe and gate audit.

## Verified Regression (2026-09-18 CST)

| Run | Artifact | ok | exec_status | residual | lease |
|-----|----------|----|-------------|----------|-------|
| gpu=0 | `artifacts/real-rjob-harness-smoke-codex-turnend/` | true | **ok** | null | lease-b2c4c4383913 |
| gpu=1 | `artifacts/real-rjob-harness-smoke-gpu1-turnend/` | true | **ok** | null | lease-344ba4b790f7 |

Pre-fix gpu=1 (`artifacts/real-rjob-harness-smoke-gpu1/`): ok=true but exec_status=error + model-turn 400.
