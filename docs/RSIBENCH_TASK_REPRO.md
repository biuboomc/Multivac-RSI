# RSIBench task-contract reproduction (HEVAL/Host)

Timezone notes use Asia/Shanghai (CST, UTC+8).

## BOUNDARY

**BOUNDARY: Input = RSIBench-Data task entry (stem / gold / Harbor `solve.sh`+`test.sh`); execution + scoring = our platform HEVAL Host boundary (`multivac_rsi.heval`, Host-only). This is task-contract reproduction, NOT upstream Harbor/E2B/Tinker runner reimplementation. Official E2B is NOT required.**

| Layer | What we take / run |
|---|---|
| **Input** | Real RSIBench-Data Harbor task tree, e.g. `benchmarks/gpqa_diamond/datasets/seed23_random_100/gpqa_004` |
| **Contract** | Stem (`instruction.md`), gold letter from `solution/solve.sh` + `tests/test.sh`, `task.toml` metadata |
| **Execution + scoring** | `multivac_rsi.heval.HevalService.open(..., requester=HOST)` → `run_observe` → `final_submit` |
| **Optional check** | Path-adapted local Harbor `tests/test.sh` (Host filesystem; no Docker/E2B) |
| **Out of scope** | `backend.e2b_eval`, Tinker-served terminus-2, paid APIs, fabricating sandbox scores |

## Proven form

`gpqa_004` via HEVAL/Host + local verifier **is** the intended reproduction form. Same path applies to other RSIBench-Data items (e.g. `gpqa_001`).

Evidence kits:

- `artifacts/rsibench-real-gpqa004-heval/`
- `artifacts/rsibench-real-gpqa001-heval/`

Replay scripts:

- `scripts/reproduce_gpqa004_heval_host.sh`
- `scripts/reproduce_gpqa001_heval_host.sh`

## Hard rules

- No fabricated scores
- No E2B / Tinker / paid APIs for this kit
- No GPU needed for letter scoring
- Do not treat missing upstream keys as a failed task-contract repro
