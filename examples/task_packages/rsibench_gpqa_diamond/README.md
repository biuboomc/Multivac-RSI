# RSIBench-Data GPQA Diamond — task package

Real RSIBench-Data **gpqa_diamond** configuration package (not `demo_control` toy).

Load:

```bash
PYTHONPATH=src .venv/bin/python -c "from rsiplat.task_package import load_task_package; \
p=load_task_package('examples/task_packages/rsibench_gpqa_diamond'); \
print(p.agent.to_dict()['package_id'], p.host.score_backend_name)"
```

## ScoreBackend

- **Name**: `rsibench_gpqa_heval`
- **Class**: `rsiplat.score_backends.rsibench_gpqa_heval.RsibenchGpqaHevalBackend`
- **Registration**: `rsiplat.eval_backends._ensure_builtin_plugins` → `register_score_backend_object("rsibench_gpqa_heval", …)`
- **Path**: `HevalService.run_observe` (Host) + optional path-adapted Harbor `tests/test.sh`
- **Forbidden as closing evidence**: `harbor_scores.json` fixture strings (`HarborFixtureBackend`)

Gold stays Host-only (profile items / Harbor `solve.sh`+`test.sh`). Agent projections must pass `assert_no_host_leak`.

## Subset smoke vs full closing

| Scope | Split | n | This knife |
|---|---|---|---|
| **Subset smoke** (shipped profile) | `smoke_subset` = `gpqa_001` + `gpqa_004` | ≤5 (here 2) | **Yes** — package load + HEVAL/Harbor score path |
| **Full closing** | `seed23_random_100` | ≈100 | **No** — run separately; do **not** treat subset as full-benchmark evidence |

Full Harbor dataset path (Host):

`/workspace/RSIBench-Data/benchmarks/gpqa_diamond/datasets/seed23_random_100`

Env: `RSIBENCH_DATA` (default `/workspace/RSIBench-Data`).

## Smoke

```bash
RSIBENCH_DATA=/workspace/RSIBench-Data \
  PYTHONPATH=src .venv/bin/python scripts/smoke_rsibench_gpqa_diamond_package.py \
  --out artifacts/rsibench-gpqa-diamond-package-smoke
# optional non-stub harness (codex preferred when env allows):
RSI_HARNESS=codex RSIBENCH_DATA=/workspace/RSIBench-Data \
  PYTHONPATH=src .venv/bin/python scripts/smoke_rsibench_gpqa_diamond_package.py \
  --harness codex --out artifacts/rsibench-gpqa-diamond-package-smoke
```

Acceptance must go through **configuration package** (`load_task_package` → `EvalBroker.open_from_package` / ScoreBackend). Do not treat Host-only scripts that bypass the package as a pass.
