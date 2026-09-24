# RSIBench-Data GPQA Diamond — task package

Real RSIBench-Data **gpqa_diamond** configuration package (not `demo_control` toy).

Load:

```bash
PYTHONPATH=src .venv/bin/python -c "from rsiplat.task_package import load_task_package; \
p=load_task_package('examples/task_packages/rsibench_gpqa_diamond'); \
print(p.agent.to_dict()['package_id'], p.host.score_backend_name, \
      [(len(ep.items), (ep.raw or {}).get('rsibench',{}).get('scope')) for ep in p.host.eval_profiles])"
```

## ScoreBackend

- **Name**: `rsibench_gpqa_heval`
- **Class**: `rsiplat.score_backends.rsibench_gpqa_heval.RsibenchGpqaHevalBackend`
- **Registration**: `rsiplat.eval_backends._ensure_builtin_plugins` → `register_score_backend_object("rsibench_gpqa_heval", …)`
- **Path**: `HevalService.run_observe` (Host) + optional path-adapted Harbor `tests/test.sh`
- **Forbidden as closing evidence**: `harbor_scores.json` fixture strings (`HarborFixtureBackend`)

Gold stays Host-only (profile items / Harbor `solve.sh`+`test.sh`). Agent projections must pass `assert_no_host_leak`.

## Subset smoke vs full closing

| Scope | Split / profile | n | Script / artifacts |
|---|---|---|---|
| **Subset smoke** (primary profile) | `smoke_subset` = `gpqa_001` + `gpqa_004` (`eval/profile.json`) | 2 | `scripts/smoke_rsibench_gpqa_diamond_package.py` → `artifacts/rsibench-gpqa-diamond-package-smoke*` |
| **Full closing** (2nd profile) | `seed23_random_100` (`eval/profile_seed23_random_100.json`) | ≈100 | `scripts/smoke_rsibench_gpqa_diamond_full.py` → `artifacts/rsibench-gpqa-diamond-full-seed23/` |

**Do not** treat subset smoke as full-benchmark evidence. Tips that close the full knife must point at the full script + `seed23_random_100` actual_n≈100.

Full Harbor dataset path (Host):

`/workspace/RSIBench-Data/benchmarks/gpqa_diamond/datasets/seed23_random_100`

Env: `RSIBENCH_DATA` (default `/workspace/RSIBench-Data`).

Primary profile stays **subset_smoke** (product default unchanged). Full closing selects the second package profile by `rsibench.scope=full_seed23_random_100` (same `load_task_package` path).

## Smoke (subset)

```bash
RSIBENCH_DATA=/workspace/RSIBench-Data \
  PYTHONPATH=src .venv/bin/python scripts/smoke_rsibench_gpqa_diamond_package.py \
  --out artifacts/rsibench-gpqa-diamond-package-smoke
# optional non-stub harness:
RSI_HARNESS=codex RSIBENCH_DATA=/workspace/RSIBench-Data \
  PYTHONPATH=src .venv/bin/python scripts/smoke_rsibench_gpqa_diamond_package.py \
  --harness codex --out artifacts/rsibench-gpqa-diamond-package-smoke
```

## Full closing (`seed23_random_100`)

```bash
RSIBENCH_DATA=/workspace/RSIBench-Data \
  PYTHONPATH=src .venv/bin/python scripts/smoke_rsibench_gpqa_diamond_full.py \
  --harness codex --out artifacts/rsibench-gpqa-diamond-full-seed23
# Host path only:
RSIBENCH_DATA=/workspace/RSIBench-Data \
  PYTHONPATH=src .venv/bin/python scripts/smoke_rsibench_gpqa_diamond_full.py \
  --harness none --out artifacts/rsibench-gpqa-diamond-full-seed23
```

Acceptance must go through **configuration package** (`load_task_package` → ScoreBackend / EvalBroker on the full profile). Do not treat Host-only scripts that bypass the package (`batch_gpqa_heval_host.py` alone) as a pass.
