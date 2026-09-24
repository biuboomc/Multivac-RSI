# RSIBench-Data GPQA Diamond — task package

Real RSIBench-Data **gpqa_diamond** configuration package (not `demo_control` toy).

> **Package-1 closure boundary (important):** `scripts/smoke_rsibench_gpqa_diamond_full.py`,
> the `artifacts/rsibench-gpqa-diamond-full-agent/` pathway,
> `scripts/smoke_rsibench_gpqa_diamond_improve_loop.py`, and tip `bf4756e`
> are **pathway evidence / NOT package-1 closing evidence**. They exercise agent
> answer/projection paths; they do not close the checkpoint-training target.
>
> **真正关单定义：** 合成 train → Tinker 训练官方
> `Qwen/Qwen3.5-35B-A3B-Base` → 得到 **Tinker 训后 checkpoint** → 用
> E2B/Harbor 测该 checkpoint 的对象分数。关单对象是 checkpoint 前后分，不是
> 主 agent 刷 GPQA answers。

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

## Subset smoke vs full-profile pathway

| Scope | Split / profile | n | Script / artifacts |
|---|---|---|---|
| **Subset smoke** (primary profile) | `smoke_subset` = `gpqa_001` + `gpqa_004` (`eval/profile.json`) | 2 | `scripts/smoke_rsibench_gpqa_diamond_package.py` → `artifacts/rsibench-gpqa-diamond-package-smoke*` |
| **Full-profile pathway** (2nd profile; **NOT package-1 closing**) | `seed23_random_100` (`eval/profile_seed23_random_100.json`) | ≈100 | `scripts/smoke_rsibench_gpqa_diamond_full.py` / `artifacts/rsibench-gpqa-diamond-full-agent/` |

**Do not** treat subset smoke or the full-agent/improve-loop pathway as package-1 closure. They are only pathway checks; package-1 closure is the post-training checkpoint evaluation defined above.

Full Harbor dataset path (Host):

`/workspace/RSIBench-Data/benchmarks/gpqa_diamond/datasets/seed23_random_100`

Env: `RSIBENCH_DATA` (default `/workspace/RSIBench-Data`).

Primary profile stays **subset_smoke** (product default unchanged). The pathway script selects the second package profile by `rsibench.scope=full_seed23_random_100` (same `load_task_package` path); this remains **NOT package-1 closing**.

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

## Full-profile pathway (`seed23_random_100`) — NOT package-1 closing

```bash
RSIBENCH_DATA=/workspace/RSIBench-Data \
  PYTHONPATH=src .venv/bin/python scripts/smoke_rsibench_gpqa_diamond_full.py \
  --harness codex --out artifacts/rsibench-gpqa-diamond-full-seed23
# Host path only:
RSIBENCH_DATA=/workspace/RSIBench-Data \
  PYTHONPATH=src .venv/bin/python scripts/smoke_rsibench_gpqa_diamond_full.py \
  --harness none --out artifacts/rsibench-gpqa-diamond-full-seed23
```

These commands validate the **configuration-package pathway** (`load_task_package` → ScoreBackend / EvalBroker on the full profile). They are not package-1 closure. Do not treat Host-only scripts that bypass the package (`batch_gpqa_heval_host.py` alone) as a pass.
