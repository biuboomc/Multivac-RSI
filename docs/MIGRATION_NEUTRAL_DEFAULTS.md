# Migration: neutral Host defaults

This change removes silent Host production defaults that baked in a specific
eval benchmark (stub GPQA) and a specific model/image (MiniCPM / ROLL_0722).
Callers must configure explicitly.

## 1. Eval profile (no stub GPQA Host default)

| Before | After |
|--------|--------|
| `Host.bind_eval_session()` with no args loaded `stub_gpqa_mini.json` | Raises `ValueError` — pass `profile=` (EvalProfile or path) or `broker=` |
| `Host.heval()` with no args loaded the same stub | Raises `ValueError` — pass `profile=` |
| `default_profile_path()` / `DEFAULT_PROFILE_REL` | Still available as **fixture helpers** (`fixture_profile_path`); not Host defaults |

Tests and smokes that need the stub must pass it explicitly::

```python
from rsiplat.eval_contract import fixture_profile_path, load_eval_profile
host.bind_eval_session(load_eval_profile(fixture_profile_path()))
# or: host.heval(fixture_profile_path())
```

`eval_profiles/stub_gpqa_mini.json` and `stub_multi_control.json` remain in-tree
as fixtures/examples only.

## 2. Deploy model source + image (no MiniCPM / ROLL weld)

| Before | After |
|--------|--------|
| `DEFAULT_BASE_MODEL_SOURCE` = MiniCPM path under shared storage | `None`; use `source=` or env `RSI_BASE_MODEL_SOURCE` |
| `DEFAULT_DEPLOY_IMAGE` = ROLL_0722 registry tag | `None`; use `image=` or env `RSI_DEPLOY_IMAGE` |
| `Host.copy_base_model_into(gen)` without source | Raises `ValueError` |
| `Host.request_deploy(gen)` without image | Raises `ValueError` |

Example (smokes may still document MiniCPM / ROLL as **script EXAMPLE**
constants — not platform defaults)::

```bash
export RSI_BASE_MODEL_SOURCE=/path/to/weights
export RSI_DEPLOY_IMAGE=registry.example/org/image:tag
python -m rsiplat.self_boot --run-dir /tmp/run \
  --model-source "$RSI_BASE_MODEL_SOURCE" --image "$RSI_DEPLOY_IMAGE"
```

Helpers: `rsiplat.serve.resolve_base_model_source`, `resolve_deploy_image`.
Neither has a default; site values belong in the run config or environment.

## 3. Product iteration = free exploration (not KeepGoal / own_loop)

Product default matches AI4AI/RSIBench-Data **free exploration**:

| Layer | Role |
|-------|------|
| **Outer shell (fixed)** | Budget / lease / policy gate; HEVAL stays Host-hidden formal eval |
| **Inner (agent)** | Free exploration inside a harness session (``.rsi/`` + ``harness/<id>/``) |
| **Host** | Does **not** stage InnerLoop turns as the product path |

Skills that matter: ``rsiplat-compute`` (lease/connect), ``rsiplat-eval``
(submit-attempt / last-result), optional ``rsiplat-observe`` /
``rsiplat-iterate``. Gate + lease + eval are the surface — not Host-written
next prompts.

### Deprecated / non-product (do not teach as main path)

| Piece | Status |
|-------|--------|
| ``KeepGoalImprover`` | Code may remain; docstring marks **deprecated / non-product** |
| ``python -m rsiplat.runner.main --own-loop`` | Flag retained; help marks **deprecated / non-product** |
| ``TemplatePlanImprover`` | Moved to ``rsiplat.runner.legacy_improve``; **not** exported from ``rsiplat.runner`` ``__all__`` |
| Host ``InnerLoop`` + ``KernelCycleImprover`` | Transitional / tests / recursive wrap — not product default |
| ``RSI_AGENT_OWNED_LOOP`` | Legacy Host InnerLoop wiring only; unset still KeepGoal for that scaffolding |
| ``agent_owned=False`` / ``RSI_AGENT_OWNED_LOOP=0`` | **No longer** auto-wires ``TemplatePlanImprover`` (Host-written next prompt). Pass ``improver=TemplatePlanImprover()`` explicitly for legacy tests |

No Codex-specific nudge is introduced.

## 4. Opening brief (hard step on harness start)

Product harness start **must** inject an opening brief as the first user
message. Seeding ``.rsi/inventory.json`` alone is not enough.

| Piece | Behavior |
|-------|----------|
| ``build_opening_brief`` / ``write_opening_brief`` | Build/write ``.rsi/opening_brief.md`` (AI4AI/RSIBench-style: *Start by reading…* and **names** ``.rsi/inventory.json`` + skills paths) |
| ``prepare_turn_prompt`` | Prepend brief once per workspace session (marker ``.rsi/opening_brief.injected``) |
| ``HarnessExecutor.run_turn`` | First turn user content includes the brief |
| ``python -m rsiplat.runner.main`` | After ``start``, injects brief before the first ``run_turn`` |
| ``WorkplaceInitializer`` | Still seeds inventory/skills/checks; also writes ``opening_brief.md`` |

Evidence: stub ``HarnessTurnResult.messages[0]`` (role=user) contains the brief
and the literal ``.rsi/inventory.json``.


## 5. Task configuration package (P0)

Prefer an explicit package directory over ad-hoc Host kwargs:

```python
from rsiplat.task_package import load_task_package
from rsiplat.eval_broker import EvalBroker

pkg = load_task_package("examples/task_packages/demo_control")
broker = EvalBroker.open_from_package(
    pkg, workroot=workspace, run_dir=run_dir / "heval"
)
```

Manifest must list `task_spec`, `eval_profiles`, `score_backend` **name**,
and optionally `opening_brief`, `target_scope`, `monitor_rules`.
Missing eval profile / backend name raises — never falls back to stub GPQA.

See field table in `docs/HEVAL_ISOLATION.md` (agent-visible vs Host-only).
KeepGoal / own_loop / TemplatePlan remain non-product (see §3).
