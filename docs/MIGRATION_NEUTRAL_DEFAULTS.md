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

Helpers: `rsiplat.serve.resolve_base_model_source`, `resolve_deploy_image`,
plus `EXAMPLE_BASE_MODEL_SOURCE` / `EXAMPLE_DEPLOY_IMAGE` for docs only.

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

No Codex-specific nudge is introduced.
