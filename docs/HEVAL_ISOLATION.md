# HEVAL isolation — eval module ⊥ agent main path

## Boundary

```text
┌─────────────────────────────────────────────┐
│ Host / platform                             │
│  rsiplat.heval.HevalService (Requester.HOST)│
│  → eval_contract.EvalSession (gold, traj)   │
│  → Role.HEVAL leases (sealed mounts)        │
└──────────────────┬──────────────────────────┘
                   │ whitelisted projection only
                   ▼
┌─────────────────────────────────────────────┐
│ Agent main path                             │
│  AgentContext / AgentGate / harness loop    │
│  ✗ scorer  ✗ gold  ✗ Role.HEVAL  ✗ heval.*  │
│  ✓ sanitized task view (stems)              │
│  ✓ AGENT_VISIBLE_RESULT_FIELDS              │
└─────────────────────────────────────────────┘
```

`rsiplat.heval` is the sealed outer-loop eval entry. It wraps the local
RSIBench-shaped stub in `rsiplat.eval_contract` and may only be opened or
driven with `Requester.HOST`. Agent tool surface, AgentGate, and harness
main loop must not call the scorer, read official answers/keys, or request
`Role.HEVAL`.

Reuse of existing gates:

* `Role.HEVAL` ∉ `AGENT_REQUESTABLE_ROLES` (lease.py / TaskSpec)
* PolicyGateway rejects AGENT → HEVAL and blocks agent ops on Host HEVAL leases
* AgentGate additionally refuses `role=heval|judge` and any `heval.*` / `eval.score` ops
* `Host.host_compute()` / `Host.heval()` are Host-only (parallel to DEPLOY)

## Agent visibility

**Task description** (`sanitize_task_view` / `HevalService.agent_task_view`):

* Whitelist: `AGENT_VISIBLE_TASK_FIELDS` — profile ids, metric name, description,
  `n_tasks`, aliases, **stems** `{id, question}` only, checker label, boundary note.
* Never: gold `answer`, full item bank with keys, profile `source_path` contents
  that embed answers (stems are copied without answers).

**Observe / submit results** (`project_agent_result` / `agent_result`):

* Whitelist: `AGENT_VISIBLE_RESULT_FIELDS` —
  `attempt_id`, `score`, `aggregate`, `status`, `primary_metric`, `profile_id`,
  `per_item` (scores only), `ok`, `improved`, `n_tasks`, `selected`.
* Never: `gold`, `item_scores`, `trajectory_path`, `result_path`, `selection_path`,
  HEVAL mount / vault paths.

Auditable full trajectories remain under the Host `run_dir` (smoke:
`artifacts/…/_stage/run/attempts/…`).

## How observe is initiated

Only Host/platform:

```python
from rsiplat.heval import HevalService
from rsiplat.compute.lease import Requester

svc = HevalService.open(profile, run_dir, requester=Requester.HOST)
obs = svc.run_observe(attempt_id, answers=...)   # or stub_correct=
sel = svc.final_submit(attempt_id)
agent_facing = svc.agent_result(observe=obs, selection=sel)
```

Or `host.heval()` on a live `Host`. Passing `Requester.AGENT` raises
`HevalAccessDenied`.

## Local stub only

No Tinker / E2B / Harbor / paid keys / new GPU jobs. Profile:
`src/rsiplat/eval_profiles/stub_gpqa_mini.json` (test/fixture only — **not** a `Host.bind_eval_session` / `Host.heval` default; pass an explicit profile).

## Tests / smoke

```bash
pytest -q tests/test_heval_isolation.py tests/test_eval_contract.py
./scripts/e2e-rsibench-eval-contract-smoke.sh
```

Proof points: `test_heval_service_init_rejects_agent_requester`,
`test_heval_run_observe_rejects_agent_override`,
`test_agent_gate_rejects_role_heval`, `test_agent_gate_rejects_heval_ops`,
`test_agent_context_cannot_request_heval_role`.
