# Managed driver deployment lease binding

Common implementation `443e89e4f052bc3567607058e508c1432b2bf8cf` adds a generic
Host-owned driver service registry and request lifecycle guard. It contains no
rjob, model-name, benchmark or vLLM dispatch rule.
Immutable runtime `platform-443e89e-archive1-installed`, wheel SHA256
`82aad8b6941ba78a388896d8d11ae1ad3b1d8464bf63a522bce03780961b25c3`.

Trusted task/deployment setup registers a ready Host-owned Role.DEPLOY lease:

```python
from rsiplat.driver_service import register_driver_service

register_driver_service(host, name="controller-v1", lease_id=model_lease,
                        base_url=selected_endpoint, model=selected_model)
```

Run configuration selects the name alongside the existing bounds plugin:

```json
{
  "driver_transport": {
    "kind": "budgeted_proxy",
    "bounds_plugin": "SELECTED_VERIFIED_PLUGIN",
    "options": {},
    "service_binding": "controller-v1"
  }
}
```

The registered endpoint/model must match the original driver. Research leases,
Agent-owned leases, missing/unready deployments and rebinding the same name
are refused. Task setup must use a new versioned name for a replacement.
Bindings are Host memory, not Agent environment or editable research files.
Resume does not silently reconstruct them; trusted setup must explicitly rebind
an existing valid deployment, or startup refuses.

Startup verifies the bound deployment before bounds-plugin/proxy/worker launch.
Each metered JSON/SSE request captures the exact lease/Compute handle, checks
current local state and backend RUNNING status, then holds the lease lifecycle
lock through admission, dispatch, streaming and settlement/uncertainty retention.
Gateway release waits for that request to drain/account. A missing, stopped or
changed lease, or unavailable backend observation, refuses before token reserve.
An observation failure does not mark the original deployment terminal or restart it.

The scoped HTTP409 driver_service_unavailable envelope passes through the actual
SDK as PI_AI_ERROR, maps to the same typed loop stop and keeps failure explicit.
Legacy configurations without service_binding retain their prior behavior; this
does not silently attest arbitrary external services.

## Evidence

Windows selected checks passed138, including a real loopback proxy's scoped
HTTP409 after release, no token admission, changed handle, research-lease refusal,
duplicate-name refusal, observer failure without lease termination, and a
concurrent release blocked until streaming usage is settled.

Independent Linux installed-contract run
`driver-service-contracts-20261011-939a9b8d8f` passed234 checks. Eight installed
modules were byte-compared to committed LF source before execution; recovery
subprocess fixtures may use identical committed source. Calls/GPU leases were
zero. These tests include backend/bounds fixtures and are not model-service proof.

Public `scripts/probe_managed_driver_stop.py` exercised the registered transport
with actual DSH0.1.5rc1 and a real LocalProcessBackend deployment unit. The unit
was released after proxy startup and before SDK invocation; no model server was
started. Run `managed-driver-stop-46ff42061f` has ok=true/all4 checks true:
typed service stop, no token admission, unchanged budget128, lease RELEASED.
Native checkpoint SHA256
`99f6fe8a7bb1245668ba2f3bdb100b2b237ea48e51c270ac31b0b38fa21f9d86`, minimum_seq16.
The diagnostic proves the refusal path/retention, not served-model ownership,
training, physical isolation or autonomous research. External calls/GPU:zero.

## Remaining full-goal work

Compute-handle binding does not identify a server process restarted inside the
same lease, bind an authentication challenge to that process, or prevent an
external scheduler/operator stop. Deployment plugins still need a verified,
immutable serve launch and process-instance/authentication attestation. Actual
managed local serving with this guard remains to be demonstrated. The separate
vLLM real-inference proof used the prior transport, not this new lease guard.
Remote API enforced bounds, completed-response logical retry identity and
all-role/recursive cumulative budget remain open.

Current five-task Broker selections were re-read: GPQA5 candidates/att-79428967fa,
AIME2/att-f6d1728789, AI4AI3/att-da5eeaa1af. CURRENT_VALIDATION_STATUS now separates
these current artifacts from its historical2026-10-09 section; AI4AI's adapted
matched Formal413 result no longer appears as missing. AAR evaluator582 and
controller1902754 remain live with no final receipt; Gödel request6 is shelved.

The full goal still requires final common-version five-task acceptance, complete
training adaptation scope, LLM/VLM/Agent evaluation-library acceptance, hard
isolation, N-layer RSI with safe replay/reconnect and external-user acceptance.
