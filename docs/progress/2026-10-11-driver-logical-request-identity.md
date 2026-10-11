# Configurable logical driver request identity

The durable request ledger already refused redispatch of a reserved/dispatched/
settled identity. The HTTP proxy previously generated a new identity on every
POST, so client retries could become new upstream requests after settlement.

An explicit driver_transport configuration can now require a dedicated HTTP
header and stable caller namespace:

```json
{
  "kind": "budgeted_proxy",
  "bounds_plugin": "YOUR_VERIFIED_BOUND_PLUGIN",
  "request_identity_header": "Idempotency-Key",
  "request_identity_namespace": "root-driver"
}
```

Existing transport options remain supported. Both identity fields are required
together; they do not replace the enforced bound plugin or lifecycle guard.
The Host hashes namespace, endpoint, model, API protocol and client key into a
ledger identity. Ledger binding still validates exact operation/request bytes
and bound. A retry with the same ID cannot dispatch again; conflicting content
is rejected. A different logical ID is a distinct request. Missing, duplicate,
malformed or oversized IDs refuse before admission. Keys are not forwarded to
the provider or written verbatim to the request ledger. Proxy scope authentication
remains independently required.

The namespace must stay stable across the same caller's recovery and differ for
independent callers/layers sharing a budget. Clients must persist an ID before
sending and reuse it only for that logical request. Omitting this configuration
preserves the existing per-POST behavior; no SDK retry guarantee is inferred.
Do not activate the strict mode for an SDK until its header/persistence path is
verified. Refusal is HTTP409 request_already_sent, not response replay. Recovering
completed response contents and avoiding repeated tool side effects still need
their own verified checkpoint/replay protocol.

Generality review: identity belongs to common transport/accounting, with no
provider/model/benchmark dispatch branches. The client header/namespace are
configuration; lifecycle and conservative bounds remain independent plugins.
Identical payloads alone are not used to infer identity because independent
research/model requests may intentionally have identical input.

Windows49 request/stream/transport checks passed, including actual HTTP proxy
retry and proxy restart with one metered sender, conflict rejection, no second
charge and a distinct new request. Upstream SSE in these checks is scripted,
not paid model inference or actual SDK recovery. Linux/common-runtime checks,
actual SDK identity generation/persistence and response replay remain pending.
The full platform/five-task objective remains active.

Installed Linux current runtime438fb17 passed466 common/task checks in
`process-identity-contracts-20261011-f7ce6a2881`, including actual HTTP proxy
retry/restart tests. Imported core modules were byte-compared with committed LF
source. No model API calls or GPU leases were used. Runtime wheel SHA256:
`b318eda8aa412df1f0b836e32e60a59e69a8b9a7b3468475c54cb05b4bc09ea5`.
Code was synchronized to all five task branches. Native SDK header generation,
durable client identity across SDK recovery, completed response replay and
production provider bounds remain open; this configuration was not silently
enabled for existing research runs or used to restart exhausted episodes.
