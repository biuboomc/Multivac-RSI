# Private execution scopes with root accounting

Trusted plugins may call `Host.create(task, backend, private_run_dir,
accounting_host=root)`. This creates an execution scope with independent role
policy, workspace, artifacts, secrets, backend and lease lookup table, while
using the root Budget object and persistent accounting ledger. The Host option
is not an Agent tool and does not grant access to private scopes.

The root configuration is the aggregate allowance. Linked scopes never add
GPU seconds, tokens, lease counts or a fresh deadline. Their TaskSpec role and
per-lease/local concurrency ceilings still apply; aggregate BudgetSpec fields
are declarations, not another spendable pool. Separate child spending quotas
are not implemented by this option. Task plugins must size their replay plans
inside the explicitly configured root allowance, including the persistent local
Driver. AI4AI's `replay_budget` continues to describe the fixed replay resource
plan; its configured run now pays actual receipts from the root allowance.
No automatic increase of the root budget occurs.

Shared gateways use the same admission lock and additionally enforce root
concurrent GPU, concurrent lease and pending lease-count ceilings. Private lease
identifiers are not resolvable through the main gateway. Child close drains that
scope; root close drains all registered child Hosts and its own leases. A closed
Host cannot acquire a new accounting scope. Scope binding adds a typed Monitor
event with the private authority digest, not private paths or evaluation data.

`control/execution_accounting.json` retains root authority, root ledger, root
budget and origin timestamp. Resume requires exactly the same root identity and
the existing binding. It cannot detach into an independent budget. Old configured
AI4AI episodes without the binding must refuse this resume path; their historical
ledgers are not rewritten or reset. Standalone replay scripts that omit the
option keep their historical independent accounting behavior.

This mechanism provides cumulative settlement and shared resource admission
within one trusted controller. It does not implement a distributed accounting
service, child quotas, or reservation of future GPU seconds for every live lease.
Those require additional capabilities and live validation. Contract checks alone
do not prove a completed private Formal evaluation or recursive RSI experiment.

Lease image defaults are also Host configuration: `extra.lease_images` maps
roles to images, and existing `extra.train_image` remains compatible. Omitting
CLI `--image` does not substitute the Agent's image or ambient TRAIN variables.
Explicit overrides remain subject to the same configured policy and pin checks.
