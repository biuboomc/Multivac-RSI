# Shared accounting for private execution scopes

Problem: a private evaluator may need its own data, network policy and backend,
but creating another Host currently creates another budget. AI4AI uses this
pattern, so its private train/score receipts escape the root accounting ledger.

Implement an explicit trusted `Host.create(..., accounting_host=root)` option.
Keep workspaces, artifacts, role policy, lease handles and secrets separate.
Share the root Budget object and freeze root authority/ledger identity in the
private scope's control directory. A linked scope never starts another deadline
or token pool. Resume requires the retained accounting binding; do not silently
migrate old independent ledgers or backfill historical usage.

Gateways sharing accounting must also share a resource-admission lock and
aggregate nonterminal GPU/lease occupancy across all members. They must not
share lease lookup tables, so a caller cannot use another scope's private lease.
Each scope retains local role/resource ceilings; root ceilings additionally
apply across scopes. Explicit root configuration must provide sufficient total
resources; scope creation must never expand the root budget.

Wire fresh and retained AI4AI private hosts through this general mechanism.
Historical standalone replay helpers retain independent accounting when no
parent is explicitly supplied. Legacy configured resumes without the binding
must refuse before private allocation.

Verify: shared lease/token settlement and root deadline, cross-scope GPU/lease
ceilings including concurrent requests, private lease invisibility, retained
binding mismatch refusal, cumulative resume without duplicate charges, and
AI4AI fresh binding with offline policy. Contract evidence does not establish
full live GPU-second admission or a successful Formal experiment; these remain
separate acceptance requirements.
