# Compute: choosing a backend, or writing one

One compute backend is one device. Everything above it -- the gateway, leases,
services, the loop -- does not know whether a lease is a sibling container, a
Slurm job, a Kubernetes pod, a sandbox service or an API call with no container at
all. Registering a backend is one of the platform's only three registrations
([the three kinds](../../../docs/REGISTRATIONS.md)); picking the name of one that
already exists is configuration, not registration.

## Built-in and plugin backends

| Name | What it is | Use it for | What it cannot do |
|---|---|---|---|
| `local` | processes beside the controller | checking a bundle; unit tests | no isolation of any kind; no Host shared mount, so a `configured` task setup refuses to run on it |
| `docker` | sibling containers through the Docker CLI | a first real run on one machine | GPU time is not measured (`usage().gpu_*` stays `None`, honestly) |
| `<cluster-plugin>` | a registered `multivac_rsi.compute_backends` cluster plugin (Slurm, Kubernetes, batch scheduler) | real multi-unit runs | needs cluster scheduler credentials/fields in the site profile |
| `mock-sandbox` | test stand-in | tests | creates nothing real |

Configuration:

```json
{"compute": {"backend": "docker", "options": {"workspace_root": "{run_dir}/workspace"}}}
```

`options` is passed to the backend's factory unchanged, and may use `{run_dir}`,
`{config_dir}` and `{site:NAME}`.

Two facts worth knowing before you pick:

- **`host_mount_path` / `agent_mount_path` are what a `configured` task setup
  needs.** It seeds the Agent's submission workspace in a directory the Host can
  read and the worker can see, and asks the backend for both paths. Only
  `docker` (given `workspace_root`) and cluster backend plugins implement the pair. On `local`
  the run stops with `BackendError: compute backend has no Host shared mount
  capability` -- after every check has passed.
- **`require_offline`.** Evaluation plugins ask for an offline lease so a
  candidate cannot reach the network while it is being scored. The `local`
  backend declares no network isolation, so a run on it must set
  `require_offline: false`. That line is the local backend's, and carrying it to
  a backend that *can* isolate silently gives the isolation away.

## Writing one

Implement the protocol in `src/multivac_rsi/compute/backend.py`. Nine methods and one
declaration:

| Method | Requirement |
|---|---|
| `capabilities()` | only what you enforce. An unmeasured quantity is `None`, never `0` |
| `provision(ResolvedLease)` | return a handle once the scheduler accepts; do not wait for RUNNING. Apply every policy field you declared support for, and add no mount, network or variable of your own |
| `status(h)` | `pending` / `starting` / `running` / `exited` / `gone` / `preempted` |
| `exec(h, argv, env, timeout_s)` | synchronous. A non-zero exit is a normal result; raise `BackendError` only for infrastructure failure |
| `copy_in` / `copy_out` | `copy_out` raises `FileNotFoundError` when the source is missing -- the Agent's mistake, and the lease stays READY |
| `logs(h, since)` | an iterator of log lines |
| `usage(h)` | `None` for anything you do not measure |
| `destroy(h)` | release and return a `DestroyReport` |
| `open_channel(h)` | optional interactive session; credentials stay inside the adapter |

Hard rules, in full in [the adapter contract](../../../docs/ADAPTER_CONTRACT.md):

1. ssh keys, scheduler tokens and registry passwords never leave the adapter --
   not into `MachineEntry`, a gate reply, the Agent's workspace, an artifact or
   git.
2. A declaration you cannot meet causes a **refusal**, never a swap to another
   backend and never a quiet downgrade.
3. Preemption surfaces as `status() == "preempted"`; the gateway then fails the
   lease and does not bill it.
4. `release` is the only verb the core calls. Whether that means stop or delete
   is the adapter's configuration, not the kernel's.
5. Resource ceilings live on `BudgetSpec` and in the role policy, and the
   gateway **rejects** an over-limit request rather than clamping it. The
   effective ask must satisfy the budget, the role and `capabilities()`.

Register it in your own distribution; the platform ships nothing in this group
and needs no change:

```toml
[project.entry-points."multivac_rsi.backends"]
my-cluster = "my_package.compute:backend_factory"
```

```json
{"plugins": {"compute": ["my-cluster"]},
 "compute": {"backend": "my-cluster", "options": {"...": "..."}}}
```

Only the entry points listed in `plugins.compute` are imported. A missing or
ambiguous name fails before import, and a plugin may not take a built-in name.

In-process registration also works, for a test or an embedded host:

```python
from multivac_rsi.compute.backends import register, get_backend
register("my-backend", MyBackend)
backend = get_backend("my-backend", **kwargs)
```

## Proving it

```bash
PYTHONPATH=src python3 -m pytest tests/conformance/test_backend_conformance.py
```

Add your backend to that file's `BACKENDS` (or parametrise the same tests in
your own CI). It covers provision → status → exec → copy round-trip → destroy.
A backend declaring `tracked_executions` or `retained_resources` must also pass
the matching conformance tests in the same directory.

Then one smoke by hand: one CPU lease, an `echo`, a file copied back, release.
Do it against a mock or `local` first, then against the real thing.

## Other kinds of device

A compute backend is for things that execute commands and move files. Anything
else goes through its own adapter kind, registered in `multivac_rsi.adapters` under
the name `kind/name`:

| The thing | Adapter | Methods |
|---|---|---|
| a simulator, browser, robot, instrument | `environment/<name>` | `reset`, `observe`, `act`, `snapshot`, `restore`, `close` |
| a system that serves the target model | `serving/<name>` | `deploy`, `health`, `infer`, `handover`, `stop` |
| an evaluation system | `evaluation_backend/<name>` | see [task-and-evaluation.md](task-and-evaluation.md) |
| artifact storage | `artifact/<name>` | `freeze`, `fingerprint`, `store`, `restore` |

`AdapterRegistry.validate(kind, adapter)` checks the methods are all there
before anything uses it. Registration is explicit: a module name appearing in a
task manifest never causes an import.

The Agent never calls a device. It asks the gate (`multivac-rsi lease …`), the request
is checked against permission, budget and capability, and only then does
something execute -- leaving a record in `<run_dir>/compute_device.jsonl`.

More: [deployment guide](../../../docs/DEPLOYMENT_GUIDE.md) §4 and §6,
[SCP-Lab device profile](../../../docs/SCP_LAB_COMPUTE_PROFILE.md),
[direct ssh](../../../docs/DIRECT_SSH.md).
