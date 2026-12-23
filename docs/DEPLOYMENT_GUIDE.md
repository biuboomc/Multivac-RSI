# Deployment Guide: Deploying Multivac-RSI in Your Own Environment

This guide is written for an AI agent responsible for deployment (a human operator can follow the exact same steps). The goal is to bring the `Multivac-RSI` platform up from scratch in a private environment: author the site profile, wire up the environment's compute backend and model service, register additional devices where needed, and finally launch and observe a real run. Every step specifies a **completion criterion**; do not proceed to the next step until it is met.
A step-by-step playbook for AI agents (with per-step pass criteria and three executable scripts) lives in [skills/multivac-deploy/SKILL.md](../skills/multivac-deploy/SKILL.md); a task-oriented reference for external users lives in the [User Manual](USER_MANUAL.md). Commands on this page use their installed console-script forms.

## 0. Read These Rules First

Never violate these rules at any point during deployment:

1. **Site values never enter the repository or any checkout.** Storage roots, host addresses, gateways, container registries, and project or billing-group names belong solely in the **once-per-machine** site profile `$XDG_CONFIG_HOME/multivac-rsi/site.json` (defaulting to `~/.config/multivac-rsi/site.json`, alongside the credential files referenced by `credential_files`). Committed run configurations and configuration patches reference them exclusively via `{site:NAME}`. Keeping the profile inside a checkout used to be the default, but checkouts are disposable (new worktrees, `git clean -xdf`, frozen snapshots), which turned one profile into one per checkout that drifted independently; `multivac_rsi.site_profile.find_profiles` still reads legacy `examples/sites/*.json` files in a checkout, but prefers the machine-level profile.
2. **Credentials never enter the repository, command-line arguments, or logs.** Paths to credential files go into `credential_files` in the site profile, and the launcher reads their contents exclusively into the controller process's environment variables. Never `echo` credentials or pass them in a subcommand's `argv`.
3. **Do not write task-specific platform code.** Express new tasks as task packages and run configurations; express new evaluation categories as reusable registered plugins.
4. **Backends must declare capabilities truthfully.** Do not advertise isolation, network modes, or mounts that the backend cannot enforce; the gateway rejects unsupported requests rather than silently degrading them.
5. **Research belongs to the agent.** Deployment code never selects candidates or orchestrates the next iteration on behalf of the research agent.
6. **Check before launching.** Run `--check-only` on every configuration and run conformance tests on every new backend before attaching a real run.
7. **Never delete someone else's data.** For run directories, historical data in storage, or shared resource reclamation, list the commands and hand them to the environment owner to execute.

## 1. Inventory the Environment

Answer the questions below before starting and note where each answer goes. Ask the environment owner for anything you do not know—do not guess.

| Question | Where the answer goes |
|---|---|
| Which machine runs the controller? Can workers connect back to it over TCP, and at what address? | Site `control_host` |
| Which persistent directories hold source snapshots, run directories, and launch records? How much free space remains? | Site `snapshots_root`, `runs_root`, `records_root`, `storage` |
| Which Python interpreter runs the controller? | Site `python` |
| Where does the temporary directory live? (Unix domain socket paths must stay short.) | Site `tmp_root` |
| Where does compute come from: local processes, local Docker, a scheduler (Slurm, K8s, rjob, cloud API), or lab hardware? | Run config `compute.backend` + backend plugin (Section 4) |
| Which container images do workers need? What is the registry address, and does it support digest references? | Site `values`: the full agent-runner reference goes in `agent_runner_image`; task-owned images use `{site:user_images}@sha256:...` |
| Are GPUs available? What models, how many per lease at most, and is exclusive allocation guaranteed? | Backend `capabilities()`; run config `budget` |
| Can workers run completely offline? With loopback only? Do outbound connections require an egress proxy? | Backend `capabilities().network_modes`; site `egress_proxy`, `no_proxy` |
| Where is the agent's model service hosted, and does it speak Chat Completions, Responses, or Anthropic Messages? | Site `values.llm_gateway`; run config `driver` |
| At what paths on the controller machine are credential files stored? | Site `credential_files` |
| How much memory does the controller machine have, and how many controllers can run concurrently? | Pre-launch check (Section 8) |
| Does the controller shell need to source an extra environment script on startup? | Site `controller_profile` |

**Completion criterion**: Every row in the table has either a concrete answer or an explicit "not needed".

## 2. Installation and Local Self-Check

```bash
git clone <repo> && cd <repo>
python -m venv .venv && . .venv/bin/activate
pip install -e .[dev]
PYTHONPATH=src python3 -m multivac_rsi.snapshot_metadata   # Generates src/multivac_rsi.egg-info
python -m pytest
multivac-rsi-run examples/run_configs/library_arc_cpu.json --check
```

**That `snapshot_metadata` line is mandatory.** A freshly cloned working tree does not have `src/multivac_rsi.egg-info` (it is a build artifact listed in `.gitignore`); without it, the platform cannot resolve a single entry point, causing the entire test suite to abort during collection without running a single test (skipping the aborting file yields 107 failures) in a way that looks like broken code. `snapshot_metadata` reads `pyproject.toml` directly without invoking `setuptools`, so `setuptools` 59.6.0 on such a host is not an issue. Avoid two common mistakes:

- Do not run `pip install -e .` to generate it, and never run `pip install .`—a non-editable install copies the source tree into `site-packages`, after which `import multivac_rsi` from any directory hits that stale copy first.
- Do not run `pip wheel --no-deps --no-build-isolation .`: `setuptools` 59.6.0 cannot parse the `[project]` table in `pyproject.toml` and **silently** builds `UNKNOWN-0.0.0` without generating `egg-info`, exiting with status 0. Running `pip wheel` with build isolation does succeed (when an internal package index supplies a newer `setuptools`), but it requires network access, takes several minutes, and leaves a `build/` directory behind—none of which is needed just to generate metadata.

Snapshots executed by the controller also require this metadata; there it is generated automatically at launch time (see [Registrations](REGISTRATIONS.md#distribution-metadata-in-a-snapshot-is-generated-not-committed)), requiring no manual action during deployment.

Do not pass `-q` when running `pytest`: `addopts` in configuration already sets quiet flags such that adding another `-q` turns it into `-qq`, suppressing even the final `N passed in Xs` summary line. See item 3 in [Known Issues](KNOWN_ISSUES.md).

The test suite uses only local doubles and mock backends; it never contacts a cluster or calls a model endpoint. For test safety rules, see [TEST_SAFETY.md](TEST_SAFETY.md).

**Completion criterion**: All tests pass and `--check` reports success.

## 3. Author the Site Profile

```bash
mkdir -p ~/.config/multivac-rsi
cp examples/sites/example.json ~/.config/multivac-rsi/site.json
chmod 600 ~/.config/multivac-rsi/site.json
```

Maintain a single profile per machine outside all checkouts; `examples/sites/*.json` (other than the template) remains git-ignored and readable for backward compatibility, but that was the pre-migration location—do not create new files there. Populate the profile using your answers from Section 1:

| Field | Required | Description |
|---|---|---|
| `schema_version` | Yes | Fixed at `multivac_rsi.site.v1`; unknown fields are rejected |
| `control_host` | Yes | Address workers use to connect back to the `Unified Gate` (`Agent Gate`) and Driver proxy; replaces `REPLACE_WITH_CONTROL_HOST` |
| `snapshots_root` / `runs_root` / `records_root` | Yes | Directories for read-only source snapshots, run directories, and launch records |
| `python` / `tmp_root` | Yes | Controller Python interpreter; controller temporary directory |
| `credential_files` | As needed | `{ENV_VAR_NAME: file_path}`, e.g., `RSI_DRIVER_KEY`; loaded only into the controller process environment |
| `controller_profile` | As needed | Shell environment file sourced before starting the controller |
| `no_proxy` | As needed | Addresses for which the controller bypasses HTTP proxies (model gateway, worker subnets) |
| `egress_proxy` | As needed | `http(s)://host:port` used when a config patch permits worker outbound network access |
| `operator_ssh` | Recommended | How your own SSH client reaches the control host (SSH alias or `user@host`); used in console tunnel instructions (leave placeholder if unused) |
| `web_public_base` | Optional | Explicit `http(s)` URL when running behind an existing reverse proxy: use a template with `{port}` for port-routing proxies, or a fixed URL for path-mapped proxies (such as an nginx `location`). Defaults to standard SSH port forwarding without reading platform auth scripts or probing proxies |
| `storage` | Recommended | `{"min_free_bytes", "warn_free_bytes"}`: rejects launches and research submissions below the minimum, and emits warnings below the warning threshold |
| `values` | As needed | Values substituted for `{site:NAME}` in configs; keys must be `lower_snake_case` and values must be non-empty strings |
| `rjob_*` | `rjob` only | Billing group, image, SSH gateway, and related settings required only when using the `rjob` backend |

The example configurations currently reference these `values` keys: `agent_runner_image` (the **complete** digest-pinned reference for agent-runner, and the only site value name recognized directly by the platform), `rsi_root` (storage root directory), `llm_gateway` (model gateway base URL), `registry`, `user_images`, `project_images` (container registry prefixes), `brainbox_project`, `gpu_base` (GPU base image used when resolving framework images and running adapter smoke tests), `cpu_namespace` and `cpu_charged_group` (namespace and billing group for the shared CPU pool), `gpu_pool_charged_group` (billing group for the evaluation GPU pool), and `pypi_index_url` / `pypi_extra_index_urls` / `pypi_trusted_hosts` (package indexes used when assembling framework images at runtime to resolve "latest"; the two plural names are **space-separated single strings**, because `values` accepts only strings and space separation matches how `pip` command lines consume them). Whenever a new configuration introduces a new site value, add the key simultaneously to your local site profile and (with a dummy value) to `example.json`; `tests/test_site_values_stay_local.py` verifies that the two stay in sync.

**All additive site settings belong in `values`—do not add top-level fields.** The operational cost of the two approaches differs by an order of magnitude:

* `values` is an open mapping: keys do not need to be registered in code and are looked up only when a configuration references `{site:NAME}`, so new entries can be added at any time. It is **not unvalidated**, however—`load_site` requires every key to be `lower_snake_case`, **every value to be a non-empty string**, and no key to collide with a top-level profile field name. Consequently, **there is no such thing as an "empty value"**: if a deployment has no extra package index, omit that key rather than setting it to `""` (which causes the entire profile to be rejected). Tracked configuration fragments therefore reference only mandatory keys, leaving optional ones for deployments that need them.
* Top-level fields go into the `SITE_FIELDS` allowlist where they can be type-checked and marked required—at the cost of a flag day.

Removing a top-level field is likewise a flag day in reverse: a top-level key no longer recognized by code will cause **the entire shared profile** to be rejected if left behind. Moving a setting from the top level into `values` therefore requires deleting the old top-level key in the exact same step.

Why it is a flag day: every running job executes against **the exact code snapshot from when it launched** (a `git archive HEAD` snapshot mounted on `PYTHONPATH`, not the mutable virtualenv), whereas the machine's site profile is a single shared file. Adding a new top-level field to the shared profile causes `load_site` in every already-running job whose snapshot predates that field to reject **the entire profile** over an "unknown field"—it does not ignore unrecognized keys. Reserve top-level fields strictly for settings that **must be structurally validated or required**, and add them only during maintenance windows with zero active runs; put every other addition into `values`, allowing code changes in a checkout and value additions in the shared profile to proceed independently with no rejection window in between. When `load_site` rejects an unknown field, its error message points directly to this rule.

**Completion criterion**:

```bash
python -c "from multivac_rsi.site_profile import load_site, machine_profile; load_site(machine_profile())"
python -c "from multivac_rsi.site_profile import find_profiles; print(find_profiles('.')[1])"  # found
git status --short examples/sites/   # Should produce no output
python3 scripts/site_leak_check.py   # Must report a verdict, not claim no profile was found
```

Machines without site values (for example, an external developer who just cloned the repository to run tests) need no setup: the absence of `~/.config/multivac-rsi` indicates that the machine is not a deployment host, and the check passes. If a machine *is* a deployment host (`~/.config/multivac-rsi` exists) yet no profile can be found, the check **fails closed** rather than passing—the presence of that directory outside the checkout distinguishes the two cases regardless of what happens inside any checkout. On a machine that genuinely has no site values yet has that directory, declare that explicitly with `touch ~/.config/multivac-rsi/no-site-profile`.

### 3.1 Install Pre-Push Leak Protection

Once site values are pushed to a remote even once, they are no longer a purely local matter. Install the repository's bundled git hook so pushes containing site values are blocked automatically:

```bash
scripts/install_git_hooks.sh
```

This sets only `core.hooksPath` and can be undone with `git config --unset core.hooksPath`. The hook invokes `scripts/site_leak_check.py`, which can also be run standalone against any checkout:

```bash
python3 scripts/site_leak_check.py /path/to/checkout
```

It reads the (git-ignored) site profile associated with that checkout and scans git-tracked files for the profile's own literal values, so the script itself never hardcodes any site-specific values. When an override is genuinely needed, `git push --no-verify` remains standard git's escape hatch.

**The checker has two halves that ask two distinct questions.** The first half matches **by value** and can catch only strings that appear verbatim in the site profile; two classes of leaks are structurally invisible to it, and both have occurred in practice:

* A deployment address that is not itself a profile field value—for example, when the profile stores the proxy address but not the internal subnets bypassed via `no_proxy`, causing an evidence file recording `no_proxy` to pass as clean;
* An organization's internal hostname written in prose or example commands without ever appearing in the site profile.

The second half therefore scans **by shape**: does a line contain something shaped like an IPv4 address, CIDR block, or hostname that does *not* belong to the reserved documentation ranges? Because shape scanning requires no site profile, it runs identically on machines without site values and across every branch—covering what value matching cannot. The permitted documentation forms are: RFC 5737 (`192.0.2.x`, `198.51.100.x`, `203.0.113.x`), the first `/24` of each RFC 1918 block (`10.0.0.x`, `172.16.0.x`, `192.168.0.x`, used by convention for examples in this repository), `127.x`, `0.0.0.0`, full RFC blocks written with canonical prefix lengths (such as `10.0.0.0/8`, denoting the address range itself rather than a specific host), and reserved domains (`example.com`, `.test`, `.invalid`, `.local`). Everything else is flagged.

Its output prints only the **shape category** (`ipv4` / `ipv4-cidr` / `hostname`), `file:line`, and match counts—never the matched text itself, because the checker's output is routinely pasted into logs and reports.

Strings that legitimately belong in the tree must be listed in `ALLOWED_ADDRESSES`, `ALLOWED_HOSTS`, or `KNOWN_UNRESOLVED` inside the script **with an inline rationale**. `KNOWN_UNRESOLVED` is technical debt, not policy: every entry represents an item still present in the tree awaiting a decision, and a unit test requires every listed entry to still exist in the tree so stale entries never silently widen what the scanner ignores.

One known blind spot: shape scanning does not decode `/proc/net`-style little-endian hexadecimal IPv4 words, so those lines in `tests/test_egress_watch.py` are manually maintained within documentation ranges.

For repositories that use git worktrees, install with `--vendor`:

```bash
scripts/install_git_hooks.sh --vendor
```

`core.hooksPath` lives in the git config shared across all worktrees, and relative paths are resolved against each worktree's own root—meaning a worktree checked out on an older branch that predates the hook directory would have no hook at all, precisely where protection is needed most. `--vendor` copies the hook and `site_leak_check.py` into `site-hooks/` under the common git directory (independent of any branch) and points `core.hooksPath` to that absolute path so every worktree runs it regardless of what commit is checked out. Because it is a copy, rerun `scripts/install_git_hooks.sh --vendor` whenever the hook or checker script changes; `<git-common-dir>/site-hooks/SOURCE` records the commit it was vendored from.

Because `git push` publishes commits rather than the working tree, the pre-push hook checks two things: tracked files in the working tree, and the exact commit range about to be published (`--history`, computed from the refs git passes on the hook's stdin minus commits already on the remote). A clean branch tip can still sit on top of an earlier commit carrying leaked values. Moreover, the hook always executes the copy of the checker script **installed alongside the hook** rather than whatever version sits in the checked-out branch: a branch may be older than the hook, and an older checker script unaware of `--history` would misinterpret the flag as a path, scan only the working tree, and report "clean"—letting through the exact history leak it was meant to block. If the hook detects an outdated companion script, it fails closed and instructs you to reinstall.

You can also run the same history scan manually over any revision range:

```bash
python3 scripts/site_leak_check.py /path/to/checkout --history <rev> --not --remotes
```

**Value matching cannot protect a checkout that has no accessible site profile**: with nothing to match against, the value half can only pass and print a notice (while the shape half still runs and still determines the exit status). Point such a checkout at a profile explicitly:

```bash
git config multivac-rsi.siteprofile /path/to/site.json
```

If a checkout is still based on git history from before site values were scrubbed, rebase it onto the cleaned history rather than pushing from it—otherwise every push will reintroduce those historical commits to the remote.

## 4. Connect Compute: Choose a Built-in Backend or Write a New One

### 4.1 Built-in Backends

| Name | Use case | Notes |
|---|---|---|
| `local` | Single-machine development, small CPU tasks | Shares the filesystem with the controller; supports `dev-open` only and **cannot** isolate private evaluation data |
| `docker` | Local Docker | Sibling containers |
| `rjob` | `rjob`/`rlaunch` clusters | Requires `rjob_*` fields in the site profile |
| `mock-rjob` / `mock-sandbox` | Automated testing | Creates no real compute resources |

### 4.2 Writing a New Backend

When deploying on another scheduler or hardware target (Slurm, Kubernetes, cloud provider APIs, custom SSH host pools, lab instruments), implement the `ComputeBackend` protocol (`src/multivac_rsi/compute/backend.py`):

| Method | Requirements |
|---|---|
| `capabilities()` | Declare truthfully: `max_gpu_per_lease`, `gpu_types`, `network_modes`, read-only/read-write mounts, `sessions`, `exclusive`, `measures_gpu_time`, `may_queue`, `may_preempt`, `protected_runtime`, `tracked_executions`, `direct_ssh`, etc. |
| `provision(ResolvedLease)` | Return a handle once the scheduler accepts the request (do not block until `RUNNING`); must apply every declared policy field and never inject extra mounts, network access, or environment variables on its own |
| `status(h)` | Return one of `pending`, `starting`, `running`, `exited`, `gone`, or `preempted` |
| `exec(h, argv, env, timeout_s)` | Execute synchronously; a non-zero exit code is a normal execution result—raise `BackendError` only for infrastructure failures |
| `copy_in` / `copy_out` | Raise `FileNotFoundError` in `copy_out` when the source path is missing (that is an agent error; the lease stays `READY`) |
| `logs(h, since)` | Return an iterator over log lines |
| `usage(h)` | Return `None` (never `0`) for any metric the backend does not actually measure |
| `destroy(h)` | Release resources and return a `DestroyReport` |
| `open_channel(h)` (optional) | Interactive session channel; credentials stay encapsulated inside the adapter |

Hard rules (see [ADAPTER_CONTRACT.md](ADAPTER_CONTRACT.md) for full details):

- SSH private keys, scheduler tokens, and registry passwords stay strictly inside the adapter—never in `MachineEntry`, Gate return payloads, the agent workspace, artifacts, or git.
- When a request asks for an unsupported network mode, mount, or session capability, the gateway rejects it outright and never falls back to another backend.
- Upon preemption, `status()` returns `preempted`, and the gateway transitions the lease to failed without charging the run's budget.

Register the backend in your own distribution package (no changes to the Python package `multivac_rsi` are needed):

```toml
[project.entry-points."multivac_rsi.backends"]
my-cluster = "my_package.compute:backend_factory"
```

Select it explicitly in the run configuration:

```json
{
  "plugins": {"compute": ["my-cluster"]},
  "compute": {"backend": "my-cluster", "options": {"rsi_host_root": "{run_dir}"}}
}
```

Only entry points listed in `plugins.compute` are imported; missing or ambiguous names fail before import, and plugins cannot shadow built-in backend names. `compute.options` is passed verbatim to the factory and supports `{run_dir}`, `{config_dir}`, and `{site:NAME}` placeholders.

### 4.3 Conformance Testing

Add your new backend to `BACKENDS` in `tests/conformance/test_backend_conformance.py` (or reuse the same parameterization in your own CI) to verify `provision -> status -> exec -> copy round-trip -> destroy`. Backends declaring `tracked_executions` or `retained_resources` must also pass the corresponding conformance test modules in the same directory.

### 4.4 Your Backend Is an SCP-Lab Device

The gateway wraps every compute backend as an SCP-Lab device (`ComputeDeviceRuntime`) with device ID `compute:<run_id>`: its actions are `compute.provision`, `compute.exec`, `compute.copy_in`/`compute.copy_out`, `compute.release`, etc.; its device states are `idle`, `busy`, `unavailable`, and `needs_attention`; and every invocation writes an execution record to `<run_dir>/compute_device.jsonl`. You do not need to write extra code for this wrapper, but your exception semantics must be exact: when the outcome of a side-effecting call cannot be confirmed, it is recorded as `unknown` and must not be retried automatically. See [SCP_LAB_COMPUTE_PROFILE.md](SCP_LAB_COMPUTE_PROFILE.md).

**Completion criterion**: Conformance tests pass; a single-lease CPU smoke test (request one CPU lease, run `echo`, copy one file back, release) succeeds first against `local` or a mock double and then against the real backend.

## 5. Connect Models and Agent Harnesses

### 5.1 Driver (Model Serving for the Agent)

| `driver.kind` | Use case |
|---|---|
| `openai_compatible` | Remote or self-hosted model endpoints (vLLM, SGLang, LiteLLM, NewAPI, cloud APIs) |
| `local_serve` | Locally hosted serving process; declared explicitly rather than inferred from the URL |
| Managed driver service (`driver_service`) | Platform deploys the agent's own model inside a lease (used for weight self-iteration). Not coupled to vLLM: `managed-vllm` and `managed-sglang` implement the exact same contract, so switching engines changes only the `plugin` string; see [Managed Driver Services](MANAGED_DRIVER_SERVICES.md) |

- Set `driver.api_protocol` to `chat_completions`, `responses`, or `messages` (Anthropic Messages), with `output_limit_parameter` naming the matching output-token limit field; `driver.api_key_env` specifies only the **environment variable name**, while the secret value comes from `credential_files` in the site profile.
- Use `driver_transport.kind: budgeted_proxy` (recommended): agent model requests route through the controller's metering proxy so token usage counts toward the run budget and per-request output limits declared by `bounds_plugin` (e.g., `declared-api-limits`) are enforced.
- If the controller must bypass an HTTP proxy to reach the model gateway, add the gateway host to `no_proxy` in the site profile.

### 5.2 Harness (Agent Runtime)

| Harness ID | Config patch | Notes |
|---|---|---|
| `dsh` | Default | DeepSeek Harness SDK; set `RSI_DSH_FILE_TOOLS=shell` on kernels with Landlock ABI 1, or `shell_with_read` when image reading is needed |
| `claude-code` | `agent_claude_code` | Bundled in `{site:agent_runner_image}` (included in `:full`), so the patch does not need to pin a second digest; to run inside a **task's own** solver image, build that base through `docker/agent-runner/Dockerfile.claude-code` first. Having the binary installed does not authorize use—`RSI_ACCEPTED_PROPRIETARY_HARNESSES` must still opt in explicitly |
| `codex` | `agent_codex` | Uses the Responses protocol; hosted web search is disabled by default |
| `opencode` / `pi` | — | Open-source harnesses. **Adapted, registered, passing startup probes, and exercised on the primary path since 2026-11-05**, each contributing an accepted run to the four R20 verification runs; see the [Harness Availability Matrix](HARNESS_AVAILABILITY.md) for run and example counts, and item 3 of the [AC001 Release Notes](RELEASE_NOTES.md) for counting methodology |

Switching harnesses or models layers a configuration patch without modifying the task package:

```bash
python scripts/launch_example.py rsibench_aime26_configured my-run \
    --patch agent_codex --check-only
```

### 5.3 Worker Images

**No prebuilt images are published.** Build the worker image yourself, push it to your own registry, and write **your own** full digest-pinned reference into `values.agent_runner_image` in your site profile; run configurations reference `{site:agent_runner_image}`, so none of the committed examples need editing.

All build inputs are public: base images come from Docker Hub, platform wheels are tracked under `docker/agent-runner/wheels/`, and all four open/CLI harness engines plus Claude Code are fetched from public npm or PyPI. For an item-by-item inventory of external availability, exact versions, acquisition steps, and what this repository does not distribute, see [the "External Acquisition Path" section of AGENT_RUNNER_IMAGE.md](AGENT_RUNNER_IMAGE.md#external-acquisition-path-this-repository-publishes-no-images).

What you need to supply: a writable registry reachable by your compute backend, one-time access to public npm/PyPI during image build (required only for `:full`), and your own model API credentials. All container image references must be digest-pinned (floating tags are rejected): use `"image": "{site:agent_runner_image}"` for agent-runner and `"image": "{site:user_images}@sha256:<digest>"` for task-specific images. TCP connections to the `Unified Gate` (`Agent Gate`) do not use TLS, so communication between workers and the controller must run over a trusted network or an encrypted transport provided by the deployment environment.

**Completion criterion**: `--check-only` passes; in a short run, the agent completes at least one model turn and a corresponding metered entry appears in the ledger.

## 6. Register Additional Devices and Interactive Interfaces

First determine what role the device plays in a `Multivac-RSI` run, then pick the matching integration contract:

| What the device is | Integration contract | Registration point |
|---|---|---|
| Machine or cluster that executes commands and transfers files (GPU servers, cloud instances, edge boxes) | `ComputeBackend` (Section 4) | Entry point `multivac_rsi.backends` |
| Stateful environment: simulator, browser, robot, lab instrument | `EnvironmentAdapterBridge`: implement `reset`, `observe`, `act`, `snapshot`, `restore`, `close` | `multivac_rsi.adapters`, named `environment/<name>` |
| System that deploys and serves target models (vLLM, SGLang, managed endpoints, physical inference controllers) | `ModelServingAdapterBridge`: `deploy`, `health`, `infer`, `handover`, `stop` | `multivac_rsi.adapters`, named `serving/<name>` |
| Evaluation system (custom checker, `lm-eval`, Inspect, external grading service) | Evaluation backend (`evaluation_backend/<name>`), or task evaluation plugin with Host context | `multivac_rsi.adapters` or `multivac_rsi.task_evaluations` |
| Legacy agent runtime (exposing only `start`, `stop`, `run_turn`) | `HarnessAdapterBridge` | Internal harness registry (`runner/engines.py`) |
| Artifact store | Artifact adapter: `freeze`, `fingerprint`, `store`, `restore` | `multivac_rsi.adapters`, named `artifact/<name>` |
| Task preparation lifecycle (data staging, evaluator binding) | `TaskSetup`: `prepare_package`, `prepare_agent`, `bind_worker`, `close`, optional `finalize` | `multivac_rsi.task_setups` |
| Deployment lifecycle management for model serving | Driver service | `multivac_rsi.driver_services` |
| Trusted declaration of model request limits | Driver bounds | `multivac_rsi.driver_bounds` |

Entry points under `multivac_rsi.adapters` use `kind/name` keys, for example:

```toml
[project.entry-points."multivac_rsi.adapters"]
"evaluation_backend/my-evaluator" = "my_package.evaluation:backend_factory"
"environment/my-robot" = "my_package.robot:environment_factory"
```

`AdapterRegistry.validate(kind, adapter)` checks that all required methods exist before use, failing immediately if any method is missing. Registration is explicit: mentioning a module name inside a task manifest never causes it to be imported automatically.

### How Devices and Agents Interact

- **Agents never call devices directly.** An agent process can issue requests only through the `Unified Gate` (`Agent Gate`) (`multivac-rsi lease request/wait/exec/put/get/release` and evaluation-related `eval.*` operations); only after passing permission, budget, and capability checks in `PolicyGateway` does a request become an execution on the device, leaving both a device execution record and a Monitor audit trail.
- **Private evaluation devices are open only to the Host.** Agents cannot request leases for evaluation (`HEVAL`/`JUDGE`) roles.
- **Direct SSH requires explicit authorization in the run configuration.** Only on backends declaring `direct_ssh`, and only for roles permitted by the access policy, can an agent run `multivac-rsi ssh <lease>` using its per-lease SSH key. See [DIRECT_SSH.md](DIRECT_SSH.md).
- **Humans and external tools inspect state via Monitor.** Monitor is strictly read-only, binds only to `127.0.0.1`, and is accessed over an SSH tunnel.
- The SCP-Lab device protocol is currently internal to the platform and does **not** yet expose external MCP/HTTP endpoints; if an external system needs to drive a device, extend the device profile design rather than bypassing the gateway to call a backend directly.

**Completion criterion**: The new adapter passes `AdapterRegistry.validate`; during a run, every invocation on the device has a matching record in `compute_device.jsonl` or the Monitor trajectory.

## 7. Configure a Task

Existing tasks can run directly using configurations under `examples/run_configs/`. To add a new task:

1. Create a task package under `examples/task_packages/<task>/`: `task_spec.json` (task definition, roles, feedback granularity, stopping rules), `manifest.json`, `opening_brief.md`, `agent_protocol.md`, evaluation settings, and data-preparation scripts. See [TASK_PACKAGE.md](TASK_PACKAGE.md) for the specification. Images inside a task package specify only image names and digests—never registry hostnames.
2. Create a run configuration `examples/run_configs/<task>_configured.json`: set `task_setup.plugin: "configured"`, choose the evaluation plugin and options, map site-specific images via `overrides.lease_images`, and express every site-dependent setting with `{site:NAME}`.
3. Reuse existing evaluation plugins wherever possible: `solver-checker` for solver tasks, `harbor-weights` or `rsibench-gpqa-weights` for post-trained weights, and the `command` evaluation backend for general command-driven scoring.
4. Data-preparation scripts read and write locally without embedding site paths in the task package; pin generated datasets with `SHA256SUMS` and pin only those digests in the run configuration.

**Completion criterion**: `python -m pytest tests/test_launch_example.py` passes (including `test_committed_examples_carry_no_site_values`, which verifies that committed configurations contain zero site values), and `--check-only` passes.

## 8. Launch, Observe, and Reclaim

Pre-launch checks:

```bash
free -m                     # Multi-layer stacks run one controller per layer; estimate memory by layer count
df -h RUNS_ROOT             # Rejected if below the site storage.min_free_bytes threshold
python -m multivac_rsi.storage status --runs-root RUNS_ROOT --store STORE
```

Launch:

```bash
python scripts/launch_example.py <example> <run_id> --check-only
python scripts/launch_example.py <example> <run_id> [--patch FRAGMENT ...]
# Uses ~/.config/multivac-rsi/site.json on this machine by default; pass --site <path> only to override
```

The launcher archives the committed `HEAD` into a read-only snapshot (uncommitted working-tree edits do not take effect), binds `{site:NAME}` placeholders, runs plugin validation checks, and then starts the controller. Pass `--patch startup_node` to record a startup node from which later runs can fork via `--from-node <run_id>` (see [RUN_NODES.md](RUN_NODES.md)).

Observe:

```bash
multivac-rsi-monitor --config examples/monitor_config.json --runs-root RUNS_ROOT --port 8766
ssh -L 8766:127.0.0.1:8766 CONTROL_HOST
python scripts/attempt_curves.py RUNS_ROOT/<run_id> --csv curve.csv
```

### 8.1 Exposing the Web Console (Three Options, Zero Platform Dependencies)

`python -m multivac_rsi.runs --web` uses only `http.server` from the Python standard library: neither `src/` nor `pyproject.toml` depends on Jupyter, `jupyter-server-proxy`, or any web framework. The three options below therefore govern only **who can reach the page**, without adding dependencies to the platform.

1. **SSH port forwarding (zero extra services)**. `python -m multivac_rsi.runs --web` serves the console under a random secret URL path prefix and prints the exact `LocalForward` line to use. No extra component is involved, and even someone able to reach the local TCP port cannot guess the secret path.
2. **Behind an existing reverse proxy on the host**. Pass `--web-behind-proxy`: the server **binds strictly to `127.0.0.1`** (rejecting non-loopback bind addresses) and **omits the secret path token**—because it delegates access control to the upstream proxy. Configure the proxy `location` to strip the prefix before forwarding (the frontend derives `BASE` from `location.pathname`, so relative asset and API URLs resolve automatically once the prefix is stripped). **This option delegates authentication entirely to the reverse proxy**: if the proxy does not authenticate callers, the console is public.
3. **On-demand launch**. Register the same command with an on-demand process proxy (such as `jupyter-server-proxy`). This avoids maintaining a long-lived background process at the cost of an extra proxy component whose registration is read only at proxy startup.

When using Option 2, supervise the daemon via `systemd --user` rather than an interactive shell: `Restart=always` paired with `loginctl enable-linger` keeps it alive across logouts.

**Read-only by default is intentional.** Without `--web-allow-*` flags, visitors can inspect runs but cannot mutate anything. Enable write capabilities individually, noting that each flag widens what anyone who can reach the console can do to runs: `--web-allow-desk` (respond to external desk steps in the UI), `--web-allow-release` (reclaim storage), and `--web-allow-launch` (start, stop, or rerun jobs). Once `web_public_base` is set in the site profile, the CLI prints clickable console URLs directly (use a `{port}` template for port-routing proxies, or a fixed URL for fixed-path proxies); if unset, it simply notes that the console is served under whatever path the proxy maps to that port.

Reclamation: after runs complete, `python -m multivac_rsi.storage release|gc` prints a dry-run plan by default and executes changes only when `--apply` is passed (see [STORAGE.md](STORAGE.md)). In shared environments, hand the dry-run plan to the environment owner to apply.

**Completion criterion**: The reference evaluation completes, the agent submits at least one evaluation attempt and receives feedback, the trajectory is visible in Monitor, and every lease is released once the run finishes.

## 9. Verification Ladder

Advance step by step in order, preserving evidence (command outputs and run directories) at each rung:

1. Full `pytest` suite passes.
2. `multivac-rsi-run <config> --check`, followed by `--check-plugins`.
3. Conformance tests pass for any new compute backend.
4. Single-lease smoke test: request → exec → copy → release.
5. Short run executing only the reference evaluation.
6. One complete research iteration in the `Unified Loop`: the agent submits an evaluation and reads the resulting feedback.
7. Production run.

## 10. Troubleshooting FAQ

| Symptom | Cause and resolution |
|---|---|
| Controller receives HTTP 502 when contacting the model gateway or workers | Requests were routed through an HTTP proxy on the controller; add those addresses/subnets to `no_proxy` in the site profile |
| DSH file tools fail with permission errors inside the worker | Host kernel supports only Landlock ABI 1; set `RSI_DSH_FILE_TOOLS=shell` in the run config (or `shell_with_read` when `read_image` is needed) |
| DSH `read_image` fails with `"Unable to persist attachment"` | Same root cause: cross-directory hard links for attachment persistence are blocked by Landlock ABI 1; set `RSI_DSH_FILE_TOOLS=shell_with_read` |
| Libraries inside an offline worker require local TCP sockets | Have the backend declare `offline_loopback` and enable it explicitly in backend options |
| `unbound placeholders` or `needs the site profile's values.X` | The site profile is missing a required field or `values` key |
| Launch rejected: `runs volume has ... free bytes` | Free disk space is below the site minimum; inspect usage first with `python -m multivac_rsi.storage status` |
| Run is still executing older code | The launcher archives only committed `HEAD`; commit your changes before launching |
| Controller host runs out of memory | Run only one job or one multi-layer stack at a time and check memory headroom with `free -m` |
| Platform version inside the worker image differs from the controller | Sync the wheel under `docker/agent-runner/wheels/` or distribute snapshot source via `agent.worker.runtime_source_root` |
---

## 11. Single-Machine Local Container Deployment & 42-Framework Image Playbook

If you are an external developer looking to bring up a single-layer or L3 multi-layer `Multivac-RSI` `Unified Loop` quickly on your own Linux workstation or macOS (Apple Silicon) laptop **without setting up a private container registry**, follow these 4 steps:

### 11.1 Environment Preparation (macOS Colima / Linux Docker)
1. **Python >= 3.10** (3.12 recommended; the system Python 3.9 shipped with macOS is too old—create a virtual environment with `brew install python@3.12` or `uv`).
2. **Install the platform and built-in plugin packages**:
   ```bash
   git clone https://github.com/biuboomc/Multivac-RSI.git && cd Multivac-RSI
   pip install -e .      -e plugins/multivac-rsi-trainers-builtin      -e plugins/multivac-rsi-inferencers-builtin      -e plugins/multivac-rsi-serving-builtin      -e plugins/multivac-rsi-evals-frameworks      -e plugins/multivac-rsi-evals-solvers
   ```
3. **Two critical settings when using Colima on macOS**:
   - By default, Colima mounts only `$HOME` and allocates a small VM disk; if your workspace lives outside `$HOME` or you plan to build multiple container images, start Colima with explicit resources and writable mounts:
     ```bash
     colima start --cpu 4 --memory 8 --disk 20 --mount /path/to/your/rsi-workspace:w
     ```
   - Clear any stale cluster variables left over in your shell environment (e.g., `unset RSI_RJOB_SSH_IDENTITY`).

### 11.2 Create a Minimal Local `site.json`
Save the following to `~/.config/multivac-rsi/site.json` (laptop SSDs are typically 256–512 GiB, so remember to lower the default 300 GiB free-space floor):
```json
{
  "schema_version": "multivac_rsi.site.v1",
  "control_host": "127.0.0.1",
  "snapshots_root": "/abs/path/to/snapshots",
  "runs_root": "/abs/path/to/runs",
  "records_root": "/abs/path/to/records",
  "tmp_root": "/abs/path/to/tmp",
  "python": "/abs/path/to/.venv/bin/python",
  "credential_files": {
    "RSI_DRIVER_KEY": "/abs/path/to/your_api_key.txt"
  },
  "storage": {
    "min_free_bytes": 5368709120,
    "warn_free_bytes": 10737418240
  },
  "values": {
    "llm_gateway": "https://your-openai-or-anthropic-gateway/v1"
  }
}
```

### 11.3 Build the Agent Sandbox Image (5 Built-in Harnesses, Dual-Arch `amd64` / `arm64`)
Pick the harness target you want to build (or build `full-online` to include all 5 in one image):
```bash
# Available targets: pi | codex | opencode | claude-code | dsh | full-online
docker build -f docker/agent-runner/Dockerfile --target codex   -t multivac-rsi-agent-runner:codex .
```
- **No private `registry:2` needed**: When a compute backend declares `Capabilities.local_image_ids=True` (such as the built-in `docker` backend), you can specify either a local tag (e.g., `"multivac-rsi-agent-runner:codex"`) or a local immutable Image ID (`sha256:<64-char-hex>` from `docker image inspect --format '{{.Id}}' ...`) directly in your run config; at launch time the platform resolves and pins it to an immutable digest recorded in `launch.json`.
- **Multi-node clusters (e.g., `rjob`)**: Remote cluster backends cannot consume bare local Image IDs; push images via `docker push` to a shared registry and specify `<registry>/<repo>@sha256:<64-char-hex>`.

### 11.4 Build Any of the 42 Training / Inference / Evaluation Framework Images On Demand
All 42 frameworks have public, **zero-private-registry** build recipes under [`docker/frameworks/`](../docker/frameworks/README.md) (indexed in [`manifest.json`](../docker/frameworks/manifest.json)):
- **CPU-only frameworks** (`llama_cpp`, `ollama`, `triton_server`, `lm_eval_harness`, `opencompass`, `evalscope`, `lighteval`, `inspect_ai`, `harbor`, `ragas`, `deepeval`, `promptfoo`, `guidellm`, `genai_perf`): build in a single command on either macOS or standard Linux:
  ```bash
  docker build -f docker/frameworks/Dockerfile.evaluation --target evalscope     -t multivac-rsi-framework:evalscope .
  ```
- **GPU training / inference frameworks** (13 training frameworks plus `lmdeploy`, `ray_serve`, `vlmevalkit`, and `lmms_eval`): on an NVIDIA GPU Linux host, build the shared GPU base once and then build whichever target frameworks you need:
  ```bash
  docker build -f docker/frameworks/Dockerfile.gpu-base --target gpu-base     -t multivac-rsi-framework:gpu-base .
  docker build -f docker/frameworks/Dockerfile.training --target verl     -t multivac-rsi-framework:verl .
  ```
- **Frameworks with official upstream images** (`vllm`, `sglang`, `tensorrt_llm`, `triton_server`, `tgi`, `ollama`): either `docker pull` the upstream official image directly or build the matching target in `docker/frameworks/Dockerfile.inference` to verify locally.

### 11.5 Local Container Configuration Essentials & Quick Troubleshooting

| Scenario / Error | Root cause and standard configuration |
| :--- | :--- |
| `evaluation workspace must be a separate direct run child` | `compute.options.workspace_root` must be set to `"{run_dir}"` (not `"{run_dir}/workspace"`). |
| Multi-layer L2/L3 preflight fails with `lower_ssh=true` incompatibility | Local containers do not run `sshd` (the backend does not implement `DirectSshBackend`); set `"lower_ssh": false` in multi-layer configs. |
| Container fails to connect back to host proxy | `DockerSiblingBackend` automatically injects `--add-host host.docker.internal:host-gateway` for non-offline containers; set `advertise_host` to `"host.docker.internal"` in config. |
| Reusing a built-in example as an L3 `base_config` reports missing `egress_proxy` | When launching via `--config <external-config>`, either point `base_config` directly to your own external `.json` file or set `HTTP_PROXY`/`HTTPS_PROXY` to `null` inside `base_patch` (the platform applies patch removals before placeholder validation). |
| Laptop rejects launch with free disk space below `300 GiB` | Lower `min_free_bytes` and `warn_free_bytes` inside the `storage` block of `site.json`. |
| Pre-push privacy and site-value leak check | Run `python scripts/site_leak_check.py .` and `python scripts/site_leak_check.py --history HEAD`. |


## 12. Pure-CUDA Embodied Simulation (SpatialRT: Zero EGL / Zero Xid 109)

For embodied RSI on headless datacenter GPU pools (A100 / A800 / H100 / H200) where
OpenGL/EGL graphics contexts are forbidden or trigger NVIDIA Xid 109 errors, use the
decoupled `plugins/multivac-rsi-evals-spatialrt` plugin together with the public pure-CUDA
images in `docker/spatialrt/Dockerfile`:

- **Route 1 (`spatialrt-nav3d`)**: Pure-CUDA 3D visual navigation (`OpenFlyV2SplitSpaceAdapter` + `WorldMutator` counterfactual obstacles).
  ```bash
  docker build --target spatialrt-nav3d -t multivac-rsi/spatialrt-nav3d:0.1.0 docker/spatialrt
  ```
- **Route 2 (`spatialrt-isaaclab`)**: Headless Isaac Lab 3.0 (Newton/Warp) + SpatialRT dual-camera RGB-D tabletop manipulation.
  ```bash
  docker build --target spatialrt-isaaclab -t multivac-rsi/spatialrt-isaaclab:3.0.0 docker/spatialrt
  ```

Both tracks expose three decoupled layers:
1. **Model Control Interface (`env_api.py`)**: Vectorized GPU FP16 RGB-D + state observations and continuous actions (`SpatialRTNav3DEnv`, `SpatialRTIsaacLabEnv`, `LoadedPolicy`).
2. **Train-Split Data & Online RL Collector (`collector.py` / `multivac-spatialrt-collect`)**: Strictly restricted to `--split train` (held-out `dev`/`validation`/`test` splits raise `PermissionError`); supports offline trajectory export (`--mode offline`) and zero-copy GPU group rollouts for Flow-GRPO/PPO (`--mode grpo`).
3. **Held-out Evaluation Plugins (`spatialrt-nav3d`, `spatialrt-isaaclab`)**: Require `required_devices = []` (no `egl` device), enforce `NVIDIA_DRIVER_CAPABILITIES=compute,utility`, and assert `/proc/self/maps` loads zero `libEGL`/`libGL`/`libVulkan` libraries on every scored run.
