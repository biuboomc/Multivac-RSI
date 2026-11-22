# The run configuration

One file says what this run is: which task package, which compute, which Agent,
which plugins, how much it may spend, and what the Agent is allowed to do. The
task package holds defaults; the run configuration decides this time, without
touching code and without touching the package.

Schema `multivac_rsi.run_config.v1`. Unknown top-level keys are refused.

## Shape

```json
{
  "schema_version": "multivac_rsi.run_config.v1",
  "package": "/abs/path/to/task_package",
  "run_dir": "/abs/path/to/runs/my-run",
  "artifact_object_store": "/abs/path/to/artifact_objects",
  "compute": {"backend": "docker", "options": {"workspace_root": "{run_dir}/workspace"}},
  "agent": {
    "transport": "compute_worker",
    "harness": "claude-code",
    "timeout_s": 7200,
    "session_id": "my-run",
    "driver": {"kind": "openai_compatible", "base_url": "{site:llm_gateway}",
               "model": "my-model", "api_key_env": "RSI_DRIVER_KEY",
               "api_protocol": "messages", "output_limit_parameter": "max_tokens",
               "timeout_s": 7200},
    "driver_transport": {"kind": "budgeted_proxy", "bounds_plugin": "declared-api-limits",
                         "options": {"max_output_tokens": 32768},
                         "listen_host": "0.0.0.0",
                         "advertise_host": "REPLACE_WITH_CONTROL_HOST", "port": 0},
    "worker": {"image": "{site:agent_runner_image}",
               "resources": {"cpu": 4, "mem_gb": 16, "disk_gb": 60},
               "workdir": "/workspace", "tool_gate_transport": "unix_relay",
               "runtime_source_root": "../..",
               "gate": {"listen": "tcp://0.0.0.0:0",
                        "advertise_host": "REPLACE_WITH_CONTROL_HOST"}},
    "env": {"RSI_MAX_TOKENS": "32768"},
    "evidence": {"native_trace": "optional", "native_checkpoint": "disabled"}
  },
  "plugins": {"compute": [], "adapters": []},
  "task_setup": {"plugin": "configured", "options": {"…": "…"}}
}
```

Path and placeholder rules, each of which has cost someone a launch:

- `package` and `run_dir` resolve against **the configuration file's own
  directory**, not the working directory.
- `{run_dir}` and `{config_dir}` expand inside `compute.options` and
  `task_setup.options`.
- `{site:NAME}` is bound **by `scripts/launch_example.py`**, from the site
  profile's `values`. `python3 -m multivac_rsi.run_config` does not bind it, so a
  configuration using `{site:…}` cannot be checked with the module form.
- `REPLACE_WITH_CONTROL_HOST` and `REPLACE_WITH_EGRESS_PROXY` are bound by
  `launch_example.py` too. They are not bound inside a layered run's
  `base_patch`.
- With `launch_example --config <file>`, the file is copied into the snapshot as
  `examples/run_configs/caller_config.json`, so a relative `package` resolves
  *inside the snapshot*. Use absolute paths in a configuration you keep outside
  the repository.

## `agent.transport`: the choice that decides the most

| Value | The Agent runs | Needs |
|---|---|---|
| `local_process` | beside the controller | the harness binary on the controller's PATH |
| `compute_worker` | in a leased unit | an image carrying the harness, a gate address the unit can dial, and a backend with a Host-visible mount if the task setup is `configured` |

The `configured` task setup -- the one almost every committed example uses --
accepts only `compute_worker`. So "a run on my laptop with no containers" gets
as far as every check passing and no further.

## `agent.driver`: the Agent's model

`kind` is `openai_compatible` (a remote or self-hosted service) or
`local_serve` (an explicitly declared local serve); a managed service the
platform deploys is configured separately under `driver_service`.
`api_protocol` is `chat_completions`, `responses` or `messages`, and
`output_limit_parameter` names the matching field. `api_key_env` is the **name**
of a variable; the value comes from the launching shell or from a file the site
profile's `credential_files` names, and the platform does not write it into the
configuration, the launch record or the ledger.

That is a statement about what the platform writes, not a guarantee that no
secret is ever in those files. The ledger records the text of commands executed
on a lease, including the ones the Agent asked for — so a secret the Agent puts
on a command line is in the ledger, and the run console's redaction of that text
is best-effort. See [known issues](../../../docs/KNOWN_ISSUES.md), item 14.

`driver_transport.kind: "budgeted_proxy"` is the recommended shape: the Agent's
model requests go through a metering proxy on the controller, the tokens count
against the run's budget, and `bounds_plugin` (e.g. `declared-api-limits`)
constrains a single response's size. Without a budgeted transport, a check
passing says nothing about cumulative model usage.

The Agent driver and the task's target model are two different chains. A served
generation does not become the Agent's driver unless the configuration says so.

## `task_setup.options`: the task's own wiring

For `plugin: "configured"`:

| Key | What it says |
|---|---|
| `evaluation` | `{plugin, options}` — which evaluation plugin and its parameters |
| `sources` | named source directories, with optional `files` digests to pin |
| `agent.brief` | which package files become the Agent's brief |
| `agent.inventory` | what `.rsi/inventory.json` tells the Agent: candidate kind, where its work is, how to submit |
| `workspace` | what is seeded into the Agent's workspace and what is writable. The *evaluation plugin* stages its own paths on top of this: `solver-checker` copies the agent-visible split and the checker in as `dev/instances` and `dev/checker`, and names both in `.rsi/inventory.json`, so a brief may point the Agent at them without `workspace.seed` mentioning them |
| `references` | the baseline candidates the final protocol re-measures |
| `final` | which candidates the final evaluation scores, on which split, and a one-line `report.scope` |
| `probe` | an unbilled level, when the task has one |
| `improvement_objects` | what this run treats as the thing being improved |
| `monitor_rules.user` | extra review plugins for this run |
| `overrides` | this run's changes to the package's roles, budget and stop rules |

## `overrides`: the Agent's freedoms

This is where a run decides what the Agent may do. Nothing here needs a code
change or a package change.

| Freedom | Key |
|---|---|
| per-role policy (`max_gpu`, `allow_session`, `direct_ssh`, `network`, mounts, denylist) | `overrides.roles.<role>` |
| which roles the Agent may request at all | `overrides.agent_requestable` |
| roles it may use only through a service | `overrides.service_only_roles` |
| each role's image | `overrides.lease_images.<role>` |
| which metrics it sees | `overrides.evaluation.metrics` (must exist in the evaluator's receipt; `public: true` reaches `last-result` and `task-view`) |
| feedback granularity | `overrides.evaluation.feedback`: `aggregate` or `none` |
| budget and stop rules | `overrides.budget`, `overrides.stop` |
| how long a lease may sit in PROVISIONING | `overrides.provisioning_timeout_s` (`0` disables; healthy provisioning is seconds, and a stuck arm once sat there for 50072) |
| what happens when a run ends with scores but no choice | `overrides.unselected_fallback`: `none` (default) or `best_scored` |
| what happens when the session clock runs out mid-research | `overrides.handover_triggers`, default `["session_time"]` |

Two things to know about `overrides.budget`: it is **replace** semantics, so it
can raise a package's ceiling -- unless the package declared that field in
`extra.budget_ceilings`, which makes it tighten-only. And `None` means loosest
on `llm_tokens` and `max_cpu_per_lease` (no ceiling) but tightest on
`max_concurrent_eval_gpus` (no separate evaluation GPU allowance).

An override goes through the same checks as the package's own value and is
frozen into the run's authority (`control/run_config.json`, `task_spec.json`).
`direct_ssh: true` still requires `allow_session: true`; a `service_only_roles`
entry must be a requestable role that has a service. When any access override is
present, the Agent's `.rsi/inventory.json` carries a `compute_access` section
saying, per role, the route, the GPU ceiling, whether a session is allowed,
whether direct ssh is, and the image.

Full page: [run-level access policy](../../../docs/RUN_ACCESS_POLICY.md).

## Fragments

`examples/config_fragments/*.json` are JSON merge patches, merged in the order
given:

```bash
python3 scripts/launch_example.py <example> <run_id> --patch agent_claude_code --patch agent_web_access
```

This is how a harness or a model is swapped without touching the task: see
`agent_claude_code`, `agent_codex`, `agent_web_access`, and the per-task access
presets. `python3 -m multivac_rsi.run_config` takes `--overlay <file>` for the same
purpose, applied in order.

Every committed example and what it is for:
[configuration reference](../../../examples/run_configs/README.md).
