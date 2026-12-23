# Run-Level Access Policy (Agent Degrees of Freedom)

The task package supplies defaults; each run uses its run configuration to decide what the agent is permitted to do in that specific run—without modifying code or altering the task package.

## Where the Switches Live

| Degree of freedom | Run configuration path | Description |
|---|---|---|
| Role permissions | `task_setup.options.overrides.roles.<role>` | Specify only the fields to override: `max_gpu`, `allow_session`, `direct_ssh`, `network`, mounts, `command_denylist`, etc. Field names match `roles` in the task package. |
| Roles requestable by the agent | `overrides.agent_requestable` | List of role names. |
| Roles usable only via services | `overrides.service_only_roles` | List. Listed roles can only be used by the agent through training/inference services; roles omitted from this list can be leased directly. |
| Per-role container images | `overrides.lease_images.<role>` | Image reference, or `framework:<role>/<adapter>` to resolve the corresponding entry from this run's `framework_images` receipt (a version-probed framework image). |
| Inference service | Top-level `inference` | See [CONFIGURED_INFERENCE_ADAPTERS.md](CONFIGURED_INFERENCE_ADAPTERS.md). If unconfigured, `multivac-rsi infer` is unavailable. |
| Evaluation metrics visible to the agent | `overrides.evaluation.metrics` | Merged into evaluation targets by `id`: existing metrics have their fields updated and new metrics are appended; metrics with `public: true` appear in `last-result` and `task-view`. Every metric must exist in the evaluator receipt. |
| Feedback granularity | `overrides.evaluation.feedback` | `aggregate` or `none`. |
| Budget and stopping conditions | `overrides.budget`, `overrides.stop` | Pre-existing switches. `overrides.budget` uses replacement semantics, which previously allowed a run to **raise** a ceiling set by the task package—letting the constrained side lift its own ceiling. Now the **task package declares** which fields are hard ceilings: `extra.budget_ceilings` in `task_spec.json` lists field names that can only be tightened, never raised (rejections report the field name, the task-package value, and the requested value); unlisted fields retain replacement semantics. Declaring nothing imposes zero ceilings, which is exactly what template-budget task packages need—`rsi_layer` defines a template budget for generic layer packages rather than a hard cap for a concrete task, and treating every budget as a ceiling in the framework would reject all 21 run configurations built on top of it. **The authority to set a ceiling belongs to the party that cannot raise it**, making this a task-package author declaration rather than a framework assumption. `None` is loosest (unbounded) on `llm_tokens`/`max_cpu_per_lease`, and tightest on `max_concurrent_eval_gpus` (no dedicated evaluation GPU quota; evaluations count toward `max_concurrent_gpus`), and comparisons in both directions follow that ordering. |
| Timeout for leases stuck in PROVISIONING | `task_setup.options.overrides.provisioning_timeout_s` | Seconds; `0` disables this check. Terminates a lease that will **never become usable**: healthy provisioning on this cluster takes 52–198 seconds, whereas the affected arms sat in `PROVISIONING` for 50072 seconds. Previously the gateway read this setting only from `extra` in the task package, forcing operators to edit the shared task package to tune a per-run operational number. |
| Steps not executed by the platform itself | `task_setup.options.overrides.outside_step.deadline_s`, `.unreturned`, `.re_asks` | `deadline_s` sets how long a single round waits (default: one day). `unreturned` specifies **what to do when no response arrives**, which previously had no policy at all: `re_ask` (re-post and wait up to `re_asks` additional deadlines), `carry_forward` (close the round without a measurement result and continue), or `stop` (terminate the entire run, raising `OutsideStepStopped` after writing the result to the desk). Defaults to `carry_forward` because that matches prior platform behavior; changing the default would retroactively alter decisions for existing run configurations. Per-operation `options` still take precedence over the run-level setting. See [DSH_INSTRUCTION_PATH.md](DSH_INSTRUCTION_PATH.md). |
| Finalization when no candidate was selected | `task_setup.options.overrides.unselected_fallback` | `none` (default, matching prior platform behavior) or `best_scored`. When a run ends **with scored attempts but no explicit selection**, `best_scored` designates the highest-scoring measured attempt as the final candidate and runs the fixed final protocol on it as usual. This falls back on **selection**, not **scoring**: the final protocol still executes, so the run reports a number measured on the exact split by which completed runs are scored, and **never** the gate score that picked it (on `epfl-lut6-synthesis`, the same frozen baseline solver scores `1.5773059818086757` on validation and `1.9255725086499347` on test). Tasks without a declared final protocol therefore do not fall back at all—designating a candidate there would add a selection claim with zero measurement. The designation is recorded as performed by the Host (`selected_by: host_fallback` in `candidate_selection.json`, the finalization report, and the trajectory log), while the session's own `ok` flag remains unchanged. Across 27 runs that ended with scores but no selection, 24 failed on infrastructure after the research work had already been measured, and only 3 genuinely lost research work. |
| Finalization when the session clock expires | `task_setup.options.overrides.handover_triggers` | Trigger list recognizing `session_time`, `infrastructure_failure`, `operator_finish`, and `plateau`; all four are enabled by default, and `[]` disables handover. `plateau` fires when the idle limit is exhausted and only takes effect when `iteration_stop.idle.on_exhausted: end` is declared; the default `escalate` never ends a run on idleness—instead, each idle report wakes the parent layer, which must either issue a modification or send a `layer continue -m` message, escalating layer by layer on silence until the platform itself delivers the top-level message (`multivac_rsi.idle_boundary`) to hand over the best attempt measured by the gate, after which the run finishes with `ok: true` and `stop: plateau_handover`. `infrastructure_failure` also catches the session stop reason `reference_failed_repeatedly`: when the same reference evaluation ends 5 consecutive times with the same deterministic failure class (classified by failure `kind`, `retryable`, and `code`, ignoring raw error text—for example `driver_admission_refused`, rejected at admission before acquiring any lease; `eval_broker.REFERENCE_FAILURE_CAP`), the broker stops accepting `retry_failed`. Retries of the same failure class must be spaced by 1, 2, 4, and 8 minutes, capped at 15 minutes thereafter (`eval_broker.REFERENCE_RETRY_SPACING_S`); premature retries are rejected with the next eligible retry timestamp without incrementing the counter. Retryable failures only back off and never terminate a session by count, leaving the session's own wall clock as the backstop; any single success resets the counter, and when the cap is hit the session ends in that round and hands over the best gate-measured attempt while keeping run `ok: false` just as in a controller abort. Take `session_time` as an example: when an agent session hits its wall clock (`agent.timeout_s` minus elapsed time, typically killing a turn mid-flight so the runner reports `stop: selection_missing` and `session_stop: session_time`) without having made a selection, the Host designates the best attempt measured on the gate split as the final candidate and runs the fixed final protocol on it—using the same designation path as `unselected_fallback: best_scored`. It is enabled by default for the same reason as loop-deadline handover: the platform ended the research, not an agent choosing not to select; handing over what was already measured is truthful reporting rather than making a research decision on the agent's behalf. `unselected_fallback` still governs only cases where the agent **voluntarily** stopped without selecting, and its default remains `none`. After final measurement, the run reports `ok: true` and `stop: session_handover` (rather than the agent's `selected`), `agent_stop` preserves the session's own stop reason, and the finalization report carries `selected_by: host_fallback` and `fallback.trigger: session_time`. If zero scored attempts exist, the run still ends with `task_finalization_failed` and records `trigger: session_time` in the finalization report. In both cases, `agent_session` in `control/monitor_result.json` records `agent_stop`, `session_stop`, `turns`, and `completed_attempts`, and the turn killed by timeout records `turn_error: timeout` and `turn_timeout_s` (without copying raw error text). `v02cpu-flashrsi-20261114b` ended this way: 7 billed and scored attempts (best validation score `1.4319610123507471`) previously reported nothing at all. |
| Multi-layer intervention cadence and minimum turns | `layers[].activation` in the `layer` plugin, `overrides.stop` inside `base_patch` | See [MULTILAYER_RSI.md](MULTILAYER_RSI.md). |

## Rules

- Overridden values pass through the exact same validation checks as task-package values and are frozen into the run authority (`control/run_config.json`, `task_spec.json`). For example, `direct_ssh: true` still requires `allow_session: true`; every entry in `service_only_roles` must be a requestable role backed by a corresponding service.
- Field names in `extra.budget_ceilings` must be valid `BudgetSpec` fields or task-package loading fails immediately; none of the 27 current task packages declare ceilings yet, so behavior is unchanged for every tracked configuration.
- Plugin requirements on the task definition remain in effect, rejecting launch on conflict rather than silently ignoring overrides. For example, the GPQA evaluation plugin defaults to `candidate_source: training_service` and accepts only models produced by the training service; removing `train` from `service_only_roles` alone is rejected. Allowing the agent to train directly requires setting `candidate_source: agent` at the same time.
- Whenever any access override is active, the agent's `.rsi/inventory.json` includes `compute_access`: the access route (`direct`/`service`), GPU ceiling, whether interactive sessions are allowed, whether direct SSH is allowed, and the container image for each requestable role.
- Direct SSH additionally requires compute-backend support (on `rjob`, the site's `rjob_direct_ssh_port`) and an SSH client inside the agent worker image; see [DIRECT_SSH.md](DIRECT_SSH.md).
- Directly leased `infer`/`train` units mount the agent workspace (`/workspace/mount_space`) and can directly read `self/base` and data directories. All resource usage counts against the run's GPU and lease budgets.

## GPQA Presets

Under `examples/config_fragments/` sit three ready-to-merge patches (JSON Merge Patch):

| Preset | Training | Inference | Invalid-answer rate | Task definition |
|---|---|---|---|---|
| `gpqa_access_original` | Service only (fixed recipe) | None | Hidden | Original definition: data curation only |
| `gpqa_access_infer_setup` | Service only (fixed recipe) | Inference service + direct lease of 1-GPU vLLM unit with SSH | Visible | Still data-only, plus tooling to test data against the model |
| `gpqa_access_open_setup` | Also allows direct lease of 1-GPU LlamaFactory unit with SSH for custom training; evaluation accepts full checkpoints produced by the agent | Same as above | Visible | Open setting: training methodology may be modified |

Usage:

```bash
# Single-layer run: merge fragments in order at launch
python scripts/launch_example.py layered_gpqa_base <run_id> \
  --patch framework_images_vllm_minicpm --patch inference_vllm_minicpm --patch gpqa_access_infer_setup
```

Multi-layer runs specify fragment paths in `base_patch` of the `layer` plugin (`{config_dir}/../config_fragments/<name>.json`); `layered_gpqa.json` defaults to those three fragments (image receipt, inference, and task setup) with 20 turns at L0.

The inference preset uses the probed vLLM image from the `framework_images` receipt (`0.16.0rc2.dev502`) with `chat.template_kwargs.enable_thinking=false`, greedy decoding, and at most 2048 tokens—matching the sampling configuration of the hidden GPQA evaluation; `failure_feedback: stderr_tail` exposes the stderr tail of failed inference calls to the agent.

## Networking

Networking for the agent and for evaluation sandboxes is configured independently.

**Agent outbound access**: The `agent_web_access` fragment routes outbound internet access from the agent worker unit through the site's `egress_proxy` (on the PJLab site, `mihomo` on the control node). `NO_PROXY` includes the control node so driver-proxy and `Agent Gate` traffic do not pass through it. Launch fails if the site has no `egress_proxy`. Note that `REPLACE_WITH_*` placeholders inside fragments are bound only by `launch_example.py --patch`; `base_patch` in multi-layer runs does not bind them, so do not use them there.

```bash
python scripts/launch_example.py rsibench_aime26_configured <run_id> \
    --patch agent_claude_code --patch agent_web_access
```

Claude Code's `settings.json` is populated from the environment variable `RSI_HARNESS_SETTINGS` (a JSON object). The `agent_claude_code` fragment uses it to skip `WebFetch` domain preflight checks and disable `WebSearch` (an Anthropic server-side tool unavailable through non-Anthropic Messages API endpoints).

**Evaluation sandboxes (Harbor + Brainbox)**: `network` in environment kwargs takes `task` (default, following each task's Harbor network policy) or `none` (disabling networking across all tasks). Because Brainbox does not restrict outbound access per template, network isolation is enforced inside the sandbox: each sandbox creates a loopback-only network namespace that all commands enter before dropping `CAP_SYS_ADMIN`, making exit impossible. Because Brainbox neither grants `CAP_NET_ADMIN` nor allows user namespaces, the loopback interface cannot be brought up: even TCP/UDP to `127.0.0.1` is unavailable, while abstract Unix sockets remain shared across commands inside the same sandbox. At startup, the sandbox verifies isolation from within and writes a `network` event to the environment record (`record_path`). Harbor rejects any task that requires an allowlist or switches network policies between phases. `rsibench_aime26_configured` uses `none`.

## Agent Driver Model

`agent.driver` determines which model drives the agent: `base_url`, `model`, and `api_key_env` (the name of the control-node environment variable holding the secret key). Secret keys reside exclusively in files referenced by the site's `credential_files` and are loaded into the controller environment by the launcher; the agent worker unit receives only a driver-proxy token.
The `agent_driver_claude_opus` fragment switches the driver to `claude-opus-5-5` on the New API channel (Messages protocol, used alongside `agent_claude_code`), using key variable `RSI_DRIVER_KEY`, which the site configuration maps to `~/.config/multivac-rsi/claude_driver_key`.
GPT models (`gpt-6.1-sol` in `agent_driver_gpt6_sol` and `agent_driver_gpt6_sol_model_only`) also use key variable `RSI_DRIVER_KEY`, which the site configuration maps to `~/.config/multivac-rsi/gpt_driver_key`.

### Task-Specific Service Credentials (One Exception, Recorded Here)

The rule is: runs recognize only `RSI_DRIVER_KEY`, and site configuration handles mapping. Every model credential to date follows this rule.
The sole category of exception is **non-model** services invoked by a task package itself. Speech evaluation in mu-Bench requires a TTS endpoint and an ASR endpoint; neither is an agent driver model, neither routes through the driver proxy, and neither appears in the billing ledger, so multiplexing them onto `RSI_DRIVER_KEY` would map one variable to three different files simultaneously while making it impossible to tell which run used which credential.
They each carry a dedicated name—`RSI_MUBENCH_TTS_TOKEN` and `RSI_MUBENCH_ASR_TOKEN`—still mapped to files on the control node via site `credential_files`, and still loaded exclusively into the controller environment.

Three boundaries apply, identical to model credentials: never included in serialized targets (checked by `scripts/site_leak_check.py`); never placed on lease command lines—delivery relies on the compute backend's private environment channel, and launch is refused if the backend does not declare `env_out_of_band` (enforced in both the shared module `leased_command.py` and mu-Bench's own preflight check); and unreachable from the candidate harness sidecar process—the sidecar's environment consists of only four variable names, and the entire directory tree where the evaluation writes credentials is excluded from its mount namespace.

Any new task package introducing another variable of this kind must follow this exact rule: include the package name in the variable name, restrict it to non-model services, uphold all three boundaries, and add a line here.

```bash
python scripts/launch_example.py rsibench_aime26_configured <run_id> \
    --patch agent_claude_code --patch agent_web_access --patch agent_driver_claude_opus
```

## Verification

The `gpqa_access_smoke_setup` fragment replaces the task with a step-by-step access verification protocol (inference service, direct `infer` unit SSH + vLLM generation, direct `train` unit, submitting an agent-produced checkpoint for evaluation, and feedback metrics):

```bash
python scripts/launch_example.py layered_gpqa_base <run_id> \
    --patch framework_images_vllm_minicpm --patch inference_vllm_minicpm \
    --patch gpqa_access_open_setup --patch agent_without_harness_profile --patch gpqa_access_smoke_setup
```
