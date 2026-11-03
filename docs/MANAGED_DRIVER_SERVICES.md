# Managed model services

A managed model service is a **library registration**: a serving library
registered to serve an OpenAI-compatible endpoint for the run's Driver. It is
not a fourth kind of registration beside device, library and algorithm, and it
goes through the existing `rsiplat.driver_services` entry-point group.

The contract, in one line: a **weights location** plus a **pinned image** plus
a **resource declaration** in, an **OpenAI-compatible endpoint** out. It takes
its compute through the device layer's lease mechanism, is subject to the run's
budget and to the Host process-identity guard, and is reclaimed on a
time-to-live. It **does not train, does not evaluate and does not select
candidates**, and it cannot return research prompts or change the selected
model, generation allowance, timeouts, task policy or iteration stop.

`driver_service` is optional and independent of task setup and Compute backend
selection.

## The contract and its implementations

`rsiplat.driver_services.contract.ManagedModelService` is the contract. It
holds everything true whichever library serves: the DEPLOY lease, the weights
transfer, the staged platform runtime, the address observation, the readiness
wait, the process-identity binding, the request-bound probe, the fixed
one-token settlement and the reviewed receipt. Nothing in it names a serving
library.

| plugin | library | module |
| --- | --- | --- |
| `managed-vllm` | vllm-project/vllm | `rsiplat.driver_services.vllm` |
| `managed-sglang` | sgl-project/sglang | `rsiplat.driver_services.sglang` |

An implementation supplies only what is genuinely the library's:

* `server_argv(...)` — the command that starts its OpenAI-compatible server.
* `endpoint_serves(models, driver)` — how its model listing confirms the
  context it was given. OpenAI's `/v1/models` carries no context field, so the
  contract asks rather than looking: vLLM and SGLang both answer with
  `max_model_len`, which is a fact about those two libraries and not a
  guarantee.
* `bound_probe_source()` — the probe that proves *this* server enforces the
  prompt and completion bounds, run inside the deployment.
* `receipt_schema_version` and `evidence_kind`.
* Its own constructor keywords, declared in full. An implementation must not
  take `**kwargs`: the run-configuration layer binds the configured options
  against that signature, so swallowing them would throw away the check that a
  configuration names only parameters the service really has.

Registering a third serving library is therefore one more line in
`pyproject.toml` naming a subclass, and no platform change.
`tests/test_model_service_contract.py` holds the split in place: it reads the
contract's own source and signature for library names, drives the contract's
whole body with an implementation that is neither shipped one, and requires
that no platform module imports or names `managed-sglang`.

## Configuration

```json
{
  "driver_service": {
    "plugin": "managed-vllm",
    "options": {
      "image": "REGISTRY/IMAGE@sha256:DIGEST",
      "model_source": "/trusted/model",
      "runtime_source_root": "/trusted/platform-source",
      "context": 262144,
      "output_allowance": 128000,
      "ttl_s": 21600,
      "ready_timeout_s": 7200,
      "gpu": 1,
      "cpu": 8,
      "mem_gb": 128,
      "identity_profile": "lifecycle",
      "environment": {},
      "server_args": ["--max-num-seqs", "1"]
    }
  }
}
```

Contract options: `image`, `model_source`, `runtime_source_root`, `context`,
`output_allowance`, `ttl_s`, `ready_timeout_s`, `gpu`, `cpu`, `mem_gb`,
`python`, `port`, `identity_profile`, `environment`. `gpu` defaults to 1 and is
the only resource that may be 0 — a serving library that runs on CPU asks for
no accelerator. `python` is the interpreter inside the image the platform uses
for its *own* probes (the process-identity observer and the bound probe); an
implementation may or may not also start its server with it.

`server_args` and `tool_parser` are **vLLM's**, not the contract's.
`server_args` exists on both shipped implementations because both libraries
take free-form server flags, but each refuses its own reserved set — the
spellings that would move what the contract fixed. For vLLM that is `--model`,
`--served-model-name`, `--max-model-len`, `--port`, `--host`, plus the three
tool-parser flags once `tool_parser` is selected. For SGLang it is
`--model-path`, `--served-model-name`, `--context-length`, `--port`, `--host`,
plus `--allow-auto-truncate` (whose default `False` is what makes the
over-context refusal a bound rather than a silent truncation), `--api-key` (the
Driver is credential-free) and `--tokenizer-path`.

Set `tool_parser` (for example `"minicpm5"`) on `managed-vllm` to serve models
whose tool-call format vLLM does not parse natively; the parser plugin is
staged with the platform runtime.

The Agent Driver must select `local_serve`, the served model name, Chat
Completions and `max_tokens`. The configured initial endpoint is a placeholder
replaced by the plugin; the effective endpoint/evidence is frozen in
`control/managed_driver.json`.

`prepare(host, driver)` returns exactly `base_url`, `service_binding`,
`bounds_options`. The service binding must belong to this Host and include a
live process observer. The normal budgeted proxy remains mandatory.
`close(host)` releases plugin-owned non-Compute resources. Host cleanup first
drains authorized evaluators and shuts down its managed Compute leases,
including failed startup.

## The bounds plugin

Select `vllm-reviewed-context` in `agent.driver_transport.bounds_plugin`. That
is still the only registered name, and the decision behind it is worth stating,
because the question is whether a bound tied to one implementation belongs in a
general group.

It is not one. Nothing this plugin checks ever was vLLM's: it reads a receipt
for a reviewed single-sequence OpenAI-compatible chat endpoint and admits the
subset of the chat API that receipt covers. What was wrong was the name and the
module path implying otherwise. So the code moved to
`rsiplat.driver_services.reviewed_bounds`, where its docstring and its error
messages say what it really does, and `rsiplat.driver_services.vllm_bounds`
remains as the import path the entry point names.

The name itself was left alone. A neutral synonym, `reviewed-context-bound`,
was registered alongside it and then removed: `tests/test_plugin_selection.py`
refuses a registered name that no shipped configuration selects, and a synonym
for an already-selected plugin is exactly that, while renaming outright would
break every configuration that selects the old name. One bound, one registered
name, a neutral module, and this paragraph instead of a second entry point.

Two receipt schemas are accepted. `rsiplat.vllm_context_bound.v1` is what
`managed-vllm` has always written and still writes: a receipt is evidence an
operator may already have reviewed and stored, so its bytes are left alone.
`rsiplat.reviewed_context_bound.v1` is the neutral name an implementation added
after the split writes, and is what `managed-sglang` writes. So a
`managed-sglang` run selects `vllm-reviewed-context` and that plugin validates
a receipt whose schema says nothing about vLLM; the mismatch is in the name
only, and keeping the name is what the paragraph above chose.

## Budget and identity

Task budget must explicitly accommodate the persistent Driver GPU alongside
training/evaluation GPU leases. The example above uses one GPU, configurable
CPU and memory; no extra unaccounted Host or external job is created. Its fixed
one-token inference uses reservation/settlement and is infrastructure usage,
not an Agent research iteration. Negative tests generate no completions.

The Linux observer defaults to the stronger executable profile. Select
`lifecycle` explicitly where deployment isolation denies `/proc/PID/exe`; that
profile observes PID/start time/boot ID/command identity, not endpoint
authentication or in-place executable mutation. Physical restrictions and
cache environment remain deployment configuration, outside Kernel.

Managed-service native continuation currently refuses before allocation. A
future recovery adapter must provide fresh reviewed identity and bounds; it
must not reuse receipts from a stopped endpoint.

## How far each implementation has been taken

`managed-vllm` is the one with run evidence. Its startup/binding tests pass;
runtime `0178367` and the independent plugin are installed with
committed-source byte checks. Its behaviour is unchanged by the contract split:
the constructor accepts the same keywords, the argv is assembled in the same
order, and the receipt keeps the schema it has always written.

`managed-sglang` has **never been launched on this cluster**. It is a real
implementation, not a placeholder: every flag and response field it depends on
was read out of the SGLang release this project has locked, 0.5.6 — the
`sglang.launch_server` module, the five CLI flags, the `/v1/models` model card
carrying `max_model_len`, `/tokenize`'s `{model, prompt}` request and
`{tokens, count, max_model_len}` reply, and the `allow_auto_truncate`-gated
`ValueError` that the OpenAI serving base turns into HTTP 400. SGLang 0.5.6
itself has produced real results here (a 14B Qwen3 checkpoint at 453.9 output
tokens/s on one H200, and this project's SGLang batch-inference adapter ran end
to end through the real platform path), but both of those used the in-process
`Engine` rather than this HTTP entry point.

Two gates stand between it and a run: no digest-pinned image carries SGLang, so
no configuration can name one for `image`; and the HTTP server, its readiness
listing and its over-context refusal have not been observed here. See
`docs/LIBRARY_SUPPORT.md` and
`docs/development_records/2026-11-04-model-service-contract.md`.

`examples/config_fragments/driver_service_managed_sglang.json` is the shipped
configuration that selects it. Its options are real: the context, the
allowances, the resources and the two SGLang server flags are all flags of the
pinned release. Its `image` is an explicit `REPLACE_WITH_SGLANG_IMAGE_DIGEST`
placeholder, because the first gate above means there is no honest digest to
put there. An operator builds that image from the committed SGLang lock and
fills it in.

This interface remains under validation until a new real Agent episode supplies
training, full evaluation, continuation and final-selection evidence. Startup
or scripted diagnostics alone do not close a reproduction.
