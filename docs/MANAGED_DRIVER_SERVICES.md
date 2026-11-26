# Managed model services

A managed model service is a **library registration**: a serving library
registered to serve an OpenAI-compatible endpoint for the run's Driver. It is
not a fourth kind of registration beside device, library and algorithm, and it
goes through the existing `multivac_rsi.driver_services` entry-point group.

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

`multivac_rsi.driver_services.contract.ManagedModelService` is the contract. It
holds everything true whichever library serves: the DEPLOY lease, the weights
transfer, the staged platform runtime, the address observation, the readiness
wait, the process-identity binding, the request-bound probe, the fixed
one-token settlement and the reviewed receipt. Nothing in it names a serving
library.

| plugin | library | module |
| --- | --- | --- |
| `managed-vllm` | vllm-project/vllm | `multivac_rsi.driver_services.vllm` |
| `managed-sglang` | sgl-project/sglang | `multivac_rsi.driver_services.sglang` |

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

## The four prohibitions

The contract says it does not train, does not evaluate, does not select
candidates, and cannot hand research policy back. Three of those are enforced
by withholding the handle, one is enforced on the result, and one residual is
not enforced at all. Which is which matters, because `host_compute()` is
documented as the *ungated* client: there is no check further down the device
layer that would stop a managed service from asking for a TRAIN lease, so the
guarantee has to be where the handle is given out.

**No training, no evaluation, no candidate selection** — enforced by the
contract's shape. The only code an implementation contributes is
`server_argv`, `endpoint_serves` and `bound_probe_source`, and none of the
three is handed a Host, a Compute client or the budget: they take a driver
spec, two paths, an environment and a model listing, and they return a list of
strings, a boolean and a file path. `prepare` is the one method the Host
reaches, and it belongs to the contract.
`tests/test_model_service_contract.py` pins those three signatures exactly,
requires that no registered implementation replaces `prepare` or
`served_model`, and drives the contract's whole body once against a Host whose
training, evaluation and candidate-selection handles raise on being touched at
all. That last test was shown to fail, with the handle named, when one line
reaching for `bind_training_action` was injected into the contract — a guard
that cannot fail proves nothing.

**No research policy** — enforced on the result.
`multivac_rsi.managed_driver.prepare_managed_driver` requires `prepare` to return
exactly `base_url`, `service_binding` and `bounds_options`, and applies only
the endpoint: the selected model, the generation allowance, the timeouts, the
harness and the task policy are carried over from the spec that existed before
the service ran. `tests/test_managed_driver.py` holds that, including a service
that tries to return a prompt.

Which generation the endpoint serves is **reported, not chosen**.
`served_model()` says which weights are behind the endpoint, and
`self_iteration.attach_driver` — platform code, not the service — refuses the
binding unless that path is the generation the run had already declared.

Two residuals, stated rather than claimed shut:

* **`close(host)` may be overridden**, because the interface documents it as
  where an implementation releases its own non-Compute resources. An override
  is handed the Host, so an implementation could reach research surface there.
  Neither shipped implementation overrides it; nothing checks that a third
  would not.
* **Nothing at runtime requires a registered `driver_service` to be a
  `ManagedModelService` at all.** `run_config._load_configured_factory` loads
  whatever the entry point names and `prepare_managed_driver` duck-types
  `prepare` and `close`, so a plugin reference could put arbitrary code in this
  group and the three prohibitions above would not apply to it. That the two
  registered names are contract subclasses is held by a test, not by the launch
  path. Tightening the launch path would mean refusing a non-contract `prepare`
  there, which would also remove the result-shape check above — defence in
  depth against an untrusted plugin — so it was left alone and written down.

Which of the four is enforced by which mechanism, and what was measured to
establish it, is in
`docs/development_records/2026-11-04-r8-managed-service-audit.md`.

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
      "max_concurrent_requests": 1,
      "server_args": ["--max-num-seqs", "1"]
    }
  }
}
```

Contract options: `image`, `model_source`, `runtime_source_root`, `context`,
`output_allowance`, `ttl_s`, `ready_timeout_s`, `gpu`, `cpu`, `mem_gb`,
`python`, `port`, `identity_profile`, `environment`,
`max_concurrent_requests`. `gpu` defaults to 1 and is
the only resource that may be 0 — a serving library that runs on CPU asks for
no accelerator.

### One service for a layered stack

`shared_with_lower_layers` sits beside `plugin` and `options` rather than
inside them: it says what the runs *below* this one do about a service, which
is a property of this service and not an option any serving library reads.
Default false is what every configuration did before the key existed, and a
block that does not share does not carry the key at all — so `to_dict()`, which
is what a run writes into `control/run_config.json` and what resume compares a
retained run against, is unchanged for them.

With it on, the platform takes the `driver_service` block out of each run below
as it starts it — one hop at a time, so the run in the middle of a three-layer
stack passes on what it was handed rather than repeating a declaration it never
authored — and all of them are served by the one service this run holds.

Which stacks may do that is decided by `RunConfig.served_models`, one function
over a run's own configuration at any depth: the union of that set over the
holder and every run below it has to be a single element. An element is the
four options that decide *what* is served (`SERVED_MODEL_OPTIONS`:
`model_source`, `adapter_source`, `adapter_serving`, `base_revision`), read as
this contract itself reads them — an empty adapter is no adapter,
`adapter_serving` defaults to `native`, and a weights directory is a path, so a
trailing slash is the same weights. Both sides are read through one loader, so
`{self_base}` and `{self_adapter}` are already bound to the generation each run
will serve; nothing compares an expanded configuration against a raw one. The
serving library in a lower run's own block is deliberately *not* compared: that
service is never started, and what reaches its Agent is the holder's endpoint
over `agent.driver.api_protocol`, which is.

A run that promotes its own model into what it serves — `self_iteration` over
more than one generation whose subject is the driver weights — carries an
element no other configuration can equal, so it is neither served by another
run's service nor able to serve one: from its second generation it serves what
it has just trained. A chain that promotes its *harness* instead leaves the
served model alone and shares like any other run.

A refusal names the options that differ and never their values: that message
reaches the launch summary and retained evidence, and the values are absolute
weight paths and revisions. The launch receipt says, per run, whether it holds
a service of its own, whether one is held for it from above, and what the run
below it does; the layer number is where the receipt sits, not something it
repeats.

#### What a served run is given, and what it is not

The block comes out of the run below and a `served_driver` block goes in, in
the same overlay that carves that run's budget (`multivac_rsi.child_runs`), so
the configuration a start checks is the configuration it starts. It carries the
four options the two were compared on, the endpoint, the holder's reading of
what its service actually serves (`served_model()`), and which run holds it.
Nothing in it is written as null, because an overlay is a merge patch and a
null deletes the key it lands on.

A served run is given an **endpoint, not a lease**. `register_driver_service`
requires a Host-owned deployment lease in that run's *own* gateway, and the
lease is in the holder's — a run below is a separate controller process with a
gateway of its own — so there is no second binding for one lease below, no
service guard and no process-identity probe. What a served run does instead:

* it keeps its own budgeted transport, so it meters its own requests against
  the budget its parent carved for it, and takes the holder's endpoint and
  bounds receipt (the same model, so the same token costs);
* it dials the endpoint's health path once before its Agent starts, so a
  deployment that is already gone stops the launch instead of failing the first
  turn of a session that has been charged for;
* it never releases that lease: `InheritedService.close` records
  `served_driver_release_declined` and returns.

Because the lease is not its own, the proof that the service serves *this* run's
weights is the holder's reading, relayed through the overlay the holder wrote —
and the comparison that uses it is unchanged. `self_iteration.attach_driver`
refuses a service whose weight directory, or adapter directory, is not this
generation's, so a shared base service cannot stand in for weights a run below
is training. `check_driver` asks only that a holder exist: this run's own
service, or one a layer above declared for it.

#### Lifetime

The holder releases its service last. A run's teardown closes the evaluation
that owns its child-run service first, and that service stops the children and
waits out one already in its own finalization; both endings go through it, an
operator's finish and an operator's stop. An ordering is not an invariant, so
the release also looks: a consumer still holding served children is closed, by
that same call, and the child ids are recorded as
`shared_service_served_runs_still_running`. The card is freed either way — a
deployment held for nobody is the cost this feature exists to remove.

A teardown does not signal a served child that is already in its own
finalization -- signalling it there discards work the run has been charged for
-- so the release waits that child out. The shared card is therefore held until
the **last served run finishes**, not until the holder's attempts end, and that
tail is the held-out evaluation: the part of a run where requests are most
likely to stop. Anyone measuring the longest no-request gap on a shared card
has to measure to the lease's release, not to the holder's last attempt.

If the holder's process goes away, the runs it serves end with it: every child
already watches its parent and stops when it loses it, which with a shared
service is the difference between a stopped run and a run putting questions to
a dead endpoint.

A served run can also ask the endpoint what it says it serves. The liveness
dial reads the model listing and refuses when the model the offer named is not
in it -- the endpoint having been pointed at something else since the offer was
made, which is the one kind of staleness a relayed reading cannot show. Only a
positive mismatch refuses: a listing that cannot be parsed is not a
disagreement, and this is not a dependency on any engine's listing shape. It
says nothing about weight directories.

**Sharing one service and reloading it in place are exclusive for now.** An
offer carries the holder's reading at one instant, and a service reloaded in
place serves something else afterwards. Two refusals hold that line. A start
made while the live service no longer serves what the offer says is refused by
name instead of being handed an offer that has gone stale, so an in-run reload
has to re-make the offer and re-compare before the service can be handed on
again. And the runs already being served cannot notice a reload at all, so a
reload must first ask whether the service is held for anyone:
`refuse_reload_while_serving` is that question, and a guard fails if a reload
lands in `multivac_rsi.driver_services` without calling it. No managed service
has a reload today; this is what it will have to do when one does.

`max_concurrent_requests` is how many requests this service answers at once,
and it defaults to 1. **It is one number shared by everything the run points at
this service**: the Agent, the Agent of a layer below that shares the service
(acceptance rows 5 and 6 serve one 27B to both layers), and every evaluated
session of a harness evaluation that runs on the run's own Driver. It is not a
number each of them gets. Raising it is a decision to take together with the
evaluated sessions' deadlines (`evaluation.options.session.session_timeout_s`
and `split_session_timeout_s`): more requests at once is more throughput and a
slower reply to each one, so a limit raised alone can push a session that used
to finish past a deadline that did not move. Two further limits sit behind it
and are not raised by it — the serving library's own (`--max-num-seqs` for
vLLM, `--max-running-requests` for SGLang: a server started with one running
sequence stays serial whatever this says), and the token budget's, since
requests whose bytes are identical are serialized on their shared ledger `ref`
however high this is set. Of the two, only the first is something a shipped
configuration has to be checked for, and today none of them trips it: of the 17
examples that carry a `driver_service` block, 16 are `managed-vllm` and pin no
`--max-num-seqs`, and the one that pins a running-sequence limit is an SGLang
*configuration fragment*, not a run configuration. So raising this key on them
takes effect without touching a second file — but the example above does pin
`--max-num-seqs`, and a configuration copied from it would keep its server
serial whatever this key says. Read your own `server_args` before you conclude
that a raised limit did nothing.

`request_queue_wait_s` is how long a request may wait for one of those slots
before it is refused, and it defaults to 600 s. A request that is waiting has
sent nothing and reserved nothing: the wait is in front of both the token
reservation and the upstream call, so a queued request costs time and no
tokens. When the bound passes, the service answers `429
driver_service_busy` with a `Retry-After` — deliberately not `409`, because the
service is working and the same request a little later is likely to be
answered.

**A 429 at the bound is not a promise that the request will be retried.**
Whether it comes back at all is the client's own policy, and the clients differ:
the in-tree driver retries four times with a capped delay and gives up when a
`Retry-After` exceeds that cap, while a harness client has its own list of
retryable statuses and its own attempt count. On the shared-file bridge there is
no `Retry-After` at all — that envelope carries a status and a code and has no
headers — so there the wait between attempts is entirely the consumer's.
Treat the refusal as a request that was *not served*, and size
`max_concurrent_requests` so that reaching the bound is rare, rather than
relying on a retry to repair it.

The four numbers a serving actually ran under — `max_concurrent_requests`,
`request_queue_wait_s`, and the client's `retry_attempts` and
`retry_max_delay_s` — are written into the service receipt as `service_limits`,
so what a finished run was configured with does not have to be re-derived from
"the default, and nothing overrode it". `python` is the interpreter inside the image the platform uses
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
`multivac_rsi.driver_services.reviewed_bounds`, where its docstring and its error
messages say what it really does, and `multivac_rsi.driver_services.vllm_bounds`
remains as the import path the entry point names.

The name itself was left alone. A neutral synonym, `reviewed-context-bound`,
was registered alongside it and then removed: `tests/test_plugin_selection.py`
refuses a registered name that no shipped configuration selects, and a synonym
for an already-selected plugin is exactly that, while renaming outright would
break every configuration that selects the old name. One bound, one registered
name, a neutral module, and this paragraph instead of a second entry point.

Two receipt schemas are accepted. `multivac_rsi.vllm_context_bound.v1` is what
`managed-vllm` has always written and still writes: a receipt is evidence an
operator may already have reviewed and stored, so its bytes are left alone.
`multivac_rsi.reviewed_context_bound.v1` is the neutral name an implementation added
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

Both gates were re-measured on 2026-11-04 rather than carried over. The first
holds: six image descriptors in `examples/framework_images/` are `prebuilt`
with a digest — browsergym, deepspeed, ollama, tgi, three_frameworks and vllm —
`examples/framework_images/resolve_sglang.json` is a resolve descriptor that
produces a lock and a wheelhouse rather than a pushed image, and the three
`infer` images in `docs/evidence/2026-10-31-framework-images-pushed.json` are
llama_cpp, mlx_lm and ollama. None of them carries SGLang, so `image` still has
no honest value and `managed-sglang` cannot start. That gate is an image build
and push, not a code change here.

What was re-verified is everything the registration itself rests on, read out
of the locked 0.5.6 in `adapter-venvs/sglang` rather than out of the record:
`launch_server.py` is there; all eight flags the implementation names
(`--model-path`, `--context-length`, `--served-model-name`, `--port`, `--host`,
`--allow-auto-truncate`, `--api-key`, `--tokenizer-path`) each appear in
`srt/server_args.py`; `allow_auto_truncate` is still `bool = False`;
`TokenizeRequest` still carries `prompt: Union[str, List[str]]` and no
`messages`; the over-context branch is still gated on `allow_auto_truncate` in
`srt/managers/tokenizer_manager.py` and `srt/entrypoints/openai/serving_base.py`
still answers `status_code=400`. `managed-sglang` resolves to
`multivac_rsi.driver_services.sglang:ManagedSglangService`, constructs, and builds
its argv — measured, not read.

One thing the earlier record did not mention, found while re-reading
`srt/entrypoints/http_server.py`: `/v1/models` can emit a model card with
`max_model_len=None`. It does so only for loaded LoRA adapters, whose card
carries the adapter's own name as `id`, and `endpoint_serves` matches on
`id == driver.model`, so the base model's card — which carries
`model_config.context_len` — is the one the readiness check reads. No defect,
but the reason it is safe is the `id` match and not the field.

The attempt to close the second gate cheaply failed again, differently.
Importing SGLang on the control host with the venv's own interpreter
(`adapter-venvs/sglang/bin/python`) reports `No module named 'sglang'`, although
`lib/python3.12/site-packages/sglang` and its `0.5.6.dist-info` are both there:
that interpreter does not find its own site-packages on this host. The earlier
record's failure was `ModuleNotFoundError: No module named 'pybase64'` from a
different entry. Either way SGLang's own `prepare_server_args` could not be
handed the argv, so the flags are still verified by reading the pinned source
and not by its parser.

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
