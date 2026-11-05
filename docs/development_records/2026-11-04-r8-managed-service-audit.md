# Closing R8: the prohibitions, the residual vLLM spellings, and the one gate

2026-11-04, on `release/r1-unified-20261103` at `6b444252`. The split itself was
done on 2026-11-04 at `2007b10e`
(`docs/development_records/2026-11-04-model-service-contract.md`); this is the
audit that closes the item, and it changed one test file and two documents.

## What the criterion already had

Measured at `6b444252`, not read:

* `rsiplat.driver_services` registers `managed-sglang` and `managed-vllm`, and
  both resolve — `rsiplat.driver_services.sglang:ManagedSglangService` and
  `rsiplat.driver_services.vllm:ManagedVllmService`.
* The contract's constructor takes exactly fourteen parameters and not one of
  them is a serving library's: `image`, `model_source`, `runtime_source_root`,
  `context`, `output_allowance`, `ttl_s`, `ready_timeout_s`, `gpu`, `cpu`,
  `mem_gb`, `python`, `port`, `identity_profile`, `environment`. `server_args`
  is on both implementations and `tool_parser` only on `managed-vllm`; neither
  is on the contract.
* Each implementation overrides exactly `__init__`, `server_argv`,
  `endpoint_serves` and `bound_probe_source`, and neither overrides `prepare`,
  `close` or `served_model`.
* `managed-sglang` builds `env PYTHONPATH=… /usr/bin/python3.12 -m
  sglang.launch_server --model-path /job/model --served-model-name served
  --host 0.0.0.0 --port 8000 --context-length 4096`, and its probe file exists.

So the general contract, the vLLM-parameter split and the second registration
were already in place. What was not in place was any hold on the prohibitions.

## Which prohibitions were enforced, and which were prose

This is the part the checklist line is strongest about and the repository was
weakest on, so it is worth stating by mechanism.

**Enforced on the result.** "Cannot hand research policy back":
`prepare_managed_driver` requires `prepare` to return exactly `base_url`,
`service_binding` and `bounds_options` and applies only the endpoint, so the
model, the allowance, the timeouts, the harness and the task policy survive the
service untouched. `tests/test_managed_driver.py` already held this, including a
service that returns a prompt.

**Enforced by withholding the handle, but held by nothing.** "Does not train,
does not evaluate, does not select candidates". The mechanism is real and it is
the only one there is: `server_argv`, `endpoint_serves` and
`bound_probe_source` are the whole of what an implementation contributes, and
none of them receives a Host, a Compute client or the budget. It matters that
this is the mechanism, because `Host.host_compute` is documented as the
"ungated client" — nothing in the device layer would refuse a managed service a
TRAIN lease if it had the client. So the guarantee is the signature, and before
this change no test read those signatures or checked that an implementation had
not brought its own `prepare`.

**Not enforced at all**, now written down in
`docs/MANAGED_DRIVER_SERVICES.md`: `close(host)` may be overridden by design,
and nothing at runtime requires a registered `driver_service` to be a
`ManagedModelService` — `_load_configured_factory` loads whatever the entry
point names and `prepare_managed_driver` duck-types `prepare` and `close`.
Tightening the launch path to refuse a non-contract `prepare` was considered
and rejected: it would make the result-shape check above unreachable, and that
check is the defence against an untrusted plugin, which is the case worth
defending. Both residuals are stated instead of being quietly closed.

## What was done

Four cases in `tests/test_model_service_contract.py`:

* the three hooks' parameter sets, pinned exactly, so widening one to carry a
  Host fails;
* no registered implementation replaces `prepare` or `served_model`
  (parametrised over the group, so a third is covered the day it is added);
* one pass of the contract's whole body against a Host wrapper that raises on
  any of twelve training / evaluation / candidate-selection handles, asserting
  along the way that the single lease is DEPLOY with the declared ttl as its
  timeout and that the three fixed requests each ask for one token.

The guard was shown to be non-vacuous rather than assumed to be: with
`host.bind_training_action(None)` injected after `self.compute=host.host_compute()`
in `contract.py`, that case fails with
`AssertionError: the managed model service reached host.bind_training_action`;
`contract.py` was then restored and compared byte for byte (16764 bytes) and
`git status` reports it unchanged.

`tests/test_model_service_contract.py` went from 16 cases to 20, all passing in
4.13s.

## The residual vLLM spellings, and why they stay

The contract's source contains no serving library's name — but two
vLLM-derived spellings are still on the contract path, both deliberate, and the
audit should name them rather than let the zero-mentions check imply there are
none:

* the receipt key **`max_model_len`**, which the contract writes for every
  implementation. It is read at `reviewed_bounds.py:54` and is shared by both
  accepted schemas. Renaming it would invalidate receipts an operator may have
  already reviewed and stored.
* **`serve_pid_path(port)` → `/tmp/vllm-serve-<port>.pid`**, which the contract
  hands every implementation's probe. The earlier record kept the prefix on
  purpose: three callers and the deployments they have already started read that
  exact path.

Neither is a parameter and neither belongs inside `managed-vllm`; they are
names the platform froze while vLLM was the only implementation.

## Why the alternative is still SGLang, and what it is still gated on

Five inference libraries are adapted here —
`vllm_batch`, `sglang`, `lmdeploy`, `mlx_lm`, `tgi`, all registered in
`inference_runtime.default_inference_registry`. SGLang remains the only one of
them that is both adapted *and* has an OpenAI-compatible HTTP server whose
model listing carries the context the contract must confirm. That last clause
is the real filter and it is a property of the contract:
`endpoint_serves(models, driver)` is handed the `/v1/models` listing and
nothing else, and the context window is not an OpenAI field. An implementation
whose server does not put it on the model card could not confirm the bound at
all, and would have to answer `True` and make the readiness check a false
claim.

That is why the libraries with a **pushed** digest-pinned `infer` image —
llama_cpp, mlx_lm and ollama, per
`docs/evidence/2026-10-31-framework-images-pushed.json` — were not registered
instead. Their obstacle is not the image lane that blocks SGLang; it is this
contract-side one, and nobody here has observed what any of their listings
returns. Registering one of them on the strength of what their servers are
generally believed to answer would be exactly the placeholder this item says
not to write.

So `managed-sglang` stays the registered alternative. It resolves, constructs
and builds its argv, and the whole of what it depends on was re-read out of the
locked 0.5.6 rather than out of the earlier record; the re-measurement, the
one new finding about the LoRA model card, and the still-open image gate are in
`docs/MANAGED_DRIVER_SERVICES.md`.

## What was not done

* **No launch.** Neither implementation has ever been started on this cluster.
  Closing that for SGLang needs an image that carries it, built from the
  committed lock and pushed by digest — SGLang's lock replaces the GPU base's
  torch 2.10.0+cu130 with 2.9.1+cu128, so it needs its own layer — and then a
  GPU lease. Nothing here substitutes for that, and no GPU work was started.
* **No parser-level check of the SGLang argv.** It could not be done: the
  venv's own interpreter cannot import its own `sglang`, so
  `prepare_server_args` could not be handed the argv.
* **No third implementation**, for the reason above.
* **No change to `endpoint_serves`.** Passing it the means to read its own
  endpoint would let a server that keeps its context somewhere other than the
  model card confirm the bound, and that is what currently narrows the contract
  to two libraries. It is a contract signature change affecting both
  implementations and no library here needs it yet, so it is named as the
  limitation and left alone.
* **No runtime membership check on the group**, and no change to
  `prepare_managed_driver`, for the reason in the prohibitions section above.
