# Splitting the managed model service from vLLM

2026-11-04, on `release/r1-unified-20261103` at `2007b10e`.

## What was wrong

`rsiplat.driver_services` had exactly one entry, `managed-vllm`, and the module
behind it was both the contract and the implementation. Reading it, there was
no way to tell which parts a second serving library would have to agree with:

* the constructor everyone read as the general interface carried `server_args`
  and `tool_parser`, and nothing else in the group to disagree with them;
* the lease was welded to `gpu=1`, so a serving library that runs on CPU could
  not be expressed at all;
* the weights location was required to be a directory, which is an HF-layout
  assumption, not a contract one;
* the readiness check read `max_model_len` out of `/v1/models`, which is not an
  OpenAI field;
* the receipt was written under `rsiplat.vllm_context_bound.v1`;
* the Host entry point it called was named `launch_vllm_serve`, although its
  body backgrounds whatever argv it is given;
* and the bounds plugin was registered as `vllm-reviewed-context` and lived at
  `rsiplat.driver_services.vllm_bounds`, although nothing it checks is vLLM's.

Measured at `2007b10e`, before the change: the group registered
`['managed-vllm']`; the only managed-service constructor took `server_args` and
`tool_parser` and no `gpu`; the shared module mentioned the library eight
times.

## What was done

`rsiplat.driver_services.contract.ManagedModelService` is now the contract and
holds the whole of `prepare`: the DEPLOY lease, the weights transfer to
`/job/model`, the staged platform runtime, the address observation, the
readiness wait, the process-identity observation and binding, the staged
request-bound probe, the three fixed one-token settled requests, the receipt,
and the journal event. It takes exactly the contract's inputs — a weights
location, a pinned image, a resource declaration (`gpu`/`cpu`/`mem_gb`), the
endpoint bounds (`context`/`output_allowance`), the lifetime
(`ttl_s`/`ready_timeout_s`), `port`, `identity_profile`, `environment`, and the
`python` the platform runs its own probes with. `gpu` defaults to 1 and may be
0.

An implementation supplies `server_argv`, `endpoint_serves`,
`bound_probe_source`, a receipt schema, an evidence kind, and its own
constructor keywords in full. `ManagedVllmService` is now one of those, with
`server_args`, `tool_parser`, the vLLM flag spellings, the `max_model_len`
listing check and the `rsiplat.vllm_context_bound.v1` schema inside it.

`Host.launch_model_service` is the neutral name for what `launch_vllm_serve`
did; the old name delegates to it and the three existing callers are untouched.
`rsiplat.serve.serve_pid_path(port)` is the neutral name for the PID-file
convention. The filename keeps its `vllm-serve-` prefix deliberately: three
callers and the deployments they have already started read that exact path, so
renaming it would change observable behaviour for nothing.

## The bounds decision

`vllm-reviewed-context` stays in `rsiplat.driver_bounds`, because what it
checks never was tied to one implementation: it validates a receipt for a
reviewed single-sequence OpenAI-compatible chat endpoint and admits the subset
of the chat API that receipt covers. What was wrong was only the name and the
module path implying otherwise. So the code moved to
`rsiplat.driver_services.reviewed_bounds` and `vllm_bounds` remains as the
import path the entry point names.

The registered name was left exactly as it was, and that was a reversal. A
neutral synonym `reviewed-context-bound` was registered for the same `create`
first; the full suite then failed
`tests/test_plugin_selection.py::test_nothing_registered_is_unselected`, which
refuses a registered name no shipped configuration selects. A synonym for an
already-selected plugin can never be selected by anything without changing the
configurations that select the original, so it was withdrawn. Renaming outright
was never open: committed configurations select the old name. One bound, one
registered name, a neutral module, and a paragraph in
`docs/MANAGED_DRIVER_SERVICES.md` instead of a second entry point.

A consequence to note: a `managed-sglang` run selects `vllm-reviewed-context`
and that plugin validates a receipt whose schema says nothing about vLLM. The
mismatch is in the name only.

The plugin now accepts two receipt schemas.
`rsiplat.vllm_context_bound.v1` is what `managed-vllm` has always written and
still writes — a receipt is evidence an operator may already have reviewed and
stored, so its bytes were left alone — and
`rsiplat.reviewed_context_bound.v1` is the neutral name a later
implementation writes. Its three error messages that said "vLLM" now describe
the reviewed contract instead; no working configuration ever sees them and no
test matched them.

## The second implementation

`managed-sglang` (`rsiplat.driver_services.sglang:ManagedSglangService`), with
`sglang_bound_probe.py` beside it. SGLang was chosen over the other adapted
inference libraries in `docs/LIBRARY_SUPPORT.md` because it is the only one
that is both already adapted here *and* has a real OpenAI-compatible server,
and because its server surface could be verified without a GPU.

Every flag and response field it depends on was read out of the SGLang release
this project has locked, 0.5.6, which is on this cluster at
`adapter-venvs/sglang` from the batch adapter's smoke run:

| what | where it was read |
| --- | --- |
| `python -m sglang.launch_server` | `sglang/launch_server.py` |
| `--model-path`, `--context-length`, `--host`, `--port`, `--served-model-name` | `sglang/srt/server_args.py` lines 2051, 2118, 2158, 2164, 2665 |
| `/v1/models` → `ModelCard(id=served_model_name, max_model_len=model_config.context_len)` | `sglang/srt/entrypoints/http_server.py:1203`, `.../openai/protocol.py:53` |
| `POST /tokenize` takes `{model, prompt}` (a string, not `messages`) and answers `{tokens, count, max_model_len}` | `.../openai/protocol.py:869` and `:880`; route at `http_server.py:1155` |
| an input at or over the context raises `ValueError` unless `allow_auto_truncate` | `sglang/srt/managers/tokenizer_manager.py:742` |
| `allow_auto_truncate` defaults to `False` and is `--allow-auto-truncate` | `server_args.py:525` and `:3626` |
| a `ValueError` becomes HTTP 400 | `.../openai/serving_base.py:119` |

That last pair is what makes the contract's prompt bound real on SGLang, so
`--allow-auto-truncate` is reserved and the probe additionally refuses to
accept evidence if it finds the flag on the running server's own command line.
The probe differs from vLLM's in two ways, both SGLang's rather than a
preference: `/tokenize` takes a prompt string, so the count is the raw text's
and not the chat-rendered prompt's (a chat template only adds tokens, so a raw
count over the context proves the chat form is over it too, which is all the
negative test needs); and the code that enforces the bound is not under
`entrypoints/openai` as it is in vLLM, so the source evidence is collected from
`srt/managers` as well.

### What has not happened

This server has never been launched here, and the record should say so rather
than imply a run. Two gates:

1. **No digest-pinned image carries SGLang.** The contract requires
   `image` to be digest-pinned, and the batch adapter's GPU run got SGLang from
   a venv bind-mounted off shared storage (`platform_mount_dir:
   "adapter-venvs"` in `artifacts/adapter-smoke/sglang.json`), not from an
   image layer. SGLang's lock also replaces the GPU base's torch 2.10.0+cu130
   with its own 2.9.1+cu128, so it needs a layer of its own rather than a
   shared one. That is the image-push lane.
2. **The HTTP path is unobserved here.** The readiness listing, the `/tokenize`
   count and the 400 on an over-context chat request have been read in the
   pinned source, not seen on a socket. SGLang 0.5.6 has produced real results
   on this cluster — a 14B Qwen3 checkpoint at 453.9 output tokens/s on one
   H200, and the batch adapter end to end through the real platform path — but
   both used the in-process `Engine`.

The attempt to close gate 2 cheaply failed and is worth recording: the venv is
`--system-site-packages` and was built inside the GPU image, so importing
`sglang` on the control host stops at `ModuleNotFoundError: No module named
'pybase64'`. Its argv therefore could not be handed to SGLang's own
`prepare_server_args` for a parser-level check; the flags were verified by
reading `server_args.py` instead.

The same test caught the service registration itself, which is the more useful
finding: `managed-sglang` was registered with no shipped configuration naming
it, and this repository treats that as silence rather than as a registration.
So `examples/config_fragments/driver_service_managed_sglang.json` was added. A
fragment patches one dimension, which is what a `driver_service` selection is,
and nothing loads it, so it is the right shape for a configuration whose image
does not exist yet. Its options are real -- the context, the allowances, the
resources, and `--mem-fraction-static` and `--max-running-requests`, both
checked against `server_args.py` lines 2290 and 2296 -- and its `image` is an
explicit `REPLACE_WITH_SGLANG_IMAGE_DIGEST`, following the
`REPLACE_WITH_IEA37_DIGEST` convention already in the tests. Putting a real
digest there would have been the placeholder this work was told not to write:
no pushed image carries SGLang.

`docs/LIBRARY_SUPPORT.md`'s `sglang` row carries both gates. The row stays
`smoke_verified` and keeps naming the batch adapter as its entry point: the
status is about the library, one entry holds one entry point, and the managed
service is a second adapter for the same library rather than a second library.

## Proof

* Both committed managed-Driver configurations
  (`examples/run_configs/self_weights_gpqa.json` and `…_chain.json`) were
  resolved, not read: `managed-vllm` still resolves to
  `rsiplat.driver_services.vllm:ManagedVllmService`, every option they name is
  still a parameter it has, and `vllm-reviewed-context` still resolves.
  `tests/test_model_service_contract.py` keeps that true.
* The contract's constructor takes exactly the fourteen contract options and
  none of `server_args`, `tool_parser`, `engine_args`, `tensor_parallel_size`,
  `gpu_memory_utilization`, `backend`, `n_ctx`, `model_path`; the contract's
  source contains no serving library's name at all.
* The contract's whole body is driven once by an implementation that is
  neither shipped one and does not exist as a library — it reports its context
  window as `window`, not `max_model_len`, so the readiness hook is really
  being asked.
* `managed-sglang` is selectable by changing one string in the committed
  example and nothing else; no module under `src/` imports
  `driver_services.sglang` or names `managed-sglang`.
* The vLLM argv and receipt schema are pinned byte for byte in a test, so the
  split stays invisible to a configuration that already works.

Run against `2007b10e` with only the new test file added, every case fails at
collection: `rsiplat.driver_services.contract` does not exist there. Measured
there directly, the group registered `['managed-vllm']` and nothing else.

## Two harness traps that look like regressions

`tests/test_child_runs.py`'s `test_child_control_serves_status_and_live_trace`
and `test_layer_control_grants_and_tunnels_to_its_units` failed here with
`child_control.parent_pid must be a process id` (`src/rsiplat/child_runs.py`
line 108). Neither is a defect in this change: both pass in isolation and both
pass at `2007b10e`. The same pair, with the same message, has been read as a
merge regression on the release line before, so the mechanism is worth writing
down once.

**How pytest was launched.** Those tests pass `os.getppid()` as
`parent_pid`, and `child_runs.py` refuses a `parent_pid` below 2. The run that
failed here had been started with `nohup env ... python3 -m pytest &` over ssh;
`env` execs into python, so python itself was the backgrounded process, and
when the ssh shell exited it was reparented to init. The failing log prints the
value: `'parent_pid': 1`. No path length can change `os.getppid()`, so for
these two tests this is the whole cause. Launch the suite with a live parent --
`nohup bash -c 'python3 -m pytest ...' &`, without `exec` -- or in the
foreground.

**Where basetemp and TMPDIR point.** Separately, a long basetemp really does
break unrelated-looking tests, by pushing a gate socket past the 108-byte
`AF_UNIX` limit at `srv.bind()` in `src/rsiplat/agent_gate.py`. It is not the
cause of the two above -- `_socket_folder()` derives from `TMPDIR` rather than
from basetemp, and it already falls back to a short directory when
`len(folder/'control.sock') > 100` -- but the hazard is real for the gate, and
the number of tests it takes down varies by file. So keep both short and off
the shared volume: this work used `--basetemp=/data/account/r8bt` with
`TMPDIR=/data/account/r8tp` as a sibling, never inside basetemp, since
pytest wipes basetemp at startup. `/data` is a separate 400 GB disk with ~207
million free inodes, which also avoids `/tmp`, that being a small tmpfs at 97%
of its inodes. Before reporting any failure as a regression, re-run it under a
short basetemp.
