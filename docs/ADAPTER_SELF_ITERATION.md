# Adapter self-iteration: a fixed base model, a LoRA generation

A `driver_weights` self-iteration run iterates the weights that drive its own
Agent. `self_iteration.weights.form` says what those weights are:

| form | a generation is | the generation artifact is |
|---|---|---|
| `full` (default) | a whole checkpoint | a whole checkpoint |
| `adapter` | a fixed **base** model plus a **LoRA adapter** | the adapter alone |

The adapter form exists because a base model of tens of gigabytes must not be
copied, hashed or stored once per generation. In it:

* the base is named once and never moves. The generation record identifies it
  by its publisher's **revision**, not by a digest of its own bytes;
* the generation artifact is `adapter_config.json` plus
  `adapter_model.safetensors` (PEFT also writes `.bin`) and whatever tokenizer
  or bookkeeping files the training library saved beside them. An artifact that
  carries full or merged weights — `model*.safetensors`,
  `pytorch_model*.bin`, an index file, a `.gguf` — is **refused**, not stored;
* the managed Driver serves base **with** adapter under one served model name,
  so generation k+1's Agent requests reach generation k's adapter without the
  Agent being reconfigured;
* generation k+1 continues training from generation k's adapter by default.

## The run-config surface

```json
"self_iteration": {
  "subject": "driver_weights",
  "weights": {"form": "adapter", "lineage": "continue", "max_adapter_bytes": 8589934592},
  "initial": {
    "base": {"path": "{site:base_model_qwen3_8_27b}", "revision": "1d4bf0f2...", "sha256": "8bcbfaff..."},
    "adapter": {"path": "adapters/warm_start", "sha256": "..."}
  },
  "promotion": {"mode": "always"},
  "generations": 2
}
```

* `weights.form` — `full` or `adapter`. An `adapter` form belongs to
  `driver_weights`; a `harness` run has no weights form.
* `weights.lineage` — `continue` (the default: generation k+1 trains from
  generation k's adapter) or `restart` (every generation trains from the bare
  base, and an adapter is still served).
* `weights.max_adapter_bytes` — the ceiling for one adapter artifact
  (default 8 GiB).
* `initial.base.path` — a directory of **real files**, named through a site
  value (this deployment calls the Qwen3.8-27B one `base_model_qwen3_8_27b`). A Hugging Face cache
  snapshot is a tree of symlinks into `../../blobs`, and the platform refuses
  links in a training input, so a cached model is materialized once (`cp -rL`)
  into the deployment's own assets and named through a `{site:...}` value.
* `initial.base.revision` — required, and recorded. When the path contains the
  revision as a component (an HF snapshot directory), the lineage says
  `revision_source: path`; otherwise `declared`.
* `initial.base.sha256` — optional and **declared, never computed here**. State
  it when something downstream needs it: the training service verifies its own
  model input by digest, so `training.model.sha256` is written as
  `{self_base_sha256}`.
* `initial.adapter` — optional: a chain that starts warm, from an adapter it
  was given. Generation 0 normally has none.

### Placeholders

| placeholder | generation 0 | generation k+1 |
|---|---|---|
| `{self_base}` | the base path | the same base path |
| `{self_base_revision}` | the revision | the same |
| `{self_base_sha256}` | the declared digest, or `""` | the same |
| `{self_adapter}` | `""` | the promoted adapter's path |
| `{self_adapter_sha256}` | `""` | its digest |
| `{self_parent_adapter_sha256}` | `""` | the adapter *that* one was trained from |
| `{self_training_adapter}` | `""` | the adapter training continues from (`""` under `lineage: restart`) |
| `{self_training_adapter_sha256}` | `""` | its digest |
| `{self_adapter_input}` | `""` | `{input:self_adapter}` |

One run configuration serves every generation of a chain, so generation 0's
absences have to be expressible. Two conventions do that, and both are checked:

* a **training asset** whose `path` and `sha256` are both `""` is absent —
  nothing is transferred and no input is bound;
* a training library's "continue from this adapter" field that is `""` is
  dropped from the recipe, and the run trains from the bare base.

### The managed Driver

```json
"driver_service": {
  "plugin": "managed-vllm",
  "options": {
    "model_source": "{self_base}",
    "adapter_source": "{self_adapter}",
    "context": 32768, "output_allowance": 8192, "gpu": 1, "cpu": 8, "mem_gb": 128
  }
}
```

`adapter_source` is the contract's, not vLLM's: any serving library with LoRA
takes an adapter beside its weights, and `ManagedModelService` transfers it to
`/job/adapter` and hands it to `server_argv`. What the flags are called is the
library's. vLLM is served as:

```
--model /job/model --served-model-name <driver.model>-base \
--enable-lora --lora-modules <driver.model>=/job/adapter --max-lora-rank <rank>
```

so **`agent.driver.model` is the stable name across generations** — in
generation 0 it is the base's own card, and from generation 1 it is the adapter
module over the same base. The rank comes from the adapter's
`adapter_config.json`, rounded up to a rank vLLM allocates slots for. Server
args cannot override any of the three LoRA flags.

#### When the serving library cannot apply the adapter

A LoRA-capable server is the normal way to serve a generation, and it is what
`adapter_serving: "native"` — the default — asks for. Some images cannot do it
for some architectures: this deployment's older inference image dies in vLLM's
*own* dummy-LoRA warm-up on a `qwen3_5` base, before any request reaches it,
whatever the adapter's shape (see above; the mirrored vLLM 0.32.0 image does
not). Moving to an image that has the support is the better answer, and is a
change of one site value — this mode is for a deployment that cannot.

`adapter_serving: "merge_on_serve"` serves the same weights without the
library's LoRA at all: the deployment merges base and adapter in its own
scratch (`/job/merged_model`), serves the merged tree under the same served
model name, and keeps nothing. The generation still stores the adapter alone,
the receipt and the journal record which way it was served, and the merged
tree goes with the lease.

```json
"driver_service": {
  "plugin": "managed-vllm",
  "options": {
    "model_source": "{self_base}",
    "adapter_source": "{self_adapter}",
    "base_revision": "{self_base_revision}",
    "adapter_serving": "native",
    "native_adapter_unsupported_architectures": ["Qwen3_5ForConditionalGeneration"],
    "mem_gb": 192
  }
}
```

* `adapter_serving` — `native` (default) or `merge_on_serve`.
* `native_adapter_unsupported_architectures` — a **capability declaration
  about the image**, by architecture name. Whoever pinned the image states
  which architectures its library cannot apply an adapter to; a generation
  whose base matches is merged instead, and the receipt's reason says
  `declared_unsupported:<name>`. The platform recognises no model: it matches
  this list against the base's own `model_type` and `architectures` (and the
  same two inside `text_config`, for a multimodal checkpoint). Nothing in the
  platform names a model, so moving to an image that *does* support the
  architecture is a one-line change in the deployment's configuration.
* `base_revision` — recorded in the receipt beside the adapter's digest and
  the merged tree's, so a reader of a merged generation can see exactly which
  base those weights were. Write it as `{self_base_revision}`.

A merge is the most expensive thing in the deployment: it loads the base on the
CPU, applies the adapter and writes a second copy of the weights. For a 27B
base that is roughly 54 GiB of RAM and a second 52 GiB inside the deployment's
own filesystem, so a `merge_on_serve` deployment asks for more `mem_gb` than a
native one, needs a backend whose units have the room, and needs a
`ready_timeout_s` that covers the merge as well as the load. The
receipt records the merged tree's digest, `merged_weight_dir` and
`merged_tree_persisted: false`.

What `merge_on_serve` does not change: the served model name, the context
bound and its proof, the storage contract (adapters only), the lineage, or the
promotion refusal — a run still cannot *promote* merged weights, and the
merged tree is never an artifact.

### The serving image

A serving library has to be able to parse the base model before any of this
matters. The vLLM in this deployment's inference image ships its own
`qwen3_5` config classes, written against an older transformers, and every
`qwen3_5` checkpoint died in config parsing -- with or without LoRA -- on
`TypeError: unsupported operand type(s) for |: 'list' and 'set'`.
`docker/vllm-qwen3-5/` is that one value changed to a set, as a build over the
pinned base: the patch step fails the build if the text it expects is not there
exactly once, it drops the hash-unchecked bytecode beside the file (without
which the patched source is never loaded), and the last step constructs the
config class. The built image is pinned by digest as the site value
`gpu_base_qwen3_5`, and `docs/evidence/2026-11-16-vllm-qwen3-5-image.json` is
its receipt.

**That image parses the checkpoint; it does not make LoRA work on this
architecture.** vLLM's own dummy-LoRA warm-up fails at engine start-up, before
any request, in `vllm/lora/layers/column_parallel_linear.py set_lora`
(`for i in range(self.n_slices)` -> `IndexError`), with an adapter over
`q_proj,v_proj` and equally with one over `q_proj,k_proj,v_proj`; vLLM warns
that it supports LoRA only on the language model of this architecture. The
crash is upstream issue #36372 -- the fused QKV mapping on a model whose query
and key/value head counts differ -- fixed in March 2026, long after the build
in that image.

**So serve this base from a vLLM that has the fix.** The upstream release image
`vllm/vllm-openai:v0.32.0` is mirrored into the internal registry and pinned by
digest as the site value **`gpu_vllm_qwen3_5_lora`** (vLLM 0.32.0, torch
2.13.0+cu130, transformers 5.19.0). It needs no patch at all -- the rope-config
`TypeError` is gone too -- and on one H200 it serves the 27B base *with* a
rank-8 adapter under exactly the argv this platform assembles:

```
--model <base> --served-model-name rsi-driver-base --max-model-len 32768 \
  --enable-lora --lora-modules rsi-driver=<adapter> --max-lora-rank 8
```

`/v1/models` then lists `rsi-driver-base` (`max_model_len` 32768, `root` the
base) and `rsi-driver` (`root` the adapter), and both names answer completions;
peak GPU memory was 56,153 MiB.
`docs/evidence/2026-11-16-vllm-0-32-0-image.json` is the receipt, and
**this is the image an adapter chain on a `qwen3_5` base should name**.

A deployment that cannot move to such an image has the
`merge_on_serve` fallback below instead. Note that the merge runs in the
serving image, so that image needs `transformers` **and** `peft`; the mirrored
vLLM release image has no `peft`, and does not need it, because it applies the
adapter natively.

### Training

```json
"training": {
  "adapter_config": {"adapter": "llamafactory", "version": "0.9.3", "lease": {"gpu": 1, ...}},
  "model": {"path": "{self_base}", "sha256": "{self_base_sha256}"},
  "assets": {"self_adapter": {"path": "{self_adapter}", "sha256": "{self_adapter_sha256}"}},
  "recipe": {
    "stage": "sft", "finetuning_type": "lora",
    "adapter_name_or_path": "{self_adapter_input}",
    "lora_rank": 8, "lora_alpha": 16, "lora_target": "q_proj,v_proj",
    "create_new_adapter": false, "gradient_checkpointing": true, "bf16": true
  }
}
```

The asset name **`self_adapter`** is fixed: `{self_adapter_input}` expands to
`{input:self_adapter}`, which the training bootstrap rebinds to the real path
inside the unit. So the parent adapter travels as a digest-verified training
input like every other input, and a recipe may not point the field at a
filesystem path of its own.

`finetuning_type: lora` output is validated as a PEFT adapter, and a LoRA run
whose output also holds full weights is refused.

### Evaluation

A task evaluation that scores served weights needs the base too, because an
adapter alone is not a model. `rsibench-gpqa-weights` takes
`"adapter_base": "{self_base}"`: a candidate holding `adapter_config.json` and
no `config.json` is then served as base + adapter under the candidate's own
served name, and the base enters the evaluation fingerprint, because scoring an
adapter over a base is not the same measurement as scoring a checkpoint.

## Lineage and provenance

`control/self_iteration/lineage.json` carries the generation's `weights`
record: form, base (path, revision, declared digest, `revision_source`), the
adapter it serves, and `parent_adapter_sha256`. `promotion.json` adds, for a
promoted adapter:

```json
"adapter": {"rank": 8, "alpha": 16, "bytes": 23631240, "target_modules": [...]},
"provenance": {"base_revision": "...", "parent_adapter_sha256": "...",
               "training_job_id": "round-1", "training_recipe_sha256": "...",
               "recipe_policy_sha256": "...", "training_library": "llamafactory",
               "trained_from_adapter": "{input:self_adapter}", "lineage": "continue"}
```

The recipe digest is read from the training job the candidate's own provenance
names, so it is the recipe that really produced those weights rather than the
one the configuration authorized. The same fields are on the
`self_iteration_promotion` and `self_iteration_driver_attached` journal events,
and `control/self_iteration/chain.json` records the chain.

With `self_iteration.on_not_promoted: continue_from_incumbent` (after_final
promotion only) a generation whose adapter is not promoted does not end the
chain: the next generation is driven by the incumbent -- the last promoted
adapter, or the chain's starting adapter before any promotion -- and, under
`lineage: continue`, trains again from it. The rejected adapter is never served
or trained from, and nothing is copied: the incumbent's promoted artifact is
reused where it already is.

## Storage

A promoted generation artifact under `self_iteration/generation/` is protected
from a storage release: a later generation is driven by it. In the adapter form
that is the whole of what a generation keeps — megabytes, beside a base model
the run itself never copies.

What the run does copy is the Agent's own view of the base. The chain example
seeds it into the workspace so the Agent can look at the weights it iterates:

```json
{"from": "source:model", "to": "self/base", "generation": "base",
 "verify": "training_model", "materialize": "copy"}
```

`materialize` is `copy` by default, which costs the base once per generation:
5.03 GB in the MiniCPM chain, and about 52 GB per generation for a 27B base.
`materialize: "link"` hard-links the tree instead, so the seeded generation adds
no bytes at all; `verify: training_model` digests the same content either way.

A hard link is the *same inode*, and a write through it reaches every other
reference to those bytes — in this deployment one base blob in the artifact
store carries dozens of links, across runs — while `workspace.writable` lists
`self`. So linking is refused unless every file in the source tree is read-only
for everyone, and the refusal names the first file that is not. Making the
deployment's base asset read-only (`chmod -R a-w`) is the deployment's action,
not the platform's; until it is taken, a link seed is refused rather than
silently copied, because a silent copy is the 52 GB this setting exists to
avoid. Linking also requires the source and the workspace to share a
filesystem, and refuses a source tree that holds symlinks — a Hugging Face
snapshot directory is a symlink farm, and linking one would hide what it
points at.

## What a run configuration cannot do

* promote an artifact that holds full or merged weights (refused);
* serve an adapter generation with an external Driver (the generation's weights
  are served by the managed Driver service);
* continue a chain whose parent generation used the other weights form, or
  served another base or revision;
* change the adapter behind the served model name mid-generation.
