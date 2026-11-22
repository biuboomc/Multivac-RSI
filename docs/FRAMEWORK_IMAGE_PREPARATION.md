# Configured framework images

Status (2026-10-12): Host-side package resolution, offline image preparation, CLI smoke, and run binding are implemented. LlamaFactory and lm-evaluation-harness images were built and pushed by this path on control-host; a pinned existing vLLM image was probed by the same path. A tiny independent three-library checkpoint workflow passed. The configured Agent workflow and five research reproductions remain unverified.

The user selects a training, inference, or evaluation adapter in the run/task configuration. A separate Host-side preparation step installs that adapter's dependencies into its own runtime image. The Agent receives the configured `train`, `infer`, and `eval` operations; the Host keeps the builder, registry credentials, resource scheduler, and private evaluator image. Training and inference images may be made available as authorized execution environments. The fixed hidden evaluator remains Host-only.

The image preparation configuration is a JSON object with `schema_version: 1` and a nonempty `images` list. Each image entry contains:

| Field | Meaning |
| --- | --- |
| `role` | `train`, `infer`, or `heval` |
| `adapter` | The selected adapter ID; no benchmark name appears in the builder |
| `base_image` | An existing base pinned with `@sha256:` |
| `tag` | New writable registry repository and versioned tag |
| `requirements` | Relative path to a complete pip requirements lock; each line uses `name==version --hash=sha256:<wheel hash>` |
| `wheelhouse` | Relative directory containing only the locked wheels |
| `python` | Absolute interpreter path inside the base image |
| `version_package` | Installed distribution corresponding to adapter's `version` field |
| `packages` | Installed distribution versions to probe after the push |
| `remove_packages` | Optional conflicting distributions to uninstall in the derived image before installing the lock; recorded in the receipt |
| `smoke_command` | Optional argv beginning with the configured Python interpreter; failure prevents a prepared receipt |

An existing digest-pinned image can instead set `kind: "prebuilt"` with `role`, `adapter`, `image`, `python`, `version_package`, and `packages`. The same offline version probe produces a receipt without building or pushing. This supports user-provided images and avoids reinstalling an already compatible framework.

The Host can resolve a configured package version against an immutable base image before preparing the final image. `resolve` runs pip's dry-run in that base image, downloads/builds only the selected install set into a wheelhouse, and emits a complete hash lock. The resolver may use the configured package index; the final image build and version/CLI probes run without network. Example:

```bash
multivac-rsi-images resolve resolve-lm-eval.json --docker-command 'sudo -n docker' --site ~/.config/multivac-rsi/site.json
multivac-rsi-images prepare prepare.json prepared-images.json --docker-command 'sudo -n docker' --site ~/.config/multivac-rsi/site.json
```

A configuration names its registry as `{site:registry}` / `{site:user_images}` / `{site:project_images}`, the way a run config does, and `--site` binds a local site profile; the receipt pins the digest of the **unbound** file, so what is pinned is the portable configuration rather than one site's rendering of it. Without `--site` a placeholder is left as written, which a build will reject.

`resolve` is the only step that needs the network, so it is the only one with anything to say about getting out and about what it is allowed to take:

- **Egress.** `--site` supplies the deployment's `egress_proxy` and `no_proxy` to the resolution container. Without it, a site whose hosts only reach the internet through a proxy cannot resolve at all: the container times out on the index rather than failing with anything useful. An index reachable without the proxy belongs in the site's `no_proxy`. `prepare` is unaffected and stays `--network=none`.
- **`extra_index_urls`.** Further indexes to resolve from, for a distribution whose PyPI build is the wrong one. `guidellm` requires `torch`, and an endpoint-driving harness has no use for the CUDA wheel; the descriptor adds `https://download.pytorch.org/whl/cpu` and constrains `torch==2.9.1+cpu`. The extra index reaches both the dry-run and the pinned download, because the pinned download needs it too.
- **`constraints`.** A pip constraints file in the configuration directory, for holding a dependency back from a release that breaks the library asking for it. `ragas` 0.4.3 declares `langchain-community` with no upper bound; pip takes 0.4.2, which removed the chat model `ragas/llms/base.py` imports, and the install succeeds while `import ragas.evaluation` fails. `examples/framework_images/constraints_ragas.txt` holds it below 0.4. Every line must be a comment or one name and version specifier, and the constraints reach resolution only -- the pinned download resolves nothing, so it has nothing to constrain.

The resolution record names both, so a lock says what index and what held-back dependency produced it: `extra_index_urls`, `constraints_sha256`, `proxied_egress`.

`multivac-rsi-images report` and `multivac-rsi-images lock` are available when a user supplies their own pip report or wheelhouse. The first remote automatic resolution used `examples/framework_images/pjlab_lm_eval_resolve.json` and produced 18 pinned, hashed wheels in `source/runtime/framework_images/20261012/lm-eval-hf-auto/`.

`prepare` builds with `--network=none` and `pip --no-index --require-hashes`, probes versions and the configured CLI locally, then pushes the tag. It resolves the registry digest and repeats the probes against that exact digest without network. It writes `prepared-images.json` only after every selected image passes. The run configuration may set `framework_images` to this receipt file; `multivac-rsi-run` embeds the receipt in its frozen launch configuration and refuses an adapter whose image, interpreter, or version differs from the prepared image before allocating a research worker. The run's training/inference `adapter_config.lease.image` must use the returned digest. A prepared evaluator also requires `evaluator_runtime.execution.lease.image` to match, because this is the image used by the compute worker; its declared runtime image must match as well. Interpreter fields must match the probed path. Training's `dependencies` map declares the additionally probed packages.

Package resolution is automated against the selected base image. The user or environment provider still selects the base, package versions, index, and any incompatible optional packages to remove; specific model and GPU compatibility cannot be inferred from package metadata. The first trio uses separate images: the ROLL base contains a vLLM development version with Torch 2.10/CUDA 13 and Transformers 5.2, while LlamaFactory 0.9.3 requires Transformers 4.52 or earlier.

The selected PJLab image receipt is in [2026-10-12-framework-images.json](evidence/2026-10-12-framework-images.json), with build configuration in `examples/framework_images/pjlab_three_frameworks.json`. Its LlamaFactory image uses the pinned ROLL base, removes the incompatible optional `apex` and vLLM packages, installs 24 hash-locked wheels offline, then passes the library CLI `train -h` smoke. The vLLM image is a verified prebuilt image. The selected HF-capable lm-eval image uses a separate derivative of the ROLL base and 18 hash-locked wheels; a lighter CPU-only lm-eval image with 69 wheels is also available for endpoint-based evaluations. Durable build inputs and receipts are at `/mnt/shared-storage-user/account/rsi/source/runtime/framework_images/20261012/` on control-host.

An independent library workflow ran under `runs/framework-trio-smoke-20261012-01`: LlamaFactory 0.9.3 completed one SFT step on a tiny offline GPT-2 model and saved a 430 KB full checkpoint; vLLM loaded that exact checkpoint on one H200 and generated a batch output; lm-evaluation-harness 0.4.13 loaded it through its HF model adapter and scored two public arithmetic examples (`exact_match=0`, expected for a randomly initialized tiny model). The first vLLM attempt failed during CUDA initialization in V1 multiprocessing; the configured runtime retry with `VLLM_ENABLE_V1_MULTIPROCESSING=0` succeeded. This establishes the library-level checkpoint handoff. The same workflow through the platform's configured Agent actions, private evaluator, recovery, and five-task protocols remains to be accepted.

Before five-task research resumes, accept one complete configured path: build and push the three immutable images, probe them on the actual backend, train a small authorized model, load its checkpoint with the selected inference adapter, score the same checkpoint with the selected evaluation adapter, then have the Agent observe feedback and choose whether to submit another attempt. Record all images, source versions, model/data identities, resource receipts, and failures in a new run directory. A CPU fixture or two-question evaluator smoke is insufficient for that gate.
