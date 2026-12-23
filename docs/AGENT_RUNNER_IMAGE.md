## Unified max tokens

`RSI_MAX_TOKENS` default **128000** (`generation_limits.DEFAULT_MAX_TOKENS`).
Overrides, first one set wins in this order: `DSH_MAX_TOKENS`, `RSI_PI_MAX_TOKENS`,
`RSI_MAX_TOKENS`. A non-positive or unparseable value falls back to the default.
**No model-name clamp:** `resolve_max_tokens` accepts `model=` but never reduces the
configured allowance because of it, so a provider's own ceiling surfaces as a provider
rejection rather than a silent downgrade.

# Agent Runner Image

See [IMAGE_PLAN.md](IMAGE_PLAN.md) for the complete image family plan.

Recommended image name: `multivac-rsi-agent-runner:<tag>`.

> **Multi-architecture online build targets (`linux/amd64` + `linux/arm64`)**: `--target full` relies on pre-staged offline `x86_64` vendor binaries. On Apple Silicon (`linux/arm64`) or on `linux/amd64` hosts without an offline vendor bundle, you can directly build single-engine targets for any of the 5 built-in harnesses or an all-in-one online target on demand:
> ```bash
> # Build a single harness target (pick one of five: pi / codex / opencode / claude-code / dsh)
> docker build -f docker/agent-runner/Dockerfile --target pi          -t multivac-rsi-agent-runner:pi .
> docker build -f docker/agent-runner/Dockerfile --target codex       -t multivac-rsi-agent-runner:codex .
> docker build -f docker/agent-runner/Dockerfile --target opencode    -t multivac-rsi-agent-runner:opencode .
> docker build -f docker/agent-runner/Dockerfile --target claude-code -t multivac-rsi-agent-runner:claude-code .
> docker build -f docker/agent-runner/Dockerfile --target dsh         -t multivac-rsi-agent-runner:dsh .
> # Or package all 5 built-in harnesses at once
> docker build -f docker/agent-runner/Dockerfile --target full-online -t multivac-rsi-agent-runner:full-online .
> ```
> All targets above automatically detect `TARGETARCH` (`amd64`/`arm64`) and honor standard Docker proxy build arguments (`--build-arg http_proxy=... --build-arg https_proxy=...`); `claude-code` remains governed at runtime by `RSI_ACCEPTED_PROPRIETARY_HARNESSES`.

This image is the Phase 1 **runtime foundation**: it launches pluggable **open-source** agent harnesses inside isolated worker containers.
Multivac-RSI is not coupled to DeepSeek Harness or Codex; the harness adapter is selected through environment variables.

## External acquisition path (this repository publishes no images)

This section answers a single question: **how someone obtaining this repository gets a working `agent-runner` image.**

Bottom line: **we do not publish any prebuilt images.** Regardless of which reference shape appears in the repository—

```
{site:registry}/multivac-rsi-agent-runner@sha256:…      one repository per image
{site:user_images}:multivac-rsi-agent-runner@sha256:…   shared repository, image name in the tag
```

—every `{site:…}` placeholder is bound by a local site configuration whose registry address and read credentials external users do not have. Literal references carrying a repository name plus digest likewise point to our deployment's private registry. The sole path for external users is to **build the image locally, push it to their own registry, and write the resulting digest into their site configuration**. Fortunately, every input required for the build is publicly available; none is a proprietary distribution artifact.

**The reference shape is chosen by the deployment; digest pinning is mandatory regardless of shape.** The "one repository per image" layout above (`<registry>/<image>@sha256:…`) is only one of two common shapes. Many registries disallow creating arbitrary new repositories; deployments on such registries encode the image name inside the tag and share a single repository (`<registry>/<repo>:<image>-<tag>@sha256:…`; this repository already follows that pattern in `{site:user_images}:posttrain-aime-roll-20261001@sha256:…`). Multivac-RSI accepts both shapes because `assert_image_digest_pinned` checks only that the reference contains `@sha256:<digest>`—it validates the digest, not the repository path. **Floating tags (a bare `:tag` without `@sha256:`) are rejected under both shapes**, and rejection happens **at construction time**: `agent_cpu_lease_spec` resolves and validates the image when constructing `LeaseSpec` (`src/multivac_rsi/agent_cpu.py:127`), while model-service contracts validate it in `__init__` (`src/multivac_rsi/driver_services/contract.py:181`). An **agent-runner** spec with a floating tag cannot even be instantiated, so nothing unpinned ever reaches compute provisioning.

**Which tracked files change if you switch shapes (or substitute your own pushed digest).** Your site configuration's `values.agent_runner_image` holds the full image reference (including `@sha256:`). Under `examples/`, **75** files use the `{site:agent_runner_image}` placeholder—these follow your site configuration automatically and need no edits—while **24** files contain literal references (repository name + `@sha256:` + digest) that you would need to update (1 file contains both):

| Files to update | Count | What to change |
|---|---|---|
| `examples/task_packages/*/task_spec.json` | 22 | `default_image` (and in some packages `env`/`worker` under `roles.*.lease_images`) holds a literal `<repo>` + `@sha256:` + digest; replace it with your full image reference |
| `examples/run_configs/godel_gpqa_drop_configured.json` | 1 | Contains both a placeholder and a literal reference in the same file; replace only the literal reference |
| `examples/sites/example.json` | 1 | Template file whose digest is all zeros, intended to be filled in by you |

An additional 3 files under `examples/task_packages/*/development_records/` also contain literal references: those are historical run records rather than active configurations—**do not edit them**.

**The "shared repository + image name in tag" shape carries an unavoidable maintenance cost.** The tag must embed the build commit SHA (for example, `…-full-claude-2.1.306-<short-main-sha>`); otherwise repeated builds reuse and overwrite the same tag—silently redirecting anything referencing `repo:tag` to a different image. Including the commit SHA in the tag is therefore the right practice, at the cost that **every rebuild changes the entire reference string** (not just the digest), requiring a batch update everywhere literal full references appear.

(Counts measured on `main` as of 2026-11-22. Why not use placeholders everywhere? Task packages currently write literal references in `default_image`; see the bullet on task-package runner names under "What We Still Do Not Provide" below.)

### What You Need to Build from Scratch

| Input | Source | Provided by this repo? | Externally available? |
|---|---|---|---|
| Base image `python:3.12-slim` | Official Docker Hub library | Referenced in `Dockerfile` only | **Yes** (public) |
| Python package `multivac_rsi` wheel | `docker/agent-runner/wheels/multivac_rsi-0.1.0-py3-none-any.whl` | **Yes** (tracked in git) | **Yes** (committed in repo, or rebuild via `pip wheel --no-deps .`) |
| Runtime dependencies of Python package `multivac_rsi` | None (only `tzdata` on Windows) | — | **Yes**; `lean` builds can therefore run completely offline (`pip --no-index`) |
| DSH: `deepseek-harness-sdk==0.1.5rc1`, `deepseek-harness-runtime-bin==0.1.5rc1` | Public PyPI | No (`vendor/wheels/`, gitignored) | **Partially**. Verified on 2026-11-05 via `pip download --index-url https://pypi.org/simple`: `deepseek-harness-sdk==0.1.5rc1` is available, whereas `deepseek-harness-runtime-bin` only publishes `0.0.0.dev0` publicly (`==0.1.5rc1` is not available). Because our production image installs `0.1.5rc1`, external users currently **cannot reproduce** the DSH component of `:full`—contrary to an earlier version of this table that listed both wheels as publicly available |
| Codex CLI `0.154.0` (`linux-x64` native) | Public npm `@openai/codex` | No (`vendor/bin/codex`) | **Yes** |
| Codex-bundled `bwrap` (musl, 529,776 bytes) | `package/vendor/x86_64-unknown-linux-musl/codex-resources/bwrap` inside the same npm tarball | **SHA256 pinned**: `docker/agent-runner/bwrap.codex-digest` | **Yes**, and the binary inside the public tarball matches the repository's pinned digest |
| OpenCode `1.18.31` (`linux-x64` native) | Public npm `opencode-ai` | No (`vendor/bin/opencode`) | **Yes** |
| Node `v26.8.2` (`linux-x64`) | `nodejs.org/dist` | No (`vendor/bin/node`) | **Yes** |
| Pi `0.85.1`: `@earendil-works/pi-coding-agent` + `{chord,pi-agent-core,pi-ai,pi-tui}` | Public npm | No (`vendor/pi/`) | **Yes** |
| `libatomic.so.1` (required by Pi/Node on Debian slim) | Debian `libatomic1` package | No (`vendor/lib/`) | **Yes** |
| Claude Code CLI (`:full`, or layered onto another base via `Dockerfile.claude-code`) | Public npm `@anthropic-ai/claude-code` (this deployment uses `2.1.306`) | No (`vendor/bin/claude`) | **Yes** |
| `openssh-client`, `rsync` (`Dockerfile.tools` only) | Debian mirrors via `apt` at build time; or `--build-arg OFFLINE=1` to install pre-fetched `.deb` files from `docker/agent-runner/offline-packages` without running `apt` | No (directory is in `.gitignore`; only a `README` is tracked) | **Yes**. The default path requires network access; `OFFLINE=1` does not |
| The `docker/agent-runner/vendor/` directory itself | Assembled from the items above | **No** (`.gitignore`, several hundred MB of third-party binaries) | Assemble locally; inputs are public |
| A writable registry reachable by your compute backend | Your own deployment | No | **No**—must be supplied by you |
| Model API credentials | Your own accounts | No (credentials never enter git or image layers) | **No**—must be supplied by you |
| `@sha256:` digests of this deployment's images | This deployment's private registry | Literal values appear in example configs | **No**—must be replaced with your own |

In short, only three categories are externally unavailable: the images and digests inside our private registry, a writable container registry, and model API credentials. The four open-source harness engines (DSH, Codex, OpenCode, Pi) plus Claude Code are published on PyPI / npm at the exact versions listed above (with the `deepseek-harness-runtime-bin` caveat noted in the table).

### lean (`:dev`): Requires Only Docker and Docker Hub

The Python package `multivac_rsi` has no runtime dependencies, so the `lean` target requires no PyPI access, no `apt`, and no vendor files:

```bash
pip wheel --no-deps . -w docker/agent-runner/wheels      # Optional: one wheel is already tracked in the repo
docker build -f docker/agent-runner/Dockerfile --target lean \
  -t YOUR_REGISTRY/multivac-rsi-agent-runner:dev .
docker run --rm YOUR_REGISTRY/multivac-rsi-agent-runner:dev --health
```

The `lean` image contains **no harness engines**. Although the image `ENV` presets `RSI_HARNESS` to `dsh` (`Dockerfile` line 22 in the `base` stage and line 93 in the `full` stage), **the platform code itself has no default harness engine**: `harness_engine_class` raises `ValueError` (`a harness adapter id is required`) whenever the ID is unset, empty, or whitespace, never falling back to a default engine. Consequently, even with the preset `dsh` value in `lean`, calling `run_turn` fails immediately because the DSH SDK is not installed. `lean` suffices only for `--health`, CLI wiring checks, and running custom user-supplied harnesses.

### full (`:full`): Stage Public Releases into Gitignored `vendor/` First

Required files and their public upstream sources:

```text
docker/agent-runner/vendor/
├── bin/claude      linux-x64 native binary from @anthropic-ai/claude-code@2.1.306
├── bin/codex       native binary from @openai/codex@0.154.0-linux-x64
├── bin/bwrap       package/vendor/x86_64-unknown-linux-musl/codex-resources/bwrap from the same tarball
├── bin/opencode    linux-x64 native binary from opencode-ai@1.18.31
├── bin/node        bin/node extracted from node-v26.8.2-linux-x64.tar.xz
├── bin/pi          one-line sh wrapper: exec /opt/harness/bin/node /opt/harness/pi/dist/bundle/cli.js "$@"
├── pi/             unpacked @earendil-works/pi-coding-agent@0.85.1 (containing dist/bundle/cli.js)
│   └── node_modules/@earendil-works/{chord,pi-agent-core,pi-ai,pi-tui}@0.85.1
├── wheels/         deepseek-harness-sdk==0.1.5rc1 + deepseek-harness-runtime-bin==0.1.5rc1 and dependencies
└── lib/            libatomic.so.1 and libatomic.so.1.2.0
```

How to fetch them (on any internet-connected Linux x64 machine—it need not be the Docker build host):

```bash
npm pack @openai/codex@0.154.0-linux-x64 opencode-ai@1.18.31 \
         @earendil-works/pi-coding-agent@0.85.1 \
         @earendil-works/chord@0.85.1 @earendil-works/pi-agent-core@0.85.1 \
         @earendil-works/pi-ai@0.85.1 @earendil-works/pi-tui@0.85.1
pip download --only-binary=:all: --platform manylinux2014_x86_64 --python-version 3.12 \
    -d docker/agent-runner/vendor/wheels \
    deepseek-harness-sdk==0.1.5rc1 deepseek-harness-runtime-bin==0.1.5rc1
# node: nodejs.org/dist/v26.8.2/node-v26.8.2-linux-x64.tar.xz
# libatomic: Debian's libatomic1 package, or /usr/lib/x86_64-linux-gnu/libatomic.so.1* on the build machine
```

`vendor/bin/bwrap` **must** be the binary bundled inside Codex, never the OS distribution's `/usr/bin/bwrap`: Codex compiles the expected SHA256 directly into its binary and aborts with `BWRAP_DIGEST_MISMATCH` on mismatch, which `approval=never` cannot bypass (see "Codex bwrap digest" below). `scripts/sync-codex-bwrap.sh` extracts `bwrap` from a local Codex installation and verifies it against `bwrap.codex-digest`, and the `:full` stage in `Dockerfile` verifies the digest again immediately after `COPY`. Verified on 2026-11-02: the SHA256 of the binary inside the public npm tarball matches the repository's pinned `01fb705f…` digest, so external users fetching the version listed above will pass this gate without issue—the pin is not specific to our private environment.

Then build:

```bash
docker build -f docker/agent-runner/Dockerfile --target full \
  --build-arg RSI_TIP_SHA=$(git rev-parse --short HEAD) \
  --build-arg CLAUDE_CODE_VERSION=2.1.306 \
  -t YOUR_REGISTRY/multivac-rsi-agent-runner:YOUR_TAG .
```

`CLAUDE_CODE_VERSION` has no default and is mandatory: the build assertion runs `claude --version | grep -F "${CLAUDE_CODE_VERSION}"`, where an empty string would match any output and render the check vacuous. Set it to the actual version of `vendor/bin/claude`, not merely a desired version.

The two derived Dockerfile variants work the same way—pass `--build-arg BASE=` set to the image you just built and pushed (including `@sha256:`):

- `Dockerfile.tools`: adds `ssh`, `ssh-keygen`, and `rsync`, required by `multivac-rsi ssh` and `multivac-rsi layer ssh`.
  By default it runs `apt` and **requires network access to Debian mirrors**. Passing `--build-arg OFFLINE=1` switches to installing pre-fetched `.deb` archives from `docker/agent-runner/offline-packages` completely offline: this path exists for environments whose egress proxy stalls on larger `apt` archives (fetch failure -> `apt` retry -> build process exceeding a 3 GiB memory ceiling and dying three times in a row), not as an everyday shortcut.

  **Omitting this layer causes no build-time error on the base runner, which is why `Dockerfile.tools` enforces an explicit exit gate.** A runner lacking these three binaries builds, pushes, and pulls cleanly, failing only at runtime when an upper-layer Agent in a multilayer run follows its protocol documentation and `exec`s `ssh`, crashing with `No such file or directory`. This happened in production: four consecutive post-rename builds omitted this layer, and seven task images inherited the omission. That is why the final check in the recipe—`for tool in ssh ssh-keygen rsync; do command -v "$tool" || exit 1; done`—**must run on both the online and offline paths**.

  The offline path has three progressively stronger gates. Tested on 2026-11-23 across three builds differing by a single `.deb` archive, each produced a distinct outcome:

  | Directory contents | Outcome | Caught by |
  |---|---|---|
  | All twelve `.deb` archives present | Build succeeds and prints paths to all three tools at the end | — |
  | Missing one **dependency** archive (`libkrb5-3`) | Build fails | `dpkg -i` itself reports `Errors were encountered while processing` and exits non-zero |
  | Missing **one of the three tools** (`openssh-client`) | Build fails | `dpkg` reports no error; caught by the trailing `command -v` loop |

  Thus `ls /offline-packages/*.deb` only guards against an empty directory—it is the weakest of the three gates, not the sole check.

  **No repository test inspects `offline-packages`, nor could it.** Because that directory is gitignored (only a `README` is tracked), archive completeness can only be validated at image build time rather than by a unit test in git. One edge case escapes all three build gates: **all required archives are present, plus extra unintended `.deb` packages**. Catching that requires diffing the installed package set of the built image against `BASE` (verifying that the set difference equals the exact expected package list), a check performed in our build script outside this repository.
- `Dockerfile.claude-code`: layers Claude Code onto **a base image that does not already have it**. Because `:full` now includes `claude` directly, `agent-runner` itself no longer needs this variant; it remains necessary for **task-specific solver images** (`{site:user_images}@sha256:…`, built by task toolchains rather than this `Dockerfile`—five entries in `SOLVER_BUILDS` inside `tests/test_portable_agent_runner_image.py` lack `claude`). Unpack the native `linux-x64` npm package to `<context>/package/claude`; the Docker build itself requires no network access.

### Writing Your Digest Back into Configuration

Multivac-RSI **rejects floating tags**: `assert_image_digest_pinned` requires every image reference to include `@sha256:` before requesting a lease. Push your image and inspect its digest:

```bash
docker push YOUR_REGISTRY/multivac-rsi-agent-runner:YOUR_TAG
docker inspect --format '{{index .RepoDigests 0}}' YOUR_REGISTRY/multivac-rsi-agent-runner:YOUR_TAG
```

Example run configurations in this repository set `agent.worker.image` (as well as `overrides.lease_images.<role>`) to `{site:agent_runner_image}`: the **entire** image reference—including its digest—is resolved from `values.agent_runner_image` in your site configuration. External users set this value once in their site configuration without modifying the placeholder-based example run configs:

```json
"values": {
  "agent_runner_image": "YOUR_REGISTRY/multivac-rsi-agent-runner@sha256:<digest-from-previous-step>"
}
```

`examples/sites/example.json` provides a template entry for this field (using an all-zero placeholder digest); copy it to `~/.config/multivac-rsi/site.json` (one file per machine, outside any git checkout) and replace the value. Because `load_site` rejects values lacking `@sha256:`, digest pinning remains strictly enforced.

Alternatively, a run configuration may **omit** `agent.worker.image` altogether: when omitted, the platform falls back to `RSI_AGENT_RUNNER_IMAGE`, and if neither is set, the resulting error message names both locations explicitly. An explicit image in the run configuration always takes precedence over the environment variable—`{site:agent_runner_image}` in an example config represents an explicit deployment choice that must not be silently overridden by a stale shell variable.

Harness-selection configuration fragments (`agent_claude_code`, `agent_codex`, `agent_ai4ai_*`, `epfl6_layer_opus55`, and the `base_patch` lists of several `layered_*_setup` configs) likewise reference `{site:agent_runner_image}`. Previously, fifteen fragments individually pinned a second deployment-specific build (`@sha256:5e94acc8`, which differed from the default image only by adding `claude`); now that a single `agent-runner` image bundles all five harness binaries, fragments no longer carry separate digests, and external users do not need to edit a single line in them.

Selecting a harness engine still requires running on an image that actually has that engine installed—that requirement is simply answered by a single site configuration value now. Whenever a fragment pins a **task-specific** solver image (`{site:user_images}@sha256:…` carrying domain solver toolchains), that image must still be a build proven to include the chosen harness binary: `RUNNER_BUILDS` and `SOLVER_BUILDS` in `tests/test_portable_agent_runner_image.py` record which harness binaries are verified inside each build, enforced by `tests/test_config_fragments.py` and `test_a_run_configuration_selects_a_harness_only_on_an_image_that_can_run_it`.

### What We Still Do Not Provide

- **Any publicly pullable `agent-runner` image.** There is no public container registry, downloadable tarball, or `docker save` archive. External users must build their own image.
- **A lockfile for `vendor/`.** The versions in the table above were inspected directly from our deployment's active image (the `rsi.tip_sha` label records only the platform git tip, not harness versions). There is no machine-verifiable vendor manifest in git, and vendor binaries other than `bwrap` do not have pinned SHA256 digests in the repository.
- **More than one active `agent-runner` build.** Only a single build is active here (`@sha256:7c6423d2`, active since 2026-11-23, built from `main` commit `df7153c5` with Claude Code `2.1.306`): `--target full` of this `Dockerfile` (bundling all five engine binaries from one recipe) plus the `Dockerfile.tools` `apt` layer. Run configurations, config fragments, and task packages all standardize on this single image; external users likewise need only one build, provided it includes all five engine binaries so that switching harnesses never lands on an image missing the selected CLI.
  Its immediate predecessor `@sha256:63dddabe` (`main` commit `c5030408`, 2026-11-22) was the first build after renaming the wheel, console scripts, and Python imports, carrying the same five engines; before that, `@sha256:14705c4c` (from 2026-11-15) was the final pre-rename build, whose wheel added `image_tokens_per_image`; earlier still, `@sha256:f94bbcf9` (`all-five-f9832f87`) bundled the same five engines with an older Claude Code and wheel.
  Prior to those (`@sha256:5e94acc8`), `claude` had been added **after** the main build (`Dockerfile.claude-code` stacked atop `Dockerfile.tools` stacked atop `:full`), meaning no single `Dockerfile` target in git reproduced it and rebuilding `--target full` alone still could not run `claude-code`. Today `:full` installs `claude` directly, leaving only the `ssh`/`rsync` layer derived separately because only that layer invokes networked `apt`.
- **A directly pullable runner reference inside task packages (known inconsistency, deferred; audited 2026-11-22).** Task packages currently write `<repo>@sha256:<digest>`—a bare repository name without a registry host plus a digest—in `default_image` (and in `env`/`worker` under `roles.*.lease_images` for some packages). **Verified directly against the registry**: querying that digest under that standalone repository name returns *not found*; in reality the digest resolves only inside our deployment's shared user-images repository (see the comment on `WHERE_EACH_RUNNER_LIVES`, including the documented gap that the table reconciles exclusively against files in git rather than live registry queries). Exactly **43 such occurrences across 22 files** (21 task packages plus `docs/DIRECT_SSH.md`) are tracked by exact count in `REFERENCES_THAT_RESOLVE_NOWHERE` inside `tests/test_portable_agent_runner_image.py`—adding one flags a regression, removing one reflects cleanup, and either change requires explicitly updating the recorded count.
  **Primary execution paths are unaffected**: the Agent worker image comes from `{site:agent_runner_image}`, and since `6140d6c7` script leases prefer the run's `lease_images.env`/`worker`. **However, five fallback paths still read the package's `default_image`**—unspecified `train`/`infer`/`env` lease images in `services.py` (`:282`/`:376`/`:429`), `verify.py:82`, and script leases without `lease_images` (`script_lease.py:236`). None of these five paths pass through `assert_image_digest_pinned` (which runs only at `agent_cpu.py:127` and `driver_services/contract.py:181`), so instead of failing fast at construction time, they fail during image pull and **surface only when the lease transitions to `FAILED`**.
  **The digest inside those 22 files still points to the pre-rename build** (`PRE_RENAME_RUNNER`) rather than the current site image; active runs get their actual image from run configuration / site values. Why not simply bump the digest in place? Because the bare repository name would still be unresolvable—bumping the digest alone would merely point one broken reference at another nonexistent location. The proper fix is **allowing task packages to write `{site:agent_runner_image}` and binding site values at package-load time**, which is a behavioral change requiring dedicated tests in its own change batch.
- **Model API credentials.** All five engines require your own API keys, injected exclusively into the controller environment via `credential_files` in the site configuration—never baked into image layers, passed on `argv`, or written to logs.

## Tip Refresh (ENV_NAIL / Host timeout & hint -> Prebuilt Wheel -> Image)

Host tip chain: `4ce37be` (nail `TIMEOUT`/`HINT=0`) + **ENV_NAIL** (peer-level policy injection + live env evidence + fail-closed checks + `cli_glue`/gateway 1s clamp fix). After source changes land in git, an older `:root_v2` image may still contain a stale wheel and **must** be rebuilt.

The baseline `LABEL` default may still stamp `4ce37be` (timeout/hint semantics); when rebuilding at an `ENV_NAIL` tip, pass `--build-arg RSI_TIP_SHA=$(git rev-parse --short HEAD)`.

### Digest pin (7a38b08-r1 hard gate)

**Checklist:** `agent.worker.image` and `overrides.lease_images` in `LeaseSpec` / run configs **must** contain `@sha256:`; a bare `:root_v2` tag is **fail-closed** on `agent_cpu` / nails paths (`assert_image_digest_pinned`, raising before lease allocation). Environment override via `RSI_AGENT_RUNNER_IMAGE` is permitted, provided it also contains `@sha256:`. When `live_env` `compute.get` fails and `evidence_dir` is configured, `exec_stdout.txt` and `exec_stderr.txt` (including any `WORKER_LIVE_ENV_JSON=` line) are flushed to disk before raising.

Default pinned reference (Host inspect PASS digest):

```text
registry.example/project-gpu/multivac-rsi-agent-runner@sha256:a398b660725806ccd42a6d3b9c7cf9d2967d1d5f8b7f02654b1b8c9026ae8677
```

(Docker-compatible `…:root_v2@sha256:a398b660…` is also accepted; a floating tag alone is forbidden and must include `@sha256:`.)

**Must** be rebuilt and pushed after advancing tip (tags remain usable for pushing; `LeaseSpec` requires the digest):

```text
registry.example/project-gpu/multivac-rsi-agent-runner:root_v2
```

(After pushing the tag, update the role's image in run configs; task packages retain only repository name plus digest while the registry host comes from `{site:…}`—see `docs/TASK_PACKAGE_FORMAT.md`. `extra.agent_runner_image` has been removed because no platform code reads it.)

There is **no** hardcoded image constant in source code: `agent_cpu.resolve_agent_runner_image` reads solely from the explicitly passed image argument or `RSI_AGENT_RUNNER_IMAGE`, raising if both are absent (`agent runner image is required`, naming both the site value and environment variable to set), raising if `@sha256:` is missing, and raising if an unbound `{site:…}` placeholder remains. Consequently, only two image sources exist: the run configuration (typically bound from `values.agent_runner_image` in `site.json`) and `RSI_AGENT_RUNNER_IMAGE`.

Code installed inside the container must satisfy:

- `RSI_TURN_TIMEOUT_S<=0` -> `CliHarnessGlue.turn_timeout_s()` returns `None` (turns are not killed by timeout)
- `RSI_CODEX_COMPUTE_HINT=0` (with `RSI_AGENT_GATE` set) -> `CodexHarness._augment_prompt` **does not** append the four-step env lease/connect hint block; `HINT=1` appends it
- Worker startup writes `.rsi/worker_live_env.json` (`TIMEOUT`/`HINT`, `resolved_turn_timeout_s`, `multivac_rsi.__file__` and version, `sys.path[0]`; zero secrets). Liveness check: copy the file back to Host and verify `resolved_turn_timeout_s` is `null`
- If nail is `0` yet `turn_timeout_s()` is not `None` -> runner aborts **fail-closed** (detecting a stale wheel)

Rebuild procedure (from repository root):

```bash
# 1) Refresh the offline wheel (overwriting docker/agent-runner/wheels/multivac_rsi-*.whl).
#    Running `pip wheel` directly inside a dirty working tree reuses setuptools' build/lib/,
#    which retains deleted modules and packs stale files that no longer exist in source
#    (observed on 2026-11-04: commit 779c167a deleted src/multivac_rsi/layers.py, yet
#    build/lib/multivac_rsi/layers.py lingered and got packaged into the wheel).
#    Always build from a clean export containing only tracked files:
export=$(mktemp -d) && git archive HEAD | tar -x -C "$export"
(cd "$export" && pip wheel . --no-deps -w docker/agent-runner/wheels)
cp "$export"/docker/agent-runner/wheels/multivac_rsi-*.whl docker/agent-runner/wheels/
# Do not point TMPDIR at /mnt/shared-storage-user (fuseblk): pip installing build
# dependencies there fails with OSError(19, 'No such device').
# Local contract test: pytest tests/test_agent_runner_wheel_contract.py
# Both assertions must pass: the first verifies packaged modules match current source,
# and the second verifies the packaged file set matches the git-tracked set.
# Therefore: **every commit modifying src/multivac_rsi must rebuild the wheel in the same
# change**, or both assertions immediately turn red. Rebuilding the wheel is not an optional
# follow-up—the wheel is a tracked artifact, and skipping it is how wheel-to-source drift accumulates.
# 2) Build and push on a Docker-capable machine (control-host); stamping tip SHA is recommended:
sudo docker build --no-cache -f docker/agent-runner/Dockerfile --target full \
  --build-arg RSI_TIP_SHA=$(git rev-parse --short HEAD) \
  -t registry.example/project-gpu/multivac-rsi-agent-runner:root_v2 .
# Similarly for lean: --target lean
sudo docker push registry.example/project-gpu/multivac-rsi-agent-runner:root_v2
```

Commit the updated wheel, documentation, and contract tests to this repository; **do not run live `docker build`/`push` inside the assistant environment**.

**Hard gate (db8fd42-r1):** Checking `LABEL rsi.tip_sha` alone is insufficient—you must run `docker build --no-cache` to bust the cached `wheels/` and `pip install` layers, and verify via `multivac_rsi.agent_runner_gate.assert_image_tip_semantics(image)` and `assert_committed_wheel_tip_semantics()` that `TIMEOUT=0` yields `turn_timeout_s() is None`, `dump_worker_live_env` is present, and `HINT=0` suppresses the four-step prompt injection. Pass this hard gate before requesting an approval window; do not run `docker push` from the assistant environment.

### Codex bwrap digest (BWRAP_DIGEST_MISMATCH)

Codex CLI (e.g., `@openai/codex@0.154.0`) **compiles its expected bubblewrap SHA256 directly into the binary** and validates `/opt/harness/bin/bwrap` at sandbox startup. Any digest mismatch triggers `BWRAP_DIGEST_MISMATCH`, which `approval=never` **cannot bypass**.

- **Pinned digest file (tracked in git):** `docker/agent-runner/bwrap.codex-digest` -> `sha256:01fb705f067bd5365b63d8ad2323a61c8d007733ca5e649437e086f3fb9935d8`
- **Required binary:** `codex-resources/bwrap` from **the exact same Codex version** installed in the image (npm `@openai/codex-linux-x64` ... `/vendor/x86_64-unknown-linux-musl/codex-resources/bwrap`, ~530 KB musl static binary)
- **Forbidden:** host `/usr/bin/bwrap` or distro bubblewrap 0.6.x (~72 KB; previously vendored by mistake with `got=d7880722…`)
- **Local sync helper:** `bash scripts/sync-codex-bwrap.sh` (populates gitignored `vendor/bin/bwrap` and verifies against the pin)
- **Build-time hard gate:** `:full` in `Dockerfile` runs `sha256sum` after `COPY` and fails the build on mismatch
- **Rebuilding after bwrap updates:** always run `docker build --no-cache --target full` (cached `COPY` layers can retain a stale binary), push `:root_v2`, and update the `@sha256:` pin in run configs / `RSI_AGENT_RUNNER_IMAGE`
- **Contract test:** `pytest tests/test_bwrap_codex_digest.py`



## Building

On a machine with Docker installed (such as `control-host`), run from the repository root:

```bash
# lean / :dev (Python package multivac_rsi only, no harness engines)
docker build -f docker/agent-runner/Dockerfile --target lean -t multivac-rsi-agent-runner:dev .
# full (+ binaries for all five engines: claude / codex / opencode / pi CLIs & node, + deepseek-harness-sdk wheels)
docker build -f docker/agent-runner/Dockerfile --target full -t multivac-rsi-agent-runner:full .
```

`:full` performs no network fetches on the build host: stage the Linux x64 engine binaries and DSH wheels under `docker/agent-runner/vendor/` (gitignored) beforehand. The Python package `multivac_rsi` is still installed from its prebuilt wheel.

## Building on control-host (Current Workflow)

Local laptops and assistant cloud workstations typically do not run Docker directly. Recommended workflow:

1. Build `docker/agent-runner/wheels/*.whl` at the repository root (`pip wheel . -w docker/agent-runner/wheels`)
2. Copy the build tree via the Mac jump host to `control-host` and run:

```bash
sudo docker build -f docker/agent-runner/Dockerfile --target lean -t multivac-rsi-agent-runner:dev .
sudo docker build -f docker/agent-runner/Dockerfile --target full -t multivac-rsi-agent-runner:full .
sudo docker run --rm multivac-rsi-agent-runner:full --health
sudo docker run --rm -e RSI_HARNESS=codex multivac-rsi-agent-runner:full --list
```

Built images remain in Docker on **control-host**.

## Running (Smoke Test)

```bash
docker run --rm multivac-rsi-agent-runner:dev --health
docker run --rm multivac-rsi-agent-runner:full --health
docker run --rm -e RSI_HARNESS=dsh multivac-rsi-agent-runner:full --prompt "hello"
```

The image `ENV` presets `RSI_HARNESS=dsh` (platform code itself has no default; see "Configuration" below). `:full` includes binaries for all five engines, so you can switch to `codex`, `opencode`, `pi`, or `claude-code`; however, **having `claude-code` installed in the image does not automatically authorize its use**—it must still be explicitly named by exact ID in `RSI_ACCEPTED_PROPRIETARY_HARNESSES`, keeping image packaging separate from license acceptance. `run_turn` invokes each engine's non-interactive CLI (live model calls will fail without an API key, confirming `argv` and subprocess wiring).

```bash
docker run --rm -e RSI_HARNESS=codex multivac-rsi-agent-runner:full --prompt "ping"
```

## Configuration

| Variable | Meaning | Default |
|---|---|---|
| `RSI_HARNESS` | Engine ID. Five registered adapters: `claude-code` / `codex` / `dsh` / `opencode` / `pi` (authoritative list via `python -m multivac_rsi.harness_engine`, which prints only names and requirements, never secret values). Because `claude-code` is **proprietary**, `require_open_source` rejects it unless `RSI_ACCEPTED_PROPRIETARY_HARNESSES` names its **exact ID** in a comma-separated process environment variable (not a run-config field) | **No default** in platform code (raises if unset); image `ENV` presets `dsh` |
| `RSI_WORKDIR` | In-container working directory | `/workspace` |
| `RSI_PROMPT` | One-shot prompt used when `--prompt` is not passed | None; sends only the opening brief when unset (`health-check` is not a default, merely a placeholder string treated identically to an empty string by `prepare_turn_prompt`) |
| `RSI_TURN_TIMEOUT_S` | Per-turn `run_turn` timeout in seconds | `600` |
| `RSI_OPENCODE_MODEL` / `RSI_OPENCODE_PROVIDER` | OpenCode `-m provider/model` (defaults to `provider=newapi` when given a bare model name) | Empty |
| `RSI_CODEX_MODEL` / `RSI_CODEX_BASE_URL` | Codex: when a base URL is provided, writes `model` + custom `model_providers` into `CODEX_HOME/config.toml` (also falls back to `OPENAI_MODEL` / `OPENAI_BASE_URL`); without a base URL, passes `-c model=` | Empty |
| `RSI_CODEX_PROVIDER` | Custom provider ID written to `model_provider` / `[model_providers.<id>]` | `newapi` |
| `DSH_MODEL` / `DSH_PROVIDER` | DeepSeek Harness SDK model/provider (NewAPI requires a custom `llm-pi-ai` Cordis configuration; see below) | Empty |

Registered adapters: `claude-code` / `codex` / `dsh` / `opencode` / `pi` (`claude-code` additionally requires opt-in via `RSI_ACCEPTED_PROPRIETARY_HARNESSES`); turns fail immediately if the selected engine binary/SDK is not installed. `:full` installs engine binaries under `/opt/harness` and Python packages in `site-packages`, while mutable behavioral state lives under `/workspace/harness/<id>/{profile,plugins,skills}`, snapshotted and rolled back via Archive without rebuilding the container image for routine self-modification.


## :full bake checklist (Pi + libatomic)

`docker/agent-runner/vendor/` is **gitignored**. Do not `git add -f` binaries or
`node_modules`. Sync blobs via tarball / rsync; commit only Dockerfile, docs,
scripts, and the multivac_rsi wheel under `docker/agent-runner/wheels/` when needed.

### Prepare on a machine with the artifacts (this box / Mac)

1. **libatomic** (Pi/Node on debian slim):
   ```bash
   mkdir -p docker/agent-runner/vendor/lib
   cp -a /usr/lib/x86_64-linux-gnu/libatomic.so.1* docker/agent-runner/vendor/lib/
   # or from a deb-extracted tree / prior sync
   ```
2. **Pi `@earendil-works` modules** (e.g. from `pi-earendil-modules.tgz`):
   ```bash
   mkdir -p docker/agent-runner/vendor/pi/node_modules/@earendil-works
   tar xzf pi-earendil-modules.tgz -C docker/agent-runner/vendor/pi/node_modules/@earendil-works
   # expect: chord, pi-agent-core, pi-ai, pi-tui (e.g. 0.85.1)
   ```
3. **Also required for `:full`** (unchanged): `vendor/bin/{codex,opencode,node,pi,bwrap}`,
   (`bwrap` = **Codex-bundled** `codex-resources/bwrap` matching `bwrap.codex-digest`;
   **never** system `/usr/bin/bwrap` — see § Codex bwrap digest). Sync: `bash scripts/sync-codex-bwrap.sh`.
   `vendor/wheels/` (DSH SDK + deps), and `docker/agent-runner/wheels/multivac_rsi-*.whl`.
4. **Dockerfile**: `COPY docker/agent-runner/vendor/pi/` → `/opt/harness/pi/`
   (includes `node_modules/...`). Build verifies the four packages exist.
5. Pack sync (example):
   ```bash
   tar czf rsi-full-vendor-sync.tgz \
     docker/agent-runner/Dockerfile \
     docker/agent-runner/wheels/*.whl \
     docker/agent-runner/vendor/lib \
     docker/agent-runner/vendor/pi/node_modules/@earendil-works \
     docs/AGENT_RUNNER_IMAGE.md docs/HARNESS_NEWAPI.md \
     scripts/hdev-rebuild-full.sh
   # rename scripts → runs/ on extract if desired
   ```

### Rebuild on control-host (via Mac jump host)

```bash
# on Mac: scp sync tarball to control-host, extract into build tree
ssh control-host 'cd ~/rsi-platform-build && bash runs/hdev-rebuild-full.sh .'
# or: sudo docker build -f docker/agent-runner/Dockerfile --target full -t multivac-rsi-agent-runner:full .
sudo docker run --rm multivac-rsi-agent-runner:full --health
# Pi modules + libatomic smoke:
sudo docker run --rm --entrypoint bash multivac-rsi-agent-runner:full -c \
  'ls /opt/harness/pi/node_modules/@earendil-works; test -f /opt/harness/lib/libatomic.so.1'
```

## :full Offline Vendor Directory (When control-host Has No Internet Access)

Populate `docker/agent-runner/vendor/` (gitignored, never committed):

- `bin/codex`, `bin/opencode`, `bin/node`, `bin/pi` (native Linux x64 binaries / wrapper script)
- `bin/bwrap`: **must** be the version-matched Codex `codex-resources/bwrap` (`scripts/sync-codex-bwrap.sh`), never system bubblewrap; pinned in `bwrap.codex-digest`
- `pi/` (unpacked `@earendil-works/pi-coding-agent` directory)
- `wheels/`: `deepseek-harness-sdk` + `deepseek-harness-runtime-bin` (`manylinux` `x86_64`) and their dependencies (`pydantic`, etc.)

Download artifacts from npm / PyPI on a Mac, sync them over SSH to `control-host`, and run `docker build --target full`.


## Outbound Network: Built-in control-host mihomo Proxy

The image sets the following proxy variables by default (engines read them automatically without manual `export` or `-e HTTP_PROXY`):

| Variable | Default |
|---|---|
| `HTTP_PROXY` / `HTTPS_PROXY` / `http_proxy` / `https_proxy` | `http://198.51.100.11:17890` |
| `ALL_PROXY` / `all_proxy` | `socks5h://198.51.100.11:17891` |
| `NO_PROXY` / `no_proxy` | localhost + `10.0.0.0/8` + `.example`, etc. |

These point to the mihomo mixed / SOCKS ports listening on `control-host` IP `198.51.100.11` (`allow-lan` + `bind-address: 0.0.0.0`). Containers on the default Docker bridge network can reach this address directly without passing `-e HTTP_PROXY`:

```bash
# mihomo must be running on the host; proxy defaults are already baked into the image
sudo docker run --rm \
  -e RSI_HARNESS=opencode \
  multivac-rsi-agent-runner:full --prompt "ping"
```

To override the proxy address, pass `-e HTTP_PROXY=...` (Host `collect_worker_env` and `docker run -e` take precedence over image `ENV`). If the host IP changes, either rebuild the image or override the environment variables at runtime.

For general image usage, pass `-e RSI_DISABLE_PROXY=1` to disable the built-in proxy. The pack1 prohibition against `RSI_DISABLE_PROXY` was previously enforced by `scripts/rsibench_gpqa_agent_cpu_launch.py`; **that script was deleted in `3518845e`**, so no active code in the repository enforces that restriction today (it remains only in historical checklists under `examples/task_packages/rsibench_gpqa_diamond/development_records/`). Workers on `control-host` should nevertheless route outbound traffic through mihomo's mixed / SOCKS ports.

When `docker build` itself needs outbound network access, pass the same proxy via `--build-arg` or build with `--network=host`.

## Isolation Conventions

- Never mount the host Docker socket (the entrypoint exits immediately if `/var/run/docker.sock` is detected).
- Never bake registry or model API credentials into image layers.
- Run as unprivileged non-root user `rsi` (`uid 10001`).


## TODO / known blockers

### Pi `libatomic.so.1`

`/opt/harness/bin/pi` (Node wrapper) requires `libatomic.so.1` on Debian slim.
`:full` copies this library from `docker/agent-runner/vendor/lib/` and sets `LD_LIBRARY_PATH=/opt/harness/lib` (still without invoking `apt`).

Include `lib/libatomic.so.1` (and `libatomic.so.1.2.0`) when preparing `vendor/`; on our Linux x64 build host, copy `/usr/lib/x86_64-linux-gnu/libatomic.so.1*`. Rebuilding `:full` enables Pi to start cleanly.

### NewAPI / Codex / OpenCode / DSH / Pi notes

- **Codex + NewAPI**: must configure a custom `model_providers.<id>` section (`base_url` + `env_key = "OPENAI_API_KEY"` + `wire_api = "responses"`) with the runner setting `CODEX_HOME=<workdir>/.codex`. Do not rely on the built-in `openai_base_url` (which follows the ChatGPT login flow and fails with HTTP 401). When a base URL is configured, **do not** pass `--ignore-user-config`.
- **Direct NewAPI connection** (non-pack1 launches): disable the built-in mihomo proxy via `-e RSI_DISABLE_PROXY=1`. Pack1 `agent_cpu` launches historically **forbid** `RSI_DISABLE_PROXY`.
- **OpenCode**: requires a writable `XDG_CONFIG` (or equivalent config directory) so provider settings can be persisted to disk.
- **DSH**: use the default `deepseek-official` provider with `OPENAI_BASE_URL` / `DEEPSEEK_BASE_URL` + API key; **never** set `DSH_PROVIDER=openai`. `max_tokens` resolves through `resolve_max_tokens` as documented under "Unified max tokens" above (default **128000**, overridden via `DSH_MAX_TOKENS`); there is **no** separate 8192 fallback when a base URL is set, and no model-name ceiling clamp—provider limits surface directly as endpoint rejections.
- **Pi vendor**: requires `node_modules/@earendil-works/chord` (plus `pi-agent-core`, `pi-ai`, `pi-tui`) and `libatomic`; see [HARNESS_NEWAPI.md](HARNESS_NEWAPI.md) for details.

See also [HARNESS_NEWAPI.md](HARNESS_NEWAPI.md).

### DSH + NewAPI

The default SDK bundle registers `deepseek-official` (reading `DEEPSEEK_API_KEY` / `DEEPSEEK_BASE_URL`).
Connecting to an OpenAI-compatible NewAPI endpoint requires a custom Cordis / `llm-pi-ai` provider configuration (`api: openai-completions` + `baseURL`); setting `DSH_PROVIDER=openai` alone is insufficient.



## Non-stub smoke (control-host)

`scripts/e2e-option-a-nonstub-smoke.sh` was deleted in `3518845e`. The non-stub smoke that
exists is the real-rjob full loop, which also defaults to **codex**:

```bash
HARNESS=codex MULTI_IN_TURN=3 bash scripts/e2e-nonstub-rjob-full-loop.sh
```

(It takes `MULTI_IN_TURN`, not `STEPS`, and syncs the tree to the control host itself.)

`:full` must include `/opt/harness/bin/bwrap` whose sha256 matches
`docker/agent-runner/bwrap.codex-digest` (Codex-bundled, not system bwrap).
The smoke adds `--cap-add=SYS_ADMIN --security-opt seccomp=unconfined` for
nested bwrap on control-host kernels that deny unprivileged userns. Credentials: host
`~/newapi-harness.env` only — never commit or log keys.

## Local Docker / macOS (Colima) Notes

- **No private `registry:2` needed for local Docker runs**: When `compute.backend == "docker"`, you can either put a locally built tag (e.g., `multivac-rsi-agent-runner:codex`) directly in `agent.worker.image` — the platform automatically resolves and pins it via `docker image inspect` to its immutable `RepoDigest` or `sha256:<64hex>` Image ID at launch time — or put that `sha256:<64hex>` Image ID directly in `site.json`'s `values.agent_runner_image`. Remote backends (`rjob`, etc.) still strictly require registry digests (`<repo>@sha256:<digest>`).
- **Host gateway resolution (`host.docker.internal`)**: `DockerSiblingBackend` automatically passes `--add-host host.docker.internal:host-gateway` for non-`NONE` network leases, so containers on Colima / Lima / Linux Docker Engine can reach the host proxy without manual `dnsmasq` or gateway IP hardcoding.
- **Layered runs on Docker**: Local Docker containers do not run `sshd`; set `task_setup.options.evaluation.options.lower_ssh: false` for multi-layer Docker runs (preflight refuses `lower_ssh: true` on `backend: "docker"`).
- **Codex sandbox inside `--cap-drop ALL` containers**: `compute_worker` automatically defaults `RSI_CODEX_SANDBOX=danger-full-access` because the container lease itself is the sandbox.
- **Colima mount & disk sizing**: Colima only auto-mounts `$HOME` by default. If your workspace lives outside `$HOME`, start Colima with `--mount <workspace_path>:w`, and allocate at least `--disk 20` if building multiple harness targets locally.
- **Training / Inference / Evaluation framework images (42 frameworks)**: see [`docker/frameworks/README.md`](../docker/frameworks/README.md) for public, self-contained Dockerfiles (`Dockerfile.gpu-base`, `Dockerfile.training`, `Dockerfile.inference`, `Dockerfile.evaluation`) and `manifest.json`.
