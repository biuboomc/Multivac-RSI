# Runtime Framework Image Assembly: Local Build Without Push

**Status**: Implemented. Phase 1 design → Phase 2 implementation → Phase 3 optional push.
**Branch**: `v02/local-image-assembly`, branched from trunk `28a420a1`.
**Scope**: Assemble a framework image at runtime. Once assembled, there are two possible outcomes:
* **Remain local** (default): usable only by jobs running on the same Docker daemon that built it;
* **Push to this deployment's private registry** (`push`, disabled by default): usable by cluster leases as well, because jobs pull from the registry by digest.
Shared-filesystem environment bundles are out of scope.

---

## 0. What Exists Today and What Is Missing

Today, a run that wants a specific framework version has only two paths (`framework_images.py`), to which this design adds two runtime-assembly paths:

| Path | Configuration | Who Runs It | Image Identity |
| --- | --- | --- | --- |
| A "Prebuilt image" | `kind: "prebuilt"` + `image: "repo@sha256:…"` | Prepared in advance by an operator; the platform only runs `verify_existing` (version probe + smoke test) | Registry digest |
| B "Manual build" | `FrameworkImageSpec` (base + pre-resolved wheelhouse + `requirements.lock`) | Operator manually runs `python -m multivac_rsi.framework_images resolve` followed by `prepare`, where `prepare` executes `docker push` | Pushed `RepoDigest` |
| C "Runtime assembly, unpushed" | `lease.image` is an assembly specification without `push` | Platform assembles automatically prior to launch | Local image ID (`sha256:<64hex>`) |
| D "Runtime assembly, pushed" | Assembly specification includes `push: {repository: "{site:…}"}` | Platform runs automatically prior to launch: build → version probe → smoke test → push → read back digest and probe again | Digest returned by registry (`repo@sha256:…`) |

Paths A and B share a hard constraint: **every version must be pinned up front**. `packages` requires `name -> exact version`, and the input to `resolve` also requires pinned versions. Tracking a new release of a library requires an operator to edit configuration, re-run `resolve`, re-run `prepare`, and paste the new digest back into the run configuration.

What was missing is Path C: **the run configuration declares "give me the latest release of this library," and before starting the run, the platform resolves versions once, builds an image locally, and uses it for the duration of the run**. Because the image is not pushed, it can only serve jobs that execute on the same Docker daemon where it was built.

Paths A and B remain completely untouched. Paths C and D are new and differ only by an optional `push` block.

---

## 1. Configuration Shape

### 1.1 `lease.image` Accepts Two Forms

Previously, `training.adapter_config.lease.image` had to be a string (a digest, typically written `{site:user_images}@sha256:…`). Now it may also be an object:

```json
"adapter_config": {
  "adapter": "trl",
  "python": "/usr/local/bin/python",
  "lease": {
    "gpu": 1, "cpu": 8, "mem_gb": 64, "timeout_s": 7200,
    "image": {
      "assemble": {
        "base_image": "{site:user_images}@sha256:3745539f…",
        "python": "/usr/local/bin/python",
        "version_package": "trl",
        "packages": {
          "trl": "latest",
          "transformers": "latest",
          "torch": "keep"
        },
        "remove_packages": ["apex"],
        "constraints": "constraints_trl.txt",
        "smoke": { "...": "see Section 6" },
        "disk": { "min_free_gb": 40 }
      }
    }
  }
}
```

Key rules:

* **When `image` is a string, behavior is identical to before** (a digest verified against the `framework_images` receipt). Discrimination is purely by value type—no `kind` field is added, and existing configurations require zero changes.
* `base_image` must still be digest-pinned (reusing `_DIGEST_IMAGE`). `"latest"` applies strictly to pip packages, never to the base image—upgrading a base image remains a deliberate human decision.
* Values in `packages` take one of three forms:
  * An exact version such as `"1.17.1"`: pinned just like today (making Path C a strict superset of Path B without requiring a human to run `resolve` beforehand);
  * `"latest"`: instructs the resolver to pick the highest compatible release from the configured package index (see Section 2);
  * `"keep"`: **preserves whatever version is already installed in the base image**. Implemented by generating a constraint `name==<version read from base image>`. This lets an operator express "give me the latest `trl`, but keep the `torch` version baked into the base image"—addressing the primary source of ABI incompatibilities such as the `fla`/`torch` mismatch discussed in Section 6.
* `constraints` remains a relative path under the configuration directory, reusing the format and validation of `WheelResolutionSpec`.
* **Package index URLs and proxies do not live directly as raw URLs here**: deployment addresses come from the site profile (Section 2). Hardcoding an index URL in tracked run configuration would leak site-specific infrastructure details, and Path C does not open that hole.
* `adapter_config.version` and `adapter_config.dependencies` **must be omitted** whenever `image` is an assembly specification. They are populated from the resolution output (Section 2); allowing both would create two competing sources of version truth, so providing them alongside an assembly block is rejected.

### 1.2 Available Across Image Slots

Because type discrimination happens at the `lease.image` field of an `adapter_config`, each of the following slots can independently use either a digest string or an assembly specification without affecting the others:

* `training.adapter_config`
* `training.alternative_adapters[i].adapter_config` (when one role permits multiple frameworks, each framework is assembled independently)
* `inference.adapter_config` and `inference.alternative_adapters[i].adapter_config`
* The evaluation target's `evaluator_runtime.execution.lease.image` (`verify_run_images` already validates it; see Section 10.3 for Phase 2 scope)

### 1.3 Relationship to the `framework_images` Receipt

The `framework_images` field (the receipt) retains its exact schema and continues to serve as the proof that every image permitted in a run has had its package versions probed. The only difference in Path C is that **the platform generates this receipt right before launch rather than requiring an operator to supply it in advance**. Once generated, `verify_run_images` executes the exact same verification code path.

---

## 2. What "latest" Means and When It Is Fixed

### 2.1 Definition

`"latest"` means **the highest version available from the configured package index at the moment of resolution that satisfies `constraints`**, as determined by pip's own resolver (reusing `DockerWheelResolver.resolve`: running `pip install --dry-run --report` inside the digest-pinned base image). Once resolved, it becomes an exact version string plus wheel SHA256 digests. From that point onward, the platform never consults `"latest"` again.

### 2.2 Timing: Once, Before Any Lease

Resolution and image building occur in a dedicated step `assemble_run_images(config)`, invoked inside `_run_from_config` **after `claim_ownership` + `start_heartbeat` and before `resolver.create(...)`** (`run_config.py:1624`; claim is at `:1602`, first heartbeat at `:1610`, backend instantiation at `:1650`). At that point no backend instance exists yet, let alone any compute lease.

**Why inside claim and the first heartbeat rather than before them.** Resolution writes a wheelhouse and receipts into the run directory (empirically, ~70 MB of wheels for a 1.8 GB image) and takes minutes. Running it before `claim_ownership` would write into a directory this controller does not yet own—if two controllers raced on the same run directory, the loser would have written into it anyway. Running it outside the first heartbeat would leave the directory in a "claimed, no heartbeat" state for several minutes, which is a wedge state that neither subsequent controllers nor operators can cleanly untangle.

Three steps read the values populated by resolution and were therefore moved after assembly (with one of them running **both** before claim and again after assembly):

* `research_recovery.preflight_research` reads `config.training` and `config.inference` (`research_recovery.py:29`);
* The task setup's own `validate_research_bindings`—the `configured` setup caches `configuration.training` and `configuration.framework_images` on itself for the lifetime of the run (`task_setups/configured.py:727-730`), so it must observe the post-resolution configuration. Consequently, this step runs **on both sides**: the pre-claim pass handles rejection—if a setup declares a required research service that was not configured, the run must be rejected before the run directory is ever created (`tests/test_required_research_bindings.py` pins specifically that the directory must not exist after rejection); the post-assembly pass updates the setup so it holds the resolved images rather than pending placeholders. Because the check itself is a lightweight read (verifying required binding names and running the setup's validator over the config), running it twice adds only one extra in-memory read;
* `run_nodes.open_fork` hashes `config.to_dict()` to compare against the recorded identity of the source run (`run_nodes.py:320-324`), which was persisted from the post-resolution configuration.

Steps that did not move: launch factories, adapter and backend registry loading, backend factories, `validate_setup`, and observation preflight. Line-by-line audit confirmed they read only `package`, plugin selections, and plugin options—so configuration errors in any of those areas are **still** rejected before the run directory is touched.

**How assembly failures clean up.** An exception takes the `try` failure path: the heartbeat stops and ownership is released so the next controller can claim the directory normally—no "claimed without heartbeat" wedge occurs. However, failures at this stage **do not** write `control/runtime_failure.json`: writing that report is gated on `host is not None`, and `Host` is constructed later, meaning no failure between `claim_ownership` and `Host` construction (including backend creation) writes `runtime_failure.json`. That is an existing trunk invariant left unchanged on this branch; a test in `tests/test_image_assembly.py` pins both the behavior and its rationale so the absence of that file is not mistaken for a regression later.

Artifacts written into the run directory:

```
<run_dir>/framework_assembly/<role>.<adapter>/
    request.json        # Canonicalized assembly spec + its sha256 (= request key)
    report.json         # Raw output from pip --dry-run --report
    pins.txt            # Complete resolved installation set
    requirements.lock   # Hash-pinned lockfile produced by lock_wheelhouse
    wheels/             # Downloaded wheel archives
    receipt.json        # Per-slot receipt
<run_dir>/framework_images.json   # Combined receipts, matching the existing schema
```

### 2.3 Chains, Resumes, and Child Runs: No Re-Resolution

* Resumed, chained, and child runs **do not re-run resolution**. They read `framework_images.json` and `requirements.lock` from the parent/existing run directory.
* Before reusing recorded results, the platform compares the **request key**: the SHA256 of the canonicalized assembly specification in configuration must match the digest recorded in `request.json`. Any mismatch aborts startup and reports which entry changed. Modifying the assembly spec requires starting a fresh run; versions cannot silently drift mid-chain.
* Every generation and every child run within a run tree receives the exact same image ID.

### 2.4 Where "latest" Queries: Declared by the Assembly Block, No Default

Every assembly block requires a **mandatory** `pypi_source` field, which accepts two forms:

```json
"pypi_source": {"index_url": "{site:pypi_index_url}"}
"pypi_source": "host"
```

Omitting `pypi_source` is rejected, and the error message itself serves as self-contained documentation explaining both options and where site URLs belong. There is no default because "which version is `latest`" is the entire output of this path, and that answer depends on which index was queried; having a silent default would mean "which machine launched the run" silently changes what gets installed.

#### Object Form (Reproducible)

| Key | Required | Corresponding pip Variable |
| --- | --- | --- |
| `index_url` | Yes | `PIP_INDEX_URL` |
| `extra_index_urls` | No | `PIP_EXTRA_INDEX_URL` |
| `trusted_hosts` | No | `PIP_TRUSTED_HOST` |

Because index URLs are deployment-specific values, git-tracked configuration files write `{site:NAME}` placeholders expanded by the **existing** `site_profile.bind_values` mechanism—the exact same path used by `{site:gpu_base}` and `{site:user_images}`, with no new loader functions and no new top-level site-profile fields (see §2.4.1 for why top-level fields must not be added). The two plural keys take space-separated **single strings**, because `values` accepts strings and space separation matches pip's native CLI/environment format without inventing a new convention.

When a site value is missing, `bind_values` itself raises a descriptive error naming the missing key: `{site:pypi_index_url} needs the site profile's values.pypi_index_url`. Egress proxy settings continue to come from `egress_proxy` + `no_proxy` in the site profile—specifically **the exact site profile used to launch this run**: `scripts/launch_example.py` now forwards its `--site` argument to the controller via `MULTIVAC_RSI_SITE_PROFILE` (which `find_profiles` checks first). Previously, the controller re-discovered the machine's default profile independently, meaning a run launched with `--site` pointing at another deployment profile could inadvertently route package resolution through **a different deployment's** egress proxy. In addition, if a profile file exists at the target path but fails validation (for example, because it still carries removed top-level fields), loading now **fails fast** rather than skipping the file—skipping silently reset the proxy to "none" and attempted direct internet egress, which is precisely the kind of silent fallback this design forbids.

**Write the two optional keys only when needed.** Entries in `values` must be non-empty strings (see §2.4.1), so a deployment without an extra index **cannot** set `"extra_index_urls": ""`—doing so causes the entire site profile to be rejected. Accordingly, the tracked example fragment (`examples/config_fragments/training_trl_assembled.json`) references only `{site:pypi_index_url}`, allowing a deployment that defines only the required key to run it out of the box; deployments that need extra indexes or trusted hosts add those lines to their own config fragments.

#### `host` (Quick-Start Form)

In `"host"` mode, the platform queries **the host machine's own pip configuration**: `pip config list` provides the merged effective values, `pip config debug` identifies which configuration sources are active, and the host's `no_proxy` environment supplies proxy bypass rules. Everything is recorded in the receipt: `pypi_source.index_url`, `index_from`, `config_files`, `env_vars`, and `no_proxy`.

Why query pip rather than parsing `/etc/pip.conf` directly: pip merges multiple configuration files **plus environment variables**, and what matters is **which index pip would actually use**. Live testing caught a concrete counterexample: after running `export PIP_INDEX_URL=…` on a machine with `/etc/pip.conf`, `pip config list` outputs both `:env:.index-url` and `global.index-url`, with **the environment variable taking precedence**. Reading only `global.` would record an index in the receipt that pip never actually queried. The platform therefore follows pip's own precedence order, records whether the winning value came from a file or the environment in `index_from`, and lists contributing environment variable names in `env_vars` (**names only**: the value of `PIP_INDEX_URL` is already captured in `index_url`, and arbitrary environment variable values must not leak into receipts).

**If provenance cannot be recorded, startup is rejected.** When an index cannot be traced to either a configuration file or a `PIP_*` environment variable, the receipt cannot truthfully answer "which file or variable on which machine supplied this index"—which would reintroduce the exact unrecorded ambient shell state that structured receipts exist to eliminate. Rather than recording an index from nowhere, the platform **aborts launch**.

Why `no_proxy` is also read from the host: during empirical testing, this deployment's internal PyPI mirror was treated as external traffic and routed through the egress proxy, timing out after 60 seconds (`first_attempt_failed` in `docs/evidence/2026-11-19-assembled-trl-latest.json`). Which index to query and which hosts bypass the proxy are two halves of the same machine-level networking answer, so they are read together. Inferring proxy bypass from `trusted-host` would be wrong: an HTTP index that genuinely requires an egress proxy is also listed under `trusted-host`.

The receipt records **per-option provenance** (`sources.index_url`, `sources.extra_index_urls`, and `sources.trusted_hosts`, each set to `"environment"` or `"file"`), because environment variables frequently override only one setting—for example, `PIP_EXTRA_INDEX_URL` from the environment combined with `index-url` from `/etc/pip.conf` is commonplace, and a single coarse `index_from` field would obscure it. The receipt also records `config_file_sha256`: recording a file path alone cannot tie a receipt back to exact host state later once the file's contents have been edited.

**Two known boundaries, documented explicitly so operators do not hit them blind:**

* Only `:env:.` and `global.` prefixes are recognized. An `index-url` placed under pip's `[install]` section **is not read**; if `[install]` is the only place an index is configured on the host, `"host"` mode **rejects launch** ("no index found"), failing safely rather than silently querying the wrong index.
* If different indexes are configured under both `[global]` and `[install]`, the receipt would see `[global]` whereas `pip install` would prefer `[install]`. On machines configured that way, **do not use `"host"` mode**—use the object form to state the index explicitly.

The trade-off of `"host"` mode is made visible in the receipt rather than hidden: a `mode: "host"` receipt shows which machine file or environment variable governed resolution. Use the object form for reproducible runs; use `"pypi_source": "host"` for quick local onboarding.

#### One Source per Run

Specifying differing `pypi_source` blocks across two assembly specs in the same run (including two different `index_url` values) is rejected: a run instantiates a single assembler, and two differing sources would give two conflicting answers to the same question.

Resuming a run compares the index declared in the configuration's object form (or the `"host"` literal in the request spec), not the current `/etc/pip.conf` on the host machine—a run resolves versions only once, so a subsequent edit to `/etc/pip.conf` does not invalidate the historical fact recorded in the first launch's receipt and is not grounds to block resuming.

Inside the resolution container, `PIP_CONFIG_FILE` is set to `/dev/null`: a base image may ship its own `/etc/pip.conf` (potentially containing extra indexes) that pip would otherwise merge in, causing resolution to draw partially from an undeclared index. Because `pypi_source` is the sole authority for where `"latest"` comes from, ambient container pip configs are **disabled**, never merged.

The image build itself still runs with `--network=none`: wheel resolution is the sole network operation along the entire assembly path (aside from optional registry push in Path D).

> For manual Path B, `WheelResolutionSpec.from_config` continues to read `index_url` directly from its resolution config file unchanged. Paths C and D do not go through `from_config`.

### 2.4.1 Additive Site Configuration Always Goes into `values`, Never New Top-Level Fields

There are two ways to add configuration to a site profile, with a sharp operational difference:

| Kind of Addition | How `load_site` Treats It | Operational Cost |
| --- | --- | --- |
| Add a key under `values` | Open mapping; key names require no code registration and appear in run configs only as `{site:NAME}`. **Every entry is still validated**: keys must be `lower_snake_case`, values must be **non-empty strings**, and keys cannot shadow top-level site-profile field names | Can be added at any time without downtime |
| Add a top-level field | Must be whitelisted in `SITE_FIELDS`; supports custom validation and mandatory enforcement | Causes a deployment-wide flag day |

Why a top-level field causes a flag day: every running controller holds **a snapshot of the codebase as of its own launch time** (a `git archive HEAD` export mounted on `PYTHONPATH`, not a mutable shared virtualenv), whereas the site profile on disk is shared across all runs. Adding a new top-level field to the shared site profile causes `load_site` in every older in-flight run whose snapshot lacks that field in `SITE_FIELDS` to **reject the entire site profile** due to an unknown field—not ignore the field, reject the whole profile. Introducing a top-level field therefore requires either draining all active runs or upgrading every run's code simultaneously.

**Removing a top-level field is equally a flag day.** When this branch moved `pypi_index_url` and its two companion keys out of `SITE_FIELDS` into `values`, any site profile **still carrying those three top-level keys** (from an earlier revision of this branch) is **rejected outright** by new code—the exact same incompatibility window in reverse. Deployments migrating to `values` must delete the old top-level keys in the same edit rather than leaving them in both places; leaving stale top-level keys prevents any new run from starting.

The rule is therefore strict: **only fields that must be globally mandatory or structurally validated belong at the top level of a site profile; every additive site value goes into `values`.** Putting the three PyPI keys in `values` decouples code checkouts from shared site-profile updates with zero rejection window, and `load_site`'s unknown-field error message explicitly points operators to `values`.

---

## 3. Image Identity and Caching Without Push

### 3.1 Identity: Image ID (Empirically Verified)

Empirically verified on the control host (`docker 26.1.3`, API 1.45):

* A locally built image that has never been pushed has `RepoDigests: []` (for example, `multivac-rsi-promptfoo:0.125.1` → `[]`) and possesses only an `Id`;
* `Id` has the form `sha256:a78a33049bf2…` (64 lowercase hex digits, the SHA256 digest of the image config JSON);
* **`docker run <that sha256:…>` executes directly** (verified `rc=0`). It can therefore be passed directly as `lease.image` without needing a tag.

Accordingly:

* In an unpushed assembled receipt entry, `image` is set to **`sha256:<64hex>`** (the local image ID) rather than `repo@sha256:…`;
* Receipt entries carry the following assembly metadata:

```json
{
  "role": "train", "adapter": "trl",
  "image": "sha256:a78a33049bf2…",
  "source": "local_build_unpushed",
  "daemon_id": "6ec57297-9d4b-4e94-9ff4-5cfc80471498",
  "docker_endpoint": "unix:///var/run/docker.sock",
  "assembly_key": "…", "lock_sha256": "…", "base_image": "…@sha256:…",
  "packages": {"trl": "1.17.1", "…": "…"},
  "requested_packages": {"trl": "latest", "torch": "keep"}
}
```

* `daemon_id` is read via `docker info --format '{{.ID}}'` (empirically a UUID). `docker_endpoint` records only the endpoint string, never credentials.
* `verify_run_images` validation: when `source == "local_build_unpushed"`, `image` is validated against `^sha256:[0-9a-f]{64}$`; in all other cases (including legacy receipts without a `source` field), it continues to require `repo@sha256:…`.
* Existing `prepare` (Path B) adds `"source": "built_and_pushed"`, while `verify_existing` (Path A) already writes `"prebuilt_verified"`. Legacy receipts lacking `source` are treated as registry-pushed digests.

### 3.2 Cache: Base Image Digest + Lock Hash

The **assembly key** is the SHA256 of canonical JSON over:

* `base_image` (digest)
* `python`
* SHA256 of `requirements.lock`
* `remove_packages` (sorted)
* Dockerfile template version constant (if the template changes, cached images are invalidated)
* Smoke command configuration

On-daemon representation (empirically, existing locally built images carried no labels, so this label namespace is clean):

* Local tag: `multivac-rsi-assembled:<role>-<adapter>-<first-12-chars-of-key>`
* Labels: `multivac-rsi.assembly.key`, `multivac-rsi.assembly.lock`, `multivac-rsi.assembly.base`, and `multivac-rsi.assembly.run` (the run ID that first built the image, for human inspection only)

**Cache reuse rule**: if an image carrying a matching `multivac-rsi.assembly.key` label already exists on the target daemon, skip `docker build` and reuse its image ID directly. However:

* `_probe` (reading back every installed package version) **runs every time**, taking only a few seconds;
* `_smoke` runs according to `smoke.on_cache_hit` (default `"always"`; configurable to `"once"`, with the receipt recording which policy executed).

**The cache key hashes the resolved lockfile, not `"latest"`**: two runs launched an hour apart when upstream publishes a new release will legitimately produce two distinct images. That is the inherent storage cost of resolving once per run and must remain visible in the cache inventory (Section 7). Caching skips duplicate builds, not resolution—computing the assembly key requires the lockfile, which comes from resolution.

---

## 4. Platform Checks: Reject Before Launch

An unpushed image exists exclusively on the Docker daemon that built it. The platform must therefore block any "image built on A, container scheduled on B" mismatch **before acquiring any lease**, enforced across two pre-lease layers:

### Layer 1: `launch_readiness`, Pure Configuration

A `framework_images` check runs inside `launch_readiness`. Because it inspects configuration alone without contacting a Docker daemon, it runs even before image assembly:

1. Whenever any image slot in the run is locally built and unpushed (either configured with an unpushed `assemble` block or carrying `source == "local_build_unpushed"` in the receipt):
   * The run's `compute.backend` must be a backend that **executes containers directly on a single Docker daemon**. Among built-in backends, only `docker` qualifies; `rjob`, `local`, and `mock-*` are rejected immediately. Custom compute factories supplied via `plugins.compute` qualify only if they explicitly declare `runs_images_on_docker_endpoint()`.
   * Endpoints must match identically: the assembly target endpoint is derived directly from the backend's `compute.options.docker_bin` / `DOCKER_HOST`, guaranteeing literal equality. **There is no separate knob to "build somewhere else"**—assembly always targets the exact daemon that will run the containers.
   * When the Docker endpoint is not a local Unix socket (`-H tcp://…`, `ssh://…`, or a remote endpoint), runs with unpushed images are **rejected by default** due to the silent bind-mount failure documented in Section 5.3. Launch proceeds only if configuration explicitly sets `remote_endpoint_paths_identical: true`, which is recorded in the receipt.
2. Rejection messages report only `role`, `adapter`, `backend`, and endpoint type, without leaking sensitive site values.

Because a run has a single top-level compute backend (`run_config.py:1514` constructs one backend, and evaluations share `context.compute`), checking the top-level backend covers standard configurations. Two plugin extension points require explicit handling:

* A task setup can register custom compute factories via `configure_compute(resolver)`, and an evaluation plugin can configure its own device inside plugin options (for example, `container_compute: {"backend": "rjob-container", …}`). The platform cannot introspect arbitrary opaque plugin option dictionaries.
* Plugins are therefore offered a declarative hook `declared_image_endpoints()`, parallel to `required_environment()`; endpoints declared via this hook are validated alongside the top-level backend, while undeclared private plugin endpoints cannot be checked statically. **This is a known static-analysis boundary**, documented explicitly rather than papered over.

### Layer 2: Receipt Verification, Still Before Any Lease

`verify_run_images` (`run_config.py:1562`) already runs prior to `Host` construction and before any `lease()` call. An additional check runs right there:

* Using the backend's `docker` argv, query `docker info --format '{{.ID}}'` once and compare it against `daemon_id` in every `local_build_unpushed` receipt entry. Any mismatch aborts launch.
* This catches two cases Layer 1 cannot detect from static config alone: resuming a run directory on a different host (where `unix:///var/run/docker.sock` looks identical as a string, but the underlying daemon UUID differs), and a Docker daemon whose storage was wiped and reinstalled.

---

## 5. Remote Daemon (`DOCKER_HOST`): Empirical Findings

Empirical evidence log: `docs/evidence/2026-11-19-remote-docker-daemon.json` (experiments M1–M12).

### 5.1 Test Methodology

The question under test was whether `docker.py` (`DockerSiblingBackend`) can point at another machine's Docker daemon to both build and run there. We initially attempted to provision a 0-GPU privileged `rjob` worker as the remote host, but **all three submissions remained unschedulable** (0-GPU quota group privileged, CPU quota group privileged, and CPU quota group unprivileged), all stuck at `0/0 tasks in gang unschedulable: pod group is not ready, 1 minAvailable ()` before being stopped. Because the unprivileged control submission failed identically, `privileged` mode was not the cause (M11).

Instead, we stood up **a separate `dockerd` inside a container on the local host** to act as "daemon B": it had an independent daemon UUID, an isolated image store, and **an independent filesystem mount namespace** (with `--data-root /dind/data`, a path that does not exist on the client host). It reproduced every structural property of a remote daemon.

### 5.2 What Works

| Capability | Empirical Result |
| --- | --- |
| Backend accepts explicit endpoint | **Works with zero code changes.** `docker_bin` is already a compute option (`compute.options.docker_bin`), and `DockerSiblingBackend(docker_bin=[..., "-H", ...])` succeeded across `provision`, `status`, `exec`, `copy_in`, and `destroy` (M1, M7, M8) |
| Remote build | **Works.** `docker -H <B> build --network=none` streams the build context over the API to daemon B (classic builder, no `buildx` required). A `FROM scratch` build completed offline with zero pulls (M3) |
| Image identity isolation | Built image had `RepoDigests=[]` and `Id=sha256:<64hex>`, returning **`No such image` on daemon A** (M3, M4)—confirming the premise of Sections 3 and 4 |
| Transfer without registry push | `docker save \| docker -H <B> load` works, though it requires streaming the entire multi-gigabyte tarball per daemon per run (M5) |
| File streaming | `copy_in` / `docker cp` streams tar archives over the Docker API and **works seamlessly across endpoints** (M8) |
| Missing GPU runtime | Fails loudly with `could not select device driver "" with capabilities: [[gpu]]` rather than silently degrading to CPU (M9) |

### 5.3 What Breaks (The Decisive Finding)

**Bind mounts are resolved in the daemon's filesystem namespace, and missing paths fail silently.** (M6, M7)

When bind-mounting (`-v`) a client-side **file** path into a container on daemon B: on the client host it was an 18-byte regular file, whereas `stat` inside the container reported **`directory 6`**—seeing that the source path did not exist in its own namespace, `dockerd` **silently created an empty directory** without raising an error. Only a subsequent `cat` failed with `Is a directory`.

Running through `DockerSiblingBackend` made the failure mode unmistakable (M7):

* `provision` succeeded, `status` reported `RUNNING`, and `exec` returned exit code `0`;
* Host wrote `seeded-by-host.txt` into `host_mount_path(h)`;
* Inside the container, `/workspace/mount_space` was **an empty directory**, and reading `seeded-by-host.txt` failed with `No such file or directory` (`rc=1`).

In short: **the lease appears completely healthy, yet Host and container do not actually share a workspace**. Submission workspaces, evaluation read-only mounts, and model directories all silently turn into empty directories—producing corrupted evaluation/training outcomes rather than clean launch rejections.

**Furthermore, backend capability probes inspect the client machine rather than the remote daemon.** As `compute/devices.py` states explicitly: *"Backends running on this machine (`local`, `docker`) detect `/dev/kvm`; a remote scheduler's backend declares it from its configuration."* Querying `capabilities().devices` against daemon B returned the control host's devices (M12). By design, `docker` is a local-machine backend.

### 5.4 Usefulness for GPU Training: None

Unpushed local assembly (`Path C`) cannot serve GPU training on this cluster for three independent reasons:

1. **No persistent remote GPU Docker daemon exists to target.** GPU nodes at this site are allocated exclusively as ephemeral `rjob` leases; there is no standing GPU `dockerd` reachable via `DOCKER_HOST`. Nor does the site profile define `container_device_*` values—the `rjob-container` device is not deployed at this site (M11).
2. **Nested `dockerd` cannot pass `--gpus` through.** The only image at this site containing `dockerd` lacks the NVIDIA Container Toolkit (`nvidia-container-cli`, `nvidia-container-runtime`, and `nvidia-smi` are absent; M10), so any nested daemon started inside it hits the M9 GPU driver error.
3. **The lifecycle order is inverted.** A daemon inside a privileged `rjob` worker lives and dies with that job lease. Building on it would require acquiring a GPU lease *before* resolving and building—inverting Section 2's invariant of resolving once before any lease—and because the daemon disappears when the lease ends, every run would rebuild a ~34 GB training image onto `vfs` storage from scratch (which Section 7 shows will not fit anyway).

**Conclusion: Path C (unpushed local assembly) applies strictly when containers run on the controller's own local Docker daemon—i.e., single-host `docker` backend workloads.** Serving cluster GPU training requires pushing the assembled image to the deployment's private registry (Path D, Section 7.5).

### 5.5 Resulting Design Trade-Offs

* No separate "build endpoint" knob is exposed; assembly always builds on the exact daemon configured to run the containers (Section 4).
* Whenever the backend's Docker endpoint is not a local Unix socket, runs using unpushed assembled images are **rejected by default**, citing the M6/M7 silent bind-mount failure mode. Launch is permitted only if configuration explicitly declares `remote_endpoint_paths_identical: true` (asserting that client and daemon share an identical filesystem mount layout, e.g., GPFS mounted at identical paths on both hosts), and that assertion is recorded in the receipt. This is a narrow escape hatch for shared-filesystem topologies, not a recommended setup.

---

## 6. Functional Smoke Test: One Training Step on the Target Architecture

### 6.1 Why Version Probing Alone Is Insufficient

`_probe` queries `importlib.metadata.version(...)`, checking package metadata only. When `fla 0.4.1` is installed atop `torch 2.10`, both version metadata strings look valid and even `import fla` may succeed, yet executing a single backward pass crashes because custom kernels mismatch PyTorch's C++/CUDA ABI. The legacy `smoke_command` ran a bare argv inside `docker run --rm --network=none` with no GPU, no bind mounts, and a 300-second ceiling—enough for `import trl`, not enough to run one real training step.

### 6.2 `smoke` Becomes an Object

```json
"smoke": {
  "command": ["/usr/local/bin/python", "/opt/multivac-rsi/smoke/one_step.py"],
  "files": { "/opt/multivac-rsi/smoke/one_step.py": "smoke/trl_one_step.py" },
  "mounts": [ { "source": "{site:…}/tiny-model", "target": "/models/tiny", "read_only": true } ],
  "env": { "HF_HUB_OFFLINE": "1" },
  "gpu": 1,
  "network": "none",
  "timeout_s": 900,
  "on_cache_hit": "always"
}
```

* `command`: retains existing validation rules (must invoke the configured Python interpreter or an absolute executable path).
* `files`: mapping of `{target_path_under_smoke_dir_or_filename: relative_path_under_config_dir}`. The platform stages these files into a temporary directory under the run directory and bind-mounts them read-only at `/opt/multivac-rsi/smoke/<filename>` **without baking them into image layers**: images hold libraries, whereas smoke scripts belong to task/run validation and should not pollute cached image layers. User `mounts` are forbidden from shadowing `/opt/multivac-rsi/smoke`.
* `mounts`: read-only bind mounts with absolute paths, used to expose a tiny local model or fixture dataset.
* `gpu`: when `> 0`, passes `--gpus <n>` to `docker run` during post-build smoke execution.
* `network`: defaults to `"none"`. Any mode other than `"none"` must be requested explicitly and must be supported by the backend's declared capabilities.
* `timeout_s`: defaults to `300` (matching legacy behavior); typical one-step training smoke tests use `600`–`1800`.
* `on_cache_hit`: `"always"` (default) or `"once"`.

**Smoke scripts belong to the task/config, not the platform core.** `Multivac-RSI` does not hardcode "how to run one training step for framework X"—consistent with the platform-wide "nothing task-specific is built in" principle. The platform simply stages the script, executes the configured container invocation, and enforces a zero exit code.

### 6.3 Failure Rejects Launch

* If `_probe` or `_smoke` fails, `assemble_run_images` raises an exception and aborts the run before any compute lease is requested, reporting the exit code and the tail of `stderr`.
* **No silent fallback.** Even when `fallback_image` (a digest string) is specified in schema validation, silent fallback is never performed transparently (see Section 10.6: automatic fallback execution is intentionally left unwired in Phase 2; if wired in the future, the receipt must record `"assembly_outcome": "fallback"` along with the failure reason and surface it in the run report so results are never mistaken for `"latest"`).
* A smoke test requesting `gpu > 0` **cannot run** on a GPU-less build daemon (such as a CPU-only control host). In that case, the platform rejects assembly outright rather than silently downgrading to a CPU smoke test.

---

## 7. Disk Gate and Cache Inventory

### 7.1 Empirical Baseline (Control Host, 2026-11-19)

| Metric | Observed Value |
| --- | --- |
| Docker data root | Directory on data volume (`overlay2`) |
| `/data` volume | 400 GB total, **~30 GB free** (93% full) |
| Root filesystem `/` | 100 GB total, 97% full |
| Stored Docker images | **164 images totaling 289.9 GB, of which 289.7 GB (99%) had zero container references** |
| Dangling images | 63 |
| Single GPU training image | **~34 GB** (`llamafactory`, `openrlhf`, `unsloth`, `verl`, and `trl-peft-gpubase` are all in this range) |

In short: **the control host could not even fit one additional 34 GB GPU training image**. Manual Path B builds had already filled `/data` to 93%, with 99% unreferenced. Automated runtime assembly must therefore enforce a pre-build disk gate before writing anything, lest the first GPU image build exhaust disk space on the control host.

### 7.2 Pre-Build Disk Gate

Before building an image:

1. Query `docker info --format '{{.DockerRootDir}}'` to locate the daemon's storage directory;
2. Measure available bytes with `os.statvfs(docker_root_dir)`—**do not use `docker system df`**, which took over 2 minutes on this host across 164 images and is far too slow for the launch path;
3. Compute required bytes: `required = wheelhouse_bytes * expansion_factor + min_free_gb`
   * `expansion_factor` defaults to `3.0` (accounting for wheel extraction plus pip/layer copies);
   * `min_free_gb` defaults to `20` (meaning **at least this much free space must remain after the build**); minimum allowed value is `1`, and setting `0` is rejected—when `wheelhouse_bytes` is small, `min_free_gb: 0` would collapse `required` toward `0`, turning `free >= 0` into a tautology that can never reject while falsely recording `checked: true` in the receipt;
   * Base image size is excluded because the base image must already reside locally on the daemon (see below), so its blocks are already allocated.
4. If `free < required`: **reject immediately**, reporting the directory path, free space, required space, formula breakdown, and which role/adapter was about to build. Never delete images or prune storage automatically.
5. When the Docker endpoint is not a local socket, `DockerRootDir` resides on another host and cannot be inspected via local `statvfs`: record `disk.checked = false` with the reason in the receipt rather than fabricating an estimate.

Configurable fields (under the assembly spec's `disk` block): `expansion_factor` and `min_free_gb`. Two parameters suffice without double-counting.

Alongside `free_bytes` and `required_bytes`, the receipt records `headroom` (`free_bytes / required_bytes`). Why record headroom: a passing build under ample disk space does not by itself prove tight-disk rejection works—in `docs/evidence/2026-11-19-assembled-trl-latest.json`, `headroom` was `3.57`. Recording the ratio lets anyone auditing a receipt see immediately how much margin existed rather than over-interpreting `checked: true`.

**Base images are never pulled automatically.** The digest-pinned `base_image` must already exist on the target daemon (`--pull=false`); otherwise assembly aborts immediately and names the missing image. Every base-image byte on a host therefore traces back to an explicit operator command, keeping pip wheel resolution as the sole inbound network fetch.

### 7.3 Inventory: List Only, Never Delete

CLI subcommand:

```
python -m multivac_rsi.framework_images cache --list [--json]
```

For every local image carrying the `multivac-rsi.assembly.key` label, this lists:

* Tag, image ID, size, and creation timestamp
* `assembly_key`, `lock_sha256`, and `base_image`
* Whether any container currently references the image
* Whether any run directory under `runs_root` still references this image ID in its `framework_images.json`—**the primary signal an operator needs to judge whether an image is safe to remove**

Plus a summary footer showing `DockerRootDir`, free disk space, and total size of assembled images.

Policy: **the platform never executes image deletion**. Passing `--removal-script` can emit candidate `docker image rm …` commands into a script file for human review and manual execution, never run automatically or inside a run.

---

## 7.5 Optional Push (Disabled by Default): For GPU Leases

### 7.5.1 Why It Is Needed

As verified empirically (Section 5, M4), **an image built on one Docker daemon returns `No such image` everywhere else**. Cluster GPU jobs (`rjob`) pull container images by digest from a container registry and cannot see any daemon's local image store. Consequently, "build locally without pushing" (Path C) cannot run cluster GPU training jobs—the primary limitation established in Section 5.4.

Adding an optional registry push closes that gap cleanly: once pushed to this deployment's private registry, cluster leases pull the assembled image by digest identically to a Path A prebuilt image. Path D is simply Path C plus one verified push step.

### 7.5.2 Configuration

```json
"assemble": {
  "base_image": "{site:gpu_base}",
  "python": "/usr/local/bin/python",
  "version_package": "trl",
  "packages": { "trl": "latest", "torch": "keep" },
  "push": { "repository": "{site:user_images}" }
}
```

* **Disabled by default.** Without a `push` block, assembly runs Path C with zero behavior change.
* `repository` must come from a `{site:NAME}` placeholder: registry hostnames and paths are deployment-specific facts that **must never appear as literals in git-tracked files** (enforced by `scripts/site_leak_check.py`). Validation requires a bare repository reference (`host[:port]/path`) **with no `:tag` and no `@sha256:…` digest**—the tag is derived deterministically from the assembly key, and the digest is assigned by the registry.
* Example fragment: `examples/config_fragments/training_trl_assembled_pushed.json`.

### 7.5.3 Execution Order and Rationale

```
resolve (sole inbound network step)
  → disk gate
  → offline build (--network=none --pull=false)
  → probe: read back installed package versions from the built image
  → smoke: run configured one-step functional smoke test inside the image
  → push
  → read back registry-assigned RepoDigest
  → probe that registry digest reference one more time
  → bind lease.image to repo@sha256:<digest>
```

* **Push happens only after local verification passes.** Only an image that has already passed version probing and functional smoke testing ever reaches the shared registry. If smoke fails, nothing is pushed (covered by unit tests).
* **Leases always bind by digest, never by tag.** Tags are mutable pointers; a run recorded by tag cannot be faithfully reproduced from its own receipts.
* **Probe again after push.** Up to the push step, verification tested the local image ID, whereas cluster workers will pull whatever the registry serves under `repo@sha256:<digest>`. After pushing, the platform inspects `RepoDigests`, requires exactly one digest entry matching the target repository (refusing to fall back to a tag reference), and runs `_probe` against that `repo@sha256:…` reference.

### 7.5.4 Tags: One per Assembly Key per UTC Day, Never Overwritten

**A second push for the same assembly key on the same UTC day reuses the existing tag rather than failing.** An earlier iteration rejected any existing tag outright, which meant a hierarchical run—or multiple sibling child runs launched within the same minute—failed from the second child onward, an outcome far worse than the duplicate push it sought to prevent. Current behavior: when the target tag already exists in the registry, the platform `pull`s it, reads back its `multivac-rsi.assembly.key` image label, verifies full equality against the current 64-character assembly key, and probes the pulled digest just like a fresh push; if the key matches, it reuses that digest and sets `reused_existing_tag: true` in the receipt; if the key differs, it aborts immediately (since only the first 12 hex characters appear in the tag name and the registry is shared, prefix collisions or foreign tags are strictly rejected). **Under no circumstances is an existing registry tag ever moved or overwritten.**

A push operation **computes the UTC date string exactly once**: previously, helper calls recomputed the current UTC date independently, so a push starting at `23:59:50 UTC` and finishing after midnight could push under yesterday's tag while recording tomorrow's tag in the receipt—leaving `digest` valid for leases while pointing `tag` / `reference` at a nonexistent name. Check, tag, push, and receipt generation now share a single captured UTC date string.

Tag format: `multivac-rsi-<role>-<adapter>-<UTC-YYYYMMDD>-<first-12-chars-of-assembly-key>`.

* Because the assembly key hashes content (base image + Python path + resolved lockfile + Dockerfile template version + smoke config), two runs resolving to the exact same lockfile map to the same tag on a given day, while the embedded UTC date tells human operators browsing the registry when the image was produced.
* **Before pushing, the platform checks whether the tag already exists in the registry** (`docker manifest inspect`, read-only without pulling layers unnecessarily when absent). In the initial strict mode before same-key reuse was added, an existing tag aborted with guidance to either reference the pushed digest via Path A or wait for the next UTC day; with verified same-key reuse (above), identical assembly keys reuse the existing tag cleanly while mismatched keys are still rejected without ever overwriting the tag.
* Within a single run directory, receipts are persisted after each assembled slot completes, so restarting an interrupted run takes the already-recorded receipt fast path without even re-running resolution; registry tag detection specifically guards concurrent runs or fresh run directories resolving to an identical lockfile on the same UTC day.

### 7.5.5 What the Receipt Records

```json
{
  "role": "train", "adapter": "trl",
  "image": "{repository}@sha256:…",      // Used by compute leases
  "source": "assembled_and_pushed",
  "local_image_id": "sha256:…",          // Locally built image ID
  "pushed": { "repository": "…", "tag": "…", "reference": "…",
              "digest": "…@sha256:…", "readback_probe": "ok",
              "reused_existing_tag": false },
  "requested_packages": { "trl": "latest", "torch": "keep" },   // What was requested
  "packages": { "trl": "1.18.0", "torch": "2.9.1+cpu" },        // Resolved primary packages
  "install_set": { "trl": "1.18.0", "datasets": "5.2.0", "…": "…" },  // Complete resolved pin set
  "kept_from_base": { "torch": "2.9.1+cpu" },
  "constraints_sha256": "…", "proxied_egress": true,
  "pypi_source": { "mode": "host", "index_url": "…", "index_from": "file",
                   "config_files": ["/etc/pip.conf"], "env_vars": [], "no_proxy": ["…"] },
  "disk": { "checked": true, "free_bytes": …, "required_bytes": …, "headroom": 3.57 },
  "assembly_key": "…", "lock_sha256": "…", "resolution_dir": "train.trl.2"
}
```

**Everything `"latest"` resolved into is recorded completely in the receipt, not just top-level package versions.** Explicitly requested packages are only part of the story: `install_set` captures **every** transitive package pinned by resolution (in live testing, 9 wheels were resolved when only `trl` was requested as `"latest"`), `kept_from_base` records the base-image versions converted into `==` constraints, `constraints_sha256` hashes the constraints file, and `pypi_source` records which index answered (including, in `"host"` mode, **which config file or environment variable on that host supplied it**). The hash-pinned `requirements.lock` itself remains in `resolution_dir` alongside its `lock_sha256`, while the receipt alone is self-sufficient to tell an auditor everything that was installed without digging through subdirectories.

For entries with `source == "assembled_and_pushed"`, `verify_run_images` applies the **exact same registry digest validation** (`repo@sha256:…`) used for Paths A and B; only `local_build_unpushed` entries use bare `sha256:<64hex>` validation.

### 7.5.6 Changes to Platform Checks

Section 4's rule binding unpushed images to a local Docker compute backend applies strictly to **unpushed** assembly blocks:

* Assembly block has `push` → no restriction on `compute.backend`. `compute.backend` can be `rjob`, enabling cluster GPU training.
* Assembly block has no `push` → Section 4's rules apply unchanged (backend must execute containers on the local Docker daemon over a local Unix socket).
* Mixed run containing both pushed and unpushed assembly blocks → **any unpushed slot still binds the entire run to its local Docker daemon** (covered by unit tests). Rejection messages now suggest adding a `push.repository` block as an explicit remediation path.
* `verify_unpushed_daemon` checks only `local_build_unpushed` entries—pushed images live in the registry by digest, so local daemon UUIDs are irrelevant to them.

**Builds still execute on the controller's own Docker daemon.** Because `rjob` has no `docker_bin` option, assembly uses the local `docker` CLI discovered on the control host. In short: the control host builds and pushes; cluster workers pull by digest and execute. The control host must still have `base_image` present locally (Section 7.2: base images are never pulled automatically).

### 7.5.7 After Push, the Local Copy Appears Only in the Inventory

Once an image has been pushed, an immutable copy of its bytes resides in the private registry addressable by digest—making its local daemon copy **the easiest class of cached image to reclaim without losing data**. `cache --list` adds a `pushed_as` column (cross-referenced from run directory receipts), and `--removal-script` includes unreferenced pushed images in the generated cleanup script (provided no local container is using them). **The platform still never deletes images itself**; the generated script is strictly for human review and execution.

---

## 8. Explicit Non-Goals

* No shared-filesystem Python virtualenvs or conda/tarball environment bundles.
* No pushing to external/public registries outside this deployment's own private registry (`repository` must resolve from the site profile).
* No overwriting existing registry tags, and no automatic deletion of local images.
* No automatic silent fallback to an older image when smoke testing fails (Section 10.6).
* No automatic floating/updating of `base_image` (always an operator-pinned digest).
* No re-evaluating `"latest"` across generations of a run chain.
* No automated `docker image rm` or `docker system prune` executed by the platform.

---

## 9. Implementation File Map

| File | Purpose |
| --- | --- |
| `src/multivac_rsi/image_assembly.py` (**new**) | `SmokeSpec`, `PushSpec`, `PypiSource`, and `AssembleImageSpec` (schema + validation); `extract_image_assembly` and `pending_section`; `check_image_endpoints` + `declared_image_endpoints` plugin hook; `verify_unpushed_daemon`; `LocalImageAssembler` (resolve → lock → disk gate → offline build → probe → smoke → optional push → digest readback & re-probe); `assemble_run_images`; `cache_inventory` |
| `src/multivac_rsi/framework_images.py` | Exports `DIGEST_IMAGE`, `PACKAGE_NAME`, `CONSTRAINT_LINE`, `sha256_file`, and `smoke_argv` for reuse by runtime assembly; `SOURCE_*` constants; stamps `source: "built_and_pushed"` in `prepare`; updates `verify_run_images` to validate `sha256:<64hex>` when `source == "local_build_unpushed"` and `repo@sha256:…` otherwise; adds `cache` CLI subcommand (`--list` / `--removal-script`) |
| `scripts/launch_example.py` | Forwards `--site` to the controller process via `MULTIVAC_RSI_SITE_PROFILE` (`controller_env`) |
| `src/multivac_rsi/run_config.py` | `_training_adapters` reads unresolved sections via `pending_section`; `launch_readiness` adds the `framework_images` check; `_run_from_config` invokes `assemble_run_images` prior to `_launch_factories`; adds daemon UUID verification right after `verify_run_images` |
| `src/multivac_rsi/site_profile.py` | Single targeted change: when `load_site` rejects unknown top-level fields, it names the offending keys and directs operators to `values` for additive site configuration. PyPI index URLs are not top-level fields here (see §2.4.1) |
| `examples/sites/example.json` | Adds placeholder entries `pypi_index_url`, `pypi_extra_index_urls`, and `pypi_trusted_hosts` under `values` so tracked config fragments pass template-binding tests (`tests/test_site_values_stay_local.py`) |
| `examples/config_fragments/` | `training_trl_assembled.json` (unpushed Path C) and `training_trl_assembled_pushed.json` (pushed Path D) |
| `examples/run_configs/` | `assemble_trl_one_step.py` (one-step training smoke script example) and `assemble_trl_constraints.txt` |
| `tests/test_image_assembly.py` | 88 unit and integration tests covering: both `pypi_source` shapes and missing-field rejection, space-separated plural keys, end-to-end `{site:NAME}` binding via `bind_values`, loading shipped fragments through the launcher's own staging flow (`derive_launch` + staging), propagation of the launch site profile and hard rejection on unreadable profiles, same-key same-day tag reuse vs collision/impostor rejection, environment variable precedence over config files and rejection when provenance cannot be recorded, template binding and parsing of shipped fragments, single UTC date capture across a push, rejection of zero/tautological disk gates; ordering of assembly after `claim_ownership` and first heartbeat (using an instrumented claim stub), verifying a losing controller leaves no `framework_assembly/` behind, verifying clean directory re-claim after assembly exceptions and confirming `runtime_failure.json` is intentionally absent at that pre-Host stage, verifying `validate_research_bindings` runs both pre-claim and post-assembly with post-assembly observing resolved images; schema validation, request key sensitivity to referenced file contents, pending placeholder views for unresolved sections, endpoint and backend rejection rules, plugin endpoint hooks, `"keep"` conversion into base-version constraints, never pulling base images, offline build and image labels, probe-on-cache-hit behavior, launch rejection on smoke failure, missing smoke mount rejection, no re-resolution on second launch in the same directory, rejection on mutated assembly requests, resuming resolution strictly from the second adapter if the first succeeded and the second failed, shared run-chain directories, disk space gate math, daemon UUID verification, list-only cache inventory, and the full registry push test suite (Section 7.5) |
| `wheel` | Any modification under `src/multivac_rsi` requires rebuilding the `agent-runner` wheel from a clean `git archive HEAD` export in a dedicated commit |

Why introduce a dedicated module rather than appending to `framework_images.py`: `framework_images.py` was already 657 lines long, and its two existing workflows (`prebuilt` and manual `resolve` + `prepare` + `push`) form a self-contained unit—its `FrameworkImageSpec` requires a registry-qualified tag because `prepare`'s final three steps are built specifically around unconditional pushing. Housing Paths C and D in `image_assembly.py` while importing shared validation primitives and probes is cleaner and more honest than threading `if not push:` conditionals throughout `framework_images.py`.

---

## 10. Phase 2 Implementation Notes (Landed Trade-Offs)

### 10.1 Configuration Is Not Mutated on Disk When `lease.image` Is an Object

Resolution outputs are never written back over the user's run configuration file, nor replaced with on-disk placeholders beforehand: `extract_image_assembly` reads the assembly object directly, leaving the saved configuration snapshot as a faithful record of **what was requested** (`{"demo": "latest", "torch": "keep"}`), while the receipt records **what was produced**. `assemble_run_images` returns a **new** in-memory `RunConfig` instance (via `dataclasses.replace`) in which every assembled `lease.image` holds its concrete resolved image reference and `version`, `dependencies`, and `python` hold their probed values. From that point forward, downstream runtime code observes a `RunConfig` indistinguishable from a prebuilt-image run, and `verify_run_images` runs the exact same validation logic.

### 10.2 How Static Readiness Checks Handle Unresolved Configuration

`launch_readiness` sums resource leases declared across configuration, expecting `version` on training adapters and a string `image` on every lease. For unresolved assembly blocks, it inspects a synthetic copy returned by `pending_section()` where `lease.image` = `"multivac-rsi-pending-assembly"` and `version` = `"pending-assembly"`. Neither string is a valid image or version anywhere—no daemon has an image by that name and no package release matches that version—so any code path that accidentally bypassed `assemble_run_images` will fail loudly rather than silently running the raw base image. This synthetic copy is never persisted to disk.

### 10.3 Scope: Training and Inference Only, Excluding Evaluator Runtime Images

Runtime assembly is supported on `lease.image` under `training` and `inference` (including every entry in `alternative_adapters`). Assembling the evaluation target's `evaluator_runtime.execution.lease.image` **was intentionally deferred in this phase**: that field originates inside the task package rather than the top-level run configuration, so rewriting it would require splitting image assembly into two separate phases before and after `setup.prepare_package`. Evaluator images continue to use digest strings (Paths A and B). Documented explicitly as a scope boundary rather than partially stubbed.

### 10.4 Files Referenced by Configuration: Beside the Config or Inside the Run Snapshot

Source paths for `constraints` and `smoke.files` accept two forms (both strictly forbidding `..` traversal and symlinks):

* **Relative path**—resolved relative to the directory containing the run configuration file (unchanged). Used by hand-authored run configurations where auxiliary files sit alongside the config JSON.
* **`{config_dir}/NAME`**—reusing the existing `{config_dir}` variable: during direct invocation `RunConfig.load` expands `{config_dir}` to the configuration file's own directory, whereas launches via `scripts/launch_example.py` expand `{config_dir}` to the example's directory **inside the immutable code snapshot** (`derive_launch`).

Why the `{config_dir}` form is essential (empirically discovered): `launch_example.py` writes the site-bound configuration JSON into a staging directory next to `records/` and launches the controller from there, meaning paths "relative to the run config file's directory" resolve inside that empty staging directory—which previously caused **every assembly block using `constraints` or `smoke.files` to fail file lookup when launched via `launch_example.py`**. Because the code snapshot is dedicated to this run and immutable for its entire lifetime, files inside the snapshot are just as trustworthy as files sitting beside a handwritten config. Only those two roots are permitted; arbitrary absolute paths outside both roots continue to be rejected with an error naming both allowed boundaries.

Accordingly, both shipped config fragments reference `{config_dir}/assemble_trl_constraints.txt`, and `tests/test_image_assembly.py` includes an end-to-end test exercising the launcher's exact `derive_launch` + staging directory + `RunConfig.load` code path.

### 10.5 Plugin-Selected Compute Devices Use Explicit Hooks Rather Than Guessing

The platform can directly inspect the run's top-level `compute` block. Because plugins may select private compute devices inside opaque plugin options (`container_compute` in evaluation plugin options, or `configure_compute` in task setups) that the platform cannot enumerate generically, plugins declare any additional image-running endpoints via `declared_image_endpoints()`—matching the declarative pattern of `required_environment()`. Declared endpoints are checked alongside the top-level backend; undeclared plugin-private devices remain outside static checking, **documented here explicitly as a known boundary**.

### 10.6 Smoke Failure Always Rejects Launch

Whenever `_probe` or `_smoke` fails, `assemble_run_images` raises immediately and halts the run prior to any compute lease. In Phase 2, `fallback_image` is validated syntactically (must be a digest reference) if present, but **automatic fallback execution is intentionally not wired**: we prefer a clean launch rejection over a run that silently falls back while appearing normal at a glance. Operators who want to fall back update the configuration digest explicitly and relaunch.

### 10.7 Cache Hits Still Run Version Probes

Hitting the local image cache (matching the `multivac-rsi.assembly.key` label) skips `docker build` only; `_probe` still executes on every run so the receipt attests to what the daemon's image actually contains right now rather than trusting historical metadata blindly. Smoke execution follows `on_cache_hit`: `"always"` by default, or skipped on cache hit when set to `"once"` (recording `smoke: "skipped_on_cache_hit"` in the receipt).
