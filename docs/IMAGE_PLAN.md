# Multivac-RSI Image Plan

This document specifies **which container images are needed, their respective responsibilities, how they are built and distributed, and their recommended rollout sequence**.  
Basis: conceptual architecture consensus, `COMPATIBILITY_PROTOCOL`, `PJLAB_ADAPTER_DESIGN`, Phase 1 ("pluggable open-source harnesses"), and the already-landed `multivac-rsi-agent-runner:dev` (stub) image.

Non-negotiable principles:

1. **Logical kernel != physical image**: images exist solely to serve execution roles (`runner` / `builder` / `train` / `sandbox`), without hardcoding RSI semantics into any container layer.
2. **Isolation first**: never expose the host Docker socket, raw host workspaces, or registry credentials to the agent.
3. **Honest capability reporting**: when an image lacks GPU access, nested image building, or persistent sessions, the backend adapter's `capabilities()` must declare those limits truthfully and refuse incompatible leases.
4. **Pluggable, open-source harnesses**: DeepSeek Harness, Codex, and sibling engines integrate as **image variants or isolated install layers** so the platform is never locked to a single product.
5. **Strict separation of build and runtime**: an agent may author a `Dockerfile`, whereas actual `docker build` and registry push operations execute inside an isolated builder image or on the adapter side.

---

## 1. Image Family Overview

```text
                    ┌─────────────────────────┐
                    │  registry.example       │
                    │  (or registry-v2 ...)   │
                    └───────────┬─────────────┘
                                │ pull by digest
        ┌───────────────────────┼───────────────────────┐
        ▼                       ▼                       ▼
┌───────────────┐     ┌─────────────────┐     ┌──────────────────┐
│ agent-runner  │     │ image-builder   │     │ role runtimes    │
│ (+ harness    │     │ (rootless /     │     │ train / env /    │
│  variants)    │     │  DinD-in-rjob)  │     │ heval / sandbox  │
└───────┬───────┘     └────────┬────────┘     └────────┬─────────┘
        │                      │                       │
        │    WorkContainer     │  build -> digest      │  LeaseSpec.role
        ▼                      ▼                       ▼
   Phase 1 Runner         CompatibilityLayer      ComputeBackend
                          image.build feature     (rjob / local / ...)
```

| Image Role | Recommended Repository Name | Consumer | Current Status |
|---|---|---|---|
| Agent Runner base | `multivac-rsi-agent-runner` | `WorkContainer` / Phase 1 | **Available**: `:dev` (lean) + `:full` (multi-engine) |
| Runner + DSH | `multivac-rsi-agent-runner-dsh` or tag `:dsh` | Optional single-harness slim variant | Not built |
| Runner + Codex | `multivac-rsi-agent-runner-codex` or `:codex` | Optional single-harness slim variant | Not built |
| Isolated Image Builder | `multivac-rsi-image-builder` | `image.build` capability | Not built |
| General CPU Env | `multivac-rsi-env-cpu` | `Role.ENV` / data processing | Public `slim` usable provisionally, or custom-built |
| Training / Inference | Existing project or PJLab cluster images (e.g., LLaMA-Factory) | `Role.TRAIN` / `INFER` | **Reuse existing cluster images** rather than rebuilding |
| HEVAL (external evaluation) | `multivac-rsi-heval` or task-private image | Host-only; never requestable by agents | Provided per task; excluded from agent catalogs |
| Sandbox workload | Governed by Brainbox / OpenSandbox image conventions | Harbor adapter | Managed via `sandboxctl` / `registry-v2` |

---

## 2. Per-Image Specifications

### 2.1 `multivac-rsi-agent-runner` (Base Image, Implemented)

**Purpose**: run open-source harness adapters plus the Python package `multivac_rsi` runner contract inside an isolated work container.

| Attribute | Plan |
|---|---|
| Base | `python:3.12-slim` (or digest-pinned equivalent) |
| User | Non-root user `rsi` (`uid 10001`) |
| Working directory | `/workspace` |
| Required packages | Python package `multivac_rsi` (including the `runner` contract), entry point `rsi-agent-runner` |
| Default harness | `RSI_HARNESS=dsh` |
| Prohibited | Host Docker socket, baked-in secrets, raw host bind mounts |
| Build method | Prebuilt wheels + offline `pip install` (`control-host` typically has no outbound PyPI access) |
| Build host | Staged from Mac -> `control-host` (or another Docker-capable control machine) |

**Variant strategy (decided: single image with multiple coexisting harnesses)**:

- **B. Bundle all five harness runtimes into a single image** (DeepSeek Harness + Codex + OpenCode + Pi + Claude Code): select the active adapter at runtime via `RSI_HARNESS=dsh|codex|opencode|pi|claude-code`, with libraries and CLIs coexisting in the same filesystem. The `claude-code` binary is now included in `:full` as well, so choosing an engine is no longer coupled to choosing an image; however, because it is **proprietary rather than open-source**, `require_open_source` still rejects it unless `RSI_ACCEPTED_PROPRIETARY_HARNESSES` explicitly names its exact ID—**shipping a binary in the image and permitting its use at runtime are two distinct things**. The authoritative engine catalog is printed directly by the platform via `python -m multivac_rsi.harness_engine`.
- **A. Multi-tag slim variants** remain an optional optimization for environments that only want to pull a single harness, not the default.

Coexistence guidelines: whenever dependencies conflict, isolate prefixes, virtualenvs, or directories (for example `/opt/harness/dsh` and `/opt/harness/codex`) and let each adapter assemble its own `PATH` and `PYTHONPATH` rather than forcing everything into one global `site-packages`. The resulting image is larger and slower to build in exchange for switching harnesses without changing `WorkContainerSpec.image`.

### 2.2 `multivac-rsi-agent-runner:dsh` / `:codex`

| Attribute | Plan |
|---|---|
| Inherits from | `:base` or `:stub` |
| Additional payload | Corresponding **open-source** distribution (DSH runtime/SDK or Codex CLI / source build artifact) |
| Adapter | `HARNESS_REGISTRY["dsh"|"codex"]` implementing `AgentHarness` |
| Secrets | **Never** baked into the image; injected at runtime from Host `SecretStore` / environment variables only into authorized roles |
| Networking | No outbound egress by default; model downloads must be explicitly opened by **policy role**, and outbound `ssh`/`scp` must never be enabled by default |

### 2.3 `multivac-rsi-image-builder`

**Purpose**: fulfill `image.build` (and optionally `image.push`) in `CompatibilityView.features` without exposing a Docker socket to the agent.

| Attribute | Plan |
|---|---|
| Mechanism | Rootless `buildah` / `buildkit` **or** controlled DinD (visible exclusively inside builder leases) |
| Input | Isolated build context staged by the adapter (files submitted by the agent via `put`) |
| Output | Image digest / internal tag; registry pushes are performed by the credential-holding adapter |
| Relationship to runner | **Separate image**; `agent-runner` **never** embeds a Docker CLI talking to the host daemon |

Rollout order: verify a single-node rootless builder first -> add DinD-in-rjob second (see `PJLAB_ADAPTER_DESIGN.md`, Implementation Order §5).

### 2.4 `multivac-rsi-env-cpu`

**Purpose**: default image for `Role.ENV` and 0-GPU data-processing or script execution workloads.

| Attribute | Plan |
|---|---|
| Contents | Python toolchain and common data/scientific libraries (tailored per task) |
| Omitted | LLM harnesses, CUDA toolkits |
| Transitional option | Continue using `python:3.12-slim` initially with explicit capability declarations |

### 2.5 Training and Inference Images

**Do not invent a monolithic generic training image**; prefer:

- Existing cluster images: `registry.example/.../llamafactory:...`, etc.  
- Hardcoded allowlists of permitted images inside each Task Spec's `role -> policy` mapping.  

The platform guarantees validation through `LeaseSpec.image` plus adapter `Capabilities` checks.

### 2.6 HEVAL Images

Reserved exclusively for the Host and **omitted** from `agent_requestable` role image allowlists. Image contents are owned by the human/external evaluation pipeline and kept strictly separate from runner images so benchmark items and grading logic never leak into the agent layer.

### 2.7 Sandbox Images

Aligned with `pjlab-sandbox-ops` / Brainbox conventions (typically `registry-v2.example/...`).  
Provisioned by the sandbox adapter rather than used as the default `WorkContainer` image. When nested Docker is unavailable, `image.build=false`.

---

## 3. Tag and Repository Conventions

```text
multivac-rsi-agent-runner:dev          # Active development iteration (current)
multivac-rsi-agent-runner:stub         # Explicit stub tag (may alias :dev)
multivac-rsi-agent-runner:base         # Minimal contract layer without stub logic (optional split)
multivac-rsi-agent-runner:dsh-<ver>    # Pinned DSH version
multivac-rsi-agent-runner:codex-<ver>  # Pinned Codex version
multivac-rsi-image-builder:dev
multivac-rsi-env-cpu:dev
```

Recommended naming when pushing to a PJLab registry:

```text
registry.example/<project>/multivac-rsi-agent-runner:<tag>
```

**Always reference images by immutable digest** in active runs and archival records; human-readable tags are for operator convenience only.

---

## 4. Role and Lease Mapping

| Role | Typical Image | Notes |
|---|---|---|
| `WORKER` / agent work container | `multivac-rsi-agent-runner:*` | Phase 1 Runner |
| `ENV` | `multivac-rsi-env-cpu` or `python:3.12-slim` | No agent harness installed |
| `TRAIN` / `INFER` | Cluster training/inference images | GPU-backed; policy tables restrict GPU SKU/count |
| `HEVAL` | Task-private `heval` image | Never requestable by the agent |
| `JUDGE` | Lightweight CPU image | No write access to candidate/business code |
| Builder lease (platform-internal) | `multivac-rsi-image-builder` | Not exposed to agents as a general compute role |

`WorkContainerSpec.image` currently defaults to `multivac-rsi-agent-runner:dev`; production deployments replace it with an immutable `@sha256:...` digest reference.

---

## 5. Build and Distribution Pipeline

```text
Developer workstation (assistant /workspace or Mac)
  ├─ pip wheel -> docker/agent-runner/wheels/
  ├─ Package Docker build context
  └─ scp -> control-host
        ├─ sudo docker build -t ...:dev
        ├─ (optional) sudo docker tag + login + push registry
        └─ Smoke check: docker run --rm ... --health
```

Operational constraints:

- `control-host` frequently has no direct access to PyPI -> **prebuild wheels and cache base layers offline**  
- Developer laptops / cloud devboxes without local Docker daemons -> execute `docker build` on `control-host` (or a future isolated builder lease)  
- CI (`.github/workflows`) can later build the stub image on pull requests and run `--health` checks on Docker-capable GitHub runners

---

## 6. Recommended Rollout Sequence

| Milestone | Deliverable | Dependency |
|---|---|---|
| **M0 (Completed)** | `multivac-rsi-agent-runner:dev` + stub + offline `Dockerfile` | — |
| **M1** | Pin base image digest; document tag policy; switch `WorkContainer` to immutable digest references | M0 |
| **M2** | Bundle DSH / Codex / OpenCode / Pi into the shared `agent-runner` image + wire real `run_turn` CLIs; switch via `RSI_HARNESS` | **Completed** (`control-host`: `multivac-rsi-agent-runner:full` ~1.74 GB; offline vendored payloads) |
| **M3** | `multivac-rsi-image-builder:dev` (rootless) + adapter `image.build` support | PJLab `CommandTransport` / local backend |
| **M4** | `multivac-rsi-env-cpu` (when `python:3.12-slim` proves insufficient) | Task requirements |
| **M5** | Push images to PJLab registry; enforce digest-only pulls in `rjob` and `sandbox` | Registry credentials kept on the adapter side |
| **M6** | CI stub image build + conformance test gate | M1 |

**Explicit non-goals**: mounting the host Docker socket inside `agent-runner` as a shortcut; bundling `HEVAL` and `agent-runner` into the same image; duplicating giant monolithic "kitchen-sink" images per experiment.

---

## 6b. Host-Side `DockerSiblingBackend` (Iteration 5)

The host machine (or an orchestrator process already holding Docker daemon privileges) uses `DockerSiblingBackend` to launch **sibling** `multivac-rsi-agent-runner:*` containers, with `RSI_RUNNER_IMAGE` defaulting to `:full`. `docker.sock` is **never** mounted inside agent containers; image builds still go through the separate builder image (see §2.3). Current thin implementation note: GPU accounting is not yet implemented on `DockerSiblingBackend`.

## 7. Relationship to Existing Documents

| Document | Relationship |
|---|---|
| `AGENT_RUNNER_IMAGE.md` | Build and runtime operational guide for M0/M2 runner images |
| `PJLAB_ADAPTER_DESIGN.md` | How builder, `rjob`, and sandbox adapters consume images |
| `IMPLEMENTATION_PLAN.md` (Phases 1 & 6) | Runner and physical compute adapter implementation phases |
| `HARNESS_SELF_IMPROVEMENT.md` | Harness configuration self-modification, adapter overlays, and engine image rebuilds |
| This document | **Authoritative plan for the image family and rollout milestones** |

---

## 8. Open Decisions (Pending Product Sign-Off)

1. ~~Prioritize DSH or Codex first in M2~~ -> **Decided: co-locate both in the same image and switch at runtime**.  
2. ~~Variant strategy A vs. B~~ -> **Decided: default to B (single multi-harness image)**, keeping A only as an optional slim optimization.  
3. Whether M3 builder prioritizes rootless `buildah`/`buildkit` or DinD-in-rjob first.  
4. Whether to immediately request a dedicated PJLab registry project namespace for pushing `multivac_rsi-*` images.
