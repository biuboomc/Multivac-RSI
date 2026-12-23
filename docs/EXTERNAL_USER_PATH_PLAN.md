# External User Path Verification Plan (R3)

This path covers an external operator outside our home site taking the release archive and bringing up `Multivac-RSI` from scratch by following the [Deployment Guide](DEPLOYMENT_GUIDE.md). **We are not executing this walkthrough for the current release**—it is handled as an explicit disclosure item—and this document sets out the verification plan for executing it.

## 1. Why This Path Is Currently Open

To date, every live run of the platform has executed on the same control host, against the same site configuration, the same container registry, and the same cluster scheduler. Neither the ten sections of the Deployment Guide nor any of the seven rungs of the verification ladder in Section 9 have ever been walked end-to-end on **a second machine**. Consequently, the guide itself remains an unexecuted document: it may be accurate, buy-in from code review notwithstanding, yet lacks empirical execution evidence.

Crucially, this unverified path decomposes into two distinct categories with vastly different costs:

| Category | Scope | Requirements |
|---|---|---|
| A. Site-independent path | Clone/unpack, install dependencies, generate `egg-info`, run test suite, author a site config, `--check`, single-lease smoke test on a mock backend, full short run on a mock backend | **A local container suffices** (the control host already has `sudo -n docker`, Docker 26.1.3, `x86_64`) |
| B. Genuinely external environment | A different Linux kernel (different Landlock ABI), a different scheduler backend, a different container registry, a different outbound network path | A Linux x64 machine outside our site |

Category A accounts for the bulk of the external user path and **can be executed immediately**. Once Category A is closed, Category B reduces to "swap in another backend and another container registry"—and swapping backends is already guarded by the backend conformance suite (Deployment Guide §4.3) and two built-in mock backends.

## 2. Category A: End-to-End Walkthrough in a Local Container (Immediately Executable)

The container must deliberately exclude **every** artifact of our home site: do not bind-mount `/mnt/shared-storage-user`, `~/.ssh`, or `~/.config/multivac-rsi`, and do not inject proxy environment variables. Start from a clean `python:3.12-slim` image (or `3.10`, matching the control host) and copy in only a clean `git archive HEAD` export of the release tree.

Capture full command output at every rung against the pass criteria below:

| Rung | Action | Pass Criterion | What This Is Expected to Expose |
|---|---|---|---|
| A0 | Run `multivac-rsi-run <config> --check` with no site config | Rejection message names the missing `{site:*}` fields explicitly | Whether unbound site-placeholder errors are actionable |
| A1 | `pip install -e .[dev]` | Exits `0` | Whether declared dependencies are complete in a clean environment (our home-site `venv` accumulated packages over time) |
| A2 | `python3 -m multivac_rsi.snapshot_metadata` | Generates `src/multivac_rsi.egg-info` | Deployment Guide §2 states this step is mandatory; verify that claim in a clean tree |
| A3 | `python -m pytest` | 100% green | Tests that implicitly depend on the control host (site profile auto-discovery, git config, `/data` paths) |
| A4 | Author a synthetic site config from `examples/sites/example.json` | Both `--check` and `--check-plugins` succeed | Missing fields in the example template, or mandatory fields not documented as required |
| A5 | Single-lease smoke test on mock backend: provision -> execute -> copy -> release | All four phase timestamps in the lease receipt are populated | Whether the backend contract is self-consistent without a live cluster scheduler |
| A6 | Full short run on mock backend (reference evaluation only) | Run directory contains `final_evaluation/selected/receipt.json` | Whether launcher, source snapshot, ledger, and Monitor close the loop on a clean machine |
| A7 | One complete research round on mock backend (Agent submits one evaluation and reads feedback) | Trace contains `submit` and one `Unified Gate` (`Agent Gate`) feedback read | How the Agent-side model gateway must be configured in an external environment |

Rung A7 requires a Driver response; a local scripted driver (such as `scripts/native_trace_scripted_driver.py` already in the repository) suffices without calling a live LLM API.

**Deliverable of Category A**: Every "Completion Criterion" at the end of each Deployment Guide section becomes backed by captured execution evidence, and any inaccuracies discovered in the guide are fixed in place.

## 3. Category B: Requires an External Machine

Hardware and environment prerequisites (needed only after Category A is complete):

- Linux `x86_64` running a different kernel version from our control host (specifically to observe Landlock ABI differences: on our control host `syscall(444)` returns `-1`, worker pods report ABI `1`, so a third distinct environment provides genuine signal)
- Docker (required to build the `agent-runner` image)
- A writable container registry that supports `@sha256:...` digest references
- Either a real cluster scheduler or explicit acceptance of local processes / local Docker as the compute backend

Category B execution steps:

1. Implement a new backend following Deployment Guide §4.2 (or select the built-in local Docker backend) and pass the §4.3 conformance test suite.
2. Build the `agent-runner` image, push it to the external registry, and reference it by `@sha256:...` digest.
3. Re-run rungs A5–A7 (starting from the single-lease smoke test through A6 and A7) against the real backend.
4. Execute one full formal run.

## 4. Known Pitfalls on an External Machine

Derived from tracked known issues and operational experience on our home site, the following items should be documented in the Deployment Guide's "Troubleshooting / Common Pitfalls" section before running the external walkthrough:

- **Fresh checkout lacks `egg-info`** (Known Issue 3): `pytest` aborts during test collection, masquerading as a broken codebase.
- **Passing `--check-only` does not guarantee startup will succeed** (Known Issue 9): even configuration-only commits must be verified with an actual startup launch.
- **An outdated `setuptools` silently builds `UNKNOWN-0.0.0`**: noted in Deployment Guide §2, but never empirically tested in a clean container.
- **Unix domain socket path length limit**: pointing site `tmp_root` at a deeply nested directory exceeds the 108-byte `sun_path` limit.
- **HTTP 502 from control host to model gateway**: outbound requests get intercepted by an HTTP proxy configured on the control host unless `no_proxy` is set appropriately.
- **Platform version mismatch between worker image and controller**: either keep the preinstalled wheel synchronized or distribute the runtime source snapshot.
- **Controller host memory exhaustion**: run one controller layer at a time and check `free -m` prior to launch.
- **A failed final evaluation cannot be resumed**: `EvaluationBridge.resume` handles only completed or still-running evaluations.

## 5. Effort Estimate

| Phase | Estimate | Notes |
|---|---|---|
| Rungs A0–A4 | 3–4 h | Most time goes to A3: a clean container will almost certainly surface several tests with implicit host dependencies |
| Rungs A5–A7 | 3–4 h | A7 requires wiring a scripted driver configuration |
| Updating the Deployment Guide from Category A findings | 2 h | |
| Category B (once an external machine is available) | 6–8 h | Roughly half spent on image builds and registry setup |
| **Category A subtotal** | **8–10 h** | Requires zero new hardware |
| **Category A + B total** | **14–18 h** | Requires one external Linux machine |

## 6. Disposition for This Release

Per the user decision on 2026-11-07: **commit the verification plan now and defer execution for this release**. Disclose explicitly in the release notes that the ten sections and seven-rung verification ladder of the Deployment Guide **have not yet been executed on a machine outside the home site**, while noting that Category A can be reproduced independently on any machine equipped with Docker.

Because Category A consumes no external hardware resources, we recommend executing it immediately after the AC001 release: its direct output turns the Deployment Guide from an unexecuted specification into an evidence-backed runbook—the very first document an external user will read upon receiving the release archive.
