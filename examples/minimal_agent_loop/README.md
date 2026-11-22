# Agent-owned two-round pilot

This example validates configured operations with a tiny public model. The
Agent creates the research data and probe prompts. The task package contains
fixed Host-only arithmetic evaluation assets, a two-attempt limit, and an
explicit configuration of allowed recipe changes. It does not claim useful
model accuracy or benchmark reproduction.

`prepare.py` requires explicit site inputs: source and storage roots, a TaskSpec
policy template, model path, prepared-image receipt, compute group, Agent image,
Driver route, output limit, and control address. It creates a new immutable
launch configuration and refuses existing run/package paths. `--no-infer` and
`--train-gpu 0` select the smaller CPU training/evaluation pilot. Otherwise the
brief also asks the Agent to obtain successful configured inference predictions.

Pass `--inference-settings tiny_vllm_runtime.json` to select eager float16
inference and cache locations inside the worker's writable directory. These are
example environment choices; the platform adapter consumes the configuration
without changing its model source or adding benchmark-specific behavior.
The selected image must also contain `multivac_rsi.runtime_adapters.triton_atomic`:
the example opts into Triton's cache-manager hook for same-directory atomic
publication under Landlock ABI1. Prepare a derived, pinned inference image with
the platform wheel installed through the ordinary image requirements lock. The
inference dependency check uses the selected image receipt's package versions.
`--queue-timeout-s` controls allocation readiness (default 172800, 48 hours).
`--operation-timeout-s` controls execution after allocation (default 7200).
The generated Agent and task wall limits allow five sequential allocations,
each with its own queue and execution window. Queue time does not extend GPU
execution time or the Driver's per-request timeout.

When preparing the run, select `--driver-api-protocol` and
`--driver-output-limit-parameter` to match the chosen Driver endpoint. These
choices are independent of the Target and all framework images. Select the
Driver endpoint's reasoning option with `--driver-reasoning-effort` and an
explicit `--driver-reasoning-levels` JSON map when it requires a value. DSH uses
SDK level names, such as `off`; the map supplies their wire spellings, such as
`none`. The map must match the chosen endpoint's capabilities. For endpoints
that require reasoning disabled with tools, select `off`; output allowance
remains a separate setting. DSH requires at least one thinking level in a
declared reasoning model; the sample map declares `off` and `high` without
automatically selecting `high`.
Validate the generated `launch.json` with `multivac-rsi-run launch.json --check-plugins`, then
supply the Driver credential in the control process's `RSI_DRIVER_KEY`
environment and run `multivac-rsi-run launch.json`. Scheduler credentials stay with
the compute backend. The Agent sees the platform's train, infer, and eval tools.

After completion, `collect_evidence.py RUN_DIR OUTPUT_JSON` extracts a compact
summary of image digests, distinct data submissions, training/evaluation results,
feedback order, final selection, and native trace hashes. It excludes prompts,
training examples, and credentials. Native evidence remains in the run directory.
