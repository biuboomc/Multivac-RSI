# One candidate, multiple configured evaluators

An evaluation config with multiple `targets` now compiles into the generic
`evaluation_group` backend. Previously startup synthesized only the first target.
The group negotiates every registered component before creating a handle and
evaluates the same frozen candidate sequentially, using separate private output
directories. A component failure prevents a successful group receipt; already
completed component logs remain available. The platform never silently drops a
target or averages metrics across targets.

Example target declarations (fill the Host runtime for your installed plugins):

```json
{
  "schema_version": "multivac_rsi.evaluation_config.v1",
  "config_id": "my-research-goals",
  "benchmark": "My configured evaluation suites",
  "targets": [
    {
      "id": "quality", "modality": "llm", "adapter": "my_quality_plugin",
      "suite": "my_suite", "split": "test", "candidate_kind": "final_model",
      "feedback": "aggregate",
      "metrics": [{"id": "accuracy", "direction": "maximize"}],
      "evaluator_runtime": {"fingerprint": "REVIEWED-QUALITY-PROTOCOL"}
    },
    {
      "id": "cost", "modality": "llm", "adapter": "my_cost_plugin",
      "suite": "my_cost_suite", "split": "test", "candidate_kind": "final_model",
      "feedback": "aggregate",
      "metrics": [{"id": "latency", "direction": "minimize"}],
      "evaluator_runtime": {"fingerprint": "REVIEWED-COST-PROTOCOL"}
    }
  ]
}
```

Returned metrics are `quality/accuracy` and `cost/latency`, preserving original
values, units and directions. The first public metric remains the declared
primary metric; final selection stays with the Agent under the existing policy.
An optional baseline metric must be unambiguous: use `quality/accuracy` when
component metric names overlap. There is no new metric combination or ranking.

All targets must accept the same candidate kind. To evaluate a solver and
weights together, define a versioned candidate-bundle contract in a plugin
first; the group does not guess how to turn one into the other. Target stop
declarations must agree; the task's authoritative iteration stop is still the
single run policy. One submitted group counts as one candidate attempt.

Each component retains its own modality, suite/split, runtime, dependencies,
protocol fingerprint, metrics, privacy and required capabilities. A target with
`public:false` or feedback `none` is scored but its metrics are not published.
Agent goal projection excludes private metric names and Host runtime details.
Parent and child receipts bind the same candidate identity; candidate content is
checked before scoring and after every component. This detects mutation but is
not filesystem isolation or authentication of arbitrary user-written receipts.
Each plugin remains responsible for actual library execution and protocol review.

The current sequential bridge supports queued cancellation and restoring a
completed aggregate receipt. It does not claim running cancellation or live
reconnection; unsupported requirements fail at startup. Observer wait timeouts
do not terminate/restart component jobs. A restored completed group does not
dispatch components again. GPU/token usage remains unknown where a backend has
not measured it; raw component usage is retained in the private receipt manifest.

## Replace the composition policy

The group is a default backend, not a fixed policy for every physical environment.
Register a user `evaluation_backend` factory and select it at config top level:

```json
{
  "composition": {
    "adapter": "my_composition_backend",
    "evaluator_runtime": {
      "fingerprint": "REVIEWED-COMPOSITOR-PROTOCOL",
      "policy": "my-configuration"
    }
  }
}
```

This is an additional field alongside `targets`. The compiler supplies every
declared child in `evaluator_runtime.targets` and the same namespaced metric
contract. A compositor cannot override/drop the configured target list. Its
factory uses the existing lifecycle/capability API; the author must implement and
verify actual component execution, privacy, usage and recovery. Merely registering
a custom name is not proof that its policy works. The selector is covered by
configuration/registry tests; the installed default compositor is separately
covered by actual execution. Default sequential policy accepts no extra options,
so a requested but unsupported policy cannot silently be ignored.

Host Compute/Artifact/Environment context is passed through the same registered
factory API. Component libraries and physical environments do not appear in
Kernel conditionals. Required context cannot be replaced with a missing context;
a factory may explicitly declare an optional `runtime_context=None`.

## Runnable user-plugin diagnostic

Install the platform and the independent example plugin in your chosen Python
environment:

```sh
python -m pip install . ./examples/plugins/json_accuracy
python examples/evaluators/run_group_demo.py --candidate /absolute/candidate.json \
  --suite public-sanity=/absolute/key-one.json \
  --suite independent-check=/absolute/key-two.json --out /absolute/new-output
```

Candidate and keys are JSON mappings from item IDs to answer strings. The
example derives the example plugin's protocol digests, loads it through the
public entry point registry and scores both keys. It creates no research Agent,
model call or compute job; it is a user-extension/composition diagnostic. It is
not native LLM/VLM/Agent library acceptance or a reproduction result. Real
library plugins use the same group without modifying the RSI loop.

Single-target configurations retain their original adapter/runtime shape.
Multi-target explicit RunIntent must agree with the compiled configuration; an
explicit intent cannot silently choose only the first target.
