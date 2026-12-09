# Skill: multivac-rsi compute

Use the configured platform tools to request resources and execute your work.
You choose the operation, inputs and research method. The control plane applies
permissions and budgets and delegates to the configured compute backend.

## Discover resources

Read `.rsi/inventory.json` and the task view before requesting resources.
Use only roles, images and operations exposed by the run. An omitted image is
resolved by the Host's role configuration; never substitute the Agent worker
image for a training image. Backend credentials and scheduler commands are
not Agent tools.

`RSI_AGENT_GATE` is injected by the platform. It may point to a local socket
or a relay; do not invent an address or token.

## Execute on a lease

```bash
multivac-rsi lease request --role <allowed-role> --gpu <count> --cpu <count> --mem <GiB>
multivac-rsi lease wait <returned-lease-id> --until READY --timeout <seconds>
multivac-rsi connect <returned-lease-id> -- <your-command-and-arguments>
multivac-rsi lease release <returned-lease-id>
```

The request returns the lease ID and resolved resource shape. Reuse that ID
for status, execution and release. A READY lease is an allocated environment;
it does not mean your command has run. Execute resource-dependent commands
through `connect`, rather than in the Agent's own shell.

A wait timeout only ends the observation. Inspect the same lease instead of
allocating a replacement. If a lease stays queued (`REQUESTED`/`QUEUED`/`PROVISIONING`),
avoid repeated shell polling turns: write `.rsi/agent_next.json` with
`{"wait_for": ["lease:<lease-id>"], "prompt": "<next step>"}` so the runner
parks at zero token cost until the lease becomes `READY` or terminal. A quota refusal does not imply the cluster lacks
resources: inspect existing leases, reuse a suitable one or release a lease
whose work has finished. Do not raise limits or change images to bypass policy.

Keep a lease until its command finishes and required outputs are collected.
Use the published workspace/storage binding for inputs and outputs; shared
mounts and file transfer capabilities depend on the backend. A successful
allocation, connection or dry run is not proof of a trained or executed result.

## Boundaries and evidence

- Research continuation and candidate selection remain your decisions.
- Hidden evaluators and their resources are control-plane owned.
- Use platform feedback rather than accessing private evaluator files.
- The platform records execution receipts; do not manufacture success markers.
- Release resources when finished and report real execution failures.
