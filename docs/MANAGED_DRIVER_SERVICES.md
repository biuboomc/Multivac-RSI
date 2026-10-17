# Managed local Driver services

`driver_service` is an optional, trusted deployment plugin in a run configuration.
It is independent of task setup and Compute backend selection. The service uses
the same Host Compute gateway, resource ceilings and cumulative budget as the
research episode. It supplies an endpoint, a registered Host DEPLOY binding and
fresh request-bound evidence. It cannot return research prompts, change the
selected model, generation allowance, timeouts, task policy or iteration stop.

```json
{
  "driver_service": {
    "plugin": "managed-vllm",
    "options": {
      "image": "REGISTRY/IMAGE@sha256:DIGEST",
      "model_source": "/trusted/model",
      "runtime_source_root": "/trusted/platform-source",
      "context": 262144,
      "output_allowance": 128000,
      "ttl_s": 21600,
      "ready_timeout_s": 7200,
      "cpu": 8,
      "mem_gb": 128,
      "identity_profile": "lifecycle",
      "environment": {},
      "server_args": ["--max-num-seqs", "1"]
    }
  }
}
```

The service (`managed-vllm`, `rsiplat.driver_services.vllm`) and its bounds
plugin (`vllm-reviewed-context`, `rsiplat.driver_services.vllm_bounds`) ship in
the core package. Select `vllm-reviewed-context` in
`agent.driver_transport.bounds_plugin`. Set `tool_parser` (for example
`"minicpm5"`) to serve models whose tool-call format vLLM does not parse
natively; the parser plugin is staged with the platform runtime. The Agent Driver must select
`local_serve`, the served model name, Chat Completions and `max_tokens`. The
configured initial endpoint is a placeholder replaced by the plugin; the
effective endpoint/evidence is frozen in `control/managed_driver.json`.

Entry point group: `rsiplat.driver_services`. Factory options come only from
the explicit run configuration. Contract:

* `prepare(host, driver)` returns exactly `base_url`, `service_binding`,
  `bounds_options`. The service binding must belong to this Host and include
  a live process observer. The normal budgeted proxy remains mandatory.
* `close(host)` releases plugin-owned non-Compute resources. Host cleanup first
  drains authorized evaluators and shuts down its managed Compute leases,
  including failed startup.

Task budget must explicitly accommodate the persistent Driver GPU alongside
training/evaluation GPU leases. This example uses one GPU, configurable CPU
and memory; no extra unaccounted Host or external job is created. Its fixed
one-token inference uses reservation/settlement and is infrastructure usage,
not an Agent research iteration. Negative tests generate no completions.

The Linux observer defaults to the stronger executable profile. Select
`lifecycle` explicitly where deployment isolation denies `/proc/PID/exe`; that
profile observes PID/start time/boot ID/command identity, not endpoint
authentication or in-place executable mutation. Physical restrictions and
cache environment remain deployment configuration, outside Kernel.

Managed-service native continuation currently refuses before allocation. A
future recovery adapter must provide fresh reviewed identity and bounds; it
must not reuse receipts from a stopped endpoint.

The startup/binding tests pass. Runtime `0178367` and the independent plugin
are installed with committed-source byte checks. Expanded Linux checks exposed
eight AI4AI proxy/Formal grouping failures outside this service implementation;
they remain recorded and are being corrected through generic phase configuration.

This interface and example remain under validation until a new real Agent
episode supplies training, full evaluation, continuation and final-selection
evidence. Startup or scripted diagnostics alone do not close a reproduction.
