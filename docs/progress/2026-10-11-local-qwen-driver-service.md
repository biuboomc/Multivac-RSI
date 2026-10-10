# Local Qwen driver service and live task state

Date: 2026-10-11. Point-in-time observations; the full platform goal remains incomplete.

Independent driver assets are Qwen/Qwen3-4B-Instruct-2507 revision
`cdbee75f17c01a7cc42f958dc650907174af0554`. The separate service run is
`runs/local-qwen-driver-20261011-0a39722792` under the canonical RSI root.
No research target or existing experiment was changed.

The first submission failed because the installed rjob CLI requires a value for
`--share-host-shm`. The corrected request then failed quota authorization for
`project_gpu`; no job was created. After checking both namespaces for the exact
requested prefix, submission with `--share-host-shm=true` and the existing
`project_gpu` quota succeeded. Actual scheduler name:
`local-qwen-driver-72cb7616bb2a-39421311`, namespace `ailab-project`.
Resources: one GPU, eight CPUs, 128000 MiB memory; bounded service lifetime 14400s.
The original failed receipt and corrected receipt are retained; no cleanup.

Scheduler inspection confirms Running. vLLM loaded Qwen3ForCausalLM, 7.61 GiB
weights, declared context 262144, Hermes tool parser, and completed API startup.
The image logs an optional GPT-OSS Triton-kernel import error but proceeds to
serve Qwen; this is not evidence of a Qwen startup failure.

Real HTTP `/v1/models` and Chat Completions probe succeeded: returned model
`local-qwen3-rsi-driver`, one ping tool call with parsed arguments value=7,
155 input / 19 output tokens. `tool_probe.json` records only structural evidence.
Inherited HTTP proxy initially returned 502 for the pod endpoint; direct internal
HTTP with a proxy-free urllib opener succeeded. Agent worker internal routing
must likewise explicitly bypass proxies. No API credential was needed for this
local probe. This proves service/tool compatibility, not autonomous closure.
The planned Agent output allowance remains 128000 and timeout 7200s; the small
probe's 1024 cap is not the research Agent configuration.

Live reproduction observations:
- AAR controller PID1883211 alive; cand1-sft-arith reviewed/executed and submitted.
  Evaluation job rsi-20261011-020920-3aba39-61614561 is Running in ailab-project.
  No completed candidate score or final selection yet.
- AI4AI controller PID1878358 alive. Selected att-da5eeaa1af remains unchanged.
  Training job ai4ai-formal-20261011-020610-a279f5-71223869 is Stopped;
  successor score job ai4ai-formal-20261011-025354-ba0812-35478504 is Running.
  Selected evaluation handle eval-64f48d7ad6054c60a32665c09262aedb remains running.
  No formal_evaluation/summary.json yet. A stopped subphase must not trigger a
  duplicate final protocol when its successor is live.
- Godel question six remains held, without requests or target substitutions.

Next: run a fresh workspace-evaluation Agent with this local driver and a
separately configured real evaluator; audit feedback, revision, final selection,
and resource release. Continue collecting AAR and AI4AI final receipts while
preserving their frozen evaluators and cumulative accounting. Hard isolation,
recursive RSI, external-user acceptance and the full five-task audit remain open.
