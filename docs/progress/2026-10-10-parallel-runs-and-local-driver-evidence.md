# Parallel task runs and local driver validation

Date: 2026-10-10. All paths below are under
`/mnt/shared-storage-user/account/rsi/runs/`; source, runtime and records
remain under the separate `source/` tree. This is a point-in-time account.

## Five-task reproduction state

| Task | Current evidence | Missing acceptance |
| --- | --- | --- |
| Gödel GPQA+DROP | In `godel-20261010-beb7cece41`, the Agent requested and read a matched initial reference: GPQA accuracy 0.96875, DROP F1 0.8611453125. It then submitted a new solver candidate; its first completed aggregate is GPQA 0.96875, DROP F1 0.78611328125. The Agent remains live and may revise it. | Repeated final protocol, eligible selection and complete autonomous closure. The first candidate did not improve DROP. |
| PostTrainBench AIME | `aime-20261010-8e3d3cc5e4` uses the corrected TRAIN interpreter mapping from `c4a634d`. The Agent requested a fresh official 30-item base reference, which scored 10/30 in this run, then obtained a Running TRAIN lease and issued multiple successful `lease.exec` operations. The previous frozen run was stopped as infrastructure-superseded after its missing interpreter repeatedly blocked training; its files remain. | Trained complete `final_model`, official candidate evaluation, feedback-led next revision and final selection. An accepted exec call is not proof that training completed. |
| AI4AI DPO/Formal | Gemini run `ai4ai-20261010-5289ed7672` ended with provider `content_filter`. Luna Responses run `ai4ai-20261010-d42922ad57` ended with gateway Azure-policy verification error. Luna Chat run `ai4ai-20261010-be0f3e93ad` revealed an unsupported `thinking` parameter from DSH's default provider. Branch `d75cef5` added an explicit compatible-provider selection; the installed version passed 29 driver/harness tests. Its real Chat run `ai4ai-20261010-578804f751` still received a gateway 400: function tools with reasoning are unsupported for Luna on Chat Completions. | A usable driver with tools and reasoning, then real DPO/proxy/Formal closure. No attempt or Formal metric came from these 2026-10-10 AI4AI runs. |
| RSIBench GPQA Diamond | Historical five-round evidence and a new canonical preflight exist. | Fresh current-layout five-round acceptance and final weight audit. |
| Anthropic AAR sycophancy | Versioned branch `b3e8bc1` pins native evaluator transport and prevents duplicate Host judge calls after restart; 23 related installed Linux checks passed. | Actual three-monitor call, reviewed offline training, protected native seven-benchmark execution, matched baseline, capability gate and Agent run. |

## Driver and environment findings

The corrected AIME and first Luna AI4AI launch initially failed before worker
allocation because the launch shell had not initialized kubebrain; the retained
failed runs are `aime-20261010-90f9972ab5` and
`ai4ai-20261010-624d80f1df`. Later launches initialized the environment and
verified worker mount/process state. Authority-file creation alone was not a
valid startup success signal.

An explicitly separate local driver was staged in
`local-driver-20261010-87f6c9b826`. A one-GPU ROLL-derived vLLM service loaded
MiniCPM5-2B with the pinned XML tool parser. It served `/v1/models` and a real
Chat Completions tool request that returned a `ping` tool call. A separate
zero-GPU Agent image reached this endpoint across pods, then was stopped.

The first platform `local_serve` run failed because 12,289 input tokens plus
4,096 requested output exceeded the service's initial 16,384 context. After
raising the service to the model's declared 131,072 context, the platform run
`local-agent-smoke-20261010-110d555efa` made real DSH requests through the
local endpoint and two successful `eval.status` Gate calls. Its Agent wrote no
valid continuation and stopped with `continuation_invalid`, zero completed
attempts. The native evidence archive contains 468 records. This proves the
local-driver/tool/Gate path for a dev-open task, not an autonomous research
closure or any of the five reproduction scores. The one-GPU service job and
zero-GPU probe were stopped; all run directories and failure evidence remain.

For this smoke, the served MiniCPM base weights and the research target are
separate configured roles. In the five active research tasks the target identity
remains task-specific; no local driver endpoint was inferred from target weights.
