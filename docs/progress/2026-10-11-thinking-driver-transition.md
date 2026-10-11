# Temporary Thinking Driver transition

Episode `gpqa-local-driver-20261011-53cd1f3529` ended `agent`, one turn,
zero candidates and no baseline request. Native `request/context` advertised
all nine `rsi_eval_*` tools. The actual Agent nonetheless invented a function
named `rsiplat` and interpreted the SDK's correct UNKNOWN_TOOL reply as absence
of the CLI. It read inventory successfully through bash but did not try the
actual CLI there. This is not evidence that the evaluation tools were missing.
Trace/checkpoint remain retained; Driver job
`rsi-20261011-153809-60816c-90930430` independently observed Stopped.

Within the authorized temporary local Driver scope, the next model is
`Qwen/Qwen3-4B-Thinking-2507`, revision
`768f209d9ea81521153ed38c47d515654e938aea`. Public assets were downloaded through
mihomo and verified by repository LFS/Git hashes. Total8060897945 bytes;
model_type=qwen3, configured context262144. Download record
`source/development_records/local_driver/thinking-download-20261011-fa4efb864f`
contains the manifest and terminal success; no GPU or training was used.

Common changes:

* `OpenAICompatibleDriver.request_json` preserves the complete response and
  measured usage for trusted clients/probes, including reasoning-only replies.
  The selected model/operation must match the configured dialect. Text-only
  `complete` continues to use the same request and receipt accounting.
* Managed serving's fixed one-token probe now inspects measured raw inference
  rather than requiring final assistant text, which may be absent while thinking.
* Native-profile startup adds a generic interface guide naming registered tools
  and distinguishing CLI commands from function names. It has no benchmark,
  method or research continuation instructions; subsequent Agent-authored turns
  and native restoration input are not rewritten.

Generality: reasoning handling is response preservation, not a model-name
condition. The guide derives from the configured operations/fields. The
Thinking parser is an explicit serving option (`--reasoning-parser qwen3`)
outside Kernel. Target MiniCPM, fixed trainer, full100 and five-round policy are
unchanged. Driver resources remain one GPU/8 CPU/128 GiB, generation128000,
request timeout7200 and context262144.

Runtime `baaa3d6` installed from a committed LF archive; wheel SHA256
`3e65389a40e923b429768ce50d00d0593a4e7de61c5baf0382145f8686b8688d`.
Independent serving plugin wheel SHA256
`d67f80c7cc2cbd36929dfaca91b1d36beb484a6784f92fe143d740d7b5ce5efd`.
Linux `platform-linux-contracts-20261010-69316024cd`: 570 passed, four upstream
warnings, no model calls/GPU allocations. Model asset identity was rehashed
again before the new launch.

New episode `gpqa-local-driver-20261011-ec92db2ab5`, controller1935400, is
submitted with native evaluation tools, shell filesystem tools and the original
overall GPU ceiling4. Serving/real Agent behavior is not yet confirmed. No new
training candidate or complete research round is claimed. Five task acceptance,
Judge token metering, hard boundaries, all-role budgets and recursive RSI
requirements remain open under the original goal.
