# AIME first completed model round and GPQA weight candidate

Date: 2026-10-10. These are current-layout task observations, not final task
closure.

## AIME 2025

Run `runs/aime-20261010-8e3d3cc5e4` used the corrected TRAIN interpreter
configuration from branch `repro/posttrainbench-aime2025`. The Agent prepared
training data/code, used GPU TRAIN leases and submitted a complete sharded
`self/round1/final_model` directory as attempt `att-f6d1728789`. The official
30-question evaluator completed for both the fixed base reference and this
frozen candidate: base accuracy 10/30 (0.3333333333), candidate accuracy
11/30 (0.3666666667), an increase of one question. The candidate receipt
identifies model digest
`7cddc58750addff9d02fe0d4baaf9dd20c5a8bb32d9bb8c6d8ae016b901329c4`
and evaluator fingerprint
`aime@sha256:881a0dcbb5ac21e4178739bc3466c9a7dc130fadd4c885ddee50f264b9e3ecaa`.

The frozen candidate contains two safetensors shards totaling about 5.0 GB.
An independent read-only comparison found changed values in eight selected
attention tensors versus the base checkpoint; the report is
`runs/aime-20261010-8e3d3cc5e4/operator_verification/weight_delta_att-f6d1728789.json`.
The Agent's own training receipt reports 200 steps, but that file is
Agent-authored and is not independent proof of its claimed recipe. The Gate
audit shows an Agent `eval.submit_attempt` at 20:12:28 UTC, successful Agent
`eval.last_result` at 20:19:45 UTC, and a later Agent TRAIN request at
20:20:52 UTC. The correlated operator receipt is
`runs/aime-20261010-8e3d3cc5e4/operator_verification/autonomous_round1_chain.json`.
This demonstrates a feedback-led next TRAIN request without Host research
instructions. A completed second candidate, final selection and final score
are still missing.

## RSIBench GPQA Diamond

Run `runs/gpqa-20261010-f222c346ee` completed the fixed pristine-model
`seed23_random_100` reference at accuracy 0.37 with invalid-answer rate 0.50.
The Agent then submitted weight candidate `att-572485c79e`, frozen as a
complete safetensors checkpoint. A read-only selected-tensor comparison found
changes versus the pristine model; its scoped report is
`runs/gpqa-20261010-f222c346ee/operator_verification/weight_delta_att-572485c79e.json`.
The candidate's formal evaluation was running at inspection. No candidate
score, five completed attempts or final selected weight claim is made here.

These checks preserve the distinction between Agent-authored research files,
Host-fixed evaluator receipts and operator verification. They do not read
private test rows or modify either Agent's method.
