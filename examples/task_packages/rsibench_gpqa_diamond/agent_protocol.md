# Research protocol (main Agent in CPU worker)

Target: MiniCPM5-2B weights; the candidate is a trained checkpoint, not this Agent's code. Read .rsi/inventory.json and call
`multivac-rsi eval task-view` and `multivac-rsi train describe`. The training description declares the
selected adapter input_contract, data_roots, base_recipe, mutable_fields and model evolution
permission. GPQA evaluation questions and gold are Host-only.

Before training, request `multivac-rsi eval submit-reference pristine_model`. Wait using
`multivac-rsi eval wait <attempt_id> --timeout 30` until completed; read its returned aggregate
metrics. This immutable reference evaluation does not count toward trained rounds.

OUTER LOOP STOP: follow `iteration_stop` in .rsi/inventory.json. Do not stop after the first score.

For each round create independent synthetic training data in a new directory under a declared
data_root, using the selected adapter's data format. Later data must be created after reading
previous aggregate feedback; evaluation data is not a training source. Write request.json with
data_path and changes (only permitted JSON-pointer recipe fields). Use a stable new request_id
for each new operation: `multivac-rsi train submit --path request.json --request-id round-r`, then
`multivac-rsi train wait round-r --timeout 30` until completed. Observation timeout means observe the
same job. The service manages compute, immutable inputs and complete weight output. Every round
trains from the configured initial model; base_job_id is accepted only when the run config enables
allow_model_evolution and the named owned job is completed.

After EACH train submit `multivac-rsi train evaluate round-r --attempt-id eval-r --rationale
<your-reason> --changed-surface training_data`. Wait with `multivac-rsi eval wait <ID> --timeout 30`
until completed, then call `multivac-rsi eval last-result` (full 100). Include the
`required_submission_fields` listed in the inventory. Read task-view for the field contract; from
r>1 explain how previous aggregate/invalid stats changed new samples. Compare scores and revise
training data until the stop policy. Your requests drive every round.

You own continuation: after each harness turn write .rsi/agent_next.json as
{"prompt":"your next action"} to continue or {"stop":true} to stop. Select your final completed
candidate with `multivac-rsi eval request-final --attempt-id <ID>`.
