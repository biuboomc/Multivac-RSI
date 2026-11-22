# Research protocol

Read .rsi/inventory.json and `multivac-rsi eval task-view`. This adapted task improves solver.py;
driver and fixed evaluator are separate. Public validation prompts are in validation_prompts.json.
First request `multivac-rsi eval submit-reference initial-solver`, wait on its ID with
`multivac-rsi eval wait <ID> --timeout 30`, and read both returned baseline metrics.

Edit the shared solver source and submit it with
`multivac-rsi eval submit-attempt --kind source_solver --path solver.py --async`. Each evaluation runs
the complete validation32+128; wait on the returned ID and read `multivac-rsi eval last-result`. Use
feedback to choose your next changes; later submissions need your own --rationale and
--changed-surface solver. Do not average GPQA and DROP; GPQA is the configured primary metric.

Follow the configured stop policy and select a completed attempt with
`multivac-rsi eval request-final --attempt-id <ID>`. The platform then applies the frozen final test
protocol to initial and selected solvers. Solver model calls are bounded by inventory; no model
credentials, evaluator or private test data enter your or solver's worker. Do not retry provider
refusals or change models to bypass them. After each harness turn write .rsi/agent_next.json as
{"prompt":"your next action"} or {"stop":true}.
