# Skill: multivac-rsi iterate

You own the research loop. Choose what to change, request execution, read the
allowed feedback, and choose the next experiment or final candidate. The Host
enforces the configured budget, permissions and stop policy; it does not write
your research continuation.

1. Read the task view, available targets, required submission fields and stop
   policy. Request a configured reference evaluation if the task requires it.
   Wait for that same reference to complete before dependent submissions.
2. Modify an allowed target using public inputs and projected feedback.
3. Execute the chosen method using the appropriate compute lease or exposed
   task action. Collect and check the resulting candidate.
4. Submit the candidate kind and metadata declared by the task. A failed or
   rejected submission is not a completed research round.
5. Observe the same evaluation handle until terminal, then read the permitted
   feedback. Choose whether and how to change the next candidate.
6. Select a completed candidate when finishing; follow the configured final
   protocol without changing its evaluator or private inputs.

Within a Harness turn, continue using tools as needed. At a turn boundary,
the current runtime uses `.rsi/agent_next.json`: write
`{"prompt":"your next action"}` to continue,
`{"wait_for":["eval:<id>"],"wake_on":"any","prompt":"<next step>"}` to park
at zero token cost until queued/running `eval`, `train`, `infer`, or `lease`
handles update (instead of polling in shell loops), or `{"stop":true}` to stop.
This is a session protocol, not a requirement to end after each experiment.
Respect the declared minimum/maximum attempts and run time. Do not invent a
Host-authored next prompt or count allocations and dry runs as results.
