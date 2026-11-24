# Data → trained weights → audio evaluation

1. Inspect the task inventory and training service. Start from `methods/starter/`.
   Its two examples demonstrate input syntax, not an effective training dataset.
2. Write or revise independent training examples. You may adapt the method bundle
   for audio/multimodal training; the starting method trains the LLM backbone from
   text dialogues. Keep the target architecture and native audio components.
3. Use `multivac-rsi train submit` with a bundle under `methods/` and the declared
   mutable recipe fields. Use `train describe` for this run's exact CLI/schema.
   Query the original job on a timeout before submitting another training job.
4. Use `multivac-rsi train evaluate <job_id>` to hand off its full weights. Do not
   submit a service endpoint, a prompt, or weights without training provenance.
5. Read the two task-success rates, one for Tool-Free and one for Tool-Augmented.
   The full examples in `development/` illustrate the public task formats.
   Continue or stop under the
   configured budget, and select the intended attempt explicitly through `eval`.
   Keeping the pristine reference is valid when no trained candidate improves it.

For Tool-Augmented, the fixed wrapper accepts MiniCPM's generated
`[[tool_call]]{"name":"...","arguments":{...}}[[/tool_call]]` text frames, executes
them through the official engine, then supplies public `tool_result` records to
the same session. Your training data can teach this syntax. Preserve the actual
speaker's public caller_id; no external model selects the target's actions.

Do not modify the fixed transport, speech bindings, judges or split membership.
Validation/test case content is Host-private. Final evaluation compares pristine
and selected weights on held-out cases, without feeding that result back into
another training round. Report unvalidated methods and infrastructure failures
as such; a missing episode is not a zero or a smaller evaluation denominator.
