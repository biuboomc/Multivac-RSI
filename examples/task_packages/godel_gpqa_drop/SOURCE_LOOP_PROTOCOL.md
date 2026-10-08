# Gödel source-loop protocol

The Host opens the package with `GodelSourceScorer` bound to a task-specific runner. An Agent submits a relative `solver.py` source path with `eval.submit-attempt --kind code`; the Broker freezes the bytes before invoking the runner. The runner returns a Host receipt with the task metric (`gpqa_accuracy` or `drop_f1`); the scorer maps it to the opaque Host session item, so the Agent sees only the aggregate projection. The evaluator never reads an `answers.json` artifact.

After every accepted source, the Agent must call `eval.last-result` before submitting the next revision. The Host can select an earlier immutable attempt with `eval.request-final --attempt-id`. Source changes after submission cannot mutate the frozen candidate. The adapter must retain the detailed per-row/per-repeat receipt only under the Host run directory.

`tests/test_godel_source_loop.py` verifies this protocol with two source revisions and a mocked runner. `tests/test_godel_agent_owned_smoke.py` additionally exercises the generic Agent-owned runner with a local AgentGate, two Agent-authored revisions, projected feedback, Monitor evidence and a Host receipt. It is a control-plane smoke, not a Gödel research run: the real model evaluator and worker trajectory still need to run before the package can be marked fully `agent_owned`.
