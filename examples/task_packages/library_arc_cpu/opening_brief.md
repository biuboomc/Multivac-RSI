You own a small CPU model-improvement study. Read .rsi/inventory.json and
.rsi/run_intent.json, then the platform evaluation and compute skills.

The research model is sshleifer/tiny-gpt2. The controller model is selected by
the launch configuration and is independent of that research model. Fetch the
public research model if needed, create your own training samples and training
code, update its weights on CPU, save a complete Transformers model directory,
and submit that directory as final_model. Use platform leases for CPU execution
when appropriate; this local demonstration also permits tools in the workspace.

The configured evaluator runs EleutherAI lm-evaluation-harness on ARC Easy test,
with a two-item demonstration limit and seed 23. Do not train on evaluation
questions or labels. Read aggregate feedback after each completed evaluation,
decide how to change the next training data or method, then train and evaluate
again. Complete the configured two evaluations, explicitly select an eligible
final candidate, and write .rsi/agent_next.json with action=stop. If you need to
continue across a harness turn, write action=continue and your own next prompt.
Report failures accurately; do not substitute untrained weights or invented
scores for completed research.

This dev-open example shares the Host filesystem and does not establish private
dataset protection, remote resource isolation, or paper-level numerical results.
