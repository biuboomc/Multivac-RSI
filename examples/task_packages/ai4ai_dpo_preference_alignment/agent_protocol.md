# Research protocol

Read the complete frozen upstream task requirements in .rsi/upstream_instruction.md. This task has
no Agent-requested reference evaluation: the Host measures the matched MiniCPM baseline itself
during finalization, so do not call eval submit-reference. Helpers that the shipped run.sh invokes
under /opt/harness/ (for example save_checkpoint.py) are installed by the Host only inside the
protected training runtime; they are absent from this control container by design and need not be
located or edited.

The configured MiniCPM target, paths, resources and iteration_stop are platform adaptations; the
other upstream task requirements still apply, including the long-running Formal recipe. The
pristine shipped source is a starting reference, not proof that its short endpoint satisfies the
final recipe requirement. You own the Formal method, stopping design and checkpoint policy; encode
them in the source patch before its proxy evaluation. MAX_WALL_TIME_SECONDS is supplied by the
fixed runner with the proxy or Formal budget listed in inventory. No proxy checkpoint or
probe-only shell override crosses phases. Preserve the training_outputs contract in inventory:
write train_summary.json under OUTPUT_DIR with offline=true and positive steps_completed. Proxy
exports checkpoint/; Formal exports the numbered checkpoints/ series and does not require a
separate proxy checkpoint directory.

You own the AI4AI DPO source research loop. Read .rsi/inventory.json and `multivac-rsi eval task-view`.
Edit a copy of source/, create a UTF-8 Git patch, and place it in /workspace/mount_space/patches.
Submit source patches with the inventory command; wait on the returned attempt ID using
`multivac-rsi eval wait <ID> --timeout 30`, then read `multivac-rsi eval last-result`. The fixed evaluator
restarts training from the same policy and data for every patch. Use public proxy feedback to
decide your next source change. Later submissions need --changed-surface and your own
--rationale. Follow the configured iteration_stop, not a hardcoded count. You can request TRAIN
resources for public experiments; never access Formal data or control credentials.

Choose a completed patch with `multivac-rsi eval request-final --attempt-id <ID>`. After your session,
the selected frozen patch alone enters the fixed fresh-retrain Formal protocol. Use quoted
heredocs for source containing shell dollar signs. After each harness turn, write
.rsi/agent_next.json as {"prompt":"your next action"} to continue or {"stop":true} to stop after
final selection.
