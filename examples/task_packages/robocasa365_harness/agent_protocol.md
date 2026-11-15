# Policy-harness protocol

Edit only `self/harness`. Its root must contain `harness.py`, which defines
`class Harness` with `__init__(self, policy, config)`, `reset(self,
instruction)` and `act(self, observation) -> 12 numbers`. It may contain
`harness.json` (one JSON object, passed as `config`) and Markdown notes. No
subdirectories, links or other file types; at most 256 KB.

The harness runs in its own process inside the evaluation unit, with the frozen
policy on the GPU. It receives policy observations only: `images` (keys
`robot0_agentview_left`, `robot0_agentview_right`, `robot0_eye_in_hand`; each
256x256x3 uint8, upright), `state` (16 float32: base position 3, base
quaternion 4, end-effector position 3 and quaternion 4 relative to the base,
gripper joints 2) and `step`. It never receives a reward or a success signal,
and must not try to obtain one. An exception, a non-finite action or no answer
within the step timeout ends that episode as a failure. Actions are clipped to
[-1, 1]; the layout is base motion 4, control mode 1, end-effector delta
position 3, end-effector delta rotation 3, gripper 1.

`policy.predict_chunk(images, state, instruction)` blocks until the policy has
answered and returns a 50x12 array. Calls from all simulated episodes are
batched on one GPU, so a call costs roughly one batched forward pass; calling
it every step is allowed but slows evaluation.

The Host scores the starting harness first. Submit, wait for the per-task
feedback, and decide on the next change from it. Record why each change should
help and exactly what changed. Select a completed candidate before stopping.
