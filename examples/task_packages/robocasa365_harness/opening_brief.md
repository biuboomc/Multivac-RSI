# RoboCasa365 policy-harness improvement

Your research object is the policy harness at `self/harness`. It wraps a frozen
vision-language-action policy (`lerobot/smolvla_robocasa`) that drives a mobile
Franka arm in simulated RoboCasa365 kitchens. The Host owns the simulator, the
kitchens, the seeds, the frozen checkpoint and the success judgement; none of
them is in your workspace and none can be changed.

The harness is `harness.py` (plus an optional `harness.json`). Each episode the
Host builds `Harness(policy, config)`, calls `reset(instruction)` with the
instruction the policy was trained on -- the task's class name, such as
`CloseFridge`, not a sentence -- and then calls `act(observation)` once per
control step (20 Hz) until the task succeeds or its step limit is reached. The
observation holds three 256x256 RGB camera images, a 16-number proprioceptive
state and the step index -- nothing else. `policy.predict_chunk(images, state,
instruction)` returns the frozen policy's next 50 actions for one observation.
The starting harness executes each 50-action chunk open-loop, exactly as the
policy does on its own.

First read `.rsi/inventory.json` and the existing harness. Make a reasoned
change to how the harness uses the frozen policy -- for example how many
actions of a chunk it executes before re-planning, how it blends overlapping
chunks, how it phrases the instruction, or how it recovers when the robot
stalls -- that should help across tasks, not on one task. Do not add task
names, kitchen-specific constants, links or binaries.

Submit a frozen candidate with:

```text
multivac-rsi eval submit-attempt --kind agent_harness --path self/harness --async
```

Feedback is per-task success rates on six development tasks, 20 episodes each
(120 in all). The starting harness scores about 0.16-0.19 there (mean of the
six task rates), and two runs of it on different seeds differed by 0.034: one
standard error of the mean is about 0.033. Treat a dev change under about 0.08
as noise, and select a candidate only when it clears that over the starting
harness. The final measurement is on twelve other tasks in other kitchens that
you never see.
