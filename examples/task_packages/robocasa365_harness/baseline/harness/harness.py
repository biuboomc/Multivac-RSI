"""Generation-0 harness: the frozen policy's own behaviour, unchanged.

It asks the policy for one action chunk, executes the first ``execute_steps``
actions of it open-loop, and asks again -- what ``SmolVLAPolicy.select_action``
does with ``n_action_steps = 50``. Scoring this harness is the smolvla-only
baseline.

The contract every candidate keeps (checked by the evaluator):

- ``Harness(policy, config)`` -- ``policy.predict_chunk(images, state, instruction)``
  returns a ``chunk_size x 12`` numpy array of actions for one observation;
  ``config`` is the parsed ``harness.json`` (an empty dict if there is none).
- ``reset(instruction)`` -- called once at the start of every episode with the
  task's natural-language instruction.
- ``act(observation) -> 12 numbers in [-1, 1]`` -- called every control step
  (20 Hz). ``observation`` holds ``images`` (three 256x256x3 uint8 arrays keyed
  ``robot0_agentview_left``, ``robot0_agentview_right``, ``robot0_eye_in_hand``),
  ``state`` (16 float32: base position 3, base quaternion 4, end-effector
  position 3 and quaternion 4 relative to the base, gripper joints 2) and
  ``step`` (the control step index).

Action layout: base motion 4, control mode 1, end-effector delta position 3,
end-effector delta rotation 3, gripper 1.
"""


class Harness:
    def __init__(self, policy, config):
        self.policy = policy
        self.execute_steps = int(config.get("execute_steps", 50))
        self.instruction = ""
        self.queue = []

    def reset(self, instruction):
        self.instruction = instruction
        self.queue = []

    def act(self, observation):
        if not self.queue:
            chunk = self.policy.predict_chunk(observation["images"], observation["state"], self.instruction)
            self.queue = list(chunk[: self.execute_steps])
        return self.queue.pop(0)
