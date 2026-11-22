# RoboCasa365 policy-harness task package

An outer RSI Agent improves the **policy harness** around a frozen
`lerobot/smolvla_robocasa` (about 0.45B parameters, Apache-2.0) on RoboCasa365
Atomic-Seen tasks. The policy weights stay frozen and the Agent edits only the
harness. A second variant fine-tunes smolvla on verified successful dev
rollouts (`candidate_kind: weights`). It shares this package's profile and
evaluator but is not built yet.

Upstream: robocasa `425684d332f135f5b30a40b321f52d15a0fe9250`, robosuite
`5ce6643f3092639d08f7b0f90ed1c6a84f50552c`, smolvla_robocasa revision
`f7af588d11e30b0069f200792fb285904b74c80b`; tokenizer and processor config
from SmolVLM2-500M-Video-Instruct `4cde9d208e19519c36917aa170fffc7e381aa0ad`
(no VLM weights: the checkpoint carries every weight the policy uses).

## Protocol

- **Tasks.** The 18 tasks of upstream's `atomic_seen` set. Six of them form the dev
  and validation splits. The other twelve are held out (`eval/profile_atomic_seen_v1.json`
  lists them and explains the choice).
- **Kitchens.** These are upstream's `target` kitchens, layout/style pairs (1,1) to (10,10) with
  objects split `target`. This is the split LeRobot's RoboCasa integration evaluates
  `atomic_seen` in, and the data smolvla_robocasa was trained on. The pools are disjoint:
  dev {1,2,3}, validation {4,5,6}, test {7,8,9,10}.
- **Objects.** These come from upstream's default registries, `objaverse` and `lightwheel`. With
  `lightwheel` alone, five of the 18 tasks cannot be built: CoffeeSetupMug,
  PickPlaceCounterToStove, PickPlaceSinkToCounter, PickPlaceToasterToCounter and TurnOnMicrowave
  have no mug, pan or plate (build sweep `c7-build-sweep-20261116a`).
- **Exclusion.** CloseBlenderLid avoids kitchens 4 and 9. Those two fail placement
  (`_load_model()` gives up after 50 tries) with every object set, so its test episodes rotate
  over kitchens 7, 8 and 10.
- **Episodes.** There are 20 per task. Each episode is one seed in one kitchen, and kitchens
  rotate. Seeds come from disjoint bases per split (dev 100000, validation 200000,
  test 300000).
- **Instruction.** The policy is told the task class name (`CloseFridge`), not the episode
  language ("Close the fridge doors."). smolvla_robocasa's training set,
  `lerobot/robocasa_target_human_unified`, labels every episode with the class name. With the
  language, the policy scored 0/240 on dev, and so did LeRobot's own rollout; with the name, it
  scored 11/60 (profile `instruction`, `instruction_why`).
- **Judgement.** Success is upstream's `_check_success`, read every step. An episode ends on
  success or at the task's registered horizon (450 to 1050 control steps at 20 Hz). LeRobot's
  evaluation also ends on success.
- **Metrics.**
  - `success_rate` is the mean over tasks of each task's success rate.
  - `success_rate_gain` is that minus the reference harness on the same split.
  - `episode_error_rate` is the share of episodes ended by a harness or simulator fault.
- **Splits in run 1.** The Agent gets per-task success rates on dev. The final measurement is
  the reference and the selected harness on test. Validation is defined but unused in run 1;
  it is reserved for candidate selection.

The reference (`generation_harness`) is `baseline/harness`. It executes each
50-action chunk open-loop, which is `SmolVLAPolicy.select_action` with
`n_action_steps = 50`. Scoring it is the smolvla-only baseline.

## Modality per role

| Role | Sees | Modality | Delivered how | From where |
|---|---|---|---|---|
| Frozen policy (smolvla) | 3 RGB images at 256x256, 16-dim state, instruction | image tensors, vector, text | inside the policy process, batched per GPU forward | the simulator, through the harness |
| Candidate harness | the same three images, the 16-dim state, the step index, the instruction; its own memory | numpy arrays, text | a Unix socket from the simulator worker to the policy process; frames never leave the unit | the simulator worker (evaluator code) |
| Simulator worker (evaluator) | simulator state, `_check_success` every step | internal state | — | RoboCasa / MuJoCo, rendered on the GPU through EGL |
| Outer RSI Agent | the brief, the harness, per-task dev success rates, episode counts and mean episode seconds | text, scalars | `multivac-rsi eval` feedback (`per_task`) | the evaluator's receipt; validation and test results never reach it |

## Where it runs

The control host never runs a simulator. The evaluator holds its own render
device (`render_compute`, normally the registered `rjob-gpu-render` backend).
Before any lease, it refuses a device whose units do not offer `egl`. Each score
holds one lease of 48 CPU and 1 GPU. In that unit `adapters/unit_eval.py` runs:

- K simulator processes (default 24). Each builds one kitchen per episode through
  upstream's `RoboCasaGymEnv`, judges every step, and reports only to the evaluator
  process.
- One policy process (`adapters/policy_server.py`). It holds the frozen smolvla and the
  candidate harness, and batches policy calls from all simulator processes into one
  forward pass. When the unit runs as root, this process drops to `nobody`, so it cannot
  read the evaluator's memory or the results directory. It never receives a simulator
  handle, reward or success signal. The only thing it can infer about an episode's end is
  that the next episode starts.

GPU power, utilisation and memory are sampled once a second inside the unit
for the whole evaluation window, and the summary is stamped on every receipt.
The backend's own sampler also logs once a minute. Only structural rows leave
the unit: success, steps and timings per episode, and a fixed error category.

## What the task owner supplies

- **Site value.** `robocasa_env_image`, built from `env_image/` and pinned by digest
  (`env_image/README.md`).
- **Staged inputs.** These go under `{site:rsi_root}/source/sources/robocasa365`. Each input has
  its own `SOURCE.md` (URL, license, revision) and `SHA256SUMS`:
  - robocasa and robosuite source;
  - the textures, generative textures, lightwheel fixtures, lightwheel objects and objaverse
    objects;
  - the smolvla checkpoint;
  - the SmolVLM2 config.

  The run config names each one's path (`layout`) and pins the SHA-256 of each `SHA256SUMS`
  (`pins`).
- **The device.** `render_compute` and `render_unit` in the run config.

## Licenses

Code is MIT (robocasa, robosuite) and Apache-2.0 (LeRobot, smolvla). RoboCasa's
assets are CC BY 4.0. The objaverse objects come from Objaverse 1.0, whose
objects carry their creators' individual Creative Commons licenses (some
non-commercial). The set is used here for research evaluation only.

## Known limits

- **Input verification at prepare.** It checks each input's `SHA256SUMS` digest, not every file
  against it. A full verification over about 30k asset files is left to staging time.
- **Process isolation.** The harness is untrusted Python in a process separate from the
  simulator. It runs as `nobody` only when the unit can switch users. The platform runs unit
  commands inside its process boundary (Landlock, no capabilities), so on the platform the
  policy process keeps the evaluator's uid; each receipt records which (`isolation.privilege_drop`).
  What guards the result then is that `results.json` must match the row digest and per-task
  counts the evaluator prints on its own stdout, which the policy process never writes to.
  It is not in a seccomp or network sandbox. The unit lease is offline, because role `heval`
  has network `none`.
- **Writable asset tree.** RoboCasa writes a scratch MJCF next to each model it loads, so
  the unit builds the asset tree from real directories with the staged files linked in;
  the staged inputs stay read-only.
- **No rollout videos.** The Agent receives no rollout videos yet. That waits for the
  observation module's video source (O3).
