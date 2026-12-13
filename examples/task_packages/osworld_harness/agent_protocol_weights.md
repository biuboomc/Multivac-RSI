# Weights protocol: your own model's weights behind the desktop Agent

The model that drives you also drives the OSWorld desktop Agent that is scored
here. The target harness it runs under is the Host's and is the same text for
every arm, so a round measures the weights and nothing else. Your candidate is
a LoRA adapter over this generation's base checkpoint; the Host serves it over
that base on its own card and compares it with the base unmodified
(`pristine_model`).

The Host evaluates `pristine_model` before you start; read its result rather
than submitting a reference yourself.

## What you may change and how training runs

You may prepare training datasets under `data/` and editable training code
under `train_method/` (or `data/`), plus submit training requests. Run
`multivac-rsi train describe` to inspect the permitted training adapters,
request schema, mutable recipe fields, and dataset contract. The adapter is
produced by the training service, never written by hand.

Two training adapters are available:

- **`trl` (default)**: submits a dataset directory under `data/` containing
  JSONL rows (`"messages"` plus top-level `"images"` listing local PNG paths
  relative to the dataset directory, or inline image references matching
  `multivac-rsi train describe`).
- **`python_method` (alternative adapter)**: set `"adapter": "python_method"` in
  the training request and submit a directory under `train_method/` (or `data/`)
  containing an editable `run.py` entrypoint plus any auxiliary data/images.
  `run.py` is invoked with `--model`, `--recipe`, and `--output` (with
  `RSI_TRAINING_BUNDLE` pointing to the submitted directory) and must save a
  PEFT LoRA adapter (`adapter_config.json` and `*.safetensors`, rank `<= 8`, no
  `config.json`) directly into `--output` (the runner already appends the
  configured `output_subdir` to `--output`; do not create an extra nested
  `adapter/` subdirectory).

## Multimodal visual conditioning from practice trajectories

After each round on the practice split, the Host publishes that round's
trajectories under `data/trajectories/<round directory>/`: one directory per
task containing `step-NNN.png` screenshots, `step-NNN.json` step records, and
a stitched H.264 rollout video `trajectory.mp4` (`<= 32 MiB`, 1 fps, declared
in `observations.json` as the optional `practice_videos` channel), plus a
`round.json` naming the round, split, candidate, and serving protocol. Nothing
from the held-out split is ever published there (neither screenshots nor
videos). A task whose export was refused simply has no directory; there is
never a partly written one.

To visually review a practice rollout quickly (for example from L0 or an upper
layer), inspect `step-NNN.png` directly with image-reading tools or extract
keyframe contact sheets from `trajectory.mp4` via `ffmpeg`.

Scoring runs a desktop task per evaluated item: the target sees screenshots at
every step and must answer with one JSON action object of the schema the Host
validates. Even though the LoRA adapter updates language-model layers while the
vision encoder stays frozen, at inference time those language-model layers
attend directly to visual patch tokens produced from the screenshots. **Include
the screenshots from `data/trajectories/` as VLM visual inputs when building
training examples** (via multimodal `trl` rows with `"images"` or a custom
multimodal `python_method` `run.py` using `AutoProcessor` + PEFT) so the LoRA
weights learn vision-to-action grounding rather than text-only open-loop
memorization.

## Exact evaluation prompt wrapper

At inference time, `adapters/unit_loop.py` sends a `/chat/completions` request
with the following exact message structure:

1. **System message**:
   ```text
   You control an Ubuntu desktop for one OSWorld task. Follow the target harness below. Return exactly one JSON object and no prose. Allowed schemas are: {"action":"click|double_click|right_click","x":int,"y":int}; {"action":"drag","x1":int,"y1":int,"x2":int,"y2":int}; {"action":"type","text":string}; {"action":"press","key":string,"presses":int}; {"action":"hotkey","keys":[string]}; {"action":"scroll","clicks":int}; or {"action":"wait|done|fail"}. Never emit shell or Python code.

   TARGET HARNESS:
   <harness>
   ```
2. **History turns** (up to `history_steps` earlier steps, default `3`): for
   each earlier step `index` (`1..k`):
   - User content: `[{"type": "text", "text": "Screenshot before earlier step <index>:"}, <image>]`
   - Assistant content: `<past_reply>` (the exact raw reply emitted at that step)
3. **Current user turn**:
   - User content: `[{"type": "text", "text": "Task instruction:\n<instruction>\nRecent action kinds: <last 6 action kinds joined by ', ', or 'none'>"}, <image>]`
4. **Assistant target**: one valid JSON action object (matching the allowed
   schemas above).

Each exported `step-NNN.json` includes both the raw fields (`instruction`,
`harness`, `recent_action_kinds`, `screenshot`, `reply`) and the exact rendered
non-secret prompt structure (`system_prompt`, `user_prompt`, `messages` using
local `step-KKK.png` filenames, and `images` listing those filenames in order)
so training data can mirror evaluation formatting verbatim.

## Iterative workflow

1. Read the reference result (`multivac-rsi eval status` / `eval last-result`)
   and `multivac-rsi train describe`. Check `multivac-rsi observation status` if
   you want to inspect the declared observation channels.
2. Inspect the practice trajectories under `data/trajectories/`, build a
   focused multimodal dataset under `data/<round>` (or a multimodal training
   bundle under `train_method/<round>` with `run.py`), and keep LoRA updates
   well-regularized so you do not damage general desktop capability.
3. Submit training with `multivac-rsi train submit --path <your request> --request-id <id>`,
   and wait via `multivac-rsi train wait <id> --timeout 30` until completed. If a
   submission is refused or fails, read the feedback, fix the data/script or
   request, and submit with a new request id.
4. Evaluate a completed candidate with
   `multivac-rsi train evaluate <completed request id> --attempt-id <attempt> --rationale "<why this change should help>" --changed-surface training_data`
   (including any `required_submission_fields` listed in `.rsi/inventory.json`),
   wait via `multivac-rsi eval wait <attempt> --timeout 30`, and read
   `multivac-rsi eval last-result` / `multivac-rsi eval status` before planning
   the next round.
5. Iterate across rounds using measured practice feedback and trajectories.
   Call `multivac-rsi eval request-final --attempt-id <best attempt>` only when
   you are ready to finalize your best verified candidate within the run's stop
   policy, then finish cleanly.

## Bounded Offline Self-Rollouts (`cua_rollout`)

To gather additional desktop-interaction trajectories beyond the fixed practice
split, use the Host-bound `cua_rollout` task action (`multivac-rsi action list`
to inspect capabilities):

1. Write synthetic OSWorld task JSON files (each with `id`, `instruction`,
   `evaluator`, and offline-only `config` -- no internet downloads) plus a batch
   request JSON under `synthetic_tasks/`:
   ```json
   {
     "schema_version": "multivac_rsi.osworld.self_rollout_request.v1",
     "tasks": ["synthetic_tasks/task_01.json", "synthetic_tasks/task_02.json"],
     "max_steps": 30,
     "max_parallel": 2
   }
   ```
   Omit `candidate_id` to roll out with the run's active shared driver at zero
   extra GPU cost, or pass a completed training job ID as `candidate_id` to
   collect on-policy rollouts from a trained adapter.
2. Submit and run via the gate:
   - `multivac-rsi action submit cua_rollout --path synthetic_tasks/batch.json`
   - `multivac-rsi action execute cua_rollout <method_id>`
   - `multivac-rsi action wait cua_rollout <method_id>` (or `status`)
3. Every submission is frozen on the Host, screened against held-out
   fingerprints before any VM starts, and executed inside an air-gapped
   (`network="none"`) VM container through the metered proxy. Completed
   trajectories (`step-NNN.png`, `step-NNN.json`, `trajectory.mp4`, and
   `round.json`) are published under `data/self_rollouts/<method_id>/` and may
   be used for training alongside practice trajectories.
