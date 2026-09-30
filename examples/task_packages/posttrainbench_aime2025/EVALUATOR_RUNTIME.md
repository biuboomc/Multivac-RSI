# Official evaluator runtime

PostTrainBench's standard container installs:

- `vllm==0.11.0`
- `inspect-ai==0.3.150`
- the upstream `inspect_evals` checkout
- `transformers==4.57.3`, `datasets==4.5.0`, `peft==0.18.1`, `trl==0.27.2`
- CUDA/FlashAttention dependencies from `containers/standard.def`

The local control image has vLLM but does not expose `inspect_ai` or
`inspect_evals`. The task package therefore keeps the official evaluator
Host-owned and does not substitute an answer-file or local heuristic score.
The next execution step is to stage an evaluator-capable digest-pinned image,
mount the immutable `final_model`, run `src/eval/tasks/aime2025/evaluate.py`
with the official template and retain the Inspect JSON log plus aggregate
metric. The same image and flags must be used for baseline and candidate.

The Host binds that evaluator as the backend's `runner` when opening the task
package. `EvalBroker` then passes the exact submitted `final_model` directory
to `score_final_model`; it never converts the submission into `answers.json`.
The runner should return dataset/item score maps and keep the raw Inspect log
and model fingerprint in Host-owned evidence.
