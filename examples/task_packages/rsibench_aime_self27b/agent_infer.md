# Target inference in this run

`multivac-rsi infer describe` lists the models you may run (`base` is the Qwen3.8-27B base this run
serves and trains over; `training/<job_id>` is one of your completed training jobs), the input
contract and the fixed sampling. Sampling matches the Harbor evaluation (temperature 1.0, top_p 0.95,
top_k 20, max 32768 new tokens) and returns several completions per item — `multivac-rsi infer describe`
says how many. Each prompt is the raw model input; no chat template is applied, so render multi-turn
terminus-2 conversations yourself with the base's own chat template (`self/base`), ending with the
assistant turn to generate. Render it the way the evaluation's proxy does: the tokenizer's
`apply_chat_template` over your messages with a generation prompt appended and no `enable_thinking`
override, which leaves the template's own default -- thinking on. The text that comes back is the
model's raw output, `<think>` block included, which is the form a training target needs.

Write `queries/<name>.json` as `{"items":[{"id":"q1","prompt":"..."}]}`, a request file
`{"model_id":"base","items_path":"queries/<name>.json"}`, then
`multivac-rsi infer submit --path <request> --request-id <id>` and
`multivac-rsi infer wait <id> --timeout 30` until completed. The result holds each item's generated texts
and token counts.

This is how you check and label your own data with the model: whether it already emits valid
terminus-2 JSON for a problem, and which of its sampled solutions reach the known answer of a
practice problem in `data/aime2025`. Every request costs one GPU lease from the run's GPU budget, so
batch your items. The evaluation's problems remain Host-only and are not a source.
