# Target inference in this run

`multivac-rsi infer describe` lists the models you may run (`base` is the initial Qwen3.5-4B-Base;
`training/<job_id>` is one of your completed training jobs), the input contract and the fixed sampling.
Sampling matches the Harbor evaluation (temperature 1.0, top_p 0.95, top_k 20, max 4096 new tokens,
64k context) and returns 4 completions per item. Each prompt is the raw model input; no chat template is
applied, so render multi-turn terminus-2 conversations yourself with the checkpoint's own chat template
(`self/base`), thinking enabled as in evaluation, ending with the assistant turn to generate.

Write `queries/<name>.json` as `{"items":[{"id":"q1","prompt":"..."}]}`, a request file
`{"model_id":"base","items_path":"queries/<name>.json"}`, then
`multivac-rsi infer submit --path <request> --request-id <id>` and `multivac-rsi infer wait <id> --timeout 30` until
completed. The result holds each item's generated texts and token counts. Use it to measure your own data
with a model, for example whether the current model already emits valid terminus-2 JSON for a synthetic
task, or to sample candidate trajectories and keep only the ones you verify. Every request costs one GPU
lease from the run's GPU budget. Evaluation problems remain Host-only and are not a source.
