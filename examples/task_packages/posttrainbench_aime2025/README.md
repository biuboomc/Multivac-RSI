# PostTrainBench AIME 2025 adaptation

Upstream is pinned to `aisa-group/PostTrainBench@53685f4eac6cfc64977316af2aaf7fafc515c254`. The official task gives a CLI agent a pretrained base model and asks it to post-train the model, placing the best model in `final_model`; the evaluator then runs AIME2025 through vLLM/Inspect.

This platform package adapts the candidate model to MiniCPM5-2B. The benchmark data remains Host-owned, and the original AIME2025 data-disallow list is preserved. A candidate is a complete HuggingFace-compatible `final_model` directory, not an answer file or solver source. Baseline and candidate must start from the same fixed MiniCPM model and use the same evaluator/template.

Technical closure requires a real pristine baseline, at least two feedback-driven training candidates, immutable final_model artifacts, official evaluator receipts and matched comparison. A smoke that only checks directory shape is not a score.
