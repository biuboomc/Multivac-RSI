# PostTrainBench AIME 2025 adaptation

Current execution uses the public training API. The run configuration selects the
framework-independent `python_method` adapter; the Agent supplies an editable code
and auxiliary-data bundle under `methods`, with the `--model/--recipe/--output`
contract. The optional starter is copied to `methods/starter/run.py`. Each trial
starts from the fixed initial model; model evolution is disabled. The Agent uses
`train.submit/wait/evaluate`, reads aggregate feedback and selects its final model.
TRAIN/INFER admission is restricted to configured services.

The example still requires a real ArtifactStore model-tree digest and verified
training dependency versions. Use a materialized HF model directory, rather than
the cache repository's outer folder. Baseline and training source paths must match;
startup also compares the baseline copy's tree digest. No dependencies are installed
automatically. The selected training image provides the environment for whatever
authorized method code the researcher chooses; the platform does not prescribe SFT.

`python_method.output_subdir=final_model` collects only the model directory, excluding
sibling method logs/source files. Output files and model/tokenizer safety are checked
by the declared adapter and fixed AIME evaluator. See docs/PYTHON_METHOD_TRAINING.md
for the reusable contract. TrainingPlan.v2 is used without old-plan conversion.

Current CPU tests run two distinct method-code/data versions through configured
training and the real AIME adapter with an explicit scoring fixture, then apply the
fixed final protocol to the Agent's selection. They do not train real MiniCPM, run
the official model evaluator or prove production isolation. Scientific acceptance
remains pending.

Upstream is pinned to `aisa-group/PostTrainBench@53685f4eac6cfc64977316af2aaf7fafc515c254`. The official task gives a CLI agent a pretrained base model and asks it to post-train the model, placing the best model in `final_model`; the evaluator then runs AIME2025 through vLLM/Inspect.

The matched control artifact is created with `scripts/posttrain_make_pristine.py`. It copies the pinned base into a directory named `final_model`, verifies an immutable weight fingerprint before and after the copy, and writes a provenance receipt. It performs no training and never reads AIME2025 data.

This platform package adapts the candidate model to MiniCPM5-2B. The benchmark data remains Host-owned, and the original AIME2025 data-disallow list is preserved. A candidate is a complete HuggingFace-compatible `final_model` directory, not an answer file or solver source. Baseline and candidate must start from the same fixed MiniCPM model and use the same evaluator/template.

MiniCPM5-2B reports `LlamaForCausalLM` but ships its own chat template. The adapted evaluator stages that template as `src/eval/templates/llama3.jinja`; its fingerprint is recorded in the task spec so the baseline and candidate cannot silently use different prompting.

Technical closure requires a real pristine baseline, at least two feedback-driven training candidates, immutable final_model artifacts, official evaluator receipts and matched comparison. A smoke that only checks directory shape is not a score.
