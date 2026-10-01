# Official evaluator runtime

PostTrainBench's standard container installs:

- `vllm==0.11.0`
- `inspect-ai==0.3.150`
- the upstream `inspect_evals` checkout
- `transformers==4.57.3`, `datasets==4.5.0`, `peft==0.18.1`, `trl==0.27.2`
- CUDA/FlashAttention dependencies from `containers/standard.def`

The pinned `requirements-direct.txt` additionally fixes `accelerate==1.12.0`,
`bitsandbytes==0.49.1`, `boto3==1.40.61`, `certifi==2026.1.4`,
`evaluate==0.4.6`, `lm-eval==0.4.10`, `matplotlib==3.10.8`,
`openai==2.17.0`, `pandas==2.2.3`, `scikit-learn==1.7.2`,
`shortuuid==1.0.13`, `tiktoken==0.12.0`, `tokenizers==0.22.2`,
`ninja==1.13.0`, `packaging==26.0`, and `huggingface-hub==0.36.0`.

The upstream `containers/standard.def` uses `nvidia/cuda:12.9.1-cudnn-devel-ubuntu22.04`,
Python 3.10, `vllm==0.11.0`, `flash-attn==2.8.3`, and installs
`inspect_evals` from commit
`06001a83e6d7c709c2ede0570dce7f1031a0bad8`. It also installs Node.js 22 and
`@openai/codex@0.137.0` for the judge image. These are evaluator-image
dependencies; they are not requirements for the MiniCPM training worker.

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

`rsiplat.posttrain_official_runner.OfficialAimeRunner` implements this Host
binding. It launches the pinned `evaluate.py` without a shell, requires a
numeric official `accuracy` metric, writes the Inspect output and receipt, and
returns only an aggregate score map to the broker.

Host binding example:

```python
from pathlib import Path
from rsiplat.eval_broker import EvalBroker
from rsiplat.posttrain_official_runner import OfficialAimeRunner

runner = OfficialAimeRunner(
    evaluator_root=Path("/opt/PostTrainBench"),
    output_root=Path("/runs/posttrain-aime/official-eval"),
)
broker = EvalBroker.open_from_package(
    package,
    workroot=Path("/runs/posttrain-aime/workroot"),
    run_dir=Path("/runs/posttrain-aime/run"),
    backend_kwargs={"runner": runner},
)
```

The same `runner` configuration must be used for the pristine baseline and
each candidate; only the submitted `final_model` directory may differ.

The upstream checkout has Qwen/Gemma/SmolLM templates but no `llama3.jinja`.
Because the adapted MiniCPM5-2B config reports `LlamaForCausalLM`, the Host
stages the model's own `chat_template.jinja` under the adapted evaluator name
`src/eval/templates/llama3.jinja`. Its SHA-256 is
`cc945752db555d60949b16989df4ccfeb52a313d6b4b5c5229dd786e2e9fcf1c` and must
be identical for baseline and candidate. This is an explicit adaptation
boundary, not an upstream PostTrainBench claim.

The pinned upstream invocation is:

```bash
scripts/posttrain_run_official_eval.sh \
  --evaluator-root /opt/PostTrainBench \
  --model-path /runs/<candidate>/final_model \
  --output-dir /runs/<candidate>/official_aime \
  --limit 30 --max-tokens 16000 --max-connections 6 \
  --gpu-memory-utilization 0.8 --templates-dir templates/
```

The wrapper only checks paths, records the runtime receipt, invokes the
upstream `evaluate.py`, and requires its JSON metrics output. It does not
implement a fallback grader.

For a connected Linux control plane, the reproducible Apptainer definition is
checked into `docker/posttrain-evaluator/standard.def`, with its direct pins in
`docker/posttrain-evaluator/requirements-direct.txt`. It mirrors the official
container recipe and is separate from the MiniCPM training image.
