# PostTrainBench evaluator image

This directory mirrors the official PostTrainBench evaluator runtime at the
pinned upstream commit in the AIME task package. It is intentionally separate
from the MiniCPM training image: the evaluator owns `inspect_ai`,
`inspect_evals`, vLLM and the sealed benchmark evaluation boundary.

The Apptainer definition follows the upstream Python 3.10 recipe. The Docker
adaptation uses Python 3.12 because the pinned `vllm==0.11.0` dependency
requires an `xformers` wheel unavailable for Python 3.10 on the available
package indexes; vLLM, Inspect and benchmark commits remain pinned.

Build on the connected Linux control plane with:

```bash
docker build -t posttrainbench-aime2025-evaluator:official-pinned .
```

The equivalent Apptainer build is:

```bash
apptainer build posttrainbench-aime2025.sif standard.def
```

Run the wrapper with `--nv`, bind the PostTrainBench checkout and the candidate
`final_model`, then invoke
`scripts/posttrain_run_official_eval.sh`. Use the same image, template and
flags for pristine baseline and candidate. Do not add an answer-file grader.
