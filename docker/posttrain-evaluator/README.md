# PostTrainBench evaluator image

This directory mirrors the official PostTrainBench evaluator runtime at the
pinned upstream commit in the AIME task package. It is intentionally separate
from the MiniCPM training image: the evaluator owns `inspect_ai`,
`inspect_evals`, vLLM and the sealed benchmark evaluation boundary.

The Apptainer definition follows the upstream Python 3.10 recipe. The Docker
adaptation uses Python 3.12 because the pinned `vllm==0.11.0` dependency
requires an `xformers` wheel unavailable for Python 3.10 on the available
package indexes; vLLM, Inspect and benchmark commits remain pinned.

For the PJLab ROLL path, `Dockerfile.roll` derives from the pinned
`account_image:ROLL_0722` image. It retains ROLL's vLLM runtime and adds
the fixed Inspect packages (`inspect-ai==0.3.150`, `inspect-evals==0.3.102`) plus their runtime dependencies. This is an adapted evaluator runtime because ROLL
ships a newer development vLLM than the upstream PostTrainBench container.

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


The verified H registry image is `registry.example/project-gpu/account_images:posttrain-aime-roll-20261001@sha256:3745539fd993b587a61690d3f5d9b3f026e4fc20b318d7ff06614b169fe57d31`. It is a ROLL runtime adaptation; the upstream vLLM pin is not used.
