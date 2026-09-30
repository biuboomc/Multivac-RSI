# PostTrainBench AIME 2025 platform adaptation

Preparation record; no benchmark closure claim.

| Concern | Shared platform capability | Task configuration / adapter | Verification |
| --- | --- | --- | --- |
| Candidate type | Immutable artifact directories, Host scorer and final selection | `final_model` HuggingFace directory; MiniCPM5-2B only | Real base contract smoke and fingerprint validation pass |
| Training | Agent-requestable GPU lease, artifact transfer, recovery and evidence | One-GPU MiniCPM post-training recipe; no AIME2025 training data | Training launch pending |
| Evaluation | Host-owned evaluator, aggregate feedback, matched baseline | Official PostTrainBench AIME2025 Inspect/vLLM evaluator, adapted model template | Evaluator source pinned; score run pending |
| Evaluator runtime | Host-owned sealed evaluator image and receipt retention | `inspect_ai`, `inspect_evals`, vLLM and MiniCPM chat template | vLLM is available; inspect dependencies are absent from control image, so evaluator image/staging is pending |
| Data boundary | Host-private sealed test assets and evaluator | AIME2025 disallowed for training; only approved auxiliary data | Rule recorded; contamination audit pending |
| Final artifact | Content-addressed snapshot and provenance | Base model hash, final adapter/weights, model config and tokenizer | Contract smoke verified; trained artifact pending |
| GPU execution | Host resource lease and artifact transfer | 1 GPU, 8 CPU, 128GiB MiniCPM recipe; merged full final_model | Real H200 1-step smoke completed; root-owned output required a separate permission repair before Host validation |
| Outer loop | Configurable attempts, feedback, earlier selection and recovery | Minimum 2 / maximum 3 post-training candidates | Package configured; Agent loop pending |

The official repository currently targets HTCondor, so this adaptation uses the platform's H-cluster leases and keeps the official AIME evaluator Host-owned. The final evaluator must run the same protocol for baseline and candidate; a directory-shape smoke cannot substitute for an AIME score.
