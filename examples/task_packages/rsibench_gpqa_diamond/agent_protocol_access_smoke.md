# Access validation protocol

This run checks that the opened compute access works, not research quality. Do one step per
turn with brief reasoning, and record what each step printed in `queries/smoke_notes.md`. If
a step fails, record the error text and continue with the next step; do not retry a step more
than twice.

1. Read `compute_access` in .rsi/inventory.json and `rsiplat eval task-view`. Run `rsiplat infer describe`.
2. Write `queries/smoke.json` with three short multiple-choice questions of your own
   (ids s1..s3), each asking for a final line `FINAL: X`. Write `queries/smoke_request.json`
   as `{"model_id":"base","items_path":"queries/smoke.json"}`. Run
   `rsiplat infer submit --path queries/smoke_request.json --request-id smoke-1`, then
   `rsiplat infer wait smoke-1 --timeout 30` until completed; record the generated texts.
3. `rsiplat lease request --role infer --gpu 1 --cpu 8 --mem 64 --timeout 3600`,
   `rsiplat lease wait <id>`. Then `rsiplat ssh <id> -- nvidia-smi` and
   `rsiplat ssh <id> -- '/usr/bin/python3 -c "import vllm; print(vllm.__version__)"'`.
4. In the same unit, generate with the base model through ssh: write a small Python script
   to `queries/vllm_smoke.py` that loads `/workspace/mount_space/self/base` with
   `vllm.LLM(model=..., max_model_len=4096)`, applies the chat template with
   `enable_thinking=False` to `queries/smoke.json`, generates greedily and prints each
   answer. Copy the Triton cache manager as the access notes above describe, then run it with
   `rsiplat ssh <id> -- env VLLM_ENABLE_V1_MULTIPROCESSING=0 PYTHONPATH=/workspace/mount_space/queries
   TRITON_CACHE_MANAGER=triton_same_directory:SameDirectoryFileCacheManager
   /usr/bin/python3 /workspace/mount_space/queries/vllm_smoke.py`. Then
   `rsiplat lease release <id>`.
5. If `train` is `direct` in compute_access: `rsiplat lease request --role train --gpu 1
   --cpu 8 --mem 64 --timeout 1800`, wait, then
   `rsiplat ssh <id> -- '/usr/bin/python3 -c "import torch, llamafactory; print(torch.cuda.is_available(), llamafactory.__version__)"'`,
   then release it.
6. If the evaluation accepts Agent-produced checkpoints (step 5 ran), submit the unchanged
   base directory: `rsiplat eval submit-attempt --kind weights --path self/base
   --attempt-id eval-1 --rationale "access validation" --changed-surface training_data`
   (include the `required_submission_fields` listed in the inventory), then
   `rsiplat eval wait eval-1 --timeout 30` until completed and `rsiplat eval last-result`.
   Record which metrics it reports, then `rsiplat eval request-final --attempt-id eval-1`.
7. Write .rsi/agent_next.json as {"stop":true}.

After each turn before step 7, write .rsi/agent_next.json as {"prompt":"<the next step>"}.
