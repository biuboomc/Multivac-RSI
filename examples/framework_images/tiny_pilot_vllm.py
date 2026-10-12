"""Load a trained full checkpoint with vLLM and save a small batch receipt."""

import hashlib
import json
import sys
from pathlib import Path

from vllm import LLM, SamplingParams


checkpoint = Path(sys.argv[1])
output = Path(sys.argv[2])
digest = hashlib.sha256()
for item in sorted(path for path in checkpoint.rglob("*") if path.is_file()):
    name = item.relative_to(checkpoint).as_posix().encode()
    digest.update(len(name).to_bytes(4, "big") + name)
    with item.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)

engine = LLM(model=str(checkpoint), dtype="float16", max_model_len=128,
             gpu_memory_utilization=0.2, enforce_eager=True)
prompt = "What is 1 + 1 ?"
responses = engine.generate([prompt], SamplingParams(max_tokens=8, temperature=0), use_tqdm=False)
result = {"checkpoint_sha256": digest.hexdigest(), "prompt": prompt,
          "text": responses[0].outputs[0].text,
          "prompt_tokens": len(responses[0].prompt_token_ids),
          "output_tokens": len(responses[0].outputs[0].token_ids)}
output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print(json.dumps(result, ensure_ascii=False))
