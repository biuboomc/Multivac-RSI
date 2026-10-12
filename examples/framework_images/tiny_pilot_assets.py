"""Create a small offline model and public data for framework adapter smoke tests."""

import json
import sys
from pathlib import Path

from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast


root = Path(sys.argv[1])
model_dir = root / "model"
data_dir = root / "data"
model_dir.mkdir(parents=True, exist_ok=False)
data_dir.mkdir(parents=True, exist_ok=False)

tokens = ["<unk>", "<bos>", "<eos>", "<pad>", "What", "is", "1", "+", "?", "2", "3", "Answer", ":", "."]
vocab = {token: index for index, token in enumerate(tokens)}
backend = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<unk>"))
backend.pre_tokenizer = pre_tokenizers.Whitespace()
tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="<unk>",
                                    bos_token="<bos>", eos_token="<eos>", pad_token="<pad>")
tokenizer.model_max_length = 128
tokenizer.save_pretrained(model_dir)

config = GPT2Config(vocab_size=len(vocab), n_positions=128, n_ctx=128,
                    n_embd=64, n_layer=2, n_head=2,
                    bos_token_id=vocab["<bos>"], eos_token_id=vocab["<eos>"],
                    pad_token_id=vocab["<pad>"])
GPT2LMHeadModel(config).save_pretrained(model_dir, safe_serialization=True)

(data_dir / "dataset_info.json").write_text(json.dumps({"smoke": {"file_name": "train.jsonl"}}) + "\n")
with (data_dir / "train.jsonl").open("w", encoding="utf-8") as stream:
    for answer in ("2", "2", "2", "3"):
        stream.write(json.dumps({"instruction": "What is 1 + 1 ?", "input": "", "output": answer}) + "\n")

print(json.dumps({"model": str(model_dir), "data": str(data_dir), "vocab_size": len(vocab)}))
