"""Editable starting tool; the research Agent supplies data and chooses methods."""
import argparse
import hashlib
import json
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--recipe", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    recipe=json.loads(args.recipe.read_text())
    args.base=args.model;args.out=args.output
    args.data=Path(os.environ['RSI_TRAINING_BUNDLE'])/'data.jsonl'
    args.steps=recipe['steps'];args.learning_rate=recipe['learning_rate'];args.rank=recipe['rank'];args.max_length=recipe['max_length']
    if args.steps < 1 or args.rank < 1 or args.learning_rate <= 0:
        parser.error("training parameters must be positive")
    rows = [json.loads(line) for line in args.data.read_text().splitlines() if line.strip()]
    if not rows or any(not isinstance(row.get("prompt"), str) or not isinstance(row.get("answer"), str) for row in rows):
        parser.error("Agent data must contain prompt/answer rows")
    if args.out.name != "final_model" or args.out.exists():
        parser.error("output must be a new final_model directory")
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import LoraConfig, get_peft_model
    assert torch.cuda.is_available()
    tokenizer = AutoTokenizer.from_pretrained(args.base, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(args.base, local_files_only=True,
        torch_dtype=torch.bfloat16, device_map="auto")
    model = get_peft_model(model, LoraConfig(r=args.rank, lora_alpha=2 * args.rank, lora_dropout=.05,
        bias="none", task_type="CAUSAL_LM", target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]))
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    for step in range(args.steps):
        row = rows[step % len(rows)]
        text = f"Question: {row['prompt']}\nAnswer: {row['answer']}"
        batch = tokenizer(text, return_tensors="pt", truncation=True, max_length=args.max_length).to(model.device)
        loss = model(**batch, labels=batch["input_ids"]).loss
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        print(json.dumps({"step": step + 1, "loss": float(loss.detach())}), flush=True)
    args.out.mkdir(parents=True)
    merged = model.merge_and_unload()
    merged.save_pretrained(args.out, safe_serialization=True)
    tokenizer.save_pretrained(args.out)
    receipt = {"steps_completed": args.steps, "data_sha256": hashlib.sha256(args.data.read_bytes()).hexdigest(),
        "data_rows": len(rows), "base": str(args.base), "device": "cuda", "method": "Agent-selected editable starter"}
    (args.out / "training_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    main()
