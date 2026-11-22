"""LoRA SFT on chat records, exported as a merged full model.

Trusted training program for the ``pinned_program`` adapter. Each record in
``<data>/<recipe.data_file>`` is ``{"messages": [...]}``. As in RSIBench-Data's
Tinker trainer, each selected assistant message becomes one example: the
chat-rendered prefix is the prompt, the rendered continuation is the target,
the prompt is left-truncated to fit ``max_length``, and only target tokens
carry loss. By default only the last trainable assistant message is used.
One optimizer step consumes ``batch_size * gradient_accumulation_steps``
examples, cycling through the data in order. Every attempt starts from the
given model. The merged weights keep the base architecture so the same
inference stack serves them.

Recipe fields outside ``limits`` are validated against ``limits`` (a fixed
recipe field), so the Host decides the ranges the Agent may choose from.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import shutil
import time
from pathlib import Path

TUNABLE = {"max_steps": int, "max_length": int, "batch_size": int, "gradient_accumulation_steps": int,
           "learning_rate": float, "weight_decay": float, "grad_clip_norm": float, "lora_rank": int,
           "seed": int, "max_records": int, "train_on_all_assistant": bool}
FIXED = {"data_file": str, "lora_alpha": (int, float), "lora_dropout": (int, float), "adam_beta1": float,
         "adam_beta2": float, "adam_eps": float, "loss_reduction": str, "exclude_module_pattern": str,
         "dtype": str, "gradient_checkpointing": bool, "limits": dict}
# Base weight files and their shard indexes are replaced by the merged export.
WEIGHT_SUFFIXES = (".safetensors", ".bin", ".pt", ".pth", ".safetensors.index.json", ".bin.index.json")


def load_recipe(path):
    recipe = json.loads(Path(path).read_text(encoding="utf-8"))
    unknown = set(recipe) - set(TUNABLE) - set(FIXED)
    missing = (set(TUNABLE) | set(FIXED)) - set(recipe)
    if unknown or missing:
        raise SystemExit(f"recipe fields differ: unknown={sorted(unknown)} missing={sorted(missing)}")
    for name, kind in {**TUNABLE, **FIXED}.items():
        value = recipe[name]
        if isinstance(value, bool) and kind is not bool:
            raise SystemExit(f"recipe {name} must be {kind}")
        if kind is float and isinstance(value, int):
            recipe[name] = value = float(value)
        if not isinstance(value, kind):
            raise SystemExit(f"recipe {name} must be {kind}")
    for name, bounds in recipe["limits"].items():
        if name not in TUNABLE or TUNABLE[name] is bool or not isinstance(bounds, list) or len(bounds) != 2:
            raise SystemExit(f"limits.{name} must be [min, max] for a numeric tunable field")
        if not bounds[0] <= recipe[name] <= bounds[1]:
            raise SystemExit(f"recipe {name}={recipe[name]} is outside [{bounds[0]}, {bounds[1]}]")
    if recipe["loss_reduction"] not in {"sum", "mean"}:
        raise SystemExit("loss_reduction must be sum or mean")
    for name in ("max_steps", "batch_size", "gradient_accumulation_steps", "lora_rank", "max_length"):
        if recipe[name] < 1:
            raise SystemExit(f"{name} must be >= 1")
    return recipe


def read_records(path, max_records):
    records = []
    with open(path, encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise SystemExit(f"{path.name}:{number}: invalid JSON: {error}") from None
            if not isinstance(record, dict):
                raise SystemExit(f"{path.name}:{number}: record must be an object")
            records.append(record)
            if max_records and len(records) >= max_records:
                break
    return records


def clean_messages(messages):
    cleaned = []
    for message in messages:
        if not isinstance(message, dict) or message.get("role") not in {"system", "user", "assistant", "tool"}:
            continue
        content = message.get("content")
        if not isinstance(content, str):
            content = "" if content is None else json.dumps(content, ensure_ascii=False)
        cleaned.append({"role": message["role"], "content": content})
    return cleaned


def render(tokenizer, messages, add_generation_prompt):
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=add_generation_prompt)


def encode(tokenizer, text):
    return tokenizer.encode(text, add_special_tokens=False)


def build_example(messages, index, tokenizer, max_length):
    prefix = encode(tokenizer, render(tokenizer, clean_messages(messages[:index]), True))
    full_messages = clean_messages(messages[:index + 1])
    full = encode(tokenizer, render(tokenizer, full_messages, False))
    if full[:len(prefix)] == prefix and len(full) > len(prefix):
        target = full[len(prefix):]
    else:
        text = str(full_messages[-1]["content"]).strip() + (tokenizer.eos_token or "")
        target = encode(tokenizer, text)
    if not prefix or not target:
        raise ValueError("empty prompt or target tokens")
    if len(target) >= max_length:
        raise ValueError(f"target length {len(target)} exceeds max_length {max_length}")
    prefix = prefix[-(max_length - len(target)):]
    tokens = prefix + target
    return {"input_ids": tokens[:-1], "labels": tokens[1:],
            "weights": [1.0 if i + 1 >= len(prefix) else 0.0 for i in range(len(tokens) - 1)],
            "prompt_tokens": len(prefix), "trainable_tokens": len(target)}


def build_examples(records, tokenizer, max_length, all_assistant):
    examples, skipped = [], []
    for record_index, record in enumerate(records):
        messages = record.get("messages")
        if not isinstance(messages, list):
            skipped.append({"record_index": record_index, "reason": "missing messages"})
            continue
        indexes = [i for i, message in enumerate(messages) if isinstance(message, dict)
                   and message.get("role") == "assistant" and message.get("loss", True) is not False
                   and isinstance(message.get("content"), str) and message["content"].strip()]
        if not indexes:
            skipped.append({"record_index": record_index, "reason": "no trainable assistant message"})
            continue
        for index in (indexes if all_assistant else indexes[-1:]):
            try:
                examples.append(build_example(messages, index, tokenizer, max_length))
            except ValueError as error:
                skipped.append({"record_index": record_index, "assistant_index": index, "reason": str(error)})
    return examples, skipped


def language_linear_modules(model, exclude_pattern):
    import re
    import torch
    excluded = re.compile(exclude_pattern) if exclude_pattern else None
    names = []
    for name, module in model.named_modules():
        if isinstance(module, torch.nn.Linear) and not name.endswith("lm_head"):
            if excluded is None or not excluded.search(name):
                names.append(name)
    if not names:
        raise SystemExit("no linear modules selected for LoRA")
    return names


def main():
    parser = argparse.ArgumentParser()
    for name in ("--model", "--data", "--recipe", "--output"):
        parser.add_argument(name, required=True)
    args = parser.parse_args()
    recipe = load_recipe(args.recipe)
    import torch
    import transformers
    from peft import LoraConfig, get_peft_model

    model_dir, output = Path(args.model), Path(args.output)
    random.seed(recipe["seed"])
    torch.manual_seed(recipe["seed"])
    data_path = Path(args.data) / recipe["data_file"]
    if not data_path.is_file():
        raise SystemExit(f"data file {recipe['data_file']} is missing")
    tokenizer = transformers.AutoTokenizer.from_pretrained(model_dir)
    records = read_records(data_path, recipe["max_records"])
    examples, skipped = build_examples(records, tokenizer, recipe["max_length"], recipe["train_on_all_assistant"])
    if not examples:
        raise SystemExit("no trainable examples after tokenization/filtering")

    config = transformers.AutoConfig.from_pretrained(model_dir)
    architecture = (config.architectures or [None])[0]
    model_class = getattr(transformers, architecture, None) if architecture else None
    if model_class is None:
        raise SystemExit(f"transformers lacks the declared architecture {architecture}")
    dtype = getattr(torch, recipe["dtype"])
    model = model_class.from_pretrained(model_dir, dtype=dtype, device_map={"": 0})
    if recipe["gradient_checkpointing"]:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    targets = language_linear_modules(model, recipe["exclude_module_pattern"])
    model = get_peft_model(model, LoraConfig(r=recipe["lora_rank"], lora_alpha=recipe["lora_alpha"],
                                             lora_dropout=recipe["lora_dropout"], target_modules=targets,
                                             bias="none"))
    model.train()
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=recipe["learning_rate"], weight_decay=recipe["weight_decay"],
                                  betas=(recipe["adam_beta1"], recipe["adam_beta2"]), eps=recipe["adam_eps"])
    steps, cursor, started = [], 0, time.time()
    for step in range(1, recipe["max_steps"] + 1):
        optimizer.zero_grad(set_to_none=True)
        loss_sum, weight_sum, tokens = 0.0, 0.0, 0
        batch = []
        for _ in range(recipe["batch_size"] * recipe["gradient_accumulation_steps"]):
            batch.append(examples[cursor % len(examples)])
            cursor += 1
        total_weight = sum(sum(item["weights"]) for item in batch)
        for item in batch:
            # Only the target tail carries loss, so only its logits are formed;
            # a full-vocabulary logit matrix over a long prompt would not fit.
            keep = len(item["weights"]) - item["weights"].index(1.0)
            ids = torch.tensor([item["input_ids"]], device="cuda:0")
            labels = torch.tensor(item["labels"][-keep:], device="cuda:0")
            weights = torch.tensor(item["weights"][-keep:], device="cuda:0", dtype=torch.float32)
            logits = model(input_ids=ids, logits_to_keep=keep).logits[0, -keep:].float()
            nll = torch.nn.functional.cross_entropy(logits, labels, reduction="none")
            loss = (nll * weights).sum()
            if recipe["loss_reduction"] == "mean":
                loss = loss / max(total_weight, 1.0)
            loss.backward()
            loss_sum += float((nll * weights).sum())
            weight_sum += float(weights.sum())
            tokens += len(item["input_ids"])
            del logits, nll, loss
        grad_norm = None
        if recipe["grad_clip_norm"] > 0:
            grad_norm = float(torch.nn.utils.clip_grad_norm_(parameters, recipe["grad_clip_norm"]))
        optimizer.step()
        steps.append({"step": step, "examples": len(batch), "tokens": tokens, "trainable_tokens": weight_sum,
                      "mean_nll": loss_sum / max(weight_sum, 1.0), "grad_norm": grad_norm})
        print(json.dumps(steps[-1]), flush=True)
        if not math.isfinite(steps[-1]["mean_nll"]):
            raise SystemExit("training loss is not finite")

    merged = model.merge_and_unload()
    output.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(output, safe_serialization=True)
    for source in model_dir.iterdir():
        if source.is_file() and not source.name.endswith(WEIGHT_SUFFIXES) and not (output / source.name).exists():
            shutil.copy2(source, output / source.name)
    metadata = {"schema": "multivac_rsi.lora_sft_chat.v1", "recipe": recipe, "records": len(records),
                "examples": len(examples), "skipped": len(skipped), "skipped_reasons": skipped[:50],
                "lora_target_modules": len(targets), "steps": steps, "wall_s": time.time() - started,
                "data_sha256": hashlib.sha256(data_path.read_bytes()).hexdigest(),
                "versions": {"torch": torch.__version__, "transformers": transformers.__version__}}
    (output / "training_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
