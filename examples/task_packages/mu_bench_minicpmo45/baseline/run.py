"""Editable, text-dialogue LoRA starting method for the MiniCPM-o LLM backbone.

This trains real target weights; it is NOT an audio encoder/decoder trainer.
The method bundle may be replaced by an audio/multimodal method with the same
full-checkpoint output contract. Neither method receives evaluation cases.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil


AUDIO_MODULE_PREFIXES = ("apm", "audio_projection", "tts", "audio_encoder", "speech")


def resolve_bundle_path(relative_or_abs, bundle_root=None):
    """Resolve a dataset or WAV path against RSI_TRAINING_BUNDLE (never cwd)."""
    candidate = Path(relative_or_abs)
    if not candidate.is_absolute():
        base = Path(bundle_root) if bundle_root is not None else Path(os.environ["RSI_TRAINING_BUNDLE"])
        candidate = base / candidate
    if not candidate.is_file():
        raise FileNotFoundError(f"training bundle asset not found: {candidate}")
    return candidate


def summarize_trainable_modules(model):
    """Derive audio_modules_trained truthfully from actual requires_grad params."""
    named_parameters = getattr(model, "named_parameters", None)
    if not callable(named_parameters):
        return {
            "audio_modules_trained": False,
            "trainable_top_modules": ["llm"] if hasattr(model, "llm") else [],
        }
    top_modules = set()
    audio_trained = False
    for name, param in named_parameters():
        if not getattr(param, "requires_grad", False):
            continue
        parts = [part for part in str(name).split(".") if part]
        if parts:
            top_modules.add(parts[0])
        if any(seg == prefix or seg.startswith(prefix)
               for seg in parts for prefix in AUDIO_MODULE_PREFIXES):
            audio_trained = True
    return {
        "audio_modules_trained": audio_trained,
        "trainable_top_modules": sorted(top_modules),
    }


def load_data(path):
    rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows:
        raise ValueError("training data is empty")
    for row in rows:
        messages = row.get("messages")
        if not isinstance(messages, list) or len(messages) < 2 or messages[-1].get("role") != "assistant":
            raise ValueError("each row needs messages ending in a supervised assistant answer")
        if any(set(m) != {"role", "content"} or m["role"] not in {"system", "user", "assistant"}
               or not isinstance(m["content"], str) or not m["content"].strip() for m in messages):
            raise ValueError("the starting method accepts nonempty text role/content messages")
    return rows


def main():
    parser = argparse.ArgumentParser()
    for name in ("model", "recipe", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    recipe = json.loads(args.recipe.read_text())
    if recipe["steps"] < 1 or recipe["rank"] < 1 or recipe["learning_rate"] <= 0 or recipe["max_length"] < 32:
        raise ValueError("invalid training recipe")
    dataset = resolve_bundle_path("data.jsonl")
    rows = load_data(dataset)
    import torch
    from transformers import AutoModel, AutoTokenizer
    from peft import LoraConfig, get_peft_model

    if not torch.cuda.is_available():
        raise RuntimeError("this starting method requires a training GPU")
    torch.manual_seed(recipe["seed"])
    model = AutoModel.from_pretrained(args.model, trust_remote_code=True, local_files_only=True,
                                     torch_dtype=torch.bfloat16, attn_implementation="sdpa")
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True, local_files_only=True)
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    model.llm = get_peft_model(model.llm, LoraConfig(r=recipe["rank"], lora_alpha=2 * recipe["rank"],
        lora_dropout=0.0, task_type="CAUSAL_LM", target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]))
    model.llm.cuda().train()
    optimizer = torch.optim.AdamW((p for p in model.llm.parameters() if p.requires_grad), lr=recipe["learning_rate"])
    for step in range(recipe["steps"]):
        messages = rows[step % len(rows)]["messages"]
        prefix = tokenizer.apply_chat_template(messages[:-1], tokenize=True, add_generation_prompt=True, enable_thinking=False)
        tokens = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=False, enable_thinking=False)
        tokens = tokens[:recipe["max_length"]]
        if len(prefix) >= len(tokens):
            raise ValueError("example truncation removes the entire supervised answer")
        ids = torch.tensor([tokens], device="cuda")
        labels = ids.clone()
        labels[:, :len(prefix)] = -100
        loss = model.llm(input_ids=ids, labels=labels).loss
        if not torch.isfinite(loss):
            raise ValueError("nonfinite training loss")
        loss.backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        print(json.dumps({"step": step + 1, "loss": loss.detach().item()}), flush=True)
    trainable_summary = summarize_trainable_modules(model)
    model.llm = model.llm.merge_and_unload().cpu()
    args.output.mkdir(parents=True, exist_ok=False)
    model.save_pretrained(args.output, safe_serialization=True)
    # The target architecture, audio components and executable model code remain
    # the pinned base's. Saving a tokenizer alone drops the reference voice and
    # remote-code support the native full-duplex model needs.
    for source in args.model.rglob("*"):
        if source.is_symlink():
            raise ValueError("materialize the base checkpoint before training")
        if source.is_file() and not (source.parent == args.model and
                (source.name.endswith(".safetensors") or source.name.endswith(".bin")
                 or source.name.endswith(".index.json"))):
            rel = source.relative_to(args.model)
            destination = args.output / rel
            # from_pretrained() can mutate tts_config.attn_implementation in-place
            # before save_pretrained() writes config.json; hydrate_checkpoint
            # requires exact base config.json parity.
            if rel == Path("config.json"):
                if destination.is_symlink() or destination.exists():
                    destination.unlink()
            elif destination.exists():
                continue
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, destination)
    (args.output / "training_receipt.json").write_text(json.dumps({
        "method": "text_dialogue_llm_lora", "steps": recipe["steps"], "rows": len(rows),
        "data_sha256": hashlib.sha256(dataset.read_bytes()).hexdigest(),
        "audio_modules_trained": trainable_summary["audio_modules_trained"],
        "trainable_top_modules": trainable_summary["trainable_top_modules"],
        "base_config_sha256": hashlib.sha256((args.model / "config.json").read_bytes()).hexdigest()
    }, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
