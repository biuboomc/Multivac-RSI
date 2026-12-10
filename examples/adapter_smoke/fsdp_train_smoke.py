"""Host-pinned PyTorch FSDP (torch.distributed.fsdp) smoke training program.

Runs under Multivac-RSI's built-in ``pinned_program`` training adapter inside
the prepared ``gpu_base`` or ``training_base`` image (``fsdp`` is an undriven
``base`` role shipped inside ``torch``, not a standalone trainer adapter).

Wraps a local HuggingFace ``AutoModelForCausalLM`` checkpoint with
``torch.distributed.fsdp.FullyShardedDataParallel``, runs ``max_steps`` real
optimizer steps over a bound JSON Lines dataset, gathers the full state dict on
rank 0, and saves a loadable HuggingFace checkpoint plus ``trainer_state.json``.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import socket
import time

import torch
import torch.distributed as dist
from torch.distributed.fsdp import (
    FullStateDictConfig,
    FullyShardedDataParallel as FSDP,
    MixedPrecision,
    ShardingStrategy,
    StateDictType,
)
from transformers import AutoModelForCausalLM, AutoTokenizer

_STRATEGIES = {
    "FULL_SHARD": ShardingStrategy.FULL_SHARD,
    "SHARD_GRAD_OP": ShardingStrategy.SHARD_GRAD_OP,
    "NO_SHARD": ShardingStrategy.NO_SHARD,
    "HYBRID_SHARD": ShardingStrategy.HYBRID_SHARD,
}


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _load_rows(data_path: Path) -> list[dict]:
    if data_path.is_dir():
        candidates = sorted(p for p in data_path.iterdir() if p.is_file() and p.suffix in (".jsonl", ".json"))
        if not candidates:
            raise FileNotFoundError(f"No .jsonl or .json dataset files under {data_path}")
        target = candidates[0]
    else:
        target = data_path
    raw = target.read_text(encoding="utf-8").strip()
    if raw.startswith("["):
        return json.loads(raw)
    return [json.loads(line) for line in raw.splitlines() if line.strip()]


def _format_row(row: dict, tokenizer) -> str:
    if "text" in row and isinstance(row["text"], str):
        return row["text"]
    if "messages" in row or "conversations" in row:
        msgs = row.get("messages") or row.get("conversations")
        if hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
            try:
                return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
            except Exception:
                pass
        return "\n".join(
            f"{m.get('role') or m.get('from') or 'user'}: {m.get('content') or m.get('value') or ''}"
            for m in msgs
        )
    if "instruction" in row and "output" in row:
        inp = row.get("input") or ""
        return f"{row['instruction']}\n{inp}\n{row['output']}" if inp else f"{row['instruction']}\n{row['output']}"
    if "prompt" in row and "completion" in row:
        return str(row["prompt"]) + str(row["completion"])
    raise ValueError("Unsupported dataset row schema for FSDP smoke training")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--recipe", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

    recipe = json.loads(args.recipe.read_text(encoding="utf-8"))
    max_steps = int(recipe.get("max_steps", 6))
    batch_size = int(recipe.get("per_device_train_batch_size", 1))
    max_length = int(recipe.get("max_length", 128))
    learning_rate = float(recipe.get("learning_rate", 1e-4))
    seed = int(recipe.get("seed", 42))
    dtype_name = str(recipe.get("dtype", "bfloat16"))
    strategy_name = str(recipe.get("sharding_strategy", "FULL_SHARD"))
    if strategy_name not in _STRATEGIES:
        raise ValueError(f"Unsupported FSDP sharding_strategy: {strategy_name}")

    use_cuda = torch.cuda.is_available() and os.environ.get("FSDP_FORCE_CPU") != "1"
    backend = "nccl" if use_cuda else "gloo"

    if "RANK" not in os.environ:
        os.environ["RANK"] = "0"
        os.environ["LOCAL_RANK"] = "0"
        os.environ["WORLD_SIZE"] = "1"
        os.environ["MASTER_ADDR"] = "127.0.0.1"
        os.environ["MASTER_PORT"] = str(_free_port())

    rank = int(os.environ["RANK"])
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world_size = int(os.environ["WORLD_SIZE"])

    if use_cuda:
        torch.cuda.set_device(local_rank)
        torch.cuda.reset_peak_memory_stats(local_rank)
    device = torch.device(f"cuda:{local_rank}" if use_cuda else "cpu")

    if not dist.is_initialized():
        dist.init_process_group(backend=backend, rank=rank, world_size=world_size)

    try:
        torch.manual_seed(seed + rank)
        if use_cuda:
            torch.cuda.manual_seed_all(seed + rank)

        tokenizer = AutoTokenizer.from_pretrained(str(args.model), local_files_only=True)
        if tokenizer.pad_token is None and tokenizer.eos_token is not None:
            tokenizer.pad_token = tokenizer.eos_token
        # Causal LM SFT requires right-padding; left-padding produces all-masked leading rows in SDPA (NaN gradients).
        tokenizer.padding_side = "right"

        base_model = AutoModelForCausalLM.from_pretrained(
            str(args.model),
            local_files_only=True,
            dtype=torch.float32,
        )
        if getattr(base_model, "config", None) is not None:
            base_model.config.use_cache = False
        base_model.to(device)

        amp_dtype = None
        if use_cuda and dtype_name in ("bfloat16", "bf16"):
            amp_dtype = torch.bfloat16
        elif use_cuda and dtype_name in ("float16", "fp16"):
            amp_dtype = torch.float16

        fsdp_model = FSDP(
            base_model,
            sharding_strategy=_STRATEGIES[strategy_name],
            mixed_precision=None,
            device_id=local_rank if use_cuda else None,
            use_orig_params=True,
        )

        rows = _load_rows(args.data)
        texts = [_format_row(r, tokenizer) for r in rows]

        optimizer = torch.optim.AdamW(
            fsdp_model.parameters(),
            lr=learning_rate,
            weight_decay=float(recipe.get("weight_decay", 0.0)),
        )

        fsdp_model.train()
        t0 = time.monotonic()
        log_history = []
        idx = 0
        for step in range(1, max_steps + 1):
            batch_texts = [texts[(idx + i) % len(texts)] for i in range(batch_size)]
            idx = (idx + batch_size) % len(texts)
            enc = tokenizer(
                batch_texts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_length,
            ).to(device)
            labels = enc["input_ids"].clone()
            if tokenizer.pad_token_id is not None and "attention_mask" in enc:
                labels[enc["attention_mask"] == 0] = -100
            optimizer.zero_grad(set_to_none=True)
            if amp_dtype is not None:
                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    out = fsdp_model(**enc, labels=labels)
                    loss = out.loss.float()
            else:
                out = fsdp_model(**enc, labels=labels)
                loss = out.loss
            loss.backward()
            if world_size > 1:
                fsdp_model.clip_grad_norm_(float(recipe.get("max_grad_norm", 1.0)))
            else:
                torch.nn.utils.clip_grad_norm_(fsdp_model.parameters(), float(recipe.get("max_grad_norm", 1.0)))
            optimizer.step()
            loss_val = float(loss.detach().item())
            if not math.isfinite(loss_val):
                raise RuntimeError(f"Non-finite FSDP training loss at step {step}: {loss_val}")
            log_history.append({"step": step, "loss": round(loss_val, 6)})
            if rank == 0:
                print(f"fsdp step={step}/{max_steps} loss={loss_val:.6f}", flush=True)

        train_runtime = round(time.monotonic() - t0, 4)
        peak_gpu_gib = round(torch.cuda.max_memory_allocated(local_rank) / (1024 ** 3), 4) if use_cuda else 0.0

        save_policy = FullStateDictConfig(offload_to_cpu=True, rank0_only=True)
        with FSDP.state_dict_type(fsdp_model, StateDictType.FULL_STATE_DICT, save_policy):
            cpu_state = fsdp_model.state_dict()

        if rank == 0:
            args.output.mkdir(parents=True, exist_ok=True)
            base_model.save_pretrained(str(args.output), state_dict=cpu_state, safe_serialization=True)
            tokenizer.save_pretrained(str(args.output))
            losses = [e["loss"] for e in log_history]
            state_payload = {
                "global_step": max_steps,
                "log_history": log_history,
                "train_runtime": train_runtime,
                "train_loss": round(sum(losses) / len(losses), 6) if losses else None,
                "fsdp_sharding_strategy": strategy_name,
                "world_size": world_size,
                "device": str(device),
                "peak_gpu_gib": peak_gpu_gib,
                "torch_version": torch.__version__,
            }
            (args.output / "trainer_state.json").write_text(
                json.dumps(state_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
            )
            for base, dirs, files in os.walk(args.output, followlinks=False):
                for name in dirs + files:
                    candidate = Path(base, name)
                    if candidate.is_symlink():
                        candidate.unlink()
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
