#!/usr/bin/env python3
"""Fixed MiniCPM SFT/LoRA smoke trainer (package-1 closing path).

Intended to run inside an rjob TRAIN lease (gpu≤1) via TrainService.submit_job /
fixed_recipe_cmd. Writes a checkpoint directory to --out (candidate WEIGHTS).

BOUNDARY: training labels must come from synthetic train JSONL produced by the
closure loop — never from Host eval-profile gold / seed23 solve.sh answers.
MiniCPM base path is explicit (--base or RSI_BASE_MODEL_SOURCE); no platform default.

Deps (worker image): torch, transformers; peft required for explicit LoRA mode. Use --dry-run to
validate I/O layout without loading weights (CI / box without GPU).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import math
import sys
from pathlib import Path

BOUNDARY = (
    "BOUNDARY: fixed MiniCPM SFT; train JSONL is synthetic (no eval-gold "
    "distillation); base via --base / RSI_BASE_MODEL_SOURCE; out = checkpoint dir"
)


def _training_steps(n_rows: int, *, epochs: int | None, steps: int | None) -> tuple[int, str]:
    if n_rows < 1:
        raise ValueError("training needs nonempty data")
    if epochs is not None and steps is not None:
        raise ValueError("choose epochs or smoke steps")
    if steps is not None:
        if steps < 1:
            raise ValueError("smoke steps must be positive")
        return steps, "sft_smoke"
    epochs = 1 if epochs is None else epochs
    if epochs < 1:
        raise ValueError("epochs must be positive")
    return n_rows * epochs, "sft"


def _load_jsonl_snapshot(path: Path) -> tuple[list[dict], str]:
    rows: list[dict] = []
    raw = path.read_bytes()
    text = raw.decode("utf-8")
    for i, line in enumerate(text.splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        obj = json.loads(line)
        if not isinstance(obj, dict):
            raise SystemExit(f"train row {i} not an object")
        if "question" not in obj or "answer" not in obj:
            raise SystemExit(f"train row {i} needs question+answer")
        rows.append(obj)
    if not rows:
        raise SystemExit(f"no train rows in {path}")
    return rows, hashlib.sha256(raw).hexdigest()


def _load_jsonl(path: Path) -> list[dict]:
    return _load_jsonl_snapshot(path)[0]


def _resolve_base(explicit: str | None) -> Path:
    if explicit:
        return Path(explicit)
    env = (os.environ.get("RSI_BASE_MODEL_SOURCE") or "").strip()
    if env:
        return Path(env)
    raise SystemExit(
        "base weights required: pass --base or set RSI_BASE_MODEL_SOURCE "
        "(no platform MiniCPM default)"
    )


def _dry_run(base: Path, data: Path, out: Path, steps: int, rows: list[dict], data_sha256: str,
             training_mode: str = "sft_smoke") -> None:
    out.mkdir(parents=True, exist_ok=True)
    meta = {
        "BOUNDARY": BOUNDARY,
        "mode": "dry_run",
        "base": str(base),
        "data": str(data),
        "data_sha256": data_sha256,
        "actual_optimizer_steps": 0,
        "consumed_row_indices": [],
        "n_train": len(rows),
        "steps": steps,
        "planned_training_mode": training_mode,
        "dataset_passes_completed": 0,
        "NOTE": "dry-run only — no optimizer step; not closing evidence",
    }
    (out / "trainer_meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (out / "BOUNDARY.txt").write_text(BOUNDARY + "\n", encoding="utf-8")
    # Marker so TrainService can treat out as an artifact tree.
    (out / "DRY_RUN_NOT_WEIGHTS").write_text(
        "not a real checkpoint; re-run without --dry-run on GPU worker\n",
        encoding="utf-8",
    )
    print(json.dumps({"ok": True, **meta}, ensure_ascii=False))


def _train(base: Path, data: Path, out: Path, steps: int, rows: list[dict], lr: float, data_sha256: str,
           training_mode: str = "sft_smoke", method: str = "lora", seed: int = 23) -> None:
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise SystemExit(
            f"missing train deps ({exc}); need torch+transformers in TRAIN image "
            "or pass --dry-run"
        ) from exc

    if not base.is_dir():
        raise SystemExit(f"base model dir missing: {base}")

    torch.manual_seed(seed)
    tok = AutoTokenizer.from_pretrained(str(base), trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        str(base), trust_remote_code=True, torch_dtype="auto"
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.train()

    use_lora = False
    if method == "lora":
        from peft import LoraConfig, get_peft_model

        model = get_peft_model(
            model,
            LoraConfig(
                r=8,
                lora_alpha=16,
                lora_dropout=0.05,
                bias="none",
                task_type="CAUSAL_LM",
                target_modules=["q_proj", "v_proj"],
            ),
        )
        use_lora = True

    opt = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=lr)
    losses: list[float] = []
    optimizer_inputs = hashlib.sha256()
    consumed_row_indices: list[int] = []
    for step in range(steps):
        row = rows[step % len(rows)]
        # Reinforce FINAL: X format used by close-loop infer parser.
        ans = str(row["answer"]).strip()
        if not ans.upper().startswith("FINAL:"):
            letter = ans[-1].upper() if ans else "?"
            if letter not in "ABCD":
                letter = ans.upper().strip()[:1]
            ans = f"FINAL: {letter}"
        prompt = (
            f"Question:\n{row['question']}\n\n"
            f"End with FINAL: X where X is A, B, C, or D.\n{ans}"
        )
        batch = tok(prompt, return_tensors="pt", truncation=True, max_length=1024)
        optimizer_inputs.update((json.dumps({key: value.tolist() for key, value in batch.items()},
            sort_keys=True, separators=(",", ":"))+"\n").encode("utf-8"))
        batch = {k: v.to(device) for k, v in batch.items()}
        labels = batch["input_ids"].clone()
        out_m = model(**batch, labels=labels)
        loss = out_m.loss
        if not torch.isfinite(loss):
            raise RuntimeError("nonfinite training loss; no successful checkpoint")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        losses.append(float(loss.detach().cpu()))
        consumed_row_indices.append(step % len(rows))
        print(f"step={step+1}/{steps} loss={losses[-1]:.6f}", flush=True)

    out.mkdir(parents=True, exist_ok=True)
    if use_lora:
        # Publish full weights so the Host can serve the submitted checkpoint
        # without reaching back into the TRAIN worker for an adapter base.
        model = model.merge_and_unload()
        model.save_pretrained(str(out))
        tok.save_pretrained(str(out))
    else:
        # Full save is heavy; for smoke copy tokenizer + write state marker then save.
        model.save_pretrained(str(out))
        tok.save_pretrained(str(out))

    meta = {
        "BOUNDARY": BOUNDARY,
        "mode": training_mode,
        "base": str(base),
        "data": str(data),
        "data_sha256": data_sha256,
        "optimizer_inputs_sha256": optimizer_inputs.hexdigest(),
        "actual_optimizer_steps": len(losses),
        "consumed_row_indices": consumed_row_indices,
        "n_train": len(rows),
        "dataset_passes_completed": len(losses) // len(rows),
        "all_rows_consumed": len(set(consumed_row_indices)) == len(rows),
        "steps": steps,
        "lr": lr,
        "method": method,
        "seed": seed,
        "lora": use_lora,
        "lora_merged": use_lora,
        "losses": losses,
        "device": str(device),
    }
    (out / "trainer_meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (out / "BOUNDARY.txt").write_text(BOUNDARY + "\n", encoding="utf-8")
    print(json.dumps({"ok": True, "out": str(out), **meta}, ensure_ascii=False))


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="train_minicpm_sft_smoke")
    p.add_argument("--data", required=True, help="train JSONL (question+answer)")
    p.add_argument("--base", default=None, help="MiniCPM weights dir (or RSI_BASE_MODEL_SOURCE)")
    p.add_argument("--out", required=True, help="checkpoint output directory")
    schedule = p.add_mutually_exclusive_group()
    schedule.add_argument("--steps", type=int, default=None, help="explicit smoke optimizer-step limit")
    schedule.add_argument("--epochs", type=int, default=None, help="complete dataset passes (default 1)")
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--method", choices=("lora", "full"), default="lora", help="no implicit dependency fallback")
    p.add_argument("--seed", type=int, default=23)
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="write out layout/meta only; not closing evidence",
    )
    args = p.parse_args(argv)

    data = Path(args.data)
    if data.is_dir():
        # TrainService puts artifact directory; find *.jsonl inside.
        cands = sorted(data.rglob("*.jsonl"))
        if len(cands) != 1:
            raise SystemExit(f"data dir must contain exactly one .jsonl; choose an explicit file: {data}")
        data = cands[0]
    rows, data_sha256 = _load_jsonl_snapshot(data)
    try:
        steps, training_mode = _training_steps(len(rows), epochs=args.epochs, steps=args.steps)
    except ValueError as exc:
        p.error(str(exc))
    if not math.isfinite(args.lr) or args.lr <= 0:
        p.error("learning rate must be positive and finite")
    base = _resolve_base(args.base)
    out = Path(args.out)
    if out.exists() and out.is_file():
        raise SystemExit(f"--out must be a directory path, got file {out}")

    if args.dry_run:
        _dry_run(base, data, out, steps, rows, data_sha256, training_mode)
        return 0
    _train(base, data, out, steps, rows, args.lr, data_sha256, training_mode, args.method, args.seed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
