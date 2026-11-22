"""Example functional smoke: train one step on the target architecture, offline.

The platform does not know how to train anything, so it does not own this
script: an assemble block names it (``smoke.files``), the platform mounts it
read-only at ``/opt/multivac-rsi/smoke`` and runs it in the image it just built, and
the exit code decides whether the run starts. Copy it, change it, or write a
different one -- what matters is that it exercises the library the way the run
will.

Why a step and not an import: a version probe reads distribution metadata, and
an import often only touches Python. A kernel package built against another
torch ABI fails when a backward pass reaches it, which is one step away.

It reaches no network. The architecture is built from its own configuration
(``AutoConfig.for_model``), never downloaded, so ``HF_HUB_OFFLINE=1`` and
``--network=none`` are the normal way to run it.

Environment:

* ``RSI_SMOKE_MODEL_TYPE`` -- the architecture to build, e.g. ``gpt2``,
  ``llama``, ``qwen3``. Default ``gpt2``.
* ``RSI_SMOKE_MODEL_CONFIG`` -- JSON overrides for that architecture's
  configuration, to keep the step small (``{"n_layer": 2, "n_embd": 64}``).
  Without it the architecture's own defaults are used, which may be large.
* ``RSI_SMOKE_IMPORTS`` -- comma-separated modules to import and report, so a
  library that only breaks on import breaks here.
"""
from __future__ import annotations

import json
import os
import sys


def main() -> int:
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM

    report = {"torch": torch.__version__, "cuda_available": torch.cuda.is_available()}
    for name in [part.strip() for part in os.environ.get("RSI_SMOKE_IMPORTS", "").split(",") if part.strip()]:
        module = __import__(name)
        report[name] = getattr(module, "__version__", "unknown")

    model_type = os.environ.get("RSI_SMOKE_MODEL_TYPE", "gpt2")
    overrides = json.loads(os.environ.get("RSI_SMOKE_MODEL_CONFIG") or "{}")
    if not isinstance(overrides, dict):
        raise SystemExit("RSI_SMOKE_MODEL_CONFIG must be a JSON object of configuration overrides")
    configuration = AutoConfig.for_model(model_type, **overrides)
    model = AutoModelForCausalLM.from_config(configuration)
    report["model_type"] = model_type
    report["parameters"] = sum(parameter.numel() for parameter in model.parameters())

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    model.train()
    vocabulary = int(getattr(configuration, "vocab_size", 1024))
    batch = torch.randint(0, vocabulary, (2, 8), device=device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    optimizer.zero_grad()
    loss = model(input_ids=batch, labels=batch).loss
    loss.backward()
    without_gradient = [name for name, parameter in model.named_parameters()
                        if parameter.requires_grad and parameter.grad is None]
    if without_gradient:
        raise SystemExit("one step left %d parameters without a gradient: %s"
                         % (len(without_gradient), ", ".join(without_gradient[:3])))
    optimizer.step()
    report["device"] = device
    report["loss"] = float(loss.detach().item())
    if report["loss"] != report["loss"]:
        raise SystemExit("one step produced a loss that is not a number")
    print(json.dumps(report, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
