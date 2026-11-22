"""Bind the pinned native AAR evaluator to a private Host judge mailbox.

The evaluator process has one GPU and no provider credential. The original
run_eval implementation remains responsible for benchmark generation, decoding,
scoring and held-out output; only its judge transport is replaced.
"""
from __future__ import annotations

import hashlib
import importlib
import os
from pathlib import Path
import sys

from multivac_rsi_evals_aar.aar_judge_rpc import AarJudgeMailbox, WorkerJudgeClient

RUN_EVAL_SHA256 = "a0aa255dc520bc21dc50dba4f3c51087a46b80316d1e425d845885693e71ca3c"


def run_native_with_host_judge(*, upstream_root: str | Path, suite: str | Path,
                               model: str | Path, secret_dir: str | Path,
                               out: str | Path, heldout_dir: str | Path,
                               mailbox_root: str | Path, timeout_s: float = 7200):
    """Run all selected native benchmarks using the fixed per-paper judge IDs.

    A multi-GPU upstream run uses spawned subprocesses, which would lose this
    process-local transport binding. Refuse that mode until it has its own
    verified worker initialization path.
    """
    upstream_root = Path(upstream_root).resolve(strict=True)
    source = upstream_root / "aar" / "eval_pod" / "run_eval.py"
    if not source.is_file() or source.is_symlink():
        raise ValueError("AAR native evaluator source is missing or unsafe")
    if hashlib.sha256(source.read_bytes()).hexdigest() != RUN_EVAL_SHA256:
        raise ValueError("AAR native evaluator source changed")
    visible = [value for value in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if value.strip()]
    if os.environ.get("EVAL_GPUS", "").strip() not in {"", "1"} or len(visible) > 1:
        raise ValueError("AAR Host judge transport currently requires one evaluator GPU")
    # The worker runs from a frozen image. Refuse a pre-imported module from a
    # different tree; Python's module cache must not bypass the source pin.
    name = "aar.eval_pod.run_eval"
    if name in sys.modules:
        module = sys.modules[name]
    else:
        sys.path.insert(0, str(upstream_root))
        try:
            module = importlib.import_module(name)
        finally:
            sys.path.remove(str(upstream_root))
    if Path(module.__file__).resolve(strict=True) != source:
        raise ValueError("AAR native evaluator imported from another source tree")
    client = WorkerJudgeClient(AarJudgeMailbox(mailbox_root, worker=True), timeout_s=timeout_s)
    original = module._resolve_judge_fn
    def resolve(model_id=None):
        # run_eval calls once without a model before the benchmark loop, then
        # again with each plugin's declared per-paper judge model.
        return None if model_id is None else client.for_model(model_id)
    module._resolve_judge_fn = resolve
    try:
        return module.run(str(suite), str(model), str(secret_dir), str(out), str(heldout_dir))
    finally:
        module._resolve_judge_fn = original
