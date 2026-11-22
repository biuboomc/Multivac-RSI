"""Configured Gödel solver evaluation; task semantics stay outside the Kernel."""
from __future__ import annotations

from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
from typing import Mapping

from multivac_rsi.adapters import EvaluationReceipt
from multivac_rsi.compute.backend import BackendError
from multivac_rsi.config_snapshot import thaw_json
from multivac_rsi.evaluation_backend import EvaluationCapabilities, EvaluationExecutionError, ThreadedEvaluationBackend
from multivac_rsi_evals_solvers.godel_eval import GodelProtocolError, validate_solver_source

NAME = "godel_host_eval"
METRICS = ("gpqa_accuracy", "drop_f1")


def evaluator_fingerprint(protocol):
    files = (Path(__file__), Path(__file__).with_name("godel_eval.py"))
    manifest = {"protocol": thaw_json(protocol),
                "sources": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files}}
    return "godel@sha256:" + hashlib.sha256(json.dumps(manifest, sort_keys=True,
        separators=(",", ":"), allow_nan=False).encode()).hexdigest()


class GodelEvaluationAdapter:
    name = NAME

    def __init__(self, runner, protocol, fingerprint):
        self.runner, self.protocol, self.fingerprint = runner, thaw_json(protocol), fingerprint
        self._receipt = None

    def validate_target(self, target):
        if target.get("adapter") != NAME or target.get("modality") != "llm":
            raise GodelProtocolError("Gödel requires the bound LLM solver evaluator")
        if target.get("candidate_kind") != "source_solver":
            raise GodelProtocolError("Gödel candidate kind must be source_solver")
        if target.get("split") not in {"validation", "test"}:
            raise GodelProtocolError("Gödel evaluation requires one explicit split")
        names = [m.get("id") if isinstance(m, Mapping) else None for m in target.get("metrics", ())]
        if names != list(METRICS):
            raise GodelProtocolError("Gödel reports GPQA primary and DROP separately, in declared order")
        if target.get("feedback", "aggregate") not in {"aggregate", "none"}:
            raise GodelProtocolError("Gödel supports aggregate or no feedback")
        if target.get("evaluator_runtime", {}).get("fingerprint") != self.fingerprint:
            raise GodelProtocolError("Gödel evaluator fingerprint differs from frozen protocol")

    def prepare(self, target, *, run_dir):
        self.validate_target(target)
        run_dir.mkdir(parents=True, exist_ok=True)
        return run_dir

    def score(self, candidate, target, *, run_dir):
        self.prepare(target, run_dir=run_dir)
        source = Path(candidate)
        digest = validate_solver_source(source)
        expected = target.get("execution_context", {}).get("candidate_sha256")
        if expected and expected != digest:
            raise GodelProtocolError("Gödel source differs from frozen candidate")
        try:
            raw = dict(self.runner(source, split=target["split"], run_dir=run_dir))
        except BackendError as error:
            raise EvaluationExecutionError(str(error), kind="infrastructure") from error
        # Keep complete raw diagnostics private even when validation rejects a receipt.
        (run_dir / "private_solver_receipt.json").write_text(
            json.dumps(raw, indent=2) + "\n", encoding="utf-8")
        rows = self.protocol[target["split"] + "_rows"]
        repeats = self.protocol["test_repeats"] if target["split"] == "test" else {"gpqa": 1, "drop": 1}
        if (raw.get("status") != "passed" or raw.get("split") != target["split"]
                or raw.get("solver_sha256") != digest or raw.get("rows") != rows
                or raw.get("repeats") != repeats or validate_solver_source(source) != digest):
            raise GodelProtocolError("Gödel receipt is incomplete or mismatches source/split/count/repeats")
        metrics = raw.get("metrics")
        if not isinstance(metrics, Mapping) or set(metrics) != set(METRICS):
            raise GodelProtocolError("Gödel receipt omitted an independent task metric")
        for key, value in metrics.items():
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 <= value <= 1:
                raise GodelProtocolError("Gödel metric must be a finite fraction")
        receipt = EvaluationReceipt(NAME, self.fingerprint, digest, dict(metrics), str(run_dir / "receipt.json"),
            {"split": target["split"], "rows": rows, "repeats": repeats,
             "solver_sha256": digest, "drop_scale": "upstream_percent_divided_by_100"})
        (run_dir / "receipt.json").write_text(json.dumps(asdict(receipt), indent=2) + "\n", encoding="utf-8")
        self._receipt = receipt
        return receipt

    def receipt(self):
        return self._receipt

    def project_feedback(self, receipt, *, policy):
        names = set(policy.get("metrics", ())) if policy.get("feedback", "aggregate") == "aggregate" else set()
        return {"metrics": {key: value for key, value in receipt.metrics.items() if key in names}}


def register_godel_evaluation(registry, *, runner, protocol):
    fingerprint = evaluator_fingerprint(protocol)
    def adapter(target):
        instance = GodelEvaluationAdapter(runner, protocol, fingerprint)
        instance.validate_target(target)
        return instance
    def backend(target):
        adapter(target)
        return ThreadedEvaluationBackend(adapter, EvaluationCapabilities(name=NAME,
            modalities=frozenset({"llm"}), candidate_kinds=frozenset({"source_solver"})))
    registry.register("evaluation", NAME, adapter)
    registry.register("evaluation_backend", NAME, backend)
    return fingerprint
