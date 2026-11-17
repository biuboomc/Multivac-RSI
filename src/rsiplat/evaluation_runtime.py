"""Host-side command evaluation runtime.

This is the first concrete EvaluationAdapter runtime.  It does not know about
GPQA, AIME, lm-eval, or a particular vendor: a configured evaluator command
receives a candidate path and a prepared target JSON, then emits a stable
metrics receipt.  The caller is responsible for running it in a pinned image
and enforcing the task's data/network ACL.
"""

from __future__ import annotations

import json
import inspect
import os
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping, Sequence

from rsiplat.adapters import EvaluationReceipt
from rsiplat.adapters import AdapterRegistry
from rsiplat.adapters import ArtifactAdapter, ComputeAdapter, EnvironmentAdapter
from rsiplat.config_snapshot import freeze_json, thaw_json


class EvaluationRuntimeError(RuntimeError):
    pass


@dataclass(frozen=True)
class EvaluationRuntimeContext:
    """Host-only dependencies for trusted evaluation plugins, never target JSON.

    Evaluation implementations use the same policy-gated compute and artifact
    interfaces as other platform operations. No scheduler connection or driver
    credentials are included in this context.
    """
    compute: ComputeAdapter
    artifacts: ArtifactAdapter
    journal: object
    run_dir: Path
    environment: EnvironmentAdapter | None = None


def _create_evaluation(registry, kind, name, target, runtime_context):
    registration = registry.describe(kind, name)
    parameters = inspect.signature(registration.factory).parameters
    kwargs = {"target":thaw_json(freeze_json(target))}
    # Opt-in by a declared keyword, not by **kwargs: existing factories keep
    # their contract and cannot accidentally forward a Host object to a library.
    if "runtime_context" in parameters:
        if runtime_context is None and parameters['runtime_context'].default is inspect.Parameter.empty:
            raise EvaluationRuntimeError("evaluation factory requires a Host runtime_context")
        kwargs["runtime_context"] = runtime_context
    return registry.create(kind,name,**kwargs)


def default_evaluation_registry() -> AdapterRegistry:
    """The framework adapters this distribution ships and user plugins share one factory contract.

    None of them is part of the platform: each adapts one external evaluation
    framework, and an evaluation plugin group (``task_evaluations.framework_group``)
    selects any task that framework knows through it.
    """
    from rsiplat.evaluators.lm_eval_harness import LmEvalHarnessAdapter
    from rsiplat.evaluators.inspect_ai import InspectAiAdapter
    from rsiplat.evaluators.deepeval import DeepEvalAdapter
    from rsiplat.evaluators.lmms_eval import LmmsEvalAdapter
    from rsiplat.evaluators.ragas import RagasAdapter
    from rsiplat.evaluators.lighteval import LightevalAdapter
    from rsiplat.evaluators.evalscope import EvalscopeAdapter
    from rsiplat.evaluators.vlmevalkit import VlmevalkitAdapter
    from rsiplat.evaluators.opencompass import OpencompassAdapter
    from rsiplat.evaluators.swebench import SwebenchAdapter
    from rsiplat.evaluators.promptfoo import PromptfooAdapter
    from rsiplat.evaluators.tau_bench import TauBenchAdapter
    from rsiplat.evaluators.guidellm import GuidellmPerfAdapter
    from rsiplat.evaluators.genai_perf import GenaiPerfProfileAdapter
    from rsiplat.evaluation_execution import configured_scoring_adapter

    registry = AdapterRegistry()
    def command_adapter(target,runtime_context=None):
        return configured_scoring_adapter(CommandEvaluationAdapter.from_target,target,runtime_context)
    def lm_eval_adapter(target,runtime_context=None):
        return configured_scoring_adapter(LmEvalHarnessAdapter.from_target,target,runtime_context)
    def inspect_adapter(target,runtime_context=None):
        return configured_scoring_adapter(InspectAiAdapter.from_target,target,runtime_context)
    registry.register("evaluation", "command", command_adapter)
    registry.register("evaluation", "lm_eval_harness", lm_eval_adapter)
    registry.register("evaluation", "inspect_ai", inspect_adapter)
    def deepeval_adapter(target,runtime_context=None):
        return configured_scoring_adapter(DeepEvalAdapter.from_target,target,runtime_context)
    registry.register("evaluation", "deepeval", deepeval_adapter)
    def lmms_eval_adapter(target,runtime_context=None):
        return configured_scoring_adapter(LmmsEvalAdapter.from_target,target,runtime_context)
    registry.register("evaluation", "lmms_eval", lmms_eval_adapter)
    def ragas_adapter(target,runtime_context=None):
        return configured_scoring_adapter(RagasAdapter.from_target,target,runtime_context)
    registry.register("evaluation", "ragas", ragas_adapter)
    def lighteval_adapter(target,runtime_context=None):
        return configured_scoring_adapter(LightevalAdapter.from_target,target,runtime_context)
    registry.register("evaluation", "lighteval", lighteval_adapter)
    def evalscope_adapter(target,runtime_context=None):
        return configured_scoring_adapter(EvalscopeAdapter.from_target,target,runtime_context)
    registry.register("evaluation", "evalscope", evalscope_adapter)
    def swebench_adapter(target,runtime_context=None):
        return configured_scoring_adapter(SwebenchAdapter.from_target,target,runtime_context)
    registry.register("evaluation", "swebench", swebench_adapter)
    def promptfoo_adapter(target,runtime_context=None):
        return configured_scoring_adapter(PromptfooAdapter.from_target,target,runtime_context)
    registry.register("evaluation", "promptfoo", promptfoo_adapter)
    def vlmevalkit_adapter(target,runtime_context=None):
        return configured_scoring_adapter(VlmevalkitAdapter.from_target,target,runtime_context)
    registry.register("evaluation", "vlmevalkit", vlmevalkit_adapter)
    def opencompass_adapter(target,runtime_context=None):
        return configured_scoring_adapter(OpencompassAdapter.from_target,target,runtime_context)
    registry.register("evaluation", "opencompass", opencompass_adapter)
    def tau_bench_adapter(target,runtime_context=None):
        return configured_scoring_adapter(TauBenchAdapter.from_target,target,runtime_context)
    registry.register("evaluation", "tau_bench", tau_bench_adapter)
    def guidellm_adapter(target,runtime_context=None):
        return configured_scoring_adapter(GuidellmPerfAdapter.from_target,target,runtime_context)
    registry.register("evaluation", "guidellm", guidellm_adapter)
    def genai_perf_adapter(target,runtime_context=None):
        return configured_scoring_adapter(GenaiPerfProfileAdapter.from_target,target,runtime_context)
    registry.register("evaluation", "genai_perf", genai_perf_adapter)
    from rsiplat.evaluation_backend import EvaluationCapabilities, ThreadedEvaluationBackend
    def command_backend(target,runtime_context=None):
        command_adapter(target,runtime_context)
        return ThreadedEvaluationBackend(lambda configured:command_adapter(configured,runtime_context),
            EvaluationCapabilities(name="command",modalities=frozenset({"*"}),candidate_kinds=frozenset({"*"})))
    registry.register("evaluation_backend", "command", command_backend)
    def lm_eval_backend(target,runtime_context=None):
        lm_eval_adapter(target,runtime_context)
        from rsiplat.evaluators.lm_eval_harness import capabilities as lm_eval_capabilities
        return ThreadedEvaluationBackend(lambda configured:lm_eval_adapter(configured,runtime_context),
            lm_eval_capabilities())
    registry.register("evaluation_backend", "lm_eval_harness", lm_eval_backend)
    def inspect_backend(target,runtime_context=None):
        # Validate trusted task/protocol configuration before creating an
        # executor or accepting an asynchronous evaluation handle.
        inspect_adapter(target,runtime_context)
        return ThreadedEvaluationBackend(lambda configured:inspect_adapter(configured,runtime_context),
            EvaluationCapabilities(name="inspect_ai", modalities=frozenset({"llm", "vlm", "agent"}),
                candidate_kinds=frozenset({"code"})))
    registry.register("evaluation_backend", "inspect_ai", inspect_backend)
    def deepeval_backend(target,runtime_context=None):
        deepeval_adapter(target,runtime_context)
        return ThreadedEvaluationBackend(lambda configured:deepeval_adapter(configured,runtime_context),
            EvaluationCapabilities(name="deepeval", modalities=frozenset({"llm", "agent"}),
                candidate_kinds=frozenset({"code"})))
    registry.register("evaluation_backend", "deepeval", deepeval_backend)
    def lmms_eval_backend(target,runtime_context=None):
        # Validate the configuration before an executor exists, the way the
        # other three do: a refusal has to arrive before a lease is taken.
        lmms_eval_adapter(target,runtime_context)
        return ThreadedEvaluationBackend(lambda configured:lmms_eval_adapter(configured,runtime_context),
            EvaluationCapabilities(name="lmms_eval", modalities=frozenset({"vlm", "llm"}),
                candidate_kinds=frozenset({"weights", "final_model"})))
    registry.register("evaluation_backend", "lmms_eval", lmms_eval_backend)
    def ragas_backend(target,runtime_context=None):
        ragas_adapter(target,runtime_context)
        return ThreadedEvaluationBackend(lambda configured:ragas_adapter(configured,runtime_context),
            EvaluationCapabilities(name="ragas", modalities=frozenset({"llm", "agent"}),
                candidate_kinds=frozenset({"code"})))
    registry.register("evaluation_backend", "ragas", ragas_backend)
    def lighteval_backend(target,runtime_context=None):
        lighteval_adapter(target,runtime_context)
        return ThreadedEvaluationBackend(lambda configured:lighteval_adapter(configured,runtime_context),
            EvaluationCapabilities(name="lighteval", modalities=frozenset({"llm"}),
                candidate_kinds=frozenset({"*"})))
    registry.register("evaluation_backend", "lighteval", lighteval_backend)
    def evalscope_backend(target,runtime_context=None):
        evalscope_adapter(target,runtime_context)
        return ThreadedEvaluationBackend(lambda configured:evalscope_adapter(configured,runtime_context),
            EvaluationCapabilities(name="evalscope", modalities=frozenset({"llm", "vlm"}),
                candidate_kinds=frozenset({"*"})))
    registry.register("evaluation_backend", "evalscope", evalscope_backend)
    def swebench_backend(target,runtime_context=None):
        swebench_adapter(target,runtime_context)
        # The candidate is a patch set rather than a model on disk, so the
        # candidate kind is code the way the Inspect bridge's is.
        return ThreadedEvaluationBackend(lambda configured:swebench_adapter(configured,runtime_context),
            EvaluationCapabilities(name="swebench", modalities=frozenset({"agent"}),
                candidate_kinds=frozenset({"code"})))
    registry.register("evaluation_backend", "swebench", swebench_backend)
    def promptfoo_backend(target,runtime_context=None):
        promptfoo_adapter(target,runtime_context)
        # The candidate is the prompts, which is code the way the Inspect
        # bridge's candidate is; the model is the task's provider.
        return ThreadedEvaluationBackend(lambda configured:promptfoo_adapter(configured,runtime_context),
            EvaluationCapabilities(name="promptfoo", modalities=frozenset({"llm", "agent"}),
                candidate_kinds=frozenset({"code"})))
    registry.register("evaluation_backend", "promptfoo", promptfoo_backend)
    def vlmevalkit_backend(target,runtime_context=None):
        vlmevalkit_adapter(target,runtime_context)
        return ThreadedEvaluationBackend(lambda configured:vlmevalkit_adapter(configured,runtime_context),
            EvaluationCapabilities(name="vlmevalkit", modalities=frozenset({"vlm"}),
                candidate_kinds=frozenset({"*"})))
    registry.register("evaluation_backend", "vlmevalkit", vlmevalkit_backend)
    def opencompass_backend(target,runtime_context=None):
        opencompass_adapter(target,runtime_context)
        return ThreadedEvaluationBackend(lambda configured:opencompass_adapter(configured,runtime_context),
            EvaluationCapabilities(name="opencompass", modalities=frozenset({"llm"}),
                candidate_kinds=frozenset({"*"})))
    registry.register("evaluation_backend", "opencompass", opencompass_backend)
    def tau_bench_backend(target,runtime_context=None):
        tau_bench_adapter(target,runtime_context)
        return ThreadedEvaluationBackend(lambda configured:tau_bench_adapter(configured,runtime_context),
            EvaluationCapabilities(name="tau_bench", modalities=frozenset({"agent"}),
                candidate_kinds=frozenset({"*"})))
    registry.register("evaluation_backend", "tau_bench", tau_bench_backend)
    def guidellm_backend(target,runtime_context=None):
        guidellm_adapter(target,runtime_context)
        # The candidate is the deployment under test, not a model on disk, so
        # the candidate kind is code the same way the Inspect bridge's is.
        return ThreadedEvaluationBackend(lambda configured:guidellm_adapter(configured,runtime_context),
            EvaluationCapabilities(name="guidellm", modalities=frozenset({"llm"}),
                candidate_kinds=frozenset({"code"})))
    registry.register("evaluation_backend", "guidellm", guidellm_backend)
    def genai_perf_backend(target,runtime_context=None):
        genai_perf_adapter(target,runtime_context)
        # The candidate is the deployment under test, not a model on disk, so
        # the candidate kind is code, the same way guidellm's is.
        return ThreadedEvaluationBackend(lambda configured:genai_perf_adapter(configured,runtime_context),
            EvaluationCapabilities(name="genai_perf", modalities=frozenset({"llm"}),
                candidate_kinds=frozenset({"code"})))
    registry.register("evaluation_backend", "genai_perf", genai_perf_backend)
    from rsiplat.evaluators.group import GroupEvaluationAdapter
    def group_adapter(target,runtime_context=None):
        return GroupEvaluationAdapter(target,registry,runtime_context)
    def group_backend(target,runtime_context=None):
        # Negotiate every component before returning an executor or handle.
        group_adapter(target,runtime_context)
        return ThreadedEvaluationBackend(lambda configured:group_adapter(configured,runtime_context),
            EvaluationCapabilities(name='evaluation_group',modalities=frozenset({'*'}),
                                   candidate_kinds=frozenset({'*'})))
    registry.register('evaluation','evaluation_group',group_adapter)
    registry.register('evaluation_backend','evaluation_group',group_backend)
    return registry


def evaluation_adapter_from_config(target: Mapping[str, object], *, registry: AdapterRegistry | None = None,
                                   runtime_context: EvaluationRuntimeContext | None = None) -> object:
    """Host-only assembly; configuration cannot import arbitrary Python code."""
    registry = registry if registry is not None else default_evaluation_registry()
    name = str(target.get("adapter") or "").strip()
    adapter = _create_evaluation(registry,"evaluation",name,target,runtime_context)
    return registry.validate("evaluation", adapter)


def evaluator_for_target(target: Mapping[str, object], *, registry: AdapterRegistry | None = None,
                         runtime_context=None) -> tuple[object | None, object | None]:
    """``(adapter, backend)`` for one evaluation target: exactly one is set.

    The choice was written out at the single site that opened a session from a
    package. A second session on a second set has to make the identical
    choice, and a target scored through a backend in one session and an
    adapter in the other is two different measurements of the same set, so
    the decision lives here rather than in each caller.
    """
    registry = registry if registry is not None else default_evaluation_registry()
    lifecycle = bool(target.get("backend_api_version")
                     or target.get("execution_mode") == "async"
                     or target.get("required_capabilities"))
    if not lifecycle and target.get("adapter") in registry.names("evaluation"):
        return (evaluation_adapter_from_config(target, registry=registry,
                                               runtime_context=runtime_context), None)
    return (None, evaluation_backend_from_config(target, registry=registry,
                                                 runtime_context=runtime_context))


def evaluation_backend_from_config(target: Mapping[str, object], *, registry: AdapterRegistry | None = None,
                                   runtime_context: EvaluationRuntimeContext | None = None) -> object:
    from rsiplat.evaluation_backend import evaluation_requirement_errors, negotiate_evaluation_backend, EvaluationCapabilityError

    registry = registry if registry is not None else default_evaluation_registry()
    reasons = evaluation_requirement_errors(target)
    if reasons:
        raise EvaluationCapabilityError("; ".join(reasons))
    backend = _create_evaluation(registry,"evaluation_backend",str(target.get("adapter") or ""),target,runtime_context)
    try:
        negotiate_evaluation_backend(backend, target)
        return backend
    except Exception:
        close = getattr(backend, "close", None)
        if callable(close):
            close()
        raise


@dataclass
class CommandEvaluationAdapter:
    name: str
    command: tuple[str, ...]
    evaluator_fingerprint: str
    timeout_s: int = 7200
    env: Mapping[str, str] = field(default_factory=dict)
    _last_receipt: EvaluationReceipt | None = field(default=None, init=False, repr=False)

    @classmethod
    def from_target(cls, target: Mapping[str, object]) -> "CommandEvaluationAdapter":
        runtime = target.get("evaluator_runtime")
        if not isinstance(runtime, Mapping):
            raise EvaluationRuntimeError("target.evaluator_runtime is required")
        command = runtime.get("command")
        if not isinstance(command, (list, tuple)) or not command:
            raise EvaluationRuntimeError("evaluator_runtime.command must be a non-empty list")
        fingerprint = str(runtime.get("fingerprint") or runtime.get("image") or "").strip()
        if not fingerprint:
            raise EvaluationRuntimeError("evaluator_runtime fingerprint or image is required")
        raw_env = runtime.get("env")
        return cls(
            name=str(target.get("adapter") or "command").strip(),
            command=tuple(str(x) for x in command),
            evaluator_fingerprint=fingerprint,
            timeout_s=int(runtime.get("timeout_s") or 7200),
            env={str(k): str(v) for k, v in raw_env.items()} if isinstance(raw_env, Mapping) else {},
        )

    def prepare(self, target: Mapping[str, object], *, run_dir: Path) -> Path:
        run = Path(run_dir)
        run.mkdir(parents=True, exist_ok=True)
        path = run / "evaluation_target.json"
        path.write_text(json.dumps(thaw_json(target), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return path

    def _argv(self, *, candidate: object, target_path: Path, receipt_path: Path,
              run_dir: Path) -> list[str]:
        replacements = {
            "{candidate}": str(candidate),
            # The directory holding the candidate, which is not always inside
            # the run directory: an evaluator reached through a container needs
            # to mount both, and a path it cannot see is a failure inside
            # someone else's tool rather than a message about the candidate.
            "{candidate_dir}": str(Path(str(candidate)).parent),
            "{target}": str(target_path),
            "{receipt}": str(receipt_path),
            "{run_dir}": str(run_dir),
        }
        argv: list[str] = []
        for token in self.command:
            value = token
            for marker, replacement in replacements.items():
                value = value.replace(marker, replacement)
            argv.append(value)
        if not any("{receipt}" in token for token in self.command):
            raise EvaluationRuntimeError("evaluator command must contain {receipt}")
        return argv

    def score(self, candidate: object, target: Mapping[str, object], *, run_dir: Path) -> EvaluationReceipt:
        self._last_receipt = None
        run = Path(run_dir)
        target_path = self.prepare(target, run_dir=run)
        receipt_path = run / "receipt.json"
        env = os.environ.copy()
        env.update(self.env)
        try:
            proc = subprocess.run(
                self._argv(candidate=candidate, target_path=target_path,
                           receipt_path=receipt_path, run_dir=run),
                cwd=str(run), env=env, capture_output=True, text=True,
                timeout=self.timeout_s, check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise EvaluationRuntimeError(f"evaluator timed out after {self.timeout_s}s") from exc
        if proc.returncode != 0:
            raise EvaluationRuntimeError(
                f"evaluator exited {proc.returncode}: {(proc.stderr or proc.stdout)[-1000:]}"
            )
        if not receipt_path.is_file():
            raise EvaluationRuntimeError("evaluator did not write receipt.json")
        try:
            raw = json.loads(receipt_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise EvaluationRuntimeError("invalid evaluator receipt") from exc
        metrics = raw.get("metrics") if isinstance(raw, Mapping) else None
        if not isinstance(metrics, Mapping) or not metrics:
            raise EvaluationRuntimeError("receipt.metrics must be a non-empty object")
        receipt = EvaluationReceipt(
            adapter=self.name,
            evaluator_fingerprint=raw.get("evaluator_fingerprint", self.evaluator_fingerprint),
            model_fingerprint=raw.get("model_fingerprint", target.get("execution_context", {}).get("candidate_sha256")),
            metrics={str(k): float(v) for k, v in metrics.items()},
            artifact=str(receipt_path),
            metadata={"returncode": proc.returncode},
        )
        from rsiplat.evaluation_backend import validate_evaluation_receipt
        receipt = validate_evaluation_receipt(receipt, target)
        self._last_receipt = receipt
        return receipt

    def receipt(self) -> EvaluationReceipt | None:
        return self._last_receipt

    def project_feedback(self, receipt: EvaluationReceipt, *, policy: Mapping[str, object]) -> Mapping[str, object]:
        allowed = policy.get("metrics")
        if isinstance(allowed, (list, tuple, set)):
            selected = {str(k): v for k, v in receipt.metrics.items() if k in {str(x) for x in allowed}}
        else:
            selected = dict(receipt.metrics)
        return {"adapter": receipt.adapter, "metrics": selected}


__all__ = ["CommandEvaluationAdapter", "EvaluationRuntimeError", "default_evaluation_registry", "evaluation_adapter_from_config"]
