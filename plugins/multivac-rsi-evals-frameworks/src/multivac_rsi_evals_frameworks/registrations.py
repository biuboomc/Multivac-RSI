"""The evaluation adapters this distribution registers (``multivac_rsi.evaluation_adapters``).

Each name below is one entry point in this distribution's ``pyproject.toml``.
An entry loads a :class:`Registration`: the synchronous evaluation adapter and
the asynchronous evaluation backend for one framework, built from the
adapter's ``from_target`` and the capabilities it declares. The platform
imports a module here only when an evaluation target selects its name
(:func:`multivac_rsi.evaluation_runtime.default_evaluation_registry`).

These factories were written out inside the platform's default registry
before; the capabilities, the validate-before-executor order and the compute
transport (``configured_scoring_adapter``) are unchanged.
"""
from __future__ import annotations

import importlib
from dataclasses import dataclass
from typing import Callable

from multivac_rsi.evaluation_backend import EvaluationCapabilities, ThreadedEvaluationBackend
from multivac_rsi.evaluation_execution import configured_scoring_adapter


@dataclass(frozen=True)
class Registration:
    """One framework adapter: where its class is and what its backend can do."""

    module: str
    attribute: str
    #: ``() -> EvaluationCapabilities``, called when a backend is built.
    capabilities: Callable[[], EvaluationCapabilities]

    def _from_target(self):
        return getattr(importlib.import_module(__package__ + "." + self.module), self.attribute).from_target

    def adapter(self, target, runtime_context=None):
        return configured_scoring_adapter(self._from_target(), target, runtime_context)

    def backend(self, target, runtime_context=None):
        # Validate the trusted configuration before an executor exists: a
        # refusal has to arrive before a lease is taken.
        self.adapter(target, runtime_context)
        return ThreadedEvaluationBackend(lambda configured: self.adapter(configured, runtime_context),
                                         self.capabilities())


def _fixed(name, modalities, kinds):
    return lambda: EvaluationCapabilities(name=name, modalities=frozenset(modalities),
                                          candidate_kinds=frozenset(kinds))


def _lm_eval_capabilities():
    from multivac_rsi_evals_frameworks.lm_eval_harness import capabilities
    return capabilities()


lm_eval_harness = Registration("lm_eval_harness", "LmEvalHarnessAdapter", _lm_eval_capabilities)
inspect_ai = Registration("inspect_ai", "InspectAiAdapter", _fixed("inspect_ai", {"llm", "vlm", "agent"}, {"code"}))
deepeval = Registration("deepeval", "DeepEvalAdapter", _fixed("deepeval", {"llm", "agent"}, {"code"}))
lmms_eval = Registration("lmms_eval", "LmmsEvalAdapter",
                         _fixed("lmms_eval", {"vlm", "llm"}, {"weights", "final_model"}))
ragas = Registration("ragas", "RagasAdapter", _fixed("ragas", {"llm", "agent"}, {"code"}))
lighteval = Registration("lighteval", "LightevalAdapter", _fixed("lighteval", {"llm"}, {"*"}))
evalscope = Registration("evalscope", "EvalscopeAdapter", _fixed("evalscope", {"llm", "vlm"}, {"*"}))
# The candidate is a patch set rather than a model on disk, so the candidate
# kind is code the way the Inspect bridge's is.
swebench = Registration("swebench", "SwebenchAdapter", _fixed("swebench", {"agent"}, {"code"}))
# The candidate is the prompts, which is code the way the Inspect bridge's
# candidate is; the model is the task's provider.
promptfoo = Registration("promptfoo", "PromptfooAdapter", _fixed("promptfoo", {"llm", "agent"}, {"code"}))
vlmevalkit = Registration("vlmevalkit", "VlmevalkitAdapter", _fixed("vlmevalkit", {"vlm"}, {"*"}))
opencompass = Registration("opencompass", "OpencompassAdapter", _fixed("opencompass", {"llm"}, {"*"}))
tau_bench = Registration("tau_bench", "TauBenchAdapter", _fixed("tau_bench", {"agent"}, {"*"}))
# The candidate is the deployment under test, not a model on disk, so the
# candidate kind is code the same way the Inspect bridge's is.
guidellm = Registration("guidellm", "GuidellmPerfAdapter", _fixed("guidellm", {"llm"}, {"code"}))
genai_perf = Registration("genai_perf", "GenaiPerfProfileAdapter", _fixed("genai_perf", {"llm"}, {"code"}))
