"""Task-evaluation plugin groups for the remaining 13 external frameworks.

Together with :mod:`multivac_rsi_evals_frameworks.lm_eval_group`, this registers
all 14 adapted evaluation/profiling frameworks under ``multivac_rsi.task_evaluations``.
"""
from __future__ import annotations

from typing import Mapping

from multivac_rsi_evals_frameworks import (
    deepeval,
    genai_perf,
    guidellm,
    inspect_ai,
    promptfoo,
    ragas,
    swebench,
    vlmevalkit,
)
from multivac_rsi_evals_frameworks.framework_group import FrameworkGroupSpec, FrameworkTaskGroup

_COMPUTE_MANAGED = frozenset({"fingerprint", "image", "python", "timeout_s", "env", "command", "version"})
_FP_MANAGED = frozenset({"image", "python", "timeout_s", "env", "command", "version"})


class LmmsEvalTaskGroup(FrameworkTaskGroup):
    """LMMs-Eval task group (VLM & LLM weights/final_model in compute leases)."""

    spec = FrameworkGroupSpec(
        group="lmms-eval",
        adapter="lmms_eval",
        default_modality="vlm",
        allowed_modalities=frozenset({"vlm", "llm"}),
        default_candidate_kind="final_model",
        allowed_candidate_kinds=frozenset({"weights", "final_model"}),
        default_execution="compute",
        allow_local_execution=False,
        native_key="lmms_eval",
        single_member=False,
        member_binding="suite",
        group_managed_fields=_COMPUTE_MANAGED | {"tasks"},
        include_image=True,
        include_python=True,
    )


class EvalscopeTaskGroup(FrameworkTaskGroup):
    """EvalScope task group (host-side API/endpoint evaluation)."""

    spec = FrameworkGroupSpec(
        group="evalscope",
        adapter="evalscope",
        default_modality="llm",
        allowed_modalities=frozenset({"llm", "vlm"}),
        default_candidate_kind="endpoint",
        allowed_candidate_kinds=frozenset({"endpoint", "weights", "final_model", "code"}),
        default_execution="local",
        allow_local_execution=True,
        native_key="evalscope",
        single_member=False,
        member_binding="datasets",
        group_managed_fields=_COMPUTE_MANAGED | {"datasets"},
        include_image=True,
        include_python=True,
    )

    def _prepare_native(self, *, candidate_kind: str, execution: str, native: dict[str, object],
                        lease: dict[str, object]) -> None:
        if execution == "compute" and not native.get("api_key_env"):
            native.setdefault("allow_unauthenticated_endpoint", True)


class LightevalTaskGroup(FrameworkTaskGroup):
    """Lighteval task group (host-side API/endpoint evaluation)."""

    spec = FrameworkGroupSpec(
        group="lighteval",
        adapter="lighteval",
        default_modality="llm",
        allowed_modalities=frozenset({"llm"}),
        default_candidate_kind="endpoint",
        allowed_candidate_kinds=frozenset({"endpoint", "weights", "final_model", "code"}),
        default_execution="local",
        allow_local_execution=True,
        native_key="lighteval",
        single_member=False,
        member_pattern=r"[A-Za-z0-9][A-Za-z0-9_.\-/|]{0,199}",
        member_binding="tasks",
        group_managed_fields=_COMPUTE_MANAGED | {"tasks"},
        include_image=True,
        include_python=True,
    )


class OpencompassTaskGroup(FrameworkTaskGroup):
    """OpenCompass task group (host-side API/endpoint evaluation)."""

    spec = FrameworkGroupSpec(
        group="opencompass",
        adapter="opencompass",
        default_modality="llm",
        allowed_modalities=frozenset({"llm"}),
        default_candidate_kind="endpoint",
        allowed_candidate_kinds=frozenset({"endpoint", "weights", "final_model", "code"}),
        default_execution="local",
        allow_local_execution=True,
        native_key="opencompass",
        single_member=True,
        member_binding="dataset_abbr",
        group_managed_fields=_COMPUTE_MANAGED | {"dataset_abbr"},
        include_image=False,
        include_python=True,
    )

    def _prepare_native(self, *, candidate_kind: str, execution: str, native: dict[str, object],
                        lease: dict[str, object]) -> None:
        if execution == "compute" and not native.get("api_key_env"):
            native.setdefault("allow_unauthenticated_endpoint", True)


class InspectAiTaskGroup(FrameworkTaskGroup):
    """Inspect AI task group (isolated compute evaluation of candidate code)."""

    spec = FrameworkGroupSpec(
        group="inspect-ai",
        adapter="inspect_ai",
        default_modality="llm",
        allowed_modalities=frozenset({"llm", "vlm", "agent"}),
        default_candidate_kind="code",
        allowed_candidate_kinds=frozenset({"code"}),
        default_execution="compute",
        allow_local_execution=False,
        native_key="inspect_ai",
        single_member=False,
        member_binding="suite",
        fingerprint_fn=inspect_ai.protocol_fingerprint,
        group_managed_fields=_FP_MANAGED,
        include_image=False,
        include_python=True,
    )


class VlmevalkitTaskGroup(FrameworkTaskGroup):
    """VLMEvalKit task group (local allowed only for endpoint candidates)."""

    spec = FrameworkGroupSpec(
        group="vlmevalkit",
        adapter="vlmevalkit",
        default_modality="vlm",
        allowed_modalities=frozenset({"vlm"}),
        default_candidate_kind="endpoint",
        allowed_candidate_kinds=frozenset({"endpoint"}),
        default_execution="local",
        allow_local_execution=False,
        local_candidate_kinds=frozenset({"endpoint"}),
        native_key="vlmevalkit",
        single_member=False,
        member_binding="datasets",
        fingerprint_fn=vlmevalkit.protocol_fingerprint,
        group_managed_fields=_FP_MANAGED | {"datasets"},
        include_image=False,
        include_python=True,
    )

    def _prepare_native(self, *, candidate_kind: str, execution: str, native: dict[str, object],
                        lease: dict[str, object]) -> None:
        if execution == "compute" and not native.get("api_key_env"):
            native.setdefault("allow_unauthenticated_judge", True)


class SwebenchTaskGroup(FrameworkTaskGroup):
    """SWE-bench task group (isolated compute evaluation of patch candidates)."""

    spec = FrameworkGroupSpec(
        group="swebench",
        adapter="swebench",
        default_modality="agent",
        allowed_modalities=frozenset({"agent"}),
        default_candidate_kind="code",
        allowed_candidate_kinds=frozenset({"code"}),
        default_execution="compute",
        allow_local_execution=False,
        native_key="swebench",
        single_member=True,
        member_pattern=r"[A-Za-z0-9][A-Za-z0-9_.\-/]{0,199}",
        member_binding="dataset",
        fingerprint_fn=swebench.protocol_fingerprint,
        group_managed_fields=_FP_MANAGED | {"dataset"},
        include_image=False,
        include_python=True,
    )


class TauBenchTaskGroup(FrameworkTaskGroup):
    """tau-bench task group (host-side API/endpoint evaluation)."""

    spec = FrameworkGroupSpec(
        group="tau-bench",
        adapter="tau_bench",
        default_modality="agent",
        allowed_modalities=frozenset({"agent"}),
        default_candidate_kind="code",
        allowed_candidate_kinds=frozenset({"code", "final_model", "endpoint"}),
        default_execution="local",
        allow_local_execution=True,
        native_key="tau_bench",
        single_member=True,
        member_binding="environment",
        group_managed_fields=_COMPUTE_MANAGED | {"environment"},
        include_image=False,
        include_python=True,
    )


class RagasTaskGroup(FrameworkTaskGroup):
    """RAGAS task group (host-side API/judge evaluation)."""

    spec = FrameworkGroupSpec(
        group="ragas",
        adapter="ragas",
        default_modality="llm",
        allowed_modalities=frozenset({"llm", "agent"}),
        default_candidate_kind="code",
        allowed_candidate_kinds=frozenset({"code"}),
        default_execution="local",
        allow_local_execution=True,
        native_key="ragas",
        single_member=True,
        member_binding="metric",
        fingerprint_fn=ragas.protocol_fingerprint,
        group_managed_fields=_FP_MANAGED | {"metric"},
        include_image=False,
        include_python=True,
    )


class DeepevalTaskGroup(FrameworkTaskGroup):
    """DeepEval task group (host-side API/judge evaluation)."""

    spec = FrameworkGroupSpec(
        group="deepeval",
        adapter="deepeval",
        default_modality="llm",
        allowed_modalities=frozenset({"llm", "agent"}),
        default_candidate_kind="code",
        allowed_candidate_kinds=frozenset({"code"}),
        default_execution="local",
        allow_local_execution=True,
        native_key="deepeval",
        single_member=True,
        member_binding="metric",
        fingerprint_fn=deepeval.protocol_fingerprint,
        group_managed_fields=_FP_MANAGED | {"metric"},
        include_image=False,
        include_python=True,
    )


class PromptfooTaskGroup(FrameworkTaskGroup):
    """Promptfoo task group (isolated compute evaluation of prompt candidates)."""

    spec = FrameworkGroupSpec(
        group="promptfoo",
        adapter="promptfoo",
        default_modality="llm",
        allowed_modalities=frozenset({"llm", "agent"}),
        default_candidate_kind="code",
        allowed_candidate_kinds=frozenset({"code"}),
        default_execution="compute",
        allow_local_execution=False,
        native_key="promptfoo",
        single_member=False,
        member_binding="suite",
        fingerprint_fn=promptfoo.protocol_fingerprint,
        group_managed_fields=_FP_MANAGED,
        include_image=False,
        include_python=False,
    )


class GuidellmTaskGroup(FrameworkTaskGroup):
    """GuideLLM performance profiling task group (isolated compute)."""

    spec = FrameworkGroupSpec(
        group="guidellm",
        adapter="guidellm",
        default_modality="llm",
        allowed_modalities=frozenset({"llm"}),
        default_candidate_kind="code",
        allowed_candidate_kinds=frozenset({"code"}),
        default_execution="compute",
        allow_local_execution=False,
        native_key="guidellm",
        single_member=True,
        member_binding="profile.kind",
        fingerprint_fn=guidellm.protocol_fingerprint,
        group_managed_fields=_FP_MANAGED,
        include_image=False,
        include_python=True,
    )


class GenaiPerfTaskGroup(FrameworkTaskGroup):
    """GenAI-Perf profiling task group (isolated compute)."""

    spec = FrameworkGroupSpec(
        group="genai-perf",
        adapter="genai_perf",
        default_modality="llm",
        allowed_modalities=frozenset({"llm"}),
        default_candidate_kind="code",
        allowed_candidate_kinds=frozenset({"code"}),
        default_execution="compute",
        allow_local_execution=False,
        native_key="genai_perf",
        single_member=True,
        member_binding="endpoint_type",
        fingerprint_fn=genai_perf.protocol_fingerprint,
        group_managed_fields=_FP_MANAGED | {"endpoint_type"},
        include_image=False,
        include_python=True,
    )


__all__ = [
    "DeepevalTaskGroup",
    "EvalscopeTaskGroup",
    "GenaiPerfTaskGroup",
    "GuidellmTaskGroup",
    "InspectAiTaskGroup",
    "LightevalTaskGroup",
    "LmmsEvalTaskGroup",
    "OpencompassTaskGroup",
    "PromptfooTaskGroup",
    "RagasTaskGroup",
    "SwebenchTaskGroup",
    "TauBenchTaskGroup",
    "VlmevalkitTaskGroup",
]
