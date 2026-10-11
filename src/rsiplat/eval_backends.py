"""ScoreBackend thin protocol + named dataset_scorer registry.

EvalBroker only orchestrates / isolates / projects. Scoring is an external
plugin resolved by **name** from the EvalProfile / task package
(``score_backend``). Built-ins stay deliberately thin; Harbor / lm_eval /
OpenCompass / AI4AI Formal are plugin slots — not Host production defaults.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from rsiplat.eval_contract import EvalProfile

DatasetScorer = Callable[[Path, EvalProfile], dict[str, dict[str, float]]]


@runtime_checkable
class ScoreBackend(Protocol):
    """Thin scoring plugin. Broker never embeds gold into agent trajectories."""

    name: str

    def score(self, workroot: Path, profile: EvalProfile) -> dict[str, dict[str, float]]:
        """Return ``{dataset_id: {item_id: float}}``. No agent-visible side effects."""
        ...


# Optional plugin hooks may be registered at runtime by Host/task code.
_PLUGIN_SCORERS: dict[str, Callable[..., DatasetScorer]] = {}
_PLUGIN_BACKENDS: dict[str, Callable[..., ScoreBackend]] = {}
_PLUGIN_POLICIES: dict[str, Callable[..., object]] = {}


def register_legacy_evaluation_policy(name: str, factory: Callable[..., object]) -> None:
    """Host plugin hook for older frozen profile/scorer integrations."""
    if not isinstance(name,str) or not name.strip() or not callable(factory):
        raise ValueError('legacy evaluation policy requires a name and factory')
    _PLUGIN_POLICIES[name.strip()]=factory


def resolve_legacy_evaluation_policy(profile):
    from rsiplat.legacy_eval_policy import LegacyEvaluationPolicy
    raw=getattr(profile,'raw',None) or {}
    explicit=raw.get('legacy_evaluation_policy')
    name=str(explicit or raw.get('score_backend') or getattr(profile,'score_backend','') or '').strip()
    factory=_PLUGIN_POLICIES.get(name)
    if factory is None:
        # Historical built-in profiles are registered by their adapter package.
        # The resolver does not select privacy or candidate rules by task name.
        from rsiplat.score_backends.legacy_policies import builtin_policy_factories
        factory = builtin_policy_factories().get(name)
    if factory is not None:
        policy=factory(profile=profile)
    elif explicit:
        raise ValueError('configured legacy evaluation policy is not registered')
    else:
        policy=LegacyEvaluationPolicy()
    for method in ('task_view','project_result'):
        if not callable(getattr(policy,method,None)):
            raise TypeError('legacy evaluation policy lacks '+method)
    for field in ('requires_weights_scorer','requires_source_scorer'):
        if type(getattr(policy,field,None)) is not bool:
            raise TypeError('legacy evaluation policy requires boolean '+field)
    if not isinstance(getattr(policy,'weights_scorer_error',None),str):
        raise TypeError('legacy evaluation policy requires a public weights error')
    return policy

# Reserved plugin slot names (register factories or use built-in stubs).
PLUGIN_SLOT_NAMES: tuple[str, ...] = (
    "harbor",
    "lm_eval",
    "opencompass",
    "ai4ai_formal",
    "fake",
    "workroot_stub",
    "rsibench_gpqa_heval",
    "posttrain_aime2025",
    "command",
)


def register_score_backend(name: str, factory: Callable[..., DatasetScorer]) -> None:
    """Host/task plugin registration. Not used for sealed HEVAL gold access."""
    key = str(name).strip()
    if not key:
        raise ValueError("score_backend name required")
    _PLUGIN_SCORERS[key] = factory


def register_score_backend_object(name: str, factory: Callable[..., ScoreBackend]) -> None:
    """Register a ScoreBackend object factory (preferred thin-protocol path)."""
    key = str(name).strip()
    if not key:
        raise ValueError("score_backend name required")
    _PLUGIN_BACKENDS[key] = factory


def _workroot_stub_scorer(workroot: Path, profile: EvalProfile) -> dict[str, dict[str, float]]:
    """GPU=0 control helper: score answers.json under workroot against profile items."""
    import json

    answers_path = Path(workroot) / "answers.json"
    if not answers_path.is_file():
        return {}
    raw = json.loads(answers_path.read_text(encoding="utf-8"))
    if isinstance(raw, dict) and isinstance(raw.get("answers"), dict):
        answers = {str(k): str(v) for k, v in raw["answers"].items()}
    elif isinstance(raw, dict):
        answers = {str(k): str(v) for k, v in raw.items()}
    else:
        return {}
    from rsiplat.eval_contract import score_exact

    out: dict[str, dict[str, float]] = {}
    datasets = list(profile.datasets or ())
    if not datasets and profile.items:
        out["hillclimb"] = {
            it.id: score_exact(answers.get(it.id, ""), it.answer) for it in profile.items
        }
        return out
    for ds in datasets:
        out[ds.id] = {
            it.id: score_exact(answers.get(it.id, ""), it.answer) for it in ds.items
        }
    return out


class _CallableBackend:
    """Adapt a DatasetScorer callable to the ScoreBackend protocol."""

    def __init__(self, name: str, scorer: DatasetScorer) -> None:
        self.name = name
        self._scorer = scorer

    def score(self, workroot: Path, profile: EvalProfile) -> dict[str, dict[str, float]]:
        return self._scorer(Path(workroot), profile)


def _ensure_builtin_plugins() -> None:
    """Lazy-register built-in and task adapter plugins."""
    if (
        "fake" in _PLUGIN_BACKENDS
        and "harbor" in _PLUGIN_BACKENDS
        and "rsibench_gpqa_heval" in _PLUGIN_BACKENDS
        and "command" in _PLUGIN_BACKENDS
    ):
        return
    from rsiplat.score_backends import (
        Ai4aiFormalBackend,
        Ai4aiDpoBackend,
        FakeScoreBackend,
        HarborFixtureBackend,
        LmEvalFixtureBackend,
        OpenCompassStubBackend,
        RsibenchGpqaHevalBackend,
        PostTrainAimeBackend,
        CommandScoreBackend,
        GodelSolverBackend,
    )

    register_score_backend_object("fake", lambda **_kw: FakeScoreBackend())
    register_score_backend_object(
        "harbor", lambda profile=None, **kw: HarborFixtureBackend(profile=profile, **kw)
    )
    register_score_backend_object(
        "lm_eval", lambda profile=None, **kw: LmEvalFixtureBackend(profile=profile, **kw)
    )
    register_score_backend_object(
        "opencompass", lambda **_kw: OpenCompassStubBackend()
    )
    register_score_backend_object(
        "ai4ai_formal",
        lambda profile=None, **kw: Ai4aiFormalBackend(profile=profile, **kw),
    )
    register_score_backend_object("ai4ai_dpo", lambda profile=None, **kw: Ai4aiDpoBackend(profile=profile, **kw))
    register_score_backend_object(
        "rsibench_gpqa_heval",
        lambda profile=None, run_dir=None, **kw: RsibenchGpqaHevalBackend(
            profile=profile, run_dir=run_dir, **kw
        ),
    )
    register_score_backend_object("posttrain_aime2025", lambda **kw: PostTrainAimeBackend(**kw))
    register_score_backend_object("command", lambda profile=None, **kw: CommandScoreBackend(profile=profile, **kw))
    register_score_backend_object("godel_solver", lambda profile=None, **kw: GodelSolverBackend(profile=profile, **kw))


def resolve_score_backend(
    profile: EvalProfile,
    *,
    run_dir: Path | None = None,
    gate: Any = None,
    gate_getter: Any = None,
    name: str | None = None,
    **factory_kwargs: Any,
) -> ScoreBackend | None:
    """Resolve a ScoreBackend by explicit name (profile.raw or argument)."""
    _ensure_builtin_plugins()
    raw = dict(profile.raw or {})
    key = str(name or raw.get("score_backend") or "").strip()
    if not key:
        return None
    if key == "workroot_stub":
        return _CallableBackend("workroot_stub", _workroot_stub_scorer)
    factory_obj = _PLUGIN_BACKENDS.get(key)
    if factory_obj is not None:
        return factory_obj(
            profile=profile,
            run_dir=run_dir,
            gate=gate,
            gate_getter=gate_getter,
            **factory_kwargs,
        )
    factory = _PLUGIN_SCORERS.get(key)
    if factory is not None:
        scorer = factory(profile, run_dir=run_dir, gate=gate, gate_getter=gate_getter, **factory_kwargs)
        return _CallableBackend(key, scorer)
    raise ValueError(
        f"unknown score_backend {key!r}; register via register_score_backend "
        "or use a built-in name from registry_names()"
    )


def resolve_dataset_scorer(
    profile: EvalProfile,
    *,
    run_dir: Path | None = None,
    gate: Any = None,
    gate_getter: Any = None,
) -> DatasetScorer | None:
    """Backward-compatible DatasetScorer adapter over ``resolve_score_backend``."""
    backend = resolve_score_backend(
        profile, run_dir=run_dir, gate=gate, gate_getter=gate_getter
    )
    if backend is None:
        return None
    return backend.score


def registry_names() -> tuple[str, ...]:
    _ensure_builtin_plugins()
    names = set(PLUGIN_SLOT_NAMES) | set(_PLUGIN_SCORERS) | set(_PLUGIN_BACKENDS)
    return tuple(sorted(names))


__all__ = [
    "DatasetScorer",
    "PLUGIN_SLOT_NAMES",
    "ScoreBackend",
    "register_score_backend",
    "register_score_backend_object",
    "resolve_dataset_scorer",
    "resolve_score_backend",
    "registry_names",
]
