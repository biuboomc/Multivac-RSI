"""Named dataset_scorer backends. Host.bind_eval_session registers from profile.score_backend.

EvalBroker stays backend-agnostic. Register names here; task-specific scorers
(e.g. optional plugins) must not be wired as platform defaults.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from rsiplat.eval_contract import EvalProfile

DatasetScorer = Callable[[Path, EvalProfile], dict[str, dict[str, float]]]

# Optional plugin hooks may be registered at runtime by Host/task code.
_PLUGIN_SCORERS: dict[str, Callable[..., DatasetScorer]] = {}


def register_score_backend(name: str, factory: Callable[..., DatasetScorer]) -> None:
    """Host/task plugin registration. Not used for sealed HEVAL gold access."""
    key = str(name).strip()
    if not key:
        raise ValueError("score_backend name required")
    _PLUGIN_SCORERS[key] = factory


def resolve_dataset_scorer(
    profile: EvalProfile,
    *,
    run_dir: Path | None = None,
    gate: Any = None,
    gate_getter: Any = None,
) -> DatasetScorer | None:
    raw = dict(profile.raw or {})
    name = str(raw.get("score_backend") or "").strip()
    if not name:
        return None
    if name == "workroot_stub":
        return _workroot_stub_scorer
    factory = _PLUGIN_SCORERS.get(name)
    if factory is not None:
        return factory(profile, run_dir=run_dir, gate=gate, gate_getter=gate_getter)
    raise ValueError(
        f"unknown score_backend {name!r}; register via register_score_backend "
        "or use a built-in name from registry_names()"
    )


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
        # legacy flat items
        out["hillclimb"] = {
            it.id: score_exact(answers.get(it.id, ""), it.answer) for it in profile.items
        }
        return out
    for ds in datasets:
        out[ds.id] = {
            it.id: score_exact(answers.get(it.id, ""), it.answer) for it in ds.items
        }
    return out


def registry_names() -> tuple[str, ...]:
    return ("workroot_stub",) + tuple(sorted(_PLUGIN_SCORERS))


__all__ = [
    "DatasetScorer",
    "register_score_backend",
    "resolve_dataset_scorer",
    "registry_names",
]
