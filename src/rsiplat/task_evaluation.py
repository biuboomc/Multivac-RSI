"""Registered task evaluation plugins for the configured task lifecycle.

A plugin owns one benchmark's fixed scientific protocol: pinned evaluator
inputs, its fingerprint and the adapters it registers. The configured task
setup owns everything else (staging, workspace seeds, broker, references and
the final protocol), so tasks differ by plugin name and configuration only.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Protocol

ENTRY_POINT_GROUP = "rsiplat.task_evaluations"


@dataclass
class TaskContext:
    """Host-side facts a plugin may read; never exposed to the Agent."""
    package: Any
    sources: Mapping[str, Path] = field(default_factory=dict)
    source_pins: Mapping[str, Mapping[str, object]] = field(default_factory=dict)
    compute_resolver: Any = None
    training: Mapping[str, object] | None = None
    host: Any = None
    private_dir: Path | None = None
    resume: bool = False


class TaskEvaluation(Protocol):
    def prepare(self, context: TaskContext) -> Mapping[str, object]:
        """Validate pinned inputs and return run-intent evaluation fields."""

    def bind(self, context: TaskContext, registry: Any, workspace: Path) -> None:
        """Register this benchmark's adapters after the worker workspace exists."""

    # Optional hooks: configure_compute(resolver), validate_backend(backend),
    # adapt_package(context, package) -> package, freeze(context) -> inventory
    # facts, stage(context, stage_dir), restore(context) for a resumed run,
    # reference_bound(reference_id, path), candidate_digest(path),
    # final(context, broker) -> report, close(context). bind() reads
    # context.resume to reattach instead of creating new private state; only
    # plugins that set supports_resume = True are restored.


def load_task_evaluation(name: str, options: Mapping[str, object], *, package_root=None):
    """``name`` is an installed plugin, or where its code is -- see
    :mod:`rsiplat.plugin_reference`. A benchmark's protocol belongs with its
    task package at least as much as it belongs in this distribution."""
    from rsiplat.plugin_reference import resolve
    entry, = resolve(ENTRY_POINT_GROUP, (name,), package_root=package_root,
                     missing="task evaluation plugin is not registered")
    factory = entry.load()
    if not callable(factory):
        raise TypeError("task evaluation plugin must be a factory")
    return validate_task_evaluation(factory(**dict(options)))


def validate_task_evaluation(plugin):
    for method in ("prepare", "bind"):
        if not callable(getattr(plugin, method, None)):
            raise TypeError("task evaluation plugin is missing " + method)
    for method in ("configure_compute", "validate_backend", "adapt_package", "freeze", "stage", "restore",
                   "reference_bound", "candidate_digest", "final", "close"):
        if hasattr(plugin, method) and not callable(getattr(plugin, method)):
            raise TypeError("task evaluation plugin " + method + " must be callable")
    return plugin
