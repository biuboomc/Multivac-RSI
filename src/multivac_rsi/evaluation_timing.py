"""Timing allowances around an evaluation that used to be constants calibrated on one task.

Two numbers sized one task's evaluations and then applied to every task:

``script_evaluation_allowance_s`` (default :data:`SCRIPT_EVALUATION_ALLOWANCE_S`)
    How long a ``script`` operation's ``env`` lease is held for each
    evaluation the script may ask for (``multivac_rsi.script_lease``). The lease is
    held while the run measures them between the script's two phases; a single
    probe evaluation of one solver candidate has been observed to take ~22 min.

``evaluation_overhead_s`` (default :data:`EVALUATION_OVERHEAD_S`)
    Wall per evaluation for its leases to be provisioned and its checker to
    run, beside the solver time, in the estimate of what a run's final
    evaluation needs (``multivac_rsi.inbound.final_evaluation_need_s``); the task it
    was sized on took about 35 s per lease, two leases per shard, and a checker
    under a minute.

Each is read, in order, from the run configuration
(``task_setup.options.overrides.<name>``, which the configured task setup
puts in ``TaskSpec.extra``), from the task package's own task spec
(``extra.<name>``), and otherwise the default. Both are positive numbers of
seconds; anything else is refused when the run configuration is checked.
"""
from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path

#: Per evaluation a script may request (``max_evaluations``), in seconds.
SCRIPT_EVALUATION_ALLOWANCE_S = 3600
#: Per evaluation, beside its solver time, in seconds.
EVALUATION_OVERHEAD_S = 120.0

SCRIPT_ALLOWANCE = "script_evaluation_allowance_s"
OVERHEAD = "evaluation_overhead_s"
TIMING_ALLOWANCES = (SCRIPT_ALLOWANCE, OVERHEAD)


def _positive(value) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float)) and value > 0


def check_allowances(section: Mapping, label: str) -> None:
    """Refuse an allowance that is not a positive number of seconds."""
    for name in TIMING_ALLOWANCES:
        if name in section and not _positive(section[name]):
            raise ValueError(f"{label}.{name} must be a positive number of seconds")


def _first(name: str, *sections, default):
    for section in sections:
        if isinstance(section, Mapping) and _positive(section.get(name)):
            return section[name]
    return default


def script_evaluation_allowance_s(*sections: Mapping) -> int:
    """The allowance from the first section that sets it (a run's ``TaskSpec.extra`` first)."""
    return int(_first(SCRIPT_ALLOWANCE, *sections, default=SCRIPT_EVALUATION_ALLOWANCE_S))


def evaluation_overhead_s(*sections: Mapping) -> float:
    """The overhead from the first section that sets it (run overrides, then package extra)."""
    return float(_first(OVERHEAD, *sections, default=EVALUATION_OVERHEAD_S))


def package_extra(package) -> dict:
    """A task package's task-spec ``extra``, or {} where it cannot be read.

    For estimates made from a configuration before any run exists; the run
    itself reads the same values from its loaded ``TaskSpec``.
    """
    if not isinstance(package, (str, Path)) or not str(package):
        return {}
    try:
        root = Path(package)
        manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
        spec = json.loads((root / str(manifest.get("task_spec") or "task_spec.json")).read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError, AttributeError):
        return {}
    extra = spec.get("extra") if isinstance(spec, dict) else None
    return dict(extra) if isinstance(extra, dict) else {}
