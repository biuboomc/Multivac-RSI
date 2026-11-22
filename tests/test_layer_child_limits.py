"""A config change that no launch exercises must not be able to land.

ca1b9a3e put finalize_grace_s into two shipped run configs' layer limits and
touched no source. ChildLimits had the field already and the evaluation splats
limits straight into it, so the value would have worked -- but this
evaluation's own check listed {"timeout_s", "stop_grace_s"} and refused it at
launch. --check-only passed the config, so the first thing that noticed was
ac001-val-ai4ai-double-20261107b dying at startup with a ValueError whose
message the run deliberately does not keep. The scan below is what makes that
impossible to repeat: it reads the shipped configs rather than a copy of their
values.
"""
import json
from pathlib import Path

import pytest

from multivac_rsi.child_runs import ChildLimits
from multivac_rsi.task_evaluations.layer import CONFIGURED_CHILD_LIMITS, LayerEvaluation

ROOT = Path(__file__).parents[1]
CONFIGS = ROOT / "examples/run_configs"


def layer_limits(config: dict):
    """The layer evaluation's declared child limits, or None for other tasks."""
    evaluation = (config.get("task_setup") or {}).get("options", {}).get("evaluation") or {}
    if evaluation.get("plugin") != "layer":
        return None
    return (evaluation.get("options") or {}).get("limits")


def test_every_shipped_layer_config_declares_limits_this_evaluation_accepts():
    offenders = {}
    for path in sorted(CONFIGS.glob("*.json")):
        limits = layer_limits(json.loads(path.read_text(encoding="utf-8")))
        if not limits:
            continue
        unknown = set(limits) - CONFIGURED_CHILD_LIMITS
        if unknown:
            offenders[path.name] = sorted(unknown)
    assert not offenders, offenders


def test_every_shipped_layer_config_builds_the_child_limits_it_declares():
    """Accepted by name is not enough -- ChildLimits has to take the values."""
    seen = 0
    for path in sorted(CONFIGS.glob("*.json")):
        limits = layer_limits(json.loads(path.read_text(encoding="utf-8")))
        if not limits:
            continue
        seen += 1
        ChildLimits(ssh=True, **limits)
    assert seen >= 2, "the layered configs this guards should still be here"


def test_the_configurable_set_is_derived_from_child_limits():
    """So a new ChildLimits field is configurable without touching a list."""
    assert CONFIGURED_CHILD_LIMITS <= set(ChildLimits.__dataclass_fields__)
    assert CONFIGURED_CHILD_LIMITS == {"timeout_s", "stop_grace_s", "finalize_grace_s", "deadline_reserve_s"}
    # What the evaluation decides itself stays out of a configuration's reach.
    assert not CONFIGURED_CHILD_LIMITS & {"ssh", "max_children", "max_concurrent"}


def evaluation(**limits):
    """The evaluation with nothing configured but the limits under test."""
    return LayerEvaluation(base_config={"schema_version": "multivac_rsi.run_config.v1"},
                           layers=[{"activation": {"plugin": "schedule"}}],
                           limits=limits or None)


@pytest.mark.parametrize("field", ["timeout_s", "stop_grace_s", "finalize_grace_s"])
def test_a_configuration_may_set_each_child_time_limit(field):
    assert evaluation(**{field: 123}).limits == {field: 123}


@pytest.mark.parametrize("field", ["ssh", "max_children", "max_concurrent"])
def test_a_configuration_may_not_set_what_the_layer_decides(field):
    with pytest.raises(ValueError) as refused:
        evaluation(**{field: 1})
    assert field in str(refused.value)


def test_an_unknown_limit_is_still_refused_and_named():
    with pytest.raises(ValueError) as refused:
        evaluation(finalize_grace_s=10, wall_clock_s=10)
    message = str(refused.value)
    assert "wall_clock_s" in message and "finalize_grace_s" in message
