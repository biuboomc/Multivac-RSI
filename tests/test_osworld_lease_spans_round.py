"""A lease outlives the longest round its own configuration allows.

A round holds one serving lease and its container units from the first task to
the last. A lease that ends in the middle does not cost a task, it costs the
round: the cards go, the arm dies, and with two final arms under one budget
both die together.

The length of the longest round is not the split's own size. A final or repeat
arm is always paired (``OsWorldWeightsAdapter._pairing``: ``split !=
gate_split`` returns True), so it runs the held-out tasks and then the same
tasks again against the base card inside the same ``served_target``. Sixty
tasks, not thirty. That doubling is what the first version of these numbers
missed: 43200 s was computed for thirty tasks and the configuration permits
sixty.

So the bound is recomputed here from the very fields it is derived from, rather
than written down twice.
"""
import json
import math
from pathlib import Path

import pytest

CONFIGS = ("self_osworld_weights_27b.json", "self_osworld_harness_27b.json")
#: ``RunnerSettings`` defaults, for a configuration that does not say otherwise.
DEFAULT_VM_READY_S = 600


def options(name):
    path = Path(__file__).resolve().parents[1] / "examples/run_configs" / name
    return json.loads(path.read_text(encoding="utf-8"))["task_setup"]["options"]["evaluation"]["options"]


def floor_s(name):
    """The worst case this configuration permits for one paired round, in seconds."""
    settings = options(name)
    profile = Path(__file__).resolve().parents[1] / "examples/task_packages/osworld_harness/eval"
    largest = 0
    for split in settings["task_profiles"]:
        body = json.loads((profile / ("profile_" + split + ".json")).read_text(encoding="utf-8"))
        largest = max(largest, len(body["selection"]))
    # Paired: the candidate's pass and the same-round base pass, one lease.
    tasks = 2 * largest
    waves = math.ceil(tasks / int(settings["concurrency"]))
    per_task = int(settings["task_timeout_s"]) + int(settings.get("vm_ready_timeout_s")
                                                     or DEFAULT_VM_READY_S)
    return waves * per_task


@pytest.mark.parametrize("name", CONFIGS)
def test_the_serving_lease_outlives_the_longest_round(name):
    assert int(options(name)["serve"]["execution_timeout_s"]) >= floor_s(name)


@pytest.mark.parametrize("name", CONFIGS)
def test_the_task_units_outlive_it_too(name):
    """The container units are held across the same round as the server.

    They are leased once per round (``container_leases`` inside the same
    ``with`` as ``served_target``), and the configuration has to say so: the
    plugin's own default is twelve hours, which is less than this round.
    """
    unit = options(name)["container_unit"]
    assert "wall_s" in unit, 'the default is 12h, which is shorter than a paired round'
    assert int(unit["wall_s"]) >= floor_s(name)


@pytest.mark.parametrize("name", CONFIGS)
def test_the_floor_is_the_paired_size_and_not_the_splits(name):
    """Named so the doubling cannot quietly drop out of the derivation again."""
    settings = options(name)
    unpaired = floor_s(name) / 2
    assert int(settings["serve"]["execution_timeout_s"]) > unpaired
    # 43200 was the number computed without the pairing, and it is now too small.
    assert floor_s(name) > 43200


@pytest.mark.parametrize("name", CONFIGS)
def test_a_task_may_not_be_allowed_more_time_than_its_round(name):
    settings = options(name)
    per_task = int(settings["task_timeout_s"]) + DEFAULT_VM_READY_S
    assert per_task <= int(settings["serve"]["execution_timeout_s"])
    assert int(settings["model_timeout_s"]) <= int(settings["task_timeout_s"])


def test_the_pairing_rule_this_floor_assumes_is_the_one_in_the_plugin():
    """If a final arm stopped being paired, this file's arithmetic would be wrong."""
    import importlib
    import inspect

    weights = importlib.import_module(
        "examples.task_packages.osworld_harness.adapters.weights_evaluation")
    source = inspect.getsource(weights.OsWorldWeightsAdapter._pairing)
    assert "if split != self.gate_split:" in source
    assert "a final or repeat arm is always paired" in source
    # And the pairing runs inside the same served_target, which is why one
    # lease has to cover both passes.
    round_source = inspect.getsource(weights.OsWorldWeightsScorer.__call__)
    assert round_source.index("with served_target(") < round_source.index("_paired_base_round(")
