"""A lease outlives the longest round its own configuration allows.

A round holds one serving lease and its container units from the first task to
the last. A lease that ends in the middle does not cost a task, it costs the
round: the cards go, the arm dies, and with two final arms under one budget
both die together.

The length of the longest round is not the split's own size. A final or repeat
arm is always paired (``OsWorldWeightsAdapter._pairing``), so it runs the
held-out tasks and then the same tasks again against the base card inside the
same ``served_target``. Sixty tasks, not thirty. That doubling is what the
first version of these numbers missed: the figure then written into the
configuration had been computed for thirty tasks while the configuration
permits sixty.

So every number here is recomputed from the fields it is derived from. Nothing
in this file restates a value that lives somewhere else -- not the plugin's own
default for a timeout, not the figure the configuration used to carry, and not
the pairing rule itself, which is exercised rather than quoted. A test that
copies the thing it is checking passes for as long as the copy survives, which
is not the same as for as long as the claim is true.
"""
import ast
import importlib
import inspect
import json
import math
import textwrap
from dataclasses import fields
from pathlib import Path
from types import SimpleNamespace

import pytest

CONFIGS = ("self_osworld_weights_27b.json", "self_osworld_harness_27b.json")
PACKAGE = "examples.task_packages.osworld_harness.adapters"


def _module(name):
    return importlib.import_module(PACKAGE + "." + name)


def default_vm_ready_s():
    """``RunnerSettings``' own default, read off the dataclass field.

    A configuration that does not set ``vm_ready_timeout_s`` gets this, so the
    floor below has to use the same number the runner will. Written down here
    as a literal it was a copy, and a copy of a default goes on agreeing with
    nothing after the default moves.
    """
    for field in fields(_module("runner").RunnerSettings):
        if field.name == "vm_ready_timeout_s":
            return int(field.default)
    raise AssertionError("RunnerSettings no longer has a vm_ready_timeout_s field")


def options(name):
    path = Path(__file__).resolve().parents[1] / "examples/run_configs" / name
    return json.loads(path.read_text(encoding="utf-8"))["task_setup"]["options"]["evaluation"]["options"]


def per_task_s(name):
    """One task's ceiling: its own timeout plus the VM it waits for."""
    settings = options(name)
    return int(settings["task_timeout_s"]) + int(settings.get("vm_ready_timeout_s")
                                                 or default_vm_ready_s())


def largest_split(name):
    """The biggest task profile this configuration runs."""
    profile = Path(__file__).resolve().parents[1] / "examples/task_packages/osworld_harness/eval"
    largest = 0
    for split in options(name)["task_profiles"]:
        body = json.loads((profile / ("profile_" + split + ".json")).read_text(encoding="utf-8"))
        largest = max(largest, len(body["selection"]))
    assert largest, "no task profile was found for " + name
    return largest


def floor_s(name, *, paired=True):
    """The worst case this configuration permits for one round, in seconds.

    ``paired`` is the real case and the default: the candidate's pass over the
    task set and then the same set again against that round's own base card,
    both inside one serving lease. ``paired=False`` is the same arithmetic for
    a single pass, kept so the doubling is a difference this file can measure
    rather than a comment.
    """
    settings = options(name)
    tasks = (2 if paired else 1) * largest_split(name)
    waves = math.ceil(tasks / int(settings["concurrency"]))
    return waves * per_task_s(name)


@pytest.mark.parametrize("name", CONFIGS)
def test_the_serving_lease_outlives_the_longest_round(name):
    assert int(options(name)["serve"]["execution_timeout_s"]) >= floor_s(name)


@pytest.mark.parametrize("name", CONFIGS)
def test_the_task_units_outlive_it_too(name):
    """The container units are held across the same round as the server.

    They are leased once per round (``container_leases`` inside the same
    ``with`` as ``served_target``), and the configuration has to say so,
    because the plugin's own default is shorter than this round.
    """
    unit = options(name)["container_unit"]
    assert "wall_s" in unit, "the plugin default is shorter than a paired round"
    assert int(unit["wall_s"]) >= floor_s(name)


def _const(node):
    """A constant arithmetic expression's value, without evaluating source.

    The default is written ``12 * 3600`` because that is what it means;
    ``ast.literal_eval`` refuses a multiplication, and nothing here needs more
    than this.
    """
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Mult, ast.Add)):
        left, right = _const(node.left), _const(node.right)
        return left * right if isinstance(node.op, ast.Mult) else left + right
    raise AssertionError("the default is no longer a constant expression")


def default_unit_wall_s():
    """The plugin's own default for ``container_unit.wall_s``.

    It is a literal inside ``container_device_config``'s defaulting dict rather
    than a dataclass field, so it is read out of that dict instead of being
    copied here. Calling the function for it would mean satisfying its other
    checks with a fabricated device and settings, which would make this a test
    of the fabrication.
    """
    evaluation = _module("evaluation")
    tree = ast.parse(textwrap.dedent(inspect.getsource(evaluation.container_device_config)))
    for node in ast.walk(tree):
        if not isinstance(node, ast.Dict):
            continue
        for key, value in zip(node.keys, node.values):
            if isinstance(key, ast.Constant) and key.value == "wall_s":
                return int(_const(value))
    raise AssertionError("container_device_config no longer defaults wall_s")


@pytest.mark.parametrize("name", CONFIGS)
def test_the_unit_default_really_is_too_short_to_leave_alone(name):
    """Why the previous test insists on the key, derived instead of asserted.

    If the plugin's default ever became long enough, that test would be
    demanding a key for no reason; while it stays short, a configuration that
    forgets the key loses rounds. Either way the fact belongs here and not in a
    sentence.
    """
    assert default_unit_wall_s() < floor_s(name)


@pytest.mark.parametrize("name", CONFIGS)
def test_the_floor_counts_both_passes_of_a_paired_round(name):
    """Named so the doubling cannot quietly drop out of the derivation again."""
    paired, single = floor_s(name), floor_s(name, paired=False)
    assert paired > single
    # Not "about double": waves is a ceiling, so twice the tasks is at most
    # twice the waves and at least one wave less than that -- these splits sit
    # on the lower end, where 30 tasks over 4 at a time is 8 waves and 60 is
    # 15. Stating the bound both ways is what makes a dropped doubling a
    # failure here rather than a smaller number everything still agrees with.
    assert 2 * single - per_task_s(name) <= paired <= 2 * single
    assert int(options(name)["serve"]["execution_timeout_s"]) >= paired


@pytest.mark.parametrize("name", CONFIGS)
def test_a_task_may_not_be_allowed_more_time_than_its_round(name):
    settings = options(name)
    assert per_task_s(name) <= int(settings["serve"]["execution_timeout_s"])
    assert int(settings["model_timeout_s"]) <= int(settings["task_timeout_s"])


# ------------------------------------- the pairing rule the floor above assumes
def _pairing(gate_split, **call):
    """``_pairing`` itself, on a stand-in that carries only what it reads."""
    weights = _module("weights_evaluation")
    adapter = SimpleNamespace(gate_split=gate_split,
                              paired_base_rounds=call.pop("paired_base_rounds", 3))
    return weights.OsWorldWeightsAdapter._pairing(
        adapter, **{"reference": False, "form": "lora", "scored": 99, **call})


def test_a_final_arm_is_paired_whatever_else_is_true_of_the_run():
    """The arm the floor is sized for, exercised rather than quoted.

    A held-out arm's split is not the gate split, and that alone decides it:
    not the round number, not how many paired gate rounds the run was
    configured for. If this stopped being so, the floor above would be sized
    for a round that no longer exists.
    """
    for scored in (0, 99):
        for configured in (0, 3):
            paired, why = _pairing("gate", split="held_out", scored=scored,
                                   paired_base_rounds=configured)
            assert paired is True
            assert "paired_same_round_base" in why


def test_the_arms_that_are_not_paired_are_the_shorter_ones():
    """So the floor is the worst case and not a case picked out of several.

    The base arm has nothing to measure itself against, and a full-weights
    candidate is served alone with no base card beside it. Both run the task
    set once, so both are shorter than the paired round this lease is sized
    for -- which is why sizing for the paired one covers every arm.
    """
    assert _pairing("gate", split="held_out", reference=True)[0] is False
    assert _pairing("gate", split="held_out", form="full")[0] is False


def test_a_gate_round_past_the_configured_ones_is_not_paired():
    """The other side of the same rule, so the first test is not vacuous."""
    paired, why = _pairing("gate", split="gate", scored=99, paired_base_rounds=3)
    assert paired is False
    assert "steering" in why


def test_the_second_pass_runs_inside_the_serving_lease():
    """Why one lease has to cover both passes, read off the structure.

    The paired base round is called from inside the ``with served_target(...)``
    block, so the server that answered for the candidate is the same process
    that answers for the base. Checked as nesting in the syntax tree rather
    than as the order of two substrings, which would also hold for a call that
    had moved out of the block entirely.
    """
    weights = _module("weights_evaluation")
    tree = ast.parse(textwrap.dedent(inspect.getsource(weights.OsWorldWeightsScorer.__call__)))
    blocks = [node for node in ast.walk(tree) if isinstance(node, ast.With)
              and any(isinstance(item.context_expr, ast.Call)
                      and getattr(item.context_expr.func, "id", None) == "served_target"
                      for item in node.items)]
    assert blocks, "the round no longer opens a served_target block"
    inside = {node.func.attr for block in blocks for node in ast.walk(block)
              if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)}
    assert "_paired_base_round" in inside, (
        "the paired pass is no longer called inside the serving lease, so this "
        "file's floor is sized for a round that does not happen")
