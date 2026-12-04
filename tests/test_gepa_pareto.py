"""GEPA's adaptation: the Pareto selection, and what it does without rows.

What is asserted is the one claim that distinguishes this adaptation from a
hill-climbing one -- **the selection reads per-instance figures, and a
candidate whose mean is worse but which holds one instance outright stays
selectable** -- plus the refusals it makes instead of pretending:

* a lap with fewer than two measured pool entries says so by name and falls
  back to the part as it stands, and never reports a frontier it did not
  compute;
* an unbilled level that returns no per-instance rows is named as the cause,
  not silently treated as an empty frontier;
* ``accept_child`` states Pareto domination and does **not** act on it unless
  the run asked, because an ok-false validation ends the run on this platform
  while GEPA's own answer is to try another parent;
* neither direction is guessed: the aggregate metric's and each instance's own
  are two separate settings;
* the parent is staged **whole**, not through the prompt window, which is the
  one thing ``rsihub.rollout`` gets wrong for a target longer than the window.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from multivac_rsi.improvement_object import (
    ObjectDeclaration,
    ObjectKind,
    ObjectPart,
    PartRole,
    VersionLedger,
)
from multivac_rsi_algo_gepa import operations as gepa
from multivac_rsi.loop_operations.part_edit import PartEditRefused, TEXT_WINDOW
from multivac_rsi.loop_structure import Position, parse_declared_loop

REPO = Path(__file__).resolve().parents[1]
CONFIG = REPO / "examples" / "run_configs" / "val_epfl6_gepa.json"

RUN_SH = "#!/bin/sh\nexec yosys-abc -c \"read $1; if -K 6; write_blif $2\"\n"
HELPER = "# a second file in the part, which a candidate must keep\n"

#: Five instances: a frontier over one instance is an argmax and would assert
#: nothing about Pareto, and the count is all this needs -- the rows GEPA reads
#: come from the unbilled level, which on epfl6 is the dev split's seven, while
#: the five names here are the gate split's and stand only for "several".
INSTANCES = ("i2c", "max", "priority", "sin", "square")


def rows(**measured):
    """Per-instance rows shaped the way ``eval_broker.PER_TASK_ROW_FIELDS`` is.

    A named instance with ``None`` is one the checker rejected: feasible false
    and no measured value, which is what the solver-checker emits.
    """
    out = {}
    for name in INSTANCES:
        value = measured.get(name)
        if value is None:
            out[name] = {"feasible": False, "note": "infeasible",
                         "record_value": 1000.0}
        else:
            out[name] = {"feasible": True, "measured_value": float(value),
                         "record_value": 1000.0, "seconds": 1.0}
    return out


class Model:
    def __init__(self, answers=(RUN_SH + "# improved\n",)):
        self.answers = list(answers)
        self.prompts = []

    def complete(self, prompt, *, system=None, max_tokens=256):
        self.prompts.append(prompt)
        index = min(len(self.prompts), len(self.answers)) - 1
        return self.answers[index]


class Evaluator:
    """Returns per-instance rows per candidate path, and records every call."""

    def __init__(self, table, metric="mean_lut_ratio", per_task=True):
        self.table = table
        self.metric = metric
        self.per_task = per_task
        self.calls = []

    def __call__(self, path=None, *, candidates=None, level=None, kind=None,
                 rationale="", attempt_id=None, changed_surface=None):
        names = [path] if path is not None else list(candidates or ())
        self.calls.append({"level": level, "candidates": list(names),
                           "changed_surface": changed_surface})
        out = []
        for name in names:
            found = self.table(name)
            mean = sum(row["measured_value"] / row["record_value"]
                       for row in found.values()
                       if row.get("measured_value") is not None) / len(found)
            row = {"path": name, "metrics": {self.metric: mean,
                                             "feasible_rate": 1.0}}
            if self.per_task:
                row["per_task"] = found
            out.append(row)
        return {"accepted": True, "billed": False, "level": level,
                "candidates": out}


@pytest.fixture
def world(tmp_path):
    root = tmp_path / "workspace"
    (root / "solver").mkdir(parents=True)
    (root / "solver" / "run.sh").write_text(RUN_SH, encoding="utf-8")
    (root / "solver" / "helper.txt").write_text(HELPER, encoding="utf-8")
    declaration = ObjectDeclaration(
        object_id="epfl6-solver-harness", kind=ObjectKind.HARNESS,
        parts=(ObjectPart(name="solver", role=PartRole.SOLVER,
                          location="solver", mutable=True),))
    workroot = tmp_path / "workroot"
    workroot.mkdir()
    return {"root": root, "declaration": declaration, "workspace": workroot,
            "ledger": VersionLedger(tmp_path / "versions")}


OPTIONS = {"file": "run.sh", "metric": "mean_lut_ratio",
           "objective": "minimize", "instance_objective": "minimize"}


def call(world, *, options=None, inputs=None, state=None, model=None,
         evaluate=None, levels=("gate", "probe"), round_=1):
    ledger = world["ledger"]
    return {"step": "round/%d/observe/0" % round_, "position": "observe",
            "round": round_,
            "options": dict(OPTIONS if options is None else options),
            "inputs": dict(inputs or {}),
            "run_dir": None,
            "evaluate": evaluate if evaluate is not None else Evaluator(
                lambda name: rows(i2c=1200, max=800, priority=200, sin=900,
                                  square=500)),
            "model": model if model is not None else Model(),
            "levels": tuple(levels),
            "workspace": world["workspace"],
            "ledger": ledger,
            "objects": {world["declaration"].object_id: world["declaration"]},
            "object_roots": {world["declaration"].object_id: world["root"]},
            "declaration": world["declaration"],
            "record_result": ledger.record_result,
            "state": {} if state is None else state}


# --------------------------------------------------------- the declared loop

def test_the_published_config_fills_four_positions_and_declares_the_other_two():
    """GEPA names four of the six, and says what the other two are.

    They were "not untidiness but statements" while being spelled as absences,
    which is what Stage A ends: experiment is the framework's and
    observe->change is nobody's, each with its reason in the configuration.
    """
    loop = dict(json.loads(CONFIG.read_text(encoding="utf-8"))["loop"])
    for key in ("rounds", "driver"):
        loop.pop(key, None)
    structure = parse_declared_loop(loop)
    assert structure.unproduced_inputs() == ()
    assert set(structure.filled()) == {Position.OBSERVE, Position.CHANGE,
                                       Position.CHANGE_TO_EXPERIMENT,
                                       Position.EXPERIMENT_TO_OBSERVE}
    assert structure.is_total, "a published configuration declares all six"
    # Only observe->change is *free*: GEPA's minibatch sampling has no
    # counterpart in an evaluate that measures a declared split whole. The
    # framework works at EXPERIMENT, so that one is declared and not free.
    assert set(structure.free_positions()) == {Position.OBSERVE_TO_CHANGE}
    assert "minibatch" in structure.reason_for(Position.OBSERVE_TO_CHANGE)
    assert "billed gate" in structure.reason_for(Position.EXPERIMENT)
    assert structure.agent_positions == (), (
        "this arm exists to measure GEPA, so the Agent is declared nowhere")
    names = [op.name for op in structure.at(Position.OBSERVE)]
    assert names == ["pareto_select", "rollout"], (
        "the selection observes the pool before the rollout measures what it "
        "chose; the other order measures a parent nobody picked")


def test_the_published_config_asks_the_probe_level_for_instance_rows():
    """Without this the operations get no rows however much the task offers."""
    raw = json.loads(CONFIG.read_text(encoding="utf-8"))
    levels = raw["task_setup"]["options"]["invocation_levels"]
    assert [row["openness"]["granularity"] for row in levels] == ["per_task"]
    assert all(row["access"]["billed"] is False for row in levels)


# ------------------------------------------------------- the Pareto frontier

def _entry(name, round_, source, vector):
    return {"name": name, "digest": name * 8, "round": round_,
            "source": source, "vector": dict(vector)}


def test_a_worse_mean_that_holds_one_instance_stays_on_the_frontier():
    """The whole difference from ranking by the aggregate.

    ``held`` is worse on four instances and sole best on one.  Its mean is
    worse, so a mean-ranked search drops it; Pareto keeps it, which is the
    material GEPA's selection exists to keep.
    """
    broad = _entry("b", 1, "gate", {"i2c": 1000.0, "max": 700.0,
                                    "priority": 150.0, "sin": 900.0,
                                    "square": 400.0})
    held = _entry("h", 2, "probe", {"i2c": 1400.0, "max": 900.0,
                                    "priority": 250.0, "sin": 300.0,
                                    "square": 600.0})
    assert sum(held["vector"].values()) > sum(broad["vector"].values()), (
        "the point of this fixture is that held's aggregate is worse")
    front = gepa._frontier([broad, held], "minimize")
    assert {row["name"] for row in front} == {"b", "h"}
    wins = gepa._wins(front, "minimize")
    assert wins == {"b": 4, "h": 1}
    assert not gepa._dominates(broad["vector"], held["vector"], "minimize")


def test_a_candidate_worse_everywhere_is_dominated_and_drops_out():
    good = _entry("g", 1, "probe", {name: 100.0 for name in INSTANCES})
    worse = _entry("w", 2, "probe", {name: 200.0 for name in INSTANCES})
    assert gepa._dominates(good["vector"], worse["vector"], "minimize")
    assert [row["name"] for row in gepa._frontier([good, worse], "minimize")] == ["g"]
    # And the direction is the configuration's to state, not an assumption.
    assert [row["name"] for row in gepa._frontier([good, worse], "maximize")] == ["w"]


def test_an_instance_with_no_result_is_worse_than_one_with_a_result():
    """A rejected instance is where another member dominates, not a gap."""
    measured = _entry("m", 1, "probe", {"i2c": 5000.0, "max": None,
                                        "priority": None, "sin": None,
                                        "square": None})
    nothing = _entry("n", 2, "probe", {name: None for name in INSTANCES})
    assert gepa._dominates(measured["vector"], nothing["vector"], "minimize")
    assert not gepa._dominates(nothing["vector"], measured["vector"], "minimize")


def test_candidates_with_no_shared_instance_do_not_dominate_each_other():
    assert not gepa._dominates({"a": 1.0}, {"b": 2.0}, "minimize")


# ------------------------------------------------------------ pareto_select

def test_the_first_lap_says_it_compared_nothing_and_names_itself(world):
    out = gepa.pareto_select(call(world))
    assert out["parent"]["origin"] == "part"
    frontier = out["frontier"]
    assert frontier["performed"] is False
    assert frontier["instance_rows_read"] == 0
    assert frontier["pool_size"] == 0
    assert "gepa.pareto_select" in frontier["reason"]
    assert "first lap" in frontier["reason"]
    assert "frontier" not in frontier or not frontier.get("selected")


def test_a_pool_whose_entries_carry_no_rows_names_the_granularity(world):
    """Not silence, and not an empty frontier reported as a frontier."""
    state = {gepa.POOL: [_entry("a", 1, "probe", {name: None for name in INSTANCES}),
                         _entry("b", 1, "probe", {name: None for name in INSTANCES})]}
    out = gepa.pareto_select(call(world, state=state))
    assert out["frontier"]["performed"] is False
    assert out["frontier"]["pool_size"] == 2
    assert out["frontier"]["entries_with_rows"] == 0
    assert "per_task" in out["frontier"]["reason"]
    assert out["parent"]["origin"] == "part"


def test_the_selection_reads_real_rows_and_says_how_many(world):
    state = {gepa.POOL: [
        _entry("b", 1, "gate", {"i2c": 1000.0, "max": 700.0, "priority": 150.0,
                                "sin": 900.0, "square": 400.0}),
        _entry("h", 2, "probe", {"i2c": 1400.0, "max": 900.0, "priority": 250.0,
                                 "sin": 300.0, "square": 600.0})]}
    out = gepa.pareto_select(call(world, state=state, round_=3))
    frontier = out["frontier"]
    assert frontier["performed"] is True
    assert frontier["instance_rows_read"] == 10
    assert frontier["instances"] == sorted(INSTANCES)
    assert {row["name"] for row in frontier["frontier"]} == {"b", "h"}
    assert frontier["dominated"] == []
    # The frontier member that is sole best on the most instances.
    assert out["parent"]["name"] == "b"
    assert out["parent"]["instances_won"] == 4
    assert out["parent"]["origin"] == "pool"
    # Absolute measurements, never a ratio or a gap.
    stated = {row["name"]: row["measured"] for row in frontier["frontier"]}
    assert stated["h"]["sin"] == 300.0


def test_pareto_select_refuses_to_guess_the_instance_direction(world):
    options = {key: value for key, value in OPTIONS.items()
               if key != "instance_objective"}
    with pytest.raises(PartEditRefused) as error:
        gepa.pareto_select(call(world, options=options))
    assert "instance_objective" in str(error.value)
    assert "inverts the Pareto frontier" in str(error.value)


# ------------------------------------------------------------------ rollout

def test_rollout_measures_the_parent_unbilled_and_keeps_its_rows(world):
    evaluate = Evaluator(lambda name: rows(i2c=1200, max=800, priority=200,
                                           sin=900, square=500))
    state = {}
    out = gepa.rollout(call(world, state=state, evaluate=evaluate,
                            inputs={"parent": {"origin": "part"}}))
    evidence = out["evidence"]
    assert evidence["performed"] is True and evidence["measured_now"] is True
    assert evidence["level"] == "probe"
    assert evidence["instance_rows_read"] == 5
    assert evidence["instances_measured"] == 5
    assert evaluate.calls[0]["level"] == "probe"
    assert evaluate.calls[0]["changed_surface"] == "solver"
    # The parent is now a pool entry, so the next lap has something to compare.
    assert len(state[gepa.POOL]) == 1
    assert state[gepa.POOL][0]["source"] == "probe"
    assert state[gepa.POOL][0]["vector"]["sin"] == 900.0


def test_rollout_without_an_unbilled_level_says_so_and_bills_nothing(world):
    evaluate = Evaluator(lambda name: rows(i2c=1200))
    out = gepa.rollout(call(world, evaluate=evaluate, levels=("gate",),
                            inputs={"parent": {"origin": "part"}}))
    assert out["evidence"]["performed"] is False
    assert out["evidence"]["instance_rows_read"] == 0
    assert "billing the gate" in out["evidence"]["reason"]
    assert evaluate.calls == []


def test_rollout_names_an_empty_row_channel_rather_than_passing_it_on(world):
    evaluate = Evaluator(lambda name: rows(i2c=1200, max=800, priority=200,
                                           sin=900, square=500),
                         per_task=False)
    out = gepa.rollout(call(world, evaluate=evaluate,
                            inputs={"parent": {"origin": "part"}}))
    evidence = out["evidence"]
    assert evidence["performed"] is True
    assert evidence["instance_rows_read"] == 0
    assert "openness.granularity" in evidence["reason"]
    assert evidence["metrics"]["mean_lut_ratio"] > 0


def test_a_parent_already_in_the_pool_is_not_measured_twice(world):
    evaluate = Evaluator(lambda name: rows(i2c=1200, max=800, priority=200,
                                           sin=900, square=500))
    state = {}
    first = call(world, state=state, evaluate=evaluate,
                 inputs={"parent": {"origin": "part"}})
    gepa.rollout(first)
    assert len(evaluate.calls) == 1
    again = call(world, state=state, evaluate=evaluate, round_=2,
                 inputs={"parent": {"origin": "part"}})
    out = gepa.rollout(again)
    assert len(evaluate.calls) == 1, "the probe split does not change between laps"
    assert out["evidence"]["measured_now"] is False
    assert out["evidence"]["instance_rows_read"] == 5
    assert "already in the pool" in out["evidence"]["reason"]


def test_the_parent_is_staged_whole_and_not_through_the_prompt_window(world):
    """The window bounds a prompt; a payload has to be the whole program.

    ``read_target`` truncates at :data:`TEXT_WINDOW`, so staging what it
    returned would measure a cut-off program for any target longer than that.
    """
    long_text = RUN_SH + "# padding\n" * (TEXT_WINDOW // 4)
    (world["root"] / "solver" / "run.sh").write_text(long_text, encoding="utf-8")
    evaluate = Evaluator(lambda name: rows(i2c=1200, max=800, priority=200,
                                           sin=900, square=500))
    out = gepa.rollout(call(world, evaluate=evaluate,
                            inputs={"parent": {"origin": "part"}}))
    staged = world["workspace"] / gepa.PARENT_NAME / "run.sh"
    assert staged.read_text(encoding="utf-8") == long_text
    assert len(long_text) > TEXT_WINDOW
    assert out["evidence"]["parent_bytes"] == len(long_text.encode("utf-8"))
    # The rest of the part travels with it, because that is what runs.
    assert (world["workspace"] / gepa.PARENT_NAME / "helper.txt").exists()


# ----------------------------------------------------------- reflect_mutate

def _evidence(**measured):
    found = rows(**measured)
    return {"operation": "gepa.rollout", "performed": True, "measured_now": True,
            "per_task": found, "metrics": {"mean_lut_ratio": 1.2},
            "instance_rows_read": sum(1 for row in found.values()
                                      if row.get("measured_value") is not None),
            "instances_measured": len(found), "parent_digest": ""}


def test_the_rewrite_is_shown_each_instances_own_absolute_figure(world):
    model = Model()
    out = gepa.reflect_mutate(call(
        world, model=model,
        inputs={"parent": {"origin": "part"},
                "evidence": _evidence(i2c=1200, max=800, priority=200,
                                      square=500)}))
    prompt = model.prompts[0]
    assert "each instance's own figure" in prompt
    assert "measured 1200.0" in prompt and "record 1000.0" in prompt
    assert "INFEASIBLE" in prompt or "no usable result" in prompt
    assert "sin" in prompt
    # Never a ratio and never a gap.
    assert "ratio of" not in prompt and "gap" not in prompt
    assert out["mutation"]["instance_rows_read"] == 4
    assert out["mutation"]["instances_with_no_result"] == 1
    assert out["candidate"]["changed_surface"] == "solver"
    assert out["candidate"]["repeats_earlier"] is False


def test_the_rewrite_is_told_where_another_candidate_reached_a_better_figure(world):
    state = {gepa.POOL: [_entry("b", 1, "gate",
                                {"i2c": 1000.0, "max": 600.0, "priority": 150.0,
                                 "sin": None, "square": 400.0})]}
    model = Model()
    gepa.reflect_mutate(call(
        world, model=model, state=state,
        inputs={"parent": {"origin": "part"},
                "evidence": _evidence(i2c=1200, max=800, priority=200,
                                      square=500)}))
    prompt = model.prompts[0]
    assert "another candidate of this run measured 600.0" in prompt
    assert "this one measured 800.0" in prompt


def test_a_candidate_is_staged_as_the_whole_part_under_a_round_unique_name(world):
    out = gepa.reflect_mutate(call(
        world, round_=2,
        inputs={"parent": {"origin": "part"},
                "evidence": _evidence(i2c=1200, max=800, priority=200,
                                      sin=900, square=500)}))
    assert out["candidate"]["path"] == gepa.CANDIDATE_PREFIX + "-r2"
    staged = world["workspace"] / out["candidate"]["path"]
    assert (staged / "helper.txt").read_text(encoding="utf-8") == HELPER
    assert "# improved" in (staged / "run.sh").read_text(encoding="utf-8")


def test_a_repeat_is_asked_again_and_then_stated_on_the_candidate(world):
    state = {}
    inputs = {"parent": {"origin": "part"},
              "evidence": _evidence(i2c=1200, max=800, priority=200, sin=900,
                                    square=500)}
    first = gepa.reflect_mutate(call(world, state=state, inputs=inputs))
    assert first["candidate"]["repeats_earlier"] is False
    model = Model()  # answers the same text again, both times
    second = gepa.reflect_mutate(call(world, state=state, model=model,
                                      round_=2, inputs=inputs))
    assert second["mutation"]["asked_again_to_differ"] is True
    assert "do not return it again" in model.prompts[1]
    assert second["candidate"]["repeats_earlier"] is True, (
        "the framework reads this and declines a submission the monitor would "
        "refuse, which keeps 'out of new ideas' off the record as a trip")


def test_an_empty_answer_is_asked_again_and_then_refused_by_name(world):
    inputs = {"parent": {"origin": "part"},
              "evidence": _evidence(i2c=1200, max=800, priority=200, sin=900,
                                    square=500)}
    retried = Model(answers=["", RUN_SH + "# second ask\n"])
    out = gepa.reflect_mutate(call(world, model=retried, inputs=inputs))
    assert out["mutation"]["model_calls"] == 2
    empty = Model(answers=["", ""])
    with pytest.raises(PartEditRefused) as error:
        gepa.reflect_mutate(call(world, model=empty, inputs=inputs))
    # A model that reports nothing about its reply gets no guessed cause.
    assert "returned no text" in str(error.value)
    assert "reasoning_allowance" not in str(error.value)


# -------------------------------------------------------------- accept_child

def _child(world, text=RUN_SH + "# child\n", name="gepa-candidate-r1"):
    staged = world["workspace"] / name
    staged.mkdir(parents=True, exist_ok=True)
    (staged / "run.sh").write_text(text, encoding="utf-8")
    (staged / "helper.txt").write_text(HELPER, encoding="utf-8")
    return {"path": name, "changed_surface": "solver",
            "repeats_earlier": False, "digest": "c" * 64}


def test_a_child_better_on_one_instance_of_five_is_not_dominated(world):
    child = _child(world)
    evaluate = Evaluator(lambda name: rows(i2c=1400, max=900, priority=250,
                                           sin=300, square=600))
    out = gepa.accept_child(call(
        world, evaluate=evaluate,
        options={**OPTIONS, "probe_child": True},
        inputs={"candidate": child,
                "evidence": _evidence(i2c=1000, max=700, priority=150, sin=900,
                                      square=400)}))
    validation = out["validation"]
    assert validation["ok"] is True
    pareto = validation["pareto"]
    assert pareto["performed"] is True
    assert pareto["instance_rows_read"] == 5
    assert pareto["child_better_on"] == ["sin"]
    assert sorted(pareto["child_worse_on"]) == ["i2c", "max", "priority", "square"]
    assert pareto["dominated_by_parent"] is False
    assert "not a comparison of means" in pareto["reason"] or \
        "decides the verdict" in pareto["reason"]


def test_domination_is_stated_and_not_acted_on_unless_the_run_asked(world):
    child = _child(world)
    evaluate = Evaluator(lambda name: rows(i2c=1400, max=900, priority=250,
                                           sin=1000, square=600))
    parent = _evidence(i2c=1000, max=700, priority=150, sin=900, square=400)
    stated = gepa.accept_child(call(
        world, evaluate=evaluate, options={**OPTIONS, "probe_child": True},
        inputs={"candidate": child, "evidence": parent}))["validation"]
    assert stated["pareto"]["dominated_by_parent"] is True
    assert stated["ok"] is True, (
        "an ok-false validation ends the run on this platform, and GEPA's own "
        "answer to a dominated child is to try another parent")
    assert stated["refuses_on_domination"] is False
    acted = gepa.accept_child(call(
        world, evaluate=evaluate,
        options={**OPTIONS, "probe_child": True, "refuse_dominated": True},
        inputs={"candidate": child, "evidence": parent}))["validation"]
    assert acted["ok"] is False
    assert acted["pareto"]["dominated_by_parent"] is True


def test_a_child_that_cannot_be_parsed_is_refused_before_any_measurement(world):
    child = _child(world, text="#!/bin/sh\nif then fi done\n")
    evaluate = Evaluator(lambda name: rows(i2c=1200))
    out = gepa.accept_child(call(
        world, evaluate=evaluate, options={**OPTIONS, "probe_child": True},
        inputs={"candidate": child, "evidence": _evidence(i2c=1000)}))
    assert out["validation"]["ok"] is False
    assert out["validation"]["checks"]["parses"] is False
    assert evaluate.calls == [], "a billed or unbilled call to learn this is waste"


def test_without_parent_rows_the_filter_refuses_nothing_and_says_why(world):
    child = _child(world)
    evaluate = Evaluator(lambda name: rows(i2c=1200, max=800, priority=200,
                                           sin=900, square=500))
    out = gepa.accept_child(call(
        world, evaluate=evaluate, options={**OPTIONS, "probe_child": True},
        inputs={"candidate": child,
                "evidence": {"performed": True, "per_task": {},
                             "instance_rows_read": 0}}))
    assert out["validation"]["ok"] is True
    assert out["validation"]["pareto"]["performed"] is False
    assert out["validation"]["pareto"]["instance_rows_read"] == 0
    assert "cannot state" in out["validation"]["pareto"]["reason"]
    assert evaluate.calls == []


def test_the_child_probe_is_what_fills_the_pool_for_the_next_lap(world):
    child = _child(world)
    state = {}
    evaluate = Evaluator(lambda name: rows(i2c=1400, max=900, priority=250,
                                           sin=300, square=600))
    gepa.accept_child(call(
        world, state=state, evaluate=evaluate,
        options={**OPTIONS, "probe_child": True},
        inputs={"candidate": child,
                "evidence": _evidence(i2c=1000, max=700, priority=150, sin=900,
                                      square=400)}))
    assert [row["source"] for row in state[gepa.POOL]] == ["probe"]
    assert state[gepa.POOL][0]["vector"]["sin"] == 300.0


# --------------------------------------------------------------- pool_update

def _gate(accepted=True, per_item=None):
    result = {"status": "completed", "metrics": {"mean_lut_ratio": 1.43,
                                                 "feasible_rate": 1.0},
              "primary_metric": "mean_lut_ratio", "aggregate": 1.43}
    if per_item is not None:
        result["per_item"] = per_item
        result["n_tasks"] = len(per_item)
    return {"attempt_id": "a-1", "accepted": accepted, "status": "completed",
            "result": result}


def test_the_certified_rows_are_what_the_pool_keeps(world):
    state = {}
    certified = rows(i2c=1100, max=720, priority=160, sin=880, square=410)
    out = gepa.pool_update(call(
        world, state=state,
        inputs={"gate": _gate(per_item=certified),
                "candidate": _child(world), "mutation": {"digest": "c" * 64},
                "validation": {"ok": True}}))
    pool = out["pool"]
    assert pool["added_source"] == "gate"
    assert pool["instance_rows_read"] == 5
    assert state[gepa.POOL][0]["source"] == "gate"
    assert state[gepa.POOL][0]["vector"]["max"] == 720.0
    assert out["verdict"]["recorded_metric"] == "mean_lut_ratio"
    assert out["verdict"]["recorded_value"] == pytest.approx(1.43)
    assert out["verdict"]["version_id"]


def test_a_gate_that_carried_no_rows_is_named_and_the_probe_vector_kept(world):
    state = {gepa.POOL: [{"name": "cand-cccccccccccc", "digest": "c" * 64,
                          "round": 1, "source": "probe",
                          "vector": {"i2c": 1200.0}, "rows": {}, "metrics": {}}]}
    out = gepa.pool_update(call(
        world, state=state,
        inputs={"gate": _gate(), "candidate": _child(world),
                "mutation": {"digest": "c" * 64}, "validation": {"ok": True}}))
    assert out["pool"]["instance_rows_read"] == 0
    assert "feedback is per_task" in out["pool"]["reason"]
    assert state[gepa.POOL][0]["source"] == "probe"


def test_a_gate_measurement_replaces_the_probe_one_for_the_same_bytes(world):
    state = {}
    probe = rows(i2c=1400, max=900, priority=250, sin=300, square=600)
    gepa._remember_entry(call(world, state=state), mark="c" * 64,
                         vector=gepa._vector(probe), rows=probe,
                         metrics={}, source="probe")
    certified = rows(i2c=1400, max=900, priority=250, sin=300, square=600)
    gepa.pool_update(call(
        world, state=state, round_=2,
        inputs={"gate": _gate(per_item=certified),
                "candidate": _child(world), "mutation": {"digest": "c" * 64},
                "validation": {"ok": True}}))
    assert len(state[gepa.POOL]) == 1, "the same bytes are one pool member"
    assert state[gepa.POOL][0]["source"] == "gate"
    # And a later probe does not demote a certified entry.
    gepa._remember_entry(call(world, state=state), mark="c" * 64,
                         vector=gepa._vector(probe), rows=probe,
                         metrics={}, source="probe")
    assert state[gepa.POOL][0]["source"] == "gate"


def test_the_refusal_before_the_gate_is_stated_on_the_pool_row(world):
    out = gepa.pool_update(call(
        world, state={},
        inputs={"gate": _gate(accepted=False), "candidate": _child(world),
                "mutation": {"digest": "c" * 64},
                "validation": {"ok": False}}))
    assert out["pool"]["child_was_refused_before_the_gate"] is True
    assert out["verdict"]["accepted_by_platform"] is False


# --------------------------------------------------- the laps, end to end

def test_two_laps_turn_one_measured_parent_into_a_real_frontier(world):
    """The claim, assembled: lap one has nothing, lap two compares instances.

    No runner here, because what is being asserted is the hand-over *through
    the shared state* that makes a frontier possible at all -- the pool is
    what one lap leaves for the next, and the declared inputs carry only this
    lap's own names.
    """
    state = {}
    table = {gepa.PARENT_NAME: rows(i2c=1000, max=700, priority=150, sin=900,
                                    square=400),
             "gepa-candidate-r1": rows(i2c=1400, max=900, priority=250,
                                       sin=300, square=600)}
    # Lap two stages its child under its own round-unique name, and answers
    # with the same text, so it measures the same figures.
    evaluate = Evaluator(
        lambda name: table.get(name, table["gepa-candidate-r1"]))

    def lap(round_):
        base = dict(state=state, evaluate=evaluate, round_=round_)
        chosen = gepa.pareto_select(call(world, **base))
        evidence = gepa.rollout(call(
            world, **base, inputs={"parent": chosen["parent"]}))["evidence"]
        child = gepa.reflect_mutate(call(
            world, **base, inputs={"parent": chosen["parent"],
                                   "evidence": evidence}))
        checked = gepa.accept_child(call(
            world, **base, options={**OPTIONS, "probe_child": True},
            inputs={"candidate": child["candidate"], "evidence": evidence}))
        gepa.pool_update(call(
            world, **base,
            inputs={"gate": _gate(per_item=table["gepa-candidate-r1"]),
                    "candidate": child["candidate"],
                    "mutation": child["mutation"],
                    "validation": checked["validation"]}))
        return chosen["frontier"], checked["validation"]

    first, checked = lap(1)
    assert first["performed"] is False and first["instance_rows_read"] == 0
    assert checked["pareto"]["instance_rows_read"] == 5

    second, _ = lap(2)
    assert second["performed"] is True
    assert second["entries_with_rows"] == 2
    assert second["instance_rows_read"] == 10
    assert {row["name"] for row in second["frontier"]} == \
        {row["name"] for row in state[gepa.POOL]}, (
        "neither member dominates the other: the child holds sin outright")
    assert second["selected"]
    assert sorted(row["measured_by"] for row in second["frontier"]) == \
        ["gate", "probe"], "a frontier mixing certified and probe figures says so"
