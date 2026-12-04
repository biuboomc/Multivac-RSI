"""The two adapted algorithms, executed through the platform's own runner.

RSIHub's nine stages and FlashRSI's one coarse ``evolve`` are run here on a
real :class:`~multivac_rsi.loop_runner.LoopRunner`, with the run's handles stood in
for: a model that answers, an ``evaluate`` that scores, a real
:class:`~multivac_rsi.improvement_object.VersionLedger`, and a part that is a
**directory** -- which is what the EPFL solver part actually is, and what an
operation writing one text file as its candidate would get wrong.

What is asserted is the behaviour each adaptation claims:

* the nine stages hand over to each other in cycle order, and the three
  corrected placements are what makes that possible -- ``rollout`` produces the
  evidence ``mutate`` consumes, and ``reflect`` reads the verdict;
* a candidate is staged as the whole part with one file rewritten;
* ``evolve`` runs **once** and is credited at three positions;
* both refuse rather than guess: no unbilled level, no objective, no
  ``part_role``, no mutable part.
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
from multivac_rsi.loop_operations import flashrsi, rsihub
from multivac_rsi.loop_operations.part_edit import PartEditRefused
from multivac_rsi.loop_runner import LoopRunner, LoopRunError
from multivac_rsi.loop_structure import (
    FRAMEWORK_OWNED_OUTPUT,
    FRAMEWORK_OWNED_POSITION,
    LoopStructure,
    Position,
    parse_declared_loop,
)

RUN_SH = "#!/bin/sh\nexec yosys-abc -c \"read $1; if -K 6; write_blif $2\"\n"
HELPER = "# a second file in the part, which a candidate must keep\n"


class Model:
    """Answers with a fixed replacement, and records every prompt."""

    def __init__(self, answer=RUN_SH + "# improved\n"):
        self.answer = answer
        self.prompts = []

    def complete(self, prompt, *, system=None, max_tokens=256):
        self.prompts.append(prompt)
        return self.answer(len(self.prompts)) if callable(self.answer) else self.answer


class Evaluator:
    """Scores each candidate by a per-path table, and records every call."""

    def __init__(self, scores, metric="mean_lut_ratio"):
        self.scores = scores
        self.metric = metric
        self.calls = []

    def __call__(self, path=None, *, candidates=None, level=None, kind=None,
                 rationale="", attempt_id=None, changed_surface=None):
        names = [path] if path is not None else list(candidates or ())
        self.calls.append({"level": level, "candidates": list(names),
                           "rationale": rationale,
                           "changed_surface": changed_surface})
        return {"accepted": True, "billed": False, "level": level,
                "candidates": [{"path": name,
                                "metrics": {self.metric: self.scores(name)}}
                               for name in names]}


@pytest.fixture
def world(tmp_path):
    """A declared object whose mutable part is a directory of two files."""
    root = tmp_path / "workspace"
    (root / "solver").mkdir(parents=True)
    (root / "solver" / "run.sh").write_text(RUN_SH, encoding="utf-8")
    (root / "solver" / "helper.txt").write_text(HELPER, encoding="utf-8")
    declaration = ObjectDeclaration(
        object_id="epfl6-solver-harness", kind=ObjectKind.HARNESS,
        parts=(ObjectPart(name="solver", role=PartRole.SOLVER,
                          location="solver", mutable=True),))
    broker_workroot = tmp_path / "workroot"
    broker_workroot.mkdir()
    return {"root": root, "declaration": declaration,
            "workspace": broker_workroot,
            "ledger": VersionLedger(tmp_path / "versions")}


def services(world, *, model=None, evaluate=None, levels=("gate", "probe")):
    ledger = world["ledger"]
    return {"evaluate": evaluate if evaluate is not None else Evaluator(lambda n: 1.0),
            "model": model if model is not None else Model(),
            "levels": tuple(levels),
            "workspace": world["workspace"],
            "ledger": ledger,
            "objects": {world["declaration"].object_id: world["declaration"]},
            "object_roots": {world["declaration"].object_id: world["root"]},
            "declaration": world["declaration"],
            "record_result": ledger.record_result,
            "state": {}}


# ------------------------------------------------------------------- RSIHub

def _rsihub_structure() -> LoopStructure:
    def op(name, **kw):
        return {"name": name,
                "plugin": "%s = multivac_rsi.loop_operations.rsihub:%s" % (name, name),
                "options": {"file": "run.sh"}, **kw}
    return parse_declared_loop({"stages": {
        "select": [op("select", outputs=["parent"])],
        "analyze": [op("analyze", inputs=["parent"], outputs=["analysis"])],
        "rollout": [op("rollout", inputs=["parent"], outputs=["evidence"])],
        "mutate": [op("mutate", inputs=["parent", "analysis", "evidence"],
                      outputs=["candidate", "mutation"])],
        "novelty": [op("novelty", inputs=["candidate"], outputs=["novelty"])],
        "validate": [op("validate", inputs=["candidate"], outputs=["validation"])],
        "reflect": [op("reflect", inputs=["gate", "mutation"], outputs=["feedback"])],
        "gate": [op("gate", inputs=["gate", "novelty", "validation"],
                    outputs=["decision"])],
        "record": [op("record", inputs=["gate", "decision"], outputs=["verdict"])],
    }, "positions": {
        "observe->change": {"nobody": "no stage in the nine is the hand-off "
                                      "from having observed to deciding what "
                                      "to change"},
        "experiment": {"framework": "the harness evaluates the candidate"},
    }})


def test_the_nine_stages_land_in_four_positions_and_hand_over_in_order(world, tmp_path):
    """The whole lap runs, and nothing declares an input nobody produced."""
    structure = _rsihub_structure()
    assert structure.unproduced_inputs() == ()
    # Four hold operations; the two the nine have no name for are declared
    # beside them. Only the first is *free* -- the framework works at the other.
    assert [p.value for p in structure.free_positions()] == ["observe->change"]
    assert structure.reason_for(Position.EXPERIMENT).startswith("the harness")
    assert structure.is_total

    verdict = {"accepted": True, "result": {"metric": "mean_lut_ratio", "value": 0.8}}
    runner = LoopRunner(structure, run_dir=tmp_path, services=services(world),
                        after_step=lambda outcome: (
                            {FRAMEWORK_OWNED_OUTPUT: verdict}
                            if outcome.position is Position.CHANGE_TO_EXPERIMENT
                            and outcome.operation == "validate" else None))
    lap = runner.lap(1)
    assert [row.operation for row in lap.steps] == [
        "select", "analyze", "rollout", "mutate", "novelty", "validate",
        "reflect", "gate", "record"]
    assert set(lap.carried) >= {"parent", "analysis", "evidence", "candidate",
                                "novelty", "validation", "feedback", "decision",
                                "verdict"}


def test_mutate_stages_the_whole_part_with_one_file_rewritten(world, tmp_path):
    """The evaluator runs the part, so the candidate is the part -- not one file."""
    call = {"step": "round/1/change/0", "position": "change", "round": 1,
            "options": {"file": "run.sh"},
            "inputs": {"parent": {}, "analysis": {"text": "it is slow"},
                       "evidence": {"performed": True, "metrics": {"m": 1.0}}},
            "run_dir": tmp_path, **services(world)}
    out = rsihub.mutate(call)

    assert out["candidate"]["changed_surface"] == "solver", \
        "the operation that changed a surface is what names it"
    staged = Path(world["workspace"]) / out["candidate"]["path"]
    assert staged.is_dir(), "a directory part must stage as a directory"
    assert (staged / "run.sh").read_text(encoding="utf-8").endswith("# improved\n")
    assert (staged / "helper.txt").read_text(encoding="utf-8") == HELPER, \
        "the rest of the part was dropped"
    assert out["mutation"]["used_analysis"] and out["mutation"]["used_evidence"]


def test_rollout_refuses_rather_than_billing_the_gate_for_its_own_evidence(world, tmp_path):
    """No unbilled level declared: say so, do not submit."""
    evaluator = Evaluator(lambda n: 1.0)
    call = {"step": "round/1/observe/2", "position": "observe", "round": 1,
            "options": {"file": "run.sh"}, "inputs": {"parent": {}},
            "run_dir": tmp_path,
            **services(world, evaluate=evaluator, levels=("gate",))}
    out = rsihub.rollout(call)
    assert out["evidence"]["performed"] is False
    assert "without billing the gate" in out["evidence"]["reason"]
    assert evaluator.calls == [], "rollout submitted anyway"


def test_rollout_measures_the_parent_at_the_unbilled_level(world, tmp_path):
    evaluator = Evaluator(lambda n: 1.25)
    call = {"step": "round/1/observe/2", "position": "observe", "round": 1,
            "options": {"file": "run.sh"}, "inputs": {"parent": {}},
            "run_dir": tmp_path, **services(world, evaluate=evaluator)}
    out = rsihub.rollout(call)
    assert out["evidence"]["performed"] is True
    assert out["evidence"]["level"] == "probe"
    assert out["evidence"]["metrics"] == {"mean_lut_ratio": 1.25}
    assert len(evaluator.calls) == 1
    assert evaluator.calls[0]["changed_surface"] == "solver"


def test_gate_reads_the_platforms_verdict_and_adds_its_own_refusals(world, tmp_path):
    """It does not re-decide the score; it refuses a repeat or an invalid one."""
    base = {"step": "round/1/experiment->observe/1",
            "position": "experiment->observe", "round": 1, "options": {},
            "run_dir": tmp_path, **services(world)}
    accepted = {"accepted": True}

    kept = rsihub.gate({**base, "inputs": {"gate": accepted,
                                           "novelty": {"novel": True},
                                           "validation": {"ok": True}}})
    assert kept["decision"]["keep"] is True and kept["decision"]["refusals"] == []

    repeat = rsihub.gate({**base, "inputs": {"gate": accepted,
                                             "novelty": {"novel": False},
                                             "validation": {"ok": True}}})
    assert repeat["decision"]["keep"] is False
    assert repeat["decision"]["accepted_by_platform"] is True
    assert "repeats a version" in repeat["decision"]["refusals"][0]

    refused = rsihub.gate({**base, "inputs": {"gate": {"accepted": False},
                                              "novelty": {"novel": True},
                                              "validation": {"ok": True}}})
    assert refused["decision"]["keep"] is False
    assert refused["decision"]["refusals"] == []


def test_record_versions_the_lap_and_binds_the_number_it_found(world, tmp_path):
    call = {"step": "round/1/experiment->observe/2",
            "position": "experiment->observe", "round": 1, "options": {},
            "inputs": {"gate": {"accepted": True,
                                "result": {"metric": "mean_lut_ratio", "value": 0.77}},
                       "decision": {"keep": True}},
            "run_dir": tmp_path, **services(world)}
    out = rsihub.record(call)
    assert out["verdict"]["value_found"] is True
    assert out["verdict"]["recorded_value"] == 0.77
    assert out["verdict"]["recorded_metric"] == "mean_lut_ratio"
    rows = world["ledger"].results(out["verdict"]["version_id"])
    assert [row.value for row in rows] == [0.77]
    assert rows[0].detail["accepted"] is True
    # produced_by is the step, so the version is traceable to this lap.
    assert world["ledger"].get(out["verdict"]["version_id"]).produced_by == str(call["step"])


def test_record_says_so_when_the_verdict_carried_no_number(world, tmp_path):
    """A version with no bound result is an outcome, not a failure to look."""
    call = {"step": "round/1/experiment->observe/2",
            "position": "experiment->observe", "round": 1, "options": {},
            "inputs": {"gate": {"accepted": False, "result": {"status": "refused"}},
                       "decision": {"keep": False}},
            "run_dir": tmp_path, **services(world)}
    out = rsihub.record(call)
    assert out["verdict"]["value_found"] is False
    assert out["verdict"]["recorded_value"] is None
    assert world["ledger"].results(out["verdict"]["version_id"]) == []


def _staged(world, call_services, text="#!/bin/sh\necho hi\n"):
    """Stage a candidate the way mutate does, and return its relative path."""
    staged = world["workspace"] / "rsihub-candidate"
    (staged / "").mkdir(parents=True, exist_ok=True)
    (staged / "run.sh").write_text(text, encoding="utf-8")
    (staged / "helper.txt").write_text(HELPER, encoding="utf-8")
    return "rsihub-candidate"


def _validate_call(world, tmp_path, shared, options):
    return {"step": "round/1/change->experiment/1",
            "position": "change->experiment", "round": 1,
            "options": {"file": "run.sh", **options},
            "inputs": {"candidate": {"path": _staged(world, shared),
                                     "changed_surface": "solver"}},
            "run_dir": tmp_path, **shared}


def test_without_the_option_validate_still_only_reads_the_text(world, tmp_path):
    """The arm without the probe is the control the other is measured against."""
    evaluator = Evaluator(lambda n: 9.0)
    shared = services(world, evaluate=evaluator)
    out = rsihub.validate(_validate_call(world, tmp_path, shared, {}))
    assert out["validation"]["ok"] is True
    assert "probe" not in out["validation"]
    assert evaluator.calls == [], "it measured without being asked to"


def test_a_candidate_worse_than_the_parent_is_refused_before_the_gate(world, tmp_path):
    """On epfl6 three such candidates each cost a billed gate attempt."""
    shared = services(world, evaluate=Evaluator(lambda n: 1.807714097870419))
    shared["state"]["parent_metrics"] = {"mean_lut_ratio": 1.5773059818086757}
    out = rsihub.validate(_validate_call(
        world, tmp_path, shared,
        {"probe_before_gate": True, "metric": "mean_lut_ratio",
         "objective": "minimize"}))
    probe = out["validation"]["probe"]
    assert probe["score"] == 1.807714097870419
    assert probe["parent_score"] == 1.5773059818086757
    assert probe["better"] is False
    assert probe["billed"] is False
    assert out["validation"]["ok"] is False


def test_a_candidate_better_than_the_parent_passes(world, tmp_path):
    shared = services(world, evaluate=Evaluator(lambda n: 1.427794194296696))
    shared["state"]["parent_metrics"] = {"mean_lut_ratio": 1.5773059818086757}
    out = rsihub.validate(_validate_call(
        world, tmp_path, shared,
        {"probe_before_gate": True, "metric": "mean_lut_ratio",
         "objective": "minimize"}))
    assert out["validation"]["probe"]["better"] is True
    assert out["validation"]["ok"] is True


def test_the_declared_direction_is_what_decides(world, tmp_path):
    """A higher number is better under maximize; the operation never assumes."""
    shared = services(world,
                      evaluate=Evaluator(lambda n: 2.0, metric="accuracy"))
    shared["state"]["parent_metrics"] = {"accuracy": 1.0}
    out = rsihub.validate(_validate_call(
        world, tmp_path, shared,
        {"probe_before_gate": True, "metric": "accuracy",
         "objective": "maximize"}))
    assert out["validation"]["probe"]["better"] is True


def test_the_probe_refuses_to_guess_a_direction(world, tmp_path):
    evaluator = Evaluator(lambda n: 9.0)
    shared = services(world, evaluate=evaluator)
    out = rsihub.validate(_validate_call(
        world, tmp_path, shared, {"probe_before_gate": True}))
    probe = out["validation"]["probe"]
    assert probe["performed"] is False
    assert "does not assume it" in probe["reason"]
    assert out["validation"]["ok"] is True, "it refused on a check it never made"
    assert evaluator.calls == []


def test_without_an_unbilled_level_the_probe_says_so_and_refuses_nothing(world, tmp_path):
    evaluator = Evaluator(lambda n: 9.0)
    shared = services(world, evaluate=evaluator, levels=("gate",))
    shared["state"]["parent_metrics"] = {"mean_lut_ratio": 1.0}
    out = rsihub.validate(_validate_call(
        world, tmp_path, shared,
        {"probe_before_gate": True, "metric": "mean_lut_ratio",
         "objective": "minimize"}))
    probe = out["validation"]["probe"]
    assert probe["performed"] is False
    assert "without billing the gate" in probe["reason"]
    assert out["validation"]["ok"] is True
    assert evaluator.calls == [], "it billed the gate to avoid billing the gate"


def test_no_parent_score_this_lap_means_nothing_to_compare(world, tmp_path):
    shared = services(world, evaluate=Evaluator(lambda n: 1.0))
    out = rsihub.validate(_validate_call(
        world, tmp_path, shared,
        {"probe_before_gate": True, "metric": "mean_lut_ratio",
         "objective": "minimize"}))
    probe = out["validation"]["probe"]
    assert probe["performed"] is True
    assert probe["better"] is None
    assert "no parent score" in probe["reason"]
    assert out["validation"]["ok"] is True


class PerTaskEvaluator:
    """Scores like Evaluator, and also returns the rows per_task feedback adds."""

    def __init__(self, score, rows, metric="mean_lut_ratio"):
        self.score = score
        self.rows = rows
        self.metric = metric
        self.calls = []

    def __call__(self, path=None, *, candidates=None, level=None, kind=None,
                 rationale="", attempt_id=None, changed_surface=None):
        names = [path] if path is not None else list(candidates or ())
        self.calls.append({"level": level, "candidates": list(names)})
        return {"accepted": True, "billed": False, "level": level,
                "candidates": [{"path": n, "metrics": {self.metric: self.score},
                                "per_task": dict(self.rows)} for n in names]}


ROWS = {
    "sin": {"measured_value": 5421.0, "record_value": 5039.0, "feasible": True},
    "div": {"measured_value": 3102.0, "record_value": 2213.0, "feasible": True},
    "hyp": {"measured_value": 0.0, "record_value": 44635.0, "feasible": False,
            "note": "timed out"},
}


def test_rollout_keeps_the_instance_rows_the_task_made_available(world, tmp_path):
    """feedback: per_task puts them on the candidate; they were being dropped."""
    shared = services(world, evaluate=PerTaskEvaluator(1.25, ROWS))
    call = {"step": "round/1/observe/2", "position": "observe", "round": 1,
            "options": {"file": "run.sh"}, "inputs": {"parent": {}},
            "run_dir": tmp_path, **shared}
    out = rsihub.rollout(call)
    ev = out["evidence"]
    assert ev["instances_measured"] == 3
    assert ev["per_task"]["div"]["measured_value"] == 3102.0
    # and carried forward, the way the parent's aggregate already is
    assert shared["state"]["parent_per_task"]["hyp"]["feasible"] is False


def test_mutate_is_shown_each_instances_own_figure(world, tmp_path):
    """Aggregate alone cannot say which instance is weak."""
    model = Model()
    call = {"step": "round/1/change/0", "position": "change", "round": 1,
            "options": {"file": "run.sh"},
            "inputs": {"parent": {}, "analysis": {"text": "x"},
                       "evidence": {"performed": True,
                                    "metrics": {"mean_lut_ratio": 1.25},
                                    "per_task": ROWS}},
            "run_dir": tmp_path, **services(world, model=model)}
    out = rsihub.mutate(call)
    assert out["mutation"]["saw_instances"] == 3
    prompt = model.prompts[0]
    assert "each instance's own figure" in prompt
    # absolute figures, not a ratio or a gap
    assert "measured 3102.0" in prompt and "record 2213.0" in prompt
    assert "INFEASIBLE" in prompt and "timed out" in prompt


def test_the_renderer_says_what_it_left_out(world, tmp_path):
    """A silent cut is what the trajectory journal already does wrong."""
    from multivac_rsi.loop_operations.part_edit import PER_TASK_SHOWN, per_task_lines
    many = {"i%03d" % i: {"measured_value": float(i)} for i in range(PER_TASK_SHOWN + 5)}
    lines = per_task_lines(many, metric="mean_lut_ratio")
    assert "mean_lut_ratio" in lines[1]
    assert any("and 5 more instances not shown" in l for l in lines)
    assert len([l for l in lines if l.startswith("i")]) == PER_TASK_SHOWN


def test_no_instance_rows_renders_nothing_at_all(world, tmp_path):
    """A task that declares no per_task feedback must read exactly as before."""
    from multivac_rsi.loop_operations.part_edit import per_task_lines
    assert per_task_lines(None) == []
    assert per_task_lines({}) == []
    model = Model()
    call = {"step": "round/1/change/0", "position": "change", "round": 1,
            "options": {"file": "run.sh"},
            "inputs": {"parent": {}, "evidence": {"performed": True,
                                                  "metrics": {"mean_lut_ratio": 1.25}}},
            "run_dir": tmp_path, **services(world, model=model)}
    out = rsihub.mutate(call)
    assert out["mutation"]["saw_instances"] == 0
    assert "own figure" not in model.prompts[0]


#: What a blank reply reported on tasr26 (counts only): the declared
#: allowance ran out on hidden reasoning. See tests/test_driver_reply.py.
EXHAUSTED = {"prompt_tokens": 1063, "completion_tokens": 24384,
             "reasoning_tokens": 24384, "finish_reason": "length",
             "content_empty": True, "reasoning_returned": True,
             "output_limit": 24384, "reasoning_allowance": 16384}


class BlankThenText:
    """Answers nothing the first ``blanks`` times, then answers normally.

    A blank answer reports what the tasr26 one did, so the refusal it leads to
    is the one an exhausted allowance gets.
    """

    def __init__(self, blanks, text="#!/bin/sh\necho ok\n"):
        self.blanks = blanks
        self.text = text
        self.prompts = []

    def last_reply(self):
        if self.prompts and len(self.prompts) <= self.blanks:
            return dict(EXHAUSTED)
        return None

    def complete(self, prompt, max_tokens=None, **kw):
        self.prompts.append(prompt)
        if len(self.prompts) <= self.blanks:
            return ""
        return self.text


def test_an_empty_reply_is_asked_again_before_it_ends_the_run(world, tmp_path):
    """One empty answer killed a whole epfl6 run in round 2; it should not."""
    model = BlankThenText(1)
    call = {"step": "round/1/change/0", "position": "change", "round": 1,
            "options": {"file": "run.sh"},
            "inputs": {"parent": {}, "analysis": {"text": "x"}},
            "run_dir": tmp_path, **services(world, model=model)}
    out = rsihub.mutate(call)
    assert out["mutation"]["bytes"] > 0
    assert out["mutation"]["model_calls"] == 2
    assert "your previous reply was empty" in model.prompts[1]


def test_a_reply_empty_twice_is_still_refused_by_name(world, tmp_path):
    model = BlankThenText(99)
    call = {"step": "round/1/change/0", "position": "change", "round": 1,
            "options": {"file": "run.sh"}, "inputs": {"parent": {}},
            "run_dir": tmp_path, **services(world, model=model)}
    with pytest.raises(PartEditRefused, match="reasoning_allowance"):
        rsihub.mutate(call)
    assert len(model.prompts) == 2, "it asked more than once more"


def test_one_blank_variant_does_not_cost_flashrsi_the_rest(world, tmp_path):
    """The lap keeps the variants that answered, and says how many did not."""
    model = BlankThenText(2)
    call = {"step": "round/1/change/0", "position": "change", "round": 1,
            "options": {"part_role": "tool", "file": "run.sh", "population": 3,
                        "metric": "mean_lut_ratio", "objective": "minimize"},
            "inputs": {}, "run_dir": tmp_path,
            **services(world, model=model, evaluate=Evaluator(lambda n: 1.0))}
    out = flashrsi.evolve(call)
    pop = out["population"]
    assert pop["asked"] == 3
    assert pop["blank_replies"] == 1
    assert pop["size"] == 2, "a blank reply cost more than its own variant"


def test_flashrsi_refuses_when_every_variant_came_back_empty(world, tmp_path):
    model = BlankThenText(99)
    call = {"step": "round/1/change/0", "position": "change", "round": 1,
            "options": {"part_role": "tool", "file": "run.sh", "population": 2,
                        "metric": "mean_lut_ratio", "objective": "minimize"},
            "inputs": {}, "run_dir": tmp_path,
            **services(world, model=model, evaluate=Evaluator(lambda n: 1.0))}
    with pytest.raises(PartEditRefused, match="reasoning_allowance"):
        flashrsi.evolve(call)


def test_rollout_leaves_the_parent_score_where_reflect_can_read_it(world, tmp_path):
    """The parent's number is measured once a lap and needed after the gate."""
    shared = services(world, evaluate=Evaluator(lambda n: 1.25))
    call = {"step": "round/1/observe/2", "position": "observe", "round": 1,
            "options": {"file": "run.sh"}, "inputs": {"parent": {}},
            "run_dir": tmp_path, **shared}
    rsihub.rollout(call)
    assert shared["state"]["parent_metrics"] == {"mean_lut_ratio": 1.25}


def test_reflect_is_told_that_accepted_does_not_mean_improved(world, tmp_path):
    """Observed on epfl6: an unchanged score came back accepted, and the
    feedback told the next lap to change nothing."""
    model = Model()
    shared = services(world, model=model)
    shared["state"]["parent_metrics"] = {"mean_lut_ratio": 1.5773059818086757}
    call = {"step": "round/1/experiment->observe/0",
            "position": "experiment->observe", "round": 1, "options": {},
            "inputs": {"gate": {"accepted": True,
                                "result": {"mean_lut_ratio": 1.5773059818086757}},
                       "mutation": {"file": "run.sh"}},
            "run_dir": tmp_path, **shared}
    out = rsihub.reflect(call)
    assert out["feedback"]["saw_parent_score"] is True
    prompt = model.prompts[0]
    assert "1.5773059818086757" in prompt
    assert "does not mean the score improved" in prompt


def test_reflect_says_so_when_no_parent_score_was_measured(world, tmp_path):
    """A run that declared no unbilled level has no parent number to show."""
    model = Model()
    shared = services(world, model=model)
    call = {"step": "round/1/experiment->observe/0",
            "position": "experiment->observe", "round": 1, "options": {},
            "inputs": {"gate": {"accepted": True, "result": {}},
                       "mutation": {"file": "run.sh"}},
            "run_dir": tmp_path, **shared}
    out = rsihub.reflect(call)
    assert out["feedback"]["saw_parent_score"] is False
    assert "the unchanged part's own score" not in model.prompts[0]
    assert "does not mean the score improved" in model.prompts[0]


def test_feedback_travels_through_the_run_state_not_a_declared_input(world, tmp_path):
    """A name a later position produces is not in hand when the lap begins."""
    shared = services(world)
    reflect_call = {"step": "round/1/experiment->observe/0",
                    "position": "experiment->observe", "round": 1, "options": {},
                    "inputs": {"gate": {"accepted": True, "result": {}},
                               "mutation": {"file": "run.sh"}},
                    "run_dir": tmp_path, **shared}
    out = rsihub.reflect(reflect_call)
    assert out["feedback"]["carried_in_state"] is True
    assert shared["state"]["feedback"] == out["feedback"]["text"]

    model = Model()
    analyze_call = {"step": "round/2/observe/1", "position": "observe", "round": 2,
                    "options": {"file": "run.sh"}, "inputs": {"parent": {}},
                    "run_dir": tmp_path, **{**shared, "model": model}}
    analysis = rsihub.analyze(analyze_call)
    assert analysis["analysis"]["had_feedback"] is True
    assert out["feedback"]["text"] in model.prompts[0]


def test_a_part_with_several_files_must_be_told_which_one_to_rewrite(world, tmp_path):
    call = {"step": "round/1/change/0", "position": "change", "round": 1,
            "options": {}, "inputs": {"parent": {}}, "run_dir": tmp_path,
            **services(world)}
    with pytest.raises(PartEditRefused, match="which file inside it"):
        rsihub.analyze(call)


def test_options_file_may_not_leave_the_part(world, tmp_path):
    call = {"step": "round/1/change/0", "position": "change", "round": 1,
            "options": {"file": "../escape"}, "inputs": {"parent": {}},
            "run_dir": tmp_path, **services(world)}
    with pytest.raises(PartEditRefused, match="stays inside the part"):
        rsihub.analyze(call)


# ----------------------------------------------------------------- FlashRSI

def _flashrsi_structure(options) -> LoopStructure:
    names = ["population", "candidate", "probes", "selection"]
    return LoopStructure.from_dict({"positions": {"change": [{
        "name": "evolve",
        "plugin": "evolve = multivac_rsi.loop_operations.flashrsi:evolve",
        "outputs": names,
        "covers": {"observe": ["population"],
                   "change": ["candidate", "selection"],
                   "experiment": ["probes"]},
        "options": dict(options)}]}})


OPTIONS = {"part_role": "tool", "file": "run.sh", "metric": "mean_lut_ratio",
           "objective": "minimize", "population": 4}


def test_evolve_runs_once_and_is_credited_at_three_positions(world, tmp_path):
    """One unit of work, three positions accounted for -- not three executions."""
    model = Model(lambda n: RUN_SH + "# variant %d\n" % n)
    scores = {"flashrsi-variant-r1-baseline": 1.0, "flashrsi-variant-r1-00": 1.3,
              "flashrsi-variant-r1-01": 0.6, "flashrsi-variant-r1-02": 0.9,
              "flashrsi-variant-r1-03": 1.1}
    evaluator = Evaluator(lambda name: scores[name])
    runner = LoopRunner(_flashrsi_structure(OPTIONS), run_dir=tmp_path,
                        services=services(world, model=model, evaluate=evaluator))
    lap = runner.lap(1)

    assert [row.operation for row in lap.steps] == ["evolve"], "it ran more than once"
    credited = {credit.position.value for credit in lap.satisfied()}
    assert credited == {"observe", "change", "experiment"}
    assert any(credit.coarse for credit in lap.satisfied()), \
        "a covered position should record that the operation sits elsewhere"
    # One unbilled call over the baseline and the whole population.
    assert len(evaluator.calls) == 1
    assert len(evaluator.calls[0]["candidates"]) == 5
    assert evaluator.calls[0]["changed_surface"] == "solver"
    assert len(model.prompts) == 4


def test_evolve_re_ranks_by_the_declared_direction(world, tmp_path):
    scores = {"flashrsi-variant-r1-baseline": 1.0, "flashrsi-variant-r1-00": 1.3,
              "flashrsi-variant-r1-01": 0.6, "flashrsi-variant-r1-02": 0.9,
              "flashrsi-variant-r1-03": 1.1}
    call_base = {"step": "round/1/change/0", "position": "change", "round": 1,
                 "inputs": {}, "run_dir": tmp_path}

    low = flashrsi.evolve({**call_base, "options": dict(OPTIONS),
                           **services(world, model=Model(lambda n: RUN_SH + "#%d\n" % n),
                                      evaluate=Evaluator(lambda n: scores[n]))})
    assert low["candidate"]["path"] == "flashrsi-variant-r1-01"
    assert low["candidate"]["changed_surface"] == "solver"
    assert low["selection"]["score"] == 0.6
    assert low["selection"]["beats_baseline"] is True

    high = flashrsi.evolve({**call_base,
                            "options": {**OPTIONS, "objective": "maximize"},
                            **services(world, model=Model(lambda n: RUN_SH + "#%d\n" % n),
                                       evaluate=Evaluator(lambda n: scores[n]))})
    assert high["candidate"]["path"] == "flashrsi-variant-r1-00"
    assert high["selection"]["score"] == 1.3


@pytest.mark.parametrize("missing,message", [
    ({"objective": ""}, "will not guess whether lower is better"),
    ({"metric": ""}, "needs the metric to rank on"),
    ({"part_role": ""}, "did not say which"),
    ({"part_role": "prompt"}, "maps onto"),
    ({"population": 1}, "nothing to re-rank"),
])
def test_evolve_refuses_rather_than_guessing(world, tmp_path, missing, message):
    call = {"step": "round/1/change/0", "position": "change", "round": 1,
            "options": {**OPTIONS, **missing}, "inputs": {}, "run_dir": tmp_path,
            **services(world)}
    with pytest.raises(PartEditRefused, match=message):
        flashrsi.evolve(call)


def test_evolve_takes_the_part_by_our_own_role_name_too(world, tmp_path):
    """part_role "solver" names the run's own declared role, not a guess.

    The layer above reads "changed_surface": "solver" and "part": "solver" in
    every lap record and wrote part_role "solver" into the loop it committed
    (v02bfix-a3-20261113b); FlashRSI calls the same part "tool". Refusing that
    at the next lap ended the whole lower run with task_setup_error.
    """
    scores = {"flashrsi-variant-r3-baseline": 1.0, "flashrsi-variant-r3-00": 0.8,
              "flashrsi-variant-r3-01": 0.9, "flashrsi-variant-r3-02": 1.2,
              "flashrsi-variant-r3-03": 1.1}
    call = {"step": "round/3/change/0", "position": "change", "round": 3,
            "options": {**OPTIONS, "part_role": "solver"}, "inputs": {},
            "run_dir": tmp_path,
            **services(world, model=Model(lambda n: RUN_SH + "#%d\n" % n),
                       evaluate=Evaluator(lambda n: scores[n]))}
    out = flashrsi.evolve(call)
    assert out["candidate"]["changed_surface"] == "solver"
    assert out["population"]["part"] == "solver"


def test_evolve_proposes_nothing_without_an_unbilled_level(world, tmp_path):
    evaluator = Evaluator(lambda n: 1.0)
    call = {"step": "round/1/change/0", "position": "change", "round": 1,
            "options": dict(OPTIONS), "inputs": {}, "run_dir": tmp_path,
            **services(world, evaluate=evaluator, levels=("gate",))}
    out = flashrsi.evolve(call)
    assert out["candidate"] is None
    assert out["population"]["performed"] is False
    assert evaluator.calls == [], "evolve probed anyway"


def test_evolve_stages_each_variant_as_the_whole_part(world, tmp_path):
    scores = {"flashrsi-variant-r1-baseline": 1.0, "flashrsi-variant-r1-00": 0.5,
              "flashrsi-variant-r1-01": 0.7, "flashrsi-variant-r1-02": 0.8,
              "flashrsi-variant-r1-03": 0.9}
    call = {"step": "round/1/change/0", "position": "change", "round": 1,
            "options": dict(OPTIONS), "inputs": {}, "run_dir": tmp_path,
            **services(world, model=Model(lambda n: RUN_SH + "#%d\n" % n),
                       evaluate=Evaluator(lambda n: scores[n]))}
    out = flashrsi.evolve(call)
    staged = Path(world["workspace"]) / out["candidate"]["path"]
    assert staged.is_dir()
    assert (staged / "helper.txt").read_text(encoding="utf-8") == HELPER
    assert out["probes"]["measured"] == 4
    assert out["population"]["baseline_score"] == 1.0


def test_evolve_says_so_when_no_probe_returned_its_metric(world, tmp_path):
    """Nothing to re-rank is a stated outcome, not a silent empty selection."""
    call = {"step": "round/1/change/0", "position": "change", "round": 1,
            "options": dict(OPTIONS), "inputs": {}, "run_dir": tmp_path,
            **services(world, model=Model(lambda n: RUN_SH + "#%d\n" % n),
                       evaluate=Evaluator(lambda n: 1.0, metric="something_else"))}
    out = flashrsi.evolve(call)
    assert out["candidate"] is None
    assert out["probes"]["measured"] == 0
    assert "nothing to re-rank" in out["probes"]["reason"]


def test_neither_algorithm_works_without_a_mutable_part(tmp_path):
    declaration = ObjectDeclaration(
        object_id="fixed", kind=ObjectKind.DATA,
        parts=(ObjectPart(name="instances", role=PartRole.DATA,
                          location="instances", mutable=False),))
    root = tmp_path / "data"
    (root / "instances").mkdir(parents=True)
    world = {"root": root, "declaration": declaration,
             "workspace": tmp_path, "ledger": VersionLedger(tmp_path / "versions")}
    call = {"step": "round/1/change/0", "position": "change", "round": 1,
            "options": dict(OPTIONS), "inputs": {"parent": {}},
            "run_dir": tmp_path, **services(world)}
    with pytest.raises(PartEditRefused, match="no mutable part"):
        rsihub.mutate(call)
    with pytest.raises(PartEditRefused, match="no mutable part"):
        flashrsi.evolve(call)


# --------------------------------------------- not resubmitting the same bytes

def test_mutate_asks_again_when_its_proposal_repeats_an_earlier_round(world, tmp_path):
    """The monitor refuses an identical payload resubmitted.

    A model asked a second time from nearly the same prompt answers nearly the
    same thing: on epfl6 round 2 returned round 1's bytes exactly, and the lap
    spent its whole observe and change block -- a model call, an unbilled probe
    and a staged candidate -- to be told so at the gate. So the repeat is
    checked before staging and the model is asked again, once, told what not to
    repeat.
    """
    first = RUN_SH + "# one\n"
    second = RUN_SH + "# two\n"
    answers = [first, first, second]
    model = Model(lambda n: answers[min(n, len(answers)) - 1])
    shared = services(world, model=model)

    base = {"step": "round/1/change/0", "position": "change", "round": 1,
            "options": {"file": "run.sh"},
            "inputs": {"parent": {}, "analysis": {}, "evidence": {}},
            "run_dir": tmp_path}
    one = rsihub.mutate({**base, **shared})
    assert one["mutation"]["model_calls"] == 1
    assert one["mutation"]["asked_again_to_differ"] is False
    assert one["mutation"]["repeats_an_earlier_candidate"] is False

    # Round 2: the model's first answer is round 1's bytes, so it is asked again.
    two = rsihub.mutate({**base, "step": "round/2/change/0", "round": 2, **shared})
    assert two["mutation"]["model_calls"] == 2
    assert two["mutation"]["asked_again_to_differ"] is True
    assert two["mutation"]["repeats_an_earlier_candidate"] is False
    assert two["mutation"]["digest"] != one["mutation"]["digest"]
    # The retry prompt says what not to return.
    assert "do not return it again" in model.prompts[-1]


def test_mutate_states_a_repeat_that_survives_the_retry(world, tmp_path):
    """Knowing and saying beats being told by the gate."""
    same = RUN_SH + "# identical\n"
    shared = services(world, model=Model(same))
    base = {"position": "change", "round": 1, "options": {"file": "run.sh"},
            "inputs": {"parent": {}, "analysis": {}, "evidence": {}},
            "run_dir": tmp_path}
    rsihub.mutate({**base, "step": "round/1/change/0", **shared})
    again = rsihub.mutate({**base, "step": "round/2/change/0", "round": 2, **shared})
    assert again["mutation"]["model_calls"] == 2
    assert again["mutation"]["repeats_an_earlier_candidate"] is True


def test_novelty_compares_what_the_monitor_compares(world, tmp_path):
    """This run's own earlier payloads, which are comparable by construction.

    It used to compare the rewritten file's digest against the version ledger's
    part digests. ``declaration.scan`` digests the **whole part**, so the two
    could never match -- which is how novelty reported a candidate novel that
    the monitor then refused as an identical payload resubmitted.
    """
    same = RUN_SH + "# identical\n"
    shared = services(world, model=Model(same))
    mutate_base = {"position": "change", "round": 1, "options": {"file": "run.sh"},
                   "inputs": {"parent": {}, "analysis": {}, "evidence": {}},
                   "run_dir": tmp_path}
    one = rsihub.mutate({**mutate_base, "step": "round/1/change/0", **shared})
    novel = rsihub.novelty({"step": "round/1/change->experiment/0",
                            "position": "change->experiment", "round": 1,
                            "options": {"file": "run.sh"},
                            "inputs": {"candidate": one["candidate"]},
                            "run_dir": tmp_path, **shared})
    assert novel["novelty"]["novel"] is True
    assert novel["novelty"]["candidates_compared"] == 0

    two = rsihub.mutate({**mutate_base, "step": "round/2/change/0", "round": 2, **shared})
    repeat = rsihub.novelty({"step": "round/2/change->experiment/0",
                             "position": "change->experiment", "round": 2,
                             "options": {"file": "run.sh"},
                             "inputs": {"candidate": two["candidate"]},
                             "run_dir": tmp_path, **shared})
    assert repeat["novelty"]["novel"] is False, "novelty could not see the repeat"
    assert repeat["novelty"]["candidates_compared"] == 1
    # The ledger is counted, not compared, and says so.
    assert repeat["novelty"]["ledger_comparable"] is False


def test_evolve_will_not_select_a_repeat_however_well_it_scores(world, tmp_path):
    """A repeat cannot be submitted, so it cannot be the selection."""
    # Lap 1 stages variant 00; lap 2's model offers it again as the best score.
    # Four variants per lap, and the same four texts offered again in lap 2.
    texts = [RUN_SH + "#a\n", RUN_SH + "#b\n", RUN_SH + "#c\n", RUN_SH + "#d\n"]
    scores = {"flashrsi-variant-r1-baseline": 1.0, "flashrsi-variant-r1-00": 0.2,
              "flashrsi-variant-r1-01": 0.5, "flashrsi-variant-r1-02": 0.8,
              "flashrsi-variant-r1-03": 0.9,
              "flashrsi-variant-r2-baseline": 0.2, "flashrsi-variant-r2-00": 0.2,
              "flashrsi-variant-r2-01": 0.5, "flashrsi-variant-r2-02": 0.8,
              "flashrsi-variant-r2-03": 0.9}
    shared = services(world, model=Model(lambda n: texts[(n - 1) % len(texts)]),
                      evaluate=Evaluator(lambda name: scores[name]))
    call = {"step": "round/1/change/0", "position": "change", "round": 1,
            "options": dict(OPTIONS), "inputs": {}, "run_dir": tmp_path, **shared}
    one = flashrsi.evolve(call)
    assert one["candidate"]["path"] == "flashrsi-variant-r1-00"

    two = flashrsi.evolve({**call, "step": "round/2/change/0", "round": 2})
    # 00 repeats what lap 1 staged, so the best *new* one is taken instead.
    assert two["candidate"]["path"] == "flashrsi-variant-r2-01"
    assert two["selection"]["score"] == 0.5
    assert two["population"]["repeats"] == 1


def test_evolve_says_so_when_every_variant_repeats(world, tmp_path):
    same = RUN_SH + "# identical\n"
    scores = {"flashrsi-variant-r1-baseline": 1.0, "flashrsi-variant-r1-00": 0.2,
              "flashrsi-variant-r1-01": 0.2, "flashrsi-variant-r1-02": 0.2,
              "flashrsi-variant-r1-03": 0.2,
              "flashrsi-variant-r2-baseline": 0.2, "flashrsi-variant-r2-00": 0.2,
              "flashrsi-variant-r2-01": 0.2, "flashrsi-variant-r2-02": 0.2,
              "flashrsi-variant-r2-03": 0.2}
    shared = services(world, model=Model(same),
                      evaluate=Evaluator(lambda name: scores[name]))
    call = {"step": "round/1/change/0", "position": "change", "round": 1,
            "options": dict(OPTIONS), "inputs": {}, "run_dir": tmp_path, **shared}
    one = flashrsi.evolve(call)
    assert one["candidate"] is not None

    two = flashrsi.evolve({**call, "step": "round/2/change/0", "round": 2})
    assert two["candidate"] is None
    assert two["selection"] is None
    assert "every variant repeats" in two["probes"]["reason"]


# ------------------------------------------------- an empty answer is no answer

def test_mutate_refuses_an_empty_answer_without_guessing_its_cause(world, tmp_path):
    """A model that answered nothing must not be staged as a candidate.

    ``complete`` returns the response's text and an empty string is a string,
    so a model that answered nothing arrives as ``""``. On a reasoning model
    that is an exhausted output allowance: ``complete`` sends
    ``max_tokens + reasoning_allowance`` and a driver declaring none spends the
    whole ask on hidden reasoning.

    This is not hypothetical. The first RSIHub run with ``stated`` on its step
    rows recorded ``analysis.text: ""`` and ``mutation.bytes: 0`` with the
    digest of the empty string, and the earlier conclusion -- that the model
    wrote ABC scripts which did not work -- was wrong: it wrote no script at
    all. An empty file scores ``infeasible_score`` on any task, so the failure
    reads as a bad program when there was no program.
    """
    call = {"step": "round/1/change/0", "position": "change", "round": 1,
            "options": {"file": "run.sh"},
            "inputs": {"parent": {}, "analysis": {}, "evidence": {}},
            "run_dir": tmp_path, **services(world, model=Model(""))}
    # This model reports nothing about its reply, so the refusal says the
    # cause is unknown -- it no longer names the reasoning allowance on a
    # guess, which is what misdiagnosed tasr26, where it was declared.
    with pytest.raises(PartEditRefused, match="returned no text") as refusal:
        rsihub.mutate(call)
    assert "not known" in str(refusal.value)
    assert "reasoning_allowance" not in str(refusal.value)
    # Nothing was staged, so no empty candidate is left behind to be scored.
    assert not (Path(world["workspace"]) / rsihub.CANDIDATE_NAME).exists()


def test_evolve_refuses_an_empty_variant(world, tmp_path):
    evaluator = Evaluator(lambda name: 1.0)
    call = {"step": "round/1/change/0", "position": "change", "round": 1,
            "options": dict(OPTIONS), "inputs": {}, "run_dir": tmp_path,
            **services(world, model=Model("   \n  "), evaluate=evaluator)}
    with pytest.raises(PartEditRefused, match="returned no text"):
        flashrsi.evolve(call)
    assert evaluator.calls == [], "a population of empty variants was probed"


def test_whitespace_only_counts_as_empty(world, tmp_path):
    from multivac_rsi.loop_operations.part_edit import require_text

    assert require_text("x", "a thing") == "x"
    with pytest.raises(PartEditRefused, match="no text for a thing"):
        require_text("\n\t  ", "a thing")


def test_both_configs_declare_a_reasoning_allowance():
    """The driver these algorithms call is a reasoning model.

    Stated in configuration, not defaulted in code: whether a model reasons is
    a property of the model a run chose, and ``monitor_driver`` and
    ``judge_provider`` already declare their own.
    """
    import json
    from pathlib import Path as _Path

    root = _Path(__file__).resolve().parents[1]
    for name in ("val_epfl6_rsihub.json", "val_epfl6_flashrsi.json",
                 "val_tasr26_rsihub.json", "val_tasr26_flashrsi.json"):
        doc = json.loads((root / "examples/run_configs" / name).read_text(encoding="utf-8"))
        allowance = doc["loop"]["driver"].get("reasoning_allowance")
        assert isinstance(allowance, int) and allowance > 0, name


def test_rollout_stages_the_whole_parent_even_when_it_is_longer_than_a_prompt(world, tmp_path):
    """A long parent must be measured whole, not with its tail cut off.

    ``read_target`` windows at ``TEXT_WINDOW`` so that a prompt fits its output
    allowance, and ``rollout`` wrote that windowed text into the staged parent.
    The score would then belong to a program missing everything past the
    window while the record called it the parent's. epfl6's ``run.sh`` is 453
    bytes, so this never fired on any run on record -- it was waiting for a
    longer target.
    """
    from multivac_rsi.loop_operations import part_edit

    long_text = RUN_SH + "\n" + "\n".join(
        "# padding line %d" % i for i in range(part_edit.TEXT_WINDOW // 10))
    assert len(long_text) > part_edit.TEXT_WINDOW
    (world["root"] / "solver" / "run.sh").write_text(long_text, encoding="utf-8")
    call = {"step": "round/1/observe/2", "position": "observe", "round": 1,
            "options": {"file": "run.sh"}, "inputs": {"parent": {}},
            "run_dir": tmp_path, **services(world)}

    out = rsihub.rollout(call)

    assert out["evidence"]["performed"] is True
    staged = world["workspace"] / rsihub.PARENT_NAME / "run.sh"
    assert staged.read_text(encoding="utf-8") == long_text
    # And the windowed read is still what a prompt would get.
    windowed, cut = part_edit.read_target(call, world["root"] / "solver", "run.sh")
    assert cut is True and len(windowed) == part_edit.TEXT_WINDOW
