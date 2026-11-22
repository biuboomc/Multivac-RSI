"""AgentVerse adapted: several role-agents cooperating inside one lap.

``examples/algorithm_packages/agentverse_multiagent.json`` is the first
genuinely multi-agent algorithm registered on the platform. The three packages
beside it each have one proposer: ``rsihub_hyperagents.json`` is named after
upstream's co-evolution recipe and has *one* ``mutate`` operation plus a policy
knob, and ``flashrsi_opro.json`` is one coarse ``evolve``. So what is asserted
here is the thing that is new, and only that:

* the **recruiter** decides who is in this round's group, and that decision is
  made on the analyst's evidence rather than fixed in the configuration;
* a role the recruiter left out **abstains** and says so, rather than being
  indistinguishable from a role that silently did nothing;
* each of the four specialists proposes **only inside its own competence**, so
  "four roles" is not four names for the same move set;
* the **critic's** veto decides what the executor may measure, and a revision
  is measured in place of what it rejected;
* the **chair** decides on what the executor measured, under the structure the
  recruiter chose -- horizontal takes the best measurement, vertical gives the
  decision to the designated solver and records it when it cannot;
* the **evaluator** attributes the certified gate outcome to the role that
  authored the candidate, and that attribution is what changes the next
  round's recruitment.

The last test runs the shipped configuration's own structure on a real
:class:`~multivac_rsi.loop_runner.LoopRunner` for two laps, so the hand-offs between
the roles are the platform's rather than this file's. The evaluator is stubbed
the way ``tests/test_adapted_algorithms.py`` stubs it: what is under test is
the control structure, and
``tests/test_algorithm_package_platform_eval.py`` is where the same operators'
scores are shown to come from the broker.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
HARNESS = ROOT / "examples/algorithm_packages"
if str(HARNESS) not in sys.path:
    sys.path.insert(0, str(HARNESS))

from library import abc_recipe as rep  # noqa: E402
from library import agentverse as av  # noqa: E402

from multivac_rsi.eval_levels import (  # noqa: E402
    AccessVolume,
    InvocationLevel,
    Openness,
    ProfilePurpose,
    ScoreGranularity,
)
from multivac_rsi.loop_runner import LoopRunner  # noqa: E402
from multivac_rsi.loop_structure import Position, parse_declared_loop  # noqa: E402

CONFIG = HARNESS / "agentverse_multiagent.json"

#: A parent with a synthesis region, two mapping steps and one polish step, so
#: every role has something it is allowed to touch.
PARENT = ("strash", "dch -f", "if -K 6 -a", "mfs2", "strash", "dch -f", "if -K 6 -a")

CLEAN = {"feedback": "ctrl: 20 LUTs vs best-known 14 (+6), 0.3s",
         "worst_instance": "ctrl", "infeasible": [], "any_slow": False}
SLOW = {**CLEAN, "any_slow": True}
BROKEN = {**CLEAN, "infeasible": ["bar"]}


# --------------------------------------------------------------- the stand-ins
class Row:
    """One per-instance row, with the attribute names the broker's rows have."""

    def __init__(self, name, objective, reference=14.0):
        self.name, self.objective, self.reference = name, float(objective), reference
        self.feasible, self.score, self.seconds, self.note = True, None, 0.4, ""


class Result:
    def __init__(self, score, split, level, billed):
        self.mean_lut_ratio, self.split = float(score), split
        self.level, self.billed = level, bool(billed)
        self.feasible_rate = 1.0
        self.collection, self.purpose = "train" if not billed else "gate", "candidate"
        self.attempt_id = "att-stub"
        self.per_instance = [Row("ctrl", 20), Row("bar", 30, 21.0)]

    def to_dict(self):
        return {"mean_lut_ratio": self.mean_lut_ratio, "split": self.split,
                "level": self.level, "billed": self.billed}


def score_of(pipeline) -> float:
    """A deterministic stand-in objective: polish helps, length costs.

    It is monotone in two things a role can change, so the roles' proposals get
    different numbers and the chair has something to decide between.
    """
    polish = len([c for c in pipeline if c.startswith(("mfs", "lutpack"))])
    return round(1.60 - 0.0100 * polish + 0.0020 * len(pipeline), 6)


class Bench:
    """``bench``, answering from :func:`score_of` and recording every call."""

    def __init__(self, state):
        self.state, self.calls = state, []

    def _pipeline(self, solver_dir):
        for row in self.state["rows"].values():
            if Path(row["solver_dir"]) == Path(solver_dir):
                return list(row["pipeline"])
        raise AssertionError("evaluated a solver nothing staged: %s" % solver_dir)

    def evaluate(self, solver_dir, split, *, level="probe", billed=False, **kw):
        pipeline = self._pipeline(solver_dir)
        self.calls.append({"split": split, "level": level, "billed": bool(billed),
                           "pipeline": pipeline})
        return Result(score_of(pipeline), split, level, billed)

    def split_names(self, split):
        return ["ctrl", "bar"]


def probe_level() -> InvocationLevel:
    return InvocationLevel(
        name="probe",
        openness=Openness(purpose=ProfilePurpose.TRAIN,
                          granularity=ScoreGranularity.PER_TASK),
        access=AccessVolume(billed=False, max_candidates=64),
        receipt_root="probe_evaluation")


class World:
    """The run's handles: a state, a ledger-free row table and a stager."""

    def __init__(self, tmp_path, parent=PARENT):
        self.run_dir = tmp_path
        self.state = {"archive": [], "rows": {}, "parents": [], "staged": None,
                      "credit": {}}
        self.bench = Bench(self.state)
        self.next = 0
        self.recorded = []
        self.baseline = self.stage(pipeline=list(parent), parent=None,
                                   moves=["baseline"], rationale="generation zero",
                                   label="0")
        self.baseline["gate_score"] = score_of(parent)
        self.baseline["probe_score"] = score_of(parent)
        self.baseline["verdict"] = "keep"
        self.baseline["task_set"] = "validation"
        self.state["archive"].append(self.baseline)
        self.state["parents"] = ["0"]

    def stage(self, *, pipeline, parent, moves, rationale, label=None):
        if label is None:
            self.next += 1
            label = str(self.next)
        root = self.run_dir / "candidates" / label
        (root / "solver").mkdir(parents=True, exist_ok=True)
        row = {"genid": label, "parent": parent, "root": root,
               "solver_dir": root / "solver", "pipeline": list(pipeline),
               "moves": list(moves), "rationale": rationale,
               "version_id": "v-" + label, "probe_score": None, "gate_score": None,
               "feasible_rate": None, "task_set": None, "verdict": None,
               "reason": None, "novelty": None, "validation": None}
        self.state["rows"][label] = row
        self.state["staged"] = row
        return row

    def record(self, version_id, result):
        self.recorded.append((version_id, result.level, result.billed))
        row = next(r for r in self.state["rows"].values() if r["version_id"] == version_id)
        if result.billed:
            row["gate_score"] = result.mean_lut_ratio
            row["task_set"] = result.split
        else:
            row["probe_score"] = result.mean_lut_ratio
        row["feasible_rate"] = result.feasible_rate

    def services(self):
        return {"state": self.state, "bench": self.bench,
                "levels": {"probe": probe_level()},
                "splits": {"train": "dev", "gate": "validation", "sealed": "test"},
                "record_result": self.record,
                "stage_candidate": lambda **kw: self.stage(**kw),
                "ledger": None, "declaration": None, "objects": {},
                "config": {}}


def ctx(world, *, options=None, inputs=None, round_=1):
    call = {"step": "round/%d/change/0" % round_, "position": "change",
            "round": round_, "options": dict(options or {}),
            "inputs": dict(inputs or {}), "run_dir": world.run_dir}
    call.update(world.services())
    return call


def roster(group, *, structure="horizontal", solver="", round_=1, forced=()):
    return {"round": round_, "group": list(group), "size": len(group),
            "structure": structure, "solver": solver,
            "reviewers": [r for r in group if r != solver],
            "forced": list(forced), "explorer": "", "credit_seen": {},
            "reason": "built by the test"}


# ------------------------------------------------------- 1. the recruiter
def test_the_recruiter_forces_the_pruner_in_when_the_analyst_reports_pressure(tmp_path):
    """Group composition is a decision, and the evidence is what it is made on.

    The pruner is the only role that shortens the pipeline, so an infeasible or
    a slow instance is the one thing that must change who is in the room: no
    other role can make a timing-out candidate score at all.
    """
    world = World(tmp_path)
    options = {"seed": 7, "min_group": 2, "max_group": 2, "pool": list(av.POOL)}

    for observation, why in ((SLOW, "a slow instance"), (BROKEN, "an infeasible instance")):
        out = av.recruit(ctx(world, options=options,
                             inputs={"observation": observation}, round_=1))
        assert out["roster"]["forced"] == ["pruner"], why
        assert "pruner" in out["roster"]["group"], why

    # With clean evidence the pruner is not forced, and on a round whose
    # rotating explorer slot is not the pruner it is not in the group at all.
    rounds = []
    for index in range(1, len(av.POOL) + 1):
        out = av.recruit(ctx(world, options=options,
                             inputs={"observation": CLEAN}, round_=index))
        assert out["roster"]["forced"] == []
        rounds.append(out["roster"]["group"])
    assert any("pruner" not in group for group in rounds), rounds
    # The explorer slot rotates, so the group is not the same every round.
    assert len({tuple(group) for group in rounds}) > 1, rounds


# -------------------------------------------- 2. an un-recruited role abstains
def test_a_role_the_recruiter_left_out_abstains_instead_of_proposing(tmp_path):
    """A dynamic group over a static structure: the operation still runs, still
    returns its declared output, and says it was not recruited."""
    world = World(tmp_path)
    only = roster(["architect"])
    base = {"parents": ["0"], "observation": CLEAN, "roster": only}
    for role, operator in (("mapper", av.mapper), ("polisher", av.polisher),
                           ("pruner", av.pruner)):
        out = operator(ctx(world, options={"seed": 7}, inputs=base))
        assert set(out) == {"proposal_" + role}, "the declared output is the only one"
        proposal = out["proposal_" + role]
        assert proposal["active"] is False
        assert proposal["pipeline"] == [] and proposal["moves"] == []
        assert "not recruited" in proposal["reason"]

    chosen = av.architect(ctx(world, options={"seed": 7}, inputs=base))
    assert chosen["proposal_architect"]["active"] is True
    assert chosen["proposal_architect"]["pipeline"]


# ------------------------------------- 3. the roles are distinct competences
def test_each_role_proposes_only_inside_its_own_competence(tmp_path):
    """Four roles have to be four move sets, or they are four names.

    Each invariant below is the one thing that role is *for*: the mapper owns
    the mapping steps, the architect owns the pre-mapping region and may not
    touch mapping or polish, the polisher only adds post-mapping work, and the
    pruner is the only role that shortens anything.
    """
    world = World(tmp_path)
    group = roster(list(av.POOL))
    inputs = {"parents": ["0"], "observation": CLEAN, "roster": group}
    maps = [c for c in PARENT if c.startswith("if ")]
    seen = {role: set() for role in av.POOL}

    for round_ in range(1, 25):
        call = ctx(world, options={"seed": 7, "max_len": 20}, inputs=inputs,
                   round_=round_)

        out = av.architect(call)["proposal_architect"]
        assert out["active"] and out["pipeline"]
        assert [c for c in out["pipeline"] if c.startswith("if ")] == maps, \
            "the architect changed a mapping step"
        assert len([c for c in out["pipeline"] if c.startswith(("mfs", "lutpack"))]) \
            == len([c for c in PARENT if c.startswith(("mfs", "lutpack"))]), \
            "the architect changed the polish region"
        seen["architect"].update(out["moves"])

        out = av.mapper(call)["proposal_mapper"]
        assert out["active"] and out["pipeline"]
        assert len([c for c in out["pipeline"] if c.startswith(("mfs", "lutpack"))]) \
            == len([c for c in PARENT if c.startswith(("mfs", "lutpack"))]), \
            "the mapper added or removed a polish step"
        assert len(out["pipeline"]) >= len(PARENT), "the mapper shortened the pipeline"
        seen["mapper"].update(out["moves"])

        out = av.polisher(call)["proposal_polisher"]
        assert out["active"] and out["pipeline"]
        added = _added(PARENT, out["pipeline"])
        assert added, "the polisher proposed nothing new"
        assert all(c.startswith(("mfs", "lutpack")) for c in added), \
            "the polisher added something that is not a polish step: %s" % added
        assert _is_subsequence(PARENT, out["pipeline"]), "the polisher removed a step"
        seen["polisher"].update(out["moves"])

        out = av.pruner(call)["proposal_pruner"]
        assert out["active"] and out["pipeline"]
        assert len(out["pipeline"]) < len(PARENT), "the pruner did not shorten anything"
        assert any(c.startswith("if ") for c in out["pipeline"]), \
            "the pruner removed the mapping step"
        seen["pruner"].update(out["moves"])

    # And each role's move set is its own: no move name is shared.
    for left in av.POOL:
        for right in av.POOL:
            if left != right:
                assert not (seen[left] & seen[right]), (left, right,
                                                        seen[left] & seen[right])


def _added(before, after):
    rest = list(after)
    for command in before:
        if command in rest:
            rest.remove(command)
    return rest


def _is_subsequence(small, large):
    it = iter(large)
    return all(any(command == other for other in it) for command in small)


# -------------------------------------------------- 4. the critic has teeth
def test_the_critics_veto_decides_what_the_executor_may_measure(tmp_path):
    """The veto is applied before anything is measured, which is the whole
    reason the review sits at ``change`` and not at ``change->experiment``."""
    world = World(tmp_path)
    group = roster(["architect", "polisher"])
    twin = list(PARENT) + ["mfs2"]
    # Something in the run has already measured the architect's proposal.
    world.stage(pipeline=twin, parent="0", moves=["earlier"], rationale="earlier",
                label="earlier")
    proposals = {
        "proposal_architect": {"role": "architect", "active": True, "pipeline": twin,
                               "moves": ["architect_insert_synth"], "parent": "0",
                               "unchanged": False, "reason": "insert"},
        "proposal_mapper": av._abstain("mapper", "not recruited this round"),
        "proposal_polisher": {"role": "polisher", "active": True,
                              "pipeline": list(PARENT) + ["lutpack"],
                              "moves": ["polisher_append"], "parent": "0",
                              "unchanged": False, "reason": "append"},
        "proposal_pruner": av._abstain("pruner", "not recruited this round")}
    inputs = {"parents": ["0"], "observation": CLEAN, "roster": group, **proposals}

    reviewed = av.critic(ctx(world, options={"max_len": 20}, inputs=inputs))["critiques"]
    verdicts = {row["role"]: row["verdict"] for row in reviewed["reviews"]}
    assert verdicts == {"architect": "veto", "mapper": "abstained",
                        "polisher": "accept", "pruner": "abstained"}
    objection = next(row for row in reviewed["reviews"] if row["role"] == "architect")
    assert objection["objection"] == "already_measured"

    run = av.executor(ctx(world, options={"level": "probe", "max_execute": 4},
                          inputs={"parents": ["0"], "roster": group,
                                  "critiques": reviewed, **proposals}))["execution"]
    assert run["probes"] == 1
    assert [row["role"] for row in run["results"]] == ["polisher"]
    assert all(call["billed"] is False and call["split"] == "dev"
               for call in world.bench.calls)
    assert twin not in [call["pipeline"] for call in world.bench.calls], \
        "a vetoed proposal was measured anyway"


def test_a_vetoed_proposal_is_measured_only_through_the_reviewers_revision(tmp_path):
    """A rejection that carries a concrete alternative is upstream's "revise and
    try again", and the alternative is what gets measured."""
    world = World(tmp_path)
    group = roster(["mapper"])
    long = list(PARENT) + ["strash", "dch -f", "if -K 6"]
    proposals = {
        "proposal_architect": av._abstain("architect", "not recruited this round"),
        "proposal_mapper": {"role": "mapper", "active": True, "pipeline": long,
                            "moves": ["mapper_second_pass"], "parent": "0",
                            "unchanged": False, "reason": "second pass"},
        "proposal_polisher": av._abstain("polisher", "not recruited this round"),
        "proposal_pruner": av._abstain("pruner", "not recruited this round")}
    # SLOW is the evidence that makes a longer pipeline the wrong move.
    inputs = {"parents": ["0"], "observation": SLOW, "roster": group, **proposals}
    reviewed = av.critic(ctx(world, options={"max_len": 20}, inputs=inputs))["critiques"]
    review = next(row for row in reviewed["reviews"] if row["role"] == "mapper")
    assert review["verdict"] == "veto"
    assert review["objection"] == "lengthens_under_pressure"
    assert review["revision"] and len(review["revision"]) <= len(PARENT)
    assert reviewed["revised"] == ["mapper"]

    run = av.executor(ctx(world, options={"level": "probe", "max_execute": 4},
                          inputs={"parents": ["0"], "roster": group,
                                  "critiques": reviewed, **proposals}))["execution"]
    assert run["probes"] == 1
    measured = world.bench.calls[0]["pipeline"]
    assert measured == list(review["revision"]), measured
    assert measured != long
    assert "critic_revision" in run["results"][0]["moves"]


# ------------------------------------------------- 5. the chair's decision
def _measured(role, score, pipeline=None, feasible_rate=1.0):
    return {"role": role, "pipeline": list(pipeline or PARENT), "moves": [role],
            "origin": "accepted", "executed": True, "genid": "g-" + role,
            "version_id": "v-" + role, "probe_score": score,
            "feasible_rate": feasible_rate}


def test_the_chair_decides_on_what_was_measured_not_on_the_proposal_order(tmp_path):
    """Horizontal aggregation: the best unbilled measurement wins, wherever it
    sits in the queue."""
    world = World(tmp_path)
    group = roster(["architect", "mapper", "polisher"])
    execution = {"level": "probe", "billed": False, "split": "dev", "probes": 3,
                 "parent_probe_score": 1.60, "reason": "three",
                 "results": [_measured("architect", 1.59),
                             _measured("mapper", 1.61),
                             _measured("polisher", 1.55,
                                       list(PARENT) + ["mfs2"])]}
    critiques = {"reviews": [], "accepted": ["architect", "mapper", "polisher"],
                 "vetoed": [], "abstained": [], "revised": [], "consensus": True,
                 "reviewers": group["reviewers"], "structure": "horizontal",
                 "reason": "3 accepted, 0 vetoed (0 with a revision), 1 abstained"}
    out = av.chair(ctx(world, options={"seed": 7},
                       inputs={"parents": ["0"], "roster": group,
                               "critiques": critiques, "execution": execution}))
    assert out["decision"]["chosen"] == "polisher"
    assert out["decision"]["forced"] is False
    assert out["decision"]["beat_parent"] is True
    assert [row["role"] for row in out["decision"]["measured"]] == \
        ["polisher", "architect", "mapper"], "the chair did not rank by measurement"
    assert out["candidate"]["moves"][0] == "by:polisher", \
        "the author is not stamped into the candidate"
    assert out["candidate"]["pipeline"] == list(PARENT) + ["mfs2"]


def test_the_vertical_structure_hands_the_decision_to_the_designated_solver(tmp_path):
    """Upstream's vertical structure is one solver and some reviewers. The
    reviewers gate; they do not outvote."""
    world = World(tmp_path)
    group = roster(["architect", "mapper"], structure="vertical", solver="mapper")
    execution = {"level": "probe", "billed": False, "split": "dev", "probes": 2,
                 "parent_probe_score": 1.60, "reason": "two",
                 "results": [_measured("architect", 1.50), _measured("mapper", 1.58)]}
    critiques = {"reviews": [], "accepted": ["architect", "mapper"], "vetoed": [],
                 "abstained": [], "revised": [], "consensus": True,
                 "reviewers": ["architect"], "structure": "vertical",
                 "reason": "2 accepted, 0 vetoed (0 with a revision), 2 abstained"}
    call = {"parents": ["0"], "roster": group, "critiques": critiques,
            "execution": execution}
    out = av.chair(ctx(world, options={"seed": 7}, inputs=call))
    assert out["decision"]["chosen"] == "mapper", \
        "a reviewer's better measurement took the decision from the solver"
    assert out["decision"]["fallback"] == "none"

    # And when the solver has nothing measured, the chair falls back and says so.
    execution = {**execution, "results": [_measured("architect", 1.50)], "probes": 1}
    out = av.chair(ctx(world, options={"seed": 7},
                       inputs={**call, "execution": execution}))
    assert out["decision"]["chosen"] == "architect"
    assert "solver mapper" in out["decision"]["fallback"]


def test_vertical_mode_drops_a_solver_proposal_the_executor_refuted(tmp_path):
    """The defect round 11 of the seed-23 run found, and the rule that closes it.

    The reviewers' veto is cast before anything is measured, so when measurement
    is what refutes the solver there is nobody left to object. One of twelve
    billed gate attempts went on a candidate the group had already measured as
    infeasible on the whole training split. Measurement now stands in for that
    veto -- and only for that: a solver proposal that is merely worse than a
    reviewer's still wins, which the test above asserts.
    """
    world = World(tmp_path)
    group = roster(["architect", "polisher"], structure="vertical", solver="architect")
    critiques = {"reviews": [], "accepted": ["architect", "polisher"], "vetoed": [],
                 "abstained": [], "revised": [], "consensus": True,
                 "reviewers": ["polisher"], "structure": "vertical",
                 "reason": "2 accepted, 0 vetoed (0 with a revision), 2 abstained"}
    # The shape round 11 actually had: the solver's proposal solved nothing, so
    # it carries the objective's infeasible penalty as its score and a
    # feasible_rate of 0, while a reviewer's beat the parent.
    execution = {"level": "probe", "billed": False, "split": "dev", "probes": 2,
                 "parent_probe_score": 1.728483, "reason": "two",
                 "results": [_measured("architect", 3.0, feasible_rate=0.0),
                             _measured("polisher", 1.728483,
                                       list(PARENT) + ["mfs2"])]}
    out = av.chair(ctx(world, options={"seed": 7},
                       inputs={"parents": ["0"], "roster": group,
                               "critiques": critiques, "execution": execution}))
    decision = out["decision"]
    assert decision["chosen"] == "polisher", \
        "the chair billed a candidate the executor had measured as infeasible"
    assert decision["solver_refuted"] == ["architect"]
    assert "infeasible" in decision["fallback"]
    assert out["candidate"]["moves"][0] == "by:polisher"
    assert out["candidate"]["pipeline"] == list(PARENT) + ["mfs2"]

    # Ranking by score alone cannot tell "did not run" from "expensive", so the
    # rate is what is read: a solver proposal that is feasible but scores *worse*
    # than the infeasible one's penalty still keeps the decision.
    execution = {**execution,
                 "results": [_measured("architect", 2.5, feasible_rate=0.4),
                             _measured("polisher", 1.728483)]}
    out = av.chair(ctx(world, options={"seed": 7},
                       inputs={"parents": ["0"], "roster": group,
                               "critiques": critiques, "execution": execution}))
    assert out["decision"]["chosen"] == "architect", \
        "a partly feasible solver proposal was treated as refuted"
    assert out["decision"]["solver_refuted"] == []
    assert out["decision"]["fallback"] == "none"

    # And when every measured proposal is infeasible there is no reviewer to
    # fall back to either; the chair says so rather than reporting a decision.
    execution = {**execution,
                 "results": [_measured("architect", 3.0, feasible_rate=0.0),
                             _measured("polisher", 3.0, feasible_rate=0.0)]}
    out = av.chair(ctx(world, options={"seed": 7},
                       inputs={"parents": ["0"], "roster": group,
                               "critiques": critiques, "execution": execution}))
    assert "infeasible" in out["decision"]["fallback"]
    assert out["decision"]["solver_refuted"] == ["architect"]


# ---------------------------------------------------- 6. the evaluator's credit
def test_the_evaluator_attributes_the_certified_outcome_to_the_author_role(tmp_path):
    """The feedback that changes recruitment has to be answerable, which is why
    the chair stamps ``by:<role>`` into the candidate's moves."""
    world = World(tmp_path)
    archive = world.state["archive"]
    for genid, role, score in (("1", "polisher", 1.55), ("2", "polisher", 1.54),
                               ("3", "architect", 1.62)):
        row = world.stage(pipeline=list(PARENT) + [genid], parent="0",
                          moves=["by:" + role, role + "_move"],
                          rationale="by " + role, label=genid)
        row["gate_score"] = score
        row["verdict"] = "keep" if score < 1.60 else "discard"
        archive.append(row)
    # A candidate nobody stamped, and one whose parent has no certified score:
    # neither can be attributed, and neither may be guessed at.
    orphan = world.stage(pipeline=list(PARENT) + ["x"], parent="1",
                         moves=["unstamped"], rationale="no author", label="4")
    orphan["gate_score"], orphan["verdict"] = 1.40, "keep"
    archive.append(orphan)

    out = av.evaluate_group(ctx(world, inputs={"gate": {"verdict": "keep",
                                                        "reason": "better"}}))
    per_role = out["role_feedback"]["per_role"]
    assert sorted(per_role) == ["architect", "polisher"], per_role
    assert per_role["polisher"]["n"] == 2 and per_role["polisher"]["kept"] == 2
    assert per_role["polisher"]["mean"] == pytest.approx(
        ((score_of(PARENT) - 1.55) + (score_of(PARENT) - 1.54)) / 2, abs=1e-6)
    assert per_role["architect"]["n"] == 1 and per_role["architect"]["kept"] == 0
    assert per_role["architect"]["mean"] < 0
    assert out["role_feedback"]["leader"] == "polisher"
    # And it is written where the recruiter reads it.
    assert world.state["role_feedback"] == per_role


def test_the_recruiter_follows_the_credit_the_evaluator_wrote(tmp_path):
    """The loop that makes this multi-agent rather than a fan-out: who is in the
    room next round depends on who earned the last certified improvement."""
    world = World(tmp_path)
    options = {"seed": 7, "min_group": 2, "max_group": 2, "pool": list(av.POOL),
               "dominance": 0.004}
    world.state["role_feedback"] = {
        "polisher": {"mean": 0.05, "n": 3, "kept": 3},
        "architect": {"mean": -0.02, "n": 2, "kept": 0}}
    # Round 2's rotating explorer slot is the mapper, so the second seat is the
    # one credit decides, and the leader takes it.
    out = av.recruit(ctx(world, options=options, inputs={"observation": CLEAN},
                         round_=2))["roster"]
    assert "polisher" in out["group"], out
    assert "architect" not in out["group"], out
    assert out["credit_seen"]["polisher"]["n"] == 3
    # One role's credit dominates and has been measured twice, so the decision
    # is made vertically under it.
    assert out["structure"] == "vertical" and out["solver"] == "polisher"


# ------------------------------------ 7. the shipped configuration, end to end
def test_the_shipped_configuration_declares_every_role_as_its_own_operation():
    """Ten roles, nine of them steps of their own. A single operation doing all
    of it would be one agent in a fan-out loop, and the platform could not say
    which role produced what."""
    text = CONFIG.read_text(encoding="utf-8")
    assert "{site:rsi_root}" in text and "{site:user_images}" in text
    config = json.loads(text.replace("{site:rsi_root}", "/x")
                        .replace("{site:user_images}", "reg/x"))
    structure = parse_declared_loop(config["loop"])

    assert structure.is_total, structure.missing_positions()
    assert structure.unproduced_inputs() == ()
    assert structure.free_positions() == ()
    assert structure.depth == 1, "layering is a different mechanism"
    assert not structure.coarse_operations(), \
        "a role that covers another role's position is not a second role"

    names = [op.name for position in structure.operations for op in
             structure.at(position)]
    for role in ("recruit", "architect", "mapper", "polisher", "pruner", "critic",
                 "executor", "chair", "evaluator", "analyst"):
        assert names.count(role) == 1, role
    change = [op.name for op in structure.at(Position.CHANGE)]
    assert change == ["architect", "mapper", "polisher", "pruner", "critic",
                      "executor", "chair"], change
    assert [op.name for op in structure.at(Position.OBSERVE_TO_CHANGE)] == ["recruit"]

    # Every specialist waits on the roster, the critic on every proposal, the
    # executor on the reviews and the chair on the measurements: the cooperation
    # is in the declarations, not inside one call.
    by_name = {op.name: op for position in structure.operations
               for op in structure.at(position)}
    for role in ("architect", "mapper", "polisher", "pruner"):
        assert "roster" in by_name[role].inputs, role
        assert by_name[role].outputs == ("proposal_" + role,), role
    assert set(by_name["critic"].inputs) >= {
        "proposal_" + role for role in ("architect", "mapper", "polisher", "pruner")}
    assert "critiques" in by_name["executor"].inputs
    assert "execution" in by_name["chair"].inputs
    assert by_name["evaluator"].inputs == ("gate",)

    ops = LoopRunner(structure, package_root=CONFIG.parent, run_dir=CONFIG.parent,
                     services={}).operations
    assert len(ops) == 16, sorted(ops)


def test_the_whole_group_cooperates_as_one_lap_through_the_platforms_runner(tmp_path):
    """Two laps of the shipped structure on a real ``LoopRunner``.

    The host half -- staging the chair's candidate, the framework-owned billed
    evaluation and the verdict -- is what ``run_algorithm.py`` does, reduced to
    what these assertions need.
    """
    config = json.loads(CONFIG.read_text(encoding="utf-8")
                        .replace("{site:rsi_root}", "/x")
                        .replace("{site:user_images}", "reg/x"))
    structure = parse_declared_loop(config["loop"])
    world = World(tmp_path)
    laps = []

    def after_step(outcome):
        produced = outcome.outputs
        if "parents" in produced:
            world.state["parents"] = list(produced["parents"])
        candidate = produced.get("candidate")
        if candidate is not None:
            world.stage(pipeline=candidate["pipeline"], parent=candidate["parent"],
                        moves=candidate["moves"], rationale=candidate["rationale"])
        if outcome.operation == "novelty":
            staged = world.state["staged"]
            result = world.bench.evaluate(staged["solver_dir"],
                                          world.services()["splits"]["gate"],
                                          level="gate", billed=True)
            world.record(staged["version_id"], result)
        return None

    runner = LoopRunner(structure, package_root=CONFIG.parent, run_dir=tmp_path,
                        services=world.services(), after_step=after_step)
    carried: dict = {}
    for index in (1, 2):
        lap = runner.lap(index, carried=carried)
        assert not lap.stopped, lap.stopped
        carried = dict(lap.carried)
        staged = world.state["staged"]
        verdict = carried.get("gate") or {}
        staged["verdict"] = verdict.get("verdict") or "discard"
        if staged["genid"] not in {row["genid"] for row in world.state["archive"]}:
            world.state["archive"].append(staged)
        laps.append(lap)

    first = laps[0]
    assert len(first.steps) == 16
    # Each role is credited at its own step, by name.
    by_step = {row.step.id: row.operation for row in first.steps}
    assert by_step["round/1/observe->change/0"] == "recruit"
    assert [by_step["round/1/change/%d" % i] for i in range(7)] == [
        "architect", "mapper", "polisher", "pruner", "critic", "executor", "chair"]
    assert by_step["round/1/experiment->observe/3"] == "evaluator"

    # The roster reached the specialists, and the un-recruited ones abstained.
    roster_out = next(row for row in first.steps if row.operation == "recruit")
    group = roster_out.outputs["roster"]["group"]
    for role in av.POOL:
        proposal = next(row for row in first.steps
                        if row.operation == role).outputs["proposal_" + role]
        if role in group:
            # A recruited role either proposes or declines for a stated reason.
            assert proposal["role"] == role
        else:
            assert proposal["active"] is False
            assert "not recruited" in proposal["reason"]

    # The chair decided on the executor's measurements, and the candidate the
    # host staged is the one the chair chose.
    execution = next(row for row in first.steps
                     if row.operation == "executor").outputs["execution"]
    decision = next(row for row in first.steps
                    if row.operation == "chair").outputs["decision"]
    assert execution["billed"] is False and execution["level"] == "probe"
    if execution["probes"]:
        best = min((row for row in execution["results"] if row["executed"]),
                   key=lambda row: row["probe_score"])
        if decision["structure"] == "horizontal":
            assert decision["chosen"] == best["role"], decision
    assert world.state["archive"][-1]["moves"][0].startswith("by:")

    # Every probe was unbilled and on the training split; the only billed call
    # is the framework-owned gate evaluation.
    billed = [call for call in world.bench.calls if call["billed"]]
    unbilled = [call for call in world.bench.calls if not call["billed"]]
    assert len(billed) == 2, billed
    assert all(call["split"] == "validation" for call in billed)
    assert all(call["split"] == "dev" for call in unbilled)

    # The evaluator's credit landed in the state, and the second lap's recruiter
    # read it: the cross-round channel between two roles is live.
    assert "role_feedback" in carried
    assert world.state["role_feedback"], "the evaluator attributed nothing"
    second = next(row for row in laps[1].steps if row.operation == "recruit")
    assert second.outputs["roster"]["credit_seen"], "the recruiter saw no credit"
    assert any(row["n"] for row in second.outputs["roster"]["credit_seen"].values()), \
        "the recruiter's credit was all empty, so nothing crossed the round boundary"

    # And the archive.jsonl the record operation appends names the author role.
    rows = [json.loads(line) for line in
            (tmp_path / "archive.jsonl").read_text(encoding="utf-8").splitlines()]
    assert rows and all(any(str(move).startswith("by:") for move in row["moves"])
                        for row in rows)
