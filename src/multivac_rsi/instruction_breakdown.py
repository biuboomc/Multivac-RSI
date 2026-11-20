"""A person's instruction, broken down into what the configuration can express.

Somebody says something to the harness in the ordinary way -- "get the LUT-6
mapper below the baseline on the held-out instances, four CPUs, by this
evening". The platform's configuration does not hold sentences. It holds a task
package, a metric and a direction, a budget, and a comparison that decides
whether a candidate is better than what it is measured against. So between the
sentence and the run there has to be a breakdown, and the thing that produces
it is the agent in the harness -- not this module.

This module is the **shape** of that answer, plus the two ends of the seam:
:func:`front_door_prompt`, which hands the agent the instruction together with
the format of the answer, and :func:`read_breakdown`, which reads what the
agent wrote. The agent writes ``.rsi/breakdown.json`` in its own workspace, in
exactly the way it already writes ``.rsi/agent_next.json`` to continue a turn,
so nothing new was invented for it to speak through.

A run started this way is an ordinary run. :meth:`Breakdown.render` produces a
run configuration with nothing in it that records where it came from, and there
is no setting anywhere that means "this run was driven from an instruction".
Removing the sentence from the front leaves the platform exactly as it was.

Nothing here checks that the breakdown is faithful to the instruction
--------------------------------------------------------------------

That is the honest state of step two. It is recorded rather than hidden:
:attr:`Breakdown.faithfulness` has exactly one legal value, ``unchecked``, and
a breakdown claiming otherwise is refused, so every rendered document carries
the admission.

:data:`FAITHFULNESS_UNCHECKED` says what a check would have to compare, and the
reason there is not one yet is not that nobody got round to it. Comparing a
sentence against a configuration requires an independent reading of the
sentence, and that reading is the capability under test; a check written from
the same reading as the breakdown agrees with it by construction. What could be
built without that circularity is narrower and worth naming: the four
comparisons in :data:`FAITHFULNESS_COMPARISONS` are each between the
instruction and one field, and three of them can be put to the person who gave
the instruction rather than to a model.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

from multivac_rsi.evidence_kind import EvidenceKind, coerce as coerce_evidence
from multivac_rsi.human_step import DEFAULT_DEADLINE_S, OPTION_KEYS
from multivac_rsi.loop_structure import (
    LoopStructure,
    Operation,
    Performer,
    Position,
)
from multivac_rsi.write_back import WriteBackTarget, load_targets
from multivac_rsi import legacy_identifiers

SCHEMA_VERSION = "multivac_rsi.instruction_breakdown.v1"

#: Where the agent leaves its breakdown, relative to its workspace.
BREAKDOWN_PATH = ".rsi/breakdown.json"

#: The only legal value of :attr:`Breakdown.faithfulness`.
UNCHECKED = "unchecked"

FAITHFULNESS_UNCHECKED = (
    "Nothing compares this breakdown against the instruction it came from. The "
    "task, the metric and its direction, the budget and what counts as an "
    "improvement are the agent's reading of a sentence, and a wrong reading "
    "produces a run that is internally consistent and answers a different "
    "question.")

#: What a check would have to compare. Named so the gap is specific rather than
#: a general disclaimer, and because three of these do not need a model.
FAITHFULNESS_COMPARISONS: tuple[str, ...] = (
    "the objective: does the metric and its direction measure the thing the "
    "instruction asked to improve, or a proxy for it",
    "the scope: is the task package, and the split the result is taken on, the "
    "material the instruction was about",
    "the budget: is what this run is allowed to spend what the instruction "
    "allowed it to spend",
    "the bar: is 'better' here what the instruction would call better -- "
    "against which reference, by how much, measured on which split",
)

OBJECTIVES: tuple[str, ...] = ("minimize", "maximize")

#: Which performer reports each kind of evidence. A sealed measure is the
#: platform's own and nobody is asked for it, which is why it maps to no step.
EVIDENCE_PERFORMER: Mapping[EvidenceKind, Performer | None] = {
    EvidenceKind.SEALED: None,
    EvidenceKind.AGENT_SET: Performer.AGENT,
    EvidenceKind.REAL_DEPLOYMENT: Performer.HUMAN,
}


class BreakdownError(ValueError):
    """A breakdown the configuration cannot express, or that overclaims."""


@dataclass(frozen=True)
class ImprovementRule:
    """What counts as an improvement, as something that can be evaluated.

    A sentence like "better than the baseline" leaves three things unsaid: than
    *which* baseline, by *how much*, and measured on *what*. The run
    configuration already holds all three -- a reference id, a split, and the
    margin the loop is asked to clear -- so the rule is configuration and
    :meth:`better` is the comparison itself rather than a description of one.
    """

    compared_to: str
    margin: float = 0.0
    split: str = "test"

    def __post_init__(self) -> None:
        if not str(self.compared_to).strip():
            raise BreakdownError(
                "an improvement is better than something; name the reference it is "
                "compared against")
        object.__setattr__(self, "margin", float(self.margin))
        if self.margin < 0:
            raise BreakdownError(
                f"a margin of {self.margin} asks for a result worse than the "
                "reference to count as an improvement")
        if not str(self.split).strip():
            raise BreakdownError("an improvement is measured on a split; name it")

    def better(self, candidate: float, reference: float, *, objective: str) -> bool:
        """Whether *candidate* clears the bar this rule sets.

        The direction comes from the objective rather than from the sign of the
        numbers, because a ratio to minimise and an accuracy to maximise are
        both "higher is the number you want" to a reader and opposite here.
        """
        if str(objective) not in OBJECTIVES:
            raise BreakdownError(f"objective must be one of {OBJECTIVES!r}, not {objective!r}")
        if str(objective) == "minimize":
            return float(candidate) <= float(reference) - self.margin
        return float(candidate) >= float(reference) + self.margin

    def to_dict(self) -> dict[str, Any]:
        return {"compared_to": self.compared_to, "margin": float(self.margin),
                "split": self.split}

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "ImprovementRule":
        unknown = set(raw) - {"compared_to", "margin", "split"}
        if unknown:
            raise BreakdownError("improvement rule states what nothing reads: "
                                 + ", ".join(sorted(unknown)))
        return cls(compared_to=str(raw.get("compared_to") or ""),
                   margin=float(raw.get("margin") or 0.0),
                   split=str(raw.get("split") or "test"))


@dataclass(frozen=True)
class OutsideStep:
    """The position in the cycle where a result comes from outside the platform.

    Declared only when the measure is not the platform's own. It renders to one
    ``Operation`` and the loop structure holds nothing else, which is why a run
    whose measure *is* sealed renders an empty structure -- freedom is the
    absence of operations, so a sealed run is the structure the platform
    already had.
    """

    asks: str
    position: Position = Position.CHANGE_TO_EXPERIMENT
    name: str = "report_from_outside"
    deadline_s: float = DEFAULT_DEADLINE_S
    inputs: tuple[str, ...] = ("candidate",)
    note: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "position", Position(self.position))
        object.__setattr__(self, "inputs", tuple(str(x) for x in self.inputs))
        object.__setattr__(self, "deadline_s", float(self.deadline_s))
        if not str(self.asks).strip():
            raise BreakdownError(
                "an outside step says what is being asked; nobody can act on a "
                "position that states only where it sits")

    def operation(self, *, performer: Performer, metric: str, objective: str,
                  evidence: EvidenceKind) -> Operation:
        options = {"asks": self.asks, "metric": metric, "objective": objective,
                   "evidence_kind": evidence.value, "deadline_s": float(self.deadline_s)}
        if self.note:
            options["note"] = self.note
        unknown = set(options) - set(OPTION_KEYS)
        if unknown:  # pragma: no cover - guards against OPTION_KEYS drifting
            raise BreakdownError("outside step would set options nothing reads: "
                                 + ", ".join(sorted(unknown)))
        return Operation(name=self.name, performer=performer, inputs=self.inputs,
                         options=options, declared_by="agent")

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"asks": self.asks, "position": self.position.value,
                               "name": self.name, "deadline_s": float(self.deadline_s),
                               "inputs": list(self.inputs)}
        if self.note:
            out["note"] = self.note
        return out

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "OutsideStep":
        unknown = set(raw) - {"asks", "position", "name", "deadline_s", "inputs", "note"}
        if unknown:
            raise BreakdownError("outside step states what nothing reads: "
                                 + ", ".join(sorted(unknown)))
        return cls(asks=str(raw.get("asks") or ""),
                   position=Position(str(raw.get("position") or Position.CHANGE_TO_EXPERIMENT.value)),
                   name=str(raw.get("name") or "report_from_outside"),
                   deadline_s=float(raw.get("deadline_s") or DEFAULT_DEADLINE_S),
                   inputs=tuple(raw.get("inputs") or ("candidate",)),
                   note=str(raw.get("note") or ""))


@dataclass(frozen=True)
class Breakdown:
    """One instruction, expressed as the things a run configuration holds."""

    instruction: str
    task_package: str
    metric: str
    objective: str
    counts_as_improvement: ImprovementRule
    budget: Mapping[str, Any] = field(default_factory=dict)
    evidence: EvidenceKind = EvidenceKind.SEALED
    outside_step: OutsideStep | None = None
    write_back: tuple[WriteBackTarget, ...] = ()
    faithfulness: str = UNCHECKED
    note: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "evidence", coerce_evidence(self.evidence))
        object.__setattr__(self, "budget", dict(self.budget or {}))
        object.__setattr__(self, "write_back", tuple(self.write_back))
        if not str(self.instruction).strip():
            raise BreakdownError(
                "a breakdown carries the instruction it came from verbatim; without "
                "it there is nothing a check could ever be written against")
        if not str(self.task_package).strip():
            raise BreakdownError("a breakdown names the task package the run is on")
        if not str(self.metric).strip():
            raise BreakdownError("a breakdown names the metric the objective is in")
        if str(self.objective) not in OBJECTIVES:
            raise BreakdownError(
                f"objective must be one of {OBJECTIVES!r}, not {self.objective!r}")
        if str(self.faithfulness) != UNCHECKED:
            raise BreakdownError(
                f"faithfulness is {UNCHECKED!r} and cannot be set to "
                f"{self.faithfulness!r}: " + FAITHFULNESS_UNCHECKED)
        expected = EVIDENCE_PERFORMER[self.evidence]
        if expected is None and self.outside_step is not None:
            raise BreakdownError(
                "the measure is sealed, so the platform takes it and nobody is "
                "asked for it; a sealed breakdown declares no outside step")
        if expected is not None and self.outside_step is None:
            raise BreakdownError(
                f"the measure is {self.evidence.value}, which means it is reported "
                f"by the {expected.value}, so the position that reports it has to "
                "be declared")

    # ---- what the loop is
    @property
    def performer(self) -> Performer | None:
        """Who reports the result, or None when the platform measures it."""
        return EVIDENCE_PERFORMER[self.evidence]

    def loop_structure(self) -> LoopStructure:
        """The structure this breakdown asks for.

        All-free when the measure is sealed: that is today's behaviour -- the
        Agent drives every operator position, and the breakdown does not add
        operations in order to look busy. ``all_free`` rather than ``empty``
        because this is a statement about who acts, and ``empty`` now means
        only "nothing is declared here".
        """
        if self.outside_step is None:
            return LoopStructure.all_free()
        performer = self.performer
        assert performer is not None  # guaranteed by __post_init__
        operation = self.outside_step.operation(
            performer=performer, metric=self.metric, objective=self.objective,
            evidence=self.evidence)
        # What the step is handed is in hand before the lap begins -- the
        # candidate exists because the change block made it, and no operation
        # here declares it as an output. Saying so is what distinguishes it
        # from a step that consumes evidence nobody has gathered yet.
        return LoopStructure(
            operations={self.outside_step.position: (operation,)},
            available=operation.inputs,
            note=f"the result of this loop is reported by the {performer.value}")

    # ---- what the configuration gets
    def render(self, base: Mapping[str, Any]) -> dict[str, Any]:
        """A run configuration: *base* with this breakdown's answers merged in.

        Only fields the loader already accepts are touched, and nothing is
        added that says the configuration was rendered rather than written.
        """
        if not isinstance(base, Mapping):
            raise BreakdownError("a run configuration is a JSON object")
        out = json.loads(json.dumps(base))  # a deep copy through plain JSON
        out["package"] = self.task_package
        options = out.setdefault("task_setup", {}).setdefault("options", {})
        metric = options.setdefault("evaluation", {}).setdefault("options", {}) \
                        .setdefault("metric", {})
        metric["id"] = self.metric
        metric["objective"] = self.objective
        final = options.setdefault("final", {})
        final.setdefault("target", {})["split"] = self.counts_as_improvement.split
        candidates = list(final.get("candidates") or ())
        if self.counts_as_improvement.compared_to not in candidates:
            final["candidates"] = candidates + [self.counts_as_improvement.compared_to]
        if self.budget:
            options.setdefault("overrides", {}).setdefault("budget", {}).update(self.budget)
        return out

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION, "instruction": self.instruction,
            "task_package": self.task_package, "metric": self.metric,
            "objective": self.objective,
            "counts_as_improvement": self.counts_as_improvement.to_dict(),
            "budget": dict(self.budget), "evidence_kind": self.evidence.value,
            "faithfulness": self.faithfulness,
            "faithfulness_note": FAITHFULNESS_UNCHECKED,
            "loop_structure": self.loop_structure().to_dict()}
        if self.outside_step is not None:
            out["outside_step"] = self.outside_step.to_dict()
        if self.write_back:
            out["write_back"] = [t.to_dict() for t in self.write_back]
        if self.note:
            out["note"] = self.note
        return out

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any], *, declared_by: str = "agent") -> "Breakdown":
        if not isinstance(raw, Mapping):
            raise BreakdownError("a breakdown is a JSON object")
        known = {"schema_version", "instruction", "task_package", "metric", "objective",
                 "counts_as_improvement", "budget", "evidence_kind", "outside_step",
                 "write_back", "faithfulness", "faithfulness_note", "loop_structure",
                 "note"}
        unknown = set(raw) - known
        if unknown:
            raise BreakdownError("breakdown states what nothing reads: "
                                 + ", ".join(sorted(unknown)))
        version = raw.get("schema_version")
        if version is not None and legacy_identifiers.current(str(version)) != SCHEMA_VERSION:
            raise BreakdownError(f"unsupported breakdown schema_version: {version!r}")
        rule = raw.get("counts_as_improvement")
        if not isinstance(rule, Mapping):
            raise BreakdownError(
                "a breakdown says what counts as an improvement; a run that cannot "
                "tell better from different has nothing to stop on")
        outside = raw.get("outside_step")
        return cls(instruction=str(raw.get("instruction") or ""),
                   task_package=str(raw.get("task_package") or ""),
                   metric=str(raw.get("metric") or ""),
                   objective=str(raw.get("objective") or ""),
                   counts_as_improvement=ImprovementRule.from_dict(rule),
                   budget=dict(raw.get("budget") or {}),
                   evidence=coerce_evidence(raw.get("evidence_kind") or "sealed"),
                   outside_step=(OutsideStep.from_dict(outside) if outside else None),
                   write_back=load_targets(raw.get("write_back"), declared_by=declared_by),
                   faithfulness=str(raw.get("faithfulness") or UNCHECKED),
                   note=str(raw.get("note") or ""))


# ------------------------------------------------------------- the dsh seam
BREAKDOWN_PROTOCOL = """\
When you have understood the instruction, write your breakdown of it to
{path} in the workspace, as a JSON object with these keys:

  instruction            the instruction you were given, verbatim
  task_package           path to the task package the run is on
  metric                 the metric id the objective is measured in
  objective              "minimize" or "maximize"
  counts_as_improvement  {{"compared_to": <reference id>, "margin": <number>,
                         "split": <split name>}}
  budget                 what the run may spend, e.g. {{"max_cpu_per_lease": 4}}
  evidence_kind          "sealed" when the platform measures the result,
                         "agent_set" when you define the measure, or
                         "real_deployment" when it is deployed outside the
                         platform and the result is reported back
  outside_step           required unless evidence_kind is "sealed":
                         {{"asks": <what the reporter must do>, "position":
                         <loop position>, "deadline_s": <how long to wait>}}
  write_back             optional: where the product goes, keyed by object id,
                         e.g. {{"<object>": {{"destination": <path>,
                         "parts": [<part>]}}}}

Nothing checks this breakdown against the instruction. If the instruction does
not settle one of these, say so in "note" rather than choosing for the person.
"""


def front_door_prompt(instruction: str, *,
                      task_packages: Sequence[str] = (),
                      path: str = BREAKDOWN_PATH) -> str:
    """The turn prompt: the person's instruction, plus the format of the answer.

    The instruction is passed through unchanged and first. What follows is the
    protocol and nothing else -- no research advice, no suggested objective -- so
    that whatever the agent decides is the agent's reading of what the person
    said rather than of what the platform hinted at.
    """
    if not str(instruction).strip():
        raise BreakdownError("there is no instruction to break down")
    parts = [str(instruction).rstrip(), "", BREAKDOWN_PROTOCOL.format(path=path)]
    if task_packages:
        parts.append("Task packages available on this deployment:\n"
                     + "\n".join(f"  {p}" for p in task_packages))
    return "\n".join(parts)


def read_breakdown(workdir: str | Path, *, path: str = BREAKDOWN_PATH,
                   declared_by: str = "agent") -> Breakdown:
    """Read the breakdown the agent wrote in its workspace.

    What comes back is **the agent's document**, parsed and bounds-checked and
    nothing more. Every refusal in this module is about a breakdown the
    configuration cannot express; none of them is about whether the breakdown is
    the right reading of the instruction, and no refusal here should be mistaken
    for the check that does not exist.
    """
    target = Path(workdir) / path
    if not target.is_file():
        raise BreakdownError(f"the agent wrote no breakdown at {target}")
    try:
        raw = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise BreakdownError(f"the breakdown at {target} is not readable JSON: {exc}") from exc
    return Breakdown.from_dict(raw, declared_by=declared_by)


def write_breakdown(workdir: str | Path, breakdown: Breakdown, *,
                    path: str = BREAKDOWN_PATH) -> Path:
    """Write a breakdown where :func:`read_breakdown` looks for it.

    For the agent's own use through the platform's Python API, and for tests.
    The ordinary producer is the agent writing the file itself.
    """
    target = Path(workdir) / path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(breakdown.to_dict(), indent=2, ensure_ascii=False) + "\n",
                      encoding="utf-8")
    return target


__all__ = [
    "BREAKDOWN_PATH",
    "BREAKDOWN_PROTOCOL",
    "Breakdown",
    "BreakdownError",
    "EVIDENCE_PERFORMER",
    "FAITHFULNESS_COMPARISONS",
    "FAITHFULNESS_UNCHECKED",
    "ImprovementRule",
    "OBJECTIVES",
    "OutsideStep",
    "SCHEMA_VERSION",
    "UNCHECKED",
    "front_door_prompt",
    "read_breakdown",
    "write_breakdown",
]
