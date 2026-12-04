"""Declarative algorithm library adapter for RSIHub's 9-stage hill-climbing cycle."""
from __future__ import annotations

from types import MappingProxyType
from typing import Mapping

from multivac_rsi.algorithm_library import DeclarativeAlgorithmLibrary, OperationOptionSchema
from multivac_rsi.loop_structure import Position

RSIHUB_STAGE_POSITIONS: Mapping[str, Position] = MappingProxyType({
    "select": Position.OBSERVE,
    "rollout": Position.OBSERVE,
    "analyze": Position.OBSERVE,
    "mutate": Position.CHANGE,
    "novelty": Position.CHANGE_TO_EXPERIMENT,
    "validate": Position.CHANGE_TO_EXPERIMENT,
    "reflect": Position.EXPERIMENT_TO_OBSERVE,
    "gate": Position.EXPERIMENT_TO_OBSERVE,
    "record": Position.EXPERIMENT_TO_OBSERVE,
})

RSIHUB_OPERATION_SCHEMAS: Mapping[str, OperationOptionSchema] = MappingProxyType({
    "rsihub.select": OperationOptionSchema(accepted_keys=frozenset(), allow_unknown=False),
    "rsihub.analyze": OperationOptionSchema(accepted_keys=frozenset({"file"}), allow_unknown=False),
    "rsihub.rollout": OperationOptionSchema(accepted_keys=frozenset({"file"}), allow_unknown=False),
    "rsihub.mutate": OperationOptionSchema(accepted_keys=frozenset({"file"}), allow_unknown=False),
    "rsihub.novelty": OperationOptionSchema(accepted_keys=frozenset({"file"}), allow_unknown=False),
    "rsihub.validate": OperationOptionSchema(
        accepted_keys=frozenset({"file", "probe_before_gate", "metric", "objective"}),
        allow_unknown=False,
    ),
    "rsihub.reflect": OperationOptionSchema(accepted_keys=frozenset(), allow_unknown=False),
    "rsihub.gate": OperationOptionSchema(accepted_keys=frozenset(), allow_unknown=False),
    "rsihub.record": OperationOptionSchema(accepted_keys=frozenset(), allow_unknown=False),
})


def _rsihub_catalog_entry():
    from multivac_rsi.library_catalog import LibraryEntry

    return LibraryEntry(
        "algorithm",
        "rsihub",
        "simple-agent-lab/EvolveX",
        "staged improvement recipes: pick, rollout, analyze, mutate, assess, reflect, decide",
        status="smoke_verified",
        entrypoint="task-package:package:library:absorb.hillclimb",
        notes=(
            "RSIHub supplies the staged shape the loop positions have to hold: one ABC per "
            "stage (pick, rollout, analyze, mutate, assess, reflect, decide, annotate), a "
            "result dataclass each, and files rather than classes as the normative contract. "
            "Two of its recipes ran on epfl6 on 2026-11-02 as registered plugins of "
            "examples/algorithm_packages/, among five CPU units every one of which reported "
            "Succeeded: hill_climb over 12 rounds moved the gate split 1.577306 to "
            "1.534454 and the sealed test split 1.925573 to 1.886443 at 27 evaluator calls of "
            "which 15 were billed, and hyperagents -- whose mutable surface makes the loop's "
            "own operator policy a second improvement object -- had the best gate score of the "
            "three measured arms (1.577306 to 1.498877) and the worst sealed one (1.925573 to "
            "1.938247), the only arm that ended worse than the baseline on held-out data. "
            "mean_lut_ratio is minimised. Every row is n=1 with no seed repeated, so no "
            "difference between two arms is evidence of an effect and none of this is a "
            "measured comparison between the algorithms; it is smoke-level evidence that the "
            "platform carries an algorithm written against somebody else's shape. What does "
            "hold without a repeat is that the sealed baseline came out at 1.925573 in all "
            "five runs, the number already on record for this task, so the harness measures "
            "the task's own metric rather than a re-implementation of it "
            "(artifacts/algorithm-packages/HANDOFF.md). Twelve operator callables over seven "
            "modules under examples/algorithm_packages/library/ are reached through "
            "plugin_reference's package: directory form rather than living in src/, which is "
            "what the task-package entry point means here. Three things the package had to "
            "invent or work around are the platform's gaps rather than RSIHub's: the operator "
            "call contract itself, because loop_structure.Operation says what a plugin is "
            "named and not what it is called with (examples/algorithm_packages/PROTOCOL.md); "
            "placement, honoured as inline only, because the process placement the loop "
            "structure declares is implemented nowhere while RSIHub runs every operator as a "
            "subprocess so that workspace code is never imported into the framework (which is "
            "why this note does not name that enum member: "
            "tests/test_loop_structure.py requires that only loop_structure.py mentions it, "
            "so that a second reader would be a sign the capability had become real); and "
            "fanout, honoured as 1, "
            "because Step.id has no coordinate for the n-th sibling of a fanned-out operation. "
            "One of the five arms placed the same recipe by "
            "loop_structure.RSIHUB_STAGE_POSITIONS instead of by hand: it succeeded, exit 0, "
            "no warning, and analyze produced an empty feedback in all three rounds, because "
            "that table schedules analyze -- which declares inputs=['rollout'] -- two steps "
            "before rollout produces it, so the mapping table is wrong in a way nothing fails "
            "on"
        ),
    )


def make_rsihub_library() -> DeclarativeAlgorithmLibrary:
    """Declarative adapter for RSIHub's 9-stage hill-climbing cycle."""
    return DeclarativeAlgorithmLibrary(
        library_id="rsihub",
        mode="declarative_operations",
        upstream_package=None,
        stage_mapping=RSIHUB_STAGE_POSITIONS,
        operation_schemas=RSIHUB_OPERATION_SCHEMAS,
        notes="Declarative adapter for RSIHub's 9-stage hill-climbing cycle.",
        algorithms={
            "hill_climb": {
                "stages": {
                    "select": [{"name": "select", "plugin": "rsihub.select", "outputs": ["parent"]}],
                    "analyze": [{
                        "name": "analyze", "plugin": "rsihub.analyze",
                        "inputs": ["parent"], "outputs": ["analysis"],
                    }],
                    "rollout": [{
                        "name": "rollout", "plugin": "rsihub.rollout",
                        "inputs": ["parent"], "outputs": ["evidence"],
                    }],
                    "mutate": [{
                        "name": "mutate", "plugin": "rsihub.mutate",
                        "inputs": ["parent", "analysis", "evidence"],
                        "outputs": ["candidate", "mutation"],
                    }],
                    "novelty": [{
                        "name": "novelty", "plugin": "rsihub.novelty",
                        "inputs": ["candidate"], "outputs": ["novelty"],
                    }],
                    "validate": [{
                        "name": "validate", "plugin": "rsihub.validate",
                        "inputs": ["candidate"], "outputs": ["validation"],
                    }],
                    "reflect": [{
                        "name": "reflect", "plugin": "rsihub.reflect",
                        "inputs": ["gate", "mutation"], "outputs": ["feedback"],
                    }],
                    "gate": [{
                        "name": "gate", "plugin": "rsihub.gate",
                        "inputs": ["gate", "novelty", "validation"], "outputs": ["decision"],
                    }],
                    "record": [{
                        "name": "record", "plugin": "rsihub.record",
                        "inputs": ["gate", "decision"], "outputs": ["verdict"],
                    }],
                },
                "positions": {
                    "observe->change": {
                        "nobody": "No stage in RSIHub sits between observe and change: "
                                  "analyze produces analysis and mutate consumes it directly.",
                    },
                    "experiment": {
                        "framework": "Evaluating the candidate is platform-owned and deposits gate.",
                    },
                },
            },
        },
    )


make_rsihub_library.catalog_entry = _rsihub_catalog_entry
