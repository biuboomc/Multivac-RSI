"""Declarative standalone algorithm adapter for GEPA genetic-Pareto reflective evolution."""
from __future__ import annotations

from types import MappingProxyType
from typing import Any, Mapping

from multivac_rsi.algorithm_library import DeclarativeStandaloneAlgorithm, OperationOptionSchema

GEPA_OPERATION_SCHEMAS: Mapping[str, OperationOptionSchema] = MappingProxyType({
    "gepa.pareto_select": OperationOptionSchema(
        accepted_keys=frozenset({"file", "metric", "objective", "instance_objective"}),
        required_keys=frozenset({"metric", "objective", "instance_objective"}),
        allow_unknown=False,
    ),
    "gepa.rollout": OperationOptionSchema(
        accepted_keys=frozenset({"file", "metric", "objective", "instance_objective"}),
        required_keys=frozenset({"metric", "objective", "instance_objective"}),
        allow_unknown=False,
    ),
    "gepa.reflect_mutate": OperationOptionSchema(
        accepted_keys=frozenset({"file", "metric", "objective", "instance_objective"}),
        required_keys=frozenset({"metric", "objective", "instance_objective"}),
        allow_unknown=False,
    ),
    "gepa.accept_child": OperationOptionSchema(
        accepted_keys=frozenset({
            "file", "metric", "objective", "instance_objective", "probe_child", "refuse_dominated",
        }),
        required_keys=frozenset({"metric", "objective", "instance_objective"}),
        allow_unknown=False,
    ),
    "gepa.pool_update": OperationOptionSchema(
        accepted_keys=frozenset({"file", "metric", "objective", "instance_objective"}),
        required_keys=frozenset({"metric", "objective", "instance_objective"}),
        allow_unknown=False,
    ),
})


def _gepa_catalog_entry():
    from multivac_rsi.library_catalog import LibraryEntry

    return LibraryEntry(
        "algorithm",
        "gepa",
        "gepa-ai/gepa",
        "standalone genetic-Pareto reflective evolution algorithm (5 loop operations)",
        status="implemented",
        entrypoint="registered:multivac_rsi.algorithms:gepa",
        notes=(
            "Standalone single-algorithm plugin registered under multivac_rsi.algorithms "
            "(distinct from multi-algorithm frameworks under multivac_rsi.algorithm_libraries). "
            "Orchestrates five registered loop operations in multivac_rsi.loop_operations: "
            "gepa.pareto_select, gepa.rollout, gepa.reflect_mutate, gepa.accept_child, "
            "and gepa.pool_update."
        ),
    )


def _gepa_positions() -> dict[str, Any]:
    return {
        "observe": [
            {
                "name": "pareto_select",
                "plugin": "gepa.pareto_select",
                "outputs": ["parent", "frontier"],
            },
            {
                "name": "rollout",
                "plugin": "gepa.rollout",
                "inputs": ["parent"],
                "outputs": ["evidence"],
            },
        ],
        "observe->change": {
            "nobody": "GEPA minibatch sampling has no separate platform split subset; rollout measures the probe split.",
        },
        "change": [{
            "name": "reflect_mutate",
            "plugin": "gepa.reflect_mutate",
            "inputs": ["parent", "evidence"],
            "outputs": ["candidate", "mutation"],
        }],
        "change->experiment": [{
            "name": "accept_child",
            "plugin": "gepa.accept_child",
            "inputs": ["candidate", "evidence"],
            "outputs": ["validation"],
        }],
        "experiment": {
            "framework": "Platform-owned gate evaluation deposits gate for pool_update.",
        },
        "experiment->observe": [{
            "name": "pool_update",
            "plugin": "gepa.pool_update",
            "inputs": ["gate", "candidate", "mutation", "validation"],
            "outputs": ["pool", "verdict"],
        }],
    }


def make_gepa_algorithm() -> DeclarativeStandaloneAlgorithm:
    """Standalone declarative adapter for GEPA genetic-Pareto reflective evolution."""
    return DeclarativeStandaloneAlgorithm(
        algorithm_id="gepa",
        positions=_gepa_positions(),
        operation_schemas=GEPA_OPERATION_SCHEMAS,
        default_options={"probe_child": True, "refuse_dominated": False},
        mode="declarative_operations",
        upstream_package=None,
        notes="Standalone declarative adapter for GEPA genetic-Pareto reflective evolution.",
    )


make_gepa_algorithm.catalog_entry = _gepa_catalog_entry
