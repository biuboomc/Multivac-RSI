"""Declarative algorithm library adapter for GEPA genetic-Pareto reflective evolution."""
from __future__ import annotations

from types import MappingProxyType
from typing import Any, Mapping

from multivac_rsi.algorithm_library import DeclarativeAlgorithmLibrary, OperationOptionSchema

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


def make_gepa_library() -> DeclarativeAlgorithmLibrary:
    """Declarative adapter for GEPA genetic-Pareto reflective evolution."""
    return DeclarativeAlgorithmLibrary(
        library_id="gepa",
        mode="declarative_operations",
        upstream_package=None,
        operation_schemas=GEPA_OPERATION_SCHEMAS,
        notes="Declarative adapter for GEPA genetic-Pareto reflective evolution.",
        algorithms={
            "gepa": {
                "positions": _gepa_positions(),
                "default_options": {"probe_child": True, "refuse_dominated": False},
            },
            "pareto_reflect": {
                "positions": _gepa_positions(),
                "default_options": {"probe_child": True, "refuse_dominated": True},
            },
        },
    )
