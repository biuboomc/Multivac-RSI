"""Declarative and dynamic upstream algorithm library adapters for RSIHub."""
from __future__ import annotations

from collections.abc import Mapping
import math
from types import MappingProxyType
from typing import Any

from multivac_rsi.algorithm_library import (
    AlgorithmLibraryCapabilities,
    AlgorithmLibraryError,
    CompiledAlgorithmLoop,
    DeclarativeAlgorithmLibrary,
    OperationOptionSchema,
    _build_structure_from_template,
    validate_position_overrides,
)
from multivac_rsi.loop_structure import Position
from multivac_rsi_algo_rsihub.eval_bridge import (
    OBJECTIVES,
    ProbeSession,
    resolve_probe_levels,
)
from multivac_rsi_algo_rsihub.recipe_discovery import (
    UPSTREAM_ROOT_ENV,
    discover_upstream_recipes,
)
from multivac_rsi_algo_rsihub.snapshot_bridge import build_initial_snapshot
from multivac_rsi_algo_rsihub.stage_runner import run_recipe_lap
from multivac_rsi_algo_rsihub.worker_bridge import make_platform_worker

UPSTREAM_LIBRARY_ID = "rsihub-upstream"
UPSTREAM_PACKAGE = "evolve"
OP_PREFIX = "rsihub_upstream."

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

RSIHUB_UPSTREAM_OP_SCHEMA = OperationOptionSchema(
    accepted_keys=frozenset(
        {
            "file",
            "metric",
            "objective",
            "instance_objective",
            "part_role",
            "level",
            "probe_level",
            "train_level",
            "dev_level",
            "dev_fraction",
            "surface_rules",
            "recipe_config",
            "algorithm_config",
            "score_transform",
            "max_probe_evaluations",
            "max_model_calls",
            "max_edit_turns",
            "max_edited_files",
            "max_edit_bytes",
            "max_tokens",
            "max_context_chars",
            "staged",
        }
    ),
    required_keys=frozenset(),
    allow_unknown=False,
)

_FORBIDDEN_CONFIG_KEYS = frozenset(
    {
        "working_dir",
        "output_dir",
        "workspace",
        "checkout",
        "run_dir",
        "target",
        "worker",
        "benchmark",
        "evaluator",
        "script",
        "operator",
    }
)


def _opt_int(
    opts: Mapping[str, Any],
    name: str,
    default: int,
    *,
    min_value: int,
) -> int:
    raw = opts.get(name)
    if raw is None:
        return default
    if isinstance(raw, bool) or isinstance(raw, float) or not isinstance(raw, int):
        raise AlgorithmLibraryError(f"options.{name} must be an integer, got {raw!r}")
    if raw < min_value:
        raise AlgorithmLibraryError(f"options.{name} must be >= {min_value}, got {raw!r}")
    return raw


def _opt_float(
    opts: Mapping[str, Any],
    name: str,
    default: float,
    *,
    gt: float | None = None,
    lt: float | None = None,
) -> float:
    raw = opts.get(name)
    if raw is None:
        return default
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise AlgorithmLibraryError(f"options.{name} must be a finite number, got {raw!r}")
    val = float(raw)
    if not math.isfinite(val):
        raise AlgorithmLibraryError(f"options.{name} must be finite, got {raw!r}")
    if gt is not None and not (val > gt):
        raise AlgorithmLibraryError(f"options.{name} must be > {gt}, got {raw!r}")
    if lt is not None and not (val < lt):
        raise AlgorithmLibraryError(f"options.{name} must be < {lt}, got {raw!r}")
    return val


def _sanitize_json_primitive(value: Any, *, path: str) -> Any:
    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise AlgorithmLibraryError(f"{path} must be a finite float, got {value!r}")
        return value
    if isinstance(value, list):
        return [
            _sanitize_json_primitive(item, path=f"{path}[{idx}]")
            for idx, item in enumerate(value)
        ]
    if isinstance(value, Mapping):
        out: dict[str, Any] = {}
        for k, v in value.items():
            if not isinstance(k, str):
                raise AlgorithmLibraryError(
                    f"{path} keys must be strings, got {type(k).__name__}"
                )
            if not k or k.startswith("_") or k.strip().lower() in _FORBIDDEN_CONFIG_KEYS:
                raise AlgorithmLibraryError(f"{path} contains forbidden/reserved key {k!r}")
            out[k] = _sanitize_json_primitive(v, path=f"{path}.{k}")
        return out
    raise AlgorithmLibraryError(
        f"{path} must contain only JSON primitives "
        f"(None, bool, int, finite float, str, list, dict), got {type(value).__name__}"
    )


def _validate_recipe_config(opts: Mapping[str, Any]) -> dict[str, Any]:
    merged: dict[str, Any] = {}
    for key in ("algorithm_config", "recipe_config"):
        raw = opts.get(key)
        if raw is None:
            continue
        if not isinstance(raw, Mapping):
            raise AlgorithmLibraryError(f"options.{key} must be a mapping")
        cleaned = _sanitize_json_primitive(raw, path=f"options.{key}")
        merged.update(cleaned)
    return merged


def _make_bridged_operation(recipe_name: str, compiled_options: Mapping[str, Any]):
    """Build the bridged OperationCall callable for rsihub_upstream.<recipe_name>."""

    def _run_recipe(call: Mapping[str, Any]) -> dict[str, Any]:
        available, _version, discovered = discover_upstream_recipes()
        if not available or recipe_name not in discovered:
            raise AlgorithmLibraryError(
                f"upstream RSIHub recipe {recipe_name!r} is unavailable"
            )
        recipe = discovered[recipe_name]

        merged_opts = {**dict(compiled_options), **dict(call.get("options") or {})}
        unknown_opts = sorted(set(merged_opts) - RSIHUB_UPSTREAM_OP_SCHEMA.accepted_keys)
        if unknown_opts:
            raise AlgorithmLibraryError(
                f"unsupported option(s) for {recipe_name}: {', '.join(unknown_opts)}"
            )

        metric = str(merged_opts.get("metric") or "").strip()
        objective = str(merged_opts.get("objective") or "").strip().lower()
        if not metric:
            raise AlgorithmLibraryError("options.metric must be set for upstream RSIHub evolution")
        if objective not in OBJECTIVES:
            raise AlgorithmLibraryError(
                f"options.objective must be 'minimize' or 'maximize', got {objective!r}"
            )

        score_transform = merged_opts.get("score_transform")
        dev_fraction = _opt_float(merged_opts, "dev_fraction", 0.25, gt=0.0, lt=1.0)
        max_probe_evals = _opt_int(merged_opts, "max_probe_evaluations", 64, min_value=1)
        max_model_calls = _opt_int(merged_opts, "max_model_calls", 64, min_value=1)
        max_edit_turns = _opt_int(merged_opts, "max_edit_turns", 4, min_value=1)
        max_edited_files = _opt_int(merged_opts, "max_edited_files", 16, min_value=0)
        max_edit_bytes = _opt_int(merged_opts, "max_edit_bytes", 512_000, min_value=0)
        max_tokens = _opt_int(merged_opts, "max_tokens", 4096, min_value=1)
        max_context_chars = _opt_int(merged_opts, "max_context_chars", 32_000, min_value=0)
        recipe_cfg = _validate_recipe_config(merged_opts)

        # Validate unbilled level(s) strictly BEFORE probing or calling evaluate().
        train_level, dev_level = resolve_probe_levels(call, merged_opts)

        _decl, part, source, baseline_snapshot, target_file = build_initial_snapshot(
            call, merged_opts
        )

        session = ProbeSession(
            call=call,
            recipe_name=recipe_name,
            part=part,
            source=source,
            metric=metric,
            objective=objective,
            score_transform=score_transform,
            train_level=train_level,
            dev_level=dev_level,
            max_probe_evaluations=max_probe_evals,
        )
        services_map = call.get("services") if isinstance(call.get("services"), Mapping) else {}
        coding_agent_executor = (
            services_map.get("coding_agent_executor")
            if services_map.get("coding_agent_executor") is not None
            else call.get("coding_agent_executor")
        )
        worker = make_platform_worker(
            model=call["model"],
            recipe_name=recipe_name,
            max_model_calls=max_model_calls,
            max_edit_turns=max_edit_turns,
            max_edited_files=max_edited_files,
            max_edit_bytes=max_edit_bytes,
            max_tokens=max_tokens,
            max_context_chars=max_context_chars,
            coding_agent_executor=coding_agent_executor,
            writable_predicate=baseline_snapshot.writable,
            readable_predicate=baseline_snapshot.readable,
        )

        return run_recipe_lap(
            call=call,
            recipe=recipe,
            part=part,
            source=source,
            baseline_snapshot=baseline_snapshot,
            target_file=target_file,
            session=session,
            worker=worker,
            dev_fraction=dev_fraction,
            recipe_config=recipe_cfg,
        )

    return _run_recipe



def _make_staged_operations(
    recipe_name: str,
    compiled_options: Mapping[str, Any],
) -> dict[str, Any]:
    """Build 6-position decomposed stage ops for rsihub_upstream.<recipe_name>."""
    base_prefix = f"{OP_PREFIX}{recipe_name}"
    evolve_fn = _make_bridged_operation(recipe_name, compiled_options)
    state_key = f"rsihub_upstream_staged:{recipe_name}"

    def _observe(call: Mapping[str, Any]) -> dict[str, Any]:
        merged_opts = {**dict(compiled_options), **dict(call.get("options") or {})}
        train_level, dev_level = resolve_probe_levels(call, merged_opts)
        _decl, part, _source, baseline_snapshot, target_file = build_initial_snapshot(
            call, merged_opts
        )
        state = call.get("state")
        history = list(state.get(state_key, {}).get("history", [])) if isinstance(state, dict) else []
        population = {
            "performed": True,
            "recipe": recipe_name,
            "part": part.name,
            "part_role": part.role.value,
            "target_file": target_file,
            "level": train_level,
            "dev_level": dev_level,
            "baseline_snapshot_id": str(baseline_snapshot.id),
            "prior_laps": len(history),
            "last_verdict": history[-1] if history else None,
        }
        if isinstance(state, dict):
            slot = dict(state.get(state_key) or {})
            slot["last_observe"] = population
            state[state_key] = slot
        return {"population": population}

    def _change(call: Mapping[str, Any]) -> dict[str, Any]:
        out = evolve_fn(call)
        return {
            "candidate": out.get("candidate"),
            "probes": out.get("probes"),
            "selection": out.get("selection"),
        }

    def _validate(call: Mapping[str, Any]) -> dict[str, Any]:
        inputs = call.get("inputs") if isinstance(call.get("inputs"), Mapping) else {}
        candidate = inputs.get("candidate")
        selection = inputs.get("selection") if isinstance(inputs.get("selection"), Mapping) else {}
        accepted = candidate is not None and bool(selection.get("accepted", True))
        repeats = bool(selection.get("repeats_earlier", False))
        beats = selection.get("beats_baseline")
        passed = bool(accepted and not repeats)
        return {
            "validation": {
                "passed": passed,
                "has_candidate": candidate is not None,
                "repeats_earlier": repeats,
                "beats_baseline": beats,
                "recipe": recipe_name,
            }
        }

    def _reflect(call: Mapping[str, Any]) -> dict[str, Any]:
        inputs = call.get("inputs") if isinstance(call.get("inputs"), Mapping) else {}
        gate = inputs.get("gate")
        selection = inputs.get("selection") if isinstance(inputs.get("selection"), Mapping) else {}
        validation = inputs.get("validation") if isinstance(inputs.get("validation"), Mapping) else {}
        verdict = {
            "recipe": recipe_name,
            "gate": gate,
            "validation_passed": bool(validation.get("passed", False)),
            "candidate_digest": selection.get("candidate_digest"),
            "beats_baseline": selection.get("beats_baseline"),
        }
        state = call.get("state")
        if isinstance(state, dict):
            slot = dict(state.get(state_key) or {})
            history = list(slot.get("history") or [])
            history.append(verdict)
            slot["history"] = history[-32:]
            state[state_key] = slot
        return {"verdict": verdict}

    return {
        f"{base_prefix}.observe": _observe,
        f"{base_prefix}.change": _change,
        f"{base_prefix}.validate": _validate,
        f"{base_prefix}.reflect": _reflect,
    }


class RsiHubUpstreamLibrary:
    """AlgorithmLibraryAdapter exposing all dynamically discovered upstream RSIHub recipes."""

    library_id: str

    def __init__(self) -> None:
        self.library_id = UPSTREAM_LIBRARY_ID

    def capabilities(self) -> AlgorithmLibraryCapabilities:
        available, version, discovered = discover_upstream_recipes()
        if not available:
            return AlgorithmLibraryCapabilities(
                library_id=self.library_id,
                mode="upstream_bridge",
                upstream_package=UPSTREAM_PACKAGE,
                upstream_available=False,
                upstream_version=None,
                stage_mapping={},
                operation_schemas={},
                supported_algorithms=(),
                notes=(
                    "External bridge for upstream simple-agent-lab/RSIHub "
                    f"(neither {UPSTREAM_ROOT_ENV} nor upstream package {UPSTREAM_PACKAGE!r} available)."
                ),
            )
        algos = tuple(discovered.keys())
        schemas = {f"{OP_PREFIX}{algo}": RSIHUB_UPSTREAM_OP_SCHEMA for algo in algos}
        return AlgorithmLibraryCapabilities(
            library_id=self.library_id,
            mode="upstream_bridge",
            upstream_package=UPSTREAM_PACKAGE,
            upstream_available=True,
            upstream_version=version,
            stage_mapping=RSIHUB_STAGE_POSITIONS,
            operation_schemas=schemas,
            supported_algorithms=algos,
            notes="External bridge for upstream simple-agent-lab/RSIHub recipes.",
        )

    def list_algorithms(self) -> tuple[str, ...]:
        available, _version, discovered = discover_upstream_recipes()
        if not available:
            return ()
        return tuple(discovered.keys())

    def compile_loop(
        self,
        algorithm: str,
        *,
        options: Mapping[str, Any] = MappingProxyType({}),
        position_overrides: Mapping[str, Any] = MappingProxyType({}),
    ) -> CompiledAlgorithmLoop:
        available, version, discovered = discover_upstream_recipes()
        if not available:
            raise AlgorithmLibraryError(
                f"algorithm library {self.library_id!r} requires upstream RSIHub "
                f"({UPSTREAM_ROOT_ENV} or installed package {UPSTREAM_PACKAGE!r}), "
                "which is not available"
            )
        recipe_name = str(algorithm or "").strip()
        if recipe_name not in discovered:
            raise AlgorithmLibraryError(
                f"upstream library {self.library_id!r} has no recipe {recipe_name!r}; "
                f"available: {', '.join(discovered) or 'none'}"
            )
        recipe = discovered[recipe_name]

        opts = dict(options or {})
        unknown_opts = sorted(set(opts) - RSIHUB_UPSTREAM_OP_SCHEMA.accepted_keys)
        if unknown_opts:
            raise AlgorithmLibraryError(
                f"unsupported option(s) for {OP_PREFIX}{recipe_name}: {', '.join(unknown_opts)}"
            )
        overrides = dict(position_overrides or {})
        if overrides:
            validate_position_overrides(overrides)

        staged_raw = opts.get("staged", False)
        if not isinstance(staged_raw, bool):
            raise AlgorithmLibraryError(f"options.staged must be a boolean, got {staged_raw!r}")
        staged = bool(staged_raw)

        op_plugin = f"{OP_PREFIX}{recipe_name}"
        req_gran = (
            "per_task"
            if (
                recipe.stage_operators.get("select") == "pareto"
                or recipe.stage_operators.get("validate") == "minibatch_improvement"
            )
            else "aggregate"
        )
        if staged:
            staged_ops = _make_staged_operations(recipe_name, opts)
            schemas = {name: RSIHUB_UPSTREAM_OP_SCHEMA for name in staged_ops}
            template = {
                "positions": {
                    "observe": [
                        {
                            "name": "observe",
                            "plugin": f"{op_plugin}.observe",
                            "outputs": ["population"],
                        }
                    ],
                    "observe->change": {
                        "nobody": "open strategy handoff between observe and change; override with an agent or op",
                    },
                    "change": [
                        {
                            "name": "change",
                            "plugin": f"{op_plugin}.change",
                            "inputs": ["population"],
                            "outputs": ["candidate", "probes", "selection"],
                        }
                    ],
                    "change->experiment": [
                        {
                            "name": "validate",
                            "plugin": f"{op_plugin}.validate",
                            "inputs": ["candidate", "selection"],
                            "outputs": ["validation"],
                        }
                    ],
                    "experiment": {
                        "framework": "Platform-owned gate evaluation deposits gate for reflect.",
                    },
                    "experiment->observe": [
                        {
                            "name": "reflect",
                            "plugin": f"{op_plugin}.reflect",
                            "inputs": ["gate", "selection", "validation"],
                            "outputs": ["verdict"],
                        }
                    ],
                }
            }
            structure = _build_structure_from_template(
                template,
                stage_mapping=RSIHUB_STAGE_POSITIONS,
                options=opts,
                position_overrides=overrides,
                schemas=schemas,
            )
            return CompiledAlgorithmLoop(
                library_id=self.library_id,
                algorithm=recipe_name,
                structure=structure,
                operations=staged_ops,
                provenance={
                    "mode": "upstream_bridge",
                    "decomposition": "staged_6_positions",
                    "library_id": self.library_id,
                    "upstream_package": UPSTREAM_PACKAGE,
                    "upstream_version": version,
                    "algorithm": recipe_name,
                    "recipe_stages": dict(recipe.stage_operators),
                    "required_feedback_granularity": req_gran,
                },
            )

        schemas = {op_plugin: RSIHUB_UPSTREAM_OP_SCHEMA}
        template = {
            "positions": {
                "observe->change": {"nobody": "internal handoff"},
                "change": [
                    {
                        "name": "evolve",
                        "plugin": op_plugin,
                        "outputs": ["population", "candidate", "probes", "selection"],
                        "covers": {
                            "observe": ["population"],
                            "change": ["candidate", "selection"],
                            "experiment": ["probes"],
                        },
                    }
                ],
                "change->experiment": {"nobody": "framework gate follows"},
                "experiment->observe": {"nobody": "next lap reads gate verdict"},
            }
        }
        structure = _build_structure_from_template(
            template,
            stage_mapping=RSIHUB_STAGE_POSITIONS,
            options=opts,
            position_overrides=overrides,
            schemas=schemas,
        )
        bridged_fn = _make_bridged_operation(recipe_name, opts)
        return CompiledAlgorithmLoop(
            library_id=self.library_id,
            algorithm=recipe_name,
            structure=structure,
            operations={op_plugin: bridged_fn},
            provenance={
                "mode": "upstream_bridge",
                "decomposition": "monolithic_compat",
                "library_id": self.library_id,
                "upstream_package": UPSTREAM_PACKAGE,
                "upstream_version": version,
                "algorithm": recipe_name,
                "recipe_stages": dict(recipe.stage_operators),
                "required_feedback_granularity": req_gran,
            },
        )

    def compile_staged_loop(
        self,
        algorithm: str,
        *,
        options: Mapping[str, Any] = MappingProxyType({}),
        position_overrides: Mapping[str, Any] = MappingProxyType({}),
    ) -> CompiledAlgorithmLoop:
        """Compile an upstream RSIHub recipe decomposed across the platform's 6 positions."""
        opts = {**dict(options or {}), "staged": True}
        return self.compile_loop(
            algorithm,
            options=opts,
            position_overrides=position_overrides,
        )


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
