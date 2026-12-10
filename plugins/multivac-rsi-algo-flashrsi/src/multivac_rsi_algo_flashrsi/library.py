"""FlashRSIUpstreamLibrary: dynamic AlgorithmLibraryAdapter for upstream RUC-NLPIR/FlashRSI."""
from __future__ import annotations

import asyncio
from collections.abc import Mapping
import importlib
from importlib import metadata
import inspect
import math
import pkgutil
import re
import threading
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
from multivac_rsi_algo_flashrsi.eval_bridge import (
    OBJECTIVES,
    make_platform_target_and_benchmark,
    normalize_objective_score,
    ProbeSession,
    resolve_probe_levels,
)
from multivac_rsi_algo_flashrsi.snapshot_bridge import (
    build_initial_snapshot,
    stage_snapshot_candidate,
)
from multivac_rsi_algo_flashrsi.worker_bridge import make_platform_worker_agent

UPSTREAM_LIBRARY_ID = "flashrsi-upstream"
UPSTREAM_PACKAGE = "flashrsi"
OP_PREFIX = "flashrsi_upstream."

FLASHRSI_UPSTREAM_OP_SCHEMA = OperationOptionSchema(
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
            "component_rules",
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

_STAGE_MAPPING: Mapping[str, Position] = MappingProxyType(
    {
        "observe": Position.OBSERVE,
        "select": Position.OBSERVE,
        "analyze": Position.OBSERVE,
        "change": Position.CHANGE,
        "mutate": Position.CHANGE,
        "evolve": Position.CHANGE,
        "validate": Position.CHANGE_TO_EXPERIMENT,
        "filter": Position.CHANGE_TO_EXPERIMENT,
        "experiment": Position.EXPERIMENT,
        "evaluate": Position.EXPERIMENT,
        "reflect": Position.EXPERIMENT_TO_OBSERVE,
        "archive": Position.EXPERIMENT_TO_OBSERVE,
        "update": Position.EXPERIMENT_TO_OBSERVE,
    }
)


def _to_snake_case(name: str) -> str:
    s1 = re.sub(r"(.)([A-Z][a-z]+)", r"\1_\2", name)
    return re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", s1).lower()


def _canonical_algo_name(cls: type[Any]) -> str:
    mod = str(getattr(cls, "__module__", "") or "")
    if mod.startswith("flashrsi.algorithms."):
        sub = mod[len("flashrsi.algorithms.") :].split(".", 1)[0].strip()
        if sub and not sub.startswith("_"):
            return sub
    for attr in ("algorithm_name", "name"):
        val = getattr(cls, attr, None)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return _to_snake_case(cls.__name__)


def run_async(coro: Any) -> Any:
    """Safely run an async coroutine whether or not the caller thread already runs an event loop."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)

    result_box: list[Any] = []
    error_box: list[BaseException] = []

    def _runner() -> None:
        try:
            result_box.append(asyncio.run(coro))
        except BaseException as exc:  # noqa: BLE001 - propagate exact failure
            error_box.append(exc)

    thread = threading.Thread(target=_runner, daemon=True)
    thread.start()
    thread.join()
    if error_box:
        raise error_box[0]
    return result_box[0]


def _discover_upstream() -> tuple[bool, str | None, dict[str, type[Any]]]:
    """Dynamically probe flashrsi.algorithms and discover all concrete Algorithm subclasses."""
    try:
        algos_mod = importlib.import_module("flashrsi.algorithms")
        core_algo_mod = importlib.import_module("flashrsi.core.algorithm")
        Algorithm = getattr(core_algo_mod, "Algorithm")
    except (ImportError, AttributeError):
        return False, None, {}

    version: str | None = None
    try:
        version = metadata.version(UPSTREAM_PACKAGE)
    except metadata.PackageNotFoundError:
        pkg = importlib.import_module(UPSTREAM_PACKAGE)
        raw_ver = getattr(pkg, "__version__", None)
        version = str(raw_ver) if isinstance(raw_ver, str) and raw_ver.strip() else None

    classes: list[type[Any]] = []
    seen_ids: set[int] = set()

    def _collect_from_module(mod: Any) -> None:
        for obj in vars(mod).values():
            if (
                inspect.isclass(obj)
                and id(obj) not in seen_ids
                and issubclass(obj, Algorithm)
                and obj is not Algorithm
                and not inspect.isabstract(obj)
            ):
                seen_ids.add(id(obj))
                classes.append(obj)

    _collect_from_module(algos_mod)
    pkg_path = getattr(algos_mod, "__path__", None)
    if pkg_path is not None:
        for modinfo in pkgutil.iter_modules(pkg_path):
            if modinfo.name.startswith("_"):
                continue
            try:
                submod = importlib.import_module(f"flashrsi.algorithms.{modinfo.name}")
            except ImportError:
                continue
            _collect_from_module(submod)

    discovered: dict[str, type[Any]] = {}
    for cls in classes:
        discovered[_canonical_algo_name(cls)] = cls
    return True, version, dict(sorted(discovered.items()))


_FORBIDDEN_ALGO_CONFIG_KEYS = frozenset(
    {"working_dir", "output_dir", "target", "worker", "benchmark"}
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
            if not k or k.startswith("_") or k.strip().lower() in _FORBIDDEN_ALGO_CONFIG_KEYS:
                raise AlgorithmLibraryError(f"{path} contains forbidden/reserved key {k!r}")
            out[k] = _sanitize_json_primitive(v, path=f"{path}.{k}")
        return out
    raise AlgorithmLibraryError(
        f"{path} must contain only JSON primitives (None, bool, int, finite float, str, list, dict), "
        f"got {type(value).__name__}"
    )


def _validate_algorithm_config(raw_cfg: Any) -> dict[str, Any]:
    if raw_cfg is None:
        return {}
    if not isinstance(raw_cfg, Mapping):
        raise AlgorithmLibraryError("options.algorithm_config must be a mapping")
    return _sanitize_json_primitive(raw_cfg, path="options.algorithm_config")


def _make_bridged_operation(algo_name: str, compiled_options: Mapping[str, Any]):
    """Build the bridged OperationCall callable for flashrsi_upstream.<algo_name>."""

    def _run_evolve(call: Mapping[str, Any]) -> dict[str, Any]:
        available, _version, discovered = _discover_upstream()
        if not available or algo_name not in discovered:
            raise AlgorithmLibraryError(
                f"upstream FlashRSI algorithm {algo_name!r} is unavailable"
            )
        algo_cls = discovered[algo_name]

        merged_opts = {**dict(compiled_options), **dict(call.get("options") or {})}
        unknown_opts = sorted(set(merged_opts) - FLASHRSI_UPSTREAM_OP_SCHEMA.accepted_keys)
        if unknown_opts:
            raise AlgorithmLibraryError(
                f"unsupported option(s) for {algo_name}: {', '.join(unknown_opts)}"
            )
        metric = str(merged_opts.get("metric") or "").strip()
        objective = str(merged_opts.get("objective") or "").strip().lower()
        if not metric:
            raise AlgorithmLibraryError("options.metric must be set for upstream FlashRSI evolution")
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

        # Validate unbilled level(s) strictly BEFORE probing or calling evaluate().
        train_level, dev_level = resolve_probe_levels(call, merged_opts)

        _decl, part, source, baseline_snapshot, instruction_file = build_initial_snapshot(
            call, merged_opts, algo_cls
        )

        session = ProbeSession(
            call=call,
            algo_name=algo_name,
            part=part,
            source=source,
            metric=metric,
            objective=objective,
            score_transform=score_transform,
            train_level=train_level,
            dev_level=dev_level,
            max_probe_evaluations=max_probe_evals,
        )
        target_agent, benchmark = make_platform_target_and_benchmark(
            session=session,
            baseline_snapshot=baseline_snapshot,
            instruction_file=instruction_file,
            algo_cls=algo_cls,
            dev_fraction=dev_fraction,
        )

        snap_mod = importlib.import_module("flashrsi.core.snapshot")

        def _writable(rel_path: str) -> bool:
            try:
                comp = snap_mod._classify(rel_path, target_agent.snapshot.component_rules)
            except ValueError:
                return False
            return target_agent.snapshot._permission(comp) == "rw"

        def _readable(rel_path: str) -> bool:
            try:
                comp = snap_mod._classify(rel_path, target_agent.snapshot.component_rules)
            except ValueError:
                return False
            return target_agent.snapshot._permission(comp) in ("r", "rw")

        services_map = call.get("services") if isinstance(call.get("services"), Mapping) else {}
        coding_agent_executor = (
            services_map.get("coding_agent_executor")
            if services_map.get("coding_agent_executor") is not None
            else call.get("coding_agent_executor")
        )
        worker_agent = make_platform_worker_agent(
            model=call["model"],
            algo_name=algo_name,
            max_model_calls=max_model_calls,
            max_edit_turns=max_edit_turns,
            max_edited_files=max_edited_files,
            max_edit_bytes=max_edit_bytes,
            max_tokens=max_tokens,
            max_context_chars=max_context_chars,
            coding_agent_executor=coding_agent_executor,
            writable_predicate=_writable,
            readable_predicate=_readable,
        )

        algo_cfg = _validate_algorithm_config(merged_opts.get("algorithm_config"))

        try:
            algo_inst = algo_cls(
                algo_cfg,
                target=target_agent,
                worker=worker_agent,
                benchmark=benchmark,
            )
        except Exception as exc:
            raise AlgorithmLibraryError(
                f"failed to initialize upstream FlashRSI {algo_name!r}: {exc}"
            ) from exc

        winning_snapshot = run_async(algo_inst.evolve())

        compare_level = dev_level or train_level
        base_row = session.cache.get((compare_level, baseline_snapshot.id))
        win_row = session.cache.get((compare_level, winning_snapshot.id))
        if win_row is None and dev_level is not None:
            train_win = session.cache.get((train_level, winning_snapshot.id))
            train_base = session.cache.get((train_level, baseline_snapshot.id))
            if train_win is not None and train_base is not None:
                base_row = train_base
                win_row = train_win

        def _raw_metric(row: Mapping[str, Any] | None) -> float | None:
            if not row:
                return None
            val = (row.get("metrics") or {}).get(metric)
            if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val):
                return float(val)
            pt = row.get("per_task")
            if isinstance(pt, Mapping) and pt:
                vals: list[float] = []
                for entry in pt.values():
                    if not isinstance(entry, Mapping):
                        continue
                    raw = entry.get("measured_value")
                    if isinstance(raw, (int, float)) and not isinstance(raw, bool) and math.isfinite(raw):
                        vals.append(float(raw))
                if vals:
                    return sum(vals) / len(vals)
            return None

        baseline_raw = _raw_metric(base_row)
        winning_raw = _raw_metric(win_row)
        candidate_dict, is_repeat, cand_digest = stage_snapshot_candidate(
            call,
            part=part,
            source=source,
            baseline_snapshot=baseline_snapshot,
            winning_snapshot=winning_snapshot,
            rel_name=f"flashrsi-upstream-{algo_name}-{winning_snapshot.id[:12]}",
        )

        beats: bool | None = None
        if baseline_raw is not None and winning_raw is not None:
            beats = (
                normalize_objective_score(winning_raw, objective=objective, score_transform=score_transform)
                > normalize_objective_score(baseline_raw, objective=objective, score_transform=score_transform)
            )

        population = {
            "performed": True,
            "algorithm": algo_name,
            "part": part.name,
            "part_role": part.role.value,
            "level": train_level,
            "dev_level": dev_level,
            "model_calls": int(worker_agent.model_calls),
            "baseline_snapshot_id": str(baseline_snapshot.id),
            "baseline_score": baseline_raw,
        }
        probes = {
            "performed": True,
            "level": train_level,
            "dev_level": dev_level,
            "metric": metric,
            "objective": objective,
            "probe_evaluations": int(session.probe_calls),
            "cached_snapshots": int(len(session.cache)),
        }
        selection = {
            "accepted": candidate_dict is not None,
            "repeats_earlier": bool(is_repeat),
            "snapshot_id": str(winning_snapshot.id),
            "candidate_digest": cand_digest,
            "score": winning_raw,
            "baseline_score": baseline_raw,
            "metric": metric,
            "objective": objective,
            "beats_baseline": beats,
        }

        state = call.get("state")
        if isinstance(state, dict):
            state["flashrsi_upstream"] = {
                "algorithm": algo_name,
                "baseline_snapshot_id": str(baseline_snapshot.id),
                "winning_snapshot_id": str(winning_snapshot.id),
                "probe_evaluations": int(session.probe_calls),
                "model_calls": int(worker_agent.model_calls),
                "candidate_digest": cand_digest,
            }

        return {
            "population": population,
            "probes": probes,
            "candidate": candidate_dict,
            "selection": selection,
        }

    return _run_evolve



def _make_staged_operations(
    algo_name: str,
    compiled_options: Mapping[str, Any],
) -> dict[str, Any]:
    """Build 6-position decomposed stage ops for flashrsi_upstream.<algo_name>."""
    base_prefix = f"{OP_PREFIX}{algo_name}"
    evolve_fn = _make_bridged_operation(algo_name, compiled_options)
    state_key = f"flashrsi_upstream_staged:{algo_name}"

    def _observe(call: Mapping[str, Any]) -> dict[str, Any]:
        available, _version, discovered = _discover_upstream()
        if not available or algo_name not in discovered:
            raise AlgorithmLibraryError(
                f"upstream FlashRSI algorithm {algo_name!r} is unavailable"
            )
        algo_cls = discovered[algo_name]
        merged_opts = {**dict(compiled_options), **dict(call.get("options") or {})}
        train_level, dev_level = resolve_probe_levels(call, merged_opts)
        _decl, part, _source, baseline_snapshot, instruction_file = build_initial_snapshot(
            call, merged_opts, algo_cls
        )
        state = call.get("state")
        history = list(state.get(state_key, {}).get("history", [])) if isinstance(state, dict) else []
        population = {
            "performed": True,
            "algorithm": algo_name,
            "part": part.name,
            "part_role": part.role.value,
            "instruction_file": instruction_file,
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
                "algorithm": algo_name,
            }
        }

    def _reflect(call: Mapping[str, Any]) -> dict[str, Any]:
        inputs = call.get("inputs") if isinstance(call.get("inputs"), Mapping) else {}
        gate = inputs.get("gate")
        selection = inputs.get("selection") if isinstance(inputs.get("selection"), Mapping) else {}
        validation = inputs.get("validation") if isinstance(inputs.get("validation"), Mapping) else {}
        verdict = {
            "algorithm": algo_name,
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


class FlashRSIUpstreamLibrary:
    """AlgorithmLibraryAdapter exposing all dynamically discovered upstream FlashRSI algorithms."""

    library_id: str

    def __init__(self) -> None:
        self.library_id = UPSTREAM_LIBRARY_ID

    def capabilities(self) -> AlgorithmLibraryCapabilities:
        available, version, discovered = _discover_upstream()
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
                notes="External bridge for upstream RUC-NLPIR/FlashRSI (package 'flashrsi' not installed).",
            )
        algos = tuple(discovered.keys())
        schemas = {f"{OP_PREFIX}{algo}": FLASHRSI_UPSTREAM_OP_SCHEMA for algo in algos}
        return AlgorithmLibraryCapabilities(
            library_id=self.library_id,
            mode="upstream_bridge",
            upstream_package=UPSTREAM_PACKAGE,
            upstream_available=True,
            upstream_version=version,
            stage_mapping=_STAGE_MAPPING,
            operation_schemas=schemas,
            supported_algorithms=algos,
            notes="External bridge for upstream RUC-NLPIR/FlashRSI algorithms.",
        )

    def list_algorithms(self) -> tuple[str, ...]:
        available, _version, discovered = _discover_upstream()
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
        available, version, discovered = _discover_upstream()
        if not available:
            raise AlgorithmLibraryError(
                f"algorithm library {self.library_id!r} requires upstream package {UPSTREAM_PACKAGE!r}, "
                "which is not installed or cannot be imported"
            )
        algo_name = str(algorithm or "").strip()
        if algo_name not in discovered:
            raise AlgorithmLibraryError(
                f"upstream library {self.library_id!r} has no algorithm {algo_name!r}; "
                f"available: {', '.join(discovered) or 'none'}"
            )

        opts = dict(options or {})
        unknown_opts = sorted(set(opts) - FLASHRSI_UPSTREAM_OP_SCHEMA.accepted_keys)
        if unknown_opts:
            raise AlgorithmLibraryError(
                f"unsupported option(s) for {OP_PREFIX}{algo_name}: {', '.join(unknown_opts)}"
            )
        overrides = dict(position_overrides or {})
        if overrides:
            validate_position_overrides(overrides)

        staged_raw = opts.get("staged", False)
        if not isinstance(staged_raw, bool):
            raise AlgorithmLibraryError(f"options.staged must be a boolean, got {staged_raw!r}")
        staged = bool(staged_raw)

        op_plugin = f"{OP_PREFIX}{algo_name}"
        req_gran = "per_task" if algo_name.lower() == "gepa" else "aggregate"
        if staged:
            staged_ops = _make_staged_operations(algo_name, opts)
            schemas = {name: FLASHRSI_UPSTREAM_OP_SCHEMA for name in staged_ops}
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
                stage_mapping=_STAGE_MAPPING,
                options=opts,
                position_overrides=overrides,
                schemas=schemas,
            )
            return CompiledAlgorithmLoop(
                library_id=self.library_id,
                algorithm=algo_name,
                structure=structure,
                operations=staged_ops,
                provenance={
                    "mode": "upstream_bridge",
                    "decomposition": "staged_6_positions",
                    "library_id": self.library_id,
                    "upstream_package": UPSTREAM_PACKAGE,
                    "upstream_version": version,
                    "algorithm": algo_name,
                    "required_feedback_granularity": req_gran,
                },
            )

        schemas = {op_plugin: FLASHRSI_UPSTREAM_OP_SCHEMA}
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
            stage_mapping=_STAGE_MAPPING,
            options=opts,
            position_overrides=overrides,
            schemas=schemas,
        )
        bridged_fn = _make_bridged_operation(algo_name, opts)
        return CompiledAlgorithmLoop(
            library_id=self.library_id,
            algorithm=algo_name,
            structure=structure,
            operations={op_plugin: bridged_fn},
            provenance={
                "mode": "upstream_bridge",
                "decomposition": "monolithic_compat",
                "library_id": self.library_id,
                "upstream_package": UPSTREAM_PACKAGE,
                "upstream_version": version,
                "algorithm": algo_name,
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
        """Compile an upstream FlashRSI algorithm decomposed across the platform's 6 positions."""
        opts = {**dict(options or {}), "staged": True}
        return self.compile_loop(
            algorithm,
            options=opts,
            position_overrides=position_overrides,
        )
FLASHRSI_OPERATION_SCHEMAS: Mapping[str, OperationOptionSchema] = MappingProxyType({
    "flashrsi.evolve": OperationOptionSchema(
        accepted_keys=frozenset({"part_role", "file", "metric", "objective", "population"}),
        required_keys=frozenset({"part_role", "metric", "objective"}),
        allow_unknown=False,
    ),
})


def _flashrsi_catalog_entry():
    from multivac_rsi.library_catalog import LibraryEntry

    return LibraryEntry(
        "algorithm",
        "flashrsi",
        "RUC-NLPIR/FlashRSI",
        "improvement algorithms as one operator: selection, proposal and memory inside one evolve()",
        status="smoke_verified",
        entrypoint="task-package:package:library:opro.evolve",
        notes=(
            "FlashRSI's OPRO is the monolithic shape, against the upstream defaults it "
            "declares -- max_steps 200, num_candidates 8, history_size 20, few_shot_size 3, "
            "seed 42 -- and an evolve_scope of {prompt}, which is the one instruction file the "
            "target declares. It ran on epfl6 on 2026-11-02 as a registered plugin of "
            "examples/algorithm_packages/, one CPU unit that reported Succeeded: the gate "
            "split went 1.577306 to 1.563799 and the sealed test split 1.925573 to 1.902867. "
            "mean_lut_ratio is minimised and this is n=1 with no seed repeated, so it is a "
            "smoke result rather than a comparison with the other two algorithms. Its one "
            "distinct finding is about the invocation levels rather than the algorithm: 124 "
            "evaluator calls of which only 4 were billed, against a task declaring "
            "max_attempts 15, because the other 120 were probe-level evaluations on the train "
            "split -- the volume a monolithic evolve() generates is exactly what an unbilled "
            "level is for (artifacts/algorithm-packages/HANDOFF.md). Like rsihub it is not an "
            "installed distribution and never will be on this path: there is no flashrsi on "
            "any index and no image carries it, and its operator is reached through "
            "plugin_reference's package: directory form"
        ),
    )


def make_flashrsi_library() -> DeclarativeAlgorithmLibrary:
    """Declarative adapter for FlashRSI's coarse OPRO cycle."""
    return DeclarativeAlgorithmLibrary(
        library_id="flashrsi",
        mode="declarative_operations",
        upstream_package=None,
        operation_schemas=FLASHRSI_OPERATION_SCHEMAS,
        notes="Declarative adapter for FlashRSI's coarse OPRO cycle.",
        algorithms={
            "opro": {
                "positions": {
                    "observe->change": {
                        "nobody": "OPRO performs baseline evaluation, ranking, and proposal inside evolve().",
                    },
                    "change": [{
                        "name": "evolve",
                        "plugin": "flashrsi.evolve",
                        "outputs": ["population", "candidate", "probes", "selection"],
                        "covers": {
                            "observe": ["population"],
                            "change": ["candidate", "selection"],
                            "experiment": ["probes"],
                        },
                    }],
                    "change->experiment": {
                        "nobody": "FlashRSI has no pre-promotion guard before the platform gate.",
                    },
                    "experiment->observe": {
                        "nobody": "evolve baselines the current part each lap without carrying an archive.",
                    },
                },
            },
        },
    )


make_flashrsi_library.catalog_entry = _flashrsi_catalog_entry
