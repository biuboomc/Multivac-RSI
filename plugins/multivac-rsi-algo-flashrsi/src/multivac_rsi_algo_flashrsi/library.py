"""FlashRSIUpstreamLibrary: dynamic AlgorithmLibraryAdapter for upstream RUC-NLPIR/FlashRSI."""
from __future__ import annotations

import asyncio
from collections.abc import Mapping
import importlib
from importlib import metadata
import inspect
import pkgutil
import re
import threading
from types import MappingProxyType
from typing import Any

from multivac_rsi.algorithm_library import (
    AlgorithmLibraryCapabilities,
    AlgorithmLibraryError,
    CompiledAlgorithmLoop,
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
            "edit_handler",
        }
    ),
    required_keys=frozenset(),
    allow_unknown=False,
)

_STAGE_MAPPING: Mapping[str, Position] = MappingProxyType(
    {
        "observe": Position.CHANGE,
        "change": Position.CHANGE,
        "experiment": Position.CHANGE,
        "evolve": Position.CHANGE,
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
        metric = str(merged_opts.get("metric") or "").strip()
        objective = str(merged_opts.get("objective") or "").strip().lower()
        if not metric:
            raise AlgorithmLibraryError("options.metric must be set for upstream FlashRSI evolution")
        if objective not in OBJECTIVES:
            raise AlgorithmLibraryError(
                f"options.objective must be 'minimize' or 'maximize', got {objective!r}"
            )

        score_transform = merged_opts.get("score_transform")
        dev_fraction = float(
            0.25 if merged_opts.get("dev_fraction") is None else merged_opts["dev_fraction"]
        )
        max_probe_evals = int(
            64 if merged_opts.get("max_probe_evaluations") is None else merged_opts["max_probe_evaluations"]
        )
        max_model_calls = int(
            64 if merged_opts.get("max_model_calls") is None else merged_opts["max_model_calls"]
        )
        max_edit_turns = int(
            4 if merged_opts.get("max_edit_turns") is None else merged_opts["max_edit_turns"]
        )
        max_edited_files = int(
            16 if merged_opts.get("max_edited_files") is None else merged_opts["max_edited_files"]
        )
        max_edit_bytes = int(
            512_000 if merged_opts.get("max_edit_bytes") is None else merged_opts["max_edit_bytes"]
        )
        max_tokens = int(
            4096 if merged_opts.get("max_tokens") is None else merged_opts["max_tokens"]
        )
        max_context_chars = int(
            32_000 if merged_opts.get("max_context_chars") is None else merged_opts["max_context_chars"]
        )
        edit_handler = merged_opts.get("edit_handler")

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

        def _writable(rel_path: str) -> bool:
            snap_mod = importlib.import_module("flashrsi.core.snapshot")
            comp = snap_mod._classify(rel_path, target_agent.snapshot.component_rules)
            return target_agent.snapshot._permission(comp) == "rw"

        worker_agent = make_platform_worker_agent(
            model=call["model"],
            algo_name=algo_name,
            max_model_calls=max_model_calls,
            max_edit_turns=max_edit_turns,
            max_edited_files=max_edited_files,
            max_edit_bytes=max_edit_bytes,
            max_tokens=max_tokens,
            max_context_chars=max_context_chars,
            edit_handler=edit_handler,
            writable_predicate=_writable,
        )

        raw_algo_cfg = merged_opts.get("algorithm_config")
        if raw_algo_cfg is None:
            algo_cfg: dict[str, Any] = {}
        elif isinstance(raw_algo_cfg, Mapping):
            algo_cfg = dict(raw_algo_cfg)
        else:
            raise AlgorithmLibraryError("options.algorithm_config must be a mapping")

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

        base_row = session.cache.get((train_level, baseline_snapshot.id))
        win_row = session.cache.get((dev_level or train_level, winning_snapshot.id))
        if win_row is None:
            win_row = session.cache.get((train_level, winning_snapshot.id))

        def _raw_metric(row: Mapping[str, Any] | None) -> float | None:
            if not row:
                return None
            val = (row.get("metrics") or {}).get(metric)
            if isinstance(val, (int, float)) and not isinstance(val, bool):
                return float(val)
            pt = row.get("per_task")
            if isinstance(pt, Mapping) and pt:
                vals = [
                    float(entry["measured_value"])
                    for entry in pt.values()
                    if isinstance(entry, Mapping) and isinstance(entry.get("measured_value"), (int, float))
                ]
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
        overrides = dict(position_overrides or {})
        if overrides:
            validate_position_overrides(overrides)

        op_plugin = f"{OP_PREFIX}{algo_name}"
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
                "library_id": self.library_id,
                "upstream_package": UPSTREAM_PACKAGE,
                "upstream_version": version,
                "algorithm": algo_name,
            },
        )
