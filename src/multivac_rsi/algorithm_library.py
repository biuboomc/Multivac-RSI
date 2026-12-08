"""First-class algorithm library adapter protocol, registry, and option schemas."""
from __future__ import annotations

import copy
from dataclasses import dataclass
import importlib
from importlib import metadata
from pathlib import Path
from types import MappingProxyType
from typing import Any, Callable, Iterable, Literal, Mapping, Protocol, runtime_checkable

from multivac_rsi import plugin_reference
from multivac_rsi.loop_operations import registered_operation, registered_operations
from multivac_rsi.loop_structure import (
    CYCLE_ORDER,
    LoopStructure,
    LoopStructureError,
    Operation,
    Performer,
    Position,
    parse_declared_loop,
    read_agent_declaration,
    read_position,
    read_vacancy,
    require_total,
)

ALGORITHM_LIBRARY_GROUP = "multivac_rsi.algorithm_libraries"
ALGORITHM_GROUP = "multivac_rsi.algorithms"

_OBJECTIVES = frozenset({"minimize", "maximize"})


class AlgorithmLibraryError(ValueError):
    """Raised when an algorithm library selection, contract, or compilation fails."""


@dataclass(frozen=True)
class OperationOptionSchema:
    """Explicit option schema for a loop operation."""

    accepted_keys: frozenset[str]
    required_keys: frozenset[str] = frozenset()
    defaults: Mapping[str, Any] = MappingProxyType({})
    allow_unknown: bool = True

    def __post_init__(self) -> None:
        accepted = frozenset(str(key) for key in self.accepted_keys)
        required = frozenset(str(key) for key in self.required_keys)
        object.__setattr__(self, "accepted_keys", accepted | required)
        object.__setattr__(self, "required_keys", required)
        object.__setattr__(self, "defaults", MappingProxyType(dict(self.defaults or {})))
        object.__setattr__(self, "allow_unknown", bool(self.allow_unknown))

    def filter_options(self, raw_defaults: Mapping[str, Any] | None) -> dict[str, Any]:
        """Keep only keys accepted by this operation schema."""
        if not raw_defaults:
            return {}
        return {
            str(key): value
            for key, value in dict(raw_defaults).items()
            if str(key) in self.accepted_keys
        }


@dataclass(frozen=True)
class AlgorithmLibraryCapabilities:
    """Declared capabilities and availability of an algorithm library adapter."""

    library_id: str
    mode: Literal["upstream_bridge", "declarative_operations", "hybrid"]
    upstream_package: str | None = None
    upstream_available: bool = False
    upstream_version: str | None = None
    stage_mapping: Mapping[str, Position] = MappingProxyType({})
    operation_schemas: Mapping[str, OperationOptionSchema] = MappingProxyType({})
    supported_algorithms: tuple[str, ...] = ()
    notes: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.library_id, str) or not self.library_id.strip():
            raise AlgorithmLibraryError("library_id must be a non-empty string")
        object.__setattr__(
            self,
            "stage_mapping",
            MappingProxyType({str(k): Position(v) for k, v in dict(self.stage_mapping or {}).items()}),
        )
        object.__setattr__(
            self,
            "operation_schemas",
            MappingProxyType(dict(self.operation_schemas or {})),
        )
        object.__setattr__(
            self,
            "supported_algorithms",
            tuple(str(item) for item in self.supported_algorithms),
        )


@dataclass(frozen=True)
class StandaloneAlgorithmCapabilities:
    """Declared capabilities and availability of a standalone algorithm adapter."""

    algorithm_id: str
    mode: Literal["upstream_bridge", "declarative_operations", "hybrid"]
    upstream_package: str | None = None
    upstream_available: bool = False
    upstream_version: str | None = None
    stage_mapping: Mapping[str, Position] = MappingProxyType({})
    operation_schemas: Mapping[str, OperationOptionSchema] = MappingProxyType({})
    notes: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.algorithm_id, str) or not self.algorithm_id.strip():
            raise AlgorithmLibraryError("algorithm_id must be a non-empty string")
        object.__setattr__(
            self,
            "stage_mapping",
            MappingProxyType({str(k): Position(v) for k, v in dict(self.stage_mapping or {}).items()}),
        )
        object.__setattr__(
            self,
            "operation_schemas",
            MappingProxyType(dict(self.operation_schemas or {})),
        )


def _validate_bridged_operations(
    operations: Any,
    *,
    context: str = "bridged operations",
) -> dict[str, Callable[[Mapping[str, Any]], Mapping[str, Any]]]:
    """Validate bridged operation mappings: non-empty string keys, no =, no built-in shadow, callable values."""
    if operations is None:
        return {}
    if not isinstance(operations, Mapping):
        raise AlgorithmLibraryError(f"{context} must be a mapping")
    reg_ops = registered_operations()
    validated: dict[str, Callable[[Mapping[str, Any]], Mapping[str, Any]]] = {}
    for raw_key, fn in operations.items():
        if not isinstance(raw_key, str) or not raw_key.strip():
            raise AlgorithmLibraryError(f"{context} key {raw_key!r} must be a non-empty string")
        key = raw_key.strip()
        if "=" in key:
            raise AlgorithmLibraryError(f"{context} key {key!r} must not contain =")
        if key in reg_ops:
            raise AlgorithmLibraryError(
                f"{context} key {key!r} cannot shadow registered built-in operation"
            )
        if not callable(fn):
            raise AlgorithmLibraryError(f"{context} entry {key!r} must be callable")
        validated[key] = fn
    return validated


@dataclass(frozen=True)
class CompiledAlgorithmLoop:
    """Result of compiling a library or standalone algorithm into a total 6-position loop structure."""

    library_id: str | None
    algorithm: str
    structure: LoopStructure
    operations: Mapping[str, Callable[[Mapping[str, Any]], Mapping[str, Any]]] = MappingProxyType({})
    op_definitions: Mapping[str, Mapping[str, Any]] = MappingProxyType({})
    provenance: Mapping[str, Any] = MappingProxyType({})

    def __post_init__(self) -> None:
        label = f"{self.library_id}:{self.algorithm}" if self.library_id else self.algorithm
        validated_ops = _validate_bridged_operations(
            self.operations,
            context=f"compiled loop {label} operations",
        )
        object.__setattr__(self, "operations", MappingProxyType(validated_ops))
        object.__setattr__(
            self,
            "op_definitions",
            MappingProxyType({str(k): MappingProxyType(dict(v)) for k, v in dict(self.op_definitions or {}).items()}),
        )
        object.__setattr__(self, "provenance", MappingProxyType(dict(self.provenance or {})))


@runtime_checkable
class AlgorithmLibraryAdapter(Protocol):
    """Contract for an algorithm library that compiles named recipes into LoopStructures."""

    library_id: str

    def capabilities(self) -> AlgorithmLibraryCapabilities: ...

    def list_algorithms(self) -> tuple[str, ...]: ...

    def compile_loop(
        self,
        algorithm: str,
        *,
        options: Mapping[str, Any] = ...,
        position_overrides: Mapping[str, Any] = ...,
    ) -> CompiledAlgorithmLoop: ...


@runtime_checkable
class StandaloneAlgorithmAdapter(Protocol):
    """Contract for a standalone single algorithm that compiles directly into a LoopStructure."""

    algorithm_id: str

    def capabilities(self) -> StandaloneAlgorithmCapabilities: ...

    def compile_loop(
        self,
        *,
        options: Mapping[str, Any] = ...,
        position_overrides: Mapping[str, Any] = ...,
    ) -> CompiledAlgorithmLoop: ...


KNOWN_OPERATION_SCHEMAS: Mapping[str, OperationOptionSchema] = MappingProxyType({
    "prompt": OperationOptionSchema(
        accepted_keys=frozenset({"definition", "metric", "objective"}),
        required_keys=frozenset({"definition"}),
        allow_unknown=False,
    ),
    "prompt_edit": OperationOptionSchema(
        accepted_keys=frozenset({"definition", "file", "part_role", "metric", "objective"}),
        required_keys=frozenset({"definition"}),
        allow_unknown=False,
    ),
    "script": OperationOptionSchema(
        accepted_keys=frozenset({"definition", "file", "part_role", "evaluate_level", "metric", "objective"}),
        required_keys=frozenset({"definition"}),
        allow_unknown=False,
    ),
    "atomic": OperationOptionSchema(
        accepted_keys=frozenset({"definition", "file", "part_role", "evaluate_level", "metric", "objective"}),
        required_keys=frozenset({"definition"}),
        allow_unknown=False,
    ),
    "panel.deliberate": OperationOptionSchema(
        accepted_keys=frozenset({"sessions", "metric", "objective", "file", "max_tokens"}),
        required_keys=frozenset({"sessions", "metric", "objective"}),
        allow_unknown=False,
    ),
})


def all_known_operation_schemas() -> Mapping[str, OperationOptionSchema]:
    """Return core ``KNOWN_OPERATION_SCHEMAS`` merged with installed library and algorithm schemas."""
    merged = dict(KNOWN_OPERATION_SCHEMAS)
    for _name, entry in sorted(_installed_library_entries().items()):
        try:
            adapter = _validate_adapter(entry.load(), expected_name=entry.name)
            caps = adapter.capabilities()
        except (ImportError, AlgorithmLibraryError):
            continue
        for op_name, schema in dict(caps.operation_schemas or {}).items():
            if op_name not in KNOWN_OPERATION_SCHEMAS and isinstance(schema, OperationOptionSchema):
                merged[op_name] = schema
    for _name, entry in sorted(_installed_algorithm_entries().items()):
        try:
            algo_adapter = _validate_algorithm_adapter(entry.load(), expected_name=entry.name)
            algo_caps = algo_adapter.capabilities()
        except (ImportError, AlgorithmLibraryError):
            continue
        for op_name, schema in dict(algo_caps.operation_schemas or {}).items():
            if op_name not in KNOWN_OPERATION_SCHEMAS and isinstance(schema, OperationOptionSchema):
                merged[op_name] = schema
    return MappingProxyType(merged)


def schema_for_operation(
    plugin: str,
    *,
    extra_schemas: Mapping[str, OperationOptionSchema] | None = None,
) -> OperationOptionSchema | None:
    """Resolve the OperationOptionSchema for a plugin selection if known."""
    text = str(plugin or "").strip()
    if not text:
        return None
    name_part = text.partition("=")[0].strip() if "=" in text else text
    reg_name = registered_operation(text)
    if extra_schemas:
        for candidate in (text, reg_name, name_part):
            if candidate and candidate in extra_schemas:
                return extra_schemas[candidate]
    for candidate in (text, reg_name):
        if candidate and candidate in KNOWN_OPERATION_SCHEMAS:
            return KNOWN_OPERATION_SCHEMAS[candidate]
    plugin_schemas = all_known_operation_schemas()
    for candidate in (text, reg_name):
        if candidate and candidate in plugin_schemas:
            return plugin_schemas[candidate]
    return None


def _merge_op_options(
    op_dict: dict[str, Any],
    *,
    shared_options: Mapping[str, Any],
    schemas: Mapping[str, OperationOptionSchema],
) -> dict[str, Any]:
    """Merge schema defaults, shared options, and operation-level options."""
    merged = copy.deepcopy(op_dict)
    performer = str(merged.get("performer") or "plugin")
    if performer != Performer.PLUGIN.value or merged.get("newloop") is not None:
        return merged
    plugin = str(merged.get("plugin") or "")
    schema = schema_for_operation(plugin, extra_schemas=schemas)
    op_opts = dict(merged.get("options") or {})
    if schema is not None:
        base = dict(schema.defaults)
        filtered_shared = (
            dict(shared_options)
            if schema.allow_unknown
            else schema.filter_options(shared_options)
        )
        final_opts = {**base, **filtered_shared, **op_opts}
    else:
        final_opts = {**dict(shared_options), **op_opts}
    if final_opts:
        merged["options"] = final_opts
    else:
        merged.pop("options", None)
    return merged


def validate_position_overrides(positions: Any) -> None:
    """Validate shape of partial ``loop.positions`` overrides before template merge."""
    if not isinstance(positions, Mapping):
        raise LoopStructureError("loop structure positions must be an object")
    for name, declared in positions.items():
        position = read_position(name)
        if isinstance(declared, Mapping):
            if declared.get("performer") is not None:
                read_agent_declaration(position, declared)
            else:
                read_vacancy(position, declared)
            continue
        if not isinstance(declared, (list, tuple)) or not declared:
            raise LoopStructureError(
                f"position {position.value} override must be a non-empty list of operations or declaration object"
            )
        for op in declared:
            Operation.from_dict(op)


def _build_structure_from_template(
    template: Mapping[str, Any],
    *,
    stage_mapping: Mapping[str, Position],
    options: Mapping[str, Any],
    position_overrides: Mapping[str, Any],
    schemas: Mapping[str, OperationOptionSchema],
) -> LoopStructure:
    """Compile a template dict (with ``positions`` and/or ``stages``) into a total LoopStructure."""
    positions: dict[str, Any] = {}
    raw_stages = template.get("stages")
    if raw_stages is not None:
        if not isinstance(raw_stages, Mapping):
            raise AlgorithmLibraryError("algorithm template stages must be a mapping")
        for stage_name, ops in raw_stages.items():
            key = str(stage_name).strip().lower()
            if key not in stage_mapping:
                raise AlgorithmLibraryError(f"unknown stage {stage_name!r} in algorithm template")
            pos = stage_mapping[key]
            pos_key = pos.value
            if isinstance(ops, Mapping):
                op_list = [copy.deepcopy(dict(ops))]
            elif isinstance(ops, (list, tuple)):
                op_list = [copy.deepcopy(dict(op)) for op in ops]
            else:
                raise AlgorithmLibraryError(f"stage {stage_name!r} must hold an operation list")
            positions.setdefault(pos_key, []).extend(op_list)

    raw_positions = template.get("positions") or {}
    if not isinstance(raw_positions, Mapping):
        raise AlgorithmLibraryError("algorithm template positions must be a mapping")
    for pos_name, decl in raw_positions.items():
        pos = read_position(pos_name)
        if pos.value in positions and isinstance(decl, (list, tuple)):
            raise AlgorithmLibraryError(
                f"algorithm template declares operations at {pos.value!r} in both stages and positions"
            )
        if pos.value not in positions:
            positions[pos.value] = copy.deepcopy(decl)

    # Apply shared options to template operations
    for pos_key, decl in list(positions.items()):
        if isinstance(decl, list):
            positions[pos_key] = [
                _merge_op_options(op, shared_options=options, schemas=schemas)
                for op in decl
            ]

    # Apply position overrides (e.g. Mixed Mode {"change": {"performer": "agent"}} or custom ops)
    if position_overrides:
        for pos_name, override_decl in dict(position_overrides).items():
            pos = read_position(pos_name)
            if isinstance(override_decl, (list, tuple)):
                positions[pos.value] = [
                    _merge_op_options(dict(op), shared_options=options, schemas=schemas)
                    if isinstance(op, Mapping) else op
                    for op in override_decl
                ]
            else:
                positions[pos.value] = copy.deepcopy(override_decl)

    raw_loop: dict[str, Any] = {"positions": positions}
    if template.get("schema_version") is not None:
        raw_loop["schema_version"] = template["schema_version"]
    if template.get("available"):
        raw_loop["available"] = list(template["available"])
    if template.get("note"):
        raw_loop["note"] = str(template["note"])

    try:
        return require_total(parse_declared_loop(raw_loop))
    except LoopStructureError as exc:
        raise AlgorithmLibraryError(str(exc)) from exc


class DeclarativeAlgorithmLibrary:
    """Generalizes stage-to-position mappings into a declarative 6-position loop compiler."""

    def __init__(
        self,
        *,
        library_id: str,
        algorithms: Mapping[str, Mapping[str, Any]],
        stage_mapping: Mapping[str, Position | str] = MappingProxyType({}),
        operation_schemas: Mapping[str, OperationOptionSchema] = MappingProxyType({}),
        default_options: Mapping[str, Any] = MappingProxyType({}),
        operations: Mapping[str, Callable[[Mapping[str, Any]], Mapping[str, Any]]] = MappingProxyType({}),
        mode: Literal["upstream_bridge", "declarative_operations", "hybrid"] = "declarative_operations",
        upstream_package: str | None = None,
        notes: str = "",
    ) -> None:
        if not isinstance(library_id, str) or not library_id.strip():
            raise AlgorithmLibraryError("library_id must be a non-empty string")
        if not algorithms:
            raise AlgorithmLibraryError(f"library {library_id!r} must declare at least one algorithm")
        self.library_id = library_id.strip()
        self._algorithms = {str(k): copy.deepcopy(dict(v)) for k, v in dict(algorithms).items()}
        self._stage_mapping: dict[str, Position] = {
            str(k).strip().lower(): Position(v) for k, v in dict(stage_mapping or {}).items()
        }
        self._operation_schemas: dict[str, OperationOptionSchema] = dict(operation_schemas or {})
        self._default_options: dict[str, Any] = dict(default_options or {})
        self._operations: dict[str, Callable[[Mapping[str, Any]], Mapping[str, Any]]] = (
            _validate_bridged_operations(
                operations,
                context=f"library {self.library_id!r} operations",
            )
        )
        for algo_name, template in self._algorithms.items():
            if "operations" in template and template["operations"] is not None:
                template["operations"] = _validate_bridged_operations(
                    template["operations"],
                    context=f"library {self.library_id!r} algorithm {algo_name!r} operations",
                )
        self._mode = mode
        self._upstream_package = upstream_package
        self._notes = str(notes or "")

    def capabilities(self) -> AlgorithmLibraryCapabilities:
        return AlgorithmLibraryCapabilities(
            library_id=self.library_id,
            mode=self._mode,
            upstream_package=self._upstream_package,
            upstream_available=False,
            upstream_version=None,
            stage_mapping=self._stage_mapping,
            operation_schemas=self._operation_schemas,
            supported_algorithms=tuple(self._algorithms.keys()),
            notes=self._notes,
        )

    def list_algorithms(self) -> tuple[str, ...]:
        return tuple(self._algorithms.keys())

    def compile_loop(
        self,
        algorithm: str,
        *,
        options: Mapping[str, Any] = MappingProxyType({}),
        position_overrides: Mapping[str, Any] = MappingProxyType({}),
    ) -> CompiledAlgorithmLoop:
        algo_key = str(algorithm or "").strip()
        if algo_key not in self._algorithms:
            raise AlgorithmLibraryError(
                f"library {self.library_id!r} has no algorithm {algorithm!r}; "
                f"supported: {', '.join(self._algorithms)}"
            )
        template = self._algorithms[algo_key]
        template_defaults = dict(template.get("default_options") or {})
        merged_options = {**self._default_options, **template_defaults, **dict(options or {})}
        structure = _build_structure_from_template(
            template,
            stage_mapping=self._stage_mapping,
            options=merged_options,
            position_overrides=position_overrides,
            schemas=self._operation_schemas,
        )
        # Only expose bridged operations actually defined by this library / template.
        ops = dict(self._operations)
        if isinstance(template.get("operations"), Mapping):
            ops.update(template["operations"])
        return CompiledAlgorithmLoop(
            library_id=self.library_id,
            algorithm=algo_key,
            structure=structure,
            operations=ops,
            op_definitions=dict(template.get("op_definitions") or {}),
            provenance={"mode": self._mode, "library_id": self.library_id, "algorithm": algo_key},
        )


class DeclarativeStandaloneAlgorithm:
    """Declarative 6-position loop compiler for a single standalone algorithm."""

    def __init__(
        self,
        *,
        algorithm_id: str,
        positions: Mapping[str, Any] = MappingProxyType({}),
        stages: Mapping[str, Any] | None = None,
        stage_mapping: Mapping[str, Position | str] = MappingProxyType({}),
        operation_schemas: Mapping[str, OperationOptionSchema] = MappingProxyType({}),
        default_options: Mapping[str, Any] = MappingProxyType({}),
        operations: Mapping[str, Callable[[Mapping[str, Any]], Mapping[str, Any]]] = MappingProxyType({}),
        op_definitions: Mapping[str, Mapping[str, Any]] = MappingProxyType({}),
        schema_version: str | None = None,
        available: Iterable[str] = (),
        mode: Literal["upstream_bridge", "declarative_operations", "hybrid"] = "declarative_operations",
        upstream_package: str | None = None,
        notes: str = "",
    ) -> None:
        if not isinstance(algorithm_id, str) or not algorithm_id.strip():
            raise AlgorithmLibraryError("algorithm_id must be a non-empty string")
        if not positions and not stages:
            raise AlgorithmLibraryError(
                f"standalone algorithm {algorithm_id!r} must declare positions or stages"
            )
        self.algorithm_id = algorithm_id.strip()
        template: dict[str, Any] = {}
        if positions:
            template["positions"] = copy.deepcopy(dict(positions))
        if stages is not None:
            template["stages"] = copy.deepcopy(dict(stages))
        if schema_version is not None:
            template["schema_version"] = schema_version
        if available:
            template["available"] = list(available)
        self._template = template
        self._stage_mapping: dict[str, Position] = {
            str(k).strip().lower(): Position(v) for k, v in dict(stage_mapping or {}).items()
        }
        self._operation_schemas: dict[str, OperationOptionSchema] = dict(operation_schemas or {})
        self._default_options: dict[str, Any] = dict(default_options or {})
        self._operations: dict[str, Callable[[Mapping[str, Any]], Mapping[str, Any]]] = (
            _validate_bridged_operations(
                operations,
                context=f"standalone algorithm {self.algorithm_id!r} operations",
            )
        )
        self._op_definitions: dict[str, Mapping[str, Any]] = {
            str(k): copy.deepcopy(dict(v)) for k, v in dict(op_definitions or {}).items()
        }
        self._mode = mode
        self._upstream_package = upstream_package
        self._notes = str(notes or "")

    def capabilities(self) -> StandaloneAlgorithmCapabilities:
        return StandaloneAlgorithmCapabilities(
            algorithm_id=self.algorithm_id,
            mode=self._mode,
            upstream_package=self._upstream_package,
            upstream_available=False,
            upstream_version=None,
            stage_mapping=self._stage_mapping,
            operation_schemas=self._operation_schemas,
            notes=self._notes,
        )

    def compile_loop(
        self,
        *,
        options: Mapping[str, Any] = MappingProxyType({}),
        position_overrides: Mapping[str, Any] = MappingProxyType({}),
    ) -> CompiledAlgorithmLoop:
        merged_options = {**self._default_options, **dict(options or {})}
        structure = _build_structure_from_template(
            self._template,
            stage_mapping=self._stage_mapping,
            options=merged_options,
            position_overrides=position_overrides,
            schemas=self._operation_schemas,
        )
        return CompiledAlgorithmLoop(
            library_id=None,
            algorithm=self.algorithm_id,
            structure=structure,
            operations=dict(self._operations),
            op_definitions=dict(self._op_definitions),
            provenance={
                "mode": self._mode,
                "algorithm_id": self.algorithm_id,
                "algorithm": self.algorithm_id,
            },
        )


class UpstreamLibraryBridge:
    """Reusable base class bridging an installed upstream Python package into LoopStructures."""

    def __init__(
        self,
        *,
        library_id: str,
        upstream_package: str,
        require_upstream: bool = True,
        stage_mapping: Mapping[str, Position | str] = MappingProxyType({}),
        operation_schemas: Mapping[str, OperationOptionSchema] = MappingProxyType({}),
        notes: str = "",
    ) -> None:
        if not isinstance(library_id, str) or not library_id.strip():
            raise AlgorithmLibraryError("library_id must be a non-empty string")
        if not isinstance(upstream_package, str) or not upstream_package.strip():
            raise AlgorithmLibraryError("upstream_package must be a non-empty string")
        self.library_id = library_id.strip()
        self.upstream_package = upstream_package.strip()
        self.require_upstream = bool(require_upstream)
        self._stage_mapping = {
            str(k).strip().lower(): Position(v) for k, v in dict(stage_mapping or {}).items()
        }
        self._operation_schemas = dict(operation_schemas or {})
        self._notes = str(notes or "")
        if self.require_upstream:
            self._require_upstream()

    def _probe_upstream(self) -> tuple[Any | None, str | None]:
        try:
            module = importlib.import_module(self.upstream_package)
        except ImportError:
            return None, None
        dist_name = getattr(module, "__package__", None) or self.upstream_package.split(".", 1)[0]
        version: str | None = None
        for candidate in (self.upstream_package, dist_name):
            try:
                version = metadata.version(candidate)
                break
            except metadata.PackageNotFoundError:
                continue
        return module, version

    def _require_upstream(self) -> tuple[Any, str | None]:
        module, version = self._probe_upstream()
        if module is None:
            raise AlgorithmLibraryError(
                f"algorithm library {self.library_id!r} requires upstream package "
                f"{self.upstream_package!r}, which is not installed or cannot be imported"
            )
        return module, version

    @staticmethod
    def wrap_operation(
        fn: Callable[..., Any],
        *,
        output_key: str = "result",
    ) -> Callable[[Mapping[str, Any]], Mapping[str, Any]]:
        """Wrap an upstream callable into an OperationCall-compatible mapping callable."""
        if not callable(fn):
            raise AlgorithmLibraryError(f"upstream operation {fn!r} is not callable")

        def _wrapped(call: Mapping[str, Any]) -> Mapping[str, Any]:
            result = fn(call)
            if isinstance(result, Mapping):
                return dict(result)
            return {output_key: result}

        return _wrapped

    def _discover_algorithms(self, module: Any) -> tuple[str, ...]:
        list_fn = getattr(module, "list_algorithms", None)
        if callable(list_fn):
            return tuple(str(name) for name in list_fn())
        mapping = getattr(module, "ALGORITHMS", None)
        if isinstance(mapping, Mapping):
            return tuple(str(name) for name in mapping.keys())
        if isinstance(mapping, Iterable) and not isinstance(mapping, (str, bytes)):
            return tuple(str(name) for name in mapping)
        return ()

    def capabilities(self) -> AlgorithmLibraryCapabilities:
        module, version = self._probe_upstream()
        algos = self._discover_algorithms(module) if module is not None else ()
        return AlgorithmLibraryCapabilities(
            library_id=self.library_id,
            mode="upstream_bridge",
            upstream_package=self.upstream_package,
            upstream_available=module is not None,
            upstream_version=version,
            stage_mapping=self._stage_mapping,
            operation_schemas=self._operation_schemas,
            supported_algorithms=algos,
            notes=self._notes,
        )

    def list_algorithms(self) -> tuple[str, ...]:
        module, _ = self._probe_upstream()
        if module is None:
            if self.require_upstream:
                self._require_upstream()
            return ()
        return self._discover_algorithms(module)

    def _compile_from_upstream(
        self,
        module: Any,
        algorithm: str,
        *,
        options: Mapping[str, Any],
        position_overrides: Mapping[str, Any],
        upstream_version: str | None = None,
    ) -> CompiledAlgorithmLoop:
        compile_fn = getattr(module, "compile_loop", None)
        if callable(compile_fn):
            compiled = compile_fn(algorithm, options=options, position_overrides=position_overrides)
            if not isinstance(compiled, CompiledAlgorithmLoop):
                raise AlgorithmLibraryError(
                    f"upstream library {self.library_id!r} compile_loop() must return "
                    f"CompiledAlgorithmLoop, got {type(compiled).__name__}"
                )
            if compiled.library_id != self.library_id:
                raise AlgorithmLibraryError(
                    f"upstream library {self.library_id!r} compile_loop() returned mismatched "
                    f"library_id {compiled.library_id!r}"
                )
            if not isinstance(compiled.structure, LoopStructure):
                raise AlgorithmLibraryError(
                    f"upstream library {self.library_id!r} compile_loop() must return a LoopStructure"
                )
            try:
                require_total(compiled.structure, where=f"upstream library {self.library_id!r}")
            except LoopStructureError as exc:
                raise AlgorithmLibraryError(str(exc)) from exc
            return compiled
        algorithms = getattr(module, "ALGORITHMS", None)
        if not isinstance(algorithms, Mapping) or algorithm not in algorithms:
            available = self._discover_algorithms(module)
            raise AlgorithmLibraryError(
                f"upstream library {self.library_id!r} has no algorithm {algorithm!r}; "
                f"available: {', '.join(available) or 'none'}"
            )
        template = dict(algorithms[algorithm])
        structure = _build_structure_from_template(
            template,
            stage_mapping=self._stage_mapping,
            options=dict(options or {}),
            position_overrides=position_overrides,
            schemas=self._operation_schemas,
        )
        raw_ops = template.get("operations") or {}
        if not isinstance(raw_ops, Mapping):
            raise AlgorithmLibraryError(
                f"upstream library {self.library_id!r} algorithm {algorithm!r} operations must be a mapping"
            )
        wrapped_ops = {
            name: self.wrap_operation(fn)
            for name, fn in _validate_bridged_operations(
                raw_ops,
                context=f"upstream library {self.library_id!r} algorithm {algorithm!r} operations",
            ).items()
        }
        return CompiledAlgorithmLoop(
            library_id=self.library_id,
            algorithm=algorithm,
            structure=structure,
            operations=wrapped_ops,
            op_definitions=dict(template.get("op_definitions") or {}),
            provenance={
                "mode": "upstream_bridge",
                "library_id": self.library_id,
                "upstream_package": self.upstream_package,
                "upstream_version": upstream_version,
                "algorithm": algorithm,
            },
        )

    def compile_loop(
        self,
        algorithm: str,
        *,
        options: Mapping[str, Any] = MappingProxyType({}),
        position_overrides: Mapping[str, Any] = MappingProxyType({}),
    ) -> CompiledAlgorithmLoop:
        module, version = self._require_upstream()
        return self._compile_from_upstream(
            module,
            str(algorithm or "").strip(),
            options=dict(options or {}),
            position_overrides=dict(position_overrides or {}),
            upstream_version=version,
        )


BUILTIN_ALGORITHM_LIBRARIES: Mapping[str, Callable[[], AlgorithmLibraryAdapter]] = MappingProxyType({})
BUILTIN_ALGORITHMS: Mapping[str, Callable[[], StandaloneAlgorithmAdapter]] = MappingProxyType({})


def _validate_adapter(loaded: Any, *, expected_name: str | None = None) -> AlgorithmLibraryAdapter:
    """Instantiate a factory if needed and validate AlgorithmLibraryAdapter conformance."""
    candidate = loaded
    if not isinstance(candidate, AlgorithmLibraryAdapter) and callable(candidate):
        try:
            candidate = candidate()
        except TypeError as exc:
            raise AlgorithmLibraryError(
                f"algorithm library factory {loaded!r} failed to instantiate with no arguments: {exc}"
            ) from exc
    if not isinstance(candidate, AlgorithmLibraryAdapter):
        raise AlgorithmLibraryError(
            f"algorithm library {expected_name or loaded!r} does not conform to AlgorithmLibraryAdapter"
        )
    for method_name in ("capabilities", "list_algorithms", "compile_loop"):
        if not callable(getattr(candidate, method_name, None)):
            raise AlgorithmLibraryError(
                f"algorithm library {expected_name or loaded!r} method {method_name!r} must be callable"
            )
    lib_id = getattr(candidate, "library_id", None)
    if not isinstance(lib_id, str) or not lib_id.strip():
        raise AlgorithmLibraryError("algorithm library adapter must define a non-empty string library_id")
    caps = candidate.capabilities()
    if not isinstance(caps, AlgorithmLibraryCapabilities):
        raise AlgorithmLibraryError(
            f"algorithm library {lib_id!r}.capabilities() must return AlgorithmLibraryCapabilities"
        )
    if caps.library_id != lib_id:
        raise AlgorithmLibraryError(
            f"algorithm library {lib_id!r} capabilities().library_id {caps.library_id!r} disagrees"
        )
    if expected_name and lib_id != expected_name:
        raise AlgorithmLibraryError(
            f"algorithm library entry {expected_name!r} returned adapter with library_id {lib_id!r}"
        )
    return candidate


def _installed_library_entries() -> dict[str, Any]:
    """Read installed entry points dynamically on every call (Guardrail #4: no caching)."""
    entries: dict[str, Any] = {}
    for entry in plugin_reference.installed(ALGORITHM_LIBRARY_GROUP):
        name = str(getattr(entry, "name", "") or "").strip()
        if not name:
            raise AlgorithmLibraryError(
                f"entry point in {ALGORITHM_LIBRARY_GROUP} has an empty name"
            )
        if name in BUILTIN_ALGORITHM_LIBRARIES:
            raise AlgorithmLibraryError(
                f"entry point {name!r} in {ALGORITHM_LIBRARY_GROUP} cannot shadow built-in algorithm library"
            )
        if name in entries:
            raise AlgorithmLibraryError(
                f"duplicate entry point {name!r} in {ALGORITHM_LIBRARY_GROUP}"
            )
        entries[name] = entry
    return entries


def available_algorithm_libraries() -> tuple[str, ...]:
    """Dynamically list all available built-in and entry-point algorithm libraries."""
    installed = _installed_library_entries()
    return tuple(sorted(set(BUILTIN_ALGORITHM_LIBRARIES) | set(installed)))


def get_algorithm_library(
    selection: str,
    *,
    selections: Iterable[str] = (),
    package_root: Path | str | None = None,
) -> AlgorithmLibraryAdapter:
    """Resolve and validate an algorithm library adapter by name or plugin_reference spec."""
    text = str(selection or "").strip()
    if not text:
        raise AlgorithmLibraryError("algorithm library selection must be non-empty")

    # Inline "<name> = <module:attr>" or "<name> = package:path:attr"
    if "=" in text:
        name = text.partition("=")[0].strip()
        if not name:
            raise AlgorithmLibraryError("algorithm library selection has an empty name before '='")
        if name in BUILTIN_ALGORITHM_LIBRARIES:
            raise AlgorithmLibraryError(
                f"algorithm library selection {name!r} cannot shadow built-in library"
            )
        resolved = plugin_reference.resolve(
            ALGORITHM_LIBRARY_GROUP,
            (text,),
            package_root=package_root,
        )
        return _validate_adapter(resolved[0].load(), expected_name=name)

    # Run-scoped plugins.algorithm_libraries selection matching bare name
    for spec in tuple(selections or ()):
        spec_text = str(spec or "").strip()
        spec_name = spec_text.partition("=")[0].strip() if "=" in spec_text else spec_text
        if spec_name == text:
            if "=" in spec_text:
                if spec_name in BUILTIN_ALGORITHM_LIBRARIES:
                    raise AlgorithmLibraryError(
                        f"plugins.algorithm_libraries selection {spec_name!r} cannot shadow built-in library"
                    )
                resolved = plugin_reference.resolve(
                    ALGORITHM_LIBRARY_GROUP,
                    (spec_text,),
                    package_root=package_root,
                )
                return _validate_adapter(resolved[0].load(), expected_name=spec_name)
            break

    # Dynamic entry-point discovery first (validates duplicates/shadows on every call)
    installed = _installed_library_entries()
    if text in BUILTIN_ALGORITHM_LIBRARIES:
        return _validate_adapter(BUILTIN_ALGORITHM_LIBRARIES[text](), expected_name=text)
    if text in installed:
        return _validate_adapter(installed[text].load(), expected_name=text)
    try:
        standalone = _installed_algorithm_entries()
    except AlgorithmLibraryError:
        standalone = {}
    if text in BUILTIN_ALGORITHMS or text in standalone:
        raise AlgorithmLibraryError(
            f"unknown algorithm library {text!r}: {text!r} is a standalone algorithm "
            f"registered under {ALGORITHM_GROUP!r}, not {ALGORITHM_LIBRARY_GROUP!r}; "
            f"select it with loop={{\"algorithm\": {text!r}}} instead of loop.library"
        )
    raise AlgorithmLibraryError(
        f"unknown algorithm library {text!r}; available: {', '.join(sorted(set(BUILTIN_ALGORITHM_LIBRARIES) | set(installed)))}"
    )


def _validate_algorithm_adapter(
    loaded: Any,
    *,
    expected_name: str | None = None,
) -> StandaloneAlgorithmAdapter:
    """Instantiate a factory if needed and validate StandaloneAlgorithmAdapter conformance."""
    candidate = loaded
    if not isinstance(candidate, StandaloneAlgorithmAdapter) and callable(candidate):
        try:
            candidate = candidate()
        except TypeError as exc:
            raise AlgorithmLibraryError(
                f"standalone algorithm factory {loaded!r} failed to instantiate with no arguments: {exc}"
            ) from exc
    if not isinstance(candidate, StandaloneAlgorithmAdapter):
        raise AlgorithmLibraryError(
            f"standalone algorithm {expected_name or loaded!r} does not conform to StandaloneAlgorithmAdapter"
        )
    for method_name in ("capabilities", "compile_loop"):
        if not callable(getattr(candidate, method_name, None)):
            raise AlgorithmLibraryError(
                f"standalone algorithm {expected_name or loaded!r} method {method_name!r} must be callable"
            )
    algo_id = getattr(candidate, "algorithm_id", None)
    if not isinstance(algo_id, str) or not algo_id.strip():
        raise AlgorithmLibraryError("standalone algorithm adapter must define a non-empty string algorithm_id")
    caps = candidate.capabilities()
    if not isinstance(caps, StandaloneAlgorithmCapabilities):
        raise AlgorithmLibraryError(
            f"standalone algorithm {algo_id!r}.capabilities() must return StandaloneAlgorithmCapabilities"
        )
    if caps.algorithm_id != algo_id:
        raise AlgorithmLibraryError(
            f"standalone algorithm {algo_id!r} capabilities().algorithm_id {caps.algorithm_id!r} disagrees"
        )
    if expected_name and algo_id != expected_name:
        raise AlgorithmLibraryError(
            f"standalone algorithm entry {expected_name!r} returned adapter with algorithm_id {algo_id!r}"
        )
    return candidate


def _installed_algorithm_entries() -> dict[str, Any]:
    """Read installed standalone algorithm entry points dynamically on every call (no caching)."""
    entries: dict[str, Any] = {}
    for entry in plugin_reference.installed(ALGORITHM_GROUP):
        name = str(getattr(entry, "name", "") or "").strip()
        if not name:
            raise AlgorithmLibraryError(
                f"entry point in {ALGORITHM_GROUP} has an empty name"
            )
        if name in BUILTIN_ALGORITHMS:
            raise AlgorithmLibraryError(
                f"entry point {name!r} in {ALGORITHM_GROUP} cannot shadow built-in algorithm"
            )
        if name in entries:
            raise AlgorithmLibraryError(
                f"duplicate entry point {name!r} in {ALGORITHM_GROUP}"
            )
        entries[name] = entry
    return entries


def available_algorithms() -> tuple[str, ...]:
    """Dynamically list all available built-in and entry-point standalone algorithms."""
    installed = _installed_algorithm_entries()
    return tuple(sorted(set(BUILTIN_ALGORITHMS) | set(installed)))


def get_algorithm(
    selection: str,
    *,
    selections: Iterable[str] = (),
    package_root: Path | str | None = None,
) -> StandaloneAlgorithmAdapter:
    """Resolve and validate a standalone algorithm adapter by name or plugin_reference spec."""
    text = str(selection or "").strip()
    if not text:
        raise AlgorithmLibraryError("standalone algorithm selection must be non-empty")

    # Inline "<name> = <module:attr>" or "<name> = package:path:attr"
    if "=" in text:
        name = text.partition("=")[0].strip()
        if not name:
            raise AlgorithmLibraryError("standalone algorithm selection has an empty name before '='")
        if name in BUILTIN_ALGORITHMS:
            raise AlgorithmLibraryError(
                f"standalone algorithm selection {name!r} cannot shadow built-in algorithm"
            )
        resolved = plugin_reference.resolve(
            ALGORITHM_GROUP,
            (text,),
            package_root=package_root,
        )
        return _validate_algorithm_adapter(resolved[0].load(), expected_name=name)

    # Run-scoped plugins.algorithms selection matching bare name
    for spec in tuple(selections or ()):
        spec_text = str(spec or "").strip()
        spec_name = spec_text.partition("=")[0].strip() if "=" in spec_text else spec_text
        if spec_name == text:
            if "=" in spec_text:
                if spec_name in BUILTIN_ALGORITHMS:
                    raise AlgorithmLibraryError(
                        f"plugins.algorithms selection {spec_name!r} cannot shadow built-in algorithm"
                    )
                resolved = plugin_reference.resolve(
                    ALGORITHM_GROUP,
                    (spec_text,),
                    package_root=package_root,
                )
                return _validate_algorithm_adapter(resolved[0].load(), expected_name=spec_name)
            break

    # Dynamic entry-point discovery (validates duplicates/shadows on every call)
    installed = _installed_algorithm_entries()
    if text in BUILTIN_ALGORITHMS:
        return _validate_algorithm_adapter(BUILTIN_ALGORITHMS[text](), expected_name=text)
    if text in installed:
        return _validate_algorithm_adapter(installed[text].load(), expected_name=text)
    try:
        libraries = _installed_library_entries()
    except AlgorithmLibraryError:
        libraries = {}
    if text in BUILTIN_ALGORITHM_LIBRARIES or text in libraries:
        raise AlgorithmLibraryError(
            f"unknown standalone algorithm {text!r}: {text!r} is an algorithm library "
            f"registered under {ALGORITHM_LIBRARY_GROUP!r}, not {ALGORITHM_GROUP!r}; "
            f"select it with loop={{\"library\": {text!r}, \"algorithm\": \"<name>\"}}"
        )
    raise AlgorithmLibraryError(
        f"unknown standalone algorithm {text!r}; available: {', '.join(sorted(set(BUILTIN_ALGORITHMS) | set(installed)))}"
    )


def parse_library_selection(
    library: str,
    algorithm: str | None = None,
) -> tuple[str, str]:
    """Split ``loop.library`` and ``loop.algorithm`` into (library_spec, algorithm_name)."""
    text = str(library or "").strip()
    if not text:
        raise AlgorithmLibraryError("loop.library must be a non-empty string")
    algo = str(algorithm or "").strip() if algorithm is not None else ""
    if "=" in text:
        if not algo:
            raise AlgorithmLibraryError("loop.algorithm is required when loop.library uses '='")
        return text, algo
    if ":" in text:
        lib_part, _, algo_part = text.partition(":")
        lib_part, algo_part = lib_part.strip(), algo_part.strip()
        if not lib_part or not algo_part:
            raise AlgorithmLibraryError(
                f"loop.library shorthand {text!r} must be '<library>:<algorithm>'"
            )
        if algo and algo != algo_part:
            raise AlgorithmLibraryError(
                f"loop.library {text!r} and loop.algorithm {algo!r} disagree"
            )
        return lib_part, algo_part
    if not algo:
        raise AlgorithmLibraryError(
            f"loop.algorithm is required when loop.library is {text!r}"
        )
    return text, algo


# ---------------------------------------------------------------------------
# Task-level option inheritance (F44)
# ---------------------------------------------------------------------------

def derive_task_loop_defaults(
    task_setup_config: Mapping[str, Any] | None,
    *,
    objects: Any = None,
    object_roots: Mapping[str, Path | str] | None = None,
) -> dict[str, Any]:
    """Extract unambiguous metric, objective(s), part_role, and file defaults from task config."""
    out: dict[str, Any] = {}
    raw = dict(task_setup_config or {})
    if isinstance(raw.get("options"), Mapping) and "evaluation" not in raw:
        opts = dict(raw["options"])
    else:
        opts = raw

    eval_cfg = opts.get("evaluation")
    if isinstance(eval_cfg, Mapping):
        eval_opts = eval_cfg.get("options") if isinstance(eval_cfg.get("options"), Mapping) else {}
        metric_cfg = eval_opts.get("metric")
        metric_id = ""
        objective = ""
        inst_objective = ""
        if isinstance(metric_cfg, Mapping):
            metric_id = str(metric_cfg.get("id") or metric_cfg.get("name") or "").strip()
            objective = str(metric_cfg.get("objective") or eval_opts.get("objective") or "").strip().lower()
            inst_objective = str(metric_cfg.get("instance_objective") or objective or "").strip().lower()
        elif isinstance(metric_cfg, str) and metric_cfg.strip():
            metric_id = metric_cfg.strip()
            objective = str(eval_opts.get("objective") or "").strip().lower()
            inst_objective = str(eval_opts.get("instance_objective") or objective or "").strip().lower()
        if metric_id:
            out["metric"] = metric_id
        if objective in _OBJECTIVES:
            out["objective"] = objective
        if inst_objective in _OBJECTIVES:
            out["instance_objective"] = inst_objective

    # Extract unambiguous part_role and file when a single mutable part/file is declared.
    decls = []
    if objects is not None:
        if hasattr(objects, "parts") and hasattr(objects, "object_id"):
            decls = [objects]
        elif isinstance(objects, Mapping):
            decls = [v for v in objects.values() if hasattr(v, "parts")]
        elif isinstance(objects, Iterable):
            decls = [v for v in objects if hasattr(v, "parts")]

    mutable_parts = [
        (decl, part)
        for decl in decls
        for part in getattr(decl, "parts", ())
        if getattr(part, "mutable", False)
    ]
    if len(mutable_parts) == 1:
        decl, part = mutable_parts[0]
        role = getattr(part.role, "value", part.role)
        if isinstance(role, str) and role.strip():
            out["part_role"] = role.strip()
        if object_roots and decl.object_id in object_roots:
            root = Path(object_roots[decl.object_id])
            target = root / str(part.location)
            if target.is_file():
                out["file"] = target.name
            elif target.is_dir():
                files = [p for p in target.rglob("*") if p.is_file()]
                if len(files) == 1:
                    out["file"] = files[0].relative_to(target).as_posix()

    return out


def _materialize_operation(
    op: Operation,
    *,
    explicit_defaults: Mapping[str, Any],
    task_defaults: Mapping[str, Any],
    extra_schemas: Mapping[str, OperationOptionSchema] | None,
) -> Operation:
    if op.newloop is not None:
        nested = materialize_loop_options(
            op.newloop,
            explicit_defaults=explicit_defaults,
            task_defaults=task_defaults,
            extra_schemas=extra_schemas,
        )
        return Operation(
            name=op.name,
            performer=op.performer,
            plugin=op.plugin,
            newloop=nested,
            inputs=op.inputs,
            outputs=op.outputs,
            covers=op.covers,
            fanout=op.fanout,
            placement=op.placement,
            declared_by=op.declared_by,
            options=op.options,
        )
    if op.performer is not Performer.PLUGIN:
        return op
    schema = schema_for_operation(op.plugin, extra_schemas=extra_schemas)
    if schema is not None:
        # Guardrail #2: task-derived defaults only for keys accepted by this operation's schema.
        task_part = schema.filter_options(task_defaults)
        explicit_part = (
            schema.filter_options(explicit_defaults)
            if not schema.allow_unknown
            else dict(explicit_defaults)
        )
        schema_part = dict(schema.defaults)
    else:
        # Guardrail #2: never inject task-derived defaults into third-party ops without a schema!
        task_part = {}
        explicit_part = dict(explicit_defaults)
        schema_part = {}
    merged = {**schema_part, **task_part, **explicit_part, **dict(op.options or {})}
    if merged == dict(op.options or {}):
        return op
    return Operation(
        name=op.name,
        performer=op.performer,
        plugin=op.plugin,
        newloop=op.newloop,
        inputs=op.inputs,
        outputs=op.outputs,
        covers=op.covers,
        fanout=op.fanout,
        placement=op.placement,
        declared_by=op.declared_by,
        options=merged,
    )


def materialize_loop_options(
    structure: LoopStructure,
    *,
    explicit_defaults: Mapping[str, Any] | None = None,
    task_defaults: Mapping[str, Any] | None = None,
    extra_schemas: Mapping[str, OperationOptionSchema] | None = None,
) -> LoopStructure:
    """Materialize task-derived and loop-level defaults into a LoopStructure.

    Precedence: per-op ``options`` > ``explicit_defaults`` (``loop.defaults``) >
    ``task_defaults`` > ``schema.defaults``.
    """
    explicit = dict(explicit_defaults or {})
    task = dict(task_defaults or {})
    updated_ops = {}
    for pos in CYCLE_ORDER:
        if pos not in structure.operations:
            continue
        updated_ops[pos] = tuple(
            _materialize_operation(
                op,
                explicit_defaults=explicit,
                task_defaults=task,
                extra_schemas=extra_schemas,
            )
            for op in structure.operations[pos]
        )
    return LoopStructure(
        operations=updated_ops,
        available=structure.available,
        note=structure.note,
        agent_positions=structure.agent_positions,
        unoccupied=structure.unoccupied,
    )


__all__ = [
    "ALGORITHM_GROUP",
    "ALGORITHM_LIBRARY_GROUP",
    "AlgorithmLibraryAdapter",
    "AlgorithmLibraryCapabilities",
    "AlgorithmLibraryError",
    "BUILTIN_ALGORITHMS",
    "BUILTIN_ALGORITHM_LIBRARIES",
    "CompiledAlgorithmLoop",
    "DeclarativeAlgorithmLibrary",
    "DeclarativeStandaloneAlgorithm",
    "KNOWN_OPERATION_SCHEMAS",
    "all_known_operation_schemas",
    "OperationOptionSchema",
    "StandaloneAlgorithmAdapter",
    "StandaloneAlgorithmCapabilities",
    "UpstreamLibraryBridge",
    "available_algorithms",
    "available_algorithm_libraries",
    "derive_task_loop_defaults",
    "get_algorithm",
    "get_algorithm_library",
    "materialize_loop_options",
    "parse_library_selection",
    "schema_for_operation",
]
