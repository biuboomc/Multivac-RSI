"""A Host-pinned training program run on Agent-supplied data and recipe changes.

The program file is trusted Host source named in run configuration and pinned
by sha256; it travels to the TRAIN lease as a frozen input, so the Agent can
change only the data directory and the recipe fields the training policy makes
mutable. The adapter knows nothing about the program's ML library or task.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
import tempfile

from rsiplat.candidate import ArtifactRef
from rsiplat.compute.lease import LeaseSpec, Role
from rsiplat.config_snapshot import freeze_json, thaw_json
from rsiplat.training import TrainingCapabilities, TrainingInputError, TrainingPlan

_BINDINGS = {"{model}": "{input:model}", "{data}": "{input:data}", "{recipe}": "{config:recipe}",
             "{output}": "{output}"}
TRITON_COMPAT = Path(__file__).parents[1] / "runtime_compat" / "triton_cache.py"


def _names(values, what):
    values = tuple(values)
    for value in values:
        path = Path(value) if isinstance(value, str) else None
        if path is None or not value or path.is_absolute() or ".." in path.parts or str(path) != value:
            raise ValueError(f"{what} must be canonical relative paths")
    return values


@dataclass(frozen=True)
class PinnedProgramAdapter:
    #: Configuration fields beyond the fixed ones (rsiplat.adapter_plugins).
    CONFIGURATION_FIELDS = ('algorithm', 'program', 'program_sha256', 'arguments', 'python', 'dependencies', 'env', 'data_required_files', 'required_output_files', 'nonempty_output_globs', 'documentation', 'triton_cache_manager')
    #: No pinned library version: the program or entrypoint is the pin,
    #: so a `version` field stays refused for this adapter.
    CONFIGURATION_VERSIONED = False

    lease: LeaseSpec
    algorithm: str
    program: str
    program_sha256: str
    arguments: tuple[str, ...] = ("--model", "{model}", "--data", "{data}", "--recipe", "{recipe}",
                                  "--output", "{output}")
    python: str = "python3"
    dependencies: Mapping[str, str] = field(default_factory=dict)
    env: Mapping[str, str] = field(default_factory=dict)
    data_required_files: tuple[str, ...] = ()
    required_output_files: tuple[str, ...] = ()
    nonempty_output_globs: tuple[str, ...] = ()
    documentation: str = ""
    triton_cache_manager: str = "native"

    def __post_init__(self):
        if self.triton_cache_manager not in ("native", "same_directory"):
            raise ValueError("triton_cache_manager must be native or same_directory")
        if not isinstance(self.lease, LeaseSpec) or self.lease.role is not Role.TRAIN:
            raise ValueError("a pinned training program requires a TRAIN resource request")
        if not isinstance(self.algorithm, str) or not self.algorithm:
            raise ValueError("a pinned training program declares its algorithm")
        if not isinstance(self.program_sha256, str) or len(self.program_sha256) != 64:
            raise ValueError("the training program must be pinned by sha256")
        source = Path(self.program)
        if not source.is_absolute() or not source.is_file():
            raise ValueError("the training program must be an absolute Host file")
        if hashlib.sha256(source.read_bytes()).hexdigest() != self.program_sha256:
            raise ValueError("the training program differs from its configured sha256")
        arguments = tuple(self.arguments)
        if any(not isinstance(item, str) or not item for item in arguments):
            raise ValueError("training program arguments are non-empty strings")
        if any(item.startswith(("{input:", "{config:")) for item in arguments):
            raise ValueError("bind inputs with {model}, {data}, {recipe} and {output}")
        if not {"{model}", "{data}", "{output}"} <= set(arguments):
            raise ValueError("training program arguments must bind {model}, {data} and {output}")
        object.__setattr__(self, "arguments", arguments)
        object.__setattr__(self, "data_required_files", _names(self.data_required_files, "data_required_files"))
        object.__setattr__(self, "required_output_files", _names(self.required_output_files, "required_output_files"))
        object.__setattr__(self, "nonempty_output_globs", tuple(self.nonempty_output_globs))
        object.__setattr__(self, "dependencies", freeze_json(dict(self.dependencies)))
        object.__setattr__(self, "env", freeze_json(dict(self.env)))

    @property
    def plan_env(self):
        if self.triton_cache_manager == "native":
            return self.env
        # Landlock ABI 1 workers refuse cross-directory rename in every writable
        # root; the frozen compat input publishes Triton caches in one directory.
        return freeze_json({**thaw_json(self.env), "PYTHONPATH": "{input:triton_compat}",
                            "TRITON_CACHE_MANAGER": "triton_same_directory:SameDirectoryFileCacheManager"})

    @property
    def input_names(self):
        return {"model", "data", "recipe", "program", *(() if self.triton_cache_manager == "native" else ("triton_compat",))}

    @property
    def command(self):
        return (self.python, "{input:program}", *(_BINDINGS.get(item, item) for item in self.arguments))

    def capabilities(self):
        return TrainingCapabilities("pinned_program", frozenset({self.algorithm}),
            candidate_kinds=frozenset({"weights", "final_model"}),
            input_contract={"model": {"type": "artifact"},
                "data": {"type": "directory", "required_files": list(self.data_required_files),
                         "editable": "data only; the training program is fixed"},
                "program_sha256": self.program_sha256, "documentation": self.documentation,
                "output": {"required_files": list(self.required_output_files),
                           "nonempty_globs": list(self.nonempty_output_globs)}})

    def _program_text(self):
        return Path(self.program).read_text(encoding="utf-8")

    def prepare(self, *, model, data, recipe, artifacts):
        if not isinstance(model, ArtifactRef) or not isinstance(data, ArtifactRef) or not data.is_dir:
            raise ValueError("pinned training requires a model artifact and a data directory")
        artifacts.resolve(model)
        root = Path(artifacts.resolve(data))
        missing = [name for name in self.data_required_files if not (root / name).is_file()]
        if missing:
            raise TrainingInputError("the data directory lacks " + ", ".join(missing))
        if not isinstance(recipe, Mapping):
            raise ValueError("training recipe must be an object")
        recipe_ref = artifacts.add_text(json.dumps(thaw_json(freeze_json(recipe)), allow_nan=False), "recipe.json")
        program_ref = artifacts.add_text(self._program_text(), Path(self.program).name)
        if program_ref.sha256 != self.program_sha256:
            raise ValueError("staged training program differs from its configured sha256")
        inputs = {"model": model, "data": data, "recipe": recipe_ref, "program": program_ref}
        if self.triton_cache_manager != "native":
            with tempfile.TemporaryDirectory() as staging:
                compat = Path(staging) / "triton_compat"
                compat.mkdir()
                (compat / "triton_same_directory.py").write_bytes(TRITON_COMPAT.read_bytes())
                inputs["triton_compat"] = artifacts.add_path(compat, "triton_compat")
        return TrainingPlan("pinned_program", self.algorithm, inputs, self.command, self.lease,
            json_inputs=("recipe",), python=self.python, env=self.plan_env, dependencies=self.dependencies,
            metadata={"program_sha256": self.program_sha256})

    def validate_plan(self, plan, *, artifacts):
        if (not isinstance(plan, TrainingPlan) or plan.adapter != "pinned_program" or plan.algorithm != self.algorithm
                or plan.lease != self.lease or plan.command != self.command or plan.json_inputs != ("recipe",)
                or plan.python != self.python or dict(plan.env) != dict(self.plan_env)
                or dict(plan.dependencies) != dict(self.dependencies) or plan.output_subdir or plan.input_paths
                or plan.output_path != "/job/training/output" or plan.output_type != "directory"):
            raise ValueError("training plan differs from the configured pinned program")
        if set(plan.inputs) != self.input_names or not plan.inputs["data"].is_dir:
            raise ValueError("training plan inputs differ from the pinned program contract")
        if plan.inputs["program"].sha256 != self.program_sha256:
            raise ValueError("training plan program differs from its configured sha256")
        for ref in plan.inputs.values():
            artifacts.resolve(ref)
        if not isinstance(json.loads(artifacts.read_text(plan.inputs["recipe"])), dict):
            raise ValueError("training recipe must be an object")

    def validate_authorized_recipe(self, plan, expected, *, artifacts):
        if json.loads(artifacts.read_text(plan.inputs["recipe"])) != expected:
            raise ValueError("running training recipe differs from authorized changes")

    def validate_result(self, result, *, artifacts):
        if result.ok:
            root = Path(artifacts.resolve(result.candidate.artifacts[0]))
            if any(not (root / name).is_file() for name in self.required_output_files):
                raise ValueError("training output lacks required files")
            for pattern in self.nonempty_output_globs:
                if not any(path.is_file() and path.stat().st_size > 0 for path in root.glob(pattern)):
                    raise ValueError("training output lacks required nonempty artifacts")
        return result

    def train(self, plan, *, service, artifacts, parent=None):
        self.validate_plan(plan, artifacts=artifacts)
        return self.validate_result(service.run_plan(plan, parent=parent), artifacts=artifacts)

    def collect(self, plan, *, service, artifacts, lease, request_id, parent=None):
        self.validate_plan(plan, artifacts=artifacts)
        return self.validate_result(service.collect_plan(plan, lease, request_id, parent=parent), artifacts=artifacts)
