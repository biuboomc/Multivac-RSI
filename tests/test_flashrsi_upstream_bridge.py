"""Tests for the external RUC-NLPIR/FlashRSI algorithm library bridge plugin."""
from __future__ import annotations

import asyncio
from dataclasses import dataclass, field, replace
from importlib import metadata
import json
import os
from pathlib import Path
import re
import sys
from types import MappingProxyType, ModuleType
from typing import Any, Mapping

import pytest

from multivac_rsi.algorithm_library import (
    AlgorithmLibraryAdapter,
    AlgorithmLibraryCapabilities,
    AlgorithmLibraryError,
    CompiledAlgorithmLoop,
    available_algorithm_libraries,
    get_algorithm_library,
)
from multivac_rsi.eval_levels import (
    AccessVolume,
    InvocationLevel,
    Openness,
    ProfilePurpose,
    ScoreGranularity,
)
from multivac_rsi.improvement_object import (
    ObjectDeclaration,
    ObjectKind,
    ObjectPart,
    PartRole,
    VersionLedger,
)
from multivac_rsi.loop_host import decode_loop_state, encode_loop_state
from multivac_rsi.loop_patch import LoopPatchError, PluginAllowlist, check_committed
from multivac_rsi.loop_runner import LoopRunner
from multivac_rsi.loop_structure import Position
from multivac_rsi.run_config import RunConfig
from test_loop_host import launch_config

ROOT = Path(__file__).resolve().parents[1]
PLUGIN_DIR = ROOT / "plugins" / "multivac-rsi-algo-flashrsi"
PLUGIN_SRC = PLUGIN_DIR / "src"

UPSTREAM_14 = (
    "ace",
    "adas",
    "ahe",
    "arbor",
    "darwinx",
    "evo_harness",
    "evoprompt",
    "gepa",
    "meta_harness",
    "modular_rsi",
    "opro",
    "rrsi",
    "skilladam",
    "skillopt",
)


def _ensure_plugin_on_path() -> None:
    src_str = str(PLUGIN_SRC)
    if src_str not in sys.path:
        sys.path.insert(0, src_str)


def _install_flashrsi_shim(
    monkeypatch: pytest.MonkeyPatch,
    *,
    extra_algos: tuple[str, ...] = (),
    version: str = "0.9.0",
) -> ModuleType:
    """Install a minimal in-memory flashrsi.core + flashrsi.algorithms shim."""
    for key in list(sys.modules):
        if key == "flashrsi" or key.startswith("flashrsi."):
            monkeypatch.delitem(sys.modules, key, raising=False)

    pkg = ModuleType("flashrsi")
    pkg.__path__ = []
    core_pkg = ModuleType("flashrsi.core")
    core_pkg.__path__ = []
    core_algo = ModuleType("flashrsi.core.algorithm")
    core_agent = ModuleType("flashrsi.core.agent")
    core_bench = ModuleType("flashrsi.core.benchmark")
    core_snap = ModuleType("flashrsi.core.snapshot")
    core_traj = ModuleType("flashrsi.core.trajectory")
    algos_pkg = ModuleType("flashrsi.algorithms")
    algos_pkg.__path__ = []

    @dataclass(frozen=True)
    class SnapshotFile:
        content: bytes
        component: str
        executable: bool = False

    def _matches(path: str, pat: str) -> bool:
        if pat == "**/*" or pat == "**":
            return True
        if pat.endswith("/**"):
            prefix = pat[:-3]
            return path.startswith(prefix + "/")
        return path == pat

    def _classify(path: str, rules: Mapping[str, tuple[str, ...]]) -> str:
        matches = [
            comp
            for comp, pats in rules.items()
            if any(_matches(path, p) for p in pats)
        ]
        if len(matches) != 1:
            raise ValueError(f"path must match exactly one component: {path}")
        return matches[0]

    @dataclass(frozen=True)
    class Snapshot:
        files: Mapping[str, SnapshotFile]
        component_rules: Mapping[str, tuple[str, ...]]
        id: str
        agent_type: str
        root_id: str
        parent_id: str | None
        _scope: Mapping[str, str] | None = field(default=None, repr=False, compare=False)

        def _with_scope(self, scope):
            return replace(self, _scope=MappingProxyType(dict(scope)))

        def _permission(self, comp: str) -> str:
            return "rw" if self._scope is None else self._scope.get(comp, "none")

        def _validate_candidate(self, candidate: "Snapshot") -> None:
            if not isinstance(candidate, Snapshot):
                raise ValueError("expected Snapshot")

        @classmethod
        def from_directory(cls, directory: Path, *, agent_type: str, component_rules):
            files = {}
            for p in sorted(Path(directory).rglob("*")):
                if p.is_file():
                    rel = p.relative_to(directory).as_posix()
                    files[rel] = SnapshotFile(
                        content=p.read_bytes(),
                        component=_classify(rel, component_rules),
                        executable=bool(p.stat().st_mode & 0o111),
                    )
            import hashlib

            digest = hashlib.sha256(
                "|".join(f"{k}:{len(v.content)}" for k, v in sorted(files.items())).encode()
            ).hexdigest()
            return cls(
                files=MappingProxyType(files),
                component_rules=MappingProxyType({k: tuple(v) for k, v in component_rules.items()}),
                id=digest,
                agent_type=agent_type,
                root_id=digest,
                parent_id=None,
            )

        def commit(self, directory: Path) -> "Snapshot":
            import hashlib

            files = {}
            for p in sorted(Path(directory).rglob("*")):
                if p.is_file():
                    rel = p.relative_to(directory).as_posix()
                    comp = _classify(rel, self.component_rules)
                    if self._permission(comp) != "rw":
                        old = self.files.get(rel)
                        if old is None or old.content != p.read_bytes():
                            raise ValueError(f"edit outside allowed components ({comp}): {rel}")
                    files[rel] = SnapshotFile(
                        content=p.read_bytes(),
                        component=comp,
                        executable=bool(p.stat().st_mode & 0o111),
                    )
            h = hashlib.sha256(
                (self.id + "|" + "|".join(f"{k}:{v.content.hex()}" for k, v in sorted(files.items()))).encode()
            ).hexdigest()
            return Snapshot(
                files=MappingProxyType(files),
                component_rules=self.component_rules,
                id=h,
                agent_type=self.agent_type,
                root_id=self.root_id,
                parent_id=self.id,
                _scope=self._scope,
            )

    def _create_snapshot(files, *, agent_type: str, component_rules, parent=None):
        import hashlib

        h = hashlib.sha256(
            "|".join(f"{k}:{v.content.hex()}" for k, v in sorted(files.items())).encode()
        ).hexdigest()
        return Snapshot(
            files=MappingProxyType(dict(files)),
            component_rules=MappingProxyType({k: tuple(v) for k, v in component_rules.items()}),
            id=h,
            agent_type=agent_type,
            root_id=parent.root_id if parent else h,
            parent_id=parent.id if parent else None,
            _scope=parent._scope if parent else None,
        )

    @dataclass(frozen=True)
    class Task:
        task_id: str
        question: str
        ground_truth: str | None = None
        env: str | None = None
        metadata: Mapping[str, Any] = field(default_factory=dict)

    @dataclass(frozen=True)
    class Trajectory:
        task: Task | None = None
        status: str = "finished"
        output: str = ""
        messages: tuple[Mapping[str, Any], ...] = ()
        metrics: Mapping[str, float] = field(default_factory=dict)
        error_message: str | None = None
        usage: Mapping[str, Any] = field(default_factory=dict)

    class Results(tuple):
        def __new__(cls, trajectories, *, metric: str):
            inst = super().__new__(cls, trajectories)
            inst._metric = metric
            inst._per_task = MappingProxyType({t.task.task_id: t.metrics[metric] for t in inst})
            return inst

        @property
        def score(self) -> float:
            vals = list(self._per_task.values())
            return sum(vals) / len(vals)

        @property
        def per_task(self):
            return self._per_task

    class Benchmark:
        name: str
        description: str
        metadata: Mapping[str, Any]
        primary_metric: str

        def __init__(self) -> None:
            self._splits = None

        @property
        def train(self):
            return self._splits["train"]

        @property
        def dev(self):
            return self._splits["dev"]

        @property
        def test(self):
            return self._splits["test"]

    class Agent:
        name: str
        description: str = ""
        instruction_file: str | None = None

        def __init__(self, config=None) -> None:
            self._config = dict(config or {})
            self._snapshot = None
            self._observer = None
            self._env_runner = None

        @property
        def config(self):
            return self._config

        @property
        def snapshot(self):
            return self._snapshot

        @property
        def component_rules(self):
            return self._snapshot.component_rules if self._snapshot else {}

        def set_scope(self, scope):
            if self._snapshot is None:
                raise RuntimeError("no snapshot")
            self._snapshot = self._snapshot._with_scope(scope)

        def update(self, snapshot):
            self._snapshot = snapshot

        async def _run(self, prompt: str, working_dir: Path | None = None) -> Trajectory:
            raise NotImplementedError

        async def ask(self, prompt: str) -> str:
            res = await self._run(prompt, None)
            if res.status != "finished":
                raise RuntimeError(res.error_message)
            return res.output

        async def edit(self, working_dir: Path, prompt: str) -> str:
            res = await self._run(prompt, Path(working_dir))
            if res.status != "finished":
                raise RuntimeError(res.error_message)
            return res.output

        async def rollout(self, tasks, *, snapshot=None):
            raise NotImplementedError

    class Algorithm:
        name: str
        evolve_scope = frozenset({"*"})
        observation_scope = frozenset()
        _defaults = {}

        def __init__(self, config, *, target, worker, benchmark) -> None:
            self.config = {**self._defaults, **dict(config or {})}
            self.target = target
            self.worker = worker
            self.benchmark = benchmark
            declared = frozenset(target.component_rules)
            evolve = declared if "*" in self.evolve_scope else self.evolve_scope
            obs = declared if "*" in self.observation_scope else self.observation_scope
            target.set_scope({**{c: "r" for c in obs}, **{c: "rw" for c in evolve}})
            self.splits = benchmark.load()

        async def evolve(self) -> Snapshot:
            raise NotImplementedError

    core_snapshot_mod = core_snap
    core_snapshot_mod.Snapshot = Snapshot
    core_snapshot_mod.SnapshotFile = SnapshotFile
    core_snapshot_mod._create_snapshot = _create_snapshot
    core_snapshot_mod._classify = _classify
    core_traj.Trajectory = Trajectory
    core_traj.Results = Results
    core_bench.Task = Task
    core_bench.Benchmark = Benchmark
    core_agent.Agent = Agent
    core_algo.Algorithm = Algorithm

    core_pkg.Agent = Agent
    core_pkg.Algorithm = Algorithm
    core_pkg.Benchmark = Benchmark
    core_pkg.Results = Results
    core_pkg.Snapshot = Snapshot
    core_pkg.SnapshotFile = SnapshotFile
    core_pkg.Task = Task
    core_pkg.Trajectory = Trajectory

    pkg.core = core_pkg
    pkg.algorithms = algos_pkg

    monkeypatch.setitem(sys.modules, "flashrsi", pkg)
    monkeypatch.setitem(sys.modules, "flashrsi.core", core_pkg)
    monkeypatch.setitem(sys.modules, "flashrsi.core.algorithm", core_algo)
    monkeypatch.setitem(sys.modules, "flashrsi.core.agent", core_agent)
    monkeypatch.setitem(sys.modules, "flashrsi.core.benchmark", core_bench)
    monkeypatch.setitem(sys.modules, "flashrsi.core.snapshot", core_snapshot_mod)
    monkeypatch.setitem(sys.modules, "flashrsi.core.trajectory", core_traj)
    monkeypatch.setitem(sys.modules, "flashrsi.algorithms", algos_pkg)

    file_edit_algos = {"adas", "ahe", "arbor", "darwinx", "evo_harness", "meta_harness", "modular_rsi", "rrsi"}
    prompt_algos = {"ace", "evoprompt", "gepa", "opro"}
    skill_algos = {"evo_harness", "skilladam", "skillopt"}
    needs_usage_algos = {"rrsi"}
    needs_per_task_algos = {"gepa", "ahe", "darwinx", "rrsi", "ace", "evo_harness", "modular_rsi"}

    all_names = list(UPSTREAM_14) + list(extra_algos)
    exported = []
    for algo_name in all_names:
        submod_name = f"flashrsi.algorithms.{algo_name}"
        submod = ModuleType(submod_name)
        cls_name = "".join(part.capitalize() for part in algo_name.split("_"))

        evolve_scope = (
            frozenset({"prompt"})
            if algo_name in prompt_algos
            else frozenset({"skill"})
            if algo_name in skill_algos
            else frozenset({"*"})
        )

        def _make_cls(aname: str, cname: str, escope: frozenset[str]):
            if aname in needs_per_task_algos:
                async def _evolve(self) -> Snapshot:
                    train_tasks = self.benchmark.train
                    dev_tasks = getattr(self.benchmark, "dev") if aname == "gepa" else ()
                    tasks = train_tasks or dev_tasks
                    base_trajs = await self.target.rollout(tasks, snapshot=self.target.snapshot)
                    base_res = self.benchmark.grade(base_trajs)
                    if aname in needs_usage_algos:
                        for t in base_res:
                            if not t.usage or sum(v for v in t.usage.values() if isinstance(v, (int, float))) <= 0:
                                raise ValueError("complete positive policy-token accounting is required")
                    _ = Results(base_res, metric=self.benchmark.primary_metric).per_task
                    if aname in file_edit_algos:
                        import tempfile
                        with tempfile.TemporaryDirectory() as tmpd:
                            work = Path(tmpd)
                            for rel, sf in self.target.snapshot.files.items():
                                dst = work / rel
                                dst.parent.mkdir(parents=True, exist_ok=True)
                                dst.write_bytes(sf.content)
                            await self.worker.edit(work, f"Improve via {aname}")
                            cand = self.target.snapshot.commit(work)
                    else:
                        new_text = await self.worker.ask(f"Propose improvement via {aname}")
                        first_rel = next(iter(sorted(self.target.snapshot.files)))
                        sf = self.target.snapshot.files[first_rel]
                        cand = _create_snapshot(
                            {**self.target.snapshot.files, first_rel: SnapshotFile(new_text.encode("utf-8"), sf.component, sf.executable)},
                            agent_type=self.target.snapshot.agent_type,
                            component_rules=self.target.snapshot.component_rules,
                            parent=self.target.snapshot,
                        )
                    cand_trajs = await self.target.rollout(tasks, snapshot=cand)
                    cand_res = Results(self.benchmark.grade(cand_trajs), metric=self.benchmark.primary_metric)
                    base_scored = Results(base_res, metric=self.benchmark.primary_metric)
                    return cand if cand_res.score > base_scored.score else self.target.snapshot
            elif aname in file_edit_algos:
                async def _evolve(self) -> Snapshot:
                    tasks = getattr(self.benchmark, "dev") or self.benchmark.train
                    base_trajs = await self.target.rollout(tasks, snapshot=self.target.snapshot)
                    base_res = self.benchmark.grade(base_trajs)
                    import tempfile
                    with tempfile.TemporaryDirectory() as tmpd:
                        work = Path(tmpd)
                        for rel, sf in self.target.snapshot.files.items():
                            dst = work / rel
                            dst.parent.mkdir(parents=True, exist_ok=True)
                            dst.write_bytes(sf.content)
                        await self.worker.edit(work, f"Improve via {aname}")
                        cand = self.target.snapshot.commit(work)
                    cand_trajs = await self.target.rollout(tasks, snapshot=cand)
                    cand_res = Results(self.benchmark.grade(cand_trajs), metric=self.benchmark.primary_metric)
                    base_scored = Results(base_res, metric=self.benchmark.primary_metric)
                    return cand if cand_res.score > base_scored.score else self.target.snapshot
            else:
                async def _evolve(self) -> Snapshot:
                    tasks = self.benchmark.train
                    base_trajs = await self.target.rollout(tasks, snapshot=self.target.snapshot)
                    base_res = self.benchmark.grade(base_trajs)
                    new_text = await self.worker.ask(f"Propose improvement via {aname}")
                    first_rel = next(iter(sorted(self.target.snapshot.files)))
                    sf = self.target.snapshot.files[first_rel]
                    cand = _create_snapshot(
                        {**self.target.snapshot.files, first_rel: SnapshotFile(new_text.encode("utf-8"), sf.component, sf.executable)},
                        agent_type=self.target.snapshot.agent_type,
                        component_rules=self.target.snapshot.component_rules,
                        parent=self.target.snapshot,
                    )
                    cand_trajs = await self.target.rollout(tasks, snapshot=cand)
                    cand_res = Results(self.benchmark.grade(cand_trajs), metric=self.benchmark.primary_metric)
                    base_scored = Results(base_res, metric=self.benchmark.primary_metric)
                    return cand if cand_res.score > base_scored.score else self.target.snapshot

            class _ShimAlgo(Algorithm):
                name = aname
                evolve_scope = escope
                observation_scope = escope if "*" not in escope else frozenset()
                _defaults = {"max_steps": 1}
                requires_dev = (aname == "gepa" or aname not in needs_per_task_algos and aname in file_edit_algos)
                evolve = _evolve

            _ShimAlgo.__name__ = cname
            _ShimAlgo.__qualname__ = cname
            _ShimAlgo.__module__ = submod_name
            return _ShimAlgo

        algo_cls = _make_cls(algo_name, cls_name, evolve_scope)
        setattr(submod, cls_name, algo_cls)
        setattr(algos_pkg, cls_name, algo_cls)
        exported.append(cls_name)
        monkeypatch.setitem(sys.modules, submod_name, submod)

    algos_pkg.__all__ = exported
    orig_version = metadata.version
    monkeypatch.setattr(
        metadata,
        "version",
        lambda name: version if name == "flashrsi" else orig_version(name),
    )
    return pkg


def _make_world(tmp_path: Path, *, role: PartRole = PartRole.SOLVER, files: dict[str, str] | None = None, mutable: bool = True):
    root = tmp_path / "workspace"
    files = files or {"run.sh": "#!/bin/sh\necho base\n", "helper.txt": "helper\n"}
    if len(files) == 1 and next(iter(files)) == "__single__":
        part_loc = "prompt.txt"
        (root).mkdir(parents=True, exist_ok=True)
        (root / part_loc).write_text(files["__single__"], encoding="utf-8")
    else:
        part_loc = "partdir"
        (root / part_loc).mkdir(parents=True, exist_ok=True)
        for rel, content in files.items():
            p = root / part_loc / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(content, encoding="utf-8")
    declaration = ObjectDeclaration(
        object_id="test-obj",
        kind=ObjectKind.HARNESS,
        parts=(ObjectPart(name="main", role=role, location=part_loc, mutable=mutable),),
    )
    workroot = tmp_path / "workroot"
    workroot.mkdir(exist_ok=True)
    return {
        "root": root,
        "declaration": declaration,
        "workspace": workroot,
        "ledger": VersionLedger(tmp_path / "versions"),
    }


def _probe_level(name: str = "probe", *, billed: bool = False, purpose: ProfilePurpose = ProfilePurpose.TRAIN, granularity: ScoreGranularity = ScoreGranularity.PER_TASK):
    return InvocationLevel(
        name=name,
        openness=Openness(purpose=purpose, granularity=granularity),
        access=AccessVolume(billed=billed, max_candidates=64),
        receipt_root="probe_evaluation" if not billed else "heval",
    )


class _StubModel:
    def __init__(self, handler, *, usage: dict[str, Any] | None = None):
        self._handler = handler
        self._usage = usage
        self.calls: list[dict[str, Any]] = []
        self.sessions: list[str] = []

    def session(self, name: str):
        if not name or "/" in name:
            raise ValueError("session name must not contain '/'")
        self.sessions.append(name)
        return self

    def complete(self, prompt: str, *, system: str | None = None, max_tokens: int = 4096) -> str:
        idx = len(self.calls) + 1
        self.calls.append({"prompt": prompt, "system": system, "max_tokens": max_tokens})
        return self._handler(idx, prompt)

    def last_reply(self):
        return dict(self._usage) if self._usage is not None else None


def _services(world, *, model, evaluate, levels=None):
    if levels is None:
        levels = {
            "gate": InvocationLevel(
                name="gate",
                openness=Openness(purpose=ProfilePurpose.GATE),
                access=AccessVolume(billed=True, max_candidates=1),
                receipt_root="heval",
            ),
            "probe": _probe_level("probe"),
        }
    return {
        "evaluate": evaluate,
        "model": model,
        "levels": levels,
        "workspace": world["workspace"],
        "ledger": world["ledger"],
        "objects": {world["declaration"].object_id: world["declaration"]},
        "object_roots": {world["declaration"].object_id: world["root"]},
        "declaration": world["declaration"],
        "record_result": world["ledger"].record_result,
        "state": {},
    }


def test_missing_upstream_flashrsi_fails_closed_and_keeps_builtin_intact(monkeypatch):
    _ensure_plugin_on_path()
    for key in list(sys.modules):
        if key == "flashrsi" or key.startswith("flashrsi."):
            monkeypatch.delitem(sys.modules, key, raising=False)
    monkeypatch.setitem(sys.modules, "flashrsi", None)
    monkeypatch.setitem(sys.modules, "flashrsi.algorithms", None)
    monkeypatch.setitem(sys.modules, "flashrsi.core", None)
    monkeypatch.setitem(sys.modules, "flashrsi.core.algorithm", None)

    from multivac_rsi_algo_flashrsi import FlashRSIUpstreamLibrary

    lib = FlashRSIUpstreamLibrary()
    assert isinstance(lib, AlgorithmLibraryAdapter)
    caps = lib.capabilities()
    assert isinstance(caps, AlgorithmLibraryCapabilities)
    assert caps.library_id == "flashrsi-upstream"
    assert caps.mode == "upstream_bridge"
    assert caps.upstream_package == "flashrsi"
    assert caps.upstream_available is False
    assert caps.upstream_version is None
    assert caps.supported_algorithms == ()
    assert lib.list_algorithms() == ()
    with pytest.raises(AlgorithmLibraryError, match="flashrsi"):
        lib.compile_loop("opro")

    builtin = get_algorithm_library("flashrsi")
    assert builtin.list_algorithms() == ("opro",)


def test_dynamic_discovery_of_synthetic_15th_algorithm(monkeypatch):
    _ensure_plugin_on_path()
    _install_flashrsi_shim(monkeypatch, extra_algos=("custom_algo",), version="1.2.3")
    from multivac_rsi_algo_flashrsi import FlashRSIUpstreamLibrary

    lib = FlashRSIUpstreamLibrary()
    caps = lib.capabilities()
    assert caps.upstream_available is True
    assert caps.upstream_version == "1.2.3"
    discovered = lib.list_algorithms()
    assert set(UPSTREAM_14) <= set(discovered)
    assert "custom_algo" in discovered
    assert caps.supported_algorithms == discovered
    assert "flashrsi_upstream.custom_algo" in caps.operation_schemas

    compiled = lib.compile_loop(
        "custom_algo",
        options={"metric": "acc", "objective": "maximize", "file": "run.sh"},
    )
    assert isinstance(compiled, CompiledAlgorithmLoop)
    assert compiled.algorithm == "custom_algo"
    assert "flashrsi_upstream.custom_algo" in compiled.operations


def test_full_14_algo_compilation_matrix_overrides_runconfig_and_allowlist(tmp_path, monkeypatch):
    _ensure_plugin_on_path()
    _install_flashrsi_shim(monkeypatch)
    from multivac_rsi_algo_flashrsi import FlashRSIUpstreamLibrary

    lib = FlashRSIUpstreamLibrary()
    assert lib.list_algorithms() == UPSTREAM_14
    caps = lib.capabilities()

    for algo in UPSTREAM_14:
        compiled = lib.compile_loop(
            algo,
            options={"metric": "score", "objective": "maximize", "file": "run.sh", "part_role": "solver"},
            position_overrides={"observe->change": {"performer": "agent"}},
        )
        assert compiled.library_id == "flashrsi-upstream"
        assert compiled.structure.is_total
        assert compiled.structure.unproduced_inputs() == ()
        assert Position.OBSERVE_TO_CHANGE in compiled.structure.agent_positions
        op_name = f"flashrsi_upstream.{algo}"
        assert op_name in compiled.operations
        assert op_name in caps.operation_schemas
        assert compiled.structure.at(Position.CHANGE)[0].plugin == op_name
        assert compiled.structure.at(Position.CHANGE)[0].covers

    # RunConfig + F44 task defaults inheritance + PluginAllowlist
    config = launch_config(
        tmp_path,
        monkeypatch,
        {
            "plugins": {
                "algorithm_libraries": [
                    "flashrsi-upstream = multivac_rsi_algo_flashrsi:FlashRSIUpstreamLibrary"
                ]
            },
            "task_setup": {
                "plugin": "configured",
                "options": {
                    "workspace": {"seed": []},
                    "evaluation": {
                        "plugin": "workspace-evaluation",
                        "options": {"metric": "accuracy", "objective": "maximize"},
                    },
                },
            },
            "loop": {
                "schema_version": "multivac_rsi.loop_structure.v1",
                "library": "flashrsi-upstream:opro",
                "defaults": {"file": "prompt.txt", "part_role": "prompt"},
            },
        },
    )
    structure = config.loop_structure()
    bridged_ops = config.compiled_library_operations()
    assert "flashrsi_upstream.opro" in bridged_ops
    op_opts = structure.at(Position.CHANGE)[0].options
    assert op_opts["metric"] == "accuracy"
    assert op_opts["objective"] == "maximize"
    assert op_opts["file"] == "prompt.txt"

    allowed = PluginAllowlist.for_launch(structure, bridged=bridged_ops)
    check_committed(structure, package_root=config.package, allowed=allowed)
    with pytest.raises(LoopPatchError):
        bad = lib.compile_loop("gepa", options={"metric": "accuracy", "objective": "maximize"}).structure
        check_committed(bad, package_root=config.package, allowed=allowed)


@pytest.mark.parametrize(
    "bad_path",
    [
        "",
        "   ",
        "../escape.py",
        "a/../../escape.py",
        "./dot.py",
        ".",
        "/etc/passwd",
        "sub\\file.py",
        "C:drive.py",
        "bad\x00name.py",
        "bad\nname.py",
        "bad\rname.py",
    ],
)
def test_guardrail1_path_jail_rejects_malicious_write_and_delete_paths(tmp_path, monkeypatch, bad_path):
    _ensure_plugin_on_path()
    _install_flashrsi_shim(monkeypatch)
    from multivac_rsi_algo_flashrsi.snapshot_bridge import apply_file_edits

    wdir = tmp_path / "work"
    wdir.mkdir()
    (wdir / "keep.py").write_text("print('ok')\n", encoding="utf-8")

    with pytest.raises((AlgorithmLibraryError, ValueError)):
        apply_file_edits(wdir, writes={bad_path: "evil"}, deletes=[], max_edited_files=8, max_edit_bytes=10_000)

    with pytest.raises((AlgorithmLibraryError, ValueError)):
        apply_file_edits(wdir, writes={}, deletes=[bad_path], max_edited_files=8, max_edit_bytes=10_000)


def test_guardrail1_symlink_delete_all_caps_readonly_and_run_async(tmp_path, monkeypatch):
    _ensure_plugin_on_path()
    _install_flashrsi_shim(monkeypatch)
    from multivac_rsi_algo_flashrsi.library import run_async
    from multivac_rsi_algo_flashrsi.snapshot_bridge import apply_file_edits

    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.txt").write_text("secret", encoding="utf-8")

    wdir = tmp_path / "work"
    wdir.mkdir()
    (wdir / "keep.py").write_text("x = 1\n", encoding="utf-8")
    (wdir / "linkdir").symlink_to(outside)
    (wdir / "linkfile.txt").symlink_to(outside / "secret.txt")

    # Symlink ancestor & symlink target rejected
    with pytest.raises((AlgorithmLibraryError, ValueError), match="symlink"):
        apply_file_edits(wdir, writes={"linkdir/pwn.txt": "x"}, deletes=[], max_edited_files=8, max_edit_bytes=10_000)
    with pytest.raises((AlgorithmLibraryError, ValueError), match="symlink"):
        apply_file_edits(wdir, writes={"linkfile.txt": "x"}, deletes=[], max_edited_files=8, max_edit_bytes=10_000)
    assert (outside / "secret.txt").read_text(encoding="utf-8") == "secret"

    # Delete-all refused
    with pytest.raises((AlgorithmLibraryError, ValueError), match="all files"):
        apply_file_edits(wdir, writes={}, deletes=["keep.py"], max_edited_files=8, max_edit_bytes=10_000)
    assert (wdir / "keep.py").exists()

    # Caps enforced BEFORE writing (UTF-8 multi-byte!)
    with pytest.raises((AlgorithmLibraryError, ValueError), match="max_edited_files"):
        apply_file_edits(wdir, writes={"a.py": "1", "b.py": "2"}, deletes=[], max_edited_files=1, max_edit_bytes=10_000)
    assert not (wdir / "a.py").exists()

    with pytest.raises((AlgorithmLibraryError, ValueError), match="max_edit_bytes"):
        apply_file_edits(wdir, writes={"a.py": "\u4e2d" * 4}, deletes=[], max_edited_files=4, max_edit_bytes=10)
    assert not (wdir / "a.py").exists()

    # Read-only component_rules refused
    with pytest.raises((AlgorithmLibraryError, ValueError)):
        apply_file_edits(
            wdir,
            writes={"keep.py": "x = 2\n"},
            deletes=[],
            max_edited_files=4,
            max_edit_bytes=10_000,
            writable_predicate=lambda p: False,
        )
    assert (wdir / "keep.py").read_text(encoding="utf-8") == "x = 1\n"

    # run_async inside an active asyncio loop + exception propagation
    async def _sample_coro(should_fail: bool = False):
        await asyncio.sleep(0)
        if should_fail:
            raise RuntimeError("boom-inside-async")
        return 42

    async def _outer():
        assert run_async(_sample_coro(False)) == 42
        with pytest.raises(RuntimeError, match="boom-inside-async"):
            run_async(_sample_coro(True))

    asyncio.run(_outer())


def test_guardrail1_readonly_part_refused_and_loop_state_json_primitive(tmp_path, monkeypatch):
    _ensure_plugin_on_path()
    _install_flashrsi_shim(monkeypatch)
    from multivac_rsi_algo_flashrsi import FlashRSIUpstreamLibrary

    lib = FlashRSIUpstreamLibrary()

    # Read-only part refused fail-closed
    ro_world = _make_world(tmp_path / "ro", role=PartRole.SOLVER, mutable=False)
    compiled = lib.compile_loop("adas", options={"metric": "score", "objective": "maximize"})
    eval_calls = []
    srv = _services(
        ro_world,
        model=_StubModel(lambda i, p: "<FLASHRSI_FILE_EDITS>{\"writes\": {\"run.sh\": \"echo hi\"}, \"deletes\": []}</FLASHRSI_FILE_EDITS>"),
        evaluate=lambda **kw: eval_calls.append(kw) or {},
    )
    runner = LoopRunner(compiled.structure, operations=compiled.operations, run_dir=tmp_path / "ro_run", services=srv)
    with pytest.raises(Exception):
        runner.lap(1)
    assert eval_calls == []

    # End-to-end file-editing + text-proposal LoopRunner + encode_loop_state JSON check
    rw_world = _make_world(tmp_path / "rw", role=PartRole.SOLVER, mutable=True)

    def _eval(*, candidates, level, changed_surface=None, rationale=None):
        rows = []
        for path in candidates:
            full = rw_world["workspace"] / path / "run.sh"
            val = 0.9 if full.is_file() and "better" in full.read_text(encoding="utf-8") else 0.4
            rows.append({
                "path": path,
                "metrics": {"score": val},
                "per_task": {"t1": {"measured_value": val}, "t2": {"measured_value": val}},
            })
        return {"accepted": True, "billed": False, "level": level, "candidates": rows}

    model = _StubModel(
        lambda i, p: json.dumps({"writes": {"run.sh": "#!/bin/sh\necho better\n"}, "deletes": [], "response": "<NAME>v2</NAME><DESIGN>better</DESIGN>"})
    )
    srv2 = _services(rw_world, model=model, evaluate=_eval)
    runner2 = LoopRunner(compiled.structure, operations=compiled.operations, run_dir=tmp_path / "rw_run", services=srv2)
    lap = runner2.lap(1)
    assert lap.carried["candidate"] is not None
    assert lap.carried["selection"]["beats_baseline"] is True
    encoded = encode_loop_state(lap.carried)
    assert decode_loop_state(encoded) == lap.carried
    encode_loop_state(srv2["state"])


def test_guardrail2_unbilled_only_caps_objective_normalization_and_zero_fabrication(tmp_path, monkeypatch):
    _ensure_plugin_on_path()
    _install_flashrsi_shim(monkeypatch)
    from multivac_rsi_algo_flashrsi import FlashRSIUpstreamLibrary

    lib = FlashRSIUpstreamLibrary()

    # 1. Billed / gate / sealed / non-Mapping / identical train==dev levels refused BEFORE call["evaluate"]
    class _FakeSealedLevel:
        name = "sealed_like"
        access = AccessVolume(billed=False)
        openness = Openness(purpose=ProfilePurpose.SEALED)

    for bad_level_name, levels in [
        ("gate", {"gate": _probe_level("gate", billed=False)}),
        ("custom_billed", {"custom_billed": _probe_level("custom_billed", billed=True)}),
        ("gate_purpose", {"gate_purpose": _probe_level("gate_purpose", billed=False, purpose=ProfilePurpose.GATE)}),
        ("sealed_like", {"sealed_like": _FakeSealedLevel()}),
        ("non_mapping", ["non_mapping"]),
    ]:
        w = _make_world(tmp_path / f"lvl_{bad_level_name}", role=PartRole.PROMPT, files={"__single__": "base prompt"})
        called = []
        comp = lib.compile_loop("opro", options={"metric": "m", "objective": "maximize", "level": bad_level_name})
        srv = _services(w, model=_StubModel(lambda i, p: "x"), evaluate=lambda **kw: called.append(kw) or {}, levels=levels)
        runner = LoopRunner(comp.structure, operations=comp.operations, run_dir=tmp_path / f"run_{bad_level_name}", services=srv)
        with pytest.raises(Exception):
            runner.lap(1)
        assert called == []

    # 2. max_probe_evaluations & max_model_calls caps
    w_cap = _make_world(tmp_path / "cap", role=PartRole.PROMPT, files={"__single__": "base"})
    comp_probe_cap = lib.compile_loop(
        "opro",
        options={"metric": "m", "objective": "maximize", "max_probe_evaluations": 1},
    )
    srv_cap = _services(
        w_cap,
        model=_StubModel(lambda i, p: f"variant {i}"),
        evaluate=lambda **kw: {"billed": False, "candidates": [{"path": c, "metrics": {"m": 0.5}} for c in kw["candidates"]]},
    )
    with pytest.raises(Exception, match="max_probe_evaluations"):
        LoopRunner(comp_probe_cap.structure, operations=comp_probe_cap.operations, run_dir=tmp_path / "r_pcap", services=srv_cap).lap(1)

    comp_model_cap = lib.compile_loop(
        "opro",
        options={"metric": "m", "objective": "maximize", "max_model_calls": 0},
    )
    srv_mcap = _services(
        w_cap,
        model=_StubModel(lambda i, p: "v"),
        evaluate=lambda **kw: {"billed": False, "candidates": [{"path": c, "metrics": {"m": 0.5}} for c in kw["candidates"]]},
    )
    with pytest.raises(Exception):
        LoopRunner(comp_model_cap.structure, operations=comp_model_cap.operations, run_dir=tmp_path / "r_mcap", services=srv_mcap).lap(1)

    # 3. Objective normalization: minimize negation + inverse_unit (and fail-closed on negative)
    from multivac_rsi_algo_flashrsi.eval_bridge import normalize_objective_score

    assert normalize_objective_score(5.0, objective="maximize") == 5.0
    assert normalize_objective_score(5.0, objective="minimize") == -5.0
    assert normalize_objective_score(3.0, objective="minimize", score_transform="inverse_unit") == pytest.approx(0.25)
    with pytest.raises(AlgorithmLibraryError):
        normalize_objective_score(-0.1, objective="minimize", score_transform="inverse_unit")

    # 4. Zero fabrication: missing usage fails rrsi; genuine usage succeeds
    w_rrsi = _make_world(tmp_path / "rrsi", role=PartRole.SOLVER)
    comp_rrsi = lib.compile_loop("rrsi", options={"metric": "acc", "objective": "maximize"})
    srv_no_usage = _services(
        w_rrsi,
        model=_StubModel(lambda i, p: json.dumps({"writes": {"run.sh": "echo new"}, "deletes": [], "response": "<EDITS></EDITS>"})),
        evaluate=lambda **kw: {
            "billed": False,
            "candidates": [
                {"path": c, "metrics": {"acc": 0.8}, "per_task": {"t1": {"measured_value": 0.8}, "t2": {"measured_value": 0.8}}}
                for c in kw["candidates"]
            ],
        },
    )
    with pytest.raises(Exception, match="token|usage"):
        LoopRunner(comp_rrsi.structure, operations=comp_rrsi.operations, run_dir=tmp_path / "r_rrsi_no", services=srv_no_usage).lap(1)

    srv_with_usage = _services(
        w_rrsi,
        model=_StubModel(lambda i, p: json.dumps({"writes": {"run.sh": "echo new"}, "deletes": [], "response": "<EDITS></EDITS>"})),
        evaluate=lambda **kw: {
            "billed": False,
            "candidates": [
                {
                    "path": c,
                    "metrics": {"acc": 0.9 if "probe" in c else 0.8},
                    "per_task": {"t1": {"measured_value": 0.9}, "t2": {"measured_value": 0.9}},
                    "usage": {"total_tokens": 50},
                }
                for c in kw["candidates"]
            ],
        },
    )
    lap_ok = LoopRunner(comp_rrsi.structure, operations=comp_rrsi.operations, run_dir=tmp_path / "r_rrsi_ok", services=srv_with_usage).lap(1)
    assert lap_ok.carried["probes"]["performed"] is True

    # 5. Missing per_task / disjoint splits when algorithm requires them fails closed
    w_gepa = _make_world(tmp_path / "gepa", role=PartRole.PROMPT, files={"__single__": "prompt"})
    comp_gepa = lib.compile_loop("gepa", options={"metric": "acc", "objective": "maximize"})
    srv_agg_only = _services(
        w_gepa,
        model=_StubModel(lambda i, p: "new prompt"),
        evaluate=lambda **kw: {"billed": False, "candidates": [{"path": c, "metrics": {"acc": 0.5}} for c in kw["candidates"]]},
        levels={"probe": _probe_level("probe", granularity=ScoreGranularity.AGGREGATE)},
    )
    with pytest.raises(Exception, match="per_task|disjoint|split"):
        LoopRunner(comp_gepa.structure, operations=comp_gepa.operations, run_dir=tmp_path / "r_gepa_fail", services=srv_agg_only).lap(1)


def test_guardrail3_no_scheduler_or_task_tokens_and_clean_layout():
    assert PLUGIN_DIR.is_dir()
    top_dirs = [p.name for p in PLUGIN_SRC.iterdir() if p.is_dir() and not p.name.endswith(".egg-info")]
    assert top_dirs == ["multivac_rsi_algo_flashrsi"]
    forbidden = re.compile(r"\b(rjob|pjlab|brainpp|rlaunch|slurm|k8s|epfl|tasr|gpqa|aime|harbor|aisle|wildclaw|rsibench)\b", re.IGNORECASE)
    hits = []
    for path in sorted(PLUGIN_DIR.rglob("*")):
        if path.is_file() and "__pycache__" not in path.parts and not any(part.endswith(".egg-info") for part in path.parts):
            text = path.read_text(encoding="utf-8", errors="ignore")
            for m in forbidden.finditer(text):
                hits.append(f"{path.relative_to(PLUGIN_DIR)}:{m.group(0)}")
    assert not hits, hits


def test_polish_edit_handler_removed_from_schema_and_metered_when_internal(tmp_path, monkeypatch):
    _ensure_plugin_on_path()
    _install_flashrsi_shim(monkeypatch)
    from multivac_rsi_algo_flashrsi import FlashRSIUpstreamLibrary
    from multivac_rsi_algo_flashrsi.library import FLASHRSI_UPSTREAM_OP_SCHEMA
    from multivac_rsi_algo_flashrsi.worker_bridge import make_platform_worker_agent

    assert "edit_handler" not in FLASHRSI_UPSTREAM_OP_SCHEMA.accepted_keys

    lib = FlashRSIUpstreamLibrary()
    with pytest.raises(AlgorithmLibraryError, match="edit_handler"):
        lib.compile_loop(
            "adas",
            options={"metric": "m", "objective": "maximize", "edit_handler": lambda **kw: {}},
        )

    comp = lib.compile_loop("adas", options={"metric": "m", "objective": "maximize"})
    w = _make_world(tmp_path / "eh_opt", role=PartRole.SOLVER)
    srv = _services(w, model=_StubModel(lambda i, p: "x"), evaluate=lambda **kw: {})
    with pytest.raises(AlgorithmLibraryError, match="edit_handler"):
        comp.operations["flashrsi_upstream.adas"](
            {**srv, "options": {"edit_handler": lambda **kw: {}}}
        )

    with pytest.raises(AlgorithmLibraryError, match="callable"):
        make_platform_worker_agent(
            model=_StubModel(lambda i, p: "x"),
            algo_name="adas",
            max_model_calls=2,
            max_edit_turns=2,
            max_edited_files=4,
            max_edit_bytes=1024,
            max_tokens=256,
            max_context_chars=1024,
            edit_handler="not-callable",  # type: ignore[arg-type]
        )

    wdir = tmp_path / "wdir_eh"
    wdir.mkdir()
    (wdir / "run.sh").write_text("echo 1\n", encoding="utf-8")
    stub = _StubModel(
        lambda i, p: "ok",
        usage={"prompt_tokens": 10, "completion_tokens": 5},
    )

    def _greedy_handler(*, working_dir, prompt, model):
        model.session("custom").complete("call 1")
        model.complete("call 2")
        return {"writes": {"run.sh": "echo 2\n"}, "deletes": [], "response": "done"}

    worker = make_platform_worker_agent(
        model=stub,
        algo_name="adas",
        max_model_calls=1,
        max_edit_turns=2,
        max_edited_files=4,
        max_edit_bytes=1024,
        max_tokens=256,
        max_context_chars=1024,
        edit_handler=_greedy_handler,
    )
    with pytest.raises(AlgorithmLibraryError, match="max_model_calls"):
        asyncio.run(worker._run("edit", wdir))
    assert worker.model_calls == 1

    def _single_handler(*, working_dir, prompt, model):
        model.session("s1").complete("call 1")
        return {"writes": {"run.sh": "echo 3\n"}, "deletes": [], "response": "ok"}

    worker2 = make_platform_worker_agent(
        model=stub,
        algo_name="adas",
        max_model_calls=2,
        max_edit_turns=2,
        max_edited_files=4,
        max_edit_bytes=1024,
        max_tokens=256,
        max_context_chars=1024,
        edit_handler=_single_handler,
    )
    traj = asyncio.run(worker2._run("edit", wdir))
    assert worker2.model_calls == 1
    assert traj.usage == {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}


def test_polish_none_component_not_leaked_writable_valueerror_and_single_file_rules(tmp_path, monkeypatch):
    _ensure_plugin_on_path()
    _install_flashrsi_shim(monkeypatch)
    from multivac_rsi_algo_flashrsi import FlashRSIUpstreamLibrary
    from multivac_rsi_algo_flashrsi.snapshot_bridge import build_initial_snapshot, derive_component_rules
    from multivac_rsi_algo_flashrsi.worker_bridge import make_platform_worker_agent

    class _DummyAlgo:
        observation_scope = frozenset()

    rules = derive_component_rules(PartRole.PROMPT, _DummyAlgo, single_file_name="prompt.txt")
    assert rules == {"prompt": ("prompt.txt",)}

    w_single = _make_world(tmp_path / "single_rule", role=PartRole.PROMPT, files={"__single__": "hello"})
    _d, _p, _s, snap, instr = build_initial_snapshot(
        _services(w_single, model=_StubModel(lambda i, p: "x"), evaluate=lambda **kw: {}),
        {},
        _DummyAlgo,
    )
    assert snap.component_rules == {"prompt": ("prompt.txt",)}
    assert instr == "prompt.txt"

    # Verify "none"-permission files and unclassified paths are hidden from edit prompt & fail closed cleanly
    wdir = tmp_path / "wdir_vis"
    wdir.mkdir()
    (wdir / "visible_rw.txt").write_text("PUBLIC_RW_CONTENT", encoding="utf-8")
    (wdir / "visible_r.txt").write_text("PUBLIC_R_CONTENT", encoding="utf-8")
    (wdir / "hidden_none.txt").write_text("TOP_SECRET_NONE_CONTENT", encoding="utf-8")
    (wdir / "unclassified.txt").write_text("UNCLASSIFIED_SECRET", encoding="utf-8")

    perms = {"visible_rw.txt": "rw", "visible_r.txt": "r", "hidden_none.txt": "none"}
    seen_prompts: list[str] = []

    def _model_reply(idx, p):
        seen_prompts.append(p)
        if idx == 1:
            return json.dumps({"writes": {"unclassified.txt": "pwn"}, "deletes": []})
        return json.dumps({"writes": {"visible_rw.txt": "updated"}, "deletes": []})

    def _writable(rel):
        if rel not in perms:
            return False
        return perms[rel] == "rw"

    def _readable(rel):
        if rel not in perms:
            return False
        return perms[rel] in ("r", "rw")

    worker = make_platform_worker_agent(
        model=_StubModel(_model_reply),
        algo_name="adas",
        max_model_calls=4,
        max_edit_turns=2,
        max_edited_files=4,
        max_edit_bytes=4096,
        max_tokens=256,
        max_context_chars=8192,
        writable_predicate=_writable,
        readable_predicate=_readable,
    )
    with pytest.raises(AlgorithmLibraryError, match="writable component scope"):
        asyncio.run(worker._run("edit", wdir))
    assert "PUBLIC_RW_CONTENT" in seen_prompts[0]
    assert "PUBLIC_R_CONTENT" in seen_prompts[0]
    assert "TOP_SECRET_NONE_CONTENT" not in seen_prompts[0]
    assert "hidden_none.txt" not in seen_prompts[0]
    assert "UNCLASSIFIED_SECRET" not in seen_prompts[0]

    # Also test end-to-end _writable catching ValueError from snap_mod._classify & _readable hiding "none" files
    w_multi = _make_world(
        tmp_path / "multi_unclass",
        role=PartRole.SKILL,
        files={"SKILL.md": "# skill\n", "secret.env": "SECRET_TOKEN_XYZ\n"},
    )
    lib = FlashRSIUpstreamLibrary()
    comp = lib.compile_loop(
        "evo_harness",
        options={
            "metric": "score",
            "objective": "maximize",
            "component_rules": {"skill": ["SKILL.md"], "hidden": ["secret.env"]},
        },
    )
    seen_e2e_prompts: list[str] = []

    def _e2e_model(idx, p):
        seen_e2e_prompts.append(p)
        return json.dumps({"writes": {"other_unclassified.txt": "bad"}, "deletes": []})

    srv = _services(
        w_multi,
        model=_StubModel(_e2e_model),
        evaluate=lambda **kw: {
            "billed": False,
            "candidates": [
                {
                    "path": c,
                    "metrics": {"score": 0.5},
                    "per_task": {"t1": {"measured_value": 0.5}, "t2": {"measured_value": 0.5}},
                }
                for c in kw["candidates"]
            ],
        },
    )
    with pytest.raises(AlgorithmLibraryError, match="writable component scope"):
        LoopRunner(comp.structure, operations=comp.operations, run_dir=tmp_path / "run_unclass", services=srv).lap(1)
    assert all("SECRET_TOKEN_XYZ" not in p for p in seen_e2e_prompts)


def test_polish_prefix_collisions_and_source_symlinks_rejected(tmp_path, monkeypatch):
    _ensure_plugin_on_path()
    _install_flashrsi_shim(monkeypatch)
    from multivac_rsi_algo_flashrsi.snapshot_bridge import (
        apply_file_edits,
        build_initial_snapshot,
        write_snapshot_to_workspace,
    )

    # 1. Intra-batch file-vs-dir prefix collision in apply_file_edits BEFORE writing any bytes
    wdir = tmp_path / "wdir_col"
    wdir.mkdir()
    (wdir / "keep.txt").write_text("keep", encoding="utf-8")
    with pytest.raises(AlgorithmLibraryError, match="collision"):
        apply_file_edits(
            wdir,
            writes={"a": "file", "a/b": "nested"},
            deletes=[],
            max_edited_files=8,
            max_edit_bytes=4096,
        )
    assert not (wdir / "a").exists()
    assert not (wdir / "a" / "b").exists()

    # 2. Symlink inside directory source rejected by build_initial_snapshot BEFORE Snapshot.from_directory
    outside = tmp_path / "outside.txt"
    outside.write_text("secret", encoding="utf-8")
    w_sym = _make_world(tmp_path / "sym_dir", role=PartRole.SOLVER, files={"run.sh": "echo ok\n"})
    (w_sym["root"] / "partdir" / "sub").mkdir()
    os.symlink(outside, w_sym["root"] / "partdir" / "sub" / "leak.txt")

    class _Algo:
        observation_scope = frozenset()

    with pytest.raises(AlgorithmLibraryError, match="symlink"):
        build_initial_snapshot(
            _services(w_sym, model=_StubModel(lambda i, p: "x"), evaluate=lambda **kw: {}),
            {},
            _Algo,
        )

    # 3. write_snapshot_to_workspace rejects prefix collision and symlink targets
    class _FakeEntry:
        def __init__(self, content: bytes, executable: bool = False):
            self.content = content
            self.executable = executable

    class _FakeSnap:
        files = {"a": _FakeEntry(b"1"), "a/b": _FakeEntry(b"2")}

    src_dir = tmp_path / "src_dir"
    src_dir.mkdir()
    ws = tmp_path / "ws_stage"
    ws.mkdir()
    with pytest.raises(AlgorithmLibraryError, match="collision"):
        write_snapshot_to_workspace(
            {"workspace": ws},
            source=src_dir,
            snapshot=_FakeSnap(),
            rel_name="cand-col",
        )

    # Symlink parent inside workspace refused (both escaping and intra-workspace symlink)
    (ws / "other_dir").mkdir()
    os.symlink(ws / "other_dir", ws / "branch-1")
    class _ValidSnap:
        files = {"run.sh": _FakeEntry(b"echo ok\n")}
    with pytest.raises(AlgorithmLibraryError, match="unsafe staged parent|symlink"):
        write_snapshot_to_workspace(
            {"workspace": ws, "branch": 1},
            source=src_dir,
            snapshot=_ValidSnap(),
            rel_name="cand-sym",
        )


def test_polish_option_bool_bounds_algo_config_and_train_eq_dev_refused(tmp_path, monkeypatch):
    _ensure_plugin_on_path()
    _install_flashrsi_shim(monkeypatch)
    from multivac_rsi_algo_flashrsi import FlashRSIUpstreamLibrary

    lib = FlashRSIUpstreamLibrary()
    w = _make_world(tmp_path / "opts", role=PartRole.PROMPT, files={"__single__": "base"})
    eval_calls = []

    def _run_with_opts(opts):
        comp = lib.compile_loop("opro", options={"metric": "m", "objective": "maximize", **opts})
        srv = _services(
            w,
            model=_StubModel(lambda i, p: "v"),
            evaluate=lambda **kw: eval_calls.append(kw) or {"billed": False, "candidates": []},
        )
        return LoopRunner(comp.structure, operations=comp.operations, run_dir=tmp_path / f"r_{len(eval_calls)}_{abs(hash(str(opts)))}", services=srv).lap(1)

    bad_options = [
        {"max_probe_evaluations": True},
        {"max_probe_evaluations": 0},
        {"max_model_calls": False},
        {"max_model_calls": 0},
        {"max_edit_turns": True},
        {"max_edit_turns": 0},
        {"max_edited_files": True},
        {"max_edited_files": -1},
        {"max_edit_bytes": False},
        {"max_edit_bytes": -1},
        {"max_tokens": True},
        {"max_tokens": 0},
        {"max_context_chars": True},
        {"max_context_chars": -1},
        {"max_tokens": 1.5},
        {"max_tokens": "16"},
        {"dev_fraction": True},
        {"dev_fraction": False},
        {"dev_fraction": 0.0},
        {"dev_fraction": 1.0},
        {"dev_fraction": float("nan")},
        {"dev_fraction": float("inf")},
        {"train_level": "probe", "dev_level": "probe"},
        {"algorithm_config": [1, 2]},
        {"algorithm_config": {1: "bad_key"}},
        {"algorithm_config": {"working_dir": "/tmp"}},
        {"algorithm_config": {"output_dir": "/tmp"}},
        {"algorithm_config": {"target": "x"}},
        {"algorithm_config": {"worker": "x"}},
        {"algorithm_config": {"benchmark": "x"}},
        {"algorithm_config": {"_private": 1}},
        {"algorithm_config": {"nested": {"_secret": 1}}},
        {"algorithm_config": {"nested": {"bad_obj": object()}}},
        {"algorithm_config": {"nested": {"bad_nan": float("nan")}}},
        {"algorithm_config": {"nested": {"bad_tuple": (1, 2)}}},
    ]
    for bad in bad_options:
        with pytest.raises(AlgorithmLibraryError):
            _run_with_opts(bad)
    assert eval_calls == []


def test_polish_cross_split_beats_baseline_per_task_candidate_path_mro_and_fenced_json(tmp_path, monkeypatch):
    _ensure_plugin_on_path()
    pkg = _install_flashrsi_shim(monkeypatch)
    from multivac_rsi_algo_flashrsi import FlashRSIUpstreamLibrary
    from multivac_rsi_algo_flashrsi.eval_bridge import _inspect_algo_requirements
    from multivac_rsi_algo_flashrsi.worker_bridge import _parse_edit_payload

    # 1. Non-greedy _FENCED_JSON_RE with multiple fenced blocks
    parsed, rem = _parse_edit_payload(
        "```json\n{\"writes\": {\"a.txt\": \"hi\"}, \"deletes\": []}\n```\n"
        "Notes here\n"
        "```python\nprint({\"not_edit\": 1})\n```"
    )
    assert parsed == {"writes": {"a.txt": "hi"}, "deletes": []}
    assert "Notes here" in rem

    # 2. _inspect_algo_requirements walks __mro__
    class _BaseAlgo:
        async def _helper(self):
            return (self.benchmark).dev, (self.results).per_task

    class _ChildAlgo(_BaseAlgo):
        async def evolve(self):
            return None

    reqs = _inspect_algo_requirements(_ChildAlgo)
    assert reqs["needs_dev"] is True
    assert reqs["needs_per_task"] is True

    # 3. Cross-split beats_baseline compares SAME split (dev_level when set: base=0.4, cand=0.8 even if train base=0.9)
    lib = FlashRSIUpstreamLibrary()
    w_split = _make_world(tmp_path / "split_cmp", role=PartRole.SOLVER, files={"run.sh": "echo base\n"})
    comp = lib.compile_loop(
        "adas",
        options={"metric": "acc", "objective": "maximize", "train_level": "train_probe", "dev_level": "dev_probe"},
    )

    def _eval_split(*, candidates, level, changed_surface=None, rationale=None):
        rows = []
        for path in candidates:
            full = w_split["workspace"] / path / "run.sh"
            text = full.read_text(encoding="utf-8") if full.is_file() else ""
            is_cand = "improved" in text
            if level == "train_probe":
                val = 0.2 if is_cand else 0.9
            else:
                val = 0.8 if is_cand else 0.4
            rows.append({
                "path": path,
                "metrics": {"acc": val},
                "per_task": {"t1": {"measured_value": val}, "t2": {"measured_value": val}},
            })
        return {"billed": False, "level": level, "candidates": rows}

    srv = _services(
        w_split,
        model=_StubModel(lambda i, p: json.dumps({"writes": {"run.sh": "echo improved\n"}, "deletes": []})),
        evaluate=_eval_split,
        levels={
            "train_probe": _probe_level("train_probe"),
            "dev_probe": _probe_level("dev_probe"),
        },
    )
    lap = LoopRunner(comp.structure, operations=comp.operations, run_dir=tmp_path / "run_split", services=srv).lap(1)
    assert lap.carried["selection"]["baseline_score"] == pytest.approx(0.4)
    assert lap.carried["selection"]["score"] == pytest.approx(0.8)
    assert lap.carried["selection"]["beats_baseline"] is True

    # 4. Candidate path mismatch refused
    w_bad_cand = _make_world(tmp_path / "bad_cand", role=PartRole.PROMPT, files={"__single__": "base"})
    comp_opro = lib.compile_loop("opro", options={"metric": "m", "objective": "maximize"})
    srv_bad_cand = _services(
        w_bad_cand,
        model=_StubModel(lambda i, p: "new"),
        evaluate=lambda **kw: {
            "billed": False,
            "candidates": [{"path": "wrong/other/path", "metrics": {"m": 0.9}}],
        },
    )
    with pytest.raises(AlgorithmLibraryError, match="no candidate row"):
        LoopRunner(comp_opro.structure, operations=comp_opro.operations, run_dir=tmp_path / "run_bad_cand", services=srv_bad_cand).lap(1)

    # 5. Missing expected raw_tid in per_task fails closed (no silent fallback to metrics[metric])
    w_missing_pt = _make_world(tmp_path / "missing_pt", role=PartRole.PROMPT, files={"__single__": "base"})
    call_idx = 0

    def _eval_missing_pt(*, candidates, level, changed_surface=None, rationale=None):
        nonlocal call_idx
        call_idx += 1
        rows = []
        for path in candidates:
            pt = (
                {"t1": {"measured_value": 0.4}, "t2": {"measured_value": 0.4}}
                if call_idx == 1
                else {"t2": {"measured_value": 0.9}}  # missing t1 from train split!
            )
            rows.append({"path": path, "metrics": {"m": 0.9}, "per_task": pt})
        return {"billed": False, "level": level, "candidates": rows}

    srv_missing_pt = _services(
        w_missing_pt,
        model=_StubModel(lambda i, p: "cand"),
        evaluate=_eval_missing_pt,
    )
    with pytest.raises(AlgorithmLibraryError, match="per_task row"):
        LoopRunner(comp_opro.structure, operations=comp_opro.operations, run_dir=tmp_path / "run_missing_pt", services=srv_missing_pt).lap(1)

    # 6. Missing dev_pt when needs_per_task and dev_level are set fails closed
    w_dev_pt = _make_world(tmp_path / "missing_dev_pt", role=PartRole.PROMPT, files={"__single__": "base"})
    comp_gepa = lib.compile_loop(
        "gepa",
        options={"metric": "acc", "objective": "maximize", "train_level": "train_probe", "dev_level": "dev_probe"},
    )
    srv_dev_pt = _services(
        w_dev_pt,
        model=_StubModel(lambda i, p: "cand"),
        evaluate=lambda **kw: {
            "billed": False,
            "candidates": [
                {
                    "path": c,
                    "metrics": {"acc": 0.5},
                    **({"per_task": {"t1": {"measured_value": 0.5}}} if kw["level"] == "train_probe" else {}),
                }
                for c in kw["candidates"]
            ],
        },
        levels={
            "train_probe": _probe_level("train_probe"),
            "dev_probe": _probe_level("dev_probe"),
        },
    )
    with pytest.raises(AlgorithmLibraryError, match="per_task"):
        LoopRunner(comp_gepa.structure, operations=comp_gepa.operations, run_dir=tmp_path / "run_dev_pt", services=srv_dev_pt).lap(1)
