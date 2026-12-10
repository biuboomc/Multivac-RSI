"""Phase 4 tests: true 6-position stage decomposition & harness-agnostic coding_agent_executor bridge."""
from __future__ import annotations

import asyncio
import json
import sys
import types
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from multivac_rsi.algorithm_library import AlgorithmLibraryError
from multivac_rsi.loop_structure import Position


ROOT = Path(__file__).resolve().parents[1]
for rel in (
    "plugins/multivac-rsi-algo-rsihub/src",
    "plugins/multivac-rsi-algo-flashrsi/src",
    "plugins/multivac-rsi-algo-gepa/src",
):
    p = str(ROOT / rel)
    if p not in sys.path:
        sys.path.insert(0, p)


class _DummyModel:
    def __init__(self, reply: str = "ok") -> None:
        self.reply = reply
        self.calls = 0

    def session(self, _name: str):
        return self

    def complete(self, prompt: str, **kwargs: Any) -> str:
        self.calls += 1
        return self.reply

    def last_reply(self) -> dict[str, int]:
        return {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}


def _install_minimal_flashrsi_shim(monkeypatch: pytest.MonkeyPatch) -> None:
    """Install a minimal flashrsi package shim for isolated Phase 4 tests."""
    pkg = types.ModuleType("flashrsi")
    pkg.__version__ = "0.9.0-test"
    core = types.ModuleType("flashrsi.core")
    algos = types.ModuleType("flashrsi.algorithms")

    traj_mod = types.ModuleType("flashrsi.core.trajectory")

    class Trajectory:
        def __init__(self, status: str = "finished", output: str = "", usage: dict[str, Any] | None = None):
            self.status = status
            self.output = output
            self.usage = dict(usage or {})

    traj_mod.Trajectory = Trajectory

    agent_mod = types.ModuleType("flashrsi.core.agent")

    class Agent:
        def __init__(self, config: dict[str, Any] | None = None):
            self.config = dict(config or {})

        async def _run(self, prompt: str, working_dir: Path | None = None):
            raise NotImplementedError

    agent_mod.Agent = Agent

    snap_mod = types.ModuleType("flashrsi.core.snapshot")

    def _classify(rel_path: str, rules: dict[str, str]) -> str:
        for comp, pat in rules.items():
            if rel_path == pat or rel_path.startswith(pat.rstrip("*")):
                return comp
        return "code"

    class Snapshot:
        def __init__(self, snap_id: str, workdir: Path, component_rules: dict[str, str] | None = None):
            self.id = snap_id
            self.workdir = Path(workdir)
            self.component_rules = dict(component_rules or {"code": "solver"})
            self.files = {}

        def _permission(self, comp: str) -> str:
            return "rw" if comp == "code" else "r"

    snap_mod._classify = _classify
    snap_mod.Snapshot = Snapshot

    algo_mod = types.ModuleType("flashrsi.core.algorithm")

    class Algorithm:
        evolve_scope = {"code"}

        def __init__(self, config: dict[str, Any], *, target: Any, worker: Any, benchmark: Any):
            self.config = config
            self.target = target
            self.worker = worker
            self.benchmark = benchmark

        async def evolve(self):
            raise NotImplementedError

    class DemoAlgo(Algorithm):
        name = "demo_coding"

        async def evolve(self):
            snap = self.target.snapshot
            wdir = Path(snap.workdir)
            await self.worker._run("compile C++ kernel and improve solver", working_dir=wdir)
            return snap

    algo_mod.Algorithm = Algorithm
    algos.DemoAlgo = DemoAlgo

    for name, mod in [
        ("flashrsi", pkg),
        ("flashrsi.core", core),
        ("flashrsi.core.trajectory", traj_mod),
        ("flashrsi.core.agent", agent_mod),
        ("flashrsi.core.snapshot", snap_mod),
        ("flashrsi.core.algorithm", algo_mod),
        ("flashrsi.algorithms", algos),
    ]:
        monkeypatch.setitem(sys.modules, name, mod)


def _make_fake_rsihub_root(tmp_path: Path) -> Path:
    root = tmp_path / "fake_rsihub"
    root.mkdir(parents=True, exist_ok=True)
    (root / "pyproject.toml").write_text('[project]\nname = "rsihub"\nversion = "0.2.0-test"\n', encoding="utf-8")
    for name, sel, val in (
        ("hill_climb", "best", "probe"),
        ("gepa", "pareto", "minibatch_improvement"),
    ):
        rdir = root / "recipes" / name
        rdir.mkdir(parents=True)
        (rdir / "evolve.yaml").write_text(
            f"operators:\n"
            f"  select: {{operator: {sel}, config: {{}}}}\n"
            f"  rollout: {{operator: parent_evaluation, config: {{}}}}\n"
            f"  mutate: {{operator: simple, config: {{}}}}\n"
            f"  validate: {{operator: {val}, config: {{}}}}\n"
            f"  reflect: {{operator: credit, config: {{}}}}\n"
            f"  gate: {{operator: parent_eligible, config: {{}}}}\n"
            f"  record: {{operator: jsonl, config: {{}}}}\n",
            encoding="utf-8",
        )
    return root


# ---- #5b-2: Harness-agnostic coding_agent_executor tests ----

def test_rsihub_worker_coding_agent_executor_multi_file_cpp_and_guardrails(tmp_path: Path) -> None:
    from multivac_rsi_algo_rsihub.worker_bridge import make_platform_worker

    wdir = tmp_path / "work"
    wdir.mkdir()
    (wdir / "solver.py").write_text("v1\n", encoding="utf-8")
    (wdir / "locked.txt").write_text("do not touch\n", encoding="utf-8")

    seen_calls: list[dict[str, Any]] = []

    def fake_coding_agent(**kwargs: Any) -> dict[str, Any]:
        seen_calls.append(dict(kwargs))
        d = Path(kwargs["working_dir"])
        (d / "solver.py").write_text("v2 with cpp\n", encoding="utf-8")
        (d / "kernel.cpp").write_text("int fast() { return 42; }\n", encoding="utf-8")
        return {
            "status": "finished",
            "output": "compiled kernel.cpp and updated solver.py",
            "usage": {"prompt_tokens": 120, "completion_tokens": 45},
            "model_calls": 2,
        }

    worker = make_platform_worker(
        model=_DummyModel(),
        recipe_name="hill_climb",
        max_model_calls=5,
        max_edit_turns=3,
        max_edited_files=4,
        max_edit_bytes=10_000,
        max_tokens=1024,
        max_context_chars=4096,
        coding_agent_executor=fake_coding_agent,
        writable_predicate=lambda rel: rel in {"solver.py", "kernel.cpp"},
    )
    res = worker.edit(wdir, "optimize solver with C++")
    assert res.status == "finished"
    assert res.written == ("kernel.cpp", "solver.py")
    assert res.deleted == ()
    assert res.usage == {"prompt_tokens": 120, "completion_tokens": 45, "total_tokens": 165}
    assert worker.model_calls == 2
    assert len(seen_calls) == 1

    # Unauthorized write to locked.txt must be refused
    def rogue_agent(**kwargs: Any) -> dict[str, Any]:
        (Path(kwargs["working_dir"]) / "locked.txt").write_text("pwned\n", encoding="utf-8")
        return {"status": "finished", "output": "edited locked"}

    worker_rogue = make_platform_worker(
        model=_DummyModel(),
        recipe_name="hill_climb",
        max_model_calls=5,
        max_edit_turns=3,
        max_edited_files=4,
        max_edit_bytes=10_000,
        max_tokens=1024,
        max_context_chars=4096,
        coding_agent_executor=rogue_agent,
        writable_predicate=lambda rel: rel in {"solver.py", "kernel.cpp"},
    )
    with pytest.raises(AlgorithmLibraryError, match="non-writable"):
        worker_rogue.edit(wdir, "rogue")

    # Symlink creation must be refused
    wdir2 = tmp_path / "work2"
    wdir2.mkdir()
    (wdir2 / "solver.py").write_text("v1\n", encoding="utf-8")

    def symlink_agent(**kwargs: Any) -> dict[str, Any]:
        (Path(kwargs["working_dir"]) / "evil_link").symlink_to("/etc/hosts")
        return {"status": "finished", "output": "linked"}

    worker_sym = make_platform_worker(
        model=_DummyModel(),
        recipe_name="hill_climb",
        max_model_calls=5,
        max_edit_turns=3,
        max_edited_files=4,
        max_edit_bytes=10_000,
        max_tokens=1024,
        max_context_chars=4096,
        coding_agent_executor=symlink_agent,
    )
    with pytest.raises(AlgorithmLibraryError, match="symlink"):
        worker_sym.edit(wdir2, "symlink")


def test_flashrsi_worker_coding_agent_executor_and_guardrails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _install_minimal_flashrsi_shim(monkeypatch)
    from multivac_rsi_algo_flashrsi.worker_bridge import make_platform_worker_agent

    wdir = tmp_path / "fl_work"
    wdir.mkdir()
    (wdir / "solver.py").write_text("v1\n", encoding="utf-8")
    (wdir / "secret.txt").write_text("ro\n", encoding="utf-8")

    def fake_agent(**kwargs: Any) -> dict[str, Any]:
        d = Path(kwargs["working_dir"])
        (d / "solver.py").write_text("v2\n", encoding="utf-8")
        (d / "helper.cpp").write_text("// fast\n", encoding="utf-8")
        return {
            "status": "finished",
            "output": "<DESIGN>fast cpp</DESIGN>",
            "usage": {"prompt_tokens": 50, "completion_tokens": 25},
        }

    worker = make_platform_worker_agent(
        model=_DummyModel(),
        algo_name="demo_coding",
        max_model_calls=4,
        max_edit_turns=2,
        max_edited_files=3,
        max_edit_bytes=4096,
        max_tokens=1024,
        max_context_chars=4096,
        coding_agent_executor=fake_agent,
        writable_predicate=lambda rel: rel in {"solver.py", "helper.cpp"},
    )
    traj = asyncio.run(worker._run("upgrade solver", working_dir=wdir))
    assert traj.status == "finished"
    assert "<DESIGN>fast cpp</DESIGN>" in traj.output
    assert traj.usage == {"prompt_tokens": 50, "completion_tokens": 25, "total_tokens": 75}
    assert worker.model_calls == 1

    # Exceeding max_edited_files must fail closed
    wdir_cap = tmp_path / "fl_cap"
    wdir_cap.mkdir()

    def too_many(**kwargs: Any) -> dict[str, Any]:
        d = Path(kwargs["working_dir"])
        (d / "a.py").write_text("1", encoding="utf-8")
        (d / "b.py").write_text("2", encoding="utf-8")
        return {"status": "finished", "output": "many"}

    worker_cap = make_platform_worker_agent(
        model=_DummyModel(),
        algo_name="demo_coding",
        max_model_calls=4,
        max_edit_turns=2,
        max_edited_files=1,
        max_edit_bytes=4096,
        max_tokens=1024,
        max_context_chars=4096,
        coding_agent_executor=too_many,
    )
    with pytest.raises(AlgorithmLibraryError, match="max_edited_files"):
        asyncio.run(worker_cap._run("too many", working_dir=wdir_cap))


# ---- #5b-1: True 6-position stage decomposition tests ----

def test_flashrsi_true_6_position_stage_mapping_and_staged_compilation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_minimal_flashrsi_shim(monkeypatch)
    from multivac_rsi_algo_flashrsi import FlashRSIUpstreamLibrary

    lib = FlashRSIUpstreamLibrary()
    caps = lib.capabilities()
    # Previously all 4 mapped to Position.CHANGE; now properly decomposed across all positions!
    assert caps.stage_mapping["observe"] == Position.OBSERVE
    assert caps.stage_mapping["change"] == Position.CHANGE
    assert caps.stage_mapping["validate"] == Position.CHANGE_TO_EXPERIMENT
    assert caps.stage_mapping["experiment"] == Position.EXPERIMENT
    assert caps.stage_mapping["reflect"] == Position.EXPERIMENT_TO_OBSERVE

    # Staged compilation maps upstream library stages onto 6 distinct positions
    staged = lib.compile_staged_loop(
        "demo_coding",
        options={"metric": "score", "objective": "maximize"},
        position_overrides={"observe->change": {"performer": "agent"}},
    )
    assert staged.structure.is_total
    assert staged.structure.unproduced_inputs() == ()
    assert staged.provenance["decomposition"] == "staged_6_positions"
    assert staged.structure.at(Position.OBSERVE)[0].plugin == "flashrsi_upstream.demo_coding.observe"
    assert Position.OBSERVE_TO_CHANGE in staged.structure.agent_positions
    assert staged.structure.at(Position.CHANGE)[0].plugin == "flashrsi_upstream.demo_coding.change"
    assert staged.structure.at(Position.CHANGE_TO_EXPERIMENT)[0].plugin == "flashrsi_upstream.demo_coding.validate"
    assert staged.structure.at(Position.EXPERIMENT_TO_OBSERVE)[0].plugin == "flashrsi_upstream.demo_coding.reflect"
    assert set(staged.operations) == {
        "flashrsi_upstream.demo_coding.observe",
        "flashrsi_upstream.demo_coding.change",
        "flashrsi_upstream.demo_coding.validate",
        "flashrsi_upstream.demo_coding.reflect",
    }

    # Legacy default compile_loop remains 100% backward-compatible
    legacy = lib.compile_loop("demo_coding", options={"metric": "score", "objective": "maximize"})
    assert legacy.provenance["decomposition"] == "monolithic_compat"
    assert legacy.structure.at(Position.CHANGE)[0].plugin == "flashrsi_upstream.demo_coding"
    assert legacy.structure.at(Position.CHANGE)[0].covers

    # Non-bool staged option rejected
    with pytest.raises(AlgorithmLibraryError, match="staged"):
        lib.compile_loop("demo_coding", options={"metric": "score", "objective": "maximize", "staged": "yes"})


def test_rsihub_staged_compilation_and_gepa_granularity_provenance(tmp_path: Path) -> None:
    from multivac_rsi_algo_rsihub import RsiHubUpstreamLibrary

    fake_root = _make_fake_rsihub_root(tmp_path)
    with patch.dict("os.environ", {"RSIHUB_UPSTREAM_ROOT": str(fake_root)}):
        lib = RsiHubUpstreamLibrary()
        staged = lib.compile_staged_loop(
            "gepa",
            options={"metric": "accuracy", "objective": "maximize"},
            position_overrides={"observe->change": {"performer": "agent"}},
        )
        assert staged.structure.is_total
        assert staged.structure.unproduced_inputs() == ()
        assert staged.provenance["decomposition"] == "staged_6_positions"
        assert staged.provenance["required_feedback_granularity"] == "per_task"
        assert staged.structure.at(Position.OBSERVE)[0].plugin == "rsihub_upstream.gepa.observe"
        assert Position.OBSERVE_TO_CHANGE in staged.structure.agent_positions
        assert staged.structure.at(Position.CHANGE)[0].plugin == "rsihub_upstream.gepa.change"
        assert staged.structure.at(Position.CHANGE_TO_EXPERIMENT)[0].plugin == "rsihub_upstream.gepa.validate"
        assert staged.structure.at(Position.EXPERIMENT_TO_OBSERVE)[0].plugin == "rsihub_upstream.gepa.reflect"

        # Execute validate & reflect directly to verify state roundtrip
        state: dict[str, Any] = {}
        val_out = staged.operations["rsihub_upstream.gepa.validate"](
            {
                "inputs": {
                    "candidate": {"path": "solver.py"},
                    "selection": {"accepted": True, "repeats_earlier": False, "beats_baseline": True},
                },
                "state": state,
            }
        )
        assert val_out["validation"]["passed"] is True

        ref_out = staged.operations["rsihub_upstream.gepa.reflect"](
            {
                "inputs": {
                    "gate": {"score": 0.91},
                    "selection": {"candidate_digest": "abc123", "beats_baseline": True},
                    "validation": val_out["validation"],
                },
                "state": state,
            }
        )
        assert ref_out["verdict"]["validation_passed"] is True
        assert len(state["rsihub_upstream_staged:gepa"]["history"]) == 1


def test_v03_config_fragments_valid_json() -> None:
    cf = ROOT / "examples/config_fragments"
    for name in (
        "v03_eval_repeats_and_diagnostics.json",
        "v03_bounded_async_and_escalate.json",
        "v03_parallel_wave_loop.json",
    ):
        data = json.loads((cf / name).read_text(encoding="utf-8"))
        assert isinstance(data, dict)
        assert "description" in data
