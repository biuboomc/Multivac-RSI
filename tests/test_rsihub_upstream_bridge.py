"""Comprehensive tests for the dynamic upstream RSIHub algorithm library bridge."""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile
from types import ModuleType
from typing import Any, Mapping
import unittest
from unittest.mock import patch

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
from multivac_rsi.loop_operations.part_edit import PartEditRefused
from multivac_rsi.loop_patch import LoopPatchError, PluginAllowlist, check_committed
from multivac_rsi.loop_runner import LoopRunner
from multivac_rsi.loop_structure import Position
from multivac_rsi.run_config import RunConfig
from multivac_rsi.spec import (
    BudgetSpec,
    ComputeMode,
    FeedbackGranularity,
    TaskSpec,
    dev_open_role_table,
)

ROOT = Path(__file__).resolve().parents[1]
PLUGIN_DIR = ROOT / "plugins" / "multivac-rsi-algo-rsihub"
PLUGIN_SRC = PLUGIN_DIR / "src"
REAL_UPSTREAM_ROOT: Path | None = (
    Path(os.environ["RSIHUB_UPSTREAM_ROOT"]) if os.environ.get("RSIHUB_UPSTREAM_ROOT") else None
)
REAL_UPSTREAM_12 = (
    "aevolve",
    "ahe",
    "ahe_codex",
    "gepa",
    "gepa_local",
    "hill_climb",
    "hill_climb_codex",
    "hyperagents",
    "hyperagents_codex",
    "hyperagents_codex_tbench_full",
    "hyperagents_dsh",
    "hyperagents_tbench_full",
)


def _ensure_plugin_on_path() -> None:
    src_str = str(PLUGIN_SRC)
    if src_str not in sys.path:
        sys.path.insert(0, src_str)


def _probe_level(
    name: str = "probe",
    *,
    billed: bool = False,
    purpose: ProfilePurpose = ProfilePurpose.TRAIN,
    granularity: ScoreGranularity = ScoreGranularity.PER_TASK,
) -> InvocationLevel:
    return InvocationLevel(
        name=name,
        openness=Openness(purpose=purpose, granularity=granularity),
        access=AccessVolume(billed=billed, max_candidates=64),
        receipt_root=f"{name}_receipts",
    )


class _StubModel:
    def __init__(self, reply_fn, *, usage: dict[str, int] | None = None) -> None:
        self._reply_fn = reply_fn
        self._usage = usage
        self.calls: list[dict[str, Any]] = []
        self._last: dict[str, Any] | None = None

    def session(self, name: str) -> "_StubModel":
        return self

    def complete(
        self,
        prompt: str,
        *,
        system: str | None = None,
        max_tokens: int | None = None,
    ) -> str:
        idx = len(self.calls) + 1
        self.calls.append({"prompt": prompt, "system": system, "max_tokens": max_tokens})
        text = self._reply_fn(idx, prompt)
        self._last = dict(self._usage) if self._usage is not None else {}
        return text

    def last_reply(self) -> dict[str, Any]:
        return dict(self._last or {})


def _make_world(
    base: Path,
    *,
    role: PartRole = PartRole.SOLVER,
    mutable: bool = True,
    files: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    obj_root = base / "obj"
    obj_root.mkdir(parents=True, exist_ok=True)
    ws = base / "workspace"
    ws.mkdir(parents=True, exist_ok=True)
    ledger = VersionLedger(base / "ledger")

    if files is None:
        files = {"run.sh": "#!/bin/sh\necho baseline\n"}

    if len(files) == 1 and "__single__" in files:
        target = obj_root / "prompt.txt"
        target.write_text(files["__single__"], encoding="utf-8")
        location = "prompt.txt"
    else:
        part_dir = obj_root / "part"
        part_dir.mkdir(parents=True, exist_ok=True)
        for rel, content in files.items():
            dest = part_dir / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(content, encoding="utf-8")
        location = "part"

    decl = ObjectDeclaration(
        object_id="target-obj",
        kind=ObjectKind.HARNESS,
        parts=(
            ObjectPart(
                name="main",
                role=role,
                location=location,
                mutable=mutable,
            ),
        ),
    )
    return {
        "declaration": decl,
        "object_roots": {"target-obj": obj_root},
        "workspace": ws,
        "ledger": ledger,
        "obj_root": obj_root,
    }


def _services(
    world: dict[str, Any],
    *,
    model: Any,
    evaluate: Any,
    levels: Mapping[str, Any] | None = None,
    state: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if levels is None:
        levels = {"probe": _probe_level("probe")}
    return {
        "workspace": world["workspace"],
        "objects": {world["declaration"].object_id: world["declaration"]},
        "declaration": world["declaration"],
        "object_roots": world["object_roots"],
        "ledger": world["ledger"],
        "model": model,
        "evaluate": evaluate,
        "levels": levels,
        "state": {} if state is None else state,
    }


def _write_synthetic_upstream(
    root: Path,
    recipes: Mapping[str, str],
    *,
    version: str = "0.2.5",
) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "pyproject.toml").write_text(
        f'[project]\nname = "rsihub"\nversion = "{version}"\n',
        encoding="utf-8",
    )
    for name, yaml_text in recipes.items():
        rdir = root / "recipes" / name
        rdir.mkdir(parents=True, exist_ok=True)
        (rdir / "evolve.yaml").write_text(yaml_text, encoding="utf-8")
    return root


def _make_run_config(tmp: Path, *, library_spec: str, metric: str = "accuracy", objective: str = "maximize") -> RunConfig:
    package = tmp / "package"
    package.mkdir(parents=True, exist_ok=True)
    TaskSpec(
        task_id="t-test",
        run_id="r-1",
        goal="test goal",
        domain="test",
        feedback=FeedbackGranularity.AGGREGATE,
        compute_mode=ComputeMode.INTERACTIVE_WORKER,
        budget=BudgetSpec(wall_s=600, gpu_s=10_000, llm_tokens=100_000, lease_count=100, max_concurrent_leases=4),
        roles=dev_open_role_table(train_gpu=0),
        isolation_label="dev-open",
    ).save(package / "task.json")
    script = tmp / "evaluate.py"
    script.write_text(
        "import json, sys; json.dump({'metrics': {'score': 0.75}}, open(sys.argv[1], 'w'))",
        encoding="utf-8",
    )
    manifest = {
        "schema_version": "1.0.0",
        "task_spec": "task.json",
        "opening_brief_text": "Improve a candidate using evaluation feedback.",
        "evaluation_config": {
            "config_id": "configured",
            "benchmark": "command-contract",
            "ownership": "agent_owned",
            "targets": [
                {
                    "id": "main",
                    "adapter": "command",
                    "backend_api_version": "multivac_rsi.evaluation_backend.v1",
                    "modality": "agent",
                    "suite": "command-contract",
                    "candidate_kind": "code",
                    "feedback": "aggregate",
                    "metrics": [{"id": metric, "direction": objective}],
                    "evaluator_runtime": {
                        "fingerprint": "test@sha256:command",
                        "command": [sys.executable, str(script), "{receipt}"],
                    },
                }
            ],
        },
    }
    (package / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    raw = {
        "schema_version": "multivac_rsi.run_config.v1",
        "package": "package",
        "run_dir": "run",
        "compute": {"backend": "local", "options": {"root": "{run_dir}/units"}},
        "agent": {
            "transport": "local_process",
            "harness": "dsh",
            "timeout_s": 7200,
            "driver": {
                "kind": "local_serve",
                "base_url": "http://localhost:8000/v1",
                "model": "controller",
                "timeout_s": 7200,
            },
        },
        "plugins": {
            "algorithm_libraries": [
                "rsihub-upstream = multivac_rsi_algo_rsihub:RsiHubUpstreamLibrary"
            ]
        },
        "task_setup": {
            "plugin": "configured",
            "options": {
                "workspace": {"seed": []},
                "evaluation": {
                    "plugin": "workspace-evaluation",
                    "options": {"metric": metric, "objective": objective},
                },
            },
        },
        "loop": {
            "schema_version": "multivac_rsi.loop_structure.v1",
            "library": library_spec,
            "defaults": {"file": "prompt.txt", "part_role": "prompt"},
        },
    }
    cfg_path = tmp / "run.json"
    cfg_path.write_text(json.dumps(raw), encoding="utf-8")
    with patch("multivac_rsi.plugin_reference.metadata.entry_points", lambda: {}):
        return RunConfig.load(cfg_path)


class TestRsiHubUpstreamBridge(unittest.TestCase):
    def setUp(self) -> None:
        _ensure_plugin_on_path()
        self._tmpdir = tempfile.TemporaryDirectory(prefix="test-rsihub-upstream-")
        self.tmp_path = Path(self._tmpdir.name)

    def tearDown(self) -> None:
        self._tmpdir.cleanup()

    def test_missing_upstream_fails_closed_and_keeps_builtin_rsihub_intact(self) -> None:
        from multivac_rsi_algo_rsihub import RsiHubUpstreamLibrary

        env_clean = {k: v for k, v in os.environ.items() if k != "RSIHUB_UPSTREAM_ROOT"}
        with patch.dict(os.environ, env_clean, clear=True), patch.dict(
            sys.modules,
            {"evolve": None, "evolve.config": None, "rsihub": None},
        ):
            lib = RsiHubUpstreamLibrary()
            self.assertIsInstance(lib, AlgorithmLibraryAdapter)
            caps = lib.capabilities()
            self.assertIsInstance(caps, AlgorithmLibraryCapabilities)
            self.assertEqual(caps.library_id, "rsihub-upstream")
            self.assertEqual(caps.mode, "upstream_bridge")
            self.assertEqual(caps.upstream_package, "evolve")
            self.assertFalse(caps.upstream_available)
            self.assertIsNone(caps.upstream_version)
            self.assertEqual(caps.supported_algorithms, ())
            self.assertEqual(lib.list_algorithms(), ())
            with self.assertRaisesRegex(AlgorithmLibraryError, "RSIHUB_UPSTREAM_ROOT|evolve"):
                lib.compile_loop("hill_climb")

        # Invalid/nonexistent RSIHUB_UPSTREAM_ROOT also fails closed
        with patch.dict(os.environ, {"RSIHUB_UPSTREAM_ROOT": str(self.tmp_path / "does-not-exist")}):
            lib = RsiHubUpstreamLibrary()
            self.assertFalse(lib.capabilities().upstream_available)
            self.assertEqual(lib.list_algorithms(), ())

        # Existing declarative rsihub adapter and its 9 operations remain 100% intact
        self.assertIn("rsihub", available_algorithm_libraries())
        self.assertIn("rsihub-upstream", available_algorithm_libraries())
        builtin = get_algorithm_library("rsihub")
        self.assertEqual(builtin.list_algorithms(), ("hill_climb",))
        compiled_builtin = builtin.compile_loop("hill_climb", options={"file": "run.sh"})
        self.assertTrue(compiled_builtin.structure.is_total)
        self.assertEqual(compiled_builtin.structure.unproduced_inputs(), ())

    def test_dynamic_discovery_against_real_upstream_evolvex_and_full_12_recipe_matrix(self) -> None:
        if REAL_UPSTREAM_ROOT is None or not REAL_UPSTREAM_ROOT.is_dir():
            self.skipTest(f"real upstream checkout not mounted at {REAL_UPSTREAM_ROOT}")

        from multivac_rsi_algo_rsihub import RsiHubUpstreamLibrary

        with patch.dict(os.environ, {"RSIHUB_UPSTREAM_ROOT": str(REAL_UPSTREAM_ROOT)}):
            lib = RsiHubUpstreamLibrary()
            caps = lib.capabilities()
            self.assertTrue(caps.upstream_available)
            self.assertEqual(caps.upstream_version, "0.1.0")
            discovered = lib.list_algorithms()
            self.assertEqual(discovered, REAL_UPSTREAM_12)
            self.assertEqual(caps.supported_algorithms, REAL_UPSTREAM_12)
            self.assertIn("select", caps.stage_mapping)
            self.assertEqual(caps.stage_mapping["select"], Position.OBSERVE)
            self.assertEqual(caps.stage_mapping["mutate"], Position.CHANGE)
            self.assertEqual(caps.stage_mapping["validate"], Position.CHANGE_TO_EXPERIMENT)
            self.assertEqual(caps.stage_mapping["gate"], Position.EXPERIMENT_TO_OBSERVE)

            for recipe in REAL_UPSTREAM_12:
                compiled = lib.compile_loop(
                    recipe,
                    options={"metric": "score", "objective": "maximize", "file": "run.sh", "part_role": "solver"},
                    position_overrides={"observe->change": {"performer": "agent"}},
                )
                self.assertIsInstance(compiled, CompiledAlgorithmLoop)
                self.assertEqual(compiled.library_id, "rsihub-upstream")
                self.assertEqual(compiled.algorithm, recipe)
                self.assertTrue(compiled.structure.is_total)
                self.assertEqual(compiled.structure.unproduced_inputs(), ())
                self.assertIn(Position.OBSERVE_TO_CHANGE, compiled.structure.agent_positions)
                op_name = f"rsihub_upstream.{recipe}"
                self.assertIn(op_name, compiled.operations)
                self.assertIn(op_name, caps.operation_schemas)
                self.assertEqual(compiled.structure.at(Position.CHANGE)[0].plugin, op_name)
                self.assertTrue(compiled.structure.at(Position.CHANGE)[0].covers)
                self.assertIn("mutate", compiled.provenance["recipe_stages"])

            # RunConfig + task-default inheritance + PluginAllowlist + check_committed
            cfg = _make_run_config(self.tmp_path / "rc", library_spec="rsihub-upstream:hill_climb")
            structure = cfg.loop_structure()
            bridged_ops = cfg.compiled_library_operations()
            self.assertIn("rsihub_upstream.hill_climb", bridged_ops)
            op_opts = structure.at(Position.CHANGE)[0].options
            self.assertEqual(op_opts["metric"], "accuracy")
            self.assertEqual(op_opts["objective"], "maximize")
            self.assertEqual(op_opts["file"], "prompt.txt")
            self.assertEqual(op_opts["part_role"], "prompt")

            allowed = PluginAllowlist.for_launch(structure, bridged=bridged_ops)
            check_committed(structure, package_root=cfg.package, allowed=allowed)
            with self.assertRaises(LoopPatchError):
                other = lib.compile_loop("gepa", options={"metric": "accuracy", "objective": "maximize"}).structure
                check_committed(other, package_root=cfg.package, allowed=allowed)

    def test_dynamic_discovery_of_synthetic_13th_recipe_and_package_shim(self) -> None:
        from multivac_rsi_algo_rsihub import RsiHubUpstreamLibrary

        synth_root = self.tmp_path / "synth_upstream"
        _write_synthetic_upstream(
            synth_root,
            {
                "alpha_custom": (
                    "experiment:\n  id: alpha_custom\n"
                    "operators:\n"
                    "  select: {operator: greedy, config: {}}\n"
                    "  rollout: {operator: parent_evaluation, config: {}}\n"
                    "  analyze: {operator: failure_patterns, config: {max_chars: 1000}}\n"
                    "  mutate: {operator: custom_mutator, config: {}}\n"
                    "  novelty: {operator: diff_similarity, config: {threshold: 0.95}}\n"
                    "  gate: {operator: hillclimb, config: {strict: true}}\n"
                    "  reflect: {operator: credit, config: {}}\n"
                    "  record: {operator: jsonl, config: {}}\n"
                ),
            },
            version="1.4.2",
        )

        # 1. Discover via RSIHUB_UPSTREAM_ROOT
        with patch.dict(os.environ, {"RSIHUB_UPSTREAM_ROOT": str(synth_root)}):
            lib = RsiHubUpstreamLibrary()
            self.assertEqual(lib.list_algorithms(), ("alpha_custom",))
            self.assertEqual(lib.capabilities().upstream_version, "1.4.2")
            # Dynamically add a second recipe with zero code changes!
            _write_synthetic_upstream(
                synth_root,
                {
                    "beta_brand_new": (
                        "operators:\n"
                        "  select: {operator: newest, config: {}}\n"
                        "  rollout: {operator: parent_evaluation, config: {}}\n"
                        "  mutate: {operator: simple, config: {}}\n"
                        "  gate: {operator: parent_eligible, config: {}}\n"
                        "  record: {operator: jsonl, config: {}}\n"
                    ),
                },
                version="1.4.2",
            )
            self.assertEqual(lib.list_algorithms(), ("alpha_custom", "beta_brand_new"))
            compiled = lib.compile_loop(
                "beta_brand_new",
                options={"metric": "acc", "objective": "maximize"},
            )
            self.assertIn("rsihub_upstream.beta_brand_new", compiled.operations)

        # 2. Discover via installed/shimmed `evolve` package (without RSIHUB_UPSTREAM_ROOT)
        fake_evolve = ModuleType("evolve")
        fake_evolve.__version__ = "2.0.0"
        fake_config = ModuleType("evolve.config")
        fake_config.recipe_root = lambda: synth_root / "recipes"  # type: ignore[attr-defined]
        env_clean = {k: v for k, v in os.environ.items() if k != "RSIHUB_UPSTREAM_ROOT"}
        with patch.dict(os.environ, env_clean, clear=True), patch.dict(
            sys.modules,
            {"evolve": fake_evolve, "evolve.config": fake_config},
        ):
            lib = RsiHubUpstreamLibrary()
            caps = lib.capabilities()
            self.assertTrue(caps.upstream_available)
            self.assertEqual(caps.upstream_version, "2.0.0")
            self.assertEqual(lib.list_algorithms(), ("alpha_custom", "beta_brand_new"))

        # 3. Symlinked recipe directories are ignored (fail closed)
        symlink_root = self.tmp_path / "symlink_upstream"
        (symlink_root / "recipes").mkdir(parents=True)
        os.symlink(synth_root / "recipes" / "alpha_custom", symlink_root / "recipes" / "linked_recipe")
        with patch.dict(os.environ, {"RSIHUB_UPSTREAM_ROOT": str(symlink_root)}):
            lib = RsiHubUpstreamLibrary()
            self.assertFalse(lib.capabilities().upstream_available)
            self.assertEqual(lib.list_algorithms(), ())

    def test_guardrail1_path_jail_rejects_malicious_paths_symlinks_caps_and_readonly(self) -> None:
        from multivac_rsi_algo_rsihub.snapshot_bridge import (
            PartSnapshot,
            SnapshotFile,
            apply_file_edits,
            build_initial_snapshot,
            write_snapshot_to_workspace,
        )

        wdir = self.tmp_path / "jail"
        wdir.mkdir()
        (wdir / "keep.txt").write_text("base\n", encoding="utf-8")

        bad_paths = [
            "../escape.txt",
            "a/../../escape.txt",
            "/etc/passwd",
            "a\\b.txt",
            "C:drive.txt",
            "",
            "   ",
            " leadingspace.txt",
            "a//b.txt",
            "./dot.txt",
            "bad\x00null.txt",
            "bad\nnewline.txt",
        ]
        for bad in bad_paths:
            with self.assertRaises(AlgorithmLibraryError, msg=f"write should fail for {bad!r}"):
                apply_file_edits(wdir, writes={bad: "x"}, deletes=[], max_edited_files=4, max_edit_bytes=1024)
            with self.assertRaises(AlgorithmLibraryError, msg=f"delete should fail for {bad!r}"):
                apply_file_edits(wdir, writes={}, deletes=[bad], max_edited_files=4, max_edit_bytes=1024)

        # Symlink target inside working_dir refused
        outside = self.tmp_path / "outside.txt"
        outside.write_text("secret", encoding="utf-8")
        os.symlink(outside, wdir / "sym.txt")
        with self.assertRaisesRegex(AlgorithmLibraryError, "symlink"):
            apply_file_edits(wdir, writes={"sym.txt": "pwn"}, deletes=[], max_edited_files=4, max_edit_bytes=1024)
        self.assertEqual(outside.read_text(encoding="utf-8"), "secret")

        # Delete-all refused
        with self.assertRaisesRegex(AlgorithmLibraryError, "delete all"):
            apply_file_edits(wdir, writes={}, deletes=["keep.txt"], max_edited_files=4, max_edit_bytes=1024)

        # File count and byte caps enforced
        with self.assertRaisesRegex(AlgorithmLibraryError, "max_edited_files"):
            apply_file_edits(
                wdir,
                writes={"a.txt": "1", "b.txt": "2"},
                deletes=[],
                max_edited_files=1,
                max_edit_bytes=1024,
            )
        with self.assertRaisesRegex(AlgorithmLibraryError, "max_edit_bytes"):
            apply_file_edits(
                wdir,
                writes={"a.txt": "x" * 20},
                deletes=[],
                max_edited_files=4,
                max_edit_bytes=10,
            )

        # Read-only file refused
        ro = wdir / "readonly.txt"
        ro.write_text("locked", encoding="utf-8")
        ro.chmod(0o444)
        try:
            with self.assertRaisesRegex(AlgorithmLibraryError, "read-only"):
                apply_file_edits(
                    wdir,
                    writes={"readonly.txt": "hack"},
                    deletes=[],
                    max_edited_files=4,
                    max_edit_bytes=1024,
                )
        finally:
            ro.chmod(0o644)

        # Prefix collision refused
        with self.assertRaisesRegex(AlgorithmLibraryError, "collision"):
            apply_file_edits(
                wdir,
                writes={"dir": "file", "dir/sub.txt": "child"},
                deletes=[],
                max_edited_files=4,
                max_edit_bytes=1024,
            )

        # Symlink in source directory part refused
        w_sym = _make_world(self.tmp_path / "src_sym", files={"ok.txt": "hi"})
        os.symlink(outside, w_sym["obj_root"] / "part" / "evil_link.txt")
        with self.assertRaisesRegex(AlgorithmLibraryError, "symlink"):
            build_initial_snapshot(
                _services(w_sym, model=_StubModel(lambda i, p: "{}"), evaluate=lambda **kw: {}),
                {},
            )

        # Read-only ObjectPart refused
        w_ro = _make_world(self.tmp_path / "ro_part", mutable=False)
        with self.assertRaises(PartEditRefused):
            build_initial_snapshot(
                _services(w_ro, model=_StubModel(lambda i, p: "{}"), evaluate=lambda **kw: {}),
                {},
            )

        # Single-file part cannot stage multi-file snapshot
        w_single = _make_world(self.tmp_path / "single", role=PartRole.PROMPT, files={"__single__": "hi"})
        multi = PartSnapshot.create(
            {"prompt.txt": SnapshotFile(b"a"), "extra.txt": SnapshotFile(b"b")}
        )
        with self.assertRaisesRegex(AlgorithmLibraryError, "single-file"):
            write_snapshot_to_workspace(
                _services(w_single, model=_StubModel(lambda i, p: "{}"), evaluate=lambda **kw: {}),
                source=w_single["obj_root"] / "prompt.txt",
                snapshot=multi,
                rel_name="cand",
            )

    def test_guardrail2_unbilled_only_caps_objective_normalization_and_zero_fabrication(self) -> None:
        from multivac_rsi_algo_rsihub import RsiHubUpstreamLibrary
        from multivac_rsi_algo_rsihub.eval_bridge import (
            normalize_objective_score,
            resolve_probe_levels,
        )

        # 1. Objective normalization
        self.assertAlmostEqual(normalize_objective_score(0.8, objective="maximize"), 0.8)
        self.assertAlmostEqual(normalize_objective_score(1.5, objective="minimize"), -1.5)
        self.assertAlmostEqual(
            normalize_objective_score(1.0, objective="minimize", score_transform="inverse_unit"),
            0.5,
        )
        for bad_val in (True, False, float("nan"), float("inf"), float("-inf"), "0.5"):
            with self.assertRaises(AlgorithmLibraryError):
                normalize_objective_score(bad_val, objective="maximize")  # type: ignore[arg-type]
        with self.assertRaises(AlgorithmLibraryError):
            normalize_objective_score(-0.1, objective="minimize", score_transform="inverse_unit")
        with self.assertRaises(AlgorithmLibraryError):
            normalize_objective_score(0.5, objective="maximize", score_transform="negate")

        # 2. Unbilled level enforcement BEFORE evaluate()
        billed_lvl = _probe_level("billed_probe", billed=True)
        gate_lvl = _probe_level("gate", billed=True, purpose=ProfilePurpose.GATE)
        sealed_lvl = _probe_level("sealed", billed=True, purpose=ProfilePurpose.SEALED)
        secret_gate = {"access": {"billed": False}, "openness": {"purpose": "gate"}}
        secret_sealed = {"access": {"billed": False}, "openness": {"purpose": "sealed"}}
        good_train = _probe_level("train_probe", billed=False)
        good_dev = _probe_level("dev_probe", billed=False)

        for bad_name, lvls in [
            ("gate", {"gate": gate_lvl}),
            ("sealed", {"sealed": sealed_lvl}),
            ("billed_probe", {"billed_probe": billed_lvl}),
            ("disguised", {"disguised": secret_gate}),
            ("disguised_sealed", {"disguised_sealed": secret_sealed}),
            ("missing", {"train_probe": good_train}),
        ]:
            with self.assertRaises(AlgorithmLibraryError):
                resolve_probe_levels({"levels": lvls}, {"probe_level": bad_name})

        # Single-sided or equal train_level/dev_level refused
        with self.assertRaises(AlgorithmLibraryError):
            resolve_probe_levels({"levels": {"train_probe": good_train}}, {"train_level": "train_probe"})
        with self.assertRaises(AlgorithmLibraryError):
            resolve_probe_levels(
                {"levels": {"train_probe": good_train}},
                {"train_level": "train_probe", "dev_level": "train_probe"},
            )
        self.assertEqual(
            resolve_probe_levels(
                {"levels": {"train_probe": good_train, "dev_probe": good_dev}},
                {"train_level": "train_probe", "dev_level": "dev_probe"},
            ),
            ("train_probe", "dev_probe"),
        )

        # 3. Runtime refusals: billed=True response, unmeasured, path mismatch, probe cap, missing per_task
        synth = _write_synthetic_upstream(
            self.tmp_path / "up_eval",
            {
                "hc": (
                    "operators:\n"
                    "  select: {operator: greedy, config: {}}\n"
                    "  rollout: {operator: parent_evaluation, config: {}}\n"
                    "  mutate: {operator: simple, config: {}}\n"
                    "  gate: {operator: hillclimb, config: {strict: false}}\n"
                    "  record: {operator: jsonl, config: {}}\n"
                ),
                "gepa_r": (
                    "operators:\n"
                    "  select: {operator: pareto, config: {seed: 0}}\n"
                    "  rollout: {operator: parent_evaluation, config: {}}\n"
                    "  mutate: {operator: gepa, config: {}}\n"
                    "  validate: {operator: minibatch_improvement, config: {criterion: strict}}\n"
                    "  gate: {operator: parent_eligible, config: {}}\n"
                    "  record: {operator: gepa, config: {}}\n"
                ),
            },
        )
        with patch.dict(os.environ, {"RSIHUB_UPSTREAM_ROOT": str(synth)}):
            lib = RsiHubUpstreamLibrary()
            comp_hc = lib.compile_loop("hc", options={"metric": "acc", "objective": "maximize"})
            edit_model = _StubModel(
                lambda i, p: json.dumps({"writes": {"run.sh": "echo new\n"}, "deletes": []})
            )

            # billed=True returned by evaluate() refused
            w1 = _make_world(self.tmp_path / "w_billed")
            srv_billed = _services(
                w1,
                model=edit_model,
                evaluate=lambda **kw: {
                    "billed": True,
                    "candidates": [{"path": c, "metrics": {"acc": 0.5}} for c in kw["candidates"]],
                },
            )
            with self.assertRaisesRegex(AlgorithmLibraryError, "billed=True"):
                LoopRunner(comp_hc.structure, operations=comp_hc.operations, run_dir=self.tmp_path / "r1", services=srv_billed).lap(1)

            # unmeasured candidate refused
            w2 = _make_world(self.tmp_path / "w_unmeas")
            srv_unmeas = _services(
                w2,
                model=edit_model,
                evaluate=lambda **kw: {
                    "billed": False,
                    "candidates": [{"path": c, "unmeasured": "timeout", "metrics": {"acc": 0.5}} for c in kw["candidates"]],
                },
            )
            with self.assertRaisesRegex(AlgorithmLibraryError, "unmeasured"):
                LoopRunner(comp_hc.structure, operations=comp_hc.operations, run_dir=self.tmp_path / "r2", services=srv_unmeas).lap(1)

            # Candidate path mismatch refused
            w3 = _make_world(self.tmp_path / "w_mismatch")
            srv_mismatch = _services(
                w3,
                model=edit_model,
                evaluate=lambda **kw: {
                    "billed": False,
                    "candidates": [{"path": "wrong/path", "metrics": {"acc": 0.5}}],
                },
            )
            with self.assertRaisesRegex(AlgorithmLibraryError, "no candidate row"):
                LoopRunner(comp_hc.structure, operations=comp_hc.operations, run_dir=self.tmp_path / "r3", services=srv_mismatch).lap(1)

            # max_probe_evaluations cap enforced
            comp_cap = lib.compile_loop(
                "hc",
                options={"metric": "acc", "objective": "maximize", "max_probe_evaluations": 1},
            )
            w4 = _make_world(self.tmp_path / "w_cap")
            srv_cap = _services(
                w4,
                model=edit_model,
                evaluate=lambda **kw: {
                    "billed": False,
                    "candidates": [{"path": c, "metrics": {"acc": 0.5}} for c in kw["candidates"]],
                },
            )
            with self.assertRaisesRegex(AlgorithmLibraryError, "max_probe_evaluations"):
                LoopRunner(comp_cap.structure, operations=comp_cap.operations, run_dir=self.tmp_path / "r4", services=srv_cap).lap(1)

            # pareto / minibatch_improvement recipe fails closed without per_task
            comp_gepa = lib.compile_loop("gepa_r", options={"metric": "acc", "objective": "maximize"})
            w5 = _make_world(self.tmp_path / "w_nopt")
            srv_nopt = _services(
                w5,
                model=edit_model,
                evaluate=lambda **kw: {
                    "billed": False,
                    "candidates": [{"path": c, "metrics": {"acc": 0.5}} for c in kw["candidates"]],
                },
            )
            with self.assertRaisesRegex(AlgorithmLibraryError, "per_task"):
                LoopRunner(comp_gepa.structure, operations=comp_gepa.operations, run_dir=self.tmp_path / "r5", services=srv_nopt).lap(1)

            # Dropped task ID on candidate probe fails closed (no silent fallback)
            w6 = _make_world(self.tmp_path / "w_drop")
            call_num = 0

            def _eval_drop(**kw):
                nonlocal call_num
                call_num += 1
                pt = (
                    {"t1": {"measured_value": 0.4}, "t2": {"measured_value": 0.4}}
                    if call_num == 1
                    else {"t2": {"measured_value": 0.9}}
                )
                return {
                    "billed": False,
                    "candidates": [{"path": c, "metrics": {"acc": 0.9}, "per_task": pt} for c in kw["candidates"]],
                }

            srv_drop = _services(w6, model=edit_model, evaluate=_eval_drop)
            with self.assertRaisesRegex(AlgorithmLibraryError, "per_task row"):
                LoopRunner(comp_gepa.structure, operations=comp_gepa.operations, run_dir=self.tmp_path / "r6", services=srv_drop).lap(1)

            # Zero fabrication: empty usage stays empty; genuine usage is preserved
            w7 = _make_world(self.tmp_path / "w_usage")
            model_no_usage = _StubModel(
                lambda i, p: json.dumps({"writes": {"run.sh": "echo v2\n"}, "deletes": []}),
                usage=None,
            )
            srv_zero = _services(
                w7,
                model=model_no_usage,
                evaluate=lambda **kw: {
                    "billed": False,
                    "candidates": [{"path": c, "metrics": {"acc": 0.8}} for c in kw["candidates"]],
                },
            )
            lap0 = LoopRunner(comp_hc.structure, operations=comp_hc.operations, run_dir=self.tmp_path / "r7", services=srv_zero).lap(1)
            self.assertEqual(lap0.carried["population"]["worker_usage"], {})
            self.assertEqual(lap0.carried["probes"]["probe_usage"], {})

    def test_cross_split_beats_baseline_minimize_stages_novelty_and_state_roundtrip(self) -> None:
        from multivac_rsi_algo_rsihub import RsiHubUpstreamLibrary

        synth = _write_synthetic_upstream(
            self.tmp_path / "up_exec",
            {
                "hc_strict": (
                    "operators:\n"
                    "  select: {operator: greedy, config: {}}\n"
                    "  rollout: {operator: parent_evaluation, config: {}}\n"
                    "  analyze: {operator: failure_patterns, config: {max_chars: 1000}}\n"
                    "  mutate: {operator: custom, config: {}}\n"
                    "  novelty: {operator: diff_similarity, config: {threshold: 0.95}}\n"
                    "  gate: {operator: hillclimb, config: {strict: true}}\n"
                    "  reflect: {operator: credit, config: {}}\n"
                    "  record: {operator: jsonl, config: {}}\n"
                ),
            },
        )
        with patch.dict(os.environ, {"RSIHUB_UPSTREAM_ROOT": str(synth)}):
            lib = RsiHubUpstreamLibrary()
            # Minimize objective with distinct train_level and dev_level
            comp = lib.compile_loop(
                "hc_strict",
                options={
                    "metric": "loss",
                    "objective": "minimize",
                    "train_level": "train_probe",
                    "dev_level": "dev_probe",
                },
            )
            w = _make_world(self.tmp_path / "w_split", files={"run.sh": "echo base\n"})

            def _eval_split(*, candidates, level, changed_surface=None, rationale=None):
                rows = []
                for path in candidates:
                    full = w["workspace"] / path / "run.sh"
                    text = full.read_text(encoding="utf-8") if full.is_file() else ""
                    is_cand = "improved" in text
                    if level == "train_probe":
                        # Train appears worse for candidate, but dev improves (lower loss!)
                        val = 2.0 if is_cand else 0.5
                    else:
                        val = 0.25 if is_cand else 1.25
                    rows.append(
                        {
                            "path": path,
                            "metrics": {"loss": val},
                            "per_task": {"t1": {"measured_value": val}, "t2": {"measured_value": val}},
                            "usage": {"total_tokens": 25},
                        }
                    )
                return {"billed": False, "level": level, "candidates": rows}

            replies = [
                '<RSIHUB_FILE_EDITS>{"writes": {"run.sh": "echo improved\\n"}, "deletes": [], "response": "lowered loss"}</RSIHUB_FILE_EDITS>',
                "Reflection: reducing overhead improved dev loss.",
                # Lap 2 submits identical diff -> novelty must reject!
                '<RSIHUB_FILE_EDITS>{"writes": {"run.sh": "echo improved\\n"}, "deletes": [], "response": "repeat"}</RSIHUB_FILE_EDITS>',
                "Reflection: repeat diff rejected by novelty.",
            ]
            model = _StubModel(
                lambda idx, p: replies[idx - 1],
                usage={"prompt_tokens": 12, "completion_tokens": 8},
            )
            shared_state: dict[str, Any] = {}
            srv = _services(
                w,
                model=model,
                evaluate=_eval_split,
                levels={
                    "train_probe": _probe_level("train_probe"),
                    "dev_probe": _probe_level("dev_probe"),
                },
                state=shared_state,
            )
            runner = LoopRunner(comp.structure, operations=comp.operations, run_dir=self.tmp_path / "run_split", services=srv)
            lap1 = runner.lap(1)
            sel1 = lap1.carried["selection"]
            self.assertAlmostEqual(sel1["baseline_score"], 1.25)
            self.assertAlmostEqual(sel1["score"], 0.25)
            self.assertTrue(sel1["beats_baseline"])
            self.assertTrue(sel1["accepted"])
            self.assertEqual(sel1["recipe_gate"]["decision"], "accept")
            self.assertIsNotNone(lap1.carried["candidate"])
            self.assertEqual(lap1.carried["population"]["worker_usage"]["total_tokens"], 40)
            self.assertEqual(lap1.carried["probes"]["probe_usage"]["total_tokens"], 75)

            # JSON-primitive loop state roundtrip
            encoded = encode_loop_state(shared_state)
            decoded = decode_loop_state(encoded)
            self.assertEqual(decoded["rsihub_upstream"]["recipe"], "hc_strict")
            self.assertEqual(len(decoded["rsihub_upstream"]["archive"]), 2)

            # Lap 2 with identical diff rejected by novelty stage
            lap2 = runner.lap(2)
            sel2 = lap2.carried["selection"]
            self.assertFalse(sel2["novelty"]["accept"])
            self.assertFalse(sel2["accepted"])
            self.assertIsNone(lap2.carried["candidate"])

    def test_worker_metering_scope_visibility_fenced_json_and_option_validation(self) -> None:
        from multivac_rsi_algo_rsihub import RsiHubUpstreamLibrary
        from multivac_rsi_algo_rsihub.library import RSIHUB_UPSTREAM_OP_SCHEMA
        from multivac_rsi_algo_rsihub.worker_bridge import make_platform_worker

        # edit_handler is NEVER accepted in public option schema
        self.assertNotIn("edit_handler", RSIHUB_UPSTREAM_OP_SCHEMA.accepted_keys)

        synth = _write_synthetic_upstream(
            self.tmp_path / "up_opts",
            {
                "hc": (
                    "operators:\n"
                    "  select: {operator: greedy, config: {}}\n"
                    "  rollout: {operator: parent_evaluation, config: {}}\n"
                    "  mutate: {operator: simple, config: {}}\n"
                    "  gate: {operator: hillclimb, config: {}}\n"
                    "  record: {operator: jsonl, config: {}}\n"
                ),
            },
        )
        with patch.dict(os.environ, {"RSIHUB_UPSTREAM_ROOT": str(synth)}):
            lib = RsiHubUpstreamLibrary()
            with self.assertRaisesRegex(AlgorithmLibraryError, "edit_handler"):
                lib.compile_loop("hc", options={"metric": "m", "objective": "maximize", "edit_handler": lambda **kw: {}})

            # Invalid option types/bounds & forbidden recipe_config keys refused
            w = _make_world(self.tmp_path / "w_opts")
            srv = _services(w, model=_StubModel(lambda i, p: "{}"), evaluate=lambda **kw: {})
            for bad_opts in [
                {"metric": "m", "objective": "maximize", "max_model_calls": True},
                {"metric": "m", "objective": "maximize", "max_model_calls": 0},
                {"metric": "m", "objective": "maximize", "dev_fraction": 1.0},
                {"metric": "m", "objective": "maximize", "dev_fraction": float("nan")},
                {"metric": "m", "objective": "maximize", "recipe_config": {"working_dir": "/tmp"}},
                {"metric": "m", "objective": "maximize", "recipe_config": {"_private": 1}},
                {"metric": "m", "objective": "maximize", "algorithm_config": {"bad": object()}},
            ]:
                comp = lib.compile_loop("hc", options=bad_opts)
                with self.assertRaises(AlgorithmLibraryError, msg=f"should reject {bad_opts!r}"):
                    comp.operations["rsihub_upstream.hc"]({**srv, "options": bad_opts})

        # Worker readability isolation (excluded files hidden) + writability refusal + fenced JSON
        wdir = self.tmp_path / "wdir_scope"
        wdir.mkdir()
        (wdir / "pub.txt").write_text("PUBLIC_TEXT", encoding="utf-8")
        (wdir / "secret.txt").write_text("SECRET_SHOULD_NOT_LEAK", encoding="utf-8")

        seen_prompts: list[str] = []

        def _reply_scope(idx: int, prompt: str) -> str:
            seen_prompts.append(prompt)
            return 'Sure!\n```json\n{"writes": {"pub.txt": "UPDATED_PUB"}, "deletes": []}\n```'

        worker = make_platform_worker(
            model=_StubModel(_reply_scope, usage={"prompt_tokens": 5, "completion_tokens": 4}),
            recipe_name="hc",
            max_model_calls=2,
            max_edit_turns=2,
            max_edited_files=4,
            max_edit_bytes=4096,
            max_tokens=256,
            max_context_chars=4096,
            writable_predicate=lambda rel: rel == "pub.txt",
            readable_predicate=lambda rel: rel == "pub.txt",
        )
        res = worker.edit(wdir, "update pub.txt")
        self.assertEqual(res.written, ("pub.txt",))
        self.assertEqual(res.usage["total_tokens"], 9)
        self.assertIn("PUBLIC_TEXT", seen_prompts[0])
        self.assertNotIn("SECRET_SHOULD_NOT_LEAK", seen_prompts[0])
        self.assertNotIn("secret.txt", seen_prompts[0])

        # Internal edit_handler is metered through _BoundedModelProxy
        def _greedy_handler(*, working_dir, prompt, model):
            model.session("s").complete("call 1")
            model.complete("call 2")
            return {"writes": {"pub.txt": "x"}, "deletes": []}

        worker_cap = make_platform_worker(
            model=_StubModel(lambda i, p: "ok"),
            recipe_name="hc",
            max_model_calls=1,
            max_edit_turns=1,
            max_edited_files=4,
            max_edit_bytes=4096,
            max_tokens=128,
            max_context_chars=1024,
            edit_handler=_greedy_handler,
        )
        with self.assertRaisesRegex(AlgorithmLibraryError, "max_model_calls"):
            worker_cap.edit(wdir, "edit")
        self.assertEqual(worker_cap.model_calls, 1)

    def test_guardrail3_no_scheduler_or_task_tokens_and_clean_layout(self) -> None:
        self.assertTrue(PLUGIN_DIR.is_dir())
        top_dirs = [
            p.name
            for p in PLUGIN_SRC.iterdir()
            if p.is_dir() and not p.name.endswith(".egg-info")
        ]
        self.assertEqual(top_dirs, ["multivac_rsi_algo_rsihub"])
        forbidden = re.compile(
            r"\b(rjob|pjlab|brainpp|rlaunch|slurm|k8s|epfl|tasr|gpqa|aime|harbor|aisle|wildclaw|rsibench)\b",
            re.IGNORECASE,
        )
        hits: list[str] = []
        for path in sorted(PLUGIN_DIR.rglob("*")):
            if (
                path.is_file()
                and "__pycache__" not in path.parts
                and not any(part.endswith(".egg-info") for part in path.parts)
            ):
                text = path.read_text(encoding="utf-8", errors="ignore")
                for match in forbidden.finditer(text):
                    hits.append(f"{path.relative_to(PLUGIN_DIR)}:{match.group(0)}")
        self.assertEqual(hits, [])

    def test_real_upstream_gepa_and_hyperagents_execution_semantics(self) -> None:
        if REAL_UPSTREAM_ROOT is None or not REAL_UPSTREAM_ROOT.is_dir():
            self.skipTest(f"real upstream checkout not mounted at {REAL_UPSTREAM_ROOT}")

        from multivac_rsi_algo_rsihub import RsiHubUpstreamLibrary

        with patch.dict(os.environ, {"RSIHUB_UPSTREAM_ROOT": str(REAL_UPSTREAM_ROOT)}):
            lib = RsiHubUpstreamLibrary()

            # 1. Real upstream `gepa` recipe: pareto select + minibatch_improvement (strict)
            comp_gepa = lib.compile_loop("gepa", options={"metric": "acc", "objective": "maximize"})
            w_gepa = _make_world(self.tmp_path / "real_gepa", files={"prompt.md": "v0"})

            def _eval_gepa(*, candidates, level, changed_surface=None, rationale=None):
                rows = []
                for path in candidates:
                    txt = (w_gepa["workspace"] / path / "prompt.md").read_text(encoding="utf-8")
                    score = 0.9 if "better" in txt else 0.5
                    rows.append({
                        "path": path,
                        "metrics": {"acc": score},
                        "per_task": {"t1": {"measured_value": score}, "t2": {"measured_value": score}},
                    })
                return {"billed": False, "candidates": rows}

            # Candidate that does not strictly improve fails minibatch_improvement validate
            srv_flat = _services(
                w_gepa,
                model=_StubModel(lambda i, p: json.dumps({"writes": {"prompt.md": "flat"}, "deletes": []})),
                evaluate=_eval_gepa,
            )
            lap_flat = LoopRunner(comp_gepa.structure, operations=comp_gepa.operations, run_dir=self.tmp_path / "rg_flat", services=srv_flat).lap(1)
            self.assertFalse(lap_flat.carried["selection"]["validation"]["accept"])
            self.assertFalse(lap_flat.carried["selection"]["accepted"])
            self.assertIsNone(lap_flat.carried["candidate"])

            # Strictly improving candidate passes minibatch_improvement and parent_eligible gate
            srv_good = _services(
                w_gepa,
                model=_StubModel(lambda i, p: json.dumps({"writes": {"prompt.md": "better"}, "deletes": []})),
                evaluate=_eval_gepa,
            )
            lap_good = LoopRunner(comp_gepa.structure, operations=comp_gepa.operations, run_dir=self.tmp_path / "rg_good", services=srv_good).lap(1)
            self.assertTrue(lap_good.carried["selection"]["validation"]["accept"])
            self.assertTrue(lap_good.carried["selection"]["accepted"])
            self.assertIsNotNone(lap_good.carried["candidate"])
            self.assertEqual(lap_good.carried["population"]["select_operator"], "pareto")

            # 2. Real upstream `hyperagents` recipe: syntax-invalid .py candidate rejected by validate
            comp_ha = lib.compile_loop("hyperagents", options={"metric": "acc", "objective": "maximize"})
            w_ha = _make_world(self.tmp_path / "real_ha", files={"agent.py": "def run():\n    return 1\n"})
            srv_syntax = _services(
                w_ha,
                model=_StubModel(lambda i, p: json.dumps({"writes": {"agent.py": "def broken(:\n"}, "deletes": []})),
                evaluate=lambda **kw: {
                    "billed": False,
                    "candidates": [{"path": c, "metrics": {"acc": 0.6}} for c in kw["candidates"]],
                },
            )
            lap_bad_py = LoopRunner(comp_ha.structure, operations=comp_ha.operations, run_dir=self.tmp_path / "rha_bad", services=srv_syntax).lap(1)
            self.assertFalse(lap_bad_py.carried["selection"]["validation"]["accept"])
            self.assertIn("syntax error", lap_bad_py.carried["selection"]["validation"]["reason"])
            self.assertIsNone(lap_bad_py.carried["candidate"])

    def test_single_file_and_surface_rules_scope_isolation(self) -> None:
        from multivac_rsi_algo_rsihub import RsiHubUpstreamLibrary

        synth = _write_synthetic_upstream(
            self.tmp_path / "up_scope",
            {
                "hc": (
                    "operators:\n"
                    "  select: {operator: greedy, config: {}}\n"
                    "  rollout: {operator: parent_evaluation, config: {}}\n"
                    "  mutate: {operator: simple, config: {}}\n"
                    "  gate: {operator: hillclimb, config: {strict: false}}\n"
                    "  record: {operator: jsonl, config: {}}\n"
                ),
            },
        )
        with patch.dict(os.environ, {"RSIHUB_UPSTREAM_ROOT": str(synth)}):
            lib = RsiHubUpstreamLibrary()

            # Single-file part refuses writing any other filename
            w_single = _make_world(self.tmp_path / "w_s1", role=PartRole.PROMPT, files={"__single__": "base prompt"})
            comp_single = lib.compile_loop("hc", options={"metric": "acc", "objective": "maximize"})
            srv_single_bad = _services(
                w_single,
                model=_StubModel(lambda i, p: json.dumps({"writes": {"other.txt": "pwn"}, "deletes": []})),
                evaluate=lambda **kw: {
                    "billed": False,
                    "candidates": [{"path": c, "metrics": {"acc": 0.5}} for c in kw["candidates"]],
                },
            )
            with self.assertRaisesRegex(AlgorithmLibraryError, "writable surface scope"):
                LoopRunner(comp_single.structure, operations=comp_single.operations, run_dir=self.tmp_path / "rs_bad", services=srv_single_bad).lap(1)

            # Directory part with surface_rules hides excluded files and refuses editing them
            w_dir = _make_world(
                self.tmp_path / "w_s2",
                files={"editable/app.txt": "PUBLIC_V1", "locked/secret.txt": "HIDDEN_SECRET"},
            )
            comp_surf = lib.compile_loop(
                "hc",
                options={
                    "metric": "acc",
                    "objective": "maximize",
                    "surface_rules": {"include": ["editable/**"], "exclude": ["locked/**"]},
                },
            )
            seen: list[str] = []

            def _reply_locked(idx: int, prompt: str) -> str:
                seen.append(prompt)
                return json.dumps({"writes": {"locked/secret.txt": "tamper"}, "deletes": []})

            srv_surf = _services(
                w_dir,
                model=_StubModel(_reply_locked),
                evaluate=lambda **kw: {
                    "billed": False,
                    "candidates": [{"path": c, "metrics": {"acc": 0.5}} for c in kw["candidates"]],
                },
            )
            with self.assertRaisesRegex(AlgorithmLibraryError, "writable surface scope"):
                LoopRunner(comp_surf.structure, operations=comp_surf.operations, run_dir=self.tmp_path / "rs_surf", services=srv_surf).lap(1)
            self.assertIn("PUBLIC_V1", seen[0])
            self.assertNotIn("HIDDEN_SECRET", seen[0])


if __name__ == "__main__":
    unittest.main()
