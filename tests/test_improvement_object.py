"""The improvement object declares itself, is versioned, and stays traceable."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from multivac_rsi.improvement_object import (
    UNDECLARED_PART,
    LARGE_PART_BYTES,
    DigestMode,
    ImprovementObjectError,
    ObjectDeclaration,
    ObjectKind,
    ObjectPart,
    FLASHRSI_PART_ROLES,
    FLASHRSI_ROLES,
    RETIRED_PART_ROLES,
    PartRole,
    VersionLedger,
    changed_parts,
    execution_scope,
    flashrsi_role,
    role_of,
    undeclared_changes,
)


def harness_declaration(*, mutable=("agents",)) -> ObjectDeclaration:
    return ObjectDeclaration(
        object_id="l0.harness", kind=ObjectKind.HARNESS, declared_by="task",
        parts=(
            ObjectPart(name="agents", role=PartRole.PROMPT, location="AGENTS.md",
                       mutable="agents" in mutable),
            ObjectPart(name="skills", role=PartRole.SKILL, location="skills",
                       mutable="skills" in mutable),
            ObjectPart(name="limits", role=PartRole.CONFIG, location="limits.json",
                       mutable="limits" in mutable),
        ))


@pytest.fixture()
def harness_root(tmp_path):
    root = tmp_path / "harness"
    (root / "skills").mkdir(parents=True)
    (root / "AGENTS.md").write_text("observe, change, experiment\n", encoding="utf-8")
    (root / "skills" / "solve.md").write_text("try the obvious thing first\n", encoding="utf-8")
    (root / "limits.json").write_text(json.dumps({"max_attempts": 15}), encoding="utf-8")
    return root


# --------------------------------------------------------------- declaration
def test_a_declaration_states_kind_parts_and_what_may_change():
    declaration = harness_declaration(mutable=("agents", "skills"))
    assert declaration.kind is ObjectKind.HARNESS
    assert declaration.mutable_parts() == ("agents", "skills")
    assert set(declaration.mutable_roles) == {PartRole.PROMPT, PartRole.SKILL}
    assert declaration.parts_in_role("config")[0].name == "limits"


def test_the_part_roles_are_ours_and_keep_weights_harness_and_training_apart():
    """The distinction the platform exists to record cannot be one bucket."""
    assert [r.value for r in PartRole] == [
        "weights", "harness", "train_script", "data", "solver", "solution",
        "prompt", "skill", "config"]
    assert len({PartRole.WEIGHTS, PartRole.HARNESS, PartRole.TRAIN_SCRIPT}) == 3
    assert "runtime" not in {r.value for r in PartRole}


def test_each_of_our_roles_maps_to_one_of_flashrsis_five_and_not_back():
    """Lossy at the boundary, on purpose, and never in our own records."""
    assert set(FLASHRSI_ROLES) == set(PartRole), "a new role needs a FlashRSI landing"
    assert set(FLASHRSI_ROLES.values()) <= set(FLASHRSI_PART_ROLES)
    assert flashrsi_role(PartRole.SOLVER) == "tool"
    assert flashrsi_role("prompt") == "prompt"
    # The three that must stay apart here all land on their one coarse bucket.
    assert {flashrsi_role(r) for r in
            (PartRole.WEIGHTS, PartRole.HARNESS, PartRole.TRAIN_SCRIPT)} == {"runtime"}


def test_a_loop_is_a_kind_and_must_name_the_cycle_below_it():
    loop = ObjectDeclaration(
        object_id="l1.loop", kind=ObjectKind.LOOP, inner_object_id="l0.loop",
        parts=(ObjectPart(name="recipe", role=PartRole.CONFIG, location="loop.json"),))
    assert loop.kind is ObjectKind.LOOP and loop.inner_object_id == "l0.loop"
    with pytest.raises(ImprovementObjectError, match="inner_object_id"):
        ObjectDeclaration(object_id="l1.loop", kind=ObjectKind.LOOP,
                          parts=(ObjectPart(name="recipe", role=PartRole.CONFIG,
                                            location="loop.json"),))


def test_every_kind_the_platform_promises_exists():
    assert {k.value for k in ObjectKind} == {"harness", "data", "weights", "operator", "loop",
                                              "decision"}


def test_a_declaration_round_trips_through_json_and_refuses_unknown_keys():
    declaration = harness_declaration()
    assert ObjectDeclaration.from_dict(declaration.to_dict()) == declaration
    with pytest.raises(ImprovementObjectError, match="nothing reads"):
        ObjectDeclaration.from_dict({**declaration.to_dict(), "allow_everything": True})


def test_a_part_location_stays_under_the_root():
    for bad in ("/etc/passwd", "../gold.json"):
        with pytest.raises(ImprovementObjectError, match="root-relative"):
            ObjectPart(name="x", role=PartRole.CONFIG, location=bad)


def test_the_loose_changed_surface_strings_map_onto_our_roles():
    assert role_of("skills") is PartRole.SKILL
    assert role_of("train_script") is PartRole.TRAIN_SCRIPT
    assert role_of("weights") is PartRole.WEIGHTS
    assert role_of("harness") is PartRole.HARNESS
    # The most and second-most frequent value real runs ever submitted; the
    # borrowed map had no entry for either.
    assert role_of("training_data") is PartRole.DATA
    assert role_of("solver") is PartRole.SOLVER
    assert role_of("not a surface") is None
    # A path or a sentence is still not a token, and is still not guessed at.
    assert role_of("solver/search/p006.py") is None


def test_a_record_written_under_a_retired_role_name_is_refused_not_relabelled():
    """The three historical cases of "runtime" meant three different things."""
    raw = {"name": "shards", "role": "runtime", "location": "shards", "mutable": True}
    with pytest.raises(ImprovementObjectError, match="was retired"):
        ObjectPart.from_dict(raw)
    with pytest.raises(ImprovementObjectError, match="harness, train_script"):
        ObjectPart.from_dict(raw)
    # "tool" resolves, because every use of it in this deployment was a solver.
    assert RETIRED_PART_ROLES["tool"] == "solver"


def test_the_vocabulary_the_monitor_advertises_is_the_role_set():
    """An agent is told which words name a role, so the two cannot drift."""
    from multivac_rsi.monitor import Monitor, SubmitRecord
    from multivac_rsi.runner import native_gate_tools

    names = [r.value for r in PartRole]

    def record(attempt_id, digest):
        return SubmitRecord(attempt_id=attempt_id, kind="solver", payload_sha256=digest,
                            saw_last_result=True, rationale="a reason", changed_surface="")

    reported = " ".join(Monitor().audit_evidence(
        (record("a1", "d1"), record("a2", "d2"))).reasons)
    assert "missing changed_surface" in reported
    for name in names:
        assert name in reported, name

    submit = next(op for op in native_gate_tools.evaluation_operations()
                  if op["op"] == "eval.submit_attempt")
    described = submit["parameters"]["properties"]["changed_surface"]["description"]
    for name in names:
        assert name in described, name
    for retired in RETIRED_PART_ROLES:
        assert f" {retired}," not in described and f" {retired}." not in described


# ------------------------------------------------------------------ identity
def test_identity_is_the_part_manifest_not_a_whole_tree_hash(harness_root):
    declaration = harness_declaration()
    manifest = declaration.scan(harness_root)
    (harness_root / "model.safetensors.corrupt").write_bytes(b"\xff" * 4096)
    again = declaration.scan(harness_root)
    assert again.manifest_digest == manifest.manifest_digest, (
        "an undeclared file beside a declared part must not change identity")


def test_an_undeclared_sibling_is_never_opened(harness_root, monkeypatch):
    declaration = harness_declaration()
    corrupt = harness_root / "shard-00001.safetensors.corrupt"
    corrupt.write_bytes(b"\x00" * 1024)
    opened: list[str] = []
    real_open = type(corrupt).open

    def watching_open(self, *args, **kwargs):
        opened.append(str(self))
        return real_open(self, *args, **kwargs)

    monkeypatch.setattr(type(corrupt), "open", watching_open)
    declaration.scan(harness_root)
    assert not any("corrupt" in name for name in opened)


def test_a_large_part_is_sampled_rather_than_read_whole(tmp_path):
    root = tmp_path / "weights"
    root.mkdir()
    shard = root / "shard.safetensors"
    with shard.open("wb") as stream:
        stream.truncate(LARGE_PART_BYTES + 8)
    declaration = ObjectDeclaration(
        object_id="base.weights", kind=ObjectKind.WEIGHTS,
        parts=(ObjectPart(name="shard", role=PartRole.WEIGHTS,
                          location="shard.safetensors"),))
    part = declaration.scan(root).part("shard")
    assert part.digest_mode is DigestMode.SAMPLED
    assert part.size_bytes == LARGE_PART_BYTES + 8


def test_a_version_of_a_large_object_is_a_reference_not_a_copy(tmp_path, harness_root):
    ledger = VersionLedger(tmp_path / "objects")
    declaration = harness_declaration()
    version = ledger.add(declaration, declaration.scan(harness_root),
                         produced_by="round/1/experiment->observe/0")
    located = version.locate()
    assert located["agents"] == str(harness_root / "AGENTS.md")
    stored = (tmp_path / "objects" / "versions.jsonl").read_text(encoding="utf-8")
    assert "observe, change, experiment" not in stored, "the ledger stores digests, not bytes"


# ----------------------------------------------------------- version control
def test_each_change_yields_an_identifiable_ordered_version(tmp_path, harness_root):
    ledger = VersionLedger(tmp_path / "objects")
    declaration = harness_declaration()
    first = ledger.commit_boundary(declaration, harness_root, produced_by="round/1/boundary")
    (harness_root / "AGENTS.md").write_text("observe harder\n", encoding="utf-8")
    second = ledger.commit_boundary(declaration, harness_root, produced_by="round/2/boundary")
    assert (first.version_id, second.version_id) == ("l0.harness@v0000", "l0.harness@v0001")
    assert second.parent == first.version_id and second.sequence == 1
    assert first.manifest_digest != second.manifest_digest
    assert [v.version_id for v in ledger.lineage(second.version_id)] == \
        [first.version_id, second.version_id]
    assert ledger.children(first.version_id) == [ledger.get(second.version_id)]


def test_any_version_can_be_retrieved_and_verified(tmp_path, harness_root):
    ledger = VersionLedger(tmp_path / "objects")
    declaration = harness_declaration()
    version = ledger.commit_boundary(declaration, harness_root, produced_by="round/1/boundary")
    assert ledger.get(version.version_id) == version
    assert version.verify() == ()
    (harness_root / "limits.json").write_text(json.dumps({"max_attempts": 999}),
                                              encoding="utf-8")
    assert version.verify() == ("limits",)


def test_a_version_carries_its_own_declaration_so_an_old_run_replays(tmp_path, harness_root):
    ledger = VersionLedger(tmp_path / "objects")
    declaration = harness_declaration()
    version = ledger.commit_boundary(declaration, harness_root, produced_by="round/1/boundary")
    reloaded = VersionLedger(tmp_path / "objects").get(version.version_id)
    assert reloaded.declaration == declaration, (
        "a version must be replayable without launch_inputs.json, which older runs lack")


def test_a_version_must_name_the_step_that_produced_it(tmp_path, harness_root):
    ledger = VersionLedger(tmp_path / "objects")
    declaration = harness_declaration()
    with pytest.raises(ImprovementObjectError, match="step that produced it"):
        ledger.add(declaration, declaration.scan(harness_root), produced_by="  ")


def test_a_revert_names_the_version_it_undoes(tmp_path, harness_root):
    ledger = VersionLedger(tmp_path / "objects")
    declaration = harness_declaration()
    first = ledger.commit_boundary(declaration, harness_root, produced_by="round/1/boundary")
    (harness_root / "AGENTS.md").write_text("worse\n", encoding="utf-8")
    second = ledger.commit_boundary(declaration, harness_root, produced_by="round/2/boundary")
    (harness_root / "AGENTS.md").write_text("observe, change, experiment\n", encoding="utf-8")
    third = ledger.add(declaration, declaration.scan(harness_root),
                       produced_by="round/3/boundary", reverts=first.version_id)
    assert third.reverts == first.version_id and third.parent == second.version_id
    assert third.manifest_digest == first.manifest_digest
    with pytest.raises(ImprovementObjectError, match="unknown reverted"):
        ledger.add(declaration, declaration.scan(harness_root),
                   produced_by="round/4/boundary", reverts="nope@v0000")


# ------------------------------------------------------------- traceability
def test_a_version_traces_back_to_a_step_and_forward_to_its_results(tmp_path, harness_root):
    ledger = VersionLedger(tmp_path / "objects")
    declaration = harness_declaration()
    version = ledger.commit_boundary(declaration, harness_root,
                                     produced_by="round/2/change/0", author="L1")
    ledger.record_result(version.version_id, metric="accuracy", value=0.8672,
                         profile_id="train", step="round/2/experiment/0", billed=False)
    ledger.record_result(version.version_id, metric="accuracy", value=0.4219,
                         profile_id="gate", step="round/2/experiment/1")
    trace = ledger.trace(version.version_id)
    assert trace["produced_by"] == "round/2/change/0"
    assert [r["value"] for r in trace["results"]] == [0.8672, 0.4219]
    assert [r.value for r in ledger.results(version.version_id, billed_only=True)] == [0.4219]


def test_a_result_cannot_be_bound_to_a_version_that_was_never_recorded(tmp_path):
    ledger = VersionLedger(tmp_path / "objects")
    with pytest.raises(ImprovementObjectError, match="unknown version"):
        ledger.record_result("ghost@v0000", metric="accuracy", value=1.0)


# ------------------------------------------------- declared surface + scope
def test_a_change_outside_the_declared_mutable_surface_is_named(harness_root):
    declaration = harness_declaration(mutable=("agents",))
    before = declaration.scan(harness_root)
    (harness_root / "AGENTS.md").write_text("observe twice\n", encoding="utf-8")
    (harness_root / "limits.json").write_text(json.dumps({"max_attempts": 400}),
                                              encoding="utf-8")
    after = declaration.scan(harness_root)
    assert changed_parts(before, after) == ("agents", "limits")
    assert undeclared_changes(declaration, before, after) == ("limits",)


def test_narrowing_a_declaration_can_only_remove_mutable_parts():
    declaration = harness_declaration(mutable=("agents", "skills"))
    narrowed = declaration.narrowed_to(mutable_parts=["agents", "limits"])
    assert narrowed.mutable_parts() == ("agents",), (
        "narrowing must not make an immutable part mutable")


def test_a_candidate_always_executes_whole(harness_root):
    declaration = harness_declaration()
    assert execution_scope(declaration, changed=["agents"]) == ("agents", "skills", "limits")
    assert execution_scope(declaration) == execution_scope(declaration, changed=["limits"])
    with pytest.raises(ImprovementObjectError, match="declares no part"):
        execution_scope(declaration, changed=["gold"])


# --------------------------------------------------------------- the run path
#
# Everything above exercises the module on its own. These exercise the wiring:
# a run declares its objects, the Broker versions them at the round it accepts
# an evaluation at, and refuses a candidate that moved a part the declaration
# holds fixed. Without a caller the whole feature is an empty ledger.

def epfl6_package():
    from multivac_rsi.task_package import load_task_package
    return load_task_package(Path(__file__).parents[1] / "examples/task_packages/epfl_lut6_synthesis")


def test_the_epfl6_package_declares_the_harness_and_the_data_it_is_scored_on():
    """The task says what a round changes; the run says where those parts are."""
    declared = {item.object_id: item for item in epfl6_package().host.improvement_objects}
    assert set(declared) == {"epfl6-solver-harness", "epfl6-benchmark-data"}
    harness = declared["epfl6-solver-harness"]
    data = declared["epfl6-benchmark-data"]
    assert harness.kind is ObjectKind.HARNESS and harness.mutable_parts() == ("solver",)
    # The circuits, their splits and the published references are what the
    # score means. A run that changed one would be measuring another task.
    assert data.kind is ObjectKind.DATA and data.mutable_parts() == ()
    assert [part.name for part in data.parts] == ["instances", "splits", "references", "checksums"]
    # The declarer is stamped by the loader, not read from the file.
    assert {item.declared_by for item in (harness, data)} == {"task"}
    config = json.loads((Path(__file__).parents[1]
                         / "examples/run_configs/epfl_lut6_synthesis_configured.json")
                        .read_text(encoding="utf-8"))
    roots = config["task_setup"]["options"]["improvement_objects"]
    assert roots == {"epfl6-solver-harness": "workspace:", "epfl6-benchmark-data": "source:data"}


def test_the_tasr26_package_declares_its_solver_mutable_and_its_data_and_checker_fixed():
    """D3: rsihub and flashrsi on a second task with no adapter change.

    Run v02cpu-d3-rsihub-tasr26-20261115a died in 43 s at
    ``part_edit.declaration_of`` because this package declared no object, so
    the adapters had no part to read. The solver directory is the one surface
    a round may change; the instances, splits, baseline references, the
    official checker binary and the checksums are what a score means.
    """
    from multivac_rsi.task_package import load_task_package
    package = load_task_package(Path(__file__).parents[1]
                                / "examples/task_packages/roadef2026_segment_routing")
    declared = {item.object_id: item for item in package.host.improvement_objects}
    assert set(declared) == {"tasr26-solver-harness", "tasr26-benchmark-data"}
    harness = declared["tasr26-solver-harness"]
    data = declared["tasr26-benchmark-data"]
    assert harness.kind is ObjectKind.HARNESS and harness.mutable_parts() == ("solver",)
    assert data.kind is ObjectKind.DATA and data.mutable_parts() == ()
    assert [part.name for part in data.parts] == [
        "instances", "splits", "references", "checker", "checksums"]
    assert data.closed_root is True


def _declared_object_ids(config_path: Path, config: dict) -> set:
    from multivac_rsi.task_package import load_task_package
    package = load_task_package((config_path.parent / config["package"]).resolve())
    return {item.object_id for item in package.host.improvement_objects}


def test_every_example_config_binds_exactly_the_objects_its_package_declares():
    """The Broker refuses a disagreement either way at open; catch it statically.

    A package that declares an object and a config that binds no root for it
    (or the reverse) is a run that dies before its first round. Every shipped
    single-run config is held to its package here, so declaring objects on a
    package cannot silently break a config that uses it.
    """
    root = Path(__file__).parents[1] / "examples/run_configs"
    checked = []
    for path in sorted(root.glob("*.json")):
        config = json.loads(path.read_text(encoding="utf-8"))
        options = (config.get("task_setup") or {}).get("options") or {}
        if not isinstance(config.get("package"), str) or "evaluation" not in options:
            continue
        bound = set(options.get("improvement_objects") or {})
        assert bound == _declared_object_ids(path, config), path.name
        checked.append(path.name)
    assert {"roadef2026_segment_routing_configured.json", "val_tasr26_single_opencode.json",
            "val_tasr26_rsihub.json", "val_tasr26_flashrsi.json",
            "epfl_lut6_synthesis_configured.json"} <= set(checked)


def _own_loop_plugins(config: dict) -> set:
    """Every operation plugin the config's **own** loop blocks declare.

    The file's text is not the universe. A two-layer entry carries a ready
    structure for the run below in its Agent inventory, and that structure is
    walked by the lower configuration, which is held to this rule on its own
    (``*_lower.json``). Matching the plugin text anywhere in the file asked the
    *upper* run to bind an object for a part its own loop never touches -- and
    its package, rsi_layer, declares no object to bind, so the only way to
    satisfy that reading was to stop offering the structure.
    """
    found = set()

    def walk(value, inside_loop):
        if isinstance(value, dict):
            for key, item in value.items():
                if key == "loop" and isinstance(item, dict):
                    walk(item, True)
                    continue
                if inside_loop and key == "plugin" and isinstance(item, str):
                    found.add(item)
                walk(item, inside_loop)
        elif isinstance(value, list):
            for item in value:
                walk(item, inside_loop)

    walk(config, False)
    return found


def test_a_config_running_an_adapted_algorithm_binds_an_object_for_it_to_edit():
    """rsihub and flashrsi read and change a declared part; without one they refuse."""
    root = Path(__file__).parents[1] / "examples/run_configs"
    seen = []
    for path in sorted(root.glob("*.json")):
        config = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(config.get("package"), str):
            continue
        if not any("multivac_rsi.loop_operations.rsihub:" in plugin
                   or "multivac_rsi.loop_operations.flashrsi:" in plugin
                   for plugin in _own_loop_plugins(config)):
            continue
        assert config["task_setup"]["options"].get("improvement_objects"), path.name
        seen.append(path.name)
    assert {"val_tasr26_rsihub.json", "val_tasr26_flashrsi.json",
            "accept_10_color_safety_l1_hill_climb.json",
            "accept_11_color_safety_l1_opro.json",
            "accept_13_color_safety_l2_l0_hill_climb_lower.json",
            "accept_14_color_safety_l2_l0_opro_lower.json"} <= set(seen)

    # The case the file-text reading got wrong, kept as a case: the upper run of
    # a stack carries one of these structures for the run below and binds
    # nothing, because what it may change is the loop below (layers[0].
    # lower_object) and not a part of its own; the run below binds the part.
    upper = root / "accept_12_color_safety_l2_l0_gepa.json"
    assert "multivac_rsi.loop_operations.flashrsi:" in upper.read_text(encoding="utf-8")
    assert upper.name not in seen
    carried = json.loads(upper.read_text(encoding="utf-8"))["task_setup"]["options"]
    assert not carried.get("improvement_objects")
    assert carried["evaluation"]["options"]["layers"][0]["lower_object"] == "color-safety-solver"
    lower = json.loads((root / "accept_12_color_safety_l2_l0_gepa_lower.json")
                       .read_text(encoding="utf-8"))
    assert set(lower["task_setup"]["options"]["improvement_objects"]) == {
        "color-safety-solver", "color-safety-data"}


def test_declared_by_is_stamped_by_the_loader_and_never_read_from_the_file():
    from multivac_rsi.improvement_object import load_declarations
    row = {"object_id": "o", "kind": "harness",
           "parts": [{"name": "p", "role": "solver", "location": "p", "mutable": True}]}
    assert load_declarations([row], declared_by="algorithm")[0].declared_by == "algorithm"
    assert load_declarations({"objects": [row]}, declared_by="task")[0].declared_by == "task"
    with pytest.raises(ImprovementObjectError, match="names its own declarer"):
        load_declarations([{**row, "declared_by": "platform"}], declared_by="task")
    with pytest.raises(ImprovementObjectError, match="share an object_id"):
        load_declarations([row, row], declared_by="task")


def solver_objects(workroot, data_root, *, closed_data=False):
    """The epfl6 shape: a mutable harness in the workspace, fixed data beside it."""
    harness = ObjectDeclaration(
        object_id="epfl6-solver-harness", kind=ObjectKind.HARNESS, declared_by="task",
        parts=(ObjectPart(name="solver", role=PartRole.SOLVER, location="solver", mutable=True),))
    data = ObjectDeclaration(
        object_id="epfl6-benchmark-data", kind=ObjectKind.DATA, declared_by="task",
        closed_root=closed_data,
        parts=(ObjectPart(name="instances", role=PartRole.DATA, location="instances"),
               ObjectPart(name="splits", role=PartRole.DATA, location="splits.json")))
    return ((harness, workroot), (data, data_root))


def solver_broker(tmp_path, metric="mean_lut_ratio", *, closed_data=False):
    from multivac_rsi.adapters import EvaluationReceipt
    from multivac_rsi.eval_broker import EvalBroker

    workroot = tmp_path / "work"
    (workroot / "solver").mkdir(parents=True)
    (workroot / "solver/run.sh").write_text("echo baseline\n", encoding="utf-8")
    data = tmp_path / "data"
    (data / "instances/ctrl").mkdir(parents=True)
    (data / "instances/ctrl/circuit.aig").write_bytes(b"aig")
    (data / "splits.json").write_text('{"dev": ["ctrl"]}\n', encoding="utf-8")
    scored = []

    class Adapter:
        name = "solver-checker"

        def prepare(self, target, *, run_dir):
            return run_dir / "prepared.json"

        def score(self, value, target, *, run_dir):
            scored.append(Path(value))
            return EvaluationReceipt(
                adapter=self.name, evaluator_fingerprint="eval@sha256:test",
                model_fingerprint=target["execution_context"]["candidate_sha256"],
                metrics={metric: 1.0 - 0.1 * len(scored)})

        def receipt(self):
            return None

        def project_feedback(self, receipt, *, policy):
            return {"metrics": dict(receipt.metrics)}

    ledger = VersionLedger(tmp_path / "run/control/objects")
    broker = EvalBroker.open(
        None, workroot=workroot, run_dir=tmp_path / "run/heval",
        evaluation_adapter=Adapter(),
        evaluation_target={"config_id": "epfl6", "suite": "epfl", "candidate_kind": "solver_program",
                           "feedback": "aggregate",
                           "metrics": [{"id": metric, "direction": "minimize"}]},
        objects=solver_objects(workroot, data, closed_data=closed_data),
        object_ledger=ledger)
    return broker, ledger, workroot, data, scored


def test_the_round_that_accepts_an_evaluation_records_a_version_of_every_object(tmp_path):
    """The acceptance question: which harness and which data produced this score."""
    broker, ledger, workroot, _data, scored = solver_broker(tmp_path)
    # Opening the session versions the state the run was given, so the first
    # submission has something to be compared against.
    assert [v.version_id for v in ledger.versions("epfl6-solver-harness")] == [
        "epfl6-solver-harness@v0000"]
    assert ledger.latest("epfl6-benchmark-data").produced_by == "round/0/experiment->observe/0"

    (workroot / "solver/run.sh").write_text("echo improved\n", encoding="utf-8")
    ack = broker.submit_attempt({"kind": "solver_program", "path": "solver",
                                 "rationale": "map through a smaller cut",
                                 "changed_surface": "solver"})
    assert ack["accepted"] is True and len(scored) == 1

    harness = ledger.latest("epfl6-solver-harness")
    data = ledger.latest("epfl6-benchmark-data")
    assert harness.version_id == "epfl6-solver-harness@v0001"
    assert harness.produced_by == "round/1/experiment->observe/0"
    assert harness.parent == "epfl6-solver-harness@v0000"
    assert harness.manifest.digests()["solver"] != ledger.get(
        "epfl6-solver-harness@v0000").manifest.digests()["solver"]
    # The data did not change, and is still versioned at this round: the score
    # is only comparable because that is on the record rather than assumed.
    assert data.version_id == "epfl6-benchmark-data@v0001"
    assert data.manifest.digests() == ledger.get("epfl6-benchmark-data@v0000").manifest.digests()

    trace = ledger.trace(harness.version_id)
    assert trace["produced_by"] == "round/1/experiment->observe/0"
    assert trace["lineage"] == ["epfl6-solver-harness@v0000", harness.version_id]
    result, = trace["results"]
    assert result["metric"] == "mean_lut_ratio" and result["value"] == pytest.approx(0.9)
    assert result["step"] == "round/1/experiment->observe/0" and result["billed"] is True
    assert result["detail"]["versions"] == {"epfl6-solver-harness": harness.version_id,
                                            "epfl6-benchmark-data": data.version_id}
    assert result["detail"]["attempt_id"] == ack["attempt_id"]
    # The same question answered from the data side.
    assert ledger.trace(data.version_id)["results"][0]["detail"]["versions"] == \
        result["detail"]["versions"]


def test_a_candidate_that_changed_fixed_data_is_refused_before_it_is_scored(tmp_path):
    from multivac_rsi.eval_broker import EvalBrokerError

    broker, ledger, workroot, data, scored = solver_broker(tmp_path)
    (workroot / "solver/run.sh").write_text("echo first\n", encoding="utf-8")
    broker.submit_attempt({"kind": "solver_program", "path": "solver", "rationale": "first",
                           "changed_surface": "solver"})
    assert len(scored) == 1 and broker.iteration_status()["completed_attempts"] == 1

    (data / "instances/ctrl/circuit.aig").write_bytes(b"easier")
    (workroot / "solver/run.sh").write_text("echo second\n", encoding="utf-8")
    with pytest.raises(EvalBrokerError, match="epfl6-benchmark-data.*instances"):
        broker.submit_attempt({"kind": "solver_program", "path": "solver", "rationale": "second",
                               "changed_surface": "solver"})
    # Refused before the evaluator ran, and the attempt was never completed.
    assert len(scored) == 1 and broker.iteration_status()["completed_attempts"] == 1
    assert len(ledger.versions("epfl6-benchmark-data")) == 2


# ------------------------------------------- a path no part declares at all
#
# undeclared_changes iterates changed_parts, which iterates the parts the two
# manifests hold -- the declared ones. So a file written at a path no part
# declares appears in neither manifest, and the one check whose job is to catch
# it could not see it. The path-level tree diff was being done outside the
# platform because the platform could not do it.

def fixed_data_declaration(*, closed_root):
    return ObjectDeclaration(
        object_id="epfl6-benchmark-data", kind=ObjectKind.DATA, declared_by="task",
        closed_root=closed_root,
        parts=(ObjectPart(name="instances", role=PartRole.DATA, location="instances"),
               ObjectPart(name="splits", role=PartRole.DATA, location="splits.json")))


def data_root(tmp_path):
    root = tmp_path / "data"
    (root / "instances/ctrl").mkdir(parents=True)
    (root / "instances/ctrl/circuit.aig").write_bytes(b"aig")
    (root / "splits.json").write_text('{"dev": ["ctrl"]}\n', encoding="utf-8")
    return root


def test_a_file_where_no_part_is_declared_is_invisible_until_the_root_is_closed(tmp_path):
    root = data_root(tmp_path)
    open_declaration = fixed_data_declaration(closed_root=False)
    closed = fixed_data_declaration(closed_root=True)
    before_open, before_closed = open_declaration.scan(root), closed.scan(root)

    # The case: not inside any declared location, so no declared digest moves.
    (root / "hint.json").write_text('{"ctrl": 42}\n', encoding="utf-8")

    # This is the blind spot, asserted rather than described.
    assert changed_parts(before_open, open_declaration.scan(root)) == ()
    assert undeclared_changes(open_declaration, before_open,
                              open_declaration.scan(root)) == ()

    # And this is it closed. The reserved entry is never mutable, so it is
    # always reported rather than allowed by a declaration.
    after = closed.scan(root)
    assert changed_parts(before_closed, after) == (UNDECLARED_PART,)
    assert undeclared_changes(closed, before_closed, after) == (UNDECLARED_PART,)
    assert closed.undeclared_paths(root) == ("hint.json",)
    assert open_declaration.undeclared_paths(root) == ("hint.json",)
    # Names only: nothing undeclared is opened, so identity is still the
    # declared parts and not a whole-tree hash.
    assert after.part(UNDECLARED_PART).size_bytes == 0


def test_a_file_inside_a_declared_directory_was_already_visible(tmp_path):
    """The directory part digests its own subtree, so this half worked."""
    root = data_root(tmp_path)
    declaration = fixed_data_declaration(closed_root=False)
    before = declaration.scan(root)
    (root / "instances/ctrl/extra.aig").write_bytes(b"more")
    assert changed_parts(before, declaration.scan(root)) == ("instances",)


def test_a_declared_part_may_not_take_the_reserved_name():
    with pytest.raises(ImprovementObjectError, match="reserved name"):
        ObjectPart(name=UNDECLARED_PART, role=PartRole.CONFIG, location="x", mutable=True)


def test_a_closed_root_survives_the_document_round_trip_and_narrowing():
    closed = fixed_data_declaration(closed_root=True)
    assert closed.to_dict()["closed_root"] is True
    assert ObjectDeclaration.from_dict(closed.to_dict()).closed_root is True
    assert closed.narrowed_to(mutable_parts=()).closed_root is True
    # Absent means open, which is every declaration written before this.
    assert "closed_root" not in fixed_data_declaration(closed_root=False).to_dict()


def test_the_epfl6_data_object_closes_its_root_and_the_harness_cannot():
    """The harness is rooted at the research workspace, which legitimately holds
    scratch files, so its root cannot be closed; the pinned benchmark source
    can be, and that is where a stray file would change what the score means."""
    declared = {item.object_id: item for item in epfl6_package().host.improvement_objects}
    assert declared["epfl6-benchmark-data"].closed_root is True
    assert declared["epfl6-solver-harness"].closed_root is False


def test_a_candidate_that_wrote_where_nothing_is_declared_is_refused_by_the_run(tmp_path):
    """End to end through the Broker, with the path named in the refusal."""
    from multivac_rsi.eval_broker import EvalBrokerError

    broker, ledger, workroot, data, scored = solver_broker(tmp_path, closed_data=True)
    (workroot / "solver/run.sh").write_text("echo first\n", encoding="utf-8")
    broker.submit_attempt({"kind": "solver_program", "path": "solver", "rationale": "first",
                           "changed_surface": "solver"})
    assert len(scored) == 1

    (data / "hint.json").write_text('{"ctrl": 42}\n', encoding="utf-8")
    (workroot / "solver/run.sh").write_text("echo second\n", encoding="utf-8")
    with pytest.raises(EvalBrokerError, match="paths no part declares: hint.json"):
        broker.submit_attempt({"kind": "solver_program", "path": "solver",
                               "rationale": "second", "changed_surface": "solver"})
    assert len(scored) == 1 and broker.iteration_status()["completed_attempts"] == 1


def test_a_declared_object_with_no_bound_root_is_refused_rather_than_left_unversioned(tmp_path):
    from multivac_rsi.eval_broker import EvalBroker

    package = epfl6_package()
    with pytest.raises(ValueError, match="no root is bound for epfl6-benchmark-data"):
        EvalBroker.open_from_package(
            package, workroot=tmp_path, run_dir=tmp_path / "heval",
            object_roots={"epfl6-solver-harness": tmp_path},
            object_ledger=VersionLedger(tmp_path / "objects"))
    with pytest.raises(ValueError, match="no object is declared for nothing-like-this"):
        EvalBroker.open_from_package(
            package, workroot=tmp_path, run_dir=tmp_path / "heval",
            object_roots={item.object_id: tmp_path for item in package.host.improvement_objects}
            | {"nothing-like-this": tmp_path},
            object_ledger=VersionLedger(tmp_path / "objects"))
    with pytest.raises(ValueError, match="requires a ledger"):
        EvalBroker.open_from_package(
            package, workroot=tmp_path, run_dir=tmp_path / "heval",
            object_roots={item.object_id: tmp_path for item in package.host.improvement_objects})


# ------------------------------------------------------------------ decisions
def _ledger(tmp_path):
    return VersionLedger(tmp_path / "objects")


def _decision(**over):
    from multivac_rsi.improvement_object import Decision
    fields = dict(decision_id="L1:a001", object_id="L1:lower_harness",
                  step="L1 activation a001 after round 1", outcome="selected",
                  considered=("v000", "v001"), selected="v001",
                  grounds="v001 added BDD collapse starts; dev mean 1.399 -> 1.264",
                  from_versions=("v000",), author="L1")
    fields.update(over)
    return Decision(**fields)


def test_decision_is_a_kind_a_round_can_change():
    """``ObjectKind`` says what a round changes, and a round changes decisions."""
    assert ObjectKind.DECISION.value == "decision"
    assert ObjectKind("decision") is ObjectKind.DECISION


def test_a_decision_records_the_set_the_member_the_grounds_and_its_versions():
    """What ``VersionResult`` structurally cannot hold: why, and over what.

    A result says "v001 scored 1.19". It has no room for "v001 was chosen over
    v000, on these grounds", which is the question a trajectory review asks.
    """
    from multivac_rsi.improvement_object import Decision
    decision = _decision()
    assert decision.is_decision() is True
    raw = decision.to_dict()
    assert raw["kind"] == "decision" and raw["outcome"] == "selected"
    assert raw["considered"] == ["v000", "v001"] and raw["selected"] == "v001"
    assert "dev mean" in raw["grounds"] and raw["from_versions"] == ["v000"]
    assert Decision.from_dict(raw) == decision


def test_a_decision_without_grounds_is_refused():
    """Grounds are required, which is the point of the typed record.

    epfl6-layered-20261102b recorded three activations whose engine was never
    installed as ordinary passes. "No grounds, because the driver was
    unavailable" must not be writable as a decision at all.
    """
    with pytest.raises(ImprovementObjectError, match="grounds"):
        _decision(grounds="")
    with pytest.raises(ImprovementObjectError, match="grounds"):
        _decision(outcome="declined", selected=None, grounds="   ")


def test_a_pass_with_grounds_is_a_decision_and_a_stall_is_not():
    """Declining, having looked, is a decision; never answering is not."""
    from multivac_rsi.improvement_object import DecisionOutcome
    declined = _decision(outcome="declined", selected=None,
                         grounds="round 1 is still the best harness; nothing to change")
    assert declined.is_decision() is True and declined.outcome is DecisionOutcome.DECLINED
    stalled = _decision(outcome="no_decision", selected=None, grounds="",
                        reason="no decision within 40 turns")
    assert stalled.is_decision() is False


def test_a_no_decision_may_not_borrow_the_shape_of_a_decision():
    with pytest.raises(ImprovementObjectError, match="no grounds"):
        _decision(outcome="no_decision", selected=None, grounds="looked and declined",
                  reason="no decision within 40 turns")
    with pytest.raises(ImprovementObjectError, match="selected nothing"):
        _decision(outcome="no_decision", grounds="", reason="stalled")
    with pytest.raises(ImprovementObjectError, match="why no decision"):
        _decision(outcome="no_decision", selected=None, grounds="", reason="")


def test_a_selected_member_must_come_from_the_set_it_was_chosen_from():
    with pytest.raises(ImprovementObjectError, match="not in the candidate set"):
        _decision(selected="v009")


def test_a_decision_names_the_step_that_made_it():
    with pytest.raises(ImprovementObjectError, match="names the step"):
        _decision(step="  ")


def test_the_ledger_appends_decisions_and_can_drop_the_stalls(tmp_path):
    ledger = _ledger(tmp_path)
    ledger.record_decision(_decision())
    ledger.record_decision(_decision(decision_id="L1:a002", outcome="no_decision", selected=None,
                                     grounds="", reason="no decision within 40 turns"))
    assert [d.decision_id for d in ledger.decisions()] == ["L1:a001", "L1:a002"]
    assert [d.decision_id for d in ledger.decisions(made_only=True)] == ["L1:a001"]
    assert ledger.decisions(object_id="nothing-of-that-name") == []
    assert len(_ledger(tmp_path).decisions()) == 2, "a second ledger over the same root reads them"


def test_a_version_trace_reaches_the_decisions_made_from_it(tmp_path, harness_root):
    """Traceability: from a version to the choices that were made over it."""
    ledger = _ledger(tmp_path)
    version = ledger.commit_boundary(harness_declaration(), harness_root, produced_by="round/1/boundary")
    ledger.record_decision(_decision(considered=("v000", version.version_id),
                                     selected=version.version_id,
                                     from_versions=(version.version_id,)))
    trace = ledger.trace(version.version_id)
    assert [d["decision_id"] for d in trace["decisions"]] == ["L1:a001"]
    assert trace["decisions"][0]["grounds"]
