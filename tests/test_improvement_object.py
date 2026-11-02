"""The improvement object declares itself, is versioned, and stays traceable."""
from __future__ import annotations

import json

import pytest

from rsiplat.improvement_object import (
    LARGE_PART_BYTES,
    DigestMode,
    ImprovementObjectError,
    ObjectDeclaration,
    ObjectKind,
    ObjectPart,
    PartRole,
    VersionLedger,
    changed_parts,
    execution_scope,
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


def test_the_five_part_roles_are_flashrsis_five():
    assert [r.value for r in PartRole] == ["prompt", "skill", "tool", "runtime", "config"]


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


def test_the_loose_changed_surface_strings_map_onto_the_five_roles():
    assert role_of("skills") is PartRole.SKILL
    assert role_of("train_script") is PartRole.RUNTIME
    assert role_of("not a surface") is None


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
        parts=(ObjectPart(name="shard", role=PartRole.RUNTIME,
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


# ------------------------------------------------------------------ decisions
def _ledger(tmp_path):
    return VersionLedger(tmp_path / "objects")


def _decision(**over):
    from rsiplat.improvement_object import Decision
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
    from rsiplat.improvement_object import Decision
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
    from rsiplat.improvement_object import DecisionOutcome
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
