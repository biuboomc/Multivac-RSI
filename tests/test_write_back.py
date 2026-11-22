"""The product of the loop reaches the real thing, or says it cannot be confirmed."""
from __future__ import annotations

import json

import pytest

from multivac_rsi.improvement_object import (
    DigestMode,
    ObjectDeclaration,
    ObjectKind,
    ObjectPart,
    PartRole,
    VersionLedger,
)
from multivac_rsi.write_back import (
    MAX_COPY_BYTES,
    POINTER_FILE,
    REFERENCE_UNVERIFIED,
    STAGING_SUFFIX,
    WriteBackError,
    WriteBackLog,
    WriteBackMode,
    WriteBackRecord,
    WriteBackTarget,
    load_targets,
    write_back,
)


def harness_version(root, *, text="read the AIG, map to LUT-6\n"):
    """A harness object with a skill part and a config part nobody touches."""
    (root / "skills").mkdir(parents=True, exist_ok=True)
    (root / "skills" / "lut6.md").write_text(text, encoding="utf-8")
    (root / "runtime.json").write_text('{"engine": "dsh"}', encoding="utf-8")
    declaration = ObjectDeclaration(
        object_id="epfl6-solver-harness", kind=ObjectKind.HARNESS,
        parts=(ObjectPart(name="skills", role=PartRole.SKILL, location="skills",
                          mutable=True),
               ObjectPart(name="runtime", role=PartRole.CONFIG, location="runtime.json")))
    ledger = VersionLedger(root / "objects")
    return ledger, ledger.commit_boundary(declaration, root,
                                          produced_by="round/1/experiment->observe/0")


# ----------------------------------------------------- the verifiable half
def test_a_skill_is_copied_to_the_real_harness_and_the_bytes_are_confirmed(tmp_path):
    """The narrow path: one object kind, written back and verified."""
    _, version = harness_version(tmp_path / "run")
    real = tmp_path / "real-harness"
    record = write_back(version, WriteBackTarget(
        object_id="epfl6-solver-harness", destination=str(real), parts=("skills",)),
        now=lambda: 1700.0)

    assert (real / "skills" / "lut6.md").read_text(encoding="utf-8").startswith("read the AIG")
    assert record.mode is WriteBackMode.COPY
    assert record.parts == ("skills",)
    assert record.confirmed is True
    assert "re-digested at the destination" in record.verification
    assert record.bytes_written > 0 and record.at == 1700.0
    assert not (real / "runtime.json").exists(), "an unselected part is not touched"


def test_the_whole_declaration_is_written_back_when_no_part_is_named(tmp_path):
    _, version = harness_version(tmp_path / "run")
    real = tmp_path / "real"
    record = write_back(version, WriteBackTarget(object_id="epfl6-solver-harness",
                                                 destination=str(real)))
    assert record.parts == ("skills", "runtime")
    assert (real / "runtime.json").is_file()
    assert record.confirmed


def test_a_destination_that_already_holds_a_different_version_is_overwritten(tmp_path):
    _, old = harness_version(tmp_path / "run-a", text="first\n")
    real = tmp_path / "real"
    write_back(old, WriteBackTarget(object_id="epfl6-solver-harness", destination=str(real)))
    _, new = harness_version(tmp_path / "run-b", text="second\n")
    record = write_back(new, WriteBackTarget(object_id="epfl6-solver-harness",
                                             destination=str(real)))
    assert (real / "skills" / "lut6.md").read_text(encoding="utf-8") == "second\n"
    assert record.confirmed


def test_a_part_is_replaced_whole_so_an_older_write_backs_file_does_not_survive(tmp_path):
    """A stale skill left beside a new one is a harness nobody declared."""
    _, version = harness_version(tmp_path / "run")
    real = tmp_path / "real"
    (real / "skills").mkdir(parents=True)
    (real / "skills" / "left-over.md").write_text("from an older write-back\n",
                                                  encoding="utf-8")
    record = write_back(version, WriteBackTarget(
        object_id="epfl6-solver-harness", destination=str(real), parts=("skills",)))
    assert record.confirmed
    assert not (real / "skills" / "left-over.md").exists()
    assert (real / "skills" / "lut6.md").is_file()


def test_a_version_whose_location_was_overwritten_cannot_be_written_back(tmp_path):
    """A version is a reference plus a digest, so overwriting it destroys it."""
    run = tmp_path / "run"
    _, version = harness_version(run, text="the bytes this version records\n")
    (run / "skills" / "lut6.md").write_text("something else entirely\n", encoding="utf-8")
    real = tmp_path / "real"
    with pytest.raises(WriteBackError) as error:
        write_back(version, WriteBackTarget(object_id="epfl6-solver-harness",
                                            destination=str(real), parts=("skills",)))
    assert "no longer the bytes it records" in str(error.value)
    assert "destination was not touched" in str(error.value)


def test_a_refused_write_back_leaves_the_destination_exactly_as_it_was(tmp_path):
    run = tmp_path / "run"
    _, version = harness_version(run, text="first\n")
    real = tmp_path / "real"
    (real / "skills").mkdir(parents=True)
    (real / "skills" / "shipping.md").write_text("what the harness ships today\n",
                                                 encoding="utf-8")
    (run / "skills" / "lut6.md").write_text("changed after the version\n",
                                            encoding="utf-8")
    with pytest.raises(WriteBackError):
        write_back(version, WriteBackTarget(object_id="epfl6-solver-harness",
                                            destination=str(real), parts=("skills",)))
    assert (real / "skills" / "shipping.md").read_text(encoding="utf-8") == \
        "what the harness ships today\n"
    assert sorted(p.name for p in (real / "skills").iterdir()) == ["shipping.md"]


def test_no_staging_directory_survives_a_write_back_or_a_refusal(tmp_path):
    run = tmp_path / "run"
    _, version = harness_version(run)
    real = tmp_path / "real"
    write_back(version, WriteBackTarget(object_id="epfl6-solver-harness",
                                        destination=str(real), parts=("skills",)))
    (run / "skills" / "lut6.md").write_text("changed\n", encoding="utf-8")
    with pytest.raises(WriteBackError):
        write_back(version, WriteBackTarget(object_id="epfl6-solver-harness",
                                            destination=str(real), parts=("skills",)))
    leftovers = [p.name for p in tmp_path.iterdir() if STAGING_SUFFIX in p.name]
    assert leftovers == []


# ------------------------------------------------- the half that cannot be
def test_weights_default_to_a_pointer_and_the_record_is_not_confirmed(tmp_path):
    run = tmp_path / "run"
    (run / "shards").mkdir(parents=True)
    (run / "shards" / "model.safetensors").write_text("x" * 64, encoding="utf-8")
    declaration = ObjectDeclaration(
        object_id="minicpm-gen1", kind=ObjectKind.WEIGHTS,
        parts=(ObjectPart(name="shards", role=PartRole.WEIGHTS, location="shards",
                          mutable=True),))
    ledger = VersionLedger(run / "objects")
    version = ledger.commit_boundary(declaration, run, produced_by="round/3/change/0")

    served = tmp_path / "served-by-vllm"
    record = write_back(version, WriteBackTarget(object_id="minicpm-gen1",
                                                 destination=str(served)))
    assert record.mode is WriteBackMode.REFERENCE
    assert record.confirmed is False
    assert record.verification == REFERENCE_UNVERIFIED
    assert record.bytes_written == 0
    assert not (served / "shards").exists(), "tens of GB are not copied to prove a point"

    pointer = json.loads((served / POINTER_FILE).read_text(encoding="utf-8"))
    assert pointer["version_id"] == version.version_id
    assert pointer["manifest_digest"] == version.manifest_digest
    assert pointer["parts"]["shards"]["location"].endswith("shards")
    assert pointer["parts"]["shards"]["digest"]
    assert pointer["produced_by"] == "round/3/change/0"


def test_a_reference_write_back_cannot_be_recorded_as_verified():
    with pytest.raises(WriteBackError, match="cannot be verified"):
        WriteBackRecord(object_id="o", version_id="o@v0000", kind=ObjectKind.WEIGHTS,
                        mode=WriteBackMode.REFERENCE, destination="/srv", parts=("w",),
                        verified=True, verification="trust me")


def test_a_record_with_no_statement_of_what_was_compared_is_refused():
    with pytest.raises(WriteBackError, match="says what was compared"):
        WriteBackRecord(object_id="o", version_id="o@v0000", kind=ObjectKind.HARNESS,
                        mode=WriteBackMode.COPY, destination="/srv", parts=("s",),
                        verified=True, verification="")


def test_only_a_copy_can_be_verified_at_all():
    assert WriteBackMode.COPY.can_be_verified
    assert not WriteBackMode.REFERENCE.can_be_verified


def test_a_part_too_large_to_copy_is_refused_and_pointed_at_reference_mode(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    with (run / "shard.safetensors").open("wb") as stream:
        stream.truncate(MAX_COPY_BYTES)
    declaration = ObjectDeclaration(
        object_id="big-weights", kind=ObjectKind.WEIGHTS,
        parts=(ObjectPart(name="shard", role=PartRole.WEIGHTS,
                          location="shard.safetensors", digest_mode=DigestMode.STAT),))
    ledger = VersionLedger(run / "objects")
    version = ledger.commit_boundary(declaration, run, produced_by="round/1/change/0")
    with pytest.raises(WriteBackError) as error:
        write_back(version, WriteBackTarget(object_id="big-weights",
                                            destination=str(tmp_path / "served"),
                                            mode=WriteBackMode.COPY))
    assert "reference" in str(error.value) and "shard" in str(error.value)


# --------------------------------------------------------------- refusals
def test_writing_a_version_back_onto_its_own_root_is_refused(tmp_path):
    run = tmp_path / "run"
    _, version = harness_version(run)
    with pytest.raises(WriteBackError, match="own root"):
        write_back(version, WriteBackTarget(object_id="epfl6-solver-harness",
                                            destination=str(run)))


def test_a_target_naming_another_object_is_refused(tmp_path):
    _, version = harness_version(tmp_path / "run")
    with pytest.raises(WriteBackError, match="and the version is of"):
        write_back(version, WriteBackTarget(object_id="something-else",
                                            destination=str(tmp_path / "real")))


def test_an_undeclared_part_name_is_refused(tmp_path):
    _, version = harness_version(tmp_path / "run")
    with pytest.raises(WriteBackError, match="declares no part prompt"):
        write_back(version, WriteBackTarget(object_id="epfl6-solver-harness",
                                            destination=str(tmp_path / "real"),
                                            parts=("prompt",)))


def test_a_part_that_is_not_present_in_the_version_is_refused(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    (run / "skills").mkdir()
    (run / "skills" / "a.md").write_text("a\n", encoding="utf-8")
    declaration = ObjectDeclaration(
        object_id="h", kind=ObjectKind.HARNESS,
        parts=(ObjectPart(name="skills", role=PartRole.SKILL, location="skills"),
               ObjectPart(name="prompt", role=PartRole.PROMPT, location="AGENTS.md")))
    ledger = VersionLedger(run / "objects")
    version = ledger.add(declaration, declaration.scan(run, missing_ok=True),
                         produced_by="round/1/change/0")
    with pytest.raises(WriteBackError, match="not present in the version"):
        write_back(version, WriteBackTarget(object_id="h", destination=str(tmp_path / "x"),
                                            parts=("prompt",)))


def test_a_target_with_nowhere_to_go_is_refused():
    with pytest.raises(WriteBackError, match="no destination"):
        WriteBackTarget(object_id="h", destination="")


# --------------------------------------------------------------- the log
def test_the_log_is_append_only_and_names_what_nobody_can_confirm(tmp_path):
    _, harness = harness_version(tmp_path / "run")
    log = WriteBackLog(tmp_path / "run" / "write_back.jsonl")
    log.append(write_back(harness, WriteBackTarget(
        object_id="epfl6-solver-harness", destination=str(tmp_path / "real"),
        parts=("skills",))))

    weights_run = tmp_path / "wrun"
    (weights_run / "shards").mkdir(parents=True)
    (weights_run / "shards" / "m.safetensors").write_text("x", encoding="utf-8")
    declaration = ObjectDeclaration(
        object_id="minicpm-gen1", kind=ObjectKind.WEIGHTS,
        parts=(ObjectPart(name="shards", role=PartRole.WEIGHTS, location="shards"),))
    weights = VersionLedger(weights_run / "objects").commit_boundary(
        declaration, weights_run, produced_by="round/1/change/0")
    log.append(write_back(weights, WriteBackTarget(object_id="minicpm-gen1",
                                                   destination=str(tmp_path / "served"))))

    assert [r.object_id for r in log.records()] == ["epfl6-solver-harness", "minicpm-gen1"]
    assert [r.object_id for r in log.unconfirmed()] == ["minicpm-gen1"]
    assert log.records()[0].to_dict()["verified"] is True


def test_an_empty_log_reads_as_nothing_written_back_rather_than_failing(tmp_path):
    log = WriteBackLog(tmp_path / "none.jsonl")
    assert log.records() == () and log.unconfirmed() == ()


# ----------------------------------------------------------- configuration
def test_targets_are_configuration_and_the_declarer_comes_from_the_caller():
    targets = load_targets({"epfl6-solver-harness": {
        "destination": "/opt/harness/skills", "parts": ["skills"],
        "declared_by": "the agent, allegedly"}}, declared_by="platform")
    assert len(targets) == 1
    assert targets[0].declared_by == "platform", (
        "a document that names its own author can claim to be the platform")
    assert targets[0].parts == ("skills",)


def test_a_bare_destination_string_is_enough_to_configure_a_target():
    targets = load_targets({"minicpm-gen1": "/srv/models/minicpm"}, declared_by="host")
    assert targets[0].destination == "/srv/models/minicpm"
    assert targets[0].mode is None
    assert targets[0].mode_for(ObjectKind.WEIGHTS) is WriteBackMode.REFERENCE
    assert targets[0].mode_for(ObjectKind.HARNESS) is WriteBackMode.COPY


def test_two_targets_for_one_object_are_refused():
    with pytest.raises(WriteBackError, match="same object"):
        load_targets([{"object_id": "h", "destination": "/a"},
                      {"object_id": "h", "destination": "/b"}], declared_by="platform")


def test_a_target_option_nothing_reads_is_refused():
    with pytest.raises(WriteBackError, match="nothing reads: verify"):
        load_targets([{"object_id": "h", "destination": "/a", "verify": True}],
                     declared_by="platform")


def test_no_targets_configured_is_not_an_error():
    assert load_targets(None, declared_by="platform") == ()
    assert load_targets([], declared_by="platform") == ()
