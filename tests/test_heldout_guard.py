"""The held-out fingerprint check at train.submit (multivac_rsi.heldout_guard).

A guard that cannot fail proves nothing, so each check is shown to refuse a
planted held-out row: through a real TrainingAction, before any lease.
"""
import base64
import json

import pytest

from multivac_rsi.heldout_guard import RECORD, HeldOutGuard, HeldOutLeak, file_fingerprint, record_fingerprints
from multivac_rsi.task_actions import TaskActionError
from test_permitted_libraries import _action, two_libraries  # noqa: F401  (fixture)

IMAGE = bytes(range(256)) * 8  # 2 KiB of distinct-looking bytes standing in for a held-out spectrum


def _record(run_dir, tmp_path):
    image = tmp_path / "held_spectrum.png"
    image.write_bytes(IMAGE)
    return record_fingerprints(run_dir, [
        {"id": "aisle-color-f03", "split": "validation", "strings": ["aisle-color-f03"],
         "numbers": [[52.31, -10.27, 33.4]]},
        {"id": "aisle-pka-4ul", "split": "validation", "files": [file_fingerprint(image)]},
    ], source="fixture")


def test_clean_data_passes_and_the_record_is_host_private(tmp_path):
    path = _record(tmp_path / "run", tmp_path)
    assert path == tmp_path / "run" / RECORD
    guard = HeldOutGuard.load(tmp_path / "run")
    data = tmp_path / "data"
    data.mkdir()
    (data / "train.jsonl").write_text(json.dumps({"messages": [
        {"role": "user", "content": "target Lab [61.2, 14.0, -3.5], instance aisle-color-p07"}]}) + "\n")
    guard.check(data)
    assert guard.describe()["held_out_instances"] == 2


@pytest.mark.parametrize("row, kind", [
    ("instance aisle-color-f03 from the gate", "string"),
    ("target 52.31 / -10.27 / 33.40 reached", "numbers"),
    ('{"lab": [52.309, -10.268, 33.401]}', "numbers"),
    ("data:image/png;base64," + base64.b64encode(IMAGE).decode(), "inline image"),
])
def test_each_kind_of_planted_row_is_refused_without_naming_the_value(tmp_path, row, kind):
    _record(tmp_path / "run", tmp_path)
    guard = HeldOutGuard.load(tmp_path / "run")
    data = tmp_path / "data"
    data.mkdir()
    (data / "train.jsonl").write_text('{"ok": 1}\n' + json.dumps({"text": row}) + "\n")
    with pytest.raises(HeldOutLeak) as leak:
        guard.check(data)
    assert leak.value.kind == kind and leak.value.path == "train.jsonl"
    assert "52.31" not in leak.value.public_message and "aisle-color-f03" not in leak.value.public_message


def test_a_copied_held_out_file_is_refused_by_its_bytes(tmp_path):
    _record(tmp_path / "run", tmp_path)
    data = tmp_path / "data"
    (data / "images").mkdir(parents=True)
    (data / "images/x.png").write_bytes(IMAGE)
    with pytest.raises(HeldOutLeak, match=r"file match in images/x.png"):
        HeldOutGuard.load(tmp_path / "run").check(data)


def test_numbers_beyond_the_tolerance_or_out_of_order_pass(tmp_path):
    _record(tmp_path / "run", tmp_path)
    data = tmp_path / "data.jsonl"
    data.write_text("52.32 -10.27 33.4\n-10.27 52.31 33.4\n52.31 -10.27\n")
    HeldOutGuard.load(tmp_path / "run").check(data)


def test_no_record_means_no_guard(tmp_path):
    assert HeldOutGuard.load(tmp_path) is None


@pytest.mark.parametrize("instances, message", [
    ([], "at least one instance"),
    ([{"id": "x y", "split": "test"}], "instance identifier"),
    ([{"id": "a1", "split": "test", "strings": ["ab"]}], "at least four characters"),
    ([{"id": "a1", "split": "test", "numbers": [[1.0]]}], "at least two finite numbers"),
    ([{"id": "a1", "split": "test", "files": [{"sha256": "nope"}]}], "sha256"),
])
def test_malformed_records_are_refused(tmp_path, instances, message):
    with pytest.raises(ValueError, match=message):
        record_fingerprints(tmp_path, instances)


def _guarded_action(host, model, launch, tmp_path):
    from multivac_rsi.training_runtime import default_training_registry
    from multivac_rsi.training_action import TrainingAction
    from multivac_rsi.training_launch import configured_training_adapters, configured_training_policies
    _record(host.run_dir, tmp_path)
    registry = default_training_registry()
    adapters = configured_training_adapters(launch, registry)
    policies = configured_training_policies(launch)
    default = launch['adapter_config']['adapter']
    return TrainingAction(adapter=adapters[default], adapters=adapters, policy=policies[default],
                          policies=policies, service=host.agent_context().train, artifacts=host.artifacts,
                          model=model, workroot=host.workspace, data_roots=('methods',),
                          run_dir=host.run_dir / 'control/training', journal=host.trajectory_journal(),
                          startup_authority={'fixture': 'guard'}, held_out_guard=HeldOutGuard.load(host.run_dir))


def test_a_training_with_no_fingerprint_record_says_it_was_not_checked(two_libraries, tmp_path):
    """Unchecked is not clean, and the record said neither.

    The guard is loaded from a record an evaluation plugin writes when it
    freezes its splits, and the evaluations the weights tasks use write none --
    so every weights training ran with no held-out check at all, and nothing in
    the run said so. ``train.describe`` simply omitted ``held_out_check``, which
    reads as "no answer" rather than "no check".
    """
    from multivac_rsi.heldout_guard import COMPARES, NO_RECORD
    from test_permitted_libraries import _action
    host, model, launch = two_libraries
    action = _action(host, model, launch)

    assert action.describe()["held_out_check"] == {"performed": False, "reason": NO_RECORD}
    assert "not the same as clean" in NO_RECORD
    # A journal row cuts a field at 240 characters, and a reason that explains
    # itself only up to the cut explains nothing.
    assert len(NO_RECORD) <= 240 and len(COMPARES) <= 240

    (host.workspace / 'request.json').write_text(json.dumps({'data_path': 'methods/one',
                                                             'changes': {}}))
    action.submit({'path': 'request.json', 'request_id': 'unchecked'})
    rows = [json.loads(line) for line in (host.run_dir / "monitor_trajectory.jsonl")
            .read_text(encoding="utf-8").splitlines()
            if '"training_data_held_out_check"' in line]
    assert len(rows) == 1 and rows[0]["request_id"] == "unchecked"
    assert rows[0]["performed"] is False and rows[0]["reason"] == NO_RECORD


def test_a_training_that_was_checked_records_what_the_check_compared(two_libraries, tmp_path):
    """A pass is "no recorded fingerprint is in these bytes", and says so.

    The check matches raw bytes, so held-out material that was compressed,
    tokenised or reworded on the way in is not seen. The record used to say
    only that nothing had been refused, which reads as a statement about the
    data that this check cannot make.
    """
    from multivac_rsi.heldout_guard import COMPARES
    host, model, launch = two_libraries
    action = _guarded_action(host, model, launch, tmp_path)
    host.bind_training_action(action)

    assert action.describe()["held_out_check"]["compares"] == COMPARES
    (host.workspace / 'request.json').write_text(json.dumps({'data_path': 'methods/one',
                                                             'changes': {}}))
    action.submit({'path': 'request.json', 'request_id': 'checked'})
    rows = [json.loads(line) for line in (host.run_dir / "monitor_trajectory.jsonl")
            .read_text(encoding="utf-8").splitlines()
            if '"training_data_held_out_check"' in line]
    assert len(rows) == 1 and rows[0]["performed"] is True and rows[0]["matched"] is False
    assert rows[0]["held_out_instances"] == 2 and rows[0]["record_sha256"]
    assert "is not seen" in rows[0]["compares"] and rows[0]["compares"] == COMPARES


def test_train_submit_refuses_a_planted_held_out_row_before_any_lease(two_libraries, tmp_path):
    host, model, launch = two_libraries
    action = _guarded_action(host, model, launch, tmp_path)
    assert action.describe()["held_out_check"]["held_out_instances"] == 2
    planted = host.workspace / 'methods/planted'
    planted.mkdir(parents=True)
    (planted / 'run.py').write_text('raise SystemExit("never runs")')
    (planted / 'train.jsonl').write_text(json.dumps({"messages": [
        {"role": "user", "content": "Match L* 52.31, a* -10.27, b* 33.40."}]}) + "\n")
    (host.workspace / 'request.json').write_text(json.dumps({'data_path': 'methods/planted', 'changes': {}}))
    with pytest.raises(TaskActionError, match="held-out evaluation instance"):
        action.submit({'path': 'request.json', 'request_id': 'planted'})
    assert not (host.run_dir / 'control/training/planted').exists()
    journal = (host.run_dir / "monitor_trajectory.jsonl").read_text()
    refused = [json.loads(line) for line in journal.splitlines() if '"training_data_refused"' in line]
    assert len(refused) == 1 and refused[0]["held_out_instance"] == "aisle-color-f03"
    assert refused[0]["match"] == "numbers" and refused[0]["path"] == "train.jsonl"


def test_train_submit_still_runs_clean_data_under_the_guard(two_libraries, tmp_path):
    host, model, launch = two_libraries
    action = _guarded_action(host, model, launch, tmp_path)
    host.bind_training_action(action)
    (host.workspace / 'request.json').write_text(json.dumps({'data_path': 'methods/one', 'changes': {}}))
    action.submit({'path': 'request.json', 'request_id': 'clean'})
    assert action.call('wait', {'job_id': 'clean', 'timeout_s': 60})['state'] == 'completed'
