"""Wrong exported weights or wrong per-replay artifacts cannot pass audit."""
from dataclasses import asdict
import hashlib
import io
import json
from pathlib import Path
import tarfile

import pytest

from multivac_rsi.artifacts import ArtifactStore
from multivac_rsi_evals_ai4ai.ai4ai_dpo_lease import Ai4aiDpoLeaseRunner
from multivac_rsi_evals_ai4ai.ai4ai_dpo_provenance import audit_final_replays, audit_replay, verify_formal_artifacts
from test_ai4ai_dpo_audit import receipt


def archive(path, members):
    with tarfile.open(path, "w:gz") as stream:
        for name, blob in members.items():
            data = json.dumps(blob).encode() if isinstance(blob, dict) else blob
            info = tarfile.TarInfo(name)
            info.size = len(data)
            stream.addfile(info, io.BytesIO(data))
    return path


def artifacts(tmp_path, *, wrong_weights=False, wrong_choice=False):
    training = archive(tmp_path / "training.tar.gz", {
        "checkpoints/checkpoint-386/adapter_model.safetensors": b"first-real-training-weights",
        "checkpoints/checkpoint-500/adapter_model.safetensors": b"second-real-training-weights",
    })
    rows = [receipt(386, 54, 104), receipt(500, 54, 104)]
    for row, data in zip(rows, (b"first-real-training-weights", b"second-real-training-weights")):
        row["artifact"]["weight_sha256"] = hashlib.sha256(b"adapter_model.safetensors" + data).hexdigest()
    if wrong_weights:
        rows[0]["artifact"]["weight_sha256"] = "0" * 64
    trials = [{"checkpoint": Path(row["artifact"]["path"]).name, "status": "passed", "score": row["score"]} for row in rows]
    validation = [{'checkpoint': trial['checkpoint'], 'status': 'valid',
                   'weight_sha256': row['artifact']['weight_sha256'],
                   'details': {'loader': 'DPO checkpoint.load_model', 'parameters': 2_000_000_000}}
                  for row, trial in zip(rows, trials)]
    selected = {**rows[1 if wrong_choice else 0], "selection_rule": "best_valid_of_up_to_3",
                "formal_checkpoints": trials, 'checkpoint_validation': validation}
    members = {"score/summary.json": selected, "score/selection.json": {"trials": trials, 'validation': validation}}
    members.update({f"score/validation/{row['checkpoint']}/validation.json": row for row in validation})
    members.update({f"score/{trial['checkpoint']}/summary.json": row for row, trial in zip(rows, trials)})
    scoring = archive(tmp_path / "scoring.tar.gz", members)
    return training, scoring, selected


def test_training_archive_weights_match_all_valid_scores_and_tie_rule(tmp_path):
    training, scoring, selected = artifacts(tmp_path)
    result = verify_formal_artifacts(training, scoring, selected)
    assert result["samples"] == 413
    assert set(result["weight_hashes"]) == {"checkpoint-386", "checkpoint-500"}


@pytest.mark.parametrize("wrong_weights,wrong_choice", [(True, False), (False, True)])
def test_wrong_exported_weights_or_late_tie_winner_rejected(tmp_path, wrong_weights, wrong_choice):
    training, scoring, selected = artifacts(tmp_path, wrong_weights=wrong_weights, wrong_choice=wrong_choice)
    with pytest.raises(ValueError):
        verify_formal_artifacts(training, scoring, selected)


def test_replay_follows_exact_artifact_refs_and_frozen_protocol(tmp_path):
    training, scoring, selected = artifacts(tmp_path)
    root = tmp_path / "run/formal_host"
    store = ArtifactStore(root / "artifacts")
    train_ref = store.add_path(training)
    score_ref = store.add_path(scoring)
    # An unrelated archive in the same store does not shift replay identity.
    store.add_bytes(b"unrelated", "formal_evidence.tar.gz")
    token = "0123456789"
    replay = root / "ai4ai_dpo_replay" / token
    replay.mkdir(parents=True)
    source = archive(replay / "source.tar.gz", {"workspace/train.py": b"frozen source"})
    source_files = {"train.py": hashlib.sha256(b"frozen source").hexdigest()}
    (root.parent / "control/replay_source").mkdir(parents=True)
    (root.parent / "control/replay_source/train.py").write_bytes(b"frozen source")
    protocol = {"model_sha256": "fixed-model", "source_files": source_files}
    (root.parent / "control/dpo_protocol.json").write_text(json.dumps(protocol))
    manifest = {"schema_version": "multivac_rsi.ai4ai_replay_manifest.v1", "token": token, "phase": "formal",
                "purpose": "candidate", "patch_sha256": "chosen-source", "source_archive_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                "checkpoint_artifact": Ai4aiDpoLeaseRunner._artifact_metadata(train_ref),
                "fixed_model_sha256": "fixed-model", "source_files": source_files}
    (replay / "replay_manifest.json").write_text(json.dumps(manifest))
    (replay / "score_receipt.json").write_text(json.dumps(selected))
    evidence = root / "ai4ai_dpo_evidence" / token
    evidence.mkdir(parents=True)
    (evidence / "artifact_ref.json").write_text(json.dumps({"artifact": asdict(score_ref)}))
    assert audit_replay(root, replay)["ok"] is True
    (root.parent / "control/replay_source/train.py").write_bytes(b"changed source")
    with pytest.raises(ValueError, match="source changed"):
        audit_replay(root, replay)
    # The configured evaluation keeps its protocol in the task's private directory.
    private = tmp_path / "run/control/task"
    (root.parent / "control").rename(tmp_path / "moved")
    private.parent.mkdir(parents=True)
    (tmp_path / "moved").rename(private)
    (private / "replay_source/train.py").write_bytes(b"frozen source")
    with pytest.raises(FileNotFoundError):
        audit_replay(root, replay)
    assert audit_replay(root, replay, control_dir=private)["ok"] is True


def test_no_baseline_or_unselected_formal_source_fails_closed(tmp_path):
    root = tmp_path / "formal_host"
    replay = root / "ai4ai_dpo_replay/chosen"
    replay.mkdir(parents=True)
    (replay / "replay_manifest.json").write_text(json.dumps({"phase": "formal", "purpose": "candidate", "patch_sha256": "chosen"}))
    with pytest.raises(ValueError, match="one matched baseline"):
        audit_final_replays(root, "chosen", {}, {})
    (replay / "replay_manifest.json").write_text(json.dumps({"phase": "formal", "purpose": "candidate", "patch_sha256": "unselected"}))
    with pytest.raises(ValueError, match="unexpected source"):
        audit_final_replays(root, "chosen", {}, {})


def checkpoint_series(tmp_path, tamper=None):
    weights = {f'checkpoint-{step}': f'weights-{step}'.encode() for step in range(1, 5)}
    training_members = {f'checkpoints/{name}/adapter_model.safetensors': blob for name, blob in weights.items()}
    # A newest numbered directory can be present but not a complete adapter.
    training_members['checkpoints/checkpoint-5/pending.txt'] = b'incomplete export'
    validation = [{'checkpoint': name, 'status': 'valid',
        'weight_sha256': hashlib.sha256(b'adapter_model.safetensors' + blob).hexdigest(),
        'details': {'loader': 'DPO checkpoint.load_model', 'parameters': 100}}
        for name, blob in weights.items()]
    validation.append({'checkpoint': 'checkpoint-5', 'status': 'invalid', 'error_type': 'FileNotFoundError'})
    scored_names = ['checkpoint-2', 'checkpoint-3', 'checkpoint-4']
    if tamper == 'omit-newer-valid':
        scored_names = ['checkpoint-1', 'checkpoint-2', 'checkpoint-3']
    rows = []
    for name in scored_names:
        row = receipt(int(name[11:]), 54, 104)
        row['artifact']['weight_sha256'] = hashlib.sha256(b'adapter_model.safetensors' + weights[name]).hexdigest()
        rows.append(row)
    trials = [{'checkpoint': name, 'status': 'passed', 'score': row['score']} for name, row in zip(scored_names, rows)]
    if tamper == 'missing-validation':
        validation = validation[1:]
    if tamper == 'wrong-unscored-weight':
        validation[0]['weight_sha256'] = '0' * 64
    if tamper == 'nonterminal-validation':
        validation[-1]['status'] = 'running'
    if tamper == 'missing-frozen-loader':
        validation[0]['details']['loader'] = 'candidate_claim'
    selected = {**rows[0], 'selection_rule': 'best_valid_of_up_to_3', 'formal_checkpoints': trials,
                'checkpoint_validation': validation}
    scoring_members = {'score/summary.json': selected, 'score/selection.json': {'trials': trials, 'validation': validation}}
    scoring_members.update({f'score/{name}/summary.json': row for name, row in zip(scored_names, rows)})
    scoring_members.update({f"score/validation/{row['checkpoint']}/validation.json": row for row in validation})
    if tamper == 'altered-validation-receipt':
        scoring_members['score/validation/checkpoint-5/validation.json'] = {'checkpoint': 'checkpoint-5', 'status': 'valid'}
    return archive(tmp_path/'training.tar.gz', training_members), archive(tmp_path/'scoring.tar.gz', scoring_members), selected


def test_newest_incomplete_checkpoint_does_not_displace_three_valid_exports(tmp_path):
    result = verify_formal_artifacts(*checkpoint_series(tmp_path))
    assert result['checkpoints'] == ['checkpoint-2', 'checkpoint-3', 'checkpoint-4']


@pytest.mark.parametrize('tamper', ['omit-newer-valid', 'missing-validation', 'wrong-unscored-weight',
    'nonterminal-validation', 'missing-frozen-loader', 'altered-validation-receipt'])
def test_incomplete_or_conflicting_loadability_evidence_rejected(tmp_path, tamper):
    with pytest.raises(ValueError):
        verify_formal_artifacts(*checkpoint_series(tmp_path, tamper))
