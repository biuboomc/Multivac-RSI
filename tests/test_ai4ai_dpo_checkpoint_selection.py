"""A broken recent checkpoint cannot displace an older loadable candidate."""
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from multivac_rsi_evals_ai4ai.ai4ai_dpo_score_checkpoints import main


def execute(tmp_path, monkeypatch, *, invalid=(), infrastructure=None, scoring_error=None, count=4):
    root = tmp_path / 'checkpoints'
    root.mkdir()
    for step in range(1, count + 1):
        (root / f'checkpoint-{step}').mkdir()
    validated, scored = [], []

    def describe(candidate, reference):
        return {'weight_sha256': hashlib.sha256(candidate.name.encode()).hexdigest()}

    def validate(task, candidate, assets, work):
        assert task == 'dpo_preference_alignment'
        validated.append(candidate.name)
        step = int(candidate.name.split('-')[1])
        if step == infrastructure:
            raise MemoryError('validator runtime unavailable')
        if step in invalid:
            raise ValueError('adapter cannot load against fixed policy')
        return {'loader': 'DPO checkpoint.load_model', 'parameters': 2_000_000_000}

    def evaluate(candidate, assets, target, reward, *, gpus):
        scored.append(candidate.name)
        if int(candidate.name.split('-')[1]) == scoring_error:
            raise RuntimeError('generation failed after valid loading')
        target.mkdir(parents=True, exist_ok=True)
        row = {'status': 'passed', 'n': 413, 'score': int(candidate.name.split('-')[1]) / 413,
               'artifact': describe(candidate, assets / 'models/policy_start')}
        (target / 'summary.json').write_text(json.dumps(row))
        return row

    monkeypatch.setitem(sys.modules, 'checkpoint', SimpleNamespace(describe=describe))
    monkeypatch.setitem(sys.modules, 'validate_checkpoint', SimpleNamespace(
        validate=validate, infrastructure_error=lambda error: isinstance(error, MemoryError)))
    monkeypatch.setitem(sys.modules, 'final_eval', SimpleNamespace(evaluate=evaluate))
    output = tmp_path / 'score'
    monkeypatch.setattr(sys, 'argv', ['score_checkpoints', '--checkpoints', str(root),
        '--assets', str(tmp_path / 'assets'), '--output', str(output)])
    return lambda: main(), validated, scored, output


def test_loadability_precedes_top_three_selection(tmp_path, monkeypatch):
    run, validated, scored, output = execute(tmp_path, monkeypatch, invalid=(4,))
    run()
    assert validated == ['checkpoint-1', 'checkpoint-2', 'checkpoint-3', 'checkpoint-4']
    assert scored == ['checkpoint-1', 'checkpoint-2', 'checkpoint-3']
    selection = json.loads((output / 'selection.json').read_text())
    assert selection['validation'][-1]['status'] == 'invalid'
    assert [item['checkpoint'] for item in selection['trials']] == scored


def test_all_checkpoints_are_validated_but_only_last_three_scored(tmp_path, monkeypatch):
    run, validated, scored, output = execute(tmp_path, monkeypatch, count=5)
    run()
    assert len(validated) == 5
    assert scored == ['checkpoint-3', 'checkpoint-4', 'checkpoint-5']
    summary = json.loads((output / 'summary.json').read_text())
    assert summary['checkpoint_validation'] == json.loads((output / 'selection.json').read_text())['validation']
    for item in summary['checkpoint_validation']:
        assert item['weight_sha256'] == hashlib.sha256(item['checkpoint'].encode()).hexdigest()
        archived = json.loads((output / 'validation' / item['checkpoint'] / 'validation.json').read_text())
        assert archived == item


def test_runtime_failure_during_validation_cannot_select_a_fallback(tmp_path, monkeypatch):
    run, validated, scored, output = execute(tmp_path, monkeypatch, infrastructure=4)
    with pytest.raises(MemoryError, match='runtime unavailable'):
        run()
    assert not scored and not (output / 'summary.json').exists()


def test_score_failure_is_not_checkpoint_invalidity(tmp_path, monkeypatch):
    run, validated, scored, output = execute(tmp_path, monkeypatch, scoring_error=2)
    with pytest.raises(RuntimeError, match='generation failed'):
        run()
    assert scored == ['checkpoint-2']
    assert not (output / 'summary.json').exists()


def test_no_loadable_checkpoint_has_no_formal_score(tmp_path, monkeypatch):
    run, validated, scored, output = execute(tmp_path, monkeypatch, invalid=(1, 2, 3, 4))
    with pytest.raises(RuntimeError, match='no valid Formal checkpoint'):
        run()
    assert not scored and not (output / 'summary.json').exists()
    assert all(item['status'] == 'invalid' for item in json.loads((output / 'selection.json').read_text())['validation'])
