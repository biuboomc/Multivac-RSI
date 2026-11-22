"""Third-party entry point, native scoring, identity and capability checks."""
import hashlib
from importlib.metadata import EntryPoint
import json
from pathlib import Path

import pytest

from multivac_rsi.adapters import AdapterRegistry
from multivac_rsi.evaluation_backend import EvaluationCapabilityError
from multivac_rsi.evaluation_runtime import evaluation_backend_from_config


def test_external_evaluator_entry_point_and_bound_receipt(tmp_path, monkeypatch):
    plugin = Path(__file__).parents[1] / 'examples/plugins/json_accuracy'
    monkeypatch.syspath_prepend(str(plugin))
    key = tmp_path / 'private.json'
    key.write_text(json.dumps({'one': 'A', 'two': 'B'}))
    fingerprint = 'json-accuracy@sha256:' + hashlib.sha256(
        (plugin / 'json_accuracy.py').read_bytes() + b'\0' + key.read_bytes()).hexdigest()
    candidate = tmp_path / 'answers.json'
    candidate.write_text(json.dumps({'one': 'A'}))
    digest = hashlib.sha256(candidate.read_bytes()).hexdigest()
    target = {'adapter': 'json_accuracy', 'modality': 'llm', 'candidate_kind': 'answers',
        'feedback': 'aggregate', 'metrics': [{'id': 'accuracy', 'direction': 'maximize'}],
        'evaluator_runtime': {'answer_key': str(key), 'fingerprint': fingerprint},
        'execution_context': {'candidate_sha256': digest}}
    registry = AdapterRegistry()
    entry = EntryPoint(name='evaluation_backend.json_accuracy',
        value='json_accuracy:backend_factory', group='multivac_rsi.adapters')
    registry.load_entry_points(entries=[entry])
    from json_accuracy import JsonAccuracyEvaluator
    backend = evaluation_backend_from_config(target, registry=registry)
    try:
        handle = backend.evaluate(candidate, target, run_dir=tmp_path / 'evaluation')
        assert backend.wait(handle, timeout_s=5).state == 'completed'
        receipt = backend.receipt(handle)
        assert receipt.model_fingerprint == digest
        assert receipt.metrics == {'accuracy': .5}
        assert str(key) not in repr(receipt)
        evaluator=JsonAccuracyEvaluator(target)
        assert evaluator.project_feedback(receipt,policy={'metrics':[]})=={'metrics':{}}
        assert evaluator.project_feedback(receipt,policy={'metrics':['accuracy']})=={'metrics':{'accuracy':.5}}
        candidate.write_text('{}')
        bad = backend.evaluate(candidate, target, run_dir=tmp_path / 'tampered')
        assert backend.wait(bad, timeout_s=5).state == 'failed'
        assert backend.receipt(bad) is None
    finally:
        backend.close()
    with pytest.raises(EvaluationCapabilityError, match='modality'):
        evaluation_backend_from_config(dict(target, modality='vlm'), registry=registry)
    changed = dict(target, evaluator_runtime=dict(target['evaluator_runtime'], fingerprint='wrong'))
    with pytest.raises(ValueError, match='fingerprint'):
        evaluation_backend_from_config(changed, registry=registry)
