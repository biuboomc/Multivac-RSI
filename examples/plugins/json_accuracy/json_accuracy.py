"""Trusted Host plugin: score JSON answers against a Host-only answer key.

This minimal example does not execute candidate code or call a model. Replace
the scoring implementation with your library; keep identity and ACL checks.
"""
import hashlib
import json
from pathlib import Path

from multivac_rsi.adapters import EvaluationReceipt
from multivac_rsi.evaluation_backend import EvaluationCapabilities, ThreadedEvaluationBackend


class JsonAccuracyEvaluator:
    def __init__(self, target):
        runtime = target['evaluator_runtime']
        self.key_path = Path(runtime['answer_key']).resolve(strict=True)
        self.key_bytes = self.key_path.read_bytes()
        self.answers = json.loads(self.key_bytes)
        if not isinstance(self.answers, dict) or not self.answers:
            raise ValueError('answer key must be a nonempty JSON object')
        implementation = Path(__file__).read_bytes()
        self.fingerprint = 'json-accuracy@sha256:' + hashlib.sha256(
            implementation + b'\0' + self.key_bytes).hexdigest()
        if runtime['fingerprint'] != self.fingerprint:
            raise ValueError('configured evaluator fingerprint differs from implementation and answer key')
        self.last = None

    def prepare(self, target, *, run_dir):
        Path(run_dir).mkdir(parents=True, exist_ok=True)
        return run_dir

    def score(self, candidate, target, *, run_dir):
        payload = Path(candidate).read_bytes()
        digest = hashlib.sha256(payload).hexdigest()
        if digest != target['execution_context']['candidate_sha256']:
            raise ValueError('candidate differs from frozen submission')
        if self.key_path.read_bytes() != self.key_bytes:
            raise ValueError('protected answer key changed during evaluation')
        predictions = json.loads(payload)
        if not isinstance(predictions, dict):
            raise ValueError('candidate must be a JSON object')
        correct = sum(item in predictions and predictions[item] == answer
                      for item, answer in self.answers.items())
        self.last = EvaluationReceipt('json_accuracy', self.fingerprint, digest,
            {'accuracy': correct / len(self.answers)})
        return self.last

    def receipt(self):
        return self.last

    def project_feedback(self, receipt, *, policy):
        allowed = policy.get('metrics')
        selected = dict(receipt.metrics)
        if isinstance(allowed, (list, tuple, set)):
            selected = {key: value for key, value in selected.items() if key in allowed}
        return {'metrics': selected}


def backend_factory(target):
    if [row['id'] for row in target['metrics']] != ['accuracy']:
        raise ValueError('json_accuracy exposes exactly the accuracy metric')
    # Validate protected assets before accepting a job, then revalidate per job.
    JsonAccuracyEvaluator(target)
    return ThreadedEvaluationBackend(JsonAccuracyEvaluator,
        EvaluationCapabilities(name='json_accuracy', modalities=frozenset({'llm'}),
            candidate_kinds=frozenset({'answers'})))
