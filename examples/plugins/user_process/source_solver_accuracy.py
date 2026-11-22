"""User evaluator: fixed inputs, frozen source, actual Compute execution/output.

This example uses dev-open CPU processes. It does not protect against malicious
candidate code that can reach the Host filesystem; strict tasks must reject it.
"""
from dataclasses import asdict
import hashlib
import json
from pathlib import Path

from multivac_rsi.adapters import EvaluationReceipt
from multivac_rsi.compute.backend import BackendError
from multivac_rsi.compute.lease import LeaseRejected
from multivac_rsi.evaluation_backend import (
    EvaluationCapabilities, EvaluationExecutionError, ThreadedEvaluationBackend,
)

NAME = 'source_solver_accuracy'
MAX_OUTPUT_BYTES = 65536


def protocol_fingerprint(inputs, answers):
    # Include the fixed execution/validation implementation and both assets.
    return 'source-solver@sha256:' + hashlib.sha256(
        Path(__file__).read_bytes() + b'\0' + inputs + b'\0' + answers).hexdigest()


class SourceSolverEvaluator:
    def __init__(self, target, context):
        runtime = target['evaluator_runtime']
        try:
            self.inputs_path = Path(runtime['public_inputs']).resolve(strict=True)
            self.key_path = Path(runtime['answer_key']).resolve(strict=True)
            self.inputs = self.inputs_path.read_bytes()
            self.key = self.key_path.read_bytes()
        except OSError:
            raise EvaluationExecutionError('fixed scoring assets unavailable', kind='evaluator') from None
        self.answers = json.loads(self.key)
        inputs = json.loads(self.inputs)
        if (not isinstance(inputs, dict) or not inputs or not isinstance(self.answers, dict)
                or set(inputs) != set(self.answers)
                or any(type(value) is not int for value in (*inputs.values(), *self.answers.values()))):
            raise ValueError('fixed inputs and answers must have matching integer-valued identifiers')
        self.fingerprint = protocol_fingerprint(self.inputs, self.key)
        if runtime['fingerprint'] != self.fingerprint:
            raise ValueError('source evaluator implementation or fixed assets differ')
        self.context = context
        self.last = None

    def prepare(self, target, *, run_dir):
        Path(run_dir).mkdir(parents=True, exist_ok=True)
        return run_dir

    def _validate_assets(self):
        try:
            matches = self.inputs_path.read_bytes() == self.inputs and self.key_path.read_bytes() == self.key
        except OSError:
            matches = False
        if not matches:
            raise EvaluationExecutionError('fixed scoring assets changed', kind='evaluator')

    @staticmethod
    def _source_digest(candidate):
        try:
            if not candidate.is_file():
                raise OSError('not a source file')
            return hashlib.sha256(candidate.read_bytes()).hexdigest()
        except OSError:
            raise EvaluationExecutionError('source file unavailable', kind='candidate') from None

    def score(self, candidate, target, *, run_dir):
        run_dir = Path(run_dir); run_dir.mkdir(parents=True, exist_ok=True)
        candidate = Path(candidate)
        expected = target['execution_context']['candidate_sha256']
        if self._source_digest(candidate) != expected:
            raise EvaluationExecutionError('frozen source identity differs', kind='candidate')
        self._validate_assets()
        ctx = self.context
        lease = None
        try:
            inputs_snapshot = run_dir/'public_inputs.snapshot.json'
            inputs_snapshot.write_bytes(self.inputs)
            lease = ctx.compute.lease({'role': 'heval', 'image': 'cpu-label', 'gpu': 0,
                'cpu': 1, 'mem_gb': 1, 'timeout_s': 30})
            ctx.compute.wait(lease, 'READY', 30)
            ctx.compute.put(lease, str(candidate), '/job/solver.py')
            ctx.compute.put(lease, str(inputs_snapshot), '/job/inputs.json')
            result = ctx.compute.exec(lease,
                ['python', '/job/solver.py', '/job/inputs.json', '/job/answers.json'], timeout_s=30)
            # This log stays Host-side, never in arbitrary public feedback.
            (run_dir/'execution.json').write_text(json.dumps(asdict(result), indent=2)+'\n')
            if result.exit_code != 0 or result.timed_out:
                raise EvaluationExecutionError('source execution failed', kind='candidate')
            try:
                artifact = ctx.compute.get(lease, '/job/answers.json')
            except FileNotFoundError:
                raise EvaluationExecutionError('source produced no output', kind='candidate') from None
            if artifact.is_dir or artifact.size_bytes > MAX_OUTPUT_BYTES:
                raise EvaluationExecutionError('source output exceeds JSON contract', kind='candidate')
            output = Path(ctx.artifacts.restore(json.dumps(asdict(artifact)), destination=run_dir/'predictions.json'))
            payload = output.read_bytes()
            if len(payload) != artifact.size_bytes or hashlib.sha256(payload).hexdigest() != artifact.sha256:
                raise EvaluationExecutionError('execution output artifact differs', kind='infrastructure')
            try:
                predictions = json.loads(payload)
            except (ValueError, UnicodeError):
                raise EvaluationExecutionError('source output is not JSON', kind='candidate') from None
            if (not isinstance(predictions, dict) or set(predictions) != set(self.answers)
                    or any(type(value) is not int for value in predictions.values())):
                raise EvaluationExecutionError('source output identifiers or types differ', kind='candidate')
            self._validate_assets()
            if self._source_digest(candidate) != expected:
                raise EvaluationExecutionError('frozen source changed during execution', kind='candidate')
            score = sum(predictions[key] == answer for key, answer in self.answers.items()) / len(self.answers)
            receipt = EvaluationReceipt(NAME, self.fingerprint, expected, {'accuracy': score},
                metadata={'execution_lease': str(lease), 'output_artifact': asdict(artifact),
                          'samples': len(self.answers), 'source_sha256': expected,
                          'inputs_sha256': hashlib.sha256(self.inputs).hexdigest()})
            ctx.journal.append('user_source_evaluated', lease_id=str(lease),
                candidate_sha256=expected, output_sha256=artifact.sha256,
                research_owner='agent', protocol_executor='evaluation_plugin')
        except BackendError:
            raise EvaluationExecutionError('compute infrastructure failed', kind='infrastructure', retryable=True) from None
        except LeaseRejected:
            raise EvaluationExecutionError('compute authorization refused', kind='infrastructure') from None
        except OSError:
            raise EvaluationExecutionError('evaluation storage failed', kind='infrastructure', retryable=True) from None
        finally:
            if lease is not None:
                try:
                    ctx.compute.release(lease)
                except (BackendError, LeaseRejected, OSError):
                    raise EvaluationExecutionError('compute release failed', kind='infrastructure', retryable=True) from None
        self.last = receipt
        return receipt

    def receipt(self):
        return self.last

    def project_feedback(self, receipt, *, policy):
        allowed = policy.get('metrics')
        metrics = dict(receipt.metrics)
        if isinstance(allowed, (tuple, list, set)):
            metrics = {key: value for key, value in metrics.items() if key in allowed}
        return {'metrics': metrics}


def backend_factory(target, *, runtime_context):
    if [metric['id'] for metric in target['metrics']] != ['accuracy']:
        raise ValueError('source evaluator exposes exactly accuracy')
    SourceSolverEvaluator(target, runtime_context)
    return ThreadedEvaluationBackend(lambda value: SourceSolverEvaluator(value, runtime_context),
        EvaluationCapabilities(name=NAME, modalities=frozenset({'llm'}), candidate_kinds=frozenset({'code'})))
