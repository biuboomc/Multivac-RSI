"""Real source execution on the user's Compute plugin and failure cleanup."""
from dataclasses import asdict
import hashlib
import importlib
import json
from pathlib import Path
import sys

import pytest

from multivac_rsi.adapters import AdapterRegistry
from multivac_rsi.candidate import ArtifactRef
from multivac_rsi.compute.backend import BackendError
from multivac_rsi.evaluation_backend import EvaluationExecutionError
from multivac_rsi.host import Host
from multivac_rsi.task_package import load_task_package

SOLVER = """import json,sys
from pathlib import Path
inputs=json.loads(Path(sys.argv[1]).read_text())
Path(sys.argv[2]).write_text(json.dumps({key:sum(range(value+1)) for key,value in inputs.items()}))
"""


@pytest.fixture
def prepared(tmp_path, monkeypatch):
    plugins = Path(__file__).parents[1]/'examples/plugins'
    monkeypatch.syspath_prepend(str(plugins/'json_accuracy'))
    monkeypatch.syspath_prepend(str(plugins/'user_process'))
    module = importlib.import_module('source_solver_accuracy')
    init = importlib.import_module('user_task_init')
    process = importlib.import_module('user_process')
    monkeypatch.setattr(init.metadata, 'version', lambda name: '0.1.0')
    output = tmp_path/'task'
    init.prepare(output, base_url='http://localhost:8000/v1', model='unused-contract')
    package = load_task_package(output/'package')
    registry = AdapterRegistry()
    contexts = []
    def factory(target, *, runtime_context):
        contexts.append(runtime_context)
        return module.backend_factory(target, runtime_context=runtime_context)
    registry.register('evaluation_backend', 'source_solver_accuracy', factory)
    backend = process.backend_factory(root=str(output/'units'), python=sys.executable)
    host = Host.from_task_package(package, backend, output/'run', adapter_registry=registry)
    try:
        yield module, host, output, contexts[0]
    finally:
        host.close()


def test_source_versions_bind_real_outputs_and_release_heval_compute(prepared):
    module, host, output, context = prepared
    receipts = []
    for index, source in enumerate((SOLVER, SOLVER.replace('sum(range(value+1))', 'value*(value+1)//2'))):
        path = host.workspace/f'solver{index}.py'
        path.write_text(source)
        ack = host._eval_broker.submit_attempt({'kind': 'code', 'path': path.name,
            'rationale': 'scripted source contract test', 'changed_surface': 'algorithm', 'async': True})
        assert host._eval_broker.wait_attempt({'attempt_id': ack['attempt_id'], 'timeout_s': 30})['status'] == 'completed'
        assert host._eval_broker.last_result()['metrics'] == {'accuracy': 1.0}
        receipts.append((ack['attempt_id'], hashlib.sha256(path.read_bytes()).hexdigest()))
    assert receipts[0][1] != receipts[1][1]
    assert all(live.rec.state.terminal for live in host.gateway._live.values())
    events = [json.loads(line) for line in host.trajectory_journal().path.read_bytes().split(b'\n') if line.strip()]
    evaluated = [row for row in events if row.get('event') == 'user_source_evaluated']
    assert len(evaluated) == 2
    assert {row['candidate_sha256'] for row in evaluated} == {digest for _, digest in receipts}
    assert len({row['output_sha256'] for row in evaluated}) == 1
    typed = [json.loads(path.read_text()).get('receipt') for path in host.run_dir.rglob('backend_state.json')]
    typed = [value for value in typed if value and value.get('adapter') == 'source_solver_accuracy']
    assert len(typed) == 2
    assert {value['model_fingerprint'] for value in typed} == {digest for _, digest in receipts}
    for value in typed:
        ref = ArtifactRef(**value['metadata']['output_artifact'])
        output_bytes = host.artifacts.resolve(ref).read_bytes()
        assert hashlib.sha256(output_bytes).hexdigest() == ref.sha256
        assert json.loads(output_bytes) == {'one': 3, 'two': 6, 'three': 15, 'four': 36}


@pytest.mark.parametrize('source', ['raise RuntimeError("candidate failure")', 'pass',
    'import sys;from pathlib import Path;Path(sys.argv[2]).write_text("not json")',
    'import sys;from pathlib import Path;Path(sys.argv[2]).write_text("{}")',
    'import sys,json;from pathlib import Path;Path(sys.argv[2]).write_text(json.dumps({"one":True,"two":6,"three":15,"four":36}))'])
def test_invalid_programs_do_not_gain_scores_and_always_release(prepared, source):
    _, host, _, _ = prepared
    path = host.workspace/'invalid.py'; path.write_text(source)
    ack = host._eval_broker.submit_attempt({'kind': 'code', 'path': path.name, 'async': True})
    result = host._eval_broker.wait_attempt({'attempt_id': ack['attempt_id'], 'timeout_s': 30})
    assert result['status'] == 'failed'
    assert not json.loads((host.run_dir/'heval/broker_state.json').read_text())['history']
    assert all(live.rec.state.terminal for live in host.gateway._live.values())
    states = [json.loads(path.read_text()) for path in host.run_dir.rglob('backend_state.json')]
    assert states[0]['failure']['kind'] == 'candidate'


@pytest.mark.parametrize('tamper', ['source-before', 'source-after', 'key-before', 'key-after', 'compute', 'release'])
def test_tampering_and_infrastructure_failure_are_classified_without_leaking_key(prepared, monkeypatch, tamper):
    module, host, output, context = prepared
    candidate = host.workspace/'direct.py'; candidate.write_text(SOLVER)
    digest = hashlib.sha256(candidate.read_bytes()).hexdigest()
    target = dict(host._eval_broker.evaluation_target)
    target['execution_context'] = {'candidate_sha256': digest}
    evaluator = module.SourceSolverEvaluator(target, context)
    key = output/'private/answers.json'
    if tamper == 'source-before':
        candidate.write_text('pass')
    elif tamper == 'key-before':
        key.write_text('{}')
    elif tamper == 'release':
        release = context.compute.release
        def failed_release(*args, **kwargs):
            release(*args, **kwargs)
            raise BackendError('private release diagnostic')
        monkeypatch.setattr(context.compute, 'release', failed_release)
    else:
        execute = context.compute.exec
        def changed_exec(*args, **kwargs):
            if tamper == 'compute':
                raise BackendError('private backend diagnostic')
            result = execute(*args, **kwargs)
            if tamper == 'source-after': candidate.write_text('pass')
            if tamper == 'key-after': key.write_text('{}')
            return result
        monkeypatch.setattr(context.compute, 'exec', changed_exec)
    with pytest.raises(EvaluationExecutionError) as failure:
        evaluator.score(candidate, target, run_dir=output/'direct-eval')
    expected = 'infrastructure' if tamper in {'compute', 'release'} else 'evaluator' if tamper.startswith('key') else 'candidate'
    assert failure.value.failure.kind == expected
    assert str(key) not in str(failure.value) and 'private backend diagnostic' not in str(failure.value)
    assert all(live.rec.state.terminal for live in host.gateway._live.values())
    assert evaluator.receipt() is None
