"""Host reassembly must preserve the Agent's retained research context."""
import json

import pytest

from multivac_rsi.compute.backends.local import LocalProcessBackend
from multivac_rsi.host import Host
from multivac_rsi.task_package import load_task_package
from conftest import make_task


@pytest.mark.parametrize('missing', [None, 'inventory.json', 'opening_brief.md', 'run_intent.json'])
def test_package_resume_preserves_context_and_cumulative_budget(tmp_path, missing):
    root=tmp_path/'package';root.mkdir()
    make_task(strict=False,train_gpu=0).save(root/'task.json')
    (root/'manifest.json').write_text(json.dumps({
        'schema_version':'1.0.0','task_spec':'task.json','opening_brief_text':'Research a code candidate.',
        'evaluation_config':{'config_id':'fixture','benchmark':'fixture','ownership':'agent_owned',
            'targets':[{'id':'main','adapter':'command','backend_api_version':'multivac_rsi.evaluation_backend.v1','modality':'agent','suite':'fixture',
                        'candidate_kind':'code','feedback':'aggregate',
                        'metrics':[{'id':'score','direction':'maximize'}],
                        'evaluator_runtime':{'fingerprint':'fixture@1','command':['python','-c','pass']}}]}}))
    package = load_task_package(root)
    backend = LocalProcessBackend(tmp_path/'units')
    run = tmp_path/'run'
    first = Host.from_task_package(package, backend, run, defer_evaluation=True)
    rsi = first.workspace/'.rsi'
    # Research state may be different from the original opening text. The
    # immutable run intent remains checked against the Host authority.
    (rsi/'opening_brief.md').write_text('retained Agent research notes', encoding='utf-8')
    (rsi/'inventory.json').write_text(json.dumps({'agent_note':'retained'}), encoding='utf-8')
    (first.workspace/'method.py').write_text('retained research code', encoding='utf-8')
    first.budget.charge_tokens(17, charge_id='retained-call')
    before_tokens = first.budget.remaining().llm_tokens
    before_deadline = first.budget.deadline_at_wall
    first.close()
    if missing is not None:
        (rsi/missing).unlink()
    before = {p.name:p.read_bytes() for p in rsi.iterdir() if p.is_file()}
    if missing:
        with pytest.raises(ValueError, match='retained Agent context'):
            Host.from_task_package(package, backend, run, defer_evaluation=True, resume=True)
    else:
        restored = Host.from_task_package(package, backend, run, defer_evaluation=True, resume=True)
        try:
            assert restored.budget.remaining().llm_tokens == before_tokens
            assert restored.budget.deadline_at_wall == before_deadline
            assert (restored.workspace/'method.py').read_text() == 'retained research code'
        finally:
            restored.close()
    assert {p.name:p.read_bytes() for p in rsi.iterdir() if p.is_file()} == before
