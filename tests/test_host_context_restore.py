"""Host reassembly must preserve the Agent's retained research context."""
import json
from pathlib import Path

import pytest

from rsiplat.compute.backends.local import LocalProcessBackend
from rsiplat.host import Host
from rsiplat.task_package import load_task_package


@pytest.mark.parametrize('missing', [None, 'inventory.json', 'opening_brief.md', 'run_intent.json'])
def test_package_resume_preserves_context_and_cumulative_budget(tmp_path, missing):
    package = load_task_package(Path(__file__).parents[1]/'examples/task_packages/anthropic_aar_sycophancy')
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
