"""Accounting is observed without new charges or guessed resource allocation."""
import json

from multivac_rsi.budget import Budget, Ledger, LedgerEntry, LedgerKind
from multivac_rsi.monitoring.store import RunStore
from multivac_rsi.operation_compute import encoded
from multivac_rsi.spec import BudgetSpec
import hashlib


def setup(tmp_path, entries, cap=1000, **store_options):
    run = tmp_path / 'custom'; run.mkdir()
    (run / 'task_spec.json').write_text(json.dumps({'task_id': 'custom', 'budget': {'llm_tokens': cap}}))
    (run / 'ledger.jsonl').write_bytes(b''.join(e.to_json().encode() + b'\n' for e in entries))
    store = RunStore([tmp_path], **store_options)
    key = next(iter(store.runs()))
    return store, run, key


def test_request_transitions_deduplicate_actual_and_keep_uncertain(tmp_path):
    ledger = Ledger(); budget = Budget(BudgetSpec(wall_s=1000, llm_tokens=1000), ledger)
    budget.reserve_tokens('one', 300); budget.dispatch_token_request('one')
    budget.mark_token_request_uncertain('one'); budget.settle_token_request('one', 120)
    budget.reserve_tokens('two', 200); budget.dispatch_token_request('two'); budget.mark_token_request_uncertain('two')
    budget.reserve_tokens('unused', 100); budget.release_token_request('unused')
    entries = list(ledger)
    entries.append(next(e for e in ledger if e.kind == LedgerKind.LLM))
    entries.append(next(e for e in ledger if e.data.get('state') == 'reserved'))
    store, run, key = setup(tmp_path, entries)
    before = (run / 'ledger.jsonl').read_bytes()
    usage = store.summary(key)['usage']
    assert usage['settled_tokens'] == 120
    assert usage['reserved_tokens'] == usage['uncertain_tokens_bound'] == 200
    assert usage['uncertain_requests'] == usage['pending_requests'] == 1
    assert usage['remaining_tokens'] == 680
    assert (run / 'ledger.jsonl').read_bytes() == before


def test_receipts_deduplicate_and_infrastructure_time_is_not_charged(tmp_path):
    normal = LedgerEntry(ts=1, kind=LedgerKind.LEASE, ref='lease-1', gpu_s=7200, wall_s=3600,
        note='role=train state=RELEASED', data={'queued_s': 10, 'provisioning_s': 20})
    infra = LedgerEntry(ts=2, kind=LedgerKind.INFRA_FAILURE, ref='lease-2', charged=False,
        gpu_s=1800, wall_s=1800, note='role=heval state=FAILED', data={'usage': {}})
    diagnostic = LedgerEntry(ts=3, kind=LedgerKind.INFRA_FAILURE, ref='lease-2', charged=False)
    store, run, key = setup(tmp_path, [diagnostic, normal, normal, infra])
    usage = store.summary(key)['usage']
    assert usage['gpu_s'] == 9000 and usage['charged_gpu_s'] == 7200
    assert usage['queued_s'] is None and len(usage['leases']) == 2
    # Nested accounting children are not added a second time.
    child = run / 'child'; child.mkdir(); (child / 'ledger.jsonl').write_bytes((run / 'ledger.jsonl').read_bytes())
    assert store.summary(key)['usage']['gpu_s'] == 9000


def test_partial_append_refresh_and_rotation(tmp_path):
    entry = LedgerEntry(ts=1, kind=LedgerKind.LLM, tokens=42)
    store, run, key = setup(tmp_path, [entry], cap=None)
    path = run / 'ledger.jsonl'
    with path.open('ab') as stream:
        stream.write(entry.to_json().encode())
    assert store.summary(key)['usage']['settled_tokens'] == 42
    assert store.summary(key)['usage']['partial_tail']
    with path.open('ab') as stream:
        stream.write(b'\n')
    assert store.summary(key)['usage']['settled_tokens'] == 84
    path.write_bytes(b'')
    assert store.summary(key)['usage']['settled_tokens'] == 0
    path.unlink()
    assert store.summary(key)['usage']['settled_tokens'] is None


def test_invalid_conflict_or_oversized_is_unknown(tmp_path):
    a = LedgerEntry(ts=1, kind=LedgerKind.LLM, tokens=4, data={'charge_id': 'same'})
    b = LedgerEntry(ts=2, kind=LedgerKind.LLM, tokens=5, data={'charge_id': 'same'})
    store, run, key = setup(tmp_path, [a, b])
    assert store.summary(key)['usage']['status'] == 'unknown'
    (run / 'ledger.jsonl').write_bytes(b'{"not":"ledger"}\n')
    assert store.summary(key)['usage']['gpu_s'] is None
    limited = RunStore([tmp_path], max_file_bytes=10)
    assert limited.summary(key)['usage']['issue'] == 'source_too_large'


def test_historic_request_shape_requires_ledger_anchor(tmp_path):
    body = {'phase': 'lease_request', 'payload': {'lease_id': 'lease-1', 'role': 'train',
        'spec': {'gpu': 1, 'cpu': 8, 'mem_gb': 128}}}
    digest = hashlib.sha256(encoded(body)).hexdigest()
    link = LedgerEntry(ts=1, kind=LedgerKind.NOTE, charged=False,
        data={'operation_compute': {'phase': 'lease_request', 'lease_id': 'lease-1', 'sha256': digest}})
    store, run, key = setup(tmp_path, [link])
    path = run / 'control/custom_jobs/one/compute/lease-1/lease.json'; path.parent.mkdir(parents=True)
    path.write_text(json.dumps({'binding': body, 'sha256': digest}))
    resource = store.summary(key)['resources'][0]
    assert (resource['requested_gpu'], resource['cpu'], resource['mem_gb']) == (1, 8, 128)
    assert resource['state'] == 'unknown'  # Request alone never proves allocation.
    body['payload']['spec']['gpu'] = 9
    path.write_text(json.dumps({'binding': body, 'sha256': digest}))
    assert store.summary(key)['resources'] == []
