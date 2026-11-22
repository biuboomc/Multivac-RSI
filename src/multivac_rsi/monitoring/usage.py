"""Read-only accounting projection; reuse the budget's receipt integrity rules.

Only the run's owning ledger is read. Accounting children use that same budget,
so recursively summing child ledgers would double count shared receipts.
"""
import json
import math
import time

from multivac_rsi.budget import Budget, LedgerEntry, LedgerIntegrityError, LedgerKind
from multivac_rsi.spec import BudgetSpec


def project_ledger(blob):
    """Project all committed records, or report unknown on damaged evidence."""
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError('duplicate ledger key')
            result[key] = value
        return result

    entries = []
    for line in blob.split(b'\n')[:-1]:
        if not line.strip():
            continue
        raw = json.loads(line, object_pairs_hook=pairs)
        raw['kind'] = LedgerKind(raw['kind'])
        entry = LedgerEntry(**raw)
        entry.to_json()
        entries.append(entry)
    # In-memory replay only: no ledger path, append, reservation or dispatch.
    Budget.resume(BudgetSpec(wall_s=0, llm_tokens=None), entries)
    tokens, gpu_s, charged_gpu_s, queued_s, provisioning_s = 0, 0, 0, 0, 0
    missing_durations = set()
    charges, requests, leases, links, request_events = set(), {}, [], {}, set()
    # Charged tokens by the purpose their request named (``agent``,
    # ``harness_evaluation``...); rows that name none are ``unattributed``.
    by_purpose, partial = {}, 0
    for entry in entries:
        data = entry.data
        link = data.get('operation_compute')
        if isinstance(link, dict) and link.get('phase') == 'lease_request':
            links[link.get('lease_id')] = link.get('sha256')
        if entry.kind == LedgerKind.INFRA_FAILURE and not entry.charged and not data and not entry.gpu_s and not entry.wall_s and not entry.tokens:
            continue
        if data.get('request_budget') == 'v1':
            event_key = (data['request_id'], data['state'])
            if event_key not in request_events:
                requests[data['request_id']] = data
                request_events.add(event_key)
        key = None
        if entry.kind in {LedgerKind.LEASE, LedgerKind.INFRA_FAILURE} and entry.ref:
            key = ('lease', entry.ref)
        elif entry.kind == LedgerKind.LLM and data.get('charge_id'):
            key = ('llm', data['charge_id'])
        if key and key in charges:
            continue
        if key:
            charges.add(key)
        if entry.kind == LedgerKind.LLM and entry.charged:
            tokens += entry.tokens
            purpose = data.get('purpose') or 'unattributed'
            by_purpose[purpose] = by_purpose.get(purpose, 0) + entry.tokens
            if data.get('settlement'):
                partial += 1
        if entry.kind in {LedgerKind.LEASE, LedgerKind.INFRA_FAILURE}:
            gpu_s += entry.gpu_s
            if entry.charged:
                charged_gpu_s += entry.gpu_s
            for field in ('queued_s', 'provisioning_s'):
                if field not in data:
                    missing_durations.add(field)
                value = data.get(field, 0)
                if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                    raise ValueError('invalid lease duration')
            queued_s += data.get('queued_s', 0)
            provisioning_s += data.get('provisioning_s', 0)
            labels = dict(part.split('=', 1) for part in entry.note.split() if '=' in part)
            leases.append({'lease_id': entry.ref, 'role': labels.get('role'),
                'state': labels.get('state'), 'held_s': entry.wall_s,
                'gpu_s': entry.gpu_s, 'charged': entry.charged, 'source': 'ledger.jsonl'})
    pending = [r for r in requests.values() if r['state'] in {'reserved', 'dispatched', 'uncertain'}]
    uncertain = [r for r in pending if r['state'] == 'uncertain']
    return {'status': 'recorded', 'source': 'ledger.jsonl',
        'partial_tail': bool(blob and not blob.endswith(b'\n')),
        'settled_tokens': tokens, 'reserved_tokens': sum(r['max_tokens'] for r in pending),
        'tokens_by_purpose': dict(sorted(by_purpose.items())), 'partial_settlements': partial,
        'uncertain_tokens_bound': sum(r['max_tokens'] for r in uncertain),
        'pending_requests': len(pending), 'uncertain_requests': len(uncertain),
        'gpu_s': gpu_s, 'charged_gpu_s': charged_gpu_s,
        'queued_s': None if 'queued_s' in missing_durations else queued_s,
        'provisioning_s': None if 'provisioning_s' in missing_durations else provisioning_s, 'leases': leases,
        'compute_links': links}


def unknown_usage(reason):
    return {'status': 'unknown', 'source': 'ledger.jsonl', 'issue': reason,
        **dict.fromkeys(('settled_tokens', 'reserved_tokens', 'uncertain_tokens_bound',
            'tokens_by_purpose', 'partial_settlements',
            'pending_requests', 'uncertain_requests', 'gpu_s', 'charged_gpu_s',
            'queued_s', 'provisioning_s')), 'leases': []}


# A file changed again within the filesystem's timestamp granularity can keep
# the same (mtime, size, inode). Files modified this recently are re-read
# instead of cached, so an equal-size rewrite is never served stale.
RACY_WINDOW_NS = 2_000_000_000


def cacheable(stat):
    return time.time_ns() - stat.st_mtime_ns >= RACY_WINDOW_NS


def read_usage(store, run):
    try:
        path = store._safe(run, run / 'ledger.jsonl')
        stat = path.stat()
        if stat.st_size > store.max_bytes:
            return unknown_usage('source_too_large')
        key = ('usage', str(path), stat.st_mtime_ns, stat.st_size, stat.st_ino)
        with store._lock:
            if key in store._cache:
                return store._cache[key]
        with path.open('rb') as stream:
            blob = stream.read(store.max_bytes + 1)
        if len(blob) > store.max_bytes:
            return unknown_usage('source_too_large')
        result = project_ledger(blob)
        if not cacheable(stat):
            return result
        with store._lock:
            store._cache[key] = result
            while len(store._cache) > 512:
                store._cache.popitem(last=False)
        return result
    except FileNotFoundError:
        return unknown_usage('missing')
    except (OSError, ValueError, TypeError, KeyError, LedgerIntegrityError):
        return unknown_usage('invalid_or_unreadable_ledger')
