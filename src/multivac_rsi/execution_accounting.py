"""Bind a trusted execution scope to retained root accounting identity."""
from dataclasses import asdict
import json

from multivac_rsi.run_authority import RunAuthorityError


def bind_execution_accounting(run_dir, accounting_host, *, resume, persist=True):
    path = run_dir / 'control' / 'execution_accounting.json'
    if accounting_host is None:
        if path.exists():
            raise RunAuthorityError('retained execution scope requires its accounting Host')
        return None
    root = accounting_host.accounting_root or accounting_host
    if root._closed or accounting_host._closed:
        raise RunAuthorityError('shared accounting Host is closed')
    if root.authority is None or root.budget.ledger.path is None:
        raise RunAuthorityError('shared accounting requires a persistent root authority and ledger')
    location = run_dir.resolve()
    if root.run_dir.resolve().is_relative_to(location) or any(location.is_relative_to(p.resolve())
            for p in (root.workspace, root.artifacts.root)):
        raise RunAuthorityError('private execution scope overlaps root Agent storage')
    binding = {'schema_version': 'multivac_rsi.execution_accounting.v1',
               'root_run_dir': str(root.run_dir.resolve()),
               'root_authority_sha256': root.authority.fingerprint,
               'root_ledger': str(root.budget.ledger.path.resolve()),
               'root_budget': asdict(root.budget.spec),
               'started_at_wall': root.budget.started_at_wall}
    if resume:
        try:
            retained = json.loads(path.read_text(encoding='utf-8'))
        except (OSError, ValueError) as error:
            raise RunAuthorityError('retained shared accounting binding is missing or damaged') from error
        if retained != binding:
            raise RunAuthorityError('retained shared accounting binding differs')
    elif persist:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('x', encoding='utf-8') as stream:
            json.dump(binding, stream, indent=2, allow_nan=False)
            stream.write('\n')
    return root


#: The root ledger note that names a separately accounted execution scope.
PRIVATE_SCOPE_NOTE = "private execution scope"


def record_private_scope(root_host, scope_host, *, purpose):
    """Name a separately accounted scope (an evaluator Host) in the root run's ledger.

    A scope created without ``accounting_host`` keeps its own budget, so its
    leases -- their ``lease`` and ``infra_failure`` rows, and its
    ``compute_device.jsonl`` resource records -- are in its own run directory
    and nowhere in the root's. v02cpu-flashrsi-20261114c read as having no
    evaluator leases at all: 124 of them were under ``evaluator_host/``. This
    note is the root ledger's pointer to them; it charges nothing.

    A root without a ledger (a test's stand-in) records nothing.
    """
    from multivac_rsi.budget import LedgerKind
    ledger = getattr(getattr(root_host, "budget", None), "ledger", None)
    if ledger is None or getattr(root_host, "_closed", False):
        return None
    run_dir = scope_host.run_dir.resolve()
    data = {"operation": "private_scope", "purpose": str(purpose), "run_dir": str(run_dir),
            "ledger": str(run_dir / "ledger.jsonl"), "compute_device": str(run_dir / "compute_device.jsonl")}
    ledger.record(LedgerKind.NOTE, ref=str(purpose), charged=False, note=PRIVATE_SCOPE_NOTE, data=data)
    return data
