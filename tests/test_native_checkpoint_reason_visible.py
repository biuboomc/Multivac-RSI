"""A native checkpoint that was not retained says why, in the Host record.

The ``report.json`` key allowlist was ``("ok", "retained", "status",
"archive_sha256", "session_sha256", "minimum_seq")``, so a retention that
failed or was skipped reached the Host record as a bare ``retained: false`` and
``error_type``, ``reason`` and ``mode`` stayed in the worker. The same defect
class as the optional native trace, one surface over; both live 20261118 AISLE
runs opted into ``native_checkpoint``.
"""

import json

from multivac_rsi.monitor import TrajectoryJournal


def _finish(tmp_path, *, policy, checkpoint, trace=None, report=None):
    """One ended session, the way every transport ends one."""
    from multivac_rsi.agent_driver import AgentDriverSpec
    from multivac_rsi.agent_process import AgentProcessSpec, finish_session
    from multivac_rsi.runner.trace_evidence import AgentEvidenceSpec
    journal = TrajectoryJournal(tmp_path / 'monitor_trajectory.jsonl')
    evidence = tmp_path / 'agent_process'
    evidence.mkdir(parents=True, exist_ok=True)
    spec = AgentProcessSpec(
        harness='dsh', python='python', timeout_s=60, session_id='run-agent',
        evidence=AgentEvidenceSpec(native_trace='optional', native_checkpoint=policy),
        driver=AgentDriverSpec(kind='local_serve', base_url='http://model.internal:8000/v1',
                               model='controller', api_key_env='SELECTED_KEY', timeout_s=60))
    done = finish_session(journal, evidence, spec,
                          report or {'ok': True, 'stop': 'agent', 'session_id': 'run-agent'},
                          trace=trace or {'ok': True, 'retained': True, 'archive_sha256': 'a' * 64,
                                          'native_records': 12},
                          checkpoint=checkpoint)
    return done, journal


def test_a_checkpoint_retention_that_failed_says_why_in_the_host_record(tmp_path):
    """``error_type``, ``reason`` and ``mode`` reach ``report.json`` and the journal."""
    done, journal = _finish(tmp_path, policy='optional', checkpoint={
        'ok': False, 'retained': False, 'error_type': 'CheckpointEvidenceError',
        'reason': 'the session archive failed validation',
        'message': '/worker/private/path/session.jsonl is unreadable'})
    record = done['native_checkpoint']
    assert record['retained'] is False and record['status'] == 'capture_failed'
    assert record['error_type'] == 'CheckpointEvidenceError'
    assert record['reason'] == 'the session archive failed validation'
    assert record['mode'] == 'optional', 'whether the run was allowed to continue'
    # Never the message: it can name a Host path and this file is published.
    assert 'message' not in record and '/worker/private' not in json.dumps(record)
    row = next(r for r in journal.load() if r['event'] == 'native_checkpoint_retained')
    assert row['ok'] is False and row['error_type'] == 'CheckpointEvidenceError'
    assert row['reason'] == 'the session archive failed validation' and row['mode'] == 'optional'


def test_an_engine_with_no_checkpoint_export_is_not_a_failure(tmp_path):
    """``not_applicable`` says so plainly; only DSH declares the export."""
    from multivac_rsi.harness_engine import CHECKPOINT_NOT_APPLICABLE
    done, journal = _finish(tmp_path, policy='optional', checkpoint={
        'ok': True, 'retained': False, 'status': CHECKPOINT_NOT_APPLICABLE,
        'reason': 'this engine declares no native checkpoint export'})
    record = done['native_checkpoint']
    assert record['status'] == CHECKPOINT_NOT_APPLICABLE and record['retained'] is False
    assert record['reason'] == 'this engine declares no native checkpoint export'
    assert record['mode'] == 'optional'
    row = next(r for r in journal.load() if r['event'] == 'native_checkpoint_retained')
    assert row['status'] == CHECKPOINT_NOT_APPLICABLE and 'ok' not in row


def test_no_checkpoint_receipt_at_all_still_names_the_absence(tmp_path):
    """A transport that wrote no receipt leaves a reason rather than a bare false."""
    done, _ = _finish(tmp_path, policy='optional', checkpoint=None)
    record = done['native_checkpoint']
    assert record['retained'] is False and record['status'] == 'capture_failed'
    assert record['reason'] == 'no native checkpoint retention receipt was written'


def test_a_disabled_checkpoint_policy_writes_no_record_at_all(tmp_path):
    """A run that keeps no checkpoint on purpose keeps the shape it had."""
    done, journal = _finish(tmp_path, policy='disabled', checkpoint=None)
    assert 'native_checkpoint' not in done
    assert not [r for r in journal.load() if r['event'] == 'native_checkpoint_retained']
