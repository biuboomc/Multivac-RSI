"""A periodic trace snapshot that keeps failing must not look like silence.

``snapshot_writer`` answers whether it wrote one, and its only caller wraps it
in ``session_liveness.at_rest``, which discards every hook's return value
(``runner.main._at_rest_hooks``, the call at ``src/multivac_rsi/runner/main.py:208``
before this change). So a snapshot failing every interval for two hours and one
never asked to run were the same thing: no snapshot, and no record of trying.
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


def test_a_failing_periodic_snapshot_does_not_look_like_one_never_asked_to_run(tmp_path, monkeypatch):
    from multivac_rsi.runner import trace_evidence
    from multivac_rsi.runner.trace_evidence import AgentEvidenceSpec, snapshot_writer

    clock = [0.0]
    calls = []

    def export(harness, *, session_id, workdir, spec, secrets=()):
        calls.append(session_id)
        raise OSError('the lease is gone')

    monkeypatch.setattr(trace_evidence, 'export_native_trace_snapshot', export)
    spec = AgentEvidenceSpec(native_trace='optional', stream_interval_s=300)
    writer = snapshot_writer(object(), session_id='agent', workdir=tmp_path, spec=spec,
                             clock=lambda: clock[0])
    for turn in range(1, 4):
        clock[0] += 400
        assert writer(turn) is False, 'a failed snapshot never fails the session'
    assert len(calls) == 3
    assert writer.stats == {'requested': True, 'written': 0, 'failed': 3,
                            'last_error_type': 'OSError', 'last_error_turn': 3}

    # Never asked to run: the distinction the discarded bool could not make.
    quiet = snapshot_writer(object(), session_id='agent', workdir=tmp_path,
                            spec=AgentEvidenceSpec(native_trace='optional', stream_interval_s=0))
    assert quiet(1) is False
    assert quiet.stats == {'requested': False, 'written': 0, 'failed': 0,
                           'last_error_type': None, 'last_error_turn': None}


def test_the_snapshot_counts_reach_the_journal_and_the_host_record(tmp_path):
    """Counted in the session, carried in its report, reported with the evidence."""
    done, journal = _finish(
        tmp_path, policy='disabled', checkpoint=None,
        report={'ok': True, 'stop': 'selected', 'completed_attempts': 2,
                'trace_snapshots': {'requested': True, 'written': 0, 'failed': 24,
                                    'last_error_type': 'OSError', 'last_error_turn': 61}})
    assert done['native_evidence']['snapshots'] == {
        'requested': True, 'written': 0, 'failed': 24,
        'last_error_type': 'OSError', 'last_error_turn': 61}
    row = next(r for r in journal.load() if r['event'] == 'native_trace_retained')
    assert row['snapshots_failed'] == 24 and row['snapshot_last_error_type'] == 'OSError'
    assert row['ok'] is True, 'the end-of-session export succeeded; the snapshots did not'


def test_a_run_result_reports_the_snapshot_failures_and_the_checkpoint(tmp_path):
    """What a reader who has only ``result.json`` can see."""
    from multivac_rsi.run_result import derive_result
    run = tmp_path / 'run-1'
    (run / 'control').mkdir(parents=True)
    (run / 'agent_process').mkdir(parents=True)
    (run / 'control' / 'verdict.json').write_text(json.dumps({'ok': True, 'stop': 'selected'}), encoding='utf-8')
    (run / 'agent_process' / 'report.json').write_text(json.dumps({
        'harness': 'dsh', 'session_id': 'agent',
        'native_evidence': {'mode': 'required', 'ok': True, 'retained': True,
                            'archive_sha256': 'a' * 64, 'native_records': 12,
                            'snapshots': {'requested': True, 'written': 0, 'failed': 24,
                                          'last_error_type': 'OSError'}},
        'native_checkpoint': {'mode': 'optional', 'retained': False, 'status': 'capture_failed',
                              'error_type': 'CheckpointEvidenceError',
                              'reason': 'the session archive failed validation'},
    }), encoding='utf-8')
    result = derive_result(run)
    evidence = result['evidence']
    assert evidence['native_trace']['retained'] is True
    assert evidence['native_trace']['sessions'][0]['snapshots']['failed'] == 24
    assert evidence['trace_snapshots'] == {'failed': 24, 'written': 0, 'requested': True,
                                           'last_error_type': 'OSError'}
    assert evidence['native_checkpoint']['retained'] is False
    assert evidence['native_checkpoint']['applicable'] is True
    assert evidence['native_checkpoint']['sessions'][0]['error_type'] == 'CheckpointEvidenceError'
    assert evidence['native_checkpoint']['sessions_missing_checkpoint'] == ['agent_process']
