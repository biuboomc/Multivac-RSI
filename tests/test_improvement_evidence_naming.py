"""The monitor's improvement check must not be read as trajectory evidence.

``monitor_trajectory.jsonl`` rows carried ``evidence_ok``, which is
``MonitorBoard.audit_evidence``: whether this submit is a valid improvement
round over the previous one. ``false`` on a first submit is correct and benign.
Under that name it reads as a verdict on ``agent.evidence.native_trace`` --
whether the Agent's own trajectory was retained at all -- which it has never
been, and the wrong reading is the alarming one.
"""

import json

from multivac_rsi.monitor import (IMPROVEMENT_KEY, IMPROVEMENT_KEY_LEGACY, Monitor, TrajectoryJournal,
                             improvement_ok)


def test_the_improvement_check_is_not_called_trajectory_evidence(tmp_path):
    """A first submit's benign ``false`` no longer wears the alarming name."""
    from multivac_rsi.monitor import SubmitRecord
    journal = TrajectoryJournal(tmp_path / 'monitor_trajectory.jsonl')
    board = Monitor(journal=journal)
    one = SubmitRecord(attempt_id='att-one', kind='candidate', payload_sha256='0' * 64,
                       saw_last_result=True, rationale='first', changed_surface='solver')
    report = board.audit_evidence((one,))
    assert report.evidence_ok is False and report.allow is True
    row = next(r for r in journal.load() if r['event'] == 'evidence')
    assert row[IMPROVEMENT_KEY] is False
    assert IMPROVEMENT_KEY_LEGACY not in row, 'the ambiguous key is no longer written'
    # The reason string is unchanged: it was right, and operators know it.
    # The journal caps a listed item at 80 characters, as it always has.
    assert report.reasons == ('a first submit has no earlier result to improve on; '
                              'the next submit can be an improvement round',)
    assert row['reasons'] == [report.reasons[0][:80]]
    assert row['reasons'][0].startswith('a first submit has no earlier result to improve on')
    assert 'improvement_ok=False' in journal.render()
    # A valid second round passes under the same name.
    two = SubmitRecord(attempt_id='att-two', kind='candidate', payload_sha256='1' * 64,
                       saw_last_result=True, rationale='fitted a model', changed_surface='solver')
    assert board.audit_evidence((one, two)).evidence_ok is True
    assert [r for r in journal.load() if r['event'] == 'evidence'][-1][IMPROVEMENT_KEY] is True


def test_a_historical_row_still_renders_and_renders_under_the_clear_name(tmp_path):
    """The monitor reads old runs' files; theirs say ``evidence_ok``."""
    path = tmp_path / 'monitor_trajectory.jsonl'
    path.write_text(json.dumps({'ts': '2026-11-18T00:00:00Z', 'event': 'evidence',
                                'schema': 'multivac_rsi.monitor.trajectory.v1', 'ok': True,
                                'attempt_id': 'att-old', IMPROVEMENT_KEY_LEGACY: False,
                                'reasons': ['a first submit has no earlier result to improve on']}) + '\n',
                    encoding='utf-8')
    rendered = TrajectoryJournal(path).render()
    assert 'att-old' in rendered and 'improvement_ok=False' in rendered
    assert improvement_ok({IMPROVEMENT_KEY_LEGACY: False}) is False
    assert improvement_ok({IMPROVEMENT_KEY: True}) is True
