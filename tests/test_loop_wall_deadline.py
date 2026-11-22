"""A deadline that ends the improvement loop and hands over the best measured candidate.

Three facts are verified here, and the third is what makes test-time scaling
expressible at all:

* The loop consults the run's **remaining wall budget at a round boundary**.
  Nothing did before -- ``grep budget src/multivac_rsi/loop_host.py`` found only the
  model-call metering, and the one ``remaining().wall_s <= 0`` check on the main
  path is in the baseline phase, where it raises. A boundary is the honest unit:
  a half-finished operation has nothing to hand over, and killing one mid-flight
  loses work the run already paid for.
* The ending is recorded as **its own event**, so a reader can afterwards tell
  the deadline apart from the stop policy closing research and from an
  operation of a lap refusing to continue.
* Finalization then takes **the best-measured path that already exists** --
  ``_designate_best_scored``, one selection path with two triggers -- so the
  fixed final protocol still runs on the designated candidate and the run
  reports a number on the split a finished run is scored on. With nothing
  measured it reports no candidate at all.
"""
import json
from dataclasses import replace
from types import SimpleNamespace

import pytest

from multivac_rsi.budget import Budget
from multivac_rsi.run_config import RunConfig, run_from_config
from test_loop_host import launch_config


#: ``test_loop_host``'s ``mutate`` writes the same bytes every lap, which the
#: Broker's anti-cheat correctly refuses as an identical payload on the second
#: round -- a multi-round test needs a candidate that actually differs, so this
#: one grows.
VARYING_OPS = '''
def mutate(call):
    path = call["workspace"] / "cand.txt"
    grown = (path.read_text(encoding="utf-8") if path.exists() else "improved") + "!"
    path.write_text(grown, encoding="utf-8")
    return {"candidate": "cand.txt"}
'''


def _deadline_run(tmp_path, monkeypatch, **loop):
    """A configured run whose laps each stage a different candidate."""
    config = launch_config(tmp_path, monkeypatch, {'loop': _one_operation_loop(**loop)})
    (config.package / 'ops.py').write_text(VARYING_OPS, encoding='utf-8')
    return config


def _one_operation_loop(**extra):
    """A loop that stages a candidate at CHANGE, which the framework then bills."""
    return {'schema_version': 'multivac_rsi.loop_structure.v1',
            'positions': {'change': [
                {'name': 'mutate', 'plugin': 'mutate = package:ops.py:mutate',
                 'outputs': ['candidate']}]},
            **extra}


def _wall_falls_after_a_lap(monkeypatch, run_dir, *, before, after):
    """Make the remaining wall budget fall once a lap has been recorded.

    Keyed on ``loop/laps.jsonl``, which is the loop's own record of a finished
    lap, rather than on a call count: ``remaining()`` is called by the model
    metering too, and a test that counted those would be measuring the wrong
    thing.
    """
    laps_log = run_dir / 'loop/laps.jsonl'
    real = Budget.remaining

    def remaining(self):
        done = len(laps_log.read_text(encoding='utf-8').splitlines()) if laps_log.exists() else 0
        return replace(real(self), wall_s=after if done >= 1 else before)

    monkeypatch.setattr(Budget, 'remaining', remaining)


def _events(run_dir):
    """The Host-owned trajectory, which is where the loop's events land."""
    path = run_dir / 'monitor_trajectory.jsonl'
    return [json.loads(line) for line in
            path.read_text(encoding='utf-8').splitlines() if line.strip()]


def test_the_wall_deadline_ends_the_loop_at_a_round_boundary(tmp_path, monkeypatch):
    """Three rounds declared, one run: the budget fell below the reserve.

    The behavioural claim is the first assertion. Before the loop consulted the
    budget this run walked all three rounds and reported ``stopped ''``, which
    is a run that cannot be told "spend at most this much and give me what you
    have".
    """
    config = _deadline_run(tmp_path, monkeypatch, rounds=3,
                           deadline={'remaining_wall_s': 600.0})
    _wall_falls_after_a_lap(monkeypatch, config.run_dir, before=1200.0, after=300.0)

    report = run_from_config(config)
    loop = report['loop']
    assert (loop['rounds_run'], loop['stopped']) == (1, 'wall_deadline')
    # Ended at the boundary, not inside the lap that was paid for: the lap that
    # did run produced its candidate and its billed gate attempt.
    assert loop['laps'][0]['steps'] == ['round/1/change/0']
    assert len(list((config.run_dir / 'heval/evaluation_runs').iterdir())) == 1
    assert json.loads((config.run_dir / 'loop/summary.json').read_text(
        encoding='utf-8'))['stopped'] == 'wall_deadline'


def test_the_deadline_is_its_own_trajectory_event_with_the_reading_that_caused_it(
        tmp_path, monkeypatch):
    """Distinguishable from the stop policy closing and from a lap stopping.

    Those two already had names of their own (``loop_stop_policy_closed`` and a
    lap's own ``stopped`` reason). The deadline had none, so a reader of a
    finished run could not tell the platform cutting the loop short from the
    research ending -- and telling the three apart is the whole value of the
    record.
    """
    config = _deadline_run(tmp_path, monkeypatch, rounds=3,
                           deadline={'remaining_wall_s': 600.0})
    _wall_falls_after_a_lap(monkeypatch, config.run_dir, before=1200.0, after=300.0)
    run_from_config(config)

    rows = _events(config.run_dir)
    reached = [row for row in rows if row['event'] == 'loop_wall_deadline_reached']
    assert len(reached) == 1, 'the deadline has a name of its own'
    assert reached[0]['remaining_wall_s'] == 300.0
    assert reached[0]['reserve_wall_s'] == 600.0
    assert reached[0]['round'] == 2, 'the boundary it was read at'
    assert not [row for row in rows if row['event'] == 'loop_stop_policy_closed']
    finished = [row for row in rows if row['event'] == 'loop_finished'][-1]
    assert finished['stopped'] == 'wall_deadline'
    started = [row for row in rows if row['event'] == 'loop_started'][-1]
    assert started['deadline_reserve_wall_s'] == 600.0


def test_a_deadline_that_has_not_arrived_changes_nothing(tmp_path, monkeypatch):
    """The declared rounds still run, and the loop still reports no stop.

    Without this the check is indistinguishable from one that fires always.
    """
    config = _deadline_run(tmp_path, monkeypatch, rounds=2,
                           deadline={'remaining_wall_s': 10.0})
    _wall_falls_after_a_lap(monkeypatch, config.run_dir, before=1200.0, after=900.0)

    loop = run_from_config(config)['loop']
    assert (loop['rounds_run'], loop['stopped']) == (2, '')
    assert not [row for row in _events(config.run_dir)
                if row['event'] == 'loop_wall_deadline_reached']


def test_no_declared_deadline_consults_nothing(tmp_path, monkeypatch):
    """An absent ``loop.deadline`` is every run before this, unchanged.

    The budget is made to look exhausted and the loop runs its rounds anyway,
    because a run that never asked for a deadline must not acquire one.
    """
    config = _deadline_run(tmp_path, monkeypatch, rounds=2)
    _wall_falls_after_a_lap(monkeypatch, config.run_dir, before=1.0, after=1.0)

    loop = run_from_config(config)['loop']
    assert (loop['rounds_run'], loop['stopped']) == (2, '')
    assert RunConfig.load(tmp_path / 'run.json').loop_deadline_reserve_s() is None


def test_an_armed_deadline_with_no_budget_to_read_is_refused_by_name(tmp_path):
    """Silently never firing is the failure the deadline exists to remove."""
    from multivac_rsi.loop_host import wall_deadline_passed
    assert wall_deadline_passed(SimpleNamespace(budget=None), None) is None
    with pytest.raises(ValueError, match='needs a budget to read'):
        wall_deadline_passed(SimpleNamespace(budget=None), 60.0)


@pytest.mark.parametrize('declared', [
    {'remaining_wall_s': -1},
    {'remaining_wall_s': 'soon'},
    {'remaining_wall_s': True},
    {},
    {'remaining_wall_s': 60, 'wall_s': 60},
])
def test_a_deadline_the_loop_cannot_read_is_refused_at_load(tmp_path, monkeypatch, declared):
    with pytest.raises(ValueError):
        launch_config(tmp_path, monkeypatch, {
            'loop': _one_operation_loop(rounds=1, deadline=declared)})


# ----------------------------------------------- the hand-over at finalization

def _setup(*, final_config, best, overrides=None, selected=None, designate=None):
    """A ConfiguredTaskSetup with only the attributes finalization reads."""
    from multivac_rsi.task_setups.configured import ConfiguredTaskSetup

    def designate_unselected(attempt_id):
        if designate is not None:
            return designate(attempt_id)
        broker.selected_attempt_id = attempt_id
        return {'attempt_id': attempt_id, 'selected': True, 'selected_by': 'host_fallback'}

    broker = SimpleNamespace(selected_attempt_id=selected,
                             best_scored_attempt=lambda: best,
                             designate_unselected=designate_unselected,
                             selected_reference_id=None)
    setup = ConfiguredTaskSetup.__new__(ConfiguredTaskSetup)
    setup.plugin = SimpleNamespace(
        selection_free=False,
        final=lambda context, broker: {'ok': True, 'metrics': {'score': 0.84}})
    setup.context = None
    setup.final_config = final_config
    setup.overrides = dict(overrides or {})
    setup.broker = broker
    return setup


def _host(noted):
    return SimpleNamespace(trajectory_journal=lambda: SimpleNamespace(
        append=lambda event, **fields: noted.append((event, fields))))


#: A real epfl6 gate reading, on validation -- the split that picks a candidate
#: and never the one a finished run is scored on.
BEST = {'attempt_id': 'att-89e8f9a1b5', 'score': 1.1656666328980632,
        'metric': 'mean_lut_ratio', 'split': 'validation',
        'scored_attempts': 3, 'completed_attempts': 3}

DEADLINE_REPORT = {'ok': True, 'stop': 'session_end',
                   'loop': {'stopped': 'wall_deadline', 'rounds_run': 1}}


def test_a_deadline_ended_run_hands_over_the_best_measured_candidate(tmp_path):
    """And ``unselected_fallback`` is not what switches it on.

    That override answers a different question -- when the Agent ends without
    selecting, may the Host choose for it? -- and ``none`` is its default
    because choosing the final candidate is the research decision. A
    deadline-ended run is not that case: the platform stopped the research. So
    the run here leaves ``unselected_fallback`` unset, at its default, and the
    hand-over happens because the deadline arrived.
    """
    noted = []
    setup = _setup(final_config={'candidates': ['selected']}, best=BEST)
    report = setup.finalize(_host(noted), None, DEADLINE_REPORT)

    assert report['ok'] is True and report['selected_by'] == 'host_fallback'
    assert report['fallback']['attempt_id'] == 'att-89e8f9a1b5'
    assert report['fallback']['trigger'] == 'loop_wall_deadline'
    assert setup.broker.selected_attempt_id == 'att-89e8f9a1b5'
    # Its own event, so the record distinguishes it from an Agent that stopped
    # without selecting -- which journals ``unselected_fallback_designated``.
    assert [event for event, _ in noted] == ['deadline_handover_designated']
    assert noted[0][1]['gate_score'] == BEST['score']
    assert noted[0][1]['gate_split'] == 'validation'


def test_a_deadline_with_nothing_measured_designates_nothing_and_says_so(tmp_path):
    """The run ends and reports no candidate.

    Designating an unmeasured candidate would attach a selection claim to
    something with no measurement behind it, and the fixed final protocol would
    then report a held-out number for a candidate the gate never admitted -- a
    run that reads exactly like a finished one. It is the same refusal the
    existing fallback already makes for a task with no final protocol.
    """
    noted = []
    setup = _setup(final_config={'candidates': ['selected']}, best=None)
    report = setup.finalize(_host(noted), None, DEADLINE_REPORT)

    assert report['ok'] is False and 'selected_attempt_id' not in report
    assert 'fallback' not in report and 'metrics' not in report
    assert report['reason'] == ('the loop\'s wall deadline ended the run and no '
                                'measured candidate could be handed over')
    assert noted == [('deadline_handover_skipped', {'reason': 'no scored attempt'})]


def test_a_deadline_on_a_task_with_no_final_protocol_hands_over_nothing(tmp_path):
    """The hand-over falls back on *selection*, so it needs a protocol to measure
    with. The deadline does not loosen that."""
    noted = []
    setup = _setup(final_config=None, best=BEST)
    report = setup.finalize(_host(noted), None, DEADLINE_REPORT)

    assert report['ok'] is False and 'fallback' not in report
    assert setup.broker.selected_attempt_id is None
    assert noted == [('deadline_handover_skipped',
                      {'reason': 'task declares no final protocol'})]


def test_a_deadline_ended_run_whose_agent_selected_designates_nothing(tmp_path):
    """A selection stands. The deadline is not a second selection path."""
    noted = []
    designated = []
    setup = _setup(final_config=None, best=BEST, selected='att-chosen',
                   designate=lambda attempt_id: designated.append(attempt_id))
    report = setup.finalize(_host(noted), None, DEADLINE_REPORT)

    assert designated == [] and noted == []
    assert report == {'ok': True, 'metrics': {'score': 0.84}}


def test_an_agent_that_stopped_without_selecting_keeps_its_own_event(tmp_path):
    """The existing trigger is unchanged, including the name on the record."""
    noted = []
    setup = _setup(final_config={'candidates': ['selected']}, best=BEST,
                   overrides={'unselected_fallback': 'best_scored'})
    report = setup.finalize(_host(noted), None, {'ok': False, 'stop': 'transport_error'})

    assert report['ok'] is True and report['selected_by'] == 'host_fallback'
    assert report['fallback']['trigger'] == 'unselected_fallback'
    assert report['fallback']['agent_stop'] == 'transport_error'
    assert [event for event, _ in noted] == ['unselected_fallback_designated']


def test_an_unselected_run_without_the_override_still_hands_over_nothing(tmp_path):
    """No deadline and no override is the platform's default, unchanged."""
    noted = []
    setup = _setup(final_config={'candidates': ['selected']}, best=BEST)
    report = setup.finalize(_host(noted), None, {'ok': False, 'stop': 'transport_error'})

    assert report['ok'] is False and 'fallback' not in report
    assert report['reason'] == 'Agent did not finish and select a completed candidate'
    assert report['best_scored_attempt'] == BEST
    assert noted == []
