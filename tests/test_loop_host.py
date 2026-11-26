"""The configured loop on the main path: scheduled laps, broker-only evaluation.

Three statements are verified here. The empty structure is byte-for-byte the
agent-driven path -- ``multivac_rsi.loop_host`` is not even imported. A non-empty
structure executes through ``multivac_rsi.loop_runner`` before the Agent session,
with its services built from the run's registered resources, and every
evaluation an operation makes -- the unbilled probe included -- goes through
the run's EvalBroker: the probe lands in the level's own receipt tree, billed
as nothing, and a probe volume beyond the built-in level is admitted only by a
declared ``invocation_levels`` row, never by a wider default.
"""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from multivac_rsi.eval_broker import EvalBrokerError
from multivac_rsi.run_config import RunConfig, run_from_config
from test_run_config import setup_config

AGENT_REPORT = {'ok': True, 'stop': 'session_end', 'completed_attempts': 0}

OPS = '''
def mutate(call):
    (call["workspace"] / "cand.txt").write_text("improved", encoding="utf-8")
    return {"candidate": "cand.txt"}


def restage(call):
    """A candidate from a different operation, at a different position.

    What a replaced loop looks like: the structure a layer hands down names
    neither the position nor the operation the configuration declared.
    """
    (call["workspace"] / "other.txt").write_text("replaced", encoding="utf-8")
    return {"candidate": "other.txt"}


def record(call):
    gate = call["inputs"]["gate"]
    return {"verdict": "keep" if gate.get("accepted") else "discard"}


def sweep(call):
    names = []
    for index in range(66):
        name = "cand-%d.txt" % index
        (call["workspace"] / name).write_text(str(index), encoding="utf-8")
        names.append(name)
    out = call["evaluate"](candidates=names, level="probe")
    return {"observation": {"billed": out["billed"],
                            "candidates": len(out["candidates"])}}


def noop(call):
    return {}


def choose(call):
    """Name the attempt the gate billed in the last lap."""
    gate = call["laps"][-1]["carried"]["gate"]
    return {"attempt_id": gate["attempt_id"]}


def abstain(call):
    return {"note": "nothing here is worth finalizing"}


def vary(call):
    """A different candidate each lap: the gate refuses an identical payload."""
    workspace = call["workspace"]
    lap = len(list(workspace.glob("vary-*.txt"))) + 1
    (workspace / ("vary-%d.txt" % lap)).write_text("improved %d" % lap, encoding="utf-8")
    return {"candidate": "vary-%d.txt" % lap}


def boom(call):
    """Raise on the second lap, once the first one has completed."""
    marker = call["workspace"] / "boomed.txt"
    if marker.exists():
        raise RuntimeError("the operation's own message, which the journal may not carry")
    marker.write_text("first lap", encoding="utf-8")
    return {"verdict": "keep"}
'''

#: An unbilled probe allowance wider than the built-in level's 64, declared the
#: only way the broker admits one: as a configured InvocationLevel.
PROBE_LEVEL = {'name': 'probe', 'openness': {'purpose': 'train'},
               'access': {'billed': False, 'max_candidates': 200},
               'receipt_root': 'probe_evaluation'}


def total(positions):
    """A declaration of all six, from the ones a test cares about.

    ``loop.positions`` is total, so a configuration that names only the
    positions it is testing is refused. The reasons here say that this is a
    test rather than pretending to be about an algorithm; a published
    configuration's reasons are about what its algorithm does.
    """
    from multivac_rsi.loop_structure import CYCLE_ORDER, FRAMEWORK_OWNED_POSITION

    rows = dict(positions)
    for position in CYCLE_ORDER:
        if position.value in rows:
            continue
        rows[position.value] = (
            {'framework': 'the harness evaluates the candidate'}
            if position is FRAMEWORK_OWNED_POSITION
            else {'nobody': 'this test schedules nothing here'})
    return rows


def launch_config(tmp_path, monkeypatch, raw_extra):
    path, raw = setup_config(tmp_path)
    (tmp_path / 'package' / 'ops.py').write_text(OPS, encoding='utf-8')
    raw_extra = dict(raw_extra)
    if 'positions' in (raw_extra.get('loop') or {}):
        raw_extra['loop'] = dict(raw_extra['loop'])
        raw_extra['loop']['positions'] = total(raw_extra['loop']['positions'])
    raw.update(raw_extra)
    path.write_text(json.dumps(raw), encoding='utf-8')
    monkeypatch.setattr('multivac_rsi.plugin_reference.metadata.entry_points', lambda: {})
    monkeypatch.setattr('multivac_rsi.run_config.run_agent_process',
                        lambda host, spec: dict(AGENT_REPORT))
    return RunConfig.load(path)


def test_an_empty_structure_keeps_the_agent_driven_path_untouched(tmp_path, monkeypatch):
    """No loop configured: nothing is scheduled, nothing is recorded, and the
    loop host is never even imported -- freedom is the absence of operations."""
    config = launch_config(tmp_path, monkeypatch, {})
    sys.modules.pop('multivac_rsi.loop_host', None)
    report = run_from_config(config)
    assert {key: report.get(key) for key in AGENT_REPORT} == AGENT_REPORT
    assert 'loop' not in report
    assert not (config.run_dir / 'loop').exists()
    assert 'multivac_rsi.loop_host' not in sys.modules


def test_a_declared_structure_executes_through_the_platform_runner(tmp_path, monkeypatch):
    """The scheduled steps run on LoopRunner, the framework-owned evaluation at
    EXPERIMENT goes through the run's broker as a billed gate attempt, and the
    free positions stay the Agent's."""
    config = launch_config(tmp_path, monkeypatch, {'loop': {
        'schema_version': 'multivac_rsi.loop_structure.v1',
        'positions': {
            'change': [{'name': 'mutate', 'plugin': 'mutate = package:ops.py:mutate',
                        'outputs': ['candidate']}],
            'experiment->observe': [{'name': 'record',
                                     'plugin': 'record = package:ops.py:record',
                                     'inputs': ['gate'], 'outputs': ['verdict']}]},
        # 'gate' arrives from outside the scheduled steps: the framework-owned
        # evaluation deposits it between change and experiment->observe.
        'available': ['gate']}})
    report = run_from_config(config)
    assert report['ok'] is True
    loop = report['loop']
    assert loop['rounds_run'] == 1 and loop['stopped'] == ''
    assert loop['resolved_operations'] == ['mutate', 'record']
    assert loop['laps'][0]['steps'] == ['round/1/change/0', 'round/1/experiment->observe/0']
    assert set(loop['laps'][0]['carried']) >= {'candidate', 'gate', 'verdict'}
    # Free is what the declaration said was deliberately empty. EXPERIMENT is
    # not among them any more: the platform does evaluate there, which is what
    # the framework row below is, and calling it free was the overstatement.
    assert loop['free_positions'] == ['observe', 'observe->change',
                                      'change->experiment']
    assert loop['unoccupied']['experiment'] == (
        'the harness evaluates the candidate')
    assert loop['agent_positions'] == [], 'this test declares no agent position'
    rows = [json.loads(line) for line in
            (config.run_dir / 'loop/steps.jsonl').read_text(encoding='utf-8').splitlines()]
    framework = [row for row in rows if row.get('performer') == 'framework']
    assert [row['step'] for row in framework] == ['round/1/experiment/0']
    # Exactly one billed attempt, in the broker's official tree.
    assert len(list((config.run_dir / 'heval/evaluation_runs').iterdir())) == 1
    assert not (config.run_dir / 'heval/probe_evaluation').exists()
    assert (config.run_dir / 'loop/summary.json').is_file()


#: What a layer above hands down at a round boundary: a structure that stages
#: its candidate at OBSERVE_TO_CHANGE under the name ``restage``, where the
#: declared loop stages one at CHANGE under the name ``mutate``. Both differ,
#: because matching either one alone is what the defect below did by accident.
REPLACEMENT = {'schema_version': 'multivac_rsi.loop_structure.v1',
               'positions': {'observe->change': [
                   {'name': 'restage',
                    'plugin': 'restage = package:ops.py:restage',
                    'outputs': ['candidate']}]}}


def test_a_replaced_loop_bills_the_gate_at_its_own_candidate_position(
        tmp_path, monkeypatch):
    """The framework-owned evaluation follows the structure being run.

    A layer above replaces the structure at a round boundary and the runner is
    rebuilt for it. The trigger the host matches each step against has to come
    from that structure too: it was computed once from the *declared* one
    before the round loop, so a replacement billed its gate only if it happened
    to keep both the declared candidate position and the declared operation
    name. In layered2-loop-epfl6-20261109d it kept neither -- round 2's GEPA
    structure walked every one of its positions and produced no submission, no
    object version and no score -- and round 3 only worked because its layer
    reused the name ``evolve`` on a different plugin.

    Two billed attempts and two framework steps are the whole claim: round 1
    from the declaration, round 2 from the replacement.
    """
    config = launch_config(tmp_path, monkeypatch, {'loop': {
        'schema_version': 'multivac_rsi.loop_structure.v1',
        'rounds': 2,
        'positions': {
            'change': [{'name': 'mutate', 'plugin': 'mutate = package:ops.py:mutate',
                        'outputs': ['candidate']}]}}})
    boundaries = []

    def hand_down(host, journal, round_):
        boundaries.append(round_)
        return {'loop': {'loop': REPLACEMENT, 'version': 'gepa-1',
                         'note': 'the layer above swapped the algorithm'}}

    monkeypatch.setattr('multivac_rsi.loop_host.await_the_layer_above', hand_down)
    report = run_from_config(config)
    assert report['ok'] is True
    assert boundaries == [1], 'one boundary, held for the round that finished'
    loop = report['loop']
    assert loop['rounds_run'] == 2 and loop['stopped'] == ''
    assert [row['round'] for row in loop['structure_replacements']] == [2]
    # The last lap ran the replacement, and nothing the configuration declared.
    assert loop['resolved_operations'] == ['restage']
    assert loop['laps'][1]['steps'] == ['round/2/observe->change/0']
    rows = [json.loads(line) for line in
            (config.run_dir / 'loop/steps.jsonl').read_text(encoding='utf-8').splitlines()]
    framework = [row['step'] for row in rows if row.get('performer') == 'framework']
    assert framework == ['round/1/experiment/0', 'round/2/experiment/0'], (
        'the replacement round billed no gate, so its work bought nothing')
    assert len(list((config.run_dir / 'heval/evaluation_runs').iterdir())) == 2


def test_loop_rounds_are_declared_with_the_loop_and_survive_the_round_trip(tmp_path):
    path, raw = setup_config(tmp_path)
    raw['loop'] = {'schema_version': 'multivac_rsi.loop_structure.v1',
                   'rounds': 3,
                   'positions': total({'change': [
                       {'name': 'noop',
                        'plugin': 'noop = package:ops.py:noop'}]})}
    path.write_text(json.dumps(raw), encoding='utf-8')
    config = RunConfig.load(path)
    assert config.loop_rounds() == 3
    assert 'rounds' not in config.loop_structure().to_dict()
    path.write_text(json.dumps(config.to_dict()), encoding='utf-8')
    assert RunConfig.load(path).loop_rounds() == 3
    raw['loop']['rounds'] = 0
    path.write_text(json.dumps(raw), encoding='utf-8')
    with pytest.raises(ValueError, match='loop.rounds'):
        RunConfig.load(path)
    # "until_stop" is the one non-number: None, so no caller can add 1 to it
    # and run a lap the policy did not ask for. Unset is still 1, which is why
    # None cannot be mistaken for "rounds was not declared".
    raw['loop']['rounds'] = 'until_stop'
    path.write_text(json.dumps(raw), encoding='utf-8')
    config = RunConfig.load(path)
    assert config.loop_rounds() is None
    path.write_text(json.dumps(config.to_dict()), encoding='utf-8')
    assert RunConfig.load(path).loop_rounds() is None
    raw['loop']['rounds'] = 'until_it_feels_right'
    path.write_text(json.dumps(raw), encoding='utf-8')
    with pytest.raises(ValueError, match='positive integer or "until_stop"'):
        RunConfig.load(path)
    # An absence and a declaration must not store the same way. `rounds: 1` is
    # the default said out loud, and writing the key only when it differed from
    # 1 erased exactly that statement -- the frozen config came back with no
    # `rounds`, which is what an unset `rounds` stores, so a reader could not
    # tell a run that chose one lap from one that never said.
    raw['loop']['rounds'] = 1
    path.write_text(json.dumps(raw), encoding='utf-8')
    config = RunConfig.load(path)
    assert config.loop_rounds() == 1
    assert config.to_dict()['loop']['rounds'] == 1, 'the declaration survives'
    raw['loop'].pop('rounds')
    path.write_text(json.dumps(raw), encoding='utf-8')
    unsaid = RunConfig.load(path)
    assert unsaid.loop_rounds() == 1, 'unset is still one lap'
    assert 'rounds' not in unsaid.to_dict()['loop'], (
        'an absence stays an absence; storing it as a choice is the same '
        'collapse from the other side')


AGENT_POSITION = {'name': 'hunch', 'performer': 'agent', 'outputs': ['hunch'],
                  'options': {'asks': 'how many lines of the solver look wrong?',
                              'metric': 'lines'}}


def agent_loop(tmp_path, monkeypatch, said):
    """A loop whose OBSERVE is declared the Agent's, with a driver that says *said*.

    Pinned to the path an Agent step takes when the loop is given no live
    session: since mixed mode, ``run_from_config`` hands such a loop's Agent
    steps to the run's Agent session (tests/test_loop_session.py), and the desk
    answered by ``loop.driver`` is what ``run_configured_loop`` does without one.
    """
    monkeypatch.setattr('multivac_rsi.run_config.RunConfig.loop_hosts_agent_positions',
                        lambda self: False)
    monkeypatch.setattr('multivac_rsi.loop_host._model_handle',
                        lambda host, declared=None: SimpleNamespace(
                            complete=lambda prompt, max_tokens=None: said))
    return launch_config(tmp_path, monkeypatch, {'loop': {
        'schema_version': 'multivac_rsi.loop_structure.v1',
        'positions': {
            'observe': [dict(AGENT_POSITION)],
            'change': [{'name': 'mutate', 'plugin': 'mutate = package:ops.py:mutate',
                        'outputs': ['candidate']}]}}})


def desk_files(run_dir):
    folders = sorted((run_dir / 'loop/desk').iterdir())
    assert len(folders) == 1, [p.name for p in folders]
    return {path.name: json.loads(path.read_text(encoding='utf-8'))
            for path in folders[0].iterdir()}


def test_a_position_declared_the_agents_is_answered_by_the_loops_own_driver(
        tmp_path, monkeypatch):
    """The Agent-declared position is executed, not recorded as skipped.

    The laps run before the run's Agent session exists, which is why
    ``loop.driver`` exists: the model a loop calls is the loop's own. So the
    request goes on a desk under the run and that driver answers it, and the
    answer fills the position's one declared output.
    """
    config = agent_loop(tmp_path, monkeypatch, '0.42')
    report = run_from_config(config)
    assert report['ok'] is True
    lap = report['loop']['laps'][0]
    assert lap['steps'] == ['round/1/observe/0', 'round/1/change/0']
    assert 'hunch' in lap['carried']
    files = desk_files(config.run_dir)
    assert files['request.json']['performer'] == 'agent'
    assert files['request.json']['asks'] == 'how many lines of the solver look wrong?'
    assert files['result.json']['value'] == 0.42
    assert files['result.json']['reported_by'] == 'loop.driver', (
        'the desk has to say which party answered: the loop driver and the run'
        " Agent session are different, and the session does not exist yet")
    assert files['outcome.json']['outcome'] == 'returned'
    rows = [json.loads(line) for line in
            (config.run_dir / 'loop/steps.jsonl').read_text(encoding='utf-8').splitlines()]
    agent = [row for row in rows if row.get('performer') == 'agent']
    assert [row['step'] for row in agent] == ['round/1/observe/0']
    assert agent[0]['performed'] is True


HUMAN_POSITION = {'name': 'measure', 'performer': 'human', 'outputs': ['hunch'],
                  'options': {'asks': 'how long does one real deployment take?',
                              'metric': 'hours'}}


def test_a_position_declared_a_persons_is_not_answered_by_the_loops_model(
        tmp_path, monkeypatch):
    """The desk's one answerer is a model, so it answers only the Agent's.

    ``execute_outside_step`` calls ``answer`` for every outside performer, and
    the host passed the driver answerer unconditionally -- so a
    ``performer: "human"`` position was answered by the loop's own model within
    milliseconds, the person was never asked, and the desk's deadline and
    ``unreturned`` policy never fired because nothing was ever outstanding.
    ``Performer.HUMAN`` was not dead, it was impersonated.

    The deadline here also proves the second half: the request carries the
    run's own ``OutsidePolicy``, which the host path passed nothing for, so
    every request took the module default of a day whatever the run said.
    """
    from multivac_rsi.human_step import OutsidePolicy

    monkeypatch.setattr('multivac_rsi.loop_host.outside_policy',
                        lambda host: OutsidePolicy(deadline_s=0.05))
    # A driver that *would* answer, so that what is asserted below is the
    # impersonation itself and not the absence of a model: without the guard
    # this reports 7.0 for the person, as 'loop.driver'.
    monkeypatch.setattr('multivac_rsi.loop_host._model_handle',
                        lambda host, declared=None: SimpleNamespace(
                            complete=lambda prompt, max_tokens=None: '7'))
    config = launch_config(tmp_path, monkeypatch, {'loop': {
        'schema_version': 'multivac_rsi.loop_structure.v1',
        'positions': {
            'observe': [dict(HUMAN_POSITION)],
            'change': [{'name': 'mutate', 'plugin': 'mutate = package:ops.py:mutate',
                        'outputs': ['candidate']}]}}})
    report = run_from_config(config)
    assert report['ok'] is True
    files = desk_files(config.run_dir)
    assert files['request.json']['performer'] == 'human'
    assert 'result.json' not in files, (
        "the loop's model answered a position declared a person's")
    assert files['request.json']['deadline_s'] == 0.05, (
        "the request took the module default instead of the run's own policy")
    assert files['outcome.json']['outcome'] == 'unreturned'
    lap = report['loop']['laps'][0]
    assert 'hunch' not in lap['carried'], 'an unanswered position fills nothing'
    rows = [json.loads(line) for line in
            (config.run_dir / 'loop/steps.jsonl').read_text(encoding='utf-8').splitlines()]
    human = [row for row in rows if row.get('performer') == 'human']
    assert [row['step'] for row in human] == ['round/1/observe/0']
    assert human[0]['performed'] is False


def test_the_outside_step_policy_comes_from_the_runs_own_authority():
    """One place states it, and it is the run's frozen spec -- not this caller."""
    from multivac_rsi.human_step import DEFAULT_DEADLINE_S, OutsidePolicy
    from multivac_rsi.loop_host import outside_policy

    assert outside_policy(SimpleNamespace()) == OutsidePolicy()
    said_nothing = SimpleNamespace(task=SimpleNamespace(extra={}))
    assert outside_policy(said_nothing).deadline_s == DEFAULT_DEADLINE_S
    held = SimpleNamespace(task=SimpleNamespace(
        extra={'outside_step': {'deadline_s': 90.0, 'unreturned': 'stop'}}))
    policy = outside_policy(held)
    assert policy.deadline_s == 90.0 and policy.unreturned.value == 'stop'


def test_a_driver_that_answers_in_prose_declines_rather_than_inventing_a_number(
        tmp_path, monkeypatch):
    """A desk result is a number somebody reported, so prose is a decline.

    Reading a figure out of a sentence would put a number on the record that
    nothing reported it. The note keeps what the driver did say.
    """
    config = agent_loop(tmp_path, monkeypatch, 'several, perhaps 3 or 4 of them')
    report = run_from_config(config)
    assert report['ok'] is True
    lap = report['loop']['laps'][0]
    assert 'hunch' not in lap['carried'], 'a declined position fills nothing'
    files = desk_files(config.run_dir)
    assert files['result.json']['declined'] is True
    assert 'value' not in files['result.json']
    assert 'perhaps 3 or 4' in files['result.json']['note']
    rows = [json.loads(line) for line in
            (config.run_dir / 'loop/steps.jsonl').read_text(encoding='utf-8').splitlines()]
    agent = [row for row in rows if row.get('performer') == 'agent']
    assert agent[0]['performed'] is False and agent[0]['note'] == 'declined'


def selecting_loop(tmp_path, monkeypatch, selection):
    return launch_config(tmp_path, monkeypatch, {'loop': {
        'schema_version': 'multivac_rsi.loop_structure.v1',
        'selection': selection,
        'positions': {
            'change': [{'name': 'mutate', 'plugin': 'mutate = package:ops.py:mutate',
                        'outputs': ['candidate']}],
            'experiment->observe': [{'name': 'record',
                                     'plugin': 'record = package:ops.py:record',
                                     'inputs': ['gate'], 'outputs': ['verdict']}]},
        'available': ['gate']}})


def test_an_undeclared_selection_reads_back_as_nothing_said(tmp_path):
    """Who selects comes from the declaration or from nowhere.

    This answered ``{"performer": "agent"}`` for a missing key, which put a
    positive claim where nothing had been said -- and ``perform_selection``
    then journalled it as ``loop_selection_declared``, so the record asserted a
    choice nobody made. The three forms each read back as themselves, and an
    absence reads back as an absence; what an undeclared selection *does* is
    the host's to say, and it still leaves the choice with the Agent.
    """
    path, raw = setup_config(tmp_path)
    raw['loop'] = {'schema_version': 'multivac_rsi.loop_structure.v1',
                   'positions': total({'change': [
                       {'name': 'noop', 'plugin': 'noop = package:ops.py:noop'}]})}
    path.write_text(json.dumps(raw), encoding='utf-8')
    assert RunConfig.load(path).loop_selection() == {}
    # The structural zero: no one chooses, and why. A reason is required,
    # because an empty one is the silence the form exists to break.
    raw['loop']['selection'] = {'nobody': 'an upper layer reports the stack'}
    path.write_text(json.dumps(raw), encoding='utf-8')
    config = RunConfig.load(path)
    assert config.loop_selection() == {'nobody': 'an upper layer reports the stack'}
    path.write_text(json.dumps(config.to_dict()), encoding='utf-8')
    assert RunConfig.load(path).loop_selection() == {
        'nobody': 'an upper layer reports the stack'}
    for bad in ({}, {'nobody': ''}, {'nobody': '   '}):
        raw['loop']['selection'] = bad
        path.write_text(json.dumps(raw), encoding='utf-8')
        with pytest.raises(ValueError, match='loop.selection'):
            RunConfig.load(path)
    raw['loop']['selection'] = {'performer': 'agent'}
    path.write_text(json.dumps(raw), encoding='utf-8')
    config = RunConfig.load(path)
    assert config.loop_selection() == {'performer': 'agent'}
    assert 'selection' not in config.loop_structure().to_dict()
    path.write_text(json.dumps(config.to_dict()), encoding='utf-8')
    assert RunConfig.load(path).loop_selection() == {'performer': 'agent'}
    # Which rule refuses which shape, since two of them can: Operation's own
    # check fires first for a non-plugin performer that names a plugin anyway.
    for bad, message in ((
            {'performer': 'human'}, 'must be'),
            ({'name': 'pick', 'performer': 'human'}, 'desk'),
            ({'name': 'pick', 'performer': 'human',
              'plugin': 'pick = package:ops.py:choose'}, 'names no plugin'),
            ({'name': 'pick'}, 'not both and not neither'),
            ({'plugin': 'pick = package:ops.py:choose'}, 'needs a name')):
        raw['loop']['selection'] = bad
        path.write_text(json.dumps(raw), encoding='utf-8')
        with pytest.raises(ValueError, match=message):
            RunConfig.load(path)


def test_the_host_records_an_undeclared_selection_as_undeclared(tmp_path, monkeypatch):
    """Same behaviour as today, and the record no longer calls it a decision.

    The laps run, nobody is asked to choose, and the Agent session that follows
    still finalizes. What changed is the row: ``loop_selection_undeclared``
    rather than ``loop_selection_declared``, and ``declared: False`` in the
    report, so a reader can tell a default from a choice. A declared
    ``{"performer": "agent"}`` is the same behaviour with ``declared: True``.
    """
    config = launch_config(tmp_path, monkeypatch, {'loop': {
        'schema_version': 'multivac_rsi.loop_structure.v1',
        'positions': {
            'change': [{'name': 'mutate', 'plugin': 'mutate = package:ops.py:mutate',
                        'outputs': ['candidate']}]}}})
    report = run_from_config(config)
    assert report['ok'] is True
    assert report['loop']['selection'] == {'performer': 'agent', 'declared': False,
                                           'selected': False}
    events = [json.loads(line)['event'] for line in
              (config.run_dir / 'monitor_trajectory.jsonl')
              .read_text(encoding='utf-8').splitlines()]
    assert 'loop_selection_undeclared' in events
    assert 'loop_selection_declared' not in events, (
        'nothing was declared, so the record must not say one was')
    assert not (config.run_dir / 'heval/candidate_selection.json').exists()


def test_a_selection_of_nobody_selects_nothing_and_says_why(tmp_path, monkeypatch):
    """The structural zero runs the laps and never calls request_final.

    Not the same as a chooser that abstains: declining is something an
    operation discovers in a lap, ``nobody`` is something the configuration
    knew before the first one, and only the second can be read off the run
    without executing it.
    """
    config = selecting_loop(tmp_path, monkeypatch,
                            {'nobody': 'an upper layer reports the stack'})
    report = run_from_config(config)
    assert report['ok'] is True
    assert report['loop']['selection'] == {
        'performer': 'nobody', 'declared': True, 'selected': False,
        'reason': 'an upper layer reports the stack'}
    assert not (config.run_dir / 'heval/candidate_selection.json').exists()
    events = [json.loads(line)['event'] for line in
              (config.run_dir / 'monitor_trajectory.jsonl')
              .read_text(encoding='utf-8').splitlines()]
    assert 'loop_selection_nobody' in events
    assert 'loop_selection_declared' not in events
    assert 'agent_session_cannot_spend' not in events, (
        'nothing was selected, so the Agent session is not read-only'
    )


def test_a_declared_selection_chooses_and_the_host_makes_the_call(tmp_path, monkeypatch):
    """The operation names an attempt; request_final is the platform's to call.

    Selecting ends research for good, so the one irreversible action in a run
    does not belong to an operation that could take it unseen. What the loop
    chose, and that the Agent session which follows can no longer spend, are
    both on the record.
    """
    config = selecting_loop(tmp_path, monkeypatch,
                            {'name': 'pick', 'plugin': 'pick = package:ops.py:choose'})
    report = run_from_config(config)
    assert report['ok'] is True
    selection = report['loop']['selection']
    assert selection['selected'] is True and selection['operation'] == 'pick'
    assert selection['attempt_id'] and selection['answer']['selected'] is True
    chosen = json.loads((config.run_dir / 'heval/candidate_selection.json')
                        .read_text(encoding='utf-8'))
    assert chosen == {'attempt_id': selection['attempt_id'], 'kind': 'code',
                      'selected': True}
    events = [json.loads(line)['event'] for line in
              (config.run_dir / 'monitor_trajectory.jsonl')
              .read_text(encoding='utf-8').splitlines()]
    assert 'loop_selection_declared' in events and 'loop_selection_made' in events
    assert 'agent_session_cannot_spend' in events, (
        'the Agent session becoming read-only is a consequence of this choice and'
        ' is recorded rather than left to be discovered')
    assert json.loads((config.run_dir / 'loop/summary.json')
                      .read_text(encoding='utf-8'))['selection']['selected'] is True


def test_a_loop_an_operation_broke_still_says_so_and_still_selects(tmp_path, monkeypatch):
    """Two rounds, and the second round's operation raises.

    Nothing came out of this: no selection, no ``loop/summary.json`` and no
    ``loop_finished`` row. A run was left with its completed round in
    ``loop/laps.jsonl``, nothing anywhere saying the loop had ended or why, and
    that round never offered to the declared selection -- which is the one
    thing the round was for.

    The run still fails. What is being fixed is what it leaves behind, not
    whether an operation that raises ends it.
    """
    config = launch_config(tmp_path, monkeypatch, {'loop': {
        'schema_version': 'multivac_rsi.loop_structure.v1',
        'rounds': 2,
        'selection': {'name': 'pick', 'plugin': 'pick = package:ops.py:choose'},
        'positions': {
            # A new candidate each lap: an identical payload is refused by the
            # anti-cheat before the lap reaches the step this test is about.
            'change': [{'name': 'mutate', 'plugin': 'mutate = package:ops.py:vary',
                        'outputs': ['candidate']}],
            'experiment->observe': [{'name': 'blow', 'plugin': 'blow = package:ops.py:boom',
                                     'inputs': ['gate'], 'outputs': ['verdict']}]},
        'available': ['gate']}})
    raised = report = None
    try:
        report = run_from_config(config)
    except Exception as error:  # noqa: BLE001 - the run's own failure, not this test's subject
        raised = error
    assert raised is not None or report.get('ok') is False, 'the run still fails'

    summary = json.loads((config.run_dir / 'loop/summary.json').read_text(encoding='utf-8'))
    assert summary['rounds_run'] == 1, 'the completed round is in the summary'
    assert summary['stopped'] == 'operation_failed'
    assert summary['failure'] == {'stage': 'lap', 'round': 2,
                                  'step': 'round/2/experiment->observe/0',
                                  'operation': 'blow', 'error_type': 'RuntimeError'}
    # And the round that completed is what the declared selection chose from.
    assert summary['selection']['selected'] is True
    assert summary['selection']['attempt_id']
    assert len(summary['laps']) == 1

    rows = [json.loads(line) for line in (config.run_dir / 'monitor_trajectory.jsonl')
            .read_text(encoding='utf-8').splitlines()]
    assert 'loop_finished' in [row['event'] for row in rows]
    failed = [row for row in rows if row['event'] == 'loop_operation_failed']
    assert len(failed) == 1 and failed[0]['operation'] == 'blow'
    assert failed[0]['error_type'] == 'RuntimeError' and failed[0]['round'] == 2
    assert "the operation's own message" not in json.dumps(failed[0]), (
        "an operation is a plugin and its exception text is not known to be free of gold or "
        "secrets, so this row carries the type, the round and the operation; the text reaches "
        "the record through the run's own failure row, which names where it was raised")


def test_a_selection_that_names_nothing_leaves_the_choice_where_it_was(
        tmp_path, monkeypatch):
    """Declining is not selecting: research stays open and the Agent still chooses."""
    config = selecting_loop(tmp_path, monkeypatch,
                            {'name': 'pick', 'plugin': 'pick = package:ops.py:abstain'})
    report = run_from_config(config)
    assert report['ok'] is True
    selection = report['loop']['selection']
    assert selection['selected'] is False
    assert selection['note'] == 'nothing here is worth finalizing'
    assert not (config.run_dir / 'heval/candidate_selection.json').exists()
    events = [json.loads(line)['event'] for line in
              (config.run_dir / 'monitor_trajectory.jsonl')
              .read_text(encoding='utf-8').splitlines()]
    assert 'loop_selection_declined' in events
    assert 'agent_session_cannot_spend' not in events


def test_until_stop_is_refused_when_no_policy_can_end_the_research(tmp_path, monkeypatch):
    """A loop asking the stop policy needs one that closes by itself.

    ``agent_decides`` is the default policy and answers "keep going" forever, so
    a round loop driven by it would not stop. The refusal happens before the
    first lap: discovering it afterwards costs the whole budget, which is the
    shape of failure this stage exists to remove.
    """
    config = launch_config(tmp_path, monkeypatch, {'loop': {
        'schema_version': 'multivac_rsi.loop_structure.v1',
        'rounds': 'until_stop',
        'positions': {'change': [{'name': 'mutate',
                                  'plugin': 'mutate = package:ops.py:mutate',
                                  'outputs': ['candidate']}]}}})
    with pytest.raises(ValueError, match='agent_decides never closes it'):
        run_from_config(config)


def test_the_broker_answers_when_research_is_closed(tmp_path):
    """``research_closed`` is the submit cap asked before the work, not after.

    One method, so a lap the loop runs and a submit the Agent makes cannot
    disagree about whether research is over.
    """
    from multivac_rsi.adapters import ArtifactStoreAdapter, EvaluationReceipt
    from multivac_rsi.artifacts import ArtifactStore
    from multivac_rsi.eval_broker import EvalBroker
    from multivac_rsi.iteration_stop import IterationStop

    class Evaluator:
        def prepare(self, target, *, run_dir):
            return run_dir

        def score(self, value, target, *, run_dir):
            return EvaluationReceipt(
                'user-eval', 'protocol-v1',
                target['execution_context']['candidate_sha256'],
                {'score': float(Path(value).read_text())})

        def project_feedback(self, receipt, *, policy):
            return {'metrics': dict(receipt.metrics)}

    def broker_with(stop, where):
        return EvalBroker.open(
            None, workroot=tmp_path / where / 'work', run_dir=tmp_path / where / 'eval',
            evaluation_adapter=Evaluator(),
            evaluation_target={'candidate_kind': 'code', 'metrics': [{'id': 'score'}]},
            artifact_adapter=ArtifactStoreAdapter(ArtifactStore(tmp_path / where / 'store')),
            iteration_stop=stop)

    # agent_decides closes nothing, which is why loop_host refuses it above.
    assert broker_with(IterationStop(), 'open').research_closed() is None

    capped = broker_with(IterationStop(mode='attempts', min_attempts=1, max_attempts=1), 'capped')
    assert capped.research_closed() is None, 'no attempt has been made yet'
    (capped.workroot / 'solver.txt').write_text('0.5', encoding='utf-8')
    capped.submit_attempt({'kind': 'code', 'path': 'solver.txt'})
    assert capped.research_closed() == 'evaluation attempt limit reached (1)'

    spent = broker_with(IterationStop(mode='wall_time', wall_s=1), 'spent')
    assert spent.research_closed() is None
    # shift_start counts a phase as already elapsed, so a positive offset is
    # what makes this session look older than its wall-time cap.
    spent.shift_start(2.0)
    assert spent.research_closed() == 'iteration wall-time limit reached (1s)'


@pytest.mark.parametrize('extra,message', [
    ({'inputs': 1}, "platform's own call keys"),
    ({'evaluate': 1}, 'may not replace the platform'),
])
def test_run_services_may_not_take_reserved_keys_or_replace_the_broker(
        tmp_path, monkeypatch, extra, message):
    """A service named like a reserved call key would shadow the hand-over, and
    a substitute 'evaluate' would be the evaluator bypass this wiring ends."""
    from multivac_rsi.task_setup import DefaultTaskSetup

    class Setup(DefaultTaskSetup):
        def loop_services(self, host):
            return dict(extra)

    config = launch_config(tmp_path, monkeypatch, {
        'task_setup': {'plugin': 'loop-services', 'options': {}},
        'loop': {'schema_version': 'multivac_rsi.loop_structure.v1',
                 'positions': {'change': [{'name': 'noop',
                                           'plugin': 'noop = package:ops.py:noop'}]}}})
    entry = SimpleNamespace(name='loop-services', load=lambda: Setup)
    monkeypatch.setattr('multivac_rsi.plugin_reference.metadata.entry_points',
                        lambda: {'multivac_rsi.task_setups': [entry]})
    with pytest.raises(ValueError, match=message):
        run_from_config(config)


def probe_loop():
    return {'schema_version': 'multivac_rsi.loop_structure.v1',
            'positions': {'observe': [{'name': 'sweep',
                                       'plugin': 'sweep = package:ops.py:sweep',
                                       'outputs': ['observation']}]}}


def test_probe_calls_go_through_the_broker_and_bill_nothing(tmp_path, monkeypatch):
    """A declared probe level admits 66 candidates in one unbilled call, the
    call is on the broker's record in the level's own receipt tree, and the
    billed history stays empty."""
    config = launch_config(tmp_path, monkeypatch,
                           {'invocation_levels': [PROBE_LEVEL], 'loop': probe_loop()})
    report = run_from_config(config)
    assert report['ok'] is True
    assert report['loop']['laps'][0]['steps'] == ['round/1/observe/0']
    log = config.run_dir / 'heval/probe_evaluation/calls.jsonl'
    rows = [json.loads(line) for line in log.read_text(encoding='utf-8').splitlines()]
    assert len(rows) == 1
    assert rows[0]['billed'] is False and rows[0]['level'] == 'probe'
    assert len(rows[0]['candidates']) == 66
    # Unbilled means unbilled: no attempt entered the official history.
    assert not (config.run_dir / 'heval/evaluation_runs').exists()
    assert not (config.run_dir / 'heval/attempt_claims').exists()


def test_without_a_declared_level_the_probe_is_refused_not_bypassed(tmp_path, monkeypatch):
    """The built-in probe level is not performed by a session that did not
    declare one, so the operation's probe is a refusal on the record rather
    than a quiet host-side evaluation."""
    config = launch_config(tmp_path, monkeypatch, {'loop': probe_loop()})
    with pytest.raises(EvalBrokerError, match="this session performs the 'gate' level"):
        run_from_config(config)
    assert not (config.run_dir / 'heval/probe_evaluation').exists()


@pytest.mark.parametrize('profiles,message', [
    ((('gate.json', 'gate'), ('train.json', 'train')), 'not the one this session evaluates'),
    ((('gate.json', 'gate'), ('second.json', 'gate')), 'declares none'),
])
def test_a_probe_level_binds_only_to_the_training_profile(tmp_path, monkeypatch,
                                                          profiles, message):
    """resolve_probe_profile's rule holds on the main path: an unbilled level
    bound to a package whose probe-able profile is not the evaluated one -- or
    which declares no training profile at all -- is refused before the run
    spends anything."""
    config = launch_config(tmp_path, monkeypatch,
                           {'invocation_levels': [PROBE_LEVEL], 'loop': probe_loop()})
    package = tmp_path / 'package'
    rels = []
    for name, purpose in profiles:
        (package / name).write_text(json.dumps(
            {'benchmark_key': name.split('.')[0], 'purpose': purpose}), encoding='utf-8')
        rels.append(name)
    manifest = json.loads((package / 'manifest.json').read_text(encoding='utf-8'))
    manifest['eval_profiles'] = rels
    # With profiles declared the backend name no longer falls back to the
    # evaluation config's adapter, so the package has to say it.
    manifest['score_backend'] = 'command'
    (package / 'manifest.json').write_text(json.dumps(manifest), encoding='utf-8')
    with pytest.raises(ValueError, match=message):
        run_from_config(config)


# ------------------------------------------------ the loop's other wiring site


def test_the_worker_transport_runs_the_laps_once_the_lease_is_ready(tmp_path, monkeypatch):
    """``run_from_config`` wires the loop at two places and this is the other
    one: a ``compute_worker`` run executes its laps inside ``on_ready`` --
    evaluation bound and the lease held -- and therefore before the Agent
    session is handed the worker, not after it."""
    from test_run_config import worker_settings

    path, raw = setup_config(tmp_path)
    (tmp_path / 'package' / 'ops.py').write_text(OPS, encoding='utf-8')
    raw['agent'].update(transport='compute_worker', worker=worker_settings())
    raw['loop'] = {'schema_version': 'multivac_rsi.loop_structure.v1',
                   'positions': total({'change': [
                       {'name': 'mutate',
                        'plugin': 'mutate = package:ops.py:mutate',
                        'outputs': ['candidate']}]})}
    path.write_text(json.dumps(raw), encoding='utf-8')
    monkeypatch.setattr('multivac_rsi.plugin_reference.metadata.entry_points', lambda: {})
    config = RunConfig.load(path)
    seen = {}

    def launch(host, spec, worker, *, stage_dir, on_ready, finalize_context=None):
        # Nothing has been scheduled before the lease is ready, and everything
        # has been by the time the worker is handed over.
        assert not (config.run_dir / 'loop').exists()
        on_ready(host.host_compute(), 'lease-loop')
        seen['summary'] = json.loads(
            (config.run_dir / 'loop/summary.json').read_text(encoding='utf-8'))
        return {'ok': True, 'stop': 'agent'}

    monkeypatch.setattr('multivac_rsi.agent_worker.run_configured_worker', launch)
    report = run_from_config(config)
    assert report['loop']['rounds_run'] == 1
    assert seen['summary']['rounds_run'] == 1
    assert seen['summary']['resolved_operations'] == ['mutate']
    rows = [json.loads(line) for line in
            (config.run_dir / 'loop/steps.jsonl').read_text(encoding='utf-8').splitlines()]
    assert [row['step'] for row in rows if row.get('performer') == 'framework'] == [
        'round/1/experiment/0']
    assert len(list((config.run_dir / 'heval/evaluation_runs').iterdir())) == 1


def test_a_configured_loop_refuses_to_resume_rather_than_replay_billed_laps(
        tmp_path, monkeypatch):
    """The laps have billed and recorded. Replaying them against a restored
    session would bill every one of them a second time, so a run with a
    configured structure is refused a continuation instead."""
    from dataclasses import replace

    from multivac_rsi.loop_structure import parse_declared_loop
    from test_run_resume import frozen

    config, resume = frozen(tmp_path, monkeypatch)
    # config.check() resolves the declared operations before the continuation
    # is judged, so the package has to hold the module they name.
    (tmp_path / 'package' / 'ops.py').write_text(OPS, encoding='utf-8')
    structure = parse_declared_loop(
        {'schema_version': 'multivac_rsi.loop_structure.v1',
         'positions': total({'change': [
             {'name': 'noop', 'plugin': 'noop = package:ops.py:noop'}]})})
    config = replace(config, loop=structure.to_dict())
    (config.run_dir / 'control/run_config.json').write_text(
        json.dumps(config.to_dict()), encoding='utf-8')
    with pytest.raises(ValueError, match='not resumable'):
        run_from_config(config, resume=resume)


def test_a_worker_bound_evaluator_takes_its_levels_in_the_setup_not_the_run(
        tmp_path, monkeypatch):
    """A task setup that binds evaluation itself owns the level list: the run
    configuration declaring one beside it would be two sources for a single
    statement, with only one of them reaching the evaluator."""
    from multivac_rsi.task_setup import DefaultTaskSetup

    class Setup(DefaultTaskSetup):
        evaluation_binding = 'worker_ready'

    config = launch_config(tmp_path, monkeypatch, {
        'task_setup': {'plugin': 'worker-bound', 'options': {}},
        'invocation_levels': [PROBE_LEVEL], 'loop': probe_loop()})
    entry = SimpleNamespace(name='worker-bound', load=lambda: Setup)
    monkeypatch.setattr('multivac_rsi.plugin_reference.metadata.entry_points',
                        lambda: {'multivac_rsi.task_setups': [entry]})
    with pytest.raises(ValueError,
                       match='declare invocation levels in its task_setup options'):
        run_from_config(config)


def test_the_framework_will_not_invent_a_required_submission_field(tmp_path, monkeypatch):
    """A field the task requires of every submission is the operation's to state.

    epfl6 requires ``changed_surface``, and the framework-owned submission
    carried none -- so the first configured-loop run on that task was denied at
    its first evaluation with "missing or invalid required submission field:
    changed_surface". The framework does not know which surface an operation
    changed and must not guess one; it stops and names the repair. A candidate
    may be a mapping, which is where the operation says it.
    """
    config = launch_config(tmp_path, monkeypatch, {'loop': {
        'schema_version': 'multivac_rsi.loop_structure.v1',
        'positions': {'change': [{'name': 'mutate',
                                  'plugin': 'mutate = package:ops.py:mutate',
                                  'outputs': ['candidate']}]}}})
    rules = json.dumps({'required_submission_fields': ['changed_surface']})
    (tmp_path / 'package' / 'monitor_rules.json').write_text(rules, encoding='utf-8')
    manifest_path = tmp_path / 'package' / 'manifest.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    manifest['monitor_rules'] = 'monitor_rules.json'
    manifest_path.write_text(json.dumps(manifest), encoding='utf-8')

    report = run_from_config(RunConfig.load(config.source_path))
    loop = report['loop']
    assert loop['rounds_run'] == 1
    # A refused candidate costs the lap, not the run: the loop reports no stop
    # of its own, and the lap carries the refusal and its reason.
    assert loop['stopped'] == ''
    assert loop['laps'][0]['refused'] is True
    assert 'changed_surface' in loop['laps'][0]['stopped']
    assert "return the candidate as a mapping" in loop['laps'][0]['stopped']
    # Nothing was submitted: the refusal is before the evaluator, not after it.
    assert not (Path(config.run_dir) / 'heval/evaluation_runs').exists() or \
        list((Path(config.run_dir) / 'heval/evaluation_runs').iterdir()) == []


def test_a_candidate_mapping_carries_the_surface_to_the_submission(tmp_path, monkeypatch):
    """With the surface stated, the same lap submits and completes."""
    ops = OPS + '''

def mutate_stating_surface(call):
    (call["workspace"] / "cand.txt").write_text("improved", encoding="utf-8")
    return {"candidate": {"path": "cand.txt", "changed_surface": "solver"}}
'''
    config = launch_config(tmp_path, monkeypatch, {'loop': {
        'schema_version': 'multivac_rsi.loop_structure.v1',
        'positions': {'change': [{'name': 'mutate',
                                  'plugin': 'mutate = package:ops.py:mutate_stating_surface',
                                  'outputs': ['candidate']}]}}})
    (tmp_path / 'package' / 'ops.py').write_text(ops, encoding='utf-8')
    rules = json.dumps({'required_submission_fields': ['changed_surface']})
    (tmp_path / 'package' / 'monitor_rules.json').write_text(rules, encoding='utf-8')
    manifest_path = tmp_path / 'package' / 'manifest.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    manifest['monitor_rules'] = 'monitor_rules.json'
    manifest_path.write_text(json.dumps(manifest), encoding='utf-8')

    report = run_from_config(RunConfig.load(config.source_path))
    assert report['loop']['stopped'] == ''
    assert len(list((Path(config.run_dir) / 'heval/evaluation_runs').iterdir())) == 1


def test_a_candidate_that_says_it_repeats_is_not_submitted(tmp_path, monkeypatch):
    """The platform does not spend a submission its own monitor refuses.

    The anti-cheat rule refuses an identical payload resubmitted. A real
    RSIHub run hit it twice: the model returned round 1's bytes in round 2 even
    after being asked again not to, so the lap ended with
    ``monitor anti-cheat: identical payload resubmitted`` on the record -- which
    reads as an algorithm trying to cheat when what happened is that it ran out
    of new candidates. Those are different facts.

    So the framework reads what the operation said about its own candidate, the
    same way it reads ``changed_surface``, and declines. That is not the
    platform learning an algorithm's vocabulary: the rule being avoided is the
    platform's own.
    """
    ops = OPS + '''

def mutate_repeating(call):
    (call["workspace"] / "cand.txt").write_text("same", encoding="utf-8")
    return {"candidate": {"path": "cand.txt", "repeats_earlier": True}}
'''
    config = launch_config(tmp_path, monkeypatch, {'loop': {
        'schema_version': 'multivac_rsi.loop_structure.v1',
        'positions': {'change': [{'name': 'mutate',
                                  'plugin': 'mutate = package:ops.py:mutate_repeating',
                                  'outputs': ['candidate']}]}}})
    (tmp_path / 'package' / 'ops.py').write_text(ops, encoding='utf-8')

    report = run_from_config(RunConfig.load(config.source_path))
    loop = report['loop']
    # A refused candidate costs the lap, not the run: the loop reports no stop
    # of its own, and the lap carries the refusal and its reason.
    assert loop['stopped'] == ''
    assert loop['laps'][0]['refused'] is True
    assert 'repeats a payload this run already submitted' in loop['laps'][0]['stopped']
    assert 'the operation said so itself' in loop['laps'][0]['stopped']
    # Nothing was submitted, so no attempt is on the official record.
    runs = Path(config.run_dir) / 'heval/evaluation_runs'
    assert not runs.exists() or list(runs.iterdir()) == []
    # And the run's journal says which step declined and why.
    journal = [json.loads(line) for line in
               (Path(config.run_dir) / 'monitor_trajectory.jsonl').read_text(
                   encoding='utf-8').splitlines() if line.strip()]
    declined = [row for row in journal if row.get('event') == 'loop_candidate_repeats']
    assert declined and declined[0]['ok'] is False


def test_a_candidate_an_operation_called_unfit_is_not_submitted(tmp_path, monkeypatch):
    """Measuring before the gate is pointless if the gate is billed anyway.

    The epfl6 probe arm did exactly that: ``validate`` measured the candidate
    unbilled and returned ``ok: False`` in all three rounds -- naming
    2.700578034682081, 1.6266044147712286 and 1.5773059818086757 against a
    parent of 1.5773059818086757 -- and all three were billed at the gate
    regardless, because the only reader of ``validation`` was the algorithm's
    own ``gate`` stage, which runs after this position.

    Billing is the framework's act, so declining is too.
    """
    ops = OPS + '''

def mutate_then_judged(call):
    (call["workspace"] / "cand.txt").write_text("staged", encoding="utf-8")
    return {"candidate": {"path": "cand.txt"}}


def validate_refusing(call):
    return {"validation": {"ok": False, "checks": {"non_empty": True},
                           "probe": {"score": 2.700578034682081,
                                     "parent_score": 1.5773059818086757,
                                     "better": False}}}
'''
    config = launch_config(tmp_path, monkeypatch, {'loop': {
        'schema_version': 'multivac_rsi.loop_structure.v1',
        'positions': {
            'change': [{'name': 'mutate',
                        'plugin': 'mutate = package:ops.py:mutate_then_judged',
                        'outputs': ['candidate']}],
            'change->experiment': [
                {'name': 'validate',
                 'plugin': 'validate = package:ops.py:validate_refusing',
                 'inputs': ['candidate'], 'outputs': ['validation']}]}}})
    (tmp_path / 'package' / 'ops.py').write_text(ops, encoding='utf-8')

    report = run_from_config(RunConfig.load(config.source_path))
    loop = report['loop']
    # A refused candidate costs the lap, not the run: the loop reports no stop
    # of its own, and the lap carries the refusal and its reason.
    assert loop['stopped'] == ''
    assert loop['laps'][0]['refused'] is True
    assert 'unfit to submit' in loop['laps'][0]['stopped']
    assert 'the operation said so itself' in loop['laps'][0]['stopped']
    runs = Path(config.run_dir) / 'heval/evaluation_runs'
    assert not runs.exists() or list(runs.iterdir()) == [], 'the gate was billed'
    journal = [json.loads(line) for line in
               (Path(config.run_dir) / 'monitor_trajectory.jsonl').read_text(
                   encoding='utf-8').splitlines() if line.strip()]
    declined = [row for row in journal if row.get('event') == 'loop_candidate_invalid']
    assert declined and declined[0]['ok'] is False
    # The number that decided it is on the record, not just the verdict.
    assert declined[0]['probe']['score'] == 2.700578034682081


def test_a_validation_that_passed_does_not_become_a_refusal(tmp_path, monkeypatch):
    """``ok: True`` is an answer, and so is a validation nobody declared."""
    ops = OPS + '''

def mutate_then_ok(call):
    (call["workspace"] / "cand.txt").write_text("staged", encoding="utf-8")
    return {"candidate": {"path": "cand.txt"}}


def validate_passing(call):
    return {"validation": {"ok": True, "checks": {"non_empty": True}}}
'''
    config = launch_config(tmp_path, monkeypatch, {'loop': {
        'schema_version': 'multivac_rsi.loop_structure.v1',
        'positions': {
            'change': [{'name': 'mutate',
                        'plugin': 'mutate = package:ops.py:mutate_then_ok',
                        'outputs': ['candidate']}],
            'change->experiment': [
                {'name': 'validate',
                 'plugin': 'validate = package:ops.py:validate_passing',
                 'inputs': ['candidate'], 'outputs': ['validation']}]}}})
    (tmp_path / 'package' / 'ops.py').write_text(ops, encoding='utf-8')

    report = run_from_config(RunConfig.load(config.source_path))
    assert 'unfit to submit' not in (report['loop']['stopped'] or '')
    journal = [json.loads(line) for line in
               (Path(config.run_dir) / 'monitor_trajectory.jsonl').read_text(
                   encoding='utf-8').splitlines() if line.strip()]
    assert not [row for row in journal
                if row.get('event') == 'loop_candidate_invalid']


def test_a_candidate_that_does_not_say_so_is_submitted_as_before(tmp_path, monkeypatch):
    """The field is an answer, and its absence must not become a refusal."""
    config = launch_config(tmp_path, monkeypatch, {'loop': {
        'schema_version': 'multivac_rsi.loop_structure.v1',
        'positions': {'change': [{'name': 'mutate',
                                  'plugin': 'mutate = package:ops.py:mutate',
                                  'outputs': ['candidate']}]}}})
    report = run_from_config(RunConfig.load(config.source_path))
    assert report['loop']['stopped'] == ''
    assert len(list((Path(config.run_dir) / 'heval/evaluation_runs').iterdir())) == 1


def test_a_refused_candidate_costs_the_lap_and_the_next_round_still_runs(tmp_path, monkeypatch):
    """A declined candidate must not end the run.

    Refusing to bill one candidate and ending the research are different
    decisions, and until now the loop made the second when an operation asked
    for the first. ac001-val-gepa-20261105a is the case that shows the cost: a
    Pareto search answers a rejected child by selecting a different parent, so
    a run that ends on the first rejection never gets to try. Its author had to
    default that refusal off to keep the run alive, which is the wrong reason
    for a default.
    """
    ops = OPS + '''

def mutate_each_round(call):
    (call["workspace"] / "cand.txt").write_text(
        "candidate for round %d" % call["round"], encoding="utf-8")
    return {"candidate": {"path": "cand.txt", "changed_surface": "solver"}}


def validate_refusing_the_first_round_only(call):
    if call["round"] == 1:
        return {"validation": {"ok": False, "checks": {"non_empty": True}}}
    return {"validation": {"ok": True, "checks": {"non_empty": True}}}
'''
    config = launch_config(tmp_path, monkeypatch, {'loop': {
        'schema_version': 'multivac_rsi.loop_structure.v1',
        'rounds': 2,
        'positions': {
            'change': [{'name': 'mutate',
                        'plugin': 'mutate = package:ops.py:mutate_each_round',
                        'outputs': ['candidate']}],
            'change->experiment': [
                {'name': 'validate',
                 'plugin': 'validate = package:ops.py:validate_refusing_the_first_round_only',
                 'inputs': ['candidate'], 'outputs': ['validation']}]}}})
    (tmp_path / 'package' / 'ops.py').write_text(ops, encoding='utf-8')

    loop = run_from_config(RunConfig.load(config.source_path))['loop']

    # Both rounds ran, and the run reports no stop of its own.
    assert loop['rounds_run'] == 2
    assert loop['stopped'] == ''
    assert loop['laps'][0]['refused'] is True
    assert 'unfit to submit' in loop['laps'][0]['stopped']
    assert loop['laps'][1]['refused'] is False
    assert loop['laps'][1]['stopped'] == ''

    # Exactly one gate was spent: the second round's candidate, not the first.
    runs = Path(config.run_dir) / 'heval/evaluation_runs'
    assert len(list(runs.iterdir())) == 1

    journal = [json.loads(line) for line in
               (Path(config.run_dir) / 'monitor_trajectory.jsonl').read_text(
                   encoding='utf-8').splitlines() if line.strip()]
    refused = [row for row in journal if row.get('event') == 'loop_candidate_refused']
    assert [row['round'] for row in refused] == [1]
    assert 'unfit to submit' in refused[0]['reason']
