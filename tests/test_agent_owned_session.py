from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
import pytest

from multivac_rsi.iteration_stop import IterationStop
from multivac_rsi.runner.own_loop import run_owned_session
from multivac_rsi.runner.main import select_loop_mode


def test_agent_owned_session_uses_only_agent_authored_next_prompt(tmp_path: Path):
    rsi = tmp_path / ".rsi"
    rsi.mkdir()
    prompts: list[str] = []

    class Harness:
        def run_turn(self, prompt, *, session_id):
            prompts.append(prompt)
            if len(prompts) == 1:
                (rsi / "agent_next.json").write_text(
                    json.dumps({"prompt": "agent chose the next experiment"}), encoding="utf-8"
                )
            else:
                (rsi / "agent_next.json").write_text(json.dumps({"stop": True}), encoding="utf-8")
            return SimpleNamespace(status="ok", error=None)

    report = run_owned_session(
        Harness(), prompt="initial goal", workdir=tmp_path, session_id="s1",
        stop=IterationStop.from_mapping({"mode": "agent_decides"}),
    )
    assert report == {"stop": "agent", "turns": 2, "completed_attempts": 0}
    assert prompts == ["initial goal", "agent chose the next experiment"]


def test_a_turn_boundary_is_offered_to_the_session_hook_every_turn(tmp_path: Path):
    """The only moment a snapshot of the engine's trace can be taken safely.

    The engine writes its trace as append-only JSONL while a turn runs, so a
    reader that copies it mid-turn can catch a partly written record. Between
    turns the file is quiet, which is why the hook is called here and not on a
    timer inside the session.
    """
    rsi = tmp_path / ".rsi"
    rsi.mkdir()
    turns, hooked = [], []

    class Harness:
        def run_turn(self, prompt, *, session_id):
            turns.append(prompt)
            # The hook has not run for this turn yet -- it runs after it.
            assert len(hooked) == len(turns) - 1
            payload = {"prompt": "next"} if len(turns) < 3 else {"stop": True}
            (rsi / "agent_next.json").write_text(json.dumps(payload), encoding="utf-8")
            return SimpleNamespace(status="ok", error=None)

    report = run_owned_session(
        Harness(), prompt="initial goal", workdir=tmp_path, session_id="s1",
        stop=IterationStop.from_mapping({"mode": "agent_decides"}),
        after_turn=hooked.append,
    )
    assert report["turns"] == 3
    assert hooked == [1, 2, 3]


def test_a_session_runs_to_its_own_stop_when_the_turn_hook_fails(tmp_path: Path):
    """A hook is for collecting evidence beside the session, never a gate on it."""
    rsi = tmp_path / ".rsi"
    rsi.mkdir()

    class Harness:
        def run_turn(self, prompt, *, session_id):
            (rsi / "agent_next.json").write_text(json.dumps({"stop": True}), encoding="utf-8")
            return SimpleNamespace(status="ok", error=None)

    def hook(turn):
        raise OSError("snapshot could not be written")

    with pytest.raises(OSError):
        run_owned_session(Harness(), prompt="goal", workdir=tmp_path, session_id="s1",
                          stop=IterationStop.from_mapping({"mode": "agent_decides"}),
                          after_turn=hook)
    # So the hook the runner installs swallows its own failures -- see
    # trace_evidence.snapshot_writer, which is what main.py passes here.
    from multivac_rsi.runner.trace_evidence import AgentEvidenceSpec, snapshot_writer
    broken = SimpleNamespace(capabilities=lambda: None,
                             trace_sources=lambda session: 1 / 0)
    spec = AgentEvidenceSpec(native_trace="required", stream_interval_s=1)
    report = run_owned_session(Harness(), prompt="goal", workdir=tmp_path, session_id="s1",
                               stop=IterationStop.from_mapping({"mode": "agent_decides"}),
                               after_turn=snapshot_writer(broken, session_id="s1",
                                                          workdir=tmp_path, spec=spec))
    assert report["stop"] == "agent"


def test_agent_owned_session_enforces_attempt_cap_without_host_continuation(tmp_path: Path):
    rsi = tmp_path / ".rsi"
    rsi.mkdir()
    status = tmp_path / ".rsi_iteration_status.json"
    prompts: list[str] = []

    class Harness:
        def run_turn(self, prompt, *, session_id):
            prompts.append(prompt)
            n = len(prompts)
            status.write_text(json.dumps({"completed_attempts": n, "feedback_read": True,
                                          "selected_attempt_id": "chosen" if n == 2 else None}))
            if n < 3:
                (rsi / "agent_next.json").write_text(
                    json.dumps({"prompt": f"agent step {n + 1}"}), encoding="utf-8"
                )
            return SimpleNamespace(status="ok", error=None)

    report = run_owned_session(
        Harness(), prompt="initial goal", workdir=tmp_path, session_id="s1",
        stop=IterationStop.from_mapping({"mode": "attempts", "min_attempts": 2, "max_attempts": 2}),
    )
    # The cap is what stopped the evaluations; the selection in the same turn is
    # what ends the session, and it is reported as the reason.
    assert report == {"stop": "selected", "turns": 2, "completed_attempts": 2}
    assert prompts == ["initial goal", "agent step 2"]


def test_the_selection_turn_runs_and_then_research_is_over(tmp_path):
    prompts = []
    state = {'completed_attempts': 1, 'feedback_read': True, 'selected_attempt_id': None}
    class Harness:
        def run_turn(self, prompt, *, session_id):
            prompts.append(prompt)
            if len(prompts) == 1:
                return SimpleNamespace(status='ok', messages=[SimpleNamespace(meta={'next_prompt': 'compare candidates and select'})])
            state['selected_attempt_id'] = 'agent-choice'
            return SimpleNamespace(status='ok')
    report = run_owned_session(Harness(), prompt='evaluate my candidate', workdir=tmp_path,
        stop=IterationStop(mode='attempts', min_attempts=1, max_attempts=1), progress_reader=lambda: state)
    # The turn that selects is not cut off by the attempt cap, and the loop
    # stops right after it rather than reporting the cap that happened to coincide.
    assert report == {'stop': 'selected', 'turns': 2, 'completed_attempts': 1}
    assert prompts == ['evaluate my candidate', 'compare candidates and select']


def test_a_session_does_not_continue_after_it_has_chosen(tmp_path):
    """One run selected its candidate and then polled eval.status for ten hours.
    No cap was reached and the Agent kept authoring continuations, so nothing
    ended it; the selection itself has to."""
    prompts = []
    state = {'completed_attempts': 1, 'feedback_read': True, 'selected_attempt_id': None}
    class Harness:
        def run_turn(self, prompt, *, session_id):
            prompts.append(prompt)
            if len(prompts) == 1:
                state['selected_attempt_id'] = 'agent-choice'
            # The Agent would go on asking for another turn for as long as it is given one.
            return SimpleNamespace(status='ok',
                                   messages=[SimpleNamespace(meta={'next_prompt': 'poll eval.status'})])
    report = run_owned_session(Harness(), prompt='select and then wait', workdir=tmp_path,
        stop=IterationStop(mode='agent_decides', min_attempts=1), progress_reader=lambda: state)
    assert report == {'stop': 'selected', 'turns': 1, 'completed_attempts': 1}
    assert prompts == ['select and then wait'], "no turn after the selection"


def test_agent_stop_without_final_selection_is_not_success(tmp_path):
    class Harness:
        def run_turn(self, prompt, *, session_id):
            return SimpleNamespace(status='ok', messages=[SimpleNamespace(meta={'stop': True})])
    report = run_owned_session(Harness(), prompt='goal', workdir=tmp_path,
        stop=IterationStop(mode='agent_decides'),
        progress_reader=lambda: {'completed_attempts': 1, 'feedback_read': True})
    assert report == {'stop': 'selection_missing', 'turns': 1, 'completed_attempts': 1}


def test_attempt_cap_and_selection_do_not_mask_driver_failure(tmp_path):
    class Harness:
        def run_turn(self, prompt, *, session_id):
            return SimpleNamespace(status='error', error='failed request')
    report = run_owned_session(Harness(), prompt='goal', workdir=tmp_path,
        stop=IterationStop(mode='attempts', min_attempts=1, max_attempts=1),
        progress_reader=lambda: {'completed_attempts': 1, 'feedback_read': True, 'selected_attempt_id': 'chosen'})
    assert report['stop'] == 'turn_error'


def test_real_broker_caps_submissions_but_agent_selects_earlier_frozen_candidate(tmp_path):
    from multivac_rsi.adapters import ArtifactStoreAdapter, EvaluationReceipt
    from multivac_rsi.artifacts import ArtifactStore
    from multivac_rsi.eval_broker import EvalBroker, EvalBrokerError
    class Evaluator:
        def prepare(self, target, *, run_dir):
            return run_dir
        def score(self, value, target, *, run_dir):
            return EvaluationReceipt('user-eval', 'protocol-v1', target['execution_context']['candidate_sha256'], {'score': float(Path(value).read_text())})
        def project_feedback(self, receipt, *, policy):
            return {'metrics': dict(receipt.metrics)}
    stop = IterationStop(mode='attempts', min_attempts=2, max_attempts=2)
    broker = EvalBroker.open(None, workroot=tmp_path/'work', run_dir=tmp_path/'eval',
        evaluation_adapter=Evaluator(), evaluation_target={'candidate_kind': 'code', 'metrics': [{'id': 'score'}]},
        artifact_adapter=ArtifactStoreAdapter(ArtifactStore(tmp_path/'store')), iteration_stop=stop)
    ids, prompts = [], []
    candidate = broker.workroot/'solver.txt'
    class Harness:
        def run_turn(self, prompt, *, session_id):
            prompts.append(prompt)
            if len(prompts) <= 2:
                candidate.write_text('1' if len(prompts) == 1 else '0')
                ack = broker.submit_attempt({'kind': 'code', 'path': 'solver.txt'})
                ids.append(ack['attempt_id'])
                broker.last_result()
                return SimpleNamespace(status='ok', messages=[SimpleNamespace(meta={'next_prompt': 'revise' if len(prompts) == 1 else 'choose earlier candidate'})])
            with pytest.raises(EvalBrokerError, match='attempt'):
                broker.submit_attempt({'kind': 'code', 'path': 'solver.txt'})
            candidate.write_text('999')
            broker.request_final({'attempt_id': ids[0]})
            return SimpleNamespace(status='ok')
    try:
        report = run_owned_session(Harness(), prompt='initial', workdir=broker.workroot,
            stop=stop, progress_reader=broker.iteration_status)
        assert report == {'stop': 'selected', 'turns': 3, 'completed_attempts': 2}
        assert prompts == ['initial', 'revise', 'choose earlier candidate']
        assert broker.selected_payload_path().read_text() == '1'
        assert broker.selected_attempt_id == ids[0]
        # And the broker refuses everything that only means something while
        # research is open, so a session that ignored the loop could not spend more.
        from multivac_rsi.compute.lease import Requester
        agent = {'requester': Requester.AGENT}
        for call in (lambda: broker.submit_attempt({'kind': 'code', 'path': 'solver.txt'}, **agent),
                     lambda: broker.submit_reference({'reference_id': 'anything'}, **agent)):
            with pytest.raises(EvalBrokerError, match='research is over'):
                call()
        # Reading where it stands still works: that is how it learns why.
        assert broker.iteration_status()['selected_attempt_id'] == ids[0]
        # Choosing differently among the evaluations that already exist is not
        # spending, and it is how an Agent keeps the reference when nothing beat it.
        assert broker.request_final({'attempt_id': ids[1]})['selected'] is True
        assert broker.iteration_status()['selected_attempt_id'] == ids[1]
    finally:
        broker.close()


@pytest.mark.parametrize('selection,expected_ok', [(None, False), ('chosen', True), ('unavailable', False)])
def test_runner_deadline_success_requires_authoritative_selection(tmp_path, monkeypatch, capsys, selection, expected_ok):
    from multivac_rsi.runner.main import _run_harness
    from harness_double import DoubleHarness
    class Harness(DoubleHarness):
        def start(self, *, workdir, config): pass
        def stop(self): pass
    monkeypatch.setattr('multivac_rsi.runner.main.load_harness', lambda name: Harness())
    monkeypatch.setattr('multivac_rsi.runner.own_loop.run_owned_session', lambda *args, **kw:
                        {'stop': 'wall_time', 'turns': 1, 'completed_attempts': 1})
    def progress():
        if selection == 'unavailable': raise RuntimeError('gate unavailable')
        return {'completed_attempts': 1, 'selected_attempt_id': selection}
    monkeypatch.setattr('multivac_rsi.runner.main.owned_progress_from_gate', progress)
    monkeypatch.setenv('RSI_AGENT_RUNTIME_CONFIG', json.dumps({'iteration_stop': {'mode': 'wall_time', 'wall_s': 60}}))
    args = SimpleNamespace(harness='double', prompt='goal', session_id='agent')
    assert _run_harness(args, tmp_path) == (0 if expected_ok else 1)
    report = json.loads(capsys.readouterr().out.splitlines()[-1])
    assert report['ok'] is expected_ok
    if not expected_ok:
        assert report['session_stop'] == 'wall_time'
        assert report['stop'] == ('progress_error' if selection == 'unavailable' else 'selection_missing')


def test_startup_ownership_selects_agent_loop_without_benchmark_logic():
    assert select_loop_mode({"run_intent": {"ownership": "agent_owned"}}) == "agent_owned"
    assert select_loop_mode({}) == "agent_owned"
    with pytest.raises(ValueError,match="only agent_owned"):
        select_loop_mode({"run_intent": {"ownership": "host_orchestrated"}})


@pytest.mark.parametrize("continuation,reason", [(None, "continuation_missing"), ("broken JSON", "continuation_invalid"), ('{"prompt":""}', "continuation_invalid")])
def test_missing_or_invalid_next_action_is_not_agent_stop(tmp_path, continuation, reason):
    class Harness:
        def run_turn(self, prompt, *, session_id):
            if continuation is not None:
                path = tmp_path / ".rsi" / "agent_next.json"
                path.parent.mkdir()
                path.write_text(continuation, encoding="utf-8")
            return SimpleNamespace(status="ok", error=None)
    report = run_owned_session(Harness(), prompt="goal", workdir=tmp_path, stop=IterationStop.from_mapping({"mode": "agent_decides"}))
    assert report["stop"] == reason
    assert report["turns"] == 1


def test_attempt_limit_does_not_invent_a_hidden_turn_limit(tmp_path):
    class Harness:
        turns = 0
        def run_turn(self, prompt, *, session_id):
            self.turns += 1
            path = tmp_path / ".rsi" / "agent_next.json"
            path.parent.mkdir(exist_ok=True)
            path.write_text(json.dumps({"stop": True} if self.turns == 35 else {"prompt": "Agent continues its analysis"}), encoding="utf-8")
            return SimpleNamespace(status="ok", error=None)
    report = run_owned_session(Harness(), prompt="goal", workdir=tmp_path, stop=IterationStop.from_mapping({"mode": "attempts", "min_attempts": 1, "max_attempts": 1}))
    assert report["stop"] == "agent"
    assert report["turns"] == 35


def test_trusted_progress_source_overrides_agent_writable_status(tmp_path):
    class Harness:
        turns = 0
        def run_turn(self, prompt, *, session_id):
            self.turns += 1
            rsi = tmp_path / ".rsi"
            rsi.mkdir(exist_ok=True)
            (rsi / "iteration_status.json").write_text(json.dumps({"completed_attempts": 999, "feedback_read": True}), encoding="utf-8")
            (rsi / "agent_next.json").write_text(json.dumps({"prompt": "Agent continues"}), encoding="utf-8")
            return SimpleNamespace(status="ok", error=None)
    harness = Harness()
    report = run_owned_session(harness, prompt="goal", workdir=tmp_path,
                              stop=IterationStop.from_mapping({"mode": "attempts", "max_attempts": 1}),
                              progress_reader=lambda: {"completed_attempts": int(harness.turns >= 2), "feedback_read": harness.turns >= 2,
                                                       "selected_attempt_id": "chosen" if harness.turns >= 2 else None})
    assert report["turns"] == 2
    assert report["completed_attempts"] == 1


def test_restart_after_frozen_deadline_does_not_launch_another_model_turn(tmp_path):
    now=[1000];calls=[]
    class Harness:
        def run_turn(self,prompt,*,session_id):
            calls.append(prompt);now[0]=1061
            return SimpleNamespace(status='ok',error=None)
    stop=IterationStop.from_mapping({'mode':'wall_time','wall_s':60})
    kwargs={'prompt':'goal','workdir':tmp_path,'stop':stop,'deadline_at':1060,
        'budget_deadline_at':1600,'wall_clock':lambda:now[0],
        'progress_reader':lambda:{'completed_attempts':1,'feedback_read':True}}
    first=run_owned_session(Harness(),**kwargs)
    second=run_owned_session(Harness(),**kwargs)
    assert first=={'stop':'wall_time','turns':1,'completed_attempts':1}
    assert second=={'stop':'wall_time','turns':0,'completed_attempts':1}
    assert calls==['goal']


def test_budget_deadline_stops_agent_decides_without_inventing_attempt_cap(tmp_path):
    class Harness:
        def run_turn(self,*args,**kwargs):pytest.fail('expired run made a model request')
    report=run_owned_session(Harness(),prompt='goal',workdir=tmp_path,
        stop=IterationStop.from_mapping({'mode':'agent_decides'}),budget_deadline_at=1000,
        wall_clock=lambda:1001,progress_reader=lambda:{'completed_attempts':35})
    assert report=={'stop':'budget_exhausted','turns':0,'completed_attempts':35}


def test_earliest_authoritative_deadline_wins_and_workspace_cannot_reset_it(tmp_path):
    rsi=tmp_path/'.rsi';rsi.mkdir()
    (rsi/'inventory.json').write_text(json.dumps({'iteration_stop':{'mode':'wall_time','wall_s':999999},
        'iteration_deadline_at':999999}))
    class Harness:
        def run_turn(self,*args,**kwargs):pytest.fail('workspace hint extended frozen deadline')
    report=run_owned_session(Harness(),prompt='goal',workdir=tmp_path,
        stop=IterationStop.from_mapping({'mode':'wall_time','wall_s':600}),deadline_at=1600,
        budget_deadline_at=1100,wall_clock=lambda:1200)
    assert report['stop']=='budget_exhausted' and report['turns']==0


@pytest.mark.parametrize('deadline',[True,-1,float('nan'),float('inf'),'1600'])
def test_invalid_deadline_refused_before_driver_call(tmp_path,deadline):
    with pytest.raises(ValueError,match='finite wall-clock'):
        run_owned_session(None,prompt='goal',workdir=tmp_path,stop=IterationStop(),budget_deadline_at=deadline)


def test_expired_deadline_preserves_unknown_progress_when_gate_unreachable(tmp_path):
    def unavailable():raise RuntimeError('unreachable Gate')
    report=run_owned_session(None,prompt='goal',workdir=tmp_path,
        stop=IterationStop.from_mapping({'mode':'agent_decides'}),budget_deadline_at=1000,
        wall_clock=lambda:1001,progress_reader=unavailable)
    assert report=={'stop':'budget_exhausted','turns':0,'completed_attempts':None}


def test_session_deadline_ends_research_before_the_exec_limit(tmp_path):
    now=[1000];calls=[]
    class Harness:
        def run_turn(self,prompt,*,session_id):
            calls.append(prompt);now[0]=1500
            return SimpleNamespace(status='ok',error=None,messages=(),meta={'rsi_next':{'prompt':'again'}})
    report=run_owned_session(Harness(),prompt='goal',workdir=tmp_path,
        stop=IterationStop.from_mapping({'mode':'attempts','min_attempts':1,'max_attempts':3}),
        budget_deadline_at=5000,session_deadline_at=1400,wall_clock=lambda:now[0],
        progress_reader=lambda:{'completed_attempts':2,'feedback_read':True})
    assert report=={'stop':'session_time','turns':1,'completed_attempts':2}
    assert calls==['goal']


@pytest.mark.parametrize('selection,expected_ok', [(None, False), ('chosen', True)])
def test_session_deadline_success_requires_selection(tmp_path, monkeypatch, capsys, selection, expected_ok):
    from multivac_rsi.runner.main import _run_harness
    from harness_double import DoubleHarness
    class Harness(DoubleHarness):
        def start(self, *, workdir, config): pass
        def stop(self): pass
    seen = {}
    def owned(*args, **kw):
        seen.update(kw)
        return {'stop': 'session_time', 'turns': 4, 'completed_attempts': 2}
    monkeypatch.setattr('multivac_rsi.runner.main.load_harness', lambda name: Harness())
    monkeypatch.setattr('multivac_rsi.runner.own_loop.run_owned_session', owned)
    monkeypatch.setattr('multivac_rsi.runner.main.owned_progress_from_gate',
                        lambda: {'completed_attempts': 2, 'selected_attempt_id': selection})
    monkeypatch.setenv('RSI_AGENT_RUNTIME_CONFIG', json.dumps({'iteration_stop':
                       {'mode': 'attempts', 'min_attempts': 2, 'max_attempts': 3}}))
    monkeypatch.setenv('RSI_SESSION_DEADLINE_AT', '1234.5')
    args = SimpleNamespace(harness='double', prompt='goal', session_id='agent')
    assert _run_harness(args, tmp_path) == (0 if expected_ok else 1)
    assert seen['session_deadline_at'] == 1234.5
    report = json.loads(capsys.readouterr().out.splitlines()[-1])
    assert report['ok'] is expected_ok


@pytest.mark.parametrize('raw', ['soon', 'nan', '-1'])
def test_invalid_session_deadline_is_refused(monkeypatch, raw):
    from multivac_rsi.runner.main import _session_deadline_at
    monkeypatch.setenv('RSI_SESSION_DEADLINE_AT', raw)
    with pytest.raises(ValueError, match='wall-clock'):
        _session_deadline_at()


def test_score_stop_parses_its_target_and_caps():
    stop = IterationStop.from_mapping({"mode": "score", "threshold": 0.6, "max_attempts": 50, "wall_s": 432000})
    assert stop.to_dict() == {"mode": "score", "max_attempts": 50, "wall_s": 432000, "min_attempts": 1, "threshold": 0.6}
    assert stop.reached(0.6) and not stop.reached(0.59) and stop.reached(0.5, minimize=True) and not stop.reached(None)
    assert stop.reject_submit(completed_attempts=3, elapsed_s=0, target_reached=True) == "score target reached (0.6)"
    assert stop.reject_submit(completed_attempts=3, elapsed_s=0) is None
    assert stop.reject_submit(completed_attempts=50, elapsed_s=0) == "evaluation attempt limit reached (50)"
    assert stop.reject_submit(completed_attempts=3, elapsed_s=432000) == "iteration wall-time limit reached (432000s)"
    # The target ends research only after the configured minimum.
    assert IterationStop.from_mapping({"mode": "score", "threshold": 0.6, "min_attempts": 5}).reject_submit(
        completed_attempts=2, elapsed_s=0, target_reached=True) is None
    for bad in ({"mode": "score"}, {"mode": "score", "threshold": True}, {"mode": "score", "threshold": float("nan")},
                {"mode": "score", "threshold": 0.6, "min_attempts": 5, "max_attempts": 4},
                {"mode": "score", "threshold": 0.6, "wall_s": 0}):
        with pytest.raises(ValueError):
            IterationStop.from_mapping(bad)


def test_score_target_ends_the_session_once_the_agent_has_selected(tmp_path):
    prompts = []
    # A score policy refuses finalization before its target, so nothing is
    # selected yet; the second turn reaches the target and selects.
    state = {"completed_attempts": 1, "feedback_read": True, "selected_attempt_id": None, "target_attempt_id": None}
    class Harness:
        def run_turn(self, prompt, *, session_id):
            prompts.append(prompt)
            if len(prompts) == 2:
                state.update(completed_attempts=2, target_attempt_id="att-2", selected_attempt_id="att-2")
            return SimpleNamespace(status="ok", messages=[SimpleNamespace(meta={"next_prompt": "next experiment"})])
    report = run_owned_session(Harness(), prompt="goal", workdir=tmp_path, progress_reader=lambda: state,
                               stop=IterationStop.from_mapping({"mode": "score", "threshold": 0.6, "max_attempts": 50}))
    assert report == {"stop": "selected", "turns": 2, "completed_attempts": 2}
    assert prompts == ["goal", "next experiment"]


def test_score_stop_keeps_research_going_when_the_agent_stops_early(tmp_path):
    prompts = []
    # The target is unreached, so the policy has not let it select anything.
    state = {"completed_attempts": 2, "feedback_read": True, "selected_attempt_id": None, "target_attempt_id": None}
    replies = iter([None, "try a new data mix", None, None])

    class Harness:
        def run_turn(self, prompt, *, session_id):
            prompts.append(prompt)
            reply = next(replies)
            meta = {"next_prompt": reply} if reply else {"stop": True}
            return SimpleNamespace(status="ok", messages=[SimpleNamespace(meta=meta)])
    stop = IterationStop.from_mapping({"mode": "score", "threshold": 0.6, "max_attempts": 50, "wall_s": 432000})
    report = run_owned_session(Harness(), prompt="goal", workdir=tmp_path, progress_reader=lambda: state,
                               stop=stop, continuation_retries=1)
    # Told once, the Agent continues; insisting twice in a row then ends the
    # session, and with nothing selected that session is unfinished.
    assert report == {"stop": "selection_missing", "turns": 4, "completed_attempts": 2}
    assert prompts[1].startswith("[platform notice] The stop policy") and "reaches 0.6, or 50 evaluations" in prompts[1]
    assert prompts[2] == "try a new data mix" and prompts[3].startswith("[platform notice] The stop policy")


def test_a_score_stop_has_its_own_early_stop_bound(tmp_path):
    prompts = []
    state = {"completed_attempts": 2, "feedback_read": True, "selected_attempt_id": None, "target_attempt_id": None}

    class Harness:
        def run_turn(self, prompt, *, session_id):
            prompts.append(prompt)
            return SimpleNamespace(status="ok", messages=[SimpleNamespace(meta={"stop": True})])
    # No evaluation or time cap: only the target ends research.
    stop = IterationStop.from_mapping({"mode": "score", "threshold": 0.8})
    report = run_owned_session(Harness(), prompt="goal", workdir=tmp_path, progress_reader=lambda: state,
                               stop=stop, continuation_retries=0, score_stop_retries=3)
    assert report == {"stop": "selection_missing", "turns": 4, "completed_attempts": 2}
    assert all(prompt.startswith("[platform notice] The stop policy") for prompt in prompts[1:])
    assert "reaches 0.8. That has not happened yet" in prompts[1]


def test_a_score_policy_refuses_to_finalize_before_its_target(tmp_path):
    """Selecting a candidate ends research, so the policy guards it like a submit."""
    from multivac_rsi.adapters import ArtifactStoreAdapter, EvaluationReceipt
    from multivac_rsi.artifacts import ArtifactStore
    from multivac_rsi.eval_broker import EvalBroker, EvalBrokerError

    class Evaluator:
        def prepare(self, target, *, run_dir):
            return run_dir

        def score(self, value, target, *, run_dir):
            return EvaluationReceipt('user-eval', 'protocol-v1',
                                     target['execution_context']['candidate_sha256'],
                                     {'score': float(Path(value).read_text())})

        def project_feedback(self, receipt, *, policy):
            return {'metrics': dict(receipt.metrics)}

    # Research ends at a score of 0 or below; nothing else caps it.
    stop = IterationStop.from_mapping({'mode': 'score', 'threshold': 0.0, 'min_attempts': 1})
    broker = EvalBroker.open(None, workroot=tmp_path / 'work', run_dir=tmp_path / 'eval',
        evaluation_adapter=Evaluator(),
        evaluation_target={'candidate_kind': 'code',
                           'metrics': [{'id': 'score', 'direction': 'minimize', 'public': True}]},
        artifact_adapter=ArtifactStoreAdapter(ArtifactStore(tmp_path / 'store')), iteration_stop=stop)
    candidate = broker.workroot / 'solver.txt'
    candidate.write_text('5')
    short = broker.submit_attempt({'kind': 'code', 'path': 'solver.txt'})['attempt_id']
    broker.last_result()
    with pytest.raises(EvalBrokerError, match='keeps research open'):
        broker.request_final({'attempt_id': short})
    # Reaching the target opens the same door.
    candidate.write_text('0')
    reached = broker.submit_attempt({'kind': 'code', 'path': 'solver.txt'})['attempt_id']
    broker.last_result()
    assert broker.request_final({'attempt_id': reached}) == {'attempt_id': reached, 'selected': True}


def test_an_attempts_policy_still_finalizes_freely(tmp_path):
    """Only a score policy holds research open; the others are unchanged."""
    from multivac_rsi.adapters import ArtifactStoreAdapter, EvaluationReceipt
    from multivac_rsi.artifacts import ArtifactStore
    from multivac_rsi.eval_broker import EvalBroker

    class Evaluator:
        def prepare(self, target, *, run_dir):
            return run_dir

        def score(self, value, target, *, run_dir):
            return EvaluationReceipt('user-eval', 'protocol-v1',
                                     target['execution_context']['candidate_sha256'],
                                     {'score': float(Path(value).read_text())})

        def project_feedback(self, receipt, *, policy):
            return {'metrics': dict(receipt.metrics)}

    stop = IterationStop.from_mapping({'mode': 'attempts', 'min_attempts': 1, 'max_attempts': 5})
    broker = EvalBroker.open(None, workroot=tmp_path / 'work', run_dir=tmp_path / 'eval',
        evaluation_adapter=Evaluator(),
        evaluation_target={'candidate_kind': 'code', 'metrics': [{'id': 'score'}]},
        artifact_adapter=ArtifactStoreAdapter(ArtifactStore(tmp_path / 'store')), iteration_stop=stop)
    candidate = broker.workroot / 'solver.txt'
    candidate.write_text('7')
    aid = broker.submit_attempt({'kind': 'code', 'path': 'solver.txt'})['attempt_id']
    broker.last_result()
    assert broker.request_final({'attempt_id': aid})['selected'] is True
