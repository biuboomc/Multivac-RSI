import sys
import types
from types import SimpleNamespace

import pytest

from multivac_rsi.iteration_stop import IterationStop
from multivac_rsi.runner.engines import DshHarness
from multivac_rsi.runner.harness import HarnessTurnResult
from multivac_rsi.runner.own_loop import run_owned_session


@pytest.mark.parametrize('finish,failure',[
    ('content_filter',None),
    ('error',{'code':'content_filter','message':'provider refused'}),
    ('error',{'message':'model stopped: content_filter'}),
])
def test_sdk_refusal_is_failure_and_preserves_classification(tmp_path,monkeypatch,finish,failure):
    class SDK:
        def __init__(self,**kwargs):pass
        def __enter__(self):return self
        def __exit__(self,*args):pass
        def run(self,prompt,session_id=None):
            return SimpleNamespace(final_response='',finish_reason=finish,
                events=[{'type':'turn/end','data':{'reason':{'error':failure}}}])
    module=types.ModuleType('deepseek_harness'); module.DeepSeekHarness=SDK
    monkeypatch.setitem(sys.modules,'deepseek_harness',module)
    harness=DshHarness()
    harness.start(workdir=tmp_path,config={})
    result=harness.run_turn('same legitimate research objective')
    assert result.status=='error' and result.error_kind=='provider_refusal'




def test_attempt_count_cannot_mask_provider_refusal(tmp_path):
    class Harness:
        def run_turn(self,prompt,session_id=None):
            return HarnessTurnResult((),status='error',error='provider refused',error_kind='provider_refusal')
    report=run_owned_session(Harness(),prompt='objective',workdir=tmp_path,
        stop=IterationStop.from_mapping({'mode':'attempts','min_attempts':1,'max_attempts':1}),
        progress_reader=lambda:{'completed_attempts':1,'feedback_read':True})
    assert report['stop']=='provider_refusal' and report['completed_attempts']==1


def test_bounded_refusal_retries_continue_same_session_with_platform_notice(tmp_path):
    prompts=[]
    class Harness:
        def run_turn(self,prompt,session_id=None):
            prompts.append(prompt)
            if len(prompts)<=2:
                return HarnessTurnResult((),status='error',error='model stopped: content_filter',error_kind='provider_refusal')
            (tmp_path/'.rsi').mkdir(exist_ok=True)
            (tmp_path/'.rsi'/'agent_next.json').write_text('{"stop": true}')
            return HarnessTurnResult((),status='ok')
    report=run_owned_session(Harness(),prompt='objective',workdir=tmp_path,session_id='s',
        stop=IterationStop.from_mapping({'mode':'attempts','min_attempts':1,'max_attempts':3}),
        progress_reader=lambda:{'completed_attempts':0},provider_refusal_retries=2)
    assert report['stop']=='agent' and report['turns']==3
    assert prompts[0]=='objective'
    assert all(p.startswith('[platform notice]') and 'content_filter' in p for p in prompts[1:])
    trace=(tmp_path/'.rsi'/'harness_trajectory.jsonl').read_text().splitlines()
    assert [__import__('json').loads(line)['retry'] for line in trace]==[1,2]


def test_refusal_retries_are_bounded(tmp_path):
    class Harness:
        def run_turn(self,prompt,session_id=None):
            return HarnessTurnResult((),status='error',error='model stopped: content_filter',error_kind='provider_refusal')
    report=run_owned_session(Harness(),prompt='objective',workdir=tmp_path,
        stop=IterationStop.from_mapping({'mode':'attempts','min_attempts':1,'max_attempts':1}),
        progress_reader=lambda:{'completed_attempts':0},provider_refusal_retries=2)
    assert report['stop']=='provider_refusal' and report['turns']==3 and report['provider_refusal_retries']==2


def test_refusal_retry_bound_rejects_invalid_values(tmp_path):
    with pytest.raises(ValueError):
        run_owned_session(object(),prompt='objective',workdir=tmp_path,
            stop=IterationStop.from_mapping({'mode':'attempts','min_attempts':1,'max_attempts':1}),
            provider_refusal_retries=-1)


def test_transient_driver_failure_retries_are_bounded_and_wait(tmp_path):
    prompts,waits=[],[]
    class Harness:
        def run_turn(self,prompt,session_id=None):
            prompts.append(prompt)
            if len(prompts)<=2:
                return HarnessTurnResult((),status='error',error='502 driver_upstream_failed',error_kind='driver_upstream_failed')
            (tmp_path/'.rsi').mkdir(exist_ok=True)
            (tmp_path/'.rsi'/'agent_next.json').write_text('{"stop": true}')
            return HarnessTurnResult((),status='ok')
    stop=IterationStop.from_mapping({'mode':'attempts','min_attempts':1,'max_attempts':3})
    report=run_owned_session(Harness(),prompt='objective',workdir=tmp_path,session_id='s',stop=stop,
        progress_reader=lambda:{'completed_attempts':0},driver_retries=2,sleep=waits.append)
    assert report['stop']=='agent' and report['turns']==3 and waits==[5,10]
    assert all(p.startswith('[platform notice]') and 'transient' in p for p in prompts[1:])
    prompts.clear()
    report=run_owned_session(Harness(),prompt='objective',workdir=tmp_path,session_id='s',stop=stop,
        progress_reader=lambda:{'completed_attempts':0},driver_retries=1,sleep=waits.append)
    assert report['stop']=='driver_upstream_failed' and report['turns']==2


def test_driver_retries_do_not_cover_other_turn_errors(tmp_path):
    class Harness:
        def run_turn(self,prompt,session_id=None):
            return HarnessTurnResult((),status='error',error='harness crashed')
    report=run_owned_session(Harness(),prompt='objective',workdir=tmp_path,
        stop=IterationStop.from_mapping({'mode':'attempts','min_attempts':1,'max_attempts':1}),
        progress_reader=lambda:{'completed_attempts':0},driver_retries=5,sleep=lambda s:pytest.fail('no retry'))
    assert report['stop']=='turn_error' and report['turns']==1


def test_driver_retry_backoff_is_configured(tmp_path,monkeypatch):
    from multivac_rsi.runner.main import _seconds
    waits=[]
    class Harness:
        def run_turn(self,prompt,session_id=None):
            return HarnessTurnResult((),status='error',error='502 driver_upstream_failed',error_kind='driver_upstream_failed')
    stop=IterationStop.from_mapping({'mode':'attempts','min_attempts':1,'max_attempts':3})
    report=run_owned_session(Harness(),prompt='objective',workdir=tmp_path,session_id='s',stop=stop,
        progress_reader=lambda:{'completed_attempts':0},driver_retries=4,sleep=waits.append,
        driver_backoff_s=30,driver_backoff_cap_s=75)
    assert report['stop']=='driver_upstream_failed' and waits==[30,60,75,75]
    monkeypatch.setenv('RSI_DRIVER_RETRY_BACKOFF_CAP_S','120')
    assert _seconds('RSI_DRIVER_RETRY_BACKOFF_CAP_S',60)==120 and _seconds('RSI_UNSET_BACKOFF',5)==5
    monkeypatch.setenv('RSI_DRIVER_RETRY_BACKOFF_S','-1')
    with pytest.raises(ValueError,match='between 0 and 3600'):
        _seconds('RSI_DRIVER_RETRY_BACKOFF_S',5)


def test_owned_session_rotates_session_on_refusal_with_clean_notice(tmp_path):
    import json
    from multivac_rsi.runner.own_loop import PROVIDER_REFUSAL_FRESH_SESSION_NOTICE

    prompts, rotations = [], []

    class RotatingHarness:
        def __init__(self):
            self.epoch = 0

        def reset_session_for_refusal(self, session_id=None):
            self.epoch += 1
            rotations.append((session_id, self.epoch))
            return self.epoch

        def run_turn(self, prompt, session_id=None):
            prompts.append(prompt)
            if len(prompts) == 1:
                return HarnessTurnResult(
                    (),
                    status='error',
                    error='RAW_REFUSAL_PAYLOAD_DO_NOT_ECHO',
                    error_kind='provider_refusal',
                )
            (tmp_path / '.rsi').mkdir(exist_ok=True)
            (tmp_path / '.rsi' / 'agent_next.json').write_text('{"stop": true}')
            return HarnessTurnResult((), status='ok')

    report = run_owned_session(
        RotatingHarness(),
        prompt='original objective',
        workdir=tmp_path,
        session_id='s',
        stop=IterationStop.from_mapping({'mode': 'attempts', 'min_attempts': 1, 'max_attempts': 3}),
        progress_reader=lambda: {'completed_attempts': 0},
        provider_refusal_retries=2,
    )
    assert report['stop'] == 'agent' and report['turns'] == 2
    assert rotations == [('s', 1)]
    assert prompts[0] == 'original objective'
    assert prompts[1] == f'original objective\n\n{PROVIDER_REFUSAL_FRESH_SESSION_NOTICE}'
    assert 'RAW_REFUSAL_PAYLOAD_DO_NOT_ECHO' not in prompts[1]
    trace = [json.loads(line) for line in (tmp_path / '.rsi' / 'harness_trajectory.jsonl').read_text().splitlines()]
    assert trace == [
        {
            'event': 'provider_refusal_retry',
            'session_id': 's',
            'turn': 1,
            'retry': 1,
            'error': 'RAW_REFUSAL_PAYLOAD_DO_NOT_ECHO',
            'session_rotated': True,
            'session_epoch': 1,
        }
    ]


def test_owned_session_resets_consecutive_refusals_on_ok_and_enforces_total_cap(tmp_path):
    class AlternatingHarness:
        def __init__(self):
            self.epoch = 0
            self.turn = 0

        def reset_session_for_refusal(self, session_id=None):
            self.epoch += 1
            return self.epoch

        def run_turn(self, prompt, session_id=None):
            self.turn += 1
            if self.turn % 2 == 1:
                return HarnessTurnResult((), status='error', error='refused', error_kind='provider_refusal')
            (tmp_path / '.rsi').mkdir(exist_ok=True)
            (tmp_path / '.rsi' / 'agent_next.json').write_text('{"prompt": "continue"}')
            return HarnessTurnResult((), status='ok')

    # provider_refusal_retries=1 -> max_total_refusals = 4.
    # Turns 1,3,5,7 refuse (retried -> turns 2,4,6,8 ok); turn 9 refuses and stops on total cap.
    report = run_owned_session(
        AlternatingHarness(),
        prompt='objective',
        workdir=tmp_path,
        session_id='s',
        max_turns=20,
        stop=IterationStop.from_mapping({'mode': 'attempts', 'min_attempts': 1, 'max_attempts': 5}),
        progress_reader=lambda: {'completed_attempts': 0},
        provider_refusal_retries=1,
    )
    assert report['stop'] == 'provider_refusal'
    assert report['turns'] == 9
    assert report['provider_refusal_retries'] == 4

    class ConsecutiveHarness:
        def __init__(self):
            self.epoch = 0

        def reset_session_for_refusal(self, session_id=None):
            self.epoch += 1
            return self.epoch

        def run_turn(self, prompt, session_id=None):
            return HarnessTurnResult((), status='error', error='refused', error_kind='provider_refusal')

    consec_dir = tmp_path / 'consec'
    consec_dir.mkdir()
    report2 = run_owned_session(
        ConsecutiveHarness(),
        prompt='objective',
        workdir=consec_dir,
        session_id='s',
        stop=IterationStop.from_mapping({'mode': 'attempts', 'min_attempts': 1, 'max_attempts': 5}),
        progress_reader=lambda: {'completed_attempts': 0},
        provider_refusal_retries=2,
    )
    assert report2['stop'] == 'provider_refusal'
    assert report2['turns'] == 3
    assert report2['provider_refusal_retries'] == 2


def test_layer_session_rotates_on_activation_2_and_calls_turn_end_when_exhausted(tmp_path):
    from multivac_rsi.runner.own_loop import PROVIDER_REFUSAL_FRESH_SESSION_NOTICE, run_layer_session

    with pytest.raises(ValueError):
        run_layer_session(
            object(),
            prompt='opening',
            workdir=tmp_path,
            call=lambda _req: {},
            provider_refusal_retries=-1,
        )

    prompts, calls = [], []

    class LayerRotatingHarness:
        def __init__(self):
            self.epoch = 0
            self.calls = 0

        def reset_session_for_refusal(self, session_id=None):
            self.epoch += 1
            return self.epoch

        def run_turn(self, prompt, session_id=None):
            self.calls += 1
            prompts.append(prompt)
            # Activation 1 succeeds; Activation 2 refuses once then succeeds.
            if self.calls == 2:
                return HarnessTurnResult((), status='error', error='RAW_LAYER_REFUSAL', error_kind='provider_refusal')
            return HarnessTurnResult((), status='ok')

    replies = iter([
        {'ok': True, 'result': {'state': 'activation', 'activation': 'a001', 'prompt': 'brief 1', 'round': 1}},
        {'ok': True, 'result': {'activation_open': False}},
        {'ok': True, 'result': {'state': 'activation', 'activation': 'a002', 'prompt': 'brief 2', 'round': 2}},
        {'ok': True, 'result': {'activation_open': False}},
        {'ok': True, 'result': {'state': 'finished', 'lower': {'state': 'completed'}}},
    ])

    def gate_call(req):
        calls.append(req)
        return next(replies)

    report = run_layer_session(
        LayerRotatingHarness(),
        prompt='opening',
        workdir=tmp_path,
        call=gate_call,
        sleep=lambda _s: None,
        provider_refusal_retries=1,
    )
    assert report['stop'] == 'lower_finished'
    assert report['turns'] == 3
    assert prompts == [
        'opening\n\nbrief 1',
        'brief 2',
        f'opening\n\nbrief 2\n\n{PROVIDER_REFUSAL_FRESH_SESSION_NOTICE}',
    ]
    turn_ends = [c for c in calls if c.get('op') == 'layer.turn_end']
    assert turn_ends == [
        {'op': 'layer.turn_end', 'answered': True},
        {'op': 'layer.turn_end', 'answered': True},
    ]

    # Empty prompt (e.g. native restore with opening_sent=True) omits blank prefix.
    prompts.clear()
    calls.clear()
    replies_empty = iter([
        {'ok': True, 'result': {'state': 'activation', 'activation': 'a002', 'prompt': 'brief 2', 'round': 2}},
        {'ok': True, 'result': {'activation_open': False}},
        {'ok': True, 'result': {'state': 'finished', 'lower': {'state': 'completed'}}},
    ])

    class SingleRefusalHarness(LayerRotatingHarness):
        def run_turn(self, prompt, session_id=None):
            self.calls += 1
            prompts.append(prompt)
            if self.calls == 1:
                return HarnessTurnResult((), status='error', error='refused', error_kind='provider_refusal')
            return HarnessTurnResult((), status='ok')

    empty_dir = tmp_path / 'empty'
    empty_dir.mkdir()
    report_empty = run_layer_session(
        SingleRefusalHarness(),
        prompt='',
        workdir=empty_dir,
        call=lambda req: (calls.append(req) or next(replies_empty)),
        sleep=lambda _s: None,
        opening_sent=True,
        provider_refusal_retries=1,
    )
    assert report_empty['stop'] == 'lower_finished'
    assert prompts[1] == f'brief 2\n\n{PROVIDER_REFUSAL_FRESH_SESSION_NOTICE}'

    # Exhausted retries fall through cleanly to layer.turn_end(answered=False, error_kind='provider_refusal').
    exhaust_calls = []
    replies_exhaust = iter([
        {'ok': True, 'result': {'state': 'activation', 'activation': 'a001', 'prompt': 'brief 1', 'round': 1}},
        {'ok': True, 'result': {'activation_open': False}},
        {'ok': True, 'result': {'state': 'finished', 'lower': {'state': 'completed'}}},
    ])

    class AlwaysRefuseHarness:
        def reset_session_for_refusal(self, session_id=None):
            return 1

        def run_turn(self, prompt, session_id=None):
            return HarnessTurnResult((), status='error', error='still refused', error_kind='provider_refusal')

    exhaust_dir = tmp_path / 'exhaust'
    exhaust_dir.mkdir()
    report_exhaust = run_layer_session(
        AlwaysRefuseHarness(),
        prompt='opening',
        workdir=exhaust_dir,
        call=lambda req: (exhaust_calls.append(req) or next(replies_exhaust)),
        sleep=lambda _s: None,
        provider_refusal_retries=1,
    )
    assert report_exhaust['stop'] == 'lower_finished'
    assert report_exhaust['turns'] == 2
    assert [c for c in exhaust_calls if c.get('op') == 'layer.turn_end'] == [
        {'op': 'layer.turn_end', 'answered': False, 'error_kind': 'provider_refusal', 'error': 'still refused'}
    ]


def test_session_latch_refusal_text_rotates_any_harness_with_prepare_fresh_session(tmp_path):
    """Any harness exposing prepare_fresh_session rotates on session-latch text; ordinary errors keep session."""
    calls = []
    fresh_calls = []

    class GenericHarness:
        def prepare_fresh_session(self, session_id=None):
            fresh_calls.append(session_id)

        def run_turn(self, prompt, session_id=None):
            calls.append(prompt)
            if len(calls) == 1:
                return HarnessTurnResult(
                    (),
                    status="error",
                    error="I can\u2019t help with this. Start a new session to continue.",
                    error_kind=None,
                )
            if len(calls) == 2:
                return HarnessTurnResult(
                    (),
                    status="error",
                    error="API Error: 502 Bad Gateway",
                    error_kind="driver_upstream_failed",
                )
            return HarnessTurnResult((), status="ok")

    report = run_owned_session(
        GenericHarness(),
        prompt="initial task",
        workdir=tmp_path,
        session_id="agent",
        max_turns=6,
        stop=IterationStop.from_mapping({"mode": "attempts", "min_attempts": 1, "max_attempts": 5}),
        progress_reader=lambda: {"completed_attempts": 1},
        provider_refusal_retries=1,
        driver_retries=1,
        driver_backoff_s=0.0,
    )
    assert report["stop"] == "continuation_missing"
    assert fresh_calls == ["agent"]
    assert len(calls) == 3
    assert "initial task" in calls[1]
    assert "rotated to a" in calls[1].lower()
    assert "previous model request" in calls[2].lower() or "upstream" in calls[2].lower() or "continue" in calls[2].lower()
