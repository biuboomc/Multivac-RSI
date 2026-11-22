"""A handoff whose dispatch raised: ask the Broker, then observe if unsure.

``EvaluationHandoffs`` must never repeat a dispatch that may have landed. It
used to achieve that by assuming the worst of every failure: any exception from
``submit_artifact`` latched the attempt identity, and nothing the Agent could
call cleared the latch.

Two real runs showed what that costs. In v02lora-chain-20261116e a timed-out
observation left the latch on and gen0's Agent spent ~240 steps being refused,
ending with no candidate. In v02lora-chain-20261117b the Broker *refused* a
submission outright -- "request and complete the configured reference
evaluation first" -- the registry latched that refusal too, and the Agent's
only attempt identity was never usable again; it ended in a progress error.

So a failed dispatch now asks the Broker what became of it. Nothing it holds
means nothing landed, and the identity is free for one more submission once
the Agent has fixed what the refusal told it. Something it holds means the
latch stands until an observation reconciles it -- and an observation reports
what it found, including a conflict, rather than raising at the Agent.
"""
import json

import pytest

from multivac_rsi.agent_gate import AgentGateHandler
from multivac_rsi.eval_broker import EvalBrokerError
from test_configured_training import prepared  # noqa: F401  (fixture)
from test_training_agent_entry import entry  # noqa: F401  (fixture)
from test_training_evaluation_handoff import connected, evaluate  # noqa: F401  (fixture)


class Raising:
    """The Broker, with a dispatch whose call raises.

    ``landed`` decides what the Agent is left with: a submission the Broker
    recorded before the call failed, or no submission at all -- which is what
    a policy refusal looks like from here.
    """

    def __init__(self, broker, *, landed, times=1):
        self.broker = broker
        self.landed = landed
        self.times = times
        self.dispatched = 0
        self.raised = 0
        self.original = broker.submit_artifact

    def __call__(self, request, source, **kwargs):
        if self.raised < self.times:
            self.raised += 1
            if self.landed:
                self.dispatched += 1
                self.original(request, source, **kwargs)
            # The Broker's own error type, because that is what reaches the
            # Agent: a bare exception is reported as "research operation
            # failed; private diagnostics retained" and tells it nothing.
            raise EvalBrokerError('request and complete the configured reference evaluation first')
        self.dispatched += 1
        return self.original(request, source, **kwargs)

    def install(self):
        self.broker.submit_artifact = self
        return self


def gate(action, broker):
    """The gate's eval surface, which is where an Agent's observation arrives."""
    return AgentGateHandler(None, eval_broker=broker, training_action=action)


def observe(action, broker, attempt):
    return gate(action, broker).handle({'op': 'eval.attempt_status', 'attempt_id': attempt})['result']


def trained(cli, write, job='owned'):
    write('request.json')
    cli('submit', '--path', 'request.json', '--request-id', job)
    cli('wait', job, '--timeout', '30')
    return job


def refused(cli, job, attempt='owned-eval'):
    return cli('evaluate', job, '--attempt-id', attempt,
               '--rationale', 'Agent selected this trained candidate',
               '--changed-surface', 'training_data', ok=False)


def handoff_events(host):
    rows = [json.loads(line) for line in
            (host.run_dir / 'monitor_trajectory.jsonl').read_text().splitlines()]
    return [row['event'] for row in rows if row['event'].startswith('evaluation_handoff')]


def test_a_dispatch_that_never_reached_the_broker_frees_its_identity(connected):
    """The v02lora-chain-20261117b cascade: a refusal is not uncertainty."""
    host, action, cli, write, broker = connected
    dispatch = Raising(broker, landed=False).install()
    job = trained(cli, write)

    # The Broker's refusal reaches the Agent, as it should.
    assert 'reference evaluation first' in json.dumps(evaluate(cli, job, 'owned-eval', ok=False))
    # And the identity is free at once -- the registry asked the Broker, which
    # holds nothing -- so the same attempt goes through without an observation.
    accepted = evaluate(cli, job, 'owned-eval')['result']
    assert accepted['attempt_id'] == 'owned-eval'
    assert broker.wait_attempt({'attempt_id': 'owned-eval', 'timeout_s': 60})['status'] == 'completed'
    assert dispatch.dispatched == 1, 'the refused call never reached the Broker'
    events = handoff_events(host)
    assert 'evaluation_handoff_not_dispatched' in events
    assert 'evaluation_handoff_redispatched' in events


def test_every_failure_that_did_not_land_frees_the_identity_again(connected):
    """Each attempt is a first attempt; the Broker's own limits stop a loop."""
    host, action, cli, write, broker = connected
    dispatch = Raising(broker, landed=False, times=2).install()
    job = trained(cli, write)
    evaluate(cli, job, 'owned-eval', ok=False)
    evaluate(cli, job, 'owned-eval', ok=False)
    evaluate(cli, job, 'owned-eval')
    assert dispatch.dispatched == 1
    assert broker.wait_attempt({'attempt_id': 'owned-eval', 'timeout_s': 60})['status'] == 'completed'


def test_a_dispatch_that_landed_is_latched_and_observing_it_acknowledges_it(connected):
    host, action, cli, write, broker = connected
    dispatch = Raising(broker, landed=True).install()
    job = trained(cli, write)

    evaluate(cli, job, 'owned-eval', ok=False)
    assert dispatch.dispatched == 1
    # It landed, so the identity is not free: a blind resubmit is refused, and
    # the refusal names the call that resolves it.
    assert 'eval.attempt_status' in json.dumps(refused(cli, job))

    seen = observe(action, broker, 'owned-eval')
    assert seen['handoff_reconciled'] == {'owned-eval': 'acknowledged'}
    assert seen['attempt_id'] == 'owned-eval'
    again = evaluate(cli, job, 'owned-eval')['result']
    assert again['accepted'] is True
    assert dispatch.dispatched == 1, 'an acknowledged submission is never dispatched again'
    assert broker.wait_attempt({'attempt_id': 'owned-eval', 'timeout_s': 60})['status'] == 'completed'


def test_a_broker_that_cannot_be_asked_leaves_the_latch_on(connected):
    """The one genuinely uncertain case, and the observation that resolves it."""
    host, action, cli, write, broker = connected
    dispatch = Raising(broker, landed=False).install()
    job = trained(cli, write)
    identity = broker.submission_identity

    def unavailable(attempt_id):
        raise RuntimeError('the Broker cannot be reached right now')

    broker.submission_identity = unavailable
    evaluate(cli, job, 'owned-eval', ok=False)
    assert 'eval.attempt_status' in json.dumps(refused(cli, job)), 'unknown is still never redispatched'

    broker.submission_identity = identity
    assert observe(action, broker, 'owned-eval')['handoff_reconciled'] == {'owned-eval': 'absent'}
    evaluate(cli, job, 'owned-eval')
    assert dispatch.dispatched == 1
    assert broker.wait_attempt({'attempt_id': 'owned-eval', 'timeout_s': 60})['status'] == 'completed'


def test_a_conflicting_identity_is_reported_to_the_agent_not_raised(connected):
    """An observation that raises leaves the Agent with no answer at all.

    This is what wedged gen0 in v02lora-chain-20261117b: eval.status and
    eval.attempt_status both failed with "Broker handoff source or metadata
    differs", so every operation the Agent had either refused it or errored.
    """
    host, action, cli, write, broker = connected
    Raising(broker, landed=True).install()
    job = trained(cli, write)
    evaluate(cli, job, 'owned-eval', ok=False)

    def different(attempt_id):
        return {'attempt_id': attempt_id, 'kind': 'final_model', 'rationale': 'somebody else',
                'changed_surface': 'training_data', 'artifact_sha256': 'a' * 64, 'provenance': {}}

    broker.submission_identity = different
    seen = observe(action, broker, 'owned-eval')
    assert seen['handoff_reconciled'] == {'owned-eval': 'conflict'}
    # And the answer says what to do about it, which is the point of
    # answering at all: that identity is spoken for, so use a fresh one.
    assert 'new attempt_id' in seen['next_step']
    # And it is still not redispatched: a conflict is not permission.
    assert 'eval.attempt_status' in json.dumps(refused(cli, job))

    # The restore path keeps raising on the same mismatch, which is where an
    # identity that differs really is an integrity alarm.
    with pytest.raises(ValueError, match='source or metadata differs'):
        action.handoffs.reconcile(broker, lambda payload: None)


def test_observing_an_attempt_with_nothing_unresolved_changes_nothing(connected):
    host, action, cli, write, broker = connected
    job = trained(cli, write)
    evaluate(cli, job, 'owned-eval')
    seen = observe(action, broker, 'owned-eval')
    assert 'handoff_reconciled' not in seen
    assert seen['attempt_id'] == 'owned-eval'
    # And an identity the registry never saw is still the Broker's to refuse:
    # the reconciliation adds an answer, it does not invent one.
    unknown = gate(action, broker).handle({'op': 'eval.attempt_status',
                                           'attempt_id': 'never-submitted'})
    assert 'result' not in unknown and 'error' in unknown


def test_an_attempt_id_a_handoff_claimed_cannot_be_submitted_straight_to_the_broker(connected):
    """The other half of v02lora-chain-20261117b: the Agent sent the handoff's
    attempt id straight to the Broker with eval.submit_attempt, and from then on
    the Broker held a submission the handoff had not recorded."""
    host, action, cli, write, broker = connected
    Raising(broker, landed=False).install()
    job = trained(cli, write)
    evaluate(cli, job, 'owned-eval', ok=False)
    answer = gate(action, broker).handle({'op': 'eval.submit_attempt', 'attempt_id': 'owned-eval',
                                          'kind': 'answers', 'rationale': 'direct', 'changed_surface': 'answers'})
    assert answer.get('ok') is False
    assert 'belongs to a training evaluation handoff' in json.dumps(answer)
    assert broker.submission_identity('owned-eval') is None
    # The handoff's own path still takes it.
    assert evaluate(cli, job, 'owned-eval')['result']['attempt_id'] == 'owned-eval'
