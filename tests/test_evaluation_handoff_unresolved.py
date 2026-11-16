"""A handoff whose dispatch raised: observing it is the way out.

``EvaluationHandoffs`` latches an acknowledgment whose ``submit_artifact``
call raised, so that uncertainty never causes a redispatch. What was missing
was any way for the Agent to *resolve* that latch: the refusal told it to
"observe the original attempt", the only code that cleared the latch was the
restore path, and an Agent that hit it spent the rest of its generation being
refused -- which is exactly what happened in run v02lora-chain-20261116e, where
``eval.wait --timeout 30`` kept timing out against an evaluation that brings up
its own server, the first dispatch raised, and the generation ended with no
candidate at all.

So an observation now reconciles it, against the Broker, and the two answers
differ: a submission the Broker holds is acknowledged from what the Broker
says, and a submission it does not hold frees the identity for exactly one
more attempt -- which is not a redispatch, because the dispatch is known not
to have landed.
"""
import json

import pytest

from rsiplat.agent_gate import AgentGateHandler
from test_configured_training import prepared  # noqa: F401  (fixture)
from test_training_agent_entry import entry  # noqa: F401  (fixture)
from test_training_evaluation_handoff import connected, evaluate  # noqa: F401  (fixture)


class Raising:
    """The Broker, with a dispatch whose call raises.

    ``landed`` decides what the Agent is left with: a submission the Broker
    recorded before the call failed, or no submission at all.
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
            raise RuntimeError('observation timed out while acknowledging the submission')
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


def test_a_dispatch_that_never_reached_the_broker_is_freed_by_observing_it(connected):
    host, action, cli, write, broker = connected
    dispatch = Raising(broker, landed=False).install()
    job = trained(cli, write)

    assert dispatch.dispatched == 0
    evaluate(cli, job, 'owned-eval', ok=False)

    # Refused, and the refusal names the call that resolves it rather than
    # asking for an observation the Agent cannot identify.
    refused = cli('evaluate', job, '--attempt-id', 'owned-eval',
                  '--rationale', 'Agent selected this trained candidate',
                  '--changed-surface', 'training_data', ok=False)
    assert 'eval.attempt_status' in json.dumps(refused)
    assert 'owned-eval' in json.dumps(refused)

    # Observing it asks the Broker, which holds nothing under this identity.
    seen = observe(action, broker, 'owned-eval')
    assert seen['handoff_reconciled'] == {'owned-eval': 'absent'}
    assert seen['submission_absent'] is True

    # So submitting it again is a first attempt, and it is evaluated.
    accepted = evaluate(cli, job, 'owned-eval')['result']
    assert accepted['attempt_id'] == 'owned-eval'
    assert broker.wait_attempt({'attempt_id': 'owned-eval', 'timeout_s': 60})['status'] == 'completed'
    assert dispatch.dispatched == 1, 'the failed call never reached the Broker'


def test_a_dispatch_that_landed_is_acknowledged_by_observing_it(connected):
    host, action, cli, write, broker = connected
    dispatch = Raising(broker, landed=True).install()
    job = trained(cli, write)

    evaluate(cli, job, 'owned-eval', ok=False)
    assert dispatch.dispatched == 1

    seen = observe(action, broker, 'owned-eval')
    assert seen['handoff_reconciled'] == {'owned-eval': 'acknowledged'}
    assert 'submission_absent' not in seen
    assert seen['attempt_id'] == 'owned-eval'

    # The acknowledgment is sealed from what the Broker says, so a further
    # submission reports it instead of dispatching a second one.
    again = evaluate(cli, job, 'owned-eval')['result']
    assert again['accepted'] is True
    assert dispatch.dispatched == 1, 'an acknowledged submission is never dispatched again'
    assert broker.wait_attempt({'attempt_id': 'owned-eval', 'timeout_s': 60})['status'] == 'completed'


def test_the_allowance_is_one_submission_and_an_observation_each_time(connected):
    """A freed identity that fails again is latched again, not freed again."""
    host, action, cli, write, broker = connected
    dispatch = Raising(broker, landed=False, times=2).install()
    job = trained(cli, write)

    evaluate(cli, job, 'owned-eval', ok=False)
    assert observe(action, broker, 'owned-eval')['handoff_reconciled'] == {'owned-eval': 'absent'}
    evaluate(cli, job, 'owned-eval', ok=False)
    refused = cli('evaluate', job, '--attempt-id', 'owned-eval',
                  '--rationale', 'Agent selected this trained candidate',
                  '--changed-surface', 'training_data', ok=False)
    assert 'eval.attempt_status' in json.dumps(refused)

    # And the second observation frees it once more, for a dispatch that now
    # succeeds: the allowance is per observation, never standing.
    assert observe(action, broker, 'owned-eval')['handoff_reconciled'] == {'owned-eval': 'absent'}
    evaluate(cli, job, 'owned-eval')
    assert dispatch.dispatched == 1
    assert broker.wait_attempt({'attempt_id': 'owned-eval', 'timeout_s': 60})['status'] == 'completed'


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


def test_the_journal_records_what_the_observation_resolved(connected):
    host, action, cli, write, broker = connected
    Raising(broker, landed=False).install()
    job = trained(cli, write)
    evaluate(cli, job, 'owned-eval', ok=False)
    observe(action, broker, 'owned-eval')
    evaluate(cli, job, 'owned-eval')

    events = [json.loads(line) for line in
              (host.run_dir / 'monitor_trajectory.jsonl').read_text().splitlines()]
    kinds = [row['event'] for row in events if row['event'].startswith('evaluation_handoff')]
    assert 'evaluation_handoff_observed' in kinds
    assert 'evaluation_handoff_redispatched' in kinds
    observed = next(row for row in events if row['event'] == 'evaluation_handoff_observed')
    assert observed['attempt_id'] == 'owned-eval' and observed['outcome'] == 'absent'
