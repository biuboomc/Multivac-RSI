"""Recover accepted and lost-ack submissions by observing the original Broker."""
import pytest
from multivac_rsi.host import Host
from multivac_rsi.eval_broker import EvalBroker
from multivac_rsi.training_action import TrainingAction
from multivac_rsi.evaluation_runtime import CommandEvaluationAdapter
from multivac_rsi.task_actions import TaskActionError
from test_training_evaluation_handoff import connected,evaluate
from test_training_agent_entry import entry
from test_configured_training import prepared
from test_eval_broker_adapter import _external_package
from test_terminal_operation_recovery import cli_for


@pytest.mark.parametrize('lost_ack',[False,True])
def test_cold_recovery_observes_original_attempt_without_scoring_again(connected,monkeypatch,lost_ack):
    old,action,cli,write,broker=connected
    write('request.json');cli('submit','--path','request.json','--request-id','one');cli('wait','one')
    if lost_ack:
        original=broker.submit_artifact
        def interrupted(*args,**kwargs):
            original(*args,**kwargs)
            raise ConnectionError('acknowledgment lost after dispatch')
        monkeypatch.setattr(broker,'submit_artifact',interrupted)
        evaluate(cli,'one','eval-one',ok=False)
    else:evaluate(cli,'one','eval-one')
    assert broker.wait_attempt({'attempt_id':'eval-one','timeout_s':30})['status']=='completed'
    old.close()
    resumed=Host.create(old.task,old.backend,old.run_dir,resume=True)
    def rescore(*args,**kwargs):raise AssertionError('recovery cannot score again')
    monkeypatch.setattr(CommandEvaluationAdapter,'score',rescore)
    try:
        restored_broker=EvalBroker.open_from_package(_external_package(broker.evaluation_target),workroot=resumed.workspace,
            run_dir=resumed.run_dir/'heval',journal=resumed.trajectory_journal(),resume=True)
        resumed.bind_eval_session(broker=restored_broker)
        restored=TrainingAction(adapter=action.adapter,service=resumed.agent_context().train,artifacts=resumed.artifacts,
            model=action.model,policy=action.policy,workroot=resumed.workspace,run_dir=action.root,
            journal=resumed.trajectory_journal(),fixed_inputs=action.fixed_inputs,restore_terminal=True,ledger=resumed.ledger,
            startup_authority={'run':resumed.authority.fingerprint,'fixture':'training-protocol'})
        restored.bind_evaluator(restored_broker);resumed.bind_training_action(restored)
        native=cli_for(resumed,'train')
        result=native('evaluate','one','--attempt-id','eval-one','--rationale','Agent selected this trained candidate',
            '--changed-surface','training_data')
        assert result['status']=='completed'
        assert len(restored_broker._history)==1 and not resumed.gateway._live
        assert restored_broker.selected_attempt_id is None
    finally:resumed.close()


def test_unconfirmed_submission_survives_restart_without_redispatch(connected,monkeypatch):
    host,action,cli,write,broker=connected
    write('request.json');cli('submit','--path','request.json','--request-id','one');cli('wait','one')
    def interrupted(*args,**kwargs):raise ConnectionError('unknown dispatch outcome')
    monkeypatch.setattr(broker,'submit_artifact',interrupted)
    evaluate(cli,'one','unknown',ok=False);action.close()
    restored=TrainingAction(adapter=action.adapter,service=host.agent_context().train,artifacts=host.artifacts,
        model=action.model,policy=action.policy,workroot=host.workspace,run_dir=action.root,journal=host.trajectory_journal(),
        fixed_inputs=action.fixed_inputs,restore_terminal=True,ledger=host.ledger,
        startup_authority={'run':host.authority.fingerprint,'fixture':'training-protocol'})
    try:
        restored.bind_evaluator(broker)
        with pytest.raises(TaskActionError,match='unresolved'):restored.evaluate({'job_id':'one','attempt_id':'unknown',
            'rationale':'Agent selected this trained candidate','changed_surface':'training_data'})
        assert not broker._history and not broker._pending_evaluations
    finally:restored.close()


def test_accepted_handoff_requires_matching_broker_source_on_restore(connected,monkeypatch):
    host,action,cli,write,broker=connected
    write('request.json');cli('submit','--path','request.json','--request-id','one');cli('wait','one')
    evaluate(cli,'one','eval-one');broker.wait_attempt({'attempt_id':'eval-one','timeout_s':30});action.close()
    identity=broker.submission_identity('eval-one')
    monkeypatch.setattr(broker,'submission_identity',lambda _: {**identity,'changed_surface':'other'})
    restored=TrainingAction(adapter=action.adapter,service=host.agent_context().train,artifacts=host.artifacts,
        model=action.model,policy=action.policy,workroot=host.workspace,run_dir=action.root,journal=host.trajectory_journal(),
        fixed_inputs=action.fixed_inputs,restore_terminal=True,ledger=host.ledger,
        startup_authority={'run':host.authority.fingerprint,'fixture':'training-protocol'})
    try:
        with pytest.raises(ValueError,match='metadata differs'):restored.bind_evaluator(broker)
        assert len(broker._history)==1
    finally:restored.close()
