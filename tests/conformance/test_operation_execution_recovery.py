"""Original CPU execution collection after a new Host; no real ML library proof."""
from dataclasses import replace
from types import SimpleNamespace
import json,sys
import pytest
from conftest import make_task
from test_configured_training import prepared,plan_for
from test_trl_training import prepared as trl_prepared,plan_for as trl_plan_for
from test_durable_compute_retention import RetainingFixture
from multivac_rsi.host import Host
from multivac_rsi.operation_evidence import OperationEvidence
from multivac_rsi.operation_execution_recovery import OperationExecutionRecovery
from multivac_rsi.compute.lease import LeaseSpec,Role,LeaseRejected
from multivac_rsi.training import TRAINING_BOOTSTRAP,prepare_training_request
from multivac_rsi.compute.backend import BackendObservationError
from multivac_rsi.compute.execution import ExecutionObservation
from multivac_rsi.service_execution import ServiceExecutionFailed,ServiceExecutionCancelled


def prepare(host,kind,payload,inputs):
    root=host.run_dir/'control'/kind;root.mkdir()
    evidence=OperationEvidence(kind=kind,root=root,authority={'run':host.authority.fingerprint,'protocol':'CPU'})
    sha=evidence.commit('one','a'*64,payload,inputs)
    service=host.agent_context().train if kind=='training' else host.agent_context().infer
    _,capture=service.with_receipt_capture()
    capture.bind_operation(evidence,'one',sha,host.trajectory_journal())
    return evidence,sha,capture


def recovery(evidence,sha,host):
    return OperationExecutionRecovery(evidence=evidence,identifier='one',manifest_sha256=sha,
        artifacts=host.artifacts,ledger=host.ledger,retention_journal=host.gateway.retention_journal)


@pytest.mark.parametrize('algorithm',['sft','dpo'])
def test_original_training_plan_collected_without_resubmission(prepared,tmp_path,algorithm):
    previous,adapter,refs,_=prepared
    task=replace(previous.task,extra={**previous.task.extra,'service_execution':{'train':{'mode':'tracked','poll_interval_s':.01}}})
    backend=RetainingFixture(tmp_path/'retained-units');old=Host.create(task,backend,tmp_path/'retained-run');resumed=None
    try:
        refs={key:old.artifacts.add_path(previous.artifacts.resolve(ref)) for key,ref in refs.items()}
        plan=plan_for(old,adapter,refs,algorithm)
        evidence,sha,capture=prepare(old,'training',{'plan':plan.to_dict(),'parent':None},plan.input_refs())
        compute=capture.compute;lease=compute.request(plan.lease);compute.wait(lease,'READY',2)
        for name,ref in plan.input_refs().items():compute.put(lease,ref,'/job/training/inputs/'+name)
        request=old.artifacts.add_text(json.dumps(plan.to_dict()),'request.json');compute.put(lease,request,'/job/training/request.json')
        backend.lose_ack=True
        with pytest.raises(BackendObservationError):compute.begin_execution(lease,'service-command',
            [plan.python,'-c',TRAINING_BOOTSTRAP,'/job/training/request.json'],plan.lease.timeout_s,env=dict(plan.env))
        prepared_recovery=recovery(evidence,sha,old)
        old.gateway._live.clear()
        resumed=Host.create(old.task,backend,old.run_dir,resume=True)
        handles=prepared_recovery.attach(resumed)
        assert prepared_recovery.attach(resumed)[lease] is handles[lease]
        with pytest.raises(LeaseRejected):resumed.agent_context().compute.get(lease,'/job/training/output')
        collector=resumed.agent_context().train.for_restored_compute(handles[lease])
        result=collector.collect_plan(plan,lease,prepared_recovery.command(lease))
        assert result.ok and backend.starts==1 and backend.provisions==1
        assert result.candidate.meta['training_plan_sha256']==plan.sha256
        assert (resumed.artifacts.resolve(result.candidate.artifacts[0])/'model.safetensors').read_bytes()==b'protocol-produced-weights'
        assert resumed.host_compute().release(lease)==result.receipt
    finally:
        backend.pool.shutdown(wait=True)
        if resumed:resumed.close()
        old.close()


def test_a_collected_training_job_still_reports_what_the_filter_dropped(trl_prepared,tmp_path):
    """The receipt of a resumed job says how much of the dataset did not fit.

    The collected path is the one a run takes after the controller was
    restarted, which is exactly when a reader has least other evidence. It
    computed the filter's note and returned a TrainResult without it, so
    state.json carried no data_length_filter at all -- the samples were dropped
    and the count was dropped with them.

    The TRL adapter is used here because it is the one that declares a
    length_filter; the configured adapter above declares none, which is why
    that test sees None.
    """
    previous,adapter,refs,_=trl_prepared
    task=replace(previous.task,extra={**previous.task.extra,'service_execution':{'train':{'mode':'tracked','poll_interval_s':.01}}})
    backend=RetainingFixture(tmp_path/'retained-units');old=Host.create(task,backend,tmp_path/'retained-run');resumed=None
    try:
        refs={key:old.artifacts.add_path(previous.artifacts.resolve(ref)) for key,ref in refs.items()}
        plan=trl_plan_for(old,adapter,refs)
        assert plan.length_filter is not None,'this test is about the adapter that declares one'
        evidence,sha,capture=prepare(old,'training',{'plan':plan.to_dict(),'parent':None},plan.input_refs())
        compute=capture.compute;lease=compute.request(plan.lease);compute.wait(lease,'READY',2)
        for name,ref in plan.input_refs().items():compute.put(lease,ref,'/job/training/inputs/'+name)
        request=old.artifacts.add_text(json.dumps(plan.to_dict()),'request.json');compute.put(lease,request,'/job/training/request.json')
        backend.lose_ack=True
        with pytest.raises(BackendObservationError):compute.begin_execution(lease,'service-command',
            [plan.python,'-c',TRAINING_BOOTSTRAP,'/job/training/request.json'],plan.lease.timeout_s,env=dict(plan.env))
        prepared_recovery=recovery(evidence,sha,old)
        old.gateway._live.clear()
        resumed=Host.create(old.task,backend,old.run_dir,resume=True)
        handles=prepared_recovery.attach(resumed)
        collector=resumed.agent_context().train.for_restored_compute(handles[lease])
        result=collector.collect_plan(plan,lease,prepared_recovery.command(lease))
        assert result.ok
        assert result.data_filter is not None,'the collected path dropped this on the floor'
        assert result.data_filter['samples']==4 and result.data_filter['kept']==4
        assert result.data_filter['dropped_over_length']['count']==0
    finally:
        backend.pool.shutdown(wait=True)
        if resumed:resumed.close()
        old.close()


@pytest.fixture
def original_inference(tmp_path):
    backend=RetainingFixture(tmp_path/'units')
    task=make_task(strict=False,train_gpu=0,extra={'service_execution':{'infer':{'mode':'tracked','poll_interval_s':.01}}})
    old=Host.create(task,backend,tmp_path/'run')
    source=old.artifacts.add_text('question','input.txt')
    evidence,sha,capture=prepare(old,'inference',{'model_id':'fixture'},{'input':source})
    compute=capture.compute;lease=compute.request(LeaseSpec(Role.INFER,'cpu-label',60,gpu=0));compute.wait(lease,'READY',2)
    compute.put(lease,source,'/job/input.txt')
    script="from pathlib import Path\np=Path('job/out');p.mkdir(parents=True);(p/'answer.txt').write_text(Path('job/input.txt').read_text().upper())"
    compute.begin_execution(lease,'service-command',[sys.executable,'-c',script],30)
    try:yield old,backend,lease,evidence,sha
    finally:backend.pool.shutdown(wait=True);old.close()


def test_original_inference_output_collected_with_same_usage_identity(original_inference):
    old,backend,lease,evidence,sha=original_inference
    prepared_recovery=recovery(evidence,sha,old);old.gateway._live.clear()
    resumed=Host.create(old.task,backend,old.run_dir,resume=True)
    try:
        compute=prepared_recovery.attach(resumed)[lease]
        collector=resumed.agent_context().infer.for_restored_compute(compute)
        result=collector.collect(lease,prepared_recovery.command(lease,'service-command'))
        assert result.ok and backend.provisions==1 and backend.starts==1
        assert (resumed.artifacts.resolve(result.outputs)/'answer.txt').read_text()=='QUESTION'
        assert resumed.host_compute().release(lease)==result.receipt
        with pytest.raises(ValueError):prepared_recovery.command(lease,'missing')
    finally:resumed.close()


@pytest.mark.parametrize('corruption',['scope','missing_agent_scope','semantic','request','spec','untracked'])
def test_preflight_rejects_mismatched_retained_operation_before_attach(original_inference,monkeypatch,corruption):
    old,backend,lease,evidence,sha=original_inference
    journal=old.gateway.retention_journal;original=journal.load
    def altered(lid):
        data=original(lid);snapshot=data['payload']
        if corruption=='scope':snapshot['lease']['service_owner']['job_id']='other'
        elif corruption=='missing_agent_scope':snapshot['lease']['service_owner']=None
        elif corruption=='semantic':snapshot['executions']['semantic_bindings']['service-command']='f'*64
        elif corruption=='request':snapshot['executions']['tracker']['executions'][0]['request_sha256']='f'*64
        elif corruption=='spec':snapshot['lease']['spec']['image']='other'
        else:data['stage']='untracked'
        return data
    monkeypatch.setattr(journal,'load',altered)
    with pytest.raises((ValueError,BackendObservationError)):recovery(evidence,sha,old)
    assert backend.attachments==0 and backend.provisions==1 and backend.starts==1


def test_changed_binding_evidence_after_preflight_cannot_attach(original_inference):
    old,backend,lease,evidence,sha=original_inference
    prepared_recovery=recovery(evidence,sha,old)
    path=evidence.control_directory_for('one')/'compute'/lease/'lease.json';path.write_text('{}')
    with pytest.raises(ValueError):prepared_recovery.attach(old)
    assert backend.attachments==0 and backend.provisions==1


@pytest.mark.parametrize('state,error',[('failed',ServiceExecutionFailed),('cancelled',ServiceExecutionCancelled)])
def test_observed_terminal_failure_releases_without_publishing_outputs(original_inference,monkeypatch,state,error):
    old,backend,lease,evidence,sha=original_inference
    prepared_recovery=recovery(evidence,sha,old);old.gateway._live.clear()
    resumed=Host.create(old.task,backend,old.run_dir,resume=True)
    try:
        compute=prepared_recovery.attach(resumed)[lease]
        monkeypatch.setattr(backend,'observe_execution',lambda resource,handle:ExecutionObservation(handle,state))
        service=resumed.agent_context().infer.for_restored_compute(compute)
        with pytest.raises(error):service.collect(lease,'service-command')
        assert resumed.host_compute().state(lease).terminal and backend.starts==1 and backend.provisions==1
    finally:resumed.close()


def test_partial_attachment_is_not_reported_as_success(original_inference,monkeypatch):
    old,backend,_,evidence,sha=original_inference
    prepared_recovery=recovery(evidence,sha,old);old.gateway._live.clear()
    resumed=Host.create(old.task,backend,old.run_dir,resume=True)
    def unknown(*args):raise BackendObservationError('attachment observation unavailable')
    monkeypatch.setattr(backend,'attach_resource',unknown)
    try:
        with pytest.raises(BackendObservationError):prepared_recovery.attach(resumed)
        with pytest.raises(BackendObservationError,match='remains unresolved'):prepared_recovery.attach(resumed)
        assert backend.provisions==1 and backend.starts==1 and not resumed.gateway._live
    finally:
        for resource in backend.admissions:backend.destroy(resource)
        resumed.close()


def test_the_count_lands_in_the_field_a_run_s_own_files_carry(trl_prepared, tmp_path):
    """control/training/<job>/state.json, under data_length_filter.

    The collected TrainResult above is one end and this is the other: the
    projection that becomes state.json, given that result's own note. Nothing
    in between but one assignment, and the field is sealed with the rest of the
    terminal body, so an operator and the Agent read the same number.

    It is the platform's field, not the Agent's rationale. A protocol that asks
    the Agent to drop its own over-length episodes and write the count in free
    text cannot be checked by anything.
    """
    from types import SimpleNamespace

    from multivac_rsi.training_action import TrainingAction

    previous, adapter, refs, _ = trl_prepared
    plan = trl_plan_for(previous, adapter, refs)
    note = {"max_length": 256, "samples": 4, "kept": 3,
            "dropped_over_length": {"count": 1, "fraction": 0.25, "rows": [],
                                    "longest_dropped_tokens": 900},
            "longest_sample_tokens": 900, "max_dropped_fraction": 0.5, "rebound": True}
    entry = {"id": "round-7", "state": "completed", "plan": plan, "manifest_sha256": "a" * 64,
             "candidate": None, "usage": None, "data_filter": note}
    # ``_project`` reads only its entry, so it needs no constructed action.
    projected = TrainingAction._project(SimpleNamespace(), entry)
    assert projected["data_length_filter"] == note
    assert projected["data_length_filter"]["dropped_over_length"]["count"] == 1
    # And the Agent sees the same projection, so it can act on the number
    # instead of being asked to produce it.
    seen = TrainingAction._agent_view(SimpleNamespace(_project=lambda e: projected), entry)
    assert seen["data_length_filter"]["dropped_over_length"]["count"] == 1


def test_the_field_the_receipt_reads_is_one_a_rename_cannot_hide():
    """``TrainResult.data_filter`` is declared, so losing it is a failure here.

    ``_run`` reads ``result.data_filter`` directly. That is the point: with a
    ``getattr(..., None)`` a rename would reach the receipt as "no filter ran",
    which is indistinguishable from an adapter that declares no filter -- and
    an absence nobody can tell from a legitimate absence is not evidence. This
    test names the field so the rename shows up in one place with a reason
    attached, rather than as a quiet None in a job's state.json.
    """
    import dataclasses

    from multivac_rsi.services import TrainResult

    fields = {field.name: field for field in dataclasses.fields(TrainResult)}
    assert "data_filter" in fields, (
        "_run reads result.data_filter; renaming it here turns every training "
        "receipt's drop count into an AttributeError, which is the intended "
        "failure, but this assertion is where to start reading")
    assert fields["data_filter"].default is None


def test_a_failed_job_carries_the_count_that_explains_it(trl_prepared, tmp_path):
    """The other path the count has to survive: the job that did not finish.

    ``_run`` assigns ``entry['data_filter']`` from the result before it looks at
    ``result.ok``, so a refusal carries it -- and a refusal is the case where
    the count matters most, because at the default threshold the drop is why
    the job failed. This drives ``_persist``, not just ``_project``: the body it
    writes to ``control/training/<job>/state.json`` is the same body it hands to
    ``seal_terminal``, so the number an operator reads is the number the seal
    covers, and neither is a later edit of the other.
    """
    import json as _json
    from types import SimpleNamespace

    from multivac_rsi.training_action import TrainingAction

    previous, adapter, refs, _ = trl_prepared
    plan = trl_plan_for(previous, adapter, refs)
    note = {"max_length": 256, "samples": 4, "kept": 0,
            "dropped_over_length": {"count": 4, "fraction": 1.0, "rows": [],
                                    "longest_dropped_tokens": 9000},
            "longest_sample_tokens": 9000, "max_dropped_fraction": 0.0, "rebound": False}
    entry = {"id": "round-9", "state": "failed", "plan": plan, "manifest_sha256": "a" * 64,
             "candidate": None, "usage": None, "data_filter": note, "binding": "b" * 64}
    sealed = {}

    def seal_terminal(job_id, manifest, body, artifacts):
        sealed["job_id"] = job_id
        sealed["body"] = _json.loads(_json.dumps(body))
        return "c" * 64

    action = SimpleNamespace(root=tmp_path, evidence=SimpleNamespace(seal_terminal=seal_terminal),
                             _project=lambda e: TrainingAction._project(SimpleNamespace(), e))
    TrainingAction._persist(action, entry)

    written = _json.loads((tmp_path / "round-9" / "state.json").read_text(encoding="utf-8"))
    assert written["state"] == "failed"
    assert written["failure"]["code"] == "training_failed"
    assert written["data_length_filter"]["dropped_over_length"]["count"] == 4
    assert written["data_length_filter"]["kept"] == 0
    assert sealed["job_id"] == "round-9"
    # Not "both carry the count": the same body, field for field. Checking one
    # field in each copy leaves every other field free to differ between what
    # the seal covers and what the file says, and a receipt whose sealed body
    # is not the body on disk is not evidence of anything. The only difference
    # the writer is allowed is terminal_sha256, which cannot be inside the
    # body it is the digest of.
    assert written == {**sealed["body"], "terminal_sha256": "c" * 64}
    assert "terminal_sha256" not in sealed["body"]
    assert written["terminal_sha256"] == "c" * 64


def test_a_job_whose_plan_declared_no_filter_carries_no_such_field(trl_prepared):
    """Absent, not zero: a job that measured nothing must not claim it dropped nothing."""
    from types import SimpleNamespace

    from multivac_rsi.training_action import TrainingAction

    previous, adapter, refs, _ = trl_prepared
    plan = trl_plan_for(previous, adapter, refs)
    entry = {"id": "round-8", "state": "completed", "plan": plan, "manifest_sha256": "a" * 64,
             "candidate": None, "usage": None, "data_filter": None}
    assert "data_length_filter" not in TrainingAction._project(SimpleNamespace(), entry)


def test_a_restored_job_carries_the_count_its_state_file_still_holds(trl_prepared, tmp_path):
    """The restore path, executed. It had no test anywhere before this one.

    ``validate_retained_snapshots`` rebuilds the in-memory job table from the
    sealed terminal snapshots after a controller restart. ``_project`` writes
    ``data_length_filter`` only when the entry carries it, so a restore that
    dropped the field would make ``train.status`` report no filter for a job
    whose state.json still holds one -- and the next ``_persist`` would then
    write that absence back over it. The field would be gone, from a file that
    had it, with nothing failing.
    """
    from multivac_rsi.training_action import TrainingAction
    from multivac_rsi.training import TrainingRecipePolicy
    from test_trl_training import RECIPE

    previous, adapter, refs, _ = trl_prepared
    policy = TrainingRecipePolicy(base_recipe=RECIPE, mutable_fields=("/max_steps",))
    plan = prepare_training_request(adapter, policy=policy, changes={},
                                    model=refs["model"], data=refs["data"],
                                    artifacts=previous.artifacts)
    note = {"max_length": 256, "samples": 4, "kept": 3,
            "dropped_over_length": {"count": 1, "fraction": 0.25, "rows": [],
                                    "longest_dropped_tokens": 900},
            "longest_sample_tokens": 900, "max_dropped_fraction": 0.5, "rebound": True}
    state = {"job_id": "round-11", "state": "failed", "plan_sha256": plan.sha256,
             "manifest_sha256": "a" * 64, "terminal_sha256": "b" * 64, "candidate": None,
             "usage": None, "resource_receipts": [], "compute_bindings": [],
             "data_length_filter": note}
    snapshot = {"state": state, "terminal": {"outputs": []},
                "manifest": {"binding_sha256": "d" * 64,
                             "payload": {"plan": plan.to_dict(), "parent": None,
                                         "request": {}}}}

    restored = TrainingAction.validate_retained_snapshots(
        [snapshot], adapter=adapter, policy=policy, allow_model_evolution=False)
    entry = restored["round-11"]
    assert entry["data_filter"] == note
    # And therefore the projection a status call returns carries it, which is
    # the thing an operator and the Agent actually read.
    projected = TrainingAction._project(SimpleNamespace(), entry)
    assert projected["data_length_filter"]["dropped_over_length"]["count"] == 1


def test_a_restored_job_that_never_had_a_count_still_has_none(trl_prepared):
    """Absent stays absent: a restore must not invent a filter that never ran."""
    from multivac_rsi.training_action import TrainingAction
    from multivac_rsi.training import TrainingRecipePolicy
    from test_trl_training import RECIPE

    previous, adapter, refs, _ = trl_prepared
    policy = TrainingRecipePolicy(base_recipe=RECIPE, mutable_fields=("/max_steps",))
    plan = prepare_training_request(adapter, policy=policy, changes={},
                                    model=refs["model"], data=refs["data"],
                                    artifacts=previous.artifacts)
    state = {"job_id": "round-12", "state": "failed", "plan_sha256": plan.sha256,
             "manifest_sha256": "a" * 64, "terminal_sha256": "b" * 64, "candidate": None,
             "usage": None, "resource_receipts": [], "compute_bindings": []}
    snapshot = {"state": state, "terminal": {"outputs": []},
                "manifest": {"binding_sha256": "d" * 64,
                             "payload": {"plan": plan.to_dict(), "parent": None,
                                         "request": {}}}}
    restored = TrainingAction.validate_retained_snapshots(
        [snapshot], adapter=adapter, policy=policy, allow_model_evolution=False)
    assert restored["round-12"]["data_filter"] is None
    assert "data_length_filter" not in TrainingAction._project(
        SimpleNamespace(), restored["round-12"])
