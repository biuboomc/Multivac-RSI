"""Bind any configured evaluator to a Compute-provided Agent workspace."""

from multivac_rsi.adapters import ArtifactStoreAdapter, ComputeClientAdapter
from multivac_rsi.eval_broker import EvalBroker
from multivac_rsi.evaluation_runtime import EvaluationRuntimeContext
from multivac_rsi.task_setups.submission_workspace import resolve_submission_workspace,publish_submission_workspace


class WorkspaceEvaluationTaskSetup:
    evaluation_binding='worker_ready'

    def prepare_package(self,package):
        return package

    def prepare_agent(self,host,package):
        return host.workspace

    def bind_worker(self,host,package,compute,lease):
        root,agent_root=resolve_submission_workspace(host,compute,lease)
        context=EvaluationRuntimeContext(
            compute=ComputeClientAdapter(host.host_compute()),
            artifacts=ArtifactStoreAdapter(host.artifacts),
            journal=host.trajectory_journal(),run_dir=host.run_dir)
        # Reuse the registry assembled from the run's explicit plugin choices.
        broker=EvalBroker.open_from_package(package,workroot=root,
            run_dir=host.run_dir/'heval',journal=host.trajectory_journal(),
            adapter_registry=host.adapter_registry,
            runtime_context=context)
        host.bind_eval_session(broker=broker)
        # Staging happens after worker binding. Publish only the worker side
        # of the mapping; candidate paths are relative to that root, not to
        # the harness working directory or any private Host path.
        publish_submission_workspace(host.workspace,agent_root)

    def finalize(self,host,package,report):
        if report.get('ok') is not True:
            return {'ok':False,'reason':'Agent session did not complete'}
        broker=host.evaluation_session()
        if broker is None or not broker.selected_attempt_id:
            return {'ok':False,'reason':'Agent did not select a completed candidate'}
        broker.selected_payload_path()
        return {'ok':True,'selected_attempt_id':broker.selected_attempt_id}

    def close(self,host):
        pass
