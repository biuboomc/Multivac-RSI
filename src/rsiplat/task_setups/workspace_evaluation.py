"""Bind any configured evaluator to a Compute-provided Agent workspace."""
from pathlib import Path

from rsiplat.adapters import ArtifactStoreAdapter, ComputeClientAdapter
from rsiplat.eval_broker import EvalBroker
from rsiplat.evaluation_runtime import EvaluationRuntimeContext


class WorkspaceEvaluationTaskSetup:
    evaluation_binding='worker_ready'

    def prepare_package(self,package):
        return package

    def prepare_agent(self,host,package):
        return host.workspace

    def bind_worker(self,host,package,compute,lease):
        root=Path(compute.host_mount_path(lease)).resolve(strict=True)
        if root.parent!=host.run_dir.resolve() or not root.is_dir():
            raise ValueError('evaluation workspace must be a separate direct run child')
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

    def finalize(self,host,package,report):
        if report.get('ok') is not True:
            return {'ok':False,'reason':'Agent session did not complete'}
        broker=host._eval_broker
        if broker is None or not broker._selected_attempt_id:
            return {'ok':False,'reason':'Agent did not select a completed candidate'}
        broker.selected_payload_path()
        return {'ok':True,'selected_attempt_id':broker._selected_attempt_id}

    def close(self,host):
        pass
