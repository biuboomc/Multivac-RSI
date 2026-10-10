"""Bind any configured evaluator to a Compute-provided Agent workspace."""
import json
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
        agent_root=compute.agent_mount_path(lease)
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
        rsi=host.workspace/'.rsi'
        rsi.mkdir(exist_ok=True)
        (rsi/'submission_workspace.json').write_text(json.dumps({
            'schema_version':'rsiplat.submission_workspace.v1',
            'workspace':agent_root,'path_mode':'workspace_relative'},indent=2)+'\n',encoding='utf-8')
        brief=rsi/'opening_brief.md'
        original=brief.read_text(encoding='utf-8') if brief.is_file() else ''
        brief.write_text(original+'\n\nSubmission workspace: '+json.dumps(agent_root)+
            '. Write candidate files under this directory. Submit paths relative to this '
            'directory, without its prefix. The harness current directory can differ.\n',encoding='utf-8')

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
