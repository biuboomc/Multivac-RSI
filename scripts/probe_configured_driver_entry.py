"""Normal local-process launch diagnostic; no paid inference or research evidence.

The 64-token bound is valid only for the companion fixed-response provider,
which ignores incoming text and emits at most 64 declared tokens per request.
It is deliberately not installed as a production bounds adapter.
"""
import json
import os
from pathlib import Path
import sys
from dataclasses import replace


def run_configured_probe(run, server, observed, args):
    from multivac_rsi.agent_driver import AgentDriverSpec
    from multivac_rsi.agent_process import AgentProcessSpec, run_agent_process
    from multivac_rsi.budget import LedgerKind
    from multivac_rsi.compute.backends.local import LocalProcessBackend
    from multivac_rsi.eval_contract import fixture_profile_path
    from multivac_rsi.host import Host
    from multivac_rsi.run_intent import RunIntent
    from multivac_rsi.runner.trace_evidence import AgentEvidenceSpec
    from multivac_rsi.spec import BudgetSpec, ComputeMode, FeedbackGranularity, TaskSpec, dev_open_role_table

    plugin_root=run/'diagnostic_plugin';plugin_root.mkdir()
    (plugin_root/'diagnostic_bounds.py').write_text('''class Bound:
    def __init__(self, marker): self.marker=marker
    def capabilities(self):
        return {'version':'multivac_rsi.driver_bound.v1','enforced_total_tokens':True,'protocols':['chat_completions']}
    def bound_request(self, operation, payload):
        if operation != '/chat/completions': raise ValueError('unexpected operation')
        return 64
    def close(self):
        from pathlib import Path
        Path(self.marker).write_text('closed\\n')
def create(*, driver, marker): return Bound(marker)
''',encoding='utf-8')
    dist=plugin_root/'multivac_rsi_diagnostic_bounds-0.0.0.dist-info';dist.mkdir()
    (dist/'METADATA').write_text('Metadata-Version: 2.1\nName: multivac-rsi-diagnostic-bounds\nVersion: 0.0.0\n')
    (dist/'entry_points.txt').write_text('[multivac_rsi.driver_bounds]\ndiagnostic-fixed-provider = diagnostic_bounds:create\n')
    sys.path.insert(0,str(plugin_root))
    marker=run/'diagnostic_plugin_closed.txt'
    worker=None
    backend=LocalProcessBackend(run/'units')
    if args.worker_launch_json:
        from multivac_rsi.compute.resolver import ComputeBackendResolver
        launch=json.loads(args.worker_launch_json.read_text())
        worker=dict(launch['agent']['worker'])
        worker['resources']={'cpu':2,'mem_gb':8,'disk_gb':20}
        worker['runtime_source_root']=str(Path(__file__).resolve().parent.parent)
        options=dict(launch['compute']['options'])
        options.update(rsi_host_root=str(run/'host'),transfer_temp_root=str(run/'transfer_temp'),
            job_prefix='driver-entry-proof',ready_timeout_s=600)
        backend=ComputeBackendResolver().create({'backend':launch['compute']['backend'],'options':options})
    task=TaskSpec(task_id='configured-driver-diagnostic',run_id=run.name,
        goal='Run the fixed infrastructure diagnostic.',domain='infrastructure',
        feedback=FeedbackGranularity.AGGREGATE,compute_mode=ComputeMode.INTERACTIVE_WORKER,
        budget=BudgetSpec(wall_s=900 if worker else 180,llm_tokens=128),roles=dev_open_role_table(train_gpu=0),isolation_label='dev-open')
    intent=RunIntent.from_mapping({'run_id':run.name,'task_id':task.task_id,'ownership':'agent_owned',
        'candidate_kind':'code','evaluation':{'adapter':'diagnostic-unused'},'stop':{'mode':'agent_decides'}})
    host=Host.create(task,backend,run/'host',run_intent=intent)
    # Explicit fixture satisfies launch wiring only; no evaluation is requested.
    host.bind_eval_session(profile=fixture_profile_path())
    paths=[str(Path(__file__).resolve().parent.parent/'src')]
    if args.sdk_path:paths.append(str(args.sdk_path.resolve()))
    paths.extend(p for p in os.environ.get('PYTHONPATH','').split(os.pathsep) if p)
    spec=AgentProcessSpec.from_mapping({'harness':'dsh','session_id':'configured-driver-diagnostic',
        'timeout_s':120,'driver':{'kind':'local_serve','base_url':f'http://127.0.0.1:{server.server_port}/v1',
            'model':'scripted-budget-provider','api_protocol':'chat_completions','timeout_s':60},
        'env':{'PYTHONPATH':os.pathsep.join(paths),'RSI_MAX_TOKENS':'128000',
            'DSH_PERMISSION_MODE':'danger-full-access','DSH_APPROVAL_POLICY':'never',
            'RSI_DSH_ESCALATION_FIELDS':'disabled','NO_PROXY':'localhost,127.0.0.1'},
        'evidence':AgentEvidenceSpec(native_trace='required',native_checkpoint='required').to_dict(),
        'driver_transport':{'kind':'budgeted_proxy','bounds_plugin':'diagnostic-fixed-provider',
            'options':{'marker':str(marker)}}})
    original=spec.driver.to_dict()
    jobs=[]
    try:
        if worker:
            from multivac_rsi.agent_worker import run_configured_worker
            transport={**dict(spec.driver_transport),'listen_host':'0.0.0.0',
                'advertise_host':worker['gate']['advertise_host']}
            environment=dict(spec.env)
            environment.pop('PYTHONPATH',None)  # The pinned image supplies SDK dependencies.
            environment['NO_PROXY']+=','+worker['gate']['advertise_host']
            spec=replace(spec,python=launch['agent'].get('python','python3'),timeout_s=600,
                env=environment,driver_transport=transport)
            def ready(compute,lease):
                job=backend._job(host.gateway._live[lease].handle)
                jobs.append({'lease_id':str(lease),'job_name':job.job_name})
                (run/'live_handle.json').write_text(json.dumps(jobs)+'\n')
            session=run_configured_worker(host,spec,worker,stage_dir=host.workspace,on_ready=ready)
        else:
            session=run_agent_process(host,spec)
        remaining=host.budget.remaining().llm_tokens
        settled=len(host.ledger.of_kind(LedgerKind.LLM))
    finally:
        host.close()
        sys.path.remove(str(plugin_root))
    expected='driver_usage_unresolved' if args.fault_mode=='truncated' else 'budget_exhausted'
    checkpoint=session.get('native_checkpoint',{})
    checks={'typed_stop':session.get('stop')==expected,'checkpoint_retained':checkpoint.get('retained') is True,
        'generation_allowance_preserved':observed['allowances']==([128000] if args.fault_mode=='truncated' else [128000,128000]),
        'no_extra_upstream_request':observed['upstream_requests']==(1 if args.fault_mode=='truncated' else 2),
        'settled_usage':settled==(0 if args.fault_mode=='truncated' else 2),
        'remaining_budget':remaining==(64 if args.fault_mode=='truncated' else 0),
        'original_driver_unchanged':spec.driver.to_dict()==original,'plugin_closed':marker.is_file(),
        'gate_closed':host._agent_gate is None}
    if worker:
        checks['leases_released']=bool(jobs) and all(live.rec.state.value=='RELEASED' for live in host.gateway._live.values())
    return {'ok':all(checks.values()),'entry':'run_configured_worker' if worker else 'run_agent_process','run':run.name,'checks':checks,
        'session':session,**observed,'remaining_tokens':remaining,'settled_requests':settled,
        'fault_mode':args.fault_mode,'evaluation_calls':0,'isolation':'dev-open','jobs':jobs}
