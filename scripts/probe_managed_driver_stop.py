"""Actual SDK sees a stopped Compute-bound service; no inference/GPU/API calls.

The deployment lease is a local dev-only unit; no model server is started.
The fixed diagnostic proves early refusal and checkpoint retention only.
"""
import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import uuid

parser=argparse.ArgumentParser()
parser.add_argument('--output-root',type=Path,required=True)
parser.add_argument('--sdk-path',type=Path)
args=parser.parse_args()
if args.sdk_path:sys.path.insert(0,str(args.sdk_path.resolve()))

from deepseek_harness import DeepSeekHarness
from multivac_rsi.agent_driver import AgentDriverSpec
from multivac_rsi.agent_process import AgentProcessSpec
from multivac_rsi.budget import LedgerKind
from multivac_rsi.compute.backends.local import LocalProcessBackend
from multivac_rsi.compute.lease import LeaseSpec,Role
from multivac_rsi.driver_service import register_driver_service
from multivac_rsi.driver_transport import configured_driver_transport,SCOPE_ENV
from multivac_rsi.host import Host
from multivac_rsi.runner.driver_errors import proxy_error_kind
from multivac_rsi.runner.engines import _dsh_compatible_provider_patch
from multivac_rsi.runner.harness import HarnessCapabilities
from multivac_rsi.runner.native_checkpoint import export_native_checkpoint,validate_native_checkpoint
from multivac_rsi.runner.trace_evidence import TraceSource
from multivac_rsi.spec import TaskSpec,BudgetSpec,ComputeMode,FeedbackGranularity,dev_open_role_table

run=args.output_root.resolve()/('managed-driver-stop-'+uuid.uuid4().hex[:10]);run.mkdir()
task=TaskSpec('managed-driver-stop',run.name,'Fixed service-stop infrastructure diagnostic','infrastructure',
    FeedbackGranularity.AGGREGATE,ComputeMode.INTERACTIVE_WORKER,BudgetSpec(wall_s=180,llm_tokens=128),
    dev_open_role_table(train_gpu=0),isolation_label='dev-open')
host=Host.create(task,LocalProcessBackend(run/'units'),run/'host')
report={'ok':False,'run':run.name,'external_model_calls':0,'gpu_leases':0,'research_acceptance':False}
try:
    plugins=run/'diagnostic_plugin';plugins.mkdir()
    (plugins/'stop_diagnostic_bounds.py').write_text('''class Bound:
    def capabilities(self):
        return {'version':'multivac_rsi.driver_bound.v1','enforced_total_tokens':True,'protocols':['chat_completions']}
    def bound_request(self,*args): raise AssertionError('stopped service must refuse before admission')
def create(**kwargs): return Bound()
''')
    dist=plugins/'stop_diagnostic_bounds-0.0.0.dist-info';dist.mkdir()
    (dist/'METADATA').write_text('Metadata-Version: 2.1\nName: stop-diagnostic-bounds\nVersion: 0.0.0\n')
    (dist/'entry_points.txt').write_text('[multivac_rsi.driver_bounds]\nstop-diagnostic = stop_diagnostic_bounds:create\n')
    sys.path.insert(0,str(plugins))
    compute=host.host_compute();lease=compute.request(LeaseSpec(Role.DEPLOY,'local-unused-model',120,gpu=0))
    compute.wait(lease,'READY',timeout_s=10)
    driver=AgentDriverSpec(kind='local_serve',base_url='http://127.0.0.1:1/v1',model='unused-model')
    register_driver_service(host,name='controller-v1',lease_id=lease,base_url=driver.base_url,model=driver.model)
    spec=AgentProcessSpec('dsh',driver,driver_transport={'kind':'budgeted_proxy','bounds_plugin':'stop-diagnostic',
        'service_binding':'controller-v1'})
    profile=run/'profile';profile.mkdir();sid='managed-stop-diagnostic'
    with configured_driver_transport(host,spec) as binding:
        compute.release(lease)
        patch=_dsh_compatible_provider_patch(profile,base_url=binding.spec.driver.base_url,model=driver.model,
            max_tokens=128000,timeout_s=60,output_limit_parameter='max_tokens')
        with DeepSeekHarness(cwd=str(run),dsh_home=str(profile),base_url=binding.spec.driver.base_url,
            api_key=binding.credential,provider='multivac-rsi-compatible',model=driver.model,max_tokens=128000,
            request_timeout_seconds=60,patches=(str(patch),),
            env={'NO_PROXY':'localhost,127.0.0.1','no_proxy':'localhost,127.0.0.1',
                'DSH_PERMISSION_MODE':'danger-full-access','DSH_APPROVAL_POLICY':'never'}) as sdk:
            result=sdk.run('Fixed infrastructure diagnostic: reply OK.',session_id=sid)
        ends=[e for e in result.events if e.get('type')=='turn/end']
        failure=((ends[-1].get('data') or {}).get('reason') or {}).get('error')
        kind=proxy_error_kind(failure,binding.spec.env[SCOPE_ENV])
        traces=[p for p in (profile/'sessions').rglob('session.v3.jsonl.zstd') if p.parent.name==sid]
        assert len(traces)==1
        facade=SimpleNamespace(capabilities=lambda:HarnessCapabilities('dsh',True),trace_sources=lambda _: (
            TraceSource(profile,traces[0].relative_to(profile).as_posix(),'native/session.jsonl',format='zstd_jsonl',kind='native_jsonl'),))
        archive=run/'native_checkpoint.tar.gz'
        export_native_checkpoint(facade,session_id=sid,destination=archive,max_bytes=67108864,secrets=(binding.credential,))
        verified=validate_native_checkpoint(archive,session_id=sid,max_bytes=67108864,secrets=(binding.credential,))
        checks={'typed_service_stop':kind=='driver_service_unavailable',
            'no_token_admission':not host.ledger.of_kind(LedgerKind.LLM_REQUEST),
            'budget_unchanged':host.budget.remaining().llm_tokens==128,'lease_released':host.gateway._live[lease].rec.state.value=='RELEASED'}
        report.update(ok=all(checks.values()),checks=checks,sdk_finish=result.finish_reason,sdk_error_code=failure.get('code'),
            error_kind=kind,checkpoint_sha256=verified['archive_sha256'],minimum_seq=verified['minimum_seq'])
except Exception as error:
    report.update(error_type=type(error).__name__,failure=str(error)[:300])
finally:
    host.close();(run/'report.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report),flush=True)
raise SystemExit(0 if report['ok'] else 1)
