import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import pytest
from multivac_rsi.runner.native_gate_tools import native_gate_patch, evaluation_operations,evaluation_tool_guide


def test_task_config_controls_native_submission_fields():
    custom=next(row for row in evaluation_operations(['hypothesis']) if row['op']=='eval.submit_attempt')
    assert custom['parameters']['required']==['kind','hypothesis']
    assert custom['parameters']['properties']['hypothesis']['type']=='string'
    empty=next(row for row in evaluation_operations([]) if row['op']=='eval.submit_attempt')
    assert empty['parameters']['required']==['kind']
    for invalid in (['op'],['gate_token'],['async'],['hypothesis','hypothesis'],'hypothesis'):
        with pytest.raises(ValueError):evaluation_operations(invalid)


def test_interface_guide_advertises_registered_names_without_a_research_plan():
    guide=evaluation_tool_guide(['hypothesis'])
    assert 'rsi_eval_task_view' in guide and 'rsi_eval_submit_attempt' in guide
    assert 'shell CLI' in guide and 'bash tool' in guide
    assert 'GPQA' not in guide and 'http://' not in guide and 'seed' not in guide


def test_bridge_has_no_embedded_identity_and_rejects_direct_transport(tmp_path):
    assert native_gate_patch(tmp_path, 'none', None) is None
    for mode, endpoint in [('other','unix:///tmp/gate.sock'),('evaluation','tcp://127.0.0.1:9000')]:
        with pytest.raises(ValueError): native_gate_patch(tmp_path, mode, endpoint)
    path = native_gate_patch(tmp_path, 'evaluation', '/tmp/scoped-gate.sock')
    contents = path.read_text()
    assert 'scoped-gate.sock' not in contents
    operations = json.loads(contents)[0]['insert'][0]['config']['operations']
    assert {x['op'] for x in operations} == {'eval.'+name for name in
        ['task_view','status','submit_reference','submit_attempt','attempt_status','wait','cancel','last_result','request_final']}
    assert all('gate_token' not in x['parameters']['properties'] for x in operations)
    path.write_text('[]')
    with pytest.raises(ValueError, match='changed'):
        native_gate_patch(tmp_path, 'evaluation', '/tmp/scoped-gate.sock')


def test_actual_node_registration_rejects_identity_and_operation_overrides():
    node = shutil.which('node')
    if not node: pytest.skip('Node runtime not installed')
    module = Path(__file__).parents[1]/'src/multivac_rsi/runner/native_gate_tools.mjs'
    config={'operations':evaluation_operations(), 'module_sha256':hashlib.sha256(module.read_bytes()).hexdigest()}
    script = '''
import {apply, gateRequest} from MODULE;
process.env.RSI_AGENT_GATE='/scoped-placeholder';
const tools=[];const ctx={tools:{register:t=>tools.push(t)}};
apply(ctx, CONFIG);
for(const bad of [{op:'describe'},{gate_token:'forged'}]) {
  let rejected=false;try {await tools[0].execute(bad,{signal:new AbortController().signal})} catch {rejected=true}
  if(!rejected) throw new Error('identity override accepted');
}
let directRejected=false;try{await gateRequest('tcp://localhost:1',{},new AbortController().signal)}catch{directRejected=true}
if(!directRejected) throw new Error('direct transport accepted');
const submit=tools.find(t=>t.name==='rsi_eval_submit_attempt');
for (const args of [{kind:'code'}, {kind:'code', rationale:' ', changed_surface:'prompt'},
                   {kind:'code', rationale:'change', changed_surface:'prompt', async:'true'}]) {
  let rejected=false;try{await submit.execute(args,{signal:new AbortController().signal})}catch{rejected=true}
  if(!rejected) throw new Error('invalid submission metadata accepted');
}
let digestRejected=false;try{apply(ctx,{...CONFIG,module_sha256:'wrong'})}catch{digestRejected=true}
if(!digestRejected) throw new Error('module mismatch accepted');
console.log(JSON.stringify({names:tools.map(t=>t.name)}));
'''.replace('MODULE',json.dumps(module.resolve().as_uri())).replace('CONFIG',json.dumps(config))
    result=subprocess.run([node,'--input-type=module','-e',script],capture_output=True,text=True,timeout=30)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)['names'] == [x['name'] for x in config['operations']]
