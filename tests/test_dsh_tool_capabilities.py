"""Schema projection and denial/delegation; actual SDK probe is separate."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

import pytest
from multivac_rsi.runner.dsh_tool_capabilities import standing_tool_patch


def test_standing_tool_selection_and_changed_patch_fail_closed(tmp_path):
    assert standing_tool_patch(tmp_path, 'native') is None
    with pytest.raises(ValueError): standing_tool_patch(tmp_path, 'unknown')
    path = standing_tool_patch(tmp_path, 'disabled')
    value = json.loads(path.read_text())[0]['insert'][0]
    assert value['config']['mode'] == 'disabled'
    assert 'permission_mode' not in value['config']
    path.write_text('[]')
    with pytest.raises(ValueError, match='changed'): standing_tool_patch(tmp_path, 'disabled')


def test_node_scoped_projection_retains_executor_identity_output_and_denials():
    node = shutil.which('node')
    if not node: pytest.skip('Node runtime unavailable')
    module = Path(__file__).parents[1]/'src/multivac_rsi/runner/dsh_tool_capabilities.mjs'
    config = {'mode': 'disabled', 'module_sha256': hashlib.sha256(module.read_bytes()).hexdigest()}
    script = '''
import {apply} from MODULE;
const seen=[], guards=[], hooks={};
const original={name:'bash',description:'original',parameters:{type:'object',properties:{
 command:{type:'string'},sandbox_permissions:{type:'string'},justification:{type:'string'}},required:['command']},
 output:{schema:{type:'string'},render:()=>[]},execute:async(args,exec)=>{
  seen.push({args,exec});if(args.command==='private')throw new Error('original OS denial');return 'executed';}};
const domain={name:'domain',description:'domain',parameters:{type:'object',properties:{justification:{type:'string'}}}};
const ctx={tools:{guard:g=>guards.push(g),schemas:()=>[original,domain],get:n=>n==='bash'?original:domain},on:(n,f)=>hooks[n]=f};
apply(ctx,CONFIG);
const tools=[];const agent={ctx:{tools:{register:t=>tools.push(t)}}};
hooks['agent/created']({agent});hooks['agent/created']({agent});
if(tools.length!==1||tools[0].parameters.properties.sandbox_permissions||tools[0].parameters.properties.justification)
 throw new Error('scope/schema incorrect');
if(tools[0].output!==original.output)throw new Error('output callback replaced');
const exec={agent,signal:new AbortController().signal};const args={command:'allowed'};
if(await tools[0].execute(args,exec)!=='executed'||seen[0].args!==args||seen[0].exec!==exec)
 throw new Error('original executor identity changed');
for(const extra of [{sandbox_permissions:'danger-full-access'},{sandbox_permissions:null},{justification:'explain'}]){
 let denied=false;try{await tools[0].execute({...args,...extra},exec)}catch{denied=true}
 if(!denied||!guards[0]({name:'bash',arguments:extra}))throw new Error('forged fields accepted');
}
if(guards[0]({name:'domain',arguments:{justification:'domain reason'}}))throw new Error('unrelated tool constrained');
let osDenied=false;try{await tools[0].execute({command:'private'},exec)}catch(e){osDenied=e.message==='original OS denial'}
if(!osDenied)throw new Error('original denial suppressed');
let mismatch=false;try{apply(ctx,{...CONFIG,module_sha256:'wrong'})}catch{mismatch=true}
if(!mismatch)throw new Error('module tamper accepted');
console.log(JSON.stringify({checks:true}));
'''.replace('MODULE', json.dumps(module.resolve().as_uri())).replace('CONFIG', json.dumps(config))
    result = subprocess.run([node, '--input-type=module', '-e', script], capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)['checks'] is True
