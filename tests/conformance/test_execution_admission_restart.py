"""Actual command survives abrupt controller exit; next controller does not start it twice."""
import os
from pathlib import Path
import subprocess
import sys


def test_admitted_cpu_command_is_not_redispatched_after_controller_exit(tmp_path):
    repository=Path(__file__).parents[2]
    script=r'''
import os,sys,subprocess,time
from pathlib import Path
from multivac_rsi.compute.execution_admission import DurableExecutionAdmission
from multivac_rsi.compute.execution import ExecutionRequest
root=Path(sys.argv[1]);phase=sys.argv[2]
store=DurableExecutionAdmission(root,authority_sha256='a'*64)
counter=root/'counter.txt';release=root/'release.txt'
child="from pathlib import Path; import sys,time; c,r=map(Path,sys.argv[1:]); c.write_text(str(int(c.read_text())+1) if c.exists() else '1');\nwhile not r.exists():time.sleep(.01)"
request=ExecutionRequest('original',(sys.executable,'-c',child,str(counter),str(release)),{},30)
if phase=='start':
    def dispatch(resource,request,handle):
        subprocess.Popen(list(request.argv),stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,start_new_session=True)
        deadline=time.monotonic()+3
        while not counter.exists() and time.monotonic()<deadline:time.sleep(.01)
        assert counter.read_text()=='1'
        os._exit(17)
    store.begin('original-worker',request,dispatch)
else:
    def forbidden(*args):raise AssertionError('cannot dispatch original command again')
    handle=store.begin('original-worker',request,forbidden)
    assert handle==store.lookup('original-worker','original') and counter.read_text()=='1'
    release.write_text('stop')
'''
    env={**os.environ,'PYTHONPATH':str(repository/'src')+os.pathsep+os.environ.get('PYTHONPATH','')}
    args=[sys.executable,'-c',script,str(tmp_path)]
    try:
        first=subprocess.run([*args,'start'],env=env,capture_output=True,text=True,timeout=15)
        assert first.returncode==17,first.stderr
        resumed=subprocess.run([*args,'restore'],env=env,capture_output=True,text=True,timeout=15)
        assert resumed.returncode==0,resumed.stderr
        assert (tmp_path/'counter.txt').read_text()=='1'
    finally:(tmp_path/'release.txt').write_text('stop')
