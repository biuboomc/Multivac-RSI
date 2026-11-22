import json
from types import SimpleNamespace
from multivac_rsi.compute.ssh_channel import ConfinedSshChannel
from multivac_rsi.compute.lease import ExecResult


def test_commands_and_binary_streams_share_trusted_envelope():
    calls=[]
    inner=SimpleNamespace(run=lambda *a,**k:calls.append((a,k)) or ExecResult(0,'','',0),
        run_io=lambda *a,**k:calls.append((a,k)) or ExecResult(0,'','',0),close=lambda:None)
    policy={'deny_read_roots':['/private'],'writable_roots':['/workspace']}
    channel=ConfinedSshChannel(inner,'/usr/bin/python3',policy,'trusted launcher')
    channel.run(['bash','-lc','research command'],30,stdin_text='ordinary input')
    channel.run_io(['python3','-c','archive transfer'],7200,input_path='packet')
    for arguments, kwargs in calls:
        assert arguments[0][:5]==['/usr/bin/python3','-I','-S','-c','trusted launcher']
        assert json.loads(arguments[0][5])==policy
    assert calls[0][1]['stdin_text']=='ordinary input'
    assert calls[1][1]['input_path']=='packet'
