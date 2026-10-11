"""Optional Linux deployment observer, via Host's existing Compute interface.

No raw command line, environment or credentials leave the worker. PID file
must be in trusted deployment storage. The observer does not authenticate an
HTTP endpoint or stop a process replaced outside platform lifecycle control.
"""
import json
from pathlib import PurePosixPath

PROBE_SOURCE='''import hashlib,json,pathlib,sys
profile=sys.argv[2] if len(sys.argv)>2 else 'executable'
if profile not in {'executable','lifecycle'}:raise ValueError('invalid identity profile')
p=pathlib.Path(sys.argv[1])
if p.is_symlink():raise ValueError('PID file must not be a symlink')
raw=p.read_bytes()
if len(raw)>32 or not raw.strip().isdigit():raise ValueError('invalid PID file')
pid=int(raw.strip())
if pid<1:raise ValueError('invalid PID')
process=pathlib.Path('/proc')/str(pid)
stat=process.joinpath('stat').read_text().rsplit(')',1)[1].split()
if stat[0] in {'Z','X','x'}:raise ValueError('process is not alive')
identity={'profile':profile,'pid':pid,'start_ticks':stat[19],
    'boot_id':pathlib.Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
    'command_sha256':hashlib.sha256(process.joinpath('cmdline').read_bytes()).hexdigest()}
if profile=='executable':identity['executable']=str(process.joinpath('exe').resolve(strict=True))
again=process.joinpath('stat').read_text().rsplit(')',1)[1].split()
if again[19]!=stat[19] or again[0] in {'Z','X','x'}:raise ValueError('process changed during observation')
print(json.dumps({'identity_sha256':hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()}))
'''


class LinuxProcessIdentityObserver:
    def __init__(self,compute,lease_id,*,pid_file,python='python3',timeout_s=30,identity_profile='executable'):
        path=PurePosixPath(pid_file)
        if not path.is_absolute() or pid_file.startswith('//') or '..' in path.parts or path.as_posix()!=pid_file:
            raise ValueError('process PID path must be canonical and absolute')
        if type(timeout_s) is not int or not 1<=timeout_s<=60:raise ValueError('invalid process observation deadline')
        if identity_profile not in {'executable','lifecycle'}:raise ValueError('invalid identity profile')
        self.compute=compute;self.lease_id=lease_id;self.pid_file=pid_file
        self.python=python;self.timeout_s=timeout_s
        self.identity_profile=identity_profile

    def __call__(self):
        result=self.compute.connect_exec(self.lease_id,[self.python,'-c',PROBE_SOURCE,self.pid_file,self.identity_profile],timeout_s=self.timeout_s)
        if result.exit_code or result.timed_out:raise RuntimeError('deployment process cannot be observed')
        value=json.loads(result.stdout)
        if not isinstance(value,dict) or set(value)!={'identity_sha256'}:raise RuntimeError('invalid process observation')
        return value['identity_sha256']
