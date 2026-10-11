"""Actual Linux process probe; deployment wiring separately uses contract fakes."""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

path=Path(__file__).parents[1]/'examples/vllm_driver_bounds/linux_process_identity.py'
spec=importlib.util.spec_from_file_location('linux_identity_example',path)
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)


@pytest.mark.skipif(not Path('/proc/self/stat').is_file(),reason='actual Linux procfs required')
def test_live_process_identity_changes_on_replacement_and_refuses_exit(tmp_path):
    pid_file=tmp_path/'service.pid'
    processes=[]
    def start():
        proc=subprocess.Popen([sys.executable,'-c','import time;time.sleep(30)'])
        processes.append(proc);pid_file.write_text(str(proc.pid));return proc
    def probe():
        result=subprocess.run([sys.executable,'-c',module.PROBE_SOURCE,str(pid_file)],capture_output=True,text=True,timeout=5)
        assert result.returncode==0,result.stderr
        return json.loads(result.stdout)['identity_sha256']
    try:
        first=start();identity=probe();assert probe()==identity
        first.terminate();first.wait(timeout=5)
        result=subprocess.run([sys.executable,'-c',module.PROBE_SOURCE,str(pid_file)],capture_output=True,timeout=5)
        assert result.returncode!=0
        start();assert probe()!=identity
    finally:
        for proc in processes:
            if proc.poll() is None:proc.terminate();proc.wait(timeout=5)


@pytest.mark.parametrize('path',['relative.pid','/tmp/../pid','//tmp/pid'])
def test_noncanonical_pid_paths_refused(path):
    with pytest.raises(ValueError):module.LinuxProcessIdentityObserver(None,None,pid_file=path)
