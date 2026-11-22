from types import SimpleNamespace

import pytest

from multivac_rsi.compute import process_boundary
from multivac_rsi.compute.backends.rjob_rlaunch import RjobRlaunchBackend
from rjob_site import rjob_site


def test_proc_runtime_writes_are_explicit_and_do_not_expand_filesystem_roots():
    ordinary = RjobRlaunchBackend(**rjob_site())
    enabled = RjobRlaunchBackend(**rjob_site(proc_runtime_writes=True))
    assert not ordinary._process_boundary_policy.get('proc_runtime_writes', False)
    assert enabled._process_boundary_policy['proc_runtime_writes'] is True
    assert enabled._process_boundary_policy['writable_roots'] == ordinary._process_boundary_policy['writable_roots']
    with pytest.raises(ValueError, match='boolean'):
        RjobRlaunchBackend(**rjob_site(proc_runtime_writes='true'))


@pytest.mark.parametrize('unsafe', ['/proc/sys', '/proc/sysrq-trigger', '/proc/irq', '/proc/fs', '/proc/bus'])
def test_proc_policy_refuses_any_unprotected_kernel_control_mount(monkeypatch, unsafe):
    monkeypatch.setattr(process_boundary.os, 'statvfs', lambda p: SimpleNamespace(f_flag=0 if p == unsafe else 1), raising=False)
    with pytest.raises(process_boundary.ProcessBoundaryError, match=unsafe):
        process_boundary._check_proc_runtime_mounts()


def test_proc_policy_accepts_protected_provider_mounts(monkeypatch):
    checked = []
    monkeypatch.setattr(process_boundary.os, 'statvfs', lambda p: checked.append(p) or SimpleNamespace(f_flag=1), raising=False)
    process_boundary._check_proc_runtime_mounts()
    assert len(checked) == 5
