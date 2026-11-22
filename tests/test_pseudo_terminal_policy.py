import pytest

from multivac_rsi.compute.backends.rjob_rlaunch import RjobRlaunchBackend
from rjob_site import rjob_site


def test_pseudo_terminal_devices_are_explicit_and_do_not_expand_filesystem_roots():
    """Granting a terminal grants two devices and nothing else.

    A Harness that drives its CLI through a terminal opens ``/dev/ptmx``
    read-write.  Every public path is readable inside the boundary, so the
    attempt fails on the *write* right alone, and ``pty.openpty`` reports the
    refusal through its BSD fallback as ``out of pty devices`` -- a message
    that names neither the device nor the boundary.  The grant must therefore
    be visible in the policy rather than inferred from that symptom.
    """
    ordinary = RjobRlaunchBackend(**rjob_site())
    enabled = RjobRlaunchBackend(**rjob_site(pseudo_terminal_devices=True))
    without = ordinary._process_boundary_policy['writable_devices']
    granted = enabled._process_boundary_policy['writable_devices']
    assert '/dev/ptmx' not in without and '/dev/pts' not in without
    assert granted[: len(without)] == without
    assert granted[len(without) :] == ['/dev/ptmx', '/dev/pts']
    for key in ('writable_roots', 'deny_read_roots', 'prepare_roots'):
        assert enabled._process_boundary_policy[key] == ordinary._process_boundary_policy[key], key
    assert not enabled._process_boundary_policy.get('proc_runtime_writes', False)
    with pytest.raises(ValueError, match='boolean'):
        RjobRlaunchBackend(**rjob_site(pseudo_terminal_devices='true'))


def test_granting_a_terminal_leaves_the_default_policy_alone():
    """The option edits this backend's copy, not the module-level default."""
    from multivac_rsi.compute.backends import rjob_rlaunch

    default = list(rjob_rlaunch._DEFAULT_PROCESS_BOUNDARY['writable_devices'])
    RjobRlaunchBackend(**rjob_site(pseudo_terminal_devices=True))
    assert rjob_rlaunch._DEFAULT_PROCESS_BOUNDARY['writable_devices'] == default
    assert RjobRlaunchBackend(**rjob_site())._process_boundary_policy['writable_devices'] == default
