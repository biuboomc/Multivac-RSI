import dataclasses

import pytest

from multivac_rsi.compute.lease import (
    IllegalTransition,
    LeaseRecord,
    LeaseSpec,
    LeaseState,
    Requester,
    Role,
    new_lease_id,
)


def test_leasespec_has_no_policy_fields():
    names = {f.name for f in dataclasses.fields(LeaseSpec)}
    forbidden = {"network", "mounts", "volumes", "env", "secrets", "privileged", "host_path", "keys"}
    assert not (names & forbidden), names & forbidden
    assert names == {"role", "image", "timeout_s", "gpu", "gpu_mem_gb", "cpu", "mem_gb", "disk_gb", "exclusive", "label", "rsi_id"}


def test_leasespec_validation():
    with pytest.raises(ValueError):
        LeaseSpec(role=Role.TRAIN, image="x", timeout_s=0)
    with pytest.raises(ValueError):
        LeaseSpec(role=Role.TRAIN, image="", timeout_s=1)
    s = LeaseSpec(role="train", image="x", timeout_s=1)  # str coerced
    assert s.role is Role.TRAIN


def test_state_machine_happy_path_and_billing():
    rec = LeaseRecord(id=new_lease_id(), spec=LeaseSpec(role=Role.TRAIN, image="x", timeout_s=10, gpu=2),
                      requester=Requester.AGENT)
    t = 100.0
    for st in (LeaseState.QUEUED, LeaseState.PROVISIONING, LeaseState.READY, LeaseState.RUNNING,
               LeaseState.READY, LeaseState.COLLECTING, LeaseState.RELEASED):
        t += 10
        rec.transition(st, now=t)
    queued, prov, held = rec.durations()
    assert queued == pytest.approx(10)   # QUEUED -> PROVISIONING
    assert prov == pytest.approx(10)     # PROVISIONING -> READY
    assert held == pytest.approx(40)     # READY -> RELEASED
    assert rec.state.terminal and not rec.state.billable


def test_illegal_transitions():
    rec = LeaseRecord(id=new_lease_id(), spec=LeaseSpec(role=Role.ENV, image="x", timeout_s=10),
                      requester=Requester.AGENT)
    with pytest.raises(IllegalTransition):
        rec.transition(LeaseState.READY)          # must go through QUEUED / PROVISIONING
    rec.transition(LeaseState.REJECTED)
    with pytest.raises(IllegalTransition):
        rec.transition(LeaseState.QUEUED)         # terminal


def test_never_ready_means_zero_held():
    rec = LeaseRecord(id=new_lease_id(), spec=LeaseSpec(role=Role.ENV, image="x", timeout_s=10),
                      requester=Requester.AGENT)
    rec.transition(LeaseState.QUEUED, now=1.0)
    rec.transition(LeaseState.PROVISIONING, now=5.0)
    rec.transition(LeaseState.FAILED, now=9.0)
    q, p, held = rec.durations()
    assert (q, p, held) == (4.0, 4.0, 0.0)
