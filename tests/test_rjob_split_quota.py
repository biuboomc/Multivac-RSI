"""A deployment whose quota groups are split by card count.

A run's first lease is the agent worker and is always 0-card; a training or
inference lease carries a card. Where the group that takes the carded job
refuses a 0-card one outright, one charged group cannot serve a whole run --
which is why no GPU run had ever started at the deployment this was written
for. The profile names both sides, so nothing here is hard-coded.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from multivac_rsi.compute.backend import BackendError
from multivac_rsi_runtime_rjob.rjob_rlaunch import RjobRlaunchBackend
from multivac_rsi.compute.lease import ExecResult
from multivac_rsi_runtime_rjob.deployment import OPTIONAL_RJOB_FIELDS

from rjob_site import RJOB_SITE, rjob_site
from test_rjob_rlaunch import FakeTransport, _req

GPU_GROUP = "fixture_gpu_pool"


@pytest.fixture
def identity(tmp_path: Path) -> Path:
    p = tmp_path / "id_ed25519"
    p.write_text("fake-key\n", encoding="utf-8")
    return p


def _backend(identity, tmp_path, monkeypatch, **options):
    tr = FakeTransport()
    root = tmp_path / ("rsi-" + str(len(options)) + str(abs(hash(str(sorted(
        (k, str(v)) for k, v in options.items())))) % 100000))
    root.mkdir(parents=True, exist_ok=True)
    b = RjobRlaunchBackend(**rjob_site(
        transport=tr, identity_file=identity, ready_timeout_s=5,
        poll_interval_s=0.05, rsi_host_root=root, **options))
    monkeypatch.setattr(b, "_channel_for", lambda _: SimpleNamespace(
        run=lambda *a, **k: ExecResult(0, "", "", 0), close=lambda: None))
    return b, tr


def _submitted(tr):
    return " ".join(next(c for c in tr.calls if c[1] == "submit"))


@pytest.mark.parametrize("gpu", [0, 1])
def test_without_a_gpu_group_every_lease_bills_where_it_always_did(
        identity, tmp_path, monkeypatch, gpu):
    b, tr = _backend(identity, tmp_path, monkeypatch)
    h = b.provision(_req(gpu=gpu))
    assert f"--charged-group={RJOB_SITE['charged_group']}" in _submitted(tr)
    b.destroy(h)


@pytest.mark.parametrize("gpu,group,namespace", [
    (0, RJOB_SITE["charged_group"], "zero-card-ns"),
    (1, GPU_GROUP, "carded-ns"),
])
def test_the_card_count_picks_the_quota_group(
        identity, tmp_path, monkeypatch, gpu, group, namespace):
    b, tr = _backend(identity, tmp_path, monkeypatch,
                     gpu_charged_group=GPU_GROUP, namespace="zero-card-ns",
                     gpu_namespace="carded-ns")
    h = b.provision(_req(gpu=gpu))
    joined = _submitted(tr)
    assert f"--charged-group={group}" in joined
    assert f"--gpu={gpu}" in joined
    assert f"--namespace={namespace}" in joined
    b.destroy(h)


def test_the_gpu_namespace_falls_back_to_the_zero_card_one(
        identity, tmp_path, monkeypatch):
    """One cluster, two quota groups is the common case."""
    b, tr = _backend(identity, tmp_path, monkeypatch,
                     gpu_charged_group=GPU_GROUP, namespace="only-ns")
    h = b.provision(_req(gpu=1))
    joined = _submitted(tr)
    assert f"--charged-group={GPU_GROUP}" in joined
    assert "--namespace=only-ns" in joined
    b.destroy(h)


def test_the_pool_check_is_made_against_the_group_the_lease_bills(
        identity, tmp_path, monkeypatch):
    """Naming the gpu pool must not now read as a mismatch."""
    b, tr = _backend(identity, tmp_path, monkeypatch,
                     gpu_charged_group=GPU_GROUP)
    h = b.provision(_req(gpu=1, gpu_pool=GPU_GROUP))
    assert f"--charged-group={GPU_GROUP}" in _submitted(tr)
    b.destroy(h)


def test_a_mismatched_pool_still_refuses_and_says_the_card_count(
        identity, tmp_path, monkeypatch):
    b, tr = _backend(identity, tmp_path, monkeypatch,
                     gpu_charged_group=GPU_GROUP)
    with pytest.raises(BackendError, match="1-card lease"):
        b.provision(_req(gpu=1, gpu_pool="some_other_group"))
    assert tr.calls == []


@pytest.mark.parametrize("bad", [" padded", "padded ", "has space"])
def test_a_gpu_group_that_the_cli_would_mangle_is_refused(
        identity, tmp_path, monkeypatch, bad):
    with pytest.raises(ValueError, match="gpu_charged_group"):
        _backend(identity, tmp_path, monkeypatch, gpu_charged_group=bad)


def test_the_ssh_principal_follows_the_namespace_the_lease_runs_in(
        identity, tmp_path, monkeypatch):
    """A pod's principal carries its namespace, so it must follow the split.

    ac001-val-inferlibs-20261105b got its worker lease, submitted the carded
    one, and died in _channel_for copying into it: the principal still named
    the 0-card namespace.
    """
    b, _ = _backend(identity, tmp_path, monkeypatch,
                    gpu_charged_group=GPU_GROUP,
                    gpu_ssh_namespace="carded-ssh-ns")
    assert ".carded-ssh-ns.pod" in b._ssh_user_for("replica-1", 1)
    assert f".{RJOB_SITE['ssh_namespace']}.pod" in b._ssh_user_for("replica-1", 0)


def test_the_gpu_ssh_namespace_defaults_to_the_only_one(
        identity, tmp_path, monkeypatch):
    """Declaring nothing must leave every existing deployment untouched."""
    b, _ = _backend(identity, tmp_path, monkeypatch)
    one = b._ssh_user_for("replica-1", 0)
    assert b._ssh_user_for("replica-1", 1) == one
    assert f".{RJOB_SITE['ssh_namespace']}.pod" in one


def test_the_three_fields_are_optional_site_profile_fields():
    """Absent means the feature is off, which is what every site had."""
    for name in ("rjob_gpu_charged_group", "rjob_gpu_namespace",
                 "rjob_gpu_private_machine", "rjob_gpu_ssh_namespace"):
        assert name in OPTIONAL_RJOB_FIELDS
    assert OPTIONAL_RJOB_FIELDS["rjob_gpu_charged_group"] == "gpu_charged_group"


def test_a_site_may_declare_the_selector_for_its_uncarded_leases():
    """The 0-card twin of rjob_gpu_private_machine, and why it exists.

    The backend asks for a private machine of the charged group unless told
    otherwise. Where the 0-card quota group has none, every node fails that
    selector and the worker lease never schedules -- so the deployment has to
    be able to say so, and a site that says nothing keeps what it had.
    """
    from multivac_rsi_runtime_rjob.deployment import RJOB_FIELDS, rjob_options

    site = {name: "fixture-" + option for name, option in RJOB_FIELDS.items()}
    assert OPTIONAL_RJOB_FIELDS["rjob_private_machine"] == "private_machine"
    assert "private_machine" not in rjob_options(site)
    declared = rjob_options({**site, "rjob_private_machine": "no"})
    assert declared["private_machine"] == "no"
    # And the declaration that this deployment needs: no selector at all,
    # which is what submitting by hand does. It is a value, not an absence,
    # so it has to survive the optional-field copy.
    omitted = rjob_options({**site, "rjob_private_machine": ""})
    assert omitted["private_machine"] == ""
