"""The rjob backend knows which node a job's replica is on, and can keep off one.

``rjob get`` prints it after the replica's state ("replica <name>: STOPPED,
gpu-...-1869.host.<domain>"); the backend used to read only the state, so no
lease, ledger row or device record could be mapped to a machine.
"""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from multivac_rsi.compute.backends.rjob_rlaunch import RjobRlaunchBackend
from multivac_rsi.compute.lease import ExecResult

from rjob_site import rjob_site
from test_rjob_rlaunch import FakeTransport, _req


@pytest.fixture
def identity(tmp_path: Path) -> Path:
    p = tmp_path / "id_ed25519"
    p.write_text("fake-key\n", encoding="utf-8")
    return p


def _backend(identity, tmp_path, monkeypatch, **options):
    tr = FakeTransport()
    root = tmp_path / "rsi"
    root.mkdir(exist_ok=True)
    b = RjobRlaunchBackend(**rjob_site(transport=tr, identity_file=identity, ready_timeout_s=5,
                                       poll_interval_s=0.05, rsi_host_root=root, **options))
    monkeypatch.setattr(b, "_channel_for", lambda _: SimpleNamespace(
        run=lambda *a, **k: ExecResult(0, "", "", 0), close=lambda: None))
    return b, tr


def _submissions(tr):
    return [call for call in tr.calls if call[1] == "submit"]


def test_get_output_names_the_replicas_node():
    b = RjobRlaunchBackend.__new__(RjobRlaunchBackend)
    text = ("11-15 01:59:07 [INFO] rjob epfl6-eval-5-1c0cf: Stopped\n"
            "11-15 01:59:07 [INFO]   |- task t0: 1 replicas {'active': 0, 'stopped': 1}\n"
            "11-15 01:59:07 [INFO]        |- replica epfl6-eval-5-1c0cf-nx9dj: STOPPED, "
            "gpu-node-1869.host.example\n")
    assert b._parse_get_placed(text) == ("STOPPED", "epfl6-eval-5-1c0cf-nx9dj", "STOPPED",
                                         "gpu-node-1869.host.example")
    # The three-value reading every caller already uses is unchanged.
    assert b._parse_get(text) == ("STOPPED", "epfl6-eval-5-1c0cf-nx9dj", "STOPPED")
    # An unplaced replica has no node.
    assert b._parse_get_placed("rjob x: Pending\n  |- replica x-a: PENDING\n")[3] is None


def test_a_placed_job_reports_its_node(identity, tmp_path, monkeypatch):
    b, _tr = _backend(identity, tmp_path, monkeypatch)
    h = b.provision(_req(gpu=0))
    b.status(h)
    assert b.node_of(h) == "gpu-host"  # the fake scheduler's node name
    assert b.node_of("no-such-job") is None
    b.destroy(h)


def test_without_an_avoid_node_tag_the_backend_declines_and_submits_unchanged(identity, tmp_path, monkeypatch):
    b, tr = _backend(identity, tmp_path, monkeypatch)
    assert b.avoid_node("gpu-node-1869.host.example") is False
    h = b.provision(_req(gpu=0))
    assert not any("gpu-node-1869" in argument for argument in _submissions(tr)[-1])
    b.destroy(h)


def _tags(tr):
    return [argument for argument in _submissions(tr)[-1] if argument.startswith("--negative-tags=")]


def test_a_declared_avoid_node_tag_keeps_later_submissions_off_the_node(identity, tmp_path, monkeypatch):
    b, tr = _backend(identity, tmp_path, monkeypatch, avoid_node_tag="node/{node}")
    first = b.provision(_req(gpu=0))
    assert _tags(tr) == []
    assert b.avoid_node("gpu-node-1869.host.example") is True
    assert b.avoid_node("gpu-node-1869.host.example") is True  # once is enough
    assert b.avoid_node("bad node; rm -rf") is False
    second = b.provision(_req(gpu=0))
    assert _tags(tr) == ["--negative-tags=node/gpu-node-1869.host.example"]
    # Before the job's own command, never inside it.
    submit = _submissions(tr)[-1]
    assert submit.index(_tags(tr)[0]) < submit.index("--")
    b.destroy(first)
    b.destroy(second)


def test_an_avoided_node_joins_the_deployments_own_exclusion_in_one_flag(identity, tmp_path, monkeypatch):
    """rjob reads one comma-separated value; a second flag could drop the first."""
    b, tr = _backend(identity, tmp_path, monkeypatch, avoid_node_tag="node/{node}",
                     extra_submit_args=["--negative-tags=node/excluded-1,node/excluded-2"])
    b.avoid_node("gpu-node-1869.host.example")
    b.avoid_node("excluded-1")
    h = b.provision(_req(gpu=0))
    assert _tags(tr) == ["--negative-tags=node/excluded-1,node/excluded-2,node/gpu-node-1869.host.example"]
    b.destroy(h)


@pytest.mark.parametrize("tag", ["node/fixed", "node/{node},node/x", 3])
def test_an_avoid_node_tag_must_be_one_tag_naming_the_node(identity, tmp_path, monkeypatch, tag):
    with pytest.raises(ValueError, match="avoid_node_tag"):
        _backend(identity, tmp_path, monkeypatch, avoid_node_tag=tag)
