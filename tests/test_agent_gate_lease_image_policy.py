"""AgentGate fail-closed: train pin + registry-only env lease (c5d16e0-r1 tip)."""

from __future__ import annotations

import pytest

from rsiplat.agent_cpu import (
    AGENT_RUNNER_IMAGE,
    AGENT_RUNNER_IMAGE_DIGEST,
    assert_agent_registry_lease_image,
    assert_agent_train_lease_image,
)
from rsiplat.agent_gate import AgentGateHandler
from rsiplat.compute.client import ComputeClient
from rsiplat.compute.lease import Requester
from rsiplat.host import Host

from conftest import make_task

# Evidence c5d16e0-r1: agent-chosen stale train digest (≠ worker a398b660 pin).
STALE_TRAIN_DIGEST = 'registry.h.pjlab.org.cn/ailab-ai4good2-ai4good2_gpu/rsiplat-agent-runner@sha256:6a9742e9ef9198aab576e19dd51056bcc524c9830615096612e7ca7950d66c7d'
BARE_ROOT_V2 = 'registry.h.pjlab.org.cn/ailab-ai4good2-ai4good2_gpu/rsiplat-agent-runner:root_v2'
OTHER_REGISTRY_PIN = 'registry.h.pjlab.org.cn/ailab-ai4good2-ai4good2_gpu/other-env@sha256:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef'


@pytest.fixture
def gate_handler(fake_backend, tmp_path):
    task = make_task(strict=False, train_gpu=1)
    host = Host.create(
        task,
        fake_backend,
        tmp_path / "run",
        secrets={"AGENT_LLM_KEY": "k", "JUDGE_LLM_KEY": "j"},
    )
    client = ComputeClient(host.gateway, Requester.AGENT)
    handler = AgentGateHandler(client, gateway=host.gateway)
    try:
        yield host, handler
    finally:
        host.close()


def test_assert_train_rejects_stale_digest_6a9742e9():
    with pytest.raises(ValueError, match="AGENT_RUNNER_IMAGE|refusing"):
        assert_agent_train_lease_image(STALE_TRAIN_DIGEST)


def test_assert_train_rejects_bare_root_v2_tag():
    with pytest.raises(ValueError, match="@sha256"):
        assert_agent_train_lease_image(BARE_ROOT_V2)


def test_assert_train_accepts_current_runner_pin():
    assert AGENT_RUNNER_IMAGE_DIGEST in AGENT_RUNNER_IMAGE
    out = assert_agent_train_lease_image(AGENT_RUNNER_IMAGE)
    assert out == AGENT_RUNNER_IMAGE
    # tag@digest form with same digest also accepted
    repo = AGENT_RUNNER_IMAGE.split("@")[0]
    if ":" in repo.rsplit("/", 1)[-1]:
        repo = repo.rsplit(":", 1)[0]
    tag_digest = repo + ":root_v2@" + AGENT_RUNNER_IMAGE_DIGEST
    assert assert_agent_train_lease_image(tag_digest) == tag_digest


def test_assert_env_rejects_local_agent():
    with pytest.raises(ValueError, match="non-registry|local:"):
        assert_agent_registry_lease_image("local:agent")


def test_assert_env_accepts_registry_sha256():
    out = assert_agent_registry_lease_image(OTHER_REGISTRY_PIN)
    assert out == OTHER_REGISTRY_PIN
    assert assert_agent_registry_lease_image(AGENT_RUNNER_IMAGE) == AGENT_RUNNER_IMAGE


def test_gate_train_rejects_stale_and_bare_tag(gate_handler):
    _host, handler = gate_handler
    stale = handler.handle(
        {
            "op": "lease.request",
            "role": "train",
            "image": STALE_TRAIN_DIGEST,
            "timeout_s": 60,
            "gpu": 1,
        }
    )
    assert stale["ok"] is False
    err = stale["error"]
    assert err["type"] == "LeaseRejected"
    assert err["code"] == "policy"
    assert "6a9742e9" in err["message"] or "AGENT_RUNNER_IMAGE" in err["message"]

    bare = handler.handle(
        {
            "op": "lease.request",
            "role": "train",
            "image": BARE_ROOT_V2,
            "timeout_s": 60,
            "gpu": 1,
        }
    )
    assert bare["ok"] is False
    assert bare["error"]["type"] == "LeaseRejected"
    assert "@sha256" in bare["error"]["message"] or "digest" in bare["error"]["message"].lower()


def test_gate_train_accepts_pinned_runner(gate_handler):
    host, handler = gate_handler
    ok = handler.handle(
        {
            "op": "lease.request",
            "role": "train",
            "image": AGENT_RUNNER_IMAGE,
            "timeout_s": 60,
            "gpu": 1,
        }
    )
    assert ok["ok"] is True, ok
    lid = ok["result"]["id"]
    assert host.backend.provisioned[-1].spec.image == AGENT_RUNNER_IMAGE
    handler.handle({"op": "lease.release", "id": lid})


def test_gate_env_rejects_local_agent(gate_handler):
    _host, handler = gate_handler
    resp = handler.handle(
        {"op": "lease.request", "role": "env", "image": "local:agent", "timeout_s": 60}
    )
    assert resp["ok"] is False
    err = resp["error"]
    assert err["type"] == "LeaseRejected"
    assert err["code"] == "policy"
    assert "local:agent" in err["message"] or "non-registry" in err["message"]


def test_gate_env_accepts_registry_sha256(gate_handler):
    host, handler = gate_handler
    resp = handler.handle(
        {
            "op": "lease.request",
            "role": "env",
            "image": OTHER_REGISTRY_PIN,
            "timeout_s": 60,
        }
    )
    assert resp["ok"] is True, resp
    lid = resp["result"]["id"]
    assert host.backend.provisioned[-1].spec.image == OTHER_REGISTRY_PIN
    handler.handle({"op": "lease.release", "id": lid})


def test_gate_default_image_is_runner_pin_not_local_agent(gate_handler):
    """default_image 不再是 local:agent；省略 image 时落到 worker pin。"""
    host, handler = gate_handler
    assert handler._default_image == AGENT_RUNNER_IMAGE
    assert not handler._default_image.startswith("local:")
    resp = handler.handle({"op": "lease.request", "role": "env", "timeout_s": 60})
    assert resp["ok"] is True, resp
    assert host.backend.provisioned[-1].spec.image == AGENT_RUNNER_IMAGE
    handler.handle({"op": "lease.release", "id": resp["result"]["id"]})
