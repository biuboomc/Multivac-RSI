"""Role image authority is independent of backend image syntax."""

from __future__ import annotations

import pytest

from fakes import TEST_RUNNER_IMAGE, TEST_RUNNER_DIGEST

from multivac_rsi.agent_gate import AgentGateHandler
from multivac_rsi.compute.client import ComputeClient
from multivac_rsi.compute.lease import Requester
from multivac_rsi.host import Host

from conftest import make_task

STALE_TRAIN_DIGEST = "registry.example/train@sha256:" + "b" * 64
BARE_ROOT_V2 = "registry.example/train:latest"
OTHER_REGISTRY_PIN = "registry.example/env@sha256:" + "c" * 64


@pytest.fixture
def gate_handler(fake_backend, tmp_path):
    task = make_task(strict=False, train_gpu=1, extra={"lease_images": {"train": TEST_RUNNER_IMAGE}})
    host = Host.create(
        task,
        fake_backend,
        tmp_path / "run",
        secrets={"AGENT_LLM_KEY": "k", "JUDGE_LLM_KEY": "j"},
    )
    client = ComputeClient(host.gateway, Requester.AGENT)
    handler = AgentGateHandler(client, gateway=host.gateway, default_image=TEST_RUNNER_IMAGE)
    try:
        yield host, handler
    finally:
        host.close()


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
    assert "configured train image" in err["message"]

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
    assert "configured train image" in bare["error"]["message"]


def test_gate_train_accepts_pinned_runner(gate_handler):
    host, handler = gate_handler
    ok = handler.handle(
        {
            "op": "lease.request",
            "role": "train",
            "image": TEST_RUNNER_IMAGE,
            "timeout_s": 60,
            "gpu": 1,
        }
    )
    assert ok["ok"] is True, ok
    lid = ok["result"]["id"]
    assert host.backend.provisioned[-1].spec.image == TEST_RUNNER_IMAGE
    handler.handle({"op": "lease.release", "id": lid})


def test_gate_does_not_impose_registry_images_on_custom_backend(gate_handler):
    host, handler = gate_handler
    resp = handler.handle({"op": "lease.request", "role": "env", "image": "local:agent", "timeout_s": 60})
    assert resp["ok"] is True, resp
    assert host.backend.provisioned[-1].spec.image == "local:agent"
    handler.handle({"op": "lease.release", "id": resp["result"]["id"]})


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


def test_gate_uses_operator_supplied_default_image(gate_handler):
    """Omitted images use the operator binding, not a platform image constant."""
    host, handler = gate_handler
    assert handler._default_image == TEST_RUNNER_IMAGE
    assert not handler._default_image.startswith("local:")
    resp = handler.handle({"op": "lease.request", "role": "env", "timeout_s": 60})
    assert resp["ok"] is True, resp
    assert host.backend.provisioned[-1].spec.image == TEST_RUNNER_IMAGE
    handler.handle({"op": "lease.release", "id": resp["result"]["id"]})


def test_gate_accepts_same_immutable_image_under_tag(gate_handler):
    host, handler = gate_handler
    image = "registry.example/agent:release@" + TEST_RUNNER_DIGEST
    result = handler.handle({"op": "lease.request", "role": "train", "image": image, "gpu": 1, "timeout_s": 60})
    assert result["ok"] is True, result
    assert host.backend.provisioned[-1].spec.image == image
    handler.handle({"op": "lease.release", "id": result["result"]["id"]})
