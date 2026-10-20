"""BrainboxEnvironment lifecycle with fake management and SDK (needs Harbor installed)."""
import asyncio
import hashlib
import json

import pytest

pytest.importorskip("harbor")
pytest.importorskip("opensandbox")

from harbor.models.task.config import EnvironmentConfig  # noqa: E402
from harbor.models.trial.paths import TrialPaths  # noqa: E402
from rsiplat.harbor_environments import brainbox as module  # noqa: E402

DOCKERFILE = b"FROM base\nWORKDIR /app\n"
IMAGE = "registry.example/task@sha256:" + "b" * 64


class FakeManagement:
    instances = []

    def __init__(self, **kwargs):
        self.project = kwargs["project"]
        self.calls = []
        FakeManagement.instances.append(self)

    def ensure_environment(self, spec):
        self.calls.append(("ensure", spec))
        return {"id": "env-1"}, False

    def create_sandbox(self, environment_id, name, lifecycle_minutes):
        self.calls.append(("create", environment_id, name, lifecycle_minutes))
        return {"id": "sbx-1"}

    def wait_running(self, sandbox_id, timeout_s):
        self.calls.append(("wait", sandbox_id))

    def stop_sandbox(self, sandbox_id):
        self.calls.append(("stop", sandbox_id))

    def delete_sandbox(self, sandbox_id):
        self.calls.append(("delete", sandbox_id))


class FakeSandbox:
    def __init__(self):
        self.closed = self.killed = False

    async def close(self):
        self.closed = True

    async def kill(self):
        self.killed = True


class FakeSdkSandbox:
    connected = []

    @classmethod
    async def connect(cls, sandbox_id, connection_config=None, **kwargs):
        sandbox = FakeSandbox()
        cls.connected.append((sandbox_id, connection_config, sandbox))
        return sandbox


@pytest.fixture
def env_factory(tmp_path, monkeypatch):
    FakeManagement.instances.clear()
    FakeSdkSandbox.connected.clear()
    monkeypatch.setattr(module, "BrainboxClient", FakeManagement)
    monkeypatch.setenv("TEST_BRAINBOX_KEY", "ak-000000:sk-111111")
    task_dir = tmp_path / "environment"
    task_dir.mkdir()
    (task_dir / "Dockerfile").write_bytes(DOCKERFILE)
    digest = hashlib.sha256(DOCKERFILE).hexdigest()

    def make(**overrides):
        kwargs = dict(api_base="https://box.example/brainbox", project="proj-a", credential_env="TEST_BRAINBOX_KEY",
                      dockerfile_images={digest: IMAGE}, record_path=str(tmp_path / "records.jsonl"),
                      skip_health_check=True)
        kwargs.update(overrides)
        return module.BrainboxEnvironment(task_dir, "aime-1", "trial-1", TrialPaths(tmp_path / "trial"),
                                          EnvironmentConfig(), **kwargs)
    return make


def run_lifecycle(environment, delete):
    sdk = {"Sandbox": FakeSdkSandbox, "ConnectionConfig": lambda **kwargs: kwargs}
    environment._sandbox = asyncio.run(environment._create_sandbox(sdk))
    asyncio.run(environment.stop(delete=delete))


def test_dockerfile_is_mapped_to_the_configured_image_and_stop_keeps_the_record(env_factory, tmp_path):
    environment = env_factory()
    run_lifecycle(environment, delete=True)
    calls = FakeManagement.instances[-1].calls
    ensure = calls[0][1]
    assert ensure["image"] == {"uri": IMAGE} and ensure["name"].startswith("harbor-")
    assert [call[0] for call in calls] == ["ensure", "create", "wait", "stop"]
    sandbox_id, connection, sandbox = FakeSdkSandbox.connected[0]
    assert sandbox_id == "sbx-1" and sandbox.closed and not sandbox.killed
    assert connection["domain"] == "https://box.example/brainbox" and connection["use_server_proxy"] is True
    events = [json.loads(line) for line in (tmp_path / "records.jsonl").read_text().splitlines()]
    assert [event["event"] for event in events] == ["environment", "sandbox", "stopped"]
    assert events[1]["environment_id"] == "env-1" and events[1]["sandbox_id"] == "sbx-1"
    assert "ak-000000" not in (tmp_path / "records.jsonl").read_text()


def test_permanent_deletion_needs_explicit_configuration(env_factory):
    run_lifecycle(env_factory(hard_delete=True), delete=True)
    assert FakeManagement.instances[-1].calls[-1] == ("delete", "sbx-1")
    run_lifecycle(env_factory(hard_delete=True), delete=False)
    assert FakeManagement.instances[-1].calls[-1] == ("stop", "sbx-1")


def test_unmapped_dockerfile_and_derived_connection_fields_are_refused(env_factory):
    with pytest.raises(ValueError, match="no prepared image"):
        env_factory(dockerfile_images={})
    with pytest.raises(ValueError, match="derived"):
        env_factory(domain="https://elsewhere")


def test_failed_connection_stops_the_created_sandbox(env_factory):
    environment = env_factory()

    class Refusing:
        @classmethod
        async def connect(cls, *args, **kwargs):
            raise RuntimeError("connect failed")
    with pytest.raises(RuntimeError, match="connect failed"):
        asyncio.run(environment._create_sandbox({"Sandbox": Refusing, "ConnectionConfig": lambda **kwargs: kwargs}))
    assert FakeManagement.instances[-1].calls[-1] == ("stop", "sbx-1")


def test_api_base_can_come_from_the_environment(env_factory, monkeypatch):
    monkeypatch.setenv("TEST_BRAINBOX_API", "https://box.example/brainbox\r\n")
    environment = env_factory(api_base=None, api_base_env="TEST_BRAINBOX_API")
    assert environment is not None
    with pytest.raises(ValueError, match="exactly one"):
        env_factory(api_base_env="TEST_BRAINBOX_API")
    monkeypatch.delenv("TEST_BRAINBOX_API")
    with pytest.raises(ValueError, match="TEST_BRAINBOX_API"):
        env_factory(api_base=None, api_base_env="TEST_BRAINBOX_API")
