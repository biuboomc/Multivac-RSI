"""BrainboxEnvironment lifecycle with fake management and SDK (needs Harbor installed)."""
import asyncio
import hashlib
import json
import shlex
import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

pytest.importorskip("harbor")
pytest.importorskip("opensandbox")

from harbor.models.task.config import EnvironmentConfig, NetworkMode, NetworkPolicy  # noqa: E402
from harbor.models.trial.paths import TrialPaths  # noqa: E402
from multivac_rsi_evals_harbor.harbor_environments import brainbox as module  # noqa: E402
from multivac_rsi_evals_harbor.sandboxes.brainbox import BrainboxClient  # noqa: E402

DOCKERFILE = b"FROM base\nWORKDIR /app\n"
IMAGE = "registry.example/task@sha256:" + "b" * 64


class FakeManagement:
    instances = []
    threads = []
    pending_polls = 0  # status checks that still report the sandbox queued; None: queued for good
    create_gate = None  # an Event the create request waits for

    def __init__(self, **kwargs):
        self.project = kwargs["project"]
        self.calls = []
        self.pending = FakeManagement.pending_polls
        FakeManagement.instances.append(self)

    def ensure_environment(self, spec):
        self.calls.append(("ensure", spec))
        return {"id": "env-1"}, False

    def create_sandbox(self, environment_id, name, lifecycle_minutes):
        self.calls.append(("create", environment_id, name, lifecycle_minutes))
        if FakeManagement.create_gate is not None:
            FakeManagement.create_gate.wait(10)
        return {"id": "sbx-1"}

    def poll_running(self, sandbox_id):
        self.calls.append(("poll", sandbox_id))
        FakeManagement.threads.append(threading.current_thread().name)
        if self.pending is None or self.pending > 0:
            self.pending = None if self.pending is None else self.pending - 1
            return None
        return {"id": sandbox_id}

    def wait_running(self, sandbox_id, timeout_s):
        # The blocking client loop, polling as Brainbox is polled.
        self.calls.append(("wait", sandbox_id))
        return BrainboxClient.wait_running(self, sandbox_id, timeout_s, interval_s=0.01)

    def stop_sandbox(self, sandbox_id):
        self.calls.append(("stop", sandbox_id))

    def delete_sandbox(self, sandbox_id):
        self.calls.append(("delete", sandbox_id))


def execution(code=0, stdout="", stderr=""):
    # One message per line without its newline, as the OpenSandbox SDK streams them.
    return SimpleNamespace(exit_code=code, error=None, logs=SimpleNamespace(
        stdout=[SimpleNamespace(text=line) for line in stdout.splitlines()],
        stderr=[SimpleNamespace(text=line) for line in stderr.splitlines()]))


ISOLATED = execution(0, "interfaces=lo\ncapeff=00000000000005fb\nloopback=down\n")


class FakeCommands:
    def __init__(self, replies):
        self.replies, self.calls = replies, []

    async def run(self, command, opts=None):
        self.calls.append((command, opts))
        if command == module._OFFLINE_SETUP:
            return self.replies.get("setup", execution(0))
        if command == module.offline_command(module._OFFLINE_CHECK):
            return self.replies.get("check", ISOLATED)
        return execution(0, "ran")


class FakeOpts(dict):
    model_fields = {"uid": None}

    def __init__(self, **kwargs):
        super().__init__(kwargs)


class FakeStream:
    def __init__(self, chunks):
        self.chunks, self.closed, self.served = list(chunks), False, 0

    def __aiter__(self):
        return self

    async def __anext__(self):
        if not self.chunks:
            raise StopAsyncIteration
        self.served += 1
        return self.chunks.pop(0)

    async def aclose(self):
        self.closed = True


class FakeFiles:
    def __init__(self):
        self.content, self.streams = {}, []

    async def read_bytes(self, path):
        raise AssertionError("files are streamed, never read whole")

    async def read_bytes_stream(self, path):
        data = self.content[path]
        stream = FakeStream([data[i:i + 4] for i in range(0, len(data), 4)])
        self.streams.append(stream)
        return stream

    async def search(self, entry):
        return [SimpleNamespace(path=path, entry_type="EntryType.FILE") for path in self.content
                if path.startswith(entry.path)]


class FakeSandbox:
    replies = {}

    def __init__(self):
        self.closed = self.killed = False
        self.commands = FakeCommands(FakeSandbox.replies)
        self.files = FakeFiles()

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
    FakeManagement.threads.clear()
    FakeManagement.pending_polls = 0
    FakeManagement.create_gate = None
    FakeSdkSandbox.connected.clear()
    FakeSandbox.replies = {}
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


SDK = {"Sandbox": FakeSdkSandbox, "ConnectionConfig": lambda **kwargs: kwargs, "RunCommandOpts": FakeOpts}


def run_lifecycle(environment, delete):
    environment._sandbox = asyncio.run(environment._create_sandbox(SDK))
    asyncio.run(environment.stop(delete=delete))


def test_dockerfile_is_mapped_to_the_configured_image_and_stop_keeps_the_record(env_factory, tmp_path):
    environment = env_factory()
    run_lifecycle(environment, delete=True)
    calls = FakeManagement.instances[-1].calls
    ensure = calls[0][1]
    assert ensure["image"] == {"uri": IMAGE} and ensure["name"].startswith("harbor-")
    assert [call[0] for call in calls] == ["ensure", "create", "poll", "stop"]
    sandbox_id, connection, sandbox = FakeSdkSandbox.connected[0]
    assert sandbox_id == "sbx-1" and sandbox.closed and not sandbox.killed
    assert connection["domain"] == "https://box.example/brainbox" and connection["use_server_proxy"] is True
    events = [json.loads(line) for line in (tmp_path / "records.jsonl").read_text().splitlines()]
    assert [event["event"] for event in events] == ["environment", "sandbox", "network", "stopped"]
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


def test_a_queued_sandbox_is_polled_in_the_management_pool(env_factory):
    FakeManagement.pending_polls = 3
    run_lifecycle(env_factory(ready_poll_interval_sec=0.001), delete=False)
    assert [call[0] for call in FakeManagement.instances[-1].calls] == [
        "ensure", "create", "poll", "poll", "poll", "poll", "stop"]
    assert FakeManagement.threads and all(name.startswith("brainbox-management") for name in FakeManagement.threads)


def test_queued_sandboxes_leave_the_default_executor_free(env_factory):
    # asyncio resolves host names in its default executor: sandboxes waiting in it
    # stalled every new connection of the trials still running.
    FakeManagement.pending_polls = None

    async def main():
        loop = asyncio.get_running_loop()
        loop.set_default_executor(ThreadPoolExecutor(2))
        starts = [asyncio.create_task(env_factory(ready_poll_interval_sec=0.01)._create_sandbox(SDK))
                  for _ in range(4)]
        await asyncio.sleep(0.1)
        try:
            return await asyncio.wait_for(loop.run_in_executor(None, lambda: "free"), 2)
        finally:
            for start in starts:
                start.cancel()
            await asyncio.gather(*starts, return_exceptions=True)
    assert asyncio.run(main()) == "free"
    assert all(instance.calls[-1] == ("stop", "sbx-1") for instance in FakeManagement.instances)


def test_a_start_timeout_cancels_the_wait_and_stops_the_queued_sandbox(env_factory, tmp_path):
    FakeManagement.pending_polls = None
    environment = env_factory(ready_poll_interval_sec=0.01)
    with pytest.raises(asyncio.TimeoutError):
        asyncio.run(asyncio.wait_for(environment._create_sandbox(SDK), 0.2))
    assert FakeManagement.instances[-1].calls[-1] == ("stop", "sbx-1")
    assert records(tmp_path, "stopped")[-1]["sandbox_id"] == "sbx-1"
    assert environment._brainbox_sandbox_id is None


def test_a_start_cancelled_during_create_stops_the_sandbox_once_created(env_factory):
    gate = FakeManagement.create_gate = threading.Event()
    environment = env_factory()

    async def main():
        start = asyncio.create_task(environment._create_sandbox(SDK))
        await asyncio.sleep(0.05)
        start.cancel()
        with pytest.raises(asyncio.CancelledError):
            await start
        await environment.stop(delete=False)  # Harbor's teardown, before the create returns
        gate.set()
        for _ in range(500):
            if FakeManagement.instances[-1].calls[-1] == ("stop", "sbx-1"):
                return
            await asyncio.sleep(0.01)
    asyncio.run(main())
    calls = [call[0] for call in FakeManagement.instances[-1].calls]
    assert calls == ["ensure", "create", "stop"] and environment._brainbox_sandbox_id is None


@pytest.mark.parametrize("setting", [{"management_threads": 0}, {"management_threads": True},
                                     {"ready_poll_interval_sec": 0}, {"ready_poll_interval_sec": "2"}])
def test_management_settings_must_be_positive(env_factory, setting):
    with pytest.raises(ValueError, match="positive"):
        env_factory(**setting)


def test_api_base_can_come_from_the_environment(env_factory, monkeypatch):
    monkeypatch.setenv("TEST_BRAINBOX_API", "https://box.example/brainbox\r\n")
    environment = env_factory(api_base=None, api_base_env="TEST_BRAINBOX_API")
    assert environment is not None
    with pytest.raises(ValueError, match="exactly one"):
        env_factory(api_base_env="TEST_BRAINBOX_API")
    monkeypatch.delenv("TEST_BRAINBOX_API")
    with pytest.raises(ValueError, match="TEST_BRAINBOX_API"):
        env_factory(api_base=None, api_base_env="TEST_BRAINBOX_API")


def records(tmp_path, event):
    lines = (tmp_path / "records.jsonl").read_text().splitlines()
    return [entry for entry in map(json.loads, lines) if entry["event"] == event]


def test_offline_sandbox_runs_every_command_in_a_checked_loopback_only_namespace(env_factory, tmp_path):
    environment = env_factory(network="none")
    assert environment.capabilities.disable_internet
    environment._sandbox = asyncio.run(environment._create_sandbox(SDK))
    commands = environment._sandbox.commands.calls
    (setup, setup_opts), (check, check_opts) = commands
    assert setup == module._OFFLINE_SETUP and setup_opts["uid"] == 0
    assert check == module.offline_command(module._OFFLINE_CHECK) and "uid" not in check_opts
    result = asyncio.run(environment.exec("echo 'a b' > /tmp/x", cwd="/app", env={"K": "v"}))
    command, opts = commands[-1]
    assert result.stdout == "ran\n" and opts.working_directory == "/app" and opts.envs["K"] == "v"
    argv = shlex.split(command)
    assert argv[:3] == ["nsenter", "--net=" + module.OFFLINE_NAMESPACE, "--"]
    assert "--bounding-set=-sys_admin" in argv and argv[-3:] == ["bash", "-c", "echo 'a b' > /tmp/x"]
    [network] = records(tmp_path, "network")
    assert network["mode"] == "none" and network["source"] == "config" and network["task_policy"] == "public"
    assert network["interfaces"] == ["lo"] and network["loopback"] == "down"
    asyncio.run(environment.stop(delete=False))


def test_an_unrouted_kernel_tunnel_device_does_not_fail_the_offline_check(env_factory, tmp_path):
    # v02gpu-c2-aime26-20261115b: some Brainbox nodes give every new namespace a tunl0.
    FakeSandbox.replies = {"check": execution(
        0, "interfaces=lo,tunl0\ncapeff=00000000000005fb\nrouted=\nloopback=down\n")}
    environment = env_factory(network="none")
    environment._sandbox = asyncio.run(environment._create_sandbox(SDK))
    [network] = records(tmp_path, "network")
    assert network["mode"] == "none" and network["interfaces"] == ["lo"]
    assert network["unrouted_fallback_devices"] == ["tunl0"]
    asyncio.run(environment.stop(delete=False))


def test_downloads_are_streamed_and_capped(env_factory, tmp_path):
    # v02gpu-c2-aime26-20261115c: a 3 GB recording read whole OOM-killed the job runner.
    environment = env_factory(max_download_bytes=10)
    environment._sandbox = asyncio.run(environment._create_sandbox(SDK))
    files = environment._sandbox.files
    files.content = {"/logs/agent/recording.cast": b"x" * 4096, "/logs/agent/small.txt": b"hello"}
    sdk = {**SDK, "SearchEntry": lambda **kwargs: SimpleNamespace(**kwargs)}
    environment._load_opensandbox = lambda: sdk
    asyncio.run(environment.download_dir("/logs/agent", tmp_path / "out"))
    assert (tmp_path / "out" / "recording.cast").read_bytes() == b"x" * 10
    assert (tmp_path / "out" / "small.txt").read_bytes() == b"hello"
    assert all(stream.closed for stream in files.streams) and files.streams[0].served == 3
    asyncio.run(environment.download_file("/logs/agent/small.txt", tmp_path / "one" / "s.txt"))
    assert (tmp_path / "one" / "s.txt").read_bytes() == b"hello"
    [truncated] = records(tmp_path, "download_truncated")
    assert truncated["path"] == "/logs/agent/recording.cast" and truncated["kept_bytes"] == 10
    with pytest.raises(ValueError, match="max_download_bytes"):
        env_factory(max_download_bytes=0)


def test_the_task_network_policy_decides_by_default(env_factory, tmp_path):
    public = env_factory()
    public._sandbox = asyncio.run(public._create_sandbox(SDK))
    assert public._sandbox.commands.calls == []
    asyncio.run(public.exec("echo hi"))
    assert public._sandbox.commands.calls[-1][0] == "echo hi"
    assert records(tmp_path, "network")[-1]["mode"] == "public"
    closed = env_factory(network_policy=NetworkPolicy(network_mode=NetworkMode.NO_NETWORK))
    closed._sandbox = asyncio.run(closed._create_sandbox(SDK))
    asyncio.run(closed.exec("echo hi"))
    assert closed._sandbox.commands.calls[-1][0] == module.offline_command("echo hi")
    last = records(tmp_path, "network")[-1]
    assert last["mode"] == "none" and last["source"] == "task" and last["task_policy"] == "no-network"


@pytest.mark.parametrize("replies, message", [
    ({"setup": execution(3, "", "offline network needs: nsenter")}, "setup failed"),
    ({"check": execution(0, "interfaces=eth0,lo\ncapeff=00000000000005fb\nloopback=up\n")}, "check failed"),
    ({"check": execution(0, "interfaces=lo\ncapeff=00000000002005fb\nloopback=up\n")}, "check failed"),
    ({"check": execution(0, "interfaces=lo\ncapeff=00000000000005fb\n")}, "check failed"),
    # A kernel fallback tunnel is accepted only unrouted and unconfigurable.
    ({"check": execution(0, "interfaces=lo,tunl0\ncapeff=00000000000005fb\nloopback=down\n")}, "check failed"),
    ({"check": execution(0, "interfaces=lo,tunl0\ncapeff=00000000000005fb\nrouted=tunl0\nloopback=down\n")},
     "check failed"),
    ({"check": execution(0, "interfaces=lo,tunl0\ncapeff=00000000000015fb\nrouted=\nloopback=down\n")},
     "check failed"),
    ({"check": execution(0, "interfaces=eth0,lo\ncapeff=00000000000005fb\nrouted=\nloopback=down\n")},
     "check failed"),
])
def test_an_unproven_isolation_stops_the_sandbox(env_factory, replies, message):
    FakeSandbox.replies = replies
    environment = env_factory(network="none")
    with pytest.raises(RuntimeError, match=message):
        asyncio.run(environment._create_sandbox(SDK))
    assert FakeManagement.instances[-1].calls[-1] == ("stop", "sbx-1")


def test_unknown_modes_allowlists_and_non_root_offline_commands_are_refused(env_factory):
    with pytest.raises(ValueError, match="network must be one of"):
        env_factory(network="public")
    with pytest.raises(ValueError, match="allowlist"):
        env_factory(network_policy=NetworkPolicy(network_mode=NetworkMode.ALLOWLIST, allowed_hosts=["pypi.org"]))
    environment = env_factory(network="none")
    environment._sandbox = asyncio.run(environment._create_sandbox(SDK))
    with pytest.raises(ValueError, match="root only"):
        asyncio.run(environment.exec("id", user=1000))
    asyncio.run(environment.exec("id", user="root"))
    assert environment._sandbox.commands.calls[-1][0] == module.offline_command("id")


def test_exec_puts_back_the_newlines_brainbox_strips(env_factory):
    environment = env_factory()
    environment._sandbox = asyncio.run(environment._create_sandbox(SDK))
    lines = SimpleNamespace(exit_code=None, error="boom", logs=SimpleNamespace(
        stdout=[SimpleNamespace(text=t) for t in ("$ ls", "", "a b", "done\n")],
        stderr=[SimpleNamespace(text="warn")]))

    async def run(command, opts=None):
        return lines
    environment._sandbox.commands.run = run
    result = asyncio.run(environment.exec("ls"))
    assert result.stdout == "$ ls\n\na b\ndone\n" and result.stderr == "warn\n" and result.return_code == 1
