"""A model server's API key reaches its worker without entering a command line.

``launch_model_service`` backgrounds the argv it is given through
``connect_exec``, and the gateway records every such command line verbatim in
the session ledger (``_on_session_cmd`` stores ``{"cmd": cmdline}`` with no
redaction). It is also visible in ``ps`` inside the worker. So a server started
with ``--api-key sk-...``, or with an ``env VLLM_API_KEY=sk-... `` prefix, writes
its key into the run's own artifacts -- which is the opposite of what the key
was added for.

``Compute.exec`` takes an environment mapping instead, and the rjob backend
exports it over the channel's stdin for exactly this reason (its own comment
says so). These tests hold the two halves: with a secret environment the launch
takes that path and the value appears in no argument, and without one nothing
about the old path changes.
"""
from types import SimpleNamespace

import pytest

from multivac_rsi.host import Host

KEY = "sk-osworld-" + "7" * 32


class FakeCompute:
    """Records which exec path a launch took, with what argv and what environment."""

    def __init__(self):
        self.calls = []

    def connect_exec(self, lease, argv, timeout_s=None):
        self.calls.append({"via": "connect_exec", "argv": list(argv), "env": None})
        return SimpleNamespace(exit_code=0, timed_out=False, stdout="")

    def exec(self, lease, argv, timeout_s, env=None, **options):
        self.calls.append({"via": "exec", "argv": list(argv), "env": dict(env or {})})
        return SimpleNamespace(exit_code=0, timed_out=False, stdout="")

    def machine_entry(self, lease):
        raise AssertionError("the public host was given; no machine entry is needed")


class Stub:
    """Only ``host_compute`` is used by the method under test."""

    def __init__(self):
        self.compute = FakeCompute()

    def host_compute(self):
        return self.compute


def launch(**overrides):
    stub = Stub()
    asked = {"weight_dir": "/job/model", "port": 8001, "public_host": "10.0.0.7",
             "argv": ["env", "HF_HUB_OFFLINE=1", "python", "-m", "vllm.entrypoints.openai.api_server",
                      "--model", "/job/model", "--host", "0.0.0.0", "--port", "8001"]}
    asked.update(overrides)
    url = Host.launch_model_service(stub, "L1", **asked)
    return stub.compute.calls, url


def test_without_a_secret_environment_the_launch_path_is_unchanged():
    calls, url = launch()
    assert [call["via"] for call in calls] == ["connect_exec"]
    assert url == "http://10.0.0.7:8001"


def test_a_server_key_travels_in_the_environment_and_in_no_argument():
    calls, url = launch(environment={"VLLM_API_KEY": KEY})
    assert [call["via"] for call in calls] == ["exec"], "a secret went down the ledgered path"
    assert calls[0]["env"] == {"VLLM_API_KEY": KEY}
    for argument in calls[0]["argv"]:
        assert KEY not in argument, "the key is in the command line after all: %r" % argument
    assert url == "http://10.0.0.7:8001"


def test_the_pid_file_is_still_where_the_liveness_check_looks():
    """``serve_process_alive`` reads /tmp/model-serve-<port>.pid; both paths write it."""
    for environment in (None, {"VLLM_API_KEY": KEY}):
        calls, _ = launch(environment=environment)
        shell = " ".join(calls[0]["argv"])
        assert "/tmp/model-serve-8001.pid" in shell
        assert "/tmp/model-serve-8001.log" in shell


def test_an_empty_environment_is_not_a_secret():
    """A caller that passes nothing to export should not change paths."""
    calls, _ = launch(environment={})
    assert [call["via"] for call in calls] == ["connect_exec"]


def test_a_failed_launch_still_fails_on_the_secret_path():
    class Failing(FakeCompute):
        def exec(self, lease, argv, timeout_s, env=None, **options):
            super().exec(lease, argv, timeout_s, env=env)
            return SimpleNamespace(exit_code=1, timed_out=False, stdout="")

    stub = Stub()
    stub.compute = Failing()
    with pytest.raises(RuntimeError, match="model service launch failed"):
        Host.launch_model_service(stub, "L1", weight_dir="/job/model", port=8001,
                                  public_host="10.0.0.7", argv=["python", "-m", "vllm"],
                                  environment={"VLLM_API_KEY": KEY})
