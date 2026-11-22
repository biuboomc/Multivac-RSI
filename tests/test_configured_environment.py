"""A package can now name an environment, and the Host closes what it built.

``Host.from_task_package`` has taken an ``evaluation_environment`` since the
evaluation runtime context was introduced, and no caller in this repository
has ever passed one -- the contract was unreachable from configuration. These
tests are about that reachability, not about browsergym: the adapter here is
never started, because selecting one and running one are separate steps.
"""
import json

import pytest
from multivac_rsi.compute.backends.local import LocalProcessBackend
from multivac_rsi.host import Host
from multivac_rsi.run_config import RunConfig
from multivac_rsi.task_package import load_task_package
from test_run_config import setup_config

ENVIRONMENT = {"adapter": "browsergym", "task": "browsergym/miniwob.click-test",
               "observation_keys": ["url", "axtree_txt"]}


def _package(tmp_path, environment):
    path, _raw = setup_config(tmp_path)
    task = tmp_path / "package" / "task.json"
    spec = json.loads(task.read_text())
    extra = dict(spec.get("extra") or {})
    if environment is not None:
        extra["environment"] = environment
    spec["extra"] = extra
    task.write_text(json.dumps(spec), encoding="utf-8")
    config = RunConfig.load(path)
    return load_task_package(config.package), config


def _host(tmp_path, environment):
    package, config = _package(tmp_path, environment)
    return Host.from_task_package(package, LocalProcessBackend(tmp_path / "units"),
                                  config.run_dir, defer_evaluation=True)


def test_a_package_that_declares_an_environment_gets_one(tmp_path):
    host = _host(tmp_path, ENVIRONMENT)
    try:
        built = host._evaluation_environment
        assert built is not None
        assert built.name == "browsergym"
        assert built.task == "browsergym/miniwob.click-test"
        assert built.observation_keys == ("url", "axtree_txt")
    finally:
        host.close()


def test_a_package_that_declares_none_gets_none(tmp_path):
    host = _host(tmp_path, None)
    try:
        assert host._evaluation_environment is None
    finally:
        host.close()


def test_a_bad_environment_configuration_fails_before_the_run_opens(tmp_path):
    """And the Host it half-built is closed, not left holding the gateway."""
    with pytest.raises(ValueError, match="names its gymnasium task id"):
        _host(tmp_path, {"adapter": "browsergym"})


def test_an_unknown_environment_adapter_is_refused(tmp_path):
    from multivac_rsi.environment_runtime import EnvironmentRuntimeError
    with pytest.raises(EnvironmentRuntimeError, match="unknown environment adapter"):
        _host(tmp_path, {"adapter": "nonesuch"})


def test_the_host_closes_the_environment_it_built(tmp_path):
    """One passed in as an object belongs to its caller; one built here does not."""
    host = _host(tmp_path, ENVIRONMENT)
    closed = []

    class Recorder:
        def close(self):
            closed.append(True)

    host._evaluation_environment = Recorder()
    host.close()
    assert closed == [True]


def test_an_environment_that_refuses_to_close_does_not_block_the_run_closing(tmp_path):
    host = _host(tmp_path, ENVIRONMENT)

    class Stubborn:
        def close(self):
            raise RuntimeError("the browser will not go")

    host._evaluation_environment = Stubborn()
    host.close()
    assert host._closed is True
