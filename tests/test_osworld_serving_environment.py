"""A serving lease is a plain vLLM image, so what it needs must travel into it.

The OSWorld serve environment named
``multivac_rsi.runtime_adapters.triton_atomic:SameDirectoryFileCacheManager`` as its
Triton cache manager. That spelling is right for an evaluator work unit, which
runs multivac_rsi code, and wrong for a serving lease, which is a vLLM image with no
multivac_rsi in it. Measured on one H200 on 2026-11-19: vLLM exited 1 fifteen
seconds in, with ``ModuleNotFoundError: No module named 'multivac_rsi'`` raised
inside the subprocess its architecture inspection runs, surfacing as
``Model architectures ['Qwen3_5ForConditionalGeneration'] failed to be
inspected``. ``--check-only`` cannot see this: it starts no server.

The repository's own answer, used by every inferencer and both trainers, is to
ship the module as a file and name it ``triton_same_directory``. The plugin now
does that, and owns both environment variables involved so a configuration
cannot reintroduce the broken spelling.
"""
import importlib
from pathlib import Path

import pytest


def _serving_module():
    package = "examples.task_packages.osworld_harness.adapters"
    try:
        return importlib.import_module(package + ".target_serving")
    except ModuleNotFoundError:
        module = importlib.import_module(
            "tests.test_osworld_harness")
        return module._serving_module()


serving = _serving_module()


def settings(**fields):
    base = {"image": "registry.example/vllm@sha256:" + "a" * 64, "context": 32768,
            "served_model": "osworld-target", "gpu": 1}
    return serving.ServeSettings(**{**base, **fields})


@pytest.mark.parametrize("owned", ["TRITON_CACHE_MANAGER", "PYTHONPATH"])
def test_a_configuration_cannot_set_the_environment_the_plugin_ships(owned):
    """The broken spelling was in a configuration; it cannot be written again."""
    with pytest.raises(ValueError, match="the plugin's to set"):
        settings(environment={owned: "whatever"})


def test_the_serve_command_names_the_cache_manager_that_travels_as_a_file():
    argv = serving.serve_argv(settings(), weights="/job/model", adapter=None, rank=None,
                              environment={"HF_HUB_OFFLINE": "1"})
    assignments = [part for part in argv if "=" in part and not part.startswith("-")]
    assert "TRITON_CACHE_MANAGER=" + serving.TRITON_CACHE_MANAGER in assignments
    assert "PYTHONPATH=" + serving.TRITON_COMPAT_DIR in assignments
    # The spelling that needs multivac_rsi importable must not appear at all.
    assert not any("multivac_rsi." in part for part in argv), (
        "a serving lease has no multivac_rsi; naming a module inside it exits vLLM at startup")
    # The configuration's own environment still reaches the server.
    assert "HF_HUB_OFFLINE=1" in assignments


def test_the_cache_manager_module_exists_where_the_plugin_will_ship_it_from():
    source = serving._TRITON_COMPAT
    assert Path(source).is_file(), (
        "the plugin ships %s into every serving lease; it is not there" % source)
    text = Path(source).read_text(encoding="utf-8")
    assert "SameDirectoryFileCacheManager" in text, (
        "the shipped module must define the class TRITON_CACHE_MANAGER names")
    # It is named after the module it is shipped as, not after its source path.
    assert serving.TRITON_COMPAT_TARGET.endswith("/triton_same_directory.py")
    assert serving.TRITON_CACHE_MANAGER.startswith("triton_same_directory:")


def test_the_compat_module_is_put_before_the_server_is_launched(tmp_path, monkeypatch):
    """Ordering claim, run rather than read.

    This asserted that one string appears before another in the function's
    source, which holds whichever order the operations run in -- move the put
    into a branch, or name it in a comment above, and the assertion still
    passes. So it runs ``served_target`` against the fake lease and reads the
    order of the operations it actually performed.
    """
    import sys
    from pathlib import Path as _Path

    sys.path.insert(0, str(_Path(__file__).resolve().parent))
    from test_osworld_target_authenticated import CONTEXT, full_checkpoint, served

    monkeypatch.setattr(serving, "POLL_S", 0)
    host, _ = served(tmp_path, monkeypatch)
    # The compat module ships on every round -- it is not a configured option.
    # The context has to be the one the fake server lists, or the readiness
    # loop would (correctly) keep asking until its deadline.
    with serving.served_target(host, settings(context=CONTEXT, ready_timeout_s=5),
                               full_checkpoint(tmp_path / "base")):
        pass
    puts = [index for index, (kind, value) in enumerate(host.events)
            if kind == "put" and value == serving.TRITON_COMPAT_TARGET]
    launches = [index for index, (kind, _) in enumerate(host.events) if kind == "launch"]
    assert puts, "the cache manager was never put into the lease"
    assert launches, "the server was never launched"
    assert puts[0] < launches[0], "the cache manager must be in the lease before vLLM starts"
