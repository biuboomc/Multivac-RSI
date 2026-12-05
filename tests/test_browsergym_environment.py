"""The first implementation of the platform's environment contract.

The driver that runs inside the pinned image is replaced here by a stub
speaking the same one-JSON-object-per-line protocol, the way the VLMEvalKit
tests put a stub where ``run.py`` stands. What the stub stands for is
browsergym; what is under test is everything between the contract's six
methods and that wire.
"""
import json
import subprocess
import sys

import pytest

from multivac_rsi.adapters import EnvironmentAdapterBridge
from multivac_rsi.environment_runtime import (EnvironmentRuntimeError,
                                         default_environment_registry,
                                         environment_adapter_from_config)
from multivac_rsi_evals_frameworks.browsergym import (DRIVER_SHA256, DRIVER_TEMPLATE, PROTOCOL,
                                             BrowsergymEnvironmentAdapter,
                                             BrowsergymEnvironmentError,
                                             BrowsergymProtocolError)

TASK = "browsergym/miniwob.click-test"

#: A stub browsergym: it keeps the same observation shape and action log the
#: real driver does, without playwright, chromium, or a page.
STUB = r"""
import json, sys
state = {"spec": None, "obs": None, "steps": 0, "clicked": False}

def send(payload):
    sys.stdout.write(json.dumps(payload) + "\n"); sys.stdout.flush()

def observation():
    return {"url": "http://miniwob/click-test",
            "last_action_error": "",
            "axtree_txt": "Clicked once" if state["clicked"] else "Not clicked",
            "elapsed_time": 0.5,
            "screenshot": "<array>"}

for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    request = json.loads(line)
    op = request.get("op")
    try:
        if op == "hello":
            state["spec"] = request["spec"]
            result = {"protocol": "multivac_rsi.environment.stdio.v1",
                      "versions": {"browsergym": "0.14.3", "playwright": "1.44.0"},
                      "pid": 1}
        elif op == "reset":
            state["obs"] = observation(); state["steps"] = 0; state["clicked"] = False
            result = {"keys": sorted(state["obs"]), "info": {"seed": request.get("seed")}}
        elif op == "act":
            if state["obs"] is None:
                raise LookupError("act before reset")
            state["steps"] += 1
            state["clicked"] = request["action"].startswith("click")
            result = {"reward": 1.0 if state["clicked"] else 0.0, "terminated": state["clicked"],
                      "truncated": False, "steps": state["steps"], "info": {}}
        elif op == "observe":
            if state["obs"] is None:
                raise LookupError("observe before reset")
            obs = observation()
            out = {}
            for key in request["keys"]:
                if key == "screenshot_png":
                    out[key] = {"path": "/tmp/shot.png", "bytes": 3, "sha256": "ab"}
                elif key not in obs:
                    raise KeyError("the observation has no key %r; it carries %s"
                                   % (key, ", ".join(sorted(obs))))
                else:
                    out[key] = obs[key]
            result = out
        elif op == "close":
            result = {"closed": True}
        else:
            raise LookupError("unknown op %r" % op)
        send({"ok": True, "result": result})
    except Exception as error:
        send({"ok": False, "kind": type(error).__name__, "error": str(error)})
    if op == "close":
        break
"""

#: A driver that answers something this adapter cannot read.
GARBLED = "import sys\nfor line in sys.stdin:\n    sys.stdout.write('not json\\n'); sys.stdout.flush()\n"

#: A driver that exits without answering at all.
SILENT = "raise SystemExit(3)\n"


def _adapter(**extra):
    target = {"adapter": "browsergym", "task": TASK, "python": sys.executable, **extra}
    built = BrowsergymEnvironmentAdapter.from_target(target)
    built.driver = STUB
    return built


# -- configuration ---------------------------------------------------------

def test_a_target_names_its_task():
    with pytest.raises(ValueError, match="names its gymnasium task id"):
        BrowsergymEnvironmentAdapter.from_target({"adapter": "browsergym"})


def test_a_target_may_not_carry_python_source():
    for field in ("driver", "code", "action_mapping", "env_class"):
        with pytest.raises(ValueError, match=field):
            BrowsergymEnvironmentAdapter.from_target({"task": TASK, field: "whatever"})


def test_a_misspelled_field_is_refused_rather_than_ignored():
    with pytest.raises(ValueError, match="headles"):
        BrowsergymEnvironmentAdapter.from_target({"task": TASK, "headles": True})


def test_the_raw_screenshot_cannot_be_asked_for():
    """It is an image array and observe() goes into the trajectory."""
    with pytest.raises(ValueError, match="screenshot_png"):
        BrowsergymEnvironmentAdapter.from_target(
            {"task": TASK, "observation_keys": ["url", "screenshot"]})


def test_headless_has_one_place_that_decides_it():
    with pytest.raises(ValueError, match="headless is its own field"):
        BrowsergymEnvironmentAdapter.from_target(
            {"task": TASK, "task_kwargs": {"headless": False}})


def test_observation_keys_are_a_nonempty_list_without_repeats():
    with pytest.raises(ValueError, match="non-empty list"):
        BrowsergymEnvironmentAdapter.from_target({"task": TASK, "observation_keys": []})
    with pytest.raises(ValueError, match="repeats"):
        BrowsergymEnvironmentAdapter.from_target({"task": TASK, "observation_keys": ["url", "url"]})


def test_max_steps_and_timeout_are_positive_integers():
    for field, value in (("max_steps", 0), ("max_steps", "3"), ("timeout_s", 0), ("timeout_s", 1.5)):
        with pytest.raises(ValueError, match=field):
            BrowsergymEnvironmentAdapter.from_target({"task": TASK, field: value})


def test_the_spec_handed_to_the_driver_carries_no_credential():
    adapter = _adapter(env={"PLAYWRIGHT_BROWSERS_PATH": "/opt/pw"})
    assert set(adapter.spec()) == {"task", "task_kwargs", "headless", "artifacts_dir"}
    assert "PLAYWRIGHT_BROWSERS_PATH" not in json.dumps(adapter.spec())


# -- the contract ----------------------------------------------------------

def test_it_satisfies_the_platform_environment_contract():
    """The bridge is what every evaluation runtime context would wrap it in."""
    adapter = _adapter()
    try:
        bridge = EnvironmentAdapterBridge(adapter)
        assert bridge.kind == "environment"
    finally:
        adapter.close()


def test_an_episode_resets_acts_and_observes():
    adapter = _adapter(observation_keys=["url", "axtree_txt"])
    try:
        reset = adapter.reset(seed=7)
        assert "axtree_txt" in reset["keys"]
        assert adapter.observe()["axtree_txt"] == "Not clicked"
        step = adapter.act({"action": "click('42')"})
        assert step["reward"] == 1.0 and step["terminated"] is True and step["steps"] == 1
        assert adapter.observe()["axtree_txt"] == "Clicked once"
    finally:
        adapter.close()


def test_the_handshake_reads_versions_out_of_the_image_and_names_the_driver():
    adapter = _adapter()
    try:
        hello = adapter.handshake()
        assert hello["protocol"] == PROTOCOL
        assert hello["versions"]["browsergym"] == "0.14.3"
        assert hello["driver_sha256"] == DRIVER_SHA256
    finally:
        adapter.close()


def test_an_action_is_a_mapping_with_exactly_one_key():
    adapter = _adapter()
    try:
        adapter.reset()
        for bad in ({"action": "click('1')", "note": "extra"}, {}, {"line": "click('1')"}):
            with pytest.raises(ValueError, match="one line of its action set"):
                adapter.act(bad)
        for bad in ({"action": ""}, {"action": 3}):
            with pytest.raises(ValueError, match="non-empty string"):
                adapter.act(bad)
    finally:
        adapter.close()


def test_acting_or_observing_before_a_reset_is_refused_here():
    """Before the driver is even started, so no episode can be half-begun."""
    adapter = _adapter()
    with pytest.raises(BrowsergymEnvironmentError, match="before reset"):
        adapter.observe()
    with pytest.raises(BrowsergymEnvironmentError, match="before reset"):
        adapter.act({"action": "click('1')"})
    assert adapter._process is None


def test_max_steps_stops_the_episode_at_the_configured_number():
    adapter = _adapter(max_steps=2)
    try:
        adapter.reset()
        adapter.act({"action": "noop()"})
        adapter.act({"action": "noop()"})
        with pytest.raises(BrowsergymEnvironmentError, match="2 configured steps"):
            adapter.act({"action": "noop()"})
    finally:
        adapter.close()


def test_a_state_mapping_is_refused_because_an_episode_starts_from_a_seed():
    adapter = _adapter()
    try:
        with pytest.raises(ValueError, match="starts from a seed"):
            adapter.reset(state={"url": "x"})
    finally:
        adapter.close()


def test_a_key_the_observation_lacks_is_refused_and_the_available_ones_named():
    adapter = _adapter(observation_keys=["nonesuch"])
    try:
        adapter.reset()
        with pytest.raises(BrowsergymEnvironmentError) as caught:
            adapter.observe()
        assert "nonesuch" in str(caught.value) and "axtree_txt" in str(caught.value)
    finally:
        adapter.close()


# -- snapshot is a replay --------------------------------------------------

def test_a_snapshot_is_the_seed_and_the_action_log():
    adapter = _adapter()
    try:
        adapter.reset(seed=11)
        adapter.act({"action": "noop()"})
        adapter.act({"action": "click('42')"})
        snapshot = adapter.snapshot()
        assert snapshot["kind"] == "replay"
        assert snapshot["seed"] == 11
        assert snapshot["actions"] == ("noop()", "click('42')")
        assert snapshot["task"] == TASK
    finally:
        adapter.close()


def test_restoring_replays_the_actions_in_order():
    adapter = _adapter(observation_keys=["axtree_txt"])
    try:
        adapter.reset(seed=11)
        adapter.act({"action": "click('42')"})
        snapshot = adapter.snapshot()
        adapter.reset(seed=11)
        assert adapter.observe()["axtree_txt"] == "Not clicked"
        adapter.restore(snapshot)
        assert adapter.observe()["axtree_txt"] == "Clicked once"
        assert adapter.snapshot()["actions"] == snapshot["actions"]
    finally:
        adapter.close()


def test_a_snapshot_from_another_task_is_refused():
    adapter = _adapter()
    try:
        adapter.reset()
        snapshot = dict(adapter.snapshot())
        snapshot["task"] = "browsergym/miniwob.other"
        with pytest.raises(ValueError, match="belongs to task"):
            adapter.restore(snapshot)
    finally:
        adapter.close()


def test_a_snapshot_taken_with_another_driver_is_refused():
    adapter = _adapter()
    try:
        adapter.reset()
        snapshot = dict(adapter.snapshot())
        snapshot["driver_sha256"] = "0" * 64
        with pytest.raises(ValueError, match="different driver"):
            adapter.restore(snapshot)
    finally:
        adapter.close()


def test_snapshotting_before_a_reset_is_refused():
    adapter = _adapter()
    with pytest.raises(BrowsergymEnvironmentError, match="before reset"):
        adapter.snapshot()


# -- what a broken driver does ---------------------------------------------

def test_a_driver_that_exits_is_reported_with_its_own_stderr():
    adapter = _adapter()
    adapter.driver = SILENT
    with pytest.raises(BrowsergymEnvironmentError, match="exited while answering"):
        adapter.reset()


def test_a_driver_that_does_not_speak_json_is_a_protocol_error():
    adapter = _adapter()
    adapter.driver = GARBLED
    with pytest.raises(BrowsergymProtocolError, match="not JSON"):
        adapter.reset()
    adapter.close()


def test_closing_a_session_that_never_started_is_quiet():
    _adapter().close()


def test_closing_twice_is_quiet():
    adapter = _adapter()
    adapter.reset()
    adapter.close()
    adapter.close()


# -- selection by name -----------------------------------------------------

def test_the_registry_carries_it_and_builds_it_from_a_target():
    adapter = environment_adapter_from_config({"adapter": "browsergym", "task": TASK})
    assert adapter.task == TASK
    assert "browsergym" in default_environment_registry().names("environment")


def test_a_target_without_an_adapter_name_is_refused():
    with pytest.raises(EnvironmentRuntimeError, match="names its adapter"):
        environment_adapter_from_config({"task": TASK})


def test_an_unknown_adapter_names_the_ones_this_host_carries():
    with pytest.raises(EnvironmentRuntimeError) as caught:
        environment_adapter_from_config({"adapter": "nonesuch", "task": TASK})
    assert "browsergym" in str(caught.value)


def test_the_registry_validates_the_six_methods():
    """registry.validate is what refuses a plugin that is not an environment."""
    registry = default_environment_registry()
    registry.register("environment", "incomplete", lambda target: object())
    with pytest.raises(TypeError, match="missing required methods"):
        environment_adapter_from_config({"adapter": "incomplete"}, registry=registry)


# -- how the interpreter call reaches the image ----------------------------

def test_with_no_prefix_the_interpreter_is_executed_directly():
    adapter = _adapter()
    assert adapter.argv() == (sys.executable, "-c", STUB)


def test_a_docker_style_prefix_passes_argv_through_untouched():
    adapter = _adapter(command=["docker", "run", "-i", "image"])
    assert adapter.argv() == ("docker", "run", "-i", "image", sys.executable, "-c", STUB)


def test_an_ssh_style_prefix_quotes_the_call_into_one_element():
    """ssh joins what it is given and a remote shell splits it again, so an

    unquoted ``python -c <source>`` arrives as many words and nothing starts."""
    adapter = _adapter(command=["ssh", "pod"], command_quoting="shell")
    argv = adapter.argv()
    assert argv[:2] == ("ssh", "pod")
    assert len(argv) == 3
    assert argv[2].startswith(sys.executable + " -c ")
    # The source survives the round trip a remote shell would do to it.
    import shlex as _shlex
    assert _shlex.split(argv[2]) == [sys.executable, "-c", STUB]


def test_shell_quoting_without_a_prefix_is_refused():
    with pytest.raises(ValueError, match="needs a command to quote for"):
        BrowsergymEnvironmentAdapter.from_target(
            {"task": TASK, "command_quoting": "shell"})


def test_an_unknown_quoting_is_refused():
    with pytest.raises(ValueError, match="command_quoting is one of"):
        BrowsergymEnvironmentAdapter.from_target(
            {"task": TASK, "command": ["ssh"], "command_quoting": "sh"})


def test_a_shell_quoted_call_really_runs():
    """Through sh -c, which is what the far side of ssh does."""
    adapter = _adapter(command=["/bin/sh", "-c"], command_quoting="shell")
    try:
        assert adapter.handshake()["versions"]["browsergym"] == "0.14.3"
    finally:
        adapter.close()


def test_remote_env_is_rendered_into_the_remote_line():
    """An ssh session carries none of the image's ENV, so it has to be sent."""
    adapter = _adapter(command=["ssh", "pod"], command_quoting="shell",
                       remote_env={"PLAYWRIGHT_BROWSERS_PATH": "/opt/pw", "A": "b c"})
    import shlex as _shlex
    parts = _shlex.split(adapter.argv()[2])
    assert parts[:4] == ["env", "A=b c", "PLAYWRIGHT_BROWSERS_PATH=/opt/pw", sys.executable]
    assert parts[-1] == STUB


def test_remote_env_without_shell_quoting_is_refused():
    with pytest.raises(ValueError, match="remote_env needs command_quoting"):
        BrowsergymEnvironmentAdapter.from_target(
            {"task": TASK, "command": ["docker", "run", "-i", "image"],
             "remote_env": {"PLAYWRIGHT_BROWSERS_PATH": "/opt/pw"}})


def test_a_remote_env_really_reaches_the_driver():
    """Through sh -c, the way the far side of ssh runs what it is given."""
    adapter = _adapter(command=["/bin/sh", "-c"], command_quoting="shell",
                       remote_env={"MULTIVAC_RSI_PROBE": "reached"})
    adapter.driver = ("import json,os,sys\n"
                      "for line in sys.stdin:\n"
                      "    sys.stdout.write(json.dumps({'ok': True, 'result': "
                      "{'seen': os.environ.get('MULTIVAC_RSI_PROBE')}}) + '\\n')\n"
                      "    sys.stdout.flush()\n    break\n")
    try:
        assert adapter.handshake()["seen"] == "reached"
    finally:
        adapter._process = None


# -- the real driver -------------------------------------------------------

def test_the_real_driver_is_valid_python_and_its_digest_matches():
    compile(DRIVER_TEMPLATE, "<driver>", "exec")
    import hashlib
    assert hashlib.sha256(DRIVER_TEMPLATE.encode()).hexdigest() == DRIVER_SHA256


def test_the_real_driver_reports_a_missing_library_rather_than_dying():
    """Run it with an interpreter that has no browsergym: reset must answer."""
    adapter = _adapter()
    adapter.driver = DRIVER_TEMPLATE
    try:
        hello = adapter.handshake()
        assert hello["protocol"] == PROTOCOL
        assert hello["versions"]["browsergym"] is None
        with pytest.raises(BrowsergymEnvironmentError, match="ModuleNotFoundError|ImportError"):
            adapter.reset()
    finally:
        adapter.close()
