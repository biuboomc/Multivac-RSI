"""The target's reasoning stays off, and a configuration cannot turn it back on.

The OSWorld harness reads one action per reply. A hybrid-reasoning target that
emits its thinking instead answers with text the harness refuses, every step,
and the round scores near zero for a reason that has nothing to do with the
weights under test -- the most expensive kind of wasted round, because it looks
like a result.

Suppression has exactly one home in this evaluator: the server's
``--default-chat-template-kwargs``. The loop's chat-completions body is built
in ``unit_loop.request_action`` and takes no extra fields, so nothing
per-request reaches the server. These tests hold both ends of that: the serve
flag may not say reasoning is on, a driver option that pretends to control it
is refused by name rather than by a dataclass's unexpected-keyword error, and
``RoundValidity`` is the net underneath for a suppression that stops holding
while the run is going.
"""
import importlib

import pytest


def _module(name):
    package = "examples.task_packages.osworld_harness.adapters"
    return importlib.import_module(package + "." + name)


serving = _module("target_serving")
evaluation = _module("evaluation")

THINKING = serving.CHAT_TEMPLATE_KWARGS_ARG


def settings(**fields):
    base = {"image": "registry.example/vllm@sha256:" + "a" * 64, "context": 32768,
            "served_model": "osworld-target", "gpu": 1}
    return serving.ServeSettings(**{**base, **fields})


# ------------------------------------------------------------------ the serve flag
def test_the_suppressing_flag_is_accepted_in_both_spellings():
    for args in ((THINKING, '{"enable_thinking": false}'),
                 (THINKING + '={"enable_thinking": false}',)):
        one = settings(server_args=args)
        assert serving.chat_template_defaults(one.server_args) == {"enable_thinking": False}


def test_a_configuration_cannot_switch_the_target_s_reasoning_on():
    for value in ('{"enable_thinking": true}', '{"enable_thinking": "yes"}', '{"enable_thinking": 1}'):
        with pytest.raises(ValueError, match="reasoning switched on"):
            settings(server_args=(THINKING, value))


def test_the_flag_must_be_a_json_object_the_server_will_read():
    with pytest.raises(ValueError, match="must be a JSON object"):
        settings(server_args=(THINKING, "enable_thinking=false"))
    with pytest.raises(ValueError, match="must be a JSON object"):
        settings(server_args=(THINKING, "[false]"))
    with pytest.raises(ValueError, match="has no value"):
        settings(server_args=(THINKING,))


def test_the_last_spelling_of_the_flag_is_the_one_judged():
    """vLLM reads the last occurrence, so a later one may not slip past."""
    with pytest.raises(ValueError, match="reasoning switched on"):
        settings(server_args=(THINKING, '{"enable_thinking": false}',
                              THINKING, '{"enable_thinking": true}'))


def test_other_template_defaults_are_left_alone():
    one = settings(server_args=(THINKING, '{"add_generation_prompt": true}'))
    assert serving.chat_template_defaults(one.server_args) == {"add_generation_prompt": True}


def test_a_run_that_names_no_flag_is_not_refused_here():
    """Not every target is a hybrid-reasoning model, and the flag is vLLM's.

    What a run that should have set it gets instead is an invalid round: the
    replies the harness cannot read push ``invalid_reply_rate`` over its
    ceiling, and the round carries no gain.
    """
    assert serving.chat_template_defaults(settings().server_args) is None


# ---------------------------------------------------------------- the driver option
@pytest.mark.parametrize("name", ["chat_template_kwargs", "extra_body",
                                  "default_chat_template_kwargs"])
def test_a_driver_option_that_pretends_to_control_the_template_is_refused(name):
    driver = {"kind": "openai_compatible", "base_url": "http://t.invalid/v1",
              "model": "osworld-target", "timeout_s": 60, name: {"enable_thinking": False}}
    with pytest.raises(ValueError, match="serve.server_args"):
        evaluation.runner_settings_and_driver(
            driver, {"kind": "budgeted_proxy", "bounds_plugin": "declared-api-limits"},
            vm_image="registry.example/vm@sha256:" + "b" * 64,
            env_image="registry.example/env@sha256:" + "c" * 64,
            path_to_vm="/data/vms/Ubuntu.qcow2", provider_name="docker")


def test_both_osworld_27b_configurations_suppress_the_target_s_reasoning():
    """The two arms of the matrix row must measure the same target behaviour."""
    import json
    from pathlib import Path

    root = Path(__file__).resolve().parents[1] / "examples/run_configs"
    for name in ("self_osworld_weights_27b.json", "self_osworld_harness_27b.json"):
        config = json.loads((root / name).read_text(encoding="utf-8"))
        serve = config["task_setup"]["options"]["evaluation"]["options"]["serve"]
        assert serving.chat_template_defaults(serve["server_args"]) == {"enable_thinking": False}, name
