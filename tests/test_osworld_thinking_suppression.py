"""Whether the served target reasons is one declared option, and it is generated.

The harness reads one action per reply, so a target that emits a reasoning
trace is refused every step and the round scores near zero for a reason that
has nothing to do with the weights under test -- the most expensive kind of
wasted round, because it looks like a result.

That is an argument for stating the setting, not for forbidding one of its
values: the Qwen3.8-27B card has thinking on by default and reports
OSWorld-Verified 84.3 for the model without saying what it was asked with, so
which mode a run measures is a question about the model. ``ServeSettings``
therefore declares ``thinking`` and generates vLLM's
``--default-chat-template-kwargs`` from it, and a configuration may not write
that flag by hand -- one option cannot contradict itself the way a flag beside
it could.

The loop's chat-completions body is built in ``unit_loop.request_action`` and
takes no extra fields, so nothing per-request reaches the server and this flag
is the only place the question is decided. ``RoundValidity`` is the net
underneath: a mode that stops holding at runtime shows up as the invalid-reply
rate.
"""
import importlib
import json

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


def argv_of(one):
    return serving.serve_argv(one, weights="/models/base", adapter=None, rank=None, environment={})


def flag_in(argv):
    """What the generated command says about the chat template defaults."""
    return serving.chat_template_defaults([part for part in argv])


# ------------------------------------------------------------ the generated flag
def test_thinking_off_generates_the_suppressing_flag():
    one = settings(thinking=False)
    assert flag_in(argv_of(one)) == {"enable_thinking": False}


def test_thinking_on_generates_the_opposite_flag():
    """Expressible, because the card's own number was measured with it on."""
    one = settings(thinking=True)
    assert flag_in(argv_of(one)) == {"enable_thinking": True}


def test_saying_nothing_emits_no_flag():
    """Right for a target that has no thinking mode; the server's own default."""
    one = settings()
    assert one.thinking is None
    assert THINKING not in argv_of(one)
    assert flag_in(argv_of(one)) is None


def test_the_setting_is_in_the_protocol_a_receipt_carries():
    assert settings(thinking=False).protocol()["thinking"] is False
    assert settings(thinking=True).protocol()["thinking"] is True
    assert settings().protocol()["thinking"] is None


# --------------------------------------------------------- what a config may not do
def test_a_configuration_cannot_write_the_flag_by_hand():
    """Two places for one setting is a contradiction waiting to be written."""
    for args in ((THINKING, '{"enable_thinking": false}'),
                 (THINKING + '={"enable_thinking": true}',)):
        with pytest.raises(ValueError, match="chat template defaults"):
            settings(thinking=False, server_args=args)


@pytest.mark.parametrize("value", ["false", 0, 1.0, "", []])
def test_thinking_is_a_boolean_or_nothing(value):
    with pytest.raises(ValueError, match="thinking must be true, false or null"):
        settings(thinking=value)


def test_the_reader_still_refuses_a_value_the_server_would_not_read():
    """``chat_template_defaults`` reads a generated command, but it is a parser."""
    with pytest.raises(ValueError, match="must be a JSON object"):
        serving.chat_template_defaults([THINKING, "enable_thinking=false"])
    with pytest.raises(ValueError, match="has no value"):
        serving.chat_template_defaults([THINKING])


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


# ------------------------------------------------------------------ the two configs
def test_both_osworld_27b_configurations_state_the_mode_rather_than_inherit_it():
    """A run that did not say which mode it measured measured an unknown one."""
    from pathlib import Path

    root = Path(__file__).resolve().parents[1] / "examples/run_configs"
    for name in ("self_osworld_weights_27b.json", "self_osworld_harness_27b.json"):
        config = json.loads((root / name).read_text(encoding="utf-8"))
        serve = config["task_setup"]["options"]["evaluation"]["options"]["serve"]
        assert "thinking" in serve, name
        assert isinstance(serve["thinking"], bool), name
        assert not any(str(value).startswith(THINKING) for value in serve.get("server_args", ())), \
            name + " writes the flag by hand"


def test_both_profiles_record_what_this_run_is_not_comparable_with():
    """A number nobody can misread is worth more than a number nobody states.

    Each of these is a deviation from a published setting, and each one is a
    way a reader could take this run's score for an OSWorld score: a subset of
    the tasks, the non-thinking mode of a model whose card reports its number
    without saying, and greedy sampling where both upstream and the card
    sample. The profile says all three.
    """
    from pathlib import Path

    root = Path(__file__).resolve().parents[1] / "examples/run_configs"
    for name in ("self_osworld_weights_27b.json", "self_osworld_harness_27b.json"):
        config = json.loads((root / name).read_text(encoding="utf-8"))
        scope = config["task_setup"]["options"]["final"]["report"]["scope"]
        for claim in ("not an OSWorld score", "thinking is off", "OSWorld-Verified 84.3",
                      "sampling is greedy", "50 steps", "max_trajectory_length"):
            assert claim in scope, name + " does not record: " + claim


def test_both_profiles_ask_for_the_step_count_and_history_the_scope_describes():
    """The prose and the options have to agree, or one of them is decoration."""
    from pathlib import Path

    root = Path(__file__).resolve().parents[1] / "examples/run_configs"
    for name in ("self_osworld_weights_27b.json", "self_osworld_harness_27b.json"):
        config = json.loads((root / name).read_text(encoding="utf-8"))
        options = config["task_setup"]["options"]["evaluation"]["options"]
        assert options["max_steps"] == 50, name
        assert options["history_steps"] == 3, name
        assert options["temperature"] == 0.0, name
        assert options["model_max_tokens"] == 8192, name
        assert options["task_timeout_s"] == 3600, name
        # Three screenshots of history and the current one.
        args = [str(value) for value in options["serve"]["server_args"]]
        limit = args[args.index("--limit-mm-per-prompt") + 1]
        assert json.loads(limit)["image"] >= options["history_steps"] + 1, name
        assert options["serve"]["context"] >= 65536, name
