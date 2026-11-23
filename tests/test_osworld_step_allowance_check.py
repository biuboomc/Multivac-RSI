"""An OSWorld configuration whose own driver bound refuses every step is refused when it is read.

``unit_loop`` sends ``model_max_tokens`` as the output allowance of every
model call of every task, and a ``declared-api-limits`` transport refuses an
allowance above its ``max_output_tokens``. Both numbers are in the same
``evaluation.options``. In the OSWorld acceptance smoke of 2026-11-23 they were
8192 and 4096: ``--check-only`` passed, and every model call of the run was
refused before it left (``output allowance exceeds the declared cap``), so
every task ended with zero steps.

The evaluator is built at ``--check-only`` (``load_task_evaluation`` with the
run's options), and all three OSWorld evaluators build their driver through
``runner_settings_and_driver``; that is where this is checked, by building the
run's own bound and asking it the proxy's question.
"""
from __future__ import annotations

import importlib

import pytest


def _module(name):
    return importlib.import_module("examples.task_packages.osworld_harness.adapters." + name)


evaluation = _module("evaluation")

#: The driver and transport of the 27B harness configuration, as shipped in 0db44237.
DRIVER = {"kind": "openai_compatible", "base_url": "http://osworld-target.invalid/v1", "model": "osworld-target",
          "timeout_s": 3600, "api_protocol": "chat_completions", "output_limit_parameter": "max_tokens",
          "image_input": True}


def transport(cap: int, plugin: str = "declared-api-limits") -> dict:
    return {"kind": "budgeted_proxy", "bounds_plugin": plugin,
            "options": {"max_output_tokens": cap, "image_tokens_per_image": 4096},
            "listen_host": "0.0.0.0", "advertise_host": "127.0.0.1", "port": 0, "delivery": "shared_file"}


def build(ask: int, cap: int):
    return evaluation.runner_settings_and_driver(
        DRIVER, transport(cap), vm_image="vm", env_image="env", path_to_vm="/vm/disk.qcow2",
        model_max_tokens=ask)


def test_an_allowance_above_the_declared_cap_is_refused_with_both_names():
    with pytest.raises(ValueError) as refused:
        build(8192, 4096)
    message = str(refused.value)
    assert "model_max_tokens 8192" in message
    assert "max_output_tokens" in message
    assert "output allowance exceeds the declared cap" in message


@pytest.mark.parametrize("ask,cap", [(4096, 4096), (2048, 4096), (8192, 8192)])
def test_an_allowance_the_cap_admits_is_accepted(ask, cap):
    settings, _, _ = build(ask, cap)
    assert settings.model_max_tokens == ask
