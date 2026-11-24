"""Every shipped OSWorld configuration's per-step output allowance is one its own
declared bound admits.

``unit_loop.py:662`` sends ``max_tokens=int(request["model_max_tokens"])`` on
every model call of every task unit, and the ``declared-api-limits`` bound built
from ``driver_transport.options.max_output_tokens`` refuses anything above its
cap (declared_driver_bounds.py:350). The two numbers sit in the same
configuration, four lines apart, and nothing compares them.

Measured on 2026-11-23: with 8192 asked against a cap of 4096,
smoke06-osworld-1123e refused all thirty model calls of its three passes
(``driver_refused_request``, ``code: driver_request_or_usage_invalid``,
``reason: output allowance exceeds the declared cap``, ``response_started:
false``). Every task record came back ``error: model_request_failed`` with
``steps: 0`` and ``score: 0.0`` -- and the round still reported
``scored_task_rate: 1.0``, so the layered beat above it committed a change on a
round in which nothing ran.

The bound is constructed and asked, rather than the comparison being restated,
so this test enforces what the proxy enforces.
"""
import dataclasses
import json
from pathlib import Path, PurePosixPath

import pytest

from multivac_rsi.agent_driver import AgentDriverSpec
from multivac_rsi.declared_driver_bounds import DeclaredApiBound

ROOT = Path(__file__).parents[1]
CONFIGS = ROOT / "examples/run_configs"
PACKAGE = "osworld_harness"


def _asks():
    """(name, model_max_tokens, driver block, transport options) per config."""
    out = []
    for path in sorted(CONFIGS.glob("*.json")):
        raw = json.loads(path.read_text(encoding="utf-8"))
        if PurePosixPath(str(raw.get("package") or "")).name != PACKAGE:
            continue
        options = (((raw.get("task_setup") or {}).get("options") or {})
                   .get("evaluation") or {}).get("options") or {}
        driver = options.get("driver")
        transport = options.get("driver_transport") or {}
        ask = options.get("model_max_tokens")
        if not (isinstance(driver, dict) and isinstance(ask, int)):
            continue
        out.append((path.name, ask, driver, transport.get("options") or {}))
    return out


def _spec(driver):
    """The platform's own driver spec, from the fields this config declares."""
    names = {f.name for f in dataclasses.fields(AgentDriverSpec)}
    return AgentDriverSpec(**{k: v for k, v in driver.items() if k in names})


def test_the_sweep_sees_the_configurations_it_is_for():
    """Non-vacuity: both 27B profiles are in it, and it is not down to one file."""
    names = {name for name, _, _, _ in _asks()}
    assert {"self_osworld_harness_27b.json", "self_osworld_weights_27b.json"} <= names
    assert len(names) >= 3


@pytest.mark.parametrize("name,ask,driver,transport", _asks(),
                         ids=[row[0] for row in _asks()])
def test_a_task_units_step_allowance_is_one_the_declared_bound_admits(
        name, ask, driver, transport):
    spec = _spec(driver)
    bound = DeclaredApiBound(spec, **{k: v for k, v in transport.items()
                                      if k in {"max_output_tokens", "image_tokens_per_image",
                                               "template_tokens", "message_tokens",
                                               "fill_output_tokens", "min_output_tokens",
                                               "accept_output_alias", "admit_response_format"}})
    payload = json.dumps({"model": spec.model,
                          "messages": [{"role": "user", "content": "one step"}],
                          spec.output_limit_parameter: ask})
    bound.bound_request("/chat/completions", payload)
