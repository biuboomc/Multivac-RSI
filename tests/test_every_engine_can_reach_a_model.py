"""An engine a worker runs must be able to reach a model from that worker.

A leased worker reaches the control host and nothing else.  Measured from
inside one: a direct request to the configured gateway timed out after 25 s,
and the same request through the control host answered in 0.88 s.  So the
address an engine is handed decides whether it can work at all -- handed the
gateway verbatim it cannot connect, and the two engines in that position
reported only "Cannot connect to API" and "Request timed out", neither of
which names the address or the worker.

``driver_proxy_routed`` is what decides this: ``configured_driver_transport``
replaces a routed engine's ``base_url`` with the proxy's endpoint on the
control host, and refuses outright to configure the proxy for an engine that
does not declare it.  So an undeclared engine cannot be given a reachable
address even by a run that asks for one.

Declaring it is not the whole of being able to use it.  Pi was recorded here
as already classifying the proxy's typed failures through
``RSI_DRIVER_PROXY_SCOPE_ID`` while declaring ``driver_proxy_routed = False``;
reading the engines back on 2026-11-05 showed it did not -- only DSH, Codex
and Claude Code did, and both PTY engines forwarded a typed refusal as plain
text.  Both now classify it through one shared
``CliHarnessGlue.classified_proxy_failure``.
"""

import json
from pathlib import Path

import pytest

from multivac_rsi.harness_engine import harness_engine_classes

ROOT = Path(__file__).parents[1]
DOUBLE = "double"


def engines():
    return {name: cls for name, cls in harness_engine_classes().items() if name != DOUBLE}


def test_every_engine_routes_its_model_traffic_through_the_control_host():
    not_routed = sorted(name for name, cls in engines().items()
                        if not getattr(cls, "driver_proxy_routed", False))
    assert not_routed == [], not_routed


def test_the_double_harness_is_the_only_undeclared_one_and_runs_no_model_itself():
    """It answers in-process rather than talking to a gateway, so it declares nothing.

    It stands in for an engine; it does not compose or run one, which an
    earlier wording here claimed.  What it stands in for is declared as
    ``doubles`` and is what its ``needs_pty`` reads -- see
    tests/test_harness_registry.py.

    Stated rather than skipped: if it ever grows its own driver, this is the
    check that has to be revisited.
    """
    classes = harness_engine_classes()
    assert DOUBLE in classes
    assert not getattr(classes[DOUBLE], "driver_settings", {})


def validation_configs():
    return sorted((ROOT / "examples/run_configs").glob("val_*.json"))


@pytest.mark.parametrize("path", validation_configs(), ids=lambda p: p.stem)
def test_every_validation_run_configures_the_proxy_somewhere(path):
    """Declaring routing is not enough; a run has to ask for the transport.

    A layered run asks for it in the child's overlay, so the whole document
    counts, not only its top-level ``agent``.
    """
    document = json.loads(path.read_text(encoding="utf-8"))
    found = []

    def walk(node):
        if isinstance(node, dict):
            if isinstance(node.get("driver_transport"), dict) and node["driver_transport"]:
                found.append(node["driver_transport"])
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for value in node:
                walk(value)

    walk(document)
    assert found, path.stem
    for transport in found:
        assert transport.get("kind") == "budgeted_proxy", (path.stem, transport.get("kind"))
        assert transport.get("advertise_host"), path.stem
