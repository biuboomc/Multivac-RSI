"""An idle-bound run needs the worker relay: on ``direct`` the Gate cannot tell the runner from the Agent (Q8 A)."""
from types import SimpleNamespace

import pytest

from multivac_rsi.run_config import RunConfig

IDLE = {"mode": "score", "threshold": "none", "min_attempts": 1, "idle": {"turns": 5, "seconds": 1800, "boundaries": 2}}


def _config(transport, *, stop=IDLE):
    return SimpleNamespace(transport="compute_worker", worker={"tool_gate_transport": transport},
                           task_setup_options={"overrides": {"iteration_stop": stop}})


def test_direct_transport_with_an_idle_bound_is_refused():
    with pytest.raises(ValueError, match="idle accounting needs the worker Gate relay"):
        RunConfig._refuse_idle_accounting_without_the_relay(_config("direct"), package=None)


def test_the_relay_or_no_idle_bound_passes():
    RunConfig._refuse_idle_accounting_without_the_relay(_config("unix_relay"), package=None)
    RunConfig._refuse_idle_accounting_without_the_relay(
        _config("direct", stop={"mode": "attempts", "max_attempts": 3}), package=None)
