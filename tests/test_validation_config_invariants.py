"""The validation configs' own invariants, learned from runs that died.

These are declarations, so a defect here does not surface as a failing import
or a stack trace. It surfaces as a run that ends hours later for a reason the
configuration chose.
"""
import json
from pathlib import Path

import pytest

from multivac_rsi.agent_process import AgentProcessSpec

CONFIGS = sorted((Path(__file__).resolve().parents[1]
                  / "examples/run_configs").glob("val_*.json"))


def _declared(path):
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.mark.parametrize("path", CONFIGS, ids=lambda p: p.name)
def test_no_validation_config_cuts_the_agent_shorter_than_the_default(path):
    """A config must not cut the Agent process below the platform default.

    ``agent.timeout_s`` does double duty: ``agent_process.py`` passes it to
    ``subprocess.run`` as the process timeout, and ``run_config.py`` passes it
    to ``agent_cpu_lease_spec`` as the worker lease duration. Four configs
    declared 3600, *below* ``AgentProcessSpec``'s own default, and runs ended
    at ``process_timeout`` with returncode 124 because of it --
    ac001-val-gepa-20261105a threw away a finished four-round loop and its
    four scored candidates eleven minutes short of selecting one.

    Raising the value is the configuration's business. Cutting it below the
    platform's default needs a reason, and none of the four had one.
    """
    declared = (_declared(path).get("agent") or {}).get("timeout_s")
    if declared is None:
        return  # the platform default applies, which is what this guards
    default = AgentProcessSpec.__dataclass_fields__["timeout_s"].default
    assert declared >= default, (
        "%s declares agent.timeout_s %s, tighter than the platform default %s"
        % (path.name, declared, default))


@pytest.mark.parametrize("path", CONFIGS, ids=lambda p: p.name)
def test_a_loop_config_leaves_room_for_the_session_that_selects(path):
    """A loop config's timeout has to cover the loop *and* the selection.

    The loop runs first and the Agent session that selects a candidate follows
    it in the same process, so a timeout sized to the loop alone throws the
    loop's work away. One observed four-round epfl6 loop took 49 minutes, so a
    config declaring rounds needs hours rather than one hour.
    """
    declared = _declared(path)
    rounds = (declared.get("loop") or {}).get("rounds")
    if not rounds:
        return
    timeout = (declared.get("agent") or {}).get("timeout_s")
    assert timeout is not None and timeout >= 4 * 3600, (
        "%s runs %s loop rounds on agent.timeout_s %s; the session that selects "
        "a candidate runs after the loop in the same process"
        % (path.name, rounds, timeout))
