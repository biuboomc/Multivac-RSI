"""No Agent session runs without a finite inactivity bound.

val_epfl6_single_pi (and every example sharing its agent block) declares
agent.timeout_s 1983600 (23 days) and no inactivity_timeout_s. Before this,
that meant the wall was the only bound, and v02acc-g2-pi-epfl6-20261112a held
its lease for ten silent hours. The platform now has a neutral default the
config may override, and the static check refuses a bound that cannot fire
before the wall.
"""
import json
import re
from pathlib import Path
from types import SimpleNamespace

import pytest

from multivac_rsi.agent_cpu import exec_inactivity_s
from multivac_rsi.agent_driver import AgentDriverSpec
from multivac_rsi.agent_process import (DEFAULT_INACTIVITY_TIMEOUT_S, AgentProcessSpec,
                                   check_session_waits, configured_agent_env)
from multivac_rsi.runner.turn_watch import ENV, turn_bound_for

EXAMPLES = Path(__file__).resolve().parents[1] / "examples" / "run_configs"
DRIVER = AgentDriverSpec(kind="openai_compatible", base_url="http://127.0.0.1:1/v1", model="m")


def _spec(**fields):
    return AgentProcessSpec(harness="pi", driver=DRIVER, **fields)


def test_the_default_is_neutral_and_well_below_any_cluster_lifetime_rule():
    assert DEFAULT_INACTIVITY_TIMEOUT_S == 3600


def test_a_session_with_no_configured_bound_gets_the_platform_default():
    spec = _spec(timeout_s=1983600)
    assert spec.inactivity_timeout_s is None
    assert spec.session_inactivity_s == DEFAULT_INACTIVITY_TIMEOUT_S
    # And the runner gets its turn bound from it.
    assert configured_agent_env(spec)[ENV] == str(turn_bound_for(DEFAULT_INACTIVITY_TIMEOUT_S))


def test_the_config_overrides_the_default():
    assert _spec(timeout_s=1983600, inactivity_timeout_s=900).session_inactivity_s == 900


def test_a_wall_no_longer_than_the_default_is_its_own_bound():
    spec = _spec(timeout_s=1800)
    assert spec.session_inactivity_s is None and ENV not in configured_agent_env(spec)


def test_the_shipped_pi_example_runs_under_a_finite_bound():
    raw = json.loads((EXAMPLES / "val_epfl6_single_pi.json").read_text())["agent"]
    timeout = raw["timeout_s"]
    assert raw.get("inactivity_timeout_s") is None and timeout > 20 * 86400
    spec = _spec(timeout_s=timeout, inactivity_timeout_s=raw.get("inactivity_timeout_s"))
    assert check_session_waits(spec) == DEFAULT_INACTIVITY_TIMEOUT_S


def test_the_static_check_reports_a_bound_that_cannot_fire_before_the_wall():
    with pytest.raises(ValueError, match="effectively unbounded"):
        check_session_waits(_spec(timeout_s=7200, inactivity_timeout_s=7100))
    with pytest.raises(ValueError, match="effectively unbounded"):
        check_session_waits(_spec(timeout_s=1983600, inactivity_timeout_s=1983000))
    assert check_session_waits(_spec(timeout_s=7200, inactivity_timeout_s=600)) == 600


def test_the_static_check_runs_it_for_a_run_config(tmp_path):
    from multivac_rsi.run_config import RunConfig
    # Site values are bound by a launch; any value will do for the check.
    source = re.sub(r"\{site:([a-z_]+)\}", lambda m: "/site/" + m.group(1),
                    (EXAMPLES / "val_epfl6_single_pi.json").read_text())
    raw = json.loads(source)
    raw["agent"]["inactivity_timeout_s"] = raw["agent"]["timeout_s"] - 60
    raw["package"] = str((EXAMPLES / raw["package"]).resolve())
    path = tmp_path / "run.json"
    path.write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="effectively unbounded"):
        RunConfig.load(path).check()


def _compute(applies):
    capabilities = SimpleNamespace(exec_inactivity_bound=applies)
    return SimpleNamespace(_gw=SimpleNamespace(backend=SimpleNamespace(capabilities=lambda: capabilities)))


def test_the_default_goes_on_the_exec_where_the_backend_can_apply_it():
    assert exec_inactivity_s(_compute(True), 3600, required=False) == 3600
    # Elsewhere the runner's own turn bound applies it; the session is not refused.
    assert exec_inactivity_s(_compute(False), 3600, required=False) == 0
    # A configured bound is passed regardless, so a backend that cannot honour it refuses.
    assert exec_inactivity_s(_compute(False), 600, required=True) == 600
    assert exec_inactivity_s(_compute(True), 0, required=False) == 0
