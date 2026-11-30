"""E.3: the launch refuses a session lease that its unit's placeholder cannot carry.

A unit's main process is ``sleep min(lifetime + 600, placeholder_max_s)``; a
session whose lease lives longer than that loses its unit mid-session (formal b:
every Agent pod ended 24 h in, under a 44-day session). The check reads the
bound compute options -- the value a launch resolved from the run config or the
site -- and never a site value of its own, so a tracked example that binds no
cap is not refused here.
"""
from __future__ import annotations

import pytest

from multivac_rsi.agent_driver import AgentDriverSpec
from multivac_rsi.agent_process import AgentProcessSpec, check_unit_outlives_session

DRIVER = AgentDriverSpec(kind="openai_compatible", base_url="http://127.0.0.1:1/v1", model="m")
TIMEOUT = 3812195          # formal c's agent.timeout_s
GRACE = 3600               # the default grace at that length (its one-hour ceiling)
NEEDED = TIMEOUT + GRACE + 600


def _spec(**fields):
    return AgentProcessSpec(harness="dsh", driver=DRIVER, **{"timeout_s": TIMEOUT, **fields})


def test_the_site_day_cap_refuses_formal_c_and_names_both_ways_out():
    with pytest.raises(ValueError) as refused:
        check_unit_outlives_session(_spec(), {"placeholder_max_s": 86400})
    text = str(refused.value)
    assert text.startswith("session lease lifetime exceeds the unit's placeholder cap")
    assert f"({NEEDED} s > 86400 s)" in text
    assert f"compute.options.placeholder_max_s to at least {NEEDED}" in text
    # At that length the default grace is still its one-hour ceiling.
    assert f"agent.timeout_s to at most {86400 - GRACE - 600} s" in text


def test_the_exact_value_is_enough():
    check_unit_outlives_session(_spec(), {"placeholder_max_s": NEEDED})
    with pytest.raises(ValueError):
        check_unit_outlives_session(_spec(), {"placeholder_max_s": NEEDED - 1})


def test_no_bound_cap_means_the_lease_lifetime_alone_bounds_the_sleep():
    check_unit_outlives_session(_spec(), {})
    check_unit_outlives_session(_spec(), None)


def test_a_stated_grace_is_counted():
    check_unit_outlives_session(_spec(timeout_s=80000, session_grace_s=1000), {"placeholder_max_s": 81600})
    with pytest.raises(ValueError, match=r"\(81601 s > 81600 s\)"):
        check_unit_outlives_session(_spec(timeout_s=80000, session_grace_s=1001), {"placeholder_max_s": 81600})


def test_the_shorter_timeout_named_in_the_refusal_actually_fits():
    import re
    with pytest.raises(ValueError) as refused:
        check_unit_outlives_session(_spec(timeout_s=90000), {"placeholder_max_s": 86400})
    shorter = int(re.search(r"agent\.timeout_s to at most (\d+) s", str(refused.value)).group(1))
    check_unit_outlives_session(_spec(timeout_s=shorter), {"placeholder_max_s": 86400})
    with pytest.raises(ValueError):
        check_unit_outlives_session(_spec(timeout_s=shorter + 1), {"placeholder_max_s": 86400})


def _config(transport="compute_worker", options=None):
    from types import SimpleNamespace
    return SimpleNamespace(transport=transport, backend_options=options or {})


def test_the_run_check_reads_the_bound_compute_options():
    from multivac_rsi.run_config import RunConfig
    with pytest.raises(ValueError, match="placeholder cap"):
        RunConfig._refuse_a_unit_shorter_than_the_session(_config(options={"placeholder_max_s": 86400}), _spec())
    RunConfig._refuse_a_unit_shorter_than_the_session(_config(options={"placeholder_max_s": NEEDED}), _spec())
    RunConfig._refuse_a_unit_shorter_than_the_session(_config(options={}), _spec())


def test_a_session_without_a_compute_worker_has_no_unit_to_outlive():
    from multivac_rsi.run_config import RunConfig
    RunConfig._refuse_a_unit_shorter_than_the_session(
        _config(transport="local", options={"placeholder_max_s": 60}), _spec())
