"""Every clock of an OSWorld two-layer run outlasts the clock inside it.

A run that stops because a *lease* expired stops without an ending: no
deadline, no fixed final protocol, no ``result.json``. A run that stops because
its own *wall* ran out ends the way it is designed to. So each ring has to
outlast the one inside it, and in these rows there are three of them: the upper
Agent's session lease, the child controller's wall limit, and the lower Agent's
own session lease.

The three facts this reads are asked of the modules that own them, never
mirrored here:

* the Agent's session lease is its session limit plus a grace --
  ``run_config.py:264-268`` builds ``agent_cpu_lease_spec(timeout_s=session +
  grace)``, where the grace is ``agent.session_grace_s`` or
  ``default_session_grace_s(session)``; both are imported below, so a change to
  the grace rule moves this guard with it;
* the child controller's wall limit is the layer's ``limits.timeout_s``,
  defaulted from ``ChildLimits`` -- the dataclass's own default is read, not
  copied;
* the lower run itself is assembled by ``lower_run_preview``, the function
  ``--check-only`` uses, rather than by reading ``base_config`` and applying
  ``base_patch`` here.

Scope. This is not a repository-wide law and is not asserted as one: measured on
this tree, ``smoke_accept_01``-``04`` declare a session of 21600 s against a
wall of 32400, ``val_ai4ai_double_codex`` 1983600 against 2592000, and
``stack_host_loop_epfl_lut6_synthesis`` 172800 against 259200. Those rows size
their clocks on another principle, and a guard that called them broken would be
a liability rather than a check. The universe here is the rows whose lower run
is the OSWorld harness package -- read from the assembled lower run, so a new
OSWorld two-layer row joins this guard without anyone remembering to add it.
"""
import json
from pathlib import Path

import pytest

from multivac_rsi.agent_cpu import default_session_grace_s
from multivac_rsi.child_runs import ChildLimits
from multivac_rsi.config_snapshot import thaw_json
from multivac_rsi.run_config import RunConfig
from multivac_rsi.task_evaluations.layer import lower_run_preview

from site_examples import site_patch

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "examples/run_configs"
#: The OSWorld rows: accept_05, accept_06 and the smoke variant of each. Exact,
#: so the clauses cannot pass by reaching nothing, and so a fifth row of this
#: shape is noticed here rather than counted silently.
OSWORLD_LAYERED_ROWS = 4
PACKAGE = "osworld_harness"


def _session_lease_s(agent) -> float:
    """What the worker's lease will ask for, by the producer's own arithmetic."""
    session = int((agent or {}).get("timeout_s", 7200))
    grace = (agent or {}).get("session_grace_s")
    if type(grace) is int and grace > 0:
        return float(session + grace)
    return float(session + default_session_grace_s(session))


def _rows():
    found = []
    for path in sorted(CONFIGS.glob("*.json")):
        raw = json.loads(path.read_text(encoding="utf-8"))
        evaluation = ((raw.get("task_setup") or {}).get("options") or {}).get("evaluation") or {}
        if evaluation.get("plugin") != "layer":
            continue
        config = RunConfig.load(path, overlay=site_patch(path))
        options = thaw_json(config.task_setup_options or {})
        settings = (options.get("evaluation") or {}).get("options") or {}
        lower = lower_run_preview(settings.get("base_config"), settings.get("base_patch"))
        if Path(str(lower.get("package") or "")).name != PACKAGE:
            continue
        lower_options = ((lower.get("task_setup") or {}).get("options") or {})
        found.append({
            "name": path.name,
            "upper_session_lease_s": _session_lease_s(raw.get("agent")),
            "upper_wall_s": float((options.get("overrides") or {})["budget"]["wall_s"]),
            "child_wall_limit_s": float((settings.get("limits") or {}).get(
                "timeout_s", ChildLimits.timeout_s)),
            "lower_session_lease_s": _session_lease_s(lower.get("agent")),
            "lower_wall_s": float((lower_options.get("overrides") or {})["budget"]["wall_s"]),
        })
    return found


ROWS = _rows()
IDS = [row["name"] for row in ROWS]


def test_the_sweep_reaches_the_osworld_layered_rows():
    assert len(ROWS) == OSWORLD_LAYERED_ROWS, IDS


def test_the_default_child_wall_limit_is_read_from_the_dataclass_not_copied():
    """A negative control for the one default this file can fall back on."""
    assert isinstance(ChildLimits.timeout_s, float) and ChildLimits.timeout_s > 0
    assert ChildLimits().timeout_s == ChildLimits.timeout_s


@pytest.mark.parametrize("row", ROWS, ids=IDS)
def test_the_lower_session_lease_outlasts_the_lower_wall(row):
    assert row["lower_session_lease_s"] >= row["lower_wall_s"], (
        "%s: the lower Agent's session lease ends at %.0f s and the lower run's wall is %.0f s, "
        "so the session is killed while the loop still has wall to spend"
        % (row["name"], row["lower_session_lease_s"], row["lower_wall_s"]))


@pytest.mark.parametrize("row", ROWS, ids=IDS)
def test_the_child_wall_limit_outlasts_the_lower_wall(row):
    assert row["child_wall_limit_s"] >= row["lower_wall_s"], (
        "%s: the layer stops its child at %.0f s while the child's own wall is %.0f s, "
        "so the lower run loses its ending to the parent's limit"
        % (row["name"], row["child_wall_limit_s"], row["lower_wall_s"]))


@pytest.mark.parametrize("row", ROWS, ids=IDS)
def test_the_upper_session_lease_outlasts_the_upper_wall(row):
    assert row["upper_session_lease_s"] >= row["upper_wall_s"], (
        "%s: the upper Agent's session lease ends at %.0f s and the run's wall is %.0f s"
        % (row["name"], row["upper_session_lease_s"], row["upper_wall_s"]))


@pytest.mark.parametrize("row", ROWS, ids=IDS)
def test_the_upper_wall_outlasts_the_child_wall_limit(row):
    """The outermost ring: the parent must still be alive to collect the child."""
    assert row["upper_wall_s"] >= row["child_wall_limit_s"], (
        "%s: the run's wall is %.0f s and it allows its child %.0f s, so the parent can be "
        "gone before the child it has to finalize" % (row["name"], row["upper_wall_s"],
                                                      row["child_wall_limit_s"]))
