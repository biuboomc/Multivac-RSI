"""A name the platform cannot resolve must not be what turns the checks off.

``check()`` has no per-item report -- its report is exit code 0 -- and it is the
function both ``--check-plugins`` and a real launch call, so a check that
silently gives up here gives up on both paths. Two of them gave up on the same
input: a misspelled ``task_setup.options.evaluation.plugin``. The options check
swallows the resolution failure (``except (TypeError, ValueError): return``) and
so does ``evaluated_session_binding`` (``except (ValueError, LookupError):
return None``), which drops the half of the observation preflight that covers the
evaluated session. A wrong name is also the likeliest company for options no
factory takes, which is the very thing the options check is for.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from multivac_rsi.run_config import _check_task_evaluation_options, _check_task_evaluation_plugin
from test_launch_example import launcher

ROOT = Path(__file__).resolve().parents[1]
MISSPELLED = {"evaluation": {"plugin": "no-such-evaluation-plugin",
                             "options": {"a_key_no_factory_takes": 1}}}
REAL = {"evaluation": {"plugin": "layer", "options": {"a_key_no_factory_takes": 1}}}


def test_an_unresolvable_evaluation_name_is_refused_by_name():
    with pytest.raises(ValueError) as refused:
        _check_task_evaluation_plugin(MISSPELLED, ".")
    message = str(refused.value)
    assert "no-such-evaluation-plugin" in message and "nothing about this evaluation is checked" in message
    # The defect: with the name unresolvable the options check passes the same input.
    assert _check_task_evaluation_options(MISSPELLED, ".") is None


def test_the_options_check_keeps_its_own_refusal_and_wording():
    """The name check must not take over what the options check says."""
    assert _check_task_evaluation_plugin(REAL, ".") is None
    with pytest.raises(ValueError) as refused:
        _check_task_evaluation_options(REAL, ".")
    assert "do not fit the 'layer' task evaluation" in str(refused.value)


def test_a_configuration_that_names_no_evaluation_is_left_alone():
    for options in ({}, {"evaluation": {}}, {"evaluation": {"plugin": ""}}, {"evaluation": "not a mapping"}):
        assert _check_task_evaluation_plugin(options, ".") is None


def test_the_notes_the_report_gives_without_refusing_reach_the_summary():
    module = launcher()
    report = json.dumps({"ok": True, "ignored_agent_env": {"CODEX_HOME": "codex"},
                         "observation_digest": "abc123", "launch_readiness": {}})
    notes = module.check_notes("noise\n" + report + "\n")
    assert notes == {"ignored_agent_env": {"CODEX_HOME": "codex"}, "observation_digest": "abc123"}
    assert module.check_notes(json.dumps({"ok": True})) == {}
    assert module.check_notes("no report at all") == {}


def test_every_note_the_controller_writes_is_one_the_launcher_reads():
    """The list is kept by hand, so a renamed report key would drop it silently."""
    module = launcher()
    text = (ROOT / "src/multivac_rsi/run_config.py").read_text(encoding="utf-8")
    for key in module.CHECK_NOTES:
        assert 'report["%s"]' % key in text, key


def test_the_summary_says_which_engine_the_check_resolved_to():
    """The Agent is a harness and a model; only the model reached the summary.

    The check report's own log goes away with the staging directory, so a key
    the launcher does not read is a key no finished launch records.
    """
    module = launcher()
    report = json.dumps({"ok": True, "harness": "dsh", "launch_readiness": {}})
    assert module.check_notes("noise\n" + report + "\n") == {"harness": "dsh"}
