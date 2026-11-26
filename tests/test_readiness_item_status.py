"""A readiness item must say what it proved, and the sweep must carry that out.

An all-green `scripts/check_examples.py` run proved exactly one thing: every
`--check-plugins` subprocess exited 0. The controller's report does carry each
readiness finding (`run_config.py` `report.update(findings)`), but the launcher
read only `launch_readiness.warnings` out of it and the staging directory took
the rest with it -- so four different outcomes reached the operator as the same
word, "ok": a finding with content, a check that ran over an empty set, a check
that was skipped and said nothing, and an item that was not in the report at
all. Two items were in the third class on every configuration whose task setup
the check does not build, and nothing anywhere said so.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

from multivac_rsi import launch_readiness as readiness
from multivac_rsi.launch_readiness import ITEMS, item_status, item_statuses
from test_launch_example import SITE, _staged_launch, launcher
from test_launch_readiness import CONFIGS, _check, _driver_key

ROOT = Path(__file__).resolve().parents[1]


def _configuration_whose_task_setup_is_not_built():
    """A committed configuration with no ``task_setup``, so the check builds none.

    Named by search and asserted, never skipped. This is the only end-to-end
    proof that a skipped readiness item records *why*, and pinning it to one file
    name would have turned it into a skip the day that file grew a task setup --
    the very shape this test exists to catch.
    """
    for path in sorted(CONFIGS.glob("*.json")):
        if not (json.loads(path.read_text(encoding="utf-8")).get("task_setup") or {}):
            return path
    return None


def sweep():
    spec = importlib.util.spec_from_file_location("check_examples", ROOT / "scripts/check_examples.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_four_outcomes_do_not_read_alike():
    assert item_status({"required": ["RSI_X"]}) == "checked"
    assert item_status({"required": []}) == "checked", "an empty set it names is still a statement"
    assert item_status({"checked": False, "reason": "no gate target"}) == "not-checked"
    assert item_status({"training_outputs": [], "unchecked": "no candidate kind"}) == "unchecked"
    assert item_status({}) == "empty", "a check that ran over nothing and did not say so"
    assert item_status(None) == "absent"


def test_an_item_missing_from_the_report_is_visible_as_missing():
    statuses = item_statuses({"environment": {"required": ["A"]}, "warnings": ["w"], "worst_case": {"gpu": 1}})
    assert statuses["environment"] == "checked"
    assert [key for key, value in statuses.items() if value == "absent"] == [
        item for item in ITEMS if item != "environment"]
    # warnings and worst_case are what the run would demand, not items that check.
    assert "warnings" not in statuses and "worst_case" not in statuses
    # An item the platform grows later is reported without this list being touched.
    assert item_statuses({"training_sequence_length": {}})["training_sequence_length"] == "empty"


def test_candidate_production_says_when_it_had_no_kind_to_check():
    """The same input ``check_training_handoff`` already annotates."""
    out = readiness.check_candidate_production(None, {}, "p")
    assert out["unchecked"] == "the evaluation declares no candidate kind before prepare"
    assert item_status(out) == "unchecked"
    # With a kind, the item proves something and says nothing extra.
    checked = readiness.check_candidate_production("harness", {}, "p")
    assert "unchecked" not in checked and item_status(checked) == "checked"


def test_a_skipped_handoff_item_records_the_input_that_skipped_it(tmp_path, capsys, monkeypatch):
    """End to end on a committed configuration whose task setup is not built."""
    configuration = _configuration_whose_task_setup_is_not_built()
    assert configuration is not None, (
        "no committed configuration leaves the task setup unbuilt any more, so this proof cannot"
        " run as written: point it at a configuration that does, or build one -- do not make it skip")
    _driver_key(monkeypatch, configuration)
    code, report = _check(tmp_path, capsys, configuration)
    assert code == 0, report
    findings = report["launch_readiness"]
    for item in ("training_handoff", "candidate_production"):
        assert findings[item]["checked"] is False
        assert "task setup" in findings[item]["reason"]
    statuses = item_statuses(findings)
    assert statuses["training_handoff"] == statuses["candidate_production"] == "not-checked"
    assert statuses["environment"] == "checked"
    assert "absent" not in statuses.values(), statuses


def test_the_launcher_carries_every_item_out_of_the_staging_directory():
    module = launcher()
    report = json.dumps({"ok": True, "launch_readiness": {
        "environment": {"required": ["A"]}, "candidate_production": {}, "warnings": []}})
    items = module.check_items("noise\n" + report + "\n")
    assert items["environment"] == "checked" and items["candidate_production"] == "empty"
    assert items["gpu"] == "absent"
    assert module.check_items("no report at all") == {}
    assert module.check_items("{not json") == {}
    # The warnings path still reads the same report.
    assert module.check_warnings(report) == []


def test_a_passing_check_only_launch_reports_what_each_item_proved(tmp_path, monkeypatch, capsys):
    module = launcher()
    _staged_launch(module, monkeypatch, tmp_path)

    class _Checked:
        returncode = 0

    def check(argv, **kwargs):
        kwargs["stdout"].write(json.dumps({"ok": True, "launch_readiness": {
            "environment": {"required": ["A"]}, "training_handoff": {"checked": False, "reason": "no training"},
            "gpu": {"gpu": 1}, "leases": {"leases": 2}, "framework_images": {},
            "candidate_production": {"training_outputs": []},
            "training_sequence_length": {"checked": False,
                                         "reason": "no training length the platform reads"},
            # What this run really produces: it configures no managed Driver,
            # so the check is skipped with a reason rather than silently.
            "driver_service_paths": {"checked": False,
                                     "reason": "this run configures no managed Driver"}}}) + "\n")
        kwargs["stdout"].flush()
        return _Checked()

    monkeypatch.setattr(module.subprocess, "run", check)
    assert module.main(["--site", str(SITE), "epfl_lut6_synthesis_configured", "run-items", "--check-only"]) == 0
    summary = json.loads([line for line in capsys.readouterr().out.splitlines() if line.startswith("{")][-1])
    assert summary["check_ok"] is True
    assert summary["check_items"] == {"environment": "checked", "framework_images": "empty",
                                      "training_handoff": "not-checked", "candidate_production": "checked",
                                      "training_sequence_length": "not-checked",
                                      "gpu": "checked", "leases": "checked",
                                      "driver_service_paths": "not-checked"}


def test_the_sweep_prints_each_item_and_collects_what_nothing_checked(monkeypatch, capsys):
    module = sweep()

    class _Done:
        returncode = 0
        stderr = ""
        stdout = json.dumps({"check_ok": True, "check_items": {
            "environment": "checked", "framework_images": "absent", "training_handoff": "not-checked",
            "candidate_production": "not-checked", "gpu": "checked", "leases": "checked"}})

    monkeypatch.setattr(module.subprocess, "run", lambda *a, **k: _Done())
    assert module.main(["--only", "a", "--only", "b"]) == 0
    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines() if line.startswith("{")]
    assert lines[0]["ok"] is True and lines[0]["items"]["training_handoff"] == "not-checked"
    assert lines[-1] == {"examples": 2, "failed": [], "items_not_checked": {
        "framework_images": {"absent": ["a", "b"]},
        "training_handoff": {"not-checked": ["a", "b"]},
        "candidate_production": {"not-checked": ["a", "b"]}}}


# ---- the environment item with nothing to look at ---------------------------
def test_an_environment_item_that_verified_nothing_is_not_a_check_that_passed():
    """``{"required": []}`` read exactly like a finding with content.

    Every shipped example declares at least its Agent Driver's key variable, so
    the 87-config sweep showed ``environment: checked`` throughout and this
    never surfaced there -- but an agentless, score-only run whose plugins read
    no variable produces the empty set, and the item said "checked" over it.
    """
    from multivac_rsi import launch_readiness as readiness

    out = readiness.check_environment({}, {}, providers=[("evaluation plugin 'x'", object())])
    assert readiness.item_status(out) == "unchecked"
    assert out["required"] == []
    assert "evaluation plugin 'x'" in out["unchecked"], out


def test_an_environment_item_asked_of_nobody_says_that_instead():
    from multivac_rsi import launch_readiness as readiness

    out = readiness.check_environment({}, {})
    assert readiness.item_status(out) == "unchecked"
    assert "no provider was built for this check" in out["unchecked"], out


def test_a_declared_variable_keeps_the_finding_it_always_had():
    """The widening must not change what a real finding looks like."""
    from multivac_rsi import launch_readiness as readiness

    out = readiness.check_environment({"RSI_X": ["evaluation plugin 'x'"]}, {"RSI_X": "value"})
    assert out == {"required": ["RSI_X"]}
    assert readiness.item_status(out) == "checked"
