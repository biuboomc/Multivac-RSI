"""A passing check-only launch carries the check's warnings; the example sweep lists them.

The controller's ``--check-plugins`` report may pass and still warn
(``launch_readiness.warnings``: the worst case added up past a ceiling). The
launcher keeps only ``check_ok`` and drops the log with its staging directory,
so before this an operator running ``--check-only`` never saw a warning.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

from test_launch_example import SITE, _staged_launch, launcher

ROOT = Path(__file__).resolve().parents[1]
WARNING = "at worst this configuration holds 5 GPU at once -- ... -- over max_concurrent_gpus=4"


def test_the_warnings_are_read_from_the_last_report_line():
    module = launcher()
    report = json.dumps({"ok": True, "launch_readiness": {"warnings": [WARNING]}})
    assert module.check_warnings("noise\n" + report + "\n") == [WARNING]
    assert module.check_warnings(json.dumps({"ok": True, "launch_readiness": {}})) == []
    assert module.check_warnings("no report at all") == []
    assert module.check_warnings("{not json") == []


def test_a_passing_check_only_launch_carries_its_warnings(tmp_path, monkeypatch, capsys):
    module = launcher()
    _staged_launch(module, monkeypatch, tmp_path)

    class _Checked:
        returncode = 0

    def check(argv, **kwargs):
        kwargs["stdout"].write(json.dumps({"ok": True, "launch_readiness": {"warnings": [WARNING]}}) + "\n")
        kwargs["stdout"].flush()
        return _Checked()

    monkeypatch.setattr(module.subprocess, "run", check)
    assert module.main(["--site", str(SITE), "epfl_lut6_synthesis_configured", "run-warn", "--check-only"]) == 0
    summary = json.loads([line for line in capsys.readouterr().out.splitlines() if line.startswith("{")][-1])
    assert summary["check_ok"] is True and summary["check_warnings"] == [WARNING]


def test_the_sweep_lists_the_warnings_of_each_example(monkeypatch, capsys):
    spec = importlib.util.spec_from_file_location("check_examples", ROOT / "scripts/check_examples.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    class _Done:
        returncode = 0
        stderr = ""

        def __init__(self, warnings):
            self.stdout = json.dumps({"check_ok": True, **({"check_warnings": warnings} if warnings else {})})

    answers = {"warned": [WARNING], "quiet": []}
    monkeypatch.setattr(module.subprocess, "run",
                        lambda argv, **kwargs: _Done(answers[argv[-3]]))
    assert module.main(["--only", "warned", "--only", "quiet"]) == 0
    rows = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert rows[0] == {"example": "warned", "ok": True, "returncode": 0, "warnings": [WARNING]}
    assert rows[1] == {"example": "quiet", "ok": True, "returncode": 0}
