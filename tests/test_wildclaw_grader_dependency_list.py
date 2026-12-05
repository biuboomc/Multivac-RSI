"""What the task image has to carry is derived from the task statements, not typed.

``docker/wildclaw_openclaw/warmup_requirements.py`` reads the pinned
WildClawBench checkout and prints the requirements the evaluator's own
dependency install will ask pip for; ``build_and_push.sh`` runs it with
``--check`` and refuses a build whose tracked ``requirements.txt`` has drifted.
That gate only works if the derivation is right, and its first version was not:
splitting a command on the first ``>`` to drop ``2>/dev/null`` also truncated
``ortools>=9.0`` to ``ortools``, so the image would have been built without
upstream's version floor and nothing would have said so.

The pattern coupling is the other half. The verifier re-runs exactly the lines
``adapters/runner.py``'s ``PIP_WARMUP`` matches; a derivation using a different
pattern would satisfy a different set of lines than the ones that run.
"""
from __future__ import annotations

import importlib.util
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
TOOL = ROOT / "docker/wildclaw_openclaw/warmup_requirements.py"
TRACKED = ROOT / "docker/wildclaw_openclaw/requirements.txt"


def _tool():
    spec = importlib.util.spec_from_file_location("wildclaw_warmup_requirements", TOOL)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _checkout(tmp_path: Path, statements: dict[str, list[str]]) -> Path:
    """A checkout shaped like upstream's: tasks/<domain>/<id>.md with a Warmup section."""
    for name, lines in statements.items():
        path = tmp_path / "tasks" / name.split("_task_")[0] / (name + ".md")
        path.parent.mkdir(parents=True, exist_ok=True)
        body = "\n".join(lines)
        path.write_text(
            "---\nid: " + name + "\ntimeout_seconds: 600\n---\n\n## Prompt\n\ndo a thing\n\n"
            "## Warmup\n\n```\n" + body + "\n```\n", encoding="utf-8")
    return tmp_path


def test_a_version_floor_survives_a_redirection_on_another_line(tmp_path):
    module = _tool()
    source = _checkout(tmp_path, {
        "01_Productivity_Flow_task_6_calendar": ["pip install ortools>=9.0", "pip install PyYAML>=6.0"],
        "03_Social_Interaction_task_2_chat": ["pip install -q fastapi uvicorn 2>/dev/null"],
    })
    assert module.requirements(source) == ["fastapi", "ortools>=9.0", "PyYAML>=6.0", "uvicorn"]


def test_what_the_verifier_never_runs_is_not_required(tmp_path):
    """Three kinds of line the evaluator's dependency install does not re-run."""
    module = _tool()
    source = _checkout(tmp_path, {
        # Not a pip line at all.
        "04_Search_Retrieval_task_1_search": ["npm install -g agent-browser"],
        # A background command: PIP_WARMUP matches it, the install excludes it.
        "03_Social_Interaction_task_9_bg": ["pip install trailing &"],
        # Another interpreter's pip: the pattern anchors on the command name, so
        # this runs in the target container's warmup only.
        "02_Code_Intelligence_task_1_sam3": [
            "~/miniconda3/envs/eval/bin/pip install numpy==1.26.4 opencv-python==4.9.0.80"],
        # The one that does count, so the empty-set refusal is not what passes.
        "05_Creative_Synthesis_task_3_poster": ["pip install openai"],
    })
    assert module.requirements(source) == ["openai"]
    assert module.pip_lines(source) == ["pip install openai"]


def test_an_empty_derivation_is_refused_rather_than_reported(tmp_path, capsys):
    """A checkout that names nothing would otherwise read as "nothing to carry"."""
    module = _tool()
    source = _checkout(tmp_path, {"01_Productivity_Flow_task_1_none": ["npm install -g agent-browser"]})
    assert module.main([str(source)]) == 2
    assert module.main([str(tmp_path / "not-a-checkout")]) == 2


def test_check_compares_the_tracked_list_and_says_what_differs(tmp_path, capsys):
    module = _tool()
    source = _checkout(tmp_path, {"01_Productivity_Flow_task_1_one": ["pip install openai"]})
    assert module.main([str(source), "--check"]) == 1
    message = capsys.readouterr().err
    assert "does not match" in message
    tracked = [line.strip() for line in TRACKED.read_text(encoding="utf-8").splitlines()
               if line.strip() and not line.startswith("#")]
    assert "the list carries, and no statement asks for" in message
    assert tracked[0] in message


def test_the_tracked_list_is_a_requirement_per_line_and_holds_the_floors():
    tracked = [line.strip() for line in TRACKED.read_text(encoding="utf-8").splitlines()
               if line.strip() and not line.startswith("#")]
    assert tracked == sorted(tracked, key=str.lower), "the derivation emits them sorted"
    for requirement in tracked:
        assert re.fullmatch(r"[A-Za-z0-9._-]+(?:[<>=!~]=?[0-9][0-9A-Za-z.*+!-]*)?", requirement), requirement
    assert "ortools>=9.0" in tracked and "PyYAML>=6.0" in tracked


def test_the_derivation_uses_the_evaluators_own_pattern():
    """A pattern of its own would satisfy a different set of lines than the ones that run."""
    module = _tool()
    runner = (ROOT / "plugins/multivac-rsi-evals-wildclaw/src/multivac_rsi_evals_wildclaw/runner.py").read_text(
        encoding="utf-8")
    declared, = re.findall(r"^PIP_WARMUP = re\.compile\((r?\".*\")\)\s*$", runner, re.M)
    assert module.PIP_WARMUP.pattern == eval(declared), (
        "docker/wildclaw_openclaw/warmup_requirements.py and adapters/runner.py must match the "
        "same warmup lines")


@pytest.mark.parametrize("command", ["prepare_offline_context.sh", "build_and_push.sh"])
def test_the_build_scripts_are_executable(command):
    path = ROOT / "docker/wildclaw_openclaw" / command
    assert path.is_file() and path.stat().st_mode & 0o111, f"{command} is not executable"
