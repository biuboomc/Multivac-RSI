from pathlib import Path
import pytest

from multivac_rsi_evals_solvers.godel_eval import GodelProtocolError
from multivac_rsi.task_package import load_task_package

PACKAGE = Path(__file__).parents[1] / "examples/task_packages/godel_gpqa_drop"




def test_candidate_source_is_not_an_answer_file():
    assert not (PACKAGE / "answers.json").exists()
    assert "solver.py" in (PACKAGE / "opening_brief.md").read_text()
