from pathlib import Path
import pytest

from rsiplat.eval_backends import resolve_score_backend
from rsiplat.godel_eval import GodelProtocolError
from rsiplat.score_backends.godel_solver import GodelSolverBackend, GodelSourceScorer
from rsiplat.task_package import load_task_package

PACKAGE = Path(__file__).parents[1] / "examples/task_packages/godel_gpqa_drop"


def test_package_loads_and_backend_fails_closed():
    package = load_task_package(PACKAGE)
    assert package.host.score_backend_name == "godel_solver"
    backend = resolve_score_backend(package.primary_profile, name="godel_solver")
    assert isinstance(backend, GodelSolverBackend)
    with pytest.raises(GodelProtocolError, match="requires an explicit Host runner"):
        backend.score(Path("/tmp/no-answer-fallback"), package.primary_profile)


def test_candidate_source_is_not_an_answer_file():
    assert not (PACKAGE / "answers.json").exists()
    assert "solver.py" in (PACKAGE / "opening_brief.md").read_text()


def test_host_source_scorer_projects_only_bound_metric(tmp_path):
    source = tmp_path / "solver.py"
    source.write_text("def solve(task, model_call): return 'A'\n")
    scorer = GodelSourceScorer(lambda path, profile: {profile.primary_metric: {"_aggregate": .25}})
    package = load_task_package(PACKAGE)
    result = scorer(source, package.primary_profile)
    assert result == {"godel_gpqa": {"host_gpqa_eval": .25}}
