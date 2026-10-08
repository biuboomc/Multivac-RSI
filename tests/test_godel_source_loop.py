"""Host source-submission loop for Gödel uses only aggregate feedback."""
from pathlib import Path
import json

from rsiplat.eval_broker import EvalBroker
from rsiplat.godel_eval import validate_solver_source
from rsiplat.score_backends.godel_solver import GodelSourceScorer
from rsiplat.task_package import load_task_package


PACKAGE = Path(__file__).parents[1] / "examples/task_packages/godel_gpqa_drop"


def test_two_solver_revisions_freeze_and_select_earlier(tmp_path):
    package = load_task_package(PACKAGE)
    workroot = tmp_path / "workroot"; workroot.mkdir()
    source = workroot / "solver.py"
    source.write_text("def solve(task, model_call): return model_call(task)\n")
    calls = []
    def run(path, profile):
        calls.append(path)
        validate_solver_source(path)
        score = .25 if len(calls) == 1 else .20
        return {profile.primary_metric: {"_aggregate": score}}
    broker = EvalBroker.open_from_package(
        package, workroot=workroot, run_dir=tmp_path / "heval",
        code_scorer=GodelSourceScorer(run),
    )
    first = broker.submit_attempt({"kind": "code", "path": "solver.py", "rationale": "initial CoT", "changed_surface": "solver.py"})
    first_result = broker.last_result()
    source.write_text("def solve(task, model_call): return model_call('vote '+task)\n")
    broker.submit_attempt({"kind": "code", "path": "solver.py", "rationale": "add voting after feedback", "changed_surface": "solver.py"})
    broker.last_result()
    broker.request_final({"attempt_id": first["attempt_id"]})
    selected = broker.selected_payload_path()
    assert first_result["aggregate"] == .25
    assert selected.read_text() == "def solve(task, model_call): return model_call(task)\n"
    assert len(calls) == 2
    assert "question" not in json.dumps(broker.last_result())
