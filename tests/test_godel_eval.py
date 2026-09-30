import json
from pathlib import Path

import pytest

from rsiplat.godel_eval import GodelProtocolError, evaluate_solver, validate_solver_source


def solver_file(tmp_path, text):
    p = tmp_path / "solver.py"; p.write_text(text, encoding="utf-8"); return p


def test_source_screen_rejects_network_and_requires_solve(tmp_path):
    with pytest.raises(GodelProtocolError):
        validate_solver_source(solver_file(tmp_path, "import socket\ndef solve(task, model_call): return ''"))
    with pytest.raises(GodelProtocolError):
        validate_solver_source(solver_file(tmp_path, "x=1"))


def test_evaluate_candidate_with_host_callback(tmp_path):
    data = tmp_path / "data"; data.mkdir()
    pd = pytest.importorskip("pandas")
    pd.DataFrame([{"Question":"q", "Correct Answer":"yes", "Incorrect Answer 1":"no", "Incorrect Answer 2":"x", "Incorrect Answer 3":"y", "High-level domain":"d"}]).to_csv(data / "gpqa_diamond.csv", index=False)
    import gzip
    with gzip.open(data / "drop_v0_dev.jsonl.gz", "wt", encoding="utf-8") as f:
        rows = [{"context":"Passage: p\nQuestion: q\nAnswer:", "ref_text":"yes"} for _ in range(4)]
        for row in rows: f.write(json.dumps(row) + "\n")
    solver = solver_file(tmp_path, "def solve(task, model_call): return model_call(task)\n")
    seen=[]
    def answer(prompt):
        seen.append(prompt)
        for letter, value in zip("ABCD", ("yes", "no", "x", "y")):
            if f"({letter}) yes" in prompt:
                return letter
        return "yes"
    result=evaluate_solver(solver,gpqa_data=data/"gpqa_diamond.csv",drop_data=data/"drop_v0_dev.jsonl.gz",model_call=answer,limit=1)
    assert result["rows"] == {"gpqa": 1, "drop": 1}; assert result["metrics"]["gpqa_accuracy"] == 1.0; assert len(seen)==2
