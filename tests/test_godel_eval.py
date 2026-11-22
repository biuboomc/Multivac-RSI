import json
from pathlib import Path

import pytest

from multivac_rsi_evals_solvers.godel_eval import GodelProtocolError, evaluate_solver, evaluate_solver_incremental, validate_solver_source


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


def test_incremental_receipt_resumes_without_recalling_passed_rows(tmp_path):
    data = tmp_path / "data"; data.mkdir()
    pd = pytest.importorskip("pandas")
    pd.DataFrame([{"Question":f"q{i}", "Correct Answer":"yes", "Incorrect Answer 1":"no", "Incorrect Answer 2":"x", "Incorrect Answer 3":"y", "High-level domain":"d"} for i in range(3)]).to_csv(data / "gpqa_diamond.csv", index=False)
    import gzip
    with gzip.open(data / "drop_v0_dev.jsonl.gz", "wt", encoding="utf-8") as f:
        for i in range(3): f.write(json.dumps({"context":"p", "ref_text":"yes"}) + "\n")
    solver = solver_file(tmp_path, "def solve(task, model_call): return model_call(task)\n")
    receipt = tmp_path / "rows.jsonl"; calls=[]
    def first(prompt):
        calls.append(prompt)
        if len(calls) == 2: raise RuntimeError("transient")
        return "A"
    with pytest.raises(RuntimeError):
        evaluate_solver_incremental(solver, gpqa_data=data/"gpqa_diamond.csv", drop_data=data/"drop_v0_dev.jsonl.gz", model_call=first, task="gpqa", receipt_path=receipt, limit=3)
    assert len(calls) == 2
    result = evaluate_solver_incremental(solver, gpqa_data=data/"gpqa_diamond.csv", drop_data=data/"drop_v0_dev.jsonl.gz", model_call=lambda p: calls.append(p) or "A", task="gpqa", receipt_path=receipt, limit=3)
    assert result["status"] == "passed" and result["completed_rows"] == 3
    assert len(calls) == 4
