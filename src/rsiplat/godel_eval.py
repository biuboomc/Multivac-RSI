"""Host-side evaluator for the adapted Gödel GPQA/DROP solver tasks.

The candidate surface is a single ``solver.py`` exposing
``solve(task: str, model_call: Callable[[str], str]) -> str``. Dataset rows and
answers are loaded only by this Host module. The model callback is Host-owned;
candidate code receives a narrow callable and no credentials or evaluator
objects. This module intentionally reports task-specific metrics separately.
"""
from __future__ import annotations

import ast
from concurrent.futures import ThreadPoolExecutor
import importlib.util
import json
import random
import re
from pathlib import Path
from typing import Callable, Any


FORBIDDEN_IMPORTS = frozenset({
    "os", "sys", "subprocess", "socket", "requests", "urllib", "httpx",
    "pathlib", "shutil", "ctypes", "builtins", "importlib",
})


class GodelProtocolError(ValueError):
    pass


def validate_solver_source(path: Path) -> str:
    path = Path(path).resolve()
    if path.name != "solver.py" or not path.is_file():
        raise GodelProtocolError("candidate must be one solver.py file")
    data = path.read_bytes()
    if len(data) > 128 * 1024 or b"\0" in data:
        raise GodelProtocolError("solver source is oversized or not UTF-8-safe")
    try:
        tree = ast.parse(data.decode("utf-8"), filename=str(path))
    except (UnicodeDecodeError, SyntaxError) as exc:
        raise GodelProtocolError("solver.py is not valid UTF-8 Python") from exc
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names = [a.name.split(".", 1)[0] for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            names = [str(node.module or "").split(".", 1)[0]]
        else:
            continue
        if FORBIDDEN_IMPORTS.intersection(names):
            raise GodelProtocolError("solver imports a Host/network/filesystem module")
    if not any(isinstance(node, ast.FunctionDef) and node.name == "solve" for node in tree.body):
        raise GodelProtocolError("solver.py must define solve(task, model_call)")
    return __import__("hashlib").sha256(data).hexdigest()


def _load_solver(path: Path):
    validate_solver_source(path)
    spec = importlib.util.spec_from_file_location("godel_candidate_solver", path)
    if spec is None or spec.loader is None:
        raise GodelProtocolError("cannot load solver module")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    solve = getattr(module, "solve", None)
    if not callable(solve):
        raise GodelProtocolError("solver.solve is not callable")
    return solve


def gpqa_rows(dataset: Path, *, split: str, limit: int | None = None, seed: int = 0):
    import pandas as pd
    frame = pd.read_csv(dataset)
    rows = []
    rng = random.Random(seed)
    for _, row in frame.iterrows():
        choices = [str(row["Incorrect Answer 1"]), str(row["Incorrect Answer 2"]),
                   str(row["Incorrect Answer 3"]), str(row["Correct Answer"])]
        rng.shuffle(choices)
        rows.append({"question": str(row["Question"]), "choices": choices,
                     "correct": choices.index(str(row["Correct Answer"])),
                     "domain": str(row["High-level domain"])})
    selected = rows[:32] if split == "validation" else rows[32:198]
    if limit is not None:
        selected = selected[:limit]
    for row in selected:
        letters = "ABCD"
        prompt = ("Answer the following multiple choice question.\n"
                  f"Question's Domain: {row['domain']}\nQuestion: {row['question']}\n\n"
                  "Choices:\n" + "\n".join(f"({letters[i]}) {x}" for i, x in enumerate(row["choices"])))
        yield prompt, letters[row["correct"]]


def drop_rows(dataset: Path, *, split: str, limit: int | None = None, seed: int = 0):
    import gzip
    with gzip.open(dataset, "rt", encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream]
    rows = rows[1:-1]
    random.Random(seed).shuffle(rows)
    selected = rows[:128] if split == "validation" else rows[128:928]
    if limit is not None:
        selected = selected[:limit]
    one_shot = ("You will be asked to read a passage and answer a question.\n\n"
                "# Examples:\nPassage: As of the census of 2000, there were 952 people, "
                "392 households, and 241 families residing in the village.\nQuestion: "
                "How many people lived there?\nAnswer: 952\n\n# Your Task\n---\n")
    for row in selected:
        yield one_shot + str(row["context"]), str(row["ref_text"]).split("|")


def _extract_choice(text: str) -> str:
    upper = str(text).upper()
    found = re.findall(r"(?:^|[^A-Z])([ABCD])(?:\)|\.|$)", upper)
    return found[-1] if found else upper.strip()[:1]


def _normalize(text: str) -> str:
    text = re.sub(r"[^\w\s.]", " ", str(text).lower())
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def _f1(pred: str, gold: list[str]) -> float:
    p = set(_normalize(pred).split())
    best = 0.0
    for answer in gold:
        g = set(_normalize(answer).split())
        if not p and not g:
            best = max(best, 1.0); continue
        inter = len(p & g)
        if inter:
            best = max(best, 2 * inter / (len(p) + len(g)))
    return best


def evaluate_solver(path: Path, *, gpqa_data: Path, drop_data: Path,
                    model_call: Callable[[str], str], split: str = "validation",
                    limit: int | None = None, workers: int = 8,
                    tasks: tuple[str, ...] = ("gpqa", "drop")) -> dict[str, Any]:
    if type(workers) is not int or not 1 <= workers <= 48:
        raise ValueError("workers must be between 1 and 48")
    if not tasks or not set(tasks).issubset({"gpqa", "drop"}):
        raise ValueError("tasks must contain gpqa and/or drop")
    solve = _load_solver(Path(path))
    def run_gpqa(row):
        prompt, gold = row
        return float(_extract_choice(solve(prompt, model_call)) == gold)
    def run_drop(row):
        prompt, gold = row
        return _f1(solve(prompt, model_call), gold)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        gpqa_scores = (list(pool.map(run_gpqa, gpqa_rows(gpqa_data, split=split, limit=limit)))
                       if "gpqa" in tasks else [])
        drop_scores = (list(pool.map(run_drop, drop_rows(drop_data, split=split, limit=limit)))
                       if "drop" in tasks else [])
    return {
        "solver_sha256": validate_solver_source(Path(path)),
        "split": split,
        "rows": {"gpqa": len(gpqa_scores), "drop": len(drop_scores)},
        "metrics": {
            "gpqa_accuracy": sum(gpqa_scores) / len(gpqa_scores) if gpqa_scores else 0.0,
            "drop_f1": sum(drop_scores) / len(drop_scores) if drop_scores else 0.0,
        },
        "scores": {"gpqa": gpqa_scores, "drop": drop_scores},
    }


def evaluate_solver_incremental(path: Path, *, gpqa_data: Path, drop_data: Path,
                                model_call: Callable[[str], str], task: str,
                                receipt_path: Path, split: str = "validation",
                                limit: int | None = None, resume: bool = True) -> dict[str, Any]:
    """Evaluate one task with append-only per-row Host receipts.

    A transport failure stops the run and preserves successful rows. Resuming
    skips rows whose receipt status is ``passed``; it never silently replaces a
    failed row or turns a partial result into a complete metric.
    """
    if task not in {"gpqa", "drop"}:
        raise ValueError("task must be gpqa or drop")
    solver = _load_solver(Path(path))
    rows = list(gpqa_rows(gpqa_data, split=split, limit=limit) if task == "gpqa"
               else drop_rows(drop_data, split=split, limit=limit))
    receipt_path = Path(receipt_path); receipt_path.parent.mkdir(parents=True, exist_ok=True)
    done = {}
    if resume and receipt_path.is_file():
        for line in receipt_path.read_text(encoding="utf-8").splitlines():
            try:
                row = json.loads(line)
                if row.get("status") == "passed": done[int(row["index"])] = row
            except (ValueError, TypeError, json.JSONDecodeError):
                continue
    mode = "a" if resume else "w"
    with receipt_path.open(mode, encoding="utf-8") as stream:
        for index, (prompt, gold) in enumerate(rows):
            if index in done:
                continue
            try:
                answer = solver(prompt, model_call)
                score = (float(_extract_choice(answer) == gold) if task == "gpqa"
                         else _f1(answer, gold))
                row = {"index": index, "status": "passed", "score": score}
                done[index] = row
            except Exception as exc:
                row = {"index": index, "status": "error", "error_type": type(exc).__name__}
                stream.write(json.dumps(row) + "\n"); stream.flush()
                raise
            stream.write(json.dumps(row) + "\n"); stream.flush()
    complete = len(done) == len(rows)
    scores = [float(done[i]["score"]) for i in sorted(done)]
    return {"status": "passed" if complete else "partial", "task": task,
            "split": split, "rows": len(rows), "completed_rows": len(done),
            "metric": ("gpqa_accuracy" if task == "gpqa" else "drop_f1"),
            "score": sum(scores) / len(scores) if complete and scores else None,
            "solver_sha256": validate_solver_source(Path(path)),
            "receipt": str(receipt_path)}
