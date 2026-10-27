"""Check one MIPLIB solution and report its objective.

Usage: python3 score.py <instance_dir> <solution.sol>
Prints one JSON line {"feasible": bool, "objective": number|null, ...}.
The instance's model.mps.gz is unpacked here before HiGHS reads it, because
HiGHS reads gzip only when it was built against zlib. Feasibility is checked
directly: every variable bound, every row range and integrality, each with an
absolute tolerance of 1e-6 scaled by max(1, |bound|). The objective is the
model's own (including its offset and sense), recomputed from the values;
an ``=obj=`` line in the file is ignored. Unknown variable names, repeated
names and non-finite values make the solution infeasible.
"""
import gzip
import json
import math
import shutil
import sys
import tempfile

import numpy as np

TOLERANCE = 1e-6


def read_solution(path, index):
    values = np.zeros(len(index))
    seen = set()
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            tokens = line.split()
            if not tokens or tokens[0].startswith("#") or tokens[0] == "=obj=":
                continue
            if len(tokens) < 2 or tokens[0] not in index or tokens[0] in seen:
                raise ValueError("bad solution line: " + line.strip()[:120])
            value = float(tokens[1])
            if not math.isfinite(value):
                raise ValueError("non-finite value for " + tokens[0])
            seen.add(tokens[0])
            values[index[tokens[0]]] = value
    return values


def violation(values, lower, upper):
    scale = np.maximum(1.0, np.abs(np.where(np.isfinite(lower), lower, 0.0)))
    below = np.where(np.isfinite(lower), (lower - values) / scale, 0.0)
    scale = np.maximum(1.0, np.abs(np.where(np.isfinite(upper), upper, 0.0)))
    above = np.where(np.isfinite(upper), (values - upper) / scale, 0.0)
    return float(max(below.max(initial=0.0), above.max(initial=0.0)))


def unpacked_model(instance_dir):
    """The instance's model as an open plain ``.mps`` file.

    HiGHS reads a gzipped model only when it was built against zlib, and a
    build without it reports every instance unreadable, so the gzip comes off
    before HiGHS sees the file.
    """
    plain = tempfile.NamedTemporaryFile(suffix=".mps")
    try:
        with gzip.open(instance_dir.rstrip("/") + "/model.mps.gz", "rb") as packed:
            shutil.copyfileobj(packed, plain)
        plain.flush()
    except BaseException:
        plain.close()
        raise
    return plain


def score(instance_dir, solution):
    import highspy
    highs = highspy.Highs()
    highs.setOptionValue("output_flag", False)
    try:
        with unpacked_model(instance_dir) as model:
            status = highs.readModel(model.name)
    except OSError:
        status = None
    if status != highspy.HighsStatus.kOk:
        return {"feasible": False, "objective": None, "reason": "model_unreadable"}
    lp = highs.getLp()
    names = list(lp.col_names_)
    try:
        x = read_solution(solution, {name: i for i, name in enumerate(names)})
    except (OSError, ValueError) as error:
        return {"feasible": False, "objective": None, "reason": str(error)[:200]}
    matrix = lp.a_matrix_
    start, index, value = (np.asarray(matrix.start_), np.asarray(matrix.index_), np.asarray(matrix.value_))
    activity = np.zeros(lp.num_row_)
    columns = np.repeat(np.arange(lp.num_col_), np.diff(start))
    if matrix.format_ == highspy.MatrixFormat.kColwise:
        np.add.at(activity, index, value * x[columns])
    else:
        rows = np.repeat(np.arange(lp.num_row_), np.diff(start))
        np.add.at(activity, rows, value * x[index])
    bounds = violation(x, np.asarray(lp.col_lower_), np.asarray(lp.col_upper_))
    rows_off = violation(activity, np.asarray(lp.row_lower_), np.asarray(lp.row_upper_)) if lp.num_row_ else 0.0
    kinds = (highspy.HighsVarType.kInteger, highspy.HighsVarType.kSemiInteger)
    integer = (np.asarray([kind in kinds for kind in lp.integrality_], dtype=bool) if len(lp.integrality_)
               else np.zeros(lp.num_col_, dtype=bool))
    fractional = float(np.abs(x[integer] - np.round(x[integer])).max(initial=0.0))
    objective = float(np.dot(np.asarray(lp.col_cost_), x) + lp.offset_)
    feasible = bounds <= TOLERANCE and rows_off <= TOLERANCE and fractional <= TOLERANCE
    return {"feasible": feasible, "objective": objective if feasible else None, "max_bound_violation": bounds,
            "max_row_violation": rows_off, "max_integrality_violation": fractional,
            "sense": "maximize" if lp.sense_ == highspy.ObjSense.kMaximize else "minimize"}


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("usage: score.py <instance_dir> <solution.sol>")
    print(json.dumps(score(sys.argv[1], sys.argv[2])))
